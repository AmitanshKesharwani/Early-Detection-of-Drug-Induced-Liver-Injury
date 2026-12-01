"""
src/step98_runner.py
====================
Nested evaluation, inner-only family/global selection, leakage-safe Platt
calibration (logit-based for probabilities, margin-based for SVM), and
atomic checkpointing engine for Step 9.8B.

Notes
-----
- Importing this module performs NO model fitting and NO file writes.
- Locked-test and temporal-holdout records are never loaded or referenced.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_utils import (
    LOGIT_CLIP_EPS,
    N_INNER_FOLDS,
    PLATT_MAX_ITER,
    PLATT_TOL,
    PlattCalibrator,
    SCHEME_GROUP_COL,
    build_inner_folds,
    fit_platt_calibrator,
    inner_seed_for,
    predict_platt,
    verify_outer_group_integrity,
)
from pipeline_data import VALID_SCHEMES, VALID_SEEDS, get_fold_indices
from pipeline_model import assemble_oof
from step98_models import (
    APPROVED_LGBM_BASE,
    FAMILY_ORDER,
    SCHEMA_VERSION,
    XGBOOST_AVAILABLE,
    fit_fold_pipeline,
    predict_raw_scores,
    scores_to_uncal_probs,
)

CHECKPOINT_FILE_FMT = "fold_{n}.json"
BLOCK_MANIFEST_FILE = "block_complete.json"


def sha256(path: Path) -> str:
    """Return full 64-character lowercase SHA-256 hex digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configs_signature(configs: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over Step 9.8B configs, base LGBM, and calibration."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "configs": configs,
        "base_lgbm": APPROVED_LGBM_BASE,
        "xgboost_available": bool(XGBOOST_AVAILABLE),
        "calibration": {
            "proba": {
                "method": "platt_logit",
                "logit_clip_eps": LOGIT_CLIP_EPS,
                "max_iter": PLATT_MAX_ITER,
                "tol": PLATT_TOL,
            },
            "svm_rbf": {
                "method": "platt_decision_margin",
                "max_iter": PLATT_MAX_ITER,
                "tol": PLATT_TOL,
            },
        },
        "selection": "argmax(mean_inner_fold_auroc)",
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def fit_margin_platt(margins: np.ndarray, y_true: np.ndarray) -> PlattCalibrator:
    """Fit unregularized logistic Platt calibration directly on SVM margins."""
    m = np.asarray(margins, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if m.ndim != 1 or len(m) != len(y):
        raise ValueError("margins and y_true must be 1-D with matching length")
    if not np.isfinite(m).all():
        raise ValueError("Non-finite SVM margins passed to fit_margin_platt")
    if np.unique(y).size < 2:
        raise ValueError("Need both classes in y_true to fit margin Platt calibrator")

    lr = LogisticRegression(
        C=np.inf,
        solver="lbfgs",
        max_iter=PLATT_MAX_ITER,
        tol=PLATT_TOL,
    )
    lr.fit(m.reshape(-1, 1), y)
    n_iter_val = int(np.max(lr.n_iter_))
    return PlattCalibrator(
        estimator=lr,
        eps=0.0,
        coef=float(lr.coef_[0, 0]),
        intercept=float(lr.intercept_[0]),
        n_iter=n_iter_val,
        converged=bool(n_iter_val < PLATT_MAX_ITER),
        n_samples=int(len(y)),
    )


def predict_margin_platt(cal: PlattCalibrator, margins: np.ndarray) -> np.ndarray:
    """Apply margin-fitted Platt calibrator to raw SVM decision margins."""
    m = np.asarray(margins, dtype=np.float64)
    if not np.isfinite(m).all():
        raise ValueError("Non-finite SVM margins passed to predict_margin_platt")
    probs = cal.estimator.predict_proba(m.reshape(-1, 1))[:, 1]
    if not np.isfinite(probs).all() or (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("Invalid calibrated probabilities from margin Platt")
    return np.asarray(probs, dtype=np.float64)


def fit_platt_for_score_type(
    inner_oof_scores: np.ndarray,
    y_outer_train: np.ndarray,
    score_type: str,
) -> PlattCalibrator:
    """Dispatch leakage-safe Platt calibration by model score_type."""
    if score_type == "proba":
        return fit_platt_calibrator(
            inner_oof_scores, y_outer_train, eps=LOGIT_CLIP_EPS
        )
    if score_type == "decision_margin":
        return fit_margin_platt(inner_oof_scores, y_outer_train)
    raise ValueError(f"Unknown score_type: {score_type!r}")


def predict_platt_for_score_type(
    cal: PlattCalibrator,
    val_scores: np.ndarray,
    score_type: str,
) -> np.ndarray:
    """Apply fitted Platt calibrator according to model score_type."""
    if score_type == "proba":
        return predict_platt(cal, val_scores)
    if score_type == "decision_margin":
        return predict_margin_platt(cal, val_scores)
    raise ValueError(f"Unknown score_type: {score_type!r}")


def _assemble_score_oof(
    fold_outputs: list[tuple[np.ndarray, np.ndarray]], n_len: int
) -> np.ndarray:
    """Assemble per-fold raw score vectors (probabilities or SVM margins)."""
    out = np.full(n_len, np.nan, dtype=np.float64)
    for fold_idx, (scores, positions) in enumerate(fold_outputs):
        pos = np.asarray(positions, dtype=np.intp)
        vals = np.asarray(scores, dtype=np.float64)
        if len(vals) != len(pos):
            raise ValueError(f"Inner fold {fold_idx}: length mismatch")
        if not np.isfinite(vals).all():
            raise ValueError(f"Inner fold {fold_idx}: non-finite scores")
        if (~np.isnan(out[pos])).any():
            raise ValueError(f"Inner fold {fold_idx}: duplicate positions")
        out[pos] = vals
    if np.isnan(out).any():
        raise ValueError("Incomplete inner OOF score coverage")
    return out


def evaluate_candidate_inner(
    X_outer_train: np.ndarray,
    y_outer_train: np.ndarray,
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    cfg: dict[str, Any],
    fit_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate config on the 5 inner folds inside outer_train."""
    n_train = len(y_outer_train)
    oof_outputs: list[tuple[np.ndarray, np.ndarray]] = []
    inner_fold_aurocs: list[float] = []
    n_features_out_list: list[int] = []
    n_inner_fits = 0

    for itr, iva in inner_folds:
        fitted = fit_fold_pipeline(
            X_outer_train[itr], y_outer_train[itr], cfg, fit_override=fit_override
        )
        raw_scores = predict_raw_scores(fitted, X_outer_train[iva])
        oof_outputs.append((raw_scores, iva))
        inner_fold_aurocs.append(float(roc_auc_score(y_outer_train[iva], raw_scores)))
        n_features_out_list.append(int(fitted["n_features_out"]))
        n_inner_fits += 1

    inner_oof_raw = _assemble_score_oof(oof_outputs, n_len=n_train)
    inner_oof_uncal_prob = scores_to_uncal_probs(inner_oof_raw, cfg["score_type"])
    mean_fold_auroc = float(np.mean(inner_fold_aurocs))
    pooled_auroc = float(roc_auc_score(y_outer_train, inner_oof_raw))
    pooled_auprc = float(average_precision_score(y_outer_train, inner_oof_raw))
    pooled_brier = float(brier_score_loss(y_outer_train, inner_oof_uncal_prob))

    return {
        "config_id": cfg["config_id"],
        "family": cfg["family"],
        "family_rank": int(cfg["family_rank"]),
        "config_index": int(cfg["config_index"]),
        "score_type": cfg["score_type"],
        "requires_scaling": bool(cfg["requires_scaling"]),
        "inner_fold_aurocs": inner_fold_aurocs,
        "mean_inner_fold_auroc": mean_fold_auroc,
        "inner_pooled_auroc": pooled_auroc,
        "inner_pooled_auprc": pooled_auprc,
        "inner_pooled_brier": pooled_brier,
        "auroc_discrepancy": float(pooled_auroc - mean_fold_auroc),
        "inner_n_features_out_min": int(min(n_features_out_list)),
        "inner_n_features_out_max": int(max(n_features_out_list)),
        "n_inner_fits": int(n_inner_fits),
        "inner_oof_raw": inner_oof_raw,
    }


def select_winner(candidate_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select winner by pure argmax(mean_inner_fold_auroc).

    Deterministic exact-tie breaking:
      1. Lowest family_rank (preferring lgbm_ref baseline if tied).
      2. Lowest config_index within the family.
    """
    if not candidate_records:
        raise ValueError("candidate_records must be non-empty")
    for rec in candidate_records:
        val = float(rec["mean_inner_fold_auroc"])
        if not np.isfinite(val):
            raise ValueError(
                f"Non-finite mean_inner_fold_auroc for {rec.get('config_id')}: {val!r}"
            )
    return max(
        candidate_records,
        key=lambda rec: (
            float(rec["mean_inner_fold_auroc"]),
            -int(rec["family_rank"]),
            -int(rec["config_index"]),
        ),
    )


def run_outer_fold(
    X: np.ndarray,
    y: np.ndarray,
    train_pos: np.ndarray,
    val_pos: np.ndarray,
    outer_groups: np.ndarray,
    scheme: str,
    seed: int,
    fold_num: int,
    configs: list[dict[str, Any]],
    fit_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one outer fold: inner search, family/global selection, Platt, outer refits."""
    t_fold = time.time()
    verify_outer_group_integrity(
        outer_groups, train_pos, val_pos, label=f"{scheme} s{seed} fold {fold_num}"
    )

    X_outer_train = X[train_pos]
    y_outer_train = y[train_pos]
    groups_train = outer_groups[train_pos]
    X_outer_val = X[val_pos]
    y_outer_val = y[val_pos]

    iseed = inner_seed_for(scheme, seed, fold_num)
    inner_folds = build_inner_folds(
        groups=groups_train,
        y=y_outer_train,
        inner_seed=iseed,
        n_splits=N_INNER_FOLDS,
    )

    cfg_by_id = {c["config_id"]: c for c in configs}
    candidate_records: list[dict[str, Any]] = []
    n_inner_fits = 0
    for cfg in configs:
        rec = evaluate_candidate_inner(
            X_outer_train=X_outer_train,
            y_outer_train=y_outer_train,
            inner_folds=inner_folds,
            cfg=cfg,
            fit_override=fit_override,
        )
        candidate_records.append(rec)
        n_inner_fits += int(rec["n_inner_fits"])

    rec_by_id = {r["config_id"]: r for r in candidate_records}

    # Within-family winner for every active family, plus global winner across all families
    present_families = [
        f for f in FAMILY_ORDER if any(r["family"] == f for r in candidate_records)
    ]
    family_winners: dict[str, dict[str, Any]] = {}
    for fam in present_families:
        fam_recs = [r for r in candidate_records if r["family"] == fam]
        family_winners[fam] = select_winner(fam_recs)

    global_winner = select_winner(candidate_records)

    # Fit Platt calibration & independently refit each selected family winner on outer_train
    family_results: dict[str, dict[str, Any]] = {}
    n_outer_fits = 0
    for fam, w_rec in family_winners.items():
        cid = w_rec["config_id"]
        w_cfg = cfg_by_id[cid]
        score_type = w_cfg["score_type"]

        cal = fit_platt_for_score_type(
            inner_oof_scores=w_rec["inner_oof_raw"],
            y_outer_train=y_outer_train,
            score_type=score_type,
        )
        outer_pipe = fit_fold_pipeline(
            X_outer_train, y_outer_train, w_cfg, fit_override=fit_override
        )
        n_outer_fits += 1

        val_scores_raw = predict_raw_scores(outer_pipe, X_outer_val)
        val_probs_uncal = scores_to_uncal_probs(val_scores_raw, score_type)
        val_probs_platt = predict_platt_for_score_type(cal, val_scores_raw, score_type)

        family_results[fam] = {
            "pipeline_name": fam,
            "winner_config_id": cid,
            "winner_family": fam,
            "winner_config_index": int(w_rec["config_index"]),
            "score_type": score_type,
            "requires_scaling": bool(w_cfg["requires_scaling"]),
            "n_features_in": int(outer_pipe["n_features_in"]),
            "n_features_out": int(outer_pipe["n_features_out"]),
            "n_const_removed": int(outer_pipe["n_const_removed"]),
            "n_dup_removed": int(outer_pipe["n_dup_removed"]),
            "winner_mean_inner_fold_auroc": float(w_rec["mean_inner_fold_auroc"]),
            "winner_inner_pooled_auroc": float(w_rec["inner_pooled_auroc"]),
            "winner_inner_pooled_brier": float(w_rec["inner_pooled_brier"]),
            "platt_coef": float(cal.coef),
            "platt_intercept": float(cal.intercept),
            "platt_n_iter": int(cal.n_iter),
            "platt_converged": bool(cal.converged),
            "outer_fold_auroc_raw": float(roc_auc_score(y_outer_val, val_scores_raw)),
            "outer_fold_auroc_platt": float(roc_auc_score(y_outer_val, val_probs_platt)),
            "val_scores_raw": [float(v) for v in val_scores_raw],
            "val_probs_uncal": [float(v) for v in val_probs_uncal],
            "val_probs_platt": [float(v) for v in val_probs_platt],
        }

    # Global selected pipeline matches its winning family's calibrated outer predictions
    g_fam = global_winner["family"]
    g_res = dict(family_results[g_fam])
    g_res["pipeline_name"] = "global_selected"
    family_results["global_selected"] = g_res

    inner_summary = []
    for rec in candidate_records:
        cid = rec["config_id"]
        fam = rec["family"]
        row = {k: v for k, v in rec.items() if k != "inner_oof_raw"}
        row["is_family_winner"] = bool(cid == family_winners[fam]["config_id"])
        row["is_global_winner"] = bool(cid == global_winner["config_id"])
        inner_summary.append(row)

    planned_inner = len(configs) * N_INNER_FOLDS
    planned_outer = len(present_families)

    return {
        "schema_version": SCHEMA_VERSION,
        "scheme": scheme,
        "seed": int(seed),
        "fold": int(fold_num),
        "status": "complete",
        "inner_seed": int(iseed),
        "group_col": SCHEME_GROUP_COL[scheme],
        "n_outer_train": int(len(train_pos)),
        "n_outer_val": int(len(val_pos)),
        "n_inner_groups": int(np.unique(groups_train).size),
        "planned_inner_fits": int(planned_inner),
        "completed_inner_fits": int(n_inner_fits),
        "planned_outer_fits": int(planned_outer),
        "completed_outer_fits": int(n_outer_fits),
        "failed_fits": 0,
        "global_winner_family": g_fam,
        "global_winner_config_id": global_winner["config_id"],
        "global_winner_mean_inner_fold_auroc": float(global_winner["mean_inner_fold_auroc"]),
        "elapsed_seconds": round(time.time() - t_fold, 2),
        "val_pos": [int(p) for p in val_pos],
        "family_results": family_results,
        "inner_candidates": inner_summary,
    }


# ---------------------------------------------------------------------------
# Atomic checkpoints & validation
# ---------------------------------------------------------------------------
def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _payload_checksum(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "checksum"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _block_dir(ckpt_root: Path, scheme: str, seed: int) -> Path:
    return ckpt_root / f"block_{scheme}_s{seed}"


def _fold_path(block_dir: Path, fold_num: int) -> Path:
    return block_dir / CHECKPOINT_FILE_FMT.format(n=fold_num)


def write_fold_checkpoint(
    block_dir: Path,
    payload: dict[str, Any],
    signature: str,
    input_hashes: dict[str, str],
) -> Path:
    """Attach signature, input_hashes, and content checksum, then write atomically."""
    full = dict(payload)
    full["config_signature"] = signature
    full["input_hashes"] = dict(input_hashes)
    full["checksum"] = _payload_checksum(full)
    path = _fold_path(block_dir, int(full["fold"]))
    atomic_write_json(path, full)
    return path


def load_fold_checkpoint(
    path: Path,
    scheme: str,
    seed: int,
    fold_num: int,
    signature: str,
    input_hashes: dict[str, str],
) -> dict[str, Any] | None:
    """Load and validate a fold checkpoint; return None only if absent or incomplete."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt checkpoint {path}: invalid JSON ({exc})") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Corrupt checkpoint {path}: expected JSON object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint {path} schema '{payload.get('schema_version')}' != '{SCHEMA_VERSION}'"
        )
    if payload.get("config_signature") != signature:
        raise ValueError(f"Checkpoint {path} config_signature mismatch")
    if payload.get("input_hashes") != input_hashes:
        raise ValueError(f"Checkpoint {path} input_hashes mismatch")
    if (
        payload.get("scheme") != scheme
        or payload.get("seed") != seed
        or payload.get("fold") != fold_num
    ):
        raise ValueError(f"Checkpoint {path} identity mismatch")

    stored_cs = payload.get("checksum")
    computed_cs = _payload_checksum(payload)
    if stored_cs != computed_cs:
        raise ValueError(
            f"Checkpoint {path} checksum mismatch: {stored_cs} != {computed_cs}"
        )

    if payload.get("status") != "complete":
        return None

    n_val = len(payload["val_pos"])
    if n_val == 0:
        raise ValueError(f"Checkpoint {path} empty val_pos")
    for pname, fres in payload.get("family_results", {}).items():
        if (
            len(fres["val_scores_raw"]) != n_val
            or len(fres["val_probs_uncal"]) != n_val
            or len(fres["val_probs_platt"]) != n_val
        ):
            raise ValueError(f"Checkpoint {path} length mismatch for {pname}")
    return payload


def load_block_manifest(
    block_dir: Path,
    scheme: str,
    seed: int,
    signature: str,
    input_hashes: dict[str, str],
) -> dict[str, Any] | None:
    """Load and verify block_complete.json if present."""
    mpath = block_dir / BLOCK_MANIFEST_FILE
    if not mpath.exists():
        return None
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt block manifest {mpath}: {exc}") from exc

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Block manifest {mpath} schema mismatch")
    if manifest.get("config_signature") != signature:
        raise ValueError(f"Block manifest {mpath} config_signature mismatch")
    if manifest.get("input_hashes") != input_hashes:
        raise ValueError(f"Block manifest {mpath} input_hashes mismatch")
    if manifest.get("scheme") != scheme or manifest.get("seed") != seed:
        raise ValueError(f"Block manifest {mpath} identity mismatch")

    for fold_str, exp_sha in manifest.get("fold_sha256", {}).items():
        fpath = _fold_path(block_dir, int(fold_str))
        if not fpath.exists() or sha256(fpath) != exp_sha:
            raise ValueError(f"Block manifest {mpath} fold {fold_str} SHA-256 mismatch")
    return manifest


def run_block(
    scheme: str,
    seed: int,
    ckpt_root: Path,
    X: np.ndarray,
    y: np.ndarray,
    dev_lids: list[str],
    groups_map: dict[str, np.ndarray],
    splits_df: pd.DataFrame,
    configs: list[dict[str, Any]],
    input_hashes: dict[str, str],
    fit_override: dict[str, Any] | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one (scheme, seed) block across 5 outer folds with checkpoint/resume."""
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"Unknown scheme '{scheme}'")
    if seed not in VALID_SEEDS:
        raise ValueError(f"Unknown seed {seed}")

    signature = configs_signature(configs)
    block_dir = _block_dir(ckpt_root, scheme, seed)
    block_dir.mkdir(parents=True, exist_ok=True)

    folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
    outer_groups = groups_map[SCHEME_GROUP_COL[scheme]]

    fold_payloads: list[dict[str, Any]] = []
    n_resumed = 0

    for fold_num, (train_pos, val_pos) in enumerate(folds):
        fpath = _fold_path(block_dir, fold_num)
        existing = load_fold_checkpoint(
            fpath, scheme, seed, fold_num, signature, input_hashes
        )
        if existing is not None:
            fold_payloads.append(existing)
            n_resumed += 1
            if verbose:
                print(
                    f"  [RESUME] {scheme} s{seed} fold {fold_num}: "
                    f"global={existing['global_winner_config_id']} "
                    f"(inner={existing['global_winner_mean_inner_fold_auroc']:.4f})",
                    flush=True,
                )
            continue

        payload = run_outer_fold(
            X=X,
            y=y,
            train_pos=train_pos,
            val_pos=val_pos,
            outer_groups=outer_groups,
            scheme=scheme,
            seed=seed,
            fold_num=fold_num,
            configs=configs,
            fit_override=fit_override,
        )
        write_fold_checkpoint(block_dir, payload, signature, input_hashes)
        loaded_back = load_fold_checkpoint(
            fpath, scheme, seed, fold_num, signature, input_hashes
        )
        assert loaded_back is not None
        fold_payloads.append(loaded_back)
        if verbose:
            gr = loaded_back["family_results"]["global_selected"]
            print(
                f"  [DONE]   {scheme} s{seed} fold {fold_num}: "
                f"global={loaded_back['global_winner_config_id']} "
                f"(inner={loaded_back['global_winner_mean_inner_fold_auroc']:.4f}) "
                f"platt_auroc={gr['outer_fold_auroc_platt']:.4f} "
                f"({loaded_back['elapsed_seconds']:.1f}s)",
                flush=True,
            )

    # Validate OOF coverage for global_selected across the 5 outer folds
    g_outputs = [
        (
            np.array(fp["family_results"]["global_selected"]["val_probs_platt"], dtype=np.float64),
            np.array(fp["val_pos"], dtype=np.intp),
        )
        for fp in fold_payloads
    ]
    oof_global = assemble_oof(g_outputs, n_dev=len(dev_lids))

    manifest = load_block_manifest(block_dir, scheme, seed, signature, input_hashes)
    if manifest is None:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "scheme": scheme,
            "seed": int(seed),
            "status": "complete",
            "config_signature": signature,
            "input_hashes": dict(input_hashes),
            "n_dev": int(len(dev_lids)),
            "n_resumed_folds": int(n_resumed),
            "planned_inner_fits": int(sum(fp["planned_inner_fits"] for fp in fold_payloads)),
            "completed_inner_fits": int(sum(fp["completed_inner_fits"] for fp in fold_payloads)),
            "planned_outer_fits": int(sum(fp["planned_outer_fits"] for fp in fold_payloads)),
            "completed_outer_fits": int(sum(fp["completed_outer_fits"] for fp in fold_payloads)),
            "failed_fits": int(sum(fp["failed_fits"] for fp in fold_payloads)),
            "global_oof_platt_auroc": float(roc_auc_score(y, oof_global)),
            "fold_sha256": {
                str(fp["fold"]): sha256(_fold_path(block_dir, int(fp["fold"])))
                for fp in fold_payloads
            },
        }
        atomic_write_json(block_dir / BLOCK_MANIFEST_FILE, manifest)
    return manifest, fold_payloads
