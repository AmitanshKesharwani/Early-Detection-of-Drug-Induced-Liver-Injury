"""
src/step99_runner.py
====================
Nested evaluation, inner-only within-family selection, leakage-safe Platt
calibration, and atomic checkpointing engine for Step 9.9.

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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_utils import (
    LOGIT_CLIP_EPS,
    N_INNER_FOLDS,
    PLATT_MAX_ITER,
    PLATT_TOL,
    SCHEME_GROUP_COL,
    build_inner_folds,
    fit_platt_calibrator,
    inner_seed_for,
    predict_platt,
    verify_outer_group_integrity,
)
from pipeline_data import VALID_SCHEMES, VALID_SEEDS, get_fold_indices
from pipeline_model import LGBM_PARAMS, assemble_oof, make_lgbm
from step99_features import RepresentationPreprocessor

SCHEMA_VERSION = "9.9.0"
RANDOM_SEED = 42
CHECKPOINT_FILE_FMT = "fold_{n}.json"
BLOCK_MANIFEST_FILE = "block_complete.json"

FAMILY_ORDER: tuple[str, ...] = ("lgbm", "rf", "et")

APPROVED_LGBM_BASE: dict[str, Any] = {
    "boosting_type": "gbdt",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "class_weight": None,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}

STEP99_CONFIGS: tuple[dict[str, Any], ...] = (
    # LightGBM (2 configs: incumbent anchor + shallow regularized)
    {
        "config_id": "LGBM_0",
        "family": "lgbm",
        "family_rank": 0,
        "config_index": 0,
        "rationale": "Exact Step 9.2/9.6.5 fixed LightGBM incumbent (LGBM_PARAMS)",
        "params": dict(APPROVED_LGBM_BASE),
    },
    {
        "config_id": "LGBM_1",
        "family": "lgbm",
        "family_rank": 0,
        "config_index": 1,
        "rationale": "Shallow regularized LightGBM (depth=4, leaves=15, 300 trees, colsample=0.4, L2=10)",
        "params": {
            **APPROVED_LGBM_BASE,
            "max_depth": 4,
            "num_leaves": 15,
            "min_child_samples": 20,
            "n_estimators": 300,
            "colsample_bytree": 0.4,
            "reg_alpha": 0.5,
            "reg_lambda": 10.0,
        },
    },
    # Random Forest (2 configs: unweighted sqrt vs balanced sqrt)
    {
        "config_id": "RF_0",
        "family": "rf",
        "family_rank": 1,
        "config_index": 0,
        "rationale": "Step 9.8 RF_0: 500 trees, sqrt features, min_samples_leaf=2, unweighted",
        "params": {
            "n_estimators": 500,
            "max_features": "sqrt",
            "min_samples_leaf": 2,
            "class_weight": None,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    {
        "config_id": "RF_1",
        "family": "rf",
        "family_rank": 1,
        "config_index": 1,
        "rationale": "Step 9.8 RF_2: 500 trees, sqrt features, min_samples_leaf=3, balanced",
        "params": {
            "n_estimators": 500,
            "max_features": "sqrt",
            "min_samples_leaf": 3,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    # Extra Trees (2 configs: unweighted sqrt vs balanced sqrt)
    {
        "config_id": "ET_0",
        "family": "et",
        "family_rank": 2,
        "config_index": 0,
        "rationale": "Step 9.8 ET_0: 500 extra trees, sqrt features, min_samples_leaf=2, unweighted",
        "params": {
            "n_estimators": 500,
            "max_features": "sqrt",
            "min_samples_leaf": 2,
            "class_weight": None,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    {
        "config_id": "ET_1",
        "family": "et",
        "family_rank": 2,
        "config_index": 1,
        "rationale": "Step 9.8 ET_2: 500 extra trees, sqrt features, min_samples_leaf=3, balanced",
        "params": {
            "n_estimators": 500,
            "max_features": "sqrt",
            "min_samples_leaf": 3,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_base_lgbm_params() -> None:
    for key, val in APPROVED_LGBM_BASE.items():
        if LGBM_PARAMS.get(key) != val:
            raise RuntimeError(
                f"LGBM_PARAMS['{key}'] = {LGBM_PARAMS.get(key)!r} != approved {val!r}"
            )


def get_candidate_configs() -> list[dict[str, Any]]:
    cfgs = [{**c, "params": dict(c["params"])} for c in STEP99_CONFIGS]
    for c in cfgs:
        validate_step99_config(c)
    return cfgs


def validate_step99_config(cfg: dict[str, Any]) -> None:
    required = {"config_id", "family", "family_rank", "config_index", "rationale", "params"}
    missing = required - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")
    if cfg["family"] not in FAMILY_ORDER:
        raise ValueError(f"Unknown family: {cfg['family']!r}")
    if cfg["config_id"] == "LGBM_0" and cfg["params"] != LGBM_PARAMS:
        raise ValueError("LGBM_0 params must match pipeline_model.LGBM_PARAMS exactly")


def make_estimator(
    cfg: dict[str, Any], fit_override: dict[str, Any] | None = None
) -> Any:
    fam = cfg["family"]
    params = dict(cfg["params"])
    if fit_override and fam in fit_override:
        params.update(fit_override[fam])
    if fam == "lgbm":
        if params == LGBM_PARAMS:
            return make_lgbm()
        return make_lgbm(params)
    if fam == "rf":
        return RandomForestClassifier(**params)
    if fam == "et":
        return ExtraTreesClassifier(**params)
    raise ValueError(f"Unsupported family: {fam!r}")


def verify_models_compatibility(configs: list[dict[str, Any]] | None = None) -> None:
    verify_base_lgbm_params()
    cfgs = configs if configs is not None else get_candidate_configs()
    for cfg in cfgs:
        est = make_estimator(cfg)
        got = est.get_params()
        for k, v in cfg["params"].items():
            if got.get(k) != v:
                raise RuntimeError(
                    f"{cfg['config_id']} param '{k}' mismatch: {got.get(k)!r} != {v!r}"
                )


def configs_signature(
    rep_name: str, rep_array_sha256: str, configs: list[dict[str, Any]]
) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "representation": rep_name,
        "rep_array_sha256": rep_array_sha256,
        "configs": configs,
        "base_lgbm": APPROVED_LGBM_BASE,
        "calibration": {
            "method": "platt_logit",
            "logit_clip_eps": LOGIT_CLIP_EPS,
            "max_iter": PLATT_MAX_ITER,
            "tol": PLATT_TOL,
        },
        "selection": "argmax(mean_inner_fold_auroc)",
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def select_winner(candidate_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select winner by pure argmax(mean_inner_fold_auroc), tie-break lowest config_index."""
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


def evaluate_candidate_inner(
    X_outer_train: np.ndarray,
    y_outer_train: np.ndarray,
    desc_mask: np.ndarray,
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    cfg: dict[str, Any],
    fit_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_train = len(y_outer_train)
    oof_outputs: list[tuple[np.ndarray, np.ndarray]] = []
    inner_fold_aurocs: list[float] = []
    n_features_out_list: list[int] = []
    n_inner_fits = 0

    for itr, iva in inner_folds:
        prep = RepresentationPreprocessor(desc_mask=desc_mask)
        X_tr_sel = prep.fit_transform(X_outer_train[itr])
        X_va_sel = prep.transform(X_outer_train[iva])

        est = make_estimator(cfg, fit_override=fit_override)
        est.fit(X_tr_sel, y_outer_train[itr])
        probs = np.asarray(est.predict_proba(X_va_sel)[:, 1], dtype=np.float64)
        if not np.isfinite(probs).all() or (probs < 0.0).any() or (probs > 1.0).any():
            raise ValueError(f"Invalid inner probabilities for {cfg['config_id']}")

        oof_outputs.append((probs, iva))
        inner_fold_aurocs.append(float(roc_auc_score(y_outer_train[iva], probs)))
        n_features_out_list.append(int(prep.n_features_out_))
        n_inner_fits += 1

    inner_oof = assemble_oof(oof_outputs, n_dev=n_train)
    mean_fold_auroc = float(np.mean(inner_fold_aurocs))
    pooled_auroc = float(roc_auc_score(y_outer_train, inner_oof))
    pooled_auprc = float(average_precision_score(y_outer_train, inner_oof))
    pooled_brier = float(brier_score_loss(y_outer_train, inner_oof))

    return {
        "config_id": cfg["config_id"],
        "family": cfg["family"],
        "family_rank": int(cfg["family_rank"]),
        "config_index": int(cfg["config_index"]),
        "inner_fold_aurocs": inner_fold_aurocs,
        "mean_inner_fold_auroc": mean_fold_auroc,
        "inner_pooled_auroc": pooled_auroc,
        "inner_pooled_auprc": pooled_auprc,
        "inner_pooled_brier": pooled_brier,
        "auroc_discrepancy": float(pooled_auroc - mean_fold_auroc),
        "inner_n_features_out_min": int(min(n_features_out_list)),
        "inner_n_features_out_max": int(max(n_features_out_list)),
        "n_inner_fits": int(n_inner_fits),
        "inner_oof_probs": inner_oof,
    }


def run_outer_fold(
    rep_name: str,
    X: np.ndarray,
    desc_mask: np.ndarray,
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
    """Execute one outer fold for one representation across all 3 families."""
    t_fold = time.time()
    verify_outer_group_integrity(
        outer_groups,
        train_pos,
        val_pos,
        label=f"{rep_name} {scheme} s{seed} fold {fold_num}",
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
            desc_mask=desc_mask,
            inner_folds=inner_folds,
            cfg=cfg,
            fit_override=fit_override,
        )
        candidate_records.append(rec)
        n_inner_fits += int(rec["n_inner_fits"])

    present_families = [
        f for f in FAMILY_ORDER if any(r["family"] == f for r in candidate_records)
    ]
    family_winners: dict[str, dict[str, Any]] = {}
    for fam in present_families:
        fam_recs = [r for r in candidate_records if r["family"] == fam]
        family_winners[fam] = select_winner(fam_recs)

    # Outer preprocessor fitted once on outer_train only (deterministic, label-blind)
    outer_prep = RepresentationPreprocessor(desc_mask=desc_mask)
    X_tr_sel = outer_prep.fit_transform(X_outer_train)
    X_va_sel = outer_prep.transform(X_outer_val)

    family_results: dict[str, dict[str, Any]] = {}
    n_outer_fits = 0
    for fam, w_rec in family_winners.items():
        cid = w_rec["config_id"]
        w_cfg = cfg_by_id[cid]

        cal = fit_platt_calibrator(
            w_rec["inner_oof_probs"], y_outer_train, eps=LOGIT_CLIP_EPS
        )
        outer_est = make_estimator(w_cfg, fit_override=fit_override)
        outer_est.fit(X_tr_sel, y_outer_train)
        n_outer_fits += 1

        val_probs_raw = np.asarray(
            outer_est.predict_proba(X_va_sel)[:, 1], dtype=np.float64
        )
        if (
            not np.isfinite(val_probs_raw).all()
            or (val_probs_raw < 0.0).any()
            or (val_probs_raw > 1.0).any()
        ):
            raise ValueError(f"Invalid outer probs in {rep_name} {scheme} s{seed} f{fold_num}")
        val_probs_platt = predict_platt(cal, val_probs_raw)

        family_results[fam] = {
            "family": fam,
            "winner_config_id": cid,
            "winner_config_index": int(w_rec["config_index"]),
            "n_features_in": int(outer_prep.n_features_in_),
            "n_features_out": int(outer_prep.n_features_out_),
            "n_const_removed": int(len(outer_prep.const_cols_)),
            "n_dup_removed": int(len(outer_prep.dup_cols_)),
            "n_nonfinite_train": int(outer_prep.n_nonfinite_train_),
            "winner_mean_inner_fold_auroc": float(w_rec["mean_inner_fold_auroc"]),
            "winner_inner_pooled_auroc": float(w_rec["inner_pooled_auroc"]),
            "winner_inner_pooled_brier": float(w_rec["inner_pooled_brier"]),
            "platt_coef": float(cal.coef),
            "platt_intercept": float(cal.intercept),
            "platt_n_iter": int(cal.n_iter),
            "platt_converged": bool(cal.converged),
            "outer_fold_auroc_raw": float(roc_auc_score(y_outer_val, val_probs_raw)),
            "outer_fold_auroc_platt": float(roc_auc_score(y_outer_val, val_probs_platt)),
            "val_probs_raw": [float(v) for v in val_probs_raw],
            "val_probs_platt": [float(v) for v in val_probs_platt],
        }

    inner_summary = []
    for rec in candidate_records:
        cid = rec["config_id"]
        fam = rec["family"]
        row = {k: v for k, v in rec.items() if k != "inner_oof_probs"}
        row["is_family_winner"] = bool(cid == family_winners[fam]["config_id"])
        inner_summary.append(row)

    return {
        "schema_version": SCHEMA_VERSION,
        "representation": rep_name,
        "scheme": scheme,
        "seed": int(seed),
        "fold": int(fold_num),
        "status": "complete",
        "inner_seed": int(iseed),
        "group_col": SCHEME_GROUP_COL[scheme],
        "n_outer_train": int(len(train_pos)),
        "n_outer_val": int(len(val_pos)),
        "n_inner_groups": int(np.unique(groups_train).size),
        "planned_inner_fits": int(len(configs) * N_INNER_FOLDS),
        "completed_inner_fits": int(n_inner_fits),
        "planned_outer_fits": int(len(present_families)),
        "completed_outer_fits": int(n_outer_fits),
        "failed_fits": 0,
        "elapsed_seconds": round(time.time() - t_fold, 2),
        "val_pos": [int(p) for p in val_pos],
        "family_results": family_results,
        "inner_candidates": inner_summary,
    }


# ---------------------------------------------------------------------------
# Atomic checkpoints & validation
# ---------------------------------------------------------------------------
def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _block_dir(ckpt_root: Path, rep_name: str, scheme: str, seed: int) -> Path:
    return ckpt_root / f"rep_{rep_name}" / f"block_{scheme}_s{seed}"


def _fold_path(block_dir: Path, fold_num: int) -> Path:
    return block_dir / CHECKPOINT_FILE_FMT.format(n=fold_num)


def write_fold_checkpoint(
    block_dir: Path,
    payload: dict[str, Any],
    signature: str,
    input_hashes: dict[str, str],
) -> Path:
    full = dict(payload)
    full["config_signature"] = signature
    full["input_hashes"] = dict(input_hashes)
    full["checksum"] = _payload_checksum(full)
    path = _fold_path(block_dir, int(full["fold"]))
    atomic_write_json(path, full)
    return path


def load_fold_checkpoint(
    path: Path,
    rep_name: str,
    scheme: str,
    seed: int,
    fold_num: int,
    signature: str,
    input_hashes: dict[str, str],
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt checkpoint {path}: invalid JSON ({exc})") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Corrupt checkpoint {path}: expected JSON object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Checkpoint {path} schema mismatch")
    if payload.get("config_signature") != signature:
        raise ValueError(f"Checkpoint {path} config_signature mismatch")
    if payload.get("input_hashes") != input_hashes:
        raise ValueError(f"Checkpoint {path} input_hashes mismatch")
    if (
        payload.get("representation") != rep_name
        or payload.get("scheme") != scheme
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
    for fam, fres in payload.get("family_results", {}).items():
        if len(fres["val_probs_raw"]) != n_val or len(fres["val_probs_platt"]) != n_val:
            raise ValueError(f"Checkpoint {path} length mismatch for {fam}")
    return payload


def load_block_manifest(
    block_dir: Path,
    rep_name: str,
    scheme: str,
    seed: int,
    signature: str,
    input_hashes: dict[str, str],
) -> dict[str, Any] | None:
    mpath = block_dir / BLOCK_MANIFEST_FILE
    if not mpath.exists():
        return None
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt block manifest {mpath}: {exc}") from exc

    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("config_signature") != signature
        or manifest.get("input_hashes") != input_hashes
        or manifest.get("representation") != rep_name
        or manifest.get("scheme") != scheme
        or manifest.get("seed") != seed
    ):
        raise ValueError(f"Block manifest {mpath} metadata mismatch")
    for fold_str, exp_sha in manifest.get("fold_sha256", {}).items():
        fpath = _fold_path(block_dir, int(fold_str))
        if not fpath.exists() or sha256(fpath) != exp_sha:
            raise ValueError(f"Block manifest {mpath} fold {fold_str} SHA-256 mismatch")
    return manifest


def run_block(
    rep_name: str,
    rep_array_sha256: str,
    scheme: str,
    seed: int,
    ckpt_root: Path,
    X: np.ndarray,
    desc_mask: np.ndarray,
    y: np.ndarray,
    dev_lids: list[str],
    groups_map: dict[str, np.ndarray],
    splits_df: pd.DataFrame,
    configs: list[dict[str, Any]],
    input_hashes: dict[str, str],
    fit_override: dict[str, Any] | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"Unknown scheme '{scheme}'")
    if seed not in VALID_SEEDS:
        raise ValueError(f"Unknown seed {seed}")

    signature = configs_signature(rep_name, rep_array_sha256, configs)
    block_dir = _block_dir(ckpt_root, rep_name, scheme, seed)
    block_dir.mkdir(parents=True, exist_ok=True)

    folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
    outer_groups = groups_map[SCHEME_GROUP_COL[scheme]]

    fold_payloads: list[dict[str, Any]] = []
    n_resumed = 0

    for fold_num, (train_pos, val_pos) in enumerate(folds):
        fpath = _fold_path(block_dir, fold_num)
        existing = load_fold_checkpoint(
            fpath, rep_name, scheme, seed, fold_num, signature, input_hashes
        )
        if existing is not None:
            fold_payloads.append(existing)
            n_resumed += 1
            if verbose:
                et_au = existing["family_results"]["et"]["outer_fold_auroc_platt"]
                print(
                    f"  [RESUME] {rep_name:<11} {scheme:<11} s{seed} f{fold_num}: et_platt={et_au:.4f}",
                    flush=True,
                )
            continue

        payload = run_outer_fold(
            rep_name=rep_name,
            X=X,
            desc_mask=desc_mask,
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
            fpath, rep_name, scheme, seed, fold_num, signature, input_hashes
        )
        assert loaded_back is not None
        fold_payloads.append(loaded_back)
        if verbose:
            lg_au = loaded_back["family_results"]["lgbm"]["outer_fold_auroc_platt"]
            rf_au = loaded_back["family_results"]["rf"]["outer_fold_auroc_platt"]
            et_au = loaded_back["family_results"]["et"]["outer_fold_auroc_platt"]
            print(
                f"  [DONE]   {rep_name:<11} {scheme:<11} s{seed} f{fold_num}: "
                f"lgbm={lg_au:.4f} rf={rf_au:.4f} et={et_au:.4f} "
                f"({loaded_back['elapsed_seconds']:.1f}s)",
                flush=True,
            )

    manifest = load_block_manifest(
        block_dir, rep_name, scheme, seed, signature, input_hashes
    )
    if manifest is None:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "representation": rep_name,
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
            "fold_sha256": {
                str(fp["fold"]): sha256(_fold_path(block_dir, int(fp["fold"])))
                for fp in fold_payloads
            },
        }
        atomic_write_json(block_dir / BLOCK_MANIFEST_FILE, manifest)
    return manifest, fold_payloads
