"""
src/step910_runner.py
=====================
Selection-aware outer-fold execution, cross-fitted Platt calibration,
threshold selection, training-only AD, and atomic checkpointing for Step 9.10.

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
from sklearn.metrics import roc_auc_score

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
from step910_utils import (
    PRIMARY_TARGET_SENS,
    SCHEMA_VERSION,
    TARGET_SENSITIVITIES,
    compute_threshold_metrics,
    compute_train_only_ad,
    cross_fit_platt,
    select_global_candidate,
    select_threshold_for_sensitivity,
    sha256,
)
from step99_features import RepresentationPreprocessor
from step99_runner import (
    evaluate_candidate_inner,
    get_candidate_configs,
    make_estimator,
)

CHECKPOINT_FILE_FMT = "fold_{n}.json"
BLOCK_MANIFEST_FILE = "block_complete.json"

DEFAULT_RUNTIME_FIT_OVERRIDE: dict[str, dict[str, Any]] = {
    "rf": {"n_jobs": 1},
    "et": {"n_jobs": 1},
    "lgbm": {"n_jobs": 4},
}


def configs_signature(
    configs: list[dict[str, Any]],
    rep_array_hashes: dict[str, str],
) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "configs": configs,
        "rep_array_hashes": rep_array_hashes,
        "target_sensitivities": list(TARGET_SENSITIVITIES),
        "primary_target_sens": PRIMARY_TARGET_SENS,
        "calibration": {
            "method": "cross_fitted_plus_final_platt",
            "logit_clip_eps": LOGIT_CLIP_EPS,
            "max_iter": PLATT_MAX_ITER,
            "tol": PLATT_TOL,
        },
        "selection": "global argmax(mean_inner_fold_auroc) across 36 candidates",
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_outer_fold(
    scheme: str,
    seed: int,
    fold_num: int,
    train_pos: np.ndarray,
    val_pos: np.ndarray,
    outer_groups: np.ndarray,
    dev_lids: list[str],
    y: np.ndarray,
    reps: dict[str, dict[str, Any]],
    fold_candidates: pd.DataFrame,
    configs_by_id: dict[str, dict[str, Any]],
    fit_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one selection-aware outer fold using outer_train only for all decisions."""
    t_fold = time.time()
    verify_outer_group_integrity(
        outer_groups,
        train_pos,
        val_pos,
        label=f"step910 {scheme} s{seed} fold {fold_num}",
    )

    # 1. Select best (representation, family, config_id) strictly from inner scores
    winner = select_global_candidate(fold_candidates)
    rep_name = winner["representation"]
    cid = winner["config_id"]
    w_cfg = configs_by_id[cid]

    X = reps[rep_name]["X"]
    desc_mask = reps[rep_name]["desc_mask"]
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

    eff_override = (
        fit_override if fit_override is not None else DEFAULT_RUNTIME_FIT_OVERRIDE
    )

    # 2. Generate fresh 5-fold inner OOF raw predictions for selected pipeline
    inner_rec = evaluate_candidate_inner(
        X_outer_train=X_outer_train,
        y_outer_train=y_outer_train,
        desc_mask=desc_mask,
        inner_folds=inner_folds,
        cfg=w_cfg,
        fit_override=eff_override,
    )
    inner_oof_raw = inner_rec["inner_oof_probs"]

    # 3. Cross-fitted Platt calibration strictly inside outer_train for threshold selection
    cf_platt = cross_fit_platt(
        inner_oof_raw=inner_oof_raw,
        y_outer_train=y_outer_train,
        inner_folds=inner_folds,
        eps=LOGIT_CLIP_EPS,
    )
    cf_cal_probs = cf_platt["cross_fitted_probs"]

    # 4. Select thresholds for 0.85, 0.90 (primary), 0.95, 0.98 on cross-fitted OOF probs
    thresholds: dict[str, dict[str, Any]] = {}
    for tgt in TARGET_SENSITIVITIES:
        key = f"s{int(round(tgt * 100))}"
        thresholds[key] = select_threshold_for_sensitivity(
            y_outer_train, cf_cal_probs, target_sens=tgt
        )

    # 5. Fit final Platt calibrator on complete selected-pipeline inner OOF probs
    final_cal = fit_platt_calibrator(
        inner_oof_raw, y_outer_train, eps=LOGIT_CLIP_EPS
    )

    # 6. Refit selected pipeline independently on complete outer_train
    outer_prep = RepresentationPreprocessor(desc_mask=desc_mask)
    X_tr_sel = outer_prep.fit_transform(X_outer_train)
    X_va_sel = outer_prep.transform(X_outer_val)
    outer_est = make_estimator(w_cfg, fit_override=eff_override)
    outer_est.fit(X_tr_sel, y_outer_train)

    val_probs_raw = np.asarray(
        outer_est.predict_proba(X_va_sel)[:, 1], dtype=np.float64
    )
    if (
        not np.isfinite(val_probs_raw).all()
        or (val_probs_raw < 0.0).any()
        or (val_probs_raw > 1.0).any()
    ):
        raise ValueError(f"Invalid outer raw probs in {scheme} s{seed} f{fold_num}")
    val_probs_platt = predict_platt(final_cal, val_probs_raw)

    # 7. Training-only applicability-domain similarity (ECFP4 Tanimoto)
    ad_info = compute_train_only_ad(
        X_ecfp4=reps["ecfp4"]["X"],
        train_pos=train_pos,
        val_pos=val_pos,
        dev_lids=dev_lids,
        cutoff_percentile=10.0,
    )

    # 8. Fold-level outer metrics at 0.50 and target thresholds
    fold_metrics_by_op: dict[str, dict[str, Any]] = {
        "thr_050": compute_threshold_metrics(y_outer_val, val_probs_platt, 0.50)
    }
    for key, tinfo in thresholds.items():
        fold_metrics_by_op[f"thr_{key}"] = compute_threshold_metrics(
            y_outer_val, val_probs_platt, tinfo["threshold"]
        )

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
        "reused_candidate_inner_fits": int(len(fold_candidates) * N_INNER_FOLDS),
        "new_inner_fits": int(inner_rec["n_inner_fits"]),
        "new_outer_fits": 1,
        "new_crossfit_platt_fits": int(N_INNER_FOLDS),
        "new_final_platt_fits": 1,
        "failed_fits": 0,
        "winner_representation": rep_name,
        "winner_family": winner["family"],
        "winner_config_id": cid,
        "winner_config_index": int(winner["config_index"]),
        "winner_mean_inner_fold_auroc": float(winner["mean_inner_fold_auroc"]),
        "winner_inner_oof_auroc_recomputed": float(inner_rec["mean_inner_fold_auroc"]),
        "n_features_in": int(outer_prep.n_features_in_),
        "n_features_out": int(outer_prep.n_features_out_),
        "n_const_removed": int(len(outer_prep.const_cols_)),
        "n_dup_removed": int(len(outer_prep.dup_cols_)),
        "n_nonfinite_train": int(outer_prep.n_nonfinite_train_),
        "crossfit_platt_all_converged": bool(cf_platt["all_converged"]),
        "final_platt_coef": float(final_cal.coef),
        "final_platt_intercept": float(final_cal.intercept),
        "final_platt_n_iter": int(final_cal.n_iter),
        "final_platt_converged": bool(final_cal.converged),
        "thresholds": thresholds,
        "outer_fold_auroc_raw": float(roc_auc_score(y_outer_val, val_probs_raw)),
        "outer_fold_auroc_platt": float(roc_auc_score(y_outer_val, val_probs_platt)),
        "fold_metrics_by_op": fold_metrics_by_op,
        "train_ad_cutoff_p10": float(ad_info["train_ad_cutoff_p10"]),
        "train_nn_mean": float(ad_info["train_nn_mean"]),
        "train_nn_median": float(ad_info["train_nn_median"]),
        "elapsed_seconds": round(time.time() - t_fold, 2),
        "train_pos": [int(p) for p in train_pos],
        "val_pos": [int(p) for p in val_pos],
        "inner_oof_raw": [float(v) for v in inner_oof_raw],
        "inner_oof_crossfit_cal": [float(v) for v in cf_cal_probs],
        "val_probs_raw": [float(v) for v in val_probs_raw],
        "val_probs_platt": [float(v) for v in val_probs_platt],
        "val_nn_ltkb_id": ad_info["val_nn_ltkb_id"],
        "val_nn_tanimoto": ad_info["val_nn_tanimoto"],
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
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt checkpoint {path}: invalid JSON ({exc})") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Corrupt checkpoint {path}: expected JSON object")
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("config_signature") != signature
        or payload.get("input_hashes") != input_hashes
        or payload.get("scheme") != scheme
        or payload.get("seed") != seed
        or payload.get("fold") != fold_num
    ):
        raise ValueError(f"Checkpoint {path} metadata/signature mismatch")

    stored_cs = payload.get("checksum")
    computed_cs = _payload_checksum(payload)
    if stored_cs != computed_cs:
        raise ValueError(
            f"Checkpoint {path} checksum mismatch: {stored_cs} != {computed_cs}"
        )
    if payload.get("status") != "complete":
        return None
    n_val = len(payload["val_pos"])
    if (
        n_val == 0
        or len(payload["val_probs_raw"]) != n_val
        or len(payload["val_probs_platt"]) != n_val
        or len(payload["val_nn_tanimoto"]) != n_val
    ):
        raise ValueError(f"Checkpoint {path} array length mismatch")
    return payload


def load_block_manifest(
    block_dir: Path,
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
    scheme: str,
    seed: int,
    ckpt_root: Path,
    dev_lids: list[str],
    y: np.ndarray,
    groups_map: dict[str, np.ndarray],
    splits_df: pd.DataFrame,
    reps: dict[str, dict[str, Any]],
    inner_scores_df: pd.DataFrame,
    configs: list[dict[str, Any]],
    signature: str,
    input_hashes: dict[str, str],
    fit_override: dict[str, Any] | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"Unknown scheme '{scheme}'")
    if seed not in VALID_SEEDS:
        raise ValueError(f"Unknown seed {seed}")

    block_dir = _block_dir(ckpt_root, scheme, seed)
    block_dir.mkdir(parents=True, exist_ok=True)
    folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
    outer_groups = groups_map[SCHEME_GROUP_COL[scheme]]
    configs_by_id = {c["config_id"]: c for c in configs}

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
                    f"  [RESUME] {scheme:<11} s{seed} f{fold_num}: "
                    f"{existing['winner_representation']}+{existing['winner_config_id']} "
                    f"auroc={existing['outer_fold_auroc_platt']:.4f}",
                    flush=True,
                )
            continue

        fold_cands = inner_scores_df[
            (inner_scores_df["scheme"] == scheme)
            & (inner_scores_df["seed"] == seed)
            & (inner_scores_df["fold"] == fold_num)
        ]
        payload = run_outer_fold(
            scheme=scheme,
            seed=seed,
            fold_num=fold_num,
            train_pos=train_pos,
            val_pos=val_pos,
            outer_groups=outer_groups,
            dev_lids=dev_lids,
            y=y,
            reps=reps,
            fold_candidates=fold_cands,
            configs_by_id=configs_by_id,
            fit_override=fit_override,
        )
        write_fold_checkpoint(block_dir, payload, signature, input_hashes)
        loaded_back = load_fold_checkpoint(
            fpath, scheme, seed, fold_num, signature, input_hashes
        )
        assert loaded_back is not None
        fold_payloads.append(loaded_back)
        if verbose:
            s90 = loaded_back["thresholds"]["s90"]["threshold"]
            m90 = loaded_back["fold_metrics_by_op"]["thr_s90"]
            print(
                f"  [DONE]   {scheme:<11} s{seed} f{fold_num}: "
                f"{loaded_back['winner_representation']}+{loaded_back['winner_config_id']} "
                f"auroc={loaded_back['outer_fold_auroc_platt']:.4f} "
                f"thr90={s90:.3f}(sens={m90['sensitivity']:.3f},spec={m90['specificity']:.3f}) "
                f"({loaded_back['elapsed_seconds']:.1f}s)",
                flush=True,
            )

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
            "reused_candidate_inner_fits": int(
                sum(fp["reused_candidate_inner_fits"] for fp in fold_payloads)
            ),
            "new_inner_fits": int(sum(fp["new_inner_fits"] for fp in fold_payloads)),
            "new_outer_fits": int(sum(fp["new_outer_fits"] for fp in fold_payloads)),
            "new_crossfit_platt_fits": int(
                sum(fp["new_crossfit_platt_fits"] for fp in fold_payloads)
            ),
            "new_final_platt_fits": int(
                sum(fp["new_final_platt_fits"] for fp in fold_payloads)
            ),
            "failed_fits": int(sum(fp["failed_fits"] for fp in fold_payloads)),
            "fold_sha256": {
                str(fp["fold"]): sha256(_fold_path(block_dir, int(fp["fold"])))
                for fp in fold_payloads
            },
        }
        atomic_write_json(block_dir / BLOCK_MANIFEST_FILE, manifest)
    return manifest, fold_payloads
