"""
src/step910_utils.py
====================
Selection-aware nested validation, cross-fitted Platt calibration,
constrained threshold optimization, and training-only applicability-domain
utilities for Step 9.10.

Notes
-----
- Importing this module performs NO model fitting and NO file writes.
- All threshold, calibration, and applicability-domain parameters are derived
  exclusively from outer-training data.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_utils import (
    LOGIT_CLIP_EPS,
    N_INNER_FOLDS,
    fit_platt_calibrator,
    predict_platt,
)
from pipeline_data import N_DEV, VALID_SCHEMES, VALID_SEEDS
from pipeline_model import assemble_oof
from step99_features import REPRESENTATION_ORDER
from step99_runner import FAMILY_ORDER

SCHEMA_VERSION = "9.10.0"
PRIMARY_TARGET_SENS = 0.90
TARGET_SENSITIVITIES: tuple[float, ...] = (0.85, 0.90, 0.95, 0.98)

REP_RANK: dict[str, int] = {r: i for i, r in enumerate(REPRESENTATION_ORDER)}
FAM_RANK: dict[str, int] = {f: i for i, f in enumerate(FAMILY_ORDER)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_step99_reuse(
    step99_dir: Path,
    input_hashes_expected: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate Step 9.9 manifest, hashes, versions, and inner_config_scores.csv."""
    rc_path = step99_dir / "run_config.json"
    feat_man_path = step99_dir / "features" / "features_manifest.json"
    inner_path = step99_dir / "inner_config_scores.csv"
    for p in (rc_path, feat_man_path, inner_path):
        if not p.exists():
            raise FileNotFoundError(f"Required Step 9.9 artifact missing: {p}")

    rc = json.loads(rc_path.read_text(encoding="utf-8"))
    if rc.get("step") != "9.9" or rc.get("status") != "complete":
        raise ValueError("Step 9.9 run_config.json is not complete")

    if sha256(inner_path) != rc["output_sha256"]["inner_config_scores.csv"]:
        raise ValueError("Step 9.9 inner_config_scores.csv SHA-256 mismatch")
    if sha256(feat_man_path) != rc["output_sha256"]["features/features_manifest.json"]:
        raise ValueError("Step 9.9 features_manifest.json SHA-256 mismatch")

    for k in ("splits.csv", "parents_final.csv", "features_rdkit_path.csv"):
        if rc["input_sha256"].get(k) != input_hashes_expected.get(k):
            raise ValueError(f"Step 9.9 input_sha256 mismatch for {k}")

    # Verify software versions match current runtime
    import lightgbm
    import rdkit
    import scipy
    import sklearn

    v = rc["versions"]
    if (
        v.get("python") != sys.version.split()[0]
        or v.get("lightgbm") != lightgbm.__version__
        or v.get("sklearn") != sklearn.__version__
        or v.get("rdkit") != rdkit.__version__
        or v.get("scipy") != scipy.__version__
    ):
        raise ValueError("Runtime package version mismatch against Step 9.9")

    inner_df = pd.read_csv(inner_path)
    expected_rows = len(REPRESENTATION_ORDER) * len(VALID_SCHEMES) * len(VALID_SEEDS) * 5 * 6
    if len(inner_df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows in step99 inner_config_scores.csv, got {len(inner_df)}"
        )
    if inner_df["mean_inner_fold_auroc"].isna().any():
        raise ValueError("NaN found in step99 mean_inner_fold_auroc")

    return inner_df, rc


def select_global_candidate(fold_candidates: pd.DataFrame) -> dict[str, Any]:
    """Select best (representation, family, config_id) by pure argmax(mean_inner_fold_auroc).

    Deterministic exact-tie breaking: lowest (rep_rank, family_rank, config_index).
    """
    if len(fold_candidates) == 0:
        raise ValueError("Empty fold_candidates")
    best_row: dict[str, Any] | None = None
    best_key: tuple[float, int, int, int] | None = None
    for _, row in fold_candidates.iterrows():
        score = float(row["mean_inner_fold_auroc"])
        if not np.isfinite(score):
            raise ValueError(f"Non-finite mean_inner_fold_auroc in {row.to_dict()}")
        key = (
            score,
            -REP_RANK[str(row["representation"])],
            -FAM_RANK[str(row["family"])],
            -int(row["config_index"]),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_row = {
                "representation": str(row["representation"]),
                "family": str(row["family"]),
                "config_id": str(row["config_id"]),
                "config_index": int(row["config_index"]),
                "mean_inner_fold_auroc": score,
                "inner_pooled_auroc": float(row["inner_pooled_auroc"]),
            }
    assert best_row is not None
    return best_row


def cross_fit_platt(
    inner_oof_raw: np.ndarray,
    y_outer_train: np.ndarray,
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    eps: float = LOGIT_CLIP_EPS,
) -> dict[str, Any]:
    """Produce leakage-safe cross-fitted calibrated probabilities inside outer_train."""
    if len(inner_folds) != N_INNER_FOLDS:
        raise ValueError(f"Expected {N_INNER_FOLDS} inner folds, got {len(inner_folds)}")
    n_train = len(y_outer_train)
    cf_outputs: list[tuple[np.ndarray, np.ndarray]] = []
    coefs: list[float] = []
    intercepts: list[float] = []
    converged_flags: list[bool] = []

    for itr, iva in inner_folds:
        cal = fit_platt_calibrator(inner_oof_raw[itr], y_outer_train[itr], eps=eps)
        p_va = predict_platt(cal, inner_oof_raw[iva])
        cf_outputs.append((p_va, iva))
        coefs.append(float(cal.coef))
        intercepts.append(float(cal.intercept))
        converged_flags.append(bool(cal.converged))

    cf_probs = assemble_oof(cf_outputs, n_dev=n_train)
    return {
        "cross_fitted_probs": cf_probs,
        "coefs": coefs,
        "intercepts": intercepts,
        "all_converged": all(converged_flags),
    }


def select_threshold_for_sensitivity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_sens: float,
) -> dict[str, Any]:
    """Select threshold maximizing specificity subject to sensitivity >= target_sens.

    Tie-breaking: highest threshold among candidates achieving identical max specificity.
    Prediction rule: y_pred = (y_prob >= threshold).
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and y_prob must be non-empty 1-D arrays of equal length")
    if not np.isfinite(p).all():
        raise ValueError("Non-finite probabilities passed to threshold selection")

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both positive and negative samples for threshold selection")

    # Candidate thresholds: 0.0 plus all unique probability values
    candidates = np.unique(np.concatenate(([0.0], p)))
    best_thr: float | None = None
    best_spec = -1.0
    best_sens = -1.0
    target_met = False

    # Iterate descending so equal specificity keeps the highest threshold cleanly
    for thr in candidates[::-1]:
        pred = p >= thr
        tp = int(np.sum(pred & (y == 1)))
        tn = int(np.sum((~pred) & (y == 0)))
        sens = tp / n_pos
        spec = tn / n_neg
        if sens + 1e-12 >= target_sens:
            target_met = True
            if spec > best_spec + 1e-12:
                best_spec = spec
                best_sens = sens
                best_thr = float(thr)

    if best_thr is None:
        # Fallback only if even thr=0.0 could not meet target (mathematically unreachable)
        best_thr = 0.0
        best_sens = 1.0
        best_spec = 0.0

    return {
        "target_sensitivity": float(target_sens),
        "threshold": float(best_thr),
        "train_achieved_sensitivity": float(best_sens),
        "train_achieved_specificity": float(best_spec),
        "target_met": bool(target_met),
    }


def compute_threshold_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute confusion counts and classification metrics at a given threshold."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pred = (p >= float(threshold)).astype(np.int64)

    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    n_tot = len(y)

    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    acc = (tp + tn) / n_tot if n_tot > 0 else float("nan")
    mcc = (
        float(matthews_corrcoef(y, pred))
        if np.unique(pred).size > 1 and np.unique(y).size > 1
        else 0.0
    )
    bal_acc = float(balanced_accuracy_score(y, pred))

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n_total": n_tot,
        "accuracy": float(acc),
        "precision": float(prec),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "f1": float(f1),
        "npv": float(npv),
        "mcc": float(mcc),
        "balanced_accuracy": float(bal_acc),
    }


def compute_train_only_ad(
    X_ecfp4: np.ndarray,
    train_pos: np.ndarray,
    val_pos: np.ndarray,
    dev_lids: list[str],
    cutoff_percentile: float = 10.0,
) -> dict[str, Any]:
    """Compute nearest-neighbor ECFP4 Tanimoto similarity using outer_train ONLY."""
    X_bin = (np.asarray(X_ecfp4) > 0).astype(np.float64)
    X_tr = X_bin[train_pos]
    X_va = X_bin[val_pos]

    tr_counts = X_tr.sum(axis=1)
    va_counts = X_va.sum(axis=1)

    # Validation vs training similarity: |A & B| / (|A| + |B| - |A & B|)
    inter_vt = X_va @ X_tr.T
    union_vt = va_counts[:, None] + tr_counts[None, :] - inter_vt
    sim_vt = np.where(union_vt > 0.0, inter_vt / np.maximum(union_vt, 1e-12), 0.0)

    nn_idx = np.argmax(sim_vt, axis=1)
    nn_sim = sim_vt[np.arange(len(val_pos)), nn_idx]
    nn_lids = [dev_lids[int(train_pos[j])] for j in nn_idx]

    # Training-only leave-one-out nearest-neighbor distribution for AD cutoff
    inter_tt = X_tr @ X_tr.T
    union_tt = tr_counts[:, None] + tr_counts[None, :] - inter_tt
    sim_tt = np.where(union_tt > 0.0, inter_tt / np.maximum(union_tt, 1e-12), 0.0)
    np.fill_diagonal(sim_tt, -1.0)
    tr_nn_sim = sim_tt.max(axis=1)
    ad_cutoff = float(np.percentile(tr_nn_sim, cutoff_percentile))

    return {
        "val_nn_ltkb_id": nn_lids,
        "val_nn_tanimoto": [float(s) for s in nn_sim],
        "train_ad_cutoff_p10": ad_cutoff,
        "train_nn_mean": float(np.mean(tr_nn_sim)),
        "train_nn_median": float(np.median(tr_nn_sim)),
    }
