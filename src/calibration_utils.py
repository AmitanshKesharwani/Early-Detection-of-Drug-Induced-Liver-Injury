"""
src/calibration_utils.py
========================
Leakage-safe probability calibration utilities for Step 9.6.5 (E12).

Functions
---------
stable_logit(probs, eps=LOGIT_CLIP_EPS)
    Numerically stable logit transformation after clipping probabilities to
    [eps, 1 - eps].

inner_seed_for(scheme, outer_seed, outer_fold)
    Deterministic RNG seed for inner StratifiedGroupKFold construction.

load_dev_group_map(dev_lids)
    Load g_fp, g_scaffold, g_cluster aligned to development ltkb_ids only.

build_inner_folds(groups, y, inner_seed, n_splits=5)
    Construct 5 stratified group folds inside an outer training partition and
    verify group non-overlap and binary class coverage.

generate_inner_oof(X_train, y_train, groups_train, inner_seed, ...)
    Fit fresh TrainFitColumnSelector + approved E12 LightGBM inside each
    inner training fold and assemble one inner OOF probability per outer-training
    drug.

fit_platt_calibrator(inner_oof_probs, y_train, eps=LOGIT_CLIP_EPS)
predict_platt(calibrator, probs)
    Unregularized logistic regression (C=inf, L-BFGS) on stable logit of inner
    OOF probabilities, with explicit convergence and finiteness checks.

fit_isotonic_calibrator(inner_oof_probs, y_train)
predict_isotonic(calibrator, probs)
    Isotonic regression (out_of_bounds='clip') fitted on inner OOF probabilities.

compute_calibration_slope_intercept(y_true, y_prob, eps=LOGIT_CLIP_EPS)
    Logistic regression of y_true on stable logit(y_prob) as an evaluation
    diagnostic (ideal: intercept=0, slope=1).

compute_ece_and_bins(y_true, y_prob, n_bins=ECE_N_BINS)
    10-bin equal-width expected calibration error and per-bin summary records
    for all 10 bins (including sparse/empty bins).

compute_full_metrics(y_true, y_prob, threshold=0.5, ...)
    Combined calibration and threshold-0.5 classification metrics plus confusion
    matrix counts.

Notes
-----
- Importing this module performs NO model fitting and NO file writes.
- Locked-test and temporal-holdout records are never loaded here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from pipeline_data import VALID_SCHEMES, load_splits
from pipeline_model import (
    CLASSIFICATION_THRESHOLD,
    LGBM_PARAMS,
    assemble_oof,
    make_lgbm,
)
from pipeline_preprocessing import TrainFitColumnSelector

LOGIT_CLIP_EPS: float = 1e-6
LOGLOSS_CLIP_EPS: float = 1e-15
ECE_N_BINS: int = 10
N_INNER_FOLDS: int = 5
PLATT_MAX_ITER: int = 1000
PLATT_TOL: float = 1e-8

SCHEME_GROUP_COL: dict[str, str] = {
    "cv_random": "g_fp",
    "cv_scaffold": "g_scaffold",
    "cv_cluster": "g_cluster",
}

_SCHEME_SEED_CODE: dict[str, int] = {
    "cv_random": 1,
    "cv_scaffold": 2,
    "cv_cluster": 3,
}


@dataclass(frozen=True)
class PlattCalibrator:
    """Fitted Platt (logistic sigmoid on logit) calibrator."""

    estimator: LogisticRegression
    eps: float
    coef: float
    intercept: float
    n_iter: int
    converged: bool
    n_samples: int


@dataclass(frozen=True)
class IsotonicCalibrator:
    """Fitted isotonic regression calibrator."""

    estimator: IsotonicRegression
    n_thresholds: int
    x_min: float
    x_max: float
    n_samples: int


def _validate_probs(probs: np.ndarray, name: str = "probs") -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if len(arr) == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in {name}")
    if (arr < 0.0).any() or (arr > 1.0).any():
        raise ValueError(
            f"{name} outside [0, 1]: min={arr.min():.6g}, max={arr.max():.6g}"
        )
    return arr


def _validate_binary_y(y: np.ndarray, n_expected: int, name: str = "y") -> np.ndarray:
    arr = np.asarray(y)
    if arr.shape != (n_expected,):
        raise ValueError(f"{name} shape {arr.shape} != ({n_expected},)")
    if np.isnan(arr).any():
        raise ValueError(f"NaN values in {name}")
    arr_int = arr.astype(int)
    if not np.array_equal(arr, arr_int):
        raise ValueError(f"{name} contains non-integer values")
    classes = set(arr_int.tolist())
    if classes != {0, 1}:
        raise ValueError(f"{name} must contain both classes {{0, 1}}, got {classes}")
    return arr_int


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else float("nan")


def stable_logit(probs: np.ndarray, eps: float = LOGIT_CLIP_EPS) -> np.ndarray:
    """Clip probabilities to [eps, 1 - eps] and return log(p / (1 - p))."""
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must lie in (0, 0.5), got {eps}")
    arr = _validate_probs(probs, "probs")
    clipped = np.clip(arr, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped))
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits produced")
    return logits


def inner_seed_for(scheme: str, outer_seed: int, outer_fold: int) -> int:
    """Deterministic inner-CV RNG seed per (scheme, outer_seed, outer_fold)."""
    if scheme not in _SCHEME_SEED_CODE:
        raise ValueError(f"Unknown scheme '{scheme}', expected {VALID_SCHEMES}")
    code = _SCHEME_SEED_CODE[scheme]
    return int((code * 100000 + int(outer_seed) * 100 + int(outer_fold)) % (2**31))


def load_dev_group_map(dev_lids: list[str]) -> dict[str, np.ndarray]:
    """Load g_fp, g_scaffold, g_cluster for development ltkb_ids only."""
    sp = load_splits()
    dev = sp[sp["role"] == "dev"].copy()
    if dev["ltkb_id"].duplicated().any():
        raise ValueError("Duplicate ltkb_id values in dev rows of splits.csv")
    dev = dev.set_index("ltkb_id")

    missing = set(dev_lids) - set(dev.index)
    if missing:
        raise ValueError(f"{len(missing)} dev_lids missing in splits.csv dev rows")

    out: dict[str, np.ndarray] = {}
    for gcol in ("g_fp", "g_scaffold", "g_cluster"):
        vals = dev.loc[dev_lids, gcol]
        if vals.isna().any():
            raise ValueError(f"NaN values in {gcol} for development rows")
        out[gcol] = vals.astype(int).to_numpy()
    return out


def verify_outer_group_integrity(
    groups: np.ndarray,
    train_pos: np.ndarray,
    val_pos: np.ndarray,
    label: str = "outer",
) -> None:
    """Raise ValueError if any group ID appears in both train and val."""
    tg = set(np.asarray(groups)[train_pos].tolist())
    vg = set(np.asarray(groups)[val_pos].tolist())
    shared = tg & vg
    if shared:
        raise ValueError(
            f"{label} group integrity violated: {len(shared)} group(s) span "
            f"train/val (first: {sorted(shared)[:5]})"
        )


def build_inner_folds(
    groups: np.ndarray,
    y: np.ndarray,
    inner_seed: int,
    n_splits: int = N_INNER_FOLDS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct stratified group folds inside an outer training partition."""
    y_arr = _validate_binary_y(y, len(y), "y_outer_train")
    grp_arr = np.asarray(groups)
    if len(grp_arr) != len(y_arr):
        raise ValueError("groups and y must have identical length")
    if np.unique(grp_arr).size < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct groups for {n_splits}-fold "
            f"StratifiedGroupKFold, got {np.unique(grp_arr).size}"
        )

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=int(inner_seed)
    )
    dummy = np.zeros(len(y_arr), dtype=np.float64)
    folds = [
        (np.asarray(tr, dtype=np.intp), np.asarray(va, dtype=np.intp))
        for tr, va in sgkf.split(dummy, y_arr, grp_arr)
    ]

    if len(folds) != n_splits:
        raise ValueError(f"Expected {n_splits} inner folds, got {len(folds)}")

    g2folds: dict[Any, set[int]] = {}
    all_val: list[int] = []
    for fnum, (tr, va) in enumerate(folds):
        if len(tr) == 0 or len(va) == 0:
            raise ValueError(f"Inner fold {fnum} has empty train or val partition")
        if set(tr.tolist()) & set(va.tolist()):
            raise ValueError(f"Inner fold {fnum} train/val index overlap")
        verify_outer_group_integrity(grp_arr, tr, va, label=f"inner fold {fnum}")
        if set(y_arr[tr].tolist()) != {0, 1}:
            raise ValueError(
                f"Inner fold {fnum} train lacks both classes: {set(y_arr[tr].tolist())}"
            )
        if set(y_arr[va].tolist()) != {0, 1}:
            raise ValueError(
                f"Inner fold {fnum} val lacks both classes: {set(y_arr[va].tolist())}"
            )
        for g in np.unique(grp_arr[va]):
            g2folds.setdefault(g, set()).add(fnum)
        all_val.extend(va.tolist())

    spanning = [g for g, fs in g2folds.items() if len(fs) > 1]
    if spanning:
        raise ValueError(
            f"Inner group integrity violated: {len(spanning)} groups span multiple folds"
        )
    if sorted(all_val) != list(range(len(y_arr))):
        raise ValueError("Inner validation folds do not partition outer training rows 1-to-1")

    return folds


def generate_inner_oof(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    inner_seed: int,
    n_splits: int = N_INNER_FOLDS,
    lgbm_params: dict | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate leakage-free inner OOF probabilities within outer-train data."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = _validate_binary_y(y_train, len(X_arr), "y_train")
    inner_folds = build_inner_folds(groups_train, y_arr, inner_seed, n_splits=n_splits)

    fold_outputs: list[tuple[np.ndarray, np.ndarray]] = []
    inner_n_features_out: list[int] = []
    inner_fold_aurocs: list[float] = []
    inner_fold_sizes: list[int] = []

    for fnum, (itr, iva) in enumerate(inner_folds):
        selector = TrainFitColumnSelector()
        X_itr = selector.fit_transform(X_arr[itr])
        X_iva = selector.transform(X_arr[iva])

        model = make_lgbm(lgbm_params)
        # eval_set intentionally omitted (no early stopping, approved Step 9.2 protocol)
        model.fit(X_itr, y_arr[itr])
        probs = model.predict_proba(X_iva)[:, 1]

        _validate_probs(probs, f"inner_fold_{fnum}_probs")
        fold_outputs.append((probs, iva))
        inner_n_features_out.append(int(selector.n_features_out_))
        inner_fold_aurocs.append(float(roc_auc_score(y_arr[iva], probs)))
        inner_fold_sizes.append(int(len(iva)))

    inner_oof = assemble_oof(fold_outputs, n_dev=len(y_arr))
    meta = {
        "n_outer_train": int(len(y_arr)),
        "n_inner_groups": int(np.unique(groups_train).size),
        "n_features_in": int(X_arr.shape[1]),
        "inner_n_features_out_min": int(min(inner_n_features_out)),
        "inner_n_features_out_max": int(max(inner_n_features_out)),
        "inner_fold_sizes": inner_fold_sizes,
        "inner_fold_aurocs": inner_fold_aurocs,
        "inner_oof_auroc": float(roc_auc_score(y_arr, inner_oof)),
        "inner_oof_brier": float(brier_score_loss(y_arr, inner_oof)),
    }
    return inner_oof, meta


def _fit_unregularized_logit_lr(
    logits: np.ndarray,
    y_true: np.ndarray,
    max_iter: int = PLATT_MAX_ITER,
    tol: float = PLATT_TOL,
    context: str = "logistic fit",
) -> LogisticRegression:
    """Fit unregularized logistic regression on a 1-D logit feature with checks."""
    lr = LogisticRegression(
        C=float("inf"),
        solver="lbfgs",
        max_iter=max_iter,
        tol=tol,
    )
    lr.fit(logits.reshape(-1, 1), y_true)
    n_iter = int(lr.n_iter_[0])
    if n_iter >= max_iter:
        raise RuntimeError(
            f"{context} failed to converge within max_iter={max_iter} (n_iter={n_iter})"
        )
    if not np.isfinite(lr.coef_).all() or not np.isfinite(lr.intercept_).all():
        raise RuntimeError(f"{context} produced non-finite parameters")
    return lr


def fit_platt_calibrator(
    inner_oof_probs: np.ndarray,
    y_train: np.ndarray,
    eps: float = LOGIT_CLIP_EPS,
) -> PlattCalibrator:
    """Fit Platt scaling (unregularized logistic regression on logit(p))."""
    p = _validate_probs(inner_oof_probs, "inner_oof_probs")
    y_arr = _validate_binary_y(y_train, len(p), "y_train")
    if len(p) < 2:
        raise ValueError("Platt scaling requires at least 2 training samples")

    logits = stable_logit(p, eps=eps)
    lr = _fit_unregularized_logit_lr(
        logits, y_arr, context="Platt scaling LogisticRegression"
    )
    return PlattCalibrator(
        estimator=lr,
        eps=float(eps),
        coef=float(lr.coef_[0][0]),
        intercept=float(lr.intercept_[0]),
        n_iter=int(lr.n_iter_[0]),
        converged=True,
        n_samples=int(len(p)),
    )


def predict_platt(calibrator: PlattCalibrator, raw_probs: np.ndarray) -> np.ndarray:
    """Apply fitted Platt calibrator to raw out-of-fold probabilities."""
    logits = stable_logit(raw_probs, eps=calibrator.eps).reshape(-1, 1)
    cal_probs = calibrator.estimator.predict_proba(logits)[:, 1]
    return _validate_probs(cal_probs, "platt_calibrated_probs")


def fit_isotonic_calibrator(
    inner_oof_probs: np.ndarray,
    y_train: np.ndarray,
) -> IsotonicCalibrator:
    """Fit isotonic regression calibrator with out_of_bounds='clip'."""
    p = _validate_probs(inner_oof_probs, "inner_oof_probs")
    y_arr = _validate_binary_y(y_train, len(p), "y_train")
    if len(p) < 2:
        raise ValueError("Isotonic regression requires at least 2 training samples")

    iso = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        increasing=True,
        out_of_bounds="clip",
    )
    iso.fit(p, y_arr)

    if len(iso.X_thresholds_) == 0 or len(iso.y_thresholds_) == 0:
        raise RuntimeError("IsotonicRegression produced empty threshold arrays")
    if not np.isfinite(iso.X_thresholds_).all() or not np.isfinite(iso.y_thresholds_).all():
        raise RuntimeError("IsotonicRegression produced non-finite thresholds")

    return IsotonicCalibrator(
        estimator=iso,
        n_thresholds=int(len(iso.X_thresholds_)),
        x_min=float(iso.X_min_),
        x_max=float(iso.X_max_),
        n_samples=int(len(p)),
    )


def predict_isotonic(calibrator: IsotonicCalibrator, raw_probs: np.ndarray) -> np.ndarray:
    """Apply fitted isotonic calibrator to raw out-of-fold probabilities."""
    p = _validate_probs(raw_probs, "raw_probs")
    cal_probs = calibrator.estimator.predict(p)
    return _validate_probs(cal_probs, "isotonic_calibrated_probs")


def compute_calibration_slope_intercept(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = LOGIT_CLIP_EPS,
) -> tuple[float, float]:
    """Estimate evaluation calibration intercept and slope via logistic regression.

    Fits y_true ~ intercept + slope * logit(clip(y_prob, eps, 1 - eps)).
    Ideal values: intercept = 0.0, slope = 1.0.
    Slope < 1 indicates predictions are too extreme (over-dispersed);
    slope > 1 indicates insufficient spread (under-confident).
    """
    p = _validate_probs(y_prob, "y_prob")
    y_arr = _validate_binary_y(y_true, len(p), "y_true")
    logits = stable_logit(p, eps=eps)
    lr = _fit_unregularized_logit_lr(
        logits, y_arr, context="Evaluation calibration slope/intercept fit"
    )
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def compute_ece_and_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = ECE_N_BINS,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute fixed equal-width ECE on [0, 1] and return all bin rows.

    Bin convention:
      - Bins 0 .. n_bins - 2 : [b / n_bins, (b + 1) / n_bins)  (half-open)
      - Final bin n_bins - 1 : [(n_bins - 1) / n_bins, 1.0]    (closed, includes 1.0)
    Every bin is returned in bin_rows even when n == 0.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    p = _validate_probs(y_prob, "y_prob")
    y_arr = _validate_binary_y(y_true, len(p), "y_true")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.minimum(np.floor(p * n_bins).astype(int), n_bins - 1)

    ece = 0.0
    n_total = len(y_arr)
    bin_rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        mask = bin_ids == b
        n_b = int(mask.sum())
        lower = float(edges[b])
        upper = float(edges[b + 1])
        upper_inc = b == (n_bins - 1)
        if n_b == 0:
            mean_pred = float("nan")
            frac_pos = float("nan")
            abs_gap = float("nan")
            weighted_gap = 0.0
        else:
            mean_pred = float(p[mask].mean())
            frac_pos = float(y_arr[mask].mean())
            abs_gap = float(abs(mean_pred - frac_pos))
            weighted_gap = (n_b / n_total) * abs_gap
            ece += weighted_gap
        bin_rows.append(
            {
                "bin_idx": b,
                "lower": round(lower, 6),
                "upper": round(upper, 6),
                "upper_inclusive": upper_inc,
                "n": n_b,
                "mean_pred": mean_pred,
                "frac_pos": frac_pos,
                "abs_gap": abs_gap,
                "weighted_gap": float(weighted_gap),
            }
        )
    return float(ece), bin_rows


def compute_full_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = CLASSIFICATION_THRESHOLD,
    logit_eps: float = LOGIT_CLIP_EPS,
    logloss_eps: float = LOGLOSS_CLIP_EPS,
    n_bins: int = ECE_N_BINS,
) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    """Compute calibration, discrimination, and threshold classification metrics."""
    p = _validate_probs(y_prob, "y_prob")
    y_arr = _validate_binary_y(y_true, len(p), "y_true")

    brier = float(brier_score_loss(y_arr, p))
    p_ll = np.clip(p, logloss_eps, 1.0 - logloss_eps)
    ll = float(log_loss(y_arr, p_ll, labels=[0, 1]))
    cal_intercept, cal_slope = compute_calibration_slope_intercept(
        y_arr, p, eps=logit_eps
    )
    ece, bin_rows = compute_ece_and_bins(y_arr, p, n_bins=n_bins)
    auroc = float(roc_auc_score(y_arr, p))
    auprc = float(average_precision_score(y_arr, p))

    y_pred = (p >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_arr == 1)).sum())
    tn = int(((y_pred == 0) & (y_arr == 0)).sum())
    fp = int(((y_pred == 1) & (y_arr == 0)).sum())
    fn = int(((y_pred == 0) & (y_arr == 1)).sum())
    n_tot = len(y_arr)
    if tp + tn + fp + fn != n_tot:
        raise AssertionError("Confusion matrix counts do not sum to n_total")

    acc = _safe_div(tp + tn, n_tot)
    prec = _safe_div(tp, tp + fp)
    sens = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    npv = _safe_div(tn, tn + fn)
    mcc = float(matthews_corrcoef(y_arr, y_pred))
    bal_acc = float(balanced_accuracy_score(y_arr, y_pred))

    metrics: dict[str, float | int] = {
        "brier": brier,
        "log_loss": ll,
        "cal_intercept": cal_intercept,
        "cal_slope": cal_slope,
        "ece_10bin": ece,
        "auroc": auroc,
        "auprc": auprc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n_total": n_tot,
        "accuracy": acc,
        "precision": prec,
        "sensitivity": sens,
        "specificity": spec,
        "f1": f1,
        "npv": npv,
        "mcc": mcc,
        "balanced_accuracy": bal_acc,
    }
    return metrics, bin_rows
