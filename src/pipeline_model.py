"""
src/pipeline_model.py
=====================
Fold-level fitting, prediction, OOF assembly, and metric calculation
for the Step 9 modelling pipeline.

Functions
---------
make_lgbm()
    Instantiate a fresh LightGBM classifier with the approved fixed
    hyperparameters.  Called once per fold.

fit_predict_fold(X, y, train_pos, val_pos)
    Fit preprocessing + model on training rows; predict on validation rows.
    Returns (val_probs, val_lids_positions) with full validation.

assemble_oof(fold_outputs, n_dev)
    Collect per-fold (probs, positions) into a single length-n_dev OOF
    probability vector.  Validates completeness and no-duplicate coverage.

compute_metrics(y_true, y_prob, threshold=0.5)
    Compute the five approved metrics from OOF probabilities.

FoldResult
    NamedTuple holding one fold's raw outputs.

OOFResult
    NamedTuple holding one (scheme, seed) assembled OOF output and metrics.

Notes
-----
- No early stopping is used anywhere in this module.
- No validation data is passed to the model fitter (no eval_set).
- Preprocessing is fitted only on training rows of each fold.
- y_true is sourced from parents_final.csv via pipeline_data.load_labels(),
  never from splits.csv (which contains no labels by design).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import lightgbm as lgb
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    brier_score_loss,
)

from pipeline_preprocessing import TrainFitColumnSelector

# ---------------------------------------------------------------------------
# Approved fixed LightGBM configuration  (Step 9.2, pre-registered)
# ---------------------------------------------------------------------------
LGBM_PARAMS: dict = dict(
    boosting_type    = "gbdt",
    n_estimators     = 500,       # fixed; no early stopping
    learning_rate    = 0.05,
    num_leaves       = 31,
    max_depth        = -1,
    min_child_samples= 20,
    subsample        = 0.8,
    subsample_freq   = 1,         # required: 0 disables row bagging silently
    colsample_bytree = 0.6,
    reg_alpha        = 0.1,
    reg_lambda       = 1.0,
    class_weight     = None,      # unweighted primary
    random_state     = 42,
    n_jobs           = -1,
    verbosity        = -1,
)

CLASSIFICATION_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class FoldResult(NamedTuple):
    """Outputs from a single fold."""
    fold:        int
    val_pos:     np.ndarray   # positions (indices into dev_lids array)
    val_probs:   np.ndarray   # predicted positive-class probabilities
    fold_auroc:  float


class OOFResult(NamedTuple):
    """Assembled OOF probabilities + metrics for one (scheme, seed)."""
    scheme:          str
    seed:            int
    oof_probs:       np.ndarray        # length N_DEV
    fold_aurocs:     list[float]       # one per fold (supplementary)
    metrics:         dict[str, float]  # pooled OOF metrics


class Metrics(NamedTuple):
    auroc:    float
    auprc:    float
    mcc:      float
    bal_acc:  float
    brier:    float


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_lgbm(params: dict | None = None) -> lgb.LGBMClassifier:
    """Return a fresh LGBMClassifier.

    Parameters
    ----------
    params : optional override dict.  When supplied, the approved production
             configuration (LGBM_PARAMS) is used as a base and the supplied
             keys are merged on top — only the specified keys are overridden;
             all other production values are preserved.  When None, the
             approved production configuration is used unchanged.

    The production LGBM_PARAMS dictionary is never mutated.
    """
    if params is None:
        effective = LGBM_PARAMS
    else:
        effective = {**LGBM_PARAMS, **params}   # production base + overrides
    return lgb.LGBMClassifier(**effective)


# ---------------------------------------------------------------------------
# Fold-level fitting and prediction
# ---------------------------------------------------------------------------

def fit_predict_fold(
    X: np.ndarray,
    y: np.ndarray,
    train_pos: np.ndarray,
    val_pos: np.ndarray,
    lgbm_params: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit preprocessing + model on training rows; predict on validation rows.

    Parameters
    ----------
    X           : (n_dev, n_features) float64 feature matrix for all dev rows
    y           : (n_dev,) int {0, 1} labels for all dev rows
    train_pos   : integer positions of training rows in X/y
    val_pos     : integer positions of validation rows in X/y
    lgbm_params : optional parameter overrides passed to make_lgbm().
                  When None, the approved production configuration is used.
                  When supplied, the production configuration is used as a
                  base with only the specified keys overridden.
                  The production LGBM_PARAMS dictionary is never mutated.

    Returns
    -------
    val_probs : (len(val_pos),) predicted positive-class probabilities
    val_pos   : echoed back for OOF assembly (unchanged)

    Validation checks performed inside:
    - No index overlap between train and val positions.
    - No missing labels in either subset.
    - Both classes present in training and validation.
    - Probabilities finite and in [0, 1].
    - Prediction count equals validation row count.
    """
    # --- input validation --------------------------------------------------
    train_pos = np.asarray(train_pos, dtype=np.intp)
    val_pos   = np.asarray(val_pos,   dtype=np.intp)

    overlap = set(train_pos.tolist()) & set(val_pos.tolist())
    if overlap:
        raise ValueError(
            f"Train/validation index overlap: {len(overlap)} shared positions"
        )
    if len(train_pos) == 0 or len(val_pos) == 0:
        raise ValueError("Training and validation sets must both be non-empty")

    X_train, y_train = X[train_pos], y[train_pos]
    X_val,   y_val   = X[val_pos],   y[val_pos]

    if np.isnan(y_train).any():
        raise ValueError("NaN labels in training set")
    if np.isnan(y_val).any():
        raise ValueError("NaN labels in validation set")

    train_classes = set(y_train.tolist())
    val_classes   = set(y_val.tolist())
    if train_classes != {0, 1}:
        raise ValueError(
            f"Training set must contain both classes; found {train_classes}"
        )
    if val_classes != {0, 1}:
        raise ValueError(
            f"Validation set must contain both classes; found {val_classes}"
        )

    # --- preprocessing: fit on training data only --------------------------
    selector = TrainFitColumnSelector()
    X_train_sel = selector.fit_transform(X_train)
    X_val_sel   = selector.transform(X_val)

    # --- model: fresh instance per fold ------------------------------------
    model = make_lgbm(lgbm_params)
    # eval_set is intentionally NOT passed (no early stopping, pre-registered)
    model.fit(X_train_sel, y_train)

    # --- prediction --------------------------------------------------------
    probs = model.predict_proba(X_val_sel)[:, 1]

    if len(probs) != len(val_pos):
        raise ValueError(
            f"Prediction count {len(probs)} != validation row count {len(val_pos)}"
        )
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite values in predicted probabilities")
    if (probs < 0).any() or (probs > 1).any():
        raise ValueError(
            f"Probabilities outside [0, 1]: "
            f"min={probs.min():.4f}, max={probs.max():.4f}"
        )

    return probs, val_pos


# ---------------------------------------------------------------------------
# OOF assembly
# ---------------------------------------------------------------------------

def assemble_oof(
    fold_outputs: list[tuple[np.ndarray, np.ndarray]],
    n_dev: int,
) -> np.ndarray:
    """Assemble per-fold (probs, positions) into a single OOF vector.

    Parameters
    ----------
    fold_outputs : list of (val_probs, val_pos) pairs, one per fold
    n_dev        : expected total number of dev drugs

    Returns
    -------
    oof_probs : (n_dev,) float64 OOF probability vector

    Raises
    ------
    ValueError if any position is missing, duplicated, or out of range.
    ValueError if any probability is not finite or not in [0, 1].
    """
    oof_probs = np.full(n_dev, np.nan)

    for fold_idx, (probs, positions) in enumerate(fold_outputs):
        positions = np.asarray(positions, dtype=np.intp)
        probs     = np.asarray(probs, dtype=np.float64)

        if len(probs) != len(positions):
            raise ValueError(
                f"Fold {fold_idx}: {len(probs)} probs but {len(positions)} positions"
            )

        # check for out-of-range positions
        if (positions < 0).any() or (positions >= n_dev).any():
            bad = positions[(positions < 0) | (positions >= n_dev)]
            raise ValueError(
                f"Fold {fold_idx}: out-of-range positions {bad[:5]}"
            )

        # check for duplicate positions within this fold
        if len(set(positions.tolist())) != len(positions):
            raise ValueError(
                f"Fold {fold_idx}: duplicate positions in val_pos"
            )

        # check for already-filled positions (cross-fold duplicate)
        already_filled = ~np.isnan(oof_probs[positions])
        if already_filled.any():
            raise ValueError(
                f"Fold {fold_idx}: {already_filled.sum()} positions already "
                f"filled by an earlier fold"
            )

        if not np.isfinite(probs).all():
            raise ValueError(f"Fold {fold_idx}: non-finite probabilities")
        if (probs < 0).any() or (probs > 1).any():
            raise ValueError(f"Fold {fold_idx}: probabilities outside [0, 1]")

        oof_probs[positions] = probs

    # verify completeness
    n_missing = np.isnan(oof_probs).sum()
    if n_missing:
        missing_pos = np.where(np.isnan(oof_probs))[0]
        raise ValueError(
            f"OOF vector incomplete: {n_missing} positions not filled. "
            f"First missing positions: {missing_pos[:10].tolist()}"
        )

    return oof_probs


# ---------------------------------------------------------------------------
# Metric calculation
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> dict[str, float]:
    """Compute the five approved metrics on a pooled OOF probability vector.

    Parameters
    ----------
    y_true    : (n,) int array of true labels {0, 1}
    y_prob    : (n,) float array of predicted positive-class probabilities
    threshold : classification threshold for MCC and balanced accuracy (0.5)

    Returns
    -------
    dict with keys: auroc, auprc, mcc, bal_acc, brier

    Notes
    -----
    - pooled OOF AUROC is a discrimination metric, not a calibration metric.
    - pooled OOF AUROC includes cross-fold probability comparisons from
      separately fitted models; it is not equivalent to a fold-size-weighted
      average of fold-level AUROCs.
    - Brier score is the calibration metric.
    - AUPRC uses sklearn.metrics.average_precision_score (interpolation-free
      step AP).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    # --- validation --------------------------------------------------------
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape}, y_prob {y_prob.shape}"
        )
    if len(y_true) == 0:
        raise ValueError("Empty input arrays")
    if set(y_true.tolist()) - {0, 1}:
        raise ValueError(f"y_true must be binary {{0, 1}}, got {set(y_true)}")
    if not np.isfinite(y_prob).all():
        raise ValueError("Non-finite values in y_prob")
    if (y_prob < 0).any() or (y_prob > 1).any():
        raise ValueError(
            f"y_prob out of [0, 1]: min={y_prob.min():.4f}, max={y_prob.max():.4f}"
        )
    classes = set(y_true.tolist())
    if len(classes) < 2:
        raise ValueError(
            f"AUROC is undefined for a single-class input (classes: {classes}). "
            f"Both classes must be present."
        )

    y_pred = (y_prob >= threshold).astype(int)

    return {
        "auroc":   float(roc_auc_score(y_true, y_prob)),
        "auprc":   float(average_precision_score(y_true, y_prob)),
        "mcc":     float(matthews_corrcoef(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "brier":   float(brier_score_loss(y_true, y_prob)),
    }


def compute_fold_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """AUROC for a single fold (supplementary diagnostic).

    Raises ValueError if fewer than two classes are present.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    classes = set(y_true.tolist())
    if len(classes) < 2:
        raise ValueError(
            f"Fold AUROC undefined: only class(es) {classes} present in this fold."
        )
    return float(roc_auc_score(y_true, y_prob))
