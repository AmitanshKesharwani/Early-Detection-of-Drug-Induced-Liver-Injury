"""
src/step98_models.py
====================
Controlled model-family registry, validation, and fold-level pipeline
construction for Step 9.8B (Model-Family Benchmark on E12 RDKit Path).

Notes
-----
- Importing this module performs NO model fitting and NO file writes.
- All preprocessing (TrainFitColumnSelector and StandardScaler for linear/
  kernel/neural models) is instantiated fresh per fold and fitted exclusively
  on training rows.
- In scikit-learn 1.9.1, SVC's `probability` keyword triggers FutureWarning
  even when False; we omit `probability` (default False) and calibrate raw
  decision_function margins directly with unregularized logistic regression.
- XGBoost is checked dynamically without installing packages; if absent, it is
  recorded as unavailable and skipped.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline_model import LGBM_PARAMS, make_lgbm
from pipeline_preprocessing import TrainFitColumnSelector

SCHEMA_VERSION = "9.8.0"
RANDOM_SEED = 42

FAMILY_ORDER: tuple[str, ...] = (
    "lgbm_ref",
    "logreg",
    "rf",
    "et",
    "svm_rbf",
    "mlp",
)

XGBOOST_AVAILABLE: bool = importlib.util.find_spec("xgboost") is not None

# Fixed reference LightGBM parameters from Step 9.2 / Step 9.6.5 (not retuned)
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

# Structured candidate configurations per model family
STEP98_CONFIGS: tuple[dict[str, Any], ...] = (
    # 1. Fixed LightGBM reference baseline (not retuned)
    {
        "config_id": "LGBM_REF_0",
        "family": "lgbm_ref",
        "family_rank": 0,
        "config_index": 0,
        "requires_scaling": False,
        "score_type": "proba",
        "rationale": "Step 9.2/9.6.5 fixed LightGBM reference baseline (unmodified LGBM_PARAMS)",
        "params": dict(APPROVED_LGBM_BASE),
    },
    # 2. Logistic Regression (L2-regularized linear baseline on scaled bits)
    {
        "config_id": "LR_0",
        "family": "logreg",
        "family_rank": 1,
        "config_index": 0,
        "requires_scaling": True,
        "score_type": "proba",
        "rationale": "Strong L2 shrinkage (C=0.01) for 2,048 correlated binary bits",
        "params": {
            "C": 0.01,
            "class_weight": None,
            "solver": "lbfgs",
            "max_iter": 2000,
            "tol": 1e-6,
            "random_state": RANDOM_SEED,
        },
    },
    {
        "config_id": "LR_1",
        "family": "logreg",
        "family_rank": 1,
        "config_index": 1,
        "requires_scaling": True,
        "score_type": "proba",
        "rationale": "Moderate L2 shrinkage (C=0.1) unweighted",
        "params": {
            "C": 0.1,
            "class_weight": None,
            "solver": "lbfgs",
            "max_iter": 2000,
            "tol": 1e-6,
            "random_state": RANDOM_SEED,
        },
    },
    {
        "config_id": "LR_2",
        "family": "logreg",
        "family_rank": 1,
        "config_index": 2,
        "requires_scaling": True,
        "score_type": "proba",
        "rationale": "Intermediate L2 (C=0.05) with balanced class weighting",
        "params": {
            "C": 0.05,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 2000,
            "tol": 1e-6,
            "random_state": RANDOM_SEED,
        },
    },
    # 3. Random Forest (bagged trees on raw binary bits)
    {
        "config_id": "RF_0",
        "family": "rf",
        "family_rank": 2,
        "config_index": 0,
        "requires_scaling": False,
        "score_type": "proba",
        "rationale": "500 trees, sqrt features, min_samples_leaf=2, unweighted",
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
        "family_rank": 2,
        "config_index": 1,
        "requires_scaling": False,
        "score_type": "proba",
        "rationale": "500 trees, wider feature subspace (0.1), stronger leaf regularization (5)",
        "params": {
            "n_estimators": 500,
            "max_features": 0.1,
            "min_samples_leaf": 5,
            "class_weight": None,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    {
        "config_id": "RF_2",
        "family": "rf",
        "family_rank": 2,
        "config_index": 2,
        "requires_scaling": False,
        "score_type": "proba",
        "rationale": "500 trees, sqrt features, min_samples_leaf=3, balanced class weighting",
        "params": {
            "n_estimators": 500,
            "max_features": "sqrt",
            "min_samples_leaf": 3,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    # 4. Extra Trees (randomized split thresholds on raw binary bits)
    {
        "config_id": "ET_0",
        "family": "et",
        "family_rank": 3,
        "config_index": 0,
        "requires_scaling": False,
        "score_type": "proba",
        "rationale": "500 extra trees, sqrt features, min_samples_leaf=2, unweighted",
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
        "family_rank": 3,
        "config_index": 1,
        "requires_scaling": False,
        "score_type": "proba",
        "rationale": "500 extra trees, 10% features, min_samples_leaf=5, unweighted",
        "params": {
            "n_estimators": 500,
            "max_features": 0.1,
            "min_samples_leaf": 5,
            "class_weight": None,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    {
        "config_id": "ET_2",
        "family": "et",
        "family_rank": 3,
        "config_index": 2,
        "requires_scaling": False,
        "score_type": "proba",
        "rationale": "500 extra trees, sqrt features, min_samples_leaf=3, balanced class weighting",
        "params": {
            "n_estimators": 500,
            "max_features": "sqrt",
            "min_samples_leaf": 3,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    # 5. RBF Support Vector Machine (decision_function margins calibrated by Platt)
    {
        "config_id": "SVM_0",
        "family": "svm_rbf",
        "family_rank": 4,
        "config_index": 0,
        "requires_scaling": True,
        "score_type": "decision_margin",
        "rationale": "RBF SVM C=1.0, gamma='scale', unweighted; margin calibrated via Platt",
        "params": {
            "C": 1.0,
            "kernel": "rbf",
            "gamma": "scale",
            "class_weight": None,
            "random_state": RANDOM_SEED,
        },
    },
    {
        "config_id": "SVM_1",
        "family": "svm_rbf",
        "family_rank": 4,
        "config_index": 1,
        "requires_scaling": True,
        "score_type": "decision_margin",
        "rationale": "RBF SVM C=3.0, gamma='scale', unweighted; margin calibrated via Platt",
        "params": {
            "C": 3.0,
            "kernel": "rbf",
            "gamma": "scale",
            "class_weight": None,
            "random_state": RANDOM_SEED,
        },
    },
    {
        "config_id": "SVM_2",
        "family": "svm_rbf",
        "family_rank": 4,
        "config_index": 2,
        "requires_scaling": True,
        "score_type": "decision_margin",
        "rationale": "RBF SVM C=1.0, gamma='scale', balanced class weighting; margin calibrated",
        "params": {
            "C": 1.0,
            "kernel": "rbf",
            "gamma": "scale",
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
        },
    },
    # 6. Modest Multilayer Perceptron (1-2 hidden layers, L2 weight decay, early stopping)
    {
        "config_id": "MLP_0",
        "family": "mlp",
        "family_rank": 5,
        "config_index": 0,
        "requires_scaling": True,
        "score_type": "proba",
        "rationale": "Single hidden layer (64), L2 alpha=1.0, Adam lr=1e-3, early stopping",
        "params": {
            "hidden_layer_sizes": (64,),
            "alpha": 1.0,
            "solver": "adam",
            "learning_rate_init": 1e-3,
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "n_iter_no_change": 15,
            "random_state": RANDOM_SEED,
        },
    },
    {
        "config_id": "MLP_1",
        "family": "mlp",
        "family_rank": 5,
        "config_index": 1,
        "requires_scaling": True,
        "score_type": "proba",
        "rationale": "Two hidden layers (128, 32), L2 alpha=1.0, Adam lr=1e-3, early stopping",
        "params": {
            "hidden_layer_sizes": (128, 32),
            "alpha": 1.0,
            "solver": "adam",
            "learning_rate_init": 1e-3,
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "n_iter_no_change": 15,
            "random_state": RANDOM_SEED,
        },
    },
    {
        "config_id": "MLP_2",
        "family": "mlp",
        "family_rank": 5,
        "config_index": 2,
        "requires_scaling": True,
        "score_type": "proba",
        "rationale": "Single hidden layer (64), stronger L2 alpha=5.0, early stopping",
        "params": {
            "hidden_layer_sizes": (64,),
            "alpha": 5.0,
            "solver": "adam",
            "learning_rate_init": 1e-3,
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "n_iter_no_change": 15,
            "random_state": RANDOM_SEED,
        },
    },
)


def verify_base_lgbm_params() -> None:
    """Assert pipeline_model.LGBM_PARAMS matches the approved Step 9.2 base."""
    for key, val in APPROVED_LGBM_BASE.items():
        if LGBM_PARAMS.get(key) != val:
            raise RuntimeError(
                f"LGBM_PARAMS['{key}'] = {LGBM_PARAMS.get(key)!r} != approved {val!r}"
            )


def _clone_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    out = dict(cfg)
    out["params"] = dict(cfg["params"])
    return out


def validate_step98_config(cfg: dict[str, Any]) -> None:
    """Validate one Step 9.8B candidate config."""
    required = {
        "config_id",
        "family",
        "family_rank",
        "config_index",
        "requires_scaling",
        "score_type",
        "rationale",
        "params",
    }
    missing = required - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")
    if cfg["family"] not in FAMILY_ORDER:
        raise ValueError(f"Unknown family: {cfg['family']!r}")
    if cfg["score_type"] not in ("proba", "decision_margin"):
        raise ValueError(f"Invalid score_type: {cfg['score_type']!r}")
    if cfg["family"] == "svm_rbf" and cfg["score_type"] != "decision_margin":
        raise ValueError("svm_rbf must use score_type='decision_margin'")
    if cfg["family"] == "svm_rbf" and "probability" in cfg["params"]:
        raise ValueError(
            "Do not pass deprecated 'probability' kwarg to SVC in sklearn 1.9+"
        )
    if cfg["family"] == "lgbm_ref" and cfg["params"] != LGBM_PARAMS:
        raise ValueError("lgbm_ref params must match pipeline_model.LGBM_PARAMS exactly")


def get_candidate_configs() -> list[dict[str, Any]]:
    """Return validated list of all active Step 9.8B candidate configs."""
    cfgs = [_clone_cfg(c) for c in STEP98_CONFIGS]
    seen_ids: set[str] = set()
    for c in cfgs:
        validate_step98_config(c)
        if c["config_id"] in seen_ids:
            raise ValueError(f"Duplicate config_id: {c['config_id']}")
        seen_ids.add(c["config_id"])
    return cfgs


def make_estimator(
    cfg: dict[str, Any], fit_override: dict[str, Any] | None = None
) -> Any:
    """Instantiate a fresh estimator for cfg without fitting."""
    fam = cfg["family"]
    params = dict(cfg["params"])
    if fit_override and fam in fit_override:
        params.update(fit_override[fam])

    if fam == "lgbm_ref":
        override = {k: v for k, v in params.items() if k != "random_state"}
        # Keep exact LGBM_PARAMS unless explicitly overridden for unit tests
        if params == LGBM_PARAMS:
            return make_lgbm()
        return make_lgbm(params)
    if fam == "logreg":
        return LogisticRegression(**params)
    if fam == "rf":
        return RandomForestClassifier(**params)
    if fam == "et":
        return ExtraTreesClassifier(**params)
    if fam == "svm_rbf":
        return SVC(**params)
    if fam == "mlp":
        return MLPClassifier(**params)
    raise ValueError(f"Unsupported family: {fam!r}")


def verify_models_compatibility(configs: list[dict[str, Any]] | None = None) -> None:
    """Instantiate every candidate estimator and verify effective parameters."""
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


def fit_fold_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: dict[str, Any],
    fit_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit TrainFitColumnSelector (+ optional StandardScaler) + estimator on train only."""
    selector = TrainFitColumnSelector()
    X_tr_sel = selector.fit_transform(X_train)
    scaler: StandardScaler | None = None
    if cfg["requires_scaling"]:
        scaler = StandardScaler()
        X_tr_final = scaler.fit_transform(X_tr_sel)
    else:
        X_tr_final = X_tr_sel

    estimator = make_estimator(cfg, fit_override=fit_override)
    estimator.fit(X_tr_final, y_train)
    return {
        "selector": selector,
        "scaler": scaler,
        "estimator": estimator,
        "score_type": cfg["score_type"],
        "n_features_in": int(selector.n_features_in_),
        "n_features_out": int(selector.n_features_out_),
        "n_const_removed": int(len(selector.const_cols_)),
        "n_dup_removed": int(len(selector.dup_cols_)),
    }


def predict_raw_scores(fitted_pipe: dict[str, Any], X_eval: np.ndarray) -> np.ndarray:
    """Transform X_eval with train-fitted preprocessors and return raw scores."""
    X_sel = fitted_pipe["selector"].transform(X_eval)
    if fitted_pipe["scaler"] is not None:
        X_final = fitted_pipe["scaler"].transform(X_sel)
    else:
        X_final = X_sel

    est = fitted_pipe["estimator"]
    if fitted_pipe["score_type"] == "proba":
        scores = np.asarray(est.predict_proba(X_final)[:, 1], dtype=np.float64)
        if not np.isfinite(scores).all() or (scores < 0.0).any() or (scores > 1.0).any():
            raise ValueError("Invalid predict_proba scores outside [0, 1]")
        return scores
    if fitted_pipe["score_type"] == "decision_margin":
        scores = np.asarray(est.decision_function(X_final), dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite decision_function margins")
        return scores
    raise ValueError(f"Unknown score_type: {fitted_pipe['score_type']!r}")


def scores_to_uncal_probs(raw_scores: np.ndarray, score_type: str) -> np.ndarray:
    """Convert raw model scores to [0, 1] uncalibrated probabilities for metrics."""
    arr = np.asarray(raw_scores, dtype=np.float64)
    if score_type == "proba":
        return arr
    if score_type == "decision_margin":
        clipped = np.clip(arr, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    raise ValueError(f"Unknown score_type: {score_type!r}")
