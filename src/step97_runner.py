"""
src/step97_runner.py
====================
Nested hyperparameter optimization + leakage-safe Platt calibration engine
for Step 9.7 (E12: RDKit Path + LightGBM).

Design (approved revised Step 9.7 protocol)
------------------------------------------
- Candidate suite: 10 fixed configurations C0..C9 organized by scientific
  hypotheses:
    * C0: Exact E12 baseline anchor (identical to pipeline_model.LGBM_PARAMS)
    * C1: Tree complexity reduction
    * C2, C5: Stronger regularization (leaf size + L1/L2 + compact leaves)
    * C3, C4, C6: Feature/row subsampling on dense binary bits
    * C7, C8, C9: Class weighting (class_weight="balanced")
- Outer splits: frozen Step 8 splits.csv across cv_random (g_fp),
  cv_scaffold (g_scaffold), and cv_cluster (g_cluster), seeds 42..46.
- Inner CV: 5-fold StratifiedGroupKFold inside each outer training partition
  using calibration_utils.build_inner_folds and inner_seed_for.
- Inner selection rule: pure argmax(mean_inner_fold_auroc) across C0..C9,
  with deterministic exact-tie breaking preferring C0 first (lowest config_index).
- Calibration: Platt scaling (unregularized LogisticRegression on clipped
  logit(p), eps=1e-6) fitted ONLY on the winning config's inner OOF probs
  and y_outer_train.
- Outer refit: fresh TrainFitColumnSelector + fresh make_lgbm(winner_params)
  fitted independently on complete outer training partition (no eval_set).
- Atomic per-outer-fold JSON checkpoints with config_signature, input hashes,
  and SHA-256 content checksum validation.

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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_utils import (
    ECE_N_BINS,
    LOGIT_CLIP_EPS,
    LOGLOSS_CLIP_EPS,
    N_INNER_FOLDS,
    PLATT_MAX_ITER,
    PLATT_TOL,
    SCHEME_GROUP_COL,
    build_inner_folds,
    fit_platt_calibrator,
    inner_seed_for,
    load_dev_group_map,
    predict_platt,
    verify_outer_group_integrity,
)
from pipeline_data import (
    FINAL_PATH,
    N_DEV,
    N_FOLDS,
    RDKIT_PATH_PATH,
    SPLITS_PATH,
    VALID_SCHEMES,
    VALID_SEEDS,
    get_fold_indices,
    load_dev_features,
    load_dev_lids,
    load_labels,
    load_splits,
)
from pipeline_model import (
    CLASSIFICATION_THRESHOLD,
    LGBM_PARAMS,
    assemble_oof,
    make_lgbm,
)
from pipeline_preprocessing import TrainFitColumnSelector

SCHEMA_VERSION = "9.7.0"
CHECKPOINT_FILE_FMT = "fold_{n}.json"
BLOCK_MANIFEST_FILE = "block_complete.json"

TUNABLE_KEYS: tuple[str, ...] = (
    "max_depth",
    "num_leaves",
    "min_child_samples",
    "n_estimators",
    "learning_rate",
    "colsample_bytree",
    "subsample",
    "reg_alpha",
    "reg_lambda",
    "class_weight",
)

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

# Approved Step 9.7 structured candidate suite (C0..C9)
STEP97_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "config_id": "C0",
        "config_index": 0,
        "hypothesis": "Baseline anchor (exact LGBM_PARAMS)",
        "max_depth": -1,
        "num_leaves": 31,
        "min_child_samples": 20,
        "n_estimators": 500,
        "learning_rate": 0.05,
        "colsample_bytree": 0.6,
        "subsample": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "class_weight": None,
    },
    {
        "config_id": "C1",
        "config_index": 1,
        "hypothesis": "A: Tree complexity reduction",
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 20,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "colsample_bytree": 0.6,
        "subsample": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 5.0,
        "class_weight": None,
    },
    {
        "config_id": "C2",
        "config_index": 2,
        "hypothesis": "B: Stronger regularization (compact trees)",
        "max_depth": 4,
        "num_leaves": 7,
        "min_child_samples": 35,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "colsample_bytree": 0.4,
        "subsample": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 15.0,
        "class_weight": None,
    },
    {
        "config_id": "C3",
        "config_index": 3,
        "hypothesis": "C: Feature subsampling + regularization",
        "max_depth": 6,
        "num_leaves": 15,
        "min_child_samples": 35,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "colsample_bytree": 0.3,
        "subsample": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 15.0,
        "class_weight": None,
    },
    {
        "config_id": "C4",
        "config_index": 4,
        "hypothesis": "C: Feature subsampling (slower shrinkage)",
        "max_depth": 6,
        "num_leaves": 15,
        "min_child_samples": 20,
        "n_estimators": 500,
        "learning_rate": 0.03,
        "colsample_bytree": 0.3,
        "subsample": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 10.0,
        "class_weight": None,
    },
    {
        "config_id": "C5",
        "config_index": 5,
        "hypothesis": "B: High regularization",
        "max_depth": 4,
        "num_leaves": 7,
        "min_child_samples": 50,
        "n_estimators": 300,
        "learning_rate": 0.04,
        "colsample_bytree": 0.3,
        "subsample": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 30.0,
        "class_weight": None,
    },
    {
        "config_id": "C6",
        "config_index": 6,
        "hypothesis": "C: Aggressive feature & row subsampling",
        "max_depth": -1,
        "num_leaves": 15,
        "min_child_samples": 20,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "colsample_bytree": 0.2,
        "subsample": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 10.0,
        "class_weight": None,
    },
    {
        "config_id": "C7",
        "config_index": 7,
        "hypothesis": "D: Class weighting (baseline tree)",
        "max_depth": -1,
        "num_leaves": 31,
        "min_child_samples": 20,
        "n_estimators": 500,
        "learning_rate": 0.05,
        "colsample_bytree": 0.6,
        "subsample": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
    },
    {
        "config_id": "C8",
        "config_index": 8,
        "hypothesis": "D: Class weighting (shallow regularized)",
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 35,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "colsample_bytree": 0.4,
        "subsample": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 15.0,
        "class_weight": "balanced",
    },
    {
        "config_id": "C9",
        "config_index": 9,
        "hypothesis": "D: Class weighting (slow regularized)",
        "max_depth": 6,
        "num_leaves": 15,
        "min_child_samples": 35,
        "n_estimators": 500,
        "learning_rate": 0.03,
        "colsample_bytree": 0.3,
        "subsample": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 15.0,
        "class_weight": "balanced",
    },
)


def sha256(path: Path) -> str:
    """Return full 64-character lowercase SHA-256 hex digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_base_lgbm_params() -> None:
    """Assert pipeline_model.LGBM_PARAMS matches the approved Step 9.2 base."""
    for key, val in APPROVED_LGBM_BASE.items():
        if LGBM_PARAMS.get(key) != val:
            raise RuntimeError(
                f"LGBM_PARAMS['{key}'] = {LGBM_PARAMS.get(key)!r} != approved {val!r}"
            )


def get_candidate_configs() -> list[dict[str, Any]]:
    """Return validated list of C0..C9 candidate configurations."""
    cfgs = [dict(c) for c in STEP97_CONFIGS]
    validate_all_configs(cfgs)
    return cfgs


def tunable_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract only the approved tunable LightGBM keys from a config."""
    return {k: cfg[k] for k in TUNABLE_KEYS}


def compose_effective_params(
    cfg: dict[str, Any], fit_override: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return complete effective LightGBM parameter dict over LGBM_PARAMS."""
    params = {**LGBM_PARAMS, **tunable_params(cfg)}
    if fit_override:
        params = {**params, **fit_override}
    return params


def validate_step97_config(cfg: dict[str, Any]) -> None:
    """Validate one candidate config against approved ranges and constraints."""
    required = {"config_id", "config_index", "hypothesis", *TUNABLE_KEYS}
    missing = required - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")
    extra = set(cfg.keys()) - required
    if extra:
        raise ValueError(f"Unapproved keys in config {cfg.get('config_id')}: {sorted(extra)}")
    if "max_bin" in cfg:
        raise ValueError("max_bin must not be varied in Step 9.7")

    if cfg["config_id"] not in {f"C{i}" for i in range(10)}:
        raise ValueError(f"Unexpected config_id: {cfg['config_id']!r}")
    md = cfg["max_depth"]
    nl = cfg["num_leaves"]
    if md != -1:
        if not isinstance(md, int) or md <= 0:
            raise ValueError(f"max_depth must be -1 or positive int, got {md!r}")
        if nl > 2**md:
            raise ValueError(
                f"{cfg['config_id']}: num_leaves ({nl}) > 2**max_depth ({2**md})"
            )
    if not isinstance(nl, int) or nl < 2:
        raise ValueError(f"num_leaves must be int >= 2, got {nl!r}")
    if not isinstance(cfg["min_child_samples"], int) or cfg["min_child_samples"] < 1:
        raise ValueError("min_child_samples must be int >= 1")
    if not isinstance(cfg["n_estimators"], int) or cfg["n_estimators"] < 1:
        raise ValueError("n_estimators must be int >= 1")
    if not (0.0 < float(cfg["learning_rate"]) <= 1.0):
        raise ValueError("learning_rate out of (0, 1]")
    if not (0.0 < float(cfg["colsample_bytree"]) <= 1.0):
        raise ValueError("colsample_bytree out of (0, 1]")
    if not (0.0 < float(cfg["subsample"]) <= 1.0):
        raise ValueError("subsample out of (0, 1]")
    if float(cfg["reg_alpha"]) < 0.0 or float(cfg["reg_lambda"]) < 0.0:
        raise ValueError("reg_alpha and reg_lambda must be >= 0")
    if cfg["class_weight"] not in (None, "balanced"):
        raise ValueError(f"Invalid class_weight: {cfg['class_weight']!r}")

    if cfg["config_id"] == "C0":
        eff = compose_effective_params(cfg)
        if eff != LGBM_PARAMS:
            raise ValueError("C0 effective parameters do not match LGBM_PARAMS exactly")


def validate_all_configs(configs: list[dict[str, Any]]) -> None:
    """Validate completeness, ordering, uniqueness, and LightGBM compatibility."""
    if len(configs) != 10:
        raise ValueError(f"Expected 10 configs C0..C9, got {len(configs)}")
    ids = [c["config_id"] for c in configs]
    idxs = [c["config_index"] for c in configs]
    if ids != [f"C{i}" for i in range(10)]:
        raise ValueError(f"Unexpected config_id sequence: {ids}")
    if idxs != list(range(10)):
        raise ValueError(f"Unexpected config_index sequence: {idxs}")
    for c in configs:
        validate_step97_config(c)


def verify_lgbm_compatibility(configs: list[dict[str, Any]] | None = None) -> None:
    """Instantiate each candidate LGBMClassifier and verify all params apply cleanly."""
    verify_base_lgbm_params()
    cfgs = configs if configs is not None else get_candidate_configs()
    for cfg in cfgs:
        eff = compose_effective_params(cfg)
        clf = make_lgbm(tunable_params(cfg))
        got = clf.get_params()
        for k, v in eff.items():
            if got.get(k) != v:
                raise RuntimeError(
                    f"{cfg['config_id']} param '{k}' mismatch: {got.get(k)!r} != {v!r}"
                )


def configs_signature(configs: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over configs, base LGBM params, and calibration settings."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "configs": configs,
        "base_lgbm": APPROVED_LGBM_BASE,
        "calibration": {
            "logit_clip_eps": LOGIT_CLIP_EPS,
            "platt_max_iter": PLATT_MAX_ITER,
            "platt_tol": PLATT_TOL,
        },
        "selection": "argmax(mean_inner_fold_auroc)",
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evaluate_candidate_inner(
    X_outer_train: np.ndarray,
    y_outer_train: np.ndarray,
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    cfg: dict[str, Any],
    fit_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate config across 5 inner folds inside outer_train."""
    fold_outputs: list[tuple[np.ndarray, np.ndarray]] = []
    inner_fold_aurocs: list[float] = []
    inner_fold_sizes: list[int] = []
    n_features_out_list: list[int] = []

    override_params = tunable_params(cfg)
    if fit_override:
        override_params = {**override_params, **fit_override}

    for itr, iva in inner_folds:
        selector = TrainFitColumnSelector()
        X_itr = selector.fit_transform(X_outer_train[itr])
        X_iva = selector.transform(X_outer_train[iva])

        model = make_lgbm(override_params)
        # eval_set intentionally omitted (approved protocol; no early stopping)
        model.fit(X_itr, y_outer_train[itr])
        probs = model.predict_proba(X_iva)[:, 1]

        if not np.isfinite(probs).all() or (probs < 0.0).any() or (probs > 1.0).any():
            raise ValueError(
                f"Invalid inner probabilities for {cfg['config_id']}"
            )
        fold_outputs.append((probs, iva))
        inner_fold_aurocs.append(float(roc_auc_score(y_outer_train[iva], probs)))
        inner_fold_sizes.append(int(len(iva)))
        n_features_out_list.append(int(selector.n_features_out_))

    inner_oof = assemble_oof(fold_outputs, n_dev=len(y_outer_train))
    mean_fold_auroc = float(np.mean(inner_fold_aurocs))
    pooled_auroc = float(roc_auc_score(y_outer_train, inner_oof))
    pooled_auprc = float(average_precision_score(y_outer_train, inner_oof))
    pooled_brier = float(brier_score_loss(y_outer_train, inner_oof))

    return {
        "config_id": cfg["config_id"],
        "config_index": int(cfg["config_index"]),
        "hypothesis": cfg["hypothesis"],
        "params": tunable_params(cfg),
        "inner_fold_aurocs": inner_fold_aurocs,
        "inner_fold_sizes": inner_fold_sizes,
        "mean_inner_fold_auroc": mean_fold_auroc,
        "inner_pooled_auroc": pooled_auroc,
        "inner_pooled_auprc": pooled_auprc,
        "inner_pooled_brier": pooled_brier,
        "auroc_discrepancy": abs(pooled_auroc - mean_fold_auroc),
        "inner_n_features_out_min": int(min(n_features_out_list)),
        "inner_n_features_out_max": int(max(n_features_out_list)),
        "inner_oof_probs": inner_oof,
    }


def select_winner(candidate_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select winner by pure argmax(mean_inner_fold_auroc).

    Exact tie-break:
      1. C0 preferred in an exact score tie.
      2. Otherwise lowest config_index among exact ties.
      (Because C0 has config_index == 0, maximizing (score, -config_index)
      deterministically implements both rules with zero parsimony margin.)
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
        key=lambda rec: (float(rec["mean_inner_fold_auroc"]), -int(rec["config_index"])),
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
    """Execute one complete outer fold: inner search + Platt fit + independent outer refit."""
    t_fold = time.time()
    verify_outer_group_integrity(
        outer_groups, train_pos, val_pos, label=f"{scheme} s{seed} fold {fold_num}"
    )

    X_outer_train = X[train_pos]
    y_outer_train = y[train_pos]
    groups_train = outer_groups[train_pos]
    X_outer_val = X[val_pos]
    y_outer_val = y[val_pos]

    if set(y_outer_train.tolist()) != {0, 1} or set(y_outer_val.tolist()) != {0, 1}:
        raise ValueError(f"{scheme} s{seed} fold {fold_num}: missing binary class")

    iseed = inner_seed_for(scheme, seed, fold_num)
    inner_folds = build_inner_folds(
        groups_train, y_outer_train, inner_seed=iseed, n_splits=N_INNER_FOLDS
    )

    candidate_records: list[dict[str, Any]] = []
    n_inner_fits = 0
    for cfg in configs:
        rec = evaluate_candidate_inner(
            X_outer_train, y_outer_train, inner_folds, cfg, fit_override=fit_override
        )
        candidate_records.append(rec)
        n_inner_fits += len(inner_folds)

    winner = select_winner(candidate_records)
    winner_cfg = next(c for c in configs if c["config_id"] == winner["config_id"])

    # Fit Platt calibrator strictly on winning candidate's inner OOF probs & outer-train labels
    platt_cal = fit_platt_calibrator(
        winner["inner_oof_probs"], y_outer_train, eps=LOGIT_CLIP_EPS
    )

    # Independently refit winning model on complete outer training partition
    outer_selector = TrainFitColumnSelector()
    X_tr_sel = outer_selector.fit_transform(X_outer_train)
    X_va_sel = outer_selector.transform(X_outer_val)

    outer_override = tunable_params(winner_cfg)
    if fit_override:
        outer_override = {**outer_override, **fit_override}
    outer_model = make_lgbm(outer_override)
    outer_model.fit(X_tr_sel, y_outer_train)
    val_probs_raw = outer_model.predict_proba(X_va_sel)[:, 1]
    if (
        not np.isfinite(val_probs_raw).all()
        or (val_probs_raw < 0.0).any()
        or (val_probs_raw > 1.0).any()
    ):
        raise ValueError(f"Invalid outer raw probabilities in {scheme} s{seed} fold {fold_num}")
    n_outer_fits = 1

    val_probs_platt = predict_platt(platt_cal, val_probs_raw)

    inner_summary = []
    for rec in candidate_records:
        row = {k: v for k, v in rec.items() if k != "inner_oof_probs"}
        row["is_winner"] = bool(rec["config_id"] == winner["config_id"])
        inner_summary.append(row)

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
        "n_features_in": int(outer_selector.n_features_in_),
        "n_features_out": int(outer_selector.n_features_out_),
        "n_const_removed": int(len(outer_selector.const_cols_)),
        "n_dup_removed": int(len(outer_selector.dup_cols_)),
        "n_inner_fits": int(n_inner_fits),
        "n_outer_fits": int(n_outer_fits),
        "winner_config_id": winner["config_id"],
        "winner_config_index": int(winner["config_index"]),
        "winner_params": tunable_params(winner_cfg),
        "winner_mean_inner_fold_auroc": float(winner["mean_inner_fold_auroc"]),
        "winner_inner_pooled_auroc": float(winner["inner_pooled_auroc"]),
        "winner_inner_pooled_brier": float(winner["inner_pooled_brier"]),
        "platt_coef": float(platt_cal.coef),
        "platt_intercept": float(platt_cal.intercept),
        "platt_n_iter": int(platt_cal.n_iter),
        "platt_converged": bool(platt_cal.converged),
        "outer_fold_auroc_raw": float(roc_auc_score(y_outer_val, val_probs_raw)),
        "outer_fold_auroc_platt": float(roc_auc_score(y_outer_val, val_probs_platt)),
        "elapsed_seconds": round(time.time() - t_fold, 2),
        "val_pos": [int(p) for p in val_pos],
        "val_probs_raw": [float(p) for p in val_probs_raw],
        "val_probs_platt": [float(p) for p in val_probs_platt],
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
        raise ValueError(
            f"Checkpoint {path} config_signature mismatch: "
            f"{payload.get('config_signature')} != {signature}"
        )
    if payload.get("input_hashes") != input_hashes:
        raise ValueError(f"Checkpoint {path} input_hashes mismatch")
    if (
        payload.get("scheme") != scheme
        or payload.get("seed") != seed
        or payload.get("fold") != fold_num
    ):
        raise ValueError(
            f"Checkpoint {path} identity mismatch: got "
            f"({payload.get('scheme')}, {payload.get('seed')}, {payload.get('fold')}), "
            f"expected ({scheme}, {seed}, {fold_num})"
        )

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
        len(payload["val_probs_raw"]) != n_val
        or len(payload["val_probs_platt"]) != n_val
        or n_val == 0
    ):
        raise ValueError(f"Checkpoint {path} val_pos / val_probs length mismatch")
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
            raise ValueError(
                f"Block manifest {mpath} references missing or altered {fpath}"
            )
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
            if existing["val_pos"] != [int(p) for p in val_pos]:
                raise ValueError(
                    f"Checkpoint {fpath} val_pos mismatch vs frozen splits"
                )
            fold_payloads.append(existing)
            n_resumed += 1
            if verbose:
                print(
                    f"  [RESUME] {scheme} s{seed} fold {fold_num}: "
                    f"winner={existing['winner_config_id']} "
                    f"raw_auroc={existing['outer_fold_auroc_raw']:.4f}",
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
            print(
                f"  [DONE]   {scheme} s{seed} fold {fold_num}: "
                f"winner={loaded_back['winner_config_id']} "
                f"(inner={loaded_back['winner_mean_inner_fold_auroc']:.4f}) "
                f"raw_auroc={loaded_back['outer_fold_auroc_raw']:.4f} "
                f"platt_auroc={loaded_back['outer_fold_auroc_platt']:.4f} "
                f"({loaded_back['elapsed_seconds']:.1f}s)",
                flush=True,
            )

    # Assemble & validate block OOF
    raw_outputs = [
        (np.array(fp["val_probs_raw"], dtype=np.float64), np.array(fp["val_pos"], dtype=np.intp))
        for fp in fold_payloads
    ]
    platt_outputs = [
        (np.array(fp["val_probs_platt"], dtype=np.float64), np.array(fp["val_pos"], dtype=np.intp))
        for fp in fold_payloads
    ]
    oof_raw = assemble_oof(raw_outputs, n_dev=len(dev_lids))
    oof_platt = assemble_oof(platt_outputs, n_dev=len(dev_lids))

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
            "n_inner_fits": int(sum(fp["n_inner_fits"] for fp in fold_payloads)),
            "n_outer_fits": int(sum(fp["n_outer_fits"] for fp in fold_payloads)),
            "oof_raw_auroc": float(roc_auc_score(y, oof_raw)),
            "oof_platt_auroc": float(roc_auc_score(y, oof_platt)),
            "fold_sha256": {
                str(fp["fold"]): sha256(_fold_path(block_dir, int(fp["fold"])))
                for fp in fold_payloads
            },
            "utc_completed": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(block_dir / BLOCK_MANIFEST_FILE, manifest)

    return manifest, fold_payloads
