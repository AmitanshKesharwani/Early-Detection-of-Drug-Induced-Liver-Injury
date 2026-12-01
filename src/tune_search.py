"""
src/tune_search.py
==================
Deterministic hyperparameter sampling for Step 9.5.

The 20 tuning configurations are sampled ONCE with a fixed NumPy seed
(420951) and shared across every outer fold, seed, and scheme.  The
(num_leaves <= 2**max_depth) constraint is enforced by sampling the
(max_depth, num_leaves) pair jointly from the 8 valid combinations.

Import of this module performs no model fitting and no file writes.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

SEARCH_SEED = 420951
N_CONFIGS   = 20

# Valid (max_depth, num_leaves) pairs: num_leaves <= 2**max_depth when
# max_depth > 0; max_depth = -1 means unlimited depth (no constraint).
VALID_DEPTH_LEAVES: list[tuple[int, int]] = [
    (4, 7), (4, 15),
    (6, 7), (6, 15), (6, 31),
    (-1, 7), (-1, 15), (-1, 31),
]

MIN_CHILD_SAMPLES_OPTS = [10, 20, 35, 50]
N_ESTIMATORS_OPTS      = [150, 300, 500]
MAX_BIN_OPTS           = [63, 127, 255]

LR_LO, LR_HI           = 0.02, 0.10
SUBSAMPLE_LO, SUBSAMPLE_HI = 0.60, 1.00
COLSAMPLE_LO, COLSAMPLE_HI = 0.30, 0.80
ALPHA_LO, ALPHA_HI     = 1e-3, 10.0
LAMBDA_LO, LAMBDA_HI   = 1e-2, 100.0
SPLIT_GAIN_LO, SPLIT_GAIN_HI = 0.0, 0.10


def sample_configs(n: int = N_CONFIGS, seed: int = SEARCH_SEED) -> list[dict]:
    """Sample n configurations deterministically. Every config is valid."""
    rng = np.random.default_rng(seed)
    configs = []
    for _ in range(n):
        md, nl = VALID_DEPTH_LEAVES[int(rng.integers(0, len(VALID_DEPTH_LEAVES)))]
        cfg = {
            "max_depth":       int(md),
            "num_leaves":      int(nl),
            "min_child_samples": int(
                MIN_CHILD_SAMPLES_OPTS[int(rng.integers(0, 4))]),
            "learning_rate":   float(np.round(
                np.exp(rng.uniform(np.log(LR_LO), np.log(LR_HI))), 6)),
            "n_estimators":   int(
                N_ESTIMATORS_OPTS[int(rng.integers(0, 3))]),
            "subsample":      float(np.round(
                rng.uniform(SUBSAMPLE_LO, SUBSAMPLE_HI), 6)),
            "colsample_bytree": float(np.round(
                rng.uniform(COLSAMPLE_LO, COLSAMPLE_HI), 6)),
            "reg_alpha":       float(np.round(
                np.exp(rng.uniform(np.log(ALPHA_LO), np.log(ALPHA_HI))), 8)),
            "reg_lambda":      float(np.round(
                np.exp(rng.uniform(np.log(LAMBDA_LO), np.log(LAMBDA_HI))), 8)),
            "min_split_gain":  float(np.round(
                rng.uniform(SPLIT_GAIN_LO, SPLIT_GAIN_HI), 6)),
            "max_bin":         int(
                MAX_BIN_OPTS[int(rng.integers(0, 3))]),
        }
        validate_config(cfg)
        cfg = dict(sorted(cfg.items()))
        configs.append(cfg)
    return configs


def validate_config(cfg: dict) -> None:
    """Raise ValueError if the configuration violates the search-space rules."""
    md, nl = cfg["max_depth"], cfg["num_leaves"]
    # (max_depth, num_leaves) must be one of the approved combinations
    if (md, nl) not in VALID_DEPTH_LEAVES:
        raise ValueError(
            f"invalid (max_depth, num_leaves) = ({md}, {nl}); "
            f"approved pairs: {VALID_DEPTH_LEAVES}")
    if cfg["min_child_samples"] not in MIN_CHILD_SAMPLES_OPTS:
        raise ValueError("min_child_samples out of options")
    if not (LR_LO <= cfg["learning_rate"] <= LR_HI):
        raise ValueError("learning_rate out of range")
    if cfg["n_estimators"] not in N_ESTIMATORS_OPTS:
        raise ValueError("n_estimators out of options")
    if not (SUBSAMPLE_LO <= cfg["subsample"] <= SUBSAMPLE_HI):
        raise ValueError("subsample out of range")
    if not (COLSAMPLE_LO <= cfg["colsample_bytree"] <= COLSAMPLE_HI):
        raise ValueError("colsample_bytree out of range")
    if not (ALPHA_LO <= cfg["reg_alpha"] <= ALPHA_HI):
        raise ValueError("reg_alpha out of range")
    if not (LAMBDA_LO <= cfg["reg_lambda"] <= LAMBDA_HI):
        raise ValueError("reg_lambda out of range")
    if not (SPLIT_GAIN_LO <= cfg["min_split_gain"] <= SPLIT_GAIN_HI):
        raise ValueError("min_split_gain out of range")
    if cfg["max_bin"] not in MAX_BIN_OPTS:
        raise ValueError("max_bin out of options")


def configs_signature(configs: list[dict]) -> str:
    """Stable SHA-256 of the sampled configuration list."""
    blob = json.dumps(configs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
