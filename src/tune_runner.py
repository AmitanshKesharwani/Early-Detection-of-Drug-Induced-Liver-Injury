"""
src/tune_runner.py
==================
Nested hyperparameter-tuning engine for Step 9.5 (E3 primary).

Design (approved protocol 9.5.1, corrected + 9.5.2.1 fold checkpoints):
  - Outer folds: frozen assignments from splits.csv (cv_cluster, cv_scaffold),
    seeds 42-46, never regenerated.
  - Inner folds: StratifiedGroupKFold(5) constructed WITHIN each outer
    training portion, grouped by g_cluster (cv_cluster) or g_scaffold
    (cv_scaffold); deterministic per-fold seed derived from
    (scheme, outer seed, outer fold).
  - 20 fixed configurations from tune_search.sample_configs(), shared across
    every block.  Selection objective: pooled inner OOF AUROC (pre-specified).

Fold-level checkpointing (9.5.2.1):
  data/processed/step95/block_{scheme}_s{seed}/
      fold_0.json ... fold_4.json      one per outer fold, atomic writes
      block_complete.json              manifest, written only when all five
                                       fold checkpoints are valid

Recovery policy:
  - missing fold checkpoint          -> run that fold
  - incomplete fold checkpoint        -> rerun that fold
  - corrupt fold checkpoint (bad JSON) -> raise, stop
  - config-signature mismatch         -> raise, stop
  - schema-version mismatch           -> raise, stop
  - scheme/seed/fold mismatch in file -> raise, stop
  - checksum mismatch                 -> raise, stop
  - duplicate/insufficient OOF coverage -> raise at assembly

This module performs NO model fitting at import time.  All fitting happens
inside run_block()/main(), which the CLI wrapper (095_tune.py) gates behind
an explicit --run flag.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline_data import (
    load_dev_lids, load_labels, load_splits, get_fold_indices,
    VALID_SCHEMES, VALID_SEEDS, N_FOLDS, N_DEV, SPLITS_PATH,
)
from pipeline_preprocessing import TrainFitColumnSelector
from pipeline_model import make_lgbm, assemble_oof, compute_metrics, compute_fold_auroc
from tune_search import sample_configs, validate_config, configs_signature, N_CONFIGS

# Fixed flags for every tuning fit (approved protocol, correction 5)
TUNE_FIXED: dict = dict(
    boosting_type  = "gbdt",
    subsample_freq = 1,
    class_weight   = None,
    random_state   = 42,
    deterministic  = True,
    force_col_wise = True,
    n_jobs         = -1,
    verbosity      = -1,
)

OUTER_SCHEMES = ("cv_cluster", "cv_scaffold")
GROUP_COL     = {"cv_cluster": "g_cluster", "cv_scaffold": "g_scaffold"}
DISCREPANCY_THRESHOLD = 0.05

FOLD_SCHEMA_VERSION = "9.5.2.1"
FOLD_FILE_FMT        = "fold_{n}.json"
MANIFEST_FILE        = "block_complete.json"


# ---------------------------------------------------------------------------
# Configurations (sampled once, shared everywhere)
# ---------------------------------------------------------------------------
_CONFIGS: list[dict] | None = None


def get_configs() -> list[dict]:
    """Return the 20 sampled configurations (lazy, deterministic singleton)."""
    global _CONFIGS
    if _CONFIGS is None:
        _CONFIGS = sample_configs()
        for c in _CONFIGS:
            validate_config(c)
    return _CONFIGS


def compose_params(cfg: dict, fit_override: dict | None = None) -> dict:
    """Full LightGBM parameter dict for a tuning fit.

    make_lgbm() merges over the production base; every tuned key is set by
    the sampled config, and TUNE_FIXED supplies the determinism flags.
    fit_override (used only by synthetic tests) is merged last and never
    touches the sampled configuration list.
    """
    p = {**TUNE_FIXED, **cfg}
    if fit_override:
        p = {**p, **fit_override}
    return p


def inner_seed_for(scheme: str, outer_seed: int, outer_fold: int) -> int:
    """Deterministic inner-fold RNG seed, recorded in block metadata."""
    code = 1 if scheme == "cv_cluster" else 2
    return int((code * 100000 + outer_seed * 100 + outer_fold) % (2 ** 31))


# ---------------------------------------------------------------------------
# Inner grouped-fold construction (with integrity enforcement)
# ---------------------------------------------------------------------------
def build_inner_folds(
    groups: np.ndarray,
    y: np.ndarray,
    inner_seed: int,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct inner grouped folds over an outer-training portion.

    Enforces:
      - no group spans more than one inner fold
      - both classes present in every inner validation fold
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                random_state=inner_seed)
    dummy = np.zeros(len(y))
    folds = list(sgkf.split(dummy, y, groups))

    g2folds: dict = {}
    for fnum, (_, v) in enumerate(folds):
        for g in np.unique(groups[v]):
            g2folds.setdefault(g, set()).add(fnum)
    spanning = [g for g, fs in g2folds.items() if len(fs) > 1]
    if spanning:
        raise ValueError(
            f"Inner group integrity violated: {len(spanning)} groups span "
            f"multiple folds (first: {spanning[:5]})")

    for fnum, (t, v) in enumerate(folds):
        if set(y[v].tolist()) != {0, 1}:
            raise ValueError(
                f"Inner fold {fnum} lacks both classes: {set(y[v].tolist())}")

    return folds


# ---------------------------------------------------------------------------
# Inner evaluation of one configuration
# ---------------------------------------------------------------------------
def evaluate_config_inner(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    cfg: dict,
    fit_override: dict | None = None,
) -> dict:
    """Evaluate one configuration on the inner folds.

    Returns pooled inner OOF metrics (primary: AUROC), per-fold AUROCs and
    sizes, and the discrepancy flag.  Preprocessing is fitted fresh on each
    inner training fold; labels are never used for feature selection.
    """
    fold_outputs = []
    fold_aurocs  = []
    fold_sizes   = []
    for t, v in inner_folds:
        selector = TrainFitColumnSelector()
        X_tr = selector.fit_transform(X[t])        # fit on inner train only
        X_va = selector.transform(X[v])
        model = make_lgbm(compose_params(cfg, fit_override))
        model.fit(X_tr, y[t])                      # no eval_set
        probs = model.predict_proba(X_va)[:, 1]
        fold_outputs.append((probs, v))
        fold_aurocs.append(compute_fold_auroc(y[v], probs))
        fold_sizes.append(int(len(v)))

    oof = assemble_oof(fold_outputs, n_dev=len(y))
    metrics = compute_metrics(y, oof)
    mean_fold = float(np.mean(fold_aurocs))
    return {
        "inner_pooled": {k: float(v) for k, v in metrics.items()},
        "fold_aurocs":  [float(a) for a in fold_aurocs],
        "fold_sizes":   fold_sizes,
        "mean_fold_auroc": mean_fold,
        "discrepancy": bool(
            abs(metrics["auroc"] - mean_fold) > DISCREPANCY_THRESHOLD),
    }


# ---------------------------------------------------------------------------
# Winner selection (pre-specified: pooled inner OOF AUROC)
# ---------------------------------------------------------------------------
def select_winner(trials: list[dict]) -> dict:
    """Argmax over inner pooled AUROC; deterministic tie-break by config_id."""
    best = max(trials, key=lambda tr: (tr["inner_pooled"]["auroc"],
                                       -tr["config_id"]))
    return best


# ---------------------------------------------------------------------------
# Dev groups (g_cluster / g_scaffold per dev ltkb_id)
# ---------------------------------------------------------------------------
def load_dev_groups(dev_lids: list[str]) -> dict[str, np.ndarray]:
    """Return {gcol: array of group ids aligned to dev_lids}."""
    sp = load_splits()
    dev = sp[sp["role"] == "dev"].set_index("ltkb_id")
    out = {}
    for gcol in ("g_cluster", "g_scaffold"):
        vals = dev.loc[dev_lids, gcol]
        if vals.isna().any():
            raise ValueError(f"NaN group ids in {gcol} for dev rows")
        out[gcol] = vals.astype(int).to_numpy()
    return out


# ---------------------------------------------------------------------------
# Atomic JSON writes
# ---------------------------------------------------------------------------
def atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically: temp file in the same dir, then os.replace.

    A failed write never replaces a previously valid file (the old file is
    untouched until the temp file is fully written).
    """
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# ---------------------------------------------------------------------------
# Fold-level checkpoints
# ---------------------------------------------------------------------------
def _payload_checksum(payload: dict) -> str:
    """SHA-256 over the canonical JSON of the payload minus the checksum."""
    body = {k: v for k, v in payload.items() if k != "checksum"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _block_dir(out_dir: Path, scheme: str, seed: int) -> Path:
    return Path(out_dir) / f"block_{scheme}_s{seed}"


def _fold_path(block_dir: Path, fold_num: int) -> Path:
    return block_dir / FOLD_FILE_FMT.format(n=fold_num)


def make_fold_payload(
    scheme: str, seed: int, fold_num: int, signature: str,
    inner_seed: int, winner: dict, outer_fold_auroc: float,
    val_pos, val_probs, n_features_in: int, n_features_out: int,
) -> dict:
    """Construct a complete fold checkpoint payload (checksum added on write)."""
    return {
        "schema_version": FOLD_SCHEMA_VERSION,
        "scheme":         scheme,
        "seed":           seed,
        "fold":           fold_num,
        "status":         "complete",
        "config_signature": signature,
        "inner_seed":     inner_seed,
        "winner_config_id": winner["config_id"],
        "winner_params":  winner["params"],
        "inner_pooled":   winner["inner_pooled"],
        "winner_fold_aurocs": winner["fold_aurocs"],
        "winner_fold_sizes":  winner["fold_sizes"],
        "winner_discrepancy": winner["discrepancy"],
        "outer_fold_auroc": outer_fold_auroc,
        "val_pos":        [int(p) for p in val_pos],
        "val_probs":      [float(p) for p in val_probs],
        "n_features_in":  int(n_features_in),
        "n_features_out": int(n_features_out),
    }


def write_fold_checkpoint(block_dir: Path, payload: dict) -> Path:
    """Compute the checksum and atomically write the fold checkpoint.

    A valid previously-written checkpoint at the same path is only replaced
    after the new payload is fully serialised to the temp file.
    """
    payload = dict(payload)
    payload["checksum"] = _payload_checksum(payload)
    path = _fold_path(block_dir, payload["fold"])
    atomic_write_json(path, payload)
    return path


def load_fold_checkpoint(
    path: Path, scheme: str, seed: int, fold_num: int, signature: str,
) -> dict | None:
    """Load and validate one fold checkpoint.

    Returns the payload when valid and complete; None when the file is
    absent or marked incomplete (both mean: run that fold).

    Raises ValueError for: corrupt JSON, signature mismatch, schema-version
    mismatch, scheme/seed/fold identity mismatch, checksum mismatch.
    """
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Corrupt fold checkpoint {path}: invalid JSON ({e}). "
            f"Refusing to discard or overwrite; stopping.") from e

    if payload.get("schema_version") != FOLD_SCHEMA_VERSION:
        raise ValueError(
            f"Fold checkpoint {path} has schema "
            f"'{payload.get('schema_version')}', expected "
            f"'{FOLD_SCHEMA_VERSION}'; incompatible checkpoint; stopping.")
    if payload.get("config_signature") != signature:
        raise ValueError(
            f"Fold checkpoint {path} was produced with a different "
            f"configuration signature; refusing to resume. Stored: "
            f"{payload.get('config_signature')}, expected: {signature}")
    if (payload.get("scheme") != scheme
            or payload.get("seed") != seed
            or payload.get("fold") != fold_num):
        raise ValueError(
            f"Fold checkpoint {path} identity mismatch: file declares "
            f"scheme={payload.get('scheme')}, seed={payload.get('seed')}, "
            f"fold={payload.get('fold')}; requested {scheme}/{seed}/{fold_num}. "
            f"Checkpoints cannot be reused across schemes, seeds, or folds.")

    stored = payload.get("checksum")
    computed = _payload_checksum(payload)
    if stored != computed:
        raise ValueError(
            f"Fold checkpoint {path} checksum mismatch: stored "
            f"{stored}, computed {computed}; file was modified; stopping.")

    if payload.get("status") != "complete":
        return None                      # incomplete: rerun this fold

    # structural validation of the fields assembly depends on
    if len(payload["val_pos"]) != len(payload["val_probs"]):
        raise ValueError(
            f"Fold checkpoint {path}: val_pos/val_probs length mismatch")
    return payload


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_block_manifest(
    block_dir: Path, scheme: str, seed: int, signature: str,
) -> dict | None:
    """Load the block completion manifest if valid; None if absent.

    Validates: schema, signature, identity, and that every referenced fold
    checkpoint exists with a matching content checksum.
    """
    path = block_dir / MANIFEST_FILE
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Corrupt block manifest {path}: invalid JSON ({e}). "
            f"Stopping.") from e
    if payload.get("schema_version") != FOLD_SCHEMA_VERSION:
        raise ValueError(f"Block manifest {path} schema mismatch; stopping.")
    if payload.get("config_signature") != signature:
        raise ValueError(
            f"Block manifest {path} signature mismatch; refusing to resume.")
    if payload.get("scheme") != scheme or payload.get("seed") != seed:
        raise ValueError(f"Block manifest {path} identity mismatch; stopping.")

    # verify every referenced fold file
    for fold_str, expected_sha in payload.get("fold_checksums", {}).items():
        fpath = _fold_path(block_dir, int(fold_str))
        if not fpath.exists():
            raise ValueError(
                f"Block manifest references missing fold checkpoint {fpath}; "
                f"stopping.")
        if _file_sha256(fpath) != expected_sha:
            raise ValueError(
                f"Fold checkpoint {fpath} content changed since the manifest "
                f"was written; stopping.")
    return payload


# ---------------------------------------------------------------------------
# One outer fold: inner search + outer fit
# ---------------------------------------------------------------------------
def run_outer_fold(
    X, y, train_pos, val_pos, inner_group_values, inner_seed,
    configs, fit_override=None,
):
    """Run the nested search for one outer fold. Returns per-fold results."""
    y_tr = y[train_pos]
    inner_folds = build_inner_folds(inner_group_values, y_tr, inner_seed)

    trials = []
    for cid, cfg in enumerate(configs):
        res = evaluate_config_inner(
            X[train_pos], y_tr, inner_folds, cfg, fit_override)
        trials.append({"config_id": cid, "params": cfg, **res})

    winner = select_winner(trials)

    # Outer fit: fresh preprocessing on the full outer training partition
    selector = TrainFitColumnSelector()
    X_tr = selector.fit_transform(X[train_pos])
    X_va = selector.transform(X[val_pos])
    model = make_lgbm(compose_params(winner["params"], fit_override))
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_va)[:, 1]
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("outer probabilities invalid")

    fold_auroc = compute_fold_auroc(y[val_pos], probs)

    return {
        "trials": trials,
        "winner": {k: winner[k] for k in
                   ("config_id", "params", "inner_pooled",
                    "fold_aurocs", "fold_sizes", "mean_fold_auroc",
                    "discrepancy")},
        "val_probs": probs,
        "val_pos": val_pos,
        "outer_fold_auroc": float(fold_auroc),
        "n_features_in":  int(selector.n_features_in_),
        "n_features_out": int(selector.n_features_out_),
    }


# ---------------------------------------------------------------------------
# One block = one (scheme, seed) with fold-level checkpoints
# ---------------------------------------------------------------------------
def run_block(
    scheme: str,
    seed: int,
    out_dir: Path,
    X=None,
    y=None,
    dev_lids=None,
    groups=None,
    splits_df=None,
    configs=None,
    fit_override=None,
    versions=None,
) -> dict:
    """Execute one (scheme, seed) block with fold-level checkpoint/resume.

    Returns the block manifest payload (loaded or freshly written).
    """
    if scheme not in OUTER_SCHEMES:
        raise ValueError(f"scheme must be one of {OUTER_SCHEMES}")
    if seed not in VALID_SEEDS:
        raise ValueError(f"seed must be one of {VALID_SEEDS}")

    cfgs = configs if configs is not None else get_configs()
    signature = configs_signature(cfgs)
    block_dir = _block_dir(Path(out_dir), scheme, seed)
    block_dir.mkdir(parents=True, exist_ok=True)

    # fast path: a valid manifest means nothing needs to run
    manifest = load_block_manifest(block_dir, scheme, seed, signature)
    if manifest is not None:
        return manifest

    # --- data (real run) or injected (tests) ---
    if X is None:
        dev_lids = load_dev_lids()
        y = load_labels(dev_lids)
        groups = load_dev_groups(dev_lids)
        splits_df = load_splits()
        from pipeline_data import load_dev_features
        X, _ = load_dev_features("E3", dev_lids)

    gcol = GROUP_COL[scheme]
    folds = get_fold_indices(splits_df, dev_lids, scheme, seed)

    # outer group integrity re-check (defence in depth)
    outer_groups = groups[gcol]
    for fold_num, (train_pos, val_pos) in enumerate(folds):
        tg = set(outer_groups[train_pos].tolist())
        vg = set(outer_groups[val_pos].tolist())
        if tg & vg:
            raise ValueError(
                f"outer group integrity violated: {scheme} s{seed} "
                f"fold {fold_num}")

    fold_payloads: dict[int, dict] = {}
    inner_seeds: dict[str, int] = {}

    for fold_num, (train_pos, val_pos) in enumerate(folds):
        iseed = inner_seed_for(scheme, seed, fold_num)
        inner_seeds[str(fold_num)] = iseed

        fpath = _fold_path(block_dir, fold_num)
        existing = load_fold_checkpoint(
            fpath, scheme, seed, fold_num, signature)
        if existing is not None:
            fold_payloads[fold_num] = existing
            continue                                   # skip: already done

        res = run_outer_fold(
            X, y, train_pos, val_pos,
            outer_groups[train_pos], iseed, cfgs, fit_override)

        payload = make_fold_payload(
            scheme, seed, fold_num, signature, iseed,
            res["winner"], res["outer_fold_auroc"],
            res["val_pos"], res["val_probs"],
            res["n_features_in"], res["n_features_out"])
        write_fold_checkpoint(block_dir, payload)
        fold_payloads[fold_num] = payload

    # all five folds present: assemble the block OOF
    if set(fold_payloads.keys()) != set(range(5)):
        raise ValueError(
            f"Block assembly attempted with folds {sorted(fold_payloads)}; "
            f"expected all of 0-4")

    fold_outputs = [
        (np.array(fold_payloads[n]["val_probs"], dtype=np.float64),
         np.array(fold_payloads[n]["val_pos"],   dtype=np.intp))
        for n in range(5)
    ]
    oof = assemble_oof(fold_outputs, n_dev=len(dev_lids))
    outer_metrics = compute_metrics(y, oof)

    fold_checksums = {
        str(n): _file_sha256(_fold_path(block_dir, n)) for n in range(5)
    }

    manifest_payload = {
        "schema_version":  FOLD_SCHEMA_VERSION,
        "scheme":           scheme, "seed": seed,
        "status":           "complete",
        "config_signature": signature,
        "inner_seeds":      inner_seeds,
        "fold_checksums":   fold_checksums,
        "n_dev":            len(dev_lids),
        "dev_lids":         list(dev_lids),
        "oof_probs":        [float(p) for p in oof],
        "outer_pooled":     {k: float(v) for k, v in outer_metrics.items()},
        "fold_summary": [
            {
                "fold": n,
                "winner_config_id": fold_payloads[n]["winner_config_id"],
                "inner_pooled_auroc": fold_payloads[n]["inner_pooled"]["auroc"],
                "winner_discrepancy": fold_payloads[n]["winner_discrepancy"],
                "outer_fold_auroc":  fold_payloads[n]["outer_fold_auroc"],
                "n_features_out":    fold_payloads[n]["n_features_out"],
                "n_val":             len(fold_payloads[n]["val_pos"]),
            } for n in range(5)
        ],
        "utc_completed":    datetime.now(timezone.utc).isoformat(),
        "versions":         versions or {},
    }
    if len(manifest_payload["oof_probs"]) != len(dev_lids):
        raise ValueError("OOF length mismatch at manifest validation")
    if len(set(manifest_payload["dev_lids"])) != len(dev_lids):
        raise ValueError("duplicate dev ltkb_ids in manifest payload")

    atomic_write_json(block_dir / MANIFEST_FILE, manifest_payload)
    return manifest_payload


# ---------------------------------------------------------------------------
# Full run (never executed at import)
# ---------------------------------------------------------------------------
def main(out_dir: Path | str = "data/processed/step95") -> None:
    """Run all 10 blocks with fold-level resumption."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("block_*")):
        print("Existing blocks found — resuming; completed folds/blocks "
              "are skipped.")

    cfgs = get_configs()
    signature = configs_signature(cfgs)

    import lightgbm, sklearn, scipy, rdkit
    versions = {
        "python": sys.version.split()[0], "lightgbm": lightgbm.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": sklearn.__version__, "rdkit": rdkit.__version__,
        "scipy": scipy.__version__,
    }

    run_cfg = {
        "step": "9.5.2.1/9.5.3",
        "utc_start": datetime.now(timezone.utc).isoformat(),
        "search_seed": 420951,
        "n_configs": N_CONFIGS,
        "config_signature": signature,
        "configs": cfgs,
        "tune_fixed": TUNE_FIXED,
        "schemes": list(OUTER_SCHEMES),
        "seeds": list(VALID_SEEDS),
        "discrepancy_threshold": DISCREPANCY_THRESHOLD,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "versions": versions,
    }
    rc_path = out_dir / "run_config.json"
    if rc_path.exists():
        with open(rc_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("config_signature") != signature:
            raise ValueError("Existing run_config has a different signature")
    else:
        atomic_write_json(rc_path, run_cfg)

    t0 = time.time()
    completed = 0
    for scheme in OUTER_SCHEMES:
        for seed in VALID_SEEDS:
            bt = time.time()
            run_block(scheme, seed, out_dir, configs=cfgs, versions=versions)
            completed += 1
            print(f"block {scheme} s{seed} complete "
                  f"({time.time()-bt:.1f}s; {completed}/10)")

    print(f"\nAll 10 blocks complete in {time.time()-t0:.1f}s")
