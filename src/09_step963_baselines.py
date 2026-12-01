"""
src/09_step963_baselines.py
===========================
Step 9.6.3 — Execute expanded fingerprint experiments E6–E13.

Runs E6-E13 × {cv_random, cv_scaffold, cv_cluster} × seeds 42-46 × 5 folds
with the identical approved fixed LightGBM configuration as Step 9.4
(LGBM_PARAMS, unmodified).

This script is a minimal derivation of src/09_baselines.py.
The only intentional differences from Step 9.4 are:
  1. OUT_DIR  = data/processed/step963/   (not step94/)
  2. EXPERIMENTS = ["E6", ..., "E13"]     (not E1-E5)
  3. run_config.json records per-experiment feature CSV SHA-256 hashes.

src/09_baselines.py is NOT modified.

Outputs (all under data/processed/step963/, created fresh):
  predictions_<EXP>.csv     long-format OOF predictions (experiment, scheme,
                            seed, fold, ltkb_id, y_true, y_prob)
  metrics_summary.csv       pooled OOF metrics per (experiment, scheme, seed)
  metrics_summary_seedagg.csv  mean/SD across 5 seeds per (experiment, scheme)
  fold_metrics.csv         per-fold AUROC (supplementary diagnostics)
  fold_metadata.csv        per-fold feature-selection metadata
  run_config.json          versions, parameters, input hashes, timestamps

Hard guarantees (identical to Step 9.4):
  - load_dev_features() is the ONLY feature loader used (dev-only enforced).
  - Fold assignments read from frozen splits.csv; never regenerated.
  - No locked-test or ambiguous ltkb_id can appear in any output.
  - A failed fold stops the entire experiment with the full traceback.
  - The production LGBM_PARAMS is verified before and after the run.
  - Partial outputs are never mistaken for completed runs: the script writes
    run_config.json only after all predictions, metrics, and CSVs are written
    and validated.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline_data import (
    load_dev_lids, load_dev_features, load_labels,
    load_splits, get_fold_indices,
    VALID_SCHEMES, VALID_SEEDS, N_FOLDS, N_DEV,
    EXPERIMENT_FEATURES,
)
from pipeline_preprocessing import TrainFitColumnSelector
from pipeline_model import (
    make_lgbm, assemble_oof, compute_metrics, compute_fold_auroc,
    LGBM_PARAMS, CLASSIFICATION_THRESHOLD,
)

PROCESSED = Path("data/processed")
OUT_DIR   = PROCESSED / "step963"          # ← Step 9.6.3 output directory
SPLITS_PATH = PROCESSED / "splits.csv"
FINAL_PATH  = PROCESSED / "parents_final.csv"

# ← New experiment list (E6-E13 only; E1-E5 from Step 9.4 are untouched)
EXPERIMENTS = ["E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13"]

APPROVED_LGBM = {
    "boosting_type": "gbdt", "n_estimators": 500, "learning_rate": 0.05,
    "num_leaves": 31, "max_depth": -1, "min_child_samples": 20,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.6,
    "reg_alpha": 0.1, "reg_lambda": 1.0, "class_weight": None,
    "random_state": 42, "n_jobs": -1, "verbosity": -1,
}

# ---------------------------------------------------------------------------
# Pre-flight: refuse to overwrite
# ---------------------------------------------------------------------------
expected_outputs = (
    [OUT_DIR / f"predictions_{e}.csv" for e in EXPERIMENTS]
    + [OUT_DIR / "metrics_summary.csv",
       OUT_DIR / "fold_metrics.csv",
       OUT_DIR / "fold_metadata.csv",
       OUT_DIR / "run_config.json"]
)
if OUT_DIR.exists() and any(p.exists() for p in expected_outputs):
    print("ERROR: Step 9.6.3 outputs already exist. Refusing to overwrite.")
    for p in expected_outputs:
        if p.exists():
            print(f"  exists: {p}")
    sys.exit(1)

# Pre-flight: verify production config matches approved values
for key, val in APPROVED_LGBM.items():
    if LGBM_PARAMS[key] != val:
        print(f"ERROR: LGBM_PARAMS['{key}'] = {LGBM_PARAMS[key]!r} "
              f"!= approved {val!r}. Aborting.")
        sys.exit(1)
print("[PASS] Pre-flight: LGBM_PARAMS matches approved Step 9.2 configuration.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_fold(X, y, train_pos, val_pos):
    """One fold: fit selector + model on train, predict val, capture metadata.

    Identical logic to Step 9.4 run_fold().
    Uses the production LightGBM configuration (no overrides).
    """
    train_pos = np.asarray(train_pos, dtype=np.intp)
    val_pos   = np.asarray(val_pos,   dtype=np.intp)

    overlap = set(train_pos.tolist()) & set(val_pos.tolist())
    if overlap:
        raise ValueError(f"train/val overlap: {len(overlap)} positions")

    X_train, y_train = X[train_pos], y[train_pos]
    X_val,   y_val   = X[val_pos],   y[val_pos]

    if set(y_train.tolist()) != {0, 1}:
        raise ValueError(f"training fold lacks both classes: {set(y_train)}")
    if set(y_val.tolist()) != {0, 1}:
        raise ValueError(f"validation fold lacks both classes: {set(y_val)}")

    # Preprocessing: fit on training data only (label-blind)
    selector = TrainFitColumnSelector()
    X_train_sel = selector.fit_transform(X_train)
    X_val_sel   = selector.transform(X_val)

    # Model: fresh estimator, PRODUCTION configuration
    model = make_lgbm()
    model.fit(X_train_sel, y_train)          # no eval_set: no early stopping

    probs = model.predict_proba(X_val_sel)[:, 1]

    if len(probs) != len(val_pos):
        raise ValueError(f"prediction count {len(probs)} != {len(val_pos)}")
    if not np.isfinite(probs).all():
        raise ValueError("non-finite probabilities")
    if (probs < 0).any() or (probs > 1).any():
        raise ValueError("probabilities outside [0, 1]")

    return probs, val_pos, selector


# ---------------------------------------------------------------------------
# Load shared inputs
# ---------------------------------------------------------------------------
t0 = time.time()
print("\n=== Step 9.6.3: expanded fingerprint experiments E6-E13 ===")
print(f"started: {datetime.now(timezone.utc).isoformat()}")

dev_lids = load_dev_lids()
y = load_labels(dev_lids)
splits_df = load_splits()

n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
print(f"dev drugs: {len(dev_lids)}  (pos={n_pos}, neg={n_neg}, "
      f"pos_rate={n_pos/len(y):.4f})")

# Collect input hashes: splits, parents, and all feature CSVs used
input_hashes: dict[str, str] = {
    "splits.csv":        sha256(SPLITS_PATH),
    "parents_final.csv": sha256(FINAL_PATH),
}
for exp in EXPERIMENTS:
    for path, _prefix in EXPERIMENT_FEATURES[exp]:
        key = path.name
        if key not in input_hashes:
            input_hashes[key] = sha256(path)

print("Input hashes recorded:")
for k, v in input_hashes.items():
    print(f"  {k}: {v[:16]}...")

OUT_DIR.mkdir(parents=True, exist_ok=True)

pred_rows_all    = []
metric_rows      = []
fold_metric_rows = []
fold_meta_rows   = []

n_folds_done = 0
expected_fits = len(EXPERIMENTS) * len(VALID_SCHEMES) * len(VALID_SEEDS) * N_FOLDS
print(f"expected fits: {expected_fits}")

for exp in EXPERIMENTS:
    exp_t0 = time.time()
    X, feat_names = load_dev_features(exp, dev_lids)   # dev-only loader
    print(f"\n--- {exp}: features {X.shape[1]} "
          f"(matrix {X.shape}) ---")

    for scheme in VALID_SCHEMES:
        for seed in VALID_SEEDS:
            folds = get_fold_indices(splits_df, dev_lids, scheme, seed)

            fold_outputs = []
            for fold_num, (train_pos, val_pos) in enumerate(folds):
                try:
                    probs, positions, selector = run_fold(
                        X, y, train_pos, val_pos)
                except Exception:
                    print(f"\nFATAL: {exp} {scheme} s{seed} fold {fold_num} "
                          f"failed. Stopping (no silent skips).")
                    traceback.print_exc()
                    sys.exit(1)

                fold_outputs.append((probs, positions))
                n_folds_done += 1

                # per-drug prediction rows
                for p, pos in zip(probs, positions):
                    pred_rows_all.append({
                        "experiment": exp, "scheme": scheme, "seed": seed,
                        "fold": fold_num, "ltkb_id": dev_lids[pos],
                        "y_true": int(y[pos]), "y_prob": float(p),
                    })

                # fold-level AUROC
                try:
                    fa = compute_fold_auroc(y[val_pos], probs)
                except ValueError as e:
                    print(f"FATAL: fold AUROC undefined in {exp} {scheme} "
                          f"s{seed} fold {fold_num}: {e}")
                    sys.exit(1)
                fold_metric_rows.append({
                    "experiment": exp, "scheme": scheme, "seed": seed,
                    "fold": fold_num, "n_val": len(val_pos),
                    "fold_auroc": fa,
                })

                # feature-selection metadata
                fold_meta_rows.append({
                    "experiment": exp, "scheme": scheme, "seed": seed,
                    "fold": fold_num,
                    "n_features_in":  int(selector.n_features_in_),
                    "n_features_out": int(selector.n_features_out_),
                    "n_const_removed": len(selector.const_cols_),
                    "n_dup_removed":   len(selector.dup_cols_),
                    "const_cols": ";".join(map(str, selector.const_cols_)),
                    "dup_of": ";".join(
                        f"{k}<-{v}" for k, v in selector.dup_of_.items()),
                })

            # pooled OOF for this (exp, scheme, seed)
            try:
                oof = assemble_oof(fold_outputs, n_dev=len(dev_lids))
            except ValueError as e:
                print(f"FATAL: OOF assembly failed for {exp} {scheme} "
                      f"s{seed}: {e}")
                sys.exit(1)

            try:
                m = compute_metrics(y, oof)
            except ValueError as e:
                print(f"FATAL: metrics undefined for {exp} {scheme} s{seed}: {e}")
                sys.exit(1)

            metric_rows.append({
                "experiment": exp, "scheme": scheme, "seed": seed,
                **{k: float(v) for k, v in m.items()},
            })

    # write per-experiment predictions incrementally
    exp_preds = [r for r in pred_rows_all if r["experiment"] == exp]
    pred_path = OUT_DIR / f"predictions_{exp}.csv"
    pd.DataFrame(exp_preds).to_csv(pred_path, index=False)

    # validate prediction file: row count and no-duplicate OOF per scheme/seed
    pred_df = pd.read_csv(pred_path)
    expected_pred_rows = len(VALID_SCHEMES) * len(VALID_SEEDS) * N_DEV
    if len(pred_df) != expected_pred_rows:
        print(f"FATAL: {exp} predictions has {len(pred_df)} rows, "
              f"expected {expected_pred_rows}")
        sys.exit(1)
    for (sc, sd), grp in pred_df.groupby(["scheme", "seed"]):
        if grp["ltkb_id"].duplicated().any():
            print(f"FATAL: {exp} {sc} s{sd} has duplicate OOF ltkb_ids")
            sys.exit(1)
        if len(grp) != N_DEV:
            print(f"FATAL: {exp} {sc} s{sd} has {len(grp)} rows, "
                  f"expected {N_DEV}")
            sys.exit(1)
    print(f"  {exp} done in {time.time()-exp_t0:.1f}s "
          f"({len(exp_preds)} prediction rows, validated)")

# ---------------------------------------------------------------------------
# Validate total fits
# ---------------------------------------------------------------------------
if n_folds_done != expected_fits:
    print(f"FATAL: completed {n_folds_done} fits, expected {expected_fits}")
    sys.exit(1)
print(f"\n[PASS] All {n_folds_done} folds completed and validated.")

# ---------------------------------------------------------------------------
# Aggregates: seed-level mean/SD per (experiment, scheme)
# ---------------------------------------------------------------------------
metrics_df = pd.DataFrame(metric_rows)
agg_rows = []
for (exp, scheme), grp in metrics_df.groupby(["experiment", "scheme"]):
    row = {"experiment": exp, "scheme": scheme, "n_seeds": len(grp)}
    for k in ["auroc", "auprc", "mcc", "bal_acc", "brier"]:
        row[f"{k}_mean"] = float(grp[k].mean())
        row[f"{k}_sd"]   = float(grp[k].std(ddof=1))
    agg_rows.append(row)
agg_df = pd.DataFrame(agg_rows)

# Validate counts before writing
assert len(metrics_df) == len(EXPERIMENTS) * len(VALID_SCHEMES) * len(VALID_SEEDS), (
    f"metrics_summary has {len(metrics_df)} rows, "
    f"expected {len(EXPERIMENTS) * len(VALID_SCHEMES) * len(VALID_SEEDS)}"
)
assert len(agg_df) == len(EXPERIMENTS) * len(VALID_SCHEMES), (
    f"metrics_summary_seedagg has {len(agg_df)} rows, "
    f"expected {len(EXPERIMENTS) * len(VALID_SCHEMES)}"
)
assert len(fold_meta_rows) == expected_fits, (
    f"fold_metadata has {len(fold_meta_rows)} rows, expected {expected_fits}"
)

metrics_df.to_csv(OUT_DIR / "metrics_summary.csv",         index=False)
agg_df.to_csv(    OUT_DIR / "metrics_summary_seedagg.csv", index=False)
pd.DataFrame(fold_metric_rows).to_csv(OUT_DIR / "fold_metrics.csv",  index=False)
pd.DataFrame(fold_meta_rows  ).to_csv(OUT_DIR / "fold_metadata.csv", index=False)

# ---------------------------------------------------------------------------
# Run config (written last — absence means incomplete run)
# ---------------------------------------------------------------------------
import lightgbm, sklearn, rdkit, scipy  # noqa: E401

# Experiment feature definitions (for reproducibility record)
exp_definitions = {}
for exp in EXPERIMENTS:
    exp_definitions[exp] = [
        {"path": str(path), "prefix": prefix}
        for path, prefix in EXPERIMENT_FEATURES[exp]
    ]

run_config = {
    "step": "9.6.3",
    "description": "Expanded fingerprint experiments E6-E13, fixed-HP baseline",
    "utc_start": datetime.now(timezone.utc).isoformat(),
    "elapsed_seconds": round(time.time() - t0, 1),
    "versions": {
        "python":    sys.version.split()[0],
        "lightgbm":  lightgbm.__version__,
        "numpy":     np.__version__,
        "pandas":    pd.__version__,
        "sklearn":   sklearn.__version__,
        "rdkit":     rdkit.__version__,
        "scipy":     scipy.__version__,
    },
    "lgbm_params": {k: (v if isinstance(v, (int, float, str, type(None)))
                        else str(v))
                    for k, v in LGBM_PARAMS.items()},
    "classification_threshold": CLASSIFICATION_THRESHOLD,
    "schemes": list(VALID_SCHEMES),
    "seeds":   list(VALID_SEEDS),
    "n_folds": N_FOLDS,
    "n_dev":   N_DEV,
    "experiments": EXPERIMENTS,
    "experiment_definitions": exp_definitions,
    "n_fold_fits_total": n_folds_done,
    "input_sha256": input_hashes,
    "oof_sha256": {
        f"predictions_{e}.csv": sha256(OUT_DIR / f"predictions_{e}.csv")
        for e in EXPERIMENTS
    },
    "metrics_sha256": {
        "metrics_summary.csv":        sha256(OUT_DIR / "metrics_summary.csv"),
        "metrics_summary_seedagg.csv":sha256(OUT_DIR / "metrics_summary_seedagg.csv"),
        "fold_metrics.csv":           sha256(OUT_DIR / "fold_metrics.csv"),
        "fold_metadata.csv":          sha256(OUT_DIR / "fold_metadata.csv"),
    },
    "notes": [
        "Pooled OOF AUROC/AUPRC include cross-fold probability comparisons "
        "from separately fitted models (disclosed limitation).",
        "Seed-level SD is split variability, not a confidence interval.",
        "Production LGBM_PARAMS verified unchanged before and after the run.",
        "run_config.json is written last: its absence or incompleteness "
        "signals an incomplete run.",
        "E1-E5 results remain in data/processed/step94/ and are NOT rerun here.",
        "Step 9.5 tuned E3 results remain in data/processed/step95/ and are "
        "reported separately; not mixed with these fixed-HP results.",
    ],
}
with open(OUT_DIR / "run_config.json", "w", encoding="utf-8") as f:
    json.dump(run_config, f, indent=2)

# Post-flight: config still untouched
for key, val in APPROVED_LGBM.items():
    assert LGBM_PARAMS[key] == val, f"LGBM_PARAMS['{key}'] drifted!"
print("[PASS] Post-flight: LGBM_PARAMS unchanged after the run.")

# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------
print("\n=== Pooled OOF metrics (mean +/- SD over 5 seeds) ===")
print("SD is split variability, NOT a confidence interval.")
print(f"{'exp':<4} {'scheme':<12} {'AUROC':>18} {'AUPRC':>18} "
      f"{'Brier':>18}")
print("-" * 80)
for _, r in agg_df.sort_values(["experiment", "scheme"]).iterrows():
    print(f"{r['experiment']:<4} {r['scheme']:<12} "
          f"{r['auroc_mean']:.4f} +/- {r['auroc_sd']:.4f}   "
          f"{r['auprc_mean']:.4f} +/- {r['auprc_sd']:.4f}   "
          f"{r['brier_mean']:.4f} +/- {r['brier_sd']:.4f}")

print(f"\nTotal fold fits: {n_folds_done} (expected {expected_fits})")
print(f"Elapsed: {time.time()-t0:.1f}s")
print(f"\nOutputs written to: {OUT_DIR}")
print("\n=== Step 9.6.3 complete ===")
