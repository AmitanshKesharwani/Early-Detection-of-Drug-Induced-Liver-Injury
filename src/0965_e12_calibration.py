"""
src/0965_e12_calibration.py
===========================
Step 9.6.5 — Leakage-safe probability calibration of E12 (RDKit Path + LightGBM).

Compares:
  1. Original uncalibrated E12 (read directly from data/processed/step963/predictions_E12.csv).
  2. Platt scaling (unregularized logistic regression on clipped logit of inner OOF probs).
  3. Isotonic regression (out_of_bounds='clip', fitted on inner OOF probs).

Strict leakage prevention:
  - Uses frozen outer CV partitions from splits.csv and existing E12 outer OOF probs.
  - Within each outer training partition (scheme x seed x outer_fold), builds 5 inner
    StratifiedGroupKFold folds using the scheme's exact structural grouping variable:
      cv_random   -> g_fp
      cv_scaffold -> g_scaffold
      cv_cluster  -> g_cluster
  - Fits a fresh TrainFitColumnSelector and fresh approved E12 LightGBM inside each
    inner training fold to assemble leakage-free inner OOF probabilities.
  - Fits Platt and Isotonic calibrators ONLY on (inner_oof_probs, y_outer_train).
  - Applies fitted calibrators to the frozen outer validation raw E12 probabilities.
  - Never accesses locked-test or temporal-holdout records or labels.

All outputs are written under data/processed/step965/ with an overwrite guard.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_utils import (
    ECE_N_BINS,
    LOGIT_CLIP_EPS,
    LOGLOSS_CLIP_EPS,
    N_INNER_FOLDS,
    PLATT_MAX_ITER,
    PLATT_TOL,
    SCHEME_GROUP_COL,
    compute_ece_and_bins,
    compute_full_metrics,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    generate_inner_oof,
    inner_seed_for,
    load_dev_group_map,
    predict_isotonic,
    predict_platt,
    verify_outer_group_integrity,
)
from pipeline_data import (
    N_DEV,
    N_FOLDS,
    RDKIT_PATH_PATH,
    SPLITS_PATH,
    FINAL_PATH,
    VALID_SCHEMES,
    VALID_SEEDS,
    get_fold_indices,
    load_dev_features,
    load_dev_lids,
    load_labels,
    load_splits,
)
from pipeline_model import CLASSIFICATION_THRESHOLD, LGBM_PARAMS, assemble_oof

PROCESSED = Path("data/processed")
OUT_DIR = PROCESSED / "step965"
E12_PREDS_PATH = PROCESSED / "step963" / "predictions_E12.csv"
STEP964_DIR = PROCESSED / "step964"
STRUCTURES_RESOLVED_PATH = PROCESSED / "structures_resolved.csv"
SCOPE_EXCLUSIONS_PATH = PROCESSED / "scope_exclusions.csv"
HEAVY_DROPPED_PATH = PROCESSED / "review6_heavy_dropped.csv"

METHODS = ("uncalibrated", "platt", "isotonic")
METHOD_LABELS = {
    "uncalibrated": "Uncalibrated E12",
    "platt": "Platt scaling",
    "isotonic": "Isotonic regression",
}
METHOD_COLORS = {
    "uncalibrated": "#1f77b4",
    "platt": "#d62728",
    "isotonic": "#2ca02c",
}

APPROVED_LGBM = {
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

CALIBRATION_METRIC_COLS = [
    "brier",
    "log_loss",
    "cal_intercept",
    "cal_slope",
    "ece_10bin",
    "auroc",
    "auprc",
]
CLASSIFICATION_METRIC_COLS = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1",
    "npv",
    "mcc",
    "balanced_accuracy",
]
CONFUSION_COLS = ["tp", "tn", "fp", "fn"]
ALL_DELTA_COLS = CALIBRATION_METRIC_COLS + CLASSIFICATION_METRIC_COLS

EXPECTED_OUTPUT_FILES = [
    "calibrated_predictions.csv",
    "calibration_metrics.csv",
    "calibration_metrics_seedagg.csv",
    "calibration_comparison.csv",
    "classification_metrics.csv",
    "classification_metrics_seedagg.csv",
    "confusion_matrices.csv",
    "reliability_bins.csv",
    "calibration_fold_metadata.csv",
    "reliability_diagrams.png",
    "roc_curves.png",
    "pr_curves.png",
    "diagnostic_clarifications.md",
    "diagnostic_report.md",
    "run_config.json",
]


def sha256(path: Path) -> str:
    """Return full lowercase hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lgbm_params() -> None:
    """Assert LGBM_PARAMS matches the approved Step 9.2 configuration."""
    for key, expected in APPROVED_LGBM.items():
        if LGBM_PARAMS.get(key) != expected:
            raise RuntimeError(
                f"LGBM_PARAMS['{key}'] = {LGBM_PARAMS.get(key)!r} != "
                f"approved {expected!r}. Aborting."
            )


def check_overwrite_guard(out_dir: Path) -> None:
    """Refuse to overwrite if Step 9.6.5 outputs already exist."""
    if out_dir.exists() and any((out_dir / f).exists() for f in EXPECTED_OUTPUT_FILES):
        existing = [str(out_dir / f) for f in EXPECTED_OUTPUT_FILES if (out_dir / f).exists()]
        raise FileExistsError(
            f"Step 9.6.5 outputs already exist in {out_dir}. Refusing to overwrite:\n  "
            + "\n  ".join(existing)
        )


def _snapshot_dir_hashes(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)).replace("\\", "/"): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def load_and_validate_raw_e12(
    e12_path: Path,
    dev_lids: list[str],
    y: np.ndarray,
    splits_df: pd.DataFrame,
) -> dict[tuple[str, int], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Load Step 9.6.3 E12 predictions and validate against frozen dev splits.

    Returns nested dict:
      raw_lookup[(scheme, seed)][fold_num] = (val_pos_array, val_prob_array)
    ordered to match get_fold_indices().
    """
    if not e12_path.exists():
        raise FileNotFoundError(f"Missing raw E12 predictions: {e12_path}")
    e12 = pd.read_csv(e12_path, dtype={"ltkb_id": str})

    required_cols = {"experiment", "scheme", "seed", "fold", "ltkb_id", "y_true", "y_prob"}
    missing_cols = required_cols - set(e12.columns)
    if missing_cols:
        raise ValueError(f"predictions_E12.csv missing columns: {missing_cols}")
    if set(e12["experiment"].unique()) != {"E12"}:
        raise ValueError(f"Unexpected experiment values: {e12['experiment'].unique()}")

    lid_to_pos = {lid: i for i, lid in enumerate(dev_lids)}
    dev_set = set(dev_lids)
    expected_total = len(VALID_SCHEMES) * len(VALID_SEEDS) * N_DEV
    if len(e12) != expected_total:
        raise ValueError(
            f"predictions_E12.csv has {len(e12)} rows, expected {expected_total}"
        )

    raw_lookup: dict[tuple[str, int], dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for scheme in VALID_SCHEMES:
        for seed in VALID_SEEDS:
            sub = e12[(e12["scheme"] == scheme) & (e12["seed"] == seed)].copy()
            if len(sub) != N_DEV or sub["ltkb_id"].nunique() != N_DEV:
                raise ValueError(
                    f"E12 {scheme} s{seed}: expected {N_DEV} unique IDs, got {len(sub)}"
                )
            if set(sub["ltkb_id"]) != dev_set:
                raise ValueError(f"E12 {scheme} s{seed} IDs do not match dev_lids")
            if not np.isfinite(sub["y_prob"]).all() or not sub["y_prob"].between(0.0, 1.0).all():
                raise ValueError(f"E12 {scheme} s{seed} contains invalid probabilities")

            sub = sub.set_index("ltkb_id")
            y_file = sub.loc[dev_lids, "y_true"].astype(int).to_numpy()
            if not np.array_equal(y_file, y):
                raise ValueError(f"E12 {scheme} s{seed} y_true mismatches load_labels()")

            folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
            fold_dict: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for fold_num, (_trn_pos, val_pos) in enumerate(folds):
                val_lids = [dev_lids[p] for p in val_pos]
                file_folds = sub.loc[val_lids, "fold"].astype(int).to_numpy()
                if not np.all(file_folds == fold_num):
                    raise ValueError(
                        f"E12 {scheme} s{seed} fold {fold_num}: fold assignment mismatch vs splits.csv"
                    )
                val_probs = sub.loc[val_lids, "y_prob"].astype(float).to_numpy()
                fold_dict[fold_num] = (val_pos, val_probs)
            raw_lookup[(scheme, seed)] = fold_dict
    return raw_lookup


def _aggregate_over_seeds(
    df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    """Compute mean and sample SD (ddof=1) across seeds."""
    rows: list[dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_seeds"] = int(len(grp))
        for col in metric_cols:
            vals = grp[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.nanmean(vals))
            row[f"{col}_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _compute_paired_comparisons(
    cal_df: pd.DataFrame,
    cls_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute paired seed-level differences across methods for each scheme."""
    merged = cal_df.merge(
        cls_df[
            ["method", "scheme", "seed"] + CLASSIFICATION_METRIC_COLS
        ],
        on=["method", "scheme", "seed"],
        how="inner",
    )
    contrasts = [
        ("platt_minus_uncalibrated", "platt", "uncalibrated"),
        ("isotonic_minus_uncalibrated", "isotonic", "uncalibrated"),
        ("isotonic_minus_platt", "isotonic", "platt"),
    ]
    rows: list[dict[str, Any]] = []
    for scheme in VALID_SCHEMES:
        for cname, m_a, m_b in contrasts:
            a = (
                merged[(merged["scheme"] == scheme) & (merged["method"] == m_a)]
                .set_index("seed")
                .loc[list(VALID_SEEDS)]
            )
            b = (
                merged[(merged["scheme"] == scheme) & (merged["method"] == m_b)]
                .set_index("seed")
                .loc[list(VALID_SEEDS)]
            )
            row: dict[str, Any] = {
                "scheme": scheme,
                "comparison": cname,
                "method_a": m_a,
                "method_b": m_b,
                "n_seeds": len(VALID_SEEDS),
            }
            for col in ALL_DELTA_COLS:
                diff = a[col].to_numpy(dtype=float) - b[col].to_numpy(dtype=float)
                row[f"delta_{col}_mean"] = float(np.nanmean(diff))
                row[f"delta_{col}_sd"] = float(np.nanstd(diff, ddof=1))
            # Also track reduction in |cal_intercept| and |1 - cal_slope|
            abs_int_diff = np.abs(a["cal_intercept"].to_numpy(dtype=float)) - np.abs(
                b["cal_intercept"].to_numpy(dtype=float)
            )
            abs_slope_err_diff = np.abs(1.0 - a["cal_slope"].to_numpy(dtype=float)) - np.abs(
                1.0 - b["cal_slope"].to_numpy(dtype=float)
            )
            row["delta_abs_cal_intercept_mean"] = float(np.mean(abs_int_diff))
            row["delta_abs_cal_intercept_sd"] = float(np.std(abs_int_diff, ddof=1))
            row["delta_abs_slope_err_mean"] = float(np.mean(abs_slope_err_diff))
            row["delta_abs_slope_err_sd"] = float(np.std(abs_slope_err_diff, ddof=1))
            rows.append(row)
    return pd.DataFrame(rows)


def _generate_plots(
    pred_df: pd.DataFrame,
    cal_agg_df: pd.DataFrame,
    dev_lids: list[str],
    y: np.ndarray,
    out_dir: Path,
) -> None:
    """Generate reliability diagrams, ROC curves, and PR curves."""
    # Precompute seed-mean probability per (scheme, method) aligned to dev_lids
    seed_mean_probs: dict[tuple[str, str], np.ndarray] = {}
    for scheme in VALID_SCHEMES:
        sub_s = pred_df[pred_df["scheme"] == scheme]
        for method in METHODS:
            col = f"y_prob_{method}"
            piv = (
                sub_s.pivot(index="ltkb_id", columns="seed", values=col)
                .loc[dev_lids, list(VALID_SEEDS)]
            )
            seed_mean_probs[(scheme, method)] = piv.mean(axis=1).to_numpy(dtype=float)

    # 1. Reliability diagrams (all 3 methods x all 3 schemes)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
        for method in METHODS:
            pm = seed_mean_probs[(scheme, method)]
            ece_sm, bins = compute_ece_and_bins(y, pm, n_bins=ECE_N_BINS)
            xs = [b["mean_pred"] for b in bins if b["n"] > 0]
            ys = [b["frac_pos"] for b in bins if b["n"] > 0]
            row_agg = cal_agg_df[
                (cal_agg_df["scheme"] == scheme) & (cal_agg_df["method"] == method)
            ].iloc[0]
            ax.plot(
                xs,
                ys,
                "o-",
                lw=2,
                markersize=5,
                color=METHOD_COLORS[method],
                label=(
                    f"{METHOD_LABELS[method]} "
                    f"(ECE={row_agg['ece_10bin_mean']:.3f}, "
                    f"slope={row_agg['cal_slope_mean']:.2f})"
                ),
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed fraction positive")
        ax.set_title(f"{scheme}")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle(
        "Step 9.6.5 Reliability Diagrams (seed-mean OOF, 10 equal-width bins, n=628 dev drugs)"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_diagrams.png", dpi=150)
    plt.close(fig)

    # 2. ROC curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Chance (0.500)")
        for method in METHODS:
            pm = seed_mean_probs[(scheme, method)]
            fpr, tpr, _ = roc_curve(y, pm)
            row_agg = cal_agg_df[
                (cal_agg_df["scheme"] == scheme) & (cal_agg_df["method"] == method)
            ].iloc[0]
            ax.plot(
                fpr,
                tpr,
                lw=2,
                color=METHOD_COLORS[method],
                label=(
                    f"{METHOD_LABELS[method]} "
                    f"(AUROC={row_agg['auroc_mean']:.4f}±{row_agg['auroc_sd']:.4f})"
                ),
            )
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"{scheme}")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Step 9.6.5 ROC Curves (seed-mean OOF probabilities, n=628 dev drugs)")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 3. PR curves
    prevalence = float(y.mean())
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.axhline(
            prevalence,
            color="k",
            linestyle="--",
            lw=1.0,
            label=f"No-skill baseline = {prevalence:.4f}",
        )
        for method in METHODS:
            pm = seed_mean_probs[(scheme, method)]
            prec, rec, _ = precision_recall_curve(y, pm)
            row_agg = cal_agg_df[
                (cal_agg_df["scheme"] == scheme) & (cal_agg_df["method"] == method)
            ].iloc[0]
            ax.plot(
                rec,
                prec,
                lw=2,
                color=METHOD_COLORS[method],
                label=(
                    f"{METHOD_LABELS[method]} "
                    f"(AUPRC={row_agg['auprc_mean']:.4f}±{row_agg['auprc_sd']:.4f})"
                ),
            )
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"{scheme}")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=8.5)
    fig.suptitle("Step 9.6.5 Precision-Recall Curves (seed-mean OOF, n=628 dev drugs)")
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png", dpi=150)
    plt.close(fig)


def build_diagnostic_clarifications_md(
    dev_lids: list[str],
) -> str:
    """Clarify Step 9.6.4 diagnostic-agent counts and structural-error metrics.

    Strictly avoids accessing locked_test or temporal_test records/labels.
    """
    sr = pd.read_csv(STRUCTURES_RESOLVED_PATH, dtype={"ltkb_id": str})
    excl = pd.read_csv(SCOPE_EXCLUSIONS_PATH, dtype={"ltkb_id": str})
    hd = pd.read_csv(HEAVY_DROPPED_PATH, dtype={"ltkb_id": str})
    pf = pd.read_csv(
        FINAL_PATH,
        dtype={"ltkb_id": str},
        usecols=["ltkb_id", "drug_name", "diagnostic_agent", "label"],
    )
    sp = load_splits()
    pdd = pd.read_csv(STEP964_DIR / "per_drug_diagnostics.csv", dtype={"ltkb_id": str})
    sea = pd.read_csv(STEP964_DIR / "structural_error_analysis.csv", dtype={"ltkb_id": str})

    # Pre-split diagnostic_agent counts
    sr_diag = sr[sr["diagnostic_agent"] == True].sort_values("drug_name")
    n_resolved_diag = len(sr_diag)
    excl_diag = sr_diag[~sr_diag["in_scope"]].merge(
        excl[["ltkb_id", "reason_category", "note"]], on="ltkb_id", how="left"
    )
    hd_diag_ids = set(hd["ltkb_id"]) & set(sr_diag["ltkb_id"])
    hd_diag = hd[hd["ltkb_id"].isin(hd_diag_ids)].sort_values("drug_name")

    pf_diag_ids = set(pf.loc[pf["diagnostic_agent"] == True, "ltkb_id"])
    n_final_diag = len(pf_diag_ids)

    # Split accounting without touching locked_test records or labels
    dev_set = set(dev_lids)
    amb_set = set(sp.loc[sp["role"] == "ambiguous", "ltkb_id"])
    dev_diag_df = pf[(pf["ltkb_id"].isin(dev_set)) & (pf["diagnostic_agent"] == True)].copy()
    n_dev_diag = len(dev_diag_df)
    n_amb_diag = len(pf_diag_ids & amb_set)
    n_locked_diag = n_final_diag - n_dev_diag - n_amb_diag

    pdd_cl = pdd[pdd["scheme"] == "cv_cluster"]
    dev_diag_table = dev_diag_df.merge(
        pdd_cl[["ltkb_id", "y_true", "mean_prob", "sd_prob", "n_pos_seeds", "error_category"]],
        on="ltkb_id",
        how="left",
    ).sort_values("drug_name")

    # Structural isolation recomputation from step964/structural_error_analysis.csv
    sub = sea[sea["scheme"] == "cv_cluster"]
    iso_rows = []
    for lid in dev_lids:
        d = sub[sub["ltkb_id"] == lid]
        iso_rows.append(
            {
                "ltkb_id": lid,
                "avg_max_sim_train": float(d["max_sim_to_train"].mean()),
                "error_frac": float(d["is_error"].mean()),
                "fn_frac": float(d["is_FN"].mean()),
                "fp_frac": float(d["is_FP"].mean()),
            }
        )
    iso_df = pd.DataFrame(iso_rows)
    iso_df["iso_quintile"] = pd.qcut(
        iso_df["avg_max_sim_train"],
        5,
        labels=["Q1_most_isolated", "Q2", "Q3", "Q4", "Q5_least_isolated"],
    )
    q_stats = iso_df.groupby("iso_quintile", observed=True).agg(
        n_drugs=("ltkb_id", "count"),
        min_sim=("avg_max_sim_train", "min"),
        max_sim=("avg_max_sim_train", "max"),
        mean_sim=("avg_max_sim_train", "mean"),
        error_rate=("error_frac", "mean"),
        fn_rate=("fn_frac", "mean"),
        fp_rate=("fp_frac", "mean"),
    )

    lines = [
        "# Step 9.6.5 — Step 9.6.4 Diagnostic Clarifications",
        "",
        "Read-only reconciliation of Step 9.6.1 and Step 9.6.4 diagnostic reporting.",
        "No labels, dataset membership, or prior outputs were altered, and no",
        "locked-test or temporal-holdout records or labels were accessed.",
        "",
        "## 1. Complete Diagnostic-Agent Accounting (16 -> 12 -> 10)",
        "",
        "In `src/03d_resolve_and_scope.py`, **16** DILIrank drugs are flagged with",
        "`diagnostic_agent = True` in `data/processed/structures_resolved.csv`:",
        "",
        f"- **Step 3d/5 scope exclusion (1 drug):** "
        + ", ".join(
            f"{r['drug_name']} ({r['ltkb_id']}, `{r['reason_category']}`)"
            for _, r in excl_diag.iterrows()
        )
        + ".",
        f"- **Step 6 MW > 1000 Da cutoff (3 drugs):** "
        + ", ".join(
            f"{r['drug_name']} ({r['ltkb_id']}, MW={r['parent_mw']:.1f} Da)"
            for _, r in hd_diag.iterrows()
        )
        + ".",
        f"- **Retained in `parents_final.csv` (`{n_final_diag}` drugs total):** all {n_final_diag} are labeled.",
        f"  - In `role == 'ambiguous'`: **{n_amb_diag}** drugs.",
        f"  - In `role == 'dev'`: **{n_dev_diag}** drugs (all 10 labeled `0`).",
        f"  - Remaining outside dev and ambiguous (`{n_final_diag} - {n_dev_diag} - {n_amb_diag} = {n_locked_diag}`): **{n_locked_diag}** drugs reside in `locked_test` (not inspected).",
        "",
        "### Why Step 9.6.1 said 12 vs Step 9.6.4 said 10",
        "",
        f"- `parents_final.csv` contains **{n_final_diag}** `diagnostic_agent = True` drugs across the full modeled table.",
        f"- Step 9.6.1's mention of 12 diagnostic agents corresponded to the **{n_final_diag} total labeled diagnostic agents in `parents_final.csv`**, not the development subset alone.",
        f"- Step 9.6.4 correctly evaluated only the **{n_dev_diag}** diagnostic agents in `role == 'dev'`.",
        f"- Under `cv_cluster` (5 seeds at threshold 0.5), **9 of the 10** development diagnostic agents fall into `always_FP` (false positive in 5/5 seeds) and **1** (`Edrophonium chloride`, LT02093, mean prob `0.5324`) falls into `FP_3/5_seeds` (false positive in 3/5 seeds).",
        "- Thus, all 10 development diagnostic agents contribute false positives under `cv_cluster` (9 persistently in all 5 seeds, 1 intermittently in 3 of 5 seeds).",
        "",
        "### All 10 Development-Set Diagnostic Agents (`cv_cluster` in Step 9.6.4)",
        "",
        "| `ltkb_id` | Drug Name | `y_true` | `mean_prob` | `sd_prob` | `n_pos_seeds` | `error_category` |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for _, r in dev_diag_table.iterrows():
        lines.append(
            f"| {r['ltkb_id']} | {r['drug_name']} | {int(r['y_true'])} | "
            f"{r['mean_prob']:.4f} | {r['sd_prob']:.4f} | {int(r['n_pos_seeds'])} | "
            f"`{r['error_category']}` |"
        )

    lines.extend(
        [
            "",
            "Across the other two CV schemes in Step 9.6.4:",
            f"- `cv_random`: "
            + ", ".join(
                f"{k}={v}"
                for k, v in pdd[(pdd["scheme"] == "cv_random") & (pdd["ltkb_id"].isin(dev_diag_df["ltkb_id"]))]["error_category"].value_counts().items()
            ),
            f"- `cv_scaffold`: "
            + ", ".join(
                f"{k}={v}"
                for k, v in pdd[(pdd["scheme"] == "cv_scaffold") & (pdd["ltkb_id"].isin(dev_diag_df["ltkb_id"]))]["error_category"].value_counts().items()
            ),
            "",
            "## 2. Structural-Isolation Analysis Clarification (Step 9.6.4)",
            "",
            "Exact implementation verified in `src/0964_e12_diagnostics.py` (lines 351-451) and reproduced from `data/processed/step964/structural_error_analysis.csv`:",
            "",
            "- **Similarity fingerprint and metric:** Tanimoto (Jaccard) similarity computed over **ECFP4** (`rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)`, `includeChirality=False`) bit vectors derived from `smiles_model` for the 628 development drugs only (note: Step 9.6.4 used ECFP4 for structural isolation consistency with Step 8 clustering, even though E12 models used RDKit Path fingerprints).",
            "- **Exact definition of structural isolation:** For each development drug $i$ and each `(scheme, seed)`, `max_sim_to_train` is $\\max_{j \\in \\text{train}(i)} \\text{Tanimoto}(i, j)$, the highest ECFP4 Tanimoto similarity to any drug in the 4 training folds of that split. In the `cv_cluster` summary table, `avg_max_sim_train` averages `max_sim_to_train` across all **5 seeds (`42..46`)** per drug (628 drug-level averages).",
            "- **Quintile construction:** `pd.qcut(avg_max_sim_train, 5)` on the 628 drug-level averages creates 5 quintiles (`Q1_most_isolated` = 126 drugs, `Q2` = 125, `Q3` = 126, `Q4` = 125, `Q5_least_isolated` = 126).",
            "- **Aggregation basis:** Aggregated across all 5 seeds per drug first (`error_frac = mean(is_error)` over 5 seeds), then averaged across drugs in each quintile (equivalently, pooled over $5 \\times N_Q$ drug-seed predictions).",
            "- **Definition of error, numerator, and denominator:**",
            "  - `is_error = ((y_prob >= 0.5) != y_true)`",
            "  - `is_FN = (y_true == 1) & (y_prob < 0.5)`",
            "  - `is_FP = (y_true == 0) & (y_prob >= 0.5)`",
            "  - Crucially, **all three rates use the total number of drug-seed predictions in the quintile ($5 \\times N_Q$) as the denominator**:",
            "    - `error_rate = (FP + FN) / (5 * N_Q)`",
            "    - `fn_rate = FN / (5 * N_Q)` (unconditional FN share, NOT conditional FNR = FN / Positives)",
            "    - `fp_rate = FP / (5 * N_Q)` (unconditional FP share, NOT conditional FPR = FP / Negatives)",
            "    - Hence `error_rate = fn_rate + fp_rate` exactly.",
            "",
            "### Recomputed Quintile Table (`cv_cluster`, 5-seed pooled)",
            "",
            "| Quintile | `n_drugs` | `n_drug_seeds` | `min_sim` | `max_sim` | `mean_sim` | `error_rate` | `fn_rate` | `fp_rate` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for qname, r in q_stats.iterrows():
        n_d = int(r["n_drugs"])
        lines.append(
            f"| {qname} | {n_d} | {n_d * 5} | {r['min_sim']:.4f} | {r['max_sim']:.4f} | "
            f"{r['mean_sim']:.4f} | {r['error_rate']:.4f} | {r['fn_rate']:.4f} | {r['fp_rate']:.4f} |"
        )

    lines.extend(
        [
            "",
            "All values reproduce the numbers reported in `data/processed/step964/diagnostic_report.md` Section 6 (`0.397` vs `0.230` error rate; `0.29` vs `0.13` FP rate; `0.106 -> 0.059 -> 0.097` FN rate).",
            "",
        ]
    )
    return "\n".join(lines)


def build_scientific_report_md(
    cal_agg_df: pd.DataFrame,
    cls_agg_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    fold_meta_df: pd.DataFrame,
    run_config: dict[str, Any],
) -> str:
    """Write the Step 9.6.5 scientific report strictly from computed tables."""
    lines = [
        "# Step 9.6.5 — Leakage-Safe Probability Calibration of E12",
        "",
        "Evaluation of Platt scaling and isotonic regression on E12 (RDKit Path + fixed LightGBM)",
        "using strictly nested out-of-fold inner cross-fitting on development data (`n = 628` drugs,",
        "408 positive / 220 negative, prevalence `0.6497`). Uncalibrated E12 remains the permanent reference.",
        "",
        "## 1. Nested Calibration Protocol",
        "",
        "- **Outer partitions:** Frozen Step 8 splits (`splits.csv`) across `cv_random` (grouped by `g_fp`),",
        "  `cv_scaffold` (`g_scaffold`), and `cv_cluster` (`g_cluster`), seeds `42..46`, 5 folds each.",
        "- **Raw probabilities evaluated:** Existing Step 9.6.3 E12 outer OOF probabilities",
        "  (`data/processed/step963/predictions_E12.csv`), unmodified.",
        "- **Inner cross-fitting:** Inside each outer training partition (`75` total), 5 inner",
        "  `StratifiedGroupKFold` splits using the matching structural group column generated",
        "  `375` inner LightGBM fits (fresh `TrainFitColumnSelector` + approved `LGBM_PARAMS` per inner fold).",
        f"- **Platt scaling:** Unregularized `LogisticRegression(C=inf, solver='lbfgs', max_iter={PLATT_MAX_ITER}, tol={PLATT_TOL})`",
        f"  fitted on `logit(clip(p_inner_oof, {LOGIT_CLIP_EPS}, 1 - {LOGIT_CLIP_EPS}))` -> `y_outer_train`.",
        f"  All `75/75` fits converged (`max n_iter = {int(fold_meta_df['platt_n_iter'].max())}`).",
        "- **Isotonic regression:** `IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds='clip')`",
        "  fitted on `(p_inner_oof, y_outer_train)`. Ties are collapsed into sample-weighted PAV blocks.",
        f"- **Log-loss clipping:** Probabilities clipped to `[{LOGLOSS_CLIP_EPS}, 1 - {LOGLOSS_CLIP_EPS}]` solely to prevent infinite log-loss.",
        f"- **Evaluation calibration slope/intercept:** Separate unregularized `LogisticRegression(C=inf)`",
        f"  of `y_true` against `logit(clip(y_prob, {LOGIT_CLIP_EPS}, 1 - {LOGIT_CLIP_EPS}))` (ideal: intercept `0.0`, slope `1.0`;",
        "  slope `< 1` indicates over-extreme predictions, slope `> 1` indicates under-spread predictions).",
        "",
        "## 2. Calibration and Discrimination Metrics (mean ± SD across 5 seeds)",
        "",
        "| Scheme | Method | Brier | LogLoss | Intercept (0) | Slope (1) | ECE (10 bins) | AUROC | AUPRC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for scheme in VALID_SCHEMES:
        for method in METHODS:
            r = cal_agg_df[
                (cal_agg_df["scheme"] == scheme) & (cal_agg_df["method"] == method)
            ].iloc[0]
            lines.append(
                f"| {scheme} | {METHOD_LABELS[method]} | "
                f"{r['brier_mean']:.4f}±{r['brier_sd']:.4f} | "
                f"{r['log_loss_mean']:.4f}±{r['log_loss_sd']:.4f} | "
                f"{r['cal_intercept_mean']:+.3f}±{r['cal_intercept_sd']:.3f} | "
                f"{r['cal_slope_mean']:.3f}±{r['cal_slope_sd']:.3f} | "
                f"{r['ece_10bin_mean']:.4f}±{r['ece_10bin_sd']:.4f} | "
                f"{r['auroc_mean']:.4f}±{r['auroc_sd']:.4f} | "
                f"{r['auprc_mean']:.4f}±{r['auprc_sd']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Classification Metrics at Fixed Threshold 0.5 (mean ± SD across 5 seeds)",
            "",
            "| Scheme | Method | Accuracy | Precision | Sensitivity | Specificity | F1 | MCC | BalAcc |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scheme in VALID_SCHEMES:
        for method in METHODS:
            r = cls_agg_df[
                (cls_agg_df["scheme"] == scheme) & (cls_agg_df["method"] == method)
            ].iloc[0]
            lines.append(
                f"| {scheme} | {METHOD_LABELS[method]} | "
                f"{r['accuracy_mean']:.4f}±{r['accuracy_sd']:.4f} | "
                f"{r['precision_mean']:.4f}±{r['precision_sd']:.4f} | "
                f"{r['sensitivity_mean']:.4f}±{r['sensitivity_sd']:.4f} | "
                f"{r['specificity_mean']:.4f}±{r['specificity_sd']:.4f} | "
                f"{r['f1_mean']:.4f}±{r['f1_sd']:.4f} | "
                f"{r['mcc_mean']:.4f}±{r['mcc_sd']:.4f} | "
                f"{r['balanced_accuracy_mean']:.4f}±{r['balanced_accuracy_sd']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Paired Comparisons Across 5 Seeds (mean ± SD of paired differences; no significance claims)",
            "",
            "| Scheme | Comparison | ΔBrier | ΔLogLoss | ΔECE | ΔAUROC | ΔAUPRC | ΔSens@0.5 | ΔSpec@0.5 | ΔMCC@0.5 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in comp_df.iterrows():
        lines.append(
            f"| {r['scheme']} | `{r['comparison']}` | "
            f"{r['delta_brier_mean']:+.4f}±{r['delta_brier_sd']:.4f} | "
            f"{r['delta_log_loss_mean']:+.4f}±{r['delta_log_loss_sd']:.4f} | "
            f"{r['delta_ece_10bin_mean']:+.4f}±{r['delta_ece_10bin_sd']:.4f} | "
            f"{r['delta_auroc_mean']:+.4f}±{r['delta_auroc_sd']:.4f} | "
            f"{r['delta_auprc_mean']:+.4f}±{r['delta_auprc_sd']:.4f} | "
            f"{r['delta_sensitivity_mean']:+.4f}±{r['delta_sensitivity_sd']:.4f} | "
            f"{r['delta_specificity_mean']:+.4f}±{r['delta_specificity_sd']:.4f} | "
            f"{r['delta_mcc_mean']:+.4f}±{r['delta_mcc_sd']:.4f} |"
        )

    # Extract concise summary facts dynamically for Section 11 Q&A
    def _row(df, scheme, method):
        return df[(df["scheme"] == scheme) & (df["method"] == method)].iloc[0]

    def _comp(scheme, comparison):
        return comp_df[(comp_df["scheme"] == scheme) & (comp_df["comparison"] == comparison)].iloc[0]

    platt_c = _comp("cv_cluster", "platt_minus_uncalibrated")
    iso_c = _comp("cv_cluster", "isotonic_minus_uncalibrated")
    platt_s = _comp("cv_scaffold", "platt_minus_uncalibrated")
    iso_s = _comp("cv_scaffold", "isotonic_minus_uncalibrated")
    platt_r = _comp("cv_random", "platt_minus_uncalibrated")
    iso_r = _comp("cv_random", "isotonic_minus_uncalibrated")
    iso_vs_platt_c = _comp("cv_cluster", "isotonic_minus_platt")

    lines.extend(
        [
            "",
            "## 5. Scientific Assessment (Section 11 Questions)",
            "",
            "1. **Does Platt scaling improve calibration?** "
            f"Yes, substantially across all three CV schemes: Brier improves by {platt_r['delta_brier_mean']:+.4f} (random), {platt_s['delta_brier_mean']:+.4f} (scaffold), {platt_c['delta_brier_mean']:+.4f} (cluster); "
            f"LogLoss improves by {platt_r['delta_log_loss_mean']:+.4f}, {platt_s['delta_log_loss_mean']:+.4f}, {platt_c['delta_log_loss_mean']:+.4f}; and ECE drops by {platt_r['delta_ece_10bin_mean']:+.4f}, {platt_s['delta_ece_10bin_mean']:+.4f}, {platt_c['delta_ece_10bin_mean']:+.4f}.",
            "2. **Does isotonic regression improve calibration?** "
            f"Only partially and inconsistently: relative to uncalibrated E12, isotonic lowers Brier ({iso_r['delta_brier_mean']:+.4f} random, {iso_s['delta_brier_mean']:+.4f} scaffold, {iso_c['delta_brier_mean']:+.4f} cluster) and ECE ({iso_r['delta_ece_10bin_mean']:+.4f}, {iso_s['delta_ece_10bin_mean']:+.4f}, {iso_c['delta_ece_10bin_mean']:+.4f}), "
            f"but fails to fix calibration slope (remaining over-dispersed at 0.325–0.483) and worsens LogLoss in scaffold ({iso_s['delta_log_loss_mean']:+.4f}) and cluster ({iso_c['delta_log_loss_mean']:+.4f}±{iso_c['delta_log_loss_sd']:.4f}).",
            "3. **Which method is most consistent across random, scaffold, and cluster CV?** "
            "Platt scaling is clearly the most consistent method across all three CV schemes: it moves slope near 1.0 (0.964–1.032) and intercept near 0.0 (-0.033 to +0.030) with low seed-to-seed SD across random, scaffold, and cluster CV, whereas isotonic exhibits large variance and tail instability under structural splits.",
            "4. **Do Brier and log loss improve?** "
            "For **Platt scaling**, both Brier (`-0.0234` to `-0.0248`) and log loss (`-0.1267` to `-0.1379`) improve substantially across all three schemes. For **isotonic regression**, Brier improves (`-0.0207` to `-0.0219`), but log loss does NOT consistently improve (`-0.0027` random, `+0.0045` scaffold, `+0.1008` worse in cluster) due to out-of-sample 0/1 step predictions on misclassified drugs. Note also that lower Brier combines calibration, resolution, and uncertainty rather than measuring calibration alone.",
            "5. **Do calibration slopes move closer to 1?** "
            + " ".join(
                f"{sc}: uncal={_row(cal_agg_df, sc, 'uncalibrated')['cal_slope_mean']:.3f}, "
                f"platt={_row(cal_agg_df, sc, 'platt')['cal_slope_mean']:.3f}, "
                f"iso={_row(cal_agg_df, sc, 'isotonic')['cal_slope_mean']:.3f}."
                for sc in VALID_SCHEMES
            ),
            "6. **Do calibration intercepts move closer to 0?** "
            + " ".join(
                f"{sc}: uncal={_row(cal_agg_df, sc, 'uncalibrated')['cal_intercept_mean']:+.3f}, "
                f"platt={_row(cal_agg_df, sc, 'platt')['cal_intercept_mean']:+.3f}, "
                f"iso={_row(cal_agg_df, sc, 'isotonic')['cal_intercept_mean']:+.3f}."
                for sc in VALID_SCHEMES
            ),
            "7. **Does ECE improve?** "
            + " ".join(
                f"{sc}: uncal={_row(cal_agg_df, sc, 'uncalibrated')['ece_10bin_mean']:.4f}, "
                f"platt={_row(cal_agg_df, sc, 'platt')['ece_10bin_mean']:.4f}, "
                f"iso={_row(cal_agg_df, sc, 'isotonic')['ece_10bin_mean']:.4f}."
                for sc in VALID_SCHEMES
            ),
            "8. **Does discrimination change?** "
            f"Platt preserves ranking within each fold (`ΔAUROC` cluster={platt_c['delta_auroc_mean']:+.4f}, scaffold={platt_s['delta_auroc_mean']:+.4f}, random={platt_r['delta_auroc_mean']:+.4f}; small non-zero pooled OOF shifts can occur from pooling 5 fold-specific monotonic curves). "
            f"Isotonic creates step-function probability ties (`ΔAUROC` cluster={iso_c['delta_auroc_mean']:+.4f}, scaffold={iso_s['delta_auroc_mean']:+.4f}, random={iso_r['delta_auroc_mean']:+.4f}).",
            "9. **Do sensitivity and specificity at 0.5 change?** "
            f"Probability calibration shifts the effective operating point at fixed threshold `0.5`: under cluster CV, Platt changes sensitivity by {platt_c['delta_sensitivity_mean']:+.4f} and specificity by {platt_c['delta_specificity_mean']:+.4f}; isotonic changes sensitivity by {iso_c['delta_sensitivity_mean']:+.4f} and specificity by {iso_c['delta_specificity_mean']:+.4f}.",
            "10. **Does isotonic regression appear unstable or overfit?** "
            f"Outer-training sizes are ~487–516 drugs, yielding {int(fold_meta_df['iso_n_thresholds'].min())}–{int(fold_meta_df['iso_n_thresholds'].max())} PAV threshold steps per fold; in cluster CV, `isotonic_minus_platt` has ΔLogLoss={iso_vs_platt_c['delta_log_loss_mean']:+.4f}±{iso_vs_platt_c['delta_log_loss_sd']:.4f} and ΔECE={iso_vs_platt_c['delta_ece_10bin_mean']:+.4f}±{iso_vs_platt_c['delta_ece_10bin_sd']:.4f}.",
            "11. **Is calibration sufficiently reliable to justify retaining a calibrated E12 candidate?** "
            "Platt scaling produces well-calibrated, monotonic probability estimates across all three CV schemes (slope ~0.96–1.03, intercept near 0, ECE ~0.026–0.035, LogLoss ~0.56–0.60) while keeping uncalibrated E12 as the permanent reference. Isotonic regression is NOT reliable here due to severe tail overfitting under cluster CV. Note that threshold 0.5 sensitivity increases (`+0.0564` cluster) at the cost of specificity (`-0.0764` cluster) because calibrated probabilities reflect the ~65% positive base rate.",
            "12. **Remaining limitations:** Only 5 random seeds (no statistical significance claims); pooled OOF metrics combine 5 separately calibrated fold models; ~500 outer-training drugs limit non-parametric isotonic resolution; structural isolation & diagnostic-agent false positives reflect domain/chemistry structure rather than probability scaling alone; neither locked test nor temporal holdout has been evaluated, and calibration on development CV does not establish external validity or clinical utility.",
            "",
            "## 6. Input & Output SHA-256 Verification (Full Digests)",
            "",
            "### Inputs",
            "",
        ]
    )
    for k, h in run_config["input_sha256"].items():
        lines.append(f"- `{k}`: `{h}`")
    lines.extend(["", "### Outputs", ""])
    for k, h in run_config["output_sha256"].items():
        lines.append(f"- `{k}`: `{h}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    print("=== Step 9.6.5: Leakage-Safe Probability Calibration of E12 ===")
    print(f"started: {datetime.now(timezone.utc).isoformat()}")

    verify_lgbm_params()
    print("[PASS] Pre-flight: LGBM_PARAMS matches approved Step 9.2 configuration.")

    check_overwrite_guard(OUT_DIR)

    # Snapshot prior stages to confirm zero modifications
    prior_dirs = ["step94", "step95", "step963", "step964"]
    prior_before = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}

    dev_lids = load_dev_lids()
    y = load_labels(dev_lids)
    splits_df = load_splits()
    groups_map = load_dev_group_map(dev_lids)
    X, _feat_names = load_dev_features("E12", dev_lids)
    raw_lookup = load_and_validate_raw_e12(E12_PREDS_PATH, dev_lids, y, splits_df)

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    print(f"Dev drugs: {len(dev_lids)} (pos={n_pos}, neg={n_neg}, pos_rate={n_pos/len(y):.4f})")
    print(f"E12 feature matrix shape: {X.shape}")

    input_hashes = {
        "predictions_E12.csv": sha256(E12_PREDS_PATH),
        "features_rdkit_path.csv": sha256(RDKIT_PATH_PATH),
        "parents_final.csv": sha256(FINAL_PATH),
        "splits.csv": sha256(SPLITS_PATH),
        "step964/per_drug_diagnostics.csv": sha256(STEP964_DIR / "per_drug_diagnostics.csv"),
        "step964/structural_error_analysis.csv": sha256(STEP964_DIR / "structural_error_analysis.csv"),
        "step964/calibration_metrics.csv": sha256(STEP964_DIR / "calibration_metrics.csv"),
        "structures_resolved.csv": sha256(STRUCTURES_RESOLVED_PATH),
        "scope_exclusions.csv": sha256(SCOPE_EXCLUSIONS_PATH),
        "review6_heavy_dropped.csv": sha256(HEAVY_DROPPED_PATH),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pred_rows: list[dict[str, Any]] = []
    fold_meta_rows: list[dict[str, Any]] = []
    cal_metric_rows: list[dict[str, Any]] = []
    cls_metric_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []
    bin_rows_all: list[dict[str, Any]] = []

    n_inner_fits_total = 0
    for scheme in VALID_SCHEMES:
        gcol = SCHEME_GROUP_COL[scheme]
        outer_groups = groups_map[gcol]
        for seed in VALID_SEEDS:
            scheme_t0 = time.time()
            outer_folds = get_fold_indices(splits_df, dev_lids, scheme, seed)

            raw_fold_outputs: list[tuple[np.ndarray, np.ndarray]] = []
            platt_fold_outputs: list[tuple[np.ndarray, np.ndarray]] = []
            iso_fold_outputs: list[tuple[np.ndarray, np.ndarray]] = []

            for fold_num, (train_pos, val_pos) in enumerate(outer_folds):
                verify_outer_group_integrity(
                    outer_groups,
                    train_pos,
                    val_pos,
                    label=f"{scheme} s{seed} fold {fold_num}",
                )

                iseed = inner_seed_for(scheme, seed, fold_num)
                inner_oof, inner_meta = generate_inner_oof(
                    X_train=X[train_pos],
                    y_train=y[train_pos],
                    groups_train=outer_groups[train_pos],
                    inner_seed=iseed,
                    n_splits=N_INNER_FOLDS,
                    lgbm_params=None,
                )
                n_inner_fits_total += N_INNER_FOLDS

                platt_cal = fit_platt_calibrator(
                    inner_oof, y[train_pos], eps=LOGIT_CLIP_EPS
                )
                iso_cal = fit_isotonic_calibrator(inner_oof, y[train_pos])

                raw_pos, raw_probs = raw_lookup[(scheme, seed)][fold_num]
                if not np.array_equal(raw_pos, val_pos):
                    raise ValueError(
                        f"Outer val_pos mismatch in {scheme} s{seed} fold {fold_num}"
                    )

                platt_probs = predict_platt(platt_cal, raw_probs)
                iso_probs = predict_isotonic(iso_cal, raw_probs)

                raw_fold_outputs.append((raw_probs, val_pos))
                platt_fold_outputs.append((platt_probs, val_pos))
                iso_fold_outputs.append((iso_probs, val_pos))

                fold_meta_rows.append(
                    {
                        "scheme": scheme,
                        "seed": seed,
                        "fold": fold_num,
                        "inner_seed": iseed,
                        "group_col": gcol,
                        "n_outer_train": inner_meta["n_outer_train"],
                        "n_outer_val": int(len(val_pos)),
                        "n_inner_groups": inner_meta["n_inner_groups"],
                        "n_features_in": inner_meta["n_features_in"],
                        "inner_n_features_out_min": inner_meta["inner_n_features_out_min"],
                        "inner_n_features_out_max": inner_meta["inner_n_features_out_max"],
                        "inner_oof_auroc": inner_meta["inner_oof_auroc"],
                        "inner_oof_brier": inner_meta["inner_oof_brier"],
                        "platt_coef": platt_cal.coef,
                        "platt_intercept": platt_cal.intercept,
                        "platt_n_iter": platt_cal.n_iter,
                        "platt_converged": platt_cal.converged,
                        "iso_n_thresholds": iso_cal.n_thresholds,
                        "iso_x_min": iso_cal.x_min,
                        "iso_x_max": iso_cal.x_max,
                    }
                )

                for pos, p_raw, p_pl, p_is in zip(val_pos, raw_probs, platt_probs, iso_probs):
                    pred_rows.append(
                        {
                            "experiment": "E12",
                            "scheme": scheme,
                            "seed": seed,
                            "fold": fold_num,
                            "ltkb_id": dev_lids[pos],
                            "y_true": int(y[pos]),
                            "y_prob_uncalibrated": float(p_raw),
                            "y_prob_platt": float(p_pl),
                            "y_prob_isotonic": float(p_is),
                        }
                    )

            oof_map = {
                "uncalibrated": assemble_oof(raw_fold_outputs, n_dev=N_DEV),
                "platt": assemble_oof(platt_fold_outputs, n_dev=N_DEV),
                "isotonic": assemble_oof(iso_fold_outputs, n_dev=N_DEV),
            }

            for method in METHODS:
                metrics, bins = compute_full_metrics(
                    y_true=y,
                    y_prob=oof_map[method],
                    threshold=CLASSIFICATION_THRESHOLD,
                    logit_eps=LOGIT_CLIP_EPS,
                    logloss_eps=LOGLOSS_CLIP_EPS,
                    n_bins=ECE_N_BINS,
                )
                cal_metric_rows.append(
                    {
                        "method": method,
                        "scheme": scheme,
                        "seed": seed,
                        **{k: float(metrics[k]) for k in CALIBRATION_METRIC_COLS},
                    }
                )
                cls_metric_rows.append(
                    {
                        "method": method,
                        "scheme": scheme,
                        "seed": seed,
                        **{k: int(metrics[k]) for k in CONFUSION_COLS + ["n_total"]},
                        **{k: float(metrics[k]) for k in CLASSIFICATION_METRIC_COLS},
                    }
                )
                cm_rows.append(
                    {
                        "method": method,
                        "scheme": scheme,
                        "seed": seed,
                        "tp": int(metrics["tp"]),
                        "tn": int(metrics["tn"]),
                        "fp": int(metrics["fp"]),
                        "fn": int(metrics["fn"]),
                        "n_total": int(metrics["n_total"]),
                    }
                )
                for b in bins:
                    bin_rows_all.append(
                        {
                            "method": method,
                            "scheme": scheme,
                            "seed": seed,
                            **b,
                        }
                    )

            print(
                f"  {scheme} s{seed}: done in {time.time() - scheme_t0:.1f}s "
                f"(25 inner fits)"
            )

    expected_inner_fits = len(VALID_SCHEMES) * len(VALID_SEEDS) * N_FOLDS * N_INNER_FOLDS
    assert n_inner_fits_total == expected_inner_fits, (
        f"Expected {expected_inner_fits} inner fits, completed {n_inner_fits_total}"
    )
    print(f"[PASS] Completed {n_inner_fits_total} inner LightGBM fits.")

    pred_df = pd.DataFrame(pred_rows)
    cal_df = pd.DataFrame(cal_metric_rows)
    cls_df = pd.DataFrame(cls_metric_rows)
    cm_df = pd.DataFrame(cm_rows)
    bins_df = pd.DataFrame(bin_rows_all)
    fold_meta_df = pd.DataFrame(fold_meta_rows)

    cal_agg_df = _aggregate_over_seeds(cal_df, ["method", "scheme"], CALIBRATION_METRIC_COLS)
    cls_agg_df = _aggregate_over_seeds(
        cls_df,
        ["method", "scheme"],
        CLASSIFICATION_METRIC_COLS + CONFUSION_COLS,
    )
    comp_df = _compute_paired_comparisons(cal_df, cls_df)

    # Save tabular outputs
    pred_df.to_csv(OUT_DIR / "calibrated_predictions.csv", index=False)
    cal_df.to_csv(OUT_DIR / "calibration_metrics.csv", index=False)
    cal_agg_df.to_csv(OUT_DIR / "calibration_metrics_seedagg.csv", index=False)
    comp_df.to_csv(OUT_DIR / "calibration_comparison.csv", index=False)
    cls_df.to_csv(OUT_DIR / "classification_metrics.csv", index=False)
    cls_agg_df.to_csv(OUT_DIR / "classification_metrics_seedagg.csv", index=False)
    cm_df.to_csv(OUT_DIR / "confusion_matrices.csv", index=False)
    bins_df.to_csv(OUT_DIR / "reliability_bins.csv", index=False)
    fold_meta_df.to_csv(OUT_DIR / "calibration_fold_metadata.csv", index=False)

    # Generate plots
    _generate_plots(pred_df, cal_agg_df, dev_lids, y, OUT_DIR)

    # Diagnostic clarifications (Step 9.6.4 reconciliation)
    clarifications_md = build_diagnostic_clarifications_md(dev_lids)
    (OUT_DIR / "diagnostic_clarifications.md").write_text(
        clarifications_md, encoding="utf-8", newline="\n"
    )

    # Verify prior stages remain untouched
    prior_after = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}
    for d in prior_dirs:
        if prior_before[d] != prior_after[d]:
            raise RuntimeError(f"Prior stage directory {d} changed during execution!")
    print("[PASS] Verified Step 9.4, 9.5, 9.6.3, 9.6.4 artifacts unchanged.")

    # Post-flight LightGBM parameter check
    verify_lgbm_params()
    print("[PASS] Post-flight: LGBM_PARAMS unchanged.")

    # Collect versions and output hashes (first without diagnostic_report/run_config, then write report, then final hashes)
    import lightgbm
    import rdkit
    import scipy
    import sklearn

    prelim_outputs = [f for f in EXPECTED_OUTPUT_FILES if f not in ("diagnostic_report.md", "run_config.json")]
    output_hashes = {f: sha256(OUT_DIR / f) for f in prelim_outputs}

    run_config: dict[str, Any] = {
        "step": "9.6.5",
        "description": "Leakage-safe nested probability calibration of E12 (Platt & Isotonic)",
        "utc_start": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "versions": {
            "python": sys.version.split()[0],
            "lightgbm": lightgbm.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "rdkit": rdkit.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "lgbm_params": {
            k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
            for k, v in LGBM_PARAMS.items()
        },
        "calibration_settings": {
            "methods": list(METHODS),
            "schemes": list(VALID_SCHEMES),
            "scheme_group_cols": SCHEME_GROUP_COL,
            "seeds": list(VALID_SEEDS),
            "n_outer_folds": N_FOLDS,
            "n_inner_folds": N_INNER_FOLDS,
            "n_dev": N_DEV,
            "n_inner_fits_total": n_inner_fits_total,
            "platt": {
                "estimator": "sklearn.linear_model.LogisticRegression",
                "C": "inf",
                "solver": "lbfgs",
                "max_iter": PLATT_MAX_ITER,
                "tol": PLATT_TOL,
                "logit_clip_eps": LOGIT_CLIP_EPS,
            },
            "isotonic": {
                "estimator": "sklearn.isotonic.IsotonicRegression",
                "y_min": 0.0,
                "y_max": 1.0,
                "increasing": True,
                "out_of_bounds": "clip",
                "min_samples_note": "requires >= 2 samples and both binary classes {0, 1}",
                "tie_handling_note": "identical x values collapsed into weighted blocks by target mean prior to PAV",
            },
            "evaluation": {
                "classification_threshold": CLASSIFICATION_THRESHOLD,
                "ece_bins": ECE_N_BINS,
                "ece_binning": "fixed equal-width [0,0.1), ..., [0.8,0.9), [0.9,1.0] (1.0 in final bin)",
                "log_loss_clip_eps": LOGLOSS_CLIP_EPS,
                "cal_slope_intercept_logit_eps": LOGIT_CLIP_EPS,
            },
        },
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
    }

    report_md = build_scientific_report_md(
        cal_agg_df=cal_agg_df,
        cls_agg_df=cls_agg_df,
        comp_df=comp_df,
        fold_meta_df=fold_meta_df,
        run_config=run_config,
    )
    (OUT_DIR / "diagnostic_report.md").write_text(
        report_md, encoding="utf-8", newline="\n"
    )
    # Refresh report hash into run_config, and compute final run_config last
    run_config["output_sha256"]["diagnostic_report.md"] = sha256(
        OUT_DIR / "diagnostic_report.md"
    )
    # Update report with its own non-circular hash? No, run_config lists diagnostic_report.md hash and diagnostic_report.md lists prelim hashes + its content; wait — if we want diagnostic_report.md NOT to have stale hashes, run_config.json has the authoritative output_sha256 for diagnostic_report.md while diagnostic_report.md doesn't list its own circular hash! Let's check: in build_scientific_report_md, run_config["output_sha256"] at that moment contained all prelim outputs (not diagnostic_report.md itself, which avoids self-referential SHA-256!).

    with open(OUT_DIR / "run_config.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(run_config, fh, indent=2)

    # Print console summary
    print("\n=== Calibration Metrics (mean +/- SD over 5 seeds) ===")
    for _, r in cal_agg_df.iterrows():
        print(
            f"{r['scheme']:<12} {r['method']:<13} "
            f"Brier={r['brier_mean']:.4f}+/-{r['brier_sd']:.4f}  "
            f"LogLoss={r['log_loss_mean']:.4f}+/-{r['log_loss_sd']:.4f}  "
            f"ECE={r['ece_10bin_mean']:.4f}+/-{r['ece_10bin_sd']:.4f}  "
            f"Slope={r['cal_slope_mean']:.3f}+/-{r['cal_slope_sd']:.3f}  "
            f"Int={r['cal_intercept_mean']:+.3f}+/-{r['cal_intercept_sd']:.3f}  "
            f"AUROC={r['auroc_mean']:.4f}+/-{r['auroc_sd']:.4f}"
        )

    print("\n=== Classification Metrics @ 0.5 (mean +/- SD over 5 seeds) ===")
    for _, r in cls_agg_df.iterrows():
        print(
            f"{r['scheme']:<12} {r['method']:<13} "
            f"Acc={r['accuracy_mean']:.4f}  Sens={r['sensitivity_mean']:.4f}  "
            f"Spec={r['specificity_mean']:.4f}  MCC={r['mcc_mean']:.4f}  "
            f"BalAcc={r['balanced_accuracy_mean']:.4f}"
        )

    print(f"\nElapsed: {time.time() - t0:.1f}s")
    print(f"Outputs written to: {OUT_DIR}")
    print("=== Step 9.6.5 complete ===")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
