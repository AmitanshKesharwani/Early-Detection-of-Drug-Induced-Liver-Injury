"""
src/097_e12_optimization.py
===========================
Step 9.7 — E12 (RDKit Path + LightGBM) Nested Optimization & Platt Calibration.

Usage (explicit --run flag required):
    .\\.venv\\Scripts\\python.exe -W error src/097_e12_optimization.py --run

Importing this module performs NO fitting and NO file writes.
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
from sklearn.metrics import precision_recall_curve, roc_curve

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
    load_dev_group_map,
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
from pipeline_model import CLASSIFICATION_THRESHOLD, LGBM_PARAMS, assemble_oof
from step97_runner import (
    APPROVED_LGBM_BASE,
    SCHEMA_VERSION,
    compose_effective_params,
    configs_signature,
    get_candidate_configs,
    run_block,
    sha256,
    verify_base_lgbm_params,
    verify_lgbm_compatibility,
)

PROCESSED = Path("data/processed")
OUT_DIR = PROCESSED / "step97"
STEP963_E12_PATH = PROCESSED / "step963" / "predictions_E12.csv"
STEP965_PLATT_PATH = PROCESSED / "step965" / "calibrated_predictions.csv"

METRICS_ALL_COLS = [
    "auroc",
    "mean_outer_fold_auroc",
    "auprc",
    "brier",
    "log_loss",
    "ece_10bin",
    "cal_slope",
    "cal_intercept",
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

OUTPUT_FILES = [
    "predictions_tuned_E12.csv",
    "inner_config_scores.csv",
    "metrics_summary.csv",
    "metrics_summary_seedagg.csv",
    "baseline_comparison.csv",
    "confusion_matrices.csv",
    "reliability_bins.csv",
    "fold_metadata.csv",
    "reliability_diagrams.png",
    "roc_curves.png",
    "pr_curves.png",
    "report.md",
    "run_config.json",
]


def check_overwrite_guard(out_dir: Path) -> None:
    """Refuse to overwrite completed Step 9.7 outputs or unrelated files."""
    if (out_dir / "run_config.json").exists():
        raise FileExistsError(
            f"Step 9.7 outputs already exist in {out_dir} (run_config.json present). "
            "Refusing to overwrite."
        )
    if out_dir.exists():
        for p in out_dir.iterdir():
            if p.name != "checkpoints":
                raise FileExistsError(
                    f"Unexpected file/directory in {out_dir}: {p.name}. Refusing to overwrite."
                )


def _snapshot_dir_hashes(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)).replace("\\", "/"): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _aggregate_over_seeds(
    df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_seeds"] = int(len(grp))
        for col in metric_cols:
            vals = grp[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.nanmean(vals))
            row[f"{col}_sd"] = (
                float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _load_baseline_metrics(
    dev_lids: list[str],
    y: np.ndarray,
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """Compute baseline Step 9.6.3 uncalibrated & Step 9.6.5 Platt metrics on dev_lids."""
    e12_raw = pd.read_csv(STEP963_E12_PATH, dtype={"ltkb_id": str})
    e12_cal = pd.read_csv(STEP965_PLATT_PATH, dtype={"ltkb_id": str})

    rows: list[dict[str, Any]] = []
    seed_mean_probs: dict[tuple[str, str], np.ndarray] = {}

    for scheme in VALID_SCHEMES:
        raw_mat = []
        platt_mat = []
        for seed in VALID_SEEDS:
            sub_r = (
                e12_raw[(e12_raw["scheme"] == scheme) & (e12_raw["seed"] == seed)]
                .set_index("ltkb_id")
                .loc[dev_lids]
            )
            sub_c = (
                e12_cal[(e12_cal["scheme"] == scheme) & (e12_cal["seed"] == seed)]
                .set_index("ltkb_id")
                .loc[dev_lids]
            )
            pr = sub_r["y_prob"].to_numpy(dtype=float)
            pp = sub_c["y_prob_platt"].to_numpy(dtype=float)
            raw_mat.append(pr)
            platt_mat.append(pp)

            for method, probs in [("uncalibrated", pr), ("platt", pp)]:
                m, _ = compute_full_metrics(
                    y_true=y,
                    y_prob=probs,
                    threshold=CLASSIFICATION_THRESHOLD,
                    logit_eps=LOGIT_CLIP_EPS,
                    logloss_eps=LOGLOSS_CLIP_EPS,
                    n_bins=ECE_N_BINS,
                )
                rows.append(
                    {
                        "method": method,
                        "scheme": scheme,
                        "seed": seed,
                        **{k: float(m[k]) for k in METRICS_ALL_COLS if k != "mean_outer_fold_auroc"},
                    }
                )
        seed_mean_probs[(scheme, "baseline_uncalibrated")] = np.mean(raw_mat, axis=0)
        seed_mean_probs[(scheme, "baseline_platt")] = np.mean(platt_mat, axis=0)

    return pd.DataFrame(rows), seed_mean_probs


def _compute_baseline_comparisons(
    tuned_metrics_df: pd.DataFrame,
    baseline_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """Paired seed-level differences: Tuned vs Step 9.6.3 / Step 9.6.5 baselines."""
    contrasts = [
        ("tuned_uncalibrated_minus_baseline_uncalibrated", "uncalibrated"),
        ("tuned_platt_minus_baseline_platt", "platt"),
    ]
    comp_cols = [c for c in METRICS_ALL_COLS if c != "mean_outer_fold_auroc"]
    rows: list[dict[str, Any]] = []
    for scheme in VALID_SCHEMES:
        for cname, method in contrasts:
            t_sub = (
                tuned_metrics_df[
                    (tuned_metrics_df["scheme"] == scheme)
                    & (tuned_metrics_df["method"] == method)
                ]
                .set_index("seed")
                .loc[list(VALID_SEEDS)]
            )
            b_sub = (
                baseline_metrics_df[
                    (baseline_metrics_df["scheme"] == scheme)
                    & (baseline_metrics_df["method"] == method)
                ]
                .set_index("seed")
                .loc[list(VALID_SEEDS)]
            )
            row: dict[str, Any] = {
                "scheme": scheme,
                "comparison": cname,
                "method": method,
                "n_seeds": len(VALID_SEEDS),
            }
            for col in comp_cols:
                diff = t_sub[col].to_numpy(dtype=float) - b_sub[col].to_numpy(dtype=float)
                row[f"delta_{col}_mean"] = float(np.nanmean(diff))
                row[f"delta_{col}_sd"] = float(np.nanstd(diff, ddof=1))
                for s, d in zip(VALID_SEEDS, diff):
                    row[f"delta_{col}_s{s}"] = float(d)
                if col in ("auroc", "auprc", "mcc", "balanced_accuracy"):
                    row[f"n_seeds_improved_{col}"] = int((diff > 0.0).sum())
                elif col in ("brier", "log_loss", "ece_10bin"):
                    row[f"n_seeds_improved_{col}"] = int((diff < 0.0).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def _generate_plots(
    pred_df: pd.DataFrame,
    metrics_agg_df: pd.DataFrame,
    base_metrics_df: pd.DataFrame,
    base_seed_means: dict[tuple[str, str], np.ndarray],
    dev_lids: list[str],
    y: np.ndarray,
    out_dir: Path,
) -> None:
    """Generate reliability, ROC, and PR comparison plots."""
    tuned_seed_means: dict[tuple[str, str], np.ndarray] = {}
    for scheme in VALID_SCHEMES:
        sub_s = pred_df[pred_df["scheme"] == scheme]
        for key, col in [
            ("tuned_uncalibrated", "y_prob_uncalibrated"),
            ("tuned_platt", "y_prob_platt"),
        ]:
            piv = (
                sub_s.pivot(index="ltkb_id", columns="seed", values=col)
                .loc[dev_lids, list(VALID_SEEDS)]
            )
            tuned_seed_means[(scheme, key)] = piv.mean(axis=1).to_numpy(dtype=float)

    base_agg = _aggregate_over_seeds(
        base_metrics_df,
        ["method", "scheme"],
        [c for c in METRICS_ALL_COLS if c != "mean_outer_fold_auroc"],
    )

    series = [
        ("baseline_uncalibrated", "Baseline E12 (uncal)", "#7f7f7f", "--", base_seed_means, base_agg, "uncalibrated"),
        ("baseline_platt", "Baseline E12 (Platt)", "#1f77b4", "--", base_seed_means, base_agg, "platt"),
        ("tuned_uncalibrated", "Tuned E12 (uncal)", "#ff7f0e", "-", tuned_seed_means, metrics_agg_df, "uncalibrated"),
        ("tuned_platt", "Tuned E12 (Platt)", "#d62728", "-", tuned_seed_means, metrics_agg_df, "platt"),
    ]

    # 1. Reliability diagrams
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k:", lw=1.2, label="Perfect")
        for key, label, color, ls, sm_dict, agg_df, mname in series:
            pm = sm_dict[(scheme, key)]
            _, bins = compute_ece_and_bins(y, pm, n_bins=ECE_N_BINS)
            xs = [b["mean_pred"] for b in bins if b["n"] > 0]
            ys = [b["frac_pos"] for b in bins if b["n"] > 0]
            r = agg_df[(agg_df["scheme"] == scheme) & (agg_df["method"] == mname)].iloc[0]
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=4,
                linestyle=ls,
                lw=1.8,
                color=color,
                label=f"{label} (ECE={r['ece_10bin_mean']:.3f}, slope={r['cal_slope_mean']:.2f})",
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed fraction positive")
        ax.set_title(scheme)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.0)
    fig.suptitle("Step 9.7 Reliability Diagrams (seed-mean OOF, 10 equal-width bins, n=628)")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_diagrams.png", dpi=150)
    plt.close(fig)

    # 2. ROC curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k:", lw=1.0, label="Chance (0.500)")
        for key, label, color, ls, sm_dict, agg_df, mname in series:
            pm = sm_dict[(scheme, key)]
            fpr, tpr, _ = roc_curve(y, pm)
            r = agg_df[(agg_df["scheme"] == scheme) & (agg_df["method"] == mname)].iloc[0]
            ax.plot(
                fpr,
                tpr,
                linestyle=ls,
                lw=1.8,
                color=color,
                label=f"{label} ({r['auroc_mean']:.4f}±{r['auroc_sd']:.4f})",
            )
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(scheme)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.0)
    fig.suptitle("Step 9.7 ROC Curves: Tuned E12 vs Baseline E12 (seed-mean OOF)")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 3. PR curves
    prevalence = float(y.mean())
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.axhline(prevalence, color="k", linestyle=":", lw=1.0, label=f"No-skill ({prevalence:.4f})")
        for key, label, color, ls, sm_dict, agg_df, mname in series:
            pm = sm_dict[(scheme, key)]
            prec, rec, _ = precision_recall_curve(y, pm)
            r = agg_df[(agg_df["scheme"] == scheme) & (agg_df["method"] == mname)].iloc[0]
            ax.plot(
                rec,
                prec,
                linestyle=ls,
                lw=1.8,
                color=color,
                label=f"{label} ({r['auprc_mean']:.4f}±{r['auprc_sd']:.4f})",
            )
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(scheme)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=8.0)
    fig.suptitle("Step 9.7 Precision-Recall Curves: Tuned E12 vs Baseline E12 (seed-mean OOF)")
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png", dpi=150)
    plt.close(fig)


def build_step97_report(
    metrics_df: pd.DataFrame,
    metrics_agg_df: pd.DataFrame,
    base_metrics_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    fold_meta_df: pd.DataFrame,
    inner_df: pd.DataFrame,
    run_config: dict[str, Any],
) -> str:
    """Build Step 9.7 final markdown report strictly from computed tables."""
    base_agg = _aggregate_over_seeds(
        base_metrics_df,
        ["method", "scheme"],
        [c for c in METRICS_ALL_COLS if c != "mean_outer_fold_auroc"],
    )

    lines = [
        "# Step 9.7 — E12 Nested Optimization & Calibration Report",
        "",
        "Development-only nested evaluation (`n = 628` drugs: 408 positive, 220 negative)",
        "across 10 structured LightGBM configurations (`C0–C9`), 3 CV schemes, 5 seeds (`42–46`),",
        "and 5 outer × 5 inner folds.",
        "",
        f"- **Actual LightGBM fits:** `{run_config['fit_counts']['inner_fits']}` inner + "
        f"`{run_config['fit_counts']['outer_refits']}` independent outer refits = "
        f"**`{run_config['fit_counts']['total_lgbm_fits']}`** fits "
        f"(plus `{run_config['fit_counts']['platt_fits']}` Platt fits; all `{int(fold_meta_df['platt_converged'].sum())}/75` converged).",
        f"- **Elapsed runtime:** `{run_config['elapsed_seconds']}` seconds.",
        "",
        "## 1. Seed-Aggregated Metrics (mean ± SD across 5 seeds)",
        "",
        "| Scheme | Variant | AUROC | Mean Fold AUROC | AUPRC | Brier | LogLoss | ECE | Slope | Intercept |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scheme in VALID_SCHEMES:
        for src_label, df_src, mname, has_fold in [
            ("Baseline E12 (9.6.3 uncal)", base_agg, "uncalibrated", False),
            ("Baseline E12 (9.6.5 Platt)", base_agg, "platt", False),
            ("Tuned E12 (uncal)", metrics_agg_df, "uncalibrated", True),
            ("Tuned E12 (Platt)", metrics_agg_df, "platt", True),
        ]:
            r = df_src[(df_src["scheme"] == scheme) & (df_src["method"] == mname)].iloc[0]
            fold_str = (
                f"{r['mean_outer_fold_auroc_mean']:.4f}±{r['mean_outer_fold_auroc_sd']:.4f}"
                if has_fold
                else "—"
            )
            lines.append(
                f"| {scheme} | {src_label} | "
                f"{r['auroc_mean']:.4f}±{r['auroc_sd']:.4f} | {fold_str} | "
                f"{r['auprc_mean']:.4f}±{r['auprc_sd']:.4f} | "
                f"{r['brier_mean']:.4f}±{r['brier_sd']:.4f} | "
                f"{r['log_loss_mean']:.4f}±{r['log_loss_sd']:.4f} | "
                f"{r['ece_10bin_mean']:.4f}±{r['ece_10bin_sd']:.4f} | "
                f"{r['cal_slope_mean']:.3f}±{r['cal_slope_sd']:.3f} | "
                f"{r['cal_intercept_mean']:+.3f}±{r['cal_intercept_sd']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Classification Metrics at Threshold 0.5 (mean ± SD across 5 seeds)",
            "",
            "| Scheme | Variant | Accuracy | Precision | Sensitivity | Specificity | F1 | NPV | MCC | BalAcc |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scheme in VALID_SCHEMES:
        for src_label, df_src, mname in [
            ("Baseline E12 (9.6.3 uncal)", base_agg, "uncalibrated"),
            ("Baseline E12 (9.6.5 Platt)", base_agg, "platt"),
            ("Tuned E12 (uncal)", metrics_agg_df, "uncalibrated"),
            ("Tuned E12 (Platt)", metrics_agg_df, "platt"),
        ]:
            r = df_src[(df_src["scheme"] == scheme) & (df_src["method"] == mname)].iloc[0]
            lines.append(
                f"| {scheme} | {src_label} | "
                f"{r['accuracy_mean']:.4f}±{r['accuracy_sd']:.4f} | "
                f"{r['precision_mean']:.4f}±{r['precision_sd']:.4f} | "
                f"{r['sensitivity_mean']:.4f}±{r['sensitivity_sd']:.4f} | "
                f"{r['specificity_mean']:.4f}±{r['specificity_sd']:.4f} | "
                f"{r['f1_mean']:.4f}±{r['f1_sd']:.4f} | "
                f"{r['npv_mean']:.4f}±{r['npv_sd']:.4f} | "
                f"{r['mcc_mean']:.4f}±{r['mcc_sd']:.4f} | "
                f"{r['balanced_accuracy_mean']:.4f}±{r['balanced_accuracy_sd']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Individual Per-Seed Results (Tuned E12 vs Baseline E12)",
            "",
            "| Scheme | Seed | Method | Tuned AUROC | Base AUROC | ΔAUROC | Tuned AUPRC | Tuned Brier | Tuned LogLoss | Tuned ECE | Tuned MCC |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scheme in VALID_SCHEMES:
        for method in ("uncalibrated", "platt"):
            for seed in VALID_SEEDS:
                tr = metrics_df[
                    (metrics_df["scheme"] == scheme)
                    & (metrics_df["method"] == method)
                    & (metrics_df["seed"] == seed)
                ].iloc[0]
                br = base_metrics_df[
                    (base_metrics_df["scheme"] == scheme)
                    & (base_metrics_df["method"] == method)
                    & (base_metrics_df["seed"] == seed)
                ].iloc[0]
                lines.append(
                    f"| {scheme} | {seed} | {method} | {tr['auroc']:.4f} | {br['auroc']:.4f} | "
                    f"{tr['auroc'] - br['auroc']:+.4f} | {tr['auprc']:.4f} | "
                    f"{tr['brier']:.4f} | {tr['log_loss']:.4f} | {tr['ece_10bin']:.4f} | "
                    f"{tr['mcc']:.4f} |"
                )

    lines.extend(
        [
            "",
            "## 4. Paired Comparisons vs Baselines (mean ± SD over 5 seeds; no significance claims)",
            "",
            "| Scheme | Comparison | ΔAUROC | Seeds >0 | ΔAUPRC | ΔBrier | ΔLogLoss | ΔECE | ΔSens@0.5 | ΔSpec@0.5 | ΔMCC@0.5 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in comp_df.iterrows():
        lines.append(
            f"| {r['scheme']} | `{r['comparison']}` | "
            f"{r['delta_auroc_mean']:+.4f}±{r['delta_auroc_sd']:.4f} | "
            f"{int(r['n_seeds_improved_auroc'])}/5 | "
            f"{r['delta_auprc_mean']:+.4f}±{r['delta_auprc_sd']:.4f} | "
            f"{r['delta_brier_mean']:+.4f}±{r['delta_brier_sd']:.4f} | "
            f"{r['delta_log_loss_mean']:+.4f}±{r['delta_log_loss_sd']:.4f} | "
            f"{r['delta_ece_10bin_mean']:+.4f}±{r['delta_ece_10bin_sd']:.4f} | "
            f"{r['delta_sensitivity_mean']:+.4f}±{r['delta_sensitivity_sd']:.4f} | "
            f"{r['delta_specificity_mean']:+.4f}±{r['delta_specificity_sd']:.4f} | "
            f"{r['delta_mcc_mean']:+.4f}±{r['delta_mcc_sd']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Configuration Selection Frequencies (25 outer folds per scheme)",
            "",
        ]
    )
    for scheme in VALID_SCHEMES:
        vc = (
            fold_meta_df[fold_meta_df["scheme"] == scheme]["winner_config_id"]
            .value_counts()
            .to_dict()
        )
        lines.append(f"- **`{scheme}`:** {vc}")

    lines.extend(
        [
            "",
            "## 6. Inner Candidate Mean Performance Summary (supplementary audit across 25 outer folds)",
            "",
            "| Scheme | Config | Hypothesis | Mean Inner-Fold AUROC (mean±SD) | Inner Pooled Brier (mean) | Wins (/25) |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for scheme in VALID_SCHEMES:
        sub_i = inner_df[inner_df["scheme"] == scheme]
        for cfg in run_config["candidate_configs"]:
            cid = cfg["config_id"]
            g = sub_i[sub_i["config_id"] == cid]
            wins = int(g["is_winner"].sum())
            lines.append(
                f"| {scheme} | {cid} | {cfg['hypothesis']} | "
                f"{g['mean_inner_fold_auroc'].mean():.4f}±{g['mean_inner_fold_auroc'].std(ddof=1):.4f} | "
                f"{g['inner_pooled_brier'].mean():.4f} | {wins} |"
            )

    # Dynamic promotion/rejection assessment
    cu_row = comp_df[
        (comp_df["scheme"] == "cv_cluster")
        & (comp_df["comparison"] == "tuned_uncalibrated_minus_baseline_uncalibrated")
    ].iloc[0]
    cp_row = comp_df[
        (comp_df["scheme"] == "cv_cluster")
        & (comp_df["comparison"] == "tuned_platt_minus_baseline_platt")
    ].iloc[0]
    sp_row = comp_df[
        (comp_df["scheme"] == "cv_scaffold")
        & (comp_df["comparison"] == "tuned_platt_minus_baseline_platt")
    ].iloc[0]

    lines.extend(
        [
            "",
            "## 7. Promotion vs Rejection Decision Assessment",
            "",
            f"- **Primary (`cv_cluster` AUROC):** Tuned uncalibrated Δ = `{cu_row['delta_auroc_mean']:+.4f}±{cu_row['delta_auroc_sd']:.4f}` "
            f"(`{int(cu_row['n_seeds_improved_auroc'])}/5` seeds improved); Tuned Platt Δ = "
            f"`{cp_row['delta_auroc_mean']:+.4f}±{cp_row['delta_auroc_sd']:.4f}` "
            f"(`{int(cp_row['n_seeds_improved_auroc'])}/5` seeds improved).",
            f"- **Secondary (`cv_scaffold` AUROC / AUPRC):** Tuned Platt ΔAUROC = "
            f"`{sp_row['delta_auroc_mean']:+.4f}±{sp_row['delta_auroc_sd']:.4f}` "
            f"(`{int(sp_row['n_seeds_improved_auroc'])}/5` seeds improved), ΔAUPRC = "
            f"`{sp_row['delta_auprc_mean']:+.4f}±{sp_row['delta_auprc_sd']:.4f}`.",
            "- **Protocol assessment:** See thresholds and consistency across all 5 seeds above; "
            "no statistical significance is claimed from five seeds, and no model is frozen automatically.",
            "",
            "## 8. SHA-256 Verification (Full Digests)",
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


def run_step97(
    out_dir: Path = OUT_DIR,
    configs: list[dict[str, Any]] | None = None,
    fit_override: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute full Step 9.7 nested optimization + Platt calibration pipeline."""
    t0 = time.time()
    utc_start = datetime.now(timezone.utc).isoformat()
    if verbose:
        print("=== Step 9.7: E12 Nested Optimization & Calibration ===", flush=True)
        print(f"started: {utc_start}", flush=True)

    verify_base_lgbm_params()
    cfgs = configs if configs is not None else get_candidate_configs()
    verify_lgbm_compatibility(cfgs)
    signature = configs_signature(cfgs)

    check_overwrite_guard(out_dir)

    prior_dirs = ["step94", "step95", "step963", "step964", "step965"]
    prior_before = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}

    dev_lids = load_dev_lids()
    y = load_labels(dev_lids)
    splits_df = load_splits()
    groups_map = load_dev_group_map(dev_lids)
    X, _feat_names = load_dev_features("E12", dev_lids)

    input_hashes = {
        "splits.csv": sha256(SPLITS_PATH),
        "parents_final.csv": sha256(FINAL_PATH),
        "features_rdkit_path.csv": sha256(RDKIT_PATH_PATH),
        "step963/predictions_E12.csv": sha256(STEP963_E12_PATH),
        "step965/calibrated_predictions.csv": sha256(STEP965_PLATT_PATH),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    pred_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    fold_meta_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []
    bin_rows_all: list[dict[str, Any]] = []

    total_inner_fits = 0
    total_outer_fits = 0
    total_platt_fits = 0

    for scheme in VALID_SCHEMES:
        for seed in VALID_SEEDS:
            manifest, fold_payloads = run_block(
                scheme=scheme,
                seed=seed,
                ckpt_root=ckpt_root,
                X=X,
                y=y,
                dev_lids=dev_lids,
                groups_map=groups_map,
                splits_df=splits_df,
                configs=cfgs,
                input_hashes=input_hashes,
                fit_override=fit_override,
                verbose=verbose,
            )
            total_inner_fits += int(manifest["n_inner_fits"])
            total_outer_fits += int(manifest["n_outer_fits"])
            total_platt_fits += len(fold_payloads)

            raw_outputs = []
            platt_outputs = []
            outer_fold_aurocs_raw = []
            outer_fold_aurocs_platt = []

            for fp in fold_payloads:
                fnum = int(fp["fold"])
                vpos = np.asarray(fp["val_pos"], dtype=np.intp)
                vp_raw = np.asarray(fp["val_probs_raw"], dtype=np.float64)
                vp_pl = np.asarray(fp["val_probs_platt"], dtype=np.float64)
                raw_outputs.append((vp_raw, vpos))
                platt_outputs.append((vp_pl, vpos))
                outer_fold_aurocs_raw.append(float(fp["outer_fold_auroc_raw"]))
                outer_fold_aurocs_platt.append(float(fp["outer_fold_auroc_platt"]))

                for pos, pr, pp in zip(vpos, vp_raw, vp_pl):
                    pred_rows.append(
                        {
                            "experiment": "E12_tuned",
                            "scheme": scheme,
                            "seed": seed,
                            "fold": fnum,
                            "ltkb_id": dev_lids[pos],
                            "y_true": int(y[pos]),
                            "winner_config_id": fp["winner_config_id"],
                            "y_prob_uncalibrated": float(pr),
                            "y_prob_platt": float(pp),
                        }
                    )

                fold_meta_rows.append(
                    {
                        "scheme": scheme,
                        "seed": seed,
                        "fold": fnum,
                        "inner_seed": fp["inner_seed"],
                        "group_col": fp["group_col"],
                        "n_outer_train": fp["n_outer_train"],
                        "n_outer_val": fp["n_outer_val"],
                        "n_inner_groups": fp["n_inner_groups"],
                        "n_features_in": fp["n_features_in"],
                        "n_features_out": fp["n_features_out"],
                        "n_const_removed": fp["n_const_removed"],
                        "n_dup_removed": fp["n_dup_removed"],
                        "n_inner_fits": fp["n_inner_fits"],
                        "n_outer_fits": fp["n_outer_fits"],
                        "winner_config_id": fp["winner_config_id"],
                        "winner_mean_inner_fold_auroc": fp["winner_mean_inner_fold_auroc"],
                        "winner_inner_pooled_auroc": fp["winner_inner_pooled_auroc"],
                        "winner_inner_pooled_brier": fp["winner_inner_pooled_brier"],
                        "platt_coef": fp["platt_coef"],
                        "platt_intercept": fp["platt_intercept"],
                        "platt_n_iter": fp["platt_n_iter"],
                        "platt_converged": fp["platt_converged"],
                        "outer_fold_auroc_raw": fp["outer_fold_auroc_raw"],
                        "outer_fold_auroc_platt": fp["outer_fold_auroc_platt"],
                        "elapsed_seconds": fp["elapsed_seconds"],
                    }
                )

                for cand in fp["inner_candidates"]:
                    inner_rows.append(
                        {
                            "scheme": scheme,
                            "seed": seed,
                            "fold": fnum,
                            "config_id": cand["config_id"],
                            "config_index": cand["config_index"],
                            "hypothesis": cand["hypothesis"],
                            "is_winner": cand["is_winner"],
                            "mean_inner_fold_auroc": cand["mean_inner_fold_auroc"],
                            "inner_pooled_auroc": cand["inner_pooled_auroc"],
                            "inner_pooled_auprc": cand["inner_pooled_auprc"],
                            "inner_pooled_brier": cand["inner_pooled_brier"],
                            "auroc_discrepancy": cand["auroc_discrepancy"],
                            "inner_n_features_out_min": cand["inner_n_features_out_min"],
                            "inner_n_features_out_max": cand["inner_n_features_out_max"],
                            **{
                                f"inner_fold_auroc_{i}": float(v)
                                for i, v in enumerate(cand["inner_fold_aurocs"])
                            },
                        }
                    )

            oof_raw = assemble_oof(raw_outputs, n_dev=N_DEV)
            oof_platt = assemble_oof(platt_outputs, n_dev=N_DEV)

            for method, oof_vec, mean_fa in [
                ("uncalibrated", oof_raw, float(np.mean(outer_fold_aurocs_raw))),
                ("platt", oof_platt, float(np.mean(outer_fold_aurocs_platt))),
            ]:
                m, bins = compute_full_metrics(
                    y_true=y,
                    y_prob=oof_vec,
                    threshold=CLASSIFICATION_THRESHOLD,
                    logit_eps=LOGIT_CLIP_EPS,
                    logloss_eps=LOGLOSS_CLIP_EPS,
                    n_bins=ECE_N_BINS,
                )
                metrics_rows.append(
                    {
                        "method": method,
                        "scheme": scheme,
                        "seed": seed,
                        "mean_outer_fold_auroc": mean_fa,
                        **{
                            k: float(m[k])
                            for k in METRICS_ALL_COLS
                            if k != "mean_outer_fold_auroc"
                        },
                        **{k: int(m[k]) for k in CONFUSION_COLS + ["n_total"]},
                    }
                )
                cm_rows.append(
                    {
                        "method": method,
                        "scheme": scheme,
                        "seed": seed,
                        "tp": int(m["tp"]),
                        "tn": int(m["tn"]),
                        "fp": int(m["fp"]),
                        "fn": int(m["fn"]),
                        "n_total": int(m["n_total"]),
                    }
                )
                for b in bins:
                    bin_rows_all.append(
                        {"method": method, "scheme": scheme, "seed": seed, **b}
                    )

    pred_df = pd.DataFrame(pred_rows)
    inner_df = pd.DataFrame(inner_rows)
    fold_meta_df = pd.DataFrame(fold_meta_rows)
    metrics_df = pd.DataFrame(metrics_rows)
    cm_df = pd.DataFrame(cm_rows)
    bins_df = pd.DataFrame(bin_rows_all)

    metrics_agg_df = _aggregate_over_seeds(
        metrics_df, ["method", "scheme"], METRICS_ALL_COLS + CONFUSION_COLS
    )
    base_metrics_df, base_seed_means = _load_baseline_metrics(dev_lids, y)
    comp_df = _compute_baseline_comparisons(metrics_df, base_metrics_df)

    pred_df.to_csv(out_dir / "predictions_tuned_E12.csv", index=False)
    inner_df.to_csv(out_dir / "inner_config_scores.csv", index=False)
    metrics_df.to_csv(out_dir / "metrics_summary.csv", index=False)
    metrics_agg_df.to_csv(out_dir / "metrics_summary_seedagg.csv", index=False)
    comp_df.to_csv(out_dir / "baseline_comparison.csv", index=False)
    cm_df.to_csv(out_dir / "confusion_matrices.csv", index=False)
    bins_df.to_csv(out_dir / "reliability_bins.csv", index=False)
    fold_meta_df.to_csv(out_dir / "fold_metadata.csv", index=False)

    _generate_plots(
        pred_df, metrics_agg_df, base_metrics_df, base_seed_means, dev_lids, y, out_dir
    )

    prior_after = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}
    for d in prior_dirs:
        if prior_before[d] != prior_after[d]:
            raise RuntimeError(f"Prior stage {d} modified during Step 9.7!")
    verify_base_lgbm_params()

    import lightgbm
    import rdkit
    import scipy
    import sklearn

    prelim_outputs = [f for f in OUTPUT_FILES if f not in ("report.md", "run_config.json")]
    output_hashes = {f: sha256(out_dir / f) for f in prelim_outputs}

    effective_configs = {
        cfg["config_id"]: compose_effective_params(cfg, fit_override=fit_override)
        for cfg in cfgs
    }
    run_config: dict[str, Any] = {
        "step": "9.7",
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "description": "Step 9.7 E12 nested optimization (C0-C9) + leakage-safe Platt calibration",
        "utc_start": utc_start,
        "utc_end": datetime.now(timezone.utc).isoformat(),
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
        "base_lgbm_params": {
            k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
            for k, v in LGBM_PARAMS.items()
        },
        "candidate_configs": cfgs,
        "effective_model_params": effective_configs,
        "config_signature": signature,
        "evaluation": {
            "schemes": list(VALID_SCHEMES),
            "scheme_group_cols": SCHEME_GROUP_COL,
            "seeds": list(VALID_SEEDS),
            "n_outer_folds": N_FOLDS,
            "n_inner_folds": N_INNER_FOLDS,
            "n_dev": N_DEV,
            "inner_selection_rule": "argmax(mean_inner_fold_auroc), exact tie-break C0 / lowest config_index",
            "classification_threshold": CLASSIFICATION_THRESHOLD,
            "calibration": {
                "method": "platt",
                "C": "inf",
                "solver": "lbfgs",
                "max_iter": PLATT_MAX_ITER,
                "tol": PLATT_TOL,
                "logit_clip_eps": LOGIT_CLIP_EPS,
            },
            "log_loss_clip_eps": LOGLOSS_CLIP_EPS,
            "ece_bins": ECE_N_BINS,
        },
        "fit_counts": {
            "inner_fits": int(total_inner_fits),
            "outer_refits": int(total_outer_fits),
            "total_lgbm_fits": int(total_inner_fits + total_outer_fits),
            "platt_fits": int(total_platt_fits),
        },
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
    }

    report_md = build_step97_report(
        metrics_df=metrics_df,
        metrics_agg_df=metrics_agg_df,
        base_metrics_df=base_metrics_df,
        comp_df=comp_df,
        fold_meta_df=fold_meta_df,
        inner_df=inner_df,
        run_config=run_config,
    )
    (out_dir / "report.md").write_text(report_md, encoding="utf-8", newline="\n")
    run_config["output_sha256"]["report.md"] = sha256(out_dir / "report.md")

    with open(out_dir / "run_config.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(run_config, fh, indent=2)

    if verbose:
        print("\n=== Step 9.7 Summary (mean +/- SD over 5 seeds) ===", flush=True)
        for _, r in metrics_agg_df.iterrows():
            print(
                f"{r['scheme']:<12} {r['method']:<13} "
                f"AUROC={r['auroc_mean']:.4f}+/-{r['auroc_sd']:.4f}  "
                f"AUPRC={r['auprc_mean']:.4f}  "
                f"Brier={r['brier_mean']:.4f}  "
                f"LogLoss={r['log_loss_mean']:.4f}  "
                f"ECE={r['ece_10bin_mean']:.4f}  "
                f"Slope={r['cal_slope_mean']:.3f}  "
                f"MCC={r['mcc_mean']:.4f}",
                flush=True,
            )
        print(
            f"\nTotal LightGBM fits: {run_config['fit_counts']['total_lgbm_fits']} "
            f"(inner={total_inner_fits}, outer={total_outer_fits}); "
            f"Elapsed: {run_config['elapsed_seconds']}s",
            flush=True,
        )
        print(f"Outputs written to: {out_dir}", flush=True)

    return run_config


USAGE = (
    "Step 9.7 — E12 Optimization.\n"
    "Executes 3 schemes x 5 seeds x 5 outer folds x 5 inner folds x 10 configs "
    "+ 75 outer refits = 3,825 LightGBM fits.\n"
    "Run with: .\\.venv\\Scripts\\python.exe -W error src/097_e12_optimization.py --run\n"
)


def _cli() -> int:
    if "--run" not in sys.argv[1:]:
        print(USAGE)
        return 2
    run_step97()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(_cli())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
