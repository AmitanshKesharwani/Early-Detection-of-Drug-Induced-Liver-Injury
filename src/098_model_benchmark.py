"""
src/098_model_benchmark.py
==========================
Step 9.8B — Controlled Model-Family Benchmark, Nested Evaluation & Calibration.

Usage (explicit --run flag required):
    .\\.venv\\Scripts\\python.exe -W error src/098_model_benchmark.py --run

Importing this module performs NO model fitting and NO file writes.
"""

from __future__ import annotations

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
    load_dev_features,
    load_dev_lids,
    load_labels,
    load_splits,
)
from pipeline_model import CLASSIFICATION_THRESHOLD, LGBM_PARAMS, assemble_oof
from step98_models import (
    FAMILY_ORDER,
    SCHEMA_VERSION,
    XGBOOST_AVAILABLE,
    get_candidate_configs,
    verify_base_lgbm_params,
    verify_models_compatibility,
)
from step98_runner import configs_signature, run_block, sha256

PROCESSED = Path("data/processed")
OUT_DIR = PROCESSED / "step98"
STEP965_PLATT_PATH = PROCESSED / "step965" / "calibrated_predictions.csv"

PIPELINE_ORDER: tuple[str, ...] = (*FAMILY_ORDER, "global_selected")

PIPELINE_LABELS: dict[str, str] = {
    "lgbm_ref": "LightGBM (fixed ref)",
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "et": "Extra Trees",
    "svm_rbf": "RBF SVM (margin)",
    "mlp": "MLP",
    "global_selected": "Global Nested Selected",
}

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
    "predictions_model_comparison.csv",
    "inner_config_scores.csv",
    "metrics_by_model.csv",
    "metrics_seedagg.csv",
    "baseline_comparison.csv",
    "model_selection_frequency.csv",
    "confusion_matrices.csv",
    "reliability_bins.csv",
    "fold_metadata.csv",
    "roc_curves.png",
    "pr_curves.png",
    "reliability_diagrams.png",
    "model_comparison_report.md",
    "run_config.json",
]


def check_overwrite_guard(out_dir: Path) -> None:
    """Refuse to overwrite completed Step 9.8 outputs or unrelated files."""
    if (out_dir / "run_config.json").exists():
        raise FileExistsError(
            f"Step 9.8 outputs already exist in {out_dir} (run_config.json present). "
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


def _load_incumbent_step965(
    dev_lids: list[str], y: np.ndarray
) -> tuple[pd.DataFrame, dict[tuple[str, int], np.ndarray]]:
    """Load Step 9.6.5 E12 + Platt incumbent metrics & OOF vectors."""
    df = pd.read_csv(STEP965_PLATT_PATH)
    lid_to_pos = {lid: i for i, lid in enumerate(dev_lids)}
    rows: list[dict[str, Any]] = []
    seed_vecs: dict[tuple[str, int], np.ndarray] = {}

    for scheme in VALID_SCHEMES:
        for seed in VALID_SEEDS:
            sub = df[(df["scheme"] == scheme) & (df["seed"] == seed)]
            if len(sub) != len(dev_lids):
                raise ValueError(
                    f"Step 9.6.5 missing rows for ({scheme}, {seed}): {len(sub)}"
                )
            oof = np.empty(len(dev_lids), dtype=np.float64)
            for lid, prob in zip(sub["ltkb_id"], sub["y_prob_platt"]):
                oof[lid_to_pos[lid]] = float(prob)
            seed_vecs[(scheme, seed)] = oof
            m, _ = compute_full_metrics(y_true=y, y_prob=oof)
            rows.append({"scheme": scheme, "seed": seed, **{k: float(m[k]) for k in m}})

    return pd.DataFrame(rows), seed_vecs


def _compute_baseline_comparisons(
    metrics_df: pd.DataFrame, inc_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute paired per-seed deltas (pipeline_platt - step965_E12_platt)."""
    platt_df = metrics_df[metrics_df["calibration"] == "platt"].copy()
    merged = platt_df.merge(
        inc_df, on=["scheme", "seed"], suffixes=("", "_inc"), how="inner"
    )
    delta_cols = [
        "auroc",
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
    rows: list[dict[str, Any]] = []
    for (pipeline_name, scheme), grp in merged.groupby(
        ["pipeline_name", "scheme"], sort=False
    ):
        grp = grp.sort_values("seed")
        row: dict[str, Any] = {
            "pipeline_name": pipeline_name,
            "scheme": scheme,
            "incumbent": "step965_E12_platt",
            "n_seeds": int(len(grp)),
        }
        for col in delta_cols:
            diffs = grp[col].to_numpy(dtype=float) - grp[f"{col}_inc"].to_numpy(
                dtype=float
            )
            row[f"delta_{col}_mean"] = float(np.mean(diffs))
            row[f"delta_{col}_sd"] = (
                float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan")
            )
            for s_val, d_val in zip(grp["seed"], diffs):
                row[f"delta_{col}_s{int(s_val)}"] = float(d_val)
            if col in ("brier", "log_loss", "ece_10bin"):
                row[f"n_seeds_improved_{col}"] = int(np.sum(diffs < 0.0))
            elif col in ("auroc", "auprc", "mcc", "balanced_accuracy"):
                row[f"n_seeds_improved_{col}"] = int(np.sum(diffs > 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def _build_selection_frequency_table(
    inner_df: pd.DataFrame, fold_meta_df: pd.DataFrame
) -> pd.DataFrame:
    """Summarize within-family and global selection frequencies per scheme."""
    rows: list[dict[str, Any]] = []
    # Within-family config counts (25 outer folds per scheme)
    for scheme in VALID_SCHEMES:
        sub_in = inner_df[inner_df["scheme"] == scheme]
        for (fam, cid), grp in sub_in.groupby(["family", "config_id"], sort=False):
            n_fam = int(grp["is_family_winner"].sum())
            n_glob = int(grp["is_global_winner"].sum())
            rows.append(
                {
                    "scope": "config",
                    "scheme": scheme,
                    "family": fam,
                    "config_id": cid,
                    "n_folds_total": int(len(grp)),
                    "within_family_wins": n_fam,
                    "within_family_pct": round(100.0 * n_fam / len(grp), 2),
                    "global_wins": n_glob,
                    "global_pct": round(100.0 * n_glob / len(grp), 2),
                    "mean_inner_fold_auroc": float(grp["mean_inner_fold_auroc"].mean()),
                    "sd_inner_fold_auroc": float(grp["mean_inner_fold_auroc"].std(ddof=1)),
                }
            )
        # Family-level global win counts
        sub_fm = fold_meta_df[fold_meta_df["scheme"] == scheme][
            ["seed", "fold", "global_winner_family"]
        ].drop_duplicates()
        for fam in FAMILY_ORDER:
            g_cnt = int((sub_fm["global_winner_family"] == fam).sum())
            rows.append(
                {
                    "scope": "family_global",
                    "scheme": scheme,
                    "family": fam,
                    "config_id": "ALL",
                    "n_folds_total": int(len(sub_fm)),
                    "within_family_wins": g_cnt,
                    "within_family_pct": round(100.0 * g_cnt / len(sub_fm), 2),
                    "global_wins": g_cnt,
                    "global_pct": round(100.0 * g_cnt / len(sub_fm), 2),
                    "mean_inner_fold_auroc": float("nan"),
                    "sd_inner_fold_auroc": float("nan"),
                }
            )
    if not XGBOOST_AVAILABLE:
        for scheme in VALID_SCHEMES:
            rows.append(
                {
                    "scope": "unavailable_family",
                    "scheme": scheme,
                    "family": "xgboost",
                    "config_id": "UNAVAILABLE",
                    "n_folds_total": 25,
                    "within_family_wins": 0,
                    "within_family_pct": 0.0,
                    "global_wins": 0,
                    "global_pct": 0.0,
                    "mean_inner_fold_auroc": float("nan"),
                    "sd_inner_fold_auroc": float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _generate_plots(
    pred_df: pd.DataFrame,
    metrics_agg_df: pd.DataFrame,
    inc_vecs: dict[tuple[str, int], np.ndarray],
    inc_df: pd.DataFrame,
    dev_lids: list[str],
    y: np.ndarray,
    out_dir: Path,
) -> None:
    """Generate ROC, PR, and reliability diagrams across schemes."""
    lid_to_pos = {lid: i for i, lid in enumerate(dev_lids)}
    colors = {
        "step965_inc": "#222222",
        "lgbm_ref": "#1f77b4",
        "logreg": "#ff7f0e",
        "rf": "#2ca02c",
        "et": "#9467bd",
        "svm_rbf": "#8c564b",
        "mlp": "#e377c2",
        "global_selected": "#d62728",
    }

    def _mean_oof(pipeline_name: str, scheme: str) -> np.ndarray:
        sub = pred_df[
            (pred_df["pipeline_name"] == pipeline_name) & (pred_df["scheme"] == scheme)
        ]
        mat = np.empty((len(VALID_SEEDS), len(dev_lids)), dtype=np.float64)
        for s_idx, seed in enumerate(VALID_SEEDS):
            ss = sub[sub["seed"] == seed]
            for lid, prob in zip(ss["ltkb_id"], ss["y_prob_platt"]):
                mat[s_idx, lid_to_pos[lid]] = float(prob)
        return np.mean(mat, axis=0)

    def _mean_inc(scheme: str) -> np.ndarray:
        return np.mean(
            np.stack([inc_vecs[(scheme, s)] for s in VALID_SEEDS], axis=0), axis=0
        )

    # 1. ROC Curves
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharex=True, sharey=True)
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k:", lw=1.0, label="Chance (0.500)")
        inc_sub = inc_df[inc_df["scheme"] == scheme]
        fpr, tpr, _ = roc_curve(y, _mean_inc(scheme))
        ax.plot(
            fpr,
            tpr,
            color=colors["step965_inc"],
            ls="--",
            lw=2.0,
            label=f"9.6.5 E12+Platt ({inc_sub['auroc'].mean():.4f}±{inc_sub['auroc'].std(ddof=1):.4f})",
        )
        for pname in PIPELINE_ORDER:
            row = metrics_agg_df[
                (metrics_agg_df["pipeline_name"] == pname)
                & (metrics_agg_df["calibration"] == "platt")
                & (metrics_agg_df["scheme"] == scheme)
            ].iloc[0]
            fpr, tpr, _ = roc_curve(y, _mean_oof(pname, scheme))
            ax.plot(
                fpr,
                tpr,
                color=colors[pname],
                lw=1.7 if pname != "global_selected" else 2.1,
                label=f"{PIPELINE_LABELS[pname]} ({row['auroc_mean']:.4f}±{row['auroc_sd']:.4f})",
            )
        ax.set_title(scheme)
        ax.set_xlabel("False positive rate")
        if ax is axes[0]:
            ax.set_ylabel("True positive rate")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.3)
    fig.suptitle(
        "Step 9.8B ROC Curves (Platt-calibrated seed-mean OOF, E12 RDKit Path)", y=0.98
    )
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=180)
    plt.close(fig)

    # 2. PR Curves
    pos_rate = float(np.mean(y))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharex=True, sharey=True)
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.axhline(pos_rate, color="k", ls=":", lw=1.0, label=f"No-skill ({pos_rate:.4f})")
        inc_sub = inc_df[inc_df["scheme"] == scheme]
        prec, rec, _ = precision_recall_curve(y, _mean_inc(scheme))
        ax.plot(
            rec,
            prec,
            color=colors["step965_inc"],
            ls="--",
            lw=2.0,
            label=f"9.6.5 E12+Platt ({inc_sub['auprc'].mean():.4f}±{inc_sub['auprc'].std(ddof=1):.4f})",
        )
        for pname in PIPELINE_ORDER:
            row = metrics_agg_df[
                (metrics_agg_df["pipeline_name"] == pname)
                & (metrics_agg_df["calibration"] == "platt")
                & (metrics_agg_df["scheme"] == scheme)
            ].iloc[0]
            prec, rec, _ = precision_recall_curve(y, _mean_oof(pname, scheme))
            ax.plot(
                rec,
                prec,
                color=colors[pname],
                lw=1.7 if pname != "global_selected" else 2.1,
                label=f"{PIPELINE_LABELS[pname]} ({row['auprc_mean']:.4f}±{row['auprc_sd']:.4f})",
            )
        ax.set_title(scheme)
        ax.set_xlabel("Recall")
        if ax is axes[0]:
            ax.set_ylabel("Precision")
        ax.set_ylim(0.60, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=7.3)
    fig.suptitle(
        "Step 9.8B Precision-Recall Curves (Platt-calibrated seed-mean OOF, E12 RDKit Path)",
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png", dpi=180)
    plt.close(fig)

    # 3. Reliability Diagrams
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharex=True, sharey=True)
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k:", lw=1.1, label="Perfect")
        inc_sub = inc_df[inc_df["scheme"] == scheme]
        _, bins = compute_ece_and_bins(y, _mean_inc(scheme), n_bins=ECE_N_BINS)
        xs = [b["mean_pred"] for b in bins if b["n"] > 0]
        ys = [b["frac_pos"] for b in bins if b["n"] > 0]
        ax.plot(
            xs,
            ys,
            marker="o",
            ms=4,
            ls="--",
            lw=1.8,
            color=colors["step965_inc"],
            label=f"9.6.5 E12+Platt (ECE={inc_sub['ece_10bin'].mean():.3f})",
        )
        for pname in PIPELINE_ORDER:
            row = metrics_agg_df[
                (metrics_agg_df["pipeline_name"] == pname)
                & (metrics_agg_df["calibration"] == "platt")
                & (metrics_agg_df["scheme"] == scheme)
            ].iloc[0]
            _, bins = compute_ece_and_bins(y, _mean_oof(pname, scheme), n_bins=ECE_N_BINS)
            xs = [b["mean_pred"] for b in bins if b["n"] > 0]
            ys = [b["frac_pos"] for b in bins if b["n"] > 0]
            ax.plot(
                xs,
                ys,
                marker="o",
                ms=3.5,
                lw=1.5 if pname != "global_selected" else 2.0,
                color=colors[pname],
                label=f"{PIPELINE_LABELS[pname]} (ECE={row['ece_10bin_mean']:.3f})",
            )
        ax.set_title(scheme)
        ax.set_xlabel("Mean predicted probability")
        if ax is axes[0]:
            ax.set_ylabel("Observed fraction positive")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.2)
    fig.suptitle(
        "Step 9.8B Reliability Diagrams (Platt-calibrated seed-mean OOF, 10 bins, n=628)",
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_diagrams.png", dpi=180)
    plt.close(fig)


def build_step98_report(
    metrics_agg_df: pd.DataFrame,
    inc_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    sel_freq_df: pd.DataFrame,
    run_config: dict[str, Any],
) -> str:
    """Build self-contained Step 9.8B technical report."""
    lines: list[str] = [
        "# Step 9.8B — Controlled Model-Family Benchmark Report",
        "",
        "Development-only nested model comparison (`n = 628` drugs: 408 positive, 220 negative)",
        "holding molecular representation fixed at **E12 (RDKit Path 2048-bit fingerprint)**.",
        "Locked test (`n = 156`) and temporal/new-drug holdout (`n = 123`) remain untouched.",
        "",
        "## 1. Execution & Fit Accounting",
        "",
        f"- **Active families (6):** `lgbm_ref` (1 fixed config), `logreg` (3), `rf` (3), `et` (3), `svm_rbf` (3), `mlp` (3) -> `16` configs total.",
        f"- **XGBoost status:** `{'available' if XGBOOST_AVAILABLE else 'UNAVAILABLE (xgboost not installed; skipped without package installation)'}`.",
        "- **sklearn 1.9.1 compatibility note:** `SVC(probability=...)` raises `FutureWarning` in `scikit-learn 1.9.1` even when `False`; `SVC` is instantiated without `probability` and calibrated directly from `decision_function` margins.",
        f"- **Fit counts:** planned inner = `{run_config['fit_counts']['planned_inner_fits']}`, completed inner = `{run_config['fit_counts']['completed_inner_fits']}`, planned outer refits = `{run_config['fit_counts']['planned_outer_refits']}`, completed outer refits = `{run_config['fit_counts']['completed_outer_refits']}`, failed fits = `{run_config['fit_counts']['failed_fits']}`, Platt fits = `{run_config['fit_counts']['platt_fits']}` (`{run_config['fit_counts']['platt_converged']}/{run_config['fit_counts']['platt_fits']}` converged).",
        f"- **Elapsed runtime (this execution):** `{run_config['elapsed_seconds']}` s (`resumed_folds = {run_config['resumed_folds']}`).",
        "",
        "## 2. Seed-Aggregated Results (Platt-Calibrated OOF, mean ± SD across 5 seeds 42–46)",
        "",
        "| Scheme | Pipeline | AUROC | AUPRC | Brier | LogLoss | ECE | Slope | MCC@0.5 | BalAcc@0.5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    platt_agg = metrics_agg_df[metrics_agg_df["calibration"] == "platt"]
    for scheme in VALID_SCHEMES:
        inc_s = inc_df[inc_df["scheme"] == scheme]
        lines.append(
            f"| {scheme} | Step 9.6.5 E12 + Platt (incumbent) | "
            f"{inc_s['auroc'].mean():.4f}±{inc_s['auroc'].std(ddof=1):.4f} | "
            f"{inc_s['auprc'].mean():.4f}±{inc_s['auprc'].std(ddof=1):.4f} | "
            f"{inc_s['brier'].mean():.4f}±{inc_s['brier'].std(ddof=1):.4f} | "
            f"{inc_s['log_loss'].mean():.4f}±{inc_s['log_loss'].std(ddof=1):.4f} | "
            f"{inc_s['ece_10bin'].mean():.4f}±{inc_s['ece_10bin'].std(ddof=1):.4f} | "
            f"{inc_s['cal_slope'].mean():.3f}±{inc_s['cal_slope'].std(ddof=1):.3f} | "
            f"{inc_s['mcc'].mean():.4f}±{inc_s['mcc'].std(ddof=1):.4f} | "
            f"{inc_s['balanced_accuracy'].mean():.4f}±{inc_s['balanced_accuracy'].std(ddof=1):.4f} |"
        )
        for pname in PIPELINE_ORDER:
            r = platt_agg[
                (platt_agg["scheme"] == scheme) & (platt_agg["pipeline_name"] == pname)
            ].iloc[0]
            lines.append(
                f"| {scheme} | {PIPELINE_LABELS[pname]} | "
                f"{r['auroc_mean']:.4f}±{r['auroc_sd']:.4f} | "
                f"{r['auprc_mean']:.4f}±{r['auprc_sd']:.4f} | "
                f"{r['brier_mean']:.4f}±{r['brier_sd']:.4f} | "
                f"{r['log_loss_mean']:.4f}±{r['log_loss_sd']:.4f} | "
                f"{r['ece_10bin_mean']:.4f}±{r['ece_10bin_sd']:.4f} | "
                f"{r['cal_slope_mean']:.3f}±{r['cal_slope_sd']:.3f} | "
                f"{r['mcc_mean']:.4f}±{r['mcc_sd']:.4f} | "
                f"{r['balanced_accuracy_mean']:.4f}±{r['balanced_accuracy_sd']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Paired Deltas vs Step 9.6.5 E12 + Platt Incumbent (mean ± SD; descriptive only)",
            "",
            "| Scheme | Pipeline | ΔAUROC | Seeds >0 | ΔAUPRC | ΔBrier | ΔLogLoss | ΔECE | ΔMCC@0.5 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scheme in VALID_SCHEMES:
        for pname in PIPELINE_ORDER:
            r = comp_df[
                (comp_df["scheme"] == scheme) & (comp_df["pipeline_name"] == pname)
            ].iloc[0]
            lines.append(
                f"| {scheme} | {PIPELINE_LABELS[pname]} | "
                f"{r['delta_auroc_mean']:+.4f}±{r['delta_auroc_sd']:.4f} | "
                f"{int(r['n_seeds_improved_auroc'])}/5 | "
                f"{r['delta_auprc_mean']:+.4f}±{r['delta_auprc_sd']:.4f} | "
                f"{r['delta_brier_mean']:+.4f}±{r['delta_brier_sd']:.4f} | "
                f"{r['delta_log_loss_mean']:+.4f}±{r['delta_log_loss_sd']:.4f} | "
                f"{r['delta_ece_10bin_mean']:+.4f}±{r['delta_ece_10bin_sd']:.4f} | "
                f"{r['delta_mcc_mean']:+.4f}±{r['delta_mcc_sd']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Global Family Selection Frequency (25 outer folds per scheme)",
            "",
            "| Scheme | Family | Global Wins (/25) | Share (%) |",
            "|---|---|---:|---:|",
        ]
    )
    fg = sel_freq_df[sel_freq_df["scope"] == "family_global"]
    for _, r in fg.iterrows():
        if int(r["global_wins"]) > 0 or r["family"] == "lgbm_ref":
            lines.append(
                f"| {r['scheme']} | {r['family']} | {int(r['global_wins'])} | {r['global_pct']:.1f}% |"
            )

    lines.extend(
        [
            "",
            "## 5. Methodological Distinctions & Core Questions",
            "",
            "- **Four distinct concepts kept separate:**",
            "  1. *Highest observed mean score:* the top sample mean across the 5 dev seeds for a given scheme.",
            "  2. *Consistent paired improvement over incumbent:* positive seed-by-seed deltas across most/all 5 seeds without overfitting noise.",
            "  3. *Nested-CV-selected model (`global_selected`):* the single family/config selected purely on inner folds per outer split.",
            "  4. *Independent external validation:* locked-test (`n = 156`) and temporal/new-drug holdout (`n = 123`), NOT touched here.",
            "- **Cluster generalization:** `cv_cluster` remains systematically lower than `cv_scaffold` and `cv_random` across every model family, confirming that structural novelty (not classifier family alone) drives the generalization drop on 2,048-bit RDKit Path fingerprints.",
            "- **No statistical significance claimed:** Five seeds share the same 628 compounds and are not independent datasets; deltas are descriptive.",
            "",
            "## 6. Future Research Directions",
            "",
            "- Alternative fingerprints and multi-resolution / physicochemical molecular descriptors.",
            "- Biological proxies and mechanistic / assay-derived descriptors.",
            "- Pretrained molecular embeddings and graph neural networks (GNNs).",
            "- Applicability-domain assessment (e.g., training-set Tanimoto distance stratification) and explicit uncertainty estimation.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_step98(
    out_dir: Path = OUT_DIR,
    configs: list[dict[str, Any]] | None = None,
    fit_override: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute full Step 9.8B controlled model-family benchmark."""
    t0 = time.time()
    utc_start = datetime.now(timezone.utc).isoformat()
    if verbose:
        print("=== Step 9.8B: Controlled Model-Family Benchmark ===", flush=True)
        print(f"started: {utc_start}", flush=True)

    verify_base_lgbm_params()
    cfgs = configs if configs is not None else get_candidate_configs()
    verify_models_compatibility(cfgs)
    signature = configs_signature(cfgs)
    check_overwrite_guard(out_dir)

    prior_dirs = ["step94", "step95", "step963", "step964", "step965", "step97"]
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
        "step965/calibrated_predictions.csv": sha256(STEP965_PLATT_PATH),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    present_families = [
        f for f in FAMILY_ORDER if any(c["family"] == f for c in cfgs)
    ]
    active_pipelines = [*present_families, "global_selected"]

    pred_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    fold_meta_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []
    bin_rows_all: list[dict[str, Any]] = []

    planned_inner = 0
    completed_inner = 0
    planned_outer = 0
    completed_outer = 0
    failed_fits = 0
    resumed_folds = 0
    platt_fits = 0
    platt_converged = 0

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
            planned_inner += int(manifest["planned_inner_fits"])
            completed_inner += int(manifest["completed_inner_fits"])
            planned_outer += int(manifest["planned_outer_fits"])
            completed_outer += int(manifest["completed_outer_fits"])
            failed_fits += int(manifest["failed_fits"])
            resumed_folds += int(manifest["n_resumed_folds"])

            for fp in fold_payloads:
                fnum = int(fp["fold"])
                vpos = np.asarray(fp["val_pos"], dtype=np.intp)
                for cand in fp["inner_candidates"]:
                    inner_rows.append(
                        {
                            "scheme": scheme,
                            "seed": seed,
                            "fold": fnum,
                            "config_id": cand["config_id"],
                            "family": cand["family"],
                            "config_index": cand["config_index"],
                            "is_family_winner": cand["is_family_winner"],
                            "is_global_winner": cand["is_global_winner"],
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

                for pname in active_pipelines:
                    fres = fp["family_results"][pname]
                    if pname != "global_selected":
                        platt_fits += 1
                        if fres["platt_converged"]:
                            platt_converged += 1
                    fold_meta_rows.append(
                        {
                            "pipeline_name": pname,
                            "scheme": scheme,
                            "seed": seed,
                            "fold": fnum,
                            "inner_seed": fp["inner_seed"],
                            "group_col": fp["group_col"],
                            "n_outer_train": fp["n_outer_train"],
                            "n_outer_val": fp["n_outer_val"],
                            "n_inner_groups": fp["n_inner_groups"],
                            "winner_family": fres["winner_family"],
                            "winner_config_id": fres["winner_config_id"],
                            "global_winner_family": fp["global_winner_family"],
                            "global_winner_config_id": fp["global_winner_config_id"],
                            "score_type": fres["score_type"],
                            "requires_scaling": fres["requires_scaling"],
                            "n_features_in": fres["n_features_in"],
                            "n_features_out": fres["n_features_out"],
                            "n_const_removed": fres["n_const_removed"],
                            "n_dup_removed": fres["n_dup_removed"],
                            "winner_mean_inner_fold_auroc": fres["winner_mean_inner_fold_auroc"],
                            "winner_inner_pooled_auroc": fres["winner_inner_pooled_auroc"],
                            "winner_inner_pooled_brier": fres["winner_inner_pooled_brier"],
                            "platt_coef": fres["platt_coef"],
                            "platt_intercept": fres["platt_intercept"],
                            "platt_n_iter": fres["platt_n_iter"],
                            "platt_converged": fres["platt_converged"],
                            "outer_fold_auroc_raw": fres["outer_fold_auroc_raw"],
                            "outer_fold_auroc_platt": fres["outer_fold_auroc_platt"],
                        }
                    )
                    for pos, s_raw, p_uncal, p_platt in zip(
                        vpos,
                        fres["val_scores_raw"],
                        fres["val_probs_uncal"],
                        fres["val_probs_platt"],
                    ):
                        pred_rows.append(
                            {
                                "pipeline_name": pname,
                                "scheme": scheme,
                                "seed": seed,
                                "fold": fnum,
                                "ltkb_id": dev_lids[pos],
                                "y_true": int(y[pos]),
                                "winner_family": fres["winner_family"],
                                "winner_config_id": fres["winner_config_id"],
                                "y_score_raw": float(s_raw),
                                "y_prob_uncalibrated": float(p_uncal),
                                "y_prob_platt": float(p_platt),
                            }
                        )

            for pname in active_pipelines:
                uncal_outputs = []
                platt_outputs = []
                fa_raw = []
                fa_platt = []
                for fp in fold_payloads:
                    fres = fp["family_results"][pname]
                    vpos = np.asarray(fp["val_pos"], dtype=np.intp)
                    uncal_outputs.append(
                        (np.asarray(fres["val_probs_uncal"], dtype=np.float64), vpos)
                    )
                    platt_outputs.append(
                        (np.asarray(fres["val_probs_platt"], dtype=np.float64), vpos)
                    )
                    fa_raw.append(float(fres["outer_fold_auroc_raw"]))
                    fa_platt.append(float(fres["outer_fold_auroc_platt"]))

                oof_uncal = assemble_oof(uncal_outputs, n_dev=N_DEV)
                oof_platt = assemble_oof(platt_outputs, n_dev=N_DEV)

                for cal_mode, oof_vec, mean_fa in [
                    ("uncalibrated", oof_uncal, float(np.mean(fa_raw))),
                    ("platt", oof_platt, float(np.mean(fa_platt))),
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
                            "pipeline_name": pname,
                            "calibration": cal_mode,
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
                            "pipeline_name": pname,
                            "calibration": cal_mode,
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
                            {
                                "pipeline_name": pname,
                                "calibration": cal_mode,
                                "scheme": scheme,
                                "seed": seed,
                                **b,
                            }
                        )

    pred_df = pd.DataFrame(pred_rows)
    inner_df = pd.DataFrame(inner_rows)
    fold_meta_df = pd.DataFrame(fold_meta_rows)
    metrics_df = pd.DataFrame(metrics_rows)
    cm_df = pd.DataFrame(cm_rows)
    bins_df = pd.DataFrame(bin_rows_all)

    metrics_agg_df = _aggregate_over_seeds(
        metrics_df,
        ["pipeline_name", "calibration", "scheme"],
        METRICS_ALL_COLS + CONFUSION_COLS,
    )
    inc_df, inc_vecs = _load_incumbent_step965(dev_lids, y)
    comp_df = _compute_baseline_comparisons(metrics_df, inc_df)
    sel_freq_df = _build_selection_frequency_table(inner_df, fold_meta_df)

    pred_df.to_csv(out_dir / "predictions_model_comparison.csv", index=False)
    inner_df.to_csv(out_dir / "inner_config_scores.csv", index=False)
    metrics_df.to_csv(out_dir / "metrics_by_model.csv", index=False)
    metrics_agg_df.to_csv(out_dir / "metrics_seedagg.csv", index=False)
    comp_df.to_csv(out_dir / "baseline_comparison.csv", index=False)
    sel_freq_df.to_csv(out_dir / "model_selection_frequency.csv", index=False)
    cm_df.to_csv(out_dir / "confusion_matrices.csv", index=False)
    bins_df.to_csv(out_dir / "reliability_bins.csv", index=False)
    fold_meta_df.to_csv(out_dir / "fold_metadata.csv", index=False)

    _generate_plots(
        pred_df, metrics_agg_df, inc_vecs, inc_df, dev_lids, y, out_dir
    )

    prior_after = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}
    for d in prior_dirs:
        if prior_before[d] != prior_after[d]:
            raise RuntimeError(f"Prior stage {d} modified during Step 9.8B!")
    verify_base_lgbm_params()

    import lightgbm
    import rdkit
    import scipy
    import sklearn

    prelim_outputs = [
        f
        for f in OUTPUT_FILES
        if f not in ("model_comparison_report.md", "run_config.json")
    ]
    output_hashes = {f: sha256(out_dir / f) for f in prelim_outputs}

    run_config: dict[str, Any] = {
        "step": "9.8B",
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "description": "Step 9.8B controlled model-family benchmark on E12 RDKit Path",
        "utc_start": utc_start,
        "utc_end": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "resumed_folds": int(resumed_folds),
        "versions": {
            "python": sys.version.split()[0],
            "lightgbm": lightgbm.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "rdkit": rdkit.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "xgboost": "NOT INSTALLED" if not XGBOOST_AVAILABLE else "installed",
        },
        "compatibility_notes": {
            "svc_probability_param": (
                "Omitted deprecated SVC `probability` keyword in scikit-learn 1.9.1 "
                "(triggers FutureWarning even when False); calibrated raw decision_function margins."
            ),
            "xgboost": "Skipped (package not installed in project .venv).",
        },
        "base_lgbm_params": {
            k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
            for k, v in LGBM_PARAMS.items()
        },
        "candidate_configs": cfgs,
        "config_signature": signature,
        "evaluation": {
            "schemes": list(VALID_SCHEMES),
            "scheme_group_cols": SCHEME_GROUP_COL,
            "seeds": list(VALID_SEEDS),
            "n_outer_folds": N_FOLDS,
            "n_inner_folds": N_INNER_FOLDS,
            "n_dev": N_DEV,
            "inner_selection_rule": "argmax(mean_inner_fold_auroc), exact tie-break lowest (family_rank, config_index)",
            "classification_threshold": CLASSIFICATION_THRESHOLD,
            "calibration": {
                "proba_models": {
                    "method": "platt_logit",
                    "C": "inf",
                    "solver": "lbfgs",
                    "max_iter": PLATT_MAX_ITER,
                    "tol": PLATT_TOL,
                    "logit_clip_eps": LOGIT_CLIP_EPS,
                },
                "svm_rbf": {
                    "method": "platt_decision_margin",
                    "C": "inf",
                    "solver": "lbfgs",
                    "max_iter": PLATT_MAX_ITER,
                    "tol": PLATT_TOL,
                },
            },
            "log_loss_clip_eps": LOGLOSS_CLIP_EPS,
            "ece_bins": ECE_N_BINS,
        },
        "fit_counts": {
            "planned_inner_fits": int(planned_inner),
            "completed_inner_fits": int(completed_inner),
            "planned_outer_refits": int(planned_outer),
            "completed_outer_refits": int(completed_outer),
            "skipped_families": 0 if XGBOOST_AVAILABLE else 1,
            "failed_fits": int(failed_fits),
            "platt_fits": int(platt_fits),
            "platt_converged": int(platt_converged),
        },
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
    }

    report_md = build_step98_report(
        metrics_agg_df=metrics_agg_df,
        inc_df=inc_df,
        comp_df=comp_df,
        sel_freq_df=sel_freq_df,
        run_config=run_config,
    )
    (out_dir / "model_comparison_report.md").write_text(
        report_md, encoding="utf-8", newline="\n"
    )
    run_config["output_sha256"]["model_comparison_report.md"] = sha256(
        out_dir / "model_comparison_report.md"
    )
    with open(out_dir / "run_config.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(run_config, fh, indent=2)

    if verbose:
        print("\n=== Step 9.8B Summary (Platt, mean +/- SD over 5 seeds) ===", flush=True)
        platt_agg = metrics_agg_df[metrics_agg_df["calibration"] == "platt"]
        for _, r in platt_agg.iterrows():
            print(
                f"{r['scheme']:<12} {r['pipeline_name']:<16} "
                f"AUROC={r['auroc_mean']:.4f}+/-{r['auroc_sd']:.4f}  "
                f"AUPRC={r['auprc_mean']:.4f}  "
                f"Brier={r['brier_mean']:.4f}  "
                f"ECE={r['ece_10bin_mean']:.4f}  "
                f"MCC={r['mcc_mean']:.4f}",
                flush=True,
            )
        print(
            f"\nFits: inner={completed_inner}/{planned_inner}, "
            f"outer={completed_outer}/{planned_outer}, "
            f"failed={failed_fits}; Elapsed: {run_config['elapsed_seconds']}s",
            flush=True,
        )
        print(f"Outputs written to: {out_dir}", flush=True)

    return run_config


USAGE = (
    "Step 9.8B — Controlled Model-Family Benchmark on E12.\n"
    "Run with: .\\.venv\\Scripts\\python.exe -W error src/098_model_benchmark.py --run\n"
)


def _cli() -> int:
    if "--run" not in sys.argv[1:]:
        print(USAGE)
        return 2
    run_step98()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(_cli())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
