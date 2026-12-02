"""
src/099_representation_benchmark.py
===================================
Step 9.9 — Controlled Molecular Representation Benchmark.

Usage (explicit --run flag required):
    .\\.venv\\Scripts\\python.exe -W error src/099_representation_benchmark.py --run

Importing this module performs NO fitting and NO file writes.
"""

from __future__ import annotations

import json
import subprocess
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
    load_dev_lids,
    load_labels,
    load_splits,
)
from pipeline_model import CLASSIFICATION_THRESHOLD, LGBM_PARAMS, assemble_oof
from step99_features import (
    ECFP6_PATH,
    REPRESENTATION_LABELS,
    REPRESENTATION_ORDER,
    compute_all_representations,
    get_representation_specs,
    save_representation_artifacts,
)
from step99_runner import (
    APPROVED_LGBM_BASE,
    FAMILY_ORDER,
    SCHEMA_VERSION,
    configs_signature,
    get_candidate_configs,
    run_block,
    sha256,
    verify_base_lgbm_params,
    verify_models_compatibility,
)

PROCESSED = Path("data/processed")
OUT_DIR = PROCESSED / "step99"
STEP965_PLATT_PATH = PROCESSED / "step965" / "calibrated_predictions.csv"
STEP98_PREDS_PATH = PROCESSED / "step98" / "predictions_model_comparison.csv"

# Avoid joblib worker warning spam & OpenMP thread oversubscription on continuous features
DEFAULT_RUNTIME_FIT_OVERRIDE: dict[str, dict[str, Any]] = {
    "rf": {"n_jobs": 1},
    "et": {"n_jobs": 1},
    "lgbm": {"n_jobs": 4},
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
    "predictions_representation_benchmark.csv",
    "inner_config_scores.csv",
    "metrics_by_rep_model.csv",
    "metrics_seedagg.csv",
    "baseline_comparison.csv",
    "selection_frequency.csv",
    "confusion_matrices.csv",
    "reliability_bins.csv",
    "fold_metadata.csv",
    "roc_curves.png",
    "pr_curves.png",
    "reliability_diagrams.png",
    "representation_benchmark_report.md",
    "run_config.json",
]


def _git_head() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return res.stdout.strip()
    except Exception:
        return "UNKNOWN"


def check_overwrite_guard(out_dir: Path) -> None:
    if (out_dir / "run_config.json").exists():
        raise FileExistsError(
            f"Step 9.9 outputs already exist in {out_dir} (run_config.json present). "
            "Refusing to overwrite."
        )
    if out_dir.exists():
        for p in out_dir.iterdir():
            if p.name not in ("checkpoints", "features"):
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


def _load_paired_baseline(
    baseline_name: str,
    df_base: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> pd.DataFrame:
    """Verify exact 1-to-1 key matching and compute seed-level paired deltas."""
    keys = ["scheme", "seed", "fold", "ltkb_id"]
    if df_base["ltkb_id"].isna().any() or df_base.duplicated(keys).any():
        raise ValueError(f"Duplicate or null keys in baseline {baseline_name}")
    if len(df_base) != len(VALID_SCHEMES) * len(VALID_SEEDS) * N_DEV:
        raise ValueError(f"Unexpected row count in baseline {baseline_name}: {len(df_base)}")

    platt_base_metrics: dict[tuple[str, int], dict[str, float]] = {}
    for (sch, sd), grp in df_base.groupby(["scheme", "seed"]):
        m, _ = compute_full_metrics(
            grp["y_true"].to_numpy(dtype=np.int64),
            grp["y_prob_platt"].to_numpy(dtype=np.float64),
        )
        platt_base_metrics[(sch, int(sd))] = m

    delta_cols = [
        "auroc",
        "auprc",
        "brier",
        "log_loss",
        "ece_10bin",
        "cal_slope",
        "cal_intercept",
        "mcc",
        "balanced_accuracy",
    ]
    rows: list[dict[str, Any]] = []
    for (rep_name, fam), rep_grp in pred_df.groupby(
        ["representation", "family"], sort=False
    ):
        # Verify strict 1-to-1 join on (scheme, seed, fold, ltkb_id)
        if rep_grp.duplicated(keys).any():
            raise ValueError(f"Duplicate keys in step99 ({rep_name}, {fam})")
        merged = rep_grp.merge(
            df_base[keys + ["y_true", "y_prob_platt"]],
            on=keys,
            suffixes=("", "_base"),
            how="inner",
        )
        if len(merged) != len(df_base) or len(merged) != len(rep_grp):
            raise ValueError(
                f"Incomplete paired join for ({rep_name}, {fam}) vs {baseline_name}: "
                f"{len(merged)} vs {len(df_base)}"
            )
        if not (merged["y_true"] == merged["y_true_base"]).all():
            raise ValueError(f"Label mismatch in paired join ({rep_name}, {fam})")

        for scheme in VALID_SCHEMES:
            seed_diffs: dict[str, list[float]] = {c: [] for c in delta_cols}
            for seed in VALID_SEEDS:
                s_sub = merged[
                    (merged["scheme"] == scheme) & (merged["seed"] == seed)
                ]
                m_rep, _ = compute_full_metrics(
                    s_sub["y_true"].to_numpy(dtype=np.int64),
                    s_sub["y_prob_platt"].to_numpy(dtype=np.float64),
                )
                m_bas = platt_base_metrics[(scheme, seed)]
                for col in delta_cols:
                    seed_diffs[col].append(float(m_rep[col]) - float(m_bas[col]))

            row: dict[str, Any] = {
                "representation": rep_name,
                "family": fam,
                "baseline": baseline_name,
                "scheme": scheme,
                "n_matched_rows": int(len(merged[merged["scheme"] == scheme])),
                "n_seeds": len(VALID_SEEDS),
            }
            for col in delta_cols:
                diffs = seed_diffs[col]
                row[f"delta_{col}_mean"] = float(np.mean(diffs))
                row[f"delta_{col}_sd"] = float(np.std(diffs, ddof=1))
                for s_val, d_val in zip(VALID_SEEDS, diffs):
                    row[f"delta_{col}_s{s_val}"] = float(d_val)
                if col in ("brier", "log_loss", "ece_10bin"):
                    row[f"n_seeds_improved_{col}"] = int(sum(d < 0.0 for d in diffs))
                elif col in ("auroc", "auprc", "mcc", "balanced_accuracy"):
                    row[f"n_seeds_improved_{col}"] = int(sum(d > 0.0 for d in diffs))
            rows.append(row)
    return pd.DataFrame(rows)


def _generate_plots(
    pred_df: pd.DataFrame,
    metrics_agg_df: pd.DataFrame,
    dev_lids: list[str],
    y: np.ndarray,
    out_dir: Path,
) -> None:
    """Plot ROC, PR, and reliability diagrams across all 6 representations (Extra Trees)."""
    lid_to_pos = {lid: i for i, lid in enumerate(dev_lids)}
    colors = {
        "rdkit_path": "#1f77b4",
        "ecfp4": "#ff7f0e",
        "ecfp6": "#2ca02c",
        "maccs": "#9467bd",
        "descriptors": "#8c564b",
        "ecfp4_desc": "#d62728",
    }

    def _mean_oof(rep_name: str, fam: str, scheme: str) -> np.ndarray:
        sub = pred_df[
            (pred_df["representation"] == rep_name)
            & (pred_df["family"] == fam)
            & (pred_df["scheme"] == scheme)
        ]
        mat = np.empty((len(VALID_SEEDS), len(dev_lids)), dtype=np.float64)
        for s_idx, seed in enumerate(VALID_SEEDS):
            ss = sub[sub["seed"] == seed]
            for lid, prob in zip(ss["ltkb_id"], ss["y_prob_platt"]):
                mat[s_idx, lid_to_pos[lid]] = float(prob)
        return np.mean(mat, axis=0)

    # 1. ROC Curves (Extra Trees across 6 representations + rdkit_path LGBM ref)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharex=True, sharey=True)
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k:", lw=1.0, label="Chance (0.500)")
        lg_row = metrics_agg_df[
            (metrics_agg_df["representation"] == "rdkit_path")
            & (metrics_agg_df["family"] == "lgbm")
            & (metrics_agg_df["calibration"] == "platt")
            & (metrics_agg_df["scheme"] == scheme)
        ].iloc[0]
        fpr, tpr, _ = roc_curve(y, _mean_oof("rdkit_path", "lgbm", scheme))
        ax.plot(
            fpr,
            tpr,
            color="#222222",
            ls="--",
            lw=1.9,
            label=f"Path + LGBM ({lg_row['auroc_mean']:.4f}±{lg_row['auroc_sd']:.4f})",
        )
        for rep_name in REPRESENTATION_ORDER:
            row = metrics_agg_df[
                (metrics_agg_df["representation"] == rep_name)
                & (metrics_agg_df["family"] == "et")
                & (metrics_agg_df["calibration"] == "platt")
                & (metrics_agg_df["scheme"] == scheme)
            ].iloc[0]
            fpr, tpr, _ = roc_curve(y, _mean_oof(rep_name, "et", scheme))
            ax.plot(
                fpr,
                tpr,
                color=colors[rep_name],
                lw=1.7,
                label=f"{REPRESENTATION_LABELS[rep_name]} ({row['auroc_mean']:.4f}±{row['auroc_sd']:.4f})",
            )
        ax.set_title(scheme)
        ax.set_xlabel("False positive rate")
        if ax is axes[0]:
            ax.set_ylabel("True positive rate")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.1)
    fig.suptitle(
        "Step 9.9 ROC Curves across Representations (Extra Trees + Platt, seed-mean OOF)",
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=180)
    plt.close(fig)

    # 2. PR Curves
    pos_rate = float(np.mean(y))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharex=True, sharey=True)
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.axhline(pos_rate, color="k", ls=":", lw=1.0, label=f"No-skill ({pos_rate:.4f})")
        lg_row = metrics_agg_df[
            (metrics_agg_df["representation"] == "rdkit_path")
            & (metrics_agg_df["family"] == "lgbm")
            & (metrics_agg_df["calibration"] == "platt")
            & (metrics_agg_df["scheme"] == scheme)
        ].iloc[0]
        prec, rec, _ = precision_recall_curve(y, _mean_oof("rdkit_path", "lgbm", scheme))
        ax.plot(
            rec,
            prec,
            color="#222222",
            ls="--",
            lw=1.9,
            label=f"Path + LGBM ({lg_row['auprc_mean']:.4f}±{lg_row['auprc_sd']:.4f})",
        )
        for rep_name in REPRESENTATION_ORDER:
            row = metrics_agg_df[
                (metrics_agg_df["representation"] == rep_name)
                & (metrics_agg_df["family"] == "et")
                & (metrics_agg_df["calibration"] == "platt")
                & (metrics_agg_df["scheme"] == scheme)
            ].iloc[0]
            prec, rec, _ = precision_recall_curve(y, _mean_oof(rep_name, "et", scheme))
            ax.plot(
                rec,
                prec,
                color=colors[rep_name],
                lw=1.7,
                label=f"{REPRESENTATION_LABELS[rep_name]} ({row['auprc_mean']:.4f}±{row['auprc_sd']:.4f})",
            )
        ax.set_title(scheme)
        ax.set_xlabel("Recall")
        if ax is axes[0]:
            ax.set_ylabel("Precision")
        ax.set_ylim(0.60, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=7.1)
    fig.suptitle(
        "Step 9.9 PR Curves across Representations (Extra Trees + Platt, seed-mean OOF)",
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png", dpi=180)
    plt.close(fig)

    # 3. Reliability Diagrams
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharex=True, sharey=True)
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k:", lw=1.1, label="Perfect")
        for rep_name in REPRESENTATION_ORDER:
            row = metrics_agg_df[
                (metrics_agg_df["representation"] == rep_name)
                & (metrics_agg_df["family"] == "et")
                & (metrics_agg_df["calibration"] == "platt")
                & (metrics_agg_df["scheme"] == scheme)
            ].iloc[0]
            _, bins = compute_ece_and_bins(
                y, _mean_oof(rep_name, "et", scheme), n_bins=ECE_N_BINS
            )
            xs = [b["mean_pred"] for b in bins if b["n"] > 0]
            ys = [b["frac_pos"] for b in bins if b["n"] > 0]
            ax.plot(
                xs,
                ys,
                marker="o",
                ms=3.8,
                lw=1.6,
                color=colors[rep_name],
                label=f"{REPRESENTATION_LABELS[rep_name]} (ECE={row['ece_10bin_mean']:.3f})",
            )
        ax.set_title(scheme)
        ax.set_xlabel("Mean predicted probability")
        if ax is axes[0]:
            ax.set_ylabel("Observed fraction positive")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.1)
    fig.suptitle(
        "Step 9.9 Reliability Diagrams across Representations (Extra Trees + Platt, 10 bins)",
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_diagrams.png", dpi=180)
    plt.close(fig)


def build_step99_report(
    metrics_agg_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    sel_freq_df: pd.DataFrame,
    run_config: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Step 9.9 — Molecular Representation Benchmark Report",
        "",
        "Development-only nested representation benchmark (`n = 628` drugs: 408 positive, 220 negative)",
        "across 6 representations and 3 model families (`lgbm`, `rf`, `et`), 3 CV schemes, and 5 seeds (`42–46`).",
        "Locked test (`n = 156`) and temporal/new-drug holdout (`n = 123`) remain untouched.",
        "",
        "## 1. Execution & Fit Accounting",
        "",
        f"- **Start Git commit:** `{run_config['git_head_start']}`",
        f"- **Planned / Completed / Failed inner fits:** `{run_config['fit_counts']['planned_inner_fits']}` / `{run_config['fit_counts']['completed_inner_fits']}` / `{run_config['fit_counts']['failed_fits']}`",
        f"- **Planned / Completed outer refits:** `{run_config['fit_counts']['planned_outer_refits']}` / `{run_config['fit_counts']['completed_outer_refits']}`",
        f"- **Platt fits:** `{run_config['fit_counts']['platt_converged']}/{run_config['fit_counts']['platt_fits']}` converged.",
        f"- **Elapsed runtime:** `{run_config['elapsed_seconds']}` s (`resumed_folds = {run_config['resumed_folds']}`).",
        "",
        "## 2. Seed-Aggregated Results (Platt-Calibrated OOF, mean ± SD across 5 seeds)",
        "",
        "| Scheme | Representation | Family | AUROC | AUPRC | Brier | LogLoss | ECE | Slope | MCC@0.5 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    platt_agg = metrics_agg_df[metrics_agg_df["calibration"] == "platt"]
    for scheme in VALID_SCHEMES:
        for rep_name in REPRESENTATION_ORDER:
            for fam in FAMILY_ORDER:
                r = platt_agg[
                    (platt_agg["scheme"] == scheme)
                    & (platt_agg["representation"] == rep_name)
                    & (platt_agg["family"] == fam)
                ].iloc[0]
                lines.append(
                    f"| {scheme} | {rep_name} | {fam} | "
                    f"{r['auroc_mean']:.4f}±{r['auroc_sd']:.4f} | "
                    f"{r['auprc_mean']:.4f}±{r['auprc_sd']:.4f} | "
                    f"{r['brier_mean']:.4f}±{r['brier_sd']:.4f} | "
                    f"{r['log_loss_mean']:.4f}±{r['log_loss_sd']:.4f} | "
                    f"{r['ece_10bin_mean']:.4f}±{r['ece_10bin_sd']:.4f} | "
                    f"{r['cal_slope_mean']:.3f} | "
                    f"{r['mcc_mean']:.4f}±{r['mcc_sd']:.4f} |"
                )

    for bname, btitle in [
        ("step965_E12_platt", "Step 9.6.5 Path + LightGBM + Platt"),
        ("step98_path_et_platt", "Step 9.8 Path + Extra Trees + Platt"),
    ]:
        lines.extend(
            [
                "",
                f"## 3. Paired Deltas vs {btitle} (mean ± SD; descriptive only)",
                "",
                "| Scheme | Representation | Family | ΔAUROC | Seeds >0 | ΔAUPRC | Seeds >0 | ΔBrier | ΔECE |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        sub_c = comp_df[comp_df["baseline"] == bname]
        for scheme in VALID_SCHEMES:
            for rep_name in REPRESENTATION_ORDER:
                for fam in FAMILY_ORDER:
                    r = sub_c[
                        (sub_c["scheme"] == scheme)
                        & (sub_c["representation"] == rep_name)
                        & (sub_c["family"] == fam)
                    ].iloc[0]
                    lines.append(
                        f"| {scheme} | {rep_name} | {fam} | "
                        f"{r['delta_auroc_mean']:+.4f}±{r['delta_auroc_sd']:.4f} | {int(r['n_seeds_improved_auroc'])}/5 | "
                        f"{r['delta_auprc_mean']:+.4f}±{r['delta_auprc_sd']:.4f} | {int(r['n_seeds_improved_auprc'])}/5 | "
                        f"{r['delta_brier_mean']:+.4f} | {r['delta_ece_10bin_mean']:+.4f} |"
                    )

    lines.extend(
        [
            "",
            "## 4. Configuration Selection Frequency (25 outer folds per rep × scheme × family)",
            "",
            "| Scheme | Representation | Family | Config | Wins (/25) | Mean Inner AUROC |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for _, r in sel_freq_df.iterrows():
        lines.append(
            f"| {r['scheme']} | {r['representation']} | {r['family']} | {r['config_id']} | "
            f"{int(r['wins'])} | {r['mean_inner_fold_auroc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Interpretation & Scope Limitations",
            "",
            "- **Development benchmark only:** Evaluates representation quality across random, scaffold, and cluster generalization regimes on `n = 628` development drugs; does not constitute external validation or clinical DILI risk validation.",
            "- **No statistical significance claimed:** Five seeds share the same 628 drugs and are not independent datasets.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_step99(
    out_dir: Path = OUT_DIR,
    rep_subset: tuple[str, ...] | None = None,
    fit_override: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    utc_start = datetime.now(timezone.utc).isoformat()
    git_start = _git_head()
    if verbose:
        print("=== Step 9.9: Molecular Representation Benchmark ===", flush=True)
        print(f"started: {utc_start} | HEAD: {git_start}", flush=True)

    verify_base_lgbm_params()
    cfgs = get_candidate_configs()
    verify_models_compatibility(cfgs)
    check_overwrite_guard(out_dir)

    prior_dirs = ["step94", "step95", "step963", "step964", "step965", "step97", "step98"]
    prior_before = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}

    dev_lids = load_dev_lids()
    y = load_labels(dev_lids)
    splits_df = load_splits()
    groups_map = load_dev_group_map(dev_lids)

    reps = compute_all_representations(dev_lids=dev_lids, verify_incumbents=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_csv_hashes = save_representation_artifacts(reps, dev_lids, out_dir)

    input_hashes: dict[str, str] = {
        "splits.csv": sha256(SPLITS_PATH),
        "parents_final.csv": sha256(FINAL_PATH),
        "features_rdkit_path.csv": sha256(RDKIT_PATH_PATH),
        "step965/calibrated_predictions.csv": sha256(STEP965_PLATT_PATH),
        "step98/predictions_model_comparison.csv": sha256(STEP98_PREDS_PATH),
    }
    if ECFP6_PATH.exists():
        input_hashes["features_ecfp6.csv"] = sha256(ECFP6_PATH)

    active_reps = rep_subset if rep_subset is not None else REPRESENTATION_ORDER
    eff_override = (
        fit_override if fit_override is not None else DEFAULT_RUNTIME_FIT_OVERRIDE
    )
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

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

    for rep_name in active_reps:
        rep_info = reps[rep_name]
        X_rep = rep_info["X"]
        desc_mask = rep_info["desc_mask"]
        rep_sha = rep_info["array_sha256"]

        for scheme in VALID_SCHEMES:
            for seed in VALID_SEEDS:
                manifest, fold_payloads = run_block(
                    rep_name=rep_name,
                    rep_array_sha256=rep_sha,
                    scheme=scheme,
                    seed=seed,
                    ckpt_root=ckpt_root,
                    X=X_rep,
                    desc_mask=desc_mask,
                    y=y,
                    dev_lids=dev_lids,
                    groups_map=groups_map,
                    splits_df=splits_df,
                    configs=cfgs,
                    input_hashes=input_hashes,
                    fit_override=eff_override,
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
                                "representation": rep_name,
                                "scheme": scheme,
                                "seed": seed,
                                "fold": fnum,
                                "config_id": cand["config_id"],
                                "family": cand["family"],
                                "config_index": cand["config_index"],
                                "is_family_winner": cand["is_family_winner"],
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

                    for fam in FAMILY_ORDER:
                        fres = fp["family_results"][fam]
                        platt_fits += 1
                        if fres["platt_converged"]:
                            platt_converged += 1
                        fold_meta_rows.append(
                            {
                                "representation": rep_name,
                                "family": fam,
                                "scheme": scheme,
                                "seed": seed,
                                "fold": fnum,
                                "inner_seed": fp["inner_seed"],
                                "group_col": fp["group_col"],
                                "n_outer_train": fp["n_outer_train"],
                                "n_outer_val": fp["n_outer_val"],
                                "n_inner_groups": fp["n_inner_groups"],
                                "winner_config_id": fres["winner_config_id"],
                                "n_features_in": fres["n_features_in"],
                                "n_features_out": fres["n_features_out"],
                                "n_const_removed": fres["n_const_removed"],
                                "n_dup_removed": fres["n_dup_removed"],
                                "n_nonfinite_train": fres["n_nonfinite_train"],
                                "winner_mean_inner_fold_auroc": fres["winner_mean_inner_fold_auroc"],
                                "platt_coef": fres["platt_coef"],
                                "platt_intercept": fres["platt_intercept"],
                                "platt_n_iter": fres["platt_n_iter"],
                                "platt_converged": fres["platt_converged"],
                                "outer_fold_auroc_raw": fres["outer_fold_auroc_raw"],
                                "outer_fold_auroc_platt": fres["outer_fold_auroc_platt"],
                            }
                        )
                        for pos, p_raw, p_platt in zip(
                            vpos, fres["val_probs_raw"], fres["val_probs_platt"]
                        ):
                            pred_rows.append(
                                {
                                    "representation": rep_name,
                                    "family": fam,
                                    "scheme": scheme,
                                    "seed": seed,
                                    "fold": fnum,
                                    "ltkb_id": dev_lids[pos],
                                    "y_true": int(y[pos]),
                                    "winner_config_id": fres["winner_config_id"],
                                    "y_prob_uncalibrated": float(p_raw),
                                    "y_prob_platt": float(p_platt),
                                }
                            )

                for fam in FAMILY_ORDER:
                    raw_out = []
                    pl_out = []
                    fa_raw = []
                    fa_pl = []
                    for fp in fold_payloads:
                        fres = fp["family_results"][fam]
                        vpos = np.asarray(fp["val_pos"], dtype=np.intp)
                        raw_out.append((np.asarray(fres["val_probs_raw"], dtype=np.float64), vpos))
                        pl_out.append((np.asarray(fres["val_probs_platt"], dtype=np.float64), vpos))
                        fa_raw.append(float(fres["outer_fold_auroc_raw"]))
                        fa_pl.append(float(fres["outer_fold_auroc_platt"]))

                    oof_raw = assemble_oof(raw_out, n_dev=N_DEV)
                    oof_pl = assemble_oof(pl_out, n_dev=N_DEV)
                    for cal_mode, oof_vec, mean_fa in [
                        ("uncalibrated", oof_raw, float(np.mean(fa_raw))),
                        ("platt", oof_pl, float(np.mean(fa_pl))),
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
                                "representation": rep_name,
                                "family": fam,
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
                                "representation": rep_name,
                                "family": fam,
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
                                    "representation": rep_name,
                                    "family": fam,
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
        ["representation", "family", "calibration", "scheme"],
        METRICS_ALL_COLS + CONFUSION_COLS,
    )

    df_s965 = pd.read_csv(STEP965_PLATT_PATH)
    df_s98 = pd.read_csv(STEP98_PREDS_PATH)
    df_s98_et = df_s98[df_s98["pipeline_name"] == "et"].copy()
    comp_965 = _load_paired_baseline("step965_E12_platt", df_s965, pred_df)
    comp_98 = _load_paired_baseline("step98_path_et_platt", df_s98_et, pred_df)
    comp_df = pd.concat([comp_965, comp_98], ignore_index=True)

    sel_rows = []
    for (sch, rep_name, fam, cid), grp in inner_df.groupby(
        ["scheme", "representation", "family", "config_id"], sort=False
    ):
        sel_rows.append(
            {
                "scheme": sch,
                "representation": rep_name,
                "family": fam,
                "config_id": cid,
                "n_folds": int(len(grp)),
                "wins": int(grp["is_family_winner"].sum()),
                "win_pct": round(100.0 * int(grp["is_family_winner"].sum()) / len(grp), 2),
                "mean_inner_fold_auroc": float(grp["mean_inner_fold_auroc"].mean()),
            }
        )
    sel_freq_df = pd.DataFrame(sel_rows)

    pred_df.to_csv(out_dir / "predictions_representation_benchmark.csv", index=False)
    inner_df.to_csv(out_dir / "inner_config_scores.csv", index=False)
    metrics_df.to_csv(out_dir / "metrics_by_rep_model.csv", index=False)
    metrics_agg_df.to_csv(out_dir / "metrics_seedagg.csv", index=False)
    comp_df.to_csv(out_dir / "baseline_comparison.csv", index=False)
    sel_freq_df.to_csv(out_dir / "selection_frequency.csv", index=False)
    cm_df.to_csv(out_dir / "confusion_matrices.csv", index=False)
    bins_df.to_csv(out_dir / "reliability_bins.csv", index=False)
    fold_meta_df.to_csv(out_dir / "fold_metadata.csv", index=False)

    if rep_subset is None:
        _generate_plots(pred_df, metrics_agg_df, dev_lids, y, out_dir)

    prior_after = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}
    for d in prior_dirs:
        if prior_before[d] != prior_after[d]:
            raise RuntimeError(f"Prior stage {d} modified during Step 9.9!")
    verify_base_lgbm_params()

    import lightgbm
    import rdkit
    import scipy
    import sklearn

    prelim = [
        f
        for f in OUTPUT_FILES
        if f not in ("representation_benchmark_report.md", "run_config.json")
        and (out_dir / f).exists()
    ]
    output_hashes = {f: sha256(out_dir / f) for f in prelim}
    output_hashes.update(feature_csv_hashes)

    run_config: dict[str, Any] = {
        "step": "9.9",
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "git_head_start": git_start,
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
        },
        "representations": get_representation_specs(),
        "representation_array_sha256": {
            k: reps[k]["array_sha256"] for k in active_reps
        },
        "base_lgbm_params": {
            k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
            for k, v in LGBM_PARAMS.items()
        },
        "candidate_configs": cfgs,
        "runtime_fit_override": eff_override,
        "config_signatures": {
            k: configs_signature(k, reps[k]["array_sha256"], cfgs)
            for k in active_reps
        },
        "evaluation": {
            "schemes": list(VALID_SCHEMES),
            "scheme_group_cols": SCHEME_GROUP_COL,
            "seeds": list(VALID_SEEDS),
            "n_outer_folds": N_FOLDS,
            "n_inner_folds": N_INNER_FOLDS,
            "n_dev": N_DEV,
            "inner_selection_rule": "argmax(mean_inner_fold_auroc), exact tie-break lowest config_index",
            "classification_threshold": CLASSIFICATION_THRESHOLD,
            "calibration": {
                "method": "platt_logit",
                "C": "inf",
                "solver": "lbfgs",
                "max_iter": PLATT_MAX_ITER,
                "tol": PLATT_TOL,
                "logit_clip_eps": LOGIT_CLIP_EPS,
            },
        },
        "fit_counts": {
            "planned_inner_fits": int(planned_inner),
            "completed_inner_fits": int(completed_inner),
            "planned_outer_refits": int(planned_outer),
            "completed_outer_refits": int(completed_outer),
            "failed_fits": int(failed_fits),
            "platt_fits": int(platt_fits),
            "platt_converged": int(platt_converged),
        },
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
    }

    if rep_subset is None:
        report_md = build_step99_report(metrics_agg_df, comp_df, sel_freq_df, run_config)
        (out_dir / "representation_benchmark_report.md").write_text(
            report_md, encoding="utf-8", newline="\n"
        )
        run_config["output_sha256"]["representation_benchmark_report.md"] = sha256(
            out_dir / "representation_benchmark_report.md"
        )

    with open(out_dir / "run_config.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(run_config, fh, indent=2)

    if verbose:
        print(
            f"\nStep 9.9 complete: inner={completed_inner}/{planned_inner}, "
            f"outer={completed_outer}/{planned_outer}, failed={failed_fits}, "
            f"elapsed={run_config['elapsed_seconds']}s",
            flush=True,
        )
    return run_config


USAGE = (
    "Step 9.9 — Molecular Representation Benchmark.\n"
    "Run with: .\\.venv\\Scripts\\python.exe -W error src/099_representation_benchmark.py --run\n"
)


def _cli() -> int:
    if "--run" not in sys.argv[1:]:
        print(USAGE)
        return 2
    run_step99()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(_cli())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
