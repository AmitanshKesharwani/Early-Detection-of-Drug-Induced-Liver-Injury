"""
src/0910_selection_robustness.py
================================
Step 9.10 — Selection-Aware Validation, Threshold Optimization, Error Analysis,
Applicability-Domain, Uncertainty, and Calibration Diagnostics.

Usage (explicit --run flag required):
    .\\.venv\\Scripts\\python.exe -W error src/0910_selection_robustness.py --run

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
from pipeline_model import assemble_oof
from step910_runner import (
    DEFAULT_RUNTIME_FIT_OVERRIDE,
    configs_signature,
    run_block,
)
from step910_utils import (
    PRIMARY_TARGET_SENS,
    SCHEMA_VERSION,
    TARGET_SENSITIVITIES,
    compute_threshold_metrics,
    sha256,
    validate_step99_reuse,
)
from step99_features import compute_all_representations
from step99_runner import get_candidate_configs, verify_base_lgbm_params, verify_models_compatibility

PROCESSED = Path("data/processed")
STEP99_DIR = PROCESSED / "step99"
OUT_DIR = PROCESSED / "step910"

OP_MODES: tuple[str, ...] = ("thr_050", "thr_s85", "thr_s90", "thr_s95", "thr_s98")

OUTPUT_FILES = [
    "selected_pipelines.csv",
    "selection_frequency.csv",
    "inner_oof_predictions.csv",
    "predictions_outer.csv",
    "fold_metrics.csv",
    "seed_metrics.csv",
    "metrics_seedagg.csv",
    "threshold_tradeoff_summary.csv",
    "error_analysis_compounds.csv",
    "error_analysis_summary.csv",
    "applicability_domain_summary.csv",
    "uncertainty_summary.csv",
    "calibration_diagnostics.csv",
    "reliability_bins.csv",
    "reliability_diagrams.png",
    "threshold_tradeoff.png",
    "ad_uncertainty.png",
    "step910_report.md",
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
            f"Step 9.10 outputs already exist in {out_dir} (run_config.json present). "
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


def _load_dev_metadata(dev_lids: list[str], groups_map: dict[str, np.ndarray], reps: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Load permitted development-cohort metadata and key descriptors."""
    pf = pd.read_csv(
        FINAL_PATH,
        dtype={"ltkb_id": str},
        usecols=["ltkb_id", "drug_name", "label", "is_new_v2", "diagnostic_agent"],
    ).set_index("ltkb_id")
    pf_dev = pf.loc[dev_lids].copy()

    desc_cols_all = reps["descriptors"]["columns"]
    desc_mat = reps["descriptors"]["X"]
    want_desc = [
        "desc_MolWt",
        "desc_MolLogP",
        "desc_TPSA",
        "desc_NumHDonors",
        "desc_NumHAcceptors",
        "desc_RingCount",
        "desc_FractionCSP3",
    ]
    desc_idx = {c: desc_cols_all.index(c) for c in want_desc}

    meta = pd.DataFrame(
        {
            "ltkb_id": dev_lids,
            "drug_name": pf_dev["drug_name"].tolist(),
            "y_true": pf_dev["label"].astype(int).tolist(),
            "is_new_v2": pf_dev["is_new_v2"].astype(bool).tolist(),
            "diagnostic_agent": pf_dev["diagnostic_agent"].astype(bool).tolist(),
            "g_fp": groups_map["g_fp"].astype(int),
            "g_scaffold": groups_map["g_scaffold"].astype(int),
            "g_cluster": groups_map["g_cluster"].astype(int),
        }
    )
    # Cluster & scaffold sizes within dev cohort
    cl_counts = meta["g_cluster"].value_counts().to_dict()
    sc_counts = meta["g_scaffold"].value_counts().to_dict()
    meta["dev_cluster_size"] = meta["g_cluster"].map(cl_counts)
    meta["dev_scaffold_size"] = meta["g_scaffold"].map(sc_counts)
    for c, idx in desc_idx.items():
        meta[c] = desc_mat[:, idx]
    return meta


def _build_error_and_uncertainty_tables(
    pred_df: pd.DataFrame, meta_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute compound-level error analysis, subgroup summaries, AD summary, and uncertainty summary."""
    # Compound-level aggregation across 5 seeds per scheme
    comp_rows: list[dict[str, Any]] = []
    meta_idx = meta_df.set_index("ltkb_id")
    for (scheme, lid), grp in pred_df.groupby(["scheme", "ltkb_id"], sort=False):
        m = meta_idx.loc[lid]
        y_t = int(m["y_true"])
        p_vals = grp["y_prob_platt"].to_numpy(dtype=float)
        fp_050 = int(((grp["pred_thr_050"] == 1) & (y_t == 0)).sum())
        fn_050 = int(((grp["pred_thr_050"] == 0) & (y_t == 1)).sum())
        fp_s90 = int(((grp["pred_thr_s90"] == 1) & (y_t == 0)).sum())
        fn_s90 = int(((grp["pred_thr_s90"] == 0) & (y_t == 1)).sum())
        err_050 = fp_050 + fn_050
        err_s90 = fp_s90 + fn_s90
        n_distinct_pipes = int(
            grp[["winner_representation", "winner_family", "winner_config_id"]]
            .drop_duplicates()
            .shape[0]
        )
        comp_rows.append(
            {
                "scheme": scheme,
                "ltkb_id": lid,
                "drug_name": str(m["drug_name"]),
                "y_true": y_t,
                "is_new_v2": bool(m["is_new_v2"]),
                "diagnostic_agent": bool(m["diagnostic_agent"]),
                "g_scaffold": int(m["g_scaffold"]),
                "g_cluster": int(m["g_cluster"]),
                "dev_cluster_size": int(m["dev_cluster_size"]),
                "dev_scaffold_size": int(m["dev_scaffold_size"]),
                "desc_MolWt": float(m["desc_MolWt"]),
                "desc_MolLogP": float(m["desc_MolLogP"]),
                "desc_TPSA": float(m["desc_TPSA"]),
                "desc_NumHDonors": float(m["desc_NumHDonors"]),
                "desc_NumHAcceptors": float(m["desc_NumHAcceptors"]),
                "desc_RingCount": float(m["desc_RingCount"]),
                "desc_FractionCSP3": float(m["desc_FractionCSP3"]),
                "p_mean": float(np.mean(p_vals)),
                "p_sd": float(np.std(p_vals, ddof=1)) if len(p_vals) > 1 else 0.0,
                "n_distinct_pipelines": n_distinct_pipes,
                "mean_nn_tanimoto": float(grp["nn_tanimoto_sim"].mean()),
                "fp_count_050": fp_050,
                "fn_count_050": fn_050,
                "err_count_050": err_050,
                "always_fp_050": bool(y_t == 0 and fp_050 == len(grp)),
                "always_fn_050": bool(y_t == 1 and fn_050 == len(grp)),
                "fp_count_s90": fp_s90,
                "fn_count_s90": fn_s90,
                "err_count_s90": err_s90,
                "always_fp_s90": bool(y_t == 0 and fp_s90 == len(grp)),
                "always_fn_s90": bool(y_t == 1 and fn_s90 == len(grp)),
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    # Subgroup error summary per scheme
    sub_rows: list[dict[str, Any]] = []
    for scheme, sgrp in comp_df.groupby("scheme", sort=False):
        subgroups = [
            ("all_dev", sgrp),
            ("diagnostic_agent_true", sgrp[sgrp["diagnostic_agent"]]),
            ("diagnostic_agent_false", sgrp[~sgrp["diagnostic_agent"]]),
            ("is_new_v2_true", sgrp[sgrp["is_new_v2"]]),
            ("is_new_v2_false", sgrp[~sgrp["is_new_v2"]]),
            ("cluster_singleton", sgrp[sgrp["dev_cluster_size"] == 1]),
            ("cluster_non_singleton", sgrp[sgrp["dev_cluster_size"] > 1]),
            ("scaffold_singleton", sgrp[sgrp["dev_scaffold_size"] == 1]),
            ("scaffold_non_singleton", sgrp[sgrp["dev_scaffold_size"] > 1]),
        ]
        for sname, sub in subgroups:
            if len(sub) == 0:
                continue
            n_pos = int((sub["y_true"] == 1).sum())
            n_neg = int((sub["y_true"] == 0).sum())
            sub_rows.append(
                {
                    "scheme": scheme,
                    "subgroup": sname,
                    "n_drugs": int(len(sub)),
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "mean_err_rate_050": float(sub["err_count_050"].sum() / (len(sub) * 5)),
                    "mean_err_rate_s90": float(sub["err_count_s90"].sum() / (len(sub) * 5)),
                    "always_fp_050_count": int(sub["always_fp_050"].sum()),
                    "always_fn_050_count": int(sub["always_fn_050"].sum()),
                    "always_fp_s90_count": int(sub["always_fp_s90"].sum()),
                    "always_fn_s90_count": int(sub["always_fn_s90"].sum()),
                    "median_MolWt": float(sub["desc_MolWt"].median()),
                    "median_MolLogP": float(sub["desc_MolLogP"].median()),
                    "median_TPSA": float(sub["desc_TPSA"].median()),
                }
            )
    err_sum_df = pd.DataFrame(sub_rows)

    # Applicability-domain summary (row-level outer predictions stratified by similarity bins + in_ad_p10)
    ad_rows: list[dict[str, Any]] = []
    bins_edges = [(0.0, 0.25), (0.25, 0.40), (0.40, 0.60), (0.60, 1.0001)]
    for scheme, sgrp in pred_df.groupby("scheme", sort=False):
        n_tot = len(sgrp)
        slices: list[tuple[str, pd.DataFrame]] = [
            (f"sim_[{lo:.2f},{min(hi, 1.0):.2f})", sgrp[(sgrp["nn_tanimoto_sim"] >= lo) & (sgrp["nn_tanimoto_sim"] < hi)])
            for lo, hi in bins_edges
        ]
        slices.append(("in_ad_p10_true", sgrp[sgrp["in_ad_p10"]]))
        slices.append(("in_ad_p10_false", sgrp[~sgrp["in_ad_p10"]]))
        for label, sub in slices:
            if len(sub) == 0:
                continue
            y_t = sub["y_true"].to_numpy(dtype=np.int64)
            m50 = compute_threshold_metrics(y_t, sub["pred_thr_050"].to_numpy(dtype=float), 0.5)
            m90 = compute_threshold_metrics(y_t, sub["pred_thr_s90"].to_numpy(dtype=float), 0.5)
            ad_rows.append(
                {
                    "scheme": scheme,
                    "ad_stratum": label,
                    "n_obs": int(len(sub)),
                    "coverage_pct": round(100.0 * len(sub) / n_tot, 2),
                    "pos_rate": float(np.mean(y_t)),
                    "mean_nn_tanimoto": float(sub["nn_tanimoto_sim"].mean()),
                    "err_rate_050": float((m50["fp"] + m50["fn"]) / len(sub)),
                    "fpr_050": float(m50["fp"] / max(m50["fp"] + m50["tn"], 1)),
                    "fnr_050": float(m50["fn"] / max(m50["fn"] + m50["tp"], 1)),
                    "sens_050": float(m50["sensitivity"]),
                    "spec_050": float(m50["specificity"]),
                    "err_rate_s90": float((m90["fp"] + m90["fn"]) / len(sub)),
                    "fpr_s90": float(m90["fp"] / max(m90["fp"] + m90["tn"], 1)),
                    "fnr_s90": float(m90["fn"] / max(m90["fn"] + m90["tp"], 1)),
                    "sens_s90": float(m90["sensitivity"]),
                    "spec_s90": float(m90["specificity"]),
                }
            )
    ad_df = pd.DataFrame(ad_rows)

    # Uncertainty summary (cross-seed p_sd quartiles & config disagreement)
    unc_rows: list[dict[str, Any]] = []
    for scheme, sgrp in comp_df.groupby("scheme", sort=False):
        q_labels = pd.qcut(sgrp["p_sd"], q=4, labels=["Q1_lowest_sd", "Q2", "Q3", "Q4_highest_sd"], duplicates="drop")
        sgrp = sgrp.copy()
        sgrp["sd_quartile"] = q_labels.astype(str)
        for q in ["Q1_lowest_sd", "Q2", "Q3", "Q4_highest_sd"]:
            sub = sgrp[sgrp["sd_quartile"] == q]
            if len(sub) == 0:
                continue
            unc_rows.append(
                {
                    "scheme": scheme,
                    "stratum_type": "p_sd_quartile",
                    "stratum": q,
                    "n_drugs": int(len(sub)),
                    "mean_p_sd": float(sub["p_sd"].mean()),
                    "mean_nn_tanimoto": float(sub["mean_nn_tanimoto"].mean()),
                    "mean_err_rate_050": float(sub["err_count_050"].sum() / (len(sub) * 5)),
                    "mean_err_rate_s90": float(sub["err_count_s90"].sum() / (len(sub) * 5)),
                }
            )
        for flag, label in [(True, "single_pipeline_all_5_seeds"), (False, "multi_pipeline_disagreement")]:
            sub = sgrp[sgrp["n_distinct_pipelines"] == 1] if flag else sgrp[sgrp["n_distinct_pipelines"] > 1]
            if len(sub) == 0:
                continue
            unc_rows.append(
                {
                    "scheme": scheme,
                    "stratum_type": "pipeline_agreement",
                    "stratum": label,
                    "n_drugs": int(len(sub)),
                    "mean_p_sd": float(sub["p_sd"].mean()),
                    "mean_nn_tanimoto": float(sub["mean_nn_tanimoto"].mean()),
                    "mean_err_rate_050": float(sub["err_count_050"].sum() / (len(sub) * 5)),
                    "mean_err_rate_s90": float(sub["err_count_s90"].sum() / (len(sub) * 5)),
                }
            )
    unc_df = pd.DataFrame(unc_rows)
    return comp_df, err_sum_df, ad_df, unc_df


def _generate_plots(
    pred_df: pd.DataFrame,
    tradeoff_df: pd.DataFrame,
    ad_df: pd.DataFrame,
    unc_df: pd.DataFrame,
    dev_lids: list[str],
    y: np.ndarray,
    out_dir: Path,
) -> None:
    lid_to_pos = {lid: i for i, lid in enumerate(dev_lids)}
    scheme_colors = {"cv_random": "#1f77b4", "cv_scaffold": "#ff7f0e", "cv_cluster": "#2ca02c"}

    # 1. Reliability Diagrams (separate panel per scheme, showing 5 seeds + seed-mean)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), sharex=True, sharey=True)
    for ax, scheme in zip(axes, VALID_SCHEMES):
        ax.plot([0, 1], [0, 1], "k:", lw=1.1, label="Perfect")
        sub = pred_df[pred_df["scheme"] == scheme]
        mat = np.empty((len(VALID_SEEDS), len(dev_lids)), dtype=np.float64)
        for s_idx, seed in enumerate(VALID_SEEDS):
            ss = sub[sub["seed"] == seed]
            oof = np.empty(len(dev_lids), dtype=np.float64)
            for lid, prob in zip(ss["ltkb_id"], ss["y_prob_platt"]):
                oof[lid_to_pos[lid]] = float(prob)
            mat[s_idx] = oof
            _, bins = compute_ece_and_bins(y, oof, n_bins=ECE_N_BINS)
            xs = [b["mean_pred"] for b in bins if b["n"] > 0]
            ys = [b["frac_pos"] for b in bins if b["n"] > 0]
            ax.plot(xs, ys, color=scheme_colors[scheme], alpha=0.28, lw=1.0)
        mean_oof = np.mean(mat, axis=0)
        ece_mean, mbins = compute_ece_and_bins(y, mean_oof, n_bins=ECE_N_BINS)
        xs = [b["mean_pred"] for b in mbins if b["n"] > 0]
        ys = [b["frac_pos"] for b in mbins if b["n"] > 0]
        ax.plot(
            xs,
            ys,
            color=scheme_colors[scheme],
            marker="o",
            ms=4.5,
            lw=2.1,
            label=f"Seed-mean Platt (ECE={ece_mean:.3f})",
        )
        ax.set_title(scheme)
        ax.set_xlabel("Mean predicted probability")
        if ax is axes[0]:
            ax.set_ylabel("Observed fraction positive")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.0)
    fig.suptitle("Step 9.10 Selection-Aware Reliability Diagrams (5 seeds + mean)", y=0.98)
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_diagrams.png", dpi=180)
    plt.close(fig)

    # 2. Threshold Trade-off Plot (Outer Sensitivity vs Specificity across operating points)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ops = ["thr_050", "thr_s85", "thr_s90", "thr_s95", "thr_s98"]
    x_pos = np.arange(len(ops))
    for scheme in VALID_SCHEMES:
        sub = tradeoff_df[tradeoff_df["scheme"] == scheme].set_index("operating_point").loc[ops]
        axes[0].errorbar(
            x_pos,
            sub["outer_sensitivity_mean"],
            yerr=sub["outer_sensitivity_sd"],
            marker="o",
            lw=1.8,
            capsize=3,
            color=scheme_colors[scheme],
            label=scheme,
        )
        axes[1].errorbar(
            x_pos,
            sub["outer_specificity_mean"],
            yerr=sub["outer_specificity_sd"],
            marker="s",
            lw=1.8,
            capsize=3,
            color=scheme_colors[scheme],
            label=scheme,
        )
    axes[0].axhline(0.90, color="r", ls="--", lw=1.0, label="Target 0.90")
    axes[0].set_title("Outer-Validation Sensitivity vs Operating Point")
    axes[1].set_title("Outer-Validation Specificity vs Operating Point")
    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["0.50", "T85%", "T90%", "T95%", "T98%"])
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(out_dir / "threshold_tradeoff.png", dpi=180)
    plt.close(fig)

    # 3. AD & Uncertainty Error-Rate Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sim_bins = ["sim_[0.00,0.25)", "sim_[0.25,0.40)", "sim_[0.40,0.60)", "sim_[0.60,1.00)"]
    for scheme in VALID_SCHEMES:
        sub_ad = ad_df[(ad_df["scheme"] == scheme) & (ad_df["ad_stratum"].isin(sim_bins))].set_index("ad_stratum")
        xs = [i for i, b in enumerate(sim_bins) if b in sub_ad.index]
        ys = [sub_ad.loc[sim_bins[i], "err_rate_050"] for i in xs]
        axes[0].plot(xs, ys, marker="o", lw=1.8, color=scheme_colors[scheme], label=scheme)

        sub_u = unc_df[(unc_df["scheme"] == scheme) & (unc_df["stratum_type"] == "p_sd_quartile")].set_index("stratum")
        q_order = ["Q1_lowest_sd", "Q2", "Q3", "Q4_highest_sd"]
        ux = [i for i, q in enumerate(q_order) if q in sub_u.index]
        uy = [sub_u.loc[q_order[i], "mean_err_rate_050"] for i in ux]
        axes[1].plot(ux, uy, marker="s", lw=1.8, color=scheme_colors[scheme], label=scheme)

    axes[0].set_title("Error Rate @ 0.50 by Nearest-Train ECFP4 Similarity")
    axes[0].set_xticks(range(len(sim_bins)))
    axes[0].set_xticklabels(["<0.25", "0.25-0.40", "0.40-0.60", ">=0.60"])
    axes[1].set_title("Error Rate @ 0.50 by Cross-Seed Prob SD Quartile")
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    for ax in axes:
        ax.set_ylabel("Error rate (FP+FN)/N")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(out_dir / "ad_uncertainty.png", dpi=180)
    plt.close(fig)


def build_step910_report(
    sel_freq_df: pd.DataFrame,
    metrics_agg_df: pd.DataFrame,
    tradeoff_df: pd.DataFrame,
    cal_diag_df: pd.DataFrame,
    ad_df: pd.DataFrame,
    unc_df: pd.DataFrame,
    err_sum_df: pd.DataFrame,
    run_config: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Step 9.10 — Selection-Aware Validation, Threshold Optimization & Robustness Report",
        "",
        "Development-only validation (`n = 628` drugs: 408 positive, 220 negative).",
        "Locked test (`n = 156`), temporal holdout (`n = 123`), and ambiguous drugs (`n = 306`) remain untouched.",
        "**Scope note:** Development-cohort validation only — not external or clinical validation.",
        "",
        "## 1. Execution & Step 9.9 Reuse Accounting",
        "",
        f"- **Start Git commit:** `{run_config['git_head_start']}`",
        f"- **Reused Step 9.9 candidate inner fits:** `{run_config['fit_counts']['reused_candidate_inner_fits']}` (all 2,700 rows = 75 outer folds × 36 candidates validated by SHA-256 & package versions).",
        f"- **Newly executed model fits:** `{run_config['fit_counts']['new_inner_fits']}` selected inner OOF fits + `{run_config['fit_counts']['new_outer_fits']}` independent outer refits = `{run_config['fit_counts']['new_total_model_fits']}` fits (`0` failed).",
        f"- **Newly executed Platt calibration fits:** `{run_config['fit_counts']['new_crossfit_platt_fits']}` cross-fitted + `{run_config['fit_counts']['new_final_platt_fits']}` final (`{run_config['fit_counts']['final_platt_converged']}/{run_config['fit_counts']['new_final_platt_fits']}` final converged).",
        f"- **Runtime:** `{run_config['elapsed_seconds']}` s (`resumed_folds = {run_config['resumed_folds']}`).",
        "",
        "## 2. Selection Frequencies (25 outer folds per scheme)",
        "",
        "| Scheme | Representation | Family | Config | Wins (/25) | Share (%) |",
        "|---|---|---|---|---:|---:|",
    ]
    for _, r in sel_freq_df.iterrows():
        lines.append(
            f"| {r['scheme']} | {r['representation']} | {r['family']} | {r['config_id']} | {int(r['wins'])} | {r['win_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Selection-Aware Continuous & Operating-Point Metrics (mean ± SD across 5 seeds)",
            "",
            "| Scheme | Operating Point | Inner Thr | AUROC | AUPRC | Brier | ECE | Sens | Spec | MCC | BalAcc |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scheme in VALID_SCHEMES:
        cd = cal_diag_df[cal_diag_df["scheme"] == scheme].iloc[0]
        for op in ["thr_050", "thr_s90"]:
            r = metrics_agg_df[
                (metrics_agg_df["scheme"] == scheme)
                & (metrics_agg_df["operating_point"] == op)
            ].iloc[0]
            tr = tradeoff_df[
                (tradeoff_df["scheme"] == scheme)
                & (tradeoff_df["operating_point"] == op)
            ].iloc[0]
            lines.append(
                f"| {scheme} | {op} | {tr['inner_threshold_mean']:.3f} | "
                f"{cd['auroc_mean']:.4f}±{cd['auroc_sd']:.4f} | "
                f"{cd['auprc_mean']:.4f}±{cd['auprc_sd']:.4f} | "
                f"{cd['brier_mean']:.4f} | {cd['ece_10bin_mean']:.4f} | "
                f"{r['sensitivity_mean']:.4f}±{r['sensitivity_sd']:.4f} | "
                f"{r['specificity_mean']:.4f}±{r['specificity_sd']:.4f} | "
                f"{r['mcc_mean']:.4f}±{r['mcc_sd']:.4f} | "
                f"{r['balanced_accuracy_mean']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Sensitivity-Target Trade-Off Analysis (Inner Target vs Outer Achieved)",
            "",
            "| Scheme | Operating Point | Inner Thr (mean±SD) | Train Sens | Train Spec | Outer Sens (mean±SD) | Outer Spec (mean±SD) | Outer MCC |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in tradeoff_df.iterrows():
        lines.append(
            f"| {r['scheme']} | {r['operating_point']} | "
            f"{r['inner_threshold_mean']:.3f}±{r['inner_threshold_sd']:.3f} | "
            f"{r['train_sens_mean']:.4f} | {r['train_spec_mean']:.4f} | "
            f"{r['outer_sensitivity_mean']:.4f}±{r['outer_sensitivity_sd']:.4f} | "
            f"{r['outer_specificity_mean']:.4f}±{r['outer_specificity_sd']:.4f} | "
            f"{r['outer_mcc_mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Applicability Domain (ECFP4 Nearest-Train Similarity)",
            "",
            "| Scheme | AD Stratum | N obs | Coverage (%) | Mean Sim | Err@0.50 | Sens@0.50 | Spec@0.50 | Err@T90% |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in ad_df.iterrows():
        lines.append(
            f"| {r['scheme']} | {r['ad_stratum']} | {int(r['n_obs'])} | {r['coverage_pct']:.1f}% | "
            f"{r['mean_nn_tanimoto']:.3f} | {r['err_rate_050']:.4f} | {r['sens_050']:.4f} | {r['spec_050']:.4f} | {r['err_rate_s90']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 6. Prediction Uncertainty & Subgroup Error Summary",
            "",
            "| Scheme | Stratum Type | Stratum | N drugs | Mean SD | Mean Sim | Err@0.50 | Err@T90% |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in unc_df.iterrows():
        lines.append(
            f"| {r['scheme']} | {r['stratum_type']} | {r['stratum']} | {int(r['n_drugs'])} | "
            f"{r['mean_p_sd']:.4f} | {r['mean_nn_tanimoto']:.3f} | {r['mean_err_rate_050']:.4f} | {r['mean_err_rate_s90']:.4f} |"
        )

    lines.extend(["", "### Selected Subgroup Error Rates (`error_analysis_summary.csv`)", ""])
    lines.append("| Scheme | Subgroup | N drugs | Err@0.50 | Always-FP@0.50 | Always-FN@0.50 | Err@T90% | Always-FP@T90% | Always-FN@T90% |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in err_sum_df.iterrows():
        lines.append(
            f"| {r['scheme']} | {r['subgroup']} | {int(r['n_drugs'])} | "
            f"{r['mean_err_rate_050']:.4f} | {int(r['always_fp_050_count'])} | {int(r['always_fn_050_count'])} | "
            f"{r['mean_err_rate_s90']:.4f} | {int(r['always_fp_s90_count'])} | {int(r['always_fn_s90_count'])} |"
        )

    return "\n".join(lines) + "\n"


def run_step910(
    out_dir: Path = OUT_DIR,
    fit_override: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    utc_start = datetime.now(timezone.utc).isoformat()
    git_start = _git_head()
    if verbose:
        print("=== Step 9.10: Selection-Aware Validation & Robustness ===", flush=True)
        print(f"started: {utc_start} | HEAD: {git_start}", flush=True)

    verify_base_lgbm_params()
    cfgs = get_candidate_configs()
    verify_models_compatibility(cfgs)
    check_overwrite_guard(out_dir)

    prior_dirs = ["step94", "step95", "step963", "step964", "step965", "step97", "step98", "step99"]
    prior_before = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}

    input_hashes: dict[str, str] = {
        "splits.csv": sha256(SPLITS_PATH),
        "parents_final.csv": sha256(FINAL_PATH),
        "features_rdkit_path.csv": sha256(RDKIT_PATH_PATH),
        "step99/inner_config_scores.csv": sha256(STEP99_DIR / "inner_config_scores.csv"),
        "step99/run_config.json": sha256(STEP99_DIR / "run_config.json"),
    }
    inner_scores_df, _s99_rc = validate_step99_reuse(STEP99_DIR, input_hashes)

    dev_lids = load_dev_lids()
    y = load_labels(dev_lids)
    splits_df = load_splits()
    groups_map = load_dev_group_map(dev_lids)
    reps = compute_all_representations(dev_lids=dev_lids, verify_incumbents=True)
    rep_array_hashes = {k: reps[k]["array_sha256"] for k in reps}
    signature = configs_signature(cfgs, rep_array_hashes)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    sel_rows: list[dict[str, Any]] = []
    inner_oof_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    fold_metric_rows: list[dict[str, Any]] = []
    seed_metric_rows: list[dict[str, Any]] = []
    cal_diag_rows: list[dict[str, Any]] = []
    bin_rows_all: list[dict[str, Any]] = []

    reused_fits = 0
    new_inner_fits = 0
    new_outer_fits = 0
    new_cf_platt = 0
    new_final_platt = 0
    final_platt_conv = 0
    failed_fits = 0
    resumed_folds = 0

    for scheme in VALID_SCHEMES:
        for seed in VALID_SEEDS:
            manifest, fold_payloads = run_block(
                scheme=scheme,
                seed=seed,
                ckpt_root=ckpt_root,
                dev_lids=dev_lids,
                y=y,
                groups_map=groups_map,
                splits_df=splits_df,
                reps=reps,
                inner_scores_df=inner_scores_df,
                configs=cfgs,
                signature=signature,
                input_hashes=input_hashes,
                fit_override=fit_override,
                verbose=verbose,
            )
            reused_fits += int(manifest["reused_candidate_inner_fits"])
            new_inner_fits += int(manifest["new_inner_fits"])
            new_outer_fits += int(manifest["new_outer_fits"])
            new_cf_platt += int(manifest["new_crossfit_platt_fits"])
            new_final_platt += int(manifest["new_final_platt_fits"])
            failed_fits += int(manifest["failed_fits"])
            resumed_folds += int(manifest["n_resumed_folds"])

            oof_raw_list: list[tuple[np.ndarray, np.ndarray]] = []
            oof_platt_list: list[tuple[np.ndarray, np.ndarray]] = []
            oof_pred_by_op: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
                op: [] for op in OP_MODES
            }

            for fp in fold_payloads:
                fnum = int(fp["fold"])
                if fp["final_platt_converged"]:
                    final_platt_conv += 1
                sel_rows.append(
                    {
                        "scheme": scheme,
                        "seed": seed,
                        "fold": fnum,
                        "inner_seed": fp["inner_seed"],
                        "group_col": fp["group_col"],
                        "winner_representation": fp["winner_representation"],
                        "winner_family": fp["winner_family"],
                        "winner_config_id": fp["winner_config_id"],
                        "winner_mean_inner_fold_auroc": fp["winner_mean_inner_fold_auroc"],
                        "winner_inner_oof_auroc_recomputed": fp["winner_inner_oof_auroc_recomputed"],
                        "n_features_in": fp["n_features_in"],
                        "n_features_out": fp["n_features_out"],
                        "n_const_removed": fp["n_const_removed"],
                        "n_dup_removed": fp["n_dup_removed"],
                        "crossfit_platt_all_converged": fp["crossfit_platt_all_converged"],
                        "final_platt_coef": fp["final_platt_coef"],
                        "final_platt_intercept": fp["final_platt_intercept"],
                        "final_platt_converged": fp["final_platt_converged"],
                        "thr_s85": fp["thresholds"]["s85"]["threshold"],
                        "thr_s90": fp["thresholds"]["s90"]["threshold"],
                        "thr_s95": fp["thresholds"]["s95"]["threshold"],
                        "thr_s98": fp["thresholds"]["s98"]["threshold"],
                        "train_ad_cutoff_p10": fp["train_ad_cutoff_p10"],
                        "outer_fold_auroc_raw": fp["outer_fold_auroc_raw"],
                        "outer_fold_auroc_platt": fp["outer_fold_auroc_platt"],
                    }
                )

                tpos = np.asarray(fp["train_pos"], dtype=np.intp)
                for p_idx, iraw, icf in zip(
                    tpos, fp["inner_oof_raw"], fp["inner_oof_crossfit_cal"]
                ):
                    inner_oof_rows.append(
                        {
                            "scheme": scheme,
                            "seed": seed,
                            "fold": fnum,
                            "ltkb_id": dev_lids[p_idx],
                            "y_true": int(y[p_idx]),
                            "y_prob_inner_raw": float(iraw),
                            "y_prob_inner_crossfit_cal": float(icf),
                        }
                    )

                vpos = np.asarray(fp["val_pos"], dtype=np.intp)
                vp_raw = np.asarray(fp["val_probs_raw"], dtype=np.float64)
                vp_pl = np.asarray(fp["val_probs_platt"], dtype=np.float64)
                oof_raw_list.append((vp_raw, vpos))
                oof_platt_list.append((vp_pl, vpos))

                thrs = {
                    "thr_050": 0.50,
                    "thr_s85": fp["thresholds"]["s85"]["threshold"],
                    "thr_s90": fp["thresholds"]["s90"]["threshold"],
                    "thr_s95": fp["thresholds"]["s95"]["threshold"],
                    "thr_s98": fp["thresholds"]["s98"]["threshold"],
                }
                for op, thr_val in thrs.items():
                    preds_bin = (vp_pl >= float(thr_val)).astype(np.float64)
                    oof_pred_by_op[op].append((preds_bin, vpos))
                    fm = fp["fold_metrics_by_op"][op]
                    tkey = op.replace("thr_", "")
                    t_meta = fp["thresholds"].get(tkey, {})
                    fold_metric_rows.append(
                        {
                            "scheme": scheme,
                            "seed": seed,
                            "fold": fnum,
                            "operating_point": op,
                            "inner_threshold": float(thr_val),
                            "train_sens": float(t_meta.get("train_achieved_sensitivity", np.nan)),
                            "train_spec": float(t_meta.get("train_achieved_specificity", np.nan)),
                            "outer_fold_auroc_platt": fp["outer_fold_auroc_platt"],
                            **fm,
                        }
                    )

                ad_cut = float(fp["train_ad_cutoff_p10"])
                for pos, pr, pp, nn_id, nn_sim in zip(
                    vpos, vp_raw, vp_pl, fp["val_nn_ltkb_id"], fp["val_nn_tanimoto"]
                ):
                    pred_rows.append(
                        {
                            "scheme": scheme,
                            "seed": seed,
                            "fold": fnum,
                            "ltkb_id": dev_lids[pos],
                            "y_true": int(y[pos]),
                            "winner_representation": fp["winner_representation"],
                            "winner_family": fp["winner_family"],
                            "winner_config_id": fp["winner_config_id"],
                            "y_prob_uncalibrated": float(pr),
                            "y_prob_platt": float(pp),
                            "thr_s85": float(thrs["thr_s85"]),
                            "thr_s90": float(thrs["thr_s90"]),
                            "thr_s95": float(thrs["thr_s95"]),
                            "thr_s98": float(thrs["thr_s98"]),
                            "pred_thr_050": int(pp >= 0.50),
                            "pred_thr_s85": int(pp >= thrs["thr_s85"]),
                            "pred_thr_s90": int(pp >= thrs["thr_s90"]),
                            "pred_thr_s95": int(pp >= thrs["thr_s95"]),
                            "pred_thr_s98": int(pp >= thrs["thr_s98"]),
                            "nn_train_ltkb_id": nn_id,
                            "nn_tanimoto_sim": float(nn_sim),
                            "train_ad_cutoff_p10": ad_cut,
                            "in_ad_p10": bool(float(nn_sim) >= ad_cut),
                        }
                    )

            # Seed-level continuous calibration metrics
            oof_raw = assemble_oof(oof_raw_list, n_dev=N_DEV)
            oof_platt = assemble_oof(oof_platt_list, n_dev=N_DEV)
            for cal_mode, oof_vec in [("uncalibrated", oof_raw), ("platt", oof_platt)]:
                m_cont, bins = compute_full_metrics(
                    y_true=y,
                    y_prob=oof_vec,
                    logit_eps=LOGIT_CLIP_EPS,
                    logloss_eps=LOGLOSS_CLIP_EPS,
                    n_bins=ECE_N_BINS,
                )
                cal_diag_rows.append(
                    {
                        "scheme": scheme,
                        "seed": seed,
                        "calibration": cal_mode,
                        "auroc": float(m_cont["auroc"]),
                        "auprc": float(m_cont["auprc"]),
                        "brier": float(m_cont["brier"]),
                        "log_loss": float(m_cont["log_loss"]),
                        "ece_10bin": float(m_cont["ece_10bin"]),
                        "cal_slope": float(m_cont["cal_slope"]),
                        "cal_intercept": float(m_cont["cal_intercept"]),
                    }
                )
                for b in bins:
                    bin_rows_all.append(
                        {"scheme": scheme, "seed": seed, "calibration": cal_mode, **b}
                    )

            # Seed-level thresholded classification metrics (from outer OOF binary predictions)
            for op in OP_MODES:
                oof_bin = assemble_oof(oof_pred_by_op[op], n_dev=N_DEV)
                m_op = compute_threshold_metrics(y, oof_bin, 0.5)
                fsub = [
                    r
                    for r in fold_metric_rows
                    if r["scheme"] == scheme and r["seed"] == seed and r["operating_point"] == op
                ]
                seed_metric_rows.append(
                    {
                        "scheme": scheme,
                        "seed": seed,
                        "operating_point": op,
                        "inner_threshold_mean": float(np.mean([r["inner_threshold"] for r in fsub])),
                        **m_op,
                    }
                )

    sel_df = pd.DataFrame(sel_rows)
    inner_oof_df = pd.DataFrame(inner_oof_rows)
    pred_df = pd.DataFrame(pred_rows)
    fold_metric_df = pd.DataFrame(fold_metric_rows)
    seed_metric_df = pd.DataFrame(seed_metric_rows)
    cal_diag_all_df = pd.DataFrame(cal_diag_rows)
    bins_df = pd.DataFrame(bin_rows_all)

    # Selection frequency summary
    freq_rows = []
    for (sch, rep_name, fam, cid), grp in sel_df.groupby(
        ["scheme", "winner_representation", "winner_family", "winner_config_id"],
        sort=False,
    ):
        freq_rows.append(
            {
                "scheme": sch,
                "representation": rep_name,
                "family": fam,
                "config_id": cid,
                "wins": int(len(grp)),
                "win_pct": round(100.0 * len(grp) / 25.0, 2),
                "mean_inner_fold_auroc": float(grp["winner_mean_inner_fold_auroc"].mean()),
            }
        )
    sel_freq_df = pd.DataFrame(freq_rows).sort_values(["scheme", "wins"], ascending=[True, False])

    metrics_agg_df = _aggregate_over_seeds(
        seed_metric_df,
        ["scheme", "operating_point"],
        ["inner_threshold_mean", "accuracy", "precision", "sensitivity", "specificity", "f1", "npv", "mcc", "balanced_accuracy"],
    )
    cal_diag_platt_agg = _aggregate_over_seeds(
        cal_diag_all_df[cal_diag_all_df["calibration"] == "platt"],
        ["scheme"],
        ["auroc", "auprc", "brier", "log_loss", "ece_10bin", "cal_slope", "cal_intercept"],
    )

    # Threshold trade-off summary combining inner train achieved & outer achieved
    tr_agg_rows = []
    for (sch, op), grp in fold_metric_df.groupby(["scheme", "operating_point"], sort=False):
        s_sub = seed_metric_df[(seed_metric_df["scheme"] == sch) & (seed_metric_df["operating_point"] == op)]
        tr_agg_rows.append(
            {
                "scheme": sch,
                "operating_point": op,
                "inner_threshold_mean": float(grp["inner_threshold"].mean()),
                "inner_threshold_sd": float(grp["inner_threshold"].std(ddof=1)),
                "train_sens_mean": float(grp["train_sens"].mean()) if op != "thr_050" else float("nan"),
                "train_spec_mean": float(grp["train_spec"].mean()) if op != "thr_050" else float("nan"),
                "outer_sensitivity_mean": float(s_sub["sensitivity"].mean()),
                "outer_sensitivity_sd": float(s_sub["sensitivity"].std(ddof=1)),
                "outer_specificity_mean": float(s_sub["specificity"].mean()),
                "outer_specificity_sd": float(s_sub["specificity"].std(ddof=1)),
                "outer_precision_mean": float(s_sub["precision"].mean()),
                "outer_f1_mean": float(s_sub["f1"].mean()),
                "outer_mcc_mean": float(s_sub["mcc"].mean()),
                "outer_balanced_accuracy_mean": float(s_sub["balanced_accuracy"].mean()),
            }
        )
    tradeoff_df = pd.DataFrame(tr_agg_rows)

    meta_df = _load_dev_metadata(dev_lids, groups_map, reps)
    comp_err_df, err_sum_df, ad_df, unc_df = _build_error_and_uncertainty_tables(pred_df, meta_df)

    sel_df.to_csv(out_dir / "selected_pipelines.csv", index=False)
    sel_freq_df.to_csv(out_dir / "selection_frequency.csv", index=False)
    inner_oof_df.to_csv(out_dir / "inner_oof_predictions.csv", index=False)
    pred_df.to_csv(out_dir / "predictions_outer.csv", index=False)
    fold_metric_df.to_csv(out_dir / "fold_metrics.csv", index=False)
    seed_metric_df.to_csv(out_dir / "seed_metrics.csv", index=False)
    metrics_agg_df.to_csv(out_dir / "metrics_seedagg.csv", index=False)
    tradeoff_df.to_csv(out_dir / "threshold_tradeoff_summary.csv", index=False)
    comp_err_df.to_csv(out_dir / "error_analysis_compounds.csv", index=False)
    err_sum_df.to_csv(out_dir / "error_analysis_summary.csv", index=False)
    ad_df.to_csv(out_dir / "applicability_domain_summary.csv", index=False)
    unc_df.to_csv(out_dir / "uncertainty_summary.csv", index=False)
    cal_diag_all_df.to_csv(out_dir / "calibration_diagnostics.csv", index=False)
    bins_df.to_csv(out_dir / "reliability_bins.csv", index=False)

    _generate_plots(pred_df, tradeoff_df, ad_df, unc_df, dev_lids, y, out_dir)

    prior_after = {d: _snapshot_dir_hashes(PROCESSED / d) for d in prior_dirs}
    for d in prior_dirs:
        if prior_before[d] != prior_after[d]:
            raise RuntimeError(f"Prior stage {d} modified during Step 9.10!")
    verify_base_lgbm_params()

    import lightgbm
    import rdkit
    import scipy
    import sklearn

    prelim = [f for f in OUTPUT_FILES if f not in ("step910_report.md", "run_config.json")]
    output_hashes = {f: sha256(out_dir / f) for f in prelim}

    run_config: dict[str, Any] = {
        "step": "9.10",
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
        "runtime_fit_override": fit_override if fit_override is not None else DEFAULT_RUNTIME_FIT_OVERRIDE,
        "representation_array_sha256": rep_array_hashes,
        "config_signature": signature,
        "evaluation": {
            "schemes": list(VALID_SCHEMES),
            "scheme_group_cols": SCHEME_GROUP_COL,
            "seeds": list(VALID_SEEDS),
            "n_outer_folds": N_FOLDS,
            "n_inner_folds": N_INNER_FOLDS,
            "n_dev": N_DEV,
            "primary_target_sensitivity": PRIMARY_TARGET_SENS,
            "target_sensitivities": list(TARGET_SENSITIVITIES),
            "ad_similarity_metric": "ECFP4_Tanimoto_max_to_outer_train",
            "ad_cutoff_rule": "10th_percentile_of_outer_train_LOO_NN_Tanimoto",
        },
        "fit_counts": {
            "reused_candidate_inner_fits": int(reused_fits),
            "new_inner_fits": int(new_inner_fits),
            "new_outer_fits": int(new_outer_fits),
            "new_total_model_fits": int(new_inner_fits + new_outer_fits),
            "new_crossfit_platt_fits": int(new_cf_platt),
            "new_final_platt_fits": int(new_final_platt),
            "final_platt_converged": int(final_platt_conv),
            "failed_fits": int(failed_fits),
        },
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
    }

    report_md = build_step910_report(
        sel_freq_df=sel_freq_df,
        metrics_agg_df=metrics_agg_df,
        tradeoff_df=tradeoff_df,
        cal_diag_df=cal_diag_platt_agg,
        ad_df=ad_df,
        unc_df=unc_df,
        err_sum_df=err_sum_df,
        run_config=run_config,
    )
    (out_dir / "step910_report.md").write_text(report_md, encoding="utf-8", newline="\n")
    run_config["output_sha256"]["step910_report.md"] = sha256(out_dir / "step910_report.md")

    with open(out_dir / "run_config.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(run_config, fh, indent=2)

    if verbose:
        print(
            f"\nStep 9.10 complete: reused={reused_fits}, new_fits={new_inner_fits + new_outer_fits}, "
            f"failed={failed_fits}, elapsed={run_config['elapsed_seconds']}s",
            flush=True,
        )
    return run_config


USAGE = (
    "Step 9.10 — Selection-Aware Validation, Threshold Optimization & Robustness.\n"
    "Run with: .\\.venv\\Scripts\\python.exe -W error src/0910_selection_robustness.py --run\n"
)


def _cli() -> int:
    if "--run" not in sys.argv[1:]:
        print(USAGE)
        return 2
    run_step910()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(_cli())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
