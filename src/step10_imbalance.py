"""
src/step10_imbalance.py
=======================
Step 10 — Controlled Class-Imbalance & Distribution-Shift Benchmark
(strictly on temporal_train, n = 661, 464 pos / 197 neg).

Evaluates 5 candidates using the frozen Step 9.11/9.12 architecture
(`ecfp4_desc + et + ET_0` + `RepresentationPreprocessor`) across all five
frozen temporal CV seeds (`cv_temporal_s42` .. `cv_temporal_s46`):
  - A_baseline          : unmodified ET_0 (class_weight=None, no resampling)
  - B_balanced          : ET_0 with class_weight="balanced"
  - C_balanced_subsample: ET_0 with class_weight="balanced_subsample"
  - D_undersample       : ET_0 with deterministic fold-local majority undersampling
  - E_oversample        : ET_0 with deterministic fold-local minority oversampling

The 123 temporal_test drugs and 306 ambiguous drugs are NEVER loaded or accessed.
"""

from __future__ import annotations

import json
import sys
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
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_utils import (
    ECE_N_BINS,
    LOGIT_CLIP_EPS,
    LOGLOSS_CLIP_EPS,
    build_inner_folds,
    compute_calibration_slope_intercept,
    compute_ece_and_bins,
    fit_platt_calibrator,
    predict_platt,
)
from expected_counts import FINAL_OLDER_LABELED
from pipeline_data import FINAL_PATH, RDKIT_PATH_PATH, SPLITS_PATH, VALID_SEEDS, load_splits
from pipeline_model import assemble_oof
from step99_features import DESCRIPTOR_NAMES, RepresentationPreprocessor
from step99_runner import STEP99_CONFIGS, make_estimator
from step910_utils import compute_threshold_metrics, cross_fit_platt, select_threshold_for_sensitivity
from step911_protocol import DEFAULT_RUNTIME_FIT_OVERRIDE, collect_versions, sha256_file
from step912_temporal import N_TEMPORAL_TRAIN, _extract_cohort_ecfp4_desc

SCHEMA_VERSION = "10.0.0"
EXPECTED_STEP912_COMMIT = "91ea2a8dc0f3c20a3fa95efca8f22d00766d229e"
N_FOLDS = 5

ET_0_BASE = dict([c for c in STEP99_CONFIGS if c["config_id"] == "ET_0"][0])

CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "candidate_id": "A_baseline",
        "label": "Baseline ET_0 (unweighted)",
        "class_weight": None,
        "resampling": "none",
    },
    {
        "candidate_id": "B_balanced",
        "label": "ET_0 (class_weight='balanced')",
        "class_weight": "balanced",
        "resampling": "none",
    },
    {
        "candidate_id": "C_balanced_subsample",
        "label": "ET_0 (class_weight='balanced_subsample')",
        "class_weight": "balanced_subsample",
        "resampling": "none",
    },
    {
        "candidate_id": "D_undersample",
        "label": "ET_0 + Majority Undersampling",
        "class_weight": None,
        "resampling": "undersample",
    },
    {
        "candidate_id": "E_oversample",
        "label": "ET_0 + Minority Oversampling",
        "class_weight": None,
        "resampling": "oversample",
    },
)


def resample_training_indices(
    y_train: np.ndarray,
    mode: str,
    seed: int,
) -> np.ndarray:
    """Return deterministic resampled local indices strictly within a training partition."""
    y = np.asarray(y_train, dtype=int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Training partition lacks both classes")

    if mode == "none":
        return np.arange(len(y), dtype=int)

    rng = np.random.default_rng(seed)
    if mode == "undersample":
        if len(pos_idx) > len(neg_idx):
            pos_keep = rng.choice(pos_idx, size=len(neg_idx), replace=False)
            neg_keep = neg_idx
        else:
            pos_keep = pos_idx
            neg_keep = rng.choice(neg_idx, size=len(pos_idx), replace=False)
        out = np.concatenate([pos_keep, neg_keep])
        rng.shuffle(out)
        return out.astype(int)

    if mode == "oversample":
        if len(pos_idx) > len(neg_idx):
            extra = rng.choice(neg_idx, size=len(pos_idx) - len(neg_idx), replace=True)
            out = np.concatenate([pos_idx, neg_idx, extra])
        else:
            extra = rng.choice(pos_idx, size=len(neg_idx) - len(pos_idx), replace=True)
            out = np.concatenate([pos_idx, extra, neg_idx])
        rng.shuffle(out)
        return out.astype(int)

    raise ValueError(f"Unknown resampling mode: {mode}")


def select_threshold_for_metric(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_name: str,
) -> dict[str, Any]:
    """Select threshold maximizing `balanced_accuracy` or `mcc` (tie-break highest threshold)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    candidates = np.unique(p)
    best_score = -np.inf
    best_thr = 0.50

    for thr in candidates[::-1]:
        pred = (p >= thr).astype(np.int64)
        if metric_name == "balanced_accuracy":
            score = float(balanced_accuracy_score(y, pred))
        elif metric_name == "mcc":
            score = (
                float(matthews_corrcoef(y, pred))
                if np.unique(pred).size > 1 and np.unique(y).size > 1
                else 0.0
            )
        else:
            raise ValueError(f"Unsupported metric_name: {metric_name}")
        if score > best_score + 1e-12:
            best_score = score
            best_thr = float(thr)

    return {
        "operating_point": f"max_{metric_name}",
        "threshold": float(best_thr),
        "train_score": float(best_score),
    }


def _make_candidate_estimator(cand: dict[str, Any]) -> Any:
    cfg = {
        "family": "et",
        "config_id": "ET_0",
        "params": {**ET_0_BASE["params"], "class_weight": cand["class_weight"]},
    }
    return make_estimator(cfg, fit_override=DEFAULT_RUNTIME_FIT_OVERRIDE)


def _plot_step10_diagnostics(
    out_path: Path,
    seed_metrics_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    order = [c["candidate_id"] for c in CANDIDATES]

    # 1. AUROC across 5 seeds
    for cid in order:
        sub = seed_metrics_df[seed_metrics_df["candidate_id"] == cid].sort_values("seed")
        axes[0, 0].plot(sub["seed"], sub["auroc_cal"], marker="o", label=cid)
    axes[0, 0].set_title("Temporal-Train 5-Seed AUROC (Calibrated OOF)")
    axes[0, 0].set_xlabel("Seed")
    axes[0, 0].set_ylabel("AUROC")
    axes[0, 0].legend(fontsize=8)

    # 2. MCC @0.50 across 5 seeds
    for cid in order:
        sub = seed_metrics_df[seed_metrics_df["candidate_id"] == cid].sort_values("seed")
        axes[0, 1].plot(sub["seed"], sub["mcc_thr_050"], marker="o", label=cid)
    axes[0, 1].set_title("Temporal-Train 5-Seed MCC (@0.50)")
    axes[0, 1].set_xlabel("Seed")
    axes[0, 1].set_ylabel("MCC")
    axes[0, 1].legend(fontsize=8)

    # 3. Sensitivity vs Specificity @0.50 (mean across 5 seeds)
    agg = seed_metrics_df.groupby("candidate_id")[["sens_thr_050", "spec_thr_050"]].mean().loc[order]
    x = np.arange(len(order))
    w = 0.35
    axes[1, 0].bar(x - w / 2, agg["sens_thr_050"], width=w, label="Sensitivity @0.50")
    axes[1, 0].bar(x + w / 2, agg["spec_thr_050"], width=w, label="Specificity @0.50")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(order, rotation=20, ha="right", fontsize=8)
    axes[1, 0].set_title("Sensitivity vs Specificity @0.50 (5-Seed Mean)")
    axes[1, 0].legend(fontsize=8)

    # 4. Paired delta AUROC & MCC vs A_baseline
    p_sub = paired_df[paired_df["metric"].isin(["auroc_cal", "mcc_thr_050", "bal_acc_thr_050"])]
    piv = p_sub.pivot(index="candidate_id", columns="metric", values="mean_delta").reindex(order[1:])
    piv.plot(kind="bar", ax=axes[1, 1])
    axes[1, 1].axhline(0.0, color="k", lw=1)
    axes[1, 1].set_title("Mean Paired Delta vs A_baseline (5 Seeds)")
    axes[1, 1].set_ylabel("Delta")
    axes[1, 1].tick_params(axis="x", rotation=20, labelsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_step10_benchmark(
    out_dir: Path,
    source_commit: str = EXPECTED_STEP912_COMMIT,
) -> dict[str, Any]:
    """Run the complete 5-candidate x 5-seed nested temporal-train benchmark."""
    out_dir.mkdir(parents=True, exist_ok=True)
    input_hashes_before = {
        "splits.csv": sha256_file(SPLITS_PATH),
        "parents_final.csv": sha256_file(FINAL_PATH),
        "features_rdkit_path.csv": sha256_file(RDKIT_PATH_PATH),
    }

    splits = load_splits()
    tr_splits = splits[splits["temporal_role"] == "temporal_train"].copy()
    tr_lids = tr_splits["ltkb_id"].tolist()
    if len(tr_lids) != N_TEMPORAL_TRAIN or len(tr_lids) != FINAL_OLDER_LABELED:
        raise AssertionError(f"Expected {N_TEMPORAL_TRAIN} temporal_train drugs, got {len(tr_lids)}")

    # Extract ecfp4_desc strictly for temporal_train (n=661); temporal_test is NEVER touched.
    X_all, _, feature_names, tr_parents = _extract_cohort_ecfp4_desc(tr_lids)
    y_all = tr_parents["label"].to_numpy(dtype=int)
    groups_lock = tr_splits["g_lock"].to_numpy()
    desc_mask = np.array([c.startswith("desc_") for c in feature_names], dtype=bool)
    if int(desc_mask.sum()) != len(DESCRIPTOR_NAMES):
        raise ValueError("Descriptor mask count mismatch")

    cluster_sizes = splits["g_cluster"].value_counts().to_dict()
    is_singleton = tr_splits["g_cluster"].map(lambda c: cluster_sizes.get(c, 1) == 1).to_numpy()
    is_diag = tr_parents["diagnostic_agent"].astype(bool).to_numpy()

    (out_dir / "candidate_definitions.json").write_text(
        json.dumps({"et0_base": ET_0_BASE, "candidates": list(CANDIDATES)}, indent=2),
        encoding="utf-8",
    )

    sampling_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    fold_metric_rows: list[dict[str, Any]] = []
    seed_metric_rows: list[dict[str, Any]] = []

    for cand in CANDIDATES:
        cid = cand["candidate_id"]
        resamp_mode = cand["resampling"]
        print(f"[Step 10] Running candidate: {cid}...")

        for seed in VALID_SEEDS:
            fold_col = f"cv_temporal_s{seed}"
            fold_assign = tr_splits[fold_col].to_numpy(dtype=int)

            oof_raw_list: list[tuple[np.ndarray, np.ndarray]] = []
            oof_cal_list: list[tuple[np.ndarray, np.ndarray]] = []
            oof_pred_by_op: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
                op: [] for op in ("thr_s90", "thr_s85", "thr_bal_acc", "thr_mcc", "thr_050")
            }

            for outer_fold in range(N_FOLDS):
                va_idx = np.where(fold_assign == outer_fold)[0]
                tr_idx = np.where(fold_assign != outer_fold)[0]
                if set(groups_lock[tr_idx]) & set(groups_lock[va_idx]):
                    raise AssertionError(f"g_lock leakage in {fold_col} fold {outer_fold}")

                inner_seed = 40000 + seed * 100 + outer_fold
                inner_folds = build_inner_folds(
                    groups_lock[tr_idx], y_all[tr_idx], inner_seed=inner_seed, n_splits=N_FOLDS
                )

                inner_oof_parts: list[tuple[np.ndarray, np.ndarray]] = []
                for inner_fold, (itr, iva) in enumerate(inner_folds):
                    prep_in = RepresentationPreprocessor(desc_mask=desc_mask)
                    X_itr_proc = prep_in.fit_transform(X_all[tr_idx[itr]])
                    X_iva_proc = prep_in.transform(X_all[tr_idx[iva]])

                    y_itr = y_all[tr_idx[itr]]
                    in_sample_seed = 20000 + seed * 1000 + outer_fold * 10 + inner_fold
                    keep_in = resample_training_indices(y_itr, resamp_mode, seed=in_sample_seed)
                    y_itr_res = y_itr[keep_in]

                    sampling_rows.append({
                        "candidate_id": cid,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "level": "inner",
                        "inner_fold": inner_fold,
                        "sampling_seed": in_sample_seed,
                        "n_pos_before": int((y_itr == 1).sum()),
                        "n_neg_before": int((y_itr == 0).sum()),
                        "n_pos_after": int((y_itr_res == 1).sum()),
                        "n_neg_after": int((y_itr_res == 0).sum()),
                    })

                    est_in = _make_candidate_estimator(cand)
                    est_in.fit(X_itr_proc[keep_in], y_itr_res)
                    p_iva = est_in.predict_proba(X_iva_proc)[:, 1]
                    inner_oof_parts.append((p_iva, iva))

                inner_oof_raw = assemble_oof(inner_oof_parts, n_dev=len(tr_idx))
                cf_platt = cross_fit_platt(inner_oof_raw, y_all[tr_idx], inner_folds, eps=LOGIT_CLIP_EPS)
                inner_oof_cf = cf_platt["cross_fitted_probs"]

                # Select all 5 operating-point thresholds strictly from inner_oof_cf
                thrs = {
                    "thr_s90": float(select_threshold_for_sensitivity(y_all[tr_idx], inner_oof_cf, 0.90)["threshold"]),
                    "thr_s85": float(select_threshold_for_sensitivity(y_all[tr_idx], inner_oof_cf, 0.85)["threshold"]),
                    "thr_bal_acc": float(select_threshold_for_metric(y_all[tr_idx], inner_oof_cf, "balanced_accuracy")["threshold"]),
                    "thr_mcc": float(select_threshold_for_metric(y_all[tr_idx], inner_oof_cf, "mcc")["threshold"]),
                    "thr_050": 0.50,
                }

                final_platt = fit_platt_calibrator(inner_oof_raw, y_all[tr_idx], eps=LOGIT_CLIP_EPS)

                # Outer refit strictly on tr_idx
                prep_out = RepresentationPreprocessor(desc_mask=desc_mask)
                X_tr_proc = prep_out.fit_transform(X_all[tr_idx])
                X_va_proc = prep_out.transform(X_all[va_idx])

                y_tr = y_all[tr_idx]
                out_sample_seed = 10000 + seed * 100 + outer_fold
                keep_out = resample_training_indices(y_tr, resamp_mode, seed=out_sample_seed)
                y_tr_res = y_tr[keep_out]

                sampling_rows.append({
                    "candidate_id": cid,
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "level": "outer",
                    "inner_fold": -1,
                    "sampling_seed": out_sample_seed,
                    "n_pos_before": int((y_tr == 1).sum()),
                    "n_neg_before": int((y_tr == 0).sum()),
                    "n_pos_after": int((y_tr_res == 1).sum()),
                    "n_neg_after": int((y_tr_res == 0).sum()),
                })

                est_out = _make_candidate_estimator(cand)
                est_out.fit(X_tr_proc[keep_out], y_tr_res)
                va_raw = est_out.predict_proba(X_va_proc)[:, 1]
                va_cal = predict_platt(final_platt, va_raw)

                oof_raw_list.append((va_raw, va_idx))
                oof_cal_list.append((va_cal, va_idx))
                for op_name, tval in thrs.items():
                    oof_pred_by_op[op_name].append(((va_cal >= tval).astype(int), va_idx))

                fold_metric_rows.append({
                    "candidate_id": cid,
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "n_val": int(len(va_idx)),
                    "n_pos_val": int((y_all[va_idx] == 1).sum()),
                    "n_neg_val": int((y_all[va_idx] == 0).sum()),
                    "crossfit_platt_all_converged": bool(cf_platt["all_converged"]),
                    "final_platt_converged": bool(final_platt.converged),
                    "final_platt_coef": float(final_platt.coef),
                    "final_platt_intercept": float(final_platt.intercept),
                    "auroc_raw": float(roc_auc_score(y_all[va_idx], va_raw)),
                    "auroc_cal": float(roc_auc_score(y_all[va_idx], va_cal)),
                    "auprc_cal": float(average_precision_score(y_all[va_idx], va_cal)),
                    **{f"val_{k}": v for k, v in thrs.items()},
                })

                for pos_in_fold, g_idx in enumerate(va_idx):
                    pred_rows.append({
                        "candidate_id": cid,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "ltkb_id": tr_lids[g_idx],
                        "drug_name": tr_parents.iloc[g_idx]["drug_name"],
                        "y_true": int(y_all[g_idx]),
                        "raw_prob": float(va_raw[pos_in_fold]),
                        "cal_prob": float(va_cal[pos_in_fold]),
                        "pred_thr_050": int(va_cal[pos_in_fold] >= 0.50),
                        "pred_thr_s90": int(va_cal[pos_in_fold] >= thrs["thr_s90"]),
                        "pred_thr_s85": int(va_cal[pos_in_fold] >= thrs["thr_s85"]),
                        "pred_thr_bal_acc": int(va_cal[pos_in_fold] >= thrs["thr_bal_acc"]),
                        "pred_thr_mcc": int(va_cal[pos_in_fold] >= thrs["thr_mcc"]),
                        "diagnostic_agent": bool(is_diag[g_idx]),
                        "cluster_singleton": bool(is_singleton[g_idx]),
                    })

            # Seed-level OOF metrics (over all 661 held-out outer predictions)
            seed_raw = assemble_oof(oof_raw_list, n_dev=len(tr_lids))
            seed_cal = assemble_oof(oof_cal_list, n_dev=len(tr_lids))
            p_clip = np.clip(seed_cal, LOGLOSS_CLIP_EPS, 1.0 - LOGLOSS_CLIP_EPS)
            ece, _ = compute_ece_and_bins(y_all, seed_cal, n_bins=ECE_N_BINS)
            cal_int, cal_slp = compute_calibration_slope_intercept(y_all, seed_cal)

            srow: dict[str, Any] = {
                "candidate_id": cid,
                "seed": seed,
                "auroc_raw": float(roc_auc_score(y_all, seed_raw)),
                "auroc_cal": float(roc_auc_score(y_all, seed_cal)),
                "auprc_raw": float(average_precision_score(y_all, seed_raw)),
                "auprc_cal": float(average_precision_score(y_all, seed_cal)),
                "brier": float(brier_score_loss(y_all, seed_cal)),
                "logloss": float(log_loss(y_all, p_clip, labels=[0, 1])),
                "ece_10": float(ece),
                "cal_intercept": float(cal_int),
                "cal_slope": float(cal_slp),
            }
            for op_name in ("thr_s90", "thr_s85", "thr_bal_acc", "thr_mcc", "thr_050"):
                preds_op = assemble_oof(oof_pred_by_op[op_name], n_dev=len(tr_lids)).astype(int)
                # Compute metrics directly from outer held-out binary decisions (fold-specific thresholds)
                tp = int(np.sum((preds_op == 1) & (y_all == 1)))
                tn = int(np.sum((preds_op == 0) & (y_all == 0)))
                fp = int(np.sum((preds_op == 1) & (y_all == 0)))
                fn = int(np.sum((preds_op == 0) & (y_all == 1)))
                sens = tp / (tp + fn)
                spec = tn / (tn + fp)
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
                acc = (tp + tn) / len(y_all)
                mcc = float(matthews_corrcoef(y_all, preds_op)) if np.unique(preds_op).size > 1 else 0.0
                bal = float(balanced_accuracy_score(y_all, preds_op))
                srow[f"sens_{op_name}"] = float(sens)
                srow[f"spec_{op_name}"] = float(spec)
                srow[f"prec_{op_name}"] = float(prec)
                srow[f"f1_{op_name}"] = float(f1)
                srow[f"acc_{op_name}"] = float(acc)
                srow[f"mcc_{op_name}"] = float(mcc)
                srow[f"bal_acc_{op_name}"] = float(bal)
                srow[f"tp_{op_name}"] = tp
                srow[f"fp_{op_name}"] = fp
                srow[f"tn_{op_name}"] = tn
                srow[f"fn_{op_name}"] = fn

            seed_metric_rows.append(srow)

    sampling_df = pd.DataFrame(sampling_rows)
    pred_df = pd.DataFrame(pred_rows)
    fold_df = pd.DataFrame(fold_metric_rows)
    seed_df = pd.DataFrame(seed_metric_rows)

    sampling_df.to_csv(out_dir / "sampling_class_counts.csv", index=False)
    pred_df.to_csv(out_dir / "outer_predictions.csv", index=False)
    fold_df.to_csv(out_dir / "outer_fold_metrics.csv", index=False)
    seed_df.to_csv(out_dir / "seed_metrics.csv", index=False)

    # Seed-aggregated summary
    metric_cols = [c for c in seed_df.columns if c not in ("candidate_id", "seed")]
    sum_rows = []
    for cid in [c["candidate_id"] for c in CANDIDATES]:
        sub = seed_df[seed_df["candidate_id"] == cid]
        row: dict[str, Any] = {"candidate_id": cid}
        for mc in metric_cols:
            row[f"{mc}_mean"] = float(sub[mc].mean())
            row[f"{mc}_sd"] = float(sub[mc].std(ddof=1))
        sum_rows.append(row)
    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(out_dir / "seed_summary.csv", index=False)

    # Paired comparisons vs A_baseline
    base = seed_df[seed_df["candidate_id"] == "A_baseline"].set_index("seed")
    compare_metrics = [
        ("auroc_raw", True),
        ("auroc_cal", True),
        ("auprc_cal", True),
        ("brier", False),
        ("logloss", False),
        ("ece_10", False),
        ("sens_thr_050", True),
        ("spec_thr_050", True),
        ("mcc_thr_050", True),
        ("bal_acc_thr_050", True),
        ("sens_thr_s90", True),
        ("spec_thr_s90", True),
        ("mcc_thr_s90", True),
        ("bal_acc_thr_s90", True),
        ("mcc_thr_mcc", True),
        ("bal_acc_thr_bal_acc", True),
    ]
    paired_rows = []
    for cand in CANDIDATES[1:]:
        cid = cand["candidate_id"]
        sub = seed_df[seed_df["candidate_id"] == cid].set_index("seed")
        for m, higher_better in compare_metrics:
            deltas = (sub[m] - base[m]).to_numpy(dtype=np.float64)
            improved = int((deltas > 1e-12).sum()) if higher_better else int((deltas < -1e-12).sum())
            paired_rows.append({
                "candidate_id": cid,
                "metric": m,
                "higher_is_better": higher_better,
                "mean_delta": float(np.mean(deltas)),
                "sd_delta": float(np.std(deltas, ddof=1)),
                "min_delta": float(np.min(deltas)),
                "max_delta": float(np.max(deltas)),
                "n_seeds_improved_of_5": improved,
            })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "paired_comparisons.csv", index=False)

    # Operating points summary
    op_sum_rows = []
    for cand in CANDIDATES:
        cid = cand["candidate_id"]
        sub = seed_df[seed_df["candidate_id"] == cid]
        fsub = fold_df[fold_df["candidate_id"] == cid]
        for op in ("thr_s90", "thr_s85", "thr_bal_acc", "thr_mcc", "thr_050"):
            op_sum_rows.append({
                "candidate_id": cid,
                "operating_point": op,
                "thr_mean": float(fsub[f"val_{op}"].mean()),
                "thr_sd": float(fsub[f"val_{op}"].std(ddof=1)),
                "sens_mean": float(sub[f"sens_{op}"].mean()),
                "sens_sd": float(sub[f"sens_{op}"].std(ddof=1)),
                "spec_mean": float(sub[f"spec_{op}"].mean()),
                "spec_sd": float(sub[f"spec_{op}"].std(ddof=1)),
                "mcc_mean": float(sub[f"mcc_{op}"].mean()),
                "mcc_sd": float(sub[f"mcc_{op}"].std(ddof=1)),
                "bal_acc_mean": float(sub[f"bal_acc_{op}"].mean()),
                "bal_acc_sd": float(sub[f"bal_acc_{op}"].std(ddof=1)),
            })
    op_sum_df = pd.DataFrame(op_sum_rows)
    op_sum_df.to_csv(out_dir / "operating_points_summary.csv", index=False)

    # Subgroup error analysis
    sub_rows = []
    for cand in CANDIDATES:
        cid = cand["candidate_id"]
        cpred = pred_df[pred_df["candidate_id"] == cid]
        for col in ("diagnostic_agent", "cluster_singleton"):
            for val in (False, True):
                s = cpred[cpred[col] == val]
                n_obs = len(s)
                sub_rows.append({
                    "candidate_id": cid,
                    "subgroup": col,
                    "value": val,
                    "n_obs_5seeds": n_obs,
                    "n_unique_drugs": int(s["ltkb_id"].nunique()),
                    "err_thr_050": float((s["pred_thr_050"] != s["y_true"]).mean()),
                    "err_thr_s90": float((s["pred_thr_s90"] != s["y_true"]).mean()),
                    "fp_rate_thr_050": float(((s["pred_thr_050"] == 1) & (s["y_true"] == 0)).sum() / max(1, (s["y_true"] == 0).sum())),
                    "fn_rate_thr_050": float(((s["pred_thr_050"] == 0) & (s["y_true"] == 1)).sum() / max(1, (s["y_true"] == 1).sum())),
                })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(out_dir / "error_analysis_subgroups.csv", index=False)

    # Candidate ranking (Phase 6 pre-registered criteria)
    rank_df = summary_df[[
        "candidate_id",
        "auroc_cal_mean",
        "auroc_cal_sd",
        "auprc_cal_mean",
        "mcc_thr_050_mean",
        "bal_acc_thr_050_mean",
        "spec_thr_050_mean",
        "sens_thr_050_mean",
        "brier_mean",
        "ece_10_mean",
    ]].sort_values(by=["auroc_cal_mean", "mcc_thr_050_mean"], ascending=[False, False]).reset_index(drop=True)
    rank_df["rank"] = np.arange(1, len(rank_df) + 1)
    rank_df.to_csv(out_dir / "candidate_ranking.csv", index=False)

    _plot_step10_diagnostics(out_dir / "step10_diagnostics.png", seed_df, paired_df)

    # Write step10_report.md
    report_lines = [
        "# Step 10 — Class-Imbalance & Distribution-Shift Benchmark Report",
        "",
        f"- **Start Git commit:** `{source_commit}`",
        "- **Cohort:** `temporal_train` ONLY (`n = 661`: `464` pos, `197` neg, pos rate `0.7020`).",
        "- **Boundary:** `temporal_test` (`n = 123`) and `ambiguous` (`n = 306`) were NEVER loaded or accessed.",
        "- **CV architecture:** `5` frozen temporal seeds (`cv_temporal_s42..s46`, `g_lock`, 5 outer folds) × `5` inner `StratifiedGroupKFold` folds = `750` ExtraTrees (`ET_0`) fits + `750` inner/outer Platt fits.",
        "",
        "## 1. Main Results (Mean ± SD across 5 Seeds, Calibrated Outer OOF)",
        "",
        "| Candidate | AUROC | AUPRC | Brier | ECE | Sens@0.50 | Spec@0.50 | MCC@0.50 | BalAcc@0.50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary_df.iterrows():
        report_lines.append(
            f"| {r['candidate_id']} | {r['auroc_cal_mean']:.4f}±{r['auroc_cal_sd']:.4f} | "
            f"{r['auprc_cal_mean']:.4f}±{r['auprc_cal_sd']:.4f} | {r['brier_mean']:.4f} | {r['ece_10_mean']:.4f} | "
            f"{r['sens_thr_050_mean']:.4f} | {r['spec_thr_050_mean']:.4f} | {r['mcc_thr_050_mean']:.4f} | {r['bal_acc_thr_050_mean']:.4f} |"
        )

    report_lines.extend([
        "",
        "## 2. Paired Comparisons vs A_baseline (5 Seeds)",
        "",
        "| Candidate | Metric | Mean Delta ± SD | Improved Seeds (/5) |",
        "|---|---|---:|---:|",
    ])
    key_p = paired_df[paired_df["metric"].isin(["auroc_cal", "auprc_cal", "brier", "ece_10", "mcc_thr_050", "bal_acc_thr_050", "spec_thr_050", "sens_thr_050", "spec_thr_s90"])]
    for _, r in key_p.iterrows():
        report_lines.append(
            f"| {r['candidate_id']} | {r['metric']} | {r['mean_delta']:+.4f}±{r['sd_delta']:.4f} | {int(r['n_seeds_improved_of_5'])}/5 |"
        )

    report_lines.extend([
        "",
        "## 3. Operating-Point Trade-Offs (5-Seed Mean)",
        "",
        "| Candidate | Operating Point | Inner Thr | Sens | Spec | MCC | BalAcc |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in op_sum_df.iterrows():
        report_lines.append(
            f"| {r['candidate_id']} | {r['operating_point']} | {r['thr_mean']:.4f} | {r['sens_mean']:.4f} | {r['spec_mean']:.4f} | {r['mcc_mean']:.4f} | {r['bal_acc_mean']:.4f} |"
        )

    (out_dir / "step10_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    input_hashes_after = {
        "splits.csv": sha256_file(SPLITS_PATH),
        "parents_final.csv": sha256_file(FINAL_PATH),
        "features_rdkit_path.csv": sha256_file(RDKIT_PATH_PATH),
    }
    if input_hashes_before != input_hashes_after:
        raise RuntimeError("Input hash changed during Step 10!")

    output_files = [
        "candidate_definitions.json",
        "sampling_class_counts.csv",
        "outer_predictions.csv",
        "outer_fold_metrics.csv",
        "seed_metrics.csv",
        "seed_summary.csv",
        "paired_comparisons.csv",
        "operating_points_summary.csv",
        "error_analysis_subgroups.csv",
        "candidate_ranking.csv",
        "step10_diagnostics.png",
        "step10_report.md",
    ]
    run_config = {
        "step": "10",
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "n_temporal_train": N_TEMPORAL_TRAIN,
        "n_candidates": len(CANDIDATES),
        "n_seeds": len(VALID_SEEDS),
        "n_outer_folds_per_seed": N_FOLDS,
        "total_et_fits": len(CANDIDATES) * len(VALID_SEEDS) * N_FOLDS * (N_FOLDS + 1),
        "all_crossfit_platt_converged": bool(fold_df["crossfit_platt_all_converged"].all()),
        "all_final_platt_converged": bool(fold_df["final_platt_converged"].all()),
        "input_hashes_before": input_hashes_before,
        "input_hashes_after": input_hashes_after,
        "output_sha256": {f: sha256_file(out_dir / f) for f in output_files},
        "versions": collect_versions(),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    return run_config
