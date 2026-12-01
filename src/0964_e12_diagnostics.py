"""
src/0964_e12_diagnostics.py
===========================
Step 9.6.4 — Read-only diagnostic analysis of E12 (RDKit Path + LightGBM)
out-of-fold predictions.

This stage performs NO model training, NO hyperparameter tuning, NO
regeneration of predictions. It reads the existing Step 9.6.3 OOF
predictions for E12 and the existing Step 9.4 OOF predictions for E3,
and produces classification diagnostics, threshold analysis, calibration
analysis, per-drug error investigation, and structural-generalization
analysis.

Outputs are written to data/processed/step964/ (new directory).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    balanced_accuracy_score, brier_score_loss, log_loss,
    confusion_matrix, roc_curve, precision_recall_curve,
)
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_data import load_dev_lids, load_labels, load_splits

PROCESSED = Path("data/processed")
OUT_DIR   = PROCESSED / "step964"
E12_PATH  = PROCESSED / "step963/predictions_E12.csv"
E3_PATH   = PROCESSED / "step94/predictions_E3.csv"
SPLITS_PATH = PROCESSED / "splits.csv"
FINAL_PATH  = PROCESSED / "parents_final.csv"
MORGAN_PATH = PROCESSED / "features_morgan.csv"
RDKIT_PATH_PATH = PROCESSED / "features_rdkit_path.csv"

SCHEMES = ["cv_random", "cv_scaffold", "cv_cluster"]
SEEDS   = [42, 43, 44, 45, 46]
THRESHOLDS = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
ECE_BINS = 10  # fixed equal-width bins [0,0.1), [0.1,0.2), ... [0.9,1.0]

# ---------------------------------------------------------------------------
# Overwrite guard
# ---------------------------------------------------------------------------
if OUT_DIR.exists() and any(OUT_DIR.rglob("run_config.json")):
    print("ERROR: step964 outputs already exist. Refusing to overwrite.")
    sys.exit(1)

OUT_DIR.mkdir(parents=True, exist_ok=True)

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def safe_div(n, d):
    return float(n) / float(d) if d > 0 else float("nan")

def classify_metrics(y_true, y_prob, threshold=0.5):
    """Compute the full metric set. Undefined metrics are NaN, never 0."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    assert tp + tn + fp + fn == len(y_true), "confusion matrix does not sum to n"

    acc      = safe_div(tp + tn, tp + tn + fp + fn)
    prec     = safe_div(tp, tp + fp)            # NaN if no predicted positives
    sens     = safe_div(tp, tp + fn)            # recall
    spec     = safe_div(tn, tn + fp)
    f1       = safe_div(2 * tp, 2 * tp + fp + fn)  # NaN if denom 0
    npv      = safe_div(tn, tn + fn)             # NaN if no predicted negatives
    mcc      = float(matthews_corrcoef(y_true, y_pred))
    bal      = float(balanced_accuracy_score(y_true, y_pred))
    auroc    = float(roc_auc_score(y_true, y_prob))
    auprc    = float(average_precision_score(y_true, y_prob))
    brier    = float(brier_score_loss(y_true, y_prob))
    ll       = float(log_loss(y_true, y_prob, labels=[0, 1]))

    return dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=acc, precision=prec,
                sensitivity=sens, specificity=spec, f1=f1, npv=npv,
                mcc=mcc, balanced_accuracy=bal, auroc=auroc, auprc=auprc,
                brier=brier, log_loss=ll)

# ---------------------------------------------------------------------------
# Load and validate inputs
# ---------------------------------------------------------------------------
t0 = time.time()
print("=== Step 9.6.4: E12 diagnostic analysis ===")

dev_lids = load_dev_lids()
y = load_labels(dev_lids)
lid_to_pos = {lid: i for i, lid in enumerate(dev_lids)}
splits_df = load_splits()
dev_splits = splits_df[splits_df["role"] == "dev"].set_index("ltkb_id")

e12 = pd.read_csv(E12_PATH, dtype={"ltkb_id": str})
e3  = pd.read_csv(E3_PATH,  dtype={"ltkb_id": str})

# Validation: 628 unique IDs, correct labels, finite probs, per scheme/seed
print("Validating predictions ...")
for name, df in [("E12", e12), ("E3", e3)]:
    for scheme in SCHEMES:
        for seed in SEEDS:
            grp = df[(df.scheme == scheme) & (df.seed == seed)]
            assert len(grp) == 628, f"{name} {scheme} s{seed}: {len(grp)} rows"
            assert grp["ltkb_id"].nunique() == 628
            assert grp["y_prob"].between(0, 1).all()
            assert np.isfinite(grp["y_prob"]).all()
            # labels match
            for _, row in grp.iterrows():
                assert int(row["y_true"]) == int(y[lid_to_pos[row["ltkb_id"]]])
print("[PASS] All prediction files validated (628 unique IDs per combo, labels match).")

# Organize predictions into per-(scheme, seed) arrays
preds12 = {}  # (scheme, seed) -> (y_true, y_prob, ltkb_ids)
preds3  = {}
for scheme in SCHEMES:
    for seed in SEEDS:
        g12 = e12[(e12.scheme == scheme) & (e12.seed == seed)]
        g3  = e3[(e3.scheme == scheme) & (e3.seed == seed)]
        # align both to dev_lids order
        g12 = g12.set_index("ltkb_id").loc[dev_lids].reset_index()
        g3  = g3.set_index("ltkb_id").loc[dev_lids].reset_index()
        preds12[(scheme, seed)] = (g12["y_true"].values.astype(int),
                                   g12["y_prob"].values.astype(float))
        preds3[(scheme, seed)]  = (g3["y_true"].values.astype(int),
                                   g3["y_prob"].values.astype(float))

# ---------------------------------------------------------------------------
# 3. Conventional classification metrics at threshold 0.5
# ---------------------------------------------------------------------------
print("Computing classification metrics ...")
metric_rows = []
for scheme in SCHEMES:
    for seed in SEEDS:
        yt, yp = preds12[(scheme, seed)]
        m = classify_metrics(yt, yp, 0.5)
        metric_rows.append({"scheme": scheme, "seed": seed, **m})
metrics_df = pd.DataFrame(metric_rows)
metrics_df.to_csv(OUT_DIR / "classification_metrics.csv", index=False)

agg_rows = []
for scheme in SCHEMES:
    grp = metrics_df[metrics_df.scheme == scheme]
    row = {"scheme": scheme, "n_seeds": len(grp)}
    for k in ["accuracy","precision","sensitivity","specificity","f1","npv",
              "mcc","balanced_accuracy","auroc","auprc","brier","log_loss",
              "tp","tn","fp","fn"]:
        row[f"{k}_mean"] = float(grp[k].mean())
        row[f"{k}_sd"]   = float(grp[k].std(ddof=1))
    agg_rows.append(row)
metrics_agg = pd.DataFrame(agg_rows)
metrics_agg.to_csv(OUT_DIR / "classification_metrics_seedagg.csv", index=False)

print("\n=== E12 classification metrics at threshold 0.5 (mean ± SD, 5 seeds) ===")
print(f"{'scheme':<13} {'Acc':>14} {'Prec':>14} {'Sens':>14} {'Spec':>14} "
      f"{'F1':>14} {'NPV':>14}")
for _, r in metrics_agg.iterrows():
    print(f"{r['scheme']:<13} "
          f"{r['accuracy_mean']:.4f}±{r['accuracy_sd']:.4f} "
          f"{r['precision_mean']:.4f}±{r['precision_sd']:.4f} "
          f"{r['sensitivity_mean']:.4f}±{r['sensitivity_sd']:.4f} "
          f"{r['specificity_mean']:.4f}±{r['specificity_sd']:.4f} "
          f"{r['f1_mean']:.4f}±{r['f1_sd']:.4f} "
          f"{r['npv_mean']:.4f}±{r['npv_sd']:.4f}")

# ---------------------------------------------------------------------------
# 4. Confusion matrices
# ---------------------------------------------------------------------------
print("\nConfusion matrices ...")
cm_rows = []
for scheme in SCHEMES:
    per_seed = []
    for seed in SEEDS:
        yt, yp = preds12[(scheme, seed)]
        ypred = (yp >= 0.5).astype(int)
        tp = int(((ypred==1)&(yt==1)).sum()); tn = int(((ypred==0)&(yt==0)).sum())
        fp = int(((ypred==1)&(yt==0)).sum()); fn = int(((ypred==0)&(yt==1)).sum())
        per_seed.append((tp,tn,fp,fn))
        cm_rows.append({"scheme":scheme,"seed":seed,"tp":tp,"tn":tn,"fp":fp,"fn":fn})
    arr = np.array(per_seed)
    print(f"  {scheme}: TP={arr[:,0].mean():.1f} (range {arr[:,0].min()}-{arr[:,0].max()}), "
          f"TN={arr[:,1].mean():.1f} (range {arr[:,1].min()}-{arr[:,1].max()}), "
          f"FP={arr[:,2].mean():.1f} (range {arr[:,2].min()}-{arr[:,2].max()}), "
          f"FN={arr[:,3].mean():.1f} (range {arr[:,3].min()}-{arr[:,3].max()})")
pd.DataFrame(cm_rows).to_csv(OUT_DIR / "confusion_matrices.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Threshold analysis
# ---------------------------------------------------------------------------
print("\nThreshold analysis ...")
thr_rows = []
for scheme in SCHEMES:
    for thr in THRESHOLDS:
        per_seed = {k: [] for k in ["accuracy","precision","sensitivity",
                                    "specificity","f1","mcc","balanced_accuracy",
                                    "fnr","fpr"]}
        for seed in SEEDS:
            yt, yp = preds12[(scheme, seed)]
            m = classify_metrics(yt, yp, thr)
            per_seed["accuracy"].append(m["accuracy"])
            per_seed["precision"].append(m["precision"])
            per_seed["sensitivity"].append(m["sensitivity"])
            per_seed["specificity"].append(m["specificity"])
            per_seed["f1"].append(m["f1"])
            per_seed["mcc"].append(m["mcc"])
            per_seed["balanced_accuracy"].append(m["balanced_accuracy"])
            per_seed["fnr"].append(1 - m["sensitivity"] if not np.isnan(m["sensitivity"]) else np.nan)
            per_seed["fpr"].append(1 - m["specificity"] if not np.isnan(m["specificity"]) else np.nan)
        row = {"scheme": scheme, "threshold": thr}
        for k, vals in per_seed.items():
            row[f"{k}_mean"] = float(np.nanmean(vals))
            row[f"{k}_sd"]   = float(np.nanstd(vals, ddof=1))
        thr_rows.append(row)
thr_df = pd.DataFrame(thr_rows)
thr_df.to_csv(OUT_DIR / "threshold_analysis.csv", index=False)

print("Threshold sensitivity/specificity (mean over 5 seeds):")
for scheme in SCHEMES:
    print(f"  -- {scheme} --")
    sub = thr_df[thr_df.scheme == scheme].sort_values("threshold")
    print(f"  {'thr':>5} {'Sens':>8} {'Spec':>8} {'Acc':>8} {'F1':>8} {'MCC':>8} {'FNR':>8} {'FPR':>8}")
    for _, r in sub.iterrows():
        print(f"  {r['threshold']:>5.2f} {r['sensitivity_mean']:>8.4f} {r['specificity_mean']:>8.4f} "
              f"{r['accuracy_mean']:>8.4f} {r['f1_mean']:>8.4f} {r['mcc_mean']:>8.4f} "
              f"{r['fnr_mean']:>8.4f} {r['fpr_mean']:>8.4f}")

# ---------------------------------------------------------------------------
# 6. Calibration analysis
# ---------------------------------------------------------------------------
print("\nCalibration analysis ...")
cal_rows = []
for scheme in SCHEMES:
    for seed in SEEDS:
        yt, yp = preds12[(scheme, seed)]
        brier = float(brier_score_loss(yt, yp))
        ll    = float(log_loss(yt, yp, labels=[0, 1]))
        # ECE: 10 equal-width bins
        bin_ids = np.minimum((yp * ECE_BINS).astype(int), ECE_BINS - 1)
        ece = 0.0
        bin_data = []
        for b in range(ECE_BINS):
            mask = bin_ids == b
            n_b = int(mask.sum())
            if n_b == 0:
                bin_data.append({"bin": b, "n": 0, "mean_pred": np.nan,
                                  "frac_pos": np.nan})
                continue
            mean_pred = float(yp[mask].mean())
            frac_pos  = float(yt[mask].mean())
            ece += (n_b / len(yt)) * abs(mean_pred - frac_pos)
            bin_data.append({"bin": b, "n": n_b, "mean_pred": mean_pred,
                              "frac_pos": frac_pos})
        # calibration slope/intercept: logistic regression of y on logit(p)
        eps = 1e-6
        p_clipped = np.clip(yp, eps, 1 - eps)
        logit_p = np.log(p_clipped / (1 - p_clipped)).reshape(-1, 1)
        lr = LogisticRegression(C=float("inf"), solver="lbfgs", max_iter=1000)
        lr.fit(logit_p, yt)
        cal_slope = float(lr.coef_[0][0])
        cal_intercept = float(lr.intercept_[0])
        cal_rows.append({
            "scheme": scheme, "seed": seed, "brier": brier, "log_loss": ll,
            "ece_10bin": ece, "cal_slope": cal_slope, "cal_intercept": cal_intercept,
            **{f"bin{n}_count": d["n"] for n, d in enumerate(bin_data)},
            **{f"bin{n}_mean_pred": d["mean_pred"] for n, d in enumerate(bin_data)},
            **{f"bin{n}_frac_pos": d["frac_pos"] for n, d in enumerate(bin_data)},
        })
cal_df = pd.DataFrame(cal_rows)
cal_df.to_csv(OUT_DIR / "calibration_metrics.csv", index=False)

print("Calibration (mean ± SD):")
for scheme in SCHEMES:
    grp = cal_df[cal_df.scheme == scheme]
    print(f"  {scheme}: Brier={grp['brier'].mean():.4f}±{grp['brier'].std(ddof=1):.4f}  "
          f"LogLoss={grp['log_loss'].mean():.4f}±{grp['log_loss'].std(ddof=1):.4f}  "
          f"ECE={grp['ece_10bin'].mean():.4f}±{grp['ece_10bin'].std(ddof=1):.4f}  "
          f"Slope={grp['cal_slope'].mean():.3f}±{grp['cal_slope'].std(ddof=1):.3f}  "
          f"Intercept={grp['cal_intercept'].mean():.3f}±{grp['cal_intercept'].std(ddof=1):.3f}")

# ---------------------------------------------------------------------------
# 7. Per-drug diagnostics (per scheme, across seeds)
# ---------------------------------------------------------------------------
print("\nPer-drug diagnostics ...")
pf = pd.read_csv(FINAL_PATH, dtype={"ltkb_id": str},
                 usecols=["ltkb_id", "drug_name", "label"])
pf_idx = pf.set_index("ltkb_id")
name_map = pf_idx["drug_name"].to_dict()

drug_rows = []
for scheme in SCHEMES:
    prob_matrix = np.full((5, 628), np.nan)
    for i, seed in enumerate(SEEDS):
        yt, yp = preds12[(scheme, seed)]
        prob_matrix[i] = yp
    mean_p = prob_matrix.mean(axis=0)
    sd_p   = prob_matrix.std(axis=0, ddof=1)
    n_pos  = (prob_matrix >= 0.5).sum(axis=0)
    for j, lid in enumerate(dev_lids):
        yt_j = int(y[j])
        # error category per seed; most common
        preds_pos_per_seed = prob_matrix[:, j] >= 0.5
        if yt_j == 1:
            fn_seeds = int((~preds_pos_per_seed).sum())
            fp_seeds = 0
        else:
            fn_seeds = 0
            fp_seeds = int(preds_pos_per_seed.sum())
        if fn_seeds == 0 and fp_seeds == 0:
            cat = "always_correct"
        elif fn_seeds == 5:
            cat = "always_FN"
        elif fp_seeds == 5:
            cat = "always_FP"
        elif fn_seeds > 0 and fp_seeds == 0:
            cat = f"FN_{fn_seeds}/5_seeds"
        elif fp_seeds > 0 and fn_seeds == 0:
            cat = f"FP_{fp_seeds}/5_seeds"
        else:
            cat = "mixed"
        drug_rows.append({
            "scheme": scheme, "ltkb_id": lid, "drug_name": name_map.get(lid, lid),
            "y_true": yt_j, "mean_prob": float(mean_p[j]), "sd_prob": float(sd_p[j]),
            "n_pos_seeds": int(n_pos[j]), "n_neg_seeds": 5 - int(n_pos[j]),
            "consistency": float(max(n_pos[j], 5 - n_pos[j]) / 5),
            "error_category": cat,
        })
drug_df = pd.DataFrame(drug_rows)
drug_df.to_csv(OUT_DIR / "per_drug_diagnostics.csv", index=False)

print("Error category counts (cv_cluster):")
dc = drug_df[drug_df.scheme == "cv_cluster"]["error_category"].value_counts()
print(dc.to_string())

# ---------------------------------------------------------------------------
# 8. Structural generalization analysis
# ---------------------------------------------------------------------------
print("\nStructural analysis ...")
# Tanimoto similarity using the production ECFP4 Morgan fingerprints (dev only)
morgan = pd.read_csv(MORGAN_PATH, dtype={"ltkb_id": str})
morgan_dev = morgan[morgan["ltkb_id"].isin(dev_lids)].set_index("ltkb_id").loc[dev_lids]
feat_cols = [c for c in morgan_dev.columns if c.startswith("morgan_")]
X_fp = morgan_dev[feat_cols].values.astype(np.uint8)

# full 628x628 Tanimoto (Jaccard on binary vectors)
from rdkit import DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit import Chem

# Recompute ECFP4 as RDKit ExplicitBitVect for Tanimoto (same params as step 7)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
smiles = pd.read_csv(FINAL_PATH, dtype={"ltkb_id": str},
                     usecols=["ltkb_id", "smiles_model"]).set_index("ltkb_id")
dev_smiles = smiles.loc[dev_lids, "smiles_model"].tolist()
fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev_smiles]

sim_matrix = np.zeros((628, 628))
for i in range(628):
    sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
    for j, s in enumerate(sims):
        sim_matrix[i, j] = s
        sim_matrix[j, i] = s
np.fill_diagonal(sim_matrix, 0.0)  # exclude self

max_sim_all = sim_matrix.max(axis=1)  # nearest dev neighbour (any fold)

# per scheme/seed: max similarity to TRAINING drugs (different fold)
struct_rows = []
for scheme in SCHEMES:
    col_prefix = scheme
    for seed in SEEDS:
        col = f"{scheme}_s{seed}"
        fold_vals = dev_splits.loc[dev_lids, col].values
        for j, lid in enumerate(dev_lids):
            my_fold = fold_vals[j]
            train_mask = fold_vals != my_fold
            max_sim_train = float(sim_matrix[j, train_mask].max())
            mean_sim_train = float(sim_matrix[j, train_mask].mean())
            struct_rows.append({
                "scheme": scheme, "seed": seed, "ltkb_id": lid,
                "fold": int(my_fold), "max_sim_to_train": max_sim_train,
                "mean_sim_to_train": mean_sim_train,
                "max_sim_to_any_dev": float(max_sim_all[j]),
                "g_cluster": dev_splits.loc[lid, "g_cluster"],
                "g_scaffold": dev_splits.loc[lid, "g_scaffold"],
            })
struct_df = pd.DataFrame(struct_rows)

# Merge with per-drug error status (per scheme, per seed)
drug_err = []
for scheme in SCHEMES:
    for i, seed in enumerate(SEEDS):
        yt, yp = preds12[(scheme, seed)]
        ypred = yp >= 0.5
        for j, lid in enumerate(dev_lids):
            drug_err.append({
                "scheme": scheme, "seed": seed, "ltkb_id": lid,
                "y_true": int(yt[j]), "y_prob": float(yp[j]),
                "pred_pos": bool(ypred[j]),
                "is_error": bool(ypred[j] != y[j]),
                "is_FN": bool(y[j] == 1 and not ypred[j]),
                "is_FP": bool(y[j] == 0 and ypred[j]),
            })
err_df = pd.DataFrame(drug_err)
err_df = err_df.merge(struct_df, on=["scheme", "seed", "ltkb_id"], how="left")
err_df.to_csv(OUT_DIR / "structural_error_analysis.csv", index=False)

# Summary: error rates by structural isolation
print("Structural isolation vs error (cv_cluster, pooled over seeds):")
sub = err_df[err_df.scheme == "cv_cluster"]
# per drug: max_sim_to_train averaged over seeds, and error fraction
iso_rows = []
for lid in dev_lids:
    d = sub[sub.ltkb_id == lid]
    iso_rows.append({
        "ltkb_id": lid,
        "avg_max_sim_train": d["max_sim_to_train"].mean(),
        "error_frac": d["is_error"].mean(),
        "fn_frac": d["is_FN"].mean(),
        "fp_frac": d["is_FP"].mean(),
    })
iso_df = pd.DataFrame(iso_rows)
# quintiles of structural isolation (low similarity = isolated)
iso_df["iso_quintile"] = pd.qcut(iso_df["avg_max_sim_train"], 5,
                                 labels=["Q1_most_isolated","Q2","Q3","Q4","Q5_least_isolated"])
print(iso_df.groupby("iso_quintile", observed=True)[
    ["avg_max_sim_train","error_frac","fn_frac","fp_frac"]].mean().round(4).to_string())

# Error rate by g_cluster size
cluster_sizes = dev_splits.loc[dev_lids, "g_cluster"].value_counts()
drug_cluster = dev_splits.loc[dev_lids, "g_cluster"].to_dict()
sub2 = err_df[err_df.scheme == "cv_cluster"].copy()
sub2["g_cluster"] = sub2["ltkb_id"].map(drug_cluster)
sub2["cluster_size"] = sub2["g_cluster"].map(cluster_sizes)
print("\nError rate by cluster size (cv_cluster):")
print(sub2.groupby(pd.cut(sub2["cluster_size"], [0, 1, 3, 10, 50, 1000]),
                   observed=True)["is_error"].agg(["mean", "count"]).round(4).to_string())

# ---------------------------------------------------------------------------
# 9. E12 vs E3 paired comparison
# ---------------------------------------------------------------------------
print("\nE12 vs E3 paired comparison ...")
comp_rows = []
for scheme in SCHEMES:
    deltas = {k: [] for k in ["accuracy","precision","sensitivity","specificity",
                              "f1","mcc","balanced_accuracy","auroc","auprc",
                              "brier","log_loss"]}
    for seed in SEEDS:
        yt, yp12 = preds12[(scheme, seed)]
        _,  yp3  = preds3[(scheme, seed)]
        m12 = classify_metrics(yt, yp12, 0.5)
        m3  = classify_metrics(yt, yp3,  0.5)
        for k in deltas:
            deltas[k].append(m12[k] - m3[k])
    row = {"scheme": scheme}
    for k, vals in deltas.items():
        row[f"delta_{k}_mean"] = float(np.nanmean(vals))
        row[f"delta_{k}_sd"]   = float(np.nanstd(vals, ddof=1))
    comp_rows.append(row)
comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv(OUT_DIR / "e12_vs_e3_comparison.csv", index=False)

print("Paired Δ (E12 − E3), mean ± SD:")
for _, r in comp_df.iterrows():
    print(f"  {r['scheme']}:")
    for k in ["accuracy","precision","sensitivity","specificity","f1","mcc",
              "balanced_accuracy","auroc","auprc","brier","log_loss"]:
        print(f"    Δ{k:<18}: {r[f'delta_{k}_mean']:+.4f} ± {r[f'delta_{k}_sd']:.4f}")

# ---------------------------------------------------------------------------
# 10. Plots
# ---------------------------------------------------------------------------
print("\nGenerating plots ...")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ROC and PR curves (per scheme, pooled over 5 seeds by averaging seed-level curves
# is not straightforward; instead plot the seed-42 curve and the mean AUROC in legend;
# ALSO plot one pooled curve per scheme using seed-mean probabilities per drug)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, scheme in zip(axes, SCHEMES):
    # mean probability across seeds per drug (pooled OOF across seeds)
    pm = np.mean([preds12[(scheme, s)][1] for s in SEEDS], axis=0)
    fpr, tpr, _ = roc_curve(y, pm)
    auroc_mean = np.mean([roc_auc_score(y, preds12[(scheme, s)][1]) for s in SEEDS])
    ax.plot(fpr, tpr, lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{scheme}\n(seed-mean OOF; mean seed AUROC={auroc_mean:.4f})")
fig.suptitle("E12 ROC curves (development OOF, 628 drugs)")
fig.tight_layout()
fig.savefig(OUT_DIR / "roc_curves.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, scheme in zip(axes, SCHEMES):
    pm = np.mean([preds12[(scheme, s)][1] for s in SEEDS], axis=0)
    prec, rec, _ = precision_recall_curve(y, pm)
    auprc_mean = np.mean([average_precision_score(y, preds12[(scheme, s)][1]) for s in SEEDS])
    prevalence = y.mean()
    ax.plot(rec, prec, lw=2)
    ax.axhline(prevalence, color="k", linestyle="--", lw=1,
               label=f"no-skill = {prevalence:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{scheme}\n(seed-mean OOF; mean seed AUPRC={auprc_mean:.4f})")
    ax.legend()
fig.suptitle("E12 precision-recall curves (development OOF)")
fig.tight_layout()
fig.savefig(OUT_DIR / "pr_curves.png", dpi=150)
plt.close(fig)

# Threshold vs sensitivity/specificity
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, scheme in zip(axes, SCHEMES):
    sub = thr_df[thr_df.scheme == scheme].sort_values("threshold")
    ax.plot(sub["threshold"], sub["sensitivity_mean"], "o-", label="Sensitivity")
    ax.plot(sub["threshold"], sub["specificity_mean"], "s-", label="Specificity")
    ax.axvline(0.5, color="gray", linestyle=":", label="reference 0.5")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Rate")
    ax.set_title(scheme)
    ax.legend()
fig.suptitle("E12 threshold trade-off (mean over 5 seeds)")
fig.tight_layout()
fig.savefig(OUT_DIR / "threshold_tradeoff.png", dpi=150)
plt.close(fig)

# Reliability diagram (cv_cluster, seed-mean probabilities)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, scheme in zip(axes, SCHEMES):
    pm = np.mean([preds12[(scheme, s)][1] for s in SEEDS], axis=0)
    bin_ids = np.minimum((pm * ECE_BINS).astype(int), ECE_BINS - 1)
    xs, ys_ = [], []
    for b in range(ECE_BINS):
        mask = bin_ids == b
        if mask.sum() > 0:
            xs.append(pm[mask].mean())
            ys_.append(y[mask].mean())
    ax.plot(xs, ys_, "o-", label="observed")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction positive")
    ax.set_title(scheme)
    ax.legend()
fig.suptitle("E12 reliability diagrams (seed-mean OOF, 10 equal-width bins)")
fig.tight_layout()
fig.savefig(OUT_DIR / "reliability_diagrams.png", dpi=150)
plt.close(fig)

# Per-drug probability variability (cv_cluster)
fig, ax = plt.subplots(figsize=(8, 6))
sub = drug_df[drug_df.scheme == "cv_cluster"]
for lbl, color in [(1, "tab:red"), (0, "tab:blue")]:
    s = sub[sub.y_true == lbl]
    ax.scatter(s["mean_prob"], s["sd_prob"], s=6, alpha=0.4, color=color,
               label=f"y={lbl}")
ax.axvline(0.5, color="gray", linestyle=":")
ax.set_xlabel("Mean OOF probability (5 seeds)")
ax.set_ylabel("SD of OOF probability")
ax.set_title("Per-drug probability variability (E12, cv_cluster)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "prob_variability.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 11. Run config
# ---------------------------------------------------------------------------
import sklearn, scipy, rdkit, lightgbm  # noqa
run_config = {
    "step": "9.6.4",
    "description": "Read-only diagnostic analysis of E12 OOF predictions",
    "utc_start": datetime.now(timezone.utc).isoformat(),
    "elapsed_seconds": round(time.time() - t0, 1),
    "analysis_settings": {
        "threshold_reference": 0.5,
        "thresholds_analyzed": THRESHOLDS,
        "ece_bins": ECE_BINS,
        "ece_binning": "equal-width [0,0.1), [0.1,0.2), ..., [0.9,1.0]",
        "calibration_slope_method": (
            "sklearn LogisticRegression (penalty=None) of y_true on "
            "logit(y_prob); slope 1.0 and intercept 0.0 indicate perfect "
            "calibration on the log-odds scale"
        ),
        "structural_similarity": (
            "Tanimoto on ECFP4 Morgan radius=2 fpSize=2048 (production "
            "step 7 settings), development compounds only"
        ),
    },
    "versions": {
        "python": sys.version.split()[0],
        "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": sklearn.__version__, "scipy": scipy.__version__,
        "rdkit": rdkit.__version__, "matplotlib": matplotlib.__version__,
        "lightgbm": lightgbm.__version__,
    },
    "input_sha256": {
        "predictions_E12.csv": sha256(E12_PATH),
        "predictions_E3_step94.csv": sha256(E3_PATH),
        "splits.csv": sha256(SPLITS_PATH),
        "parents_final.csv": sha256(FINAL_PATH),
        "features_morgan.csv": sha256(MORGAN_PATH),
        "features_rdkit_path.csv": sha256(RDKIT_PATH_PATH),
    },
    "no_models_trained": True,
    "no_predictions_generated": True,
    "readonly_analysis": True,
}
with open(OUT_DIR / "run_config.json", "w", encoding="utf-8") as f:
    json.dump(run_config, f, indent=2)

print(f"\nOutputs written to: {OUT_DIR}")
print(f"Elapsed: {time.time()-t0:.1f}s")
print("=== Step 9.6.4 diagnostic analysis complete ===")
