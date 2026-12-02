"""
src/step912_temporal.py
=======================
Step 9.12 — Independent Temporal/New-Drug Evaluation (temporal_train n=661 ->
temporal_test n=123).

Strict three-phase isolation:
1. Phase 1 (`freeze_temporal_protocol`): Verifies Step 9.11 artifacts (without
   using Step 9.11's fitted weights/calibrator/threshold/AD cutoff, because 94
   of 123 temporal_test drugs are in Step 9.11's 628-drug dev set), freezes the
   Step 9.11 architecture (`ecfp4_desc + et + ET_0`) and `cv_temporal_s42`
   OOF calibration/T90% protocol BEFORE any temporal_test access.
2. Phase 2 (`fit_temporal_train_model`): Verifies frozen protocol SHA-256,
   extracts features ONLY for `temporal_role == "temporal_train"` (n = 661),
   runs `cv_temporal_s42` (5-fold g_lock OOF), cross-fits Platt calibration,
   freezes temporal-train thresholds (`thr_s90`, `thr_050`, `thr_s85`, `thr_s95`,
   `thr_s98`) and temporal-train AD cutoff (`p10`), fits final Platt + final
   `RepresentationPreprocessor + ET_0` on all 661 temporal_train drugs, and
   serializes the temporal bundle.
3. Phase 3 (`evaluate_temporal_test`): Verifies frozen protocol and temporal
   bundle SHA-256 digests, extracts features ONLY for `temporal_role == "temporal_test"`
   (n = 123), evaluates ONCE, computes bootstrap 95% CIs, calibration, AD,
   subgroup errors (disclosing the 29-drug overlap with Step 9.11 locked_test),
   and builds the development / locked-test / temporal-holdout comparison table.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_utils import (
    ECE_N_BINS,
    LOGIT_CLIP_EPS,
    LOGLOSS_CLIP_EPS,
    compute_calibration_slope_intercept,
    compute_ece_and_bins,
    fit_platt_calibrator,
    predict_platt,
)
from expected_counts import (
    FINAL_AMBIGUOUS,
    FINAL_LABELED,
    FINAL_NEW_LABELED,
    FINAL_OLDER_LABELED,
)
from pipeline_data import (
    FINAL_PATH,
    RDKIT_PATH_PATH,
    SPLITS_PATH,
    load_splits,
)
from step99_features import DESCRIPTOR_NAMES, RepresentationPreprocessor
from step99_runner import make_estimator
from step910_utils import (
    PRIMARY_TARGET_SENS,
    TARGET_SENSITIVITIES,
    compute_threshold_metrics,
    cross_fit_platt,
    select_threshold_for_sensitivity,
)
from step911_protocol import (
    AD_CUTOFF_PERCENTILE,
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    DEFAULT_RUNTIME_FIT_OVERRIDE,
    ECFP4_BITS,
    _compute_loo_max_tanimoto,
    _compute_max_tanimoto,
    bootstrap_locked_metrics,
    collect_versions,
    sha256_file,
)

SCHEMA_VERSION = "9.12.0"
EXPECTED_STEP911_COMMIT = "6d958cbef5dcb045434ec92005e12cee5458f708"
N_TEMPORAL_TRAIN = FINAL_OLDER_LABELED  # 661
N_TEMPORAL_TEST = FINAL_NEW_LABELED     # 123
TEMPORAL_CV_COL = "cv_temporal_s42"
TEMPORAL_GROUP_COL = "g_lock"


def _extract_cohort_ecfp4_desc(
    lids: list[str],
    expected_feature_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Extract ecfp4_desc (2265 cols) and ecfp4 (2048 cols) strictly for `lids`."""
    parents = pd.read_csv(FINAL_PATH)
    sub = parents[parents["ltkb_id"].isin(lids)].copy()
    sub = sub.set_index("ltkb_id").loc[lids].reset_index()
    if len(sub) != len(lids):
        raise ValueError(f"Expected {len(lids)} rows in parents_final, got {len(sub)}")
    if sub["smiles_model"].isna().any() or (sub["smiles_model"].astype(str).str.strip() == "").any():
        raise ValueError("Missing smiles_model in cohort")

    smiles = sub["smiles_model"].tolist()
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols):
        raise ValueError("SMILES parsing failures in cohort")

    ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=ECFP4_BITS)
    X_ecfp4 = np.vstack([
        np.frombuffer(ecfp4_gen.GetFingerprint(m).ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")
        for m in mols
    ]).astype(np.float64)

    desc_rows = []
    for m in mols:
        d = Descriptors.CalcMolDescriptors(m)
        desc_rows.append([float(d.get(name, np.nan)) for name in DESCRIPTOR_NAMES])
    X_desc = np.asarray(desc_rows, dtype=np.float64)
    X_desc = np.where(np.isinf(X_desc), np.nan, X_desc)

    X_comb = np.hstack([X_ecfp4, X_desc])
    col_names = [f"morgan_{i:04d}" for i in range(ECFP4_BITS)] + [f"desc_{name}" for name in DESCRIPTOR_NAMES]
    if expected_feature_names is not None and col_names != expected_feature_names:
        raise ValueError("Extracted feature columns do not match expected feature_names")
    return X_comb, X_ecfp4, col_names, sub


def _verify_step911_intact(step911_dir: Path) -> dict[str, Any]:
    rc11_path = step911_dir / "run_config.json"
    proto11_path = step911_dir / "frozen_protocol.json"
    bundle11_path = step911_dir / "final_dev_model.joblib"
    if not rc11_path.exists() or not proto11_path.exists() or not bundle11_path.exists():
        raise FileNotFoundError("Required Step 9.11 artifacts missing")
    rc11 = json.loads(rc11_path.read_text(encoding="utf-8"))
    if rc11.get("step") != "9.11" or rc11.get("status") != "complete":
        raise ValueError("Step 9.11 run_config.json is not complete")
    for fname, expected in rc11["output_sha256"].items():
        if sha256_file(step911_dir / fname) != expected:
            raise ValueError(f"Step 9.11 artifact SHA-256 mismatch: {fname}")
    return rc11


# =====================================================================
# Phase 1 — Freeze Temporal Protocol (Before Any Temporal-Test Access)
# =====================================================================


def freeze_temporal_protocol(
    out_dir: Path,
    step911_dir: Path,
    source_commit: str = EXPECTED_STEP911_COMMIT,
) -> dict[str, Any]:
    """Freeze the corrected leak-free temporal protocol before touching temporal_test labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rc11 = _verify_step911_intact(step911_dir)
    proto11 = json.loads((step911_dir / "frozen_protocol.json").read_text(encoding="utf-8"))

    splits = load_splits()
    tr_splits = splits[splits["temporal_role"] == "temporal_train"].copy()
    te_splits = splits[splits["temporal_role"] == "temporal_test"].copy()
    ambig_splits = splits[splits["role"] == "ambiguous"].copy()

    tr_lids = tr_splits["ltkb_id"].tolist()
    te_lids = te_splits["ltkb_id"].tolist()
    if len(tr_lids) != N_TEMPORAL_TRAIN:
        raise AssertionError(f"Expected {N_TEMPORAL_TRAIN} temporal_train drugs, got {len(tr_lids)}")
    if len(te_lids) != N_TEMPORAL_TEST:
        raise AssertionError(f"Expected {N_TEMPORAL_TEST} temporal_test drugs, got {len(te_lids)}")
    if len(ambig_splits) != FINAL_AMBIGUOUS:
        raise AssertionError(f"Expected {FINAL_AMBIGUOUS} ambiguous drugs, got {len(ambig_splits)}")
    if len(set(tr_lids)) != N_TEMPORAL_TRAIN or len(set(te_lids)) != N_TEMPORAL_TEST:
        raise AssertionError("Duplicate ltkb_id in temporal split")
    if set(tr_lids) & set(te_lids):
        raise AssertionError("Overlap between temporal_train and temporal_test")
    if (set(tr_lids) | set(te_lids)) & set(ambig_splits["ltkb_id"]):
        raise AssertionError("Ambiguous drugs leaked into temporal split")
    if len(tr_lids) + len(te_lids) != FINAL_LABELED:
        raise AssertionError("temporal_train + temporal_test != 784")

    # Quantify orthogonal overlap with Step 9.11 role (using IDs/roles only, never temporal labels)
    n_te_in_dev = int((te_splits["role"] == "dev").sum())
    n_te_in_locked = int((te_splits["role"] == "locked_test").sum())

    # Verify temporal_train labels only (allowed during Phase 1)
    parents = pd.read_csv(FINAL_PATH, usecols=["ltkb_id", "label"]).set_index("ltkb_id")
    y_tr = parents.loc[tr_lids, "label"].to_numpy(dtype=int)
    n_tr_pos = int((y_tr == 1).sum())
    n_tr_neg = int((y_tr == 0).sum())

    cand = proto11["selected_final_candidate"]
    protocol: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen_pre_temporal_test",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "step911_reference": {
            "step911_frozen_protocol_sha256": sha256_file(step911_dir / "frozen_protocol.json"),
            "step911_final_dev_model_sha256": rc11["output_sha256"]["final_dev_model.joblib"],
            "step911_model_reused_for_prediction": False,
            "reason_step911_weights_not_reused": (
                f"{n_te_in_dev} of {N_TEMPORAL_TEST} temporal_test drugs belong to Step 9.11's "
                f"628-drug dev cohort; reusing final_dev_model.joblib, its Platt calibrator, "
                f"its threshold (0.501228), or its AD cutoff (0.232065) would leak temporal_test "
                f"drugs into training and calibration."
            ),
        },
        "temporal_training_cohort": {
            "split_rule": "temporal_role == 'temporal_train' (is_new_v2 == False)",
            "n_train": int(len(tr_lids)),
            "n_pos": n_tr_pos,
            "n_neg": n_tr_neg,
            "pos_rate": float(n_tr_pos / len(tr_lids)),
            "temporal_train_ltkb_ids": tr_lids,
        },
        "temporal_evaluation_cohort": {
            "split_rule": "temporal_role == 'temporal_test' (is_new_v2 == True)",
            "n_test": int(len(te_lids)),
            "temporal_test_ltkb_ids": te_lids,
            "temporal_test_labels_accessed_during_freeze": False,
            "overlap_with_step911_dev_n": n_te_in_dev,
            "overlap_with_step911_locked_test_n": n_te_in_locked,
            "disclosure": (
                f"{n_te_in_locked} of {N_TEMPORAL_TEST} temporal_test drugs were previously evaluated "
                f"in Step 9.11 locked_test (n=156); 0 of {N_TEMPORAL_TEST} enter temporal_train (n={len(tr_lids)})."
            ),
        },
        "frozen_architecture_and_preprocessing": {
            "representation": cand["representation"],
            "family": cand["family"],
            "config_id": cand["config_id"],
            "params": cand["params"],
            "runtime_fit_override": DEFAULT_RUNTIME_FIT_OVERRIDE,
            "feature_columns": proto11["feature_and_preprocessing_spec"]["feature_columns"],
            "preprocessing": proto11["feature_and_preprocessing_spec"]["preprocessing"],
        },
        "calibration_and_threshold_protocol": {
            "oof_cv_column": TEMPORAL_CV_COL,
            "oof_group_column": TEMPORAL_GROUP_COL,
            "n_folds": 5,
            "calibration_method": "cross_fit_platt (logit clip eps=1e-6) on cv_temporal_s42 OOF; final Platt fitted on all 661 OOF raw scores",
            "primary_target_sensitivity": PRIMARY_TARGET_SENS,
            "threshold_rule": "maximize specificity subject to sensitivity >= 0.90 on temporal_train cross-fitted Platt OOF (tie-break highest threshold)",
            "secondary_target_sensitivities": list(TARGET_SENSITIVITIES),
            "reference_threshold": 0.50,
            "ad_definition": "10th percentile of temporal_train (n=661) LOO max ECFP4 Tanimoto similarity",
        },
        "evaluation_protocol": {
            "bootstrap_replicates": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_ci_level": 1.0 - BOOTSTRAP_ALPHA,
            "ece_n_bins": ECE_N_BINS,
            "post_hoc_changes_prohibited": True,
        },
        "input_hashes": {
            "splits.csv": sha256_file(SPLITS_PATH),
            "parents_final.csv": sha256_file(FINAL_PATH),
            "features_rdkit_path.csv": sha256_file(RDKIT_PATH_PATH),
            "step911/run_config.json": sha256_file(step911_dir / "run_config.json"),
            "step911/final_dev_model.joblib": rc11["output_sha256"]["final_dev_model.joblib"],
        },
        "software_versions": collect_versions(),
    }

    proto_path = out_dir / "frozen_temporal_protocol.json"
    proto_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    proto_sha = sha256_file(proto_path)
    (out_dir / "frozen_temporal_protocol_manifest_sha256.txt").write_text(
        f"{proto_sha}  frozen_temporal_protocol.json\n", encoding="utf-8"
    )

    md_lines = [
        "# Step 9.12 — Frozen Temporal/New-Drug Evaluation Protocol",
        "",
        f"- **Schema version:** `{SCHEMA_VERSION}`",
        f"- **Source commit:** `{source_commit}`",
        f"- **Protocol JSON SHA-256:** `{proto_sha}`",
        f"- **Temporal training cohort:** `n = {len(tr_lids)}` (`{n_tr_pos}` pos, `{n_tr_neg}` neg, rate `{n_tr_pos / len(tr_lids):.4f}`)",
        f"- **Temporal evaluation cohort:** `n = {len(te_lids)}` (`is_new_v2 == True`; labels NOT accessed during freeze)",
        f"- **Overlap disclosure:** `{n_te_in_dev}` of `{len(te_lids)}` were in Step 9.11 `dev` (hence Step 9.11 fitted weights are NOT reused), and `{n_te_in_locked}` were previously evaluated in Step 9.11 `locked_test`; `0` enter `temporal_train`.",
        f"- **Frozen architecture:** `{cand['representation']} + {cand['family']} ({cand['config_id']})`",
        f"- **OOF calibration & threshold:** `splits.csv[{TEMPORAL_CV_COL}]` (5-fold `g_lock`) -> `cross_fit_platt` -> `T90%` rule; AD cutoff = `p10` of `temporal_train` LOO ECFP4 Tanimoto.",
        "",
    ]
    (out_dir / "frozen_temporal_protocol.md").write_text("\n".join(md_lines), encoding="utf-8")
    return protocol


# =====================================================================
# Phase 2 — Fit Temporal-Training Model, Calibrator, Thresholds & AD
# =====================================================================


def fit_temporal_train_model(out_dir: Path) -> dict[str, Any]:
    """Fit frozen architecture, Platt calibrator, thresholds, and AD cutoff strictly on n=661."""
    proto_path = out_dir / "frozen_temporal_protocol.json"
    sha_path = out_dir / "frozen_temporal_protocol_manifest_sha256.txt"
    if not proto_path.exists() or not sha_path.exists():
        raise FileNotFoundError("Phase 1 frozen_temporal_protocol.json must exist before Phase 2")
    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = sha256_file(proto_path)
    if actual_sha != expected_sha:
        raise ValueError("frozen_temporal_protocol.json SHA-256 mismatch")

    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    tr_lids = protocol["temporal_training_cohort"]["temporal_train_ltkb_ids"]
    arch = protocol["frozen_architecture_and_preprocessing"]
    feature_names = arch["feature_columns"]
    cfg = {
        "representation": arch["representation"],
        "family": arch["family"],
        "config_id": arch["config_id"],
        "params": arch["params"],
    }

    splits = load_splits().set_index("ltkb_id").loc[tr_lids]
    fold_ids = splits[TEMPORAL_CV_COL].to_numpy(dtype=int)
    groups_lock = splits[TEMPORAL_GROUP_COL].to_numpy()

    X_tr_raw, X_tr_ecfp4, _, tr_parents = _extract_cohort_ecfp4_desc(tr_lids, feature_names)
    y_tr = tr_parents["label"].to_numpy(dtype=int)
    desc_mask = np.array([c.startswith("desc_") for c in feature_names], dtype=bool)
    if int(desc_mask.sum()) != len(DESCRIPTOR_NAMES):
        raise ValueError("Descriptor mask mismatch")

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(5):
        va_idx = np.where(fold_ids == f)[0]
        tr_idx = np.where(fold_ids != f)[0]
        if set(groups_lock[tr_idx]) & set(groups_lock[va_idx]):
            raise AssertionError(f"g_lock leakage in temporal CV fold {f}")
        folds.append((tr_idx, va_idx))

    oof_raw = np.full(len(tr_lids), np.nan, dtype=np.float64)
    for f, (tr_idx, va_idx) in enumerate(folds):
        prep = RepresentationPreprocessor(desc_mask=desc_mask)
        X_f_tr = prep.fit_transform(X_tr_raw[tr_idx])
        X_f_va = prep.transform(X_tr_raw[va_idx])
        est = make_estimator(cfg, fit_override=DEFAULT_RUNTIME_FIT_OVERRIDE)
        est.fit(X_f_tr, y_tr[tr_idx])
        oof_raw[va_idx] = est.predict_proba(X_f_va)[:, 1]

    if np.isnan(oof_raw).any():
        raise ValueError("NaNs in temporal_train OOF raw probabilities")

    cf_platt = cross_fit_platt(oof_raw, y_tr, folds, eps=LOGIT_CLIP_EPS)
    oof_platt = cf_platt["cross_fitted_probs"]

    thresholds: dict[str, dict[str, Any]] = {
        "thr_050": {
            "name": "thr_050",
            "target_sensitivity": None,
            "threshold": 0.50,
            **compute_threshold_metrics(y_tr, oof_platt, 0.50),
        }
    }
    for ts in TARGET_SENSITIVITIES:
        key = f"thr_s{int(round(ts * 100))}"
        sel = select_threshold_for_sensitivity(y_tr, oof_platt, ts)
        thresholds[key] = {
            "name": key,
            "target_sensitivity": float(ts),
            **sel,
            **compute_threshold_metrics(y_tr, oof_platt, float(sel["threshold"])),
        }

    final_platt = fit_platt_calibrator(oof_raw, y_tr, eps=LOGIT_CLIP_EPS)
    oof_final_platt = predict_platt(final_platt, oof_raw)

    final_prep = RepresentationPreprocessor(desc_mask=desc_mask)
    X_tr_proc = final_prep.fit_transform(X_tr_raw)
    final_est = make_estimator(cfg, fit_override=DEFAULT_RUNTIME_FIT_OVERRIDE)
    final_est.fit(X_tr_proc, y_tr)

    loo_sim = _compute_loo_max_tanimoto(X_tr_ecfp4)
    ad_cutoff_p10 = float(np.percentile(loo_sim, AD_CUTOFF_PERCENTILE))

    oof_df = pd.DataFrame({
        "ltkb_id": tr_lids,
        "g_lock": groups_lock,
        "fold": fold_ids,
        "y_true": y_tr,
        "raw_prob": oof_raw,
        "crossfit_platt_prob": oof_platt,
        "final_platt_prob": oof_final_platt,
        "temporal_train_loo_max_ecfp4_sim": loo_sim,
    })
    oof_df.to_csv(out_dir / "temporal_train_oof_predictions.csv", index=False)

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": actual_sha,
        "architecture": arch,
        "feature_names": feature_names,
        "desc_mask": desc_mask,
        "preprocessor": final_prep,
        "estimator": final_est,
        "platt_calibrator": final_platt,
        "thresholds": {k: float(v["threshold"]) for k, v in thresholds.items()},
        "thresholds_detail": thresholds,
        "ad_cutoff_p10": ad_cutoff_p10,
        "X_train_ecfp4": X_tr_ecfp4,
        "temporal_train_lids": tr_lids,
    }
    bundle_path = out_dir / "temporal_train_model.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_sha = sha256_file(bundle_path)
    (out_dir / "temporal_model_bundle_sha256.txt").write_text(
        f"{bundle_sha}  temporal_train_model.joblib\n", encoding="utf-8"
    )

    meta = {
        "schema_version": SCHEMA_VERSION,
        "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": actual_sha,
        "temporal_train_model_sha256": bundle_sha,
        "n_temporal_train": int(len(tr_lids)),
        "n_features_in": int(X_tr_raw.shape[1]),
        "n_features_out": int(X_tr_proc.shape[1]),
        "n_const_removed": int(final_prep.selector_.const_mask_.sum()),
        "n_dup_removed": int(final_prep.selector_.dup_mask_.sum()),
        "crossfit_platt_all_converged": bool(cf_platt["all_converged"]),
        "final_platt_coef": float(final_platt.coef),
        "final_platt_intercept": float(final_platt.intercept),
        "final_platt_converged": bool(final_platt.converged),
        "oof_auroc_raw": float(roc_auc_score(y_tr, oof_raw)),
        "oof_auroc_crossfit_platt": float(roc_auc_score(y_tr, oof_platt)),
        "oof_brier_crossfit_platt": float(brier_score_loss(y_tr, oof_platt)),
        "ad_cutoff_p10": ad_cutoff_p10,
        "thresholds": thresholds,
    }
    (out_dir / "temporal_model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# =====================================================================
# Phase 3 — One-Time Temporal-Test Evaluation & Cohort Comparison
# =====================================================================


def _plot_step912_diagnostics(
    out_path: Path,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    bins_df: pd.DataFrame,
    thr_s90: float,
    sim: np.ndarray,
    ad_cutoff: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auroc = roc_auc_score(y_true, y_prob)
    axes[0, 0].plot(fpr, tpr, label=f"Temporal Holdout (AUROC={auroc:.4f})", lw=2)
    axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
    m90 = compute_threshold_metrics(y_true, y_prob, thr_s90)
    m50 = compute_threshold_metrics(y_true, y_prob, 0.50)
    axes[0, 0].scatter([1 - m90["specificity"]], [m90["sensitivity"]], color="red", zorder=5, label=f"T90% ({thr_s90:.3f})")
    axes[0, 0].scatter([1 - m50["specificity"]], [m50["sensitivity"]], color="green", zorder=5, label="0.50 ref")
    axes[0, 0].set_title("Temporal-Holdout ROC Curve (n=123)")
    axes[0, 0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0, 0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0, 0].legend(loc="lower right", fontsize=8)

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    axes[0, 1].plot(rec, prec, label=f"Temporal Holdout (AUPRC={auprc:.4f})", lw=2)
    axes[0, 1].axhline(float(y_true.mean()), color="k", linestyle="--", lw=1, label=f"Prevalence={y_true.mean():.3f}")
    axes[0, 1].set_title("Temporal-Holdout Precision-Recall Curve")
    axes[0, 1].set_xlabel("Recall (Sensitivity)")
    axes[0, 1].set_ylabel("Precision")
    axes[0, 1].legend(loc="upper right", fontsize=8)

    valid = bins_df["n"] > 0
    axes[1, 0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    axes[1, 0].plot(
        bins_df.loc[valid, "mean_pred"],
        bins_df.loc[valid, "frac_pos"],
        marker="o",
        lw=2,
        label="Temporal Platt",
    )
    axes[1, 0].set_title("Temporal-Holdout Reliability Diagram (10 bins)")
    axes[1, 0].set_xlabel("Mean Predicted Probability")
    axes[1, 0].set_ylabel("Observed Positive Fraction")
    axes[1, 0].legend(loc="upper left", fontsize=8)

    pred_s90 = (y_prob >= thr_s90).astype(int)
    correct = pred_s90 == y_true
    axes[1, 1].hist(sim[correct], bins=15, alpha=0.6, label=f"Correct@T90% (n={correct.sum()})")
    axes[1, 1].hist(sim[~correct], bins=15, alpha=0.6, label=f"Error@T90% (n={(~correct).sum()})")
    axes[1, 1].axvline(ad_cutoff, color="red", linestyle="--", label=f"AD p10={ad_cutoff:.3f}")
    axes[1, 1].set_title("Nearest-Temporal-Train ECFP4 Similarity")
    axes[1, 1].set_xlabel("Max ECFP4 Tanimoto Similarity to temporal_train (n=661)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_temporal_test(
    out_dir: Path,
    step910_dir: Path,
    step911_dir: Path,
) -> dict[str, Any]:
    """Evaluate the frozen temporal_train model ONCE on all 123 temporal_test drugs."""
    proto_path = out_dir / "frozen_temporal_protocol.json"
    proto_sha_path = out_dir / "frozen_temporal_protocol_manifest_sha256.txt"
    bundle_path = out_dir / "temporal_train_model.joblib"
    bundle_sha_path = out_dir / "temporal_model_bundle_sha256.txt"
    meta_path = out_dir / "temporal_model_metadata.json"
    for p in (proto_path, proto_sha_path, bundle_path, bundle_sha_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Phase 1/2 artifact: {p}")

    if sha256_file(proto_path) != proto_sha_path.read_text(encoding="utf-8").strip().split()[0]:
        raise ValueError("frozen_temporal_protocol.json SHA-256 verification failed")
    if sha256_file(bundle_path) != bundle_sha_path.read_text(encoding="utf-8").strip().split()[0]:
        raise ValueError("temporal_train_model.joblib SHA-256 verification failed")

    rc11 = _verify_step911_intact(step911_dir)
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    bundle = joblib.load(bundle_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    input_hashes_before = {
        "splits.csv": sha256_file(SPLITS_PATH),
        "parents_final.csv": sha256_file(FINAL_PATH),
        "features_rdkit_path.csv": sha256_file(RDKIT_PATH_PATH),
        "frozen_temporal_protocol.json": sha256_file(proto_path),
        "temporal_train_model.joblib": sha256_file(bundle_path),
        "step911/run_config.json": sha256_file(step911_dir / "run_config.json"),
    }

    splits = load_splits()
    te_splits = splits[splits["temporal_role"] == "temporal_test"].copy()
    te_lids = te_splits["ltkb_id"].tolist()
    if te_lids != protocol["temporal_evaluation_cohort"]["temporal_test_ltkb_ids"]:
        raise ValueError("temporal_test ltkb_id list mismatch against frozen protocol")
    if set(te_lids) & set(bundle["temporal_train_lids"]):
        raise AssertionError("Leakage: temporal_test overlaps temporal_train")

    X_te_raw, X_te_ecfp4, _, te_parents = _extract_cohort_ecfp4_desc(
        te_lids, bundle["feature_names"]
    )
    y_te = te_parents["label"].to_numpy(dtype=int)
    if len(y_te) != N_TEMPORAL_TEST or not set(np.unique(y_te)).issubset({0, 1}):
        raise ValueError("Invalid temporal_test labels")

    X_te_proc = bundle["preprocessor"].transform(X_te_raw)
    raw_prob = bundle["estimator"].predict_proba(X_te_proc)[:, 1]
    cal_prob = predict_platt(bundle["platt_calibrator"], raw_prob)
    if not np.isfinite(cal_prob).all() or (cal_prob < 0.0).any() or (cal_prob > 1.0).any():
        raise ValueError("Invalid calibrated probabilities on temporal_test")

    thr_map = bundle["thresholds"]
    thr_s90 = float(thr_map["thr_s90"])
    ad_cutoff = float(bundle["ad_cutoff_p10"])
    nearest_tr_sim = _compute_max_tanimoto(X_te_ecfp4, bundle["X_train_ecfp4"])
    in_ad_p10 = nearest_tr_sim >= ad_cutoff

    auroc = float(roc_auc_score(y_te, cal_prob))
    auroc_raw = float(roc_auc_score(y_te, raw_prob))
    auprc = float(average_precision_score(y_te, cal_prob))
    brier = float(brier_score_loss(y_te, cal_prob))
    p_clip = np.clip(cal_prob, LOGLOSS_CLIP_EPS, 1.0 - LOGLOSS_CLIP_EPS)
    ll = float(log_loss(y_te, p_clip, labels=[0, 1]))
    ece, bins_list = compute_ece_and_bins(y_te, cal_prob, n_bins=ECE_N_BINS)
    bins_df = pd.DataFrame(bins_list)
    intercept, slope = compute_calibration_slope_intercept(y_te, cal_prob)
    boot = bootstrap_locked_metrics(y_te, cal_prob, thr_s90=thr_s90)

    metrics_rows = []
    for m_name, point_val, boot_key in [
        ("auroc", auroc, "auroc"),
        ("auprc", auprc, "auprc"),
        ("brier", brier, "brier"),
        ("logloss", ll, "logloss"),
        ("ece_10", ece, "ece"),
    ]:
        metrics_rows.append({
            "metric": m_name,
            "point_estimate": point_val,
            "boot_mean": boot[boot_key]["boot_mean"],
            "boot_sd": boot[boot_key]["boot_sd"],
            "ci95_low": boot[boot_key]["ci_low"],
            "ci95_high": boot[boot_key]["ci_high"],
        })
    metrics_rows.extend([
        {"metric": "auroc_raw", "point_estimate": auroc_raw, "boot_mean": np.nan, "boot_sd": np.nan, "ci95_low": np.nan, "ci95_high": np.nan},
        {"metric": "calibration_slope", "point_estimate": float(slope), "boot_mean": np.nan, "boot_sd": np.nan, "ci95_low": np.nan, "ci95_high": np.nan},
        {"metric": "calibration_intercept", "point_estimate": float(intercept), "boot_mean": np.nan, "boot_sd": np.nan, "ci95_low": np.nan, "ci95_high": np.nan},
    ])
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / "temporal_test_metrics.csv", index=False)
    bins_df.to_csv(out_dir / "temporal_test_reliability_bins.csv", index=False)

    op_rows = []
    for key in ["thr_s90", "thr_050", "thr_s85", "thr_s95", "thr_s98"]:
        tval = float(thr_map[key])
        m = compute_threshold_metrics(y_te, cal_prob, tval)
        y_pred = (cal_prob >= tval).astype(int)
        row = {
            "operating_point": key,
            "frozen_temporal_train_threshold": tval,
            **m,
            "precision": float(precision_score(y_te, y_pred, zero_division=0)),
            "f1": float(f1_score(y_te, y_pred, zero_division=0)),
            "accuracy": float(accuracy_score(y_te, y_pred)),
        }
        if key in ("thr_s90", "thr_050"):
            suf = "s90" if key == "thr_s90" else "050"
            row["sens_ci95_low"] = boot[f"sens_{suf}"]["ci_low"]
            row["sens_ci95_high"] = boot[f"sens_{suf}"]["ci_high"]
            row["spec_ci95_low"] = boot[f"spec_{suf}"]["ci_low"]
            row["spec_ci95_high"] = boot[f"spec_{suf}"]["ci_high"]
            row["mcc_ci95_low"] = boot[f"mcc_{suf}"]["ci_low"]
            row["mcc_ci95_high"] = boot[f"mcc_{suf}"]["ci_high"]
        else:
            row["sens_ci95_low"] = np.nan
            row["sens_ci95_high"] = np.nan
            row["spec_ci95_low"] = np.nan
            row["spec_ci95_high"] = np.nan
            row["mcc_ci95_low"] = np.nan
            row["mcc_ci95_high"] = np.nan
        op_rows.append(row)
    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(out_dir / "temporal_test_operating_points.csv", index=False)

    pred_s90 = (cal_prob >= thr_s90).astype(int)
    pred_050 = (cal_prob >= 0.50).astype(int)
    cluster_sizes = splits["g_cluster"].value_counts().to_dict()
    is_singleton = te_splits["g_cluster"].map(lambda c: cluster_sizes.get(c, 1) == 1).to_numpy()
    in_step911_locked = (te_splits["role"] == "locked_test").to_numpy()

    pred_df = pd.DataFrame({
        "ltkb_id": te_lids,
        "drug_name": te_parents["drug_name"].tolist(),
        "step911_role": te_splits["role"].tolist(),
        "previously_in_step911_locked_test": in_step911_locked,
        "y_true": y_te,
        "raw_prob": raw_prob,
        "cal_prob": cal_prob,
        "pred_s90": pred_s90,
        "pred_050": pred_050,
        "err_s90": (pred_s90 != y_te).astype(int),
        "err_050": (pred_050 != y_te).astype(int),
        "nearest_temporal_train_ecfp4_sim": nearest_tr_sim,
        "in_ad_p10": in_ad_p10,
        "diagnostic_agent": te_parents["diagnostic_agent"].astype(bool).to_numpy(),
        "cluster_singleton": is_singleton,
        "g_cluster": te_splits["g_cluster"].to_numpy(),
        "g_scaffold": te_splits["g_scaffold"].to_numpy(),
    })
    pred_df.to_csv(out_dir / "temporal_test_predictions.csv", index=False)

    # AD summary
    ad_rows = []
    ad_strata = [
        ("in_ad_p10_true", in_ad_p10),
        ("in_ad_p10_false", ~in_ad_p10),
        ("sim_[0.00,0.25)", nearest_tr_sim < 0.25),
        ("sim_[0.25,0.40)", (nearest_tr_sim >= 0.25) & (nearest_tr_sim < 0.40)),
        ("sim_[0.40,0.60)", (nearest_tr_sim >= 0.40) & (nearest_tr_sim < 0.60)),
        ("sim_[0.60,1.00]", nearest_tr_sim >= 0.60),
    ]
    for name, mask in ad_strata:
        n_s = int(mask.sum())
        if n_s == 0:
            ad_rows.append({
                "stratum": name, "n_drugs": 0, "coverage": 0.0, "mean_sim": np.nan,
                "auroc": np.nan, "err_s90": np.nan, "sens_s90": np.nan, "spec_s90": np.nan,
            })
            continue
        ys = y_te[mask]
        ps = cal_prob[mask]
        auroc_s = float(roc_auc_score(ys, ps)) if len(np.unique(ys)) == 2 else np.nan
        pos_m = ys == 1
        neg_m = ys == 0
        ad_rows.append({
            "stratum": name,
            "n_drugs": n_s,
            "coverage": float(n_s / len(y_te)),
            "mean_sim": float(nearest_tr_sim[mask].mean()),
            "auroc": auroc_s,
            "err_s90": float((pred_s90[mask] != ys).mean()),
            "sens_s90": float((pred_s90[mask][pos_m] == 1).mean()) if pos_m.any() else np.nan,
            "spec_s90": float((pred_s90[mask][neg_m] == 0).mean()) if neg_m.any() else np.nan,
        })
    ad_df = pd.DataFrame(ad_rows)
    ad_df.to_csv(out_dir / "temporal_test_ad_summary.csv", index=False)

    # Subgroups
    sub_rows = []
    for stype, col in [
        ("previously_in_step911_locked_test", "previously_in_step911_locked_test"),
        ("diagnostic_agent", "diagnostic_agent"),
        ("cluster_singleton", "cluster_singleton"),
    ]:
        for val in [False, True]:
            mask = pred_df[col].to_numpy() == val
            n_s = int(mask.sum())
            ys = y_te[mask]
            ps = cal_prob[mask]
            auroc_s = float(roc_auc_score(ys, ps)) if n_s > 0 and len(np.unique(ys)) == 2 else np.nan
            sub_rows.append({
                "subgroup_type": stype,
                "value": bool(val),
                "n_drugs": n_s,
                "pos_rate": float(ys.mean()) if n_s > 0 else np.nan,
                "mean_sim": float(nearest_tr_sim[mask].mean()) if n_s > 0 else np.nan,
                "auroc": auroc_s,
                "err_s90": float((pred_s90[mask] != ys).mean()) if n_s > 0 else np.nan,
                "err_050": float((pred_050[mask] != ys).mean()) if n_s > 0 else np.nan,
            })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(out_dir / "temporal_test_subgroup_errors.csv", index=False)

    # Cohort comparison table (Step 9.11 Dev OOF, Step 9.11 Locked Test, Step 9.12 Temporal Holdout)
    oof11 = pd.read_csv(step911_dir / "dev_oof_calibration_predictions.csv")
    meta11 = json.loads((step911_dir / "final_model_metadata.json").read_text(encoding="utf-8"))
    thr11_s90 = float(meta11["thresholds"]["thr_s90"]["threshold"])
    y11_dev = oof11["y_true"].to_numpy(dtype=int)
    p11_dev = oof11["crossfit_platt_prob"].to_numpy(dtype=float)
    m11_dev = compute_threshold_metrics(y11_dev, p11_dev, thr11_s90)
    ece11_dev, _ = compute_ece_and_bins(y11_dev, p11_dev, n_bins=ECE_N_BINS)
    ll11_dev = float(log_loss(y11_dev, np.clip(p11_dev, LOGLOSS_CLIP_EPS, 1.0 - LOGLOSS_CLIP_EPS), labels=[0, 1]))

    m11_lock = pd.read_csv(step911_dir / "locked_test_metrics.csv").set_index("metric")["point_estimate"].to_dict()
    op11_lock = pd.read_csv(step911_dir / "locked_test_operating_points.csv").set_index("operating_point").loc["thr_s90"].to_dict()
    op12_s90 = op_df.set_index("operating_point").loc["thr_s90"].to_dict()

    comp_rows = [
        ("AUROC", float(roc_auc_score(y11_dev, p11_dev)), float(m11_lock["auroc"]), auroc),
        ("AUPRC", float(average_precision_score(y11_dev, p11_dev)), float(m11_lock["auprc"]), auprc),
        ("Brier", float(brier_score_loss(y11_dev, p11_dev)), float(m11_lock["brier"]), brier),
        ("LogLoss", ll11_dev, float(m11_lock["logloss"]), ll),
        ("ECE", float(ece11_dev), float(m11_lock["ece_10"]), float(ece)),
        ("Sensitivity@T90%", float(m11_dev["sensitivity"]), float(op11_lock["sensitivity"]), float(op12_s90["sensitivity"])),
        ("Specificity@T90%", float(m11_dev["specificity"]), float(op11_lock["specificity"]), float(op12_s90["specificity"])),
        ("Precision@T90%", float(m11_dev["precision"]), float(op11_lock["precision"]), float(op12_s90["precision"])),
        ("F1@T90%", float(m11_dev["f1"]), float(op11_lock["f1"]), float(op12_s90["f1"])),
        ("MCC@T90%", float(m11_dev["mcc"]), float(op11_lock["mcc"]), float(op12_s90["mcc"])),
        ("Balanced_Accuracy@T90%", float(m11_dev["balanced_accuracy"]), float(op11_lock["balanced_accuracy"]), float(op12_s90["balanced_accuracy"])),
        ("Accuracy@T90%", float(m11_dev["accuracy"]), float(op11_lock["accuracy"]), float(op12_s90["accuracy"])),
    ]
    comp_df = pd.DataFrame(comp_rows, columns=[
        "metric",
        "step911_dev_oof_n628",
        "step911_locked_test_n156",
        "step912_temporal_holdout_n123",
    ])
    comp_df.to_csv(out_dir / "cohort_comparison.csv", index=False)

    _plot_step912_diagnostics(
        out_dir / "step912_diagnostics.png",
        y_te,
        cal_prob,
        bins_df,
        thr_s90=thr_s90,
        sim=nearest_tr_sim,
        ad_cutoff=ad_cutoff,
    )

    fn_df = pred_df[(pred_df["y_true"] == 1) & (pred_df["pred_s90"] == 0)].sort_values("cal_prob")
    fp_df = pred_df[(pred_df["y_true"] == 0) & (pred_df["pred_s90"] == 1)].sort_values("cal_prob", ascending=False)

    report_lines = [
        "# Step 9.12 — Independent Temporal / New-Drug Evaluation Report",
        "",
        f"- **Start Git commit:** `{protocol['source_commit']}`",
        f"- **Frozen temporal protocol SHA-256:** `{meta['protocol_sha256']}`",
        f"- **Temporal-train bundle SHA-256:** `{meta['temporal_train_model_sha256']}`",
        f"- **Architecture (frozen from Step 9.11):** `ecfp4_desc + et (ET_0)`",
        f"- **Temporal training cohort:** `n = {N_TEMPORAL_TRAIN}` (`{protocol['temporal_training_cohort']['n_pos']}` pos, `{protocol['temporal_training_cohort']['n_neg']}` neg, pos rate `{protocol['temporal_training_cohort']['pos_rate']:.4f}`)",
        f"- **Temporal evaluation cohort:** `n = {N_TEMPORAL_TEST}` (`{int((y_te == 1).sum())}` pos, `{int((y_te == 0).sum())}` neg, pos rate `{y_te.mean():.4f}`)",
        "- **Overlap disclosure:** `29` of `123` temporal-test drugs were previously evaluated in Step 9.11 `locked_test` (`n=156`), and `94` were in Step 9.11 `dev` (hence Step 9.11 fitted weights were NOT reused). Zero temporal-test drugs entered `temporal_train` (`n=661`), calibration, threshold selection, or AD cutoff fitting.",
        "",
        "## 1. Temporal-Train Calibration & Frozen Operating Thresholds (`n = 661`, `cv_temporal_s42` 5-fold `g_lock` OOF)",
        "",
        f"- **OOF AUROC:** raw `{meta['oof_auroc_raw']:.4f}`, cross-fit Platt `{meta['oof_auroc_crossfit_platt']:.4f}`, Brier `{meta['oof_brier_crossfit_platt']:.4f}`",
        f"- **Final temporal-train Platt calibrator:** `coef={meta['final_platt_coef']:.4f}`, `intercept={meta['final_platt_intercept']:.4f}`, `converged={meta['final_platt_converged']}`",
        f"- **Frozen temporal-train AD cutoff (`p10` LOO ECFP4 Tanimoto):** `{ad_cutoff:.4f}`",
        f"- **Frozen primary `T90%` threshold:** `{thr_s90:.4f}` (temporal-train OOF Sens `{meta['thresholds']['thr_s90']['sensitivity']:.4f}`, Spec `{meta['thresholds']['thr_s90']['specificity']:.4f}`)",
        "",
        "## 2. Temporal-Holdout Discrimination & Calibration (`n = 123`)",
        "",
        "| Metric | Point Estimate | Bootstrap Mean ± SD | 95% CI |",
        "|---|---:|---:|---:|",
        f"| AUROC | {auroc:.4f} | {boot['auroc']['boot_mean']:.4f} ± {boot['auroc']['boot_sd']:.4f} | [{boot['auroc']['ci_low']:.4f}, {boot['auroc']['ci_high']:.4f}] |",
        f"| AUPRC (prev {y_te.mean():.3f}) | {auprc:.4f} | {boot['auprc']['boot_mean']:.4f} ± {boot['auprc']['boot_sd']:.4f} | [{boot['auprc']['ci_low']:.4f}, {boot['auprc']['ci_high']:.4f}] |",
        f"| Brier | {brier:.4f} | {boot['brier']['boot_mean']:.4f} ± {boot['brier']['boot_sd']:.4f} | [{boot['brier']['ci_low']:.4f}, {boot['brier']['ci_high']:.4f}] |",
        f"| LogLoss | {ll:.4f} | {boot['logloss']['boot_mean']:.4f} ± {boot['logloss']['boot_sd']:.4f} | [{boot['logloss']['ci_low']:.4f}, {boot['logloss']['ci_high']:.4f}] |",
        f"| ECE (10 bins) | {ece:.4f} | {boot['ece']['boot_mean']:.4f} ± {boot['ece']['boot_sd']:.4f} | [{boot['ece']['ci_low']:.4f}, {boot['ece']['ci_high']:.4f}] |",
        f"| Calibration Slope / Intercept | {slope:.4f} / {intercept:.4f} | — | — |",
        "",
        "## 3. Temporal-Holdout Operating Points (Frozen Temporal-Train Thresholds)",
        "",
        "| Operating Point | Threshold | TP | FP | TN | FN | Sens | Spec | Prec | F1 | MCC | BalAcc | Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in op_df.iterrows():
        report_lines.append(
            f"| {r['operating_point']} | {r['frozen_temporal_train_threshold']:.4f} | {int(r['tp'])} | {int(r['fp'])} | {int(r['tn'])} | {int(r['fn'])} | "
            f"{r['sensitivity']:.4f} | {r['specificity']:.4f} | {r['precision']:.4f} | {r['f1']:.4f} | {r['mcc']:.4f} | {r['balanced_accuracy']:.4f} | {r['accuracy']:.4f} |"
        )

    report_lines.extend([
        "",
        "## 4. Applicability Domain & Subgroup Summary (`n = 123`)",
        "",
        "| AD Stratum | N | Coverage | Mean Sim | AUROC | Err@T90% | Sens@T90% | Spec@T90% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in ad_df.iterrows():
        au_str = f"{r['auroc']:.4f}" if pd.notna(r["auroc"]) else "nan"
        se_str = f"{r['sens_s90']:.4f}" if pd.notna(r["sens_s90"]) else "nan"
        sp_str = f"{r['spec_s90']:.4f}" if pd.notna(r["spec_s90"]) else "nan"
        er_str = f"{r['err_s90']:.4f}" if pd.notna(r["err_s90"]) else "nan"
        ms_str = f"{r['mean_sim']:.3f}" if pd.notna(r["mean_sim"]) else "nan"
        report_lines.append(
            f"| {r['stratum']} | {int(r['n_drugs'])} | {100*r['coverage']:.1f}% | {ms_str} | {au_str} | {er_str} | {se_str} | {sp_str} |"
        )

    report_lines.extend([
        "",
        "## 5. Development vs Locked-Test vs Temporal-Holdout Comparison",
        "",
        "Note: Step 9.11 (`dev` n=628 -> `locked_test` n=156) and Step 9.12 (`temporal_train` n=661 -> `temporal_test` n=123) are distinct fitted models using the same frozen architecture.",
        "",
        "| Metric | Step 9.11 Dev OOF (n=628) | Step 9.11 Locked Test (n=156) | Step 9.12 Temporal Holdout (n=123) |",
        "|---|---:|---:|---:|",
    ])
    for _, r in comp_df.iterrows():
        report_lines.append(
            f"| {r['metric']} | {r['step911_dev_oof_n628']:.4f} | {r['step911_locked_test_n156']:.4f} | {r['step912_temporal_holdout_n123']:.4f} |"
        )

    report_lines.extend([
        "",
        f"- **Temporal errors at `T90%` (`{thr_s90:.4f}`):** `FN = {len(fn_df)}`, `FP = {len(fp_df)}`",
        f"- **Top False Negatives (y=1, pred=0):** {', '.join(fn_df['drug_name'].head(5).tolist()) if len(fn_df) else 'None'}",
        f"- **Top False Positives (y=0, pred=1):** {', '.join(fp_df['drug_name'].head(5).tolist()) if len(fp_df) else 'None'}",
    ])
    (out_dir / "step912_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    input_hashes_after = {
        "splits.csv": sha256_file(SPLITS_PATH),
        "parents_final.csv": sha256_file(FINAL_PATH),
        "features_rdkit_path.csv": sha256_file(RDKIT_PATH_PATH),
        "frozen_temporal_protocol.json": sha256_file(proto_path),
        "temporal_train_model.joblib": sha256_file(bundle_path),
        "step911/run_config.json": sha256_file(step911_dir / "run_config.json"),
    }
    if input_hashes_before != input_hashes_after:
        raise RuntimeError("Input or Step 9.11 artifact hash changed during temporal evaluation!")

    output_files = [
        "frozen_temporal_protocol.json",
        "frozen_temporal_protocol.md",
        "frozen_temporal_protocol_manifest_sha256.txt",
        "temporal_train_oof_predictions.csv",
        "temporal_train_model.joblib",
        "temporal_model_bundle_sha256.txt",
        "temporal_model_metadata.json",
        "temporal_test_predictions.csv",
        "temporal_test_metrics.csv",
        "temporal_test_operating_points.csv",
        "temporal_test_reliability_bins.csv",
        "temporal_test_ad_summary.csv",
        "temporal_test_subgroup_errors.csv",
        "cohort_comparison.csv",
        "step912_diagnostics.png",
        "step912_report.md",
    ]
    run_config = {
        "step": "9.12",
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": protocol["source_commit"],
        "input_hashes_before": input_hashes_before,
        "input_hashes_after": input_hashes_after,
        "output_sha256": {f: sha256_file(out_dir / f) for f in output_files},
        "temporal_test_summary": {
            "n_train": N_TEMPORAL_TRAIN,
            "n_test": N_TEMPORAL_TEST,
            "pos_rate_test": float(y_te.mean()),
            "auroc": auroc,
            "auroc_ci95": [boot["auroc"]["ci_low"], boot["auroc"]["ci_high"]],
            "auprc": auprc,
            "auprc_ci95": [boot["auprc"]["ci_low"], boot["auprc"]["ci_high"]],
            "brier": brier,
            "logloss": ll,
            "ece_10": float(ece),
            "thr_s90": thr_s90,
            "sens_s90": float(op12_s90["sensitivity"]),
            "spec_s90": float(op12_s90["specificity"]),
            "mcc_s90": float(op12_s90["mcc"]),
            "ad_cutoff_p10": ad_cutoff,
        },
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    return run_config
