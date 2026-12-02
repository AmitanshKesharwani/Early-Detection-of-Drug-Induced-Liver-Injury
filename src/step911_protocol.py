"""
src/step911_protocol.py
=======================
Step 9.11 — Protocol Freeze, Final Development Model, and Locked-Test Evaluation.

Strict three-phase isolation:
1. Phase 1 (`freeze_protocol`): Uses development data (n = 628) and Step 9.9/9.10
   artifacts ONLY to select the final candidate pipeline, document the 4-layer
   prediction provenance, and freeze `frozen_protocol.json` + SHA-256.
2. Phase 2 (`fit_final_dev_model`): Verifies the frozen protocol SHA-256, runs
   5-fold g_lock StratifiedGroupKFold (seed=42) on dev (n = 628) to obtain
   unbiased OOF raw probabilities, cross-fits Platt calibration to select
   frozen sensitivity thresholds (primary 90% sensitivity), fits the final
   Platt calibrator on the 628 dev OOF scores, fits the final preprocessor +
   estimator on all 628 dev drugs, computes the training-only 10th-percentile
   ECFP4 Tanimoto AD cutoff, and serializes the complete bundle.
3. Phase 3 (`evaluate_locked_test`): Verifies frozen protocol and final bundle
   SHA-256 digests, extracts features ONLY for `role == "locked_test"` (n = 156)
   from `parents_final.csv` (`smiles_model`), evaluates the frozen bundle ONCE
   without any tuning or adjustment, and records bootstrap 95% CIs, operating-
   point metrics, calibration diagnostics, AD coverage, and subgroup errors.

Temporal holdout (n = 123) and ambiguous drugs (n = 306) are NEVER accessed.
"""

from __future__ import annotations

import hashlib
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
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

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
from pipeline_data import (
    FINAL_PATH,
    N_DEV,
    RDKIT_PATH_PATH,
    SPLITS_PATH,
    VALID_SCHEMES,
    VALID_SEEDS,
    load_dev_lids,
    load_labels,
    load_splits,
)
from step99_features import (
    DESCRIPTOR_NAMES,
    REPRESENTATION_ORDER,
    RepresentationPreprocessor,
)
ECFP4_BITS = 2048
from step99_runner import (
    FAMILY_ORDER,
    STEP99_CONFIGS,
    get_candidate_configs,
    make_estimator,
)
from step910_utils import (
    FAM_RANK,
    PRIMARY_TARGET_SENS,
    REP_RANK,
    TARGET_SENSITIVITIES,
    compute_threshold_metrics,
    cross_fit_platt,
    select_threshold_for_sensitivity,
    validate_step99_reuse,
)

SCHEMA_VERSION = "9.11.0"
EXPECTED_START_COMMIT = "7d26c77435523de40fdcb636dd7a0244f1a2d7a7"
N_LOCKED_TEST = 156
FINAL_DEV_CV_SEED = 42
FINAL_DEV_CV_N_SPLITS = 5
FINAL_DEV_GROUP_COL = "g_lock"
AD_CUTOFF_PERCENTILE = 10.0
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42
BOOTSTRAP_ALPHA = 0.05

DEFAULT_RUNTIME_FIT_OVERRIDE: dict[str, dict[str, Any]] = {
    "rf": {"n_jobs": 1},
    "et": {"n_jobs": 1},
    "lgbm": {"n_jobs": 4},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_versions() -> dict[str, str]:
    import lightgbm
    import rdkit
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "rdkit": rdkit.__version__,
        "joblib": joblib.__version__,
    }


def _cfg_map() -> dict[tuple[str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rep in REPRESENTATION_ORDER:
        for c in get_candidate_configs():
            out[(rep, c["family"], c["config_id"])] = {**c, "representation": rep}
    return out


def select_final_dev_candidate(inner_df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Select the single final candidate across all 36 candidates using all 75 dev outer folds.

    Ranking criterion: highest grand mean inner-fold AUROC across all 75 outer folds
    (3 schemes x 5 seeds x 5 outer folds). Deterministic tie-break: lowest
    `(rep_rank, fam_rank, config_index)`.
    """
    agg = (
        inner_df.groupby(["representation", "family", "config_id"], as_index=False)
        .agg(
            n_outer_folds=("mean_inner_fold_auroc", "count"),
            grand_mean_inner_auroc=("mean_inner_fold_auroc", "mean"),
            grand_sd_inner_auroc=("mean_inner_fold_auroc", "std"),
            grand_mean_pooled_auroc=("inner_pooled_auroc", "mean"),
        )
    )
    by_scheme = (
        inner_df.groupby(["representation", "family", "config_id", "scheme"])["mean_inner_fold_auroc"]
        .mean()
        .unstack("scheme")
        .reset_index()
    )
    ranked = agg.merge(by_scheme, on=["representation", "family", "config_id"], how="left")
    cmap = _cfg_map()
    ranked["rep_rank"] = ranked["representation"].map(REP_RANK)
    ranked["fam_rank"] = ranked["family"].map(FAM_RANK)
    ranked["config_index"] = ranked.apply(
        lambda r: int(cmap[(r["representation"], r["family"], r["config_id"])]["config_index"]),
        axis=1,
    )
    ranked = ranked.sort_values(
        by=["grand_mean_inner_auroc", "rep_rank", "fam_rank", "config_index"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)

    top = ranked.iloc[0]
    cfg = dict(cmap[(str(top["representation"]), str(top["family"]), str(top["config_id"]))])
    cfg["grand_mean_inner_auroc"] = float(top["grand_mean_inner_auroc"])
    cfg["grand_sd_inner_auroc"] = float(top["grand_sd_inner_auroc"])
    cfg["cv_random_inner_auroc"] = float(top["cv_random"])
    cfg["cv_scaffold_inner_auroc"] = float(top["cv_scaffold"])
    cfg["cv_cluster_inner_auroc"] = float(top["cv_cluster"])
    return cfg, ranked


def _validate_step910_artifacts(step910_dir: Path, input_hashes: dict[str, str]) -> dict[str, Any]:
    rc_path = step910_dir / "run_config.json"
    sel_path = step910_dir / "selected_pipelines.csv"
    if not rc_path.exists() or not sel_path.exists():
        raise FileNotFoundError("Required Step 9.10 artifacts missing")
    rc = json.loads(rc_path.read_text(encoding="utf-8"))
    if rc.get("step") != "9.10" or rc.get("status") != "complete":
        raise ValueError("Step 9.10 run_config.json is not complete")
    if sha256_file(sel_path) != rc["output_sha256"]["selected_pipelines.csv"]:
        raise ValueError("Step 9.10 selected_pipelines.csv SHA-256 mismatch")
    for k in ("splits.csv", "parents_final.csv", "features_rdkit_path.csv"):
        if rc["input_sha256"].get(k) != input_hashes.get(k):
            raise ValueError(f"Step 9.10 input_sha256 mismatch for {k}")
    return rc


def _load_dev_ecfp4_and_rep(
    step99_dir: Path,
    dev_lids: list[str],
    rep_name: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    feat_dir = step99_dir / "features"
    rep_path = feat_dir / f"rep_{rep_name}.csv"
    ecfp4_path = feat_dir / "rep_ecfp4.csv"
    rep_df = pd.read_csv(rep_path).set_index("ltkb_id").loc[dev_lids]
    ecfp4_df = pd.read_csv(ecfp4_path).set_index("ltkb_id").loc[dev_lids]
    return rep_df, ecfp4_df.to_numpy(dtype=np.float64)


def _compute_max_tanimoto(query_bits: np.ndarray, ref_bits: np.ndarray) -> np.ndarray:
    """Exact binary Tanimoto similarity between each query row and nearest ref row."""
    q = (query_bits > 0).astype(np.float64)
    r = (ref_bits > 0).astype(np.float64)
    inter = q @ r.T
    q_sum = q.sum(axis=1, keepdims=True)
    r_sum = r.sum(axis=1, keepdims=True).T
    denom = q_sum + r_sum - inter
    sim = np.where(denom > 0, inter / denom, 0.0)
    return np.max(sim, axis=1)


def _compute_loo_max_tanimoto(bits: np.ndarray) -> np.ndarray:
    b = (bits > 0).astype(np.float64)
    inter = b @ b.T
    s = b.sum(axis=1, keepdims=True)
    denom = s + s.T - inter
    sim = np.where(denom > 0, inter / denom, 0.0)
    np.fill_diagonal(sim, -1.0)
    return np.max(sim, axis=1)


# =====================================================================
# Phase 1 — Freeze Protocol (Development Data Only)
# =====================================================================


def freeze_protocol(
    out_dir: Path,
    step99_dir: Path,
    step910_dir: Path,
    source_commit: str = EXPECTED_START_COMMIT,
) -> dict[str, Any]:
    """Select final candidate on dev-only artifacts and freeze the protocol BEFORE locked-test access."""
    out_dir.mkdir(parents=True, exist_ok=True)
    input_hashes = {
        "splits.csv": sha256_file(SPLITS_PATH),
        "parents_final.csv": sha256_file(FINAL_PATH),
        "features_rdkit_path.csv": sha256_file(RDKIT_PATH_PATH),
    }

    inner_df, rc99 = validate_step99_reuse(step99_dir, input_hashes)
    rc910 = _validate_step910_artifacts(step910_dir, input_hashes)

    # Load ONLY dev IDs and labels; never inspect locked_test or ambiguous rows here.
    dev_lids = load_dev_lids()
    if len(dev_lids) != N_DEV:
        raise ValueError(f"Expected {N_DEV} dev drugs, got {len(dev_lids)}")
    y_dev = load_labels(dev_lids)
    n_pos = int((y_dev == 1).sum())
    n_neg = int((y_dev == 0).sum())

    winner_cfg, ranked_df = select_final_dev_candidate(inner_df)
    ranked_df.to_csv(out_dir / "candidate_ranking_dev.csv", index=False)

    # Record Step 9.10 outer-fold win counts for transparency (never used as selection rule)
    sel910 = pd.read_csv(step910_dir / "selected_pipelines.csv")
    win_counts = (
        sel910.groupby(["winner_representation", "winner_family", "winner_config_id"])
        .size()
        .reset_index(name="outer_fold_wins_of_75")
        .sort_values("outer_fold_wins_of_75", ascending=False)
    )

    rep_name = winner_cfg["representation"]
    rep_df, _ = _load_dev_ecfp4_and_rep(step99_dir, dev_lids, rep_name)
    feature_columns = list(rep_df.columns)

    protocol: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen_pre_locked_test",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "development_cohort": {
            "n_dev": int(len(dev_lids)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_rate": float(n_pos / len(dev_lids)),
            "dev_ltkb_ids": dev_lids,
        },
        "protected_cohort_boundaries": {
            "locked_test_expected_n": N_LOCKED_TEST,
            "locked_test_accessed_during_freeze": False,
            "temporal_holdout_expected_n": 123,
            "temporal_holdout_untouched": True,
            "ambiguous_expected_n": 306,
            "ambiguous_untouched": True,
        },
        "candidate_universe": {
            "n_candidates": 36,
            "representations": list(REPRESENTATION_ORDER),
            "families": list(FAMILY_ORDER),
            "configs": STEP99_CONFIGS,
            "selection_criterion": "grand_mean_inner_fold_auroc across all 75 dev outer folds (step99/inner_config_scores.csv)",
            "tie_breaking": "lowest (rep_rank, family_rank, config_index)",
        },
        "selected_final_candidate": {
            "representation": winner_cfg["representation"],
            "family": winner_cfg["family"],
            "config_id": winner_cfg["config_id"],
            "config_index": int(winner_cfg["config_index"]),
            "params": winner_cfg["params"],
            "runtime_fit_override": DEFAULT_RUNTIME_FIT_OVERRIDE,
            "grand_mean_inner_auroc": winner_cfg["grand_mean_inner_auroc"],
            "grand_sd_inner_auroc": winner_cfg["grand_sd_inner_auroc"],
            "scheme_inner_auroc": {
                "cv_random": winner_cfg["cv_random_inner_auroc"],
                "cv_scaffold": winner_cfg["cv_scaffold_inner_auroc"],
                "cv_cluster": winner_cfg["cv_cluster_inner_auroc"],
            },
            "step910_outer_fold_wins_top3": win_counts.head(3).to_dict(orient="records"),
        },
        "feature_and_preprocessing_spec": {
            "smiles_column": "smiles_model",
            "representation": rep_name,
            "n_raw_features": int(len(feature_columns)),
            "ecfp4_bits": int(ECFP4_BITS),
            "ecfp4_radius": 2,
            "ecfp4_chirality": False,
            "n_rdkit_descriptors": int(len(DESCRIPTOR_NAMES)),
            "preprocessing": "RepresentationPreprocessor (fold-local median imputation on descriptors only + TrainFitColumnSelector removing constant and duplicate columns; binary fingerprint bits unscaled)",
            "feature_columns": feature_columns,
        },
        "prediction_provenance_and_calibration_protocol": {
            "layer_1_candidate_selection": (
                "Step 9.9 inner_config_scores.csv (13,500 inner fits across 3 schemes x 5 seeds x 5 outer x 5 inner folds) "
                "selects the single global architecture (ecfp4_desc + et + ET_0) without using outer-validation labels."
            ),
            "layer_2_calibration_and_threshold_oof": (
                "Fresh 5-fold StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) grouped by g_lock on all 628 dev drugs "
                "fits fold-local RepresentationPreprocessor + ET_0 to generate 628 out-of-fold raw probabilities (dev_oof_raw). "
                "Cross-fitted Platt calibration (cross_fit_platt, logit clip eps=1e-6) maps dev_oof_raw -> dev_oof_platt without self-fit bias."
            ),
            "layer_3_threshold_selection": (
                "Frozen thresholds derived strictly from (y_dev, dev_oof_platt): primary target sensitivity >= 0.90 maximizing specificity "
                "(tie-break highest threshold); secondary targets 0.85, 0.95, 0.98; reference 0.50."
            ),
            "layer_4_final_model_and_calibrator": (
                "Final Platt calibrator fitted once on (dev_oof_raw, y_dev, n=628). Final RepresentationPreprocessor + ET_0 fitted once on "
                "all 628 dev drugs. Applicability domain cutoff = 10th percentile of dev LOO max ECFP4 Tanimoto similarity."
            ),
            "why_not_step910_inner_or_outer_oof": (
                "Step 9.10 inner_oof_predictions.csv contains 75 overlapping ~502-drug outer-training subsets from mixed winning models, "
                "and predictions_outer.csv reflects a selection-aware mixture across 36 candidates. Re-running 5-fold g_lock OOF on all 628 dev drugs "
                "for the single frozen ET_0 model yields leakage-free, architecture-matched OOF scores for final calibration and threshold derivation."
            ),
        },
        "evaluation_protocol": {
            "primary_operating_target_sensitivity": PRIMARY_TARGET_SENS,
            "secondary_target_sensitivities": [0.85, 0.95, 0.98],
            "reference_threshold": 0.50,
            "bootstrap_replicates": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_ci_level": 1.0 - BOOTSTRAP_ALPHA,
            "ece_n_bins": ECE_N_BINS,
            "ad_cutoff_percentile": AD_CUTOFF_PERCENTILE,
        },
        "input_hashes": {
            **input_hashes,
            "step99/inner_config_scores.csv": rc99["output_sha256"]["inner_config_scores.csv"],
            "step99/run_config.json": sha256_file(step99_dir / "run_config.json"),
            "step910/selected_pipelines.csv": rc910["output_sha256"]["selected_pipelines.csv"],
            "step910/run_config.json": sha256_file(step910_dir / "run_config.json"),
        },
        "software_versions": collect_versions(),
        "random_seeds": {
            "dev_calibration_cv_seed": FINAL_DEV_CV_SEED,
            "estimator_random_state": int(winner_cfg["params"].get("random_state", 42)),
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
    }

    proto_path = out_dir / "frozen_protocol.json"
    proto_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    proto_sha = sha256_file(proto_path)
    (out_dir / "frozen_protocol_manifest_sha256.txt").write_text(
        f"{proto_sha}  frozen_protocol.json\n", encoding="utf-8"
    )

    md_lines = [
        "# Step 9.11 — Frozen Modelling & Evaluation Protocol",
        "",
        f"- **Schema version:** `{SCHEMA_VERSION}`",
        f"- **Source commit:** `{source_commit}`",
        f"- **Protocol JSON SHA-256:** `{proto_sha}`",
        f"- **Development cohort:** `n = {len(dev_lids)}` (`{n_pos}` pos, `{n_neg}` neg, rate `{n_pos / len(dev_lids):.4f}`)",
        "- **Protected boundaries:** Locked test (`n = 156`) NOT accessed during freeze; temporal holdout (`n = 123`) and ambiguous (`n = 306`) remain untouched.",
        "",
        "## 1. Selected Final Candidate (Dev-Only Inner-CV Criterion)",
        "",
        f"- **Selected pipeline:** `{winner_cfg['representation']} + {winner_cfg['family']} ({winner_cfg['config_id']})`",
        f"- **Grand mean inner-fold AUROC (75 folds):** `{winner_cfg['grand_mean_inner_auroc']:.6f} ± {winner_cfg['grand_sd_inner_auroc']:.6f}`",
        f"- **By scheme:** `cv_random={winner_cfg['cv_random_inner_auroc']:.6f}`, `cv_scaffold={winner_cfg['cv_scaffold_inner_auroc']:.6f}`, `cv_cluster={winner_cfg['cv_cluster_inner_auroc']:.6f}`",
        f"- **Parameters:** `{json.dumps(winner_cfg['params'])}`",
        "",
        "## 2. Four-Layer Prediction Provenance",
        "",
        "1. **Candidate selection (`step99/inner_config_scores.csv`):** 13,500 inner fits across 36 candidates select `ecfp4_desc + et + ET_0`.",
        "2. **Calibration & threshold OOF (`5-fold g_lock StratifiedGroupKFold, seed=42`):** Generates 628 out-of-fold raw scores (`dev_oof_raw`) from `ET_0` + fold-local `RepresentationPreprocessor`, then `cross_fit_platt` produces `dev_oof_platt`.",
        "3. **Threshold selection:** Derived strictly from `(y_dev, dev_oof_platt)` (`T90%` primary maximizing specificity subject to sensitivity >= 0.90; secondary `85%, 95%, 98%`; reference `0.50`).",
        "4. **Final dev model & calibrator:** Final Platt calibrator fitted on `(dev_oof_raw, y_dev)`; final `RepresentationPreprocessor` + `ET_0` fitted on all 628 dev drugs; AD cutoff set to 10th percentile of dev LOO ECFP4 Tanimoto similarity.",
        "",
        "### Why not reuse Step 9.10 inner or outer OOF directly?",
        "- Step 9.10 `inner_oof_predictions.csv` contains 75 separate `~502`-drug outer-training subsets from mixed winning models, and `predictions_outer.csv` comes from a selection-aware mixture rather than the single frozen `ET_0` pipeline. Fresh `5`-fold `g_lock` OOF on all 628 dev drugs provides unbiased, architecture-matched OOF scores for final calibration and threshold derivation.",
        "",
    ]
    (out_dir / "frozen_protocol.md").write_text("\n".join(md_lines), encoding="utf-8")
    return protocol


# =====================================================================
# Phase 2 — Fit Final Development Model (Development Data Only)
# =====================================================================


def fit_final_dev_model(
    out_dir: Path,
    step99_dir: Path,
) -> dict[str, Any]:
    """Fit 5-fold g_lock dev OOF calibration, frozen thresholds, final estimator, and AD reference."""
    proto_path = out_dir / "frozen_protocol.json"
    sha_txt = out_dir / "frozen_protocol_manifest_sha256.txt"
    if not proto_path.exists() or not sha_txt.exists():
        raise FileNotFoundError("Phase 1 frozen_protocol.json must exist before Phase 2")
    expected_proto_sha = sha_txt.read_text(encoding="utf-8").strip().split()[0]
    actual_proto_sha = sha256_file(proto_path)
    if actual_proto_sha != expected_proto_sha:
        raise ValueError("frozen_protocol.json SHA-256 mismatch against manifest")

    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    cand = protocol["selected_final_candidate"]
    rep_name = cand["representation"]
    cfg = {
        "representation": rep_name,
        "family": cand["family"],
        "config_id": cand["config_id"],
        "params": cand["params"],
    }

    dev_lids = load_dev_lids()
    if dev_lids != protocol["development_cohort"]["dev_ltkb_ids"]:
        raise ValueError("Dev ltkb_id order mismatch against frozen protocol")
    y_dev = load_labels(dev_lids)
    splits_df = load_splits().set_index("ltkb_id").loc[dev_lids]
    groups_lock = splits_df[FINAL_DEV_GROUP_COL].to_numpy()

    rep_df, X_dev_ecfp4 = _load_dev_ecfp4_and_rep(step99_dir, dev_lids, rep_name)
    X_dev_raw = rep_df.to_numpy(dtype=np.float64)
    feature_names = list(rep_df.columns)
    desc_mask = np.array([c.startswith("desc_") for c in feature_names], dtype=bool)
    if int(desc_mask.sum()) != len(DESCRIPTOR_NAMES):
        raise ValueError(f"Expected {len(DESCRIPTOR_NAMES)} descriptor cols, got {int(desc_mask.sum())}")

    # 5-fold StratifiedGroupKFold on g_lock (seed=42) for final OOF calibration & thresholds
    sgkf = StratifiedGroupKFold(
        n_splits=FINAL_DEV_CV_N_SPLITS,
        shuffle=True,
        random_state=FINAL_DEV_CV_SEED,
    )
    folds: list[tuple[np.ndarray, np.ndarray]] = [
        (tr, va) for tr, va in sgkf.split(X_dev_raw, y_dev, groups_lock)
    ]

    dev_oof_raw = np.full(len(dev_lids), np.nan, dtype=np.float64)
    oof_fold_ids = np.full(len(dev_lids), -1, dtype=int)
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        # Verify group integrity
        if set(groups_lock[tr_idx]) & set(groups_lock[va_idx]):
            raise AssertionError(f"g_lock group leakage in dev calibration fold {fold_idx}")
        prep = RepresentationPreprocessor(desc_mask=desc_mask)
        X_tr = prep.fit_transform(X_dev_raw[tr_idx])
        X_va = prep.transform(X_dev_raw[va_idx])
        est = make_estimator(cfg, fit_override=DEFAULT_RUNTIME_FIT_OVERRIDE)
        est.fit(X_tr, y_dev[tr_idx])
        dev_oof_raw[va_idx] = est.predict_proba(X_va)[:, 1]
        oof_fold_ids[va_idx] = fold_idx

    if np.isnan(dev_oof_raw).any():
        raise ValueError("NaNs in dev_oof_raw")

    # Cross-fitted Platt calibration across the 5 g_lock folds
    cf_platt = cross_fit_platt(dev_oof_raw, y_dev, folds, eps=LOGIT_CLIP_EPS)
    dev_oof_platt = cf_platt["cross_fitted_probs"]

    # Derive frozen thresholds strictly from (y_dev, dev_oof_platt)
    thresholds: dict[str, dict[str, Any]] = {
        "thr_050": {
            "name": "thr_050",
            "target_sensitivity": None,
            "threshold": 0.50,
            **compute_threshold_metrics(y_dev, dev_oof_platt, 0.50),
        }
    }
    for ts in TARGET_SENSITIVITIES:
        key = f"thr_s{int(round(ts * 100))}"
        sel = select_threshold_for_sensitivity(y_dev, dev_oof_platt, ts)
        thresholds[key] = {
            "name": key,
            "target_sensitivity": float(ts),
            **sel,
            **compute_threshold_metrics(y_dev, dev_oof_platt, float(sel["threshold"])),
        }

    # Final Platt calibrator fitted on all 628 dev OOF raw probabilities
    final_platt = fit_platt_calibrator(dev_oof_raw, y_dev, eps=LOGIT_CLIP_EPS)
    dev_oof_final_platt = predict_platt(final_platt, dev_oof_raw)

    # Final predictive model fitted on all 628 dev drugs
    final_preprocessor = RepresentationPreprocessor(desc_mask=desc_mask)
    X_dev_proc = final_preprocessor.fit_transform(X_dev_raw)
    final_estimator = make_estimator(cfg, fit_override=DEFAULT_RUNTIME_FIT_OVERRIDE)
    final_estimator.fit(X_dev_proc, y_dev)

    # Training-only AD cutoff (10th percentile of dev LOO ECFP4 Tanimoto similarity)
    dev_loo_sim = _compute_loo_max_tanimoto(X_dev_ecfp4)
    ad_cutoff_p10 = float(np.percentile(dev_loo_sim, AD_CUTOFF_PERCENTILE))

    # Save OOF calibration predictions
    oof_df = pd.DataFrame({
        "ltkb_id": dev_lids,
        "g_lock": groups_lock,
        "fold": oof_fold_ids,
        "y_true": y_dev,
        "raw_prob": dev_oof_raw,
        "crossfit_platt_prob": dev_oof_platt,
        "final_platt_prob": dev_oof_final_platt,
        "dev_loo_max_ecfp4_sim": dev_loo_sim,
    })
    oof_df.to_csv(out_dir / "dev_oof_calibration_predictions.csv", index=False)

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": actual_proto_sha,
        "candidate": cand,
        "feature_names": feature_names,
        "desc_mask": desc_mask,
        "preprocessor": final_preprocessor,
        "estimator": final_estimator,
        "platt_calibrator": final_platt,
        "thresholds": {k: float(v["threshold"]) for k, v in thresholds.items()},
        "thresholds_detail": thresholds,
        "ad_cutoff_p10": ad_cutoff_p10,
        "X_dev_ecfp4": X_dev_ecfp4,
        "dev_lids": dev_lids,
    }
    bundle_path = out_dir / "final_dev_model.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_sha = sha256_file(bundle_path)
    (out_dir / "final_model_bundle_sha256.txt").write_text(
        f"{bundle_sha}  final_dev_model.joblib\n", encoding="utf-8"
    )

    meta = {
        "schema_version": SCHEMA_VERSION,
        "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": actual_proto_sha,
        "final_dev_model_sha256": bundle_sha,
        "n_dev_fit": int(len(dev_lids)),
        "n_features_in": int(X_dev_raw.shape[1]),
        "n_features_out": int(X_dev_proc.shape[1]),
        "n_const_removed": int(final_preprocessor.selector_.const_mask_.sum()),
        "n_dup_removed": int(final_preprocessor.selector_.dup_mask_.sum()),
        "crossfit_platt_all_converged": bool(cf_platt["all_converged"]),
        "final_platt_coef": float(final_platt.coef),
        "final_platt_intercept": float(final_platt.intercept),
        "final_platt_converged": bool(final_platt.converged),
        "dev_oof_auroc_raw": float(roc_auc_score(y_dev, dev_oof_raw)),
        "dev_oof_auroc_crossfit_platt": float(roc_auc_score(y_dev, dev_oof_platt)),
        "dev_oof_brier_crossfit_platt": float(brier_score_loss(y_dev, dev_oof_platt)),
        "ad_cutoff_p10": ad_cutoff_p10,
        "thresholds": thresholds,
    }
    (out_dir / "final_model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# =====================================================================
# Phase 3 — Locked-Test Feature Extraction & Independent Evaluation
# =====================================================================


def extract_locked_test_features(
    locked_lids: list[str],
    expected_feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extract ecfp4_desc and ecfp4 features ONLY for the 156 locked_test drugs.

    Temporal holdout and ambiguous rows are never loaded into feature computation.
    """
    parents = pd.read_csv(FINAL_PATH)
    sub = parents[parents["ltkb_id"].isin(locked_lids)].copy()
    sub = sub.set_index("ltkb_id").loc[locked_lids].reset_index()
    if len(sub) != len(locked_lids):
        raise ValueError(f"Expected {len(locked_lids)} locked_test rows in parents_final, got {len(sub)}")
    if sub["smiles_model"].isna().any() or (sub["smiles_model"].astype(str).str.strip() == "").any():
        raise ValueError("Missing smiles_model in locked_test")

    smiles = sub["smiles_model"].tolist()
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols):
        raise ValueError("SMILES parsing failures in locked_test")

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
    if col_names != expected_feature_names:
        raise ValueError("Locked-test feature columns do not match frozen protocol feature_names")

    return X_comb, X_ecfp4, sub


def bootstrap_locked_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thr_s90: float,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, float]]:
    """Stratified bootstrap 95% CIs on locked-test predictions (fixed frozen threshold)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    stats: dict[str, list[float]] = {
        "auroc": [],
        "auprc": [],
        "brier": [],
        "logloss": [],
        "ece": [],
        "sens_s90": [],
        "spec_s90": [],
        "mcc_s90": [],
        "bal_acc_s90": [],
        "sens_050": [],
        "spec_050": [],
        "mcc_050": [],
        "bal_acc_050": [],
    }
    for _ in range(n_boot):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        yb = y_true[idx]
        pb = y_prob[idx]
        stats["auroc"].append(float(roc_auc_score(yb, pb)))
        stats["auprc"].append(float(average_precision_score(yb, pb)))
        stats["brier"].append(float(brier_score_loss(yb, pb)))
        p_clip = np.clip(pb, LOGLOSS_CLIP_EPS, 1.0 - LOGLOSS_CLIP_EPS)
        stats["logloss"].append(float(log_loss(yb, p_clip, labels=[0, 1])))
        ece_b, _ = compute_ece_and_bins(yb, pb, n_bins=ECE_N_BINS)
        stats["ece"].append(float(ece_b))

        m90 = compute_threshold_metrics(yb, pb, thr_s90)
        stats["sens_s90"].append(float(m90["sensitivity"]))
        stats["spec_s90"].append(float(m90["specificity"]))
        stats["mcc_s90"].append(float(m90["mcc"]))
        stats["bal_acc_s90"].append(float(m90["balanced_accuracy"]))

        m50 = compute_threshold_metrics(yb, pb, 0.50)
        stats["sens_050"].append(float(m50["sensitivity"]))
        stats["spec_050"].append(float(m50["specificity"]))
        stats["mcc_050"].append(float(m50["mcc"]))
        stats["bal_acc_050"].append(float(m50["balanced_accuracy"]))

    out: dict[str, dict[str, float]] = {}
    for k, vals in stats.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "boot_mean": float(np.mean(arr)),
            "boot_sd": float(np.std(arr, ddof=1)),
            "ci_low": float(np.percentile(arr, 100.0 * (BOOTSTRAP_ALPHA / 2.0))),
            "ci_high": float(np.percentile(arr, 100.0 * (1.0 - BOOTSTRAP_ALPHA / 2.0))),
        }
    return out


def _plot_step911_diagnostics(
    out_path: Path,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    bins_df: pd.DataFrame,
    thr_s90: float,
    sim: np.ndarray,
    ad_cutoff: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # 1. ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auroc = roc_auc_score(y_true, y_prob)
    axes[0, 0].plot(fpr, tpr, label=f"Locked Test (AUROC={auroc:.4f})", lw=2)
    axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
    m90 = compute_threshold_metrics(y_true, y_prob, thr_s90)
    m50 = compute_threshold_metrics(y_true, y_prob, 0.50)
    axes[0, 0].scatter([1 - m90["specificity"]], [m90["sensitivity"]], color="red", zorder=5, label=f"T90% ({thr_s90:.3f})")
    axes[0, 0].scatter([1 - m50["specificity"]], [m50["sensitivity"]], color="green", zorder=5, label="0.50 ref")
    axes[0, 0].set_title("Locked-Test ROC Curve (n=156)")
    axes[0, 0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0, 0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0, 0].legend(loc="lower right", fontsize=8)

    # 2. PR curve
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    axes[0, 1].plot(rec, prec, label=f"Locked Test (AUPRC={auprc:.4f})", lw=2)
    axes[0, 1].axhline(float(y_true.mean()), color="k", linestyle="--", lw=1, label=f"Prevalence={y_true.mean():.3f}")
    axes[0, 1].set_title("Locked-Test Precision-Recall Curve")
    axes[0, 1].set_xlabel("Recall (Sensitivity)")
    axes[0, 1].set_ylabel("Precision")
    axes[0, 1].legend(loc="lower left", fontsize=8)

    # 3. Reliability diagram
    valid = bins_df["n"] > 0
    axes[1, 0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    axes[1, 0].plot(
        bins_df.loc[valid, "mean_pred"],
        bins_df.loc[valid, "frac_pos"],
        marker="o",
        lw=2,
        label="Platt calibrated",
    )
    axes[1, 0].set_title("Locked-Test Reliability Diagram (10 bins)")
    axes[1, 0].set_xlabel("Mean Predicted Probability")
    axes[1, 0].set_ylabel("Observed Positive Fraction")
    axes[1, 0].legend(loc="upper left", fontsize=8)

    # 4. AD similarity distribution by correctness at T90%
    pred_s90 = (y_prob >= thr_s90).astype(int)
    correct = pred_s90 == y_true
    axes[1, 1].hist(sim[correct], bins=15, alpha=0.6, label=f"Correct@T90% (n={correct.sum()})")
    axes[1, 1].hist(sim[~correct], bins=15, alpha=0.6, label=f"Error@T90% (n={(~correct).sum()})")
    axes[1, 1].axvline(ad_cutoff, color="red", linestyle="--", label=f"AD p10={ad_cutoff:.3f}")
    axes[1, 1].set_title("Nearest-Dev ECFP4 Similarity vs T90% Outcome")
    axes[1, 1].set_xlabel("Max ECFP4 Tanimoto Similarity to Dev (n=628)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_locked_test(
    out_dir: Path,
    step99_dir: Path,
    step910_dir: Path,
) -> dict[str, Any]:
    """Evaluate the frozen final dev model ONCE on the 156 locked-test drugs."""
    proto_path = out_dir / "frozen_protocol.json"
    proto_sha_path = out_dir / "frozen_protocol_manifest_sha256.txt"
    bundle_path = out_dir / "final_dev_model.joblib"
    bundle_sha_path = out_dir / "final_model_bundle_sha256.txt"
    meta_path = out_dir / "final_model_metadata.json"
    for p in (proto_path, proto_sha_path, bundle_path, bundle_sha_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Phase 1/2 artifact: {p}")

    if sha256_file(proto_path) != proto_sha_path.read_text(encoding="utf-8").strip().split()[0]:
        raise ValueError("frozen_protocol.json SHA-256 verification failed")
    if sha256_file(bundle_path) != bundle_sha_path.read_text(encoding="utf-8").strip().split()[0]:
        raise ValueError("final_dev_model.joblib SHA-256 verification failed")

    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    bundle = joblib.load(bundle_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Record input hashes before evaluation
    input_hashes_before = {
        "splits.csv": sha256_file(SPLITS_PATH),
        "parents_final.csv": sha256_file(FINAL_PATH),
        "features_rdkit_path.csv": sha256_file(RDKIT_PATH_PATH),
        "frozen_protocol.json": sha256_file(proto_path),
        "final_dev_model.joblib": sha256_file(bundle_path),
    }

    splits = load_splits()
    locked_splits = splits[splits["role"] == "locked_test"].copy()
    locked_lids = locked_splits["ltkb_id"].tolist()
    dev_lids_set = set(bundle["dev_lids"])
    ambig_lids_set = set(splits.loc[splits["role"] == "ambiguous", "ltkb_id"])

    if len(locked_lids) != N_LOCKED_TEST:
        raise AssertionError(f"Expected {N_LOCKED_TEST} locked_test drugs, got {len(locked_lids)}")
    if len(set(locked_lids)) != N_LOCKED_TEST:
        raise AssertionError("Duplicate ltkb_id in locked_test")
    if set(locked_lids) & dev_lids_set:
        raise AssertionError("Overlap between locked_test and dev")
    if set(locked_lids) & ambig_lids_set:
        raise AssertionError("Overlap between locked_test and ambiguous")
    # Also assert zero g_lock / g_cluster overlap
    dev_splits = splits[splits["role"] == "dev"]
    if set(locked_splits["g_lock"]) & set(dev_splits["g_lock"]):
        raise AssertionError("g_lock component overlap between locked_test and dev")
    if set(locked_splits["g_cluster"]) & set(dev_splits["g_cluster"]):
        raise AssertionError("g_cluster overlap between locked_test and dev")

    X_test_raw, X_test_ecfp4, test_parents = extract_locked_test_features(
        locked_lids, bundle["feature_names"]
    )
    y_test = test_parents["label"].to_numpy(dtype=int)
    if len(y_test) != N_LOCKED_TEST or not set(np.unique(y_test)).issubset({0, 1}):
        raise ValueError("Invalid locked_test labels")

    X_test_proc = bundle["preprocessor"].transform(X_test_raw)
    raw_prob = bundle["estimator"].predict_proba(X_test_proc)[:, 1]
    cal_prob = predict_platt(bundle["platt_calibrator"], raw_prob)

    thr_map = bundle["thresholds"]
    thr_s90 = float(thr_map["thr_s90"])
    ad_cutoff = float(bundle["ad_cutoff_p10"])
    nearest_dev_sim = _compute_max_tanimoto(X_test_ecfp4, bundle["X_dev_ecfp4"])
    in_ad_p10 = nearest_dev_sim >= ad_cutoff

    # Continuous metrics + bootstrap CIs
    auroc = float(roc_auc_score(y_test, cal_prob))
    auroc_raw = float(roc_auc_score(y_test, raw_prob))
    auprc = float(average_precision_score(y_test, cal_prob))
    brier = float(brier_score_loss(y_test, cal_prob))
    p_clip = np.clip(cal_prob, LOGLOSS_CLIP_EPS, 1.0 - LOGLOSS_CLIP_EPS)
    ll = float(log_loss(y_test, p_clip, labels=[0, 1]))
    ece, bins_list = compute_ece_and_bins(y_test, cal_prob, n_bins=ECE_N_BINS)
    bins_df = pd.DataFrame(bins_list)
    intercept, slope = compute_calibration_slope_intercept(y_test, cal_prob)
    boot = bootstrap_locked_metrics(y_test, cal_prob, thr_s90=thr_s90)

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
    metrics_df.to_csv(out_dir / "locked_test_metrics.csv", index=False)
    bins_df.to_csv(out_dir / "locked_test_reliability_bins.csv", index=False)

    # Operating points
    op_rows = []
    for key in ["thr_s90", "thr_050", "thr_s85", "thr_s95", "thr_s98"]:
        tval = float(thr_map[key])
        m = compute_threshold_metrics(y_test, cal_prob, tval)
        y_pred = (cal_prob >= tval).astype(int)
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        acc = float(accuracy_score(y_test, y_pred))
        row = {
            "operating_point": key,
            "frozen_dev_threshold": tval,
            **m,
            "precision": prec,
            "f1": f1,
            "accuracy": acc,
        }
        if key == "thr_s90":
            row["sens_ci95_low"] = boot["sens_s90"]["ci_low"]
            row["sens_ci95_high"] = boot["sens_s90"]["ci_high"]
            row["spec_ci95_low"] = boot["spec_s90"]["ci_low"]
            row["spec_ci95_high"] = boot["spec_s90"]["ci_high"]
            row["mcc_ci95_low"] = boot["mcc_s90"]["ci_low"]
            row["mcc_ci95_high"] = boot["mcc_s90"]["ci_high"]
        elif key == "thr_050":
            row["sens_ci95_low"] = boot["sens_050"]["ci_low"]
            row["sens_ci95_high"] = boot["sens_050"]["ci_high"]
            row["spec_ci95_low"] = boot["spec_050"]["ci_low"]
            row["spec_ci95_high"] = boot["spec_050"]["ci_high"]
            row["mcc_ci95_low"] = boot["mcc_050"]["ci_low"]
            row["mcc_ci95_high"] = boot["mcc_050"]["ci_high"]
        else:
            row["sens_ci95_low"] = np.nan
            row["sens_ci95_high"] = np.nan
            row["spec_ci95_low"] = np.nan
            row["spec_ci95_high"] = np.nan
            row["mcc_ci95_low"] = np.nan
            row["mcc_ci95_high"] = np.nan
        op_rows.append(row)
    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(out_dir / "locked_test_operating_points.csv", index=False)

    # Compound-level locked-test predictions
    pred_s90 = (cal_prob >= thr_s90).astype(int)
    pred_050 = (cal_prob >= 0.50).astype(int)
    cluster_sizes = splits["g_cluster"].value_counts().to_dict()
    is_singleton = locked_splits["g_cluster"].map(lambda c: cluster_sizes.get(c, 1) == 1).to_numpy()

    pred_df = pd.DataFrame({
        "ltkb_id": locked_lids,
        "drug_name": test_parents["drug_name"].tolist(),
        "y_true": y_test,
        "raw_prob": raw_prob,
        "cal_prob": cal_prob,
        "pred_s90": pred_s90,
        "pred_050": pred_050,
        "err_s90": (pred_s90 != y_test).astype(int),
        "err_050": (pred_050 != y_test).astype(int),
        "nearest_dev_ecfp4_sim": nearest_dev_sim,
        "in_ad_p10": in_ad_p10,
        "is_new_v2": test_parents["is_new_v2"].astype(bool).to_numpy(),
        "diagnostic_agent": test_parents["diagnostic_agent"].astype(bool).to_numpy(),
        "cluster_singleton": is_singleton,
        "g_cluster": locked_splits["g_cluster"].to_numpy(),
        "g_scaffold": locked_splits["g_scaffold"].to_numpy(),
    })
    pred_df.to_csv(out_dir / "locked_test_predictions.csv", index=False)

    # AD stratification summary
    ad_rows = []
    ad_strata = [
        ("in_ad_p10_true", in_ad_p10),
        ("in_ad_p10_false", ~in_ad_p10),
        ("sim_[0.00,0.25)", nearest_dev_sim < 0.25),
        ("sim_[0.25,0.40)", (nearest_dev_sim >= 0.25) & (nearest_dev_sim < 0.40)),
        ("sim_[0.40,0.60)", (nearest_dev_sim >= 0.40) & (nearest_dev_sim < 0.60)),
        ("sim_[0.60,1.00]", nearest_dev_sim >= 0.60),
    ]
    for name, mask in ad_strata:
        n_s = int(mask.sum())
        if n_s == 0:
            ad_rows.append({
                "stratum": name, "n_drugs": 0, "coverage": 0.0, "mean_sim": np.nan,
                "auroc": np.nan, "err_s90": np.nan, "sens_s90": np.nan, "spec_s90": np.nan,
            })
            continue
        ys = y_test[mask]
        ps = cal_prob[mask]
        auroc_s = float(roc_auc_score(ys, ps)) if len(np.unique(ys)) == 2 else np.nan
        pos_m = ys == 1
        neg_m = ys == 0
        sens_s = float((pred_s90[mask][pos_m] == 1).mean()) if pos_m.any() else np.nan
        spec_s = float((pred_s90[mask][neg_m] == 0).mean()) if neg_m.any() else np.nan
        ad_rows.append({
            "stratum": name,
            "n_drugs": n_s,
            "coverage": float(n_s / len(y_test)),
            "mean_sim": float(nearest_dev_sim[mask].mean()),
            "auroc": auroc_s,
            "err_s90": float((pred_s90[mask] != ys).mean()),
            "sens_s90": sens_s,
            "spec_s90": spec_s,
        })
    ad_df = pd.DataFrame(ad_rows)
    ad_df.to_csv(out_dir / "locked_test_ad_summary.csv", index=False)

    # Subgroup error summary
    sub_rows = []
    for stype, col in [
        ("is_new_v2", "is_new_v2"),
        ("diagnostic_agent", "diagnostic_agent"),
        ("cluster_singleton", "cluster_singleton"),
    ]:
        for val in [False, True]:
            mask = pred_df[col].to_numpy() == val
            n_s = int(mask.sum())
            ys = y_test[mask]
            ps = cal_prob[mask]
            auroc_s = float(roc_auc_score(ys, ps)) if n_s > 0 and len(np.unique(ys)) == 2 else np.nan
            sub_rows.append({
                "subgroup_type": stype,
                "value": bool(val),
                "n_drugs": n_s,
                "pos_rate": float(ys.mean()) if n_s > 0 else np.nan,
                "mean_sim": float(nearest_dev_sim[mask].mean()) if n_s > 0 else np.nan,
                "auroc": auroc_s,
                "err_s90": float((pred_s90[mask] != ys).mean()) if n_s > 0 else np.nan,
                "err_050": float((pred_050[mask] != ys).mean()) if n_s > 0 else np.nan,
            })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(out_dir / "locked_test_subgroup_errors.csv", index=False)

    _plot_step911_diagnostics(
        out_dir / "step911_diagnostics.png",
        y_test,
        cal_prob,
        bins_df,
        thr_s90=thr_s90,
        sim=nearest_dev_sim,
        ad_cutoff=ad_cutoff,
    )

    # Write step911_report.md
    m_s90 = op_df[op_df["operating_point"] == "thr_s90"].iloc[0]
    m_050 = op_df[op_df["operating_point"] == "thr_050"].iloc[0]
    fn_df = pred_df[(pred_df["y_true"] == 1) & (pred_df["pred_s90"] == 0)].sort_values("cal_prob")
    fp_df = pred_df[(pred_df["y_true"] == 0) & (pred_df["pred_s90"] == 1)].sort_values("cal_prob", ascending=False)

    report_lines = [
        "# Step 9.11 — Protocol Freeze, Final Development Model & Locked-Test Evaluation",
        "",
        f"- **Start Git commit:** `{protocol['source_commit']}`",
        f"- **Frozen protocol SHA-256:** `{meta['protocol_sha256']}`",
        f"- **Final dev bundle SHA-256:** `{meta['final_dev_model_sha256']}`",
        f"- **Final candidate:** `{protocol['selected_final_candidate']['representation']} + {protocol['selected_final_candidate']['family']} ({protocol['selected_final_candidate']['config_id']})`",
        f"- **Development fit:** `n = {N_DEV}` (`{protocol['development_cohort']['n_pos']}` pos, `{protocol['development_cohort']['n_neg']}` neg)",
        f"- **Locked test evaluation:** `n = {N_LOCKED_TEST}` (`{int((y_test == 1).sum())}` pos, `{int((y_test == 0).sum())}` neg, pos rate `{y_test.mean():.4f}`)",
        "- **Protected boundary:** Temporal holdout (`n = 123`) and ambiguous (`n = 306`) remain completely untouched.",
        "",
        "## 1. Development Calibration & Frozen Thresholds (n = 628, 5-fold g_lock OOF)",
        "",
        f"- **Dev 5-fold g_lock OOF AUROC:** raw `{meta['dev_oof_auroc_raw']:.4f}`, cross-fit Platt `{meta['dev_oof_auroc_crossfit_platt']:.4f}`, Brier `{meta['dev_oof_brier_crossfit_platt']:.4f}`",
        f"- **Final Platt calibrator:** `coef={meta['final_platt_coef']:.4f}`, `intercept={meta['final_platt_intercept']:.4f}`, `converged={meta['final_platt_converged']}`",
        f"- **Frozen AD cutoff (dev LOO 10th percentile ECFP4 Tanimoto):** `{ad_cutoff:.4f}`",
        f"- **Frozen primary threshold (`T90%`):** `{thr_s90:.4f}` (dev OOF Sens `{meta['thresholds']['thr_s90']['sensitivity']:.4f}`, Spec `{meta['thresholds']['thr_s90']['specificity']:.4f}`)",
        "",
        "## 2. Independent Locked-Test Discrimination & Calibration (n = 156)",
        "",
        "| Metric | Point Estimate | Bootstrap Mean ± SD | 95% CI |",
        "|---|---:|---:|---:|",
        f"| AUROC | {auroc:.4f} | {boot['auroc']['boot_mean']:.4f} ± {boot['auroc']['boot_sd']:.4f} | [{boot['auroc']['ci_low']:.4f}, {boot['auroc']['ci_high']:.4f}] |",
        f"| AUPRC | {auprc:.4f} | {boot['auprc']['boot_mean']:.4f} ± {boot['auprc']['boot_sd']:.4f} | [{boot['auprc']['ci_low']:.4f}, {boot['auprc']['ci_high']:.4f}] |",
        f"| Brier | {brier:.4f} | {boot['brier']['boot_mean']:.4f} ± {boot['brier']['boot_sd']:.4f} | [{boot['brier']['ci_low']:.4f}, {boot['brier']['ci_high']:.4f}] |",
        f"| LogLoss | {ll:.4f} | {boot['logloss']['boot_mean']:.4f} ± {boot['logloss']['boot_sd']:.4f} | [{boot['logloss']['ci_low']:.4f}, {boot['logloss']['ci_high']:.4f}] |",
        f"| ECE (10 bins) | {ece:.4f} | {boot['ece']['boot_mean']:.4f} ± {boot['ece']['boot_sd']:.4f} | [{boot['ece']['ci_low']:.4f}, {boot['ece']['ci_high']:.4f}] |",
        f"| Calibration Slope / Intercept | {slope:.4f} / {intercept:.4f} | — | — |",
        "",
        "## 3. Locked-Test Operating Points (Frozen Dev Thresholds)",
        "",
        "| Operating Point | Threshold | TP | FP | TN | FN | Sens | Spec | Prec | F1 | MCC | BalAcc | Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in op_df.iterrows():
        report_lines.append(
            f"| {r['operating_point']} | {r['frozen_dev_threshold']:.4f} | {int(r['tp'])} | {int(r['fp'])} | {int(r['tn'])} | {int(r['fn'])} | "
            f"{r['sensitivity']:.4f} | {r['specificity']:.4f} | {r['precision']:.4f} | {r['f1']:.4f} | {r['mcc']:.4f} | {r['balanced_accuracy']:.4f} | {r['accuracy']:.4f} |"
        )

    report_lines.extend([
        "",
        "## 4. Applicability Domain & Subgroup Error Summary (Locked Test)",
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
        f"- **Locked-test errors at `T90%` (`{thr_s90:.4f}`):** `FN = {len(fn_df)}`, `FP = {len(fp_df)}`",
        f"- **Top False Negatives (y=1, pred=0):** {', '.join(fn_df['drug_name'].head(5).tolist()) if len(fn_df) else 'None'}",
        f"- **Top False Positives (y=0, pred=1):** {', '.join(fp_df['drug_name'].head(5).tolist()) if len(fp_df) else 'None'}",
        "",
        "### Caveats",
        "- Locked-test evaluation is a single independent holdout test (`n = 156`, 101 pos / 55 neg) derived from the `g_lock` split; as disclosed in `DECISIONS.md`, four same-label dev/locked pairs share Tanimoto >= 0.60 (`cv_cluster` remains the stricter chemical-novelty baseline).",
        "- Not a clinical DILI validation or patient-level risk estimate. Temporal/new-drug holdout (`n = 123`) remains untouched for Step 9.12/Step 11.",
    ])
    (out_dir / "step911_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # Verify input hashes unchanged after evaluation
    input_hashes_after = {
        "splits.csv": sha256_file(SPLITS_PATH),
        "parents_final.csv": sha256_file(FINAL_PATH),
        "features_rdkit_path.csv": sha256_file(RDKIT_PATH_PATH),
        "frozen_protocol.json": sha256_file(proto_path),
        "final_dev_model.joblib": sha256_file(bundle_path),
    }
    if input_hashes_before != input_hashes_after:
        raise RuntimeError("Input or frozen artifact hash changed during locked-test evaluation!")

    output_files = [
        "candidate_ranking_dev.csv",
        "frozen_protocol.json",
        "frozen_protocol.md",
        "frozen_protocol_manifest_sha256.txt",
        "dev_oof_calibration_predictions.csv",
        "final_dev_model.joblib",
        "final_model_bundle_sha256.txt",
        "final_model_metadata.json",
        "locked_test_predictions.csv",
        "locked_test_metrics.csv",
        "locked_test_operating_points.csv",
        "locked_test_reliability_bins.csv",
        "locked_test_ad_summary.csv",
        "locked_test_subgroup_errors.csv",
        "step911_diagnostics.png",
        "step911_report.md",
    ]
    run_config = {
        "step": "9.11",
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": protocol["source_commit"],
        "input_hashes_before": input_hashes_before,
        "input_hashes_after": input_hashes_after,
        "output_sha256": {f: sha256_file(out_dir / f) for f in output_files},
        "locked_test_summary": {
            "n": N_LOCKED_TEST,
            "auroc": auroc,
            "auroc_ci95": [boot["auroc"]["ci_low"], boot["auroc"]["ci_high"]],
            "auprc": auprc,
            "auprc_ci95": [boot["auprc"]["ci_low"], boot["auprc"]["ci_high"]],
            "brier": brier,
            "ece_10": ece,
            "thr_s90": thr_s90,
            "sens_s90": float(m_s90["sensitivity"]),
            "spec_s90": float(m_s90["specificity"]),
            "mcc_s90": float(m_s90["mcc"]),
            "sens_050": float(m_050["sensitivity"]),
            "spec_050": float(m_050["specificity"]),
            "mcc_050": float(m_050["mcc"]),
        },
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    return run_config
