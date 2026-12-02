"""Comprehensive unit, leakage-invariance, threshold, AD, and artifact tests for Step 9.10."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

import calibration_utils as cu
import pipeline_data as pd_mod
import step910_runner as s10r
import step910_utils as s10u
import step99_runner as s99r

mod_0910 = importlib.import_module("0910_selection_robustness")
STEP910_DIR = Path("data/processed/step910")

FAST_OVERRIDE = {
    "lgbm": {"n_estimators": 5, "n_jobs": 1},
    "rf": {"n_estimators": 5, "n_jobs": 1},
    "et": {"n_estimators": 5, "n_jobs": 1},
}


def _make_synth_reps(seed: int = 101, n_groups: int = 30, per_group: int = 4):
    rng = np.random.default_rng(seed)
    n_samples = n_groups * per_group
    groups = np.repeat([f"G{g:02d}" for g in range(n_groups)], per_group)
    logits = np.repeat(rng.normal(0.0, 1.0, n_groups), per_group) + rng.normal(0.0, 0.4, n_samples)
    y = (logits > np.median(logits)).astype(np.int64)
    y[0] = 1
    y[-1] = 0

    X_fp = rng.integers(0, 2, size=(n_samples, 24)).astype(np.float64)
    X_fp[:, 0] = y
    X_desc = rng.normal(10.0, 3.0, size=(n_samples, 6))
    X_desc[:, 0] = y * 5.0 + rng.normal(0.0, 1.0, n_samples)
    X_comb = np.hstack([X_fp, X_desc])

    reps = {
        "ecfp4": {"X": X_fp, "desc_mask": np.zeros(24, dtype=bool), "array_sha256": "s_e4"},
        "ecfp4_desc": {
            "X": X_comb,
            "desc_mask": np.array([False] * 24 + [True] * 6, dtype=bool),
            "array_sha256": "s_comb",
        },
    }
    lids = [f"SYNTH_{i:04d}" for i in range(n_samples)]
    return reps, y, groups, lids


def _make_synth_fold_cands():
    return pd.DataFrame(
        [
            {"representation": "ecfp4", "family": "rf", "config_id": "RF_0", "config_index": 0, "mean_inner_fold_auroc": 0.71, "inner_pooled_auroc": 0.71},
            {"representation": "ecfp4_desc", "family": "et", "config_id": "ET_0", "config_index": 0, "mean_inner_fold_auroc": 0.75, "inner_pooled_auroc": 0.75},
            {"representation": "ecfp4_desc", "family": "et", "config_id": "ET_1", "config_index": 1, "mean_inner_fold_auroc": 0.75, "inner_pooled_auroc": 0.75},
        ]
    )


# ---------------------------------------------------------------------------
# 1-3. Global selection, tie-break & Step 9.9 artifact validation
# ---------------------------------------------------------------------------
def test_global_selection_and_deterministic_tiebreak():
    df = _make_synth_fold_cands()
    w = s10u.select_global_candidate(df)
    assert w["representation"] == "ecfp4_desc"
    assert w["family"] == "et"
    assert w["config_id"] == "ET_0"  # tie-break lowest config_index


def test_step99_reuse_validation_passes_and_rejects_tamper(tmp_path: Path):
    input_hashes = {
        "splits.csv": s10u.sha256(pd_mod.SPLITS_PATH),
        "parents_final.csv": s10u.sha256(pd_mod.FINAL_PATH),
        "features_rdkit_path.csv": s10u.sha256(pd_mod.RDKIT_PATH_PATH),
    }
    inner_df, rc = s10u.validate_step99_reuse(Path("data/processed/step99"), input_hashes)
    assert len(inner_df) == 2700
    assert rc["status"] == "complete"

    # Reject mismatching input hash
    bad_hashes = dict(input_hashes, **{"splits.csv": "0" * 64})
    with pytest.raises(ValueError, match="input_sha256 mismatch"):
        s10u.validate_step99_reuse(Path("data/processed/step99"), bad_hashes)


# ---------------------------------------------------------------------------
# 4-9. Cross-fitted Platt & constrained threshold selection (0.85..0.98)
# ---------------------------------------------------------------------------
def test_threshold_selection_max_spec_subject_to_sens_and_tiebreak():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.50, 0.40, 0.30, 0.20, 0.10], dtype=np.float64)

    res90 = s10u.select_threshold_for_sensitivity(y, p, target_sens=0.90)
    assert res90["target_met"] is True
    assert res90["train_achieved_sensitivity"] >= 0.90
    # At thr=0.60, all 4 positives >= 0.60 (sens=1.0) and all 6 negatives < 0.60 (spec=1.0)
    assert res90["threshold"] == pytest.approx(0.60, abs=1e-12)
    assert res90["train_achieved_specificity"] == pytest.approx(1.0, abs=1e-12)

    # Tie-breaking: two thresholds give identical spec=1.0 -> highest threshold wins
    p_tie = np.array([0.9, 0.8, 0.7, 0.65, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05])
    res_tie = s10u.select_threshold_for_sensitivity(y, p_tie, target_sens=0.90)
    assert res_tie["threshold"] == pytest.approx(0.65, abs=1e-12)

    # Sensitivity targets monotonic: higher target sensitivity -> <= threshold
    t85 = s10u.select_threshold_for_sensitivity(y, p, 0.85)["threshold"]
    t95 = s10u.select_threshold_for_sensitivity(y, p, 0.95)["threshold"]
    t98 = s10u.select_threshold_for_sensitivity(y, p, 0.98)["threshold"]
    assert t85 >= res90["threshold"] >= t95 >= t98


def test_cross_fit_platt_coverage_and_bounds():
    rng = np.random.default_rng(7)
    y = (np.arange(100) % 2 == 0).astype(np.int64)
    raw = np.where(y == 1, rng.uniform(0.35, 0.90, 100), rng.uniform(0.10, 0.65, 100))
    groups = np.repeat(np.arange(25), 4)
    inner_folds = cu.build_inner_folds(groups=groups, y=y, inner_seed=42, n_splits=5)
    cf = s10u.cross_fit_platt(raw, y, inner_folds)
    assert cf["all_converged"] is True
    probs = cf["cross_fitted_probs"]
    assert len(probs) == 100 and np.isfinite(probs).all()
    assert (probs > 0.0).all() and (probs < 1.0).all()


# ---------------------------------------------------------------------------
# 10-16. Critical outer-val label + feature invariance & AD isolation
# ---------------------------------------------------------------------------
def test_critical_outer_val_label_and_feature_invariance():
    reps, y, groups, lids = _make_synth_reps(seed=202)
    val_mask = np.isin(groups, ["G00", "G01", "G02", "G03", "G04", "G05"])
    train_pos = np.where(~val_mask)[0]
    val_pos = np.where(val_mask)[0]
    fold_cands = _make_synth_fold_cands()
    cfgs_by_id = {c["config_id"]: c for c in s99r.get_candidate_configs()}

    base = s10r.run_outer_fold(
        scheme="cv_scaffold",
        seed=42,
        fold_num=0,
        train_pos=train_pos,
        val_pos=val_pos,
        outer_groups=groups,
        dev_lids=lids,
        y=y,
        reps=reps,
        fold_candidates=fold_cands,
        configs_by_id=cfgs_by_id,
        fit_override=FAST_OVERRIDE,
    )

    # Corrupt BOTH outer-val labels AND outer-val features (except probe row val_pos[0])
    y_corrupt = y.copy()
    y_corrupt[val_pos] = 1 - y_corrupt[val_pos]
    reps_corrupt = {
        k: {
            "X": v["X"].copy(),
            "desc_mask": v["desc_mask"],
            "array_sha256": v["array_sha256"],
        }
        for k, v in reps.items()
    }
    reps_corrupt["ecfp4"]["X"][val_pos[1:]] = 1 - reps_corrupt["ecfp4"]["X"][val_pos[1:]]
    reps_corrupt["ecfp4_desc"]["X"][val_pos[1:], 24:] = 9999.0

    pert = s10r.run_outer_fold(
        scheme="cv_scaffold",
        seed=42,
        fold_num=0,
        train_pos=train_pos,
        val_pos=val_pos,
        outer_groups=groups,
        dev_lids=lids,
        y=y_corrupt,
        reps=reps_corrupt,
        fold_candidates=fold_cands,
        configs_by_id=cfgs_by_id,
        fit_override=FAST_OVERRIDE,
    )

    assert base["winner_representation"] == pert["winner_representation"]
    assert base["winner_config_id"] == pert["winner_config_id"]
    assert base["n_features_out"] == pert["n_features_out"]
    assert base["final_platt_coef"] == pytest.approx(pert["final_platt_coef"], abs=1e-11)
    assert base["final_platt_intercept"] == pytest.approx(pert["final_platt_intercept"], abs=1e-11)
    assert base["thresholds"]["s90"]["threshold"] == pytest.approx(
        pert["thresholds"]["s90"]["threshold"], abs=1e-11
    )
    assert base["train_ad_cutoff_p10"] == pytest.approx(pert["train_ad_cutoff_p10"], abs=1e-15)
    assert base["val_probs_platt"][0] == pytest.approx(pert["val_probs_platt"][0], abs=1e-12)
    assert base["val_nn_tanimoto"][0] == pytest.approx(pert["val_nn_tanimoto"][0], abs=1e-15)


# ---------------------------------------------------------------------------
# 17-19. Checkpoint/resume, tamper detection, CLI guard
# ---------------------------------------------------------------------------
def test_checkpoint_resume_and_tamper_detection(tmp_path: Path):
    reps, y, groups, lids = _make_synth_reps(seed=303)
    y_dummy = (np.arange(len(y)) % 3 != 0).astype(int)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(sgkf.split(np.zeros((len(y), 1)), y_dummy, groups)):
        folds[va] = f
    splits_df = pd.DataFrame({"ltkb_id": lids, "role": ["dev"] * len(y), "cv_scaffold_s42": folds})
    groups_map = {"g_fp": groups, "g_scaffold": groups, "g_cluster": groups}

    # Build inner_scores_df for 5 folds
    rows = []
    for f in range(5):
        for _, r in _make_synth_fold_cands().iterrows():
            rows.append({"scheme": "cv_scaffold", "seed": 42, "fold": f, **r.to_dict()})
    inner_df = pd.DataFrame(rows)
    cfgs = s99r.get_candidate_configs()
    sig = s10r.configs_signature(cfgs, {"ecfp4": "s_e4", "ecfp4_desc": "s_comb"})
    ih = {"synthetic": "1"}

    ckpt_root = tmp_path / "checkpoints"
    _, fp_full = s10r.run_block(
        "cv_scaffold", 42, ckpt_root, lids, y, groups_map, splits_df, reps, inner_df, cfgs, sig, ih, FAST_OVERRIDE, False
    )
    bdir = ckpt_root / "block_cv_scaffold_s42"
    (bdir / s10r.BLOCK_MANIFEST_FILE).unlink()
    (bdir / "fold_4.json").unlink()

    man_res, fp_res = s10r.run_block(
        "cv_scaffold", 42, ckpt_root, lids, y, groups_map, splits_df, reps, inner_df, cfgs, sig, ih, FAST_OVERRIDE, False
    )
    assert man_res["n_resumed_folds"] == 4
    assert np.allclose(fp_full[4]["val_probs_platt"], fp_res[4]["val_probs_platt"], atol=1e-15)

    f0 = bdir / "fold_0.json"
    bad = json.loads(f0.read_text(encoding="utf-8"))
    bad["winner_config_id"] = "TAMPERED"
    f0.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        s10r.load_fold_checkpoint(f0, "cv_scaffold", 42, 0, sig, ih)


def test_import_safety_and_cli_no_run_flag():
    before = STEP910_DIR.exists()
    res = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            "import sys; sys.path.insert(0, 'src'); import step910_utils, step910_runner, importlib; "
            "importlib.import_module('0910_selection_robustness'); print('ok')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ok" in res.stdout
    cli = subprocess.run(
        [sys.executable, "-W", "error", "src/0910_selection_robustness.py"],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 2
    if not before:
        assert not STEP910_DIR.exists()


# ---------------------------------------------------------------------------
# Post-run artifact verification
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def s910_artifacts():
    if not (STEP910_DIR / "run_config.json").exists():
        pytest.skip("Step 9.10 artifacts not generated yet")
    return {
        "rc": json.loads((STEP910_DIR / "run_config.json").read_text(encoding="utf-8")),
        "sel": pd.read_csv(STEP910_DIR / "selected_pipelines.csv"),
        "preds": pd.read_csv(STEP910_DIR / "predictions_outer.csv"),
        "inner_oof": pd.read_csv(STEP910_DIR / "inner_oof_predictions.csv"),
        "seed_m": pd.read_csv(STEP910_DIR / "seed_metrics.csv"),
        "err_c": pd.read_csv(STEP910_DIR / "error_analysis_compounds.csv"),
        "ad": pd.read_csv(STEP910_DIR / "applicability_domain_summary.csv"),
        "unc": pd.read_csv(STEP910_DIR / "uncertainty_summary.csv"),
    }


class TestStep910Artifacts:
    def test_files_hashes_and_fit_counts(self, s910_artifacts):
        rc = s910_artifacts["rc"]
        assert rc["step"] == "9.10"
        assert rc["status"] == "complete"
        assert rc["fit_counts"]["reused_candidate_inner_fits"] == 13500
        assert rc["fit_counts"]["new_inner_fits"] == 375
        assert rc["fit_counts"]["new_outer_fits"] == 75
        assert rc["fit_counts"]["failed_fits"] == 0
        assert rc["fit_counts"]["final_platt_converged"] == 75

        for fname in mod_0910.OUTPUT_FILES:
            fpath = STEP910_DIR / fname
            assert fpath.exists() and fpath.stat().st_size > 0
            if fname != "run_config.json":
                assert s10u.sha256(fpath) == rc["output_sha256"][fname]

    def test_dev_only_boundaries_and_schema(self, s910_artifacts):
        preds = s910_artifacts["preds"]
        err_c = s910_artifacts["err_c"]
        inner_oof = s910_artifacts["inner_oof"]
        splits = pd_mod.load_splits()
        dev_set = set(splits.loc[splits["role"] == "dev", "ltkb_id"])
        non_dev = set(splits.loc[splits["role"] != "dev", "ltkb_id"])

        assert len(preds) == 15 * pd_mod.N_DEV
        assert set(preds["ltkb_id"]) == dev_set
        assert set(preds["ltkb_id"]).isdisjoint(non_dev)
        assert set(err_c["ltkb_id"]) == dev_set
        assert set(inner_oof["ltkb_id"]).issubset(dev_set)
        assert ((preds["nn_tanimoto_sim"] >= 0.0) & (preds["nn_tanimoto_sim"] <= 1.0)).all()
