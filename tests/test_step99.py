"""Comprehensive unit, feature-integrity, leakage, checkpoint, and artifact tests for Step 9.9."""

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
import pipeline_model as pm_mod
import step99_features as s99f
import step99_runner as s99r

mod_099 = importlib.import_module("099_representation_benchmark")
STEP99_DIR = Path("data/processed/step99")

FAST_OVERRIDE = {
    "lgbm": {"n_estimators": 5},
    "rf": {"n_estimators": 5},
    "et": {"n_estimators": 5},
}


def _make_synthetic_combined(seed: int = 444, n_groups: int = 30, per_group: int = 4):
    rng = np.random.default_rng(seed)
    n_samples = n_groups * per_group
    groups = np.repeat([f"G{g:02d}" for g in range(n_groups)], per_group)
    logits = np.repeat(rng.normal(0.0, 1.0, n_groups), per_group) + rng.normal(
        0.0, 0.4, n_samples
    )
    y = (logits > np.median(logits)).astype(np.int64)
    y[0] = 1
    y[-1] = 0

    X_fp = rng.integers(0, 2, size=(n_samples, 20)).astype(np.float64)
    X_fp[:, 0] = y
    X_fp[:, 18] = 0.0  # constant fp col

    X_desc = rng.normal(10.0, 3.0, size=(n_samples, 6))
    X_desc[:, 0] = y * 5.0 + rng.normal(0.0, 1.0, n_samples)
    X_desc[2, 1] = np.nan
    X_desc[5, 2] = np.inf
    X_desc[:, 5] = 42.0  # constant desc col

    X = np.hstack([X_fp, X_desc])
    desc_mask = np.array([False] * 20 + [True] * 6, dtype=bool)
    return X, desc_mask, y, groups


def _make_splits_df(n_samples: int, groups: np.ndarray, scheme: str = "cv_scaffold", seed: int = 42):
    y_dummy = (np.arange(n_samples) % 3 != 0).astype(int)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = np.empty(n_samples, dtype=int)
    for f, (_, va) in enumerate(sgkf.split(np.zeros((n_samples, 1)), y_dummy, groups)):
        folds[va] = f
    lids = [f"SYNTH_{i:04d}" for i in range(n_samples)]
    groups_map = {cu.SCHEME_GROUP_COL[scheme]: np.asarray(groups)}
    splits_df = pd.DataFrame(
        {"ltkb_id": lids, "role": ["dev"] * n_samples, f"{scheme}_s{seed}": folds}
    )
    return lids, groups_map, splits_df


# ---------------------------------------------------------------------------
# 1-8. Real-dev feature generation, exact Path reproduction, determinism
# ---------------------------------------------------------------------------
def test_representations_dimensions_determinism_and_incumbent_match():
    dev_lids = pd_mod.load_dev_lids()
    reps1 = s99f.compute_all_representations(dev_lids=dev_lids, verify_incumbents=True)
    reps2 = s99f.compute_all_representations(dev_lids=dev_lids, verify_incumbents=True)

    assert tuple(reps1.keys()) == s99f.REPRESENTATION_ORDER
    assert reps1["rdkit_path"]["shape"] == [628, 2048]
    assert reps1["ecfp4"]["shape"] == [628, 2048]
    assert reps1["ecfp6"]["shape"] == [628, 2048]
    assert reps1["maccs"]["shape"] == [628, 167]
    assert reps1["descriptors"]["shape"] == [628, len(s99f.DESCRIPTOR_NAMES)]
    assert reps1["ecfp4_desc"]["shape"] == [628, 2048 + len(s99f.DESCRIPTOR_NAMES)]

    # Deterministic bit-identical regeneration
    for k in s99f.REPRESENTATION_ORDER:
        assert reps1[k]["array_sha256"] == reps2[k]["array_sha256"]
        assert reps1[k]["n_nan_raw"] == 0
        assert reps1[k]["n_inf_raw"] == 0

    # Combined representation column alignment: first 2048 == ecfp4, remaining == descriptors
    assert np.array_equal(reps1["ecfp4_desc"]["X"][:, :2048], reps1["ecfp4"]["X"])
    assert np.array_equal(reps1["ecfp4_desc"]["X"][:, 2048:], reps1["descriptors"]["X"])
    assert reps1["ecfp4_desc"]["columns"][:2048] == reps1["ecfp4"]["columns"]
    assert reps1["ecfp4_desc"]["columns"][2048:] == reps1["descriptors"]["columns"]


# ---------------------------------------------------------------------------
# 5-6. Fold-local descriptor imputation & preprocessing (no val leakage)
# ---------------------------------------------------------------------------
def test_preprocessor_fold_local_imputation_and_binary_fp_preservation():
    X, desc_mask, _y, _groups = _make_synthetic_combined()
    train_idx = np.arange(0, 96)
    val_idx = np.arange(96, 120)

    # Inject extreme values in validation descriptors -> MUST NOT affect train medians
    X_pert = X.copy()
    X_pert[val_idx, 20:] = 1e9

    prep1 = s99f.RepresentationPreprocessor(desc_mask=desc_mask)
    X_tr1 = prep1.fit_transform(X[train_idx])

    prep2 = s99f.RepresentationPreprocessor(desc_mask=desc_mask)
    X_tr2 = prep2.fit_transform(X_pert[train_idx])

    assert np.allclose(X_tr1, X_tr2, atol=0.0)
    assert np.isfinite(X_tr1).all()
    assert prep1.n_const_removed if hasattr(prep1, "n_const_removed") else len(prep1.const_cols_) >= 2

    # Validation transform with NaN/inf uses training median (never val stats)
    X_val_with_nan = X[val_idx].copy()
    X_val_with_nan[0, 21] = np.nan
    X_val_with_inf = X[val_idx].copy()
    X_val_with_inf[0, 21] = -np.inf
    Xt_nan = prep1.transform(X_val_with_nan)
    Xt_inf = prep1.transform(X_val_with_inf)
    assert np.allclose(Xt_nan, Xt_inf, atol=1e-15)
    assert np.isfinite(Xt_nan).all()


# ---------------------------------------------------------------------------
# 9-12. Model grids, nested leakage invariance (labels + features), group integrity
# ---------------------------------------------------------------------------
def test_models_and_lgbm_incumbent():
    cfgs = s99r.get_candidate_configs()
    assert len(cfgs) == 6
    assert [c["config_id"] for c in cfgs] == [
        "LGBM_0",
        "LGBM_1",
        "RF_0",
        "RF_1",
        "ET_0",
        "ET_1",
    ]
    assert cfgs[0]["params"] == pm_mod.LGBM_PARAMS
    s99r.verify_models_compatibility(cfgs)


def test_outer_val_label_and_feature_invariance():
    X, desc_mask, y, groups = _make_synthetic_combined(seed=555)
    val_mask = np.isin(groups, ["G00", "G01", "G02", "G03", "G04", "G05"])
    train_pos = np.where(~val_mask)[0]
    val_pos = np.where(val_mask)[0]
    cfgs = s99r.get_candidate_configs()

    res_base = s99r.run_outer_fold(
        rep_name="ecfp4_desc",
        X=X,
        desc_mask=desc_mask,
        y=y,
        train_pos=train_pos,
        val_pos=val_pos,
        outer_groups=groups,
        scheme="cv_scaffold",
        seed=42,
        fold_num=0,
        configs=cfgs,
        fit_override=FAST_OVERRIDE,
    )

    # A. Invert outer-val labels
    y_flip = y.copy()
    y_flip[val_pos] = 1 - y_flip[val_pos]
    res_yf = s99r.run_outer_fold(
        rep_name="ecfp4_desc",
        X=X,
        desc_mask=desc_mask,
        y=y_flip,
        train_pos=train_pos,
        val_pos=val_pos,
        outer_groups=groups,
        scheme="cv_scaffold",
        seed=42,
        fold_num=0,
        configs=cfgs,
        fit_override=FAST_OVERRIDE,
    )
    for fam in s99r.FAMILY_ORDER:
        b = res_base["family_results"][fam]
        f = res_yf["family_results"][fam]
        assert b["winner_config_id"] == f["winner_config_id"]
        assert b["platt_coef"] == pytest.approx(f["platt_coef"], abs=1e-12)
        assert b["platt_intercept"] == pytest.approx(f["platt_intercept"], abs=1e-12)
        assert np.allclose(b["val_probs_platt"], f["val_probs_platt"], atol=1e-14)

    # B. Corrupt outer-val features (except probe row val_pos[0])
    X_pert = X.copy()
    X_pert[val_pos[1:], 20:] = 9999.0
    res_xp = s99r.run_outer_fold(
        rep_name="ecfp4_desc",
        X=X_pert,
        desc_mask=desc_mask,
        y=y,
        train_pos=train_pos,
        val_pos=val_pos,
        outer_groups=groups,
        scheme="cv_scaffold",
        seed=42,
        fold_num=0,
        configs=cfgs,
        fit_override=FAST_OVERRIDE,
    )
    for fam in s99r.FAMILY_ORDER:
        b = res_base["family_results"][fam]
        p = res_xp["family_results"][fam]
        assert b["n_const_removed"] == p["n_const_removed"]
        assert b["n_dup_removed"] == p["n_dup_removed"]
        assert b["n_features_out"] == p["n_features_out"]
        assert b["platt_coef"] == pytest.approx(p["platt_coef"], abs=1e-10)
        assert b["val_probs_platt"][0] == pytest.approx(p["val_probs_platt"][0], abs=1e-12)


def test_group_leakage_rejected():
    X, desc_mask, y, groups = _make_synthetic_combined(seed=666, n_groups=20)
    with pytest.raises(ValueError, match="group integrity violated"):
        s99r.run_outer_fold(
            rep_name="ecfp4_desc",
            X=X,
            desc_mask=desc_mask,
            y=y,
            train_pos=np.arange(0, 62),
            val_pos=np.arange(62, len(y)),
            outer_groups=groups,
            scheme="cv_scaffold",
            seed=42,
            fold_num=0,
            configs=s99r.get_candidate_configs(),
            fit_override=FAST_OVERRIDE,
        )


# ---------------------------------------------------------------------------
# 13-16. Paired duplicate-key guard, checkpoint/resume, tamper detection, CLI
# ---------------------------------------------------------------------------
def test_paired_baseline_detects_duplicates():
    df_base = pd.DataFrame(
        {
            "scheme": ["cv_random", "cv_random"],
            "seed": [42, 42],
            "fold": [0, 0],
            "ltkb_id": ["LT1", "LT1"],
            "y_true": [1, 1],
            "y_prob_platt": [0.7, 0.7],
        }
    )
    with pytest.raises(ValueError, match="Duplicate"):
        mod_099._load_paired_baseline("dup_test", df_base, df_base)


def test_checkpoint_resume_and_tamper_detection(tmp_path: Path):
    X, desc_mask, y, groups = _make_synthetic_combined(seed=777)
    lids, groups_map, splits_df = _make_splits_df(len(y), groups, scheme="cv_scaffold", seed=42)
    cfgs = s99r.get_candidate_configs()
    rep_sha = "synthetic_sha"
    sig = s99r.configs_signature("ecfp4_desc", rep_sha, cfgs)
    input_hashes = {"synthetic": "abc123"}

    ckpt_root = tmp_path / "checkpoints"
    _, folds_full = s99r.run_block(
        rep_name="ecfp4_desc",
        rep_array_sha256=rep_sha,
        scheme="cv_scaffold",
        seed=42,
        ckpt_root=ckpt_root,
        X=X,
        desc_mask=desc_mask,
        y=y,
        dev_lids=lids,
        groups_map=groups_map,
        splits_df=splits_df,
        configs=cfgs,
        input_hashes=input_hashes,
        fit_override=FAST_OVERRIDE,
        verbose=False,
    )
    block_dir = ckpt_root / "rep_ecfp4_desc" / "block_cv_scaffold_s42"
    (block_dir / s99r.BLOCK_MANIFEST_FILE).unlink()
    (block_dir / "fold_4.json").unlink()

    man_res, folds_res = s99r.run_block(
        rep_name="ecfp4_desc",
        rep_array_sha256=rep_sha,
        scheme="cv_scaffold",
        seed=42,
        ckpt_root=ckpt_root,
        X=X,
        desc_mask=desc_mask,
        y=y,
        dev_lids=lids,
        groups_map=groups_map,
        splits_df=splits_df,
        configs=cfgs,
        input_hashes=input_hashes,
        fit_override=FAST_OVERRIDE,
        verbose=False,
    )
    assert man_res["n_resumed_folds"] == 4
    for f0, f1 in zip(folds_full, folds_res):
        assert np.allclose(
            f0["family_results"]["et"]["val_probs_platt"],
            f1["family_results"]["et"]["val_probs_platt"],
            atol=1e-15,
        )

    f0_path = block_dir / "fold_0.json"
    bad = json.loads(f0_path.read_text(encoding="utf-8"))
    bad["status"] = "corrupted"
    f0_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        s99r.load_fold_checkpoint(
            f0_path, "ecfp4_desc", "cv_scaffold", 42, 0, sig, input_hashes
        )


def test_import_safety_and_cli_no_run_flag():
    before = STEP99_DIR.exists()
    res = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            "import sys; sys.path.insert(0, 'src'); import step99_features, step99_runner, importlib; "
            "importlib.import_module('099_representation_benchmark'); print('ok')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ok" in res.stdout

    cli = subprocess.run(
        [sys.executable, "-W", "error", "src/099_representation_benchmark.py"],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 2
    if not before:
        assert not STEP99_DIR.exists()


# ---------------------------------------------------------------------------
# Post-run artifact verification
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def s99_artifacts():
    if not (STEP99_DIR / "run_config.json").exists():
        pytest.skip("Step 9.9 artifacts not generated yet")
    return {
        "rc": json.loads((STEP99_DIR / "run_config.json").read_text(encoding="utf-8")),
        "preds": pd.read_csv(STEP99_DIR / "predictions_representation_benchmark.csv"),
        "inner": pd.read_csv(STEP99_DIR / "inner_config_scores.csv"),
        "metrics": pd.read_csv(STEP99_DIR / "metrics_by_rep_model.csv"),
        "metrics_agg": pd.read_csv(STEP99_DIR / "metrics_seedagg.csv"),
        "comp": pd.read_csv(STEP99_DIR / "baseline_comparison.csv"),
        "freq": pd.read_csv(STEP99_DIR / "selection_frequency.csv"),
        "cm": pd.read_csv(STEP99_DIR / "confusion_matrices.csv"),
        "bins": pd.read_csv(STEP99_DIR / "reliability_bins.csv"),
    }


class TestStep99Artifacts:
    def test_files_hashes_and_fit_counts(self, s99_artifacts):
        rc = s99_artifacts["rc"]
        assert rc["step"] == "9.9"
        assert rc["status"] == "complete"
        assert rc["fit_counts"]["planned_inner_fits"] == 13500
        assert rc["fit_counts"]["completed_inner_fits"] == 13500
        assert rc["fit_counts"]["planned_outer_refits"] == 1350
        assert rc["fit_counts"]["completed_outer_refits"] == 1350
        assert rc["fit_counts"]["failed_fits"] == 0
        assert rc["fit_counts"]["platt_fits"] == 1350

        for fname in mod_099.OUTPUT_FILES:
            fpath = STEP99_DIR / fname
            assert fpath.exists() and fpath.stat().st_size > 0
            if fname != "run_config.json":
                assert s99r.sha256(fpath) == rc["output_sha256"][fname]

    def test_predictions_dev_only_and_metrics_match(self, s99_artifacts):
        preds = s99_artifacts["preds"]
        metrics = s99_artifacts["metrics"]
        comp = s99_artifacts["comp"]
        assert len(preds) == 6 * 3 * 15 * pd_mod.N_DEV  # 169,560
        assert len(metrics) == 6 * 3 * 15 * 2  # 540
        assert len(comp) == 6 * 3 * 3 * 2  # 108
        assert (comp["n_matched_rows"] == 5 * pd_mod.N_DEV).all()

        splits = pd_mod.load_splits()
        dev_set = set(splits.loc[splits["role"] == "dev", "ltkb_id"])
        non_dev = set(splits.loc[splits["role"] != "dev", "ltkb_id"])
        assert set(preds["ltkb_id"]) == dev_set
        assert set(preds["ltkb_id"]).isdisjoint(non_dev)

        p_vals = preds["y_prob_platt"].to_numpy(dtype=float)
        assert np.isfinite(p_vals).all() and (p_vals > 0.0).all() and (p_vals < 1.0).all()
