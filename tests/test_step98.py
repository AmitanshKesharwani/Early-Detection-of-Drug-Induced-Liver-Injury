"""Comprehensive unit, leakage-invariance, checkpoint, and artifact tests for Step 9.8B."""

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
import step98_models as s98m
import step98_runner as s98r

mod_098 = importlib.import_module("098_model_benchmark")

STEP98_DIR = Path("data/processed/step98")

FAST_OVERRIDE = {
    "lgbm_ref": {"n_estimators": 5},
    "rf": {"n_estimators": 5},
    "et": {"n_estimators": 5},
}


def _make_synthetic_dataset(seed: int = 321, n_groups: int = 30, per_group: int = 4):
    rng = np.random.default_rng(seed)
    n_samples = n_groups * per_group
    groups = np.repeat([f"G{g:02d}" for g in range(n_groups)], per_group)
    group_signal = rng.normal(0.0, 1.0, size=n_groups)
    logits = np.repeat(group_signal, per_group) + rng.normal(0.0, 0.4, size=n_samples)
    y = (logits > np.median(logits)).astype(np.int64)
    y[0] = 1
    y[-1] = 0

    X = rng.integers(0, 2, size=(n_samples, 30)).astype(np.float64)
    for col in range(5):
        flip = rng.random(n_samples) < 0.25
        X[:, col] = np.where(flip, 1 - y, y)
    X[:, 25] = 0.0
    X[:, 26] = 1.0
    X[:, 27] = X[:, 0]
    return X, y, groups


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


def _representative_configs() -> list[dict]:
    """One config per active family (plus extra logreg/svm) for fast E2E unit tests."""
    by_id = {c["config_id"]: c for c in s98m.get_candidate_configs()}
    return [
        by_id["LGBM_REF_0"],
        by_id["LR_0"],
        by_id["LR_1"],
        by_id["RF_0"],
        by_id["ET_0"],
        by_id["SVM_0"],
        by_id["SVM_2"],
        by_id["MLP_0"],
    ]


# ---------------------------------------------------------------------------
# 1. Model registry, compatibility & parameter integrity
# ---------------------------------------------------------------------------
def test_candidate_configs_and_compatibility():
    cfgs = s98m.get_candidate_configs()
    assert len(cfgs) == 16
    fams = [c["family"] for c in cfgs]
    for fam in s98m.FAMILY_ORDER:
        assert fam in fams

    # LightGBM reference matches LGBM_PARAMS identically
    lgbm_cfg = [c for c in cfgs if c["family"] == "lgbm_ref"]
    assert len(lgbm_cfg) == 1
    assert lgbm_cfg[0]["params"] == pm_mod.LGBM_PARAMS

    # Scaling & score_type policy
    for c in cfgs:
        if c["family"] in ("logreg", "svm_rbf", "mlp"):
            assert c["requires_scaling"] is True
        else:
            assert c["requires_scaling"] is False
        if c["family"] == "svm_rbf":
            assert c["score_type"] == "decision_margin"
            assert "probability" not in c["params"]
        else:
            assert c["score_type"] == "proba"

    s98m.verify_models_compatibility(cfgs)


def test_invalid_config_rejected():
    bad = dict(s98m.get_candidate_configs()[0])
    bad["params"] = dict(bad["params"], n_estimators=10)
    with pytest.raises(ValueError, match="LGBM_PARAMS"):
        s98m.validate_step98_config(bad)

    bad_svm = dict([c for c in s98m.get_candidate_configs() if c["family"] == "svm_rbf"][0])
    bad_svm["params"] = dict(bad_svm["params"], probability=True)
    with pytest.raises(ValueError, match="probability"):
        s98m.validate_step98_config(bad_svm)


# ---------------------------------------------------------------------------
# 2. Inner selection & SVM margin Platt calibration
# ---------------------------------------------------------------------------
def test_select_winner_argmax_and_tiebreak():
    recs = [
        {"config_id": "LR_0", "family_rank": 1, "config_index": 0, "mean_inner_fold_auroc": 0.720},
        {"config_id": "LGBM_REF_0", "family_rank": 0, "config_index": 0, "mean_inner_fold_auroc": 0.720},
        {"config_id": "RF_0", "family_rank": 2, "config_index": 0, "mean_inner_fold_auroc": 0.710},
    ]
    assert s98r.select_winner(recs)["config_id"] == "LGBM_REF_0"

    recs2 = [
        {"config_id": "LR_1", "family_rank": 1, "config_index": 1, "mean_inner_fold_auroc": 0.725},
        {"config_id": "SVM_0", "family_rank": 4, "config_index": 0, "mean_inner_fold_auroc": 0.7251},
    ]
    assert s98r.select_winner(recs2)["config_id"] == "SVM_0"


def test_svm_margin_platt_calibration():
    rng = np.random.default_rng(42)
    y = np.array([0] * 50 + [1] * 50, dtype=np.int64)
    margins = np.where(y == 1, rng.normal(1.2, 0.7, 100), rng.normal(-1.2, 0.7, 100))
    cal = s98r.fit_margin_platt(margins, y)
    assert cal.converged is True
    assert cal.coef > 0.0
    probs = s98r.predict_margin_platt(cal, margins)
    assert np.isfinite(probs).all()
    assert (probs > 0.0).all() and (probs < 1.0).all()


# ---------------------------------------------------------------------------
# 3. Leakage invariance (both outer-val labels AND outer-val features)
# ---------------------------------------------------------------------------
def test_outer_val_label_and_feature_invariance():
    X, y, groups = _make_synthetic_dataset(seed=77, n_groups=30, per_group=4)
    val_mask = np.isin(groups, ["G00", "G01", "G02", "G03", "G04", "G05"])
    train_pos = np.where(~val_mask)[0]
    val_pos = np.where(val_mask)[0]
    cfgs = _representative_configs()

    res_base = s98r.run_outer_fold(
        X=X,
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

    # A. Invert outer-validation labels -> zero change to selection, Platt, or predictions
    y_flip = y.copy()
    y_flip[val_pos] = 1 - y_flip[val_pos]
    res_yflip = s98r.run_outer_fold(
        X=X,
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
    assert res_base["global_winner_config_id"] == res_yflip["global_winner_config_id"]
    for pname in res_base["family_results"]:
        b = res_base["family_results"][pname]
        f = res_yflip["family_results"][pname]
        assert b["winner_config_id"] == f["winner_config_id"]
        assert b["platt_coef"] == pytest.approx(f["platt_coef"], abs=1e-12)
        assert b["platt_intercept"] == pytest.approx(f["platt_intercept"], abs=1e-12)
        assert np.allclose(b["val_probs_platt"], f["val_probs_platt"], atol=1e-15)

    # B. Corrupt outer-validation features (except probe row val_pos[0]) ->
    # train-fitted preprocessing, selection, Platt, and probe row prediction unchanged!
    X_pert = X.copy()
    X_pert[val_pos[1:]] = 999.0
    res_xpert = s98r.run_outer_fold(
        X=X_pert,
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
    assert res_base["global_winner_config_id"] == res_xpert["global_winner_config_id"]
    for pname in res_base["family_results"]:
        b = res_base["family_results"][pname]
        p = res_xpert["family_results"][pname]
        assert b["n_const_removed"] == p["n_const_removed"]
        assert b["n_dup_removed"] == p["n_dup_removed"]
        assert b["n_features_out"] == p["n_features_out"]
        assert b["platt_coef"] == pytest.approx(p["platt_coef"], abs=1e-12)
        assert b["val_probs_platt"][0] == pytest.approx(p["val_probs_platt"][0], abs=1e-14)


def test_group_leakage_rejected():
    X, y, groups = _make_synthetic_dataset(seed=88, n_groups=20, per_group=4)
    train_pos = np.arange(0, 62)
    val_pos = np.arange(62, len(y))
    with pytest.raises(ValueError, match="group integrity violated"):
        s98r.run_outer_fold(
            X=X,
            y=y,
            train_pos=train_pos,
            val_pos=val_pos,
            outer_groups=groups,
            scheme="cv_scaffold",
            seed=42,
            fold_num=0,
            configs=_representative_configs(),
            fit_override=FAST_OVERRIDE,
        )


# ---------------------------------------------------------------------------
# 4. Checkpoint, resume & tamper detection
# ---------------------------------------------------------------------------
def test_checkpoint_resume_and_tamper_detection(tmp_path: Path):
    X, y, groups = _make_synthetic_dataset(seed=99, n_groups=30, per_group=4)
    lids, groups_map, splits_df = _make_splits_df(
        len(y), groups, scheme="cv_scaffold", seed=42
    )
    cfgs = _representative_configs()
    sig = s98r.configs_signature(cfgs)
    input_hashes = {"synthetic": "abc123"}

    ckpt_root = tmp_path / "checkpoints"
    _, folds_full = s98r.run_block(
        scheme="cv_scaffold",
        seed=42,
        ckpt_root=ckpt_root,
        X=X,
        y=y,
        dev_lids=lids,
        groups_map=groups_map,
        splits_df=splits_df,
        configs=cfgs,
        input_hashes=input_hashes,
        fit_override=FAST_OVERRIDE,
        verbose=False,
    )
    block_dir = ckpt_root / "block_cv_scaffold_s42"
    (block_dir / s98r.BLOCK_MANIFEST_FILE).unlink()
    (block_dir / "fold_4.json").unlink()

    manifest_resumed, folds_resumed = s98r.run_block(
        scheme="cv_scaffold",
        seed=42,
        ckpt_root=ckpt_root,
        X=X,
        y=y,
        dev_lids=lids,
        groups_map=groups_map,
        splits_df=splits_df,
        configs=cfgs,
        input_hashes=input_hashes,
        fit_override=FAST_OVERRIDE,
        verbose=False,
    )
    assert manifest_resumed["n_resumed_folds"] == 4
    assert len(manifest_resumed["fold_sha256"]) == 5
    for f0, f1 in zip(folds_full, folds_resumed):
        assert f0["global_winner_config_id"] == f1["global_winner_config_id"]
        assert np.allclose(
            f0["family_results"]["global_selected"]["val_probs_platt"],
            f1["family_results"]["global_selected"]["val_probs_platt"],
            atol=1e-15,
        )

    f0_path = block_dir / "fold_0.json"
    tampered = json.loads(f0_path.read_text(encoding="utf-8"))
    tampered["global_winner_config_id"] = "TAMPERED"
    f0_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        s98r.load_fold_checkpoint(
            f0_path, "cv_scaffold", 42, 0, signature=sig, input_hashes=input_hashes
        )


def test_import_safety_and_cli_no_run_flag():
    before_exists = STEP98_DIR.exists()
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import step98_models, step98_runner, importlib; "
        "importlib.import_module('098_model_benchmark'); print('imported ok')"
    )
    res = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "imported ok" in res.stdout

    cli = subprocess.run(
        [sys.executable, "-W", "error", "src/098_model_benchmark.py"],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 2
    assert "--run" in cli.stdout
    if not before_exists:
        assert not STEP98_DIR.exists()


# ---------------------------------------------------------------------------
# 5. Post-run artifact verification
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def s98_artifacts():
    if not (STEP98_DIR / "run_config.json").exists():
        pytest.skip("Step 9.8B artifacts not generated yet")
    return {
        "run_cfg": json.loads((STEP98_DIR / "run_config.json").read_text(encoding="utf-8")),
        "preds": pd.read_csv(STEP98_DIR / "predictions_model_comparison.csv"),
        "inner": pd.read_csv(STEP98_DIR / "inner_config_scores.csv"),
        "metrics": pd.read_csv(STEP98_DIR / "metrics_by_model.csv"),
        "metrics_agg": pd.read_csv(STEP98_DIR / "metrics_seedagg.csv"),
        "comp": pd.read_csv(STEP98_DIR / "baseline_comparison.csv"),
        "freq": pd.read_csv(STEP98_DIR / "model_selection_frequency.csv"),
        "cm": pd.read_csv(STEP98_DIR / "confusion_matrices.csv"),
        "bins": pd.read_csv(STEP98_DIR / "reliability_bins.csv"),
        "fold_meta": pd.read_csv(STEP98_DIR / "fold_metadata.csv"),
    }


class TestStep98Artifacts:
    def test_files_hashes_and_fit_counts(self, s98_artifacts):
        rc = s98_artifacts["run_cfg"]
        assert rc["step"] == "9.8B"
        assert rc["status"] == "complete"
        assert rc["fit_counts"]["planned_inner_fits"] == 75 * 16 * 5  # 6000
        assert rc["fit_counts"]["completed_inner_fits"] == 6000
        assert rc["fit_counts"]["planned_outer_refits"] == 75 * 6  # 450
        assert rc["fit_counts"]["completed_outer_refits"] == 450
        assert rc["fit_counts"]["failed_fits"] == 0
        assert rc["fit_counts"]["platt_fits"] == 450

        for fname in mod_098.OUTPUT_FILES:
            fpath = STEP98_DIR / fname
            assert fpath.exists() and fpath.stat().st_size > 0
            if fname != "run_config.json":
                assert s98r.sha256(fpath) == rc["output_sha256"][fname]

        assert s98r.sha256(pd_mod.SPLITS_PATH) == rc["input_sha256"]["splits.csv"]
        assert s98r.sha256(pd_mod.FINAL_PATH) == rc["input_sha256"]["parents_final.csv"]
        assert (
            s98r.sha256(pd_mod.RDKIT_PATH_PATH)
            == rc["input_sha256"]["features_rdkit_path.csv"]
        )

    def test_predictions_dev_only_and_bounded(self, s98_artifacts):
        preds = s98_artifacts["preds"]
        assert len(preds) == 7 * 15 * pd_mod.N_DEV  # 65,940
        splits = pd_mod.load_splits()
        dev_set = set(splits.loc[splits["role"] == "dev", "ltkb_id"])
        non_dev = set(splits.loc[splits["role"] != "dev", "ltkb_id"])
        assert set(preds["ltkb_id"]) == dev_set
        assert set(preds["ltkb_id"]).isdisjoint(non_dev)

        u_vals = preds["y_prob_uncalibrated"].to_numpy(dtype=float)
        assert np.isfinite(u_vals).all()
        assert (u_vals >= 0.0).all() and (u_vals <= 1.0).all()

        p_vals = preds["y_prob_platt"].to_numpy(dtype=float)
        assert np.isfinite(p_vals).all()
        assert (p_vals > 0.0).all() and (p_vals < 1.0).all()

    def test_metrics_recompute_exact_match(self, s98_artifacts):
        preds = s98_artifacts["preds"]
        metrics = s98_artifacts["metrics"]
        cm = s98_artifacts["cm"]
        bins = s98_artifacts["bins"]

        assert len(metrics) == 7 * 15 * 2  # 210
        assert ((cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"]) == pd_mod.N_DEV).all()
        for (_, _, _, _), grp in bins.groupby(["pipeline_name", "calibration", "scheme", "seed"]):
            assert grp["n"].sum() == pd_mod.N_DEV

        for _, row in metrics.iterrows():
            sub = preds[
                (preds["pipeline_name"] == row["pipeline_name"])
                & (preds["scheme"] == row["scheme"])
                & (preds["seed"] == row["seed"])
            ]
            col = "y_prob_uncalibrated" if row["calibration"] == "uncalibrated" else "y_prob_platt"
            m, _ = cu.compute_full_metrics(
                sub["y_true"].to_numpy(dtype=np.int64),
                sub[col].to_numpy(dtype=np.float64),
            )
            assert row["auroc"] == pytest.approx(m["auroc"], abs=1e-12)
            assert row["brier"] == pytest.approx(m["brier"], abs=1e-12)
            assert row["ece_10bin"] == pytest.approx(m["ece_10bin"], abs=1e-12)
            assert row["mcc"] == pytest.approx(m["mcc"], abs=1e-12)
