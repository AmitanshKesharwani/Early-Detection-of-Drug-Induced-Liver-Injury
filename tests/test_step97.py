"""Comprehensive unit, leakage, checkpoint, and artifact tests for Step 9.7."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, roc_auc_score

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

import calibration_utils as cu
import pipeline_data as pd_mod
import pipeline_model as pm_mod
import step97_runner as s97

mod_097 = importlib.import_module("097_e12_optimization")

STEP97_DIR = Path("data/processed/step97")


# ---------------------------------------------------------------------------
# Synthetic helpers (fast tests via fit_override={"n_estimators": 5})
# ---------------------------------------------------------------------------
def _make_synthetic_dataset(seed: int = 123, n_groups: int = 30, per_group: int = 4):
    """Build grouped binary classification matrix with constant & duplicate cols."""
    rng = np.random.default_rng(seed)
    n_samples = n_groups * per_group
    groups = np.repeat([f"G{g:02d}" for g in range(n_groups)], per_group)
    group_signal = rng.normal(0.0, 1.0, size=n_groups)
    logits = np.repeat(group_signal, per_group) + rng.normal(0.0, 0.5, size=n_samples)
    y = (logits > np.median(logits)).astype(np.int64)
    # Ensure exact balanced-ish nontrivial counts
    y[0] = 1
    y[-1] = 0

    X = rng.integers(0, 2, size=(n_samples, 30)).astype(np.float64)
    # Inject informative bits correlated with y
    for col in range(5):
        flip = rng.random(n_samples) < 0.25
        X[:, col] = np.where(flip, 1 - y, y)
    # Constant columns & exact duplicate column
    X[:, 25] = 0.0
    X[:, 26] = 1.0
    X[:, 27] = X[:, 0]
    return X, y, groups


def _make_splits_df(n_samples: int, groups: np.ndarray, scheme: str = "cv_scaffold", seed: int = 42):
    from sklearn.model_selection import StratifiedGroupKFold

    # Construct splits_df compatible with pipeline_data.get_fold_indices
    rng = np.random.default_rng(seed)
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
    return lids, y_dummy, groups_map, splits_df


def _small_configs() -> list[dict]:
    """Use C0, C1, C7 as representative baseline/complexity/weighted subset for fast E2E."""
    cfgs = s97.get_candidate_configs()
    return [cfgs[0], cfgs[1], cfgs[7]]


# ---------------------------------------------------------------------------
# 1. Configuration integrity & LightGBM compatibility
# ---------------------------------------------------------------------------
def test_candidate_configs_integrity():
    cfgs = s97.get_candidate_configs()
    assert len(cfgs) == 10
    assert [c["config_id"] for c in cfgs] == [f"C{i}" for i in range(10)]
    assert [c["config_index"] for c in cfgs] == list(range(10))

    c0 = cfgs[0]
    assert c0["hypothesis"] == "Baseline anchor (exact LGBM_PARAMS)"
    eff0 = s97.compose_effective_params(c0)
    assert eff0 == pm_mod.LGBM_PARAMS

    # Verify each hypothesis family is present
    hyp_prefixes = {c["hypothesis"].split(":")[0] for c in cfgs}
    assert hyp_prefixes == {
        "Baseline anchor (exact LGBM_PARAMS)",
        "A",
        "B",
        "C",
        "D",
    }
    # Check C7-C9 carry balanced class weights and C0-C6 carry None
    for c in cfgs[:7]:
        assert c["class_weight"] is None
    for c in cfgs[7:]:
        assert c["class_weight"] == "balanced"


def test_verify_base_params_and_compatibility():
    s97.verify_base_lgbm_params()
    s97.verify_lgbm_compatibility()


def test_invalid_config_rejected():
    bad = dict(s97.get_candidate_configs()[0])
    bad["config_id"] = "C99"
    with pytest.raises(ValueError):
        s97.validate_step97_config(bad)

    bad2 = dict(s97.get_candidate_configs()[1])
    bad2["n_estimators"] = 0
    with pytest.raises(ValueError):
        s97.validate_step97_config(bad2)


# ---------------------------------------------------------------------------
# 2. Pure argmax(mean_inner_fold_auroc) & deterministic tie-breaking
# ---------------------------------------------------------------------------
def test_select_winner_pure_argmax_no_parsimony_margin():
    # C0 = 0.7000, C3 = 0.7001 -> C3 MUST win even though delta is only 0.0001
    records = [
        {"config_id": "C0", "config_index": 0, "mean_inner_fold_auroc": 0.7000},
        {"config_id": "C1", "config_index": 1, "mean_inner_fold_auroc": 0.6950},
        {"config_id": "C3", "config_index": 3, "mean_inner_fold_auroc": 0.7001},
    ]
    winner = s97.select_winner(records)
    assert winner["config_id"] == "C3"


def test_select_winner_exact_tie_breaks_for_c0_then_lowest_index():
    # Tie involving C0 -> C0 wins regardless of input list order
    records_c0 = [
        {"config_id": "C4", "config_index": 4, "mean_inner_fold_auroc": 0.7250},
        {"config_id": "C0", "config_index": 0, "mean_inner_fold_auroc": 0.7250},
        {"config_id": "C2", "config_index": 2, "mean_inner_fold_auroc": 0.7100},
    ]
    assert s97.select_winner(records_c0)["config_id"] == "C0"

    # Tie between non-C0 candidates -> lowest config_index wins
    records_non_c0 = [
        {"config_id": "C5", "config_index": 5, "mean_inner_fold_auroc": 0.7300},
        {"config_id": "C2", "config_index": 2, "mean_inner_fold_auroc": 0.7300},
        {"config_id": "C0", "config_index": 0, "mean_inner_fold_auroc": 0.7100},
    ]
    assert s97.select_winner(records_non_c0)["config_id"] == "C2"


def test_select_winner_rejects_nonfinite():
    records = [
        {"config_id": "C0", "config_index": 0, "mean_inner_fold_auroc": float("nan")},
    ]
    with pytest.raises(ValueError):
        s97.select_winner(records)


# ---------------------------------------------------------------------------
# 3. Leakage-safe nested CV, zero outer-val dependence, inner group integrity
# ---------------------------------------------------------------------------
def test_run_outer_fold_zero_leakage_and_outer_val_invariance():
    X, y, groups = _make_synthetic_dataset(seed=77, n_groups=30, per_group=4)
    # Construct clean outer train/val split by group
    val_mask = np.isin(groups, ["G00", "G01", "G02", "G03", "G04", "G05"])
    train_pos = np.where(~val_mask)[0]
    val_pos = np.where(val_mask)[0]

    # Verify outer group disjointness
    assert set(groups[train_pos]).isdisjoint(set(groups[val_pos]))

    # Verify inner folds preserve groups strictly
    iseed = cu.inner_seed_for("cv_scaffold", 42, 0)
    inner_folds = cu.build_inner_folds(
        groups=groups[train_pos], y=y[train_pos], inner_seed=iseed, n_splits=5
    )
    assert len(inner_folds) == 5
    for itr, iva in inner_folds:
        assert set(groups[train_pos][itr]).isdisjoint(set(groups[train_pos][iva]))

    cfgs = _small_configs()
    res1 = s97.run_outer_fold(
        X=X,
        y=y,
        train_pos=train_pos,
        val_pos=val_pos,
        outer_groups=groups,
        scheme="cv_scaffold",
        seed=42,
        fold_num=0,
        configs=cfgs,
        fit_override={"n_estimators": 5},
    )

    # Corrupt outer-validation labels completely (invert them while keeping non-degenerate)
    y_flipped = y.copy()
    y_flipped[val_pos] = 1 - y_flipped[val_pos]
    res2 = s97.run_outer_fold(
        X=X,
        y=y_flipped,
        train_pos=train_pos,
        val_pos=val_pos,
        outer_groups=groups,
        scheme="cv_scaffold",
        seed=42,
        fold_num=0,
        configs=cfgs,
        fit_override={"n_estimators": 5},
    )

    # Outer validation labels MUST NOT affect winner, inner scores, calibrator, or predicted probs
    assert res1["winner_config_id"] == res2["winner_config_id"]
    assert res1["platt_coef"] == pytest.approx(res2["platt_coef"], abs=0.0)
    assert res1["platt_intercept"] == pytest.approx(res2["platt_intercept"], abs=0.0)
    assert np.allclose(res1["val_probs_raw"], res2["val_probs_raw"], atol=1e-15)
    assert np.allclose(res1["val_probs_platt"], res2["val_probs_platt"], atol=1e-15)
    assert res1["n_const_removed"] >= 2
    assert res1["n_dup_removed"] >= 1
    assert res1["n_inner_fits"] == 5 * len(cfgs)
    assert res1["n_outer_fits"] == 1


def test_run_outer_fold_rejects_group_leakage():
    X, y, groups = _make_synthetic_dataset(seed=88, n_groups=20, per_group=4)
    # Break group integrity intentionally across train/val
    train_pos = np.arange(0, 62)
    val_pos = np.arange(62, len(y))
    with pytest.raises(ValueError, match="group integrity violated"):
        s97.run_outer_fold(
            X=X,
            y=y,
            train_pos=train_pos,
            val_pos=val_pos,
            outer_groups=groups,
            scheme="cv_scaffold",
            seed=42,
            fold_num=0,
            configs=_small_configs(),
            fit_override={"n_estimators": 5},
        )


# ---------------------------------------------------------------------------
# 4. Atomic checkpointing, resume equivalence, and corruption guards
# ---------------------------------------------------------------------------
def test_checkpoint_resume_and_tamper_detection(tmp_path: Path):
    X, y, groups = _make_synthetic_dataset(seed=99, n_groups=30, per_group=4)
    lids, _ydummy, groups_map, splits_df = _make_splits_df(
        len(y), groups, scheme="cv_scaffold", seed=42
    )
    cfgs = _small_configs()
    sig = s97.configs_signature(cfgs)
    input_hashes = {"synthetic": "abc123"}

    ckpt_root = tmp_path / "checkpoints"
    manifest_full, folds_full = s97.run_block(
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
        fit_override={"n_estimators": 5},
        verbose=False,
    )
    assert manifest_full["status"] == "complete"
    assert len(folds_full) == 5

    # Simulate partial crash: remove block manifest + fold_4 checkpoint, then resume
    block_dir = ckpt_root / "block_cv_scaffold_s42"
    (block_dir / s97.BLOCK_MANIFEST_FILE).unlink()
    (block_dir / "fold_4.json").unlink()

    manifest_resumed, folds_resumed = s97.run_block(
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
        fit_override={"n_estimators": 5},
        verbose=False,
    )
    assert len(manifest_resumed["fold_sha256"]) == 5
    assert manifest_resumed["n_resumed_folds"] == 4
    for f0, f1 in zip(folds_full, folds_resumed):
        assert f0["winner_config_id"] == f1["winner_config_id"]
        assert np.allclose(f0["val_probs_raw"], f1["val_probs_raw"], atol=1e-15)
        assert np.allclose(f0["val_probs_platt"], f1["val_probs_platt"], atol=1e-15)

    # Tamper with fold_0.json payload -> must raise ValueError, never silently rerun
    f0_path = block_dir / "fold_0.json"
    bad_payload = json.loads(f0_path.read_text(encoding="utf-8"))
    bad_payload["winner_config_id"] = "TAMPERED"
    f0_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        s97.load_fold_checkpoint(
            f0_path, "cv_scaffold", 42, 0, signature=sig, input_hashes=input_hashes
        )


def test_overwrite_guard_behavior(tmp_path: Path):
    # Empty directory -> allowed
    mod_097.check_overwrite_guard(tmp_path)
    # Only checkpoints/ subdir -> allowed (resume)
    (tmp_path / "checkpoints").mkdir()
    mod_097.check_overwrite_guard(tmp_path)
    # Unexpected stray file -> blocked
    stray = tmp_path / "stray.txt"
    stray.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        mod_097.check_overwrite_guard(tmp_path)
    stray.unlink()
    # Completed run_config.json -> blocked
    (tmp_path / "run_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        mod_097.check_overwrite_guard(tmp_path)


# ---------------------------------------------------------------------------
# 5. Import safety & CLI guard
# ---------------------------------------------------------------------------
def test_import_safety_and_cli_no_run_flag():
    before_exists = STEP97_DIR.exists()
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import step97_runner; import importlib; importlib.import_module('097_e12_optimization'); "
        "print('imported ok')"
    )
    res = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "imported ok" in res.stdout

    # Calling without --run exits cleanly with code 2 and does not fit models
    cli_res = subprocess.run(
        [sys.executable, "-W", "error", "src/097_e12_optimization.py"],
        capture_output=True,
        text=True,
    )
    assert cli_res.returncode == 2
    assert "--run" in cli_res.stdout
    if not before_exists:
        assert not STEP97_DIR.exists()


# ---------------------------------------------------------------------------
# 6. Post-run verification on real Step 9.7 artifacts (module-level fixtures)
# ---------------------------------------------------------------------------
def _require_artifacts() -> None:
    if not (STEP97_DIR / "run_config.json").exists():
        pytest.skip("Step 9.7 artifacts not generated yet")


@pytest.fixture(scope="module")
def s97_artifacts():
    _require_artifacts()
    run_cfg = json.loads((STEP97_DIR / "run_config.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(STEP97_DIR / "predictions_tuned_E12.csv")
    inner = pd.read_csv(STEP97_DIR / "inner_config_scores.csv")
    metrics = pd.read_csv(STEP97_DIR / "metrics_summary.csv")
    metrics_agg = pd.read_csv(STEP97_DIR / "metrics_summary_seedagg.csv")
    comp = pd.read_csv(STEP97_DIR / "baseline_comparison.csv")
    cm = pd.read_csv(STEP97_DIR / "confusion_matrices.csv")
    bins = pd.read_csv(STEP97_DIR / "reliability_bins.csv")
    fold_meta = pd.read_csv(STEP97_DIR / "fold_metadata.csv")
    return {
        "run_cfg": run_cfg,
        "preds": preds,
        "inner": inner,
        "metrics": metrics,
        "metrics_agg": metrics_agg,
        "comp": comp,
        "cm": cm,
        "bins": bins,
        "fold_meta": fold_meta,
    }


class TestStep97Artifacts:
    def test_required_files_and_hashes(self, s97_artifacts):
        run_cfg = s97_artifacts["run_cfg"]
        assert run_cfg["step"] == "9.7"
        assert run_cfg["status"] == "complete"
        assert run_cfg["fit_counts"] == {
            "inner_fits": 3750,
            "outer_refits": 75,
            "total_lgbm_fits": 3825,
            "platt_fits": 75,
        }
        for fname in mod_097.OUTPUT_FILES:
            fpath = STEP97_DIR / fname
            assert fpath.exists(), f"Missing output file: {fpath}"
            assert fpath.stat().st_size > 0
            if fname != "run_config.json":
                assert s97.sha256(fpath) == run_cfg["output_sha256"][fname]

        # Input hashes still match current files on disk
        assert s97.sha256(pd_mod.SPLITS_PATH) == run_cfg["input_sha256"]["splits.csv"]
        assert s97.sha256(pd_mod.FINAL_PATH) == run_cfg["input_sha256"]["parents_final.csv"]
        assert (
            s97.sha256(pd_mod.RDKIT_PATH_PATH)
            == run_cfg["input_sha256"]["features_rdkit_path.csv"]
        )

    def test_predictions_dev_only_and_bounded(self, s97_artifacts):
        preds = s97_artifacts["preds"]
        assert len(preds) == 15 * pd_mod.N_DEV  # 9420
        assert set(preds["scheme"]) == set(pd_mod.VALID_SCHEMES)
        assert set(preds["seed"]) == set(pd_mod.VALID_SEEDS)

        splits = pd_mod.load_splits()
        dev_set = set(splits.loc[splits["role"] == "dev", "ltkb_id"])
        non_dev_set = set(splits.loc[splits["role"] != "dev", "ltkb_id"])
        assert set(preds["ltkb_id"]) == dev_set
        assert set(preds["ltkb_id"]).isdisjoint(non_dev_set)

        for col in ("y_prob_uncalibrated", "y_prob_platt"):
            vals = preds[col].to_numpy(dtype=float)
            assert np.isfinite(vals).all()
            assert (vals > 0.0).all() and (vals < 1.0).all()

        # Verify each (scheme, seed) covers all 628 dev drugs exactly once
        for (scheme, seed), grp in preds.groupby(["scheme", "seed"]):
            assert len(grp) == pd_mod.N_DEV, f"Count mismatch in {(scheme, seed)}"
            assert grp["ltkb_id"].nunique() == pd_mod.N_DEV

    def test_inner_selection_pure_argmax_and_fold_metadata(self, s97_artifacts):
        inner = s97_artifacts["inner"]
        fold_meta = s97_artifacts["fold_meta"]
        assert len(inner) == 75 * 10
        assert len(fold_meta) == 75
        assert (fold_meta["n_inner_fits"] == 50).all()
        assert (fold_meta["n_outer_fits"] == 1).all()
        assert (fold_meta["platt_converged"] == True).all()  # noqa: E712
        assert (fold_meta["platt_coef"] > 0.0).all()

        # Re-verify pure argmax(mean_inner_fold_auroc) on every single outer fold
        for (scheme, seed, fold), grp in inner.groupby(["scheme", "seed", "fold"]):
            assert len(grp) == 10
            winners = grp[grp["is_winner"] == True]  # noqa: E712
            assert len(winners) == 1
            w = winners.iloc[0]
            max_auroc = grp["mean_inner_fold_auroc"].max()
            assert w["mean_inner_fold_auroc"] == pytest.approx(max_auroc, abs=1e-12)
            # Check deterministic tie-break
            tied = grp[grp["mean_inner_fold_auroc"] == max_auroc]
            if len(tied) > 1:
                if "C0" in set(tied["config_id"]):
                    assert w["config_id"] == "C0"
                else:
                    assert w["config_index"] == tied["config_index"].min()

            # Cross-check against fold_metadata
            fm = fold_meta[
                (fold_meta["scheme"] == scheme)
                & (fold_meta["seed"] == seed)
                & (fold_meta["fold"] == fold)
            ].iloc[0]
            assert fm["winner_config_id"] == w["config_id"]
            assert fm["winner_mean_inner_fold_auroc"] == pytest.approx(
                w["mean_inner_fold_auroc"], abs=1e-12
            )

    def test_metrics_recompute_exact_match_and_confusion_bins(self, s97_artifacts):
        preds = s97_artifacts["preds"]
        metrics = s97_artifacts["metrics"]
        metrics_agg = s97_artifacts["metrics_agg"]
        cm = s97_artifacts["cm"]
        bins = s97_artifacts["bins"]

        assert len(metrics) == 30
        assert len(metrics_agg) == 6
        assert len(cm) == 30
        assert len(bins) == 30 * cu.ECE_N_BINS

        assert ((cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"]) == pd_mod.N_DEV).all()
        for (_, _, _), grp in bins.groupby(["method", "scheme", "seed"]):
            assert grp["n"].sum() == pd_mod.N_DEV

        # Exact metric recomputation check from saved predictions CSV
        for _, row in metrics.iterrows():
            sub = preds[
                (preds["scheme"] == row["scheme"]) & (preds["seed"] == row["seed"])
            ]
            col = "y_prob_uncalibrated" if row["method"] == "uncalibrated" else "y_prob_platt"
            y_t = sub["y_true"].to_numpy(dtype=np.int64)
            y_p = sub[col].to_numpy(dtype=np.float64)
            m, _ = cu.compute_full_metrics(y_t, y_p)
            assert row["auroc"] == pytest.approx(m["auroc"], abs=1e-12)
            assert row["auprc"] == pytest.approx(m["auprc"], abs=1e-12)
            assert row["brier"] == pytest.approx(m["brier"], abs=1e-12)
            assert row["log_loss"] == pytest.approx(m["log_loss"], abs=1e-12)
            assert row["ece_10bin"] == pytest.approx(m["ece_10bin"], abs=1e-12)
            assert row["mcc"] == pytest.approx(m["mcc"], abs=1e-12)
            assert row["balanced_accuracy"] == pytest.approx(
                m["balanced_accuracy"], abs=1e-12
            )

    def test_baseline_comparison_structure(self, s97_artifacts):
        comp = s97_artifacts["comp"]
        assert len(comp) == 6  # 3 schemes * 2 comparisons (uncalibrated, platt)
        assert set(comp["scheme"]) == set(pd_mod.VALID_SCHEMES)
        assert set(comp["comparison"]) == {
            "tuned_uncalibrated_minus_baseline_uncalibrated",
            "tuned_platt_minus_baseline_platt",
        }
        for col in ("delta_auroc_mean", "delta_brier_mean", "delta_ece_10bin_mean"):
            assert np.isfinite(comp[col]).all()
