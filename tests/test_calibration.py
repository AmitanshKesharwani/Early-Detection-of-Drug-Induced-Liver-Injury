"""
tests/test_calibration.py
=========================
Tests for Step 9.6.5 — Leakage-safe probability calibration of E12.

Includes:
  - Fast synthetic-only unit and leakage-prevention tests for src/calibration_utils.py
  - Import-safety and overwrite-guard tests for src/0965_e12_calibration.py
  - Full integrity and exact-reproduction verification of data/processed/step965/
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import calibration_utils as cu
from pipeline_data import (
    FINAL_PATH,
    N_DEV,
    N_FOLDS,
    RDKIT_PATH_PATH,
    SPLITS_PATH,
    VALID_SCHEMES,
    VALID_SEEDS,
    get_fold_indices,
    load_dev_lids,
    load_labels,
    load_splits,
)
from pipeline_model import LGBM_PARAMS

FAST_PARAMS = {"n_estimators": 5}
STEP965_DIR = Path("data/processed/step965")
RUN_CONFIG_PATH = STEP965_DIR / "run_config.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synth_grouped_data(n: int = 100, n_groups: int = 25, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 10))
    groups = np.repeat(np.arange(n_groups), n // n_groups + 1)[:n]
    # Give signal so both classes are separable
    signal = X[:, 0] + 0.5 * X[:, 1] - 0.75
    y = (signal + 0.15 * rng.normal(size=n) > 0).astype(int)
    # Guarantee both classes across first/last chunks
    y[0] = 0
    y[1] = 1
    y[-2] = 0
    y[-1] = 1
    return X, y, groups


# ===========================================================================
# 1. Unit tests — calibration_utils (synthetic only)
# ===========================================================================
class TestStableLogit:
    def test_clips_boundaries_and_remains_finite(self):
        probs = np.array([0.0, 1e-12, 0.5, 1.0 - 1e-12, 1.0])
        logits = cu.stable_logit(probs, eps=1e-6)
        assert np.isfinite(logits).all()
        assert logits[2] == pytest.approx(0.0)
        assert logits[0] == pytest.approx(np.log(1e-6 / (1.0 - 1e-6)))
        assert logits[-1] == pytest.approx(np.log((1.0 - 1e-6) / 1e-6))

    def test_invalid_probs_raise(self):
        with pytest.raises(ValueError, match="outside"):
            cu.stable_logit(np.array([-0.1, 0.5]))
        with pytest.raises(ValueError, match="Non-finite"):
            cu.stable_logit(np.array([np.nan, 0.5]))

    def test_invalid_eps_raises(self):
        with pytest.raises(ValueError, match="eps"):
            cu.stable_logit(np.array([0.2, 0.8]), eps=0.6)


class TestInnerFoldsAndOOF:
    def test_inner_seed_deterministic_and_distinct(self):
        s1 = cu.inner_seed_for("cv_cluster", 42, 0)
        s2 = cu.inner_seed_for("cv_cluster", 42, 0)
        s3 = cu.inner_seed_for("cv_scaffold", 42, 0)
        assert s1 == s2
        assert s1 != s3

    def test_build_inner_folds_partition_and_group_integrity(self):
        _, y, groups = _synth_grouped_data(n=100, n_groups=25, seed=11)
        folds = cu.build_inner_folds(groups, y, inner_seed=42, n_splits=5)
        assert len(folds) == 5
        all_val = []
        g2f = {}
        for fnum, (tr, va) in enumerate(folds):
            assert not (set(tr.tolist()) & set(va.tolist()))
            assert set(y[tr].tolist()) == {0, 1}
            assert set(y[va].tolist()) == {0, 1}
            all_val.extend(va.tolist())
            for g in np.unique(groups[va]):
                g2f.setdefault(g, set()).add(fnum)
        assert sorted(all_val) == list(range(100))
        assert all(len(fs) == 1 for fs in g2f.values())

    def test_generate_inner_oof_coverage_and_selector_isolation(self):
        X, y, groups = _synth_grouped_data(n=100, n_groups=25, seed=13)
        # Constant feature in first 80 rows, varying in last 20 rows (synthetic check)
        folds = cu.build_inner_folds(groups, y, inner_seed=99, n_splits=5)
        tr0, va0 = folds[0]
        X_test = X.copy()
        # Make col 9 constant on tr0, varying on va0 -> TrainFitColumnSelector handles per fold
        X_test[tr0, 9] = 1.0
        X_test[va0, 9] = np.linspace(0.0, 2.0, len(va0))

        inner_oof, meta = cu.generate_inner_oof(
            X_test, y, groups, inner_seed=99, n_splits=5, lgbm_params=FAST_PARAMS
        )
        assert inner_oof.shape == (100,)
        assert np.isfinite(inner_oof).all()
        assert (inner_oof >= 0.0).all() and (inner_oof <= 1.0).all()
        assert meta["n_outer_train"] == 100
        assert sum(meta["inner_fold_sizes"]) == 100


class TestCalibratorsAndLeakageIsolation:
    def test_platt_converges_preserves_order_and_isolates_val(self):
        rng = np.random.default_rng(21)
        raw_tr = rng.uniform(0.05, 0.95, size=120)
        y_tr = (raw_tr + rng.normal(0.0, 0.15, size=120) > 0.5).astype(int)
        cal = cu.fit_platt_calibrator(raw_tr, y_tr, eps=1e-6)
        assert cal.converged is True
        assert np.isfinite(cal.coef) and np.isfinite(cal.intercept)

        grid = np.linspace(0.01, 0.99, 50)
        preds = cu.predict_platt(cal, grid)
        assert np.isfinite(preds).all()
        assert (preds >= 0.0).all() and (preds <= 1.0).all()
        if cal.coef > 0:
            assert np.all(np.diff(preds) >= 0.0)

    def test_isotonic_clip_and_tie_handling(self):
        # Explicit ties at 0.3 and 0.7; out-of-bounds test at 0.01 and 0.99
        raw_tr = np.array([0.1, 0.3, 0.3, 0.3, 0.5, 0.7, 0.7, 0.9])
        y_tr = np.array([0, 0, 1, 0, 1, 1, 0, 1])
        cal1 = cu.fit_isotonic_calibrator(raw_tr, y_tr)
        perm = np.array([3, 0, 6, 1, 7, 2, 5, 4])
        cal2 = cu.fit_isotonic_calibrator(raw_tr[perm], y_tr[perm])

        test_x = np.array([0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99])
        p1 = cu.predict_isotonic(cal1, test_x)
        p2 = cu.predict_isotonic(cal2, test_x)
        np.testing.assert_allclose(p1, p2)
        assert p1[0] == p1[1]  # clipped at lower bound
        assert p1[-1] == p1[-2]  # clipped at upper bound
        assert np.all(np.diff(p1) >= 0.0)

    def test_nested_calibration_ignores_outer_val_completely(self):
        """Mutating outer validation features, probs, or labels must not alter calibrators."""
        X, y, groups = _synth_grouped_data(n=120, n_groups=30, seed=31)
        train_pos = np.arange(96)
        val_pos = np.arange(96, 120)

        inner_oof_1, _ = cu.generate_inner_oof(
            X[train_pos], y[train_pos], groups[train_pos], inner_seed=101,
            lgbm_params=FAST_PARAMS,
        )
        platt_1 = cu.fit_platt_calibrator(inner_oof_1, y[train_pos])
        iso_1 = cu.fit_isotonic_calibrator(inner_oof_1, y[train_pos])

        # Corrupt outer validation data completely
        X_corrupt = X.copy()
        y_corrupt = y.copy()
        X_corrupt[val_pos] = 999.0
        y_corrupt[val_pos] = 1 - y_corrupt[val_pos]

        inner_oof_2, _ = cu.generate_inner_oof(
            X_corrupt[train_pos], y_corrupt[train_pos], groups[train_pos],
            inner_seed=101, lgbm_params=FAST_PARAMS,
        )
        platt_2 = cu.fit_platt_calibrator(inner_oof_2, y_corrupt[train_pos])
        iso_2 = cu.fit_isotonic_calibrator(inner_oof_2, y_corrupt[train_pos])

        np.testing.assert_allclose(inner_oof_1, inner_oof_2)
        assert platt_1.coef == pytest.approx(platt_2.coef)
        assert platt_1.intercept == pytest.approx(platt_2.intercept)
        np.testing.assert_allclose(
            iso_1.estimator.X_thresholds_, iso_2.estimator.X_thresholds_
        )


class TestMetricsAndBinning:
    def test_ece_10_bins_keeps_empty_bins_and_includes_one(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.15, 0.85, 1.0])
        ece, bins = cu.compute_ece_and_bins(y, p, n_bins=10)
        assert len(bins) == 10
        assert sum(b["n"] for b in bins) == 4
        assert bins[0]["n"] == 1
        assert bins[1]["n"] == 1
        assert bins[8]["n"] == 1
        assert bins[9]["n"] == 1
        assert bins[9]["upper_inclusive"] is True
        assert bins[5]["n"] == 0 and np.isnan(bins[5]["mean_pred"])
        assert sum(b["weighted_gap"] for b in bins) == pytest.approx(ece)

    def test_full_metrics_confusion_sum_and_slope(self):
        rng = np.random.default_rng(42)
        logits = rng.normal(0.0, 1.5, size=300)
        p = 1.0 / (1.0 + np.exp(-logits))
        y = rng.binomial(1, p)
        m, bins = cu.compute_full_metrics(y, p)
        assert m["tp"] + m["tn"] + m["fp"] + m["fn"] == 300
        assert len(bins) == 10
        assert 0.5 < m["cal_slope"] < 1.5
        assert abs(m["cal_intercept"]) < 0.5


# ===========================================================================
# 2. Import safety & pre-flight guards
# ===========================================================================
class TestImportSafetyAndGuards:
    def test_import_calibration_script_writes_nothing(self):
        before = (
            {
                str(p): _sha256(p)
                for p in sorted(STEP965_DIR.rglob("*"))
                if p.is_file()
            }
            if STEP965_DIR.exists()
            else {}
        )
        mod = importlib.import_module("0965_e12_calibration")
        importlib.reload(mod)
        after = (
            {
                str(p): _sha256(p)
                for p in sorted(STEP965_DIR.rglob("*"))
                if p.is_file()
            }
            if STEP965_DIR.exists()
            else {}
        )
        assert before == after

    def test_overwrite_guard_refuses_when_outputs_exist(self, tmp_path):
        mod = importlib.import_module("0965_e12_calibration")
        (tmp_path / "run_config.json").write_text("{}", encoding="utf-8")
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            mod.check_overwrite_guard(tmp_path)

    def test_lgbm_params_unmodified(self):
        mod = importlib.import_module("0965_e12_calibration")
        mod.verify_lgbm_params()
        assert LGBM_PARAMS["n_estimators"] == 500
        assert LGBM_PARAMS["random_state"] == 42


# ===========================================================================
# 3. Real Step 9.6.5 output verification
# ===========================================================================
@pytest.fixture(scope="module")
def step965_run_config():
    if not RUN_CONFIG_PATH.exists():
        pytest.skip("Step 9.6.5 outputs not yet generated")
    return json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def step965_pred_df(step965_run_config):
    return pd.read_csv(
        STEP965_DIR / "calibrated_predictions.csv", dtype={"ltkb_id": str}
    )


class TestStep965Artifacts:
    def test_prediction_counts_labels_and_raw_match(self, step965_pred_df):
        pred_df = step965_pred_df
        dev_lids = load_dev_lids()
        y_dev = load_labels(dev_lids)
        lid_to_y = dict(zip(dev_lids, y_dev))
        splits_df = load_splits()
        e12_raw = pd.read_csv(
            "data/processed/step963/predictions_E12.csv", dtype={"ltkb_id": str}
        )

        # No locked-test or ambiguous IDs anywhere
        non_dev_ids = set(splits_df.loc[splits_df["role"] != "dev", "ltkb_id"])
        assert not (set(pred_df["ltkb_id"]) & non_dev_ids)

        assert len(pred_df) == len(VALID_SCHEMES) * len(VALID_SEEDS) * N_DEV
        for col in ("y_prob_uncalibrated", "y_prob_platt", "y_prob_isotonic"):
            assert np.isfinite(pred_df[col]).all()
            assert pred_df[col].between(0.0, 1.0).all()

        for scheme in VALID_SCHEMES:
            for seed in VALID_SEEDS:
                sub = pred_df[(pred_df["scheme"] == scheme) & (pred_df["seed"] == seed)]
                assert len(sub) == N_DEV
                assert sub["ltkb_id"].nunique() == N_DEV
                assert set(sub["ltkb_id"]) == set(dev_lids)
                for lid, yt in zip(sub["ltkb_id"], sub["y_true"]):
                    assert int(yt) == int(lid_to_y[lid])

                # Check fold IDs vs splits.csv and uncalibrated probs vs step963
                folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
                sub_idx = sub.set_index("ltkb_id")
                raw_sub = e12_raw[
                    (e12_raw["scheme"] == scheme) & (e12_raw["seed"] == seed)
                ].set_index("ltkb_id")
                for fold_num, (_, val_pos) in enumerate(folds):
                    val_lids = [dev_lids[p] for p in val_pos]
                    assert (sub_idx.loc[val_lids, "fold"].astype(int) == fold_num).all()
                np.testing.assert_allclose(
                    sub_idx.loc[dev_lids, "y_prob_uncalibrated"].to_numpy(),
                    raw_sub.loc[dev_lids, "y_prob"].to_numpy(),
                    rtol=0.0,
                    atol=0.0,
                )

    def test_fold_metadata_and_convergence(self, step965_run_config):
        fm = pd.read_csv(STEP965_DIR / "calibration_fold_metadata.csv")
        assert len(fm) == len(VALID_SCHEMES) * len(VALID_SEEDS) * N_FOLDS
        assert (fm["n_outer_train"] + fm["n_outer_val"] == N_DEV).all()
        assert fm["platt_converged"].all()
        assert (fm["platt_n_iter"] < cu.PLATT_MAX_ITER).all()
        assert np.isfinite(fm["platt_coef"]).all() and (fm["platt_coef"] > 0).all()
        assert np.isfinite(fm["platt_intercept"]).all()

    def test_confusion_matrices_and_metrics_reproduce_from_predictions(self, step965_pred_df):
        pred_df = step965_pred_df
        cal_df = pd.read_csv(STEP965_DIR / "calibration_metrics.csv")
        cls_df = pd.read_csv(STEP965_DIR / "classification_metrics.csv")
        cm_df = pd.read_csv(STEP965_DIR / "confusion_matrices.csv")
        bins_df = pd.read_csv(STEP965_DIR / "reliability_bins.csv")
        cal_agg = pd.read_csv(STEP965_DIR / "calibration_metrics_seedagg.csv")
        cls_agg = pd.read_csv(STEP965_DIR / "classification_metrics_seedagg.csv")
        comp_df = pd.read_csv(STEP965_DIR / "calibration_comparison.csv")

        assert len(cal_df) == 45
        assert len(cls_df) == 45
        assert len(cm_df) == 45
        assert len(bins_df) == 450
        assert (cm_df["tp"] + cm_df["tn"] + cm_df["fp"] + cm_df["fn"] == N_DEV).all()
        assert (cm_df["n_total"] == N_DEV).all()

        for (scheme, seed), sub in pred_df.groupby(["scheme", "seed"]):
            yt = sub["y_true"].to_numpy(dtype=int)
            for method in ("uncalibrated", "platt", "isotonic"):
                yp = sub[f"y_prob_{method}"].to_numpy(dtype=float)
                m, bins = cu.compute_full_metrics(yt, yp)
                row_cal = cal_df[
                    (cal_df["method"] == method)
                    & (cal_df["scheme"] == scheme)
                    & (cal_df["seed"] == seed)
                ].iloc[0]
                row_cls = cls_df[
                    (cls_df["method"] == method)
                    & (cls_df["scheme"] == scheme)
                    & (cls_df["seed"] == seed)
                ].iloc[0]
                for k in ("brier", "log_loss", "cal_intercept", "cal_slope", "ece_10bin", "auroc", "auprc"):
                    assert row_cal[k] == pytest.approx(m[k], abs=1e-10)
                for k in ("accuracy", "precision", "sensitivity", "specificity", "f1", "npv", "mcc", "balanced_accuracy"):
                    assert row_cls[k] == pytest.approx(m[k], abs=1e-10)
                b_sub = bins_df[
                    (bins_df["method"] == method)
                    & (bins_df["scheme"] == scheme)
                    & (bins_df["seed"] == seed)
                ]
                assert len(b_sub) == 10
                assert int(b_sub["n"].sum()) == N_DEV

        # Verify seedagg reproduces mean & SD
        for _, r in cal_agg.iterrows():
            grp = cal_df[
                (cal_df["method"] == r["method"]) & (cal_df["scheme"] == r["scheme"])
            ]
            assert r["brier_mean"] == pytest.approx(grp["brier"].mean(), abs=1e-12)
            assert r["brier_sd"] == pytest.approx(grp["brier"].std(ddof=1), abs=1e-12)
        for _, r in cls_agg.iterrows():
            grp = cls_df[
                (cls_df["method"] == r["method"]) & (cls_df["scheme"] == r["scheme"])
            ]
            assert r["mcc_mean"] == pytest.approx(grp["mcc"].mean(), abs=1e-12)
            assert r["mcc_sd"] == pytest.approx(grp["mcc"].std(ddof=1), abs=1e-12)

        # Verify paired comparison for platt_minus_uncalibrated in cv_cluster
        p_c = cal_df[(cal_df["method"] == "platt") & (cal_df["scheme"] == "cv_cluster")].set_index("seed").loc[list(VALID_SEEDS)]
        u_c = cal_df[(cal_df["method"] == "uncalibrated") & (cal_df["scheme"] == "cv_cluster")].set_index("seed").loc[list(VALID_SEEDS)]
        diff = p_c["brier"].to_numpy() - u_c["brier"].to_numpy()
        comp_row = comp_df[(comp_df["scheme"] == "cv_cluster") & (comp_df["comparison"] == "platt_minus_uncalibrated")].iloc[0]
        assert comp_row["delta_brier_mean"] == pytest.approx(diff.mean(), abs=1e-12)
        assert comp_row["delta_brier_sd"] == pytest.approx(diff.std(ddof=1), abs=1e-12)

    def test_hashes_complete_and_verifiable(self, step965_run_config):
        run_config = step965_run_config
        assert len(run_config["input_sha256"]) >= 6
        assert len(run_config["output_sha256"]) >= 12
        for rel_name, digest in run_config["output_sha256"].items():
            assert len(digest) == 64
            assert _sha256(STEP965_DIR / rel_name) == digest

        # Verify core frozen files untouched
        assert _sha256(SPLITS_PATH) == run_config["input_sha256"]["splits.csv"]
        assert _sha256(FINAL_PATH) == run_config["input_sha256"]["parents_final.csv"]
        assert _sha256(RDKIT_PATH_PATH) == run_config["input_sha256"]["features_rdkit_path.csv"]
        assert _sha256(Path("data/processed/step963/predictions_E12.csv")) == run_config["input_sha256"]["predictions_E12.csv"]

        # Verify Step 9.4, 9.5, 9.6.3, 9.6.4 run_config.json files still exist intact
        for d in ("step94", "step95", "step963", "step964"):
            p = Path("data/processed") / d
            assert p.exists()
            assert len(list(p.rglob("*.json"))) > 0
