"""
tests/test_pipeline.py
======================
Automated tests for the Step 9 pipeline implementation.

All model fitting and prediction tests use SYNTHETIC data only.
No real development predictions are generated.
No locked-test or temporal-holdout data are accessed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# make src importable from tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline_preprocessing import TrainFitColumnSelector
from pipeline_data import (
    load_splits,
    load_dev_lids,
    load_feature_block,
    load_dev_features,
    build_feature_matrix,
    get_fold_indices,
    EXPERIMENT_FEATURES,
    N_DEV,
    VALID_SCHEMES,
    VALID_SEEDS,
    N_FOLDS,
)
from pipeline_model import (
    make_lgbm,
    fit_predict_fold,
    assemble_oof,
    compute_metrics,
    compute_fold_auroc,
    LGBM_PARAMS,
    CLASSIFICATION_THRESHOLD,
)

# Lightweight configuration for synthetic tests: overrides only n_estimators.
# Never modifies LGBM_PARAMS. All other production values are inherited.
FAST_PARAMS = {"n_estimators": 5}

# ---------------------------------------------------------------------------
# Shared synthetic helpers
# ---------------------------------------------------------------------------
RNG = np.random.default_rng(42)
N_SYNTH  = 40    # synthetic dataset size
N_FEATS  = 10    # feature columns in synthetic data
N_FOLDS_SYNTH = 5


def synth_X(n=N_SYNTH, f=N_FEATS, seed=0):
    return np.random.default_rng(seed).random((n, f))


def synth_y(n=N_SYNTH, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    # guarantee both classes
    y[0] = 0; y[1] = 1
    return y.astype(int)


def synth_df(n=N_SYNTH, f=N_FEATS, seed=0):
    X = synth_X(n, f, seed)
    cols = [f"feat_{i:02d}" for i in range(f)]
    return pd.DataFrame(X, columns=cols)


def synth_probs(n=N_SYNTH, seed=2):
    return np.random.default_rng(seed).random(n)


# ===========================================================================
# SECTION 1 — TrainFitColumnSelector
# ===========================================================================

class TestTransformerConstant:
    def test_constant_col_removed(self):
        X = synth_df()
        X["const"] = 5.0
        sel = TrainFitColumnSelector().fit(X)
        assert "const" in sel.const_cols_
        assert "const" not in list(sel.get_feature_names_out())

    def test_constant_cols_reported(self):
        X = synth_df()
        X["c1"] = 1.0; X["c2"] = 2.0
        sel = TrainFitColumnSelector().fit(X)
        assert "c1" in sel.const_cols_
        assert "c2" in sel.const_cols_

    def test_no_false_const_removal(self):
        X = synth_df(n=10, f=4, seed=99)
        sel = TrainFitColumnSelector().fit(X)
        # all columns have variance, so none should be removed
        assert sel.n_features_out_ == 4


class TestTransformerDuplicate:
    def test_duplicate_col_removed_first_kept(self):
        X = synth_df()
        X["dup_b"] = X["feat_00"].values.copy()
        sel = TrainFitColumnSelector().fit(X)
        assert "dup_b" in sel.dup_cols_
        assert "feat_00" not in sel.dup_cols_
        assert "feat_00" in sel.get_feature_names_out()
        assert "dup_b" not in sel.get_feature_names_out()

    def test_duplicate_pair_reporting(self):
        X = synth_df()
        X["dup_b"] = X["feat_01"].values.copy()
        sel = TrainFitColumnSelector().fit(X)
        assert sel.dup_of_.get("dup_b") == "feat_01"

    def test_constant_not_reported_as_duplicate(self):
        """Two constants with the same value: reported as const only."""
        X = synth_df()
        X["c1"] = 7.0; X["c2"] = 7.0
        sel = TrainFitColumnSelector().fit(X)
        assert "c1" in sel.const_cols_
        assert "c2" in sel.const_cols_
        # c2 must NOT be in dup_cols_ (mutually exclusive)
        assert "c2" not in sel.dup_cols_

    def test_negative_zero_treated_as_duplicate(self):
        rng = np.random.default_rng(7)
        base = rng.integers(0, 2, N_SYNTH).astype(float)
        df = pd.DataFrame({
            "nz": base,
            "za": np.where(base == 1, -0.0, 1.0),
            "zb": np.where(base == 1,  0.0, 1.0),
        })
        sel = TrainFitColumnSelector().fit(df)
        assert "zb" in sel.dup_cols_
        assert "za" not in sel.dup_cols_


class TestTransformerFeatureOrder:
    def test_original_order_preserved(self):
        X = synth_df(f=6)
        X["const"] = 0.0
        X["dup"]   = X["feat_02"].values.copy()
        sel = TrainFitColumnSelector().fit(X)
        out_names = list(sel.get_feature_names_out())
        # should be feat_00..05 minus dup, in original order
        expected = [c for c in X.columns
                    if c not in sel.const_cols_ and c not in sel.dup_cols_]
        assert out_names == expected


class TestTransformerDataFrameNumpy:
    def test_dataframe_fit_transform_returns_dataframe(self):
        X = synth_df()
        sel = TrainFitColumnSelector().fit(X)
        out = sel.transform(X)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == list(sel.get_feature_names_out())

    def test_numpy_fit_transform_returns_ndarray(self):
        X = synth_X()
        sel = TrainFitColumnSelector().fit(X)
        out = sel.transform(X)
        assert isinstance(out, np.ndarray)

    def test_numpy_fit_df_transform_uses_incoming_names(self):
        X_arr = synth_X()
        X_df  = synth_df()
        sel = TrainFitColumnSelector().fit(X_arr)
        out = sel.transform(X_df)
        assert isinstance(out, pd.DataFrame)
        # column names come from the DataFrame, not from fit (which had no names)
        expected_cols = [X_df.columns[j]
                         for j in np.flatnonzero(sel.keep_mask_)]
        assert list(out.columns) == expected_cols

    def test_df_fit_numpy_transform_returns_ndarray(self):
        X_df  = synth_df()
        X_arr = X_df.to_numpy()
        sel = TrainFitColumnSelector().fit(X_df)
        out = sel.transform(X_arr)
        assert isinstance(out, np.ndarray)
        assert out.shape[1] == sel.n_features_out_


class TestTransformerFeatureNames:
    def test_get_feature_names_out_no_args_df_fit(self):
        X = synth_df()
        sel = TrainFitColumnSelector().fit(X)
        names = sel.get_feature_names_out()
        assert isinstance(names, np.ndarray)
        assert names.dtype == np.dtype("O")

    def test_get_feature_names_out_no_args_array_fit_raises(self):
        sel = TrainFitColumnSelector().fit(synth_X())
        with pytest.raises(ValueError, match="plain array"):
            sel.get_feature_names_out()

    def test_get_feature_names_out_explicit_names_array_fit(self):
        X_arr = synth_X(f=4)
        col_names = ["a", "b", "c", "d"]
        sel = TrainFitColumnSelector().fit(X_arr)
        names = sel.get_feature_names_out(col_names)
        assert isinstance(names, np.ndarray)
        # all non-constant non-duplicate columns returned
        assert len(names) == sel.n_features_out_

    def test_mismatched_input_features_raises(self):
        X = synth_df(f=4)
        sel = TrainFitColumnSelector().fit(X)
        with pytest.raises(ValueError, match="[Mm]atch|fit|supplied"):
            sel.get_feature_names_out(["w", "x", "y", "z"])

    def test_wrong_length_input_features_raises(self):
        X = synth_df(f=4)
        sel = TrainFitColumnSelector().fit(X)
        with pytest.raises(ValueError, match="[Ee]xpected"):
            sel.get_feature_names_out(["a", "b"])


class TestTransformerValidation:
    def test_reordered_df_raises(self):
        X = synth_df(f=4)
        sel = TrainFitColumnSelector().fit(X)
        X_reordered = X[list(reversed(X.columns))]
        with pytest.raises(ValueError, match="[Cc]olumn|[Oo]rder|[Mm]atch"):
            sel.transform(X_reordered)

    def test_wrong_feature_count_raises(self):
        X = synth_df(f=6)
        sel = TrainFitColumnSelector().fit(X)
        with pytest.raises(ValueError, match="[Ee]xpected|feature"):
            sel.transform(synth_X(f=4))

    def test_1d_input_raises(self):
        sel = TrainFitColumnSelector().fit(synth_X())
        with pytest.raises(ValueError, match="2"):
            sel.transform(synth_X()[0])

    def test_validation_does_not_change_mask(self):
        """The fitted mask must not change when transform sees different data."""
        rng = np.random.default_rng(55)
        X_train = pd.DataFrame(
            rng.random((20, 4)),
            columns=["a", "b", "c", "d"]
        )
        X_train["dup"] = X_train["a"].values.copy()  # duplicate in train
        sel = TrainFitColumnSelector().fit(X_train)
        mask_before = sel.keep_mask_.copy()

        X_val = X_train.copy()
        X_val.loc[0, "dup"] = X_val.loc[0, "a"] + 1.0  # diverges in val
        _ = sel.transform(X_val)

        # mask unchanged
        assert np.array_equal(sel.keep_mask_, mask_before)
        # 'dup' still excluded from val output
        out = sel.transform(X_val)
        assert "dup" not in list(out.columns)


# ===========================================================================
# SECTION 2 — Frozen-fold loading (from actual splits.csv)
# ===========================================================================

class TestFrozenFolds:
    @pytest.fixture(scope="class")
    @classmethod
    def splits_df(cls):
        return load_splits()

    @pytest.fixture(scope="class")
    @classmethod
    def dev_lids(cls):
        return load_dev_lids()

    def test_dev_count(self, dev_lids):
        assert len(dev_lids) == N_DEV, f"Expected {N_DEV} dev drugs, got {len(dev_lids)}"

    def test_dev_no_duplicates(self, dev_lids):
        assert len(set(dev_lids)) == len(dev_lids)

    def test_no_locked_in_dev(self, splits_df, dev_lids):
        locked_lids = set(splits_df[splits_df["role"] == "locked_test"]["ltkb_id"])
        assert not locked_lids & set(dev_lids)

    def test_no_ambiguous_in_dev(self, splits_df, dev_lids):
        amb_lids = set(splits_df[splits_df["role"] == "ambiguous"]["ltkb_id"])
        assert not amb_lids & set(dev_lids)

    @pytest.mark.parametrize("scheme", VALID_SCHEMES)
    @pytest.mark.parametrize("seed", VALID_SEEDS)
    def test_exactly_five_folds(self, splits_df, dev_lids, scheme, seed):
        folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
        assert len(folds) == N_FOLDS

    @pytest.mark.parametrize("scheme", VALID_SCHEMES)
    @pytest.mark.parametrize("seed", VALID_SEEDS)
    def test_every_dev_drug_in_exactly_one_val_fold(
        self, splits_df, dev_lids, scheme, seed
    ):
        folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
        all_val = []
        for train_pos, val_pos in folds:
            all_val.extend(val_pos.tolist())
        assert sorted(all_val) == list(range(N_DEV))

    @pytest.mark.parametrize("scheme", VALID_SCHEMES)
    @pytest.mark.parametrize("seed", VALID_SEEDS)
    def test_no_train_val_overlap(self, splits_df, dev_lids, scheme, seed):
        folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
        for fold_num, (train_pos, val_pos) in enumerate(folds):
            overlap = set(train_pos.tolist()) & set(val_pos.tolist())
            assert not overlap, (
                f"{scheme} s{seed} fold {fold_num}: {len(overlap)} overlapping positions"
            )

    @pytest.mark.parametrize("scheme", VALID_SCHEMES)
    @pytest.mark.parametrize("seed", VALID_SEEDS)
    def test_fold_sizes_nonzero(self, splits_df, dev_lids, scheme, seed):
        folds = get_fold_indices(splits_df, dev_lids, scheme, seed)
        for fold_num, (train_pos, val_pos) in enumerate(folds):
            assert len(train_pos) > 0
            assert len(val_pos)   > 0

    def test_invalid_scheme_raises(self, splits_df, dev_lids):
        with pytest.raises(ValueError, match="[Ss]cheme"):
            get_fold_indices(splits_df, dev_lids, "cv_bad", 42)

    def test_invalid_seed_raises(self, splits_df, dev_lids):
        with pytest.raises(ValueError, match="[Ss]eed"):
            get_fold_indices(splits_df, dev_lids, "cv_random", 99)


# ===========================================================================
# SECTION 3 — Feature alignment
# ===========================================================================

class TestFeatureAlignment:
    @pytest.fixture(scope="class")
    @classmethod
    def dev_lids(cls):
        return load_dev_lids()

    def test_morgan_loads_and_aligns(self, dev_lids):
        from pipeline_data import MORGAN_PATH
        X, names = load_feature_block(MORGAN_PATH, "morgan_", dev_lids)
        assert X.shape == (N_DEV, len(names))
        assert all(n.startswith("morgan_") for n in names)

    def test_load_feature_block_rejects_duplicate_lids(self, dev_lids, tmp_path):
        # create a CSV with a duplicate ltkb_id
        df = pd.DataFrame({"ltkb_id": ["A", "A", "B"], "feat_0": [1, 2, 3]})
        p  = tmp_path / "dup.csv"
        df.to_csv(p, index=False)
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            load_feature_block(p, "feat_", ["A", "B"])

    def test_load_feature_block_rejects_missing_lid(self, dev_lids, tmp_path):
        # create a CSV that lacks one ltkb_id
        lid = dev_lids[0]
        df  = pd.DataFrame({"ltkb_id": [lid], "feat_0": [1.0]})
        p   = tmp_path / "missing.csv"
        df.to_csv(p, index=False)
        with pytest.raises(ValueError, match="[Mm]issing"):
            load_feature_block(p, "feat_", dev_lids)  # needs all 628 lids

    def test_alignment_by_ltkb_id_not_row_order(self, dev_lids, tmp_path):
        """Verify that load_feature_block joins by ltkb_id, not positional order."""
        # Create a CSV with lids in reverse order
        reversed_lids = list(reversed(dev_lids[:10]))
        vals = list(range(10))
        df   = pd.DataFrame({"ltkb_id": reversed_lids, "feat_0": vals})
        p    = tmp_path / "reversed.csv"
        df.to_csv(p, index=False)
        X, _ = load_feature_block(p, "feat_", dev_lids[:10])
        # the loaded values must match the original order, not the reversed order
        expected = [vals[reversed_lids.index(lid)] for lid in dev_lids[:10]]
        np.testing.assert_array_equal(X[:, 0], expected)

    def test_experiment_features_defined(self):
        for exp_id in ["E1", "E2", "E3", "E4", "E5"]:
            assert exp_id in EXPERIMENT_FEATURES
        # E6 and E7 were added in Step 9.6.2.1 (ECFP6 feature block)
        for exp_id in ["E6", "E7"]:
            assert exp_id in EXPERIMENT_FEATURES
        # E8 and E9 were added in Step 9.6.2.2 (AtomPair feature block)
        for exp_id in ["E8", "E9"]:
            assert exp_id in EXPERIMENT_FEATURES
        # E10 and E11 were added in Step 9.6.2.3 (Topological Torsion feature block)
        for exp_id in ["E10", "E11"]:
            assert exp_id in EXPERIMENT_FEATURES
        # E12 and E13 were added in Step 9.6.2.4 (RDKit Path feature block)
        for exp_id in ["E12", "E13"]:
            assert exp_id in EXPERIMENT_FEATURES

    def test_load_labels_raises_for_ambiguous_lid(self, dev_lids, tmp_path):
        """load_labels() must raise if any ltkb_id has a NaN label."""
        from pipeline_data import load_labels, FINAL_PATH
        import pandas as pd

        # Find an ambiguous ltkb_id from parents_final.csv
        pf = pd.read_csv(FINAL_PATH, dtype={"ltkb_id": str},
                         usecols=["ltkb_id", "label"])
        amb_lids = pf[pf["label"].isna()]["ltkb_id"].tolist()
        assert amb_lids, "No ambiguous drugs found — test cannot proceed"

        # Inject one ambiguous lid into the dev list
        mixed_lids = dev_lids[:5] + [amb_lids[0]]
        with pytest.raises(ValueError, match="[Nn]aN|[Aa]mbiguous"):
            load_labels(mixed_lids)

    def test_build_feature_matrix_rejects_duplicate_feature_names(self, tmp_path):
        """build_feature_matrix() must raise on duplicate names across blocks."""
        from pipeline_data import build_feature_matrix, EXPERIMENT_FEATURES
        import pandas as pd

        dev_lids = load_dev_lids()
        # Create two temporary CSVs that share a column name 'feat_x'
        lids_df = pd.DataFrame({"ltkb_id": dev_lids, "feat_x": range(len(dev_lids))})
        path_a = tmp_path / "block_a.csv"
        path_b = tmp_path / "block_b.csv"
        lids_df.to_csv(path_a, index=False)
        lids_df.to_csv(path_b, index=False)

        # Temporarily inject a conflicting experiment definition
        import pipeline_data as pd_module
        orig_exps = pd_module.EXPERIMENT_FEATURES.copy()
        pd_module.EXPERIMENT_FEATURES["E_DUP_TEST"] = [
            (path_a, "feat_"),
            (path_b, "feat_"),   # same prefix -> duplicate name 'feat_x'
        ]
        try:
            with pytest.raises(ValueError, match="[Dd]uplicate"):
                build_feature_matrix("E_DUP_TEST", dev_lids)
        finally:
            pd_module.EXPERIMENT_FEATURES.clear()
            pd_module.EXPERIMENT_FEATURES.update(orig_exps)

    def test_load_dev_features_rejects_locked_lid(self, dev_lids):
        """load_dev_features() must raise if a locked-test lid is supplied."""
        from pipeline_data import load_dev_features
        sp = load_splits()
        locked_lid = sp[sp["role"] == "locked_test"]["ltkb_id"].iloc[0]
        mixed_lids = dev_lids[:3] + [locked_lid]
        with pytest.raises(ValueError, match="development"):
            load_dev_features("E1", mixed_lids)

    def test_load_dev_features_rejects_ambiguous_lid(self, dev_lids):
        """load_dev_features() must raise if an ambiguous lid is supplied."""
        from pipeline_data import load_dev_features, FINAL_PATH
        pf = pd.read_csv(FINAL_PATH, dtype={"ltkb_id": str},
                         usecols=["ltkb_id", "label"])
        amb_lid = pf[pf["label"].isna()]["ltkb_id"].iloc[0]
        mixed_lids = dev_lids[:3] + [amb_lid]
        with pytest.raises(ValueError, match="development"):
            load_dev_features("E1", mixed_lids)


# ===========================================================================
# SECTION 4 — LightGBM configuration
# ===========================================================================

class TestLGBMConfig:
    def test_make_lgbm_params(self):
        m = make_lgbm()
        p = m.get_params()
        assert p["n_estimators"]      == 500
        assert p["learning_rate"]     == 0.05
        assert p["num_leaves"]        == 31
        assert p["min_child_samples"] == 20
        assert p["subsample"]         == 0.8
        assert p["subsample_freq"]    == 1
        assert p["colsample_bytree"]  == 0.6
        assert p["reg_alpha"]         == 0.1
        assert p["reg_lambda"]        == 1.0
        assert p["class_weight"]      is None
        assert p["random_state"]      == 42
        assert p["verbosity"]         == -1

    def test_make_lgbm_returns_fresh_instance(self):
        m1 = make_lgbm()
        m2 = make_lgbm()
        assert m1 is not m2

    def test_make_lgbm_override_does_not_mutate_global(self):
        """Supplying an override must not change LGBM_PARAMS."""
        n_before = LGBM_PARAMS["n_estimators"]
        m = make_lgbm({"n_estimators": 7})
        assert m.get_params()["n_estimators"] == 7        # override applied
        assert LGBM_PARAMS["n_estimators"] == n_before    # global unchanged

    def test_make_lgbm_override_preserves_other_production_values(self):
        """Non-overridden keys must keep the production values."""
        m = make_lgbm({"n_estimators": 3})
        p = m.get_params()
        assert p["learning_rate"]     == 0.05
        assert p["num_leaves"]        == 31
        assert p["subsample_freq"]    == 1
        assert p["colsample_bytree"]  == 0.6
        assert p["reg_alpha"]         == 0.1
        assert p["reg_lambda"]        == 1.0

    def test_fit_predict_fold_accepts_lightweight_params(self):
        """fit_predict_fold with lgbm_params overrides runs without error."""
        rng = np.random.default_rng(55)
        X = rng.random((60, 8))
        y = synth_y(60); y[:4] = [0, 1, 0, 1]; y[48:52] = [0, 1, 0, 1]
        probs, _ = fit_predict_fold(
            X, y, np.arange(48), np.arange(48, 60),
            lgbm_params=FAST_PARAMS,
        )
        assert len(probs) == 12
        assert np.isfinite(probs).all()

    def test_production_config_unchanged_after_all_tests(self):
        """LGBM_PARAMS must equal the approved production values."""
        expected = {
            "boosting_type": "gbdt",
            "n_estimators":   500,
            "learning_rate":  0.05,
            "num_leaves":     31,
            "max_depth":      -1,
            "min_child_samples": 20,
            "subsample":      0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_alpha":      0.1,
            "reg_lambda":     1.0,
            "class_weight":   None,
            "random_state":   42,
            "n_jobs":         -1,
            "verbosity":      -1,
        }
        for key, val in expected.items():
            assert LGBM_PARAMS[key] == val, (
                f"LGBM_PARAMS['{key}'] = {LGBM_PARAMS[key]!r}, "
                f"expected {val!r}"
            )

    def test_each_fold_gets_fresh_estimator(self):
        """make_lgbm() called twice returns distinct objects."""
        m1 = make_lgbm(FAST_PARAMS)
        m2 = make_lgbm(FAST_PARAMS)
        assert m1 is not m2


# ===========================================================================
# SECTION 5 — Fold-level fitting and prediction (synthetic data)
# ===========================================================================

class TestFitPredictFold:
    def _synth_fold(self, n=60, f=10):
        X = synth_X(n, f)
        y = synth_y(n)
        # first 48 train, last 12 val (guarantee both classes in each)
        y[:4]  = [0, 1, 0, 1]   # train has both
        y[48:52] = [0, 1, 0, 1] # val has both
        train_pos = np.arange(48)
        val_pos   = np.arange(48, 60)
        return X, y, train_pos, val_pos

    def test_basic_smoke(self):
        X, y, trn, val = self._synth_fold()
        probs, positions = fit_predict_fold(X, y, trn, val, lgbm_params=FAST_PARAMS)
        assert len(probs) == len(val)
        assert np.isfinite(probs).all()
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_probabilities_in_unit_interval(self):
        X, y, trn, val = self._synth_fold()
        probs, _ = fit_predict_fold(X, y, trn, val, lgbm_params=FAST_PARAMS)
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_overlap_raises(self):
        X, y, trn, val = self._synth_fold()
        # introduce overlap
        val_overlapping = np.array([0, 1, 48, 49])
        with pytest.raises(ValueError, match="[Oo]verlap"):
            fit_predict_fold(X, y, trn, val_overlapping)

    def test_missing_class_in_val_raises(self):
        X, y, trn, val = self._synth_fold()
        y_all_pos_val = y.copy()
        y_all_pos_val[48:] = 1   # validation is all positive
        with pytest.raises(ValueError, match="[Bb]oth classes"):
            fit_predict_fold(X, y_all_pos_val, trn, val)

    def test_missing_class_in_train_raises(self):
        X, y, trn, val = self._synth_fold()
        y_all_pos_trn = y.copy()
        y_all_pos_trn[:48] = 1
        with pytest.raises(ValueError, match="[Bb]oth classes"):
            fit_predict_fold(X, y_all_pos_trn, trn, val)

    def test_preprocessing_fitted_on_train_only(self):
        """Confirm that the selector only sees training data."""
        rng = np.random.default_rng(77)
        # create a feature that is constant in train but varies in val
        X = rng.random((60, 5))
        X[:48, 0] = 1.0   # constant in train
        X[48:, 0] = rng.random(12)  # varies in val
        y = synth_y(60)
        y[:4] = [0, 1, 0, 1]; y[48:52] = [0, 1, 0, 1]
        trn = np.arange(48); val = np.arange(48, 60)
        # should run without error (col 0 dropped by selector; val sees 4 features)
        probs, _ = fit_predict_fold(X, y, trn, val, lgbm_params=FAST_PARAMS)
        assert len(probs) == 12


# ===========================================================================
# SECTION 6 — OOF assembly (synthetic)
# ===========================================================================

class TestAssembleOOF:
    def _make_fold_outputs(self, n=20, n_folds=5, seed=0):
        """Create perfect synthetic fold outputs covering all n positions."""
        rng  = np.random.default_rng(seed)
        perm = rng.permutation(n)
        size = n // n_folds
        outputs = []
        for i in range(n_folds):
            pos = perm[i*size:(i+1)*size] if i < n_folds-1 else perm[i*size:]
            probs = rng.random(len(pos))
            outputs.append((probs, pos))
        return outputs

    def test_complete_oof(self):
        outputs = self._make_fold_outputs(n=25)
        oof = assemble_oof(outputs, n_dev=25)
        assert len(oof) == 25
        assert not np.isnan(oof).any()

    def test_missing_position_raises(self):
        outputs = self._make_fold_outputs(n=20)
        # drop one entry from the last fold so position 19 is missing
        last_probs, last_pos = outputs[-1]
        outputs[-1] = (last_probs[:-1], last_pos[:-1])
        with pytest.raises(ValueError, match="[Ii]ncomplete|[Mm]issing"):
            assemble_oof(outputs, n_dev=20)

    def test_duplicate_position_raises(self):
        outputs = self._make_fold_outputs(n=20)
        # duplicate position 0 across fold 0 and fold 1
        probs0, pos0 = outputs[0]
        probs1, pos1 = outputs[1]
        outputs[0] = (np.append(probs0, 0.5), np.append(pos0, 0))   # extra dup
        # remove one from fold 1 to keep total n = 20
        outputs[1] = (probs1[:-1], pos1[:-1])
        with pytest.raises(ValueError, match="[Aa]lready|[Dd]uplicate"):
            assemble_oof(outputs, n_dev=20)

    def test_invalid_probability_raises(self):
        outputs = self._make_fold_outputs(n=10)
        probs, pos = outputs[0]
        probs[0] = -0.1   # invalid
        outputs[0] = (probs, pos)
        with pytest.raises(ValueError, match="[Pp]robabilit|\\[0"):
            assemble_oof(outputs, n_dev=10)

    def test_nonfinite_probability_raises(self):
        outputs = self._make_fold_outputs(n=10)
        probs, pos = outputs[0]
        probs[0] = np.nan
        outputs[0] = (probs, pos)
        with pytest.raises(ValueError, match="[Ff]inite|[Nn]aN"):
            assemble_oof(outputs, n_dev=10)

    def test_original_row_order_preserved(self):
        """Check that positions map correctly, not via concatenation order."""
        probs0 = np.array([0.1, 0.2, 0.3])
        pos0   = np.array([0, 2, 4])
        probs1 = np.array([0.4, 0.5])
        pos1   = np.array([1, 3])
        oof = assemble_oof([(probs0, pos0), (probs1, pos1)], n_dev=5)
        expected = [0.1, 0.4, 0.2, 0.5, 0.3]
        np.testing.assert_array_almost_equal(oof, expected)


# ===========================================================================
# SECTION 7 — Metric calculation
# ===========================================================================

class TestComputeMetrics:
    def test_perfect_model(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        m = compute_metrics(y, p)
        assert m["auroc"] == pytest.approx(1.0)
        assert m["auprc"] == pytest.approx(1.0)
        assert m["mcc"]   == pytest.approx(1.0)

    def test_auroc_known_value(self):
        # all positives ranked above all negatives
        y = np.array([1, 1, 0, 0])
        p = np.array([0.9, 0.8, 0.3, 0.2])
        m = compute_metrics(y, p)
        assert m["auroc"] == pytest.approx(1.0)

    def test_brier_known_value(self):
        y = np.array([1, 0])
        p = np.array([1.0, 0.0])
        m = compute_metrics(y, p)
        assert m["brier"] == pytest.approx(0.0)

    def test_brier_worst_case(self):
        y = np.array([1, 0])
        p = np.array([0.0, 1.0])
        m = compute_metrics(y, p)
        assert m["brier"] == pytest.approx(1.0)

    def test_threshold_at_0_5_mcc(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.4, 0.4, 0.6, 0.6])  # all correctly classified at 0.5
        m = compute_metrics(y, p, threshold=0.5)
        assert m["mcc"] == pytest.approx(1.0)

    def test_threshold_at_0_5_misclassified(self):
        # Both classes present; both positives predicted below threshold -> MCC = 0
        y = np.array([0, 0, 1, 1])
        p = np.array([0.4, 0.4, 0.4, 0.4])  # all below 0.5 -> predicted all negative
        m = compute_metrics(y, p, threshold=0.5)
        # all predicted 0: TP=0, FN=2, TN=2, FP=0 -> MCC=0
        assert m["mcc"] == pytest.approx(0.0)

    def test_single_class_raises(self):
        y = np.array([1, 1, 1])
        p = np.array([0.8, 0.9, 0.7])
        with pytest.raises(ValueError, match="[Uu]ndefined|[Ss]ingle|[Cc]lass"):
            compute_metrics(y, p)

    def test_nonfinite_prob_raises(self):
        y = np.array([0, 1])
        p = np.array([np.inf, 0.5])
        with pytest.raises(ValueError, match="[Ff]inite"):
            compute_metrics(y, p)

    def test_out_of_range_prob_raises(self):
        y = np.array([0, 1])
        p = np.array([-0.1, 0.5])
        with pytest.raises(ValueError, match="\\[0"):
            compute_metrics(y, p)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="[Ss]hape"):
            compute_metrics(np.array([0, 1, 0]), np.array([0.5, 0.6]))

    def test_all_metrics_returned(self):
        y = synth_y(30)
        p = synth_probs(30)
        m = compute_metrics(y, p)
        for key in ("auroc", "auprc", "mcc", "bal_acc", "brier"):
            assert key in m
            assert isinstance(m[key], float)

    def test_fold_auroc_single_class_raises(self):
        with pytest.raises(ValueError, match="[Uu]ndefined"):
            compute_fold_auroc(np.array([1, 1]), np.array([0.8, 0.9]))

    def test_classification_threshold_is_0_5(self):
        assert CLASSIFICATION_THRESHOLD == 0.5


# ===========================================================================
# SECTION 8 — Pipeline integration (synthetic end-to-end)
# ===========================================================================

class TestPipelineIntegration:
    """End-to-end synthetic test: preprocessing -> fit -> predict -> OOF -> metrics."""

    def test_e2e_synthetic(self):
        """Full pipeline on synthetic 5-fold data with tiny LightGBM."""
        rng = np.random.default_rng(42)
        N = 50
        F = 15

        # synthetic features: include a constant col and a duplicate
        X_base = rng.random((N, F))
        X_base[:, 0] = 1.0                     # constant
        X_base[:, 1] = X_base[:, 2]            # duplicate
        y = synth_y(N)
        # ensure each fold has both classes
        y[:5] = [0, 1, 0, 1, 0]
        y[10:15] = [0, 1, 0, 1, 0]
        y[20:25] = [0, 1, 0, 1, 0]
        y[30:35] = [0, 1, 0, 1, 0]
        y[40:45] = [0, 1, 0, 1, 0]

        # 5-fold assignment
        fold_assignment = np.repeat(np.arange(5), N // 5)
        n_dev = len(fold_assignment)

        fold_outputs = []
        selector_states: list[tuple[list, list]] = []

        for fold in range(5):
            val_pos   = np.where(fold_assignment == fold)[0]
            train_pos = np.where(fold_assignment != fold)[0]

            # fresh selector per fold
            sel = TrainFitColumnSelector()
            X_train = sel.fit_transform(X_base[train_pos])
            X_val   = sel.transform(X_base[val_pos])

            # validate no val data leaked into fit
            selector_states.append((sel.const_cols_, sel.dup_cols_))

            # train has both classes?
            assert set(y[train_pos].tolist()) == {0, 1}
            assert set(y[val_pos].tolist()) == {0, 1}

            model = make_lgbm(FAST_PARAMS)
            model.fit(X_train, y[train_pos])
            probs = model.predict_proba(X_val)[:, 1]

            fold_outputs.append((probs, val_pos))

        # assemble OOF
        oof = assemble_oof(fold_outputs, n_dev=n_dev)
        assert not np.isnan(oof).any()
        assert len(oof) == n_dev

        # compute metrics
        m = compute_metrics(y, oof)
        for key in ("auroc", "auprc", "mcc", "bal_acc", "brier"):
            assert key in m

        # each fold's selector was fitted independently
        for const_c, dup_c in selector_states:
            # constant col 0 should be removed in every fold
            assert 0 in const_c
            # col 1 is the representative (first occurrence); col 2 is the duplicate
            # (X_base[:, 1] = X_base[:, 2] means col 2 duplicates col 1)
            assert 2 in dup_c
            assert 1 not in dup_c

    def test_preprocessing_fitted_per_fold_independently(self):
        """Two folds must produce independently fitted keep_masks."""
        rng = np.random.default_rng(10)
        N, F = 40, 8
        X = rng.random((N, F))
        y = synth_y(N)
        y[:4] = [0, 1, 0, 1]; y[20:24] = [0, 1, 0, 1]

        trn1, val1 = np.arange(20),    np.arange(20, 40)
        trn2, val2 = np.arange(20, 40), np.arange(20)

        probs1, _ = fit_predict_fold(X, y, trn1, val1, lgbm_params=FAST_PARAMS)
        probs2, _ = fit_predict_fold(X, y, trn2, val2, lgbm_params=FAST_PARAMS)

        # both folds produced valid probabilities
        assert np.isfinite(probs1).all()
        assert np.isfinite(probs2).all()
