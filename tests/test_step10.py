"""
tests/test_step10.py
====================
Tests for Step 10 — Class-Imbalance & Distribution-Shift Benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pipeline_data import FINAL_PATH, RDKIT_PATH_PATH, SPLITS_PATH, VALID_SEEDS, load_splits
from step911_protocol import sha256_file
from step10_imbalance import (
    CANDIDATES,
    N_TEMPORAL_TRAIN,
    _make_candidate_estimator,
    resample_training_indices,
    select_threshold_for_metric,
)


def test_resample_training_indices_deterministic_and_balanced() -> None:
    y = np.array([1] * 40 + [0] * 15)

    idx_none = resample_training_indices(y, "none", seed=42)
    np.testing.assert_array_equal(idx_none, np.arange(len(y)))

    u1 = resample_training_indices(y, "undersample", seed=123)
    u2 = resample_training_indices(y, "undersample", seed=123)
    np.testing.assert_array_equal(u1, u2)
    assert len(u1) == 30
    assert (y[u1] == 1).sum() == 15
    assert (y[u1] == 0).sum() == 15
    assert len(np.unique(u1)) == 30  # no replacement

    o1 = resample_training_indices(y, "oversample", seed=456)
    o2 = resample_training_indices(y, "oversample", seed=456)
    np.testing.assert_array_equal(o1, o2)
    assert len(o1) == 80
    assert (y[o1] == 1).sum() == 40
    assert (y[o1] == 0).sum() == 40
    assert set(np.where(y == 0)[0]).issubset(set(o1))

    with pytest.raises(ValueError, match="both classes"):
        resample_training_indices(np.ones(10, dtype=int), "undersample", seed=1)


def test_select_threshold_for_metric_tiebreak() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.2, 0.3, 0.7, 0.8])
    res_bal = select_threshold_for_metric(y, p, "balanced_accuracy")
    res_mcc = select_threshold_for_metric(y, p, "mcc")
    assert res_bal["threshold"] == pytest.approx(0.7)
    assert res_bal["train_score"] == pytest.approx(1.0)
    assert res_mcc["threshold"] == pytest.approx(0.7)
    assert res_mcc["train_score"] == pytest.approx(1.0)


def test_make_candidate_estimator_preserves_et0_and_sets_weights() -> None:
    for cand in CANDIDATES:
        est = _make_candidate_estimator(cand)
        assert est.n_estimators == 500
        assert est.max_features == "sqrt"
        assert est.min_samples_leaf == 2
        assert est.class_weight == cand["class_weight"]


@pytest.fixture(scope="module")
def step10_dir() -> Path:
    return ROOT / "data" / "processed" / "step10"


class TestStep10Artifacts:
    def test_no_temporal_test_or_ambiguous_leakage(self, step10_dir: Path) -> None:
        splits = load_splits()
        expected_tr = set(splits.loc[splits["temporal_role"] == "temporal_train", "ltkb_id"])
        forbidden_te = set(splits.loc[splits["temporal_role"] == "temporal_test", "ltkb_id"])
        forbidden_amb = set(splits.loc[splits["role"] == "ambiguous", "ltkb_id"])

        pred_df = pd.read_csv(step10_dir / "outer_predictions.csv")
        assert len(pred_df) == len(CANDIDATES) * len(VALID_SEEDS) * N_TEMPORAL_TRAIN
        lids_seen = set(pred_df["ltkb_id"])
        assert lids_seen == expected_tr
        assert not (lids_seen & forbidden_te)
        assert not (lids_seen & forbidden_amb)

        for cid in [c["candidate_id"] for c in CANDIDATES]:
            for seed in VALID_SEEDS:
                sub = pred_df[(pred_df["candidate_id"] == cid) & (pred_df["seed"] == seed)]
                assert len(sub) == N_TEMPORAL_TRAIN
                assert sub["ltkb_id"].nunique() == N_TEMPORAL_TRAIN

    def test_sampling_class_counts_exact(self, step10_dir: Path) -> None:
        sc = pd.read_csv(step10_dir / "sampling_class_counts.csv")
        du = sc[sc["candidate_id"] == "D_undersample"]
        assert (du["n_pos_after"] == du["n_neg_before"]).all()
        assert (du["n_neg_after"] == du["n_neg_before"]).all()

        eo = sc[sc["candidate_id"] == "E_oversample"]
        assert (eo["n_pos_after"] == eo["n_pos_before"]).all()
        assert (eo["n_neg_after"] == eo["n_pos_before"]).all()

        ab = sc[sc["candidate_id"] == "A_baseline"]
        assert (ab["n_pos_after"] == ab["n_pos_before"]).all()
        assert (ab["n_neg_after"] == ab["n_neg_before"]).all()

    def test_hashes_and_prior_steps_immutable(self, step10_dir: Path) -> None:
        rc = json.loads((step10_dir / "run_config.json").read_text(encoding="utf-8"))
        assert rc["status"] == "complete"
        assert rc["all_crossfit_platt_converged"] is True
        assert rc["all_final_platt_converged"] is True
        assert rc["input_hashes_before"] == rc["input_hashes_after"]
        assert rc["input_hashes_after"]["splits.csv"] == sha256_file(SPLITS_PATH)
        assert rc["input_hashes_after"]["parents_final.csv"] == sha256_file(FINAL_PATH)
        assert rc["input_hashes_after"]["features_rdkit_path.csv"] == sha256_file(RDKIT_PATH_PATH)
        for fname, expected in rc["output_sha256"].items():
            assert sha256_file(step10_dir / fname) == expected

        for prior in ("step911", "step912"):
            pdir = ROOT / "data" / "processed" / prior
            prc = json.loads((pdir / "run_config.json").read_text(encoding="utf-8"))
            for fname, expected in prc["output_sha256"].items():
                assert sha256_file(pdir / fname) == expected
