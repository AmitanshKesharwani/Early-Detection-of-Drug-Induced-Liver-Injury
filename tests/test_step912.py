"""
tests/test_step912.py
=====================
Tests for Step 9.12 — Independent Temporal / New-Drug Evaluation.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from calibration_utils import predict_platt
from pipeline_data import FINAL_PATH, RDKIT_PATH_PATH, SPLITS_PATH, load_splits
from step911_protocol import sha256_file
from step912_temporal import (
    EXPECTED_STEP911_COMMIT,
    N_TEMPORAL_TEST,
    N_TEMPORAL_TRAIN,
    _extract_cohort_ecfp4_desc,
    evaluate_temporal_test,
    fit_temporal_train_model,
)


def test_temporal_phase_gates_reject_tampered_protocol_and_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "step912"
    out_dir.mkdir()
    (out_dir / "frozen_temporal_protocol.json").write_text('{"a": 1}', encoding="utf-8")
    (out_dir / "frozen_temporal_protocol_manifest_sha256.txt").write_text(
        "0" * 64 + "  frozen_temporal_protocol.json\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fit_temporal_train_model(out_dir)

    proto_bytes = b'{"a": 1}'
    (out_dir / "frozen_temporal_protocol.json").write_bytes(proto_bytes)
    (out_dir / "frozen_temporal_protocol_manifest_sha256.txt").write_text(
        hashlib.sha256(proto_bytes).hexdigest() + "  frozen_temporal_protocol.json\n", encoding="utf-8"
    )
    (out_dir / "temporal_train_model.joblib").write_bytes(b"fake")
    (out_dir / "temporal_model_bundle_sha256.txt").write_text(
        "0" * 64 + "  temporal_train_model.joblib\n", encoding="utf-8"
    )
    (out_dir / "temporal_model_metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        evaluate_temporal_test(
            out_dir,
            ROOT / "data" / "processed" / "step910",
            ROOT / "data" / "processed" / "step911",
        )


@pytest.fixture(scope="module")
def step912_dir() -> Path:
    return ROOT / "data" / "processed" / "step912"


class TestStep912Artifacts:
    def test_temporal_protocol_freeze_and_overlap_disclosure(self, step912_dir: Path) -> None:
        proto_path = step912_dir / "frozen_temporal_protocol.json"
        sha_path = step912_dir / "frozen_temporal_protocol_manifest_sha256.txt"
        assert proto_path.exists()
        assert sha_path.exists()
        assert sha256_file(proto_path) == sha_path.read_text(encoding="utf-8").strip().split()[0]

        proto = json.loads(proto_path.read_text(encoding="utf-8"))
        assert proto["source_commit"] == EXPECTED_STEP911_COMMIT
        assert proto["step911_reference"]["step911_model_reused_for_prediction"] is False
        assert proto["temporal_training_cohort"]["n_train"] == N_TEMPORAL_TRAIN
        assert proto["temporal_evaluation_cohort"]["n_test"] == N_TEMPORAL_TEST
        assert proto["temporal_evaluation_cohort"]["temporal_test_labels_accessed_during_freeze"] is False
        assert proto["temporal_evaluation_cohort"]["overlap_with_step911_dev_n"] == 94
        assert proto["temporal_evaluation_cohort"]["overlap_with_step911_locked_test_n"] == 29

    def test_temporal_train_isolation_and_calibration_folds(self, step912_dir: Path) -> None:
        splits = load_splits()
        expected_tr = splits.loc[splits["temporal_role"] == "temporal_train", "ltkb_id"].tolist()
        expected_te = splits.loc[splits["temporal_role"] == "temporal_test", "ltkb_id"].tolist()
        ambig_set = set(splits.loc[splits["role"] == "ambiguous", "ltkb_id"])

        oof_df = pd.read_csv(step912_dir / "temporal_train_oof_predictions.csv")
        assert len(oof_df) == N_TEMPORAL_TRAIN
        assert oof_df["ltkb_id"].tolist() == expected_tr
        assert not (set(oof_df["ltkb_id"]) & set(expected_te))
        assert not (set(oof_df["ltkb_id"]) & ambig_set)
        assert not oof_df.isna().any().any()

        for f in range(5):
            g_tr = set(oof_df.loc[oof_df["fold"] != f, "g_lock"])
            g_va = set(oof_df.loc[oof_df["fold"] == f, "g_lock"])
            assert not (g_tr & g_va)

        bundle_path = step912_dir / "temporal_train_model.joblib"
        bsha_path = step912_dir / "temporal_model_bundle_sha256.txt"
        assert sha256_file(bundle_path) == bsha_path.read_text(encoding="utf-8").strip().split()[0]

    def test_temporal_test_predictions_roundtrip_and_alignment(self, step912_dir: Path) -> None:
        splits = load_splits()
        expected_te = splits.loc[splits["temporal_role"] == "temporal_test", "ltkb_id"].tolist()
        expected_tr = set(splits.loc[splits["temporal_role"] == "temporal_train", "ltkb_id"])
        ambig_set = set(splits.loc[splits["role"] == "ambiguous", "ltkb_id"])

        pred_df = pd.read_csv(step912_dir / "temporal_test_predictions.csv")
        assert len(pred_df) == N_TEMPORAL_TEST
        assert pred_df["ltkb_id"].nunique() == N_TEMPORAL_TEST
        assert pred_df["ltkb_id"].tolist() == expected_te
        assert not (set(pred_df["ltkb_id"]) & expected_tr)
        assert not (set(pred_df["ltkb_id"]) & ambig_set)
        assert int(pred_df["previously_in_step911_locked_test"].sum()) == 29
        assert np.isfinite(pred_df["cal_prob"]).all()
        assert ((pred_df["cal_prob"] >= 0.0) & (pred_df["cal_prob"] <= 1.0)).all()

        bundle = joblib.load(step912_dir / "temporal_train_model.joblib")
        X_raw, _, _, _ = _extract_cohort_ecfp4_desc(expected_te, bundle["feature_names"])
        X_proc = bundle["preprocessor"].transform(X_raw)
        raw_rt = bundle["estimator"].predict_proba(X_proc)[:, 1]
        cal_rt = predict_platt(bundle["platt_calibrator"], raw_rt)
        np.testing.assert_allclose(pred_df["raw_prob"].to_numpy(), raw_rt, atol=1e-12)
        np.testing.assert_allclose(pred_df["cal_prob"].to_numpy(), cal_rt, atol=1e-12)

    def test_step912_hashes_and_step911_immutability(self, step912_dir: Path) -> None:
        rc12 = json.loads((step912_dir / "run_config.json").read_text(encoding="utf-8"))
        assert rc12["status"] == "complete"
        assert rc12["input_hashes_before"] == rc12["input_hashes_after"]
        assert rc12["input_hashes_after"]["splits.csv"] == sha256_file(SPLITS_PATH)
        assert rc12["input_hashes_after"]["parents_final.csv"] == sha256_file(FINAL_PATH)
        assert rc12["input_hashes_after"]["features_rdkit_path.csv"] == sha256_file(RDKIT_PATH_PATH)
        for fname, expected in rc12["output_sha256"].items():
            assert sha256_file(step912_dir / fname) == expected

        step911_dir = ROOT / "data" / "processed" / "step911"
        rc11 = json.loads((step911_dir / "run_config.json").read_text(encoding="utf-8"))
        for fname, expected in rc11["output_sha256"].items():
            assert sha256_file(step911_dir / fname) == expected
