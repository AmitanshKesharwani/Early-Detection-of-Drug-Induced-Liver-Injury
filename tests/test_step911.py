"""
tests/test_step911.py
=====================
Tests for Step 9.11 — Protocol Freeze, Final Development Model, and
Independent Locked-Test Evaluation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from calibration_utils import LOGIT_CLIP_EPS, predict_platt
from pipeline_data import FINAL_PATH, N_DEV, RDKIT_PATH_PATH, SPLITS_PATH, load_dev_lids, load_splits
from step911_protocol import (
    EXPECTED_START_COMMIT,
    N_LOCKED_TEST,
    _compute_loo_max_tanimoto,
    _compute_max_tanimoto,
    bootstrap_locked_metrics,
    evaluate_locked_test,
    extract_locked_test_features,
    fit_final_dev_model,
    select_final_dev_candidate,
    sha256_file,
)


def test_select_final_dev_candidate_deterministic_tiebreak() -> None:
    rows = []
    for rep in ("rdkit_path", "ecfp4", "ecfp4_desc"):
        for fam, cids in [("lgbm", ("LGBM_0", "LGBM_1")), ("et", ("ET_0", "ET_1"))]:
            for cid in cids:
                for i in range(5):
                    rows.append({
                        "representation": rep,
                        "family": fam,
                        "config_id": cid,
                        "scheme": "cv_random",
                        "mean_inner_fold_auroc": 0.75,
                        "inner_pooled_auroc": 0.75,
                    })
                    rows.append({
                        "representation": rep,
                        "family": fam,
                        "config_id": cid,
                        "scheme": "cv_scaffold",
                        "mean_inner_fold_auroc": 0.75,
                        "inner_pooled_auroc": 0.75,
                    })
                    rows.append({
                        "representation": rep,
                        "family": fam,
                        "config_id": cid,
                        "scheme": "cv_cluster",
                        "mean_inner_fold_auroc": 0.75,
                        "inner_pooled_auroc": 0.75,
                    })
    df = pd.DataFrame(rows)
    winner, ranked = select_final_dev_candidate(df)
    # Tie-break: lowest (rep_rank, fam_rank, config_index) -> rdkit_path + lgbm + LGBM_0
    assert winner["representation"] == "rdkit_path"
    assert winner["family"] == "lgbm"
    assert winner["config_id"] == "LGBM_0"
    assert len(ranked) == 12


def test_tanimoto_ad_helpers_exact() -> None:
    ref = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=float)
    q = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=float)
    max_sim = _compute_max_tanimoto(q, ref)
    np.testing.assert_allclose(max_sim, [1.0, 0.5])
    loo = _compute_loo_max_tanimoto(ref)
    np.testing.assert_allclose(loo, [0.0, 0.0])


def test_bootstrap_locked_metrics_deterministic() -> None:
    rng = np.random.default_rng(7)
    y = np.array([1] * 60 + [0] * 40)
    p = np.clip(0.35 + 0.35 * y + rng.normal(0, 0.12, size=100), 0.01, 0.99)
    b1 = bootstrap_locked_metrics(y, p, thr_s90=0.45, n_boot=50, seed=42)
    b2 = bootstrap_locked_metrics(y, p, thr_s90=0.45, n_boot=50, seed=42)
    assert b1["auroc"]["ci_low"] == pytest.approx(b2["auroc"]["ci_low"])
    assert b1["auroc"]["ci_high"] == pytest.approx(b2["auroc"]["ci_high"])
    assert b1["auroc"]["ci_low"] <= b1["auroc"]["boot_mean"] <= b1["auroc"]["ci_high"]


def test_phase_gates_reject_tampered_protocol_and_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "step911"
    out_dir.mkdir()
    (out_dir / "frozen_protocol.json").write_text('{"a": 1}', encoding="utf-8")
    (out_dir / "frozen_protocol_manifest_sha256.txt").write_text("0" * 64 + "  frozen_protocol.json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fit_final_dev_model(out_dir, ROOT / "data" / "processed" / "step99")

    # Also test Phase 3 gate
    proto_bytes = b'{"a": 1}'
    (out_dir / "frozen_protocol.json").write_bytes(proto_bytes)
    import hashlib
    (out_dir / "frozen_protocol_manifest_sha256.txt").write_text(
        hashlib.sha256(proto_bytes).hexdigest() + "  frozen_protocol.json\n", encoding="utf-8"
    )
    (out_dir / "final_dev_model.joblib").write_bytes(b"fake")
    (out_dir / "final_model_bundle_sha256.txt").write_text("0" * 64 + "  final_dev_model.joblib\n", encoding="utf-8")
    (out_dir / "final_model_metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        evaluate_locked_test(out_dir, ROOT / "data" / "processed" / "step99", ROOT / "data" / "processed" / "step910")


@pytest.fixture(scope="module")
def step911_dir() -> Path:
    return ROOT / "data" / "processed" / "step911"


class TestStep911Artifacts:

    def test_protocol_freeze_manifest_and_boundaries(self, step911_dir: Path) -> None:
        proto_path = step911_dir / "frozen_protocol.json"
        sha_path = step911_dir / "frozen_protocol_manifest_sha256.txt"
        assert proto_path.exists()
        assert sha_path.exists()
        expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
        assert sha256_file(proto_path) == expected_sha

        proto = json.loads(proto_path.read_text(encoding="utf-8"))
        assert proto["source_commit"] == EXPECTED_START_COMMIT
        assert proto["development_cohort"]["n_dev"] == N_DEV
        assert proto["protected_cohort_boundaries"]["locked_test_accessed_during_freeze"] is False
        assert proto["protected_cohort_boundaries"]["temporal_holdout_untouched"] is True
        assert proto["protected_cohort_boundaries"]["ambiguous_untouched"] is True
        assert proto["selected_final_candidate"]["representation"] == "ecfp4_desc"
        assert proto["selected_final_candidate"]["family"] == "et"
        assert proto["selected_final_candidate"]["config_id"] == "ET_0"

    def test_dev_oof_calibration_and_bundle_provenance(self, step911_dir: Path) -> None:
        oof_df = pd.read_csv(step911_dir / "dev_oof_calibration_predictions.csv")
        assert len(oof_df) == N_DEV
        assert not oof_df.isna().any().any()
        assert oof_df["ltkb_id"].tolist() == load_dev_lids()

        # Verify zero g_lock leakage across calibration folds
        for f in range(5):
            g_tr = set(oof_df.loc[oof_df["fold"] != f, "g_lock"])
            g_va = set(oof_df.loc[oof_df["fold"] == f, "g_lock"])
            assert not (g_tr & g_va)

        bundle_path = step911_dir / "final_dev_model.joblib"
        bsha_path = step911_dir / "final_model_bundle_sha256.txt"
        assert sha256_file(bundle_path) == bsha_path.read_text(encoding="utf-8").strip().split()[0]

    def test_locked_test_cohort_isolation_and_roundtrip(self, step911_dir: Path) -> None:
        splits = load_splits()
        expected_locked = splits.loc[splits["role"] == "locked_test", "ltkb_id"].tolist()
        dev_set = set(load_dev_lids())
        ambig_set = set(splits.loc[splits["role"] == "ambiguous", "ltkb_id"])

        pred_df = pd.read_csv(step911_dir / "locked_test_predictions.csv")
        assert len(pred_df) == N_LOCKED_TEST
        assert pred_df["ltkb_id"].nunique() == N_LOCKED_TEST
        assert pred_df["ltkb_id"].tolist() == expected_locked
        assert not (set(pred_df["ltkb_id"]) & dev_set)
        assert not (set(pred_df["ltkb_id"]) & ambig_set)
        assert not pred_df.isna().any().any()

        # Round-trip equivalence from serialized bundle
        bundle = joblib.load(step911_dir / "final_dev_model.joblib")
        X_raw, _, _ = extract_locked_test_features(expected_locked, bundle["feature_names"])
        X_proc = bundle["preprocessor"].transform(X_raw)
        raw_rt = bundle["estimator"].predict_proba(X_proc)[:, 1]
        cal_rt = predict_platt(bundle["platt_calibrator"], raw_rt)
        np.testing.assert_allclose(pred_df["raw_prob"].to_numpy(), raw_rt, atol=1e-12)
        np.testing.assert_allclose(pred_df["cal_prob"].to_numpy(), cal_rt, atol=1e-12)

    def test_run_config_hashes_and_integrity(self, step911_dir: Path) -> None:
        rc = json.loads((step911_dir / "run_config.json").read_text(encoding="utf-8"))
        assert rc["status"] == "complete"
        assert rc["input_hashes_before"] == rc["input_hashes_after"]
        assert rc["input_hashes_after"]["splits.csv"] == sha256_file(SPLITS_PATH)
        assert rc["input_hashes_after"]["parents_final.csv"] == sha256_file(FINAL_PATH)
        assert rc["input_hashes_after"]["features_rdkit_path.csv"] == sha256_file(RDKIT_PATH_PATH)
        for fname, expected in rc["output_sha256"].items():
            assert sha256_file(step911_dir / fname) == expected
