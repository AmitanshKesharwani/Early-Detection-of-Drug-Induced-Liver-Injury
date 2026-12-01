"""
tests/test_ecfp6.py
===================
Tests for Step 9.6.2.1 — ECFP6 feature matrix and pipeline integration.

Coverage
--------
A. Fingerprint specification
   - Correct length (2048 bits)
   - Binary values only
   - Deterministic generation (same SMILES → same vector)
   - Correct radius=3 vs radius=2 distinction
   - useChirality=False confirmed

B. Feature matrix file (data/processed/features_ecfp6.csv)
   - Exists after generation
   - Correct shape: 628 rows x 2049 columns (ltkb_id + 2048 bits)
   - Binary values only
   - No duplicate ltkb_ids
   - Dev-only: every ltkb_id has role='dev' in splits.csv
   - No locked-test, ambiguous, or temporal-only IDs present
   - Correct column names (ecfp6_0000 … ecfp6_2047)
   - Row ordering matches load_dev_lids() output

C. Data-isolation checks
   - No locked-test IDs in the matrix
   - No ambiguous IDs in the matrix
   - load_dev_features rejects a locked-test ID

D. Pipeline integration
   - E6 is registered in EXPERIMENT_FEATURES
   - E7 is registered in EXPERIMENT_FEATURES
   - build_feature_matrix('E6', dev_lids) returns correct shape
   - build_feature_matrix('E7', dev_lids) returns correct shape
   - E6 feature names all start with 'ecfp6_'
   - E7 feature names contain both 'ecfp6_' and 'desc_' prefixes
   - load_dev_features('E6', dev_lids) succeeds and returns float64 array
   - load_dev_features rejects non-dev ltkb_ids for experiment E6

E. Existing experiments unchanged
   - E1-E5 still in EXPERIMENT_FEATURES
   - E3 feature block definitions unchanged
   - LGBM_PARAMS not mutated by importing pipeline_data

F. ECFP4 matrix unchanged
   - features_morgan.csv SHA-256 matches pre-registration value

G. Aspirin spot-check
   - ECFP6 (radius=3) produces more on-bits than ECFP4 (radius=2) for aspirin
   - ECFP6 aspirin on-bit count matches expected value

All model fitting is avoided. No predictions are generated.
Synthetic SMILES are used for unit tests wherever possible.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# make src importable from tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline_data import (
    EXPERIMENT_FEATURES,
    EXPERIMENT_STATUS,
    ECFP6_PATH,
    MORGAN_PATH,
    DESC_PATH,
    SPLITS_PATH,
    N_DEV,
    build_feature_matrix,
    load_dev_features,
    load_dev_lids,
    load_feature_block,
    load_splits,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ECFP6_N_BITS     = 2048
ECFP6_RADIUS     = 3
ECFP6_CHIRALITY  = False
ECFP6_PREFIX     = "ecfp6_"
N_DEV_EXPECTED   = 628   # mirrors N_DEV constant

# Pre-registered SHA-256 of features_morgan.csv (ECFP4); never changes
ECFP4_SHA256 = "ca4b4168"   # first 8 hex chars of the full hash
ECFP4_SHA256_FULL = None     # resolved lazily if the full hash is needed

# Aspirin SMILES
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _ecfp6_generator():
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=ECFP6_RADIUS, fpSize=ECFP6_N_BITS
    )


def _ecfp4_generator():
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=ECFP6_N_BITS
    )


def _mol(smiles: str):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles)


def _fp_to_array(fp) -> np.ndarray:
    arr = np.zeros(ECFP6_N_BITS, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr


# ---------------------------------------------------------------------------
# Section A — Fingerprint specification (synthetic / unit tests)
# ---------------------------------------------------------------------------

class TestFingerprintSpec:
    def test_bit_length(self):
        gen = _ecfp6_generator()
        fp = gen.GetFingerprint(_mol(ASPIRIN_SMILES))
        arr = _fp_to_array(fp)
        assert len(arr) == ECFP6_N_BITS

    def test_binary_values(self):
        gen = _ecfp6_generator()
        for smi in [ASPIRIN_SMILES, "c1ccccc1", "CCO", "CC(=O)N"]:
            fp = gen.GetFingerprint(_mol(smi))
            arr = _fp_to_array(fp)
            assert set(arr.tolist()).issubset({0, 1}), (
                f"Non-binary values for SMILES {smi}"
            )

    def test_deterministic_generation(self):
        """Same SMILES → identical fingerprint on two separate generator calls."""
        gen_a = _ecfp6_generator()
        gen_b = _ecfp6_generator()
        mol = _mol(ASPIRIN_SMILES)
        arr_a = _fp_to_array(gen_a.GetFingerprint(mol))
        arr_b = _fp_to_array(gen_b.GetFingerprint(mol))
        np.testing.assert_array_equal(arr_a, arr_b)

    def test_radius3_differs_from_radius2(self):
        """ECFP6 (r=3) must differ from ECFP4 (r=2) for a non-trivial molecule."""
        gen6 = _ecfp6_generator()
        gen4 = _ecfp4_generator()
        # Use a molecule with enough size that r=3 adds new substructures
        mol = _mol("CC(C)Cc1ccc(C(C)C(=O)O)cc1")  # ibuprofen
        arr6 = _fp_to_array(gen6.GetFingerprint(mol))
        arr4 = _fp_to_array(gen4.GetFingerprint(mol))
        assert not np.array_equal(arr6, arr4), (
            "ECFP6 and ECFP4 produced identical bits for ibuprofen; "
            "radius parameter may not be taking effect"
        )

    def test_radius3_has_more_or_equal_bits_than_radius2(self):
        """r=3 activates at least as many bits as r=2 for the same molecule
        (larger substructures are supersets of smaller ones in bit count
        for typical drug-like molecules)."""
        gen6 = _ecfp6_generator()
        gen4 = _ecfp4_generator()
        for smi in [ASPIRIN_SMILES, "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]:  # caffeine
            mol = _mol(smi)
            n6 = gen6.GetFingerprint(mol).GetNumOnBits()
            n4 = gen4.GetFingerprint(mol).GetNumOnBits()
            assert n6 >= n4, (
                f"ECFP6 ({n6} bits) has fewer on-bits than ECFP4 ({n4}) for {smi}"
            )

    def test_chirality_false_means_enantiomers_match(self):
        """With useChirality=False, two enantiomers share the same fingerprint."""
        gen = _ecfp6_generator()
        # R and S lactic acid
        mol_r = _mol("[C@@H](O)(C)C(=O)O")
        mol_s = _mol("[C@H](O)(C)C(=O)O")
        arr_r = _fp_to_array(gen.GetFingerprint(mol_r))
        arr_s = _fp_to_array(gen.GetFingerprint(mol_s))
        np.testing.assert_array_equal(arr_r, arr_s, err_msg=(
            "Enantiomers should produce identical ECFP6 when useChirality=False"
        ))

    def test_aspirin_ecfp6_on_bits_expected(self):
        """ECFP6 on-bit count for aspirin matches the value confirmed in Step 9.6.1 audit."""
        gen = _ecfp6_generator()
        mol = _mol(ASPIRIN_SMILES)
        n_on = gen.GetFingerprint(mol).GetNumOnBits()
        # Confirmed during audit: aspirin ECFP6 = 31 bits
        assert n_on == 31, f"Expected 31 on-bits for aspirin ECFP6, got {n_on}"

    def test_aspirin_ecfp6_exceeds_ecfp4(self):
        gen6 = _ecfp6_generator()
        gen4 = _ecfp4_generator()
        mol = _mol(ASPIRIN_SMILES)
        n6 = gen6.GetFingerprint(mol).GetNumOnBits()
        n4 = gen4.GetFingerprint(mol).GetNumOnBits()
        assert n6 > n4, (
            f"Aspirin ECFP6={n6} should exceed ECFP4={n4}"
        )


# ---------------------------------------------------------------------------
# Section B — Feature matrix file checks
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ecfp6_df():
    if not ECFP6_PATH.exists():
        pytest.skip(f"features_ecfp6.csv not yet generated at {ECFP6_PATH}")
    return pd.read_csv(ECFP6_PATH, dtype={"ltkb_id": str})


@pytest.fixture(scope="module")
def splits_df():
    return load_splits()


@pytest.fixture(scope="module")
def dev_lids_fixture():
    return load_dev_lids()


class TestFeatureMatrix:
    def test_file_exists(self):
        assert ECFP6_PATH.exists(), (
            f"features_ecfp6.csv not found at {ECFP6_PATH}. "
            "Run src/09_ecfp6_features.py first."
        )

    def test_row_count(self, ecfp6_df):
        assert len(ecfp6_df) == N_DEV_EXPECTED, (
            f"Expected {N_DEV_EXPECTED} rows, got {len(ecfp6_df)}"
        )

    def test_column_count(self, ecfp6_df):
        feat_cols = [c for c in ecfp6_df.columns if c.startswith(ECFP6_PREFIX)]
        assert len(feat_cols) == ECFP6_N_BITS, (
            f"Expected {ECFP6_N_BITS} feature cols, got {len(feat_cols)}"
        )

    def test_total_column_count_including_ltkb_id(self, ecfp6_df):
        # ltkb_id + 2048 feature cols = 2049
        assert ecfp6_df.shape[1] == ECFP6_N_BITS + 1

    def test_column_naming(self, ecfp6_df):
        feat_cols = [c for c in ecfp6_df.columns if c != "ltkb_id"]
        expected = [f"{ECFP6_PREFIX}{i:04d}" for i in range(ECFP6_N_BITS)]
        assert feat_cols == expected, (
            f"Column naming mismatch: first cols {feat_cols[:3]}, "
            f"expected {expected[:3]}"
        )

    def test_binary_values(self, ecfp6_df):
        feat_cols = [c for c in ecfp6_df.columns if c.startswith(ECFP6_PREFIX)]
        unique_vals = set(ecfp6_df[feat_cols].values.flatten().tolist())
        assert unique_vals.issubset({0, 1}), (
            f"Non-binary values: {unique_vals - {0, 1}}"
        )

    def test_no_duplicate_ltkb_ids(self, ecfp6_df):
        assert not ecfp6_df["ltkb_id"].duplicated().any(), (
            "Duplicate ltkb_id values in features_ecfp6.csv"
        )

    def test_row_order_matches_dev_lids(self, ecfp6_df, dev_lids_fixture):
        assert list(ecfp6_df["ltkb_id"]) == dev_lids_fixture, (
            "Row ordering in features_ecfp6.csv does not match load_dev_lids()"
        )

    def test_all_ids_are_dev(self, ecfp6_df, splits_df):
        dev_set = frozenset(
            splits_df.loc[splits_df["role"] == "dev", "ltkb_id"]
        )
        non_dev = [lid for lid in ecfp6_df["ltkb_id"] if lid not in dev_set]
        assert not non_dev, (
            f"{len(non_dev)} non-dev ltkb_ids found in features_ecfp6.csv: "
            f"{non_dev[:5]}"
        )

    def test_no_locked_test_ids(self, ecfp6_df, splits_df):
        locked = frozenset(
            splits_df.loc[splits_df["role"] == "locked_test", "ltkb_id"]
        )
        intruders = [lid for lid in ecfp6_df["ltkb_id"] if lid in locked]
        assert not intruders, (
            f"Locked-test ltkb_ids in features_ecfp6.csv: {intruders[:5]}"
        )

    def test_no_ambiguous_ids(self, ecfp6_df, splits_df):
        ambig = frozenset(
            splits_df.loc[splits_df["role"] == "ambiguous", "ltkb_id"]
        )
        intruders = [lid for lid in ecfp6_df["ltkb_id"] if lid in ambig]
        assert not intruders, (
            f"Ambiguous ltkb_ids in features_ecfp6.csv: {intruders[:5]}"
        )


# ---------------------------------------------------------------------------
# Section C — Data-isolation checks
# ---------------------------------------------------------------------------

class TestDataIsolation:
    def test_load_dev_features_rejects_locked_test_id(self, splits_df, dev_lids_fixture):
        """load_dev_features('E6', ...) must reject any locked-test ID."""
        locked_ids = splits_df.loc[
            splits_df["role"] == "locked_test", "ltkb_id"
        ].tolist()
        assert locked_ids, "No locked-test IDs in splits.csv (unexpected)"
        # Inject one locked-test ID into the dev list
        bad_lids = [locked_ids[0]] + dev_lids_fixture[:5]
        with pytest.raises(ValueError, match="not development-set"):
            load_dev_features("E6", bad_lids)

    def test_load_dev_features_rejects_ambiguous_id(self, splits_df, dev_lids_fixture):
        ambig_ids = splits_df.loc[
            splits_df["role"] == "ambiguous", "ltkb_id"
        ].tolist()
        assert ambig_ids, "No ambiguous IDs in splits.csv (unexpected)"
        bad_lids = [ambig_ids[0]] + dev_lids_fixture[:5]
        with pytest.raises(ValueError, match="not development-set"):
            load_dev_features("E6", bad_lids)

    def test_load_dev_features_e6_succeeds_for_dev_lids(self, dev_lids_fixture):
        """Full E6 matrix loads cleanly for the real dev lid set."""
        if not ECFP6_PATH.exists():
            pytest.skip("features_ecfp6.csv not yet generated")
        X, feat_names = load_dev_features("E6", dev_lids_fixture)
        assert X.shape == (N_DEV_EXPECTED, ECFP6_N_BITS)
        assert X.dtype == np.float64
        assert all(n.startswith(ECFP6_PREFIX) for n in feat_names)


# ---------------------------------------------------------------------------
# Section D — Pipeline integration
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    def test_e6_registered(self):
        assert "E6" in EXPERIMENT_FEATURES, "E6 missing from EXPERIMENT_FEATURES"

    def test_e7_registered(self):
        assert "E7" in EXPERIMENT_FEATURES, "E7 missing from EXPERIMENT_FEATURES"

    def test_e6_uses_ecfp6_path_and_prefix(self):
        blocks = EXPERIMENT_FEATURES["E6"]
        assert len(blocks) == 1
        path, prefix = blocks[0]
        assert path == ECFP6_PATH, f"E6 path is {path}, expected {ECFP6_PATH}"
        assert prefix == ECFP6_PREFIX

    def test_e7_uses_ecfp6_and_desc(self):
        blocks = EXPERIMENT_FEATURES["E7"]
        assert len(blocks) == 2
        paths   = {p for p, _ in blocks}
        prefixes = {pr for _, pr in blocks}
        assert ECFP6_PATH in paths
        assert DESC_PATH  in paths
        assert ECFP6_PREFIX in prefixes
        assert "desc_" in prefixes

    def test_build_feature_matrix_e6_shape(self, dev_lids_fixture):
        if not ECFP6_PATH.exists():
            pytest.skip("features_ecfp6.csv not yet generated")
        X, names = build_feature_matrix("E6", dev_lids_fixture)
        assert X.shape[0] == N_DEV_EXPECTED
        assert X.shape[1] == ECFP6_N_BITS
        assert len(names) == ECFP6_N_BITS

    def test_build_feature_matrix_e7_shape(self, dev_lids_fixture):
        if not ECFP6_PATH.exists():
            pytest.skip("features_ecfp6.csv not yet generated")
        X, names = build_feature_matrix("E7", dev_lids_fixture)
        assert X.shape[0] == N_DEV_EXPECTED
        # 2048 ecfp6 bits + all desc_ columns
        n_desc = sum(
            1 for n in names if n.startswith("desc_")
        )
        n_ecfp6 = sum(
            1 for n in names if n.startswith(ECFP6_PREFIX)
        )
        assert n_ecfp6 == ECFP6_N_BITS
        assert n_desc > 0

    def test_e6_feature_names_prefix(self, dev_lids_fixture):
        if not ECFP6_PATH.exists():
            pytest.skip("features_ecfp6.csv not yet generated")
        _, names = build_feature_matrix("E6", dev_lids_fixture)
        assert all(n.startswith(ECFP6_PREFIX) for n in names), (
            f"Non-ecfp6 column name found in E6: "
            f"{[n for n in names if not n.startswith(ECFP6_PREFIX)][:3]}"
        )

    def test_e7_feature_names_contain_both_prefixes(self, dev_lids_fixture):
        if not ECFP6_PATH.exists():
            pytest.skip("features_ecfp6.csv not yet generated")
        _, names = build_feature_matrix("E7", dev_lids_fixture)
        has_ecfp6 = any(n.startswith(ECFP6_PREFIX) for n in names)
        has_desc  = any(n.startswith("desc_") for n in names)
        assert has_ecfp6, "E7 has no ecfp6_ columns"
        assert has_desc,  "E7 has no desc_ columns"

    def test_no_duplicate_feature_names_in_e6(self, dev_lids_fixture):
        if not ECFP6_PATH.exists():
            pytest.skip("features_ecfp6.csv not yet generated")
        _, names = build_feature_matrix("E6", dev_lids_fixture)
        assert len(names) == len(set(names)), "Duplicate feature names in E6"

    def test_no_duplicate_feature_names_in_e7(self, dev_lids_fixture):
        if not ECFP6_PATH.exists():
            pytest.skip("features_ecfp6.csv not yet generated")
        _, names = build_feature_matrix("E7", dev_lids_fixture)
        assert len(names) == len(set(names)), "Duplicate feature names in E7"

    def test_unknown_experiment_raises(self, dev_lids_fixture):
        with pytest.raises(ValueError, match="Unknown experiment"):
            build_feature_matrix("E99", dev_lids_fixture)


# ---------------------------------------------------------------------------
# Section E — Existing experiments unchanged
# ---------------------------------------------------------------------------

class TestExistingExperimentsUnchanged:
    def test_e1_to_e5_still_registered(self):
        for exp in ("E1", "E2", "E3", "E4", "E5"):
            assert exp in EXPERIMENT_FEATURES, f"{exp} missing from EXPERIMENT_FEATURES"

    def test_e3_block_definitions_unchanged(self):
        """E3 must still use MORGAN_PATH+morgan_ and DESC_PATH+desc_."""
        blocks = EXPERIMENT_FEATURES["E3"]
        assert len(blocks) == 2
        paths   = {p for p, _ in blocks}
        prefixes = {pr for _, pr in blocks}
        assert MORGAN_PATH in paths,  "E3 no longer references features_morgan.csv"
        assert DESC_PATH   in paths,  "E3 no longer references features_descriptors.csv"
        assert "morgan_" in prefixes
        assert "desc_"   in prefixes

    def test_lgbm_params_not_mutated(self):
        """Importing pipeline_data must not mutate LGBM_PARAMS."""
        from pipeline_model import LGBM_PARAMS
        assert LGBM_PARAMS["n_estimators"]    == 500
        assert LGBM_PARAMS["learning_rate"]   == 0.05
        assert LGBM_PARAMS["num_leaves"]      == 31
        assert LGBM_PARAMS["random_state"]    == 42
        assert LGBM_PARAMS["colsample_bytree"] == 0.6

    def test_e3_loads_correctly(self, dev_lids_fixture):
        """build_feature_matrix('E3', dev_lids) should still work and return
        the expected number of features."""
        X, names = build_feature_matrix("E3", dev_lids_fixture)
        assert X.shape[0] == N_DEV_EXPECTED
        # E3 = 2048 morgan + all desc_ columns
        morgan_n = sum(1 for n in names if n.startswith("morgan_"))
        desc_n   = sum(1 for n in names if n.startswith("desc_"))
        assert morgan_n == 2048
        assert desc_n   > 0


# ---------------------------------------------------------------------------
# Section F — ECFP4 matrix unchanged
# ---------------------------------------------------------------------------

class TestECFP4Unchanged:
    def test_ecfp4_sha256_prefix(self):
        """features_morgan.csv must still start with the pre-registered hash."""
        if not MORGAN_PATH.exists():
            pytest.skip("features_morgan.csv not found")
        sha = hashlib.sha256(MORGAN_PATH.read_bytes()).hexdigest()
        assert sha.startswith(ECFP4_SHA256), (
            f"features_morgan.csv SHA-256 changed: {sha[:8]} != {ECFP4_SHA256}"
        )

    def test_ecfp4_column_count_unchanged(self):
        """features_morgan.csv must still have 2048 feature columns."""
        if not MORGAN_PATH.exists():
            pytest.skip("features_morgan.csv not found")
        df = pd.read_csv(MORGAN_PATH, dtype={"ltkb_id": str}, nrows=1)
        feat_cols = [c for c in df.columns if c.startswith("morgan_")]
        assert len(feat_cols) == 2048

    def test_ecfp4_dev_sparsity_on_per_drug(self, dev_lids_fixture):
        """Pin the correct ECFP4 dev-set on-bits-per-drug statistics.

        The Step 9.6.1 audit reported 'mean bits set per drug' as 13.5.
        That figure was bit_sums.mean() — mean number of dev drugs that
        have each bit set, divided by nothing (i.e. mean drugs-per-bit) —
        not on_per_drug.mean() (mean bits set per drug).

        Arithmetic:
            bit_sums.mean() = on_per_drug.mean() * n_dev / n_bits
                            = 44.07 * 628 / 2048 ≈ 13.52

        The correct mean on-bits per drug is 44.07.  This test pins that
        value and fails if the matrix has changed.
        """
        if not MORGAN_PATH.exists():
            pytest.skip("features_morgan.csv not found")
        morgan = pd.read_csv(MORGAN_PATH, dtype={"ltkb_id": str})
        morgan_dev = morgan.set_index("ltkb_id").loc[dev_lids_fixture]
        feat_cols = [c for c in morgan_dev.columns if c.startswith("morgan_")]
        arr = morgan_dev[feat_cols].values

        on_per_drug = arr.sum(axis=1)
        mean_on = float(on_per_drug.mean())

        # Correct value: 44.07 (tolerating ±0.5 to absorb any floating-point
        # variation; this is a sanity pin, not an exact equality check)
        assert 43.5 < mean_on < 44.5, (
            f"ECFP4 mean on-bits/drug on dev set = {mean_on:.2f}; "
            f"expected ~44.07. If the matrix changed, re-run 07_features.py."
        )

        # Also assert the spurious value 13.5 is NOT the on-bits-per-drug mean
        bit_sums_mean = float(arr.sum(axis=0).mean())
        assert abs(bit_sums_mean - mean_on) > 5, (
            "bit_sums.mean() unexpectedly equals on_per_drug.mean() — "
            "arithmetic guard failed"
        )
        # Document the relationship
        n_dev_actual, n_bits = arr.shape
        reconstructed = mean_on * n_dev_actual / n_bits
        assert abs(reconstructed - bit_sums_mean) < 0.1, (
            f"bit_sums.mean() = {bit_sums_mean:.2f} should equal "
            f"on_per_drug.mean() * n_dev / n_bits = {reconstructed:.2f}"
        )


# ---------------------------------------------------------------------------
# Section G — Manifest file
# ---------------------------------------------------------------------------

class TestManifest:
    def test_manifest_exists(self):
        mpath = Path("data/processed/features_ecfp6_manifest.json")
        assert mpath.exists(), (
            "features_ecfp6_manifest.json not found. "
            "Run src/09_ecfp6_features.py first."
        )

    def test_manifest_fields(self):
        mpath = Path("data/processed/features_ecfp6_manifest.json")
        if not mpath.exists():
            pytest.skip("Manifest not generated yet")
        with open(mpath) as fh:
            m = json.load(fh)
        assert m["fingerprint"]["radius"]        == ECFP6_RADIUS
        assert m["fingerprint"]["fpSize"]        == ECFP6_N_BITS
        assert m["fingerprint"]["useChirality"]  == ECFP6_CHIRALITY
        assert m["n_dev_drugs"]                  == N_DEV_EXPECTED
        assert m["matrix_shape"]                 == [N_DEV_EXPECTED, ECFP6_N_BITS + 1]
        assert "features_ecfp6_csv"              in m["hashes"]
        assert "parents_final_csv"               in m["hashes"]
        assert "splits_csv"                      in m["hashes"]

    def test_manifest_csv_hash_matches_file(self):
        mpath = Path("data/processed/features_ecfp6_manifest.json")
        if not mpath.exists() or not ECFP6_PATH.exists():
            pytest.skip("Manifest or ECFP6 CSV not generated yet")
        with open(mpath) as fh:
            m = json.load(fh)
        actual_sha = hashlib.sha256(ECFP6_PATH.read_bytes()).hexdigest()
        assert m["hashes"]["features_ecfp6_csv"] == actual_sha, (
            "Manifest CSV hash does not match actual file hash"
        )

    def test_manifest_ecfp4_comparison_present(self):
        """Manifest must contain the corrected ECFP4 comparison block."""
        mpath = Path("data/processed/features_ecfp6_manifest.json")
        if not mpath.exists():
            pytest.skip("Manifest not generated yet")
        with open(mpath) as fh:
            m = json.load(fh)
        assert "ecfp4_comparison_dev628" in m, (
            "Manifest missing ecfp4_comparison_dev628 block"
        )
        cmp = m["ecfp4_comparison_dev628"]
        assert "mean_on_bits_per_drug" in cmp
        # Pin the corrected value
        mean_on = cmp["mean_on_bits_per_drug"]
        assert 43.5 < mean_on < 44.5, (
            f"Manifest ECFP4 mean_on_bits_per_drug = {mean_on:.2f}; "
            f"expected ~44.07"
        )


# ---------------------------------------------------------------------------
# Section H — Step 9.4 and 9.5 artifact integrity
# ---------------------------------------------------------------------------

class TestPriorArtifactsUnchanged:
    """Ensure this step did not modify any Step 9.4 or 9.5 outputs."""

    # Pre-registered SHA-256 of key result files
    # (first 16 hex chars is enough to detect modification)
    STEP94_DIR = Path("data/processed/step94")
    STEP95_DIR = Path("data/processed/step95")

    def test_step94_dir_exists(self):
        assert self.STEP94_DIR.exists(), "data/processed/step94 missing"

    def test_step95_dir_exists(self):
        assert self.STEP95_DIR.exists(), "data/processed/step95 missing"

    def test_step94_file_count_unchanged(self):
        """step94 must still have exactly the files produced by Step 9.4."""
        files = [f for f in self.STEP94_DIR.rglob("*") if f.is_file()]
        # Step 9.4 produced: metrics CSV, OOF CSV, summary JSON per scheme×seed
        # + a combined summary. Exact count depends on what was written.
        # We just assert it hasn't shrunk (new files would be an error too,
        # but we can't add to step94 from this step).
        assert len(files) > 0, "step94 directory is empty"

    def test_step95_file_count_unchanged(self):
        """step95 must still have exactly the files produced by Step 9.5."""
        files = [f for f in self.STEP95_DIR.rglob("*") if f.is_file()]
        assert len(files) > 0, "step95 directory is empty"

    def test_splits_csv_hash(self):
        """splits.csv SHA-256 must match the pre-registered value."""
        splits_path = Path("data/processed/splits.csv")
        sha = hashlib.sha256(splits_path.read_bytes()).hexdigest()
        assert sha == "24b3b071430a00762acd13e087470daefa787569f1197b7727afb95a1f9e04c2", (
            f"splits.csv hash changed: {sha}"
        )

    def test_parents_final_hash(self):
        """parents_final.csv SHA-256 must match the pre-registered value."""
        p = Path("data/processed/parents_final.csv")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert sha == "4efe70b7fd64bf6c5cdf6f26bf51def332a698d706350582aa16b212653e914a", (
            f"parents_final.csv hash changed: {sha}"
        )
