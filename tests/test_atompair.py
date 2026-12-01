"""
tests/test_atompair.py
======================
Tests for Step 9.6.2.2 — AtomPair fingerprint feature matrix and pipeline
integration.

Coverage
--------
A. Fingerprint specification (synthetic / unit)
   - Correct length (2048 bits)
   - Binary values only
   - Deterministic generation (two independent generators → same vector)
   - Distinct from ECFP4 and ECFP6 (different representation)
   - includeChirality=False: enantiomers produce identical bit vectors
   - Aspirin on-bit count matches the value established during API inspection

B. Feature matrix file (data/processed/features_atompair.csv)
   - Exists after generation
   - Shape: 628 rows × 2049 columns (ltkb_id + 2048 bits)
   - Binary values only
   - No duplicate ltkb_ids
   - Dev-only: every ltkb_id has role='dev' in splits.csv
   - No locked-test IDs
   - No ambiguous IDs
   - Column names: ap_0000 … ap_2047
   - Row ordering matches load_dev_lids()

C. Data-isolation checks
   - load_dev_features('E8', ...) rejects locked-test IDs
   - load_dev_features('E8', ...) rejects ambiguous IDs
   - load_dev_features('E8', dev_lids) succeeds and returns float64 array

D. Pipeline integration
   - E8 and E9 registered in EXPERIMENT_FEATURES
   - E8 uses ATOMPAIR_PATH and prefix 'ap_'
   - E9 uses ATOMPAIR_PATH + DESC_PATH
   - build_feature_matrix('E8', dev_lids) → (628, 2048)
   - build_feature_matrix('E9', dev_lids) → (628, 2048 + n_desc)
   - E8 feature names all start with 'ap_'
   - E9 feature names contain both 'ap_' and 'desc_' prefixes
   - No duplicate feature names in E8 or E9

E. Existing experiments unchanged
   - E1–E7 still present with correct block definitions
   - E3 unchanged (ECFP4 + descriptors)
   - E6 unchanged (ECFP6)
   - LGBM_PARAMS not mutated

F. Existing feature artifacts unchanged
   - features_morgan.csv SHA-256 prefix matches pre-registered value
   - features_ecfp6.csv SHA-256 prefix matches pre-registered value
   - features_atompair.csv SHA-256 matches its own manifest

G. Manifest
   - Exists, contains all required fields
   - Fingerprint parameters recorded correctly
   - CSV hash in manifest matches the actual file

H. Import safety (no side-effects from importing the generation module)
   - Importing 09_atompair_features does not write any files

No models are trained. No predictions are generated. No cross-validation runs.
Synthetic SMILES are used for unit tests wherever possible.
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

# make src importable from tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline_data import (
    ATOMPAIR_PATH,
    DESC_PATH,
    ECFP6_PATH,
    EXPERIMENT_FEATURES,
    MORGAN_PATH,
    N_DEV,
    SPLITS_PATH,
    build_feature_matrix,
    load_dev_features,
    load_dev_lids,
    load_splits,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
AP_N_BITS    = 2048
AP_PREFIX    = "ap_"
N_DEV_EXPECT = 628

# Pre-registered SHA-256 prefixes for existing matrices
ECFP4_SHA256_PREFIX = "ca4b4168"
ECFP6_SHA256_PREFIX = "e44f06aa"

# Aspirin SMILES — same molecule used in ECFP6 tests
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"

# Expected on-bit count for aspirin AtomPair 2048-bit vector
# countSimulation=False: 50 bits (each unique atom-pair feature → 1 bit)
# countSimulation=True was 68 bits (rejected in audit — count-simulation inflates)
ASPIRIN_AP_ON_BITS = 50

# Production countSimulation setting — explicitly False
AP_COUNT_SIMULATION = False


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _ap_generator(fpSize: int = AP_N_BITS,
                  includeChirality: bool = False,
                  countSimulation: bool = AP_COUNT_SIMULATION) -> object:
    """Return an AtomPair generator with all production parameters explicit.

    countSimulation defaults to AP_COUNT_SIMULATION (False) so every caller
    matches the production generator unless explicitly overriding.
    """
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetAtomPairGenerator(
        fpSize=fpSize,
        includeChirality=includeChirality,
        countSimulation=countSimulation,
    )


def _mol(smiles: str):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles)


def _fp_to_array(fp) -> np.ndarray:
    arr = np.zeros(AP_N_BITS, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def atompair_df():
    if not ATOMPAIR_PATH.exists():
        pytest.skip(f"features_atompair.csv not generated at {ATOMPAIR_PATH}")
    return pd.read_csv(ATOMPAIR_PATH, dtype={"ltkb_id": str})


@pytest.fixture(scope="module")
def splits_df():
    return load_splits()


@pytest.fixture(scope="module")
def dev_lids_fixture():
    return load_dev_lids()


# ===========================================================================
# A. Fingerprint specification
# ===========================================================================

class TestFingerprintSpec:

    def test_bit_length(self):
        gen = _ap_generator()
        fp = gen.GetFingerprint(_mol(ASPIRIN_SMILES))
        arr = _fp_to_array(fp)
        assert len(arr) == AP_N_BITS

    def test_binary_values(self):
        gen = _ap_generator()
        for smi in [ASPIRIN_SMILES, "c1ccccc1", "CCO", "CC(=O)N",
                    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]:  # caffeine
            arr = _fp_to_array(gen.GetFingerprint(_mol(smi)))
            assert set(arr.tolist()).issubset({0, 1}), (
                f"Non-binary values for SMILES {smi}"
            )

    def test_deterministic_generation(self):
        """Two independent generators on the same SMILES → identical vector."""
        gen_a = _ap_generator()
        gen_b = _ap_generator()
        mol = _mol(ASPIRIN_SMILES)
        arr_a = _fp_to_array(gen_a.GetFingerprint(mol))
        arr_b = _fp_to_array(gen_b.GetFingerprint(mol))
        np.testing.assert_array_equal(arr_a, arr_b)

    def test_distinct_from_ecfp4(self):
        """AtomPair and ECFP4 must produce different bit vectors for aspirin."""
        from rdkit.Chem import rdFingerprintGenerator
        ap_gen = _ap_generator()
        ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=AP_N_BITS)
        mol = _mol(ASPIRIN_SMILES)
        arr_ap    = _fp_to_array(ap_gen.GetFingerprint(mol))
        arr_ecfp4 = _fp_to_array(ecfp4_gen.GetFingerprint(mol))
        assert not np.array_equal(arr_ap, arr_ecfp4), (
            "AtomPair and ECFP4 produced identical bits for aspirin — "
            "representations are not distinct"
        )

    def test_distinct_from_ecfp6(self):
        """AtomPair and ECFP6 must produce different bit vectors for aspirin."""
        from rdkit.Chem import rdFingerprintGenerator
        ap_gen    = _ap_generator()
        ecfp6_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=AP_N_BITS)
        mol = _mol(ASPIRIN_SMILES)
        arr_ap    = _fp_to_array(ap_gen.GetFingerprint(mol))
        arr_ecfp6 = _fp_to_array(ecfp6_gen.GetFingerprint(mol))
        assert not np.array_equal(arr_ap, arr_ecfp6), (
            "AtomPair and ECFP6 produced identical bits for aspirin"
        )

    def test_chirality_false_enantiomers_match(self):
        """With includeChirality=False, enantiomers produce identical bit vectors
        AND identical sparse count fingerprints (same feature keys and counts).

        countSimulation is passed explicitly to match the production generator.
        This verifies the property at the sparse level, not just the hashed
        bit-vector level (which could mask differences via hash collisions).
        """
        gen = _ap_generator(includeChirality=False,
                            countSimulation=AP_COUNT_SIMULATION)
        mol_r = _mol("[C@@H](O)(C)C(=O)O")  # R-lactic acid
        mol_s = _mol("[C@H](O)(C)C(=O)O")   # S-lactic acid

        # Bit-vector check
        arr_r = _fp_to_array(gen.GetFingerprint(mol_r))
        arr_s = _fp_to_array(gen.GetFingerprint(mol_s))
        np.testing.assert_array_equal(arr_r, arr_s, err_msg=(
            "Enantiomers should produce identical AtomPair bits when "
            "includeChirality=False"
        ))

        # Sparse count check — the stronger assertion
        cnt_r = gen.GetCountFingerprint(mol_r).GetNonzeroElements()
        cnt_s = gen.GetCountFingerprint(mol_s).GetNonzeroElements()
        assert cnt_r == cnt_s, (
            "Enantiomers should produce identical sparse count fingerprints when "
            f"includeChirality=False. Only in R: "
            f"{set(cnt_r)-set(cnt_s)}, only in S: {set(cnt_s)-set(cnt_r)}"
        )

    def test_aspirin_on_bits_expected(self):
        """AtomPair on-bit count for aspirin with countSimulation=False is 50.

        countSimulation=False: each unique atom-pair feature activates exactly
        one bit.  Aspirin has 50 unique (atom_invariant_pair, distance) triples.
        This was 68 with countSimulation=True (rejected in Step 9.6.2.2 audit).
        """
        gen = _ap_generator(countSimulation=AP_COUNT_SIMULATION)
        n_on = gen.GetFingerprint(_mol(ASPIRIN_SMILES)).GetNumOnBits()
        assert n_on == ASPIRIN_AP_ON_BITS, (
            f"Expected {ASPIRIN_AP_ON_BITS} on-bits for aspirin AtomPair "
            f"(countSimulation=False), got {n_on}"
        )

    def test_production_generator_count_simulation_false(self):
        """The production generator must have countSimulation=False in its info string."""
        gen = _ap_generator(countSimulation=AP_COUNT_SIMULATION)
        info = gen.GetInfoString()
        assert "countSimulation=0" in info, (
            f"Expected countSimulation=0 in generator info, got: {info}"
        )

    def test_count_simulation_false_fewer_bits_than_true(self):
        """countSimulation=False produces fewer or equal on-bits than True
        because each feature maps to exactly 1 bit rather than up to 4."""
        gen_false = _ap_generator(countSimulation=False)
        gen_true  = _ap_generator(countSimulation=True)
        for smi in [ASPIRIN_SMILES,
                    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",   # ibuprofen
                    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]: # caffeine
            mol = _mol(smi)
            n_false = gen_false.GetFingerprint(mol).GetNumOnBits()
            n_true  = gen_true.GetFingerprint(mol).GetNumOnBits()
            assert n_false <= n_true, (
                f"countSimulation=False ({n_false}) should be <= True ({n_true}) "
                f"for {smi}"
            )

    def test_ap_denser_than_ecfp4(self):
        """AtomPair (countSimulation=False) still encodes more on-bits than ECFP4
        for typical drug molecules — global topology encodes more pairs than
        ECFP4's local environments."""
        from rdkit.Chem import rdFingerprintGenerator
        ap_gen    = _ap_generator(countSimulation=AP_COUNT_SIMULATION)
        ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=AP_N_BITS)
        smiles_list = [ASPIRIN_SMILES,
                       "CC(C)Cc1ccc(C(C)C(=O)O)cc1",   # ibuprofen
                       "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"] # caffeine
        for smi in smiles_list:
            mol = _mol(smi)
            n_ap    = ap_gen.GetFingerprint(mol).GetNumOnBits()
            n_ecfp4 = ecfp4_gen.GetFingerprint(mol).GetNumOnBits()
            assert n_ap > n_ecfp4, (
                f"AtomPair (countSimulation=False, {n_ap}) should have more "
                f"on-bits than ECFP4 ({n_ecfp4}) for {smi}"
            )


# ===========================================================================
# B. Feature matrix file checks
# ===========================================================================

class TestFeatureMatrix:

    def test_file_exists(self):
        assert ATOMPAIR_PATH.exists(), (
            f"features_atompair.csv not found at {ATOMPAIR_PATH}. "
            "Run src/09_atompair_features.py first."
        )

    def test_row_count(self, atompair_df):
        assert len(atompair_df) == N_DEV_EXPECT, (
            f"Expected {N_DEV_EXPECT} rows, got {len(atompair_df)}"
        )

    def test_column_count(self, atompair_df):
        feat_cols = [c for c in atompair_df.columns if c.startswith(AP_PREFIX)]
        assert len(feat_cols) == AP_N_BITS, (
            f"Expected {AP_N_BITS} feature cols, got {len(feat_cols)}"
        )

    def test_total_column_count_including_ltkb_id(self, atompair_df):
        assert atompair_df.shape[1] == AP_N_BITS + 1

    def test_column_naming(self, atompair_df):
        feat_cols = [c for c in atompair_df.columns if c != "ltkb_id"]
        expected = [f"{AP_PREFIX}{i:04d}" for i in range(AP_N_BITS)]
        assert feat_cols == expected, (
            f"Column naming mismatch: first 3 got {feat_cols[:3]}, "
            f"expected {expected[:3]}"
        )

    def test_binary_values(self, atompair_df):
        feat_cols = [c for c in atompair_df.columns if c.startswith(AP_PREFIX)]
        unique_vals = set(atompair_df[feat_cols].values.flatten().tolist())
        assert unique_vals.issubset({0, 1}), (
            f"Non-binary values: {unique_vals - {0, 1}}"
        )

    def test_no_duplicate_ltkb_ids(self, atompair_df):
        assert not atompair_df["ltkb_id"].duplicated().any(), (
            "Duplicate ltkb_id values in features_atompair.csv"
        )

    def test_row_order_matches_dev_lids(self, atompair_df, dev_lids_fixture):
        assert list(atompair_df["ltkb_id"]) == dev_lids_fixture, (
            "Row ordering in features_atompair.csv does not match load_dev_lids()"
        )

    def test_all_ids_are_dev(self, atompair_df, splits_df):
        dev_set = frozenset(
            splits_df.loc[splits_df["role"] == "dev", "ltkb_id"]
        )
        non_dev = [lid for lid in atompair_df["ltkb_id"] if lid not in dev_set]
        assert not non_dev, (
            f"{len(non_dev)} non-dev ltkb_ids in features_atompair.csv: "
            f"{non_dev[:5]}"
        )

    def test_no_locked_test_ids(self, atompair_df, splits_df):
        locked = frozenset(
            splits_df.loc[splits_df["role"] == "locked_test", "ltkb_id"]
        )
        intruders = [lid for lid in atompair_df["ltkb_id"] if lid in locked]
        assert not intruders, (
            f"Locked-test ltkb_ids in features_atompair.csv: {intruders[:5]}"
        )

    def test_no_ambiguous_ids(self, atompair_df, splits_df):
        ambig = frozenset(
            splits_df.loc[splits_df["role"] == "ambiguous", "ltkb_id"]
        )
        intruders = [lid for lid in atompair_df["ltkb_id"] if lid in ambig]
        assert not intruders, (
            f"Ambiguous ltkb_ids in features_atompair.csv: {intruders[:5]}"
        )


# ===========================================================================
# C. Data-isolation checks
# ===========================================================================

class TestDataIsolation:

    def test_load_dev_features_rejects_locked_test_id(self, splits_df,
                                                       dev_lids_fixture):
        locked_ids = splits_df.loc[
            splits_df["role"] == "locked_test", "ltkb_id"
        ].tolist()
        assert locked_ids
        bad_lids = [locked_ids[0]] + dev_lids_fixture[:5]
        with pytest.raises(ValueError, match="not development-set"):
            load_dev_features("E8", bad_lids)

    def test_load_dev_features_rejects_ambiguous_id(self, splits_df,
                                                     dev_lids_fixture):
        ambig_ids = splits_df.loc[
            splits_df["role"] == "ambiguous", "ltkb_id"
        ].tolist()
        assert ambig_ids
        bad_lids = [ambig_ids[0]] + dev_lids_fixture[:5]
        with pytest.raises(ValueError, match="not development-set"):
            load_dev_features("E8", bad_lids)

    def test_load_dev_features_e8_succeeds(self, dev_lids_fixture):
        if not ATOMPAIR_PATH.exists():
            pytest.skip("features_atompair.csv not generated")
        X, feat_names = load_dev_features("E8", dev_lids_fixture)
        assert X.shape == (N_DEV_EXPECT, AP_N_BITS)
        assert X.dtype == np.float64
        assert all(n.startswith(AP_PREFIX) for n in feat_names)


# ===========================================================================
# D. Pipeline integration
# ===========================================================================

class TestPipelineIntegration:

    def test_e8_registered(self):
        assert "E8" in EXPERIMENT_FEATURES

    def test_e9_registered(self):
        assert "E9" in EXPERIMENT_FEATURES

    def test_e8_uses_atompair_path_and_prefix(self):
        blocks = EXPERIMENT_FEATURES["E8"]
        assert len(blocks) == 1
        path, prefix = blocks[0]
        assert path == ATOMPAIR_PATH, (
            f"E8 path is {path}, expected {ATOMPAIR_PATH}"
        )
        assert prefix == AP_PREFIX

    def test_e9_uses_atompair_and_desc(self):
        blocks = EXPERIMENT_FEATURES["E9"]
        assert len(blocks) == 2
        paths    = {p  for p,  _ in blocks}
        prefixes = {pr for _, pr in blocks}
        assert ATOMPAIR_PATH in paths
        assert DESC_PATH     in paths
        assert AP_PREFIX in prefixes
        assert "desc_"   in prefixes

    def test_build_feature_matrix_e8_shape(self, dev_lids_fixture):
        if not ATOMPAIR_PATH.exists():
            pytest.skip("features_atompair.csv not generated")
        X, names = build_feature_matrix("E8", dev_lids_fixture)
        assert X.shape[0] == N_DEV_EXPECT
        assert X.shape[1] == AP_N_BITS
        assert len(names)  == AP_N_BITS

    def test_build_feature_matrix_e9_shape(self, dev_lids_fixture):
        if not ATOMPAIR_PATH.exists():
            pytest.skip("features_atompair.csv not generated")
        X, names = build_feature_matrix("E9", dev_lids_fixture)
        assert X.shape[0] == N_DEV_EXPECT
        n_ap   = sum(1 for n in names if n.startswith(AP_PREFIX))
        n_desc = sum(1 for n in names if n.startswith("desc_"))
        assert n_ap   == AP_N_BITS
        assert n_desc  > 0

    def test_e8_feature_names_prefix(self, dev_lids_fixture):
        if not ATOMPAIR_PATH.exists():
            pytest.skip("features_atompair.csv not generated")
        _, names = build_feature_matrix("E8", dev_lids_fixture)
        assert all(n.startswith(AP_PREFIX) for n in names), (
            f"Non-ap_ name in E8: "
            f"{[n for n in names if not n.startswith(AP_PREFIX)][:3]}"
        )

    def test_e9_feature_names_contain_both_prefixes(self, dev_lids_fixture):
        if not ATOMPAIR_PATH.exists():
            pytest.skip("features_atompair.csv not generated")
        _, names = build_feature_matrix("E9", dev_lids_fixture)
        assert any(n.startswith(AP_PREFIX)  for n in names), "E9 has no ap_ columns"
        assert any(n.startswith("desc_")    for n in names), "E9 has no desc_ columns"

    def test_no_duplicate_feature_names_e8(self, dev_lids_fixture):
        if not ATOMPAIR_PATH.exists():
            pytest.skip("features_atompair.csv not generated")
        _, names = build_feature_matrix("E8", dev_lids_fixture)
        assert len(names) == len(set(names)), "Duplicate feature names in E8"

    def test_no_duplicate_feature_names_e9(self, dev_lids_fixture):
        if not ATOMPAIR_PATH.exists():
            pytest.skip("features_atompair.csv not generated")
        _, names = build_feature_matrix("E9", dev_lids_fixture)
        assert len(names) == len(set(names)), "Duplicate feature names in E9"

    def test_unknown_experiment_raises(self, dev_lids_fixture):
        with pytest.raises(ValueError, match="Unknown experiment"):
            build_feature_matrix("E99", dev_lids_fixture)


# ===========================================================================
# E. Existing experiments unchanged
# ===========================================================================

class TestExistingExperimentsUnchanged:

    def test_e1_to_e7_still_registered(self):
        for exp in ("E1", "E2", "E3", "E4", "E5", "E6", "E7"):
            assert exp in EXPERIMENT_FEATURES, (
                f"{exp} missing from EXPERIMENT_FEATURES"
            )

    def test_e3_block_definitions_unchanged(self):
        blocks = EXPERIMENT_FEATURES["E3"]
        assert len(blocks) == 2
        paths    = {p  for p,  _ in blocks}
        prefixes = {pr for _, pr in blocks}
        assert MORGAN_PATH in paths,  "E3 no longer references features_morgan.csv"
        assert DESC_PATH   in paths,  "E3 no longer references features_descriptors.csv"
        assert "morgan_" in prefixes
        assert "desc_"   in prefixes

    def test_e6_block_definition_unchanged(self):
        blocks = EXPERIMENT_FEATURES["E6"]
        assert len(blocks) == 1
        path, prefix = blocks[0]
        assert path   == ECFP6_PATH, f"E6 path changed to {path}"
        assert prefix == "ecfp6_"

    def test_lgbm_params_not_mutated(self):
        from pipeline_model import LGBM_PARAMS
        assert LGBM_PARAMS["n_estimators"]     == 500
        assert LGBM_PARAMS["learning_rate"]    == 0.05
        assert LGBM_PARAMS["num_leaves"]       == 31
        assert LGBM_PARAMS["random_state"]     == 42
        assert LGBM_PARAMS["colsample_bytree"] == 0.6

    def test_e3_loads_correctly(self, dev_lids_fixture):
        X, names = build_feature_matrix("E3", dev_lids_fixture)
        assert X.shape[0] == N_DEV_EXPECT
        morgan_n = sum(1 for n in names if n.startswith("morgan_"))
        desc_n   = sum(1 for n in names if n.startswith("desc_"))
        assert morgan_n == 2048
        assert desc_n    > 0


# ===========================================================================
# F. Existing feature artifacts unchanged
# ===========================================================================

class TestExistingArtifactsUnchanged:

    def test_ecfp4_sha256_prefix(self):
        if not MORGAN_PATH.exists():
            pytest.skip("features_morgan.csv not found")
        sha = hashlib.sha256(MORGAN_PATH.read_bytes()).hexdigest()
        assert sha.startswith(ECFP4_SHA256_PREFIX), (
            f"features_morgan.csv SHA-256 changed: {sha[:8]} != {ECFP4_SHA256_PREFIX}"
        )

    def test_ecfp6_sha256_prefix(self):
        if not ECFP6_PATH.exists():
            pytest.skip("features_ecfp6.csv not found")
        sha = hashlib.sha256(ECFP6_PATH.read_bytes()).hexdigest()
        assert sha.startswith(ECFP6_SHA256_PREFIX), (
            f"features_ecfp6.csv SHA-256 changed: {sha[:8]} != {ECFP6_SHA256_PREFIX}"
        )

    def test_splits_csv_hash(self):
        sha = hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest()
        assert sha == "24b3b071430a00762acd13e087470daefa787569f1197b7727afb95a1f9e04c2", (
            f"splits.csv hash changed: {sha}"
        )


# ===========================================================================
# G. Manifest
# ===========================================================================

class TestManifest:
    _MPATH = Path("data/processed/features_atompair_manifest.json")

    def test_manifest_exists(self):
        assert self._MPATH.exists(), (
            f"features_atompair_manifest.json not found at {self._MPATH}"
        )

    def test_manifest_fingerprint_fields(self):
        if not self._MPATH.exists():
            pytest.skip("Manifest not generated")
        with open(self._MPATH) as fh:
            m = json.load(fh)
        fp = m["fingerprint"]
        assert fp["fpSize"]             == AP_N_BITS
        assert fp["includeChirality"]   == False         # noqa: E712
        assert fp["use2D"]              == True          # noqa: E712
        assert fp["countSimulation"]    == AP_COUNT_SIMULATION  # explicit field required
        assert fp["minDistance"]        == 1
        assert fp["maxDistance"]        == 30
        assert fp["column_prefix"]      == AP_PREFIX
        assert fp["generator_api"]      == "rdFingerprintGenerator.GetAtomPairGenerator"
        assert "generator_info_string"  in fp
        # InfoString must agree with explicit parameter
        assert "countSimulation=0" in fp["generator_info_string"], (
            f"generator_info_string does not confirm countSimulation=0: "
            f"{fp['generator_info_string']}"
        )

    def test_manifest_scope_and_counts(self):
        if not self._MPATH.exists():
            pytest.skip("Manifest not generated")
        with open(self._MPATH) as fh:
            m = json.load(fh)
        assert m["n_dev_drugs"]    == N_DEV_EXPECT
        assert m["matrix_shape"]   == [N_DEV_EXPECT, AP_N_BITS + 1]
        assert "features_atompair_csv" in m["hashes"]
        assert "parents_final_csv"     in m["hashes"]
        assert "splits_csv"            in m["hashes"]

    def test_manifest_csv_hash_matches_file(self):
        if not self._MPATH.exists() or not ATOMPAIR_PATH.exists():
            pytest.skip("Manifest or AtomPair CSV not generated")
        with open(self._MPATH) as fh:
            m = json.load(fh)
        actual = hashlib.sha256(ATOMPAIR_PATH.read_bytes()).hexdigest()
        assert m["hashes"]["features_atompair_csv"] == actual, (
            "Manifest CSV hash does not match actual file hash"
        )

    def test_manifest_diagnostics_present(self):
        if not self._MPATH.exists():
            pytest.skip("Manifest not generated")
        with open(self._MPATH) as fh:
            m = json.load(fh)
        diag = m["diagnostics"]
        for key in ("constant_bits", "singleton_bits",
                    "bits_in_fewer_than_5_drugs", "bits_in_5_or_more_drugs",
                    "mean_on_bits_per_drug", "mean_bit_density"):
            assert key in diag, f"diagnostics missing key: {key}"


# ===========================================================================
# H. Import safety
# ===========================================================================

class TestImportSafety:
    """Importing the generation module must not write any files."""

    @staticmethod
    def _atompair_snapshot() -> dict[str, str]:
        """SHA-256 snapshot of features_atompair.csv and manifest, if present."""
        snap: dict[str, str] = {}
        for p in [ATOMPAIR_PATH,
                  Path("data/processed/features_atompair_manifest.json")]:
            if p.is_file():
                snap[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        return snap

    def test_import_no_side_effects(self):
        """Importing (or re-importing) 09_atompair_features writes nothing."""
        import importlib
        import sys

        before = self._atompair_snapshot()
        # Import (or reload if already cached)
        mod_name = "09_atompair_features"
        # The module name contains a digit prefix; use importlib machinery
        spec = importlib.util.spec_from_file_location(
            mod_name,
            str(Path(__file__).resolve().parent.parent
                / "src" / "09_atompair_features.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)   # type: ignore[union-attr]
        after = self._atompair_snapshot()

        modified = {k: (before[k], after[k])
                    for k in before if k in after and before[k] != after[k]}
        added    = {k for k in after if k not in before}

        assert not added,    f"Import created new atompair files: {added}"
        assert not modified, (
            f"Import modified existing atompair files: "
            + ", ".join(f"{k}: {v[0][:8]}→{v[1][:8]}"
                        for k, v in modified.items())
        )
