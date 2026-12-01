"""
tests/test_rdkit_path.py
========================
Tests for Step 9.6.2.4 — RDKit Path fingerprint feature matrix
and pipeline integration.

Coverage
--------
A. API and representation
   - Correct generator class type
   - GetFingerprint returns ExplicitBitVect
   - Bit length is 2048
   - Binary values only
   - Deterministic generation (two independent generators → same vector)
   - InfoString contains countSimulation=0
   - InfoString contains fpSize=2048
   - InfoString contains bitsPerFeature=2 (numBitsPerFeature)
   - InfoString contains minPath=1 and maxPath=7
   - Distinct from ECFP4, ECFP6, AtomPair, Torsion

B. Molecular behaviour
   - Aspirin on-bit count pinned at 354 (countSimulation=False, all defaults)
   - Invalid SMILES → all-zero vector (call generate_rdkit_path() directly)
   - Methane (single heavy atom, no bonds) → zero bits (minPath=1 requires bond)
   - Ethane has non-zero bits (one bond, minPath=1)
   - includeChirality=False: enantiomers identical at bit-vector level
   - countSimulation=False produces ≤ bits vs True

C. Data integrity
   - File exists
   - Shape: 628 rows, 2049 columns total
   - Feature columns: exactly 2048 with prefix rdkit_path_
   - Correct column naming: rdkit_path_0000 … rdkit_path_2047
   - Binary values only
   - No duplicate ltkb_ids
   - No duplicate feature names
   - Exact ordered match with load_dev_lids()
   - No missing IDs
   - No extra IDs
   - No locked-test IDs
   - No ambiguous IDs
   - Manifest exists
   - Manifest parameters match production generator
   - Manifest hash matches actual CSV
   - Manifest diagnostics keys present
   - Recomputed diagnostics match manifest (tolerance 1e-6)
   - No constant-one bits

D. Pipeline integration
   - E12 registered in EXPERIMENT_FEATURES
   - E13 registered in EXPERIMENT_FEATURES
   - E12 → (RDKIT_PATH_PATH, "rdkit_path_")
   - E13 → (RDKIT_PATH_PATH, "rdkit_path_") + (DESC_PATH, "desc_")
   - build_feature_matrix E12 shape (628, 2048)
   - build_feature_matrix E13 shape (628, 2048 + n_desc)
   - E12 feature name prefixes all rdkit_path_
   - E13 feature name prefixes include rdkit_path_ and desc_
   - No duplicate feature names in E12 or E13
   - load_dev_features('E12', dev_lids) succeeds
   - load_dev_features rejects locked-test IDs
   - load_dev_features rejects ambiguous IDs
   - Unknown experiment raises ValueError

E. Existing experiments E1–E11 unchanged
   - All registered
   - E3, E8, E10 spot-checked for block definitions
   - LGBM_PARAMS not mutated

F. Artifact integrity
   - Pre-registered SHA-256 hashes for existing matrices unchanged
   - Torsion CSV hash matches manifest value
   - MACCS and descriptors prefix checks unchanged
   - Step 9.4 and 9.5 dirs exist and are non-empty

G. Import safety
   - Importing 09_rdkit_path_features writes no files
   - Reuse step95 snapshot approach
   - Importing pipeline_data writes no files

No models are trained. No predictions are generated. No cross-validation runs.
Synthetic SMILES are used for unit tests wherever possible.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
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
    MACCS_PATH,
    MORGAN_PATH,
    N_DEV,
    RDKIT_PATH_PATH,
    SPLITS_PATH,
    TORSION_PATH,
    build_feature_matrix,
    load_dev_features,
    load_dev_lids,
    load_splits,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RP_N_BITS         = 2048
RP_PREFIX         = "rdkit_path_"
N_DEV_EXPECT      = 628
RP_MIN_PATH       = 1
RP_MAX_PATH       = 7
RP_USE_HS         = True
RP_BRANCHED_PATHS = True
RP_USE_BOND_ORDER = True
RP_COUNT_SIMULATION     = False
RP_NUM_BITS_PER_FEATURE = 2

# Pre-registered SHA-256 hashes for existing matrices
ECFP4_SHA256     = "ca4b4168a36b008c95395a7951511e16677b05e6b966cffdbbcb94e4810b4b3c"
ECFP6_SHA256     = "e44f06aa1f84323b40aff492d0a6afa377a62c129c20818c387256ac6413b7df"
ATOMPAIR_SHA256  = "fb28955c6430aed92a4196b13ef4a1ba79c20a5464853a45e68e5bb1c6c9a682"
SPLITS_SHA256    = "24b3b071430a00762acd13e087470daefa787569f1197b7727afb95a1f9e04c2"
PARENTS_SHA256   = "4efe70b7fd64bf6c5cdf6f26bf51def332a698d706350582aa16b212653e914a"
TORSION_SHA256   = "72ca7746cfb816083fc51b43252569d9c3f9fed4ea67c38b9da8042a644c3548"

ASPIRIN_SMILES     = "CC(=O)Oc1ccccc1C(=O)O"
# Pinned on-bit count for aspirin with countSimulation=False, all defaults
ASPIRIN_RP_ON_BITS = 354

MANIFEST_PATH = Path("data/processed/features_rdkit_path_manifest.json")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _rp_generator(
    fpSize: int = RP_N_BITS,
    minPath: int = RP_MIN_PATH,
    maxPath: int = RP_MAX_PATH,
    useHs: bool = RP_USE_HS,
    branchedPaths: bool = RP_BRANCHED_PATHS,
    useBondOrder: bool = RP_USE_BOND_ORDER,
    countSimulation: bool = RP_COUNT_SIMULATION,
    numBitsPerFeature: int = RP_NUM_BITS_PER_FEATURE,
):
    """Return a GetRDKitFPGenerator generator with all parameters explicit."""
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetRDKitFPGenerator(
        fpSize=fpSize,
        minPath=minPath,
        maxPath=maxPath,
        useHs=useHs,
        branchedPaths=branchedPaths,
        useBondOrder=useBondOrder,
        countSimulation=countSimulation,
        numBitsPerFeature=numBitsPerFeature,
    )


def _mol(smiles: str):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles)


def _fp_to_array(fp, n_bits: int = RP_N_BITS) -> np.ndarray:
    arr = np.zeros(n_bits, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rdkit_path_df():
    if not RDKIT_PATH_PATH.exists():
        pytest.skip(f"features_rdkit_path.csv not found at {RDKIT_PATH_PATH}")
    return pd.read_csv(RDKIT_PATH_PATH, dtype={"ltkb_id": str})


@pytest.fixture(scope="module")
def splits_df():
    return load_splits()


@pytest.fixture(scope="module")
def dev_lids_fixture():
    return load_dev_lids()


# ===========================================================================
# A. API and representation
# ===========================================================================

class TestAPIAndRepresentation:

    def test_generator_class(self):
        gen = _rp_generator()
        assert "FingerprintGenerator64" in type(gen).__name__

    def test_fingerprint_type_explicit_bit_vect(self):
        gen = _rp_generator()
        fp = gen.GetFingerprint(_mol(ASPIRIN_SMILES))
        assert type(fp).__name__ == "ExplicitBitVect"

    def test_bit_length(self):
        gen = _rp_generator()
        fp = gen.GetFingerprint(_mol(ASPIRIN_SMILES))
        assert fp.GetNumBits() == RP_N_BITS

    def test_binary_values(self):
        gen = _rp_generator()
        for smi in [ASPIRIN_SMILES, "c1ccccc1", "CCO", "CC(=O)N",
                    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]:
            arr = _fp_to_array(gen.GetFingerprint(_mol(smi)))
            assert set(arr.tolist()).issubset({0, 1}), (
                f"Non-binary values for SMILES {smi}"
            )

    def test_deterministic_generation(self):
        gen_a = _rp_generator()
        gen_b = _rp_generator()
        mol = _mol(ASPIRIN_SMILES)
        arr_a = _fp_to_array(gen_a.GetFingerprint(mol))
        arr_b = _fp_to_array(gen_b.GetFingerprint(mol))
        np.testing.assert_array_equal(arr_a, arr_b)

    def test_info_string_count_simulation_false(self):
        gen = _rp_generator()
        info = gen.GetInfoString()
        assert "countSimulation=0" in info, (
            f"Expected countSimulation=0 in InfoString, got: {info}"
        )

    def test_info_string_fpsize(self):
        gen = _rp_generator()
        info = gen.GetInfoString()
        assert f"fpSize={RP_N_BITS}" in info, (
            f"Expected fpSize={RP_N_BITS} in InfoString, got: {info}"
        )

    def test_info_string_bits_per_feature(self):
        gen = _rp_generator()
        info = gen.GetInfoString()
        assert f"bitsPerFeature={RP_NUM_BITS_PER_FEATURE}" in info, (
            f"Expected bitsPerFeature={RP_NUM_BITS_PER_FEATURE} in InfoString, "
            f"got: {info}"
        )

    def test_info_string_min_path(self):
        gen = _rp_generator()
        info = gen.GetInfoString()
        assert f"minPath={RP_MIN_PATH}" in info, (
            f"Expected minPath={RP_MIN_PATH} in InfoString, got: {info}"
        )

    def test_info_string_max_path(self):
        gen = _rp_generator()
        info = gen.GetInfoString()
        assert f"maxPath={RP_MAX_PATH}" in info, (
            f"Expected maxPath={RP_MAX_PATH} in InfoString, got: {info}"
        )

    def test_distinct_from_ecfp4(self):
        from rdkit.Chem import rdFingerprintGenerator
        rp_gen    = _rp_generator()
        ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=RP_N_BITS
        )
        mol = _mol(ASPIRIN_SMILES)
        arr_rp    = _fp_to_array(rp_gen.GetFingerprint(mol))
        arr_ecfp4 = _fp_to_array(ecfp4_gen.GetFingerprint(mol))
        assert not np.array_equal(arr_rp, arr_ecfp4), (
            "RDKit Path and ECFP4 produced identical bits for aspirin"
        )

    def test_distinct_from_ecfp6(self):
        from rdkit.Chem import rdFingerprintGenerator
        rp_gen    = _rp_generator()
        ecfp6_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=3, fpSize=RP_N_BITS
        )
        mol = _mol(ASPIRIN_SMILES)
        arr_rp    = _fp_to_array(rp_gen.GetFingerprint(mol))
        arr_ecfp6 = _fp_to_array(ecfp6_gen.GetFingerprint(mol))
        assert not np.array_equal(arr_rp, arr_ecfp6), (
            "RDKit Path and ECFP6 produced identical bits for aspirin"
        )

    def test_distinct_from_atompair(self):
        from rdkit.Chem import rdFingerprintGenerator
        rp_gen = _rp_generator()
        ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(
            fpSize=RP_N_BITS, countSimulation=False
        )
        mol = _mol(ASPIRIN_SMILES)
        arr_rp = _fp_to_array(rp_gen.GetFingerprint(mol))
        arr_ap = _fp_to_array(ap_gen.GetFingerprint(mol))
        assert not np.array_equal(arr_rp, arr_ap), (
            "RDKit Path and AtomPair produced identical bits for aspirin"
        )

    def test_distinct_from_torsion(self):
        from rdkit.Chem import rdFingerprintGenerator
        rp_gen = _rp_generator()
        tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(
            fpSize=RP_N_BITS, countSimulation=False
        )
        mol = _mol(ASPIRIN_SMILES)
        arr_rp = _fp_to_array(rp_gen.GetFingerprint(mol))
        arr_tt = _fp_to_array(tt_gen.GetFingerprint(mol))
        assert not np.array_equal(arr_rp, arr_tt), (
            "RDKit Path and Torsion produced identical bits for aspirin"
        )


# ===========================================================================
# B. Molecular behaviour
# ===========================================================================

class TestMolecularBehaviour:

    def test_aspirin_on_bits_pinned(self):
        """Pinned on-bit count for aspirin with countSimulation=False."""
        gen = _rp_generator()
        n_on = gen.GetFingerprint(_mol(ASPIRIN_SMILES)).GetNumOnBits()
        assert n_on == ASPIRIN_RP_ON_BITS, (
            f"Expected {ASPIRIN_RP_ON_BITS} on-bits for aspirin "
            f"(countSimulation=False), got {n_on}"
        )

    def test_invalid_smiles_all_zero(self):
        """Unparseable SMILES → all-zero vector (matches existing convention)."""
        spec = importlib.util.spec_from_file_location(
            "09_rdkit_path_features",
            str(Path(__file__).resolve().parent.parent
                / "src" / "09_rdkit_path_features.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        result = mod.generate_rdkit_path("not_valid_smiles")
        assert result == [0] * RP_N_BITS

    def test_methane_all_zero(self):
        """Methane has no bonds — minPath=1 requires at least one bond."""
        gen = _rp_generator()
        fp = gen.GetFingerprint(_mol("C"))
        assert fp.GetNumOnBits() == 0, (
            f"Methane should have 0 path bits (no bonds), got {fp.GetNumOnBits()}"
        )

    def test_ethane_nonzero(self):
        """Ethane has one bond — should produce at least one bit."""
        gen = _rp_generator()
        fp = gen.GetFingerprint(_mol("CC"))
        assert fp.GetNumOnBits() >= 1, (
            f"Ethane should have >=1 path bits, got {fp.GetNumOnBits()}"
        )

    def test_chirality_false_enantiomers_match_bitvector(self):
        """includeChirality=False (default): enantiomers → identical bit vectors."""
        gen = _rp_generator()
        mol_r = _mol("[C@@H](O)(C)C(=O)O")
        mol_s = _mol("[C@H](O)(C)C(=O)O")
        arr_r = _fp_to_array(gen.GetFingerprint(mol_r))
        arr_s = _fp_to_array(gen.GetFingerprint(mol_s))
        np.testing.assert_array_equal(arr_r, arr_s, err_msg=(
            "Enantiomers should produce identical RDKit Path bits when "
            "includeChirality=False"
        ))

    def test_count_simulation_false_fewer_or_equal_bits(self):
        """countSimulation=False produces ≤ on-bits compared to True."""
        gen_false = _rp_generator(countSimulation=False)
        gen_true  = _rp_generator(countSimulation=True)
        for smi in [ASPIRIN_SMILES,
                    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]:
            mol = _mol(smi)
            n_f = gen_false.GetFingerprint(mol).GetNumOnBits()
            n_t = gen_true.GetFingerprint(mol).GetNumOnBits()
            assert n_f <= n_t, (
                f"countSimulation=False ({n_f}) should be <= True ({n_t}) "
                f"for {smi}"
            )


# ===========================================================================
# C. Data integrity
# ===========================================================================

class TestDataIntegrity:

    def test_file_exists(self):
        assert RDKIT_PATH_PATH.exists(), (
            f"features_rdkit_path.csv not found at {RDKIT_PATH_PATH}"
        )

    def test_row_count(self, rdkit_path_df):
        assert len(rdkit_path_df) == N_DEV_EXPECT

    def test_total_column_count(self, rdkit_path_df):
        assert rdkit_path_df.shape[1] == RP_N_BITS + 1

    def test_feature_column_count(self, rdkit_path_df):
        feat_cols = [c for c in rdkit_path_df.columns if c.startswith(RP_PREFIX)]
        assert len(feat_cols) == RP_N_BITS

    def test_column_naming(self, rdkit_path_df):
        feat_cols = [c for c in rdkit_path_df.columns if c != "ltkb_id"]
        expected = [f"{RP_PREFIX}{i:04d}" for i in range(RP_N_BITS)]
        assert feat_cols == expected

    def test_binary_values(self, rdkit_path_df):
        feat_cols = [c for c in rdkit_path_df.columns if c.startswith(RP_PREFIX)]
        unique_vals = set(rdkit_path_df[feat_cols].values.flatten().tolist())
        assert unique_vals.issubset({0, 1}), (
            f"Non-binary values: {unique_vals - {0, 1}}"
        )

    def test_no_duplicate_ltkb_ids(self, rdkit_path_df):
        assert not rdkit_path_df["ltkb_id"].duplicated().any()

    def test_no_duplicate_feature_names(self, rdkit_path_df):
        feat_cols = [c for c in rdkit_path_df.columns if c != "ltkb_id"]
        assert len(feat_cols) == len(set(feat_cols))

    def test_exact_ordered_id_match(self, rdkit_path_df, dev_lids_fixture):
        """Exact position-by-position equality against load_dev_lids()."""
        assert list(rdkit_path_df["ltkb_id"]) == dev_lids_fixture, (
            "Row ordering does not match load_dev_lids()"
        )

    def test_no_missing_ids(self, rdkit_path_df, dev_lids_fixture):
        missing = set(dev_lids_fixture) - set(rdkit_path_df["ltkb_id"])
        assert not missing, f"{len(missing)} dev IDs missing from CSV"

    def test_no_extra_ids(self, rdkit_path_df, dev_lids_fixture):
        extra = set(rdkit_path_df["ltkb_id"]) - set(dev_lids_fixture)
        assert not extra, f"{len(extra)} extra IDs in CSV"

    def test_no_locked_test_ids(self, rdkit_path_df, splits_df):
        locked = frozenset(
            splits_df.loc[splits_df["role"] == "locked_test", "ltkb_id"]
        )
        intruders = [lid for lid in rdkit_path_df["ltkb_id"] if lid in locked]
        assert not intruders, f"Locked-test IDs in CSV: {intruders[:5]}"

    def test_no_ambiguous_ids(self, rdkit_path_df, splits_df):
        ambig = frozenset(
            splits_df.loc[splits_df["role"] == "ambiguous", "ltkb_id"]
        )
        intruders = [lid for lid in rdkit_path_df["ltkb_id"] if lid in ambig]
        assert not intruders, f"Ambiguous IDs in CSV: {intruders[:5]}"

    def test_manifest_exists(self):
        assert MANIFEST_PATH.exists(), (
            f"Manifest not found at {MANIFEST_PATH}"
        )

    def test_manifest_parameters_match_generator(self):
        if not MANIFEST_PATH.exists():
            pytest.skip("Manifest not generated")
        with open(MANIFEST_PATH, encoding="utf-8") as fh:
            m = json.load(fh)
        fp = m["fingerprint"]
        assert fp["fpSize"]             == RP_N_BITS
        assert fp["minPath"]            == RP_MIN_PATH
        assert fp["maxPath"]            == RP_MAX_PATH
        assert fp["useHs"]              == RP_USE_HS
        assert fp["branchedPaths"]      == RP_BRANCHED_PATHS
        assert fp["useBondOrder"]       == RP_USE_BOND_ORDER
        assert fp["countSimulation"]    == RP_COUNT_SIMULATION
        assert fp["numBitsPerFeature"]  == RP_NUM_BITS_PER_FEATURE
        assert fp["column_prefix"]      == RP_PREFIX
        assert fp["generator_api"]      == (
            "rdFingerprintGenerator.GetRDKitFPGenerator"
        )
        assert "generator_info_string"  in fp
        info = fp["generator_info_string"]
        assert "countSimulation=0"           in info
        assert f"fpSize={RP_N_BITS}"         in info
        assert f"bitsPerFeature={RP_NUM_BITS_PER_FEATURE}" in info
        assert f"minPath={RP_MIN_PATH}"      in info
        assert f"maxPath={RP_MAX_PATH}"      in info

    def test_manifest_hash_matches_file(self):
        if not MANIFEST_PATH.exists() or not RDKIT_PATH_PATH.exists():
            pytest.skip("Files not generated")
        with open(MANIFEST_PATH, encoding="utf-8") as fh:
            m = json.load(fh)
        actual = _sha256(RDKIT_PATH_PATH)
        assert m["hashes"]["features_rdkit_path_csv"] == actual, (
            "Manifest CSV hash does not match actual file hash"
        )

    def test_manifest_diagnostics_present(self):
        if not MANIFEST_PATH.exists():
            pytest.skip("Manifest not generated")
        with open(MANIFEST_PATH, encoding="utf-8") as fh:
            m = json.load(fh)
        diag = m["diagnostics"]
        required = [
            "mean_on_bits_per_drug", "median_on_bits_per_drug",
            "min_on_bits_per_drug",  "max_on_bits_per_drug",
            "mean_bit_density",      "constant_zero_bits",
            "constant_one_bits",     "singleton_bits",
            "bits_in_fewer_than_5_drugs",
        ]
        for key in required:
            assert key in diag, f"diagnostics missing key: {key}"

    def test_manifest_diagnostics_match_recomputed(self, rdkit_path_df):
        """Recompute all diagnostics from the CSV and compare with the manifest."""
        if not MANIFEST_PATH.exists():
            pytest.skip("Manifest not generated")
        with open(MANIFEST_PATH, encoding="utf-8") as fh:
            m = json.load(fh)
        diag = m["diagnostics"]

        feat_cols = [c for c in rdkit_path_df.columns if c.startswith(RP_PREFIX)]
        arr = rdkit_path_df[feat_cols].values.astype(np.int32)
        on_per_drug = arr.sum(axis=1)
        bit_sums    = arr.sum(axis=0)
        n_dev       = len(rdkit_path_df)

        pairs = [
            ("mean_on_bits_per_drug",        float(on_per_drug.mean())),
            ("median_on_bits_per_drug",       float(np.median(on_per_drug))),
            ("min_on_bits_per_drug",          int(on_per_drug.min())),
            ("max_on_bits_per_drug",          int(on_per_drug.max())),
            ("mean_bit_density",              float(arr.mean())),
            ("constant_zero_bits",            int((bit_sums == 0).sum())),
            ("constant_one_bits",             int((bit_sums == n_dev).sum())),
            ("singleton_bits",                int((bit_sums == 1).sum())),
            ("bits_in_fewer_than_5_drugs",    int((bit_sums < 5).sum())),
        ]
        for key, expected in pairs:
            recorded = diag[key]
            assert abs(float(recorded) - float(expected)) < 1e-6, (
                f"Diagnostic mismatch for {key}: "
                f"manifest={recorded}, recomputed={expected}"
            )

    def test_no_constant_one_bits(self, rdkit_path_df):
        feat_cols = [c for c in rdkit_path_df.columns if c.startswith(RP_PREFIX)]
        arr = rdkit_path_df[feat_cols].values
        n_const_one = int((arr.sum(axis=0) == len(rdkit_path_df)).sum())
        assert n_const_one == 0, f"Unexpected {n_const_one} constant-one bits"


# ===========================================================================
# D. Pipeline integration
# ===========================================================================

class TestPipelineIntegration:

    def test_e12_registered(self):
        assert "E12" in EXPERIMENT_FEATURES

    def test_e13_registered(self):
        assert "E13" in EXPERIMENT_FEATURES

    def test_e12_uses_rdkit_path_path_and_prefix(self):
        blocks = EXPERIMENT_FEATURES["E12"]
        assert len(blocks) == 1
        path, prefix = blocks[0]
        assert path   == RDKIT_PATH_PATH, (
            f"E12 path is {path}, expected {RDKIT_PATH_PATH}"
        )
        assert prefix == RP_PREFIX

    def test_e13_uses_rdkit_path_and_desc(self):
        blocks = EXPERIMENT_FEATURES["E13"]
        assert len(blocks) == 2
        paths    = {p  for p,  _ in blocks}
        prefixes = {pr for _, pr in blocks}
        assert RDKIT_PATH_PATH in paths
        assert DESC_PATH       in paths
        assert RP_PREFIX       in prefixes
        assert "desc_"         in prefixes

    def test_build_e12_shape(self, dev_lids_fixture):
        if not RDKIT_PATH_PATH.exists():
            pytest.skip("features_rdkit_path.csv not generated")
        X, names = build_feature_matrix("E12", dev_lids_fixture)
        assert X.shape == (N_DEV_EXPECT, RP_N_BITS)
        assert len(names) == RP_N_BITS

    def test_build_e13_shape(self, dev_lids_fixture):
        if not RDKIT_PATH_PATH.exists():
            pytest.skip("features_rdkit_path.csv not generated")
        X, names = build_feature_matrix("E13", dev_lids_fixture)
        assert X.shape[0] == N_DEV_EXPECT
        n_rp   = sum(1 for n in names if n.startswith(RP_PREFIX))
        n_desc = sum(1 for n in names if n.startswith("desc_"))
        assert n_rp   == RP_N_BITS
        assert n_desc  > 0

    def test_e12_feature_name_prefix(self, dev_lids_fixture):
        if not RDKIT_PATH_PATH.exists():
            pytest.skip("features_rdkit_path.csv not generated")
        _, names = build_feature_matrix("E12", dev_lids_fixture)
        assert all(n.startswith(RP_PREFIX) for n in names)

    def test_e13_feature_name_prefixes(self, dev_lids_fixture):
        if not RDKIT_PATH_PATH.exists():
            pytest.skip("features_rdkit_path.csv not generated")
        _, names = build_feature_matrix("E13", dev_lids_fixture)
        assert any(n.startswith(RP_PREFIX) for n in names)
        assert any(n.startswith("desc_")   for n in names)

    def test_no_duplicate_feature_names_e12(self, dev_lids_fixture):
        if not RDKIT_PATH_PATH.exists():
            pytest.skip("features_rdkit_path.csv not generated")
        _, names = build_feature_matrix("E12", dev_lids_fixture)
        assert len(names) == len(set(names))

    def test_no_duplicate_feature_names_e13(self, dev_lids_fixture):
        if not RDKIT_PATH_PATH.exists():
            pytest.skip("features_rdkit_path.csv not generated")
        _, names = build_feature_matrix("E13", dev_lids_fixture)
        assert len(names) == len(set(names))

    def test_load_dev_features_e12_succeeds(self, dev_lids_fixture):
        if not RDKIT_PATH_PATH.exists():
            pytest.skip("features_rdkit_path.csv not generated")
        X, feat_names = load_dev_features("E12", dev_lids_fixture)
        assert X.shape == (N_DEV_EXPECT, RP_N_BITS)
        assert X.dtype == np.float64
        assert all(n.startswith(RP_PREFIX) for n in feat_names)

    def test_load_dev_features_rejects_locked_test(self, splits_df,
                                                    dev_lids_fixture):
        locked_ids = splits_df.loc[
            splits_df["role"] == "locked_test", "ltkb_id"
        ].tolist()
        assert locked_ids
        bad_lids = [locked_ids[0]] + dev_lids_fixture[:5]
        with pytest.raises(ValueError, match="not development-set"):
            load_dev_features("E12", bad_lids)

    def test_load_dev_features_rejects_ambiguous(self, splits_df,
                                                  dev_lids_fixture):
        ambig_ids = splits_df.loc[
            splits_df["role"] == "ambiguous", "ltkb_id"
        ].tolist()
        assert ambig_ids
        bad_lids = [ambig_ids[0]] + dev_lids_fixture[:5]
        with pytest.raises(ValueError, match="not development-set"):
            load_dev_features("E12", bad_lids)

    def test_unknown_experiment_raises(self, dev_lids_fixture):
        with pytest.raises(ValueError, match="Unknown experiment"):
            build_feature_matrix("E99", dev_lids_fixture)


# ===========================================================================
# E. Existing experiments E1–E11 unchanged
# ===========================================================================

class TestExistingExperimentsUnchanged:

    def test_e1_to_e11_registered(self):
        for exp in ("E1","E2","E3","E4","E5","E6","E7","E8","E9","E10","E11"):
            assert exp in EXPERIMENT_FEATURES, f"{exp} missing"

    def test_e3_block_definitions(self):
        blocks = EXPERIMENT_FEATURES["E3"]
        assert len(blocks) == 2
        paths    = {p  for p,  _ in blocks}
        prefixes = {pr for _, pr in blocks}
        assert MORGAN_PATH in paths
        assert DESC_PATH   in paths
        assert "morgan_" in prefixes
        assert "desc_"   in prefixes

    def test_e8_block_definition(self):
        blocks = EXPERIMENT_FEATURES["E8"]
        assert len(blocks) == 1
        path, prefix = blocks[0]
        assert path   == ATOMPAIR_PATH
        assert prefix == "ap_"

    def test_e10_block_definition(self):
        blocks = EXPERIMENT_FEATURES["E10"]
        assert len(blocks) == 1
        path, prefix = blocks[0]
        assert path   == TORSION_PATH
        assert prefix == "tt_"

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
        assert sum(1 for n in names if n.startswith("morgan_")) == 2048
        assert sum(1 for n in names if n.startswith("desc_"))   > 0


# ===========================================================================
# F. Artifact integrity
# ===========================================================================

class TestArtifactIntegrity:

    def test_ecfp4_hash_unchanged(self):
        assert _sha256(MORGAN_PATH) == ECFP4_SHA256, "features_morgan.csv changed"

    def test_ecfp6_hash_unchanged(self):
        assert _sha256(ECFP6_PATH) == ECFP6_SHA256, "features_ecfp6.csv changed"

    def test_atompair_hash_unchanged(self):
        assert _sha256(ATOMPAIR_PATH) == ATOMPAIR_SHA256, (
            "features_atompair.csv changed"
        )

    def test_torsion_hash_unchanged(self):
        assert _sha256(TORSION_PATH) == TORSION_SHA256, (
            "features_torsion.csv changed"
        )

    def test_maccs_hash_prefix_unchanged(self):
        sha = _sha256(MACCS_PATH)
        assert sha.startswith("bd9c1847"), (
            f"features_maccs.csv changed: {sha[:8]}"
        )

    def test_descriptors_hash_prefix_unchanged(self):
        sha = _sha256(Path("data/processed/features_descriptors.csv"))
        assert sha.startswith("63c092bd"), (
            f"features_descriptors.csv changed: {sha[:8]}"
        )

    def test_splits_hash_unchanged(self):
        assert _sha256(SPLITS_PATH) == SPLITS_SHA256, "splits.csv changed"

    def test_parents_final_hash_unchanged(self):
        assert _sha256(Path("data/processed/parents_final.csv")) == PARENTS_SHA256

    def test_step94_dir_exists_and_nonempty(self):
        d = Path("data/processed/step94")
        assert d.exists()
        assert len([f for f in d.rglob("*") if f.is_file()]) > 0

    def test_step95_dir_exists_and_nonempty(self):
        d = Path("data/processed/step95")
        assert d.exists()
        assert len([f for f in d.rglob("*") if f.is_file()]) > 0


# ===========================================================================
# G. Import safety
# ===========================================================================

class TestImportSafety:

    @staticmethod
    def _rdkit_path_snapshot() -> dict[str, str]:
        """SHA-256 snapshot of rdkit_path output files."""
        snap: dict[str, str] = {}
        for p in [RDKIT_PATH_PATH, MANIFEST_PATH]:
            if p.is_file():
                snap[p.name] = _sha256(p)
        return snap

    @staticmethod
    def _step95_snapshot() -> dict[str, str]:
        """Recursive SHA-256 snapshot of data/processed/step95/."""
        step95 = Path("data/processed/step95")
        if not step95.exists():
            return {}
        snap: dict[str, str] = {}
        for p in sorted(step95.rglob("*")):
            if p.is_file():
                snap[str(p.relative_to(step95))] = _sha256(p)
        return snap

    def test_import_rdkit_path_no_side_effects(self):
        """Importing 09_rdkit_path_features writes no files."""
        before_rp     = self._rdkit_path_snapshot()
        before_step95 = self._step95_snapshot()

        spec = importlib.util.spec_from_file_location(
            "09_rdkit_path_features",
            str(Path(__file__).resolve().parent.parent
                / "src" / "09_rdkit_path_features.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        after_rp     = self._rdkit_path_snapshot()
        after_step95 = self._step95_snapshot()

        modified_rp = {k: (before_rp[k], after_rp[k])
                       for k in before_rp
                       if k in after_rp and before_rp[k] != after_rp[k]}
        added_rp = {k for k in after_rp if k not in before_rp}
        assert not added_rp,    f"Import created rdkit_path files: {added_rp}"
        assert not modified_rp, f"Import modified rdkit_path files: {modified_rp}"

        added_s95 = {k for k in after_step95 if k not in before_step95}
        modified_s95 = {k for k in before_step95
                        if k in after_step95
                        and before_step95[k] != after_step95[k]}
        assert not added_s95,    f"Import created step95 files: {added_s95}"
        assert not modified_s95, f"Import modified step95 files: {modified_s95}"

    def test_import_pipeline_data_no_side_effects(self):
        """Importing pipeline_data creates no rdkit_path output files."""
        before = self._rdkit_path_snapshot()
        import pipeline_data as pd_mod
        importlib.reload(pd_mod)
        after = self._rdkit_path_snapshot()

        modified = {k: (before[k], after[k])
                    for k in before
                    if k in after and before[k] != after[k]}
        added = {k for k in after if k not in before}
        assert not added,    f"Reload created files: {added}"
        assert not modified, f"Reload modified files: {modified}"
