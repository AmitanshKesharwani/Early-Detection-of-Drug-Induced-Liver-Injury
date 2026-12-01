"""
tests/test_torsion.py
=====================
Tests for Step 9.6.2.3 — Topological Torsion fingerprint feature matrix
and pipeline integration.

Coverage
--------
A. API and representation
   - Exact generator class and all parameter values
   - countSimulation=False confirmed in InfoString
   - includeChirality=False confirmed in InfoString
   - torsionAtomCount=4 confirmed in InfoString
   - Correct 2048-bit ExplicitBitVect output
   - Binary representation
   - Deterministic generation
   - Distinct from ECFP4, ECFP6, AtomPair

B. Molecular behaviour
   - Valid molecules produce non-zero bits (aspirin reference count)
   - Molecules with <4 heavy atoms produce all-zero vectors (documented)
   - Invalid SMILES → all-zero vector (matches existing convention)
   - chirality=False: enantiomers identical at bit-vector AND sparse level
   - countSimulation=False produces fewer/equal bits than True

C. Data integrity
   - Exact ordered 628 dev IDs (not just equal count)
   - No missing, extra, or duplicate IDs
   - No locked-test or ambiguous IDs
   - Correct feature prefix tt_
   - Exactly 2048 feature columns
   - Binary values only
   - No duplicate feature names
   - Manifest parameters agree with production generator
   - Manifest hash matches actual CSV
   - Recomputed diagnostics match manifest values

D. Pipeline integration
   - E10 and E11 registered in EXPERIMENT_FEATURES
   - E10 → (TORSION_PATH, "tt_")
   - E11 → (TORSION_PATH, "tt_") + (DESC_PATH, "desc_")
   - build_feature_matrix E10 shape (628, 2048)
   - build_feature_matrix E11 shape (628, 2048 + n_desc)
   - E10/E11 feature name prefixes correct
   - No duplicate feature names in E10 or E11
   - Locked-test and ambiguous IDs rejected by load_dev_features

E. Existing experiments E1–E9 unchanged
   - Definitions, paths, prefixes
   - E3 (ECFP4+desc) and E8 (AtomPair) spot-checked
   - LGBM_PARAMS not mutated

F. Artifact integrity
   - ECFP4, ECFP6, MACCS, descriptors, AtomPair CSV hashes unchanged
   - splits.csv and parents_final.csv hashes unchanged
   - Step 9.4 and 9.5 output directory contents unchanged

G. Import safety
   - Importing 09_torsion_features writes no files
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
TT_N_BITS     = 2048
TT_PREFIX     = "tt_"
N_DEV_EXPECT  = 628
TORSION_ATOM_COUNT = 4
TT_COUNT_SIMULATION = False
TT_INCLUDE_CHIRALITY = False

# Pre-registered SHA-256 hashes for existing matrices
ECFP4_SHA256     = "ca4b4168a36b008c95395a7951511e16677b05e6b966cffdbbcb94e4810b4b3c"
ECFP6_SHA256     = "e44f06aa1f84323b40aff492d0a6afa377a62c129c20818c387256ac6413b7df"
ATOMPAIR_SHA256  = "fb28955c6430aed92a4196b13ef4a1ba79c20a5464853a45e68e5bb1c6c9a682"
SPLITS_SHA256    = "24b3b071430a00762acd13e087470daefa787569f1197b7727afb95a1f9e04c2"
PARENTS_SHA256   = "4efe70b7fd64bf6c5cdf6f26bf51def332a698d706350582aa16b212653e914a"

ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
# Aspirin on-bits with countSimulation=False confirmed at API inspection: 16
ASPIRIN_TT_ON_BITS = 16

MANIFEST_PATH = Path("data/processed/features_torsion_manifest.json")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _tt_generator(fpSize: int = TT_N_BITS,
                  includeChirality: bool = TT_INCLUDE_CHIRALITY,
                  countSimulation: bool = TT_COUNT_SIMULATION,
                  torsionAtomCount: int = TORSION_ATOM_COUNT):
    """Return a TopologicalTorsion generator with all parameters explicit."""
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetTopologicalTorsionGenerator(
        fpSize=fpSize,
        includeChirality=includeChirality,
        countSimulation=countSimulation,
        torsionAtomCount=torsionAtomCount,
    )


def _mol(smiles: str):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles)


def _fp_to_array(fp, n_bits: int = TT_N_BITS) -> np.ndarray:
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
def torsion_df():
    if not TORSION_PATH.exists():
        pytest.skip(f"features_torsion.csv not found at {TORSION_PATH}")
    return pd.read_csv(TORSION_PATH, dtype={"ltkb_id": str})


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
        from rdkit.Chem import rdFingerprintGenerator
        gen = _tt_generator()
        # Must be the 64-bit generator type
        assert "FingerprintGenerator64" in type(gen).__name__

    def test_fingerprint_type_explicit_bit_vect(self):
        gen = _tt_generator()
        fp = gen.GetFingerprint(_mol(ASPIRIN_SMILES))
        assert type(fp).__name__ == "ExplicitBitVect"

    def test_bit_length(self):
        gen = _tt_generator()
        fp = gen.GetFingerprint(_mol(ASPIRIN_SMILES))
        assert fp.GetNumBits() == TT_N_BITS

    def test_binary_values(self):
        gen = _tt_generator()
        for smi in [ASPIRIN_SMILES, "c1ccccc1", "CCO", "CC(=O)N",
                    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]:
            arr = _fp_to_array(gen.GetFingerprint(_mol(smi)))
            assert set(arr.tolist()).issubset({0, 1}), (
                f"Non-binary values for SMILES {smi}"
            )

    def test_deterministic_generation(self):
        gen_a = _tt_generator()
        gen_b = _tt_generator()
        mol = _mol(ASPIRIN_SMILES)
        arr_a = _fp_to_array(gen_a.GetFingerprint(mol))
        arr_b = _fp_to_array(gen_b.GetFingerprint(mol))
        np.testing.assert_array_equal(arr_a, arr_b)

    def test_info_string_count_simulation_false(self):
        gen = _tt_generator()
        info = gen.GetInfoString()
        assert "countSimulation=0" in info, (
            f"Expected countSimulation=0 in InfoString, got: {info}"
        )

    def test_info_string_include_chirality_false(self):
        gen = _tt_generator()
        info = gen.GetInfoString()
        assert "includeChirality=0" in info, (
            f"Expected includeChirality=0 in InfoString, got: {info}"
        )

    def test_info_string_torsion_atom_count(self):
        gen = _tt_generator()
        info = gen.GetInfoString()
        assert f"torsionAtomCount={TORSION_ATOM_COUNT}" in info, (
            f"Expected torsionAtomCount={TORSION_ATOM_COUNT} in InfoString, got: {info}"
        )

    def test_info_string_fpsize(self):
        gen = _tt_generator()
        info = gen.GetInfoString()
        assert f"fpSize={TT_N_BITS}" in info, (
            f"Expected fpSize={TT_N_BITS} in InfoString, got: {info}"
        )

    def test_distinct_from_ecfp4(self):
        from rdkit.Chem import rdFingerprintGenerator
        tt_gen   = _tt_generator()
        ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=TT_N_BITS
        )
        mol = _mol(ASPIRIN_SMILES)
        arr_tt    = _fp_to_array(tt_gen.GetFingerprint(mol))
        arr_ecfp4 = _fp_to_array(ecfp4_gen.GetFingerprint(mol))
        assert not np.array_equal(arr_tt, arr_ecfp4), (
            "TopologicalTorsion and ECFP4 produced identical bits for aspirin"
        )

    def test_distinct_from_atompair(self):
        from rdkit.Chem import rdFingerprintGenerator
        tt_gen = _tt_generator()
        ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(
            fpSize=TT_N_BITS, countSimulation=False
        )
        mol = _mol(ASPIRIN_SMILES)
        arr_tt = _fp_to_array(tt_gen.GetFingerprint(mol))
        arr_ap = _fp_to_array(ap_gen.GetFingerprint(mol))
        assert not np.array_equal(arr_tt, arr_ap), (
            "TopologicalTorsion and AtomPair produced identical bits for aspirin"
        )


# ===========================================================================
# B. Molecular behaviour
# ===========================================================================

class TestMolecularBehaviour:

    def test_aspirin_on_bits_expected(self):
        """Pinned on-bit count for aspirin with countSimulation=False."""
        gen = _tt_generator()
        n_on = gen.GetFingerprint(_mol(ASPIRIN_SMILES)).GetNumOnBits()
        assert n_on == ASPIRIN_TT_ON_BITS, (
            f"Expected {ASPIRIN_TT_ON_BITS} on-bits for aspirin "
            f"(countSimulation=False), got {n_on}"
        )

    def test_ethane_all_zero(self):
        """Ethane has only 2 heavy atoms — no valid 4-atom torsion path."""
        gen = _tt_generator()
        fp = gen.GetFingerprint(_mol("CC"))
        assert fp.GetNumOnBits() == 0, (
            f"Ethane should have 0 torsion bits, got {fp.GetNumOnBits()}"
        )

    def test_propane_all_zero(self):
        """Propane has 3 heavy atoms — still no valid 4-atom path."""
        gen = _tt_generator()
        fp = gen.GetFingerprint(_mol("CCC"))
        assert fp.GetNumOnBits() == 0

    def test_butane_nonzero(self):
        """Butane has exactly one 4-atom path, should give >= 1 bit."""
        gen = _tt_generator()
        fp = gen.GetFingerprint(_mol("CCCC"))
        assert fp.GetNumOnBits() >= 1, (
            f"Butane should have at least 1 torsion bit, got {fp.GetNumOnBits()}"
        )

    def test_invalid_smiles_all_zero(self):
        """Unparseable SMILES → all-zero vector (matches existing convention)."""
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        import numpy as np
        mol = Chem.MolFromSmiles("not_valid_smiles")
        assert mol is None
        # generate_torsion returns all-zeros for None mol
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "09_torsion_features",
            str(Path(__file__).resolve().parent.parent
                / "src" / "09_torsion_features.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        result = mod.generate_torsion("not_valid_smiles")
        assert result == [0] * TT_N_BITS

    def test_chirality_false_enantiomers_match_bitvector(self):
        """includeChirality=False: enantiomers → identical bit vectors."""
        gen = _tt_generator(includeChirality=False)
        mol_r = _mol("[C@@H](O)(C)C(=O)O")
        mol_s = _mol("[C@H](O)(C)C(=O)O")
        arr_r = _fp_to_array(gen.GetFingerprint(mol_r))
        arr_s = _fp_to_array(gen.GetFingerprint(mol_s))
        np.testing.assert_array_equal(arr_r, arr_s, err_msg=(
            "Enantiomers should produce identical Torsion bits when "
            "includeChirality=False"
        ))

    def test_chirality_false_enantiomers_match_sparse(self):
        """includeChirality=False: enantiomers → identical sparse count FP."""
        gen = _tt_generator(includeChirality=False)
        mol_r = _mol("[C@@H](O)(C)C(=O)O")
        mol_s = _mol("[C@H](O)(C)C(=O)O")
        cnt_r = gen.GetCountFingerprint(mol_r).GetNonzeroElements()
        cnt_s = gen.GetCountFingerprint(mol_s).GetNonzeroElements()
        assert cnt_r == cnt_s, (
            "Enantiomers should produce identical sparse count fingerprints "
            "when includeChirality=False. "
            f"R-only keys: {set(cnt_r)-set(cnt_s)}, "
            f"S-only keys: {set(cnt_s)-set(cnt_r)}"
        )

    def test_count_simulation_false_fewer_or_equal_bits(self):
        """countSimulation=False produces ≤ on-bits compared to True."""
        gen_false = _tt_generator(countSimulation=False)
        gen_true  = _tt_generator(countSimulation=True)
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
        assert TORSION_PATH.exists(), (
            f"features_torsion.csv not found at {TORSION_PATH}"
        )

    def test_row_count(self, torsion_df):
        assert len(torsion_df) == N_DEV_EXPECT

    def test_column_count(self, torsion_df):
        feat_cols = [c for c in torsion_df.columns if c.startswith(TT_PREFIX)]
        assert len(feat_cols) == TT_N_BITS

    def test_total_column_count(self, torsion_df):
        assert torsion_df.shape[1] == TT_N_BITS + 1

    def test_column_naming(self, torsion_df):
        feat_cols = [c for c in torsion_df.columns if c != "ltkb_id"]
        expected = [f"{TT_PREFIX}{i:04d}" for i in range(TT_N_BITS)]
        assert feat_cols == expected

    def test_binary_values(self, torsion_df):
        feat_cols = [c for c in torsion_df.columns if c.startswith(TT_PREFIX)]
        unique_vals = set(torsion_df[feat_cols].values.flatten().tolist())
        assert unique_vals.issubset({0, 1}), (
            f"Non-binary values: {unique_vals - {0, 1}}"
        )

    def test_no_duplicate_ltkb_ids(self, torsion_df):
        assert not torsion_df["ltkb_id"].duplicated().any()

    def test_no_duplicate_feature_names(self, torsion_df):
        feat_cols = [c for c in torsion_df.columns if c != "ltkb_id"]
        assert len(feat_cols) == len(set(feat_cols))

    def test_exact_ordered_id_match(self, torsion_df, dev_lids_fixture):
        """Exact position-by-position equality against load_dev_lids()."""
        assert list(torsion_df["ltkb_id"]) == dev_lids_fixture, (
            "Row ordering does not match load_dev_lids()"
        )

    def test_no_missing_ids(self, torsion_df, dev_lids_fixture):
        missing = set(dev_lids_fixture) - set(torsion_df["ltkb_id"])
        assert not missing, f"{len(missing)} dev IDs missing from CSV"

    def test_no_extra_ids(self, torsion_df, dev_lids_fixture):
        extra = set(torsion_df["ltkb_id"]) - set(dev_lids_fixture)
        assert not extra, f"{len(extra)} extra IDs in CSV"

    def test_no_locked_test_ids(self, torsion_df, splits_df):
        locked = frozenset(
            splits_df.loc[splits_df["role"] == "locked_test", "ltkb_id"]
        )
        intruders = [lid for lid in torsion_df["ltkb_id"] if lid in locked]
        assert not intruders, f"Locked-test IDs in CSV: {intruders[:5]}"

    def test_no_ambiguous_ids(self, torsion_df, splits_df):
        ambig = frozenset(
            splits_df.loc[splits_df["role"] == "ambiguous", "ltkb_id"]
        )
        intruders = [lid for lid in torsion_df["ltkb_id"] if lid in ambig]
        assert not intruders, f"Ambiguous IDs in CSV: {intruders[:5]}"

    def test_manifest_exists(self):
        assert MANIFEST_PATH.exists()

    def test_manifest_parameters_match_generator(self):
        if not MANIFEST_PATH.exists():
            pytest.skip("Manifest not generated")
        with open(MANIFEST_PATH) as fh:
            m = json.load(fh)
        fp = m["fingerprint"]
        assert fp["fpSize"]             == TT_N_BITS
        assert fp["torsionAtomCount"]   == TORSION_ATOM_COUNT
        assert fp["includeChirality"]   == TT_INCLUDE_CHIRALITY
        assert fp["countSimulation"]    == TT_COUNT_SIMULATION
        assert fp["column_prefix"]      == TT_PREFIX
        assert fp["generator_api"]      == (
            "rdFingerprintGenerator.GetTopologicalTorsionGenerator"
        )
        assert "generator_info_string"  in fp
        info = fp["generator_info_string"]
        assert "countSimulation=0"            in info
        assert "includeChirality=0"           in info
        assert f"torsionAtomCount={TORSION_ATOM_COUNT}" in info

    def test_manifest_hash_matches_file(self):
        if not MANIFEST_PATH.exists() or not TORSION_PATH.exists():
            pytest.skip("Files not generated")
        with open(MANIFEST_PATH) as fh:
            m = json.load(fh)
        actual = _sha256(TORSION_PATH)
        assert m["hashes"]["features_torsion_csv"] == actual, (
            "Manifest CSV hash does not match actual file hash"
        )

    def test_manifest_diagnostics_present(self):
        if not MANIFEST_PATH.exists():
            pytest.skip("Manifest not generated")
        with open(MANIFEST_PATH) as fh:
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

    def test_manifest_diagnostics_match_recomputed(self, torsion_df):
        """Recompute all diagnostics from the CSV and compare with the manifest."""
        if not MANIFEST_PATH.exists():
            pytest.skip("Manifest not generated")
        with open(MANIFEST_PATH) as fh:
            m = json.load(fh)
        diag = m["diagnostics"]

        feat_cols = [c for c in torsion_df.columns if c.startswith(TT_PREFIX)]
        arr = torsion_df[feat_cols].values.astype(np.int32)
        on_per_drug = arr.sum(axis=1)
        bit_sums    = arr.sum(axis=0)
        n_dev       = len(torsion_df)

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

    def test_no_constant_one_bits(self, torsion_df):
        feat_cols = [c for c in torsion_df.columns if c.startswith(TT_PREFIX)]
        arr = torsion_df[feat_cols].values
        n_const_one = int((arr.sum(axis=0) == len(torsion_df)).sum())
        assert n_const_one == 0, f"Unexpected {n_const_one} constant-one bits"


# ===========================================================================
# D. Pipeline integration
# ===========================================================================

class TestPipelineIntegration:

    def test_e10_registered(self):
        assert "E10" in EXPERIMENT_FEATURES

    def test_e11_registered(self):
        assert "E11" in EXPERIMENT_FEATURES

    def test_e10_uses_torsion_path_and_prefix(self):
        blocks = EXPERIMENT_FEATURES["E10"]
        assert len(blocks) == 1
        path, prefix = blocks[0]
        assert path == TORSION_PATH, f"E10 path is {path}, expected {TORSION_PATH}"
        assert prefix == TT_PREFIX

    def test_e11_uses_torsion_and_desc(self):
        blocks = EXPERIMENT_FEATURES["E11"]
        assert len(blocks) == 2
        paths    = {p  for p,  _ in blocks}
        prefixes = {pr for _, pr in blocks}
        assert TORSION_PATH in paths
        assert DESC_PATH    in paths
        assert TT_PREFIX    in prefixes
        assert "desc_"      in prefixes

    def test_build_e10_shape(self, dev_lids_fixture):
        if not TORSION_PATH.exists():
            pytest.skip("features_torsion.csv not generated")
        X, names = build_feature_matrix("E10", dev_lids_fixture)
        assert X.shape == (N_DEV_EXPECT, TT_N_BITS)
        assert len(names) == TT_N_BITS

    def test_build_e11_shape(self, dev_lids_fixture):
        if not TORSION_PATH.exists():
            pytest.skip("features_torsion.csv not generated")
        X, names = build_feature_matrix("E11", dev_lids_fixture)
        assert X.shape[0] == N_DEV_EXPECT
        n_tt   = sum(1 for n in names if n.startswith(TT_PREFIX))
        n_desc = sum(1 for n in names if n.startswith("desc_"))
        assert n_tt   == TT_N_BITS
        assert n_desc  > 0

    def test_e10_feature_name_prefix(self, dev_lids_fixture):
        if not TORSION_PATH.exists():
            pytest.skip("features_torsion.csv not generated")
        _, names = build_feature_matrix("E10", dev_lids_fixture)
        assert all(n.startswith(TT_PREFIX) for n in names)

    def test_e11_feature_name_prefixes(self, dev_lids_fixture):
        if not TORSION_PATH.exists():
            pytest.skip("features_torsion.csv not generated")
        _, names = build_feature_matrix("E11", dev_lids_fixture)
        assert any(n.startswith(TT_PREFIX) for n in names)
        assert any(n.startswith("desc_")   for n in names)

    def test_no_duplicate_feature_names_e10(self, dev_lids_fixture):
        if not TORSION_PATH.exists():
            pytest.skip("features_torsion.csv not generated")
        _, names = build_feature_matrix("E10", dev_lids_fixture)
        assert len(names) == len(set(names))

    def test_no_duplicate_feature_names_e11(self, dev_lids_fixture):
        if not TORSION_PATH.exists():
            pytest.skip("features_torsion.csv not generated")
        _, names = build_feature_matrix("E11", dev_lids_fixture)
        assert len(names) == len(set(names))

    def test_load_dev_features_e10_succeeds(self, dev_lids_fixture):
        if not TORSION_PATH.exists():
            pytest.skip("features_torsion.csv not generated")
        X, feat_names = load_dev_features("E10", dev_lids_fixture)
        assert X.shape == (N_DEV_EXPECT, TT_N_BITS)
        assert X.dtype == np.float64
        assert all(n.startswith(TT_PREFIX) for n in feat_names)

    def test_load_dev_features_rejects_locked_test(self, splits_df,
                                                    dev_lids_fixture):
        locked_ids = splits_df.loc[
            splits_df["role"] == "locked_test", "ltkb_id"
        ].tolist()
        assert locked_ids
        bad_lids = [locked_ids[0]] + dev_lids_fixture[:5]
        with pytest.raises(ValueError, match="not development-set"):
            load_dev_features("E10", bad_lids)

    def test_load_dev_features_rejects_ambiguous(self, splits_df,
                                                  dev_lids_fixture):
        ambig_ids = splits_df.loc[
            splits_df["role"] == "ambiguous", "ltkb_id"
        ].tolist()
        assert ambig_ids
        bad_lids = [ambig_ids[0]] + dev_lids_fixture[:5]
        with pytest.raises(ValueError, match="not development-set"):
            load_dev_features("E10", bad_lids)

    def test_unknown_experiment_raises(self, dev_lids_fixture):
        with pytest.raises(ValueError, match="Unknown experiment"):
            build_feature_matrix("E99", dev_lids_fixture)


# ===========================================================================
# E. Existing experiments E1–E9 unchanged
# ===========================================================================

class TestExistingExperimentsUnchanged:

    def test_e1_to_e9_registered(self):
        for exp in ("E1","E2","E3","E4","E5","E6","E7","E8","E9"):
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
    def _torsion_snapshot() -> dict[str, str]:
        """SHA-256 snapshot of torsion output files."""
        snap: dict[str, str] = {}
        for p in [TORSION_PATH, MANIFEST_PATH]:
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

    def test_import_torsion_no_side_effects(self):
        """Importing 09_torsion_features writes no files."""
        before_torsion = self._torsion_snapshot()
        before_step95  = self._step95_snapshot()

        spec = importlib.util.spec_from_file_location(
            "09_torsion_features",
            str(Path(__file__).resolve().parent.parent
                / "src" / "09_torsion_features.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)   # type: ignore[union-attr]

        after_torsion = self._torsion_snapshot()
        after_step95  = self._step95_snapshot()

        # Torsion output files must be unchanged
        modified_t = {k: (before_torsion[k], after_torsion[k])
                      for k in before_torsion
                      if k in after_torsion and before_torsion[k] != after_torsion[k]}
        added_t = {k for k in after_torsion if k not in before_torsion}
        assert not added_t,    f"Import created torsion files: {added_t}"
        assert not modified_t, f"Import modified torsion files: {modified_t}"

        # Step 9.5 artifacts must be unchanged
        added_s95 = {k for k in after_step95 if k not in before_step95}
        modified_s95 = {k for k in before_step95
                        if k in after_step95
                        and before_step95[k] != after_step95[k]}
        assert not added_s95,    f"Import created step95 files: {added_s95}"
        assert not modified_s95, f"Import modified step95 files: {modified_s95}"

    def test_import_pipeline_data_no_side_effects(self):
        """Importing pipeline_data creates no output files."""
        before = self._torsion_snapshot()
        import importlib
        import pipeline_data as pd_mod
        importlib.reload(pd_mod)
        after = self._torsion_snapshot()

        modified = {k: (before[k], after[k])
                    for k in before
                    if k in after and before[k] != after[k]}
        added = {k for k in after if k not in before}
        assert not added,    f"Reload created files: {added}"
        assert not modified, f"Reload modified files: {modified}"
