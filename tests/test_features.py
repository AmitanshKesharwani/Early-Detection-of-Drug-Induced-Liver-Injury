"""
tests/test_features.py
======================
Tests for data/processed/features_*.csv produced by src/07_features.py.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import pytest

try:
    from tests.expected_counts import FINAL_TOTAL
except ImportError:
    from expected_counts import FINAL_TOTAL

FINAL_PARENTS_PATH    = Path("data/processed/parents_final.csv")
MORGAN_PATH           = Path("data/processed/features_morgan.csv")
MACCS_PATH            = Path("data/processed/features_maccs.csv")
DESCRIPTORS_PATH      = Path("data/processed/features_descriptors.csv")

# Columns that must NEVER appear in any feature file
FORBIDDEN_COLS = {
    "label", "is_new_v2", "source", "diagnostic_agent",
    "collapsed_from", "connectivity_key",
}


@pytest.fixture(scope="module")
def final_ids():
    assert FINAL_PARENTS_PATH.exists(), f"Missing {FINAL_PARENTS_PATH}"
    return pd.read_csv(FINAL_PARENTS_PATH, dtype={"ltkb_id": str})["ltkb_id"]


@pytest.fixture(scope="module")
def morgan_df():
    assert MORGAN_PATH.exists(), f"Missing {MORGAN_PATH}"
    return pd.read_csv(MORGAN_PATH, dtype={"ltkb_id": str})


@pytest.fixture(scope="module")
def maccs_df():
    assert MACCS_PATH.exists(), f"Missing {MACCS_PATH}"
    return pd.read_csv(MACCS_PATH, dtype={"ltkb_id": str})


@pytest.fixture(scope="module")
def desc_df():
    assert DESCRIPTORS_PATH.exists(), f"Missing {DESCRIPTORS_PATH}"
    return pd.read_csv(DESCRIPTORS_PATH, dtype={"ltkb_id": str})


# ---------------------------------------------------------------------------
# Row count and ltkb_id order
# ---------------------------------------------------------------------------

def test_morgan_row_count_and_order(morgan_df, final_ids):
    assert len(morgan_df) == FINAL_TOTAL, f"Expected {FINAL_TOTAL} rows, got {len(morgan_df)}"
    assert morgan_df["ltkb_id"].reset_index(drop=True).equals(
        final_ids.reset_index(drop=True)
    ), "features_morgan.csv ltkb_id order does not match parents_final.csv"


def test_maccs_row_count_and_order(maccs_df, final_ids):
    assert len(maccs_df) == FINAL_TOTAL, f"Expected {FINAL_TOTAL} rows, got {len(maccs_df)}"
    assert maccs_df["ltkb_id"].reset_index(drop=True).equals(
        final_ids.reset_index(drop=True)
    ), "features_maccs.csv ltkb_id order does not match parents_final.csv"


def test_descriptors_row_count_and_order(desc_df, final_ids):
    assert len(desc_df) == FINAL_TOTAL, f"Expected {FINAL_TOTAL} rows, got {len(desc_df)}"
    assert desc_df["ltkb_id"].reset_index(drop=True).equals(
        final_ids.reset_index(drop=True)
    ), "features_descriptors.csv ltkb_id order does not match parents_final.csv"


# ---------------------------------------------------------------------------
# Morgan: column count and values
# ---------------------------------------------------------------------------

def test_morgan_column_count(morgan_df):
    feat_cols = [c for c in morgan_df.columns if c.startswith("morgan_")]
    assert len(feat_cols) == 2048, f"Expected 2048 feature cols, got {len(feat_cols)}"


def test_morgan_values_binary(morgan_df):
    feat_cols = [c for c in morgan_df.columns if c.startswith("morgan_")]
    vals = morgan_df[feat_cols].values
    unique = set(vals.flatten().tolist())
    assert unique.issubset({0, 1}), f"Morgan values not binary: {unique - {0, 1}}"


def test_no_all_zero_morgan_rows(morgan_df):
    feat_cols = [c for c in morgan_df.columns if c.startswith("morgan_")]
    row_sums  = morgan_df[feat_cols].sum(axis=1)
    all_zero  = row_sums[row_sums == 0]
    assert all_zero.empty, (
        f"{len(all_zero)} rows with all-zero Morgan fingerprint: "
        f"{morgan_df.loc[all_zero.index, 'ltkb_id'].tolist()}"
    )


# ---------------------------------------------------------------------------
# MACCS: column count
# ---------------------------------------------------------------------------

def test_maccs_column_count(maccs_df):
    feat_cols = [c for c in maccs_df.columns if c.startswith("maccs_")]
    assert len(feat_cols) == 167, f"Expected 167 feature cols, got {len(feat_cols)}"


# ---------------------------------------------------------------------------
# Forbidden columns in all feature files
# ---------------------------------------------------------------------------

def test_no_forbidden_cols_morgan(morgan_df):
    bad = FORBIDDEN_COLS & set(morgan_df.columns)
    assert not bad, f"Forbidden columns in features_morgan.csv: {bad}"


def test_no_forbidden_cols_maccs(maccs_df):
    bad = FORBIDDEN_COLS & set(maccs_df.columns)
    assert not bad, f"Forbidden columns in features_maccs.csv: {bad}"


def test_no_forbidden_cols_descriptors(desc_df):
    bad = FORBIDDEN_COLS & set(desc_df.columns)
    assert not bad, f"Forbidden columns in features_descriptors.csv: {bad}"


def test_no_parent_smiles_col_in_features(morgan_df, maccs_df, desc_df):
    for df, name in [(morgan_df, "morgan"), (maccs_df, "maccs"), (desc_df, "descriptors")]:
        assert "parent_smiles" not in df.columns, \
            f"parent_smiles column found in features_{name}.csv"
        assert "smiles_model" not in df.columns, \
            f"smiles_model column found in features_{name}.csv"


# ---------------------------------------------------------------------------
# Aspirin on-bit consistency
# ---------------------------------------------------------------------------

def test_aspirin_morgan_onbits():
    """Morgan on-bit count for aspirin with the same generator equals 24."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp  = gen.GetFingerprint(mol)
    assert fp.GetNumOnBits() == 24, \
        f"Expected 24 on-bits for aspirin, got {fp.GetNumOnBits()}"
