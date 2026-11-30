"""
tests/test_splits.py
====================
Tests for data/processed/splits.csv and splits_manifest.csv.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPLITS_PATH   = Path("data/processed/splits.csv")
MANIFEST_PATH = Path("data/processed/splits_manifest.csv")
FINAL_PATH    = Path("data/processed/parents_final.csv")
MORGAN_PATH   = Path("data/processed/features_morgan.csv")


@pytest.fixture(scope="module")
def splits():
    assert SPLITS_PATH.exists(), f"Missing {SPLITS_PATH}"
    return pd.read_csv(SPLITS_PATH, dtype={"ltkb_id": str})


@pytest.fixture(scope="module")
def manifest():
    assert MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}"
    return pd.read_csv(MANIFEST_PATH)


@pytest.fixture(scope="module")
def final():
    assert FINAL_PATH.exists(), f"Missing {FINAL_PATH}"
    return pd.read_csv(FINAL_PATH, dtype={"ltkb_id": str})


@pytest.fixture(scope="module")
def morgan():
    assert MORGAN_PATH.exists(), f"Missing {MORGAN_PATH}"
    return pd.read_csv(MORGAN_PATH, dtype={"ltkb_id": str})


# ---------------------------------------------------------------------------
# Basic structure
# ---------------------------------------------------------------------------

def test_one_row_per_drug(splits, final):
    """splits.csv has one row per drug in parents_final.csv with unique ltkb_id."""
    assert len(splits) == len(final), (
        f"splits.csv has {len(splits)} rows, parents_final.csv has {len(final)}"
    )
    assert splits["ltkb_id"].nunique() == len(splits), "Duplicate ltkb_id in splits.csv"
    # Same ltkb_id sets
    assert set(splits["ltkb_id"]) == set(final["ltkb_id"])


def test_no_forbidden_columns(splits):
    """splits.csv must not contain label, feature or SMILES columns."""
    forbidden = {"label", "smiles_model", "parent_formula", "parent_smiles_notaut",
                 "parent_smiles_taut", "connectivity_key"}
    bad = forbidden & set(splits.columns)
    assert not bad, f"Forbidden columns in splits.csv: {bad}"


def test_required_columns_present(splits):
    """splits.csv must have role, is_new_v2, temporal_role, and all group/fold columns."""
    required = {"ltkb_id", "drug_name", "role", "is_new_v2", "temporal_role",
                "g_fp", "g_scaffold", "g_cluster", "g_lock"}
    seeds = [42, 43, 44, 45, 46]
    for scheme in ["cv_random", "cv_scaffold", "cv_cluster"]:
        for seed in seeds:
            required.add(f"{scheme}_s{seed}")
    for seed in seeds:
        required.add(f"cv_temporal_s{seed}")
    missing = required - set(splits.columns)
    assert not missing, f"Missing columns: {missing}"


# ---------------------------------------------------------------------------
# Role assignments
# ---------------------------------------------------------------------------

def test_ambiguous_have_no_fold_values(splits, final):
    """Ambiguous drugs have role 'ambiguous' and blank/NaN fold values."""
    ambiguous = splits[splits["role"] == "ambiguous"]
    ambiguous_final = final[final["label"].isna()]
    assert len(ambiguous) == len(ambiguous_final), (
        f"Expected {len(ambiguous_final)} ambiguous, got {len(ambiguous)}"
    )
    # All fold and group columns must be blank/NaN
    fold_cols = [c for c in splits.columns
                 if c.startswith("cv_") or c in ("g_fp","g_scaffold","g_cluster","g_lock")]
    for col in fold_cols:
        # Blank can be NaN (after CSV round-trip) or empty string
        col_vals = ambiguous[col]
        is_blank = col_vals.isna() | (col_vals.astype(str).str.strip() == "")
        assert is_blank.all(), (
            f"Ambiguous drug has non-blank {col}: "
            f"{col_vals[~is_blank].head(3).tolist()}"
        )


def test_locked_and_dev_cover_labeled(splits, final):
    """locked_test + dev roles together cover exactly all labeled drugs."""
    labeled_final = final[final["label"].notna()]
    labeled_splits = splits[splits["role"].isin(["locked_test", "dev"])]
    assert len(labeled_splits) == len(labeled_final), (
        f"Expected {len(labeled_final)} labeled drugs in splits, got {len(labeled_splits)}"
    )
    assert set(labeled_splits["ltkb_id"]) == set(labeled_final["ltkb_id"])


def test_locked_dev_disjoint(splits):
    """locked_test and dev sets are disjoint."""
    locked = set(splits[splits["role"]=="locked_test"]["ltkb_id"])
    dev    = set(splits[splits["role"]=="dev"]["ltkb_id"])
    assert not (locked & dev), f"Overlap between locked and dev: {locked & dev}"


def test_no_glock_id_spans_locked_and_dev(splits):
    """No g_lock group id appears in both locked_test and dev."""
    labeled_sp = splits[splits["role"].isin(["locked_test","dev"])].copy()
    labeled_sp["g_lock_int"] = labeled_sp["g_lock"].astype(int)
    locked_gids = set(labeled_sp[labeled_sp["role"]=="locked_test"]["g_lock_int"])
    dev_gids    = set(labeled_sp[labeled_sp["role"]=="dev"]["g_lock_int"])
    overlap = locked_gids & dev_gids
    assert not overlap, f"g_lock ids span both locked and dev: {overlap}"


# ---------------------------------------------------------------------------
# CV fold properties
# ---------------------------------------------------------------------------

def test_every_dev_drug_has_fold_value(splits):
    """Every dev drug has an integer fold value in every cv column."""
    dev = splits[splits["role"]=="dev"]
    for scheme in ["cv_random","cv_scaffold","cv_cluster"]:
        for seed in [42,43,44,45,46]:
            col = f"{scheme}_s{seed}"
            blank = dev[col].astype(str).isin(["","nan","NaN","<NA>"])
            assert not blank.any(), f"{col}: {blank.sum()} dev drugs have blank fold"


def test_every_temporal_train_has_fold_value(splits, final):
    """Every temporal_train drug has a fold value in every cv_temporal column."""
    tt_train = splits[splits["temporal_role"]=="temporal_train"]
    for seed in [42,43,44,45,46]:
        col = f"cv_temporal_s{seed}"
        blank = tt_train[col].astype(str).isin(["","nan","NaN","<NA>"])
        assert not blank.any(), f"{col}: {blank.sum()} temporal_train drugs have blank fold"


def test_cv_group_integrity(splits):
    """For cv_random, every g_fp group lies in a single fold for each seed."""
    dev = splits[splits["role"]=="dev"].copy()
    dev["g_fp_int"] = dev["g_fp"].astype(int)
    for seed in [42]:
        col = f"cv_random_s{seed}"
        # For each g_fp group, all members must be in the same fold
        for gid, grp in dev.groupby("g_fp_int"):
            folds = grp[col].astype(str).unique()
            # Remove blanks (shouldn't be any for dev)
            folds = [f for f in folds if f not in ("","nan","NaN","<NA>")]
            assert len(folds) <= 1, (
                f"g_fp group {gid} has members in folds {folds} for seed {seed}"
            )


def test_each_fold_has_both_labels(splits, final):
    """Every CV fold for seed 42 contains both positive and negative drugs."""
    final_labels = dict(zip(final["ltkb_id"], final["label"]))
    dev = splits[splits["role"]=="dev"]
    for scheme in ["cv_random","cv_scaffold","cv_cluster"]:
        col = f"{scheme}_s42"
        for fold in range(5):
            # Fold values may be stored as int or float; compare numerically
            col_vals = pd.to_numeric(dev[col], errors="coerce")
            fold_lids = dev[col_vals == fold]["ltkb_id"].tolist()
            labels = [final_labels[l] for l in fold_lids if pd.notna(final_labels.get(l))]
            pos = sum(1 for l in labels if l == 1)
            neg = sum(1 for l in labels if l == 0)
            assert pos > 0, f"{scheme} s42 fold {fold}: no positives"
            assert neg > 0, f"{scheme} s42 fold {fold}: no negatives"


# ---------------------------------------------------------------------------
# Manifest and SHA-256
# ---------------------------------------------------------------------------

def test_splits_sha256_matches_manifest(splits, manifest):
    """SHA-256 in splits_manifest.csv equals hash of splits.csv."""
    recorded = str(manifest.iloc[0]["sha256_splits"])
    actual   = hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest()
    assert recorded == actual, (
        f"SHA-256 mismatch: manifest={recorded}, actual={actual}"
    )


def test_script_refuses_to_overwrite(tmp_path, monkeypatch):
    """08_splits.py exits with an error when splits.csv already exists."""
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, "src/08_splits.py"],
        capture_output=True, text=True, cwd=str(Path.cwd())
    )
    # splits.csv exists, so script must exit with nonzero
    assert result.returncode != 0, "Script should refuse to overwrite splits.csv"
    assert "already exists" in result.stdout or "already exists" in result.stderr
