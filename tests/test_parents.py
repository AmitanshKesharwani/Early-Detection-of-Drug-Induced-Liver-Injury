"""
tests/test_parents.py
=====================
Tests for chemical standardization (parents_candidate.csv) and the
final deduplicated dataset (parents_final.csv).
"""

from pathlib import Path
import pandas as pd
import pytest

try:
    from tests.expected_counts import (
        CANDIDATE_TOTAL,
        FINAL_TOTAL,
        FINAL_LABELED,
        FINAL_POSITIVES,
        FINAL_NEGATIVES,
        FINAL_AMBIGUOUS,
        FINAL_NEW_TOTAL,
        FINAL_NEW_POSITIVES,
        FINAL_NEW_NEGATIVES,
    )
except ImportError:
    from expected_counts import (
        CANDIDATE_TOTAL,
        FINAL_TOTAL,
        FINAL_LABELED,
        FINAL_POSITIVES,
        FINAL_NEGATIVES,
        FINAL_AMBIGUOUS,
        FINAL_NEW_TOTAL,
        FINAL_NEW_POSITIVES,
        FINAL_NEW_NEGATIVES,
    )

RESOLVED_PATH    = Path("data/processed/structures_resolved.csv")
PARENTS_PATH     = Path("data/processed/parents_candidate.csv")
FINAL_PARENTS_PATH = Path("data/processed/parents_final.csv")
CONFLICT_REVIEW_PATH = Path("data/processed/review6_label_conflicts.csv")


@pytest.fixture(scope="module")
def full_resolved_df():
    assert RESOLVED_PATH.exists(), f"Missing {RESOLVED_PATH}"
    return pd.read_csv(RESOLVED_PATH)


@pytest.fixture(scope="module")
def in_scope_resolved_df(full_resolved_df):
    return full_resolved_df[full_resolved_df["in_scope"] == True].copy().reset_index(drop=True)


@pytest.fixture(scope="module")
def parents_df():
    assert PARENTS_PATH.exists(), f"Missing {PARENTS_PATH}"
    return pd.read_csv(PARENTS_PATH)


@pytest.fixture(scope="module")
def final_parents_df():
    assert FINAL_PARENTS_PATH.exists(), f"Missing {FINAL_PARENTS_PATH}"
    return pd.read_csv(FINAL_PARENTS_PATH)


@pytest.fixture(scope="module")
def conflict_df():
    assert CONFLICT_REVIEW_PATH.exists(), f"Missing {CONFLICT_REVIEW_PATH}"
    return pd.read_csv(CONFLICT_REVIEW_PATH)


# ---------------------------------------------------------------------------
# parents_candidate.csv tests
# ---------------------------------------------------------------------------

def test_standardize_key_targets_mw(parents_df):
    """Abacavir, Atorvastatin, Methotrexate, and Valproic acid parent MW within 0.5."""
    targets = [
        ("Abacavir sulfate", 286.3, 0.5),
        ("Atorvastatin calcium", 558.6, 0.5),
        ("Methotrexate sodium", 454.4, 0.5),
        ("Valproic acid", 144.2, 0.5),
    ]
    for name, expected_mw, tolerance in targets:
        match = parents_df[parents_df["drug_name"] == name]
        assert not match.empty, f"'{name}' missing from parents_candidate.csv"
        p_mw = match.iloc[0]["parent_mw"]
        assert abs(p_mw - expected_mw) <= tolerance, (
            f"{name} parent MW expected {expected_mw} +/- {tolerance}, got {p_mw:.2f}"
        )


def test_tafamidis_iothalamate_formulas(parents_df):
    """Tafamidis meglumine parent formula C14H7Cl2NO3; Iothalamate parent C11H9I3N2O4."""
    taf = parents_df[parents_df["drug_name"] == "Tafamidis meglumine"]
    assert not taf.empty, "Tafamidis meglumine missing"
    assert taf.iloc[0]["parent_formula"] == "C14H7Cl2NO3"

    iot = parents_df[parents_df["drug_name"] == "Iothalamate meglumine"]
    assert not iot.empty, "Iothalamate meglumine missing"
    assert iot.iloc[0]["parent_formula"] == "C11H9I3N2O4"


def test_override_parent_formulas(parents_df, final_parents_df):
    """Fosfomycin tromethamine C3H7O4P; Methenamine hippurate C6H12N4; Cysteamine bitartrate C2H7NS."""
    fos = parents_df[parents_df["drug_name"] == "Fosfomycin tromethamine"]
    assert not fos.empty
    assert fos.iloc[0]["parent_formula"] == "C3H7O4P"

    meth = parents_df[parents_df["drug_name"] == "Methenamine hippurate"]
    assert not meth.empty
    assert meth.iloc[0]["parent_formula"] == "C6H12N4"

    cys_cand = parents_df[parents_df["drug_name"] == "Cysteamine bitartrate"]
    assert not cys_cand.empty
    assert cys_cand.iloc[0]["parent_formula"] == "C2H7NS"

    cys_final = final_parents_df[final_parents_df["drug_name"] == "Cysteamine bitartrate"]
    assert not cys_final.empty
    assert cys_final.iloc[0]["parent_formula"] == "C2H7NS"


def test_dimenhydrinate_formula(parents_df):
    """Dimenhydrinate parent formula C17H21NO."""
    dim = parents_df[parents_df["drug_name"] == "Dimenhydrinate"]
    assert not dim.empty
    assert dim.iloc[0]["parent_formula"] == "C17H21NO"


def test_divalproex_parent_equals_valproic_acid_in_candidate(parents_df):
    """In parents_candidate: Divalproex sodium and Valproic acid share parent_smiles_notaut."""
    div = parents_df[parents_df["drug_name"] == "Divalproex sodium"]
    val = parents_df[parents_df["drug_name"] == "Valproic acid"]
    assert not div.empty, "Divalproex sodium missing"
    assert not val.empty, "Valproic acid missing"
    assert div.iloc[0]["parent_smiles_notaut"] == val.iloc[0]["parent_smiles_notaut"], (
        f"Divalproex notaut {div.iloc[0]['parent_smiles_notaut']} "
        f"!= Valproic acid {val.iloc[0]['parent_smiles_notaut']}"
    )


def test_deutetrabenazine_no_explicit_hs_and_matches_tetrabenazine(parents_df):
    """Deutetrabenazine parent_smiles_notaut has no [H] and same connectivity_key as Tetrabenazine."""
    deute = parents_df[parents_df["drug_name"] == "Deutetrabenazine"]
    tetra = parents_df[parents_df["drug_name"] == "Tetrabenazine"]
    assert not deute.empty, "Deutetrabenazine missing"
    assert not tetra.empty, "Tetrabenazine missing"

    deute_smi = deute.iloc[0]["parent_smiles_notaut"]
    assert "[H]" not in deute_smi, f"Deutetrabenazine parent still contains [H]: {deute_smi}"

    deute_ckey = deute.iloc[0]["connectivity_key"]
    tetra_ckey = tetra.iloc[0]["connectivity_key"]
    assert deute_ckey == tetra_ckey, (
        f"Connectivity key mismatch: {deute_ckey} vs {tetra_ckey}"
    )


def test_tetrabamate_excluded(full_resolved_df):
    """Tetrabamate is in_scope False."""
    tetra = full_resolved_df[full_resolved_df["drug_name"] == "Tetrabamate"]
    assert not tetra.empty, "Tetrabamate missing from structures_resolved.csv"
    assert not bool(tetra.iloc[0]["in_scope"]), "Tetrabamate must be in_scope == False"


def test_parents_candidate_integrity(in_scope_resolved_df, parents_df):
    """parents_candidate.csv has one row per in-scope drug with no duplicate ltkb_id."""
    assert len(parents_df) == CANDIDATE_TOTAL, (
        f"Expected {CANDIDATE_TOTAL} rows in parents_candidate.csv, got {len(parents_df)}"
    )
    assert len(parents_df) == len(in_scope_resolved_df), (
        f"Mismatch: parents_candidate has {len(parents_df)} rows, in_scope has {len(in_scope_resolved_df)}"
    )
    dups = parents_df[parents_df.duplicated("ltkb_id", keep=False)]
    assert dups.empty, f"Found duplicated ltkb_id: {dups['ltkb_id'].tolist()}"

    merged = parents_df.merge(
        in_scope_resolved_df[["ltkb_id", "label", "is_new_v2"]],
        on="ltkb_id", suffixes=("_cand", "_res"),
    )
    assert len(merged) == len(in_scope_resolved_df)
    label_match = (
        (merged["label_cand"] == merged["label_res"])
        | (merged["label_cand"].isna() & merged["label_res"].isna())
    )
    assert label_match.all(), "Labels in parents_candidate.csv do not match structures_resolved.csv"


# ---------------------------------------------------------------------------
# parents_final.csv tests
# ---------------------------------------------------------------------------

def test_smiles_model_column_present(final_parents_df):
    """parents_final.csv has a smiles_model column."""
    assert "smiles_model" in final_parents_df.columns, \
        "Column 'smiles_model' missing from parents_final.csv"


def test_connectivity_key_column_present(final_parents_df):
    """parents_final.csv has a connectivity_key column with no nulls."""
    assert "connectivity_key" in final_parents_df.columns, \
        "Column 'connectivity_key' missing from parents_final.csv"
    assert final_parents_df["connectivity_key"].notna().all(), \
        "Some connectivity_key values are null"


def test_no_parent_smiles_column_in_final(final_parents_df):
    """parents_final.csv must NOT contain a column named 'parent_smiles'."""
    assert "parent_smiles" not in final_parents_df.columns, (
        "Column 'parent_smiles' found in parents_final.csv — it should have been removed"
    )


def test_amphetamine_rows_absent_from_final(final_parents_df):
    """Both Amphetamine rows are ABSENT from parents_final.csv (label conflict)."""
    amp  = final_parents_df[final_parents_df["drug_name"] == "Amphetamine sulfate"]
    damp = final_parents_df[final_parents_df["drug_name"] == "Dextroamphetamine sulfate"]
    assert amp.empty,  "Amphetamine sulfate should be absent (label conflict)"
    assert damp.empty, "Dextroamphetamine sulfate should be absent (label conflict)"


def test_amphetamine_rows_present_in_conflicts(conflict_df):
    """Both Amphetamine rows ARE present in review6_label_conflicts.csv."""
    amp  = conflict_df[conflict_df["drug_name"] == "Amphetamine sulfate"]
    damp = conflict_df[conflict_df["drug_name"] == "Dextroamphetamine sulfate"]
    assert not amp.empty,  "Amphetamine sulfate missing from review6_label_conflicts.csv"
    assert not damp.empty, "Dextroamphetamine sulfate missing from review6_label_conflicts.csv"


def test_valproic_acid_present_divalproex_absent(final_parents_df):
    """Valproic acid is present; Divalproex sodium was collapsed into it."""
    val = final_parents_df[final_parents_df["drug_name"] == "Valproic acid"]
    div = final_parents_df[final_parents_df["drug_name"] == "Divalproex sodium"]
    assert not val.empty, "Valproic acid missing from parents_final.csv"
    assert div.empty,     "Divalproex sodium should have been collapsed into Valproic acid"
    assert "Divalproex sodium" in str(val.iloc[0]["collapsed_from"])


def test_parents_final_counts_and_integrity(final_parents_df):
    """Step 6 corrections yield expected total, labeled, ambiguous, and new-v2 counts."""
    assert len(final_parents_df) == FINAL_TOTAL, f"Expected {FINAL_TOTAL} rows, got {len(final_parents_df)}"
    assert final_parents_df["ltkb_id"].nunique() == len(final_parents_df), \
        "Duplicate ltkb_id found"
    assert final_parents_df["connectivity_key"].notna().all(), "Null connectivity_key found"

    pos   = (final_parents_df["label"] == 1).sum()
    neg   = (final_parents_df["label"] == 0).sum()
    ambig = final_parents_df["label"].isna().sum()
    assert pos + neg == FINAL_LABELED, f"Expected {FINAL_LABELED} labeled, got {pos + neg}"
    assert pos   == FINAL_POSITIVES, f"Expected {FINAL_POSITIVES} positives, got {pos}"
    assert neg   == FINAL_NEGATIVES, f"Expected {FINAL_NEGATIVES} negatives, got {neg}"
    assert ambig == FINAL_AMBIGUOUS, f"Expected {FINAL_AMBIGUOUS} ambiguous, got {ambig}"

    new_df = final_parents_df[final_parents_df["is_new_v2"] == True]
    assert len(new_df) == FINAL_NEW_TOTAL, f"Expected {FINAL_NEW_TOTAL} is_new_v2 rows, got {len(new_df)}"
    assert (new_df["label"] == 1).sum() == FINAL_NEW_POSITIVES
    assert (new_df["label"] == 0).sum() == FINAL_NEW_NEGATIVES


def test_no_row_with_mw_above_1000(final_parents_df):
    """No row in parents_final.csv has parent_mw > 1000."""
    heavy = final_parents_df[final_parents_df["parent_mw"] > 1000]
    assert heavy.empty, f"Found rows with parent_mw > 1000: {heavy['drug_name'].tolist()}"


def test_seven_target_drugs_present(final_parents_df):
    """All seven target drugs are present in parents_final.csv."""
    for name in ["Isoniazid", "Rifampin", "Pyrazinamide", "Methotrexate sodium",
                 "Valproic acid", "Carbamazepine", "Phenytoin"]:
        assert not final_parents_df[final_parents_df["drug_name"] == name].empty, \
            f"Target drug '{name}' missing from parents_final.csv"


def test_no_duplicate_ltkb_id_in_final(final_parents_df):
    """No ltkb_id appears more than once in parents_final.csv."""
    dups = final_parents_df[final_parents_df.duplicated("ltkb_id", keep=False)]
    assert dups.empty, f"Duplicate ltkb_id: {dups['ltkb_id'].tolist()}"


def test_tiny_parent_column_exists_and_is_boolean(final_parents_df):
    """parents_final.csv has a boolean column 'tiny_parent'."""
    assert "tiny_parent" in final_parents_df.columns, "Column 'tiny_parent' missing"
    assert final_parents_df["tiny_parent"].dtype == bool, \
        f"'tiny_parent' dtype is {final_parents_df['tiny_parent'].dtype}, expected bool"


def test_hydroxyurea_smiles_model(final_parents_df):
    """Hydroxyurea smiles_model equals NC(=O)NO (no tautomer canonicalization)."""
    row = final_parents_df[final_parents_df["drug_name"] == "Hydroxyurea"]
    assert not row.empty, "Hydroxyurea missing from parents_final.csv"
    assert row.iloc[0]["smiles_model"] == "NC(=O)NO", (
        f"Hydroxyurea smiles_model expected NC(=O)NO, got {row.iloc[0]['smiles_model']}"
    )


def test_collapsed_groups_with_old_member_have_is_new_v2_false(final_parents_df):
    """Every collapsed group containing an is_new_v2=False member keeps is_new_v2=False."""
    collapsed_reps = final_parents_df[
        final_parents_df["collapsed_from"].notna()
        & (final_parents_df["collapsed_from"] != final_parents_df["drug_name"])
    ].copy()

    candidate = pd.read_csv("data/processed/parents_candidate.csv", dtype={"ltkb_id": str})
    candidate["label"] = candidate["label"].map({1.0: 1, 0.0: 0, 1: 1, 0: 0})

    for _, rep_row in collapsed_reps.iterrows():
        all_names  = [n.strip() for n in str(rep_row["collapsed_from"]).split("|")]
        group_cand = candidate[candidate["drug_name"].isin(all_names)]
        any_old = any(
            (isinstance(v, bool) and not v) or str(v).lower() == "false"
            for v in group_cand["is_new_v2"]
        )
        if any_old:
            assert rep_row["is_new_v2"] == False, (
                f"Representative '{rep_row['drug_name']}' has is_new_v2={rep_row['is_new_v2']} "
                f"but group had an old member: {all_names}"
            )
