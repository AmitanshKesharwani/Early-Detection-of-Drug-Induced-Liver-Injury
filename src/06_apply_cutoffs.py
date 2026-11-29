"""
Step 6 – Apply the 1000 Da cutoff and collapse duplicates.

Tautomer decision (2026-11-30): use parent_smiles_notaut for all modelling.
  smiles_model     = parent_smiles_notaut
  connectivity_key = ckey_notaut (first 14 chars of InChIKey of parent_smiles_notaut)

Input : data/processed/parents_candidate.csv  (1,167 rows, 1 per in-scope drug)
Output: data/processed/parents_final.csv       (one row per unique drug kept for modelling)

Rules (applied in this order)
------------------------------
0. Compute ckey_notaut and ckey_taut for every row of parents_candidate.csv
   (read-only; parents_candidate.csv is never modified).
   Compare duplicate groups by member ltkb_id sets (not by key string).
   STOP only if a group is added, removed, or has different members.
   Add same_membership and key_string_differs columns to review CSV.

1. Drop rows where parent_mw > 1000.  Saved to review6_heavy_dropped.csv.

2. Conflict groups (same ckey_notaut, labeled members with both label=0 and label=1):
   DROP ALL members, save to review6_label_conflicts.csv.
   Expected: exactly one group (Amphetamine sulfate / Dextroamphetamine sulfate).

3. Same-label duplicate groups: collapse to one representative.
   Tie-breaking: (a) is_new_v2 False preferred, (b) shorter drug_name,
   (c) lowest ltkb_id. Force is_new_v2=False on representative if any member
   had False. Write review6b_new_old_mixed_groups.csv.

4. Mixed labeled+ambiguous groups: keep both; add shares_parent_with column.

5. Add boolean column tiny_parent (heavy_atoms <= 5). Do not drop.

6. Column housekeeping:
   - Set connectivity_key = ckey_notaut.
   - Add smiles_model = parent_smiles_notaut.
   - Keep ckey_taut as reference column.
   - REMOVE parent_smiles and use_taut_smiles if present.
   - NO column named parent_smiles.
   - Add step6_applied = True.

7. Assertions.
8. Write output and print summary.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchi, InchiToInchiKey
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

PROCESSED = Path("data/processed")
INPUT     = PROCESSED / "parents_candidate.csv"
OUTPUT    = PROCESSED / "parents_final.csv"
HEAVY_REVIEW       = PROCESSED / "review6_heavy_dropped.csv"
CONFLICT_REVIEW    = PROCESSED / "review6_label_conflicts.csv"
COLLAPSED_REVIEW   = PROCESSED / "review6_collapsed.csv"
MIXED_NEW_OLD_REVIEW = PROCESSED / "review6b_new_old_mixed_groups.csv"
DUP_COMPARE_REVIEW = PROCESSED / "review6c_dup_groups_notaut_vs_taut.csv"


# ---------------------------------------------------------------------------
# Helper: connectivity key from SMILES
# ---------------------------------------------------------------------------
def ckey_from_smiles(smi: str) -> str:
    if not isinstance(smi, str) or not smi.strip():
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    inchi = MolToInchi(mol)
    if not inchi:
        return ""
    ikey = InchiToInchiKey(inchi)
    return ikey[:14] if ikey else ""


# ---------------------------------------------------------------------------
# 0. Load candidates and compute both connectivity keys
# ---------------------------------------------------------------------------
print("=== Step 6: Apply cutoffs and collapse duplicates ===")
print("Computing connectivity keys from SMILES (may take ~30 s)...")

cand = pd.read_csv(INPUT, dtype={"ltkb_id": str})
cand["label"] = cand["label"].map({1.0: 1, 0.0: 0, 1: 1, 0: 0})
n_in = len(cand)
print(f"Input rows: {n_in}")
print(f"Label distribution in: "
      f"pos={(cand['label'] == 1).sum()}, "
      f"neg={(cand['label'] == 0).sum()}, "
      f"ambig={cand['label'].isna().sum()}")

cand["ckey_notaut"] = cand["parent_smiles_notaut"].apply(ckey_from_smiles)
cand["ckey_taut"]   = cand["parent_smiles_taut"].apply(ckey_from_smiles)
print("Connectivity keys computed.")

# ---------------------------------------------------------------------------
# 0b. Compare duplicate groups by ltkb_id membership
# ---------------------------------------------------------------------------
def dup_groups_by_id(frame: pd.DataFrame, key_col: str) -> dict:
    """Return {frozenset(ltkb_ids): (key_string, sorted_names)} for groups with >1 member."""
    result = {}
    for k, sub in frame.groupby(key_col):
        if len(sub) > 1:
            ids = frozenset(sub["ltkb_id"])
            result[ids] = (k, sorted(sub["drug_name"]))
    return result

grps_notaut = dup_groups_by_id(cand, "ckey_notaut")
grps_taut   = dup_groups_by_id(cand, "ckey_taut")

n_notaut = len(grps_notaut)
n_taut   = len(grps_taut)
print(f"\n--- Duplicate group comparison (candidate level, before any drops) ---")
print(f"Groups under notaut keys: {n_notaut}")
print(f"Groups under taut   keys: {n_taut}")

# Identify added, removed, changed-membership groups
all_notaut_ids = set(grps_notaut)
all_taut_ids   = set(grps_taut)
only_notaut    = all_notaut_ids - all_taut_ids   # group exists under notaut only
only_taut      = all_taut_ids  - all_notaut_ids  # group exists under taut only
both_id_sets   = all_notaut_ids & all_taut_ids    # same membership in both

# Build review CSV
review_rows = []
for id_set in sorted(both_id_sets, key=lambda s: sorted(s)):
    nk, n_names = grps_notaut[id_set]
    tk, t_names = grps_taut[id_set]
    same_m = (n_names == t_names)
    key_diff = (nk != tk)
    for ver, key_str, names in [("notaut", nk, n_names), ("taut", tk, t_names)]:
        review_rows.append({
            "version": ver,
            "ckey": key_str,
            "members": " | ".join(names),
            "same_membership": same_m,
            "key_string_differs": key_diff,
        })

for id_set in sorted(only_notaut, key=lambda s: sorted(s)):
    nk, n_names = grps_notaut[id_set]
    review_rows.append({
        "version": "notaut",
        "ckey": nk,
        "members": " | ".join(n_names),
        "same_membership": False,
        "key_string_differs": True,
    })

for id_set in sorted(only_taut, key=lambda s: sorted(s)):
    tk, t_names = grps_taut[id_set]
    review_rows.append({
        "version": "taut",
        "ckey": tk,
        "members": " | ".join(t_names),
        "same_membership": False,
        "key_string_differs": True,
    })

pd.DataFrame(review_rows).to_csv(DUP_COMPARE_REVIEW, index=False)
print(f"Saved -> review6c_dup_groups_notaut_vs_taut.csv")

# Count combinations
rev_df = pd.DataFrame(review_rows)
# De-duplicate to group level
group_level = rev_df.drop_duplicates(subset=["ckey","version"])
# Count unique groups (by member set)
unique_groups = rev_df.drop_duplicates(subset=["members","same_membership","key_string_differs"]) \
                       .groupby(["same_membership","key_string_differs"]).size()
print(f"\nGroup membership comparison (each group counted once):")
# Count by (same_membership, key_string_differs) at the group level not row level
# Use the notaut entry for all groups that exist under both, plus any only-notaut/only-taut
seen = set()
combos = {}
for _, r in rev_df.iterrows():
    key = (r["ckey"], r["same_membership"], r["key_string_differs"])
    if key not in seen:
        seen.add(key)
        combo = (r["same_membership"], r["key_string_differs"])
        combos[combo] = combos.get(combo, 0) + 1

total_groups = sum(combos.values())
print(f"  Total unique groups (one entry per group): {total_groups}")
for (sm, kd), cnt in sorted(combos.items()):
    print(f"  same_membership={sm}, key_string_differs={kd}: {cnt} group(s)")

# STOP only if a group is added, removed, or has different members
# (same membership, different key string is acceptable)
diff_members = {ids for ids in both_id_sets
                if grps_notaut[ids][1] != grps_taut[ids][1]}

stop_reasons = []
if only_notaut:
    stop_reasons.append(f"  Groups present under notaut only: {len(only_notaut)}")
    for ids in sorted(only_notaut, key=lambda s: sorted(s)):
        stop_reasons.append(f"    {grps_notaut[ids]}")
if only_taut:
    stop_reasons.append(f"  Groups present under taut only: {len(only_taut)}")
    for ids in sorted(only_taut, key=lambda s: sorted(s)):
        stop_reasons.append(f"    {grps_taut[ids]}")
if diff_members:
    stop_reasons.append(f"  Groups with same key but different members: {len(diff_members)}")

if stop_reasons:
    print("\nSTOP: duplicate group membership differs between notaut and taut versions.")
    for r in stop_reasons:
        print(r)
    sys.exit(1)

# Groups with key_string_differs=True are acceptable; report them
key_differ_groups = [(grps_notaut[ids], grps_taut[ids]) for ids in both_id_sets
                     if grps_notaut[ids][0] != grps_taut[ids][0]]
if key_differ_groups:
    print(f"\n  Note: {len(key_differ_groups)} group(s) have same membership but different key string "
          f"(acceptable; using notaut key):")
    for (nk, n_names), (tk, t_names) in key_differ_groups:
        print(f"    members={n_names}  notaut_key={nk}  taut_key={tk}")

print(f"\n[PASS] Duplicate group memberships are identical under both versions.")

# ---------------------------------------------------------------------------
# Working copy: start from candidates, use ckey_notaut as connectivity_key
# ---------------------------------------------------------------------------
df = cand.copy()
df["connectivity_key"] = df["ckey_notaut"]

# ---------------------------------------------------------------------------
# 1. Apply 1000 Da cutoff
# ---------------------------------------------------------------------------
heavy_mask   = df["parent_mw"] > 1000
heavy_dropped = df[heavy_mask].copy()
df = df[~heavy_mask].copy()
n_dropped_mw = len(heavy_dropped)
heavy_dropped.to_csv(HEAVY_REVIEW, index=False)
print(f"\n--- 1000 Da cutoff ---")
print(f"Dropped (parent_mw > 1000): {n_dropped_mw} rows")
print(f"Remaining after MW cutoff : {len(df)}")

# ---------------------------------------------------------------------------
# 2. Identify and drop conflict groups
# ---------------------------------------------------------------------------
def get_conflict_keys(frame):
    labeled = frame[frame["label"].notna()]
    agg = labeled.groupby("connectivity_key")["label"].nunique()
    return set(agg[agg > 1].index)

conflict_keys = get_conflict_keys(df)
expected_conflict_names = {"Amphetamine sulfate", "Dextroamphetamine sulfate"}
conflict_rows = df[df["connectivity_key"].isin(conflict_keys)].copy()
found_conflict_names = set(conflict_rows["drug_name"])

if found_conflict_names != expected_conflict_names:
    unexpected = found_conflict_names - expected_conflict_names
    missing    = expected_conflict_names - found_conflict_names
    print(f"\nSTOP: unexpected conflict groups found: {unexpected}")
    print(f"STOP: expected conflict groups missing : {missing}")
    sys.exit(1)

conflict_rows.to_csv(CONFLICT_REVIEW, index=False)
df = df[~df["connectivity_key"].isin(conflict_keys)].copy()
n_dropped_conflicts = len(conflict_rows)
print(f"\n--- Conflict groups (DROP ALL) ---")
print(f"Dropped (label conflicts): {n_dropped_conflicts} rows -> review6_label_conflicts.csv")
for _, row in conflict_rows.iterrows():
    print(f"  CONFLICT: {row['drug_name']}  label={row['label']}  "
          f"connectivity_key={row['connectivity_key']}")

# ---------------------------------------------------------------------------
# 3. Identify duplicate groups (non-conflict)
# ---------------------------------------------------------------------------
grp_sizes     = df.groupby("connectivity_key").size()
dup_keys      = set(grp_sizes[grp_sizes > 1].index)
same_label_groups = []
mixed_groups      = []

for key in dup_keys:
    grp = df[df["connectivity_key"] == key]
    if grp["label"].notna().any() and grp["label"].isna().any():
        mixed_groups.append(key)
    else:
        same_label_groups.append(key)

print(f"\n--- Duplicate groups (after MW cut + conflict drop) ---")
print(f"Same-label / all-ambiguous groups : {len(same_label_groups)}")
print(f"Mixed labeled+ambiguous groups     : {len(mixed_groups)}")

if len(same_label_groups) != 18:
    print(f"STOP: expected 18 same-label groups, got {len(same_label_groups)}")
    sys.exit(1)
if len(mixed_groups) != 6:
    print(f"STOP: expected 6 mixed groups, got {len(mixed_groups)}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 4. Collapse same-label groups
# ---------------------------------------------------------------------------
def sort_key(row):
    new_v2_val = row.get("is_new_v2")
    if isinstance(new_v2_val, bool):
        new_rank = 0 if not new_v2_val else 1
    else:
        new_rank = 0 if str(new_v2_val).lower() == "false" else 1
    return (new_rank, len(str(row.get("drug_name", ""))), str(row.get("ltkb_id", "")))

df = df.copy()
df["collapsed_from"] = df["drug_name"]

rows_to_drop        = []
mixed_new_old_records = []

for key in same_label_groups:
    grp = df[df["connectivity_key"] == key].copy()
    sort_vals = grp.apply(sort_key, axis=1)
    grp = grp.iloc[sort_vals.argsort()]

    all_names  = grp["drug_name"].tolist()
    all_new_v2 = grp["is_new_v2"].tolist()
    rep_idx    = grp.index[0]
    non_rep    = grp.index[1:].tolist()

    any_old = any(
        (isinstance(v, bool) and not v) or str(v).lower() == "false"
        for v in all_new_v2
    )
    if len(set(str(v).lower() for v in all_new_v2)) > 1:
        mixed_new_old_records.append({
            "connectivity_key": key,
            "drug_names": " | ".join(all_names),
            "is_new_v2_values": " | ".join(str(v) for v in all_new_v2),
        })

    df.at[rep_idx, "collapsed_from"] = " | ".join(all_names)
    if any_old:
        df.at[rep_idx, "is_new_v2"] = False

    rows_to_drop.extend(non_rep)
    labels_in = ["ambig" if pd.isna(grp.loc[i, "label"]) else int(grp.loc[i, "label"])
                 for i in grp.index]
    print(f"  COLLAPSE key={key}: {all_names} labels={labels_in} -> rep='{grp.iloc[0]['drug_name']}'")

collapsed_df = df.loc[rows_to_drop].copy()
collapsed_df.to_csv(COLLAPSED_REVIEW, index=False)
n_collapsed = len(rows_to_drop)
print(f"\nCollapsed away: {n_collapsed} rows -> review6_collapsed.csv")

if mixed_new_old_records:
    pd.DataFrame(mixed_new_old_records).to_csv(MIXED_NEW_OLD_REVIEW, index=False)
else:
    pd.DataFrame(columns=["connectivity_key","drug_names","is_new_v2_values"]).to_csv(
        MIXED_NEW_OLD_REVIEW, index=False)

df = df.drop(index=rows_to_drop).copy()

# ---------------------------------------------------------------------------
# 5. Mixed labeled+ambiguous groups: add shares_parent_with
# ---------------------------------------------------------------------------
df["shares_parent_with"] = ""

for key in mixed_groups:
    grp   = df[df["connectivity_key"] == key]
    names = grp["drug_name"].tolist()
    for idx, row in grp.iterrows():
        others = [n for n in names if n != row["drug_name"]]
        df.at[idx, "shares_parent_with"] = " | ".join(others)

print(f"\n--- Mixed labeled+ambiguous groups (keep both) ---")
for key in mixed_groups:
    grp   = df[df["connectivity_key"] == key]
    pairs = list(zip(grp["drug_name"].tolist(),
                     ["ambig" if pd.isna(l) else int(l) for l in grp["label"]]))
    print(f"  MIXED key={key}: {pairs}")

# ---------------------------------------------------------------------------
# 6. tiny_parent column
# ---------------------------------------------------------------------------
df["tiny_parent"] = df["heavy_atoms"].fillna(0).astype(int) <= 5
n_tiny = df["tiny_parent"].sum()
print(f"\n--- tiny_parent (heavy_atoms <= 5) ---")
print(f"Rows with tiny_parent = True: {n_tiny}")
for _, row in df[df["tiny_parent"]].iterrows():
    print(f"  {row['drug_name']}  heavy_atoms={row['heavy_atoms']}")

# ---------------------------------------------------------------------------
# 7. Column housekeeping
# ---------------------------------------------------------------------------
df["smiles_model"] = df["parent_smiles_notaut"]

cols_to_drop = [c for c in ["parent_smiles", "use_taut_smiles"] if c in df.columns]
if cols_to_drop:
    df = df.drop(columns=cols_to_drop)
    print(f"\nRemoved columns: {cols_to_drop}")

assert "parent_smiles_notaut" in df.columns, "MISSING parent_smiles_notaut"
assert "parent_smiles_taut"   in df.columns, "MISSING parent_smiles_taut"
assert "smiles_model"         in df.columns, "MISSING smiles_model"
assert "parent_smiles"    not in df.columns, "parent_smiles still present"
assert "ckey_notaut"      in df.columns,     "MISSING ckey_notaut"
assert "ckey_taut"        in df.columns,     "MISSING ckey_taut"

df["step6_applied"] = True

# ---------------------------------------------------------------------------
# 8. Assertions
# ---------------------------------------------------------------------------
print(f"\n--- Assertions ---")

assert df["ltkb_id"].nunique() == len(df), "FAIL: duplicate ltkb_id"
print("[PASS] No duplicate ltkb_id")

assert df["connectivity_key"].notna().all(), "FAIL: null connectivity_key"
print("[PASS] No null connectivity_key")

labeled_final = df[df["label"].notna()]
assert set(labeled_final["label"].unique()).issubset({0, 1, 0.0, 1.0}), \
    "FAIL: unexpected label values"
print("[PASS] Labels are only 0 or 1")

resolved  = pd.read_csv(PROCESSED / "structures_resolved.csv", dtype={"ltkb_id": str})
scope_ids = set(resolved[resolved["in_scope"] == True]["ltkb_id"])
assert set(df["ltkb_id"]).issubset(scope_ids), "FAIL: rows not in-scope"
print("[PASS] All rows were in_scope")

assert len(get_conflict_keys(df)) == 0, "FAIL: conflict groups remain"
print("[PASS] No conflict groups in output")

assert "parent_smiles" not in df.columns, "FAIL: parent_smiles column present"
assert "parent_smiles_notaut" in df.columns
assert "parent_smiles_taut"   in df.columns
assert "smiles_model"         in df.columns
print("[PASS] smiles_model and both SMILES columns present; parent_smiles absent")

assert (df["connectivity_key"] == df["ckey_notaut"]).all(), \
    "FAIL: connectivity_key != ckey_notaut on some rows"
print("[PASS] connectivity_key == ckey_notaut for all rows")

assert (df["smiles_model"] == df["parent_smiles_notaut"]).all(), \
    "FAIL: smiles_model != parent_smiles_notaut on some rows"
print("[PASS] smiles_model == parent_smiles_notaut for all rows")

assert df["tiny_parent"].dtype == bool, "FAIL: tiny_parent not boolean"
print("[PASS] tiny_parent is boolean")

# Final counts
n_out   = len(df)
n_pos   = int((df["label"] == 1).sum())
n_neg   = int((df["label"] == 0).sum())
n_ambig = int(df["label"].isna().sum())
n_labeled = n_pos + n_neg

if n_out != 1092:
    print(f"STOP: expected 1092 rows out, got {n_out}")
    sys.exit(1)
if n_pos != 510:
    print(f"STOP: expected 510 positives, got {n_pos}")
    sys.exit(1)
if n_neg != 275:
    print(f"STOP: expected 275 negatives, got {n_neg}")
    sys.exit(1)
if n_ambig != 307:
    print(f"STOP: expected 307 ambiguous, got {n_ambig}")
    sys.exit(1)
print("[PASS] Row and label counts correct (1092 total, 510 pos, 275 neg, 307 ambig)")

# ---------------------------------------------------------------------------
# 9. Write output
# ---------------------------------------------------------------------------
df.to_csv(OUTPUT, index=False)

pos_rate  = 100.0 * n_pos / n_labeled
n_new_v2  = int(df["is_new_v2"].sum())
n_old_v2  = int((~df["is_new_v2"]).sum())
n_new_pos = int((df[df["is_new_v2"]]["label"] == 1).sum())
n_new_neg = int((df[df["is_new_v2"]]["label"] == 0).sum())
n_old_pos = int((df[~df["is_new_v2"]]["label"] == 1).sum())
n_old_neg = int((df[~df["is_new_v2"]]["label"] == 0).sum())
new_pr    = 100.0 * n_new_pos / (n_new_pos + n_new_neg) if (n_new_pos + n_new_neg) else float("nan")
old_pr    = 100.0 * n_old_pos / (n_old_pos + n_old_neg) if (n_old_pos + n_old_neg) else float("nan")

print(f"\n=== parents_final.csv written ===")
print(f"Rows in              : {n_in}")
print(f"Dropped MW > 1000    : {n_dropped_mw}")
print(f"Dropped as conflicts : {n_dropped_conflicts}")
print(f"Collapsed (non-reps) : {n_collapsed}")
print(f"Rows out             : {n_out}")
print(f"\nLabeled drugs        : {n_labeled}")
print(f"  Positive (1)       : {n_pos}")
print(f"  Negative (0)       : {n_neg}")
print(f"Ambiguous            : {n_ambig}")
print(f"Positive rate        : {pos_rate:.2f}%")
print(f"\nis_new_v2 True (new) : {n_new_v2}  "
      f"(labeled {n_new_pos} pos, {n_new_neg} neg; pos rate {new_pr:.2f}%)")
print(f"is_new_v2 False (old): {n_old_v2}  "
      f"(labeled {n_old_pos} pos, {n_old_neg} neg; pos rate {old_pr:.2f}%)")
print(f"\nDropped MW cutoff    : {n_dropped_mw}  -> review6_heavy_dropped.csv")
print(f"Dropped conflicts    : {n_dropped_conflicts}  -> review6_label_conflicts.csv")
print(f"Collapsed            : {n_collapsed}  -> review6_collapsed.csv")
print(f"\nsmiles_model         = parent_smiles_notaut (no tautomer canonicalization)")
