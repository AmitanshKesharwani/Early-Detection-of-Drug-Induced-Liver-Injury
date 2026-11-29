"""
06b_tautomer_diagnostic.py
==========================
Read-only tautomer diagnostic.  Run from the project root:
    .\.venv\Scripts\python.exe src/06b_tautomer_diagnostic.py

Reads  : data/processed/parents_final.csv  (which has both parent_smiles_notaut
         and parent_smiles_taut) and data/processed/parents_candidate.csv
         (for the candidate-level duplicate-group comparison).

Writes :
  review6b_tautomer_examples.csv      – 25 random rows where notaut != taut
  review6b_tautomer_imidic.csv        – carbonyl->imidic/oxime/enol rows
  review6b_tautomer_connectivity.csv  – rows where InChIKey connectivity layer differs
  review6b_tautomer_spotcheck.csv     – 10 target drugs
  review6c_dup_groups_notaut_vs_taut.csv – duplicate group comparison (candidate level)

Sections
--------
(a) How many parents differ between notaut and taut.
(b) 25 random examples.
(c) Rows where the difference involves carbonyl -> imidic acid / oxime / enol.
(d) Rows where connectivity key differs; duplicate pairs that change membership.
(e) Spot-check for 10 target drugs.
(f) Candidate-level duplicate-group comparison (same_membership / key_string_differs).
"""

import random
import sys
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchi, InchiToInchiKey
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

PROCESSED = Path("data/processed")
notaut_col = "parent_smiles_notaut"
taut_col   = "parent_smiles_taut"


# ---------------------------------------------------------------------------
# Helpers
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


def dup_groups_by_id(frame: pd.DataFrame, key_col: str) -> dict:
    """Return {frozenset(ltkb_ids): (key_string, sorted_names)} for groups with >1 member."""
    result = {}
    for k, sub in frame.groupby(key_col):
        if len(sub) > 1:
            ids = frozenset(sub["ltkb_id"])
            result[ids] = (k, sorted(sub["drug_name"]))
    return result


def main():
    # -----------------------------------------------------------------------
    # Load final file
    # -----------------------------------------------------------------------
    df = pd.read_csv(PROCESSED / "parents_final.csv", dtype={"ltkb_id": str})
    both_mask = df[notaut_col].notna() & df[taut_col].notna()
    df_cmp = df[both_mask].copy()

    # -----------------------------------------------------------------------
    # (a) How many parents differ
    # -----------------------------------------------------------------------
    differ_mask = df_cmp[notaut_col] != df_cmp[taut_col]
    n_differ    = differ_mask.sum()
    n_total     = len(df_cmp)
    print("=== Tautomer diagnostic ===")
    print(f"Rows with both SMILES    : {n_total}")
    print(f"Rows where notaut != taut: {n_differ}  ({100*n_differ/n_total:.1f}%)")

    # -----------------------------------------------------------------------
    # (b) 25 random examples
    # -----------------------------------------------------------------------
    df_differ = df_cmp[differ_mask].copy()
    random.seed(42)
    sample_idx = random.sample(list(df_differ.index), min(25, len(df_differ)))
    sample_df = df_differ.loc[sample_idx,
                              ["drug_name", notaut_col, taut_col]].reset_index(drop=True)
    sample_df.to_csv(PROCESSED / "review6b_tautomer_examples.csv", index=False)
    print(f"\n--- (b) 25 random examples where notaut != taut ---")
    print(f"{'drug_name':<30} {'notaut (first 50)':<52} {'taut (first 50)':<52}")
    print("-" * 134)
    for _, row in sample_df.iterrows():
        print(f"{row['drug_name']:<30} "
              f"{str(row[notaut_col])[:50]:<52} "
              f"{str(row[taut_col])[:50]:<52}")

    # -----------------------------------------------------------------------
    # (c) Carbonyl -> imidic acid / oxime / enol
    # -----------------------------------------------------------------------
    imidic_flag     = df_cmp["imidic_acid_formed"] == True
    pattern_in_taut = df_cmp[taut_col].str.contains(
        r"C\(O\)=N|C\(O\)=C", regex=True, na=False)
    imidic_mask = imidic_flag | pattern_in_taut
    df_imidic   = df_cmp[imidic_mask].copy()
    df_imidic.to_csv(PROCESSED / "review6b_tautomer_imidic.csv", index=False)
    print(f"\n--- (c) imidic_acid_formed=True OR taut contains C(O)=N or C(O)=C ---")
    print(f"Count: {len(df_imidic)}")
    print(f"{'drug_name':<30} {'notaut':<55} {'taut':<55}")
    print("-" * 140)
    for _, row in df_imidic.iterrows():
        print(f"{row['drug_name']:<30} "
              f"{str(row[notaut_col])[:53]:<55} "
              f"{str(row[taut_col])[:53]:<55}")

    # -----------------------------------------------------------------------
    # (d) Rows where connectivity key differs; duplicate-pair membership changes
    # -----------------------------------------------------------------------
    print(f"\n--- (d) Computing connectivity keys from SMILES ---")
    df_cmp["ckey_notaut_diag"] = df_cmp[notaut_col].apply(ckey_from_smiles)
    df_cmp["ckey_taut_diag"]   = df_cmp[taut_col].apply(ckey_from_smiles)
    ckey_differ_mask = df_cmp["ckey_notaut_diag"] != df_cmp["ckey_taut_diag"]
    n_ckey_differ    = ckey_differ_mask.sum()
    print(f"Rows where connectivity key differs: {n_ckey_differ}")

    df_ckey = df_cmp[ckey_differ_mask].copy()
    df_ckey.to_csv(PROCESSED / "review6b_tautomer_connectivity.csv", index=False)

    # Duplicate pairs: groups under each version
    notaut_grps = dup_groups_by_id(df_cmp, "ckey_notaut_diag")
    taut_grps   = dup_groups_by_id(df_cmp, "ckey_taut_diag")
    all_n_ids   = set(notaut_grps)
    all_t_ids   = set(taut_grps)
    only_notaut = all_n_ids - all_t_ids
    only_taut   = all_t_ids - all_n_ids

    print(f"Duplicate pairs under notaut only: {len(only_notaut)}")
    for ids in sorted(only_notaut, key=lambda s: sorted(s)):
        nk, names = notaut_grps[ids]
        print(f"  ckey={nk}: {names}")
    print(f"Duplicate pairs under taut only  : {len(only_taut)}")
    for ids in sorted(only_taut, key=lambda s: sorted(s)):
        tk, names = taut_grps[ids]
        print(f"  ckey={tk}: {names}")

    # Groups with same membership but different key string
    both_ids = all_n_ids & all_t_ids
    key_differ = [(notaut_grps[ids], taut_grps[ids])
                  for ids in both_ids if notaut_grps[ids][0] != taut_grps[ids][0]]
    print(f"Pairs with same membership, different key string: {len(key_differ)}")
    for (nk, n_names), (tk, t_names) in key_differ:
        print(f"  notaut_key={nk} taut_key={tk}: {n_names}")

    # -----------------------------------------------------------------------
    # (e) Spot-check 10 target drugs
    # -----------------------------------------------------------------------
    targets = [
        "Isoniazid", "Rifampin", "Pyrazinamide", "Methotrexate sodium",
        "Valproic acid", "Carbamazepine", "Phenytoin",
        "Ethambutol hydrochloride", "Hydroxyurea", "Acetohydroxamic acid",
    ]
    print(f"\n--- (e) Spot-check: 10 target drugs ---")
    print(f"{'drug_name':<30} {'notaut':<55} {'taut':<55}")
    print("-" * 140)
    spot_rows = []
    for name in targets:
        match = df[df["drug_name"] == name]
        if match.empty:
            print(f"  {name}: NOT FOUND")
            spot_rows.append({"drug_name": name, notaut_col: "NOT FOUND", taut_col: "NOT FOUND"})
        else:
            row = match.iloc[0]
            nt  = str(row[notaut_col])
            tt  = str(row[taut_col])
            tag = "SAME" if nt == tt else "DIFFER"
            print(f"{name:<30} {nt[:53]:<55} {tt[:53]:<55}  [{tag}]")
            spot_rows.append({"drug_name": name, notaut_col: nt, taut_col: tt})

    pd.DataFrame(spot_rows).to_csv(PROCESSED / "review6b_tautomer_spotcheck.csv", index=False)
    print("Spot-check saved -> review6b_tautomer_spotcheck.csv")

    # -----------------------------------------------------------------------
    # (f) Candidate-level duplicate-group comparison
    # -----------------------------------------------------------------------
    print(f"\n--- (f) Candidate-level duplicate-group comparison ---")
    cand = pd.read_csv(PROCESSED / "parents_candidate.csv", dtype={"ltkb_id": str})
    print("Computing candidate connectivity keys...")
    cand["ckey_notaut"] = cand["parent_smiles_notaut"].apply(ckey_from_smiles)
    cand["ckey_taut"]   = cand["parent_smiles_taut"].apply(ckey_from_smiles)

    c_notaut_grps = dup_groups_by_id(cand, "ckey_notaut")
    c_taut_grps   = dup_groups_by_id(cand, "ckey_taut")
    c_all_n       = set(c_notaut_grps)
    c_all_t       = set(c_taut_grps)
    c_only_n      = c_all_n - c_all_t
    c_only_t      = c_all_t - c_all_n
    c_both        = c_all_n & c_all_t

    print(f"Groups under notaut keys (candidate): {len(c_notaut_grps)}")
    print(f"Groups under taut   keys (candidate): {len(c_taut_grps)}")

    review_rows = []
    for id_set in sorted(c_both, key=lambda s: sorted(s)):
        nk, n_names = c_notaut_grps[id_set]
        tk, t_names = c_taut_grps[id_set]
        same_m  = (n_names == t_names)
        key_dif = (nk != tk)
        for ver, ckey_str, names in [("notaut", nk, n_names), ("taut", tk, t_names)]:
            review_rows.append({
                "version": ver, "ckey": ckey_str,
                "members": " | ".join(names),
                "same_membership": same_m,
                "key_string_differs": key_dif,
            })
    for id_set in sorted(c_only_n, key=lambda s: sorted(s)):
        nk, n_names = c_notaut_grps[id_set]
        review_rows.append({"version": "notaut", "ckey": nk,
                            "members": " | ".join(n_names),
                            "same_membership": False, "key_string_differs": True})
    for id_set in sorted(c_only_t, key=lambda s: sorted(s)):
        tk, t_names = c_taut_grps[id_set]
        review_rows.append({"version": "taut", "ckey": tk,
                            "members": " | ".join(t_names),
                            "same_membership": False, "key_string_differs": True})

    pd.DataFrame(review_rows).to_csv(PROCESSED / "review6c_dup_groups_notaut_vs_taut.csv", index=False)

    # Count unique groups
    seen = {}
    for _, r in pd.DataFrame(review_rows).iterrows():
        gid = r["members"]   # members string is the group identity
        if gid not in seen:
            seen[gid] = (r["same_membership"], r["key_string_differs"])

    combo_counts: dict = {}
    for sm, kd in seen.values():
        combo_counts[(sm, kd)] = combo_counts.get((sm, kd), 0) + 1

    total_groups = sum(combo_counts.values())
    print(f"Total distinct groups: {total_groups}")
    for (sm, kd), cnt in sorted(combo_counts.items()):
        print(f"  same_membership={sm}, key_string_differs={kd}: {cnt} group(s)")

    if c_only_n or c_only_t:
        print("NOTE: some groups exist under only one version (see CSV for details).")
    else:
        print("[PASS] All groups have same membership under both versions.")
    print("Saved -> review6c_dup_groups_notaut_vs_taut.csv")

    print(f"\n=== Tautomer diagnostic complete ===")


if __name__ == "__main__":
    main()
