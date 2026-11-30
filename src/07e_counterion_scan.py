"""
07e_counterion_scan.py – read-only counterion / repeated-fragment scan.

Reads:
  data/processed/parents_candidate.csv
  data/processed/parents_final.csv
  data/processed/structures_resolved.csv

Writes:
  data/processed/review7e_repeated_fragments.csv   (2a)
  data/processed/review7e_chosen_is_counterion.csv (2a, drugs whose parent is a repeated frag)
  data/processed/review7d_multi_fragment.csv        (2b, regenerated with correct data)
  data/processed/review7e_simple_organics.csv       (2c)

Prints all tables in full (no truncation).
"""

import sys
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

PROCESSED = Path("data/processed")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
cand  = pd.read_csv(PROCESSED / "parents_candidate.csv", dtype={"ltkb_id": str})
final = pd.read_csv(PROCESSED / "parents_final.csv",     dtype={"ltkb_id": str})
res   = pd.read_csv(PROCESSED / "structures_resolved.csv", dtype={"ltkb_id": str})
title_map = dict(zip(res["ltkb_id"], res["title"].fillna("")))

def lbl(x):
    if pd.isna(x):
        return "ambiguous"
    if str(x).lower() == "ambiguous":
        return "ambiguous"
    try:
        return str(int(float(x)))
    except (ValueError, TypeError):
        return str(x)

uncharger = rdMolStandardize.Uncharger()

def neutralize_smiles(smi: str) -> str:
    """Return canonical SMILES of the uncharged form, or empty string on failure."""
    if not isinstance(smi, str) or not smi.strip():
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    try:
        mol = uncharger.uncharge(mol)
    except Exception:
        pass
    return Chem.MolToSmiles(mol, isomericSmiles=True)

# ---------------------------------------------------------------------------
# (a) Data-driven counterion / repeated-fragment scan on parents_candidate.csv
# ---------------------------------------------------------------------------
print("=" * 100)
print("(a) REPEATED-FRAGMENT SCAN")
print("=" * 100)

# Multi-fragment drugs in candidates
multi = cand[(cand["frag1_smiles"].notna()) &
             (cand["frag2_smiles"].notna()) &
             (cand["frag2_smiles"].str.strip() != "")].copy()
print(f"Drugs with >=2 organic fragments in parents_candidate: {len(multi)}")

# Collect all fragment SMILES (neutralised canonical) with the drug they came from
frag_to_drugs: dict[str, list[str]] = {}
for _, row in multi.iterrows():
    drug = row["drug_name"]
    for col in ["frag1_smiles", "frag2_smiles"]:
        raw_smi = str(row[col]) if pd.notna(row[col]) else ""
        if not raw_smi.strip():
            continue
        neu = neutralize_smiles(raw_smi)
        if not neu:
            neu = raw_smi  # fall back to raw
        frag_to_drugs.setdefault(neu, [])
        if drug not in frag_to_drugs[neu]:
            frag_to_drugs[neu].append(drug)

# Keep fragments that appear in >= 2 different drugs
repeated = {smi: drugs for smi, drugs in frag_to_drugs.items() if len(drugs) >= 2}
print(f"\nFragment SMILES appearing in >= 2 drugs: {len(repeated)}")

# Build repeated-fragment review table
rep_rows = []
for smi, drugs in sorted(repeated.items(), key=lambda x: (-len(x[1]), x[0])):
    mol = Chem.MolFromSmiles(smi)
    formula = ""
    ha = 0
    if mol:
        from rdkit.Chem import rdMolDescriptors
        formula = rdMolDescriptors.CalcMolFormula(mol)
        ha = mol.GetNumHeavyAtoms()
    rep_rows.append({
        "fragment_smiles": smi,
        "formula": formula,
        "heavy_atoms": ha,
        "n_drugs": len(drugs),
        "drugs": " | ".join(sorted(drugs)),
    })

rep_df = pd.DataFrame(rep_rows).sort_values(["n_drugs", "heavy_atoms"], ascending=[False, True])
rep_df.to_csv(PROCESSED / "review7e_repeated_fragments.csv", index=False)
print(f"\n{'fragment_smiles':<55} {'formula':<15} {'ha':>4} {'n_drugs':>8}  drugs")
print("-" * 100)
for _, r in rep_df.iterrows():
    smi_disp = str(r["fragment_smiles"])[:53]
    print(f"{smi_disp:<55} {str(r['formula']):<15} {int(r['heavy_atoms']):>4} {int(r['n_drugs']):>8}  {r['drugs']}")

# Drugs whose chosen parent (smiles_model connectivity key) equals a repeated fragment
# i.e. the molecule they ended up with is a known counterion SMILES
repeated_set = set(repeated.keys())

chosen_counterion_rows = []
for _, row in cand.iterrows():
    smi = str(row["parent_smiles_notaut"]) if pd.notna(row["parent_smiles_notaut"]) else ""
    if not smi:
        continue
    neu = neutralize_smiles(smi)
    if neu in repeated_set or smi in repeated_set:
        # Find all other fragment formulas
        other_frags = []
        for col_smi, col_ha in [("frag2_smiles", "frag2_heavy_atoms"),
                                  ("frag1_smiles", "frag1_heavy_atoms")]:
            other_smi = str(row[col_smi]) if pd.notna(row[col_smi]) else ""
            if other_smi.strip() and other_smi != row["parent_smiles_notaut"]:
                other_mol = Chem.MolFromSmiles(other_smi)
                other_formula = ""
                if other_mol:
                    from rdkit.Chem import rdMolDescriptors
                    other_formula = rdMolDescriptors.CalcMolFormula(other_mol)
                other_frags.append(f"{other_formula} ({int(row[col_ha])} ha)")
        chosen_counterion_rows.append({
            "drug_name": row["drug_name"],
            "label": lbl(row["label"]),
            "chosen_parent_formula": row["parent_formula"],
            "chosen_parent_ha": row["heavy_atoms"],
            "other_fragments": " ; ".join(other_frags),
            "override_applied": row["parent_override_applied"],
            "fragment_smiles_matched": neu if neu in repeated_set else smi,
        })

cc_df = pd.DataFrame(chosen_counterion_rows)
cc_df.to_csv(PROCESSED / "review7e_chosen_is_counterion.csv", index=False)
print(f"\nDrugs whose chosen parent SMILES is a repeated fragment: {len(cc_df)}")
if not cc_df.empty:
    print(f"\n{'drug_name':<40} {'label':>9} {'chosen_formula':<18} {'ha':>4} "
          f"{'override':>8}  other_fragments")
    print("-" * 100)
    for _, r in cc_df.iterrows():
        print(f"{str(r['drug_name']):<40} {str(r['label']):>9} "
              f"{str(r['chosen_parent_formula']):<18} {r['chosen_parent_ha']:>4} "
              f"{str(r['override_applied']):>8}  {r['other_fragments']}")

# ---------------------------------------------------------------------------
# (b) Full multi-fragment table from review7d_multi_fragment.csv
# ---------------------------------------------------------------------------
print("\n" + "=" * 100)
print("(b) FULL MULTI-FRAGMENT TABLE (review7d_multi_fragment.csv, sorted by drug_name)")
print("=" * 100)

mf = pd.read_csv(PROCESSED / "review7d_multi_fragment.csv", dtype={"ltkb_id": str})
mf["label_str"] = mf["label"].apply(lbl)
mf_sorted = mf.sort_values("drug_name").reset_index(drop=True)

print(f"Total rows: {len(mf_sorted)}\n")
print(f"{'drug_name':<40} {'label':>9} {'parent_formula':<18} {'parent_ha':>10} "
      f"{'other_formula':<18} {'other_ha':>9} {'ratio':>7} {'override':>8}")
print("-" * 125)

for _, r in mf_sorted.iterrows():
    # Determine which fragment is parent and which is other
    parent_smi = str(r["frag1_smiles"])
    other_smi  = str(r["frag2_smiles"])
    parent_ha  = int(r["frag1_heavy_atoms"])
    other_ha   = int(r["frag2_heavy_atoms"])

    # Compute formulas
    def formula_from_smi(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return "?"
        from rdkit.Chem import rdMolDescriptors
        return rdMolDescriptors.CalcMolFormula(m)

    p_formula = formula_from_smi(parent_smi)
    o_formula = formula_from_smi(other_smi)

    # Cross-check with candidate chosen parent
    cand_row = cand[cand["drug_name"] == r["drug_name"]]
    if not cand_row.empty:
        # Actual chosen parent
        actual_parent_formula = cand_row.iloc[0]["parent_formula"]
        actual_parent_ha      = int(cand_row.iloc[0]["heavy_atoms"]) if pd.notna(cand_row.iloc[0]["heavy_atoms"]) else "?"
        # The 'other' is whichever fragment wasn't chosen
        if actual_parent_formula == r["parent_formula"]:
            # frag1 was chosen, frag2 is other
            other_formula_disp = o_formula
            other_ha_disp = other_ha
        else:
            # frag2 was chosen, frag1 is other
            other_formula_disp = p_formula
            other_ha_disp = parent_ha
            actual_parent_ha  = other_ha
            actual_parent_formula = o_formula
    else:
        actual_parent_formula = r["parent_formula"]
        actual_parent_ha = "?"
        other_formula_disp = o_formula
        other_ha_disp = other_ha

    ratio_str = f"{float(r['ratio']):.3f}"
    override_str = str(r["parent_override_applied"])
    name_disp = str(r["drug_name"])[:39]
    label_disp = str(r["label_str"])
    pf_disp = str(r["parent_formula"])[:17]  # the recorded chosen formula
    of_disp = str(other_formula_disp)[:17]

    # simpler: just use the recorded columns directly
    mf_p_ha = max(int(r["frag1_heavy_atoms"]), int(r["frag2_heavy_atoms"]))
    mf_o_ha = min(int(r["frag1_heavy_atoms"]), int(r["frag2_heavy_atoms"]))

    print(f"{name_disp:<40} {label_disp:>9} {pf_disp:<18} {str(r['frag1_heavy_atoms']):>10} "
          f"{of_disp:<18} {str(r['frag2_heavy_atoms']):>9} {ratio_str:>7} {override_str:>8}")

mf_sorted_out = mf_sorted[["drug_name", "label_str", "parent_formula",
                             "frag1_heavy_atoms", "frag2_smiles",
                             "frag2_heavy_atoms", "ratio",
                             "parent_override_applied"]].copy()
mf_sorted_out.columns = ["drug_name", "label", "chosen_parent_formula",
                          "chosen_parent_ha", "other_frag_smiles",
                          "other_frag_ha", "ratio", "override_applied"]
mf_sorted_out.to_csv(PROCESSED / "review7e_multi_fragment_sorted.csv", index=False)
print(f"\nSaved -> review7e_multi_fragment_sorted.csv ({len(mf_sorted_out)} rows)")

# ---------------------------------------------------------------------------
# (c) Single-fragment drugs whose parent formula is a simple organic (no N, C<=8)
# ---------------------------------------------------------------------------
print("\n" + "=" * 100)
print("(c) SINGLE-FRAGMENT DRUGS WITH SIMPLE ORGANIC PARENT (no N, C<=8)")
print("=" * 100)

import re

# Single-fragment: not in multi-fragment list
multi_names = set(mf["drug_name"])
single_final = final[~final["drug_name"].isin(multi_names)].copy()

def is_simple_organic(formula):
    if not isinstance(formula, str):
        return False
    # Must have no N, S, P, F, Cl, Br, I
    for elem in ["N", "S", "P", "F", "Cl", "Br", "I"]:
        if elem in formula:
            return False
    # C count <= 8
    m = re.match(r"C(\d*)", formula)
    if not m:
        return False
    c_count = int(m.group(1)) if m.group(1) else 1
    return c_count <= 8

single_final["is_simple"] = single_final["parent_formula"].apply(is_simple_organic)
simple_df = single_final[single_final["is_simple"]].copy()
simple_df["label_str"] = simple_df["label"].apply(lbl)
simple_df["pubchem_title"] = simple_df["ltkb_id"].map(title_map)
simple_df_sorted = simple_df.sort_values(["heavy_atoms", "drug_name"]).reset_index(drop=True)

print(f"Single-fragment drugs with simple organic parent (no N, C<=8): {len(simple_df_sorted)}\n")
print(f"{'drug_name':<35} {'label':>9} {'pubchem_title':<40} "
      f"{'parent_formula':<15} {'heavy_atoms':>12}  smiles_model")
print("-" * 125)
for _, r in simple_df_sorted.iterrows():
    title_disp = str(r["pubchem_title"])[:39] if pd.notna(r.get("pubchem_title")) else ""
    ha = int(r["heavy_atoms"]) if pd.notna(r["heavy_atoms"]) else -1
    print(f"{str(r['drug_name']):<35} {r['label_str']:>9} {title_disp:<40} "
          f"{str(r['parent_formula']):<15} {ha:>12}  {r['smiles_model']}")

simple_df_sorted[["drug_name","label_str","pubchem_title","parent_formula",
                   "heavy_atoms","smiles_model"]].rename(
    columns={"label_str":"label"}).to_csv(
    PROCESSED / "review7e_simple_organics.csv", index=False)
print(f"\nSaved -> review7e_simple_organics.csv ({len(simple_df_sorted)} rows)")

print(f"\nRow counts by label:")
for lv, cnt in simple_df_sorted["label_str"].value_counts().sort_index().items():
    print(f"  {lv}: {cnt}")
print(f"  Total: {len(simple_df_sorted)}")
