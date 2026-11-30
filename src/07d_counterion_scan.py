"""
src/07d_counterion_scan.py
==========================
Read-only counterion scan on parents_candidate.csv and parents_final.csv.

The "chosen parent" is identified by matching parent_formula to fragment formulas.
When an override is applied, the chosen parent may be frag2 (smaller), not frag1.

Outputs
-------
  data/processed/review7d_multi_fragment.csv      (a)
  data/processed/review7d_counterion_parents.csv  (b)
  data/processed/review7d_parent_overrides.csv    (c)
"""

from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

PROCESSED = Path("data/processed")
CANDIDATE_PATH = PROCESSED / "parents_candidate.csv"
FINAL_PATH     = PROCESSED / "parents_final.csv"

COUNTERION_FORMULAS = {
    "C4H6O6":   "tartaric acid",
    "C6H8O7":   "citric acid",
    "C4H6O4":   "succinic acid",
    "C4H4O4":   "maleic or fumaric acid",
    "C2H2O4":   "oxalic acid",
    "C3H6O3":   "lactic acid",
    "C6H12O7":  "gluconic acid",
    "C9H9NO3":  "hippuric acid",
    "C23H16O6": "pamoic acid",
    "C6H6O3S":  "benzenesulfonic acid",
    "C7H8O3S":  "p-toluenesulfonic acid",
    "CH4O3S":   "methanesulfonic acid",
    "C2H6O3S":  "ethanesulfonic acid",
    "C2H6O4S":  "isethionic acid",
    "C7H17NO5": "meglumine",
    "C4H11NO3": "tromethamine",
    "C4H11N":   "erbumine (tert-butylamine)",
    "C2H7NO":   "ethanolamine",
    "C16H20N2": "benzathine",
    "C5H14NO+": "choline",
    "C7H6O3":   "salicylic acid",
    "C2H4O2":   "acetic acid",
    "C7H6O2":   "benzoic acid",
}


def smi_to_formula(smi: str) -> str:
    if not isinstance(smi, str) or not smi.strip():
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    return rdMolDescriptors.CalcMolFormula(mol)


def format_label(val) -> str:
    if pd.isna(val):
        return "ambiguous"
    if str(val).lower() == "ambiguous":
        return "ambiguous"
    try:
        return str(int(float(val)))
    except (ValueError, TypeError):
        return str(val)


def resolve_chosen_other(row: pd.Series):
    """Return (chosen_smi, chosen_ha, chosen_formula, other_smi, other_ha, other_formula).

    The chosen parent is the fragment whose formula matches parent_formula.
    If neither matches (or only one fragment), fall back to frag1.
    """
    f1_smi = str(row["frag1_smiles"]) if pd.notna(row["frag1_smiles"]) else ""
    f2_smi = str(row["frag2_smiles"]) if pd.notna(row["frag2_smiles"]) else ""
    f1_ha  = int(row["frag1_heavy_atoms"]) if pd.notna(row["frag1_heavy_atoms"]) else 0
    f2_ha  = int(row["frag2_heavy_atoms"]) if pd.notna(row["frag2_heavy_atoms"]) else 0
    pf     = str(row["parent_formula"]) if pd.notna(row["parent_formula"]) else ""

    f1_formula = smi_to_formula(f1_smi)
    f2_formula = smi_to_formula(f2_smi)

    if f2_smi and f2_formula == pf:
        # Override case: frag2 is the chosen parent
        return f2_smi, f2_ha, f2_formula, f1_smi, f1_ha, f1_formula
    else:
        # Normal case: frag1 is the chosen parent
        return f1_smi, f1_ha, f1_formula, f2_smi, f2_ha, f2_formula


def main() -> None:
    cand  = pd.read_csv(CANDIDATE_PATH, dtype={"ltkb_id": str})
    final = pd.read_csv(FINAL_PATH,     dtype={"ltkb_id": str})

    cand["label_str"]  = cand["label"].apply(format_label)
    final["label_str"] = final["label"].apply(format_label)

    # a. >= 2 distinct organic fragments in parents_candidate.csv
    multi = cand[
        cand["frag2_smiles"].notna() &
        (cand["frag2_smiles"].astype(str).str.strip() != "")
    ].copy()

    rows_a = []
    for _, row in multi.iterrows():
        c_smi, c_ha, c_formula, o_smi, o_ha, o_formula = resolve_chosen_other(row)
        ratio = round(max(c_ha, o_ha) / max(1, min(c_ha, o_ha)), 3)
        rows_a.append({
            "ltkb_id":               row["ltkb_id"],
            "drug_name":             row["drug_name"],
            "label":                 row["label_str"],
            "chosen_parent_formula": row["parent_formula"],
            "chosen_parent_ha":      c_ha,
            "other_frag_formula":    o_formula,
            "other_frag_ha":         o_ha,
            "other_frag_smiles":     o_smi,
            "ratio":                 ratio,
            "parent_override_applied": bool(row["parent_override_applied"]),
        })

    out_a = pd.DataFrame(rows_a).sort_values(["ratio", "drug_name"])
    out_a.to_csv(PROCESSED / "review7d_multi_fragment.csv", index=False)

    print(f"=== Scan A: >= 2 distinct organic fragments ({len(out_a)} rows) ===")
    hdr = (f"{'drug_name':<40} {'label':>9} {'chosen_formula':<18} "
           f"{'chosen_ha':>10} {'other_formula':<18} {'other_ha':>9} "
           f"{'ratio':>7} {'override':>8}")
    print(hdr)
    print("-" * 125)
    for _, r in out_a.iterrows():
        print(f"{str(r['drug_name']):<40} {str(r['label']):>9} "
              f"{str(r['chosen_parent_formula']):<18} {r['chosen_parent_ha']:>10} "
              f"{str(r['other_frag_formula']):<18} {r['other_frag_ha']:>9} "
              f"{float(r['ratio']):>7.3f} {str(r['parent_override_applied']):>8}")

    # b. parents_final.csv rows whose parent_formula matches a common counterion
    ci = final[final["parent_formula"].isin(COUNTERION_FORMULAS)].copy()
    ci["counterion_name"] = ci["parent_formula"].map(COUNTERION_FORMULAS)
    ci["had_other_organic_fragment"] = (
        ci["frag2_smiles"].notna() &
        (ci["frag2_smiles"].astype(str).str.strip() != "")
    )
    ci_sorted = ci.sort_values(["had_other_organic_fragment", "drug_name"],
                                ascending=[False, True])
    out_b_rows = []
    for _, row in ci_sorted.iterrows():
        out_b_rows.append({
            "ltkb_id":                row["ltkb_id"],
            "drug_name":              row["drug_name"],
            "label":                  row["label_str"],
            "parent_formula":         row["parent_formula"],
            "counterion_name":        row["counterion_name"],
            "had_other_organic_frag": bool(row["had_other_organic_fragment"]),
            "smiles_model":           row["smiles_model"],
        })
    out_b = pd.DataFrame(out_b_rows)
    out_b.to_csv(PROCESSED / "review7d_counterion_parents.csv", index=False)

    print(f"\n=== Scan B: parent_formula matches common counterion ({len(out_b)} rows) ===")
    for _, r in out_b.iterrows():
        print(f"  {r['drug_name']} | label={r['label']} | "
              f"formula={r['parent_formula']} ({r['counterion_name']}) | "
              f"had_other_org_frag={r['had_other_organic_frag']}")

    # c. parent_override_applied == True
    ov = cand[cand["parent_override_applied"] == True].sort_values("drug_name").copy()
    rows_c = []
    for _, row in ov.iterrows():
        c_smi, c_ha, c_formula, o_smi, o_ha, o_formula = resolve_chosen_other(row)
        rows_c.append({
            "ltkb_id":               row["ltkb_id"],
            "drug_name":             row["drug_name"],
            "label":                 row["label_str"],
            "chosen_parent_formula": row["parent_formula"],
            "chosen_parent_ha":      c_ha,
            "other_frag_formula":    o_formula,
            "other_frag_ha":         o_ha,
            "parent_smiles_notaut":  row["parent_smiles_notaut"],
        })
    out_c = pd.DataFrame(rows_c)
    out_c.to_csv(PROCESSED / "review7d_parent_overrides.csv", index=False)

    print(f"\n=== Scan C: parent_override_applied == True ({len(out_c)} rows) ===")
    for _, r in out_c.iterrows():
        print(f"  {r['drug_name']} | label={r['label']} | "
              f"chosen={r['chosen_parent_formula']} ({r['chosen_parent_ha']} ha) | "
              f"other={r['other_frag_formula']} ({r['other_frag_ha']} ha) | "
              f"smiles={r['parent_smiles_notaut']}")

    # Print the five target rows
    print(f"\n=== FIVE TARGET ROWS (from candidate and final) ===")
    targets = ["Cysteamine bitartrate", "Fosfomycin tromethamine",
               "Methenamine hippurate", "Pyrantel pamoate"]
    print("From candidates:")
    for n in targets:
        sub = out_a[out_a["drug_name"] == n]
        if sub.empty:
            print(f"  {n} -> NOT IN MULTI-FRAGMENT")
        else:
            r = sub.iloc[0]
            print(f"  {r['drug_name']} | chosen={r['chosen_parent_formula']} ({r['chosen_parent_ha']} ha) "
                  f"| other={r['other_frag_formula']} ({r['other_frag_ha']} ha) "
                  f"| ratio={r['ratio']} | override={r['parent_override_applied']}")

    print("Capreomycin sulfate (from candidate, before exclusion):")
    cap_cand = cand[cand["drug_name"] == "Capreomycin sulfate"]
    if cap_cand.empty:
        print("  -> NOT IN CANDIDATE (correctly excluded)")
    else:
        row = cap_cand.iloc[0]
        c_smi, c_ha, c_formula, o_smi, o_ha, o_formula = resolve_chosen_other(row)
        print(f"  Capreomycin sulfate | chosen={row['parent_formula']} ({c_ha} ha) "
              f"| other={o_formula} ({o_ha} ha) | override={bool(row['parent_override_applied'])}")


if __name__ == "__main__":
    main()
