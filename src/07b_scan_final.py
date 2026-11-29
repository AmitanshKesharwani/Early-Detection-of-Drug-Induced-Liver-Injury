"""
src/07b_scan_final.py
=====================
Read-only diagnostic scan of data/processed/parents_final.csv:
  a. heavy_atoms <= 12 -> data/processed/review7b_small_heavy_atoms.csv
  b. keyword match in drug_name or PubChem title -> data/processed/review7b_polymer_keywords.csv
  c. all groups with identical Morgan vectors -> data/processed/review7b_identical_morgan_all.csv
"""

from pathlib import Path
import re
import pandas as pd

PROCESSED = Path("data/processed")
FINAL_PATH = PROCESSED / "parents_final.csv"
RESOLVED_PATH = PROCESSED / "structures_resolved.csv"
MORGAN_PATH = PROCESSED / "features_morgan.csv"

KEYWORDS = [
    "polymer", "copolymer", "resin", "poly", "sequestrant",
    "cross-link", "polistirex", "complex", "mixture", "extract",
    "oil", "fatty",
]


def format_label(val) -> str:
    if pd.isna(val):
        return "ambiguous"
    return str(int(val))


def main() -> None:
    df_final = pd.read_csv(FINAL_PATH, dtype={"ltkb_id": str})
    df_res = pd.read_csv(RESOLVED_PATH, dtype={"ltkb_id": str}, usecols=["ltkb_id", "title"])
    df = df_final.merge(df_res, on="ltkb_id", how="left")
    df["label_str"] = df["label"].apply(format_label)

    base_cols = ["drug_name", "label_str", "title", "parent_formula", "smiles_model"]

    # a. heavy_atoms <= 12
    small = df[df["heavy_atoms"] <= 12].sort_values(["heavy_atoms", "drug_name"]).copy()
    small_out = small[["ltkb_id", "heavy_atoms"] + base_cols].rename(columns={"label_str": "label"})
    small_out.to_csv(PROCESSED / "review7b_small_heavy_atoms.csv", index=False)
    print(f"=== Scan A: heavy_atoms <= 12 ({len(small_out)} drugs) ===")
    for _, r in small_out.iterrows():
        print(
            f"  [HA={int(r['heavy_atoms']):2d}] {r['drug_name']} | label={r['label']} | "
            f"title={r['title']} | formula={r['parent_formula']} | smiles={r['smiles_model']}"
        )

    # b. keyword match in drug_name or title
    pattern = re.compile("|".join(re.escape(k) for k in KEYWORDS), re.IGNORECASE)
    mask = (
        df["drug_name"].fillna("").str.contains(pattern)
        | df["title"].fillna("").str.contains(pattern)
    )
    kw_df = df[mask].sort_values("drug_name").copy()
    kw_out = kw_df[["ltkb_id"] + base_cols].rename(columns={"label_str": "label"})
    kw_out.to_csv(PROCESSED / "review7b_polymer_keywords.csv", index=False)
    print(f"\n=== Scan B: keyword match in drug_name or title ({len(kw_out)} drugs) ===")
    for _, r in kw_out.iterrows():
        print(
            f"  {r['drug_name']} | label={r['label']} | "
            f"title={r['title']} | formula={r['parent_formula']} | smiles={r['smiles_model']}"
        )

    # c. all groups with identical Morgan vectors
    df_morgan = pd.read_csv(MORGAN_PATH, dtype={"ltkb_id": str})
    feat_cols = [c for c in df_morgan.columns if c.startswith("morgan_")]
    assert df_morgan["ltkb_id"].equals(df["ltkb_id"]), "ltkb_id order mismatch!"

    df["morgan_sig"] = df_morgan[feat_cols].astype(str).agg("".join, axis=1)
    dup_sigs = df["morgan_sig"].value_counts()
    dup_sigs = dup_sigs[dup_sigs > 1].index.tolist()

    group_rows = []
    print(f"\n=== Scan C: identical Morgan vector groups ({len(dup_sigs)} groups) ===")
    for gid, sig in enumerate(dup_sigs, start=1):
        grp = df[df["morgan_sig"] == sig].sort_values("drug_name")
        numeric_labels = set(grp["label"].dropna().astype(int).tolist())
        has_ambig = grp["label"].isna().any()
        if numeric_labels == {0, 1}:
            note = "CONFLICT: both 0 and 1 labels present"
        elif len(numeric_labels) == 1 and has_ambig:
            note = f"mixed labeled ({list(numeric_labels)[0]}) and ambiguous"
        elif len(numeric_labels) == 1:
            note = f"all agree (label {list(numeric_labels)[0]})"
        else:
            note = "all ambiguous"

        print(f"  Group {gid} ({len(grp)} drugs) -- {note}:")
        for _, r in grp.iterrows():
            print(
                f"    {r['drug_name']} | label={r['label_str']} | ckey={r['connectivity_key']} | "
                f"title={r['title']} | formula={r['parent_formula']} | smiles={r['smiles_model']}"
            )
            group_rows.append({
                "group_id": gid,
                "ltkb_id": r["ltkb_id"],
                "drug_name": r["drug_name"],
                "label": r["label_str"],
                "title": r["title"],
                "parent_formula": r["parent_formula"],
                "smiles_model": r["smiles_model"],
                "connectivity_key": r["connectivity_key"],
                "note": note,
            })

    pd.DataFrame(group_rows).to_csv(PROCESSED / "review7b_identical_morgan_all.csv", index=False)


if __name__ == "__main__":
    main()
