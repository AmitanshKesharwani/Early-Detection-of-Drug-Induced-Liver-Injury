"""
Step 7 – Compute molecular features.

Input : data/processed/parents_final.csv  (1,092 rows)
        Uses ONLY the column smiles_model. Labels and metadata are never read.

Outputs
-------
data/processed/features_morgan.csv
    ltkb_id, morgan_0000 … morgan_2047  (0/1 integers)
    Morgan fingerprint: radius=2, fpSize=2048, chirality=False (useChirality not set)
    Generator: rdFingerprintGenerator.GetMorganGenerator

data/processed/features_maccs.csv
    ltkb_id, maccs_000 … maccs_166  (0/1 integers)
    RDKit MACCS keys (167 bits). Bit 0 is always 0 by RDKit design.

data/processed/features_descriptors.csv
    ltkb_id, desc_<name>  (one column per RDKit descriptor)
    Descriptors.CalcMolDescriptors. NaN stored for failures; no scaling/filtering.

data/processed/features_manifest.csv
    One row per feature block: feature_block, n_columns, rdkit_version, parameters,
    input_sha256

Review files
------------
data/processed/review7_rowcounts.csv
data/processed/review7_morgan.csv
data/processed/review7_descriptors.csv
data/processed/review7_identical_fp.csv
data/processed/review7_spotcheck.csv
"""

import hashlib
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem, rdBase
from rdkit.Chem import MACCSkeys, Descriptors, rdFingerprintGenerator

PROCESSED = Path("data/processed")
FINAL     = PROCESSED / "parents_final.csv"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expected_counts import FINAL_TOTAL

# ---------------------------------------------------------------------------
# 0. Load input – only ltkb_id and smiles_model
# ---------------------------------------------------------------------------
print("=== Step 7: Compute features ===")
source = pd.read_csv(FINAL, dtype={"ltkb_id": str},
                     usecols=["ltkb_id", "drug_name", "smiles_model",
                               "connectivity_key", "tiny_parent"])
# connectivity_key and tiny_parent are loaded for review purposes only (D and B)
# Labels are deliberately NOT loaded here.
n_drugs = len(source)
print(f"Input rows: {n_drugs}")
assert n_drugs == FINAL_TOTAL, f"Expected {FINAL_TOTAL} rows, got {n_drugs}"

# SHA-256 of parents_final.csv
sha256 = hashlib.sha256(FINAL.read_bytes()).hexdigest()
print(f"parents_final.csv SHA-256: {sha256}")

rdkit_ver = rdBase.rdkitVersion
print(f"RDKit version: {rdkit_ver}")

# Parse all SMILES once
mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None
        for s in source["smiles_model"]]
n_failed = sum(1 for m in mols if m is None)
if n_failed:
    failed = [source.iloc[i]["ltkb_id"] for i, m in enumerate(mols) if m is None]
    print(f"WARNING: {n_failed} SMILES failed to parse: {failed}")

# ---------------------------------------------------------------------------
# 1. Morgan fingerprint (radius 2, 2048 bits, chirality OFF)
# ---------------------------------------------------------------------------
print("\n--- Morgan fingerprint (radius=2, fpSize=2048, chirality=False) ---")
morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

morgan_rows = []
for i, mol in enumerate(mols):
    if mol is None:
        morgan_rows.append([0] * 2048)
    else:
        fp = morgan_gen.GetFingerprint(mol)
        arr = np.zeros(2048, dtype=np.uint8)
        fp.GetOnBits()
        for b in fp.GetOnBits():
            arr[b] = 1
        morgan_rows.append(arr.tolist())

morgan_cols = [f"morgan_{i:04d}" for i in range(2048)]
df_morgan = pd.DataFrame(morgan_rows, columns=morgan_cols)
df_morgan.insert(0, "ltkb_id", source["ltkb_id"].values)
df_morgan.to_csv(PROCESSED / "features_morgan.csv", index=False)
print(f"Written: features_morgan.csv  shape={df_morgan.shape}")

# ---------------------------------------------------------------------------
# 2. MACCS keys (167 bits)
# ---------------------------------------------------------------------------
print("\n--- MACCS keys (167 bits) ---")
maccs_rows = []
for mol in mols:
    if mol is None:
        maccs_rows.append([0] * 167)
    else:
        fp = MACCSkeys.GenMACCSKeys(mol)
        arr = [1 if fp.GetBit(b) else 0 for b in range(167)]
        maccs_rows.append(arr)

maccs_cols = [f"maccs_{i:03d}" for i in range(167)]
df_maccs = pd.DataFrame(maccs_rows, columns=maccs_cols)
df_maccs.insert(0, "ltkb_id", source["ltkb_id"].values)
df_maccs.to_csv(PROCESSED / "features_maccs.csv", index=False)
print(f"Written: features_maccs.csv  shape={df_maccs.shape}")

# ---------------------------------------------------------------------------
# 3. RDKit 2D descriptors
# ---------------------------------------------------------------------------
print("\n--- RDKit 2D descriptors (Descriptors.CalcMolDescriptors) ---")
desc_rows = []
desc_names = None
for mol in mols:
    if mol is None:
        if desc_names is None:
            # get names from a placeholder molecule
            _tmp = Chem.MolFromSmiles("C")
            desc_names = list(Descriptors.CalcMolDescriptors(_tmp).keys())
        desc_rows.append({k: float("nan") for k in desc_names})
    else:
        d = Descriptors.CalcMolDescriptors(mol)
        if desc_names is None:
            desc_names = list(d.keys())
        desc_rows.append(d)

df_desc = pd.DataFrame(desc_rows)
# Prefix columns
df_desc.columns = [f"desc_{c}" for c in df_desc.columns]
df_desc.insert(0, "ltkb_id", source["ltkb_id"].values)
df_desc.to_csv(PROCESSED / "features_descriptors.csv", index=False)
n_desc_cols = len(df_desc.columns) - 1   # exclude ltkb_id
print(f"Written: features_descriptors.csv  shape={df_desc.shape}  "
      f"({n_desc_cols} descriptor columns)")

# ---------------------------------------------------------------------------
# 4. Features manifest
# ---------------------------------------------------------------------------
manifest = pd.DataFrame([
    {
        "feature_block": "morgan",
        "n_columns": 2048,
        "rdkit_version": rdkit_ver,
        "parameters": "radius=2, fpSize=2048, chirality=False (GetMorganGenerator default)",
        "input_sha256": sha256,
    },
    {
        "feature_block": "maccs",
        "n_columns": 167,
        "rdkit_version": rdkit_ver,
        "parameters": "MACCSkeys.GenMACCSKeys; bit 0 always 0 by RDKit design",
        "input_sha256": sha256,
    },
    {
        "feature_block": "descriptors",
        "n_columns": n_desc_cols,
        "rdkit_version": rdkit_ver,
        "parameters": "Descriptors.CalcMolDescriptors; no scaling/imputation/filtering",
        "input_sha256": sha256,
    },
])
manifest.to_csv(PROCESSED / "features_manifest.csv", index=False)
print(f"\nWritten: features_manifest.csv")

# ---------------------------------------------------------------------------
# A. Row-count and order check
# ---------------------------------------------------------------------------
print("\n=== Review A: row counts and ltkb_id order ===")
final_ids = pd.read_csv(FINAL, dtype={"ltkb_id": str}, usecols=["ltkb_id"])["ltkb_id"]
rc_rows = []
for fname in ["features_morgan.csv", "features_maccs.csv", "features_descriptors.csv"]:
    fpath = PROCESSED / fname
    ids = pd.read_csv(fpath, dtype={"ltkb_id": str}, usecols=["ltkb_id"])["ltkb_id"]
    n = len(ids)
    order_ok = ids.reset_index(drop=True).equals(final_ids.reset_index(drop=True))
    rc_rows.append({"file": fname, "n_rows": n, "ltkb_id_order_matches": order_ok})
    print(f"  {fname}: {n} rows, ltkb_id order matches parents_final = {order_ok}")
    assert n == FINAL_TOTAL, f"FAIL: {fname} has {n} rows, expected {FINAL_TOTAL}"
    assert order_ok,        f"FAIL: {fname} ltkb_id order does not match parents_final.csv"

pd.DataFrame(rc_rows).to_csv(PROCESSED / "review7_rowcounts.csv", index=False)
print("[PASS] Row counts and order correct for all three feature files")

# ---------------------------------------------------------------------------
# B. Morgan diagnostics
# ---------------------------------------------------------------------------
print("\n=== Review B: Morgan fingerprint diagnostics ===")
feat_cols_m = [c for c in df_morgan.columns if c.startswith("morgan_")]
on_bits_per_drug = df_morgan[feat_cols_m].sum(axis=1)

print(f"  On-bits per drug: min={on_bits_per_drug.min()}, "
      f"median={on_bits_per_drug.median():.0f}, max={on_bits_per_drug.max()}")

n_zero_cols  = int((df_morgan[feat_cols_m].sum(axis=0) == 0).sum())
n_rare_cols  = int((df_morgan[feat_cols_m].sum(axis=0) < 5).sum())
print(f"  Bit columns that are all zero        : {n_zero_cols}")
print(f"  Bit columns on in fewer than 5 drugs : {n_rare_cols}")

# 10 fewest / 10 most on-bits
top10_low  = on_bits_per_drug.nsmallest(10).index.tolist()
top10_high = on_bits_per_drug.nlargest(10).index.tolist()

morgan_rows_review = []
print("  10 drugs with fewest on-bits:")
for idx in top10_low:
    drug = source.iloc[idx]["drug_name"]
    n_on = int(on_bits_per_drug.iloc[idx])
    print(f"    {drug}  on_bits={n_on}")
    morgan_rows_review.append({"group": "fewest", "ltkb_id": source.iloc[idx]["ltkb_id"],
                                "drug_name": drug, "on_bits": n_on})

print("  10 drugs with most on-bits:")
for idx in top10_high:
    drug = source.iloc[idx]["drug_name"]
    n_on = int(on_bits_per_drug.iloc[idx])
    print(f"    {drug}  on_bits={n_on}")
    morgan_rows_review.append({"group": "most", "ltkb_id": source.iloc[idx]["ltkb_id"],
                                "drug_name": drug, "on_bits": n_on})

# tiny_parent drugs
tiny_mask = source["tiny_parent"].fillna(False).astype(bool)
print("  tiny_parent drugs:")
for idx in source.index[tiny_mask]:
    row = source.loc[idx]
    n_on = int(on_bits_per_drug.iloc[idx])
    print(f"    {row['drug_name']}  on_bits={n_on}")
    morgan_rows_review.append({"group": "tiny_parent", "ltkb_id": row["ltkb_id"],
                                "drug_name": row["drug_name"], "on_bits": n_on})

morgan_rows_review.append({
    "group": "summary",
    "ltkb_id": "ALL",
    "on_bits": f"min={on_bits_per_drug.min()} median={on_bits_per_drug.median():.0f} "
               f"max={on_bits_per_drug.max()} zero_cols={n_zero_cols} rare_cols={n_rare_cols}",
})
pd.DataFrame(morgan_rows_review).to_csv(PROCESSED / "review7_morgan.csv", index=False)

# ---------------------------------------------------------------------------
# C. Descriptor diagnostics
# ---------------------------------------------------------------------------
print("\n=== Review C: Descriptor diagnostics ===")
feat_cols_d = [c for c in df_desc.columns if c.startswith("desc_")]
print(f"  Descriptor columns: {len(feat_cols_d)}")

desc_review_rows = []

# Columns with NaN or infinite values
nan_cols = []
for c in feat_cols_d:
    col = df_desc[c]
    n_nan = int(col.isna().sum())
    n_inf = int(np.isinf(col.replace({None: np.nan}).astype(float)).sum()
                if col.dtype != object else 0)
    if n_nan > 0 or n_inf > 0:
        bad_ids = source.loc[col.isna() | (col.astype(float).apply(
            lambda x: np.isinf(x) if not np.isnan(x) else False)), "ltkb_id"].tolist()
        nan_cols.append(c)
        desc_review_rows.append({
            "category": "nan_or_inf", "column": c,
            "n_nan": n_nan, "n_inf": n_inf,
            "affected_ltkb_ids": " | ".join(str(x) for x in bad_ids[:20]),
        })

print(f"  Columns with NaN or infinite values: {len(nan_cols)}")
for c in nan_cols[:20]:
    r = next(r for r in desc_review_rows if r["column"] == c)
    print(f"    {c}: nan={r['n_nan']}, inf={r['n_inf']}, "
          f"first_affected={r['affected_ltkb_ids'][:60]}")
if len(nan_cols) > 20:
    print(f"    ... and {len(nan_cols)-20} more (see review7_descriptors.csv)")

# Constant columns
const_cols = []
for c in feat_cols_d:
    col = df_desc[c].dropna()
    if len(col) > 0 and col.nunique() <= 1:
        const_cols.append(c)
        desc_review_rows.append({
            "category": "constant", "column": c,
            "n_nan": 0, "n_inf": 0,
            "affected_ltkb_ids": f"value={col.iloc[0] if len(col) else 'all_nan'}",
        })
print(f"  Constant-value columns: {len(const_cols)}")
for c in const_cols[:10]:
    print(f"    {c}")

# Columns with max absolute value > 1e6
large_cols = []
for c in feat_cols_d:
    col = pd.to_numeric(df_desc[c], errors="coerce")
    maxabs = col.abs().max()
    if pd.notna(maxabs) and maxabs > 1e6:
        large_cols.append((c, float(maxabs)))
        desc_review_rows.append({
            "category": "large_abs_value", "column": c,
            "n_nan": 0, "n_inf": 0,
            "affected_ltkb_ids": f"max_abs={maxabs:.3e}",
        })
print(f"  Columns with max |value| > 1e6: {len(large_cols)}")
for c, v in large_cols[:20]:
    print(f"    {c}: max_abs={v:.3e}")

# 10 columns with largest absolute skew (skip NaN skews from all-constant columns)
skews = {}
for c in feat_cols_d:
    col = pd.to_numeric(df_desc[c], errors="coerce").dropna()
    if len(col) > 1 and col.nunique() > 1:
        sk = abs(float(col.skew()))
        if not np.isnan(sk):
            skews[c] = sk
top_skew = sorted(skews.items(), key=lambda x: x[1], reverse=True)[:10]
print("  10 columns with largest absolute skew:")
for c, sk in top_skew:
    desc_review_rows.append({
        "category": "high_skew", "column": c,
        "n_nan": 0, "n_inf": 0,
        "affected_ltkb_ids": f"abs_skew={sk:.2f}",
    })
    print(f"    {c}: |skew|={sk:.2f}")

pd.DataFrame(desc_review_rows).to_csv(PROCESSED / "review7_descriptors.csv", index=False)

# ---------------------------------------------------------------------------
# D. Identical-fingerprint check
# ---------------------------------------------------------------------------
print("\n=== Review D: Identical Morgan fingerprint groups ===")
# Join morgan features with ltkb_id and connectivity_key
morgan_with_meta = df_morgan.copy()
morgan_with_meta["connectivity_key"] = source["connectivity_key"].values
id2name = dict(zip(source["ltkb_id"], source["drug_name"]))
# Also read labels for the report (read-only, not used in feature computation)
_labels = pd.read_csv(FINAL, dtype={"ltkb_id": str}, usecols=["ltkb_id", "label"])
morgan_with_meta = morgan_with_meta.merge(_labels, on="ltkb_id", how="left")

# Build a string key from the fingerprint
fp_str = df_morgan[feat_cols_m].astype(str).apply("".join, axis=1)
morgan_with_meta["fp_str"] = fp_str.values

dup_fp = morgan_with_meta[morgan_with_meta.duplicated("fp_str", keep=False)].copy()
dup_groups_df = dup_fp.groupby("fp_str").apply(
    lambda g: g[["ltkb_id", "connectivity_key", "label"]].values.tolist()
).reset_index()

# Keep only groups where connectivity_key differs among members
ident_fp_rows = []
conflict_fp_rows = []
n_ident_groups = 0
n_conflict_groups = 0

for _, grp_row in dup_groups_df.iterrows():
    members = grp_row.iloc[1]  # list of [ltkb_id, ckey, label]
    ckeys = set(m[1] for m in members)
    if len(ckeys) > 1:  # different connectivity keys but same fingerprint
        n_ident_groups += 1
        label_vals = [m[2] for m in members if pd.notna(m[2])]
        has_conflict = len(set(label_vals)) > 1
        if has_conflict:
            n_conflict_groups += 1
        for m in members:
            lbl_str = "ambiguous" if pd.isna(m[2]) else str(int(m[2]))
            dname = id2name.get(m[0], m[0])
            row = {"group_id": n_ident_groups, "ltkb_id": m[0],
                   "drug_name": dname,
                   "connectivity_key": m[1], "label": lbl_str,
                   "label_conflict_in_group": has_conflict}
            ident_fp_rows.append(row)

print(f"  Groups with identical Morgan vector but different connectivity_key: {n_ident_groups}")
print(f"  Of those, groups with conflicting 0/1 labels: {n_conflict_groups}")
if ident_fp_rows:
    for r in ident_fp_rows:
        print(f"    group={r['group_id']} {r['drug_name']} ({r['ltkb_id']}) "
              f"ckey={r['connectivity_key']} label={r['label']} "
              f"conflict={r['label_conflict_in_group']}")

pd.DataFrame(ident_fp_rows).to_csv(PROCESSED / "review7_identical_fp.csv", index=False)

# ---------------------------------------------------------------------------
# E. Aspirin consistency check
# ---------------------------------------------------------------------------
print("\n=== Review E: Aspirin on-bit count consistency check ===")
aspirin_mol  = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
aspirin_fp   = morgan_gen.GetFingerprint(aspirin_mol)
aspirin_onbits = aspirin_fp.GetNumOnBits()
print(f"  Aspirin Morgan on-bits: {aspirin_onbits}")
assert aspirin_onbits == 24, \
    f"FAIL: expected 24 on-bits for aspirin, got {aspirin_onbits}"
print("[PASS] Aspirin Morgan on-bit count == 24")

# ---------------------------------------------------------------------------
# F. Spot-check for 8 target drugs
# ---------------------------------------------------------------------------
print("\n=== Review F: Spot-check for 8 target drugs ===")
target_names = [
    "Isoniazid", "Rifampin", "Pyrazinamide", "Methotrexate sodium",
    "Valproic acid", "Carbamazepine", "Phenytoin", "Ethambutol hydrochloride",
]

name2id = dict(zip(source["drug_name"], source["ltkb_id"]))

spotcheck_rows = []
print(f"{'drug_name':<30} {'morgan_on':>10} {'maccs_on':>10} {'desc_MolWt':>12}")
print("-" * 70)
for name in target_names:
    if name not in name2id:
        print(f"  {name}: NOT FOUND")
        continue
    lid = name2id[name]
    idx = source[source["ltkb_id"] == lid].index[0]

    m_on   = int(on_bits_per_drug.iloc[source.index.get_loc(idx)])
    mac_on = int(df_maccs.loc[df_maccs["ltkb_id"] == lid,
                               [c for c in df_maccs.columns if c.startswith("maccs_")]
                               ].values.sum())
    mw_col = "desc_MolWt"
    mw_val = df_desc.loc[df_desc["ltkb_id"] == lid, mw_col].values
    mw_str = f"{mw_val[0]:.4f}" if len(mw_val) and pd.notna(mw_val[0]) else "n/a"
    print(f"{name:<30} {m_on:>10} {mac_on:>10} {mw_str:>12}")
    spotcheck_rows.append({"drug_name": name, "ltkb_id": lid,
                            "morgan_on_bits": m_on, "maccs_on_bits": mac_on,
                            "desc_MolWt": mw_str})

pd.DataFrame(spotcheck_rows).to_csv(PROCESSED / "review7_spotcheck.csv", index=False)
print("\nSpot-check saved -> review7_spotcheck.csv")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
print(f"\n=== Step 7 complete ===")
print(f"features_morgan.csv      : {len(df_morgan)} rows x {len(feat_cols_m)} feature cols")
print(f"features_maccs.csv       : {len(df_maccs)} rows x {len(maccs_cols)} feature cols")
print(f"features_descriptors.csv : {len(df_desc)} rows x {n_desc_cols} feature cols")
print(f"features_manifest.csv    : written")
