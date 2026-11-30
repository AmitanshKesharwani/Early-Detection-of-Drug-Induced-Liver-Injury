"""
src/08_splits.py
================
Step 8 - Assign splits.

Pre-registration: see PLAN.md "Splits (pre-registered)" section (amended 2026-11-30).

Key design decisions
--------------------
* g_lock = union(g_fp, g_cluster) ONLY. g_scaffold is NOT part of g_lock
  (bare benzene c1ccccc1 caused a 121-drug super-component with the original design).
* Tanimoto distances for Butina are computed with numpy float64 (matches RDKit
  BulkTanimotoSimilarity to 0.00e+00; float32 caused 30 mis-assignments).
* Butina.ClusterData uses isDistData=True, threshold 0.6.
  RDKit Butina uses a strict less-than comparison (distance < threshold → same cluster),
  so pairs at exactly 0.6 are NOT merged.

Reads
-----
  data/processed/parents_final.csv      (ltkb_id, drug_name, label, is_new_v2,
                                          connectivity_key, smiles_model)
  data/processed/features_morgan.csv    (ltkb_id, morgan_0000 ... morgan_2047)

Writes (ONCE - refuses to overwrite)
--------------------------------------
  data/processed/splits.csv
  data/processed/splits_manifest.csv

Review files written by src/08_splits.py
-----------------------------------------
  data/processed/review8_groups.csv
  data/processed/review8_glock.csv
  data/processed/review8_locked_dev.csv
  data/processed/review8_cv_folds.csv
  data/processed/review8_cv_scaffold.csv
  data/processed/review8_novelty.csv
  data/processed/review8_temporal_overlap.csv
  data/processed/review8_target_drugs.csv
"""

import hashlib
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from rdkit import RDLogger
from sklearn.model_selection import StratifiedGroupKFold

RDLogger.DisableLog("rdApp.*")

PROCESSED    = Path("data/processed")
FINAL_PATH   = PROCESSED / "parents_final.csv"
MORGAN_PATH  = PROCESSED / "features_morgan.csv"
SPLITS_PATH  = PROCESSED / "splits.csv"
MANIFEST_PATH = PROCESSED / "splits_manifest.csv"

SEEDS          = [42, 43, 44, 45, 46]
BUTINA_THRESH  = 0.6   # strict: distance < 0.6 merges; pairs at exactly 0.6 are NOT merged
N_SPLITS       = 5
LOCKED_FOLD    = 0

MAX_GLOCK     = 63     # 8% of 784
MAX_BUTINA    = 78     # 10% of 784
LOCKED_MIN, LOCKED_MAX = 150, 165
LOCK_POS_MIN, LOCK_POS_MAX = 0.61, 0.68
DEV_MIN_NEG   = 25
DEV_MIN_POS   = 50


# -------------------------------------------------------------------------
# Guard
# -------------------------------------------------------------------------
if SPLITS_PATH.exists():
    print(f"ERROR: {SPLITS_PATH} already exists. "
          "Delete it and splits_manifest.csv manually to regenerate.")
    sys.exit(1)


# -------------------------------------------------------------------------
# 0. Load
# -------------------------------------------------------------------------
print("=== Step 8: Assign splits ===")
final     = pd.read_csv(FINAL_PATH, dtype={"ltkb_id": str})
morgan_raw = pd.read_csv(MORGAN_PATH, dtype={"ltkb_id": str})

morgan_cols = [c for c in morgan_raw.columns if c.startswith("morgan_")]
assert len(morgan_cols) == 2048

df = final[["ltkb_id","drug_name","label","is_new_v2","connectivity_key","smiles_model"]].copy()
df = df.merge(morgan_raw[["ltkb_id"]+morgan_cols], on="ltkb_id", how="left")
assert len(df) == len(final)

labeled = df[df["label"].notna()].copy().reset_index(drop=True)
labeled["label_int"] = labeled["label"].astype(int)
lids = labeled["ltkb_id"].tolist()
mat  = labeled[morgan_cols].values.astype(np.uint8)
n    = len(lids)

print(f"Total drugs: {len(df)}, labeled: {n}, ambiguous: {len(df)-n}")
print(f"Positive: {(labeled['label_int']==1).sum()}, Negative: {(labeled['label_int']==0).sum()}")


# -------------------------------------------------------------------------
# 1. Murcko scaffolds  (for g_scaffold / cv_scaffold only)
# -------------------------------------------------------------------------
print("Computing Murcko scaffolds...")
def murcko(smi: str) -> str:
    if not isinstance(smi, str): return "__acyclic__"
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return "__acyclic__"
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return s if s else "__acyclic__"
    except Exception:
        return "__acyclic__"

labeled["scaffold"] = labeled["smiles_model"].apply(murcko)
n_acyclic = (labeled["scaffold"] == "__acyclic__").sum()
print(f"  Acyclic (no scaffold): {n_acyclic}")


# -------------------------------------------------------------------------
# 2. Butina clustering: numpy float64 (matches RDKit to 0.00e+00)
# -------------------------------------------------------------------------
print(f"Butina clustering (threshold={BUTINA_THRESH}, numpy float64)...")
row_sums = mat.sum(axis=1).astype(np.float64)
dists = []
for i in range(1, n):
    # Tanimoto: sim = dot(a,b) / (|a| + |b| - dot(a,b))
    dots  = mat[:i].dot(mat[i]).astype(np.float64)
    union = row_sums[:i] + row_sums[i] - dots
    sims  = np.where(union > 0, dots / union, 0.0)
    dists.extend((1.0 - sims).tolist())

clusters = Butina.ClusterData(dists, n, BUTINA_THRESH, isDistData=True)
n_clusters    = len(clusters)
n_singletons  = sum(1 for c in clusters if len(c) == 1)
max_cluster   = max(len(c) for c in clusters)
print(f"  Clusters: {n_clusters}, singletons: {n_singletons}, largest: {max_cluster}")

# Verify determinism (run twice, assert identical)
dists2 = []
for i in range(1, n):
    dots  = mat[:i].dot(mat[i]).astype(np.float64)
    union = row_sums[:i] + row_sums[i] - dots
    sims  = np.where(union > 0, dots / union, 0.0)
    dists2.extend((1.0 - sims).tolist())
clusters2 = Butina.ClusterData(dists2, n, BUTINA_THRESH, isDistData=True)

def cluster_partition(clust_list, n_drugs):
    arr = np.full(n_drugs, -1, dtype=int)
    for cid, cl in enumerate(clust_list):
        for pos in cl:
            arr[pos] = cid
    return arr

p1 = cluster_partition(clusters, n)
p2 = cluster_partition(clusters2, n)
assert (p1 == p2).all(), "FAIL: Butina clustering is not deterministic"
print("  [PASS] Butina determinism verified (two identical runs)")

if max_cluster > MAX_BUTINA:
    print(f"STOP: largest Butina cluster ({max_cluster}) > {MAX_BUTINA}")
    sys.exit(1)

# Assign cluster id (1-based, by decreasing cluster size)
butina_id = {}
for cid, cluster in enumerate(clusters, start=1):
    for pos in cluster:
        butina_id[lids[pos]] = cid


# -------------------------------------------------------------------------
# 3. Union-Find helpers
# -------------------------------------------------------------------------
class UnionFind:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

def assign_int_ids(uf, lids):
    root_to_id = {}
    counter = 1
    result  = {}
    for lid in lids:
        root = uf.find(lid)
        if root not in root_to_id:
            root_to_id[root] = counter
            counter += 1
        result[lid] = root_to_id[root]
    return result


# -------------------------------------------------------------------------
# 4. Build groups
# -------------------------------------------------------------------------
# g_fp: same connectivity_key OR identical Morgan vector
uf_fp = UnionFind(lids)
for _, grp in labeled.groupby("connectivity_key")["ltkb_id"].apply(list).items():
    for i in range(1, len(grp)):
        uf_fp.union(grp[0], grp[i])
fp_dict = defaultdict(list)
for idx, lid in enumerate(lids):
    fp_dict[mat[idx].tobytes()].append(lid)
for grp in fp_dict.values():
    for i in range(1, len(grp)):
        uf_fp.union(grp[0], grp[i])

# g_scaffold: same non-acyclic Murcko scaffold (singletons for acyclics)
uf_scaffold = UnionFind(lids)
for sname, grp in labeled.groupby("scaffold")["ltkb_id"].apply(list).items():
    if sname == "__acyclic__":
        continue
    for i in range(1, len(grp)):
        uf_scaffold.union(grp[0], grp[i])

# g_cluster: Butina
uf_cluster = UnionFind(lids)
for cluster in clusters:
    if len(cluster) > 1:
        ids = [lids[pos] for pos in cluster]
        for i in range(1, len(ids)):
            uf_cluster.union(ids[0], ids[i])

# g_lock = union(g_fp, g_cluster) ONLY
uf_lock = UnionFind(lids)
for lid in lids:
    uf_lock.union(lid, uf_fp.find(lid))
    uf_lock.union(lid, uf_cluster.find(lid))

g_fp_id       = assign_int_ids(uf_fp,       lids)
g_scaffold_id = assign_int_ids(uf_scaffold,  lids)
g_cluster_id  = assign_int_ids(uf_cluster,   lids)
g_lock_id     = assign_int_ids(uf_lock,      lids)

labeled["g_fp"]       = labeled["ltkb_id"].map(g_fp_id)
labeled["g_scaffold"] = labeled["ltkb_id"].map(g_scaffold_id)
labeled["g_cluster"]  = labeled["ltkb_id"].map(g_cluster_id)
labeled["g_lock"]     = labeled["ltkb_id"].map(g_lock_id)

# Stop rule: g_lock
glock_groups = defaultdict(list)
for lid, gid in g_lock_id.items():
    glock_groups[gid].append(lid)
max_glock_size = max(len(v) for v in glock_groups.values())
print(f"Largest g_lock component: {max_glock_size}")
if max_glock_size > MAX_GLOCK:
    print(f"STOP: g_lock component {max_glock_size} > {MAX_GLOCK}")
    sys.exit(1)
print(f"[PASS] g_lock stop rule: max {max_glock_size} <= {MAX_GLOCK}")


# -------------------------------------------------------------------------
# 5. Locked test set
# -------------------------------------------------------------------------
print("Assigning locked test set (StratifiedGroupKFold, g_lock, random_state=42)...")
X_dummy     = np.zeros(n)
y           = labeled["label_int"].values
groups_lock = labeled["g_lock"].values

sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
splits_list  = list(sgkf.split(X_dummy, y, groups_lock))
dev_idx, locked_idx = splits_list[LOCKED_FOLD]

locked_lids = set(labeled.iloc[locked_idx]["ltkb_id"])
dev_lids    = set(labeled.iloc[dev_idx]["ltkb_id"])

locked_df = labeled.iloc[locked_idx]
n_locked      = len(locked_df)
n_locked_pos  = int((locked_df["label_int"] == 1).sum())
locked_posrate = n_locked_pos / n_locked
print(f"Locked set: {n_locked} drugs, {n_locked_pos} pos ({locked_posrate:.1%})")

if not (LOCKED_MIN <= n_locked <= LOCKED_MAX):
    print(f"STOP: locked size {n_locked} outside [{LOCKED_MIN},{LOCKED_MAX}]")
    sys.exit(1)
if not (LOCK_POS_MIN <= locked_posrate <= LOCK_POS_MAX):
    print(f"STOP: locked positive rate {locked_posrate:.3f} outside [{LOCK_POS_MIN},{LOCK_POS_MAX}]")
    sys.exit(1)
print(f"[PASS] Locked set size and positive rate")

# Extra check: no g_lock id spans both locked and dev
locked_glock_ids = set(locked_df["g_lock"])
dev_df_tmp = labeled.iloc[dev_idx]
dev_glock_ids = set(dev_df_tmp["g_lock"])
overlap_glock = locked_glock_ids & dev_glock_ids
assert not overlap_glock, f"FAIL: g_lock ids in both locked and dev: {overlap_glock}"
print(f"[PASS] No g_lock id spans both locked and dev")


# -------------------------------------------------------------------------
# 6. Dev CV
# -------------------------------------------------------------------------
dev_df      = labeled[labeled["ltkb_id"].isin(dev_lids)].copy()
X_dev       = np.zeros(len(dev_df))
y_dev       = dev_df["label_int"].values

cv_scheme_groups = {
    "cv_random":   dev_df["g_fp"].values,
    "cv_scaffold": dev_df["g_scaffold"].values,
    "cv_cluster":  dev_df["g_cluster"].values,
}

fold_assignments = {}   # col_name -> array len(dev_df)

for scheme, grp_arr in cv_scheme_groups.items():
    for seed in SEEDS:
        sgkf_dev = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        folds = np.full(len(dev_df), -1, dtype=int)
        for fold_num, (_, val_idx) in enumerate(sgkf_dev.split(X_dev, y_dev, grp_arr)):
            folds[val_idx] = fold_num
        assert (folds >= 0).all(), f"Unassigned dev drug in {scheme} s{seed}"
        col = f"{scheme}_s{seed}"
        fold_assignments[col] = folds
        # Stop rules per fold
        for fold_num in range(N_SPLITS):
            mask  = folds == fold_num
            fn    = y_dev[mask]
            n_neg = int((fn == 0).sum())
            n_pos = int((fn == 1).sum())
            if n_neg < DEV_MIN_NEG:
                print(f"STOP: {scheme} s{seed} fold {fold_num} has {n_neg} neg < {DEV_MIN_NEG}")
                sys.exit(1)
            if n_pos < DEV_MIN_POS:
                print(f"STOP: {scheme} s{seed} fold {fold_num} has {n_pos} pos < {DEV_MIN_POS}")
                sys.exit(1)
print("[PASS] All dev fold stop rules satisfied")


# -------------------------------------------------------------------------
# 7. Temporal CV
# -------------------------------------------------------------------------
tt_train_df = labeled[~labeled["is_new_v2"]].copy()
tt_test_df  = labeled[labeled["is_new_v2"]].copy()
print(f"Temporal: train={len(tt_train_df)}, test={len(tt_test_df)}")

X_tt   = np.zeros(len(tt_train_df))
y_tt   = tt_train_df["label_int"].values
grp_tt = tt_train_df["g_lock"].values

temporal_assignments = {}
for seed in SEEDS:
    sgkf_t = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    folds  = np.full(len(tt_train_df), -1, dtype=int)
    for fold_num, (_, val_idx) in enumerate(sgkf_t.split(X_tt, y_tt, grp_tt)):
        folds[val_idx] = fold_num
    assert (folds >= 0).all()
    temporal_assignments[f"cv_temporal_s{seed}"] = folds


# -------------------------------------------------------------------------
# 8. Build splits.csv
# -------------------------------------------------------------------------
print("Building splits.csv...")
# Pre-build position maps for fast lookup
dev_lid_to_pos  = {dev_df.iloc[i]["ltkb_id"]: i for i in range(len(dev_df))}
tt_lid_to_pos   = {tt_train_df.iloc[i]["ltkb_id"]: i for i in range(len(tt_train_df))}

rows = []
for _, row in df.iterrows():
    lid         = row["ltkb_id"]
    is_labeled  = pd.notna(row["label"])

    base = {"ltkb_id": lid, "drug_name": row["drug_name"], "is_new_v2": row["is_new_v2"]}

    if not is_labeled:
        base["role"] = "ambiguous"
        base["temporal_role"] = ""
        for col in ["g_fp","g_scaffold","g_cluster","g_lock"]:
            base[col] = ""
        for scheme in ["cv_random","cv_scaffold","cv_cluster"]:
            for seed in SEEDS:
                base[f"{scheme}_s{seed}"] = ""
        for seed in SEEDS:
            base[f"cv_temporal_s{seed}"] = ""
        rows.append(base)
        continue

    base["role"]          = "locked_test" if lid in locked_lids else "dev"
    base["temporal_role"] = "temporal_test" if bool(row["is_new_v2"]) else "temporal_train"

    base["g_fp"]       = g_fp_id[lid]
    base["g_scaffold"] = g_scaffold_id[lid]
    base["g_cluster"]  = g_cluster_id[lid]
    base["g_lock"]     = g_lock_id[lid]

    # Dev CV folds
    if lid in dev_lid_to_pos:
        pos = dev_lid_to_pos[lid]
        for scheme in ["cv_random","cv_scaffold","cv_cluster"]:
            for seed in SEEDS:
                base[f"{scheme}_s{seed}"] = int(fold_assignments[f"{scheme}_s{seed}"][pos])
    else:
        for scheme in ["cv_random","cv_scaffold","cv_cluster"]:
            for seed in SEEDS:
                base[f"{scheme}_s{seed}"] = ""

    # Temporal CV folds
    if lid in tt_lid_to_pos:
        pos = tt_lid_to_pos[lid]
        for seed in SEEDS:
            base[f"cv_temporal_s{seed}"] = int(temporal_assignments[f"cv_temporal_s{seed}"][pos])
    else:
        for seed in SEEDS:
            base[f"cv_temporal_s{seed}"] = ""

    rows.append(base)

splits = pd.DataFrame(rows)

# Sanity: no label or feature columns
bad = {"label","smiles_model","parent_formula"} & set(splits.columns)
assert not bad, f"Forbidden columns in splits.csv: {bad}"

splits.to_csv(SPLITS_PATH, index=False)
print(f"Written: splits.csv  shape={splits.shape}")


# -------------------------------------------------------------------------
# 9. Manifest
# -------------------------------------------------------------------------
def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

manifest = pd.DataFrame([{
    "seeds": str(SEEDS),
    "butina_threshold": BUTINA_THRESH,
    "butina_note": "strict less-than; numpy float64 Tanimoto; matches RDKit BulkTanimotoSimilarity exactly",
    "g_lock_definition": "union(g_fp, g_cluster); g_scaffold excluded from g_lock",
    "n_splits": N_SPLITS, "locked_fold": LOCKED_FOLD,
    "max_glock_stop": MAX_GLOCK, "max_butina_stop": MAX_BUTINA,
    "locked_size_range": f"{LOCKED_MIN}-{LOCKED_MAX}",
    "locked_pos_rate_range": f"{LOCK_POS_MIN}-{LOCK_POS_MAX}",
    "dev_fold_min_neg": DEV_MIN_NEG, "dev_fold_min_pos": DEV_MIN_POS,
    "sha256_parents_final": sha256(FINAL_PATH),
    "sha256_features_morgan": sha256(MORGAN_PATH),
    "sha256_splits": sha256(SPLITS_PATH),
    "n_total": len(splits),
    "n_ambiguous": int((splits["role"]=="ambiguous").sum()),
    "n_locked_test": int((splits["role"]=="locked_test").sum()),
    "n_dev": int((splits["role"]=="dev").sum()),
    "n_temporal_train": int((splits["temporal_role"]=="temporal_train").sum()),
    "n_temporal_test": int((splits["temporal_role"]=="temporal_test").sum()),
}])
manifest.to_csv(MANIFEST_PATH, index=False)
print("Written: splits_manifest.csv")

print("\n=== Step 8 complete ===")
print(f"  Total rows : {len(splits)}")
print(f"  ambiguous  : {(splits['role']=='ambiguous').sum()}")
print(f"  locked_test: {(splits['role']=='locked_test').sum()}")
print(f"  dev        : {(splits['role']=='dev').sum()}")


# =========================================================================
# Reviews A-G  (printed to stdout and saved as CSVs)
# =========================================================================
# helper: re-load labeled with group columns
labeled_sp = splits[splits["role"].isin(["locked_test","dev"])].merge(
    final[["ltkb_id","label","smiles_model","connectivity_key"]],
    on="ltkb_id", how="left"
)
labeled_sp["label_int"] = labeled_sp["label"].astype(int)
# is_new_v2 comes from splits (already has it)
labeled_sp["is_new_v2"] = labeled_sp["is_new_v2"].astype(bool)
# fix dtypes of group columns
for col in ["g_fp","g_scaffold","g_cluster","g_lock"]:
    labeled_sp[col] = labeled_sp[col].astype(int)

# ---------------------------------------------------------------------------
# A. Group statistics
# ---------------------------------------------------------------------------
print("\n=== Review A: Group statistics ===")
rows_a = []
for gcol in ["g_fp","g_scaffold","g_cluster","g_lock"]:
    sizes = labeled_sp[gcol].value_counts()
    n_ns  = int((sizes > 1).sum())
    n_d   = int(sizes[sizes > 1].sum())
    lg    = int(sizes.max())
    rows_a.append({"group": gcol, "n_non_singleton_groups": n_ns,
                   "n_drugs_in_non_singleton": n_d, "largest_group": lg})
    print(f"  {gcol}: {n_ns} non-singleton groups, {n_d} drugs in them, largest={lg}")
print(f"  Acyclic (singleton in g_scaffold): {n_acyclic}")

# Top 10 scaffold groups
scaf_counts = labeled_sp[labeled_sp["smiles_model"].apply(
    lambda s: murcko(s) != "__acyclic__" if isinstance(s,str) else False
)]["smiles_model"].apply(murcko).value_counts().head(10).reset_index()
scaf_counts.columns = ["scaffold_smiles","n_drugs"]
print("\n  Top 10 scaffold groups (by size):")
for _, r in scaf_counts.iterrows():
    print(f"    {int(r['n_drugs']):4d}  {r['scaffold_smiles'][:80]}")

pd.DataFrame(rows_a).to_csv(PROCESSED / "review8_groups.csv", index=False)
scaf_counts.to_csv(PROCESSED / "review8_groups_scaffold.csv", index=False)
print("  Saved review8_groups.csv, review8_groups_scaffold.csv")

# ---------------------------------------------------------------------------
# B. g_lock components
# ---------------------------------------------------------------------------
print("\n=== Review B: g_lock components ===")
glock_sizes = labeled_sp["g_lock"].value_counts()
n_glock     = len(glock_sizes)
max_gl      = int(glock_sizes.max())
print(f"  Total components: {n_glock}, largest: {max_gl}")
bins = {1:0, 2:0, "3-5":0, "6-10":0, "11-30":0, "31+":0}
for sz in glock_sizes:
    if sz==1: bins[1]+=1
    elif sz==2: bins[2]+=1
    elif sz<=5: bins["3-5"]+=1
    elif sz<=10: bins["6-10"]+=1
    elif sz<=30: bins["11-30"]+=1
    else: bins["31+"]+=1
print(f"  Size distribution: {bins}")

top5_gl = glock_sizes.head(5)
print(f"\n  5 largest g_lock components:")
glock_rows = []
for gid, sz in glock_sizes.items():
    mems = labeled_sp[labeled_sp["g_lock"]==gid]["drug_name"].tolist()
    glock_rows.append({"g_lock_id": gid, "size": sz, "members": " | ".join(sorted(mems))})
for gid, sz in top5_gl.items():
    mems = labeled_sp[labeled_sp["g_lock"]==gid]["drug_name"].tolist()
    print(f"    id={gid} ({sz}): {sorted(mems)[:8]}{'...' if sz>8 else ''}")
pd.DataFrame(glock_rows).to_csv(PROCESSED / "review8_glock.csv", index=False)
print(f"  Saved review8_glock.csv")
if max_gl > MAX_GLOCK:
    print(f"  STOP: component {max_gl} > {MAX_GLOCK}")
    sys.exit(1)
print(f"  [PASS] g_lock stop rule: max={max_gl} <= {MAX_GLOCK}")

# ---------------------------------------------------------------------------
# C. Locked vs dev
# ---------------------------------------------------------------------------
print("\n=== Review C: Locked vs dev ===")
locked_sp = labeled_sp[labeled_sp["role"]=="locked_test"]
dev_sp    = labeled_sp[labeled_sp["role"]=="dev"]
n_lk_pos  = int((locked_sp["label_int"]==1).sum())
n_lk_neg  = int((locked_sp["label_int"]==0).sum())
n_dv_pos  = int((dev_sp["label_int"]==1).sum())
n_dv_neg  = int((dev_sp["label_int"]==0).sum())
n_lk_new  = int(locked_sp["is_new_v2"].sum())
print(f"  Locked:  {len(locked_sp)} total, {n_lk_pos} pos, {n_lk_neg} neg, "
      f"pos_rate={n_lk_pos/len(locked_sp):.1%}, is_new_v2={n_lk_new}")
print(f"  Dev:     {len(dev_sp)} total, {n_dv_pos} pos, {n_dv_neg} neg, "
      f"pos_rate={n_dv_pos/len(dev_sp):.1%}")

tt_train_sp = labeled_sp[labeled_sp["temporal_role"]=="temporal_train"]
tt_test_sp  = labeled_sp[labeled_sp["temporal_role"]=="temporal_test"]
print(f"  temporal_train: {len(tt_train_sp)} ({int((tt_train_sp['label_int']==1).sum())} pos, {int((tt_train_sp['label_int']==0).sum())} neg)")
print(f"  temporal_test:  {len(tt_test_sp)}  ({int((tt_test_sp['label_int']==1).sum())} pos, {int((tt_test_sp['label_int']==0).sum())} neg)")

# Extra check C: locked/dev Butina cluster overlap
locked_cl = set(locked_sp["g_cluster"])
dev_cl    = set(dev_sp["g_cluster"])
n_shared_cluster = len(locked_cl & dev_cl)
print(f"\n  Locked drugs sharing Butina cluster with dev: {n_shared_cluster} (must be 0)")
assert n_shared_cluster == 0, f"FAIL: {n_shared_cluster} shared Butina clusters"
print(f"  [PASS] No shared Butina clusters between locked and dev")

# Scaffold overlap (informational, not a stop rule)
locked_scaf = set(locked_sp["smiles_model"].apply(murcko)) - {"__acyclic__"}
dev_scaf    = set(dev_sp["smiles_model"].apply(murcko)) - {"__acyclic__"}
n_shared_scaf = int(locked_sp["smiles_model"].apply(murcko).isin(dev_scaf).sum())
print(f"  Locked drugs sharing Murcko scaffold with dev drug: {n_shared_scaf}")

ld_df = pd.DataFrame([
    {"split":"locked_test","n":len(locked_sp),"pos":n_lk_pos,"neg":n_lk_neg,
     "pos_rate":n_lk_pos/len(locked_sp),"n_new_v2":n_lk_new,
     "n_shared_cluster_with_dev":n_shared_cluster,
     "n_shared_scaffold_with_dev":n_shared_scaf},
    {"split":"dev","n":len(dev_sp),"pos":n_dv_pos,"neg":n_dv_neg,
     "pos_rate":n_dv_pos/len(dev_sp),"n_new_v2":int(dev_sp["is_new_v2"].sum()),
     "n_shared_cluster_with_dev":"","n_shared_scaffold_with_dev":""},
    {"split":"temporal_train","n":len(tt_train_sp),
     "pos":int((tt_train_sp["label_int"]==1).sum()),
     "neg":int((tt_train_sp["label_int"]==0).sum()),
     "pos_rate":float((tt_train_sp["label_int"]==1).mean()),"n_new_v2":0,"n_shared_cluster_with_dev":"","n_shared_scaffold_with_dev":""},
    {"split":"temporal_test","n":len(tt_test_sp),
     "pos":int((tt_test_sp["label_int"]==1).sum()),
     "neg":int((tt_test_sp["label_int"]==0).sum()),
     "pos_rate":float((tt_test_sp["label_int"]==1).mean()),
     "n_new_v2":len(tt_test_sp),"n_shared_cluster_with_dev":"","n_shared_scaffold_with_dev":""},
])
ld_df.to_csv(PROCESSED / "review8_locked_dev.csv", index=False)
print("  Saved review8_locked_dev.csv")

# ---------------------------------------------------------------------------
# D. CV fold sizes
# ---------------------------------------------------------------------------
print("\n=== Review D: CV fold sizes ===")
fold_rows = []
min_neg_all, min_pos_all = 999, 999
for scheme in ["cv_random","cv_scaffold","cv_cluster"]:
    for seed in SEEDS:
        col = f"{scheme}_s{seed}"
        for fold in range(N_SPLITS):
            # splits.csv fold values are stored as int or "" — coerce
            mask = splits[col].astype(str) == str(fold)
            fold_lids = splits[mask]["ltkb_id"].tolist()
            fldf = labeled_sp[labeled_sp["ltkb_id"].isin(fold_lids)]
            npos = int((fldf["label_int"]==1).sum())
            nneg = int((fldf["label_int"]==0).sum())
            ntot = len(fldf)
            fold_rows.append({"scheme":scheme,"seed":seed,"fold":fold,
                               "n":ntot,"pos":npos,"neg":nneg})
            if nneg < min_neg_all: min_neg_all = nneg
            if npos < min_pos_all: min_pos_all = npos

fold_df = pd.DataFrame(fold_rows)
print(f"\n  Fold sizes (seed 42):")
print(f"  {'scheme':<15} {'fold':>4} {'n':>5} {'pos':>5} {'neg':>5}")
print("  " + "-"*35)
for _, r in fold_df[fold_df["seed"]==42].iterrows():
    print(f"  {r['scheme']:<15} {int(r['fold']):>4} {int(r['n']):>5} {int(r['pos']):>5} {int(r['neg']):>5}")
print(f"\n  Min neg across all folds/seeds: {min_neg_all} (stop >=25)")
print(f"  Min pos across all folds/seeds: {min_pos_all} (stop >=50)")
if min_neg_all >= 25 and min_pos_all >= 50:
    print("  [PASS] CV fold stop rules")
else:
    print(f"  STOP: fold stop rule violated")
    sys.exit(1)

# Temporal folds seed 42
print(f"\n  Temporal fold sizes (seed 42):")
for fold in range(N_SPLITS):
    col = "cv_temporal_s42"
    mask = splits[col].astype(str) == str(fold)
    fold_lids = splits[mask]["ltkb_id"].tolist()
    fldf = labeled_sp[labeled_sp["ltkb_id"].isin(fold_lids)]
    npos = int((fldf["label_int"]==1).sum())
    nneg = int((fldf["label_int"]==0).sum())
    print(f"  fold {fold}: {len(fldf)} total, {npos} pos, {nneg} neg")

fold_df.to_csv(PROCESSED / "review8_cv_folds.csv", index=False)
print("  Saved review8_cv_folds.csv")

# ---------------------------------------------------------------------------
# D-extra. cv_scaffold: five largest scaffold groups + fold sizes per seed
# ---------------------------------------------------------------------------
print("\n=== Review D-extra: cv_scaffold scaffold group details ===")
scaf_grp_sizes = labeled_sp["g_scaffold"].value_counts()
# Map scaffold group id to canonical scaffold SMILES
gscaf_to_smi = {}
for _, row in labeled_sp.iterrows():
    gid = row["g_scaffold"]
    if gid not in gscaf_to_smi:
        gscaf_to_smi[gid] = murcko(row["smiles_model"])
print(f"  Top 5 scaffold groups:")
cv_scaf_rows = []
for gid, sz in scaf_grp_sizes.head(5).items():
    smi = gscaf_to_smi.get(gid,"?")
    # Which fold for seed 42?
    members = labeled_sp[labeled_sp["g_scaffold"]==gid]["ltkb_id"].tolist()
    folds_s42 = splits[splits["ltkb_id"].isin(members)]["cv_scaffold_s42"].astype(str).unique()
    fold_str = ",".join(sorted(folds_s42))
    print(f"    g_scaffold={gid} size={sz} scaffold={smi[:60]} fold_s42={fold_str}")
    cv_scaf_rows.append({"g_scaffold_id":gid,"size":sz,"scaffold_smiles":smi,"fold_seed42":fold_str})

# min/max fold size per seed for cv_scaffold
print(f"\n  cv_scaffold min/max fold sizes per seed:")
for seed in SEEDS:
    col = f"cv_scaffold_s{seed}"
    sizes_per_fold = []
    for fold in range(N_SPLITS):
        mask = splits[col].astype(str) == str(fold)
        # count only dev drugs (non-empty fold)
        fldf = labeled_sp[labeled_sp["ltkb_id"].isin(splits[mask]["ltkb_id"])]
        sizes_per_fold.append(len(fldf))
    print(f"    seed {seed}: fold sizes {sizes_per_fold}, min={min(sizes_per_fold)}, max={max(sizes_per_fold)}")
    cv_scaf_rows.append({"g_scaffold_id":"summary","size":f"seed{seed}",
                         "scaffold_smiles":f"fold_sizes={sizes_per_fold}",
                         "fold_seed42":f"min={min(sizes_per_fold)} max={max(sizes_per_fold)}"})

pd.DataFrame(cv_scaf_rows).to_csv(PROCESSED / "review8_cv_scaffold.csv", index=False)
print("  Saved review8_cv_scaffold.csv")

# ---------------------------------------------------------------------------
# E. Novelty
# ---------------------------------------------------------------------------
print("\n=== Review E: Novelty (Tanimoto) ===")
# Build numpy matrix for labeled drugs
lab_mat = labeled_sp.merge(morgan_raw[["ltkb_id"]+morgan_cols], on="ltkb_id", how="left")
all_mat = lab_mat[morgan_cols].values.astype(np.uint8)
lid_list = lab_mat["ltkb_id"].tolist()
lid_to_row = {lid: i for i, lid in enumerate(lid_list)}

def max_tanimoto_to_set(query_lids, ref_lids):
    """Return array of max Tanimoto similarity for each query drug vs ref set."""
    q_idx = [lid_to_row[l] for l in query_lids if l in lid_to_row]
    r_idx = [lid_to_row[l] for l in ref_lids if l in lid_to_row]
    if not q_idx or not r_idx:
        return np.array([])
    Q = all_mat[q_idx].astype(np.float64)
    R = all_mat[r_idx].astype(np.float64)
    q_sums = Q.sum(axis=1)
    r_sums = R.sum(axis=1)
    # (n_q, n_r) dot
    dots = Q @ R.T
    union = q_sums[:,None] + r_sums[None,:] - dots
    sims  = np.where(union > 0, dots / union, 0.0)
    return sims.max(axis=1)

locked_lids_list = locked_sp["ltkb_id"].tolist()
dev_lids_list    = dev_sp["ltkb_id"].tolist()
arr_lk = max_tanimoto_to_set(locked_lids_list, dev_lids_list)
print(f"  Locked vs dev: median={np.median(arr_lk):.3f}, 10th pct={np.percentile(arr_lk,10):.3f}")

novelty_rows = [{"comparison":"locked_vs_dev",
                 "median_max_tan":float(np.median(arr_lk)),
                 "pct10_max_tan":float(np.percentile(arr_lk,10))}]

for scheme in ["cv_random","cv_scaffold","cv_cluster"]:
    col = f"{scheme}_s42"
    meds, p10s = [], []
    for val_fold in range(N_SPLITS):
        val_mask = splits[col].astype(str) == str(val_fold)
        trn_mask = (splits[col].astype(str) != str(val_fold)) & splits[col].astype(str).isin([str(x) for x in range(N_SPLITS)])
        val_l = splits[val_mask]["ltkb_id"].tolist()
        trn_l = splits[trn_mask]["ltkb_id"].tolist()
        arr = max_tanimoto_to_set(val_l, trn_l)
        if len(arr): meds.append(np.median(arr)); p10s.append(np.percentile(arr,10))
    print(f"  {scheme} s42: avg-median={np.mean(meds):.3f}, avg-10th={np.mean(p10s):.3f}")
    novelty_rows.append({"comparison":f"{scheme}_s42","median_max_tan":float(np.mean(meds)),
                         "pct10_max_tan":float(np.mean(p10s))})

pd.DataFrame(novelty_rows).to_csv(PROCESSED / "review8_novelty.csv", index=False)
print("  Saved review8_novelty.csv")

# ---------------------------------------------------------------------------
# F. Temporal overlap
# ---------------------------------------------------------------------------
print("\n=== Review F: Temporal overlap ===")
tt_train_lids = tt_train_sp["ltkb_id"].tolist()
tt_test_lids  = tt_test_sp["ltkb_id"].tolist()
arr_tt = max_tanimoto_to_set(tt_test_lids, tt_train_lids)
print(f"  temporal_test vs temporal_train: median={np.median(arr_tt):.3f}, 10th={np.percentile(arr_tt,10):.3f}")

tt_train_scafs = set(tt_train_sp["smiles_model"].apply(murcko)) - {"__acyclic__"}
n_tt_scaf = int(tt_test_sp["smiles_model"].apply(murcko).isin(tt_train_scafs).sum())
print(f"  temporal_test sharing scaffold with temporal_train: {n_tt_scaf}")

n_tt_cluster = int(tt_test_sp["g_cluster"].isin(set(tt_train_sp["g_cluster"])).sum())
print(f"  temporal_test in same Butina cluster as temporal_train: {n_tt_cluster}")

temp_df = pd.DataFrame([
    {"metric":"max_tanimoto","median":float(np.median(arr_tt)),"pct10":float(np.percentile(arr_tt,10))},
    {"metric":"n_shared_scaffold","median":n_tt_scaf,"pct10":""},
    {"metric":"n_shared_cluster","median":n_tt_cluster,"pct10":""},
])
temp_df.to_csv(PROCESSED / "review8_temporal_overlap.csv", index=False)
print("  Saved review8_temporal_overlap.csv")

# ---------------------------------------------------------------------------
# G. Target drugs
# ---------------------------------------------------------------------------
print("\n=== Review G: Target drugs ===")
targets = ["Isoniazid","Rifampin","Pyrazinamide","Methotrexate sodium",
           "Valproic acid","Carbamazepine","Phenytoin","Ethambutol hydrochloride"]
sp_full = splits.merge(final[["ltkb_id","label"]], on="ltkb_id", how="left")
print(f"  {'drug_name':<30} {'role':<12} {'temporal_role':<16} {'g_fp':>6} {'g_scaffold':>10} {'g_cluster':>10} {'g_lock':>7}")
print("  " + "-"*95)
tgt_rows = []
for name in targets:
    r = sp_full[sp_full["drug_name"]==name]
    if r.empty: print(f"  {name}: NOT FOUND"); continue
    r = r.iloc[0]
    def gsize(col):
        if str(r.get(col,"")) == "": return 1
        return int(labeled_sp[labeled_sp[col]==int(r[col])][col].count()) if col in labeled_sp.columns else 1
    gfp_sz   = int(labeled_sp[labeled_sp["g_fp"]==int(r["g_fp"])].shape[0]) if str(r.get("g_fp",""))!="" else 1
    gscaf_sz = int(labeled_sp[labeled_sp["g_scaffold"]==int(r["g_scaffold"])].shape[0]) if str(r.get("g_scaffold",""))!="" else 1
    gclus_sz = int(labeled_sp[labeled_sp["g_cluster"]==int(r["g_cluster"])].shape[0]) if str(r.get("g_cluster",""))!="" else 1
    glck_sz  = int(labeled_sp[labeled_sp["g_lock"]==int(r["g_lock"])].shape[0]) if str(r.get("g_lock",""))!="" else 1
    print(f"  {name:<30} {str(r['role']):<12} {str(r['temporal_role']):<16} "
          f"{gfp_sz:>6} {gscaf_sz:>10} {gclus_sz:>10} {glck_sz:>7}")
    tgt_rows.append({"drug_name":name,"role":r["role"],"temporal_role":r["temporal_role"],
                     "g_fp_size":gfp_sz,"g_scaffold_size":gscaf_sz,
                     "g_cluster_size":gclus_sz,"g_lock_size":glck_sz})

pd.DataFrame(tgt_rows).to_csv(PROCESSED / "review8_target_drugs.csv", index=False)
print("  Saved review8_target_drugs.csv")

print("\n=== All reviews complete ===")
