# DILI Drug-Level Model — Progress Report

**Objective**: Predict drug-induced liver injury (DILI) concern for a drug from its chemical
structure alone (Objective 1 of the DILIrank 2.0 paper).

**Status**: Data preparation, feature computation and split assignment are complete and frozen.
Model training has not yet started.

**Tests**: 60/60 passing.

---

## Table of Contents

1. [Project layout](#1-project-layout)
2. [Pipeline overview](#2-pipeline-overview)
3. [Step 0 — Environment check](#step-0--environment-check)
4. [Step 1 — Labels](#step-1--labels)
5. [Step 2–3 — PubChem structures](#step-23--pubchem-structures)
6. [Step 4 — Scope definition](#step-4--scope-definition)
7. [Step 5 — Resolve, scope, standardize structures](#step-5--resolve-scope-standardize-structures)
8. [Step 6 — Deduplicate and apply cutoffs](#step-6--deduplicate-and-apply-cutoffs)
9. [Step 7 — Features](#step-7--features)
10. [Step 8 — Splits](#step-8--splits)
11. [Key data files reference](#11-key-data-files-reference)
12. [Key design decisions](#12-key-design-decisions)
13. [What comes next](#13-what-comes-next)

---

## 1. Project layout

```
DILI/
├── data/
│   ├── raw/              # DILIrank 2.0 source file (never edited)
│   ├── processed/        # all pipeline outputs (see section 11)
│   └── cache/            # PubChem API responses (cached JSON)
├── src/                  # numbered pipeline scripts + utilities
├── tests/                # pytest test suite (60 tests)
├── reports/              # env_check.txt
├── notebooks/            # (empty)
├── PLAN.md               # pre-registered design
├── DECISIONS.md          # dated audit log of every design choice
├── AGENTS.md             # rules for the AI assistant
└── requirements.txt / requirements.lock.txt
```

**Virtual environment**: `.venv/` (Python 3.12.10).
**Always run scripts as**: `.\.venv\Scripts\python.exe src/<script>.py`

---

## 2. Pipeline overview

```
Step 0  00_env_check.py          verify environment
Step 1  01_labels.py             extract labels from DILIrank 2.0
Step 2  02_name_review.py        manual name harmonisation
Step 3  03_fetch_structures.py   PubChem lookup (CID, SMILES, formula, MW)
        03b_review_structures.py safety-net scans
        03c_resolution_review.py manual resolution decisions
        03d_resolve_and_scope.py apply aliases, define scope, write exclusions
        03e/g/h print summaries
Step 5  05_standardize.py        largest-fragment parent extraction, tautomers
Step 6  06_apply_cutoffs.py      1000 Da cutoff, deduplication, smiles_model
        06b_tautomer_diagnostic.py read-only tautomer analysis
Step 7  07_features.py           Morgan, MACCS, 2D descriptors
        07b/d/e scan scripts
Step 8  08_splits.py             group assignment, locked/dev split, CV folds

src/expected_counts.py           single source of all expected row counts
src/verify_state.py              quick pipeline health check
```

---

## Step 0 — Environment check

**Script**: `src/00_env_check.py`

**Purpose**: Confirm Python 3.12, all required packages (pandas, numpy, scikit-learn, rdkit,
lightgbm, shap, requests, matplotlib, pytest), and that RDKit works correctly.

**Key function**: `run_env_check()`
- Reads `requirements.txt` and checks each package version with `importlib.metadata`.
- Runs an RDKit smoke test on aspirin (`CC(=O)Oc1ccccc1C(=O)O`):
  - Computes Morgan fingerprint (radius 2, 2048 bits) → **24 on-bits** (this exact number
    is later used as a regression test in `tests/test_env.py`).
  - Computes MolWt and LogP.
- Writes `reports/env_check.txt`.

**Output file**: `reports/env_check.txt`

---

## Step 1 — Labels

**Script**: `src/01_labels.py`

**Purpose**: Load the raw DILIrank 2.0 spreadsheet and produce a clean label table.

**Key logic**:
- Reads `data/raw/DILIrank_v2_*.csv`.
- Maps concern levels: `vMost-DILI-concern` and `vLess-DILI-concern` → label **1** (positive);
  `vNo-DILI-concern` → label **0** (negative); `Ambiguous-DILI-concern` → excluded entirely.
- Assigns `is_new_v2 = True` for drugs whose `Comment` column equals `"New"` (added in
  DILIrank 2.0 relative to 1.0). These form the temporal holdout.
- Writes two separate files so ambiguous drugs never mix with labeled ones.

**Output files**:

| File | Rows | Description |
|------|------|-------------|
| `data/processed/labels.csv` | 982 | ltkb_id, drug_name, label (0/1), comment, is_new_v2 |
| `data/processed/ambiguous_drugs.csv` | 354 | same schema, label = NaN |

**Key counts** (asserted in `tests/test_labels.py`):
- 982 labeled: 568 positive, 414 negative
- 354 ambiguous
- 169 new-labeled (`is_new_v2=True`): 49 pos, 120 neg
- 813 older-labeled: 519 pos, 294 neg

---

## Step 2–3 — PubChem structures

**Scripts**: `src/02_name_review.py`, `src/02b_pubchem_pilot.py`, `src/03_fetch_structures.py`

**Purpose**: For each drug in DILIrank 2.0 (labeled + ambiguous), look up PubChem by name
and retrieve CID, canonical SMILES, molecular formula, molecular weight, and InChIKey.

**Key logic in `03_fetch_structures.py`**:
- `get_with_backoff(url)` — rate-limited HTTP with exponential backoff (≤5 req/s, retries on
  429/5xx). All responses are cached as JSON files in `data/cache/pubchem_alias/`.
- `fetch_cid_properties(cid)` — retrieves canonical SMILES, isomeric SMILES, connectivity
  SMILES, InChIKey, formula, MW, and PubChem title for one CID.
- Handles multi-match drugs (more than one CID returned): flagged for manual review.
- Handles not-found drugs: written to `review_not_found.csv`.

**Output files**:

| File | Rows | Description |
|------|------|-------------|
| `structures_raw.csv` | 1,336 | One row per drug: CID, SMILES, formula, MW, title, InChIKey |
| `pubchem_failures.csv` | varies | Drugs that failed all PubChem lookup attempts |
| `review_multimatch.csv` | varies | Drugs with >1 CID returned |
| `review_not_found.csv` | varies | Drugs with no PubChem match |

---

## Step 4 — Scope definition

**Script**: `src/03b_review_structures.py`, `src/03c_resolution_review.py`

**Purpose**: Safety-net reviews to identify biologics, inorganics, radiotracers, mixtures
and other out-of-scope drugs before the final scope rule is written.

**Review files produced**:

| File | What it flags |
|------|--------------|
| `review_biologics.csv` | Keyword matches for biologic names |
| `review_heavy.csv` | Drugs with MW > 1000 in raw PubChem data |
| `review_metals_and_inorganics.csv` | Metal complexes and pure inorganics |
| `review_radiotracers.csv` | Diagnostic radiotracers |
| `review_multimatch_candidates.csv` | Drugs needing manual CID override |
| `review_title_mismatch.csv` | PubChem title doesn't match drug name |

**Hand-maintained**: `data/processed/aliases.csv` — explicit CID overrides for drugs
where the PubChem name search returned the wrong compound (e.g. Dextromethorphan polistirex
mapped to its active moiety dextromethorphan, CID 5360696).

---

## Step 5 — Resolve, scope, standardize structures

### 5a — Resolution and scope assignment

**Script**: `src/03d_resolve_and_scope.py`

**Purpose**: Build the definitive `structures_resolved.csv` incorporating all manual overrides,
apply the pre-registered scope rule, and write `scope_exclusions.csv`.

**Key functions**:

- `fetch_cid_properties(cid)` — cached PubChem property fetch (same pattern as step 3).
- `get_with_backoff(url)` — rate-limited HTTP with retry.
- Scope rule application (the central logic block, ~lines 185–260):
  - Loads the four explicit exclusion sets: `rad_names` (diagnostic radiotracers), `metal_names`
    (inorganic/metal complexes), `mixture_names` (Verteporfin, Estrogens conjugated, etc.),
    `macro_explicit` (macromolecule/biologic/polymer — 16 drugs including Colestipol HCl,
    Capreomycin sulfate, Eptifibatide, Pentagastrin, etc.).
  - Precedence: radiotracer > inorganic/metal > mixture > macromolecule > still-not-found.
  - Drugs not matching any exclusion rule and whose PubChem record was found are `in_scope=True`.
  - Peptides of ≥5 residues (Eptifibatide, Pentagastrin) excluded even below 1000 Da.
  - Inorganic salts without C–H or C–C bonds excluded.

**Assertions** (gate checks):
- `len(scope_exclusions) == EXCLUSIONS_TOTAL` (171)
- `int(structures_resolved["in_scope"].sum()) == IN_SCOPE_TOTAL` (1,165)
- `len(structures_resolved) == RAW_TOTAL` (1,336)

**Output files**:

| File | Rows | Description |
|------|------|-------------|
| `structures_resolved.csv` | 1,336 | All drugs with in_scope flag, exclusion_category, resolution notes, SMILES |
| `scope_exclusions.csv` | 171 | ltkb_id, drug_name, reason_category, note |
| `inscope_names.txt` | — | Comma-separated list of 1,165 in-scope drug names |
| `aliases.csv` | ~20 | Hand-maintained CID overrides (tracked in git) |

**Scope exclusion breakdown** (171 total):

| Category | Count |
|----------|-------|
| macromolecule_biologic_polymer | 118 |
| inorganic_or_metal_complex | 29 |
| diagnostic_radiotracer | 20 |
| mixture_no_single_structure | 4 |

### 5b — Chemical standardization

**Script**: `src/05_standardize.py`

**Purpose**: For each in-scope drug, extract the pharmacologically active parent molecule
from its PubChem SMILES (which often contains salt counterions), standardize it, and record
both the non-tautomerized and tautomerized SMILES.

**Key functions**:

- `load_overrides()` — reads `parent_overrides.csv`. Four manual overrides where the
  heavy-atom heuristic picked the counterion instead of the drug:

  | Drug | Override formula | Reason |
  |------|-----------------|--------|
  | Fosfomycin tromethamine | C3H7O4P | tromethamine is counterion |
  | Methenamine hippurate | C6H12N4 | hippuric acid is counterion |
  | Cysteamine bitartrate | C2H7NS | tartrate (10 ha) beats cysteamine (4 ha) |
  | Pyrantel pamoate | C11H14N2S | pamoic acid (29 ha) beats pyrantel (14 ha) |

- `standardize_smiles(smiles, drug_name, overrides)` — the core parent-extraction function:
  1. Parse SMILES with RDKit.
  2. Apply `rdMolStandardize.Cleanup()` and `Uncharger()`.
  3. Split into organic fragments (discard inorganic/metal fragments without carbon).
  4. If an override exists, pick the fragment matching `keep_formula`; otherwise pick the
     fragment with the most heavy atoms.
  5. Clear isotope labels and explicit hydrogens (`Chem.RemoveHs()`).
  6. Compute both non-tautomerized SMILES (`parent_smiles_notaut`) using
     `Chem.MolToSmiles(mol)` and tautomerized SMILES (`parent_smiles_taut`) using
     `rdMolStandardize.TautomerEnumerator()`.
  7. Flag `tautomer_changed` and `imidic_acid_formed` (hydroxamic acid → imidic acid shifts).
  8. Compute `parent_inchikey`, `connectivity_key` (first 14 chars of InChIKey), `parent_formula`,
     `parent_mw`, `heavy_atoms`.

- **Tautomer decision** (recorded in DECISIONS.md): `smiles_model = parent_smiles_notaut`.
  Tautomer canonicalization was rejected because it changed 306 of 1,090 parents (28%),
  producing chemically unusual forms — hydroxamic acids rewritten as imidic acids (Hydroxyurea:
  `NC(=O)NO` → `NC(O)=NO`), steroid enones with relocated double bonds, dihydropyridines
  as imines, and lost stereochemistry (e.g. Melphalan, Methotrexate sodium). `parent_smiles_taut`
  is kept as a reference column only.

**Output file**: `data/processed/parents_candidate.csv` — **1,165 rows**, one per in-scope drug.

**Key columns**:

| Column | Description |
|--------|-------------|
| `ltkb_id` | Primary key (matches DILIrank) |
| `drug_name` | Full drug name |
| `label` | 1/0/NaN |
| `is_new_v2` | True if added in DILIrank 2.0 |
| `parent_smiles_notaut` | Chosen SMILES (no tautomer canonicalization) |
| `parent_smiles_taut` | Tautomer-canonicalized SMILES (reference only) |
| `parent_formula` | Molecular formula of parent |
| `parent_mw` | Molecular weight of parent |
| `heavy_atoms` | Heavy atom count |
| `connectivity_key` | First 14 chars of InChIKey of parent_smiles_notaut |
| `frag1_smiles`, `frag1_heavy_atoms` | Largest fragment before override |
| `frag2_smiles`, `frag2_heavy_atoms` | Second fragment (counterion) |
| `parent_override_applied` | True if manual override was used |
| `imidic_acid_formed` | True if tautomerization created an imidic acid form |

**Counterion detection**: `src/07d_counterion_scan.py` and `src/07e_counterion_scan.py` scan
all multi-fragment drugs for repeated counterion SMILES. 20 fragment SMILES appear in ≥2 drugs
(mesylate in 28 drugs, acetate in 20, maleate in 19, succinate in 13, tartrate in 12, tosylate
in 11, fumarate in 10, citrate in 8…). The repeated-fragment scan is the standard check for
counterion errors after each pipeline run.

---

## Step 6 — Deduplicate and apply cutoffs

**Script**: `src/06_apply_cutoffs.py`

**Purpose**: Remove drugs whose parent exceeds 1,000 Da, drop the label-conflict pair, collapse
same-label duplicates sharing a connectivity key, and write the final modeling dataset.

**Key logic**:

- `ckey_from_smiles(smi)` — computes the connectivity key (first 14 chars of InChIKey) from
  a SMILES string using RDKit `MolToInchi` + `InchiToInchiKey`. Used to compute `ckey_notaut`
  and `ckey_taut` for every row in order to compare duplicate groups under both tautomer
  versions before choosing `ckey_notaut`.

- **Duplicate group comparison** (step 0b): counts distinct groups under both key versions.
  Result: 25 groups under each; all 25 have identical membership; 2 have different key strings
  (Doxorubicin/Epirubicin, Amlodipine/Levamlodipine). Acceptable — using `ckey_notaut`.

- `get_conflict_keys(frame)` — finds connectivity keys where labeled rows have both label=0 and
  label=1. Exactly one found: **Amphetamine sulfate** (pos) and **Dextroamphetamine sulfate**
  (neg). Both dropped → `review6_label_conflicts.csv`.

- **Same-label collapse**: 18 groups where all labeled members agree. Tie-breaking rule for
  representative: (1) `is_new_v2=False` preferred, (2) shorter drug_name, (3) lowest ltkb_id.
  If any member has `is_new_v2=False`, the representative is forced to `is_new_v2=False`.
  Examples: Valproic acid kept, Divalproex sodium collapsed into it; Ofloxacin kept,
  Levofloxacin collapsed.

- **Mixed groups**: 6 groups with one labeled + one ambiguous drug sharing a parent. Both rows
  kept; `shares_parent_with` column added.

- **Column housekeeping**: `smiles_model = parent_smiles_notaut`; `connectivity_key = ckey_notaut`;
  `parent_smiles` (single merged column) removed; `use_taut_smiles` removed; `tiny_parent`
  boolean added (heavy_atoms ≤ 5 — 5 drugs: Calcium acetate, Hydroxyurea, Acetohydroxamic acid,
  Cysteamine bitartrate, Guanidine hydrochloride).

**Stop rules** (all embedded as `sys.exit(1)` calls):
- Unexpected conflict groups.
- Final row count ≠ `FINAL_TOTAL` (1,090).
- Label counts ≠ `FINAL_POSITIVES`/`FINAL_NEGATIVES`/`FINAL_AMBIGUOUS`.

**Output file**: `data/processed/parents_final.csv` — **1,090 rows**, 36 columns.

| Metric | Value |
|--------|-------|
| Total rows | 1,090 |
| Labeled | 784 (509 pos / 275 neg) |
| Ambiguous | 306 |
| Positive rate | 64.92 % |
| is_new_v2 True | 243 total (123 labeled: 45 pos / 78 neg) |
| is_new_v2 False | 847 total (661 labeled: 464 pos / 197 neg) |
| parent_mw range | 59 – 958 Da |
| Dropped: MW > 1000 | 55 |
| Dropped: label conflict | 2 |
| Collapsed duplicates | 18 |

**Script**: `src/06b_tautomer_diagnostic.py` (read-only)

Reads `parents_final.csv` and computes/saves:
- How many parents differ between `parent_smiles_notaut` and `parent_smiles_taut` (306 of 1,090).
- 25 random differing examples.
- Rows where the tautomer shift involves carbonyl→imidic acid/oxime/enol (5 rows:
  Hydroxyurea, Acetohydroxamic acid, Vorinostat, Belinostat, Panobinostat lactate).
- Rows where the connectivity key changes between versions (93 rows).
- Spot-check on 10 target drugs.
- Candidate-level duplicate group comparison by member-set rather than key string.

---

## Step 7 — Features

**Script**: `src/07_features.py`

**Purpose**: Compute three molecular feature blocks from `smiles_model` for all 1,090 drugs.
Labels, `is_new_v2`, and any other metadata are **never read** by this script and are absent
from every output file. All scaling, imputation and filtering must happen later, inside CV
training folds only.

**Key functions**:

- **Morgan fingerprint**: `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)`
  with no chirality (matches the `00_env_check.py` smoke test; aspirin → 24 on-bits).
  Bits stored as 0/1 integers.

- **MACCS keys**: `MACCSkeys.GenMACCSKeys(mol)` — 167 bits; bit 0 is always 0 by RDKit design.

- **2D descriptors**: `Descriptors.CalcMolDescriptors(mol)` — 217 descriptors.
  One descriptor (`desc_Ipc`, graph complexity) has a maximum value of 3.85×10¹⁴ — this will
  need clipping or log-transform inside the pipeline. 7 descriptor columns are constant across
  all 1,090 drugs.

- **Consistency check** (embedded assertion): aspirin's Morgan on-bits == 24.

- **Review D** (identical fingerprint groups): 1 pair has an identical Morgan vector but
  different connectivity keys — Procyclidine HCl and Trihexyphenidyl HCl, both label=0,
  no cross-label conflict.

**Output files**:

| File | Shape | Description |
|------|-------|-------------|
| `features_morgan.csv` | 1090 × 2049 | ltkb_id + 2048 binary Morgan bits (morgan_0000…morgan_2047) |
| `features_maccs.csv` | 1090 × 168 | ltkb_id + 167 MACCS bits (maccs_000…maccs_166) |
| `features_descriptors.csv` | 1090 × 218 | ltkb_id + 217 RDKit descriptors (desc_<name>); unscaled |
| `features_manifest.csv` | 3 × 5 | feature_block, n_columns, rdkit_version, parameters, SHA-256 of input |

All three feature files are keyed on `ltkb_id` and their row order matches `parents_final.csv`
exactly (asserted in `tests/test_features.py`).

**Spot-check** (from `review7_spotcheck.csv`):

| Drug | Morgan on-bits | MACCS on-bits | MolWt |
|------|---------------|--------------|-------|
| Isoniazid | 21 | 25 | 137.14 |
| Rifampin | 91 | 77 | 822.95 |
| Pyrazinamide | 21 | 23 | 123.12 |
| Methotrexate sodium | 58 | 59 | 454.45 |
| Valproic acid | 16 | 18 | 144.21 |
| Carbamazepine | 23 | 30 | 236.27 |
| Phenytoin | 22 | 38 | 252.27 |
| Ethambutol HCl | 17 | 32 | 204.31 |

**Scan scripts** (read-only, produce review CSVs):

- `src/07b_scan_final.py` — small-molecule scan (88 drugs with ≤12 heavy atoms), polymer
  keyword scan, identical Morgan group list.
- `src/07d_counterion_scan.py` — multi-fragment table with correct chosen/other columns
  (parent identified by formula match, not by fragment index), counterion parent scan,
  override table.
- `src/07e_counterion_scan.py` — data-driven repeated-fragment scan: 20 fragment SMILES
  appear in ≥2 multi-fragment drugs; identifies pamoic acid (C23H16O6) as a repeated
  counterion in both Pyrantel pamoate and Triptorelin pamoate.

---

## Step 8 — Splits

**Script**: `src/08_splits.py`

**Purpose**: Assign every drug a role (locked_test / dev / ambiguous), CV fold columns, and
group membership columns. Write `splits.csv` once and refuse to overwrite it.

**Key functions**:

**Union-Find** (`class UnionFind`):
- `find(x)` — path-compressed root lookup.
- `union(a, b)` — merge two components by root.
- Used to build g_fp, g_scaffold, g_cluster, and g_lock by merging edges from each grouping
  criterion into a shared partition.

**`assign_int_ids(uf, lids)`** — converts UnionFind roots into compact 1-based integer group ids
in the order drugs appear in the labeled set.

**`murcko(smi)`** — computes Bemis-Murcko scaffold via
`MurckoScaffold.MurckoScaffoldSmiles(mol, includeChirality=False)`. Returns `"__acyclic__"`
for drugs with no ring system; acyclics are singletons and are never merged into a shared
empty-scaffold group.

**Butina clustering** (numpy float64):
```python
row_sums = mat.sum(axis=1).astype(np.float64)
dots  = mat[:i].dot(mat[i]).astype(np.float64)
union = row_sums[:i] + row_sums[i] - dots
sims  = np.where(union > 0, dots / union, 0.0)
dists.extend((1.0 - sims).tolist())
clusters = Butina.ClusterData(dists, n, 0.6, isDistData=True)
```
Using float64 (not float32) is critical: float32 introduced rounding errors that mis-assigned
30 drugs to wrong clusters, inflating cluster count from 508 to 512. The threshold comparison
is strict (distance < 0.6 → same cluster; pairs at exactly 0.6 are NOT merged).

**Group definitions**:
- `g_fp`: same connectivity_key OR identical Morgan bit vector.
- `g_scaffold`: same non-acyclic Bemis-Murcko scaffold (acyclics are singletons).
- `g_cluster`: Butina cluster (threshold 0.6, numpy float64 Tanimoto).
- `g_lock`: **union(g_fp, g_cluster) only** — g_scaffold is excluded from g_lock.
  Reason: the bare benzene scaffold `c1ccccc1` is shared by 71 labeled drugs; including
  g_scaffold in g_lock produced a 121-drug super-component (~15% of all labeled drugs),
  violating the 63-drug stop rule.

**Locked test set**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on
g_lock; fold 0 is the locked set. The locked test set is never touched until final evaluation.

**CV schemes** (dev drugs only, 5 folds, 5 seeds each):
- `cv_random_s{seed}`: groups = g_fp.
- `cv_scaffold_s{seed}`: groups = g_scaffold.
- `cv_cluster_s{seed}`: groups = g_cluster.

**Temporal CV** (`cv_temporal_s{seed}`): `StratifiedGroupKFold` over `temporal_train`
(is_new_v2=False) using g_lock groups.

**Stop rules** (all cause `sys.exit(1)`):
- Any g_lock component > 63 drugs.
- Any Butina cluster > 78 drugs.
- Locked set outside 150–165 drugs or outside 61–68% positive rate.
- Any dev fold with < 25 negative or < 50 positive drugs.

**Output files** (splits.csv is **read-only** and **tracked in git**):

| File | Shape | Description |
|------|-------|-------------|
| `splits.csv` | 1090 × 29 | ltkb_id, drug_name, is_new_v2, role, temporal_role, 4 group cols, 20 fold cols |
| `splits_manifest.csv` | 1 × 20 | All parameters, SHA-256 of splits.csv + parents_final.csv + features_morgan.csv |

**splits.csv column summary**:
- `role`: `locked_test` / `dev` / `ambiguous`
- `temporal_role`: `temporal_train` / `temporal_test` / blank
- `g_fp`, `g_scaffold`, `g_cluster`, `g_lock`: integer group ids (NaN for ambiguous)
- `cv_random_s42` … `cv_cluster_s46`: fold number 0–4 (blank for locked/ambiguous)
- `cv_temporal_s42` … `cv_temporal_s46`: fold number 0–4 (blank for non-temporal_train)

**Key counts**:

| Split | Drugs | Pos | Neg | Pos rate |
|-------|-------|-----|-----|----------|
| locked_test | 156 | 101 | 55 | 64.7% |
| dev | 628 | 408 | 220 | 65.0% |
| ambiguous | 306 | — | — | — |
| temporal_train | 661 | 464 | 197 | 70.2% |
| temporal_test | 123 | 45 | 78 | 36.6% |

**Group statistics** (labeled drugs, n=784):

| Group | Distinct ids | Singletons | Largest |
|-------|-------------|-----------|---------|
| g_fp | 783 | 782 | 2 |
| g_scaffold | 563 | 480 | 71 (c1ccccc1) |
| g_cluster | 508 | 376 | 13 |
| g_lock | 508 | 376 | 13 |

**Largest g_lock component** (13 drugs): beta-lactam antibiotics — Amoxicillin, Ampicillin
sodium, Carbenicillin disodium, Cefaclor, Cefadroxil hemihydrate, Cephalexin, Cloxacillin
sodium, Dicloxacillin sodium, Loracarbef, Nafcillin sodium, Oxacillin sodium, Penicillin G
benzathine, Penicillin V potassium.

**Novelty** (median max-Tanimoto similarity of each set to its training set):

| Comparison | Median | 10th percentile |
|-----------|--------|----------------|
| Locked vs dev | 0.280 | 0.222 |
| cv_random s42 (val vs trn) | 0.382 | 0.223 |
| cv_scaffold s42 | 0.321 | 0.217 |
| cv_cluster s42 | 0.287 | 0.211 |

cv_cluster provides the best structural separation, as expected.

**Leakage** (locked vs dev pairs with max-Tanimoto ≥ 0.6):
4 pairs, all same-label (cephalosporins and one steroid). No cross-label leakage.

**SHA-256 of splits.csv**: `24b3b071430a00762acd13e087470daefa787569f1197b7727afb95a1f9e04c2`

---

## 11. Key data files reference

### Primary pipeline files

| File | Rows × Cols | Generated by | Description |
|------|------------|-------------|-------------|
| `labels.csv` | 982 × 5 | 01_labels.py | Labeled drugs with pos/neg and is_new_v2 |
| `ambiguous_drugs.csv` | 354 × 5 | 01_labels.py | Ambiguous drugs (never in any split) |
| `structures_raw.csv` | 1336 × 20 | 03_fetch_structures.py | Raw PubChem lookup results |
| `structures_resolved.csv` | 1336 × 24 | 03d_resolve_and_scope.py | With in_scope, resolution notes, alias overrides |
| `scope_exclusions.csv` | 171 × 6 | 03d_resolve_and_scope.py | Out-of-scope drugs with reason |
| `parents_candidate.csv` | 1165 × 30 | 05_standardize.py | Standardized parents, one per in-scope drug |
| `parents_final.csv` | 1090 × 36 | 06_apply_cutoffs.py | Final modeling dataset after dedup |
| `features_morgan.csv` | 1090 × 2049 | 07_features.py | Morgan fingerprint (2048 bits) |
| `features_maccs.csv` | 1090 × 168 | 07_features.py | MACCS keys (167 bits) |
| `features_descriptors.csv` | 1090 × 218 | 07_features.py | 217 RDKit 2D descriptors (unscaled) |
| `features_manifest.csv` | 3 × 5 | 07_features.py | Feature block parameters and SHA-256 |
| `splits.csv` | 1090 × 29 | 08_splits.py | Role, group ids, fold assignments — FROZEN |
| `splits_manifest.csv` | 1 × 20 | 08_splits.py | Split parameters and SHA-256s |

### Hand-maintained inputs (tracked in git)

| File | Description |
|------|-------------|
| `aliases.csv` | Explicit CID overrides for ~20 drugs (e.g. polistirex formulations) |
| `parent_overrides.csv` | 4 manual parent formula overrides where the heavy-atom rule failed |

### Review/diagnostic files (not used in modeling)

All `review_*.csv` files are read-only diagnostic outputs. Key ones:

| File | Description |
|------|-------------|
| `review6_label_conflicts.csv` | 2 dropped drugs (Amphetamine/Dextroamphetamine sulfate) |
| `review6_collapsed.csv` | 18 non-representative rows removed by deduplication |
| `review7_identical_fp.csv` | 1 pair with identical Morgan vector but different connectivity key |
| `review7d_multi_fragment.csv` | 168 drugs with ≥2 organic fragments (chosen/other columns) |
| `review7e_repeated_fragments.csv` | 20 fragment SMILES repeated across ≥2 drugs (counterion detection) |
| `review8_glock.csv` | All 508 g_lock components with member names |
| `review8_novelty.csv` | Median/10th-percentile Tanimoto similarity per split |
| `review8b_locked_vs_dev_pairs.csv` | 4 locked/dev pairs with similarity ≥ 0.6 |

---

## 12. Key design decisions

All decisions are dated and recorded in `DECISIONS.md`. The most consequential:

1. **Tautomer canonicalization not used** (2026-11-30): `smiles_model = parent_smiles_notaut`.
   Tautomerization changed 28% of parents and produced chemically wrong forms for hydroxamic
   acids, steroids, and dihydropyridines, and stripped stereochemistry from some drugs.

2. **g_scaffold excluded from g_lock** (2026-11-30): The bare benzene scaffold `c1ccccc1`
   merged 71 drugs into one group, which then absorbed Butina-similar drugs to form a 121-drug
   component (15% of labeled). g_lock = union(g_fp, g_cluster) only.

3. **Butina uses numpy float64** (2026-11-30): float32 caused 30 mis-assignments and inflated
   cluster count from 508 to 512.

4. **Amphetamine / Dextroamphetamine dropped** (not kept as separate entries): same parent
   SMILES with conflicting labels would create a training/test signal from structure alone.

5. **Counterion rule**: The heavy-atom largest-fragment heuristic can pick the counterion over
   the drug. Standard check is the repeated-fragment scan; 4 manual overrides applied so far.

6. **No scaling/imputation before CV folds**: All normalization happens inside each training
   fold of the scikit-learn Pipeline to prevent data leakage.

---

## 13. What comes next

The project is ready for Step 9 (model training). The remaining work:

**Step 9 — Model training + cross-validation** (`src/09_model.py`)
- LightGBM inside a scikit-learn `Pipeline` with `StandardScaler`.
- Train on dev drugs; evaluate on 5-fold CV for each of the 5 seeds.
- Three CV schemes: cv_random, cv_scaffold, cv_cluster.
- Metrics: AUROC, AUPRC, MCC, balanced accuracy, Brier score. Report mean ± SD.
- Note: `desc_Ipc` will need log-transform or clipping (max value 3.85×10¹⁴).

**Step 10 — Locked test set evaluation**
- Run once, at the very end.
- Score the 156 locked_test drugs on the best model from Step 9.
- Report all five metrics; compare to dev CV estimates.

**Step 11 — Temporal holdout experiment**
- Retrain from scratch on `temporal_train` (661 drugs, 70.2% positive).
- Hyperparameters chosen only from `cv_temporal` folds.
- Score `temporal_test` (123 drugs) once.
- Headline metric: AUROC; AUPRC read against 36.6% baseline.

**Step 12 — Reporting**
- SHAP feature importance.
- Gap between cv_random and cv_scaffold/cv_cluster AUROC.
- Sensitivity analysis with `diagnostic_agent=True` drugs excluded.
- The seven TB target drugs: Isoniazid, Rifampin, Pyrazinamide, Methotrexate sodium,
  Valproic acid, Carbamazepine, Phenytoin — all in dev (not locked); their predictions
  can be inspected freely.


## 14. Steps 9.1-9.6.4: training, tuning, expanded fingerprints, E12 diagnostics

### Step 9.2-9.4 - pipeline and fixed-HP baselines (E1-E5)
- Preprocessing: TrainFitColumnSelector (constant + exact-duplicate column
  removal, fitted inside training folds only; label-blind; no scaling).
- LightGBM fixed configuration: 500 trees, lr 0.05, 31 leaves, colsample 0.6,
  subsample 0.8, reg_alpha 0.1, reg_lambda 1.0, no early stopping.
- E3 (ECFP4 + descriptors) reference: cv_cluster AUROC 0.6362 +/- 0.0080,
  cv_scaffold 0.6820 +/- 0.0106, cv_random 0.7106 +/- 0.0075.

### Step 9.5 - nested HP tuning for E3
- 20-config random search, nested CV, fold-level JSON checkpoints.
- Tuning improved Brier (mean delta approx -0.02) but not AUROC
  (cv_cluster 0.6250 vs 0.6362 baseline). Step 9.4 E3 remains the reference.

### Step 9.6.2 - four new fingerprints (dev set only, 628 drugs)
- ECFP6 (radius 3), AtomPair (countSimulation=False), Topological Torsion
  (countSimulation=False, torsionAtomCount=4), RDKit Path (countSimulation=False,
  numBitsPerFeature=2). All 2048 bits, includeChirality=False, explicit
  parameters, JSON manifests with SHA-256 provenance.
- Experiments E6-E13 registered in pipeline_data.py with dev-only loading.

### Step 9.6.3 - fixed-HP comparison of E6-E13 (600 fits)
- Ranking under cv_cluster AUROC (mean over 5 seeds):
  E12 (0.6760) > E13 (0.6595) > E9 (0.6415) > E7 (0.6382) > E3 (0.6362)
  > E6 (0.6316) ~ E8 (0.6296) ~ E11 (0.6295) > E10 (0.5960).
- E12 (RDKit Path) ranks first on all 5 cluster seeds and 4/5 scaffold seeds.
- Adding descriptors helps Torsion/AtomPair/ECFP6 but hurts RDKit Path.
- Paired vs E3 (cv_cluster): E12 AUROC +0.0398, Brier -0.0207, sensitivity
  +0.0387, specificity +0.0009.

### Step 9.6.4 - E12 read-only diagnostics
- Threshold 0.5, cv_cluster: accuracy 0.684, sensitivity 0.865,
  specificity 0.350; 110 always-false-positive drugs, 20 always-false-negative.
- 9 of 10 dev diagnostic agents are always false positives; 43/110 always-FP
  are new-in-v2 drugs (2.6x enrichment); always-FN include Acetaminophen,
  Valproic acid, Verapamil.
- Calibration slope 0.34-0.37 (over-dispersed probabilities); ECE 0.14-0.16.
- Structural isolation (low Tanimoto to training fold) raises error rate
  0.397 vs 0.230, driven by false positives.
- MCC flat across thresholds 0.20-0.80; no threshold change recommended.

### Step 9.7 - E12 nested optimization and Platt calibration
- **Purpose:** Nested hyperparameter optimization and leakage-safe Platt calibration
  of E12 (RDKit Path 2048-bit fingerprint + LightGBM).
- **Evaluation design:**
  - Development dataset only: 628 drugs (408 positive, 220 negative); locked-test
    and temporal-holdout sets untouched.
  - Three validation schemes (`cv_random` / `g_fp`, `cv_scaffold` / `g_scaffold`,
    `cv_cluster` / `g_cluster`), 5 seeds (42-46), 5 outer folds per scheme/seed,
    and 5 inner `StratifiedGroupKFold` folds per outer training partition.
  - Ten structured candidate configurations (`C0-C9`: baseline `LGBM_PARAMS`, tree
    complexity reduction, stronger regularization, feature/row subsampling, and
    `class_weight="balanced"`).
  - Winner selection by pure `argmax(mean_inner_fold_auroc)`, with exact ties
    preferring `C0` and otherwise the lowest `config_index` (no parsimony margin).
  - Platt scaling (`LogisticRegression(C=inf, solver="lbfgs", max_iter=1000, tol=1e-8)`
    on clipped logits, `eps=1e-6`) fitted strictly on the winning candidate's
    inner out-of-fold predictions and outer-training labels; winning model
    independently refitted on the complete outer training partition and evaluated
    once on the untouched outer validation fold.
- **Execution:**
  - 3,750 inner LightGBM fits + 75 independent outer refits = 3,825 total
    LightGBM fits, plus 75/75 converged Platt calibration fits.
  - Resumed execution elapsed time recorded in `run_config.json`: 3,986.9 s
    (`2026-12-01T17:02:43Z` to `2026-12-01T18:09:10Z`), resuming validated `cv_random`
    fold checkpoints from the initial run (`16:08:59Z` until environment cancellation
    at `16:44:28Z`) and running `cv_scaffold` and `cv_cluster` fresh.
- **Testing:**
  - `tests/test_step97.py`: 16 passed (`-W error`).
  - Full project test suite: 517 passed (`-W error`), zero failures and zero warnings.
- **Results (mean +/- SD across 5 seeds, 42-46):**

| Scheme | Baseline E12 + Platt AUROC | Tuned E12 + Platt AUROC | Tuned E12 Uncalibrated AUROC |
|---|---:|---:|---:|
| Random (`cv_random`) | 0.7346 +/- 0.0051 | 0.7339 +/- 0.0052 | 0.7300 +/- 0.0058 |
| Scaffold (`cv_scaffold`) | 0.7122 +/- 0.0076 | 0.7086 +/- 0.0123 | 0.7043 +/- 0.0087 |
| Cluster (`cv_cluster`) | 0.6725 +/- 0.0112 | 0.6721 +/- 0.0136 | 0.6725 +/- 0.0152 |

- **Conclusion:**
  - Nested tuning did not improve out-of-sample discrimination over the Step 9.6.5
    baseline E12 + Platt pipeline across random, scaffold, or cluster validation.
  - Step 9.6.5 baseline E12 + Platt remains the leading development candidate
    because it is simpler and performs comparably or slightly better across all
    three validation schemes.
  - This is a development-stage model selection only, not a final model freeze or
    clinical validation.
- **Artifacts (`data/processed/step97/`):**
  `predictions_tuned_E12.csv`, `inner_config_scores.csv`, `metrics_summary.csv`,
  `metrics_summary_seedagg.csv`, `baseline_comparison.csv`, `confusion_matrices.csv`,
  `reliability_bins.csv`, `fold_metadata.csv`, `reliability_diagrams.png`,
  `roc_curves.png`, `pr_curves.png`, `report.md`, `run_config.json`, and
  `checkpoints/`.

### Step 9.8B - Controlled model-family benchmark on E12
- **Purpose:** Evaluate whether alternative classifier families outperform the
  Step 9.6.5 baseline E12 (RDKit Path 2048-bit) + LightGBM + Platt pipeline
  under identical development-only data (`n = 628`), frozen splits, and nested
  Platt calibration.
- **Scope & Compatibility:**
  - Active families (6): `lgbm_ref` (1 fixed config matching `LGBM_PARAMS`),
    `logreg` (3 configs), `rf` (3 configs), `et` (3 configs), `svm_rbf`
    (3 configs, `decision_function` margins calibrated directly via Platt),
    and `mlp` (3 configs) = 16 candidate configurations.
  - `xgboost`: not installed in `.venv`; recorded as unavailable and skipped
    without installing packages.
  - `scikit-learn 1.9.1` compatibility: `SVC` instantiated without the
    deprecated `probability` keyword (which triggers `FutureWarning` even when
    `False`); raw `decision_function` margins calibrated directly.
  - Preprocessing: `TrainFitColumnSelector` on all models, plus `StandardScaler`
    inside training folds for `logreg`, `svm_rbf`, and `mlp`.
- **Execution:**
  - Planned/completed inner fits: `6,000 / 6,000`; planned/completed outer
    refits: `450 / 450`; failed fits: `0`; Platt fits: `450 / 450` converged.
  - Elapsed runtime: `2,003.0` s (`resumed_folds = 0`).
- **Testing:**
  - `tests/test_step98.py`: `11 passed` (`-W error`), including synthetic
    outer-validation label and feature invariance checks.
  - Full project test suite: `528 passed` (`-W error`).
- **Results (Platt-calibrated OOF AUROC, mean +/- SD across 5 seeds 42-46):**
  - `cv_random`: `et` `0.7499 +/- 0.0022`, `rf` `0.7451 +/- 0.0040`,
    `global_selected` `0.7435 +/- 0.0059`, `lgbm_ref` / Step 9.6.5
    `0.7346 +/- 0.0051`, `svm_rbf` `0.7285 +/- 0.0075`, `logreg`
    `0.7117 +/- 0.0070`, `mlp` `0.7005 +/- 0.0099`.
  - `cv_scaffold`: `et` `0.7210 +/- 0.0081`, `global_selected`
    `0.7145 +/- 0.0122`, `rf` `0.7124 +/- 0.0068`, `lgbm_ref` / Step 9.6.5
    `0.7122 +/- 0.0076`, `svm_rbf` `0.7088 +/- 0.0064`, `logreg`
    `0.6941 +/- 0.0138`, `mlp` `0.6761 +/- 0.0099`.
  - `cv_cluster`: `rf` `0.6800 +/- 0.0162`, `svm_rbf` `0.6776 +/- 0.0154`,
    `et` `0.6770 +/- 0.0114`, `lgbm_ref` / Step 9.6.5 `0.6725 +/- 0.0112`,
    `global_selected` `0.6704 +/- 0.0136`, `logreg` `0.6591 +/- 0.0102`,
    `mlp` `0.6173 +/- 0.0192`.
- **Key Findings & Conclusion:**
  - `lgbm_ref` reproduced Step 9.6.5 E12 + Platt identically (`0.7346`, `0.7122`,
    `0.6725`).
  - Tree ensembles (`et`, `rf`) achieved the highest observed mean AUROC/AUPRC
    across all three schemes (`et` improved `5/5` seeds on `cv_random` and
    `cv_scaffold`, `4/5` on `cv_cluster`; `rf` improved `5/5` on `cv_random`,
    `3/5` on `cv_scaffold`, `4/5` on `cv_cluster`), whereas `logreg` and `mlp`
    trailed across every regime and `global_selected` suffered minor inner-CV
    selection variance on `cv_cluster` (`-0.0021`).
  - `cv_cluster` remains the primary generalization bottleneck across all
    model families, indicating that molecular representation / structural
    novelty dominates classifier choice on 2,048-bit RDKit Path fingerprints.
  - Development-stage comparison only (no statistical significance claimed; no
    final model freeze; locked-test and temporal-holdout sets untouched).
- **Artifacts (`data/processed/step98/`):**
  `predictions_model_comparison.csv`, `inner_config_scores.csv`,
  `metrics_by_model.csv`, `metrics_seedagg.csv`, `baseline_comparison.csv`,
  `model_selection_frequency.csv`, `confusion_matrices.csv`,
  `reliability_bins.csv`, `fold_metadata.csv`, `roc_curves.png`,
  `pr_curves.png`, `reliability_diagrams.png`, `model_comparison_report.md`,
  `run_config.json`, and `checkpoints/`.

### Step 9.9 - Molecular representation benchmark (6 representations x 3 families)
- **Purpose:** Evaluate whether alternative molecular representations improve
  DILI prediction over the incumbent RDKit Path fingerprint across random,
  scaffold, and cluster generalization on the development cohort (`n = 628`).
- **Representations (`data/processed/step99/features/`, dev-only from `smiles_model`):**
  1. `rdkit_path`: 2,048-bit RDKit Path FP (`GetRDKitFPGenerator`, `minPath=1, maxPath=7, numBitsPerFeature=2, countSimulation=False`); byte-identical SHA-256 (`5e002c88...`) to `features_rdkit_path.csv`.
  2. `ecfp4`: 2,048-bit Morgan FP (`radius=2, chirality=False`).
  3. `ecfp6`: 2,048-bit Morgan FP (`radius=3, chirality=False`); byte-identical SHA-256 (`e44f06aa...`) to `features_ecfp6.csv`.
  4. `maccs`: 167-bit RDKit MACCS keys (`GenMACCSKeys`; bit 0 always 0).
  5. `descriptors`: 217 RDKit molecular descriptors (`Descriptors.CalcMolDescriptors`; 0 raw NaNs/infs/failures across 628 dev drugs).
  6. `ecfp4_desc`: Concatenated `ecfp4` (2,048 bits) + `descriptors` (217 cols) = 2,265 cols.
- **Preprocessing & Models:**
  - Fold-local `RepresentationPreprocessor`: median imputation on descriptor columns
    only + `TrainFitColumnSelector` fitted strictly inside training folds (binary
    FP bits remain unscaled and untouched).
  - Three prioritized families (2 configs each = 6 configs/rep): `lgbm` (`LGBM_0`
    exact `LGBM_PARAMS`, `LGBM_1` depth=4/leaves=15/300 trees/colsample=0.4/L2=10),
    `rf` (`RF_0` unweighted sqrt, `RF_1` balanced sqrt), and `et` (`ET_0` unweighted
    sqrt, `ET_1` balanced sqrt).
  - Pure `argmax(mean_inner_fold_auroc)` within-family selection (tie-break lowest
    `config_index`) + leakage-safe Platt calibration on inner OOF probs (`eps=1e-6`).
  - Runtime parallelism note: initial run (`task-981`) hit `sklearn/utils/parallel.py`
    warning overhead on continuous descriptors (`n_jobs=-1`); resumed cleanly with
    `runtime_fit_override` (`rf/et n_jobs=1, lgbm n_jobs=4`) for zero-warning execution.
- **Execution & Testing:**
  - `13,500 / 13,500` inner fits + `1,350 / 1,350` outer refits + `1,350 / 1,350`
    converged Platt fits (`0` failed fits); resumed run elapsed `1,542.4` s (`resumed_folds = 2` in resumed phase after `357` prior checkpoints).
  - `tests/test_step99.py`: `10 passed` (`-W error`). Full suite: `538 passed` (`-W error`).
- **Key Results (Platt-calibrated OOF AUROC, mean +/- SD across 5 seeds 42-46):**
  - **Best overall representation x family (`ecfp4_desc + et`):**
    - `cv_random`: `0.7710 +/- 0.0073` (AUPRC `0.8461`, Brier `0.1761`, ECE `0.0425`, MCC `0.4146`); vs 9.6.5 Path+LGBM `+0.0363` (`5/5` seeds); vs 9.8 Path+ET `+0.0211` (`5/5` seeds).
    - `cv_scaffold`: `0.7458 +/- 0.0088` (AUPRC `0.8255`, Brier `0.1845`, ECE `0.0343`, MCC `0.3501`); vs 9.6.5 Path+LGBM `+0.0336` (`5/5` seeds); vs 9.8 Path+ET `+0.0248` (`5/5` seeds).
    - `cv_cluster`: `0.6915 +/- 0.0124` (AUPRC `0.7753`, Brier `0.2008`, ECE `0.0419`, MCC `0.2987`); vs 9.6.5 Path+LGBM `+0.0190` (`5/5` seeds); vs 9.8 Path+ET `+0.0145` (`4/5` seeds).
  - Strong representation x model interaction: `lgbm` degraded on sparse `ecfp4`/`ecfp6`/`descriptors` (`0.6007-0.6231` cluster), whereas `et` gained substantially from combining `ecfp4 + descriptors` across all three split schemes.
  - Development benchmark only (no statistical significance claimed from 5 seeds;
    not an external validation or clinical DILI risk validation; locked-test and
    temporal-holdout sets remain untouched).
- **Artifacts (`data/processed/step99/`):**
  `features/`, `predictions_representation_benchmark.csv`, `inner_config_scores.csv`,
  `metrics_by_rep_model.csv`, `metrics_seedagg.csv`, `baseline_comparison.csv`,
  `selection_frequency.csv`, `confusion_matrices.csv`, `reliability_bins.csv`,
  `fold_metadata.csv`, `roc_curves.png`, `pr_curves.png`, `reliability_diagrams.png`,
  `representation_benchmark_report.md`, `run_config.json`, and `checkpoints/`.

### Step 9.10 - Selection-aware validation, threshold optimization & robustness
- **Purpose:** Evaluate the full 36-pipeline selection procedure (6 representations
  x 3 families x 2 configs) without outer-validation leakage, optimize screening
  thresholds for 90% sensitivity using cross-fitted Platt probabilities, and
  quantify errors, applicability domain, uncertainty, and calibration on the
  development cohort (`n = 628`).
- **Selection & Reuse Accounting:**
  - Validated and reused `13,500` candidate inner-fold fits from Step 9.9
    (`step99/inner_config_scores.csv`, SHA-256 and package-version checked).
  - Global winner per outer fold chosen purely by `argmax(mean_inner_fold_auroc)`
    across all 36 candidates (tie-break lowest `rep_rank, family_rank, config_index`).
  - Newly executed `375` selected inner OOF fits + `75` independent outer refits
    (`450` model fits, `0` failed) + `375` cross-fitted Platt + `75/75` converged
    final Platt fits (`448.1` s elapsed, `runtime_fit_override` `rf/et n_jobs=1, lgbm n_jobs=4`).
  - `ecfp4_desc + et` (`ET_0`/`ET_1`) selected most often: `16/25` (64%) `cv_random`,
    `17/25` (68%) `cv_scaffold`, `15/25` (60%) `cv_cluster`.
- **Selection-Aware Results (Platt OOF, mean +/- SD across 5 seeds 42-46):**
  - `cv_random`: AUROC `0.7553 +/- 0.0128`, AUPRC `0.8376 +/- 0.0102`, Brier `0.1814`, ECE `0.0427`;
    - `@0.50`: Sens `0.8936 +/- 0.0153`, Spec `0.4382 +/- 0.0172`, MCC `0.3808`.
    - `@T90%` (inner thr `0.492`): Sens `0.9000 +/- 0.0113`, Spec `0.4236 +/- 0.0168`, MCC `0.3770`.
  - `cv_scaffold`: AUROC `0.7333 +/- 0.0094`, AUPRC `0.8167 +/- 0.0060`, Brier `0.1885`, ECE `0.0301`;
    - `@0.50`: Sens `0.9025 +/- 0.0061`, Spec `0.3745 +/- 0.0229`, MCC `0.3337`.
    - `@T90%` (inner thr `0.495`): Sens `0.9074 +/- 0.0063`, Spec `0.3736 +/- 0.0264`, MCC `0.3409`.
  - `cv_cluster`: AUROC `0.6720 +/- 0.0153`, AUPRC `0.7663 +/- 0.0189`, Brier `0.2058`, ECE `0.0503`;
    - `@0.50`: Sens `0.9059 +/- 0.0230`, Spec `0.3191 +/- 0.0202`, MCC `0.2849`.
    - `@T90%` (inner thr `0.502`): Sens `0.8985 +/- 0.0264`, Spec `0.3182 +/- 0.0320`, MCC `0.2719`.
  - Trade-off targets (`85%, 90%, 95%, 98%`) tracked monotonically (`T85%` spec `0.511/0.443/0.396`, `T95%` spec `0.318/0.286/0.227`, `T98%` spec `0.226/0.195/0.146`).
- **Robustness, AD & Error Findings:**
  - Selection-aware AUROC is ~`0.012-0.019` below Step 9.9's post-hoc `ecfp4_desc + et`
    because ~32-40% of folds select alternative pipelines from fold-level inner variance.
  - Errors concentrate in `diagnostic_agent=True` (`10` drugs: `76-90%` error),
    `is_new_v2=True` (`94` drugs: `53-57%` error), and `cluster_singleton` (`304` drugs: `33-34%` error).
  - Applicability domain (training-only ECFP4 Tanimoto): error drops monotonically
    with similarity in random/scaffold (`38.4%` at `<0.25` to `14.7%/11.1%` at `>=0.60`);
    cross-seed probability SD (`Q4` vs `Q1`) tracks higher error across all schemes
    (`37.6%` vs `19.1%` random; `41.9%` vs `19.0%` scaffold; `36.6%` vs `23.7%` cluster).
  - Development-cohort validation only (not external or clinical validation;
    no patient-level DILI claims; locked-test and temporal-holdout untouched).
- **Testing:** `tests/test_step910.py` `9 passed` (`-W error`); full suite `547 passed` (`-W error`).
- **Artifacts (`data/processed/step910/`):**
  `selected_pipelines.csv`, `selection_frequency.csv`, `inner_oof_predictions.csv`,
  `predictions_outer.csv`, `fold_metrics.csv`, `seed_metrics.csv`, `metrics_seedagg.csv`,
  `threshold_tradeoff_summary.csv`, `error_analysis_compounds.csv`,
  `error_analysis_summary.csv`, `applicability_domain_summary.csv`,
  `uncertainty_summary.csv`, `calibration_diagnostics.csv`, `reliability_bins.csv`,
  `reliability_diagrams.png`, `threshold_tradeoff.png`, `ad_uncertainty.png`,
  `step910_report.md`, `run_config.json`, and `checkpoints/`.

### Step 9.11 - Protocol freeze, final development model & locked-test evaluation
- **Purpose:** Freeze the final modelling and evaluation protocol using development data only (`n = 628`), fit and serialize the final development model/calibrator/thresholds, and perform one independent evaluation on the locked test (`n = 156`) while keeping temporal/new-drug holdout (`n = 123`) and ambiguous drugs (`n = 306`) untouched.
- **Phase 1 (Protocol Freeze, dev-only):**
  - Selected `ecfp4_desc + et (ET_0)` across all 36 candidates via highest grand mean inner-fold AUROC across all 75 dev outer folds (`0.724639 ± 0.036881`; also #1 in each scheme: `cv_random=0.759905`, `cv_scaffold=0.727918`, `cv_cluster=0.686094`).
  - Documented 4-layer prediction provenance and froze `data/processed/step911/frozen_protocol.json` (SHA-256 `e2ed338cb3c687e15315573953912572807258d76810329353a031dea4c7312e`) prior to any locked-test access.
- **Phase 2 (Final Dev Model, Calibration & Thresholds on `n = 628`):**
  - Generated 628 unbiased OOF raw scores via 5-fold `g_lock` `StratifiedGroupKFold(seed=42)` (`dev_oof_auroc_raw=0.6916`, `crossfit_platt=0.6880`, `Brier=0.2009`).
  - Froze primary `T90%` threshold `0.5012` (dev OOF Sens `0.9020`, Spec `0.3045`) and training-only ECFP4 Tanimoto AD cutoff (`p10=0.2321`).
  - Fitted final Platt calibrator (`coef=1.1619`, `intercept=-0.1636`, `converged=True`) on all 628 OOF scores and final `RepresentationPreprocessor + ET_0` (`2,265 -> 2,166` features) on all 628 dev drugs (`final_dev_model.joblib`, SHA-256 `832f67e3...`).
- **Phase 3 (Single Independent Locked-Test Evaluation, `n = 156`: 101 pos, 55 neg):**
  - **Discrimination & calibration (2,000-replicate stratified bootstrap 95% CIs):**
    - `AUROC = 0.6895` (`[0.6041, 0.7753]`), `AUPRC = 0.7953` (`[0.7344, 0.8579]`)
    - `Brier = 0.2063` (`[0.1831, 0.2289]`), `LogLoss = 0.6026` (`[0.5458, 0.6581]`), `ECE (10 bins) = 0.0646` (`[0.0575, 0.1448]`), `slope = 0.8529`, `intercept = -0.0941`.
  - **Operating points (frozen dev thresholds):**
    - `@T90% (0.5012)` & `@0.5000`: `TP=95, FP=39, TN=16, FN=6`; `Sens=0.9406`, `Spec=0.2909`, `Prec=0.7090`, `F1=0.8085`, `MCC=0.3178`, `BalAcc=0.6158`, `Acc=0.7115`.
    - `@T85% (0.5621)`: `Sens=0.8713`, `Spec=0.3455`, `MCC=0.2564`; `@T95% (0.4308)`: `Sens=0.9703`, `Spec=0.2000`; `@T98% (0.3569)`: `Sens=0.9802`, `Spec=0.0727`.
  - **AD & Subgroup findings:** `in_ad_p10_true` (`n=128`, 82.1%): `AUROC=0.7027`; `in_ad_p10_false` (`n=28`, 17.9%): `AUROC=0.6438`. Subgroup split: `is_new_v2=False` (`n=127`) `AUROC=0.7510` (`err@T90%=0.2283`) vs `is_new_v2=True` (`n=29`) `AUROC=0.4706` (`err@T90%=0.5517`).
- **Testing:** `tests/test_step911.py` `8 passed` (`-W error`).
- **Artifacts (`data/processed/step911/`):**
  `frozen_protocol.json`, `frozen_protocol.md`, `frozen_protocol_manifest_sha256.txt`,
  `candidate_ranking_dev.csv`, `dev_oof_calibration_predictions.csv`,
  `final_dev_model.joblib`, `final_model_bundle_sha256.txt`, `final_model_metadata.json`,
  `locked_test_predictions.csv`, `locked_test_metrics.csv`, `locked_test_operating_points.csv`,
  `locked_test_reliability_bins.csv`, `locked_test_ad_summary.csv`,
  `locked_test_subgroup_errors.csv`, `step911_diagnostics.png`, `step911_report.md`, `run_config.json`.

### Step 9.12 - Independent temporal/new-drug evaluation & complete research history
- **Purpose:** Evaluate the frozen `ecfp4_desc + et (ET_0)` architecture on the `temporal_test` new-drug holdout (`n = 123`, `is_new_v2=True`) without training leakage, and consolidate the complete Steps 0–9.12 methodology and results in `docs/COMPLETE_TRAINING_AND_TESTING_HISTORY.md`.
- **Protocol Correction & Freeze:** Because `94` of `123` `temporal_test` drugs belonged to Step 9.11's `628`-drug `dev` set (`29` belonged to `locked_test`), Step 9.11 weights were NOT reused. Froze `data/processed/step912/frozen_temporal_protocol.json` (SHA-256 `da8fa1dd...`) and retrained strictly on `temporal_train` (`n = 661`, `464` pos / `197` neg, `70.20%` pos) using `cv_temporal_s42` 5-fold `g_lock` OOF (`AUROC raw 0.7470`, `crossfit_platt 0.7409`, `thr_s90 = 0.5471`, `ad_cutoff_p10 = 0.2449`, `2,149` features).
- **Temporal-Holdout Results (`n = 123`: 45 pos, 78 neg, `36.59%` pos):**
  - `AUROC = 0.6214` (`[0.5197, 0.7143]`), `AUPRC = 0.4775` (`[0.3907, 0.6075]`), `Brier = 0.3603`, `LogLoss = 0.9889`, `ECE = 0.3669`, `slope = 0.5652`, `intercept = -1.2407`.
  - `@T90% (0.5471)`: `TP=42, FP=64, TN=14, FN=3`; `Sens = 0.9333`, `Spec = 0.1795`, `Prec = 0.3962`, `F1 = 0.5563`, `MCC = 0.1575`, `BalAcc = 0.5564`, `Acc = 0.4553`.
  - **AD & Subgroup summary:** `in_ad_p10_true` (`n=83`, 67.5%): `AUROC=0.5952`; `in_ad_p10_false` (`n=40`, 32.5%): `AUROC=0.6775`. Disclosed `29` drugs overlapping Step 9.11 `locked_test` (`AUROC=0.6471`) vs `94` (`AUROC=0.6130`).
- **Testing & History:** `tests/test_step912.py` `5 passed` (`-W error`). Full historical synthesis written to `docs/COMPLETE_TRAINING_AND_TESTING_HISTORY.md`.

### Step 10 - Class-imbalance & resampling benchmark (`temporal_train` only)
- **Purpose:** Determine whether class weighting or fold-local resampling improves class discrimination or sensitivity/specificity balance on `temporal_train` (`n = 661`, `464` pos / `197` neg) without touching `temporal_test` (`n = 123`) or `ambiguous` (`n = 306`).
- **Design:** `5` candidates (`A_baseline`, `B_balanced`, `C_balanced_subsample`, `D_undersample`, `E_oversample`) × `5` frozen `cv_temporal_s42..s46` (`g_lock`) seeds × `5` outer × `5` inner folds (`750` `ET_0` fits, `100%` converged Platt fits). Note: `C_balanced_subsample` is identical to `B_balanced` because `ET_0` uses `bootstrap=False`.
- **Results (5-seed calibrated outer OOF, mean ± SD):**
  - `A_baseline`: `AUROC = 0.7583 ± 0.0084`, `AUPRC = 0.8620 ± 0.0110`, `Brier = 0.1711`, `ECE = 0.0434`, `Sens@0.50 = 0.9259`, `Spec@0.50 = 0.3381`, `MCC@0.50 = 0.3356` (`@T90%`: Sens `0.8987`, Spec `0.4102`, MCC `0.3578`).
  - `B_balanced` / `C_balanced_subsample`: `AUROC = 0.7540 ± 0.0091` (`-0.0043`, `0/5` seeds improved), `AUPRC = 0.8584`, `Brier = 0.1724`, `Spec@0.50 = 0.3452` (`+0.0071`, `4/5` seeds), `MCC@0.50 = 0.3346` (`-0.0010`, `2/5` seeds).
  - `D_undersample`: `AUROC = 0.7406 ± 0.0106` (`-0.0177`, `0/5` seeds), `MCC@0.50 = 0.2937` (`-0.0419`, `0/5` seeds).
  - `E_oversample`: `AUROC = 0.7526 ± 0.0091` (`-0.0058`, `1/5` seeds), `MCC@0.50 = 0.3315` (`-0.0041`, `1/5` seeds).
- **Conclusion:** Class weighting and random resampling did not reliably improve over `A_baseline`; unweighted `ET_0` remains preferred.
- **Testing & Artifacts (`data/processed/step10/`):** `tests/test_step10.py` `6 passed` (`-W error`). Added Step 10 to `docs/COMPLETE_TRAINING_AND_TESTING_HISTORY.md`.

### Data integrity
- splits.csv SHA-256 unchanged (24b3b071...). All feature matrices,
  parents_final.csv, and prior step outputs (Steps 9.4-9.12) verified unchanged.
- Temporal test (`n = 123`) and ambiguous drugs (`n = 306`) were never accessed in Step 10.

### Next (pending approval)
- Stopped after Step 10 as instructed; awaiting explicit authorization before any further stage.
