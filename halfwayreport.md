# DILI Project — Halfway Engineering Report

**Date generated**: 2026-11-29  
**Author**: Lead engineer analysis (automated deep read of all source files)  
**Status**: Data preparation complete (Steps 0–6). Feature engineering and modelling not yet started.

---

## 1. Project Goal

Build a binary classifier to predict **Drug-Induced Liver Injury (DILI) concern** for a drug from its chemical structure alone. Input = canonical SMILES of a drug's parent molecule. Output = positive (DILI concern) or negative (no concern).

This is **Objective 1** in the project roadmap: a drug-level structure-based model, not a patient-level or dose-level model.

---

## 2. Technology Stack

| Component | Version |
|---|---|
| Python | 3.12.10 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| rdkit | 2026.9.1 |
| lightgbm | 4.7.0 |
| shap | 0.54.1 |
| requests | 2.34.2 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |
| jupyter | 1.1.1 |

Dependencies declared in `requirements.txt` (unpinned) and locked in `requirements.lock.txt` (fully pinned, ~80 packages).

---

## 3. Repository Layout

```
d:\projects\DILI\
├── AGENTS.md                     Project rules (this file governs all execution)
├── PLAN.md                       Pre-registered success criteria, splits, temporal holdout
├── DECISIONS.md                  Dated log of every label/split/scope decision
├── README.md                     Minimal (project title only)
├── requirements.txt              10 top-level packages (unpinned)
├── requirements.lock.txt         Fully pinned environment (~80 packages)
│
├── data/
│   ├── raw/                      Immutable source files (never edited)
│   │   ├── README.md             Download dates, URLs, SHA-256 hashes, sheet details
│   │   ├── Drug Induced Liver Injury Rank (DILIrank 2.0) Dataset  FDA.xlsx
│   │   └── DILIst Supplementary Table.xlsx
│   │
│   ├── processed/                All pipeline outputs (38 CSV + 1 TXT)
│   │   ├── labels.csv            982 rows — binary labels
│   │   ├── ambiguous_drugs.csv   354 rows — excluded from train/test
│   │   ├── name_review.csv       1,336 rows — pre-fetch name flags
│   │   ├── aliases.csv           13 rows — manual CID overrides
│   │   ├── parent_overrides.csv  2 rows — manual fragment overrides
│   │   ├── structures_raw.csv    1,336 rows — raw PubChem lookup results
│   │   ├── pubchem_failures.csv  ~109 rows — drugs not found
│   │   ├── structures_resolved.csv  1,336 rows — alias-corrected + scoped
│   │   ├── scope_exclusions.csv  169 rows — excluded drugs with reasons
│   │   ├── inscope_names.txt     1,167 drug names — one per line
│   │   ├── parents_candidate.csv 1,167 rows — standardized parents (pre-cutoff)
│   │   ├── parents_final.csv     1,094 rows — FINAL MODELLING DATASET
│   │   ├── review6_heavy_dropped.csv   55 rows dropped by MW > 1000
│   │   ├── review6_collapsed.csv       18 collapsed duplicate rows
│   │   └── review_*.csv / review5*.csv  ~20 audit files for each review topic
│   │
│   └── cache/
│       ├── pubchem/              2,584 JSON (hash-keyed, 1 per unique query)
│       ├── pubchem_multi/        58 JSON (CID lookups for multi-match drugs)
│       ├── pubchem_alias/        14 JSON (CID lookups for alias overrides)
│       ├── pubchem_candidates/   7 JSON (alternative query lookups)
│       └── pubchem_pilot/        22 JSON (pilot run responses)
│
├── src/                          14 Python scripts (numbered by pipeline step)
├── tests/                        4 test files, 26 tests — all passing
├── notebooks/                    Empty (.gitkeep only)
└── reports/
    └── env_check.txt             Package versions + RDKit smoke test output
```

---

## 4. Raw Data

### DILIrank 2.0 (`data/raw/Drug Induced Liver Injury Rank (DILIrank 2.0) Dataset  FDA.xlsx`)

- **Downloaded**: 2026-11-01 from FDA LTKB  
- **SHA-256**: `1CA1352FF727AF68E68E250EAE2ED775BCA8492335140AC0AFD2233248694993` (verified in `01_labels.py`)  
- **Sheet used**: `version 2` only (row 1 is a title banner; skip it, row 2 holds headers)  
- **Data rows**: 1,336 across 6 columns: `LTKBID, CompoundName, SeverityClass, LabelSection, vDILI-Concern, Comment`

**Label distribution (after case normalization)**:

| Class | Count |
|---|---|
| vMost-DILI-concern | 217 |
| vLess-DILI-concern | 351 |
| vNo-DILI-concern | 414 |
| Ambiguous-DILI-concern | 354 |
| **Total** | **1,336** |

**Temporal flag**: `Comment == "New"` = 300 drugs added in v2 (169 labeled: 49 pos, 120 neg; 131 ambiguous).

### DILIst (`data/raw/DILIst Supplementary Table.xlsx`)

- **Downloaded**: 2026-11-01  
- **SHA-256**: `4331EE9D16AE7641488161E4DC2C603C29E06BAA8667DD16E7F3D635366E7E5E`  
- **Data rows**: 1,279 (768 positive, 511 negative) on sheet `DILIst`  
- **Status**: Not yet used. Reserved as external validation check only. Must have all DILIrank 2.0 drugs removed by InChIKey connectivity block before any use.

---

## 5. Pipeline — Script-by-Script Analysis

### `src/00_env_check.py` — Environment Verification ✅

**What it does**: Verifies Python version, all 10 required packages are installed, and RDKit works correctly.  
**Key functions**: `run_env_check()`, `main()`  
**Reads**: `requirements.txt`  
**Writes**: `reports/env_check.txt`

RDKit smoke test: parses aspirin (`CC(=O)Oc1ccccc1C(=O)O`), computes Morgan FP (radius=2, 2048 bits), MW, and LogP. Output confirmed: 24 bits on, MW = 180.159, LogP = 1.3101. The same Morgan FP generator setup (radius=2, 2048 bits) is what will be used for feature computation in Step 7.

---

### `src/01_labels.py` — Label Extraction ✅

**What it does**: Parses DILIrank 2.0 without openpyxl (uses `zipfile` + `xml.etree` from stdlib), verifies the SHA-256 hash, normalizes label class names, enforces exact expected counts, writes two output files.

**Why no openpyxl?** The script implements a custom xlsx parser (reading `xl/sharedStrings.xml`, `xl/workbook.xml`, `xl/_rels/workbook.xml.rels`, and the target sheet XML) to avoid a dependency that wasn't originally in the stack. This is functional but verbose — the xlsx parser is ~60 lines of XML traversal code.

**Key functions**: `compute_sha256()`, `parse_xlsx_sheet()`, `main()`  
**Reads**: `data/raw/DILIrank 2.0 xlsx`  
**Writes**:
- `data/processed/labels.csv` — 982 rows (568 positive label=1, 414 negative label=0)
- `data/processed/ambiguous_drugs.csv` — 354 rows (label column is blank/empty string)

**Label encoding rule**: vMost-DILI-concern + vLess-DILI-concern → 1 (positive); vNo-DILI-concern → 0 (negative).

**Temporal flag**: `is_new_v2 = (comment == "New")` — boolean column added to both output files.

**Gate checks enforced (all pass)**:
- SHA-256 exact match
- Exactly 217 vmost + 351 vless + 414 vno + 354 ambiguous = 1,336 rows
- Zero duplicate CompoundName (case-insensitive) or LTKBID
- 169 "New" labeled drugs (49 pos, 120 neg), 813 "Older" labeled drugs (519 pos, 294 neg)

---

### `src/02_name_review.py` — Name Screening ✅

**What it does**: Screens all 1,336 drug names for 7 boolean quality flags before any API calls. Creates a template aliases.csv.

**Key functions**: `flag_drug_names()`, `main()`  
**Reads**: `data/processed/labels.csv`, `data/processed/ambiguous_drugs.csv`  
**Writes**:
- `data/processed/name_review.csv` — 1,336 rows with flag columns
- `data/processed/aliases.csv` — empty 3-column template initially (later manually expanded to 4 columns with 13 entries)

**Flags computed**:

| Flag | Pattern | Purpose |
|---|---|---|
| `combination` | `/`, ` and `, ` with `, ` + `, `,` | Multi-drug entries |
| `has_parentheses` | `(`, `)` | Salt form names, complex names |
| `has_digits` | `\d` | Isotope names, numbered forms |
| `non_ascii` | `ord > 127` | Unicode characters |
| `extra_whitespace` | Leading/trailing/double | Formatting issues |
| `salt_or_hydrate` | Regex on 18 salt words | Needs salt stripping |
| `likely_biologic` | Suffix regex: mab/cept/tide/ase/kin | Probably not on PubChem |

---

### `src/02b_pubchem_pilot.py` — PubChem API Pilot ✅

**What it does**: Read-only pilot of the PubChem PUG REST API for 11 representative drugs. Demonstrates rate limiting (≤3 req/s), retry with exponential backoff on 429/5xx, disk caching, 404 handling, multi-CID awareness, isotope bracket handling, URL-encoding of commas, and salt SMILES (`.` separator).

**Key functions**: `safe_filename()`, `get_with_backoff()`, `lookup_name()`, `main()`  
**Reads**: Nothing from processed/  
**Writes**: `data/cache/pubchem_pilot/*.json` (22 files)

**Key findings from the pilot**:
- Abacavir sulfate returns a SMILES with `.` (multi-fragment salt form; abacavir free-base gets single fragment)
- Florbetaben f-18 SMILES contains `[18F]`; ConnectivitySMILES has plain `F` (isotope-stripped)
- Abatacept returns HTTP 404 as expected (biologic)
- Estrogens, conjugated — the comma must be URL-encoded; PubChem returns a single component

---

### `src/03_fetch_structures.py` — Full PubChem Lookup ✅

**What it does**: Looks up all 1,336 drugs on PubChem using a 4-stage fallback cascade: alias → exact name → isotope-stripped name → salt-stripped name. Rate-limits to ≤3 requests/sec with exponential backoff on 429/5xx. Caches every response as JSON.

**Key functions**: `strip_isotope()`, `strip_salt()`, `get_cache_paths()`, `get_with_backoff()`, `query_pubchem()`, `resolve_drug()`, `main()`  
**CLI**: `--limit N` for partial runs  
**Reads**: `data/processed/name_review.csv`, `data/processed/aliases.csv`  
**Writes**:
- `data/processed/structures_raw.csv` — 1,336 rows, 20+ columns
- `data/processed/pubchem_failures.csv` — ~109 not-found drugs
- `data/cache/pubchem/*.json` — 2,584 files (hash-keyed by query string; one `_cids.json` + one `_props.json` per query)

**Cache key design**: `sha256(query_string)[:10]` appended to a slugified form of the query. This guarantees uniqueness even for queries that produce the same slug.

**Two-step lookup per drug**:
1. `/compound/name/{encoded}/cids/JSON` → get all CIDs
2. `/compound/name/{encoded}/property/{PROPS}/JSON` → get properties for best match

**Properties fetched**: `CanonicalSMILES, ConnectivitySMILES, IsomericSMILES, InChIKey, MolecularFormula, MolecularWeight, Title`

**`needs_manual_review` flag raised if**: multi-match (>1 CID), non-exact method, combination/biologic/digits flags, MW > 1000, not_found.

**Result breakdown**:

| Match method | Approx count |
|---|---|
| exact | ~1,215 |
| salt_stripped | 4 |
| isotope_stripped | several |
| alias | 13 (after aliases.csv populated) |
| not_found | ~109 |

---

### `src/03b_review_structures.py` — Structures Audit ✅

**What it does**: Generates 5 audit CSV files from `structures_raw.csv` without modifying any data. Provides human-readable review of potential quality issues.

**Key functions**: `clean_name_for_compare()`, `main()`  
**Reads**: `data/processed/structures_raw.csv`, `data/processed/name_review.csv`  
**Writes** (all to `data/processed/`):
- `review_random20.csv` — 20 randomly sampled exact-match drugs for spot-check
- `review_multimatch.csv` — 7 drugs with multiple CIDs
- `review_title_mismatch.csv` — drugs where PubChem title vs. drug name similarity < 0.6 (after salt stripping)
- `review_heavy.csv` — drugs with MW > 1000; includes MW histogram
- `review_not_found.csv` — 109 not-found drugs

**Additional statistics printed**:
- Fraction of SMILES containing `.` (multi-fragment/salts)
- Fraction containing isotope brackets `[18F]`, `[11C]`, etc.

---

### `src/03c_resolution_review.py` — Deep Resolution Investigation ✅

**What it does**: 8 focused investigation topics on the raw structures, using RDKit for chemistry analysis. Fetches additional PubChem data for multi-match and candidate drugs (cached). The main script that drove all scoping decisions.

**Key functions**: `run_title_mismatch_full()`, `run_multimatch_candidates()`, `run_salt_stripped_four()`, `run_metals_and_inorganics()`, `run_radiotracers()`, `run_target_drugs()`, `run_heavy_non_peptide()`, `run_fixable_candidates()`, `main()`

**Reads**: `data/processed/structures_raw.csv`, `data/processed/name_review.csv`  
**Cache**: `data/cache/pubchem_multi/` (58 JSON), `data/cache/pubchem_candidates/` (7 JSON)  
**Writes** (all to `data/processed/`):
- `review_title_mismatch_full.csv` — all 55 drugs with title/name ratio < 0.6
- `review_multimatch_candidates.csv` — all candidate CIDs for 7 multi-match drugs
- `review_salt_stripped_four.csv` — the 4 salt-stripped rescues
- `review_metals_and_inorganics.csv` — 27 drugs: inorganics (no carbon) + metal complexes
- `review_metal_counterions.csv` — drugs where metal appears as simple salt counterion only (Na, K, Ca, Mg, Li) → retained
- `review_radiotracers.csv` — 20 radiotracer drugs (isotope bracket in SMILES or isotope token in name)
- `review_target_drugs.csv` — verification of 7 benchmark drugs
- `review_heavy_non_peptide.csv` — drugs with MW > 1000, not biologic, found on PubChem
- `review_fixable_candidates.csv` — alternative query results for not-found names

**Metal detection logic**: Element symbol set comparison; `SALT_COUNTERION_METALS = {Na, K, Ca, Mg, Li}` are tolerated as counterions; all other metals (`Pt, Au, Fe, Gd, Cu, Co, Zn, As, Hg, Sb, Bi, Li, Mn, Ga, Tc, Lu, Ra, Rb, Yb, Ag, Al, Zr, Ba, Cr, Ni, Ti, V, Sn, Pb`) trigger exclusion. Carbon absence triggers inorganic exclusion.

**Key discoveries from this step** (which drove scope decisions):
- Verteporfin: not a single compound, it's a regioisomeric benzoporphyrin mixture → excluded
- Phentermine resin complex → map to phentermine CID 4771
- Ivermectin → map to 22,23-dihydroavermectin B1a CID 6321424 (≥90% of mixture)
- Pafuraidine is a misspelling of pafuramidine (CID 5480200) in the DILIrank source file
- 109 not-found drugs are predominantly biologics and oligonucleotides

---

### `src/03d_resolve_and_scope.py` — Resolution + Scope Assignment ✅

**What it does**: The main data-transformation step for the first half of the pipeline. Applies alias overrides to `structures_raw.csv`, re-fetches corrected CID properties, assigns `in_scope` and `exclusion_category` to every drug, flags diagnostic agents, and writes the resolved dataset.

**Key functions**: `get_with_backoff()`, `fetch_cid_properties()`, `main()`  
**Reads**: `structures_raw.csv`, `aliases.csv`, `review_radiotracers.csv`, `review_metals_and_inorganics.csv`  
**Cache**: `data/cache/pubchem_alias/` (14 JSON files, one per alias CID)  
**Writes**:
- `data/processed/structures_resolved.csv` — 1,336 rows, 25 columns
- `data/processed/scope_exclusions.csv` — 169 rows
- `data/processed/inscope_names.txt` — 1,167 drug names

**Alias overrides** (`aliases.csv`, 4 columns: `drug_name, query_name, cid_override, note`):

| Drug name in DILIrank | CID used | Reason |
|---|---|---|
| Ivermectin | 6321424 | Maps to 22,23-dihydroavermectin B1a (≥90% component) |
| Pafuraidine | 5480200 | Misspelling → pafuramidine |
| Tetracycline phosphate complex | 54675776 | Maps to tetracycline active moiety |
| Phentermine resin complex | 4771 | Maps to phentermine active moiety |
| Dextromethorphan polistirex | 5360696 | Maps to dextromethorphan (C18H25NO) |
| Polythiazide | 4870 | CAS 346-18-9 |
| Dolasetron mesylate | 3033817 | Specific salt form |
| + 6 others | various | Exact salt/stereoisomer selection |

**Scope exclusion categories and counts**:

| Category | Count |
|---|---|
| macromolecule_biologic_polymer | 116 |
| inorganic_or_metal_complex | 29 |
| diagnostic_radiotracer | 20 |
| mixture_no_single_structure | 4 |
| **Total excluded** | **169** |

**Scope precedence rules** (applied in this order):
1. `diagnostic_radiotracer` — isotope SMILES or isotope token in name (except Deutetrabenazine, which is a therapeutic deuterated drug, not a tracer)
2. `inorganic_or_metal_complex` — includes Sodium bicarbonate, Lanthanum carbonate (no C-H or C-C bonds)
3. `mixture_no_single_structure` — Verteporfin, Estrogens conjugated, Perflutren, Tetrabamate
4. `macromolecule_biologic_polymer` — 109 not-found biologics + explicit overrides (Epoetin alfa, Interferon alfa-2b, Colistimethate sodium, Urofollitropin, Eptifibatide, Pentagastrin, etc.)

**Diagnostic agent flag**: 16 drugs flagged with `diagnostic_agent = True` for sensitivity analysis (kept in-scope; e.g. Indocyanine green, Fluorescein sodium, Iothalamate meglumine, Regadenoson).

**Gate checks**: No duplicate ltkb_id in exclusions; all 7+1 target benchmark drugs confirmed in_scope = True.

**After Step 3d**: 1,167 drugs in scope, 998 labeled (598 pos, 400 neg approximately before Step 5 deduplication).

---

### `src/03e_print_summary.py` — Reporting Script ✅ ⚠️

**What it does**: Prints in-scope totals, full exclusion crosstab, aliases.csv contents, expanded safety-net keyword matches against in-scope names, and inscope_names.txt in 300-name chunks.  
**Reads**: `structures_resolved.csv`, `scope_exclusions.csv`, `aliases.csv`, `inscope_names.txt`  
**Writes**: Nothing  
⚠️ **Issue**: Has no `if __name__ == "__main__":` guard — executes at module import. Will break any test that imports it.

---

### `src/03g_second_safety_net.py` — Second Safety Check ✅ ⚠️

**What it does**: Second review of in-scope drugs for overlooked macromolecules. Prints in-scope names in 250-name chunks, then lists (a) in-scope drugs with MW 700–1000 and (b) in-scope drugs with ≥3 amide bonds on the largest fragment (potential overlooked peptides/macrocycles). Uses RDKit SMARTS `[CX3](=O)[NX3]` for amide detection.  
**Reads**: `structures_resolved.csv`, `inscope_names.txt`  
**Writes**: Nothing  
⚠️ **Issue**: Also executes at module level, no `__main__` guard.

---

### `src/03h_print_summary.py` — Dextromethorphan Alias Verification ✅ ⚠️

**What it does**: One-off verification script: prints before/after comparison of the Dextromethorphan polistirex alias change, the full exclusion crosstab, and final in-scope totals.  
**Reads**: `structures_raw.csv`, `structures_resolved.csv`, `scope_exclusions.csv`  
**Writes**: Nothing  
⚠️ **Issue**: Module-level execution, no `__main__` guard.

---

### `src/05_standardize.py` — Chemical Standardization ✅

**What it does**: Takes the 1,167 in-scope SMILES through a full RDKit standardization pipeline to extract a canonical parent molecule for each drug.

**Key functions**: `load_overrides()`, `standardize_molecule()`, `main()`  
**Reads**: `structures_resolved.csv` (in_scope == True), `parent_overrides.csv`  
**Writes**:
- `data/processed/parents_candidate.csv` — 1,167 rows
- 9 review files (see below)

**Standardization pipeline per drug**:
1. `rdMolStandardize.Cleanup(mol)` — normalize valences, remove stereo errors
2. `Chem.GetMolFrags()` — split into all fragments
3. Discard inorganic fragments (no carbon atoms) — keeps organic
4. `Uncharger.uncharge()` — neutralize each organic fragment
5. Deduplicate distinct fragments by canonical SMILES
6. Sort fragments descending by heavy-atom count
7. Apply parent override if `drug_name` is in `parent_overrides.csv` (match by formula)
8. Otherwise take the fragment with the most heavy atoms (ties flagged `parent_needs_review = True`)
9. Clear isotopes: `atom.SetIsotope(0)` for all atoms
10. Remove explicit hydrogens: `Chem.RemoveHs()` (removes deuterium brackets in drugs like Deutetrabenazine)
11. Tautomer canonicalization: `TautomerEnumerator.Canonicalize()`
12. Compute InChIKey → `parent_inchikey`; first 14 characters → `connectivity_key`

**Fragment flag rule**: if the second-largest fragment has > 1/1.5 the heavy atoms of the largest, `fragment_flag = True` (requires manual review, e.g. pyrvinium pamoate).

**Parent overrides** (`parent_overrides.csv`, 2 rows):

| Drug | Keep formula | Reason |
|---|---|---|
| Fosfomycin tromethamine | C3H7O4P | Fosfomycin is active moiety (tromethamine is excipient) |
| Methenamine hippurate | C6H12N4 | Methenamine is active moiety (hippurate is excipient) |

**Output columns in `parents_candidate.csv`**: `ltkb_id, drug_name, source, label, is_new_v2, diagnostic_agent, resolution, original_mol_weight, parse_ok, n_fragments_before, fragment_flag, frag1_smiles, frag1_heavy_atoms, frag2_smiles, frag2_heavy_atoms, parent_needs_review, parent_override_applied, parent_smiles_notaut, parent_smiles_taut, parent_smiles (= taut), parent_inchikey, connectivity_key, parent_formula, parent_mw, heavy_atoms, old_parent_smiles, old_connectivity_key, old_parent_formula, tautomer_changed, imidic_acid_formed`

**Review files written**:

| File | Content |
|---|---|
| `review5b_parent_changes.csv` | Drugs where new parent (heavy-atom rule) differs from old parent (LargestFragmentChooser) |
| `review5_fragment_flag.csv` | All fragment-flagged drugs |
| `review5_heavy_parents.csv` | Drugs with parent_mw > 1000 |
| `review5_parent_mw_900_1000.csv` | Drugs with parent_mw 900–1000 |
| `review5_duplicate_groups.csv` | All duplicate connectivity key groups |
| `review5_spot_checks.csv` | Key drugs (isoniazid, rifampin, etc.) spot-checked |
| `review5_dry_run_funnel.csv` | Predicted funnel counts (before Step 6 applies them) |
| `review5_parse_failures.csv` | Any SMILES that failed parsing |
| `review5_unusual_parents.csv` | Unusual parent structures flagged |

**Key findings from Step 5**:
- 0 parse failures across 1,167 in-scope SMILES
- 55 drugs have parent_mw > 1000 (to be dropped in Step 6)
- 1 conflict group: Amphetamine sulfate (label=1) vs Dextroamphetamine sulfate (label=0) share connectivity key `KWTSXDURSIMDCE`
- 6 mixed labeled+ambiguous duplicate groups
- 18 same-label duplicate groups (collapsible)
- Deutetrabenazine correctly resolves to same connectivity key as Tetrabenazine after isotope/H removal

---

### `src/06_apply_cutoffs.py` — Final Dataset Assembly ✅

**What it does**: Applies the 1000 Da molecular weight cutoff and resolves duplicate groups to produce the final modelling dataset.

**Reads**: `data/processed/parents_candidate.csv`, `data/processed/structures_resolved.csv`  
**Writes**:
- `data/processed/parents_final.csv` — **1,094 rows** (the final modelling dataset)
- `data/processed/review6_heavy_dropped.csv` — 55 rows dropped
- `data/processed/review6_collapsed.csv` — 18 collapsed rows

**Three types of duplicate groups (classified by label content)**:

| Group type | Count | Decision | Rows affected |
|---|---|---|---|
| Conflict (different labels) | 1 group | Keep both rows with their own labels | 2 rows kept as-is |
| Mixed labeled + ambiguous | 6 groups | Keep both rows | ~12 rows kept as-is |
| Same-label / all-ambiguous | 18 groups | Collapse to 1 representative | ~24 non-reps removed |

**Tie-breaking priority for same-label collapse** (descending preference):
1. `is_new_v2 == True` — prefer DILIrank 2.0 additions
2. `source == "dilirank"` — prefer primary source over DILIst
3. Shorter drug_name — proxy for base form vs. salt form
4. Lowest ltkb_id lexicographically — deterministic last resort

Collapsed-away drug names recorded in `collapsed_from` column (pipe-separated) on the representative row.

**Gate checks (all pass)**:
- No duplicate ltkb_id
- No null connectivity_key
- Labels only 0 or 1 (no relabelling)
- All rows were `in_scope == True` in structures_resolved.csv
- Label counts mathematically consistent: initial − heavy_dropped − collapsed = final

**Final dataset (`parents_final.csv`) composition**:

| Subset | Count |
|---|---|
| Total drugs | 1,094 |
| Labeled (pos + neg) | 787 |
| Positive (label = 1) | 511 |
| Negative (label = 0) | 276 |
| Ambiguous (label = NaN) | 307 |
| **Positive rate (labeled)** | **64.93%** |

**Notable columns added in Step 6**: `use_taut_smiles = True`, `step6_applied = True`, `collapsed_from`

---

## 6. Test Suite

**26 tests across 4 files. All passing. Run time ≈ 7.86 seconds.**

### `tests/test_env.py` (1 test)

| Test | What it checks |
|---|---|
| `test_aspirin_fingerprint_bits` | Morgan FP on aspirin returns 0 < on_bits < 2048 |

### `tests/test_labels.py` (3 tests)

| Test | What it checks |
|---|---|
| `test_labels_file_integrity` | 982/568/414 rows, labels strictly {0,1}, no duplicate names, is_new_v2 matches comment, temporal split counts (169/813) |
| `test_ambiguous_drugs_file_integrity` | 354 rows, all labels NaN, is_new_v2 present |
| `test_no_overlap_between_labeled_and_ambiguous` | No drug appears in both files |

### `tests/test_structures.py` (9 tests)

| Test | What it checks |
|---|---|
| `test_row_counts` | raw + resolved each = 1,336 rows; labeled=982, ambiguous=354 |
| `test_no_duplicate_ltkb_id` | No duplicates in raw or resolved |
| `test_preserved_labels` | 568 pos, 414 neg in labeled; ambiguous have null labels |
| `test_scope_exclusions_integrity` | No duplicate ltkb_id; all exclusion IDs in resolved; counts match |
| `test_target_drugs_in_scope` | 8 benchmark drugs are in_scope = True |
| `test_aliases_csv` | 4 columns, 13 rows, all cid_override integers, Dolasetron = 3033817 |
| `test_resolved_row_count_and_labels` | 1,336 rows, 568 pos, 414 neg |
| `test_biologics_excluded` | 11 biologics/inorganics/mixtures have in_scope = False |
| `test_dextromethorphan_polistirex_resolved` | in_scope = True, formula = C18H25NO |
| `test_diagnostic_agent_column` | Column exists, dtype is bool |

### `tests/test_parents.py` (13 tests)

| Test | What it checks |
|---|---|
| `test_standardize_key_targets_mw` | Abacavir, Atorvastatin, Methotrexate, Valproic acid MW within ±0.5 |
| `test_tafamidis_iothalamate_formulas` | Tafamidis meglumine = C14H7Cl2NO3; Iothalamate meglumine = C11H9I3N2O4 |
| `test_override_parent_formulas` | Fosfomycin = C3H7O4P; Methenamine = C6H12N4 |
| `test_dimenhydrinate_formula` | Dimenhydrinate parent = C17H21NO |
| `test_divalproex_parent_equals_valproic_acid` | Same parent SMILES |
| `test_deutetrabenazine_no_explicit_hs_and_matches_tetrabenazine` | No [H] in SMILES; same connectivity key |
| `test_tetrabamate_excluded` | in_scope = False |
| `test_parents_candidate_integrity` | 1,167 rows; no dup ltkb_id; labels match resolved |
| `test_parents_final_counts_and_integrity` | 1,094 rows; 511/276/307; no dup ltkb_id; no null connectivity_key |
| `test_parents_final_mw_cutoff` | No drug with parent_mw > 1000 |
| `test_conflict_group_both_retained` | Amphetamine sulfate (1) + Dextroamphetamine sulfate (0) both present, same connectivity key |
| `test_same_label_collapse_example` | Valproic acid retained; Divalproex sodium absent; collapsed_from records both |

---

## 7. Supporting Files

### `PLAN.md`

Pre-registers the entire modelling strategy. Key contents:

- **Label encoding**: positive = vMost + vLess; negative = vNo; ambiguous excluded
- **Success criteria** (locked before modelling):
  - 95% CI of scaffold-split AUROC clearly above 0.5
  - Beats a dummy classifier
  - Gap between random-split and scaffold-split AUROC is reported
  - AUPRC compared against the in-sample positive rate (~64.93%)
- **Split types**: stratified locked test set (15–20% of drugs), repeated stratified CV, repeated scaffold-group CV (multiple seeds), Butina cluster split
- **Temporal holdout**: retrain from scratch on 851 older labeled drugs; score 169 new drugs once at the end
- **Scope rules** (reproduced verbatim from DECISIONS.md entries)
- **Final confirmed counts**: parents_final.csv = 1,094 total, 787 labeled (511 pos, 276 neg), 307 ambiguous

### `DECISIONS.md`

Dated log of every consequential decision. Summary of entries:

| Date | Decision |
|---|---|
| 2026-11-01 | Use Python 3.12 (3.11 not installed) |
| 2026-11-01 | Temporal holdout defined: Comment == "New" drugs |
| 2026-11-01 | Scope rule: therapeutic small organics, MW ≤ 1000 Da (parent) |
| 2026-11-01 | Multi-match resolution rules; alias overrides for Ivermectin, Pafuraidine, etc. |
| 2026-11-01 | Metal complex/inorganic exclusion rules; Deutetrabenazine kept |
| 2026-11-01 | Step 5 fragment selection: largest organic fragment; 1.5× tie rule; 2 manual overrides |
| 2026-11-01 | Step 6: tautomer form adopted; 1000 Da cutoff; Amphetamine conflict kept as 2 rows; 6 mixed groups kept; 18 same-label groups collapsed |

---

## 8. Data Flow Diagram

```
data/raw/DILIrank 2.0.xlsx
         |
         v
   01_labels.py
         |
   labels.csv (982)         ambiguous_drugs.csv (354)
         |                           |
         +----------+----------------+
                    |
              02_name_review.py
                    |
              name_review.csv (1,336)
              aliases.csv (template → manually expanded to 13 rows)
                    |
         +----------+-----------+
         |                      |
   02b_pubchem_pilot.py    03_fetch_structures.py
   (pilot, no output)            |
                           structures_raw.csv (1,336)
                           pubchem_failures.csv (~109)
                                 |
                           03b_review_structures.py
                           (5 audit CSVs)
                                 |
                           03c_resolution_review.py
                           (9 investigation CSVs)
                           review_metals_and_inorganics.csv
                           review_radiotracers.csv
                                 |
                           03d_resolve_and_scope.py
                                 |
                    structures_resolved.csv (1,336, with in_scope)
                    scope_exclusions.csv (169)
                    inscope_names.txt (1,167)
                                 |
                    03e, 03g, 03h (reporting only, no data written)
                                 |
                           05_standardize.py
                                 |
                    parents_candidate.csv (1,167)
                    + 9 review files
                                 |
                           06_apply_cutoffs.py
                                 |
                    parents_final.csv (1,094) ← CURRENT END STATE
                    review6_heavy_dropped.csv (55)
                    review6_collapsed.csv (18)
```

---

## 9. Git History

```
4319f5a  Merge master into main
857a05d  Step 5 and Step 6: standardize chemical structures, extract parents, apply 1000 Da cutoff, and collapse duplicates
ff0a36e  Step 4: scope finalised
9146d4a  Initial commit
b09a918  Step 4.1-4.2: scope rule and review files
29e4a10  Step 3: structures raw
b78cb8f  Step 1: labels and temporal flag
d7fafb5  Step 0: setup
```

**Nothing committed since Step 6** — per AGENTS.md rule "do not commit until I say a step passed."

---

## 10. Issues and Gaps

### A. Missing steps — not yet written

The pipeline is complete through Step 6. Steps 7–N do not exist yet:

| Step | What it needs to do |
|---|---|
| **Step 7**: Feature computation | Compute Morgan fingerprints (radius 2, 2048 bits) + RDKit 2D descriptors from `parent_smiles`. Can be precomputed and stored. All scaling/selection must still happen inside CV folds only. |
| **Step 8**: Train/test split | Stratified locked test set (15–20% of 787 labeled drugs ≈ 118–157 drugs). Assign scaffold groups (Murcko), compute Butina clusters. Write a split-assignment column to the dataset. |
| **Step 9**: Model training + CV | LightGBM inside scikit-learn Pipeline with inside-fold StandardScaler. Repeated stratified CV + repeated scaffold-group CV + Butina cluster split. AUROC, AUPRC, MCC, balanced accuracy, Brier score. |
| **Step 10**: Locked test set evaluation | Run once. Report all 5 metrics with CIs. |
| **DILIst check** | Load DILIst, remove all DILIrank 2.0 drugs by connectivity key, use remainder as external validation. |
| **Temporal holdout** | Retrain on 851 older labeled drugs. Score 169 new drugs once. |
| **SHAP analysis** | Feature importance and direction interpretation. |
| **Notebooks** | `notebooks/` is empty. |

### B. Code quality issues

1. **Scripts `03e`, `03g`, `03h` execute at module level** — no `if __name__ == "__main__":` guard. They will run on import, which is a problem for pytest discovery and any import-based tooling. Should add guards.

2. **Step numbering gap** — scripts jump from `03x` to `05` to `06`. There is no `04_*.py`. The scope work was split across six `03x` scripts, but newcomers to the codebase will look for a `04_`. Could add a note or rename, but not a functional issue.

3. **Positive rate shift not reflected in PLAN.md success criteria** — Original labeled set = 57.8% positive (568/982). After scope and deduplication: `parents_final.csv` = **64.93%** positive among labeled drugs. PLAN.md still references "about 58%" in the AUPRC baseline sentence. This needs updating before modelling begins — AUPRC baseline is now ~0.65, not ~0.58. The class-imbalance picture is also different for the temporal holdout (new drugs: 49/(49+120) = 29% positive; older drugs: 466/(466+198) = 70% positive).

4. **`review_digits.csv` and `review_biologics.csv`** exist in `data/processed/` but are not generated by any script in `src/`. They appear to be manual outputs created outside the scripted pipeline. No provenance documented.

5. **`review5_parse_failures.csv` and `review5_unusual_parents.csv`** exist in `data/processed/` but their generation code is not visible in the main body of `05_standardize.py`. They may be from an earlier version of the script.

6. **`aliases.csv` schema evolved** — `02_name_review.py` creates a 3-column template (`drug_name, query_name, note`), but the actual `aliases.csv` in use has 4 columns (`drug_name, query_name, cid_override, note`). The `cid_override` column was added manually. The `02_name_review.py` output is therefore obsolete after first use. Not a bug, but the script's template output no longer matches what the pipeline expects.

7. **Amphetamine/Dextroamphetamine conflict in scaffold-group CV** — these two drugs share the same connectivity key and have opposite labels (1 and 0). When defining scaffold groups by Murcko scaffold in Step 8, they will fall into the same scaffold group, creating a known data leakage risk if the group is split across folds. This needs explicit handling — either keep the group intact (assign to only one fold), or document the decision.

### C. Data notes

- All 7 primary benchmark drugs remain in scope and in `parents_final.csv`. ✅
- 0 SMILES parse failures across 1,167 in-scope drugs. ✅
- The Pafuraidine misspelling in the DILIrank 2.0 source file is corrected via alias. If DILIrank is updated in a future version, the alias should be verified.
- 55 drugs dropped at the 1000 Da cutoff include some natural product macrocycles (temsirolimus, fidaxomicin) and peptide-like drugs. The decision to apply the cutoff mechanically with no exceptions is documented in DECISIONS.md.
- The `diagnostic_agent = True` flag on 16 drugs enables a sensitivity analysis (run model with and without these drugs). Currently not yet implemented.

---

## 11. What Is Ready vs. What Is Next

### Ready for immediate use
- `data/processed/parents_final.csv` — 1,094 rows with canonical parent SMILES, connectivity keys, MW, formula, label, is_new_v2, diagnostic_agent. All gate checks pass.
- Full PubChem cache — no API calls needed to re-run any existing step.
- 26 passing tests covering Steps 0–6.
- All scoping and deduplication decisions documented and reversible via audit files.

### Immediate next action
**Step 7: Feature computation** from `parents_final.csv.parent_smiles`:
- Morgan fingerprints: radius=2, 2048 bits (consistent with `00_env_check.py` smoke test setup)
- RDKit 2D descriptors: `Descriptors.CalcMolDescriptors()` (200 descriptors)
- Optionally: pharmacophore fingerprints, MACCS keys, graph-based features
- Output: `data/processed/features.csv` or `.parquet`, one row per ltkb_id, with label and split columns appended
- Note: scaling and feature selection must happen inside CV folds only, not globally here

### Decisions needed before Step 8
- Confirm the final positive rate (64.93%) is recorded in PLAN.md as the new AUPRC baseline
- Decide how to handle the Amphetamine/Dextroamphetamine conflict pair in scaffold-group CV
- Decide whether diagnostic agents (16 drugs) are included or excluded in the primary CV run
- Confirm locked test set size (15–20% of 787 = 118–157 drugs)

---

*End of halfway report. Generated by reading every file in the DILI project repository line by line.*
