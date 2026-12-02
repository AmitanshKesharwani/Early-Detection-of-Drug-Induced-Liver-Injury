# Complete Training, Validation, and Testing History — Drug-Induced Liver Injury (DILI) Structure-Based Prediction

**Project Objective:** Predict Drug-Induced Liver Injury (DILI) concern for a drug from its chemical structure alone (Objective 1 of the DILIrank 2.0 study).  
**Repository State:** Completed through **Step 9.12** (Independent Temporal / New-Drug Holdout Evaluation) on branch `main`.  
**Scope Disclaimer:** All metrics in this document reflect **retrospective, drug-level benchmark evaluation** on DILIrank 2.0 labels. They do **not** constitute prospective clinical validation, patient-level risk estimation, or clinical deployment readiness.

---

## Table of Contents

1. [Executive Overview & Cohort Architecture](#1-executive-overview--cohort-architecture)
2. [Chronological Stage-by-Stage History (Steps 0–8)](#2-chronological-stage-by-stage-history-steps-08)
   - [Step 0 — Environment Verification](#step-0--environment-verification)
   - [Step 1 — Label Extraction & Temporal Flagging](#step-1--label-extraction--temporal-flagging)
   - [Steps 2–4 — PubChem Lookup, Resolution & Scope Definition](#steps-24--pubchem-lookup-resolution--scope-definition)
   - [Step 5 — Chemical Standardization & Parent Extraction](#step-5--chemical-standardization--parent-extraction)
   - [Step 6 — Cutoffs, Label-Conflict Removal & Deduplication](#step-6--cutoffs-label-conflict-removal--deduplication)
   - [Step 7 — Label-Blind Molecular Feature Generation](#step-7--label-blind-molecular-feature-generation)
   - [Step 8 — Group Construction & Frozen Split Architecture](#step-8--group-construction--frozen-split-architecture)
3. [Chronological Modelling & Evaluation History (Steps 9.1–9.12)](#3-chronological-modelling--evaluation-history-steps-91912)
   - [Steps 9.1–9.4 — Leakage-Safe Pipeline & Fixed-Hyperparameter Baselines](#steps-9194--leakage-safe-pipeline--fixed-hyperparameter-baselines)
   - [Step 9.5 — Nested Hyperparameter Tuning on E3](#step-95--nested-hyperparameter-tuning-on-e3)
   - [Steps 9.6.2–9.6.5 — Expanded Fingerprints, E12 Diagnostics & Platt Calibration](#steps-962965--expanded-fingerprints-e12-diagnostics--platt-calibration)
   - [Step 9.7 — Nested Optimization of E12](#step-97--nested-optimization-of-e12)
   - [Step 9.8B — Controlled Model-Family Benchmark on E12](#step-98b--controlled-model-family-benchmark-on-e12)
   - [Step 9.9 — Molecular Representation Benchmark (6 Representations × 3 Families)](#step-99--molecular-representation-benchmark-6-representations--3-families)
   - [Step 9.10 — Selection-Aware Nested Validation, T90% Optimization & Robustness](#step-910--selection-aware-nested-validation-t90-optimization--robustness)
   - [Step 9.11 — Protocol Freeze, Final Development Model & Locked-Test Evaluation](#step-911--protocol-freeze-final-development-model--locked-test-evaluation)
   - [Step 9.12 — Independent Temporal / New-Drug Holdout Evaluation](#step-912--independent-temporal--new-drug-holdout-evaluation)
4. [Consolidated Quantitative Results](#4-consolidated-quantitative-results)
5. [Protected-Data & Leakage-Prevention Protocol](#5-protected-data--leakage-prevention-protocol)
6. [Decision History & Rejected Alternatives](#6-decision-history--rejected-alternatives)
7. [Final Scientific Interpretation & Limitations](#7-final-scientific-interpretation--limitations)

---

## 1. Executive Overview & Cohort Architecture

Predicting DILI from chemical structure faces three structural challenges that shaped every stage of this repository:
1. **Compound curation & salt/tautomer ambiguity:** Raw drug lists contain biologics, mixtures, radiotracers, inorganic salts, and pharmaceutical salt counterions whose molecular weight or structure does not represent the active organic moiety.
2. **Chemical-similarity leakage:** Standard random cross-validation overestimates generalization when structurally similar analogues (or identical parents) appear in both training and validation folds.
3. **Class imbalance & domain shift:** Development drugs are `65.0%` positive (`408/628`), whereas newer drugs added in DILIrank 2.0 (`is_new_v2=True`) are only `36.6%` positive (`45/123`).

### Final Dataset & Orthogonal Split Partition (`splits.csv`, `n = 1,090`)

`splits.csv` (SHA-256 `24b3b071430a00762acd13e087470daefa787569f1197b7727afb95a1f9e04c2`, frozen at commit `d70bb8b`) partitions the `784` labeled small organic drugs along **two orthogonal axes**, while holding out all `306` ambiguous drugs:

| `role` \ `temporal_role` | `NA` (Ambiguous) | `temporal_train` (`is_new_v2=False`) | `temporal_test` (`is_new_v2=True`) | Total |
|---|---:|---:|---:|---:|
| `ambiguous` | 306 | 0 | 0 | **306** |
| `dev` | 0 | 534 | **94** | **628** |
| `locked_test` | 0 | 127 | **29** | **156** |
| **Total** | **306** | **661** | **123** | **1,090** |

**Critical methodological consequence (discovered during Step 9.12 Phase 0 audit):** Because `94` of the `123` `temporal_test` drugs reside inside the `628`-drug `dev` cohort, Step 9.11's `final_dev_model.joblib` (fitted on all `628` `dev` drugs) **could not** be used to evaluate `temporal_test` without `76.4%` in-sample training contamination. Therefore, Step 9.12 froze the **architecture and protocol** (`ecfp4_desc + et + ET_0`) from Step 9.11, but **retrained the model, Platt calibrator, `T90%` threshold, and AD cutoff exclusively on `temporal_train` (`n = 661`)** using `cv_temporal_s42` before scoring `temporal_test` (`n = 123`) once.

---

## 2. Chronological Stage-by-Stage History (Steps 0–8)

### Step 0 — Environment Verification
- **Starting problem / Question:** Confirm that Python 3.12 and all required cheminformatics/ML libraries (`rdkit`, `lightgbm`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `shap`, `matplotlib`, `pytest`) are deterministic and functional on Windows.
- **Method & Result:** `src/00_env_check.py` (commit `d7fafb5`) verified package metadata against `requirements.txt` and ran an RDKit Morgan fingerprint smoke test (radius 2, 2048 bits) on aspirin (`CC(=O)Oc1ccccc1C(=O)O`), yielding **24 on-bits** (`reports/env_check.txt`), which became a permanent regression assertion in `tests/test_env.py` and `src/07_features.py`.
- **Decision:** Standardized Python 3.12 (`DECISIONS.md` 2026-11-01) and `.\.venv\Scripts\python.exe` execution.

### Step 1 — Label Extraction & Temporal Flagging
- **Starting problem / Question:** Convert DILIrank 2.0 concern categories into clean binary labels while preserving the `New` vs older drug distinction and isolating ambiguous compounds.
- **Method & Result:** `src/01_labels.py` (commit `b78cb8f`) mapped `vMost-DILI-concern` and `vLess-DILI-concern` → `1` (positive), `vNo-DILI-concern` → `0` (negative), and `Ambiguous-DILI-concern` → `ambiguous_drugs.csv` (`354` rows, never mixed into binary splits). Drugs with `Comment == "New"` received `is_new_v2 = True`.
  - Raw counts (`1,336` total): `982` labeled (`568` pos, `414` neg) + `354` ambiguous; `169` new-labeled (`49` pos, `120` neg) and `813` older-labeled (`519` pos, `294` neg).
- **Integrity control:** Separate file outputs and count assertions in `tests/test_labels.py`.

### Steps 2–4 — PubChem Lookup, Resolution & Scope Definition
- **Starting problem / Question:** Map drug names to chemical structures without silently ingesting biologics, polymers, mixtures, radiotracers, or wrong PubChem matches.
- **Method & Result:** `src/02_name_review.py`, `src/03_fetch_structures.py` (commit `29e4a10`), `src/03b_review_structures.py`, `src/03c_resolution_review.py`, and `src/03d_resolve_and_scope.py` (commits `b09a918`, `ff0a36e`) queried PubChem at ≤5 req/s with exponential backoff and full JSON caching (`data/cache/pubchem_alias/`). Manual reviews generated `aliases.csv` (~20 explicit CID overrides, e.g., Dextromethorphan polistirex → CID `5360696`) and applied the pre-registered scope rule (`DECISIONS.md` 2026-11-01, 2026-11-30).
- **Exclusions (`171` total, leaving `1,165` in-scope):** `118` `macromolecule_biologic_polymer` (including ≥5-residue peptides like Eptifibatide/Pentagastrin, Colestipol HCl, and Capreomycin sulfate), `29` `inorganic_or_metal_complex` (retaining simple Na/K/Ca/Mg/Li salt counterions), `20` `diagnostic_radiotracer`, and `4` `mixture_no_single_structure`. Diagnostic dyes/contrast agents (`16` drugs) were retained with `diagnostic_agent = True` for sensitivity analysis.

### Step 5 — Chemical Standardization & Parent Extraction
- **Starting problem / Question:** PubChem records frequently include salt counterions or tautomeric shifts; picking the wrong fragment or tautomerizing recklessly corrupts structural features.
- **Method & Result:** `src/05_standardize.py` (commit `857a05d`) ran `rdMolStandardize.Cleanup()` + `Uncharger()`, stripped inorganic fragments, and selected the largest organic fragment unless overridden in `parent_overrides.csv` (4 overrides where counterions had more heavy atoms than the drug: Fosfomycin tromethamine, Methenamine hippurate, Cysteamine bitartrate, Pyrantel pamoate — caught via repeated-fragment scans `src/07d_counterion_scan.py` / `07e_counterion_scan.py`).
- **Tautomer decision (`DECISIONS.md` 2026-11-30, commit `36fc293`):** Rejected RDKit `TautomerEnumerator` (`parent_smiles_taut`) in favor of `parent_smiles_notaut` (`smiles_model`), because tautomer canonicalization altered `306/1,090` (`28%`) parents, turning hydroxamic acids into imidic acids, shifting steroid enones/dihydropyridines, and stripping stereochemistry on drugs like Melphalan and Methotrexate sodium.

### Step 6 — Cutoffs, Label-Conflict Removal & Deduplication
- **Starting problem / Question:** Enforce the 1,000 Da small-molecule boundary and resolve duplicate parent structures sharing a 14-character InChIKey connectivity block.
- **Method & Result:** `src/06_apply_cutoffs.py` (commits `857a05d`, `1368352`, `6e1e750`) dropped `55` parents > 1,000 Da, dropped `2` label-conflict stereoisomers sharing connectivity key `KWTSXDURSIMDCE` (Amphetamine sulfate [1] and Dextroamphetamine sulfate [0] → `review6_label_conflicts.csv`), and collapsed `18` same-label duplicate groups (preferring `is_new_v2=False`, shorter name, lowest `ltkb_id`).
- **Final dataset (`parents_final.csv`, `src/expected_counts.py`):** **`1,090` rows** (`784` labeled: `509` pos, `275` neg, `64.92%` pos; `306` ambiguous; `243` `is_new_v2=True` [`123` labeled: `45` pos, `78` neg]; `847` `is_new_v2=False` [`661` labeled: `464` pos, `197` neg]).

### Step 7 — Label-Blind Molecular Feature Generation
- **Starting problem / Question:** Generate deterministic molecular features without reading labels or split metadata.
- **Method & Result:** `src/07_features.py` (commit `6e1e750`) computed three label-blind tables from `smiles_model` (`1,090` rows): `features_morgan.csv` (ECFP4, radius 2, 2048 bits, chirality off), `features_maccs.csv` (167 MACCS keys), and `features_descriptors.csv` (217 RDKit 2D descriptors, unscaled; `desc_Ipc` up to `3.85×10^14`, 7 constant columns). Scaling/filtering were deferred strictly to inside training folds.

### Step 8 — Group Construction & Frozen Split Architecture
- **Starting problem / Question:** Prevent structural leakage across train/validation/test boundaries while avoiding giant connected components that distort stratified folds.
- **Method & Result:** `src/08_splits.py` (commit `d70bb8b`) constructed four group partitions over the `784` labeled drugs:
  - `g_fp`: identical Morgan vector or connectivity key (`783` groups; max `2`).
  - `g_scaffold`: non-acyclic Bemis-Murcko scaffolds (`563` groups; acyclics as singletons; largest `c1ccccc1` with `71` drugs).
  - `g_cluster`: Butina clustering at Tanimoto threshold `0.6` using `numpy.float64` (`508` clusters; `376` singletons; largest `13` beta-lactams). Using `float64` instead of `float32` prevented `30` cluster mis-assignments (`DECISIONS.md` 2026-11-30).
  - `g_lock`: `union(g_fp, g_cluster)` ONLY (`508` components; largest `13`). `g_scaffold` was excluded from `g_lock` after an initial union created a `121`-drug component (`>63` stop rule).
- **Frozen partitions (`splits.csv`):**
  - `locked_test`: Fold `0` of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `g_lock` → `156` drugs (`101` pos, `55` neg, `64.7%` pos; `4` same-label dev/locked pairs $\ge 0.60$ Tanimoto disclosed in `DECISIONS.md`).
  - `dev`: `628` drugs (`408` pos, `220` neg, `65.0%` pos) with `5`-seed (`42–46`) × `5`-fold CV columns for `cv_random` (`g_fp`), `cv_scaffold` (`g_scaffold`), and `cv_cluster` (`g_cluster`).
  - `temporal_train` (`661`) / `temporal_test` (`123`) with `cv_temporal_s42..s46` (`g_lock`).

---

## 3. Chronological Modelling & Evaluation History (Steps 9.1–9.12)

### Steps 9.1–9.4 — Leakage-Safe Pipeline & Fixed-Hyperparameter Baselines
- **Motivation:** Establish a clean, reproducible baseline before tuning or comparing representations/families.
- **Method:** `TrainFitColumnSelector` (removes constant and exact-duplicate columns fitted strictly on training folds, label-blind, no scaling) + LightGBM (`500` trees, `lr=0.05`, `num_leaves=31`, `colsample_bytree=0.6`, `subsample=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`). Evaluated five feature combinations (`E1–E5`) on `628` dev drugs across `3` schemes × `5` seeds × `5` folds.
- **Result (`E3`: ECFP4 + 217 descriptors):** `cv_random` AUROC `0.7106 ± 0.0075`, `cv_scaffold` `0.6820 ± 0.0106`, `cv_cluster` `0.6362 ± 0.0080`.

### Step 9.5 — Nested Hyperparameter Tuning on E3
- **Motivation:** Test whether hyperparameter tuning improves E3 generalization.
- **Method & Result:** `20`-config random search in nested CV improved Brier (`~ -0.02`) but **hurt** AUROC (`cv_cluster` `0.6250` vs `0.6362` baseline). Tuning was rejected; Step 9.4 `E3` remained the reference.

### Steps 9.6.2–9.6.5 — Expanded Fingerprints, E12 Diagnostics & Platt Calibration
- **Motivation:** Since tuning LightGBM on ECFP4+descriptors did not help cluster generalization, explore richer structural fingerprints (`ECFP6`, `AtomPair`, `Topological Torsion`, `RDKit Path`, all 2048 bits, chirality off) with and without descriptors (`E6–E13`, `600` fits).
- **Results (Step 9.6.3, `cv_cluster` AUROC):** `E12` (RDKit Path, `0.6760`) > `E13` (`0.6595`) > `E9` (`0.6415`) > `E7` (`0.6382`) > `E3` (`0.6362`). `E12` ranked #1 on `5/5` cluster seeds and `4/5` scaffold seeds (`+0.0398` AUROC and `-0.0207` Brier over `E3` on `cv_cluster`). Adding descriptors helped Torsion/AtomPair/ECFP6 but hurt RDKit Path.
- **Diagnostics (Step 9.6.4) & Calibration (Step 9.6.5, commit `7e51d11`):** At threshold `0.50` on `cv_cluster`, `E12` had `Sens=0.865`, `Spec=0.350`, over-dispersed probabilities (calibration slope `0.34–0.37`, ECE `0.14–0.16`), and errors concentrated in `diagnostic_agent=True` (`9/10` always-FP), `is_new_v2=True` (`43/110` always-FP, `2.6×` enrichment), and structurally isolated compounds (`0.397` vs `0.230` error). Step 9.6.5 added leakage-safe inner-OOF Platt calibration, establishing **Baseline E12 + Platt** (`cv_random 0.7346 ± 0.0051`, `cv_scaffold 0.7122 ± 0.0076`, `cv_cluster 0.6725 ± 0.0112`).

### Step 9.7 — Nested Optimization of E12
- **Motivation:** Test whether structured regularization of LightGBM on `E12` improves discrimination or calibration (`10` configs `C0–C9`, `3,750` inner + `75` outer + `75` Platt fits, commit `73f0a4b`).
- **Result:** Tuned `E12 + Platt` AUROC (`0.7339` random, `0.7086` scaffold, `0.6721` cluster) did not beat Baseline `E12 + Platt` (`0.7346`, `0.7122`, `0.6725`). **Decision:** Retain simpler Baseline `E12 + Platt` (`DECISIONS.md` 2026-12-01).

### Step 9.8B — Controlled Model-Family Benchmark on E12
- **Motivation:** Determine whether classifier family choice (`lgbm_ref`, `logreg`, `rf`, `et`, `svm_rbf`, `mlp`; `16` configs; `6,000` inner + `450` outer + `450` Platt fits; `xgboost` unavailable in `.venv`, commit `4c05261`) improves upon LightGBM on fixed `E12`.
- **Result (Platt AUROC):** Extra Trees (`et`: `0.7499` random, `0.7210` scaffold, `0.6770` cluster) and Random Forest (`rf`: `0.7451`, `0.7124`, `0.6800`) outperformed `lgbm_ref` (`0.7346`, `0.7122`, `0.6725`), while `logreg` and `mlp` trailed. However, `cv_cluster` remained ~`0.67–0.68` across all families, showing that representation/structural novelty—not just classifier choice—was the bottleneck.

### Step 9.9 — Molecular Representation Benchmark (6 Representations × 3 Families)
- **Motivation:** Systematically cross `6` representations (`rdkit_path`, `ecfp4`, `ecfp6`, `maccs`, `descriptors` [217 RDKit 2D], `ecfp4_desc` [2,265 cols]) with `3` tree-ensemble families (`lgbm`, `rf`, `et`; `2` configs each = `36` candidates; `13,500` inner + `1,350` outer + `1,350` Platt fits, commit `e5bccc5`). Fold-local median imputation on descriptors kept binary FP bits unscaled.
- **Result:** **`ecfp4_desc + et`** won across every split scheme: `cv_random 0.7710 ± 0.0073` (`+0.0363` vs Step 9.6.5, `5/5` seeds), `cv_scaffold 0.7458 ± 0.0088` (`+0.0336`, `5/5` seeds), `cv_cluster 0.6915 ± 0.0124` (`+0.0190`, `5/5` seeds). LightGBM degraded on `ecfp4`/`ecfp6`/`descriptors` (`0.6007–0.6231` cluster), whereas Extra Trees leveraged the combined fingerprint + physicochemical descriptor space.

### Step 9.10 — Selection-Aware Nested Validation, `T90%` Optimization & Robustness
- **Motivation:** Step 9.9 identified `ecfp4_desc + et` by comparing outer-CV results. Step 9.10 (commit `7d26c77`) evaluated the **entire 36-candidate selection procedure** without outer-fold leakage by selecting the global winner per outer fold purely on inner-CV AUROC (reusing Step 9.9's `13,500` inner scores, running `375` inner OOF + `75` outer refits + `375` cross-fitted Platt fits), optimizing a screening threshold targeting **90% sensitivity** (`T90%`, maximizing specificity), and quantifying AD similarity and cross-seed uncertainty.
- **Result:** `ecfp4_desc + et` (`ET_0`/`ET_1`) won `16/25` random, `17/25` scaffold, and `15/25` cluster folds (`48/75` overall). Selection-aware AUROC (`0.7553` random, `0.7333` scaffold, `0.6720` cluster) trailed fixed `ecfp4_desc + et` by `0.012–0.019` due to fold-level selection variance. Inner `T90%` thresholds (`0.492–0.502`) achieved `0.9000` random, `0.9074` scaffold, and `0.8985` cluster outer sensitivity (specificity `0.4236`, `0.3736`, `0.3182`). Training-only ECFP4 AD similarity and cross-seed probability SD both tracked error rates monotonically. Development tuning stopped here.

### Step 9.11 — Protocol Freeze, Final Development Model & Locked-Test Evaluation
- **Motivation:** Transition from development (`n = 628`) to a single, pre-registered evaluation on `locked_test` (`n = 156`), commit `6d958cb`.
- **Protocol Freeze (`data/processed/step911/frozen_protocol.json`, SHA-256 `e2ed338c...`):**
  - Selected **`ecfp4_desc + et (ET_0)`** by grand mean inner-fold AUROC across all `75` dev outer folds (`0.724639 ± 0.036881`; #1 in every scheme).
  - Generated `628` unbiased OOF scores via 5-fold `g_lock` `StratifiedGroupKFold(seed=42)` (`AUROC raw 0.6916`, `cross-fit Platt 0.6880`, `Brier 0.2009`), froze primary `T90% = 0.5012` (dev OOF Sens `0.9020`, Spec `0.3045`) and AD cutoff `p10 = 0.2321`, and fitted the final Platt calibrator (`coef=1.1619`, `intercept=-0.1636`) + final `ET_0` (`2,166` features) on all `628` dev drugs (`final_dev_model.joblib`).
- **Locked-Test Results (`n = 156`: 101 pos, 55 neg; 2,000-replicate stratified bootstrap):**
  - `AUROC = 0.6895` (`95% CI [0.6041, 0.7753]`), `AUPRC = 0.7953` (`[0.7344, 0.8579]`), `Brier = 0.2063`, `LogLoss = 0.6026`, `ECE = 0.0646`.
  - `@T90% (0.5012)`: `Sens = 0.9406` (`95/101`), `Spec = 0.2909` (`16/55`), `MCC = 0.3178`, `BalAcc = 0.6158`, `Acc = 0.7115`.
  - **Subgroup finding:** `is_new_v2=False` (`n=127`) `AUROC = 0.7510` vs `is_new_v2=True` (`n=29`) `AUROC = 0.4706`.

### Step 9.12 — Independent Temporal / New-Drug Holdout Evaluation
- **Motivation & Protocol Correction:** Evaluate generalization to newer drugs (`temporal_role == "temporal_test"`, `n = 123`, `36.6%` positive) relative to older drugs (`temporal_train`, `n = 661`, `70.2%` positive). Because `94` of the `123` `temporal_test` drugs belonged to Step 9.11's `628`-drug `dev` set, reusing Step 9.11 weights would leak `76.4%` of the test set. Step 9.12 therefore froze the **architecture and protocol** (`ecfp4_desc + et + ET_0`, `RepresentationPreprocessor`, `cv_temporal_s42` 5-fold `g_lock` OOF `cross_fit_platt`, `T90%` rule, `p10` AD cutoff) in `frozen_temporal_protocol.json` (SHA-256 `da8fa1dd...`) and retrained exclusively on `temporal_train` (`n = 661`; `2,149` features, `thr_s90 = 0.5471`, `ad_cutoff_p10 = 0.2449`) before scoring `temporal_test` (`n = 123`) once. Disclosed that `29` of `123` were previously evaluated in Step 9.11 `locked_test` (`n = 156`), while `0` entered `temporal_train`.
- **Temporal-Holdout Results (`n = 123`: 45 pos, 78 neg):**
  - `AUROC = 0.6214` (`95% CI [0.5197, 0.7143]`), `AUPRC = 0.4775` (`[0.3907, 0.6075]`, vs `0.3659` prevalence).
  - `Brier = 0.3603`, `LogLoss = 0.9889`, `ECE = 0.3669`, `slope = 0.5652`, `intercept = -1.2407` (reflecting the `-33.6` pp prior shift from `70.2%` training to `36.6%` test).
  - `@T90% (0.5471)`: `TP=42, FP=64, TN=14, FN=3` → `Sens = 0.9333`, `Spec = 0.1795`, `Prec = 0.3962`, `F1 = 0.5563`, `MCC = 0.1575`, `BalAcc = 0.5564`, `Acc = 0.4553`.

### Step 10 — Class-Imbalance & Distribution-Shift Benchmark (`temporal_train` Only)
- **Starting problem / Motivation:** Step 9.12 highlighted low specificity (`0.2909` locked test; `0.1795` temporal holdout) alongside class imbalance in `temporal_train` (`70.20%` positive: `464` pos vs `197` neg). Step 10 tested whether class weighting or fold-local resampling improves class discrimination and sensitivity/specificity balance without touching `temporal_test` (`n = 123`).
- **Method & Leakage Controls:** Evaluated five controlled variants of the frozen `ecfp4_desc + et (ET_0)` pipeline across all five `cv_temporal_s42..s46` (`g_lock`) seeds (`5` outer × `5` inner `StratifiedGroupKFold` folds = `750` `ET_0` fits, `100%` converged Platt fits). Preprocessing (`RepresentationPreprocessor`) and resampling (`D_undersample`, `E_oversample`) were fitted strictly inside each training fold; validation folds were never resampled or used for threshold selection (`thr_s90`, `thr_s85`, `thr_bal_acc`, `thr_mcc`, `thr_050`).
- **Results (5-seed mean ± SD on `temporal_train` OOF):**
  - `A_baseline` (unweighted): **`AUROC 0.7583 ± 0.0084`**, **`AUPRC 0.8620 ± 0.0110`**, `Brier 0.1711`, `ECE 0.0434`, `Sens@0.50 0.9259`, `Spec@0.50 0.3381`, `MCC@0.50 0.3356`.
  - `B_balanced` & `C_balanced_subsample` (identical because `ET_0` sets `bootstrap=False`): `AUROC 0.7540 ± 0.0091` (`-0.0043`, `0/5` seeds improved), `AUPRC 0.8584` (`-0.0035`, `1/5` seeds), `Spec@0.50 0.3452` (`+0.0071`, `4/5` seeds), `MCC@0.50 0.3346` (`-0.0010`, `2/5` seeds).
  - `D_undersample`: `AUROC 0.7406 ± 0.0106` (`-0.0177`, `0/5` seeds), `MCC@0.50 0.2937` (`-0.0419`, `0/5` seeds).
  - `E_oversample`: `AUROC 0.7526 ± 0.0091` (`-0.0058`, `1/5` seeds), `MCC@0.50 0.3315` (`-0.0041`, `1/5` seeds).
- **Decision & Interpretation:** Class weighting and random resampling did not demonstrate a reliable improvement over `A_baseline`; unweighted `ET_0` remains preferred, and operating-point trade-offs (`T85%`, `max_mcc`, `max_bal_acc`) are better controlled via calibrated threshold selection. No Step 10 candidate was evaluated on `temporal_test`.

---

## 4. Consolidated Quantitative Results

### A. Development Progression (AUROC, Mean ± SD across Seeds 42–46, `n = 628`)

| Stage | Pipeline / Scope | `cv_random` | `cv_scaffold` | `cv_cluster` |
|---|---|---:|---:|---:|
| Step 9.4 | `E3` (ECFP4 + Desc) + LGBM | `0.7106 ± 0.0075` | `0.6820 ± 0.0106` | `0.6362 ± 0.0080` |
| Step 9.5 | `E3` + Tuned LGBM | — | — | `0.6250` |
| Step 9.6.5 | `E12` (RDKit Path) + LGBM + Platt | `0.7346 ± 0.0051` | `0.7122 ± 0.0076` | `0.6725 ± 0.0112` |
| Step 9.7 | `E12` + Nested Tuned LGBM + Platt | `0.7339 ± 0.0052` | `0.7086 ± 0.0123` | `0.6721 ± 0.0136` |
| Step 9.8B | `E12` + Extra Trees + Platt | `0.7499 ± 0.0022` | `0.7210 ± 0.0081` | `0.6770 ± 0.0114` |
| Step 9.9 | **`ecfp4_desc + ET + Platt`** | **`0.7710 ± 0.0073`** | **`0.7458 ± 0.0088`** | **`0.6915 ± 0.0124`** |
| Step 9.10 | Selection-Aware (36 candidates) `@T90%` | `0.7553 ± 0.0128` | `0.7333 ± 0.0094` | `0.6720 ± 0.0153` |

### B. Step 9.10 Selection-Aware Operating-Point Trade-Off (`n = 628`)

| Scheme | Operating Point | Inner Thr | Outer Sens | Outer Spec | Outer MCC |
|---|---|---:|---:|---:|---:|
| `cv_random` | `@0.50` / `@T90%` | `0.500` / `0.492` | `0.8936` / `0.9000` | `0.4382` / `0.4236` | `0.3808` / `0.3770` |
| `cv_scaffold` | `@0.50` / `@T90%` | `0.500` / `0.495` | `0.9025` / `0.9074` | `0.3745` / `0.3736` | `0.3337` / `0.3409` |
| `cv_cluster` | `@0.50` / `@T90%` | `0.500` / `0.502` | `0.9059` / `0.8985` | `0.3191` / `0.3182` | `0.2849` / `0.2719` |

### C. Final Model Comparison: Development OOF vs Locked Test vs Temporal Holdout

*Note: Step 9.11 (`dev` n=628 → `locked_test` n=156) and Step 9.12 (`temporal_train` n=661 → `temporal_test` n=123) are distinct fitted models using the same frozen `ecfp4_desc + et (ET_0)` architecture; they are not interchangeable estimates.*

| Metric | Step 9.11 Dev OOF (`n=628`, `g_lock`) | Step 9.11 Locked Test (`n=156`, prev `0.647`) | Step 9.12 Temporal Holdout (`n=123`, prev `0.366`) |
|---|---:|---:|---:|
| **AUROC** | `0.6880` | `0.6895` `[0.6041, 0.7753]` | `0.6214` `[0.5197, 0.7143]` |
| **AUPRC** | `0.7758` | `0.7953` `[0.7344, 0.8579]` | `0.4775` `[0.3907, 0.6075]` |
| **Brier** | `0.2009` | `0.2063` `[0.1831, 0.2289]` | `0.3603` `[0.3257, 0.3924]` |
| **LogLoss** | `0.5896` | `0.6026` `[0.5458, 0.6581]` | `0.9889` `[0.8972, 1.0762]` |
| **ECE (10 bins)** | `0.0492` | `0.0646` `[0.0575, 0.1448]` | `0.3669` `[0.3381, 0.4058]` |
| **Sensitivity `@T90%`** | `0.9020` | `0.9406` | `0.9333` |
| **Specificity `@T90%`** | `0.3045` | `0.2909` | `0.1795` |
| **Precision `@T90%`** | `0.7063` | `0.7090` | `0.3962` |
| **F1 `@T90%`** | `0.7922` | `0.8085` | `0.5563` |
| **MCC `@T90%`** | `0.2620` | `0.3178` | `0.1575` |
| **Balanced Accuracy `@T90%`** | `0.6033` | `0.6158` | `0.5564` |
| **Accuracy `@T90%`** | `0.6927` | `0.7115` | `0.4553` |

---

## 5. Protected-Data & Leakage-Prevention Protocol

1. **Ambiguous isolation (`306` drugs):** Separated in Step 1 (`ambiguous_drugs.csv`), assigned `role == "ambiguous"`, never given binary labels, and asserted absent from all training, CV, locked-test, and temporal-test cohorts.
2. **Label-blind feature extraction:** `src/07_features.py` and `src/step99_features.py` read only `smiles_model`; all imputation (`SimpleImputer(strategy="median")` on descriptors only) and column filtering (`TrainFitColumnSelector`) are fitted strictly inside training folds.
3. **Nested CV & selection-aware validation:** Outer validation labels never influenced candidate selection (Step 9.7–9.10), Platt calibration fitting, threshold selection (`cross_fit_platt`), or AD cutoff estimation.
4. **Pre-registered protocol freezes:** `frozen_protocol.json` (Step 9.11) and `frozen_temporal_protocol.json` (Step 9.12) were serialized and SHA-256 hashed **before** accessing locked-test or temporal-test labels, with automated pytest gates rejecting tampered manifests.
5. **Post-hoc immutability:** `splits.csv` (`24b3b071...`), `parents_final.csv` (`4efe70b7...`), and all Step 9.4–9.11 artifacts remained byte-identical through Step 9.12.

---

## 6. Decision History & Rejected Alternatives

| Stage / Date | Decision | Alternatives Considered | Evidence & Rationale |
|---|---|---|---|
| Step 5–6 (`2026-11-30`) | Use `parent_smiles_notaut` (`smiles_model`) | `parent_smiles_taut` | Tautomerization altered 28% of parents, forming unnatural imidic acids and stripping stereochemistry. |
| Step 6 (`2026-11-30`) | Drop Amphetamine/Dextroamphetamine conflict pair | Keep both with opposite labels | Same connectivity key with opposite labels creates impossible/leaky structure-activity signal. |
| Step 8 (`2026-11-30`) | `g_lock = union(g_fp, g_cluster)` (exclude `g_scaffold`) | Include `g_scaffold` in `g_lock` | Benzene `c1ccccc1` merged 71 drugs into a 121-drug super-component violating the 63-drug stop rule. |
| Step 9.5 & 9.7 | Reject LightGBM hyperparameter tuning | Promote tuned LGBM | Nested tuning failed to beat default `LGBM_PARAMS` on `cv_cluster` (`0.6250` vs `0.6362`; `0.6721` vs `0.6725`). |
| Step 9.8–9.9 | Promote `ecfp4_desc + et (ET_0)` | Retain `rdkit_path + lgbm` | `ecfp4_desc + et` beat Path+LGBM on `5/5` seeds across all 3 schemes and ranked #1 on grand mean inner AUROC (`0.724639`). |
| Step 9.10 | Stop model-development tuning | Additional grid/feature search | Selection-aware validation showed diminishing returns and quantified fold-level variance (`0.6720` cluster). |
| Step 9.12 | Retrain on `temporal_train` (`661`) instead of reusing Step 9.11 weights | Score `temporal_test` with Step 9.11 `final_dev_model` | `94/123` `temporal_test` drugs were inside Step 9.11's `628`-drug `dev` set; retraining preserved zero leakage. |

---

## 7. Final Scientific Interpretation & Limitations

1. **What the project established:** Chemical structure alone provides moderate, reproducible DILI signal on established drugs (`cv_random` `0.771`, `cv_scaffold` `0.746`, `cv_cluster` `0.692`, `locked_test` `0.6895`), and `ecfp4_desc + Extra Trees` consistently outperformed LightGBM, logistic regression, and MLP baselines under strict nested CV.
2. **Generalization to structurally novel & newer drugs:** Locked-test AUROC (`0.6895`) closely matched the `cv_cluster` estimate (`0.6915`), confirming that Butina cluster CV was a realistic predictor of holdout generalization. On newer DILIrank 2.0 drugs (`temporal_test`, `n=123`), discrimination dropped further to `AUROC = 0.6214` (`[0.5197, 0.7143]`)—consistent with higher chemical novelty (`32.5%` outside `p10` AD vs `17.9%` in `locked_test`) and conflicting-label analogues (`Sarecycline`/`Rifamycin`).
3. **Screening operating point vs specificity & calibration shift:** The `T90%` threshold reliably preserved high sensitivity (`0.9406` locked test; `0.9333` temporal holdout), but at low specificity (`0.2909` locked; `0.1795` temporal). Moreover, the `-33.6` percentage point prevalence drop between `temporal_train` (`70.2%`) and `temporal_test` (`36.6%`) caused severe miscalibration (`ECE = 0.3669`, `intercept = -1.2407`), demonstrating that Platt calibration cannot transfer across large prior shifts without target-cohort recalibration.
4. **Scope & Clinical Boundaries:** This work represents **research-stage development and retrospective independent evaluation** on FDA DILIrank 2.0 drug-level labels. It is **not** prospective clinical validation and **not** suitable for clinical decision-making or patient-level risk prediction without prospective external cohorts, dose/exposure/metabolism features, and clinical safety validation.
