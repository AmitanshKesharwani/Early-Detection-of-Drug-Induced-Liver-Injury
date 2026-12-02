# Early Detection of Drug-Induced Liver Injury Using Machine Learning and Molecular Representations

**Subtitle:** A Leakage-Free Nested Cross-Validation, Protocol-Frozen Holdout, Version-Based New-Drug Generalization, Class-Imbalance, and Dataset-Provenance Study on FDA DILIrank 2.0

- **Report Date:** December 2, 2026
- **Report Version:** 1.0 (Covers Repository Steps 0–10.1; Git HEAD `733964dde8228d934a29ef855956f590128b1f98`)
- **Author / Institution / Supervisor:** Not specified in repository records (omitted per strict non-fabrication policy)

---

## Table of Contents

- [Abstract](#abstract)
- [Chapter 1 — Introduction](#chapter-1--introduction)
- [Chapter 2 — Literature and Dataset Background](#chapter-2--literature-and-dataset-background)
- [Chapter 3 — Dataset Acquisition and Construction](#chapter-3--dataset-acquisition-and-construction)
- [Chapter 4 — Experimental Design and Validation Protocol](#chapter-4--experimental-design-and-validation-protocol)
- [Chapter 5 — Feature Engineering and Molecular Representations](#chapter-5--feature-engineering-and-molecular-representations)
- [Chapter 6 — Model Development and Experimental History](#chapter-6--model-development-and-experimental-history)
- [Chapter 7 — Class-Imbalance Investigation (Step 10)](#chapter-7--class-imbalance-investigation-step-10)
- [Chapter 8 — Temporal Cohort Provenance Audit (Step 10.1)](#chapter-8--temporal-cohort-provenance-audit-step-101)
- [Chapter 9 — Integrated Discussion](#chapter-9--integrated-discussion)
- [Chapter 10 — Limitations and Threats to Validity](#chapter-10--limitations-and-threats-to-validity)
- [Chapter 11 — Conclusion and Future Work](#chapter-11--conclusion-and-future-work)
- [References](#references)
- [Appendices](#appendices)

---

## Abstract

**Background:** Drug-induced liver injury (DILI) is a leading cause of clinical trial failure, black-box warnings, and post-marketing drug withdrawals. Computational screening models that predict drug-level DILI concern from chemical structure alone offer an attractive early-stage triage mechanism, provided they generalize beyond close structural analogues and maintain honest probability calibration.

**Objective:** To develop, rigorously validate, and independently evaluate a reproducible, leakage-free machine-learning classifier for drug-level DILI concern using only chemical structure, and to investigate generalization across scaffold, cluster, locked-test, and DILIrank version-based new-drug cohorts.

**Methods:** Starting from the 1,336 records in the FDA DILIrank 2.0 `version 2` dataset [1, 2], a deterministic curation pipeline (Steps 1–8) removed 171 out-of-scope entries (biologics, polymers, mixtures, radiotracers, and inorganics), standardized non-tautomerized organic parent structures (`smiles_model`), dropped 55 parents exceeding 1,000 Da, removed 2 label-conflict stereoisomers, and collapsed 18 same-label duplicates, yielding 1,090 final drugs (784 binary-labeled: 509 positive, 275 negative; 306 ambiguous retained separately). Using `g_lock` (union of exact-fingerprint and Butina cluster `0.6` groups), the 784 labeled drugs were partitioned into a 628-drug development set and a 156-drug locked test set, alongside an orthogonal version-addition partition (`temporal_train` $n=661$ vs `temporal_test` $n=123$). Across Steps 9.4–9.10, LightGBM, Logistic Regression, Random Forest, Extra Trees, RBF SVM, and MLP were benchmarked across six molecular representations (`rdkit_path`, `ecfp4`, `ecfp6`, `maccs`, `descriptors`, `ecfp4_desc`) under 5-seed × 5-fold nested cross-validation (`cv_random`, `cv_scaffold`, `cv_cluster`) with training-fold-only preprocessing, cross-fitted Platt scaling, and constrained threshold optimization targeting 90% sensitivity (`T90%`).

**Results:** In development (Step 9.9–9.11), **Extra Trees (`ET_0`) on concatenated Morgan ECFP4 + 217 RDKit 2D descriptors (`ecfp4_desc`)** ranked first across all 36 candidates (grand mean inner-CV AUROC `0.7246`; outer OOF AUROC `0.7710 ± 0.0073` random, `0.7458 ± 0.0088` scaffold, `0.6915 ± 0.0124` cluster). Under a pre-registered, SHA-256-frozen protocol (Step 9.11), the final development model evaluated once on the untouched **locked test (`n = 156`)** achieved **AUROC `0.6895`** (`95% CI [0.6041, 0.7753]`), **AUPRC `0.7953`** (`[0.7344, 0.8579]`), Brier `0.2063`, LogLoss `0.6026`, and ECE `0.0646`; at the frozen `T90%` threshold (`0.5012`), sensitivity was `0.9406` (`95/101`) and specificity was `0.2909` (`16/55`, `TP=95, FP=39, TN=16, FN=6`, `MCC=0.3178`). Because 94 of the 123 `temporal_test` drugs belonged to the 628-drug development set, Step 9.12 retrained the frozen `ecfp4_desc + ET_0` architecture exclusively on `temporal_train` (`n = 661`) and evaluated once on **`temporal_test` (`n = 123`)**, obtaining **AUROC `0.6214`** (`[0.5197, 0.7143]`), **AUPRC `0.4775`** (`[0.3907, 0.6075]`), Brier `0.3603`, LogLoss `0.9889`, ECE `0.3669`, sensitivity `0.9333` (`42/45`), and specificity `0.1795` (`14/78`, `TP=42, FP=64, TN=14, FN=3`, `MCC=0.1575`) at frozen `T90%` (`0.5471`). In Step 10 (`temporal_train` only, 750 fits), class weighting (`balanced`, `balanced_subsample`) and fold-local random resampling (`undersample`, `oversample`) failed to improve over unweighted `A_baseline` (`AUROC 0.7583 ± 0.0084`, `MCC@0.50 0.3356`). Finally, a read-only provenance audit (Step 10.1) established that `is_new_v2` is a DILIrank 2.0 version-addition flag (`Comment == "New"`, lacking raw approval dates) whose source positive prevalence is `28.99%` (`49/169`) versus `63.84%` (`519/813`) for existing drugs, explaining the `-33.61` percentage-point prevalence shift (`70.20%` to `36.59%`).

**Conclusion:** Chemical structure with Extra Trees (`ecfp4_desc + ET_0`) provides moderate, reproducible DILI ranking on established drugs (`locked_test` AUROC `0.6895`) but degrades on version-added newer drugs (`temporal_test` AUROC `0.6214`) with low specificity and severe prior-shift miscalibration (`ECE 0.3669`). This work establishes a rigorous research-stage computational screening benchmark, **not** a clinically validated or deployment-ready diagnostic tool.

---

## Chapter 1 — Introduction

### 1.1 Drug-Induced Liver Injury and Its Significance
Drug-induced liver injury (DILI) encompasses hepatotoxic adverse reactions ranging from asymptomatic transaminase elevations to acute liver failure requiring transplantation [1, 2]. Because idiosyncratic DILI often manifests infrequently in pre-approval clinical trials and only emerges in post-marketing surveillance, it remains one of the foremost causes of late-stage pharmaceutical attrition, regulatory warnings, and market withdrawal.

### 1.2 Why DILI Prediction Is Challenging
Predicting human DILI from chemical structure alone is intrinsically difficult for four reasons:
1. **Mechanistic heterogeneity:** Hepatotoxicity arises through diverse pathways including reactive metabolite formation, mitochondrial dysfunction, bile-salt export pump (BSEP) inhibition, immune-mediated hypersensitivity, and endoplasmic reticulum stress.
2. **Non-structural determinants:** Clinical DILI risk depends heavily on daily dose, systemic exposure, hepatic metabolism, concomitant medications, and host genetics—none of which are encoded directly in a two-dimensional molecular graph.
3. **Label uncertainty:** Regulatory classifications rely on clinical case reports and FDA labeling causality assessments, leaving a substantial subset of drugs with ambiguous evidence.
4. **Chemical-space sparsity:** Therapeutic small molecules span highly diverse scaffolds; models trained on older pharmacopeias often encounter structurally novel chemotypes in newer approvals.

### 1.3 Role of Molecular Structure and Physicochemical Descriptors
Despite these biological limitations, chemical structure governs physicochemical properties (lipophilicity, molecular weight, polar surface area, hydrogen bonding, ionizability) and reactive structural alerts that correlate with hepatic uptake, metabolic activation, and off-target binding [3, 4]. Combining substructural fingerprints (e.g., Morgan circular fingerprints) with global 2D physicochemical descriptors provides complementary local and whole-molecule representations.

### 1.4 Binary Classification vs Clinical Risk Prediction
A binary classifier trained on DILIrank concern labels estimates the **retrospective probability that a drug's FDA labeling carries DILI concern**, conditional on its parent chemical structure. It does **not** predict patient-specific incidence, severity grade at a given clinical dose, or prospective clinical safety. Throughout this report, high sensitivity at screening thresholds is explicitly distinguished from clinical utility.

### 1.5 Research Objectives and Questions
The project addressed five core research questions:
1. **RQ1 (Generalization across structural novelty):** How strongly does structure-based DILI prediction degrade when moving from random splits to scaffold-grouped and Butina cluster-grouped cross-validation?
2. **RQ2 (Model family & representation):** Which combination of molecular representation and classifier family performs best under strict nested cross-validation without outer-fold leakage?
3. **RQ3 (Calibration & operating points):** Can leakage-safe Platt scaling and cross-fitted threshold selection reliably achieve a pre-registered 90% sensitivity screening target (`T90%`) on an untouched locked test set?
4. **RQ4 (New-drug generalization):** How well does the frozen architecture generalize to drugs newly added in DILIrank 2.0 (`is_new_v2=True`), and what drives any performance or calibration shift?
5. **RQ5 (Class imbalance):** Do class weighting or fold-local resampling improve minority-class recognition and overall discrimination on the imbalanced training cohort?

---

## Chapter 2 — Literature and Dataset Background

### 2.1 Computational DILI Prediction and Molecular Representations
Early structure-activity models for DILI relied on structural alerts, physicochemical rules, and tree ensembles over molecular fingerprints [3, 4]. Circular extended-connectivity fingerprints (ECFP4/ECFP6; Morgan algorithm) encode atom-centered topological neighborhoods [3], RDKit path-based fingerprints hash linear/branched bond paths [4], and MACCS keys encode 166 predefined substructural patterns [4]. Global RDKit 2D descriptors summarize size, lipophilicity, topological complexity, and electronic properties.

### 2.2 Tree Ensembles, Calibration, and Imbalance
Decision-tree ensembles—specifically Gradient Boosted Decision Trees (LightGBM [5]), Random Forests, and Extremely Randomized Trees (Extra Trees [6])—are well suited to mixed sparse binary and continuous tabular features. Because raw ensemble vote proportions or boosted margins can be over- or under-dispersed, **Platt scaling** [7] fits a univariable logistic calibration model on out-of-fold logits to map scores to well-calibrated probabilities. Under class imbalance, cost-sensitive weighting (`class_weight="balanced"`) and training-fold resampling (random undersampling or oversampling) are classical interventions [8], though their interaction with probability calibration requires separating ranking metrics (AUROC, AUPRC) from thresholded classification metrics (MCC, sensitivity, specificity).

### 2.3 Validation, Leakage Prevention, and Distribution Shift
Random cross-validation allows congeneric analogues to appear in both training and validation folds, inflating apparent accuracy. Scaffold-based and Butina-cluster-based group splitting mitigate structural leakage, while **nested cross-validation** [9] prevents model-selection optimism when comparing multiple candidate pipelines. Under dataset shift, three distinct mechanisms must be separated: **prior-probability shift** (change in $P(Y)$), **covariate shift** (change in $P(X)$), and **concept shift** (change in $P(Y|X)$).

### 2.4 FDA DILIrank 2.0 and Distinction from DILIst
The **FDA Liver Toxicity Knowledge Base (LTKB) DILIrank 2.0 dataset** [1, 2] expands DILIrank 1.0 (1,036 drugs) to **1,336 drugs** by adding **300 drugs** (reported by FDA/Olubamiwa et al. [2] as approvals between 2010 and 2021) and revising annotations for 49 existing drugs. The official four-category counts in DILIrank 2.0 (`version 2`) are:
- `vMost-DILI-concern`: **217**
- `vLess-DILI-concern`: **351**
- `vNo-DILI-concern`: **414**
- `Ambiguous-DILI-concern`: **354**
- Total: **1,336**

A separate FDA resource, **DILIst** (`data/raw/DILIst Supplementary Table.xlsx`, 1,279 rows), was stored in `data/raw/` for potential external checking only. Code inspection in Step 10.1 confirmed that **DILIst is never imported or referenced by any script in `src/`** and contributed zero labels or records to this study.

---

## Chapter 3 — Dataset Acquisition and Construction

![End-to-End Research Workflow](figures/fig01_research_workflow.png)
*Figure 1: End-to-end research workflow covering data curation (Steps 0–8), development benchmarking and locked-test evaluation (Steps 9.4–9.11), corrected new-drug evaluation (Step 9.12), class-imbalance benchmarking (Step 10), and provenance audit (Step 10.1).*

### 3.1 Original Data Source
All primary records and labels were extracted from `data/raw/Drug Induced Liver Injury Rank (DILIrank 2.0) Dataset  FDA.xlsx` (downloaded `2026-11-01`; size `110,076` bytes; SHA-256 `1ca1352ff727af68e68e250eae2ed775bca8492335140ac0afd2233248694993`). Only sheet `version 2` (`1,336` data rows after skipping the row-1 title banner) was used; sheet `version 1` (`1,036` rows) was ignored for label assignment (`src/01_labels.py`, lines 131–183).

### 3.2 Label Construction (`src/01_labels.py`)
After stripping whitespace and lowercasing `vDILI-Concern` (resolving minor casing variants `vMOST-DILI-concern` [2] and `vNo-DILI-Concern` [1]):
- `vmost-dili-concern` (217) and `vless-dili-concern` (351) → binary label **`1`** (568 positives).
- `vno-dili-concern` (414) → binary label **`0`** (414 negatives).
- `ambiguous-dili-concern` (354) → **excluded from binary modeling** and written separately to `data/processed/ambiguous_drugs.csv` (`labels.csv` holds the 982 binary-labeled rows).

Retaining ambiguous drugs separately avoided forcing clinically uncertain compounds into positive or negative classes, which would inject label noise into both training and evaluation.

### 3.3 Exact Definition of `is_new_v2`
In `src/01_labels.py` line 213, the temporal indicator is defined strictly as:
```python
df["is_new_v2"] = df["comment"] == "New"
```
Consequently:
- `is_new_v2 = True` marks the **300** records with `Comment == "New"` in sheet `version 2`.
- `is_new_v2 = False` marks both `Comment == "Unchanged"` (**987** records) and `Comment == "Revised"` (**49** records).
- The raw workbook contains **no FDA approval-date column**; `is_new_v2` is a DILIrank version-addition marker rather than a verified drug-by-drug chronological timestamp.

### 3.4 Structure Retrieval, Scope Filtering, and Standardization
1. **PubChem retrieval (`src/03_fetch_structures.py`):** Rate-limited (`<= 5` req/s) cached JSON queries retrieved CIDs, SMILES, formulas, molecular weights, and InChIKeys, supplemented by ~20 manual CID overrides in `data/processed/aliases.csv`.
2. **Scope filtering (`src/03d_resolve_and_scope.py`):** Applying the pre-registered small-organic-molecule scope rule excluded **171** drugs (`118` `macromolecule_biologic_polymer`, `29` `inorganic_or_metal_complex`, `20` `diagnostic_radiotracer`, `4` `mixture_no_single_structure`), leaving **1,165** in-scope candidates (`parents_candidate.csv`). Sixteen diagnostic dyes/contrast agents were retained with `diagnostic_agent = True` for error analysis.
3. **Standardization & tautomer decision (`src/05_standardize.py`):** RDKit `Cleanup()` and `Uncharger()` removed inorganic fragments and selected the largest organic fragment, except for 4 manual counterion overrides in `parent_overrides.csv` (Fosfomycin tromethamine, Methenamine hippurate, Cysteamine bitartrate, Pyrantel pamoate). Tautomer canonicalization (`parent_smiles_taut`) was **rejected** (`DECISIONS.md` 2026-11-30) because it altered 306/1,090 (`28%`) parents, rewriting hydroxamic acids as imidic acids and stripping stereochemistry; `smiles_model` was set to `parent_smiles_notaut`.
4. **Cutoffs & deduplication (`src/06_apply_cutoffs.py`):** Removed **55** parents with `parent_mw > 1000` Da, dropped **2** label-conflict stereoisomers sharing connectivity key `KWTSXDURSIMDCE` (Amphetamine sulfate [1], Dextroamphetamine sulfate [0]), and collapsed **18** same-label duplicate groups (preferring `is_new_v2=False`, shorter name, lowest `ltkb_id`; zero mixed new/old groups occurred).

![Dataset Acquisition and Standardization Pipeline](figures/fig02_data_pipeline.png)
*Figure 2: Dataset acquisition, binary label mapping, scope exclusion, parent extraction, and deduplication pipeline from 1,336 raw DILIrank 2.0 records to 1,090 final records.*

### 3.5–3.6 Dataset Construction Waterfall and Final Cohort Composition

| Stage | Total | Positive (`1`) | Negative (`0`) | Ambiguous | Pos Rate (Labeled) |
|---|---:|---:|---:|---:|---:|
| Raw DILIrank 2.0 (`version 2`) | 1,336 | 568 | 414 | 354 | 57.84% |
| After Step 5a scope exclusions (`-171`) | 1,165 | 532 | 311 | 322 | 63.11% |
| After Step 6 MW $\le$ 1,000 Da (`-55`) | 1,110 | 519 | 284 | 307 | 64.63% |
| After conflict drop (`-2`) & dedup (`-18`) → `parents_final.csv` | **1,090** | **509** | **275** | **306** | **64.92%** |
| Final binary-labeled modeling population | **784** | **509** | **275** | 0 | **64.92%** |

*Table 1: Complete raw-to-final dataset construction waterfall reconciled against `src/expected_counts.py` and `review6_*.csv`.*

![Dataset Construction Waterfall and Raw Category Breakdown](figures/fig12_dataset_waterfall.png)
*Figure 3: (Left) Step-by-step record retention from 1,336 raw records to 784 labeled drugs and 306 ambiguous drugs. (Right) Raw DILIrank 2.0 category distribution stratified by `Comment` (`Unchanged`, `Revised`, `New`).*

---

## Chapter 4 — Experimental Design and Validation Protocol

### 4.1 Frozen Cohort Partition (`splits.csv`)
In Step 8 (`src/08_splits.py`, commit `d70bb8b`), `splits.csv` (SHA-256 `24b3b071430a00762acd13e087470daefa787569f1197b7727afb95a1f9e04c2`) partitioned the 784 labeled drugs along two orthogonal axes while holding out the 306 ambiguous drugs:

| `role` \ `temporal_role` | `NA` (Ambiguous) | `temporal_train` (`is_new_v2=False`) | `temporal_test` (`is_new_v2=True`) | Total |
|---|---:|---:|---:|---:|
| `ambiguous` | 306 | 0 | 0 | **306** |
| `dev` (`408` pos, `220` neg; `65.0%`) | 0 | 534 (`375` pos, `159` neg) | **94** (`33` pos, `61` neg) | **628** |
| `locked_test` (`101` pos, `55` neg; `64.7%`) | 0 | 127 (`89` pos, `38` neg) | **29** (`12` pos, `17` neg) | **156** |
| **Total** | **306** | **661** (`464` pos, `197` neg; **`70.20%`**) | **123** (`45` pos, `78` neg; **`36.59%`**) | **1,090** |

*Table 2: Orthogonal partition of `role` versus `temporal_role` in `splits.csv`.*

![Frozen Cohort Construction and Orthogonal Partition](figures/fig03_cohort_architecture.png)
*Figure 4: Frozen cohort construction showing `g_lock` splitting (`dev` 628 / `locked_test` 156), orthogonal `temporal_role` (`temporal_train` 661 / `temporal_test` 123), and the 94-drug `dev` overlap that necessitated Step 9.12 retraining.*

### 4.2 Validation Schemes and Leakage Prevention
Three 5-seed (`42–46`) × 5-fold `StratifiedGroupKFold` schemes were defined over the 628 development drugs:
- **`cv_random` (`g_fp`):** Groups identical Morgan vectors/connectivity keys (`783` groups across 784 drugs).
- **`cv_scaffold` (`g_scaffold`):** Groups shared non-acyclic Bemis-Murcko scaffolds (`563` groups; acyclics as singletons; largest benzene `c1ccccc1` with 71 drugs).
- **`cv_cluster` (`g_cluster`):** Groups Butina clusters at `numpy.float64` Tanimoto distance `< 0.6` (`508` clusters, `376` singletons, largest `13` beta-lactams). Using `float64` instead of `float32` prevented 30 cluster mis-assignments (`DECISIONS.md` 2026-11-30).
- **`g_lock`:** Union of `g_fp` and `g_cluster` (`508` components; `g_scaffold` was excluded because benzene merged 71 drugs into a 121-drug super-component violating the 63-drug stop rule).

**Strict data isolation controls:**
1. All imputation (`SimpleImputer(strategy="median")` on descriptors) and column filtering (`TrainFitColumnSelector`) were fitted strictly on training folds.
2. Hyperparameter/candidate selection used inner-CV AUROC only (`5` inner `StratifiedGroupKFold` folds inside each outer-training partition).
3. Platt calibration and `T90%` threshold optimization used `cross_fit_platt` on inner OOF predictions, never touching outer-validation or test labels.
4. Both Step 9.11 (`locked_test`) and Step 9.12 (`temporal_test`) froze SHA-256-verified JSON manifests prior to loading test labels.

![Nested Cross-Validation Architecture](figures/fig05_nested_cv_architecture.png)
*Figure 5: Nested cross-validation, cross-fitted Platt calibration, and training-only threshold-selection architecture.*

---

## Chapter 5 — Feature Engineering and Molecular Representations

All features were computed label-blind from `smiles_model` (`src/07_features.py`, `src/step99_features.py`). Six representation arms were evaluated:
1. **`rdkit_path` (2,048 bits):** RDKit topological path fingerprint (`minPath=1`, `maxPath=7`, `numBitsPerFeature=2`, `countSimulation=False`).
2. **`ecfp4` (2,048 bits):** Morgan circular fingerprint (`radius=2`, `chirality=False`).
3. **`ecfp6` (2,048 bits):** Morgan circular fingerprint (`radius=3`, `chirality=False`).
4. **`maccs` (167 bits):** RDKit MACCS structural keys (`bit 0` always 0).
5. **`descriptors` (217 features):** Full `Descriptors.CalcMolDescriptors(mol)` 2D physicochemical set (`inf` mapped to `NaN`).
6. **`ecfp4_desc` (2,265 features):** Concatenation of `ecfp4` (`2,048` bits) and `descriptors` (`217` continuous features).

Inside every training fold, `RepresentationPreprocessor` applied median imputation **only to descriptor columns** (leaving binary fingerprint bits untouched) followed by `TrainFitColumnSelector`, which removed constant and exact-duplicate columns (`2,265 -> 2,166` features on `dev` $n=628$; `2,265 -> 2,149` on `temporal_train` $n=661$). Tree ensembles required no feature scaling, whereas Logistic Regression, RBF SVM, and MLP in Step 9.8B received fold-local `StandardScaler`.

![Feature Extraction and Preprocessing Architecture](figures/fig04_feature_architecture.png)
*Figure 6: Label-blind `ecfp4_desc` feature extraction from `smiles_model` and training-fold-only `RepresentationPreprocessor`.*

---

## Chapter 6 — Model Development and Experimental History

![Model Selection and Benchmarking Workflow](figures/fig07_selection_benchmark_workflow.png)
*Figure 7: Chronological progression of development-only modeling stages (Steps 9.4–9.10) on `dev` ($n = 628$).*

### 6.1 Initial Baselines and Expanded Fingerprints (Steps 9.4–9.6.5)
- **Step 9.4 (`E1–E5`, LightGBM fixed hyperparameters):** On `E3` (`ecfp4 + descriptors`, 500 trees, `lr=0.05`, `num_leaves=31`), mean 5-seed AUROC was `0.7106 ± 0.0075` (`cv_random`), `0.6820 ± 0.0106` (`cv_scaffold`), and `0.6362 ± 0.0080` (`cv_cluster`).
- **Step 9.5 (Nested HP tuning on `E3`):** A 20-config random search improved Brier (`~ -0.02`) but degraded `cv_cluster` AUROC (`0.6250` vs `0.6362`), and was rejected.
- **Steps 9.6.2–9.6.5 (`E6–E13` + Platt):** Among four newly generated 2,048-bit fingerprints (`E6–E13`, 600 fits), `E12` (RDKit Path) achieved `0.6760` (`cv_cluster`), `0.7138` (`cv_scaffold`), and `0.7367` (`cv_random`) uncalibrated AUROC—improving `+0.0398` AUROC over `E3` on `cv_cluster`. Step 9.6.4 diagnostics identified over-dispersed raw probabilities (calibration slope `0.34–0.37`, ECE `0.14–0.16`) and concentrated false positives in `diagnostic_agent=True` (`9/10`) and `is_new_v2=True` (`43/110` always-FP). Step 9.6.5 added inner-OOF Platt calibration, establishing **Baseline E12 + Platt** (`0.7346 ± 0.0051` random, `0.7122 ± 0.0076` scaffold, `0.6725 ± 0.0112` cluster).

### 6.2 Nested Optimization of E12 (Step 9.7)
Testing 10 structured LightGBM regularization configurations (`C0–C9`; 3,750 inner + 75 outer + 75 Platt fits; `3,986.9` s) yielded `0.7339 ± 0.0052` (random), `0.7086 ± 0.0123` (scaffold), and `0.6721 ± 0.0136` (cluster)—failing to improve over Baseline E12 + Platt (`0.7346 / 0.7122 / 0.6725`). The simpler baseline was retained (`DECISIONS.md` 2026-12-01).

### 6.3 Controlled Model-Family Benchmark on E12 (Step 9.8B)
Across 6 available model families (`lgbm_ref`, `logreg`, `rf`, `et`, `svm_rbf`, `mlp`; 16 configs; `6,000` inner + `450` outer + `450` Platt fits; `2,003.0` s; `xgboost` unavailable in `.venv` and skipped), **Extra Trees (`et`)** and **Random Forest (`rf`)** achieved the highest mean AUROC:
- `cv_random`: `et` `0.7499 ± 0.0022` (`+0.0152`, `5/5` seeds vs `lgbm_ref`), `rf` `0.7451 ± 0.0040`, `lgbm_ref` `0.7346 ± 0.0051`, `svm_rbf` `0.7285`, `logreg` `0.7117`, `mlp` `0.7005`.
- `cv_scaffold`: `et` `0.7210 ± 0.0081` (`+0.0088`, `5/5` seeds), `rf` `0.7124`, `lgbm_ref` `0.7122`, `svm_rbf` `0.7088`, `logreg` `0.6941`, `mlp` `0.6761`.
- `cv_cluster`: `rf` `0.6800 ± 0.0162` (`+0.0074`, `4/5` seeds), `svm_rbf` `0.6776`, `et` `0.6770 ± 0.0114` (`+0.0044`, `4/5` seeds), `lgbm_ref` `0.6725`, `logreg` `0.6591`, `mlp` `0.6173`.

### 6.4 Molecular Representation Benchmark (Step 9.9)
Crossing all 6 representations with `lgbm`, `rf`, and `et` (2 configs each = 36 candidates; `13,500` inner + `1,350` outer + `1,350` Platt fits; resumed run `1,542.4` s) revealed a strong representation-by-model interaction: **`ecfp4_desc + et`** led every scheme (`5/5` seeds over Step 9.6.5 Path+LGBM):
- `cv_random`: **AUROC `0.7710 ± 0.0073`**, AUPRC `0.8461 ± 0.0031`, Brier `0.1761`, ECE `0.0425`, MCC@0.5 `0.4146`.
- `cv_scaffold`: **AUROC `0.7458 ± 0.0088`**, AUPRC `0.8255 ± 0.0087`, Brier `0.1845`, ECE `0.0343`, MCC@0.5 `0.3501`.
- `cv_cluster`: **AUROC `0.6915 ± 0.0124`**, AUPRC `0.7753 ± 0.0108`, Brier `0.2008`, ECE `0.0419`, MCC@0.5 `0.2987`.

![Development AUROC Progression and Step 9.9 Heatmap](figures/fig14_model_and_rep_progression.png)
*Figure 8: (Left) Development AUROC progression across Steps 9.4–9.10. (Right) Step 9.9 `cv_cluster` mean Platt-calibrated AUROC across all 6 representations and 3 tree families.*

### 6.5 Selection-Aware Nested Validation & Robustness (Step 9.10)
Evaluating the full 36-candidate selection procedure without outer-fold leakage (reusing Step 9.9's 13,500 inner fits plus 375 inner + 75 outer + 375 cross-fitted Platt fits; `448.1` s) selected `ecfp4_desc + et` (`ET_0`/`ET_1`) most frequently (`16/25` random, `17/25` scaffold, `15/25` cluster). Selection-aware AUROC was `0.7553 ± 0.0128` (random), `0.7333 ± 0.0094` (scaffold), and `0.6720 ± 0.0153` (cluster)—`0.012–0.019` below fixed `ecfp4_desc + et` due to fold-level selection variance. Inner `T90%` thresholds (`0.492–0.502`) achieved outer sensitivity `0.9000 / 0.9074 / 0.8985` with specificity `0.4236 / 0.3736 / 0.3182`. Robustness audits showed higher error in `diagnostic_agent=True` (`76–90%`, $n=10$), `is_new_v2=True` (`53–57%`, $n=94$), `cluster_singleton` (`33–34%`, $n=304$), low ECFP4 Tanimoto similarity (`38.4%` at `<0.25` vs `11–15%` at `>=0.60`), and highest cross-seed probability SD quartile (`Q4` `37–42%` vs `Q1` `19–24%`).

![Step 9.10 Sensitivity vs Specificity Trade-Off](figures/fig15_threshold_tradeoff_step910.png)
*Figure 9: Step 9.10 selection-aware sensitivity versus specificity across target operating points (`T85%`, `T90%`, `T95%`, `T98%`) on `dev` ($n = 628$).*

### 6.6 Protocol Freeze and Locked-Test Evaluation (Step 9.11)
![Final Selected Model Architecture](figures/fig06_final_model_architecture.png)
*Figure 10: Final selected model architecture (`ecfp4_desc` $\to$ `RepresentationPreprocessor` $\to$ `ET_0` $\to$ Platt calibrator $\to$ `T90%` threshold & ECFP4 Tanimoto AD).*

![Step 9.11 Locked-Test Evaluation Protocol](figures/fig08_locked_test_protocol.png)
*Figure 11: Three-phase SHA-256-gated protocol for Step 9.11 locked-test evaluation.*

Before accessing `locked_test` ($n=156$), `frozen_protocol.json` (SHA-256 `e2ed338cb3c687e15315573953912572807258d76810329353a031dea4c7312e`) selected **`ecfp4_desc + et (ET_0)`** via highest grand mean inner-CV AUROC across all 75 dev folds (`0.724639 ± 0.036881`; #1 in every scheme). Five-fold `g_lock` OOF on all 628 dev drugs (`AUROC raw 0.6916`, `cross-fit Platt 0.6880`, `Brier 0.2009`) froze **`thr_s90 = 0.5012`** (dev OOF Sens `0.9020`, Spec `0.3045`) and **`ad_cutoff_p10 = 0.2321`**, followed by final Platt (`coef=1.1619`, `intercept=-0.1636`) and `ET_0` (`2,166` features) refitting (`final_dev_model.joblib`, SHA-256 `832f67e34aff2a806e6765d05f1b3d62e0d8a63be477666b63d677a4f0e4d5fe`).

Evaluated **once** on **`locked_test` (`n = 156`: 101 pos, 55 neg, prevalence `0.6474`)** with 2,000-replicate stratified bootstrap 95% CIs:
- **AUROC:** `0.6895` (`[0.6041, 0.7753]`) | **AUPRC:** `0.7953` (`[0.7344, 0.8579]`)
- **Brier:** `0.2063` (`[0.1831, 0.2289]`) | **LogLoss:** `0.6026` (`[0.5458, 0.6581]`) | **ECE (10 bins):** `0.0646` (`[0.0575, 0.1448]`) | **Slope / Intercept:** `0.8529 / -0.0941`
- **@`thr_s90` (`0.5012`) & `@0.5000`:** `TP=95, FP=39, TN=16, FN=6` → **Sens `0.9406`**, **Spec `0.2909`**, Prec `0.7090`, F1 `0.8085`, **MCC `0.3178`**, BalAcc `0.6158`, Acc `0.7115`.
- **AD coverage (`p10 = 0.2321`):** `128/156` (`82.1%`) inside AD (`AUROC 0.7027`) vs `28/156` (`17.9%`) outside (`AUROC 0.6438`).
- **Subgroup split:** `is_new_v2=False` ($n=127$) achieved `AUROC 0.7510` (`err@T90% 0.2283`), whereas `is_new_v2=True` ($n=29$) dropped to `AUROC 0.4706` (`err@T90% 0.5517`).

### 6.7 Version-Based New-Drug Evaluation (Step 9.12)
![Step 9.12 Version-Based New-Drug Protocol Correction](figures/fig09_temporal_protocol_correction.png)
*Figure 12: Step 9.12 protocol correction isolating `temporal_train` ($n = 661$) from `temporal_test` ($n = 123$) while disclosing the 29-drug `locked_test` overlap.*

Because `94` of `123` `temporal_test` drugs had `role="dev"` in Step 9.11, Step 9.12 froze `frozen_temporal_protocol.json` (SHA-256 `da8fa1dd5decf2ae61067da4978e54dddc1d624fb7030ecd82ed74988f562e34`) and retrained the frozen `ecfp4_desc + ET_0` architecture strictly on **`temporal_train` (`n = 661`: 464 pos, 197 neg, `70.20%` pos)** using `cv_temporal_s42` 5-fold `g_lock` OOF (`raw AUROC 0.7470`, `crossfit Platt 0.7409`, `2,149` features, frozen **`thr_s90 = 0.5471`**, **`ad_cutoff_p10 = 0.2449`**).

Evaluated **once** on **`temporal_test` (`n = 123`: 45 pos, 78 neg, prevalence `0.3659`)** (explicitly disclosing that `29` of `123` were previously evaluated in Step 9.11 `locked_test`, while `0` entered `temporal_train`):
- **AUROC:** `0.6214` (`[0.5197, 0.7143]`) | **AUPRC:** `0.4775` (`[0.3907, 0.6075]`, vs `0.3659` baseline)
- **Brier:** `0.3603` (`[0.3257, 0.3924]`) | **LogLoss:** `0.9889` (`[0.8972, 1.0762]`) | **ECE:** `0.3669` (`[0.3381, 0.4058]`) | **Slope / Intercept:** `0.5652 / -1.2407`
- **@`thr_s90` (`0.5471`):** `TP=42, FP=64, TN=14, FN=3` → **Sens `0.9333`**, **Spec `0.1795`**, Prec `0.3962`, F1 `0.5563`, **MCC `0.1575`**, BalAcc `0.5564`, Acc `0.4553`.
- **AD coverage (`p10 = 0.2449`):** `83/123` (`67.5%`) inside AD (`AUROC 0.5952`) vs `40/123` (`32.5%`) outside (`AUROC 0.6775`). Because `temporal_test` has now been examined, it cannot be reused as an untouched holdout for future model adjustments.

![Locked-Test vs Temporal-Holdout Calibration and Metric Comparison](figures/fig16_locked_vs_temporal_calibration.png)
*Figure 13: (Left) Reliability diagrams comparing Step 9.11 `locked_test` ($n=156$, `ECE=0.0646`) and Step 9.12 `temporal_test` ($n=123$, `ECE=0.3669`). (Right) Cross-cohort metric comparison across Step 9.11 Dev OOF, Step 9.11 Locked Test, and Step 9.12 Temporal Holdout.*

---

## Chapter 7 — Class-Imbalance Investigation (Step 10)

![Step 10 Class-Imbalance Benchmark Architecture](figures/fig10_imbalance_benchmark_arch.png)
*Figure 14: Step 10 paired 5-seed nested CV architecture evaluating five class-imbalance interventions strictly on `temporal_train` ($n = 661$).*

Motivated by low specificity (`0.2909` locked test; `0.1795` temporal holdout) and the `70.20%` positive rate in `temporal_train`, Step 10 tested whether class weighting or fold-local resampling improves minority-class discrimination on `temporal_train` (`n = 661`) across all 5 `cv_temporal_s42..s46` seeds (`750` `ET_0` fits; `123` `temporal_test` drugs untouched):

| Candidate | AUROC | AUPRC | Brier | ECE | Sens@0.50 | Spec@0.50 | MCC@0.50 | BalAcc@0.50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_baseline` (`class_weight=None`) | **0.7583±0.0084** | **0.8620±0.0110** | **0.1711** | 0.0434 | 0.9259 | 0.3381 | **0.3356** | 0.6320 |
| `B_balanced` (`"balanced"`) | 0.7540±0.0091 | 0.8584±0.0118 | 0.1724 | 0.0406 | 0.9216 | **0.3452** | 0.3346 | **0.6334** |
| `C_balanced_subsample` | 0.7540±0.0091 | 0.8584±0.0118 | 0.1724 | 0.0406 | 0.9216 | **0.3452** | 0.3346 | **0.6334** |
| `D_undersample` | 0.7406±0.0106 | 0.8532±0.0129 | 0.1769 | **0.0360** | 0.9155 | 0.3157 | 0.2937 | 0.6156 |
| `E_oversample` | 0.7526±0.0091 | 0.8579±0.0101 | 0.1734 | 0.0439 | **0.9263** | 0.3330 | 0.3315 | 0.6296 |

*Table 3: Step 10 five-seed calibrated outer OOF results on `temporal_train` ($n = 661$).*

**Key findings:**
- `B_balanced` and `C_balanced_subsample` produced **identical** results because `ET_0` uses `bootstrap=False` by default in `ExtraTreesClassifier`, making subsample weighting equivalent to global class weighting. Both lowered AUROC (`-0.0043 ± 0.0034`, `0/5` seeds improved) and `MCC@0.50` (`-0.0010`, `2/5` seeds) while increasing `Spec@0.50` by only `+0.0071 ± 0.0199` (`4/5` seeds).
- `D_undersample` degraded AUROC (`-0.0177 ± 0.0076`, `0/5` seeds) and `MCC@0.50` (`-0.0419 ± 0.0126`, `0/5` seeds) by discarding ~267 majority-class drugs per fold. `E_oversample` also trailed (`AUROC -0.0058 ± 0.0048`, `1/5` seeds).
- On `A_baseline`, threshold selection (`thr_s85=0.5992`: Sens `0.8603`, Spec `0.4954`, MCC `0.3782`; `thr_mcc=0.6216`: Sens `0.8073`, Spec `0.5472`; `thr_bal_acc=0.6951`: Sens `0.7138`, Spec `0.6640`) achieved substantial specificity gains without degrading probability ranking. Thus, class balancing alone did not reliably improve over `A_baseline`.

![Step 10 Class-Imbalance Benchmark Results](figures/fig17_step10_imbalance_results.png)
*Figure 15: Step 10 5-seed AUROC/AUPRC (left) and paired metric deltas vs `A_baseline` (right) on `temporal_train` ($n = 661$).*

---

## Chapter 8 — Temporal Cohort Provenance Audit (Step 10.1)

A read-only provenance audit (Step 10.1) established the exact origin of the `-33.61` percentage-point prevalence gap between `temporal_train` (`70.20%`) and `temporal_test` (`36.59%`):
1. **Source & `is_new_v2`:** Originated from sheet `version 2` of `Drug Induced Liver Injury Rank (DILIrank 2.0) Dataset  FDA.xlsx` (`SHA-256: 1ca1352f...`), where `is_new_v2 = (comment == "New")`. No approval-date column exists in the raw workbook; **Step 9.12 is a DILIrank-version-based new-drug holdout, not a verified drug-by-drug chronological split**.
2. **Raw source imbalance:** In raw `version 2`, the `300` `New` records comprise `21` vMost, `28` vLess, `120` vNo, and `131` Ambiguous—yielding **`28.99%` (`49/169`)** labeled positive prevalence versus **`63.84%` (`519/813`)** for `Unchanged + Revised` (`470/764` Unchanged + `49/49` Revised).
3. **Filtering amplification:** Scope exclusions (`-171`: `103` vNo vs `36` pos, `32` ambig) and Step 6 MW/dedup drops (`-75`: `35` neg vs `22` pos) disproportionately removed `vNo-DILI-concern` biologics/macromolecules/inorganics, raising both final cohorts by `+6.36` pp (`63.84% → 70.20%`) and `+7.60` pp (`28.99% → 36.59%`) while preserving the `33.61` pp gap.
4. **DILIrank vs DILIst:** `DILIst Supplementary Table.xlsx` (`SHA-256: 4331ee9d...`) was never imported or used in any `src/` script.

![Existing vs New Drug Positive Prevalence Comparison](figures/fig13_prevalence_comparison.png)
*Figure 16: Positive DILI prevalence across existing (`Unchanged`, `Unchanged+Revised`, `temporal_train`) and new (`Raw New`, `temporal_test`) cohorts.*

---

## Chapter 9 — Integrated Discussion

![Distribution Shift Conceptual Diagram](figures/fig11_distribution_shift_concepts.png)
*Figure 17: Conceptual distinction between prior-probability shift, covariate shift, and concept shift in DILIrank 2.0.*

1. **Why `ecfp4_desc + Extra Trees` led development CV:** Combining 2,048 circular substructural bits with 217 global physicochemical descriptors captured both toxicophoric fragments and whole-molecule properties (lipophilicity, size, polarity), while Extra Trees' randomized split selection resisted overfitting on sparse correlated columns better than LightGBM or MLP.
2. **Why `locked_test` (`0.6895`) matched `cv_cluster` (`0.6915`) while `temporal_test` dropped (`0.6214`):** `locked_test` was split by `g_lock` (`g_fp ∪ g_cluster`), so `cv_cluster` accurately predicted its generalization (`0.6895` vs `0.6915`). On `temporal_test`, out-of-AD (`< p10`) compounds nearly doubled (`32.5%` vs `17.9%`), and conflicting-label analogues (e.g., `Sarecycline` [0] vs `Minocycline` [1] at Tanimoto `0.729`; `Rifamycin` [0] vs `Rifampin` [1] at `0.697`) caused high-similarity false positives.
3. **Separating prior shift from AUROC loss:** Because AUROC is theoretically invariant to pure prior-probability shift $P(Y)$ when class-conditional score distributions $P(X|Y)$ remain fixed, the `-33.61` pp prevalence drop explains the **calibration collapse** (`ECE 0.3669`, `intercept -1.2407`, and lower AUPRC `0.4775`), whereas the **AUROC decline** (`0.6895 → 0.6214`) implicates **covariate shift** ($P(X)$) and/or **concept shift** ($P(Y|X)$) between older and newly added DILIrank 2.0 drugs—contributions that cannot be isolated without an independent prospective cohort.

---

## Chapter 10 — Limitations and Threats to Validity

1. **Sample size:** 784 labeled drugs (`628` dev, `156` locked test; `661` temporal train, `123` temporal test) limit statistical power, especially in small subgroups (`diagnostic_agent` $n=2$ in test; `is_new_v2=True` $n=29$ in `locked_test`).
2. **Class imbalance & low specificity:** At `T90%`, specificity was `0.2909` (`locked_test`) and `0.1795` (`temporal_test`), yielding high false-positive rates (`39/55` and `64/78` negatives).
3. **Missing biological/exposure covariates:** 2D structure omits daily dose, Cmax, hepatic metabolism, and patient-level susceptibility.
4. **Label uncertainty & exclusions:** 306 ambiguous drugs were excluded; DILIrank labels reflect retrospective FDA labeling rather than prospective clinical adjudication.
5. **Version-based rather than verified chronological split:** Raw workbook lacks approval dates; `Revised` drugs remain in `temporal_train`.
6. **Calibration fragility:** Platt scaling trained on 70.2% prevalence severely over-predicted risk on the 36.6% prevalence cohort (`ECE 0.3669`).
7. **Examined test sets & overlap:** Both `locked_test` and `temporal_test` have now been evaluated once (with 29 shared compounds) and cannot be reused for model selection; no clinical or prospective validation has been performed.

---

## Chapter 11 — Conclusion and Future Work

This project established a reproducible, leakage-free pipeline for structure-based DILI classification on FDA DILIrank 2.0, identifying **`ecfp4_desc + Extra Trees (ET_0)`** as the strongest development candidate and validating it on an untouched locked test (**AUROC `0.6895`**, `Sens@T90% 0.9406`, `Spec 0.2909`) and a corrected version-based new-drug holdout (**AUROC `0.6214`**, `Sens@T90% 0.9333`, `Spec 0.1795`, `ECE 0.3669`). Class weighting and random resampling did not improve over unweighted `ET_0`, and the provenance audit traced the temporal calibration shift to a `-33.61` pp source prevalence drop (`70.20% → 36.59%`). The resulting classifier is a **research-stage screening model**, not clinically validated.

**Recommended Future Work (ordered, without tuning on examined `temporal_test`):**
1. Acquire a genuinely independent external or future drug cohort for unbiased evaluation.
2. Quantify chemical-space covariate shift between DILIrank 1.0 and 2.0 additions.
3. Simulate prior-probability shift on development folds to test prevalence-aware calibration.
4. Evaluate post-hoc Bayesian prior-odds recalibration on permissible validation cohorts.
5. Incorporate biologically informative features (predicted hepatic transporters, metabolic reactivity, or dose proxies).
6. Advance uncertainty quantification and multi-metric applicability-domain gating.
7. Co-design sensitivity/specificity targets with toxicologists for specific early-discovery triage workflows.
8. Perform external DILIst validation only after strict InChIKey connectivity deduplication against DILIrank 2.0 (`AGENTS.md`).

---

## References

1. FDA Liver Toxicity Knowledge Base (LTKB). *Drug Induced Liver Injury Rank (DILIrank 2.0) Dataset*. U.S. Food and Drug Administration. Available at: https://www.fda.gov/science-research/liver-toxicity-knowledge-base-ltkb/drug-induced-liver-injury-rank-dilirank-20-dataset (Workbook `Drug Induced Liver Injury Rank (DILIrank 2.0) Dataset  FDA.xlsx`, downloaded 2026-11-01).
2. Olubamiwa AO, et al. DILIrank 2.0: An updated and expanded database for drug-induced liver injury risk based on FDA labeling and a literature review. *Drug Discovery Today*. 2025;30(11):104485.
3. Rogers D, Hahn M. Extended-connectivity fingerprints. *Journal of Chemical Information and Modeling*. 2010;50(5):742–754.
4. Landrum G, et al. *RDKit: Open-Source Cheminformatics Software* (version 2026.9.1). https://www.rdkit.org
5. Ke G, Meng Q, Finley T, et al. LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS)*. 2017;30:3146–3154.
6. Geurts P, Ernst D, Wehenkel L. Extremely randomized trees. *Machine Learning*. 2006;63(1):3–42.
7. Platt JC. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*. MIT Press; 1999:61–74.
8. He H, Garcia EA. Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering*. 2009;21(9):1263–1284.
9. Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*. 2006;7:91.
10. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*. 2011;12:2825–2830.
11. Butina D. Unsupervised data base clustering based on daylight's fingerprint and Tanimoto similarity: A fast and automated way to cluster small and large data sets. *Journal of Chemical Information and Computer Sciences*. 1999;39(4):747–750.
12. FDA Liver Toxicity Knowledge Base (LTKB). *Drug-Induced Liver Injury Severity and Toxicity (DILIst) Dataset*. `DILIst Supplementary Table.xlsx` (downloaded 2026-11-01; stored for external reference only, unused in primary pipeline).

---

## Appendices

### Appendix A — Complete Dataset Construction Waterfall
Verified in `src/01_labels.py`, `src/03d_resolve_and_scope.py`, `src/05_standardize.py`, `src/06_apply_cutoffs.py`, and `src/expected_counts.py`:
- Raw `version 2`: `1,336` (`568` pos, `414` neg, `354` ambig).
- Scope exclusions (`-171`: `118` biologic/polymer, `29` metal/inorganic, `20` radiotracer, `4` mixture) → `1,165` (`532` pos, `311` neg, `322` ambig).
- MW > 1,000 Da (`-55`: `13` pos, `27` neg, `15` ambig) → `1,110`.
- Label conflict (`-2`: Amphetamine/Dextroamphetamine sulfate) & Same-label dedup (`-18`: `9` pos, `8` neg, `1` ambig) → **`1,090`** (`509` pos, `275` neg, `306` ambig).

### Appendix B — Complete Model & Representation Benchmark Summary (Step 9.9, `cv_cluster` & `cv_random`)
- `ecfp4_desc + et`: `cv_random` `0.7710±0.0073`, `cv_scaffold` `0.7458±0.0088`, `cv_cluster` `0.6915±0.0124`.
- `rdkit_path + rf`: `cv_cluster` `0.6814±0.0155`; `rdkit_path + et`: `0.6812±0.0117`; `rdkit_path + lgbm`: `0.6716±0.0092`.
- `ecfp4 + et`: `0.6720±0.0133`; `ecfp6 + et`: `0.6691±0.0166`; `maccs + et`: `0.6666±0.0132`; `descriptors + et`: `0.6591±0.0099`.

### Appendix C — Hyperparameter Configuration (`ET_0`)
`n_estimators=500`, `max_features='sqrt'`, `min_samples_leaf=2`, `class_weight=None`, `bootstrap=False`, `random_state=42`, runtime override `n_jobs=1`.

### Appendix D — Validation Schemes & Fold Design
5 seeds (`42–46`) × 5 folds: `cv_random` (`g_fp`), `cv_scaffold` (`g_scaffold`), `cv_cluster` (`g_cluster` Tanimoto `0.6`), `cv_temporal` (`g_lock` on `temporal_train` $n=661$).

### Appendix E — Threshold and Calibration Methodology
Platt scaling via unregularized `LogisticRegression(C=inf, solver='lbfgs', max_iter=1000, tol=1e-8)` on logits clipped to `[1e-6, 1-1e-6]`; `T90%` maximizes specificity subject to `sensitivity >= 0.90` (tie-break highest threshold) on cross-fitted inner OOF probabilities.

### Appendix F — Final Confusion Matrices & Operating Points

| Cohort / Threshold | TP | FP | TN | FN | Sens | Spec | Prec | F1 | MCC | BalAcc | Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 9.11 Locked (`thr_s90=0.5012`) | 95 | 39 | 16 | 6 | 0.9406 | 0.2909 | 0.7090 | 0.8085 | 0.3178 | 0.6158 | 0.7115 |
| Step 9.11 Locked (`thr_s85=0.5621`) | 88 | 36 | 19 | 13 | 0.8713 | 0.3455 | 0.7097 | 0.7822 | 0.2564 | 0.6084 | 0.6859 |
| Step 9.12 Temporal (`thr_s90=0.5471`) | 42 | 64 | 14 | 3 | 0.9333 | 0.1795 | 0.3962 | 0.5563 | 0.1575 | 0.5564 | 0.4553 |
| Step 9.12 Temporal (`thr_050=0.5000`) | 43 | 65 | 13 | 2 | 0.9556 | 0.1667 | 0.3981 | 0.5621 | 0.1799 | 0.5611 | 0.4553 |
| Step 9.12 Temporal (`thr_s85=0.6098`) | 41 | 59 | 19 | 4 | 0.9111 | 0.2436 | 0.4100 | 0.5655 | 0.1911 | 0.5774 | 0.4878 |

### Appendix G — Stratified Bootstrap Confidence Intervals (`n=2,000`, `seed=42`)
- **Step 9.11 Locked Test:** AUROC `0.6895 [0.6041, 0.7753]`, AUPRC `0.7953 [0.7344, 0.8579]`, Brier `0.2063 [0.1831, 0.2289]`, LogLoss `0.6026 [0.5458, 0.6581]`, ECE `0.0646 [0.0575, 0.1448]`.
- **Step 9.12 Temporal Holdout:** AUROC `0.6214 [0.5197, 0.7143]`, AUPRC `0.4775 [0.3907, 0.6075]`, Brier `0.3603 [0.3257, 0.3924]`, LogLoss `0.9889 [0.8972, 1.0762]`, ECE `0.3669 [0.3381, 0.4058]`.

### Appendix H — Applicability-Domain Results (`p10` Training LOO ECFP4 Tanimoto)
- **Step 9.11 (`p10 = 0.2321`):** Inside (`128/156`, `82.1%`) AUROC `0.7027`, Err@T90% `0.2969`; Outside (`28/156`, `17.9%`) AUROC `0.6438`, Err@T90% `0.2500`.
- **Step 9.12 (`p10 = 0.2449`):** Inside (`83/123`, `67.5%`) AUROC `0.5952`, Err@T90% `0.5663`; Outside (`40/123`, `32.5%`) AUROC `0.6775`, Err@T90% `0.5000`.

### Appendix I — Step 10 Paired Deltas vs `A_baseline` (5 Seeds)
`B_balanced` / `C_balanced_subsample`: $\Delta\text{AUROC} = -0.0043\pm0.0034$ (`0/5`), $\Delta\text{MCC@0.50} = -0.0010\pm0.0181$ (`2/5`), $\Delta\text{Spec@0.50} = +0.0071\pm0.0199$ (`4/5`). `D_undersample`: $\Delta\text{AUROC} = -0.0177\pm0.0076$ (`0/5`). `E_oversample`: $\Delta\text{AUROC} = -0.0058\pm0.0048$ (`1/5`).

### Appendix J — Temporal Cohort Provenance Cross-Tabulation
Raw `version 2`: `Unchanged` (`987`: `192` vMost, `278` vLess, `294` vNo, `223` ambig), `Revised` (`49`: `4` vMost, `45` vLess, `0` vNo, `0` ambig), `New` (`300`: `21` vMost, `28` vLess, `120` vNo, `131` ambig). Final `parents_final.csv`: `temporal_train` (`661` = `621` Unchanged + `40` Revised), `temporal_test` (`123` `New`), `ambiguous` (`306` = `186` Unchanged + `120` New).

### Appendix K — Frozen Manifests & SHA-256 Hashes
- `DILIrank 2.0 .xlsx`: `1ca1352ff727af68e68e250eae2ed775bca8492335140ac0afd2233248694993`
- `DILIst .xlsx`: `4331ee9d16ae7641488161e4dc2c603c29e06baa8667dd16e7f3d635366e7e5e`
- `splits.csv`: `24b3b071430a00762acd13e087470daefa787569f1197b7727afb95a1f9e04c2`
- `parents_final.csv`: `4efe70b7fd64bf6c5cdf6f26bf51def332a698d706350582aa16b212653e914a`
- `step911/frozen_protocol.json`: `e2ed338cb3c687e15315573953912572807258d76810329353a031dea4c7312e`
- `step911/final_dev_model.joblib`: `832f67e34aff2a806e6765d05f1b3d62e0d8a63be477666b63d677a4f0e4d5fe`
- `step912/frozen_temporal_protocol.json`: `da8fa1dd5decf2ae61067da4978e54dddc1d624fb7030ecd82ed74988f562e34`
- `step912/temporal_train_model.joblib`: `469d70102338d497d777a827f2c761f4a4d7751c5292cd91ce1970c8f3416d34`

### Appendix L — Software Environment (`reports/env_check.txt`)
Python `3.12.10`, pandas `3.1.0`, numpy `2.5.4`, scikit-learn `1.9.1`, rdkit `2026.9.1`, lightgbm `4.7.0`, shap `0.54.1`, matplotlib `3.11.2`, pytest `9.2.0`.

### Appendix M — Git Commit History
`d7fafb5` Step 0 → `b78cb8f` Step 1 → `29e4a10` Step 3 → `ff0a36e` Step 4 → `857a05d` Steps 5–6 → `36fc293`/`6e1e750` Steps 6b–7 → `d70bb8b` Step 8 → `7e51d11` Step 9.6.5 → `73f0a4b` Step 9.7 → `4c05261` Step 9.8B → `e5bccc5` Step 9.9 → `7d26c77` Step 9.10 → `6d958cb` Step 9.11 → `91ea2a8` Step 9.12 → `733964d` Step 10.

### Appendix N — Integrity & Test-Suite Verification
Full suite verified at `566 passed in 63.19s` (`pytest -q -W error`) at commit `733964d`, with all protected artifact hashes verified unchanged.
