# Early Detection of Drug-Induced Liver Injury Using Machine Learning

**A machine learning study for identifying potential drug-induced liver injury (DILI) from molecular structure and physicochemical properties.**

## Overview

Drug-Induced Liver Injury (DILI) is a major concern in drug development and clinical pharmacovigilance. Identifying compounds with potential hepatotoxic effects at an early stage can help prioritize further investigation and support safer drug development.

This project investigates the use of machine learning to predict DILI risk using molecular representations and physicochemical descriptors derived from drug structures.

The study uses the **FDA Drug-Induced Liver Injury Rank (DILIrank 2.0) dataset** and evaluates multiple molecular representations, machine learning algorithms, validation strategies, calibration methods, and class-imbalance approaches.

Rather than focusing solely on predictive performance, the project emphasizes rigorous experimental design, leakage prevention, reproducibility, model calibration, chemical-space generalization, and evaluation on a version-based new-drug cohort.

> **Important:** This is a research prototype, not a clinically validated diagnostic tool. Its predictions must not be used as a substitute for clinical assessment or regulatory evaluation.

---

## Research Objectives

The primary objectives are:

1. Construct a reproducible dataset for binary DILI prediction from DILIrank 2.0.
2. Investigate molecular fingerprints and physicochemical descriptors as predictive features.
3. Compare multiple machine learning algorithms under consistent experimental conditions.
4. Evaluate generalization using random, scaffold-based, and chemical-cluster-based validation.
5. Investigate nested cross-validation, model selection, probability calibration, and threshold optimization.
6. Evaluate a final development model on a separately defined locked-test cohort.
7. Investigate generalization to drugs newly added in DILIrank 2.0.
8. Study whether class-imbalance handling improves predictive performance.
9. Examine dataset provenance, cohort composition, and distribution shift.

---

## Dataset

### Data Source

The primary dataset is the **FDA Drug-Induced Liver Injury Rank (DILIrank 2.0)** dataset.

Official source:

https://www.fda.gov/science-research/liver-toxicity-knowledge-base-ltkb/drug-induced-liver-injury-rank-dilirank-20-dataset

DILIrank provides qualitative assessments of drugs based on their potential to cause liver injury.

### Label Construction

The original DILIrank categories are converted into a binary classification problem:

| Original category | Binary label |
|---|---|
| Most-DILI-concern | Positive (DILI) |
| Less-DILI-concern | Positive (DILI) |
| No-DILI-concern | Negative (Non-DILI) |
| Ambiguous | Excluded from binary modeling |

Ambiguous drugs are retained in the dataset documentation but excluded from binary model training and evaluation.

### Final Dataset Composition

After data processing and exclusions, the final dataset contains **1,090 drug records**.

| Category | Number of drugs |
|---|---:|
| Positive (DILI) | 509 |
| Negative (Non-DILI) | 275 |
| Ambiguous | 306 |
| **Total** | **1,090** |

The binary modeling cohort therefore contains 784 labeled drugs.

### Temporal Cohort Composition

The dataset distinguishes between drugs marked as existing and drugs marked as new in DILIrank 2.0.

| Cohort | Positive | Negative | Total | Positive prevalence |
|---|---:|---:|---:|---:|
| Existing drugs | 464 | 197 | 661 | 70.20% |
| New drugs | 45 | 78 | 123 | 36.59% |

The new-drug cohort is substantially more negative-heavy than the existing-drug cohort.

**Important methodological clarification:** The temporal partition is based on the DILIrank 2.0 version-change designation (`comment == "New"`), not verified drug-by-drug approval dates. It should therefore be interpreted as a version-based new-drug holdout rather than a strictly chronological prospective validation.

---

## Methodology

The project follows a staged experimental workflow, with explicit separation between development, locked-test, and version-based new-drug evaluation.

### 1. Molecular Representation

Molecular structures are converted into machine-readable features.

The investigated representations include:

- RDKit topological/path fingerprints.
- Morgan fingerprints (ECFP4 and ECFP6).
- MACCS structural keys.
- Physicochemical descriptors.
- Combined ECFP4 fingerprints and physicochemical descriptors.

The final selected representation was:

**ECFP4 + physicochemical descriptors**

### 2. Machine Learning Algorithms

The model-development experiments investigated multiple algorithm families, including:

- LightGBM
- Random Forest
- Extra Trees
- Logistic Regression
- Support Vector Machine
- Multi-Layer Perceptron

The final selected model configuration was:

**Extra Trees with ECFP4 fingerprints and physicochemical descriptors.**

### 3. Validation Strategies

Three development validation schemes were investigated:

| Validation scheme | Purpose |
|---|---|
| Random | Evaluates performance under randomized data partitioning |
| Scaffold | Tests generalization across different molecular scaffolds |
| Cluster | Tests generalization across chemically grouped compounds |

Nested cross-validation was used for model selection and performance estimation.

The inner folds were used for candidate selection and associated training procedures, while outer folds provided held-out development predictions.

Preprocessing and feature selection were restricted to the corresponding training folds to prevent information leakage.

### 4. Probability Calibration

Platt scaling was investigated to improve the reliability of predicted probabilities.

Calibration models were fitted using out-of-fold predictions rather than predictions from samples used to fit the corresponding base estimator.

### 5. Threshold Optimization

The default probability threshold of 0.50 was not treated as the only operating point.

Additional thresholds were investigated to explore sensitivity-oriented operating conditions, including:

- T85: Target sensitivity of 85%.
- T90: Target sensitivity of 90%.
- T95: Target sensitivity of 95%.
- T98: Target sensitivity of 98%.

Threshold selection was performed using development-only out-of-fold predictions.

### 6. Applicability Domain

An applicability-domain analysis was performed using molecular similarity.

ECFP4 Tanimoto similarity was used to assess how structurally similar an evaluated compound was to the training compounds.

This analysis provides an indication of chemical-space coverage and helps investigate whether prediction errors are associated with structural novelty.

---

## Experimental Development

The project progressed through several stages of model development and evaluation.

| Stage | Investigation |
|---|---|
| Steps 0–8 | Dataset acquisition, label construction, molecular processing, and split construction |
| Steps 9.4–9.6 | Baseline model development and molecular fingerprint experiments |
| Step 9.8 | Benchmarking multiple machine learning model families |
| Step 9.9 | Comparison of molecular representations and model configurations |
| Step 9.10 | Selection-aware validation, threshold optimization, and robustness analysis |
| Step 9.11 | Protocol freeze, final development model, and locked-test evaluation |
| Step 9.12 | Version-based new-drug evaluation and research-history documentation |
| Step 10 | Class-imbalance and distribution-shift benchmark |
| Step 10.1 | Dataset provenance and class-imbalance origin audit |

Each stage was documented to preserve experimental decisions, artifacts, and the reasoning behind subsequent investigations.

---

## Final Model Evaluation

### Locked-Test Evaluation — Step 9.11

The Step 9.11 final development model was trained using the 628-drug development cohort and evaluated on a separate 156-drug locked-test cohort.

| Metric | Result |
|---|---:|
| AUROC | 0.6895 |
| AUPRC | 0.7953 |
| Brier Score | 0.2063 |
| Log Loss | 0.6026 |
| Expected Calibration Error | 0.0646 |

At the frozen T90 threshold of approximately 0.5012:

| Metric | Result |
|---|---:|
| Sensitivity | 0.9406 |
| Specificity | 0.2909 |
| Precision | 0.7090 |
| F1-score | 0.8085 |
| MCC | 0.3178 |
| Balanced Accuracy | 0.6158 |

These results show that the model achieved high sensitivity but relatively low specificity. The operating point therefore favors identifying positive cases at the cost of more false positives.

### Version-Based New-Drug Evaluation — Step 9.12

A separate model was retrained exclusively on the 661-drug existing cohort. Calibration, threshold selection, and applicability-domain calculations were also restricted to that cohort.

The resulting model was evaluated on the 123 drugs marked as new in DILIrank 2.0.

| Metric | Result |
|---|---:|
| AUROC | 0.6214 |
| AUPRC | 0.4775 |
| Brier Score | 0.3603 |
| Log Loss | 0.9889 |
| Expected Calibration Error | 0.3669 |

At the frozen T90 threshold of approximately 0.5471:

| Metric | Result |
|---|---:|
| Sensitivity | 0.9333 |
| Specificity | 0.1795 |
| Precision | 0.3962 |
| F1-score | 0.5563 |
| MCC | 0.1575 |
| Balanced Accuracy | 0.5564 |

The results indicate weaker discrimination and substantially poorer probability calibration on the version-based new-drug cohort.

This evaluation is especially important because it highlights the challenges of transferring a model from an existing-drug cohort to a cohort with a different class distribution and potentially different chemical and label characteristics.

**Evaluation overlap disclosure:** Of the 123 drugs in this evaluation, 29 were also members of the Step 9.11 locked-test cohort, while 94 were previously assigned to the Step 9.11 development cohort. The Step 9.12 model was retrained without any of the 123 evaluation drugs. However, the earlier Step 9.11 results on the 29 overlapping drugs should not be interpreted as an independent replication.

---

## Class-Imbalance Investigation — Step 10

The project investigated whether explicit class-balancing techniques could improve model performance.

Five configurations were compared:

| Configuration | Strategy |
|---|---|
| A | Original unweighted baseline |
| B | Class weighting: balanced |
| C | Class weighting: balanced subsample |
| D | Random undersampling |
| E | Random oversampling |

All experiments used the 661-drug training cohort and development cross-validation.

### Results

| Strategy | AUROC | AUPRC | Sensitivity | Specificity | MCC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.7583 | 0.8620 | 0.9259 | 0.3381 | 0.3356 |
| Balanced | 0.7540 | 0.8584 | 0.9216 | 0.3452 | 0.3346 |
| Balanced subsample | 0.7540 | 0.8584 | 0.9216 | 0.3452 | 0.3346 |
| Undersampling | 0.7406 | 0.8532 | 0.9155 | 0.3157 | 0.2937 |
| Oversampling | 0.7526 | 0.8579 | 0.9263 | 0.3330 | 0.3315 |

The unweighted baseline achieved the strongest overall AUROC, AUPRC, and MCC among the evaluated configurations.

Class weighting produced a small increase in specificity at the 0.50 threshold but did not improve overall discrimination. Random undersampling and oversampling also failed to provide a consistent improvement.

The `balanced` and `balanced_subsample` configurations produced identical results because the evaluated Extra Trees configuration used `bootstrap=False`.

**Conclusion:** Explicit class balancing did not reliably improve model performance in this experiment. This does not establish that class imbalance is the sole explanation for the model's limitations.

---

## Dataset Provenance and Distribution-Shift Findings — Step 10.1

A read-only provenance audit investigated why the existing and new-drug cohorts had substantially different class distributions.

The audit established that:

- The `is_new_v2` indicator is derived from the DILIrank 2.0 `comment` field.
- The new cohort contains 300 raw DILIrank additions, while the existing cohort contains 1,036 unchanged or revised entries.
- The original source workbook does not provide drug-level approval dates.
- The raw labeled existing cohort had a positive prevalence of 63.84%.
- The raw labeled new cohort had a positive prevalence of 28.99%.
- After project-specific exclusions and processing, these prevalences became 70.20% and 36.59%, respectively.

The class-prevalence difference therefore existed before the project's molecular filtering and modeling stages.

This suggests that the observed performance deterioration on the new-drug cohort cannot be attributed simply to the choice of class-balancing strategy.

Possible contributing factors include:

- Prior probability shift.
- Differences in molecular feature distributions.
- Chemical-space differences.
- Differences in label composition or label reliability.
- Changes in the relationship between molecular structure and DILI outcomes.

The audit does not independently establish which of these factors caused the performance deterioration.

---

## Key Findings

The major findings of this research are:

1. **Molecular representation matters:** Combining ECFP4 fingerprints with physicochemical descriptors produced a strong candidate during development benchmarking.

2. **Validation strategy matters:** Performance differed across random, scaffold, and cluster-based validation, demonstrating the importance of evaluating chemical generalization rather than relying solely on random splits.

3. **Sensitivity-specificity trade-off:** The selected model achieved high sensitivity at its sensitivity-oriented threshold, but specificity remained comparatively low.

4. **Calibration does not automatically generalize:** The version-based new-drug evaluation showed substantial deterioration in probability calibration.

5. **Class balancing was not a universal solution:** Weighting and resampling did not consistently outperform the original unweighted baseline.

6. **Cohort composition matters:** The existing and new-drug cohorts had markedly different class prevalences even before project-specific filtering.

7. **Chemical-space generalization remains challenging:** Applicability-domain and error analyses suggest that molecular similarity and chemical novelty can be relevant to prediction reliability, although these analyses do not establish causation.

8. **Experimental isolation is essential:** Separate training, calibration, threshold-selection, and evaluation boundaries were maintained to reduce leakage and optimistic performance estimates.

---

## Limitations

Several limitations should be considered when interpreting the findings:

- The dataset is relatively small for a complex drug-safety prediction task.
- Binary conversion combines the Most-DILI-concern and Less-DILI-concern categories, potentially obscuring differences in severity.
- Ambiguous records are excluded from binary modeling.
- DILIrank labels represent curated assessments and may not capture every clinical circumstance or patient-specific risk factor.
- The version-based new-drug cohort is not a verified drug-by-drug chronological cohort.
- The existing and new-drug cohorts have substantially different class distributions.
- The new-drug evaluation contains only 123 drugs.
- Twenty-nine new-drug evaluation records overlap with the earlier locked-test cohort, although none was used to fit the Step 9.12 model.
- Performance on this dataset does not establish clinical utility or prospective effectiveness.
- Additional independent external validation is necessary before any practical application.

The temporal evaluation should be interpreted as evidence of limited generalization to a version-based new-drug cohort, not as a definitive prospective clinical validation.

---

## Reproducibility and Experimental Integrity

Reproducibility and data isolation were important principles throughout the project.

The experimental workflow incorporated:

- Frozen dataset split assignments.
- Training-fold-only preprocessing.
- Nested cross-validation for model selection.
- Out-of-fold predictions for calibration and threshold selection.
- Separate locked-test evaluation.
- Separate retraining for version-based new-drug evaluation.
- Checksums for important frozen protocols and model artifacts.
- Paired comparisons using matching sample and fold identifiers.
- Automated unit and integrity tests.
- Git-based version control and documented experimental decisions.

The temporal evaluation was performed using a separately trained model that excluded the entire temporal-test cohort from model fitting, calibration, threshold selection, and applicability-domain construction.

The Step 10.1 provenance investigation was read-only and did not modify the underlying experimental data.

---

## Repository Structure

The repository contains source code, tests, data, experimental outputs, and research documentation.

```text
Early-Detection-of-Drug-Induced-Liver-Injury/
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│       ├── step95/
│       ├── step963/
│       ├── step98/
│       ├── step99/
│       ├── step910/
│       ├── step911/
│       ├── step912/
│       └── step10/
│
├── src/
│   ├── 01_labels.py
│   ├── 08_splits.py
│   ├── step910_utils.py
│   ├── step911_protocol.py
│   ├── step10_imbalance.py
│   └── ...
│
├── tests/
│
├── docs/
│   ├── figures/
│   ├── COMPLETE_TRAINING_AND_TESTING_HISTORY.md
│   ├── FINAL_PROJECT_REPORT.md
│   ├── FINAL_PROJECT_REPORT.docx
│   └── FINAL_PROJECT_REPORT.pdf
│
├── DECISIONS.md
├── progress_report.md
├── README.md
└── ...
```

*The structure above is representative. Refer to the actual repository for the complete and current file listing.*

### Important Documentation

| File | Purpose |
|---|---|
| `README.md` | Project overview and major findings |
| `DECISIONS.md` | Methodological decisions and their justifications |
| `progress_report.md` | Development progress and completed stages |
| `docs/COMPLETE_TRAINING_AND_TESTING_HISTORY.md` | Detailed history of model development and evaluation |
| `docs/FINAL_PROJECT_REPORT.md` | Comprehensive final research report |

---

## Running the Project

The project was developed using Python and scientific machine-learning libraries.

Key dependencies used in the experiments include:

- Python
- NumPy
- pandas
- scikit-learn
- RDKit
- LightGBM
- Matplotlib

The exact package versions used by individual experiments are documented in their corresponding run configurations and experiment artifacts.

To reproduce an experiment, first inspect its corresponding source script, configuration, and documentation. Use the frozen data splits and experiment-specific settings rather than regenerating the dataset partitions.

The experiment scripts are organized by development stage. Refer to the corresponding source files and `progress_report.md` for the exact execution sequence.

---

## Future Work

Potential directions for further research include:

- Validation on a genuinely independent, future or external drug cohort.
- More detailed investigation of chemical-space and covariate shift.
- Improved probability calibration under distribution shift.
- Investigation of cost-sensitive learning and alternative decision thresholds.
- Evaluation of molecular graph neural networks and pretrained molecular representations.
- Incorporation of additional biological and clinical information where reliable data are available.
- Improved uncertainty estimation and applicability-domain assessment.
- Investigation of DILI severity as a multi-class or ordinal prediction problem.
- Evaluation across additional datasets and independent research groups.

Any future model improvements informed by the already examined temporal-test results should be evaluated on a new independent cohort before claiming unbiased external performance.

---

## Conclusion

This project presents a structured investigation of machine learning for early DILI risk prediction using molecular fingerprints and physicochemical descriptors.

The experiments identify Extra Trees with ECFP4 and physicochemical descriptors as a promising development-stage configuration. However, the locked-test and version-based new-drug evaluations reveal important limitations in discrimination, specificity, calibration, and generalization.

The class-imbalance experiments further demonstrate that balancing the training classes does not necessarily improve predictive performance.

A central conclusion is that **good performance under development validation does not guarantee reliable generalization to new drugs**. Dataset provenance, cohort composition, chemical-space differences, calibration, and rigorous evaluation boundaries are all essential considerations in drug-safety machine learning.

The work provides a reproducible experimental foundation for further investigation rather than a clinically deployable DILI prediction system.

---

## Acknowledgements

This project uses the publicly available FDA DILIrank 2.0 dataset.

The work was undertaken as an academic machine-learning research project.

## Disclaimer

This repository is intended for academic and research purposes only. It does not provide medical advice, clinical diagnosis, or regulatory recommendations. Model predictions should not be used to make decisions about drug prescribing, patient treatment, or drug approval.
