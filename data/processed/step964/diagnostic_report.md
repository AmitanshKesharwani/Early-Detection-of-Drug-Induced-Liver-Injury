# Step 9.6.4 — E12 (RDKit Path + LightGBM) Diagnostic Report

Read-only analysis of the existing Step 9.6.3 out-of-fold predictions.
No models were trained; no predictions were regenerated.

## 1. Conventional classification metrics (threshold 0.5, mean ± SD over 5 seeds)

| Scheme | Accuracy | Precision | Sensitivity | Specificity | F1 | NPV | MCC | BalAcc | AUROC | AUPRC | Brier | LogLoss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cv_random | 0.7111±0.0070 | 0.7446±0.0071 | 0.8456±0.0087 | 0.4618±0.0224 | 0.7918±0.0047 | 0.6173±0.0123 | 0.3335 | 0.6537 | 0.7367±0.0063 | 0.8246±0.0058 | 0.2137±0.0023 | 0.7005±0.0068 |
| cv_scaffold | 0.7035±0.0052 | 0.7339±0.0037 | 0.8529±0.0121 | 0.4264±0.0155 | 0.7889±0.0049 | 0.6103±0.0143 | 0.3100 | 0.6397 | 0.7138±0.0078 | 0.8078±0.0064 | 0.2177±0.0044 | 0.6993±0.0151 |
| cv_cluster | 0.6844±0.0108 | 0.7116±0.0076 | 0.8647±0.0092 | 0.3500±0.0216 | 0.7807±0.0073 | 0.5823±0.0253 | 0.2512 | 0.6074 | 0.6760±0.0125 | 0.7757±0.0162 | 0.2305±0.0051 | 0.7300±0.0247 |

Definitions: TP = DILI-positive correctly predicted positive; TN = DILI-negative
correctly predicted negative; FP = DILI-negative predicted positive;
FN = DILI-positive predicted negative. All values computed from existing OOF
probabilities at threshold 0.5.

## 2. Confusion matrices (mean across 5 seeds; 628 drugs per seed)

| Scheme | TP | TN | FP | FN |
|---|---|---|---|---|
| cv_random | 345.0 (341–349) | 101.6 (95–106) | 118.4 (114–125) | 63.0 (59–67) |
| cv_scaffold | 348.0 (342–355) | 93.8 (89–98) | 126.2 (122–131) | 60.0 (53–66) |
| cv_cluster | 352.8 (347–357) | 77.0 (69–81) | 143.0 (139–151) | 55.2 (51–61) |

These are averages of five per-seed integer matrices over the SAME 628 drugs;
they are not 3,140 independent drugs.

The model is sensitivity-dominant: it detects ~86% of DILI-positive drugs but
correctly rejects only 35% (cluster) to 46% (random) of DILI-negative drugs.

## 3. Threshold sensitivity analysis (descriptive; 0.5 is the reference)

cv_cluster: sensitivity falls from 0.958 at threshold 0.20 to 0.632 at 0.80;
specificity rises from 0.210 to 0.610. MCC is nearly flat (0.23–0.27) across
the full range — no threshold materially improves overall classification.
Lowering the threshold to 0.20 catches ~4.4% more positives (sensitivity
0.865→0.958, i.e. ~5 more of the 55 missed positives per seed) at the cost of
~29 more false positives (FPR 0.650→0.790). Full table in threshold_analysis.csv.

Trade-off: each additional detected DILI-positive at low thresholds costs
roughly 5–6 additional false alarms under cluster CV. No threshold was
selected; the 0.5 reference is retained.

## 4. Calibration

| Scheme | Brier | LogLoss | ECE (10 bins) | Slope | Intercept |
|---|---|---|---|---|---|
| cv_random | 0.2137 | 0.7005 | 0.1508 | 0.370 | 0.187 |
| cv_scaffold | 0.2177 | 0.6993 | 0.1441 | 0.371 | 0.197 |
| cv_cluster | 0.2305 | 0.7300 | 0.1583 | 0.339 | 0.212 |

Brier score measures overall probabilistic prediction quality (discrimination
and calibration combined), not pure calibration. The calibration slope of
~0.34–0.37 (vs ideal 1.0) shows the model's probabilities are over-dispersed:
extreme predictions (near 0 and 1) are too confident. Positive intercept
(~0.19–0.21) indicates a base-rate shift. ECE was computed with 10 fixed
equal-width bins [0,0.1)…[0.9,1.0]; bin counts are recorded in
calibration_metrics.csv. Consequence: the raw 0.5 threshold operates at a
more liberal effective operating point than the probability scale suggests.

## 5. Per-drug error structure (cv_cluster)

| Category | Count |
|---|---|
| always_correct | 355 |
| always_FP (all 5 seeds) | 110 |
| always_FN (all 5 seeds) | 20 |
| intermittent FN | 79 |
| intermittent FP | 64 |

Notable: 110 always-FP include 9 of the 10 development-set diagnostic agents
(all iodinated dyes, tracers, and imaging agents; all labeled DILI-negative)
and 12 vitamins/hormones. 43/110 (39%) of always-FP are new-in-DILIrank-2.0
drugs (prevalence 15%). 0/20 always-FN are new drugs.

The 20 always-FN include several well-documented hepatotoxic drugs:
Acetaminophen (mean prob 0.14), Valproic acid (0.31), Verapamil (0.05),
Azithromycin (0.32), Erythromycin estolate (0.27), Perhexiline (0.11),
Paroxetine (0.18), Venlafaxine (0.10), Varenicline (0.34).

Highest probability variability across seeds: Methyldopa (SD 0.42),
Oxymetholone (0.34), Terbutaline (0.32), Ranolazine (0.32) — drugs near the
threshold whose classification flips between seeds.

## 6. Structural generalization

By Tanimoto similarity (ECFP4, dev compounds only): drugs in the most
structurally isolated quintile (mean max-similarity to training drugs 0.21)
have an error rate of 0.397 vs 0.230 for the least-isolated quintile
(max-sim 0.40). The false-POSITIVE rate shows the steepest isolation gradient
(0.29 isolated vs 0.13 connected); the false-negative rate shows a weaker,
non-monotone gradient (0.106 → 0.059 → 0.097). Drugs in singleton Butina
clusters have error rate 0.362 vs 0.268 for drugs in clusters of 3–10.

Interpretation: structural isolation (no close analogue in the training fold)
is associated with higher error, driven mainly by false positives among
structurally distinctive molecules — diagnostic agents, vitamins, and
new-in-v2 drugs. False negatives are NOT disproportionately associated with
structural isolation; the 20 always-FN drugs include several with close
structural analogues (e.g. beta-blockers, macrolides).

## 7. E12 vs E3 (fixed-parameter, paired over identical scheme/seed)

cv_cluster paired differences (E12 − E3):
- ΔAUROC +0.0398±0.0127, ΔAUPRC +0.0328±0.0104, ΔBrier −0.0207±0.0055,
  ΔLogLoss −0.0859±0.0165
- Δsensitivity +0.0387±0.0119, Δaccuracy +0.0255±0.0210, ΔF1 +0.0219±0.0138,
  ΔMCC +0.0544±0.0554, Δspecificity +0.0009±0.0388

Under cluster CV, E12's AUROC improvement is accompanied by a genuine
sensitivity gain (+3.9 points) with essentially unchanged specificity — the
improvement is not purely ranking; more DILI-positive drugs are detected at
the same threshold. Under cv_random, E12 trades sensitivity (−2.4 points)
for specificity (+2.2) with slightly lower accuracy; the AUROC gain there is
purely a ranking improvement. Under cv_scaffold, both improve (sens +0.7,
spec +2.6). No statistical significance is claimed from five seeds.

## 8. Distinguishing the result types

- Development cross-validation performance: all numbers above.
- Threshold-dependent classification: accuracy/sensitivity/specificity at 0.5.
- Threshold-independent discrimination: AUROC/AUPRC.
- Probability calibration: slope/intercept/ECE (over-dispersed probabilities).
- External generalization: NOT established. The locked test set has not been
  evaluated and must not be used to select thresholds or models.

## 9. Limitations

- Five seeds; no significance claims.
- Pooled OOF metrics compare probabilities from separately fitted fold models.
- Class imbalance (65% positive) means accuracy is dominated by the positive
  class; specificity on 220 negatives is the weakest axis.
- The diagnostic-agent false-positive cluster suggests label-noise or
  scope-related structure (diagnostic agents are labeled negative in
  DILIrank but are not therapeutic drugs); 9/10 being always-FP is a strong
  systematic effect, but no compound was removed or relabeled in this stage.
- Acetaminophen as always-FN is a known hard case: its DILI liability is
  metabolism/overdose-dependent, not encoded in its parent structure.

## 10. Recommendation

The E12 AUROC gain over E3 is real and consistent (cluster: 4 of 5 metrics
improved; E12 first on all 5 cluster seeds). Two development-side follow-ups
are indicated before locked-test evaluation:
1. A protocol amendment discussion about the diagnostic-agent false-positive
   cluster (9/10 always-FP) — whether diagnostic agents should be excluded
   from training (they are 10 dev drugs labeled negative), which would
   require user approval as it changes the training population.
2. Probability calibration (e.g. Platt/isotonic within-fold) to correct the
   0.34–0.37 slope, evaluated as a separate experiment before any threshold
   decision.
No threshold change is recommended from this stage.
