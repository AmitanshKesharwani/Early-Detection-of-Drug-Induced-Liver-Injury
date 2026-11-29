# Early-Detection-of-Drug-Induced-Liver-Injury

Drug-level prediction of Drug-Induced Liver Injury (DILI) concern from chemical structure using DILIrank 2.0.

## Current Dataset Counts (`data/processed/parents_final.csv`)
- **Raw DILIrank 2.0**: 1,336 drugs (982 labeled: 568 positive, 414 negative; 354 ambiguous)
- **Scope exclusions** (`scope_exclusions.csv`): 170 drugs
- **In-scope candidates** (`parents_candidate.csv`): 1,166 drugs
- **Final dataset** (`parents_final.csv`): 1,091 unique drugs
  - **Labeled**: 784 drugs (509 positive, 275 negative)
  - **Ambiguous**: 307 drugs
  - **AUPRC baseline (positive rate)**: 64.92 % (509 / 784)
  - **Temporal holdout (`is_new_v2 == True`)**: 243 total, 123 labeled (45 positive, 78 negative; baseline 36.6 %)
  - **Older drugs (`is_new_v2 == False`)**: 848 total, 661 labeled (464 positive, 197 negative; positive rate 70.2 %)
