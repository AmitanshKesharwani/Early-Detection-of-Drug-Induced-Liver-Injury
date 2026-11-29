"""
tests/expected_counts.py
========================
Centralized expected row and label counts for the DILI pipeline tests.
"""

# Raw / resolved DILIrank 2.0 counts (Step 1 & Step 3)
RAW_TOTAL = 1336
RAW_LABELED = 982
RAW_POSITIVES = 568
RAW_NEGATIVES = 414
RAW_AMBIGUOUS = 354

RAW_NEW_LABELED = 169
RAW_NEW_POSITIVES = 49
RAW_NEW_NEGATIVES = 120

RAW_OLDER_LABELED = 813
RAW_OLDER_POSITIVES = 519
RAW_OLDER_NEGATIVES = 294

# Scope exclusions & candidate pool (Step 3d & Step 5)
EXCLUSIONS_TOTAL = 170
IN_SCOPE_TOTAL = 1166
CANDIDATE_TOTAL = 1166

# Final deduplicated dataset (Step 6: parents_final.csv) & feature tables (Step 7)
FINAL_TOTAL = 1091
FINAL_LABELED = 784
FINAL_POSITIVES = 509
FINAL_NEGATIVES = 275
FINAL_AMBIGUOUS = 307

# Temporal holdout split in parents_final.csv (is_new_v2)
FINAL_NEW_TOTAL = 243
FINAL_NEW_LABELED = 123
FINAL_NEW_POSITIVES = 45
FINAL_NEW_NEGATIVES = 78

FINAL_OLDER_TOTAL = 848
FINAL_OLDER_LABELED = 661
FINAL_OLDER_POSITIVES = 464
FINAL_OLDER_NEGATIVES = 197
