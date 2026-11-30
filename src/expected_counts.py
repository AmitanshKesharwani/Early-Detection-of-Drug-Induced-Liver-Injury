"""
src/expected_counts.py
======================
Single source of truth for all expected row and label counts in the pipeline.
Every assertion in src/ and every test in tests/ must import from here.
Do not hard-code these numbers elsewhere.

Updated after Capreomycin sulfate exclusion (macromolecule_biologic_polymer).
"""

# Raw / resolved DILIrank 2.0 counts (Step 1 & Step 3)
RAW_TOTAL           = 1336
RAW_LABELED         = 982
RAW_POSITIVES       = 568
RAW_NEGATIVES       = 414
RAW_AMBIGUOUS       = 354

RAW_NEW_LABELED     = 169
RAW_NEW_POSITIVES   = 49
RAW_NEW_NEGATIVES   = 120

RAW_OLDER_LABELED   = 813
RAW_OLDER_POSITIVES = 519
RAW_OLDER_NEGATIVES = 294

# Scope exclusions & candidate pool (Step 3d & Step 5)
EXCLUSIONS_TOTAL = 171      # +1 for Capreomycin sulfate
IN_SCOPE_TOTAL   = 1165     # 1336 - 171
CANDIDATE_TOTAL  = 1165     # one row per in-scope drug

# Final deduplicated dataset (Step 6: parents_final.csv) & feature tables (Step 7)
FINAL_TOTAL      = 1090
FINAL_LABELED    = 784
FINAL_POSITIVES  = 509
FINAL_NEGATIVES  = 275
FINAL_AMBIGUOUS  = 306      # Capreomycin was ambiguous

# Temporal holdout split in parents_final.csv (is_new_v2)
FINAL_NEW_TOTAL      = 243   # unchanged
FINAL_NEW_LABELED    = 123
FINAL_NEW_POSITIVES  = 45
FINAL_NEW_NEGATIVES  = 78

FINAL_OLDER_TOTAL    = 847   # 1090 - 243
FINAL_OLDER_LABELED  = 661
FINAL_OLDER_POSITIVES = 464
FINAL_OLDER_NEGATIVES = 197
