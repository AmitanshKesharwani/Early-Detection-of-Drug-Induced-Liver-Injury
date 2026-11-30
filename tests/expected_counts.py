"""
tests/expected_counts.py
========================
Re-exports all expected counts from src/expected_counts.py.
Import path is explicit to avoid circular imports.
"""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# Import by explicit module name after path is set
import importlib as _il
_m = _il.import_module("expected_counts")

# Re-export everything
from importlib import import_module as _im  # noqa
_ec = _im("expected_counts")

RAW_TOTAL            = _ec.RAW_TOTAL
RAW_LABELED          = _ec.RAW_LABELED
RAW_POSITIVES        = _ec.RAW_POSITIVES
RAW_NEGATIVES        = _ec.RAW_NEGATIVES
RAW_AMBIGUOUS        = _ec.RAW_AMBIGUOUS
RAW_NEW_LABELED      = _ec.RAW_NEW_LABELED
RAW_NEW_POSITIVES    = _ec.RAW_NEW_POSITIVES
RAW_NEW_NEGATIVES    = _ec.RAW_NEW_NEGATIVES
RAW_OLDER_LABELED    = _ec.RAW_OLDER_LABELED
RAW_OLDER_POSITIVES  = _ec.RAW_OLDER_POSITIVES
RAW_OLDER_NEGATIVES  = _ec.RAW_OLDER_NEGATIVES
EXCLUSIONS_TOTAL     = _ec.EXCLUSIONS_TOTAL
IN_SCOPE_TOTAL       = _ec.IN_SCOPE_TOTAL
CANDIDATE_TOTAL      = _ec.CANDIDATE_TOTAL
FINAL_TOTAL          = _ec.FINAL_TOTAL
FINAL_LABELED        = _ec.FINAL_LABELED
FINAL_POSITIVES      = _ec.FINAL_POSITIVES
FINAL_NEGATIVES      = _ec.FINAL_NEGATIVES
FINAL_AMBIGUOUS      = _ec.FINAL_AMBIGUOUS
FINAL_NEW_TOTAL      = _ec.FINAL_NEW_TOTAL
FINAL_NEW_LABELED    = _ec.FINAL_NEW_LABELED
FINAL_NEW_POSITIVES  = _ec.FINAL_NEW_POSITIVES
FINAL_NEW_NEGATIVES  = _ec.FINAL_NEW_NEGATIVES
FINAL_OLDER_TOTAL    = _ec.FINAL_OLDER_TOTAL
FINAL_OLDER_LABELED  = _ec.FINAL_OLDER_LABELED
FINAL_OLDER_POSITIVES = _ec.FINAL_OLDER_POSITIVES
FINAL_OLDER_NEGATIVES = _ec.FINAL_OLDER_NEGATIVES
