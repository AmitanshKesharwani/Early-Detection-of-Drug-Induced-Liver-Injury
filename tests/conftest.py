"""
tests/conftest.py
=================
Inserts src/ into sys.path so all test files can do
    from expected_counts import ...
without try/except or "tests." prefix.
"""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
