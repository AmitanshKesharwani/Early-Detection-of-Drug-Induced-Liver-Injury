r"""
src/10_class_imbalance_benchmark.py
===================================
CLI runner for Step 10 — Class-Imbalance & Distribution-Shift Benchmark
(temporal_train n=661 ONLY).

Usage:
    .\.venv\Scripts\python.exe -W error src/10_class_imbalance_benchmark.py --run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from step10_imbalance import run_step10_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Step 10 class-imbalance benchmark.")
    parser.add_argument("--run", action="store_true", help="Execute the 5-candidate x 5-seed benchmark.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "step10")
    args = parser.parse_args()

    if not args.run:
        parser.print_help()
        return 0

    rc = run_step10_benchmark(out_dir=args.out_dir)
    print(
        f"[Step 10] Complete: {rc['total_et_fits']} ET fits, "
        f"all_crossfit_platt_converged={rc['all_crossfit_platt_converged']}, "
        f"all_final_platt_converged={rc['all_final_platt_converged']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
