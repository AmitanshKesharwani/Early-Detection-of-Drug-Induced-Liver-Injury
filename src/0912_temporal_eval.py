r"""
src/0912_temporal_eval.py
=========================
CLI runner for Step 9.12 — Independent Temporal / New-Drug Evaluation.

Usage:
    .\.venv\Scripts\python.exe -W error src/0912_temporal_eval.py --run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from step912_temporal import (
    evaluate_temporal_test,
    fit_temporal_train_model,
    freeze_temporal_protocol,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Step 9.12 temporal/new-drug evaluation.")
    parser.add_argument("--run", action="store_true", help="Execute all three phases in order.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "step912")
    parser.add_argument("--step910-dir", type=Path, default=ROOT / "data" / "processed" / "step910")
    parser.add_argument("--step911-dir", type=Path, default=ROOT / "data" / "processed" / "step911")
    args = parser.parse_args()

    if not args.run:
        parser.print_help()
        return 0

    print("[Step 9.12] Phase 1: Freezing temporal evaluation protocol (temporal_train n=661)...")
    proto = freeze_temporal_protocol(out_dir=args.out_dir, step911_dir=args.step911_dir)
    print(
        f"[Step 9.12] Phase 1 complete: train={proto['temporal_training_cohort']['n_train']}, "
        f"test={proto['temporal_evaluation_cohort']['n_test']}"
    )

    print("[Step 9.12] Phase 2: Fitting temporal_train model, OOF Platt, thresholds, and AD cutoff...")
    meta = fit_temporal_train_model(out_dir=args.out_dir)
    print(
        f"[Step 9.12] Phase 2 complete: n_features_out={meta['n_features_out']}, "
        f"thr_s90={meta['thresholds']['thr_s90']['threshold']:.6f}, "
        f"ad_cutoff_p10={meta['ad_cutoff_p10']:.4f}"
    )

    print("[Step 9.12] Phase 3: Evaluating ONCE on temporal_test (n=123)...")
    rc = evaluate_temporal_test(
        out_dir=args.out_dir,
        step910_dir=args.step910_dir,
        step911_dir=args.step911_dir,
    )
    s = rc["temporal_test_summary"]
    print(
        f"[Step 9.12] Phase 3 complete: AUROC={s['auroc']:.4f} {s['auroc_ci95']}, "
        f"AUPRC={s['auprc']:.4f}, Sens@T90%={s['sens_s90']:.4f}, Spec@T90%={s['spec_s90']:.4f}, "
        f"MCC@T90%={s['mcc_s90']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
