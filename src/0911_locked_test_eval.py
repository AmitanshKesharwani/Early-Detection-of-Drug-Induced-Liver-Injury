r"""
src/0911_locked_test_eval.py
============================
CLI runner for Step 9.11 — Protocol Freeze, Final Development Model, and
Independent Locked-Test Evaluation.

Usage:
    .\.venv\Scripts\python.exe -W error src/0911_locked_test_eval.py --run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from step911_protocol import (
    evaluate_locked_test,
    fit_final_dev_model,
    freeze_protocol,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Step 9.11 protocol freeze and locked-test evaluation.")
    parser.add_argument("--run", action="store_true", help="Execute all three phases in order.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "step911")
    parser.add_argument("--step99-dir", type=Path, default=ROOT / "data" / "processed" / "step99")
    parser.add_argument("--step910-dir", type=Path, default=ROOT / "data" / "processed" / "step910")
    args = parser.parse_args()

    if not args.run:
        parser.print_help()
        return 0

    print("[Step 9.11] Phase 1: Freezing protocol (dev-only)...")
    proto = freeze_protocol(
        out_dir=args.out_dir,
        step99_dir=args.step99_dir,
        step910_dir=args.step910_dir,
    )
    cand = proto["selected_final_candidate"]
    print(
        f"[Step 9.11] Phase 1 complete: selected {cand['representation']} + {cand['family']} "
        f"({cand['config_id']}), grand_mean_inner_auroc={cand['grand_mean_inner_auroc']:.6f}"
    )

    print("[Step 9.11] Phase 2: Fitting final development model, OOF calibrator, and frozen thresholds...")
    meta = fit_final_dev_model(out_dir=args.out_dir, step99_dir=args.step99_dir)
    print(
        f"[Step 9.11] Phase 2 complete: n_features_out={meta['n_features_out']}, "
        f"thr_s90={meta['thresholds']['thr_s90']['threshold']:.6f}, "
        f"ad_cutoff_p10={meta['ad_cutoff_p10']:.4f}"
    )

    print("[Step 9.11] Phase 3: Evaluating ONCE on locked test (n = 156)...")
    rc = evaluate_locked_test(
        out_dir=args.out_dir,
        step99_dir=args.step99_dir,
        step910_dir=args.step910_dir,
    )
    s = rc["locked_test_summary"]
    print(
        f"[Step 9.11] Phase 3 complete: AUROC={s['auroc']:.4f} {s['auroc_ci95']}, "
        f"AUPRC={s['auprc']:.4f}, Sens@T90%={s['sens_s90']:.4f}, Spec@T90%={s['spec_s90']:.4f}, "
        f"MCC@T90%={s['mcc_s90']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
