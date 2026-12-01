"""
src/095_tune.py
================
CLI wrapper for the Step 9.5 nested hyperparameter tuning run.

Importing this module does NOT start any training.  Training only begins
when the script is executed with an explicit --run flag:

    .\\.venv\\Scripts\\python.exe src/095_tune.py --run

Without --run the script prints usage and exits with code 2, so accidental
execution (including during import or collection by test frameworks) can
never launch the 5,050-fit experiment.
"""

import sys

USAGE = (
    "Step 9.5 nested hyperparameter tuning (E3).\n"
    "This run performs 2 schemes x 5 seeds x 5 outer folds x 20 configs "
    "x 5 inner fits + 50 outer refits = 5,050 LightGBM fits.\n"
    "Expected duration: ~50-80 minutes.\n"
    "Refuses to overwrite existing completed blocks; resumes cleanly.\n"
    "\n"
    "To start: python src/095_tune.py --run\n"
)


def _main() -> int:
    if "--run" not in sys.argv[1:]:
        print(USAGE)
        return 2
    from tune_runner import main
    main()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
