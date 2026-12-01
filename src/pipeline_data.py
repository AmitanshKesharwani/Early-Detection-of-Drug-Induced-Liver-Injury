"""
src/pipeline_data.py
====================
Data-loading and fold-construction utilities for Step 9.

Functions
---------
load_dev_data(features, label_col)
    Join development-row features and labels from frozen files,
    validating ltkb_id alignment throughout.

load_feature_block(path, prefix)
    Load one feature CSV, validate ltkb_id uniqueness, return feature
    matrix aligned to the given ltkb_id sequence.

get_fold_indices(splits_df, dev_lids, scheme, seed)
    Return a list of 5 (train_positions, val_positions) pairs derived
    from the frozen splits.csv.  Positions are integer indices into the
    dev_lids array; ltkb_id identity is used for assignment, not row order.

EXPERIMENT_FEATURES
    Dict mapping experiment id -> list of (path, column_prefix) pairs
    for E1-E5.

Notes
-----
- Frozen splits are NEVER regenerated.
- All fold construction uses existing column values from splits.csv.
- Locked-test and ambiguous rows are excluded by filtering on role == 'dev'.
- Temporal_role is not used here (temporal experiment is a separate step).
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

PROCESSED = Path("data/processed")
SPLITS_PATH  = PROCESSED / "splits.csv"
FINAL_PATH   = PROCESSED / "parents_final.csv"
MORGAN_PATH  = PROCESSED / "features_morgan.csv"
MACCS_PATH   = PROCESSED / "features_maccs.csv"
DESC_PATH    = PROCESSED / "features_descriptors.csv"
ECFP6_PATH      = PROCESSED / "features_ecfp6.csv"
ATOMPAIR_PATH   = PROCESSED / "features_atompair.csv"
TORSION_PATH    = PROCESSED / "features_torsion.csv"
RDKIT_PATH_PATH = PROCESSED / "features_rdkit_path.csv"

VALID_SCHEMES = ("cv_random", "cv_scaffold", "cv_cluster")
VALID_SEEDS   = (42, 43, 44, 45, 46)
N_FOLDS       = 5
N_DEV         = 628          # pre-registered; assertion guard

# ---------------------------------------------------------------------------
# Experiment feature definitions
# ---------------------------------------------------------------------------
# Each entry is a list of (feature_csv_path, column_prefix) pairs.
# Columns with that prefix (and 'ltkb_id') are loaded from the CSV.
EXPERIMENT_FEATURES: dict[str, list[tuple[Path, str]]] = {
    "E1": [(MORGAN_PATH, "morgan_")],
    "E2": [(DESC_PATH,   "desc_")],
    "E3": [(MORGAN_PATH, "morgan_"), (DESC_PATH, "desc_")],
    "E4": [(MACCS_PATH,  "maccs_")],
    "E5": [(MACCS_PATH,  "maccs_"),  (DESC_PATH, "desc_")],
    # Step 9.6.2.1: ECFP6 (radius=3, 2048 bits, chirality=False)
    "E6": [(ECFP6_PATH,     "ecfp6_")],
    # Step 9.6.2.1: ECFP6 + RDKit 2D descriptors
    "E7": [(ECFP6_PATH,     "ecfp6_"),    (DESC_PATH, "desc_")],
    # Step 9.6.2.2: AtomPair hashed bit-vector (2048 bits, chirality=False)
    "E8":  [(ATOMPAIR_PATH,  "ap_")],
    # Step 9.6.2.2: AtomPair + RDKit 2D descriptors
    "E9":  [(ATOMPAIR_PATH,  "ap_"),       (DESC_PATH, "desc_")],
    # Step 9.6.2.3: Topological Torsion (2048 bits, chirality=False, countSim=False)
    "E10": [(TORSION_PATH,      "tt_")],
    # Step 9.6.2.3: Topological Torsion + RDKit 2D descriptors
    "E11": [(TORSION_PATH,      "tt_"),          (DESC_PATH, "desc_")],
    # Step 9.6.2.4: RDKit Path fingerprint (2048 bits, countSim=False)
    "E12": [(RDKIT_PATH_PATH,   "rdkit_path_")],
    # Step 9.6.2.4: RDKit Path fingerprint + RDKit 2D descriptors
    "E13": [(RDKIT_PATH_PATH,   "rdkit_path_"),  (DESC_PATH, "desc_")],
}

EXPERIMENT_STATUS = {
    "E1":  "secondary",
    "E2":  "secondary",
    "E3":  "primary",
    "E4":  "secondary",
    "E5":  "secondary",
    "E6":  "secondary",   # Step 9.6.2.1: ECFP6 fingerprint only
    "E7":  "secondary",   # Step 9.6.2.1: ECFP6 + descriptors
    "E8":  "secondary",   # Step 9.6.2.2: AtomPair fingerprint only
    "E9":  "secondary",   # Step 9.6.2.2: AtomPair + descriptors
    "E10": "secondary",   # Step 9.6.2.3: Topological Torsion only
    "E11": "secondary",   # Step 9.6.2.3: Topological Torsion + descriptors
    "E12": "secondary",   # Step 9.6.2.4: RDKit Path fingerprint only
    "E13": "secondary",   # Step 9.6.2.4: RDKit Path fingerprint + descriptors
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class DevData(NamedTuple):
    """Container for development-set features and labels aligned by ltkb_id."""
    ltkb_ids: list[str]     # canonical ordering, length N_DEV
    X: np.ndarray           # (N_DEV, n_features) float64
    y: np.ndarray           # (N_DEV,) int  {0, 1}
    feature_names: list[str]


def load_feature_block(
    path: Path | str,
    prefix: str,
    target_lids: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Load one feature CSV and return an array aligned to target_lids.

    Parameters
    ----------
    path : path to feature CSV (must have an 'ltkb_id' column)
    prefix : column prefix identifying feature columns (e.g. 'morgan_')
    target_lids : ordered list of ltkb_ids to align to.
        The caller is responsible for supplying only appropriate ltkb_ids.
        For modelling, use load_dev_lids() as the source.
        See also: load_dev_features() which enforces dev-only loading.

    Returns
    -------
    X : (len(target_lids), n_features) float64 array
    feature_names : list of feature column names
    """
    df = pd.read_csv(path, dtype={"ltkb_id": str})

    # validate ltkb_id uniqueness
    if df["ltkb_id"].duplicated().any():
        raise ValueError(f"Duplicate ltkb_id values in {path}")

    # validate that every target ltkb_id is present
    missing = set(target_lids) - set(df["ltkb_id"])
    if missing:
        raise ValueError(
            f"{len(missing)} ltkb_ids from target set missing in {path}: "
            f"{sorted(missing)[:5]}..."
        )

    feat_cols = [c for c in df.columns if c.startswith(prefix)]
    if not feat_cols:
        raise ValueError(f"No columns with prefix '{prefix}' found in {path}")

    # align to target_lids (uses explicit join, never assumes row order)
    df = df.set_index("ltkb_id")
    X = df.loc[target_lids, feat_cols].to_numpy(dtype=np.float64)

    return X, feat_cols


def build_feature_matrix(
    experiment: str,
    target_lids: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Concatenate feature blocks for the given experiment.

    Parameters
    ----------
    experiment : one of 'E1', 'E2', 'E3', 'E4', 'E5'
    target_lids : ordered ltkb_id sequence to align features to

    Returns
    -------
    X : (len(target_lids), total_features) float64
    feature_names : combined list of feature column names
    """
    if experiment not in EXPERIMENT_FEATURES:
        raise ValueError(
            f"Unknown experiment '{experiment}'. "
            f"Valid experiments: {sorted(EXPERIMENT_FEATURES)}"
        )
    blocks, all_names = [], []
    for path, prefix in EXPERIMENT_FEATURES[experiment]:
        X_block, names = load_feature_block(path, prefix, target_lids)
        blocks.append(X_block)
        all_names.extend(names)

    X = np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]

    # sanity check: no duplicate feature names across blocks
    if len(all_names) != len(set(all_names)):
        seen: set[str] = set()
        dups = [n for n in all_names if n in seen or seen.add(n)]  # type: ignore[func-returns-value]
        raise ValueError(f"Duplicate feature names across blocks: {dups[:5]}")

    return X, all_names


def _get_dev_lid_set() -> frozenset[str]:
    """Return the frozenset of development ltkb_ids from splits.csv."""
    sp = pd.read_csv(SPLITS_PATH, dtype={"ltkb_id": str},
                     usecols=["ltkb_id", "role"])
    return frozenset(sp.loc[sp["role"] == "dev", "ltkb_id"])


def load_dev_features(
    experiment: str,
    dev_lids: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Build feature matrix for development-set drugs only.

    Enforces that every ltkb_id in dev_lids has role 'dev' in splits.csv.
    Raises ValueError if any supplied ltkb_id is locked-test or ambiguous.

    This is the preferred entry point for all Step 9 model-fitting code.
    Use load_feature_block() only for synthetic tests or other non-modelling
    purposes where the caller-supplied IDs are intentionally not from the
    development set.

    Parameters
    ----------
    experiment : one of 'E1', 'E2', 'E3', 'E4', 'E5'
    dev_lids   : ordered list of development ltkb_ids (from load_dev_lids())

    Returns
    -------
    X : (len(dev_lids), n_features) float64 feature matrix
    feature_names : list of feature column names
    """
    allowed = _get_dev_lid_set()
    forbidden = [lid for lid in dev_lids if lid not in allowed]
    if forbidden:
        raise ValueError(
            f"{len(forbidden)} ltkb_id(s) are not development-set drugs: "
            f"{forbidden[:5]}"
        )
    return build_feature_matrix(experiment, dev_lids)


def load_splits() -> pd.DataFrame:
    """Load splits.csv; validate it exists and has the expected structure."""
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(f"splits.csv not found at {SPLITS_PATH}")
    sp = pd.read_csv(SPLITS_PATH, dtype={"ltkb_id": str})
    required = {"ltkb_id", "role"}
    missing = required - set(sp.columns)
    if missing:
        raise ValueError(f"splits.csv missing columns: {missing}")
    return sp


def load_dev_lids() -> list[str]:
    """Return ordered list of development-set ltkb_ids from splits.csv."""
    sp  = load_splits()
    dev = sp[sp["role"] == "dev"]
    if len(dev) != N_DEV:
        raise ValueError(
            f"Expected {N_DEV} dev rows in splits.csv, found {len(dev)}"
        )
    # deduplicate guard
    if dev["ltkb_id"].duplicated().any():
        raise ValueError("Duplicate ltkb_id values in dev rows of splits.csv")
    return dev["ltkb_id"].tolist()


def load_labels(target_lids: list[str]) -> np.ndarray:
    """Load binary labels (0/1) for the given ltkb_ids from parents_final.csv.

    Raises if any label is missing or not in {0, 1}.
    """
    pf = pd.read_csv(FINAL_PATH, dtype={"ltkb_id": str},
                     usecols=["ltkb_id", "label"])
    pf = pf.set_index("ltkb_id")

    missing = set(target_lids) - set(pf.index)
    if missing:
        raise ValueError(f"Labels missing for {len(missing)} ltkb_ids")

    y_raw = pf.loc[target_lids, "label"].values
    if np.isnan(y_raw).any():
        raise ValueError(
            "NaN labels found — ambiguous drugs must not be in the target set"
        )
    y = y_raw.astype(int)
    unexpected = set(y) - {0, 1}
    if unexpected:
        raise ValueError(f"Unexpected label values: {unexpected}")
    return y


def get_fold_indices(
    splits_df: pd.DataFrame,
    dev_lids: list[str],
    scheme: str,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 5 (train_positions, val_positions) pairs from frozen splits.

    Positions are integer indices into dev_lids (0-based).
    Uses ltkb_id identity for assignment — never assumes row order.

    Parameters
    ----------
    splits_df : the full splits.csv DataFrame
    dev_lids  : ordered list of dev ltkb_ids (from load_dev_lids())
    scheme    : 'cv_random', 'cv_scaffold', or 'cv_cluster'
    seed      : one of 42, 43, 44, 45, 46

    Returns
    -------
    List of 5 (train_pos_array, val_pos_array) tuples
    """
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"scheme must be one of {VALID_SCHEMES}, got '{scheme}'")
    if seed not in VALID_SEEDS:
        raise ValueError(f"seed must be one of {VALID_SEEDS}, got {seed}")

    col = f"{scheme}_s{seed}"
    if col not in splits_df.columns:
        raise ValueError(f"Column '{col}' not found in splits.csv")

    dev_rows = splits_df[splits_df["role"] == "dev"].copy()
    dev_rows = dev_rows.set_index("ltkb_id")

    # map each dev_lid to its position in dev_lids
    lid_to_pos: dict[str, int] = {lid: i for i, lid in enumerate(dev_lids)}

    # validate all dev_lids are present in splits_df
    missing = set(dev_lids) - set(dev_rows.index)
    if missing:
        raise ValueError(
            f"dev_lids contains {len(missing)} ltkb_ids not in splits_df"
        )

    # read fold assignments and validate
    fold_values = pd.to_numeric(dev_rows.loc[dev_lids, col], errors="coerce")
    n_blank = fold_values.isna().sum()
    if n_blank:
        raise ValueError(
            f"{n_blank} dev drugs have blank fold assignment in '{col}'"
        )

    result: list[tuple[np.ndarray, np.ndarray]] = []
    all_val_positions: list[int] = []

    for fold in range(N_FOLDS):
        val_lids  = [lid for lid in dev_lids
                     if fold_values.loc[lid] == fold]
        train_lids = [lid for lid in dev_lids
                      if fold_values.loc[lid] != fold]

        if not val_lids:
            raise ValueError(f"Fold {fold} in '{col}' has no validation rows")
        if not train_lids:
            raise ValueError(f"Fold {fold} in '{col}' has no training rows")

        val_pos   = np.array([lid_to_pos[l] for l in val_lids],   dtype=np.intp)
        train_pos = np.array([lid_to_pos[l] for l in train_lids], dtype=np.intp)

        # no overlap
        overlap = set(val_pos) & set(train_pos)
        if overlap:
            raise ValueError(
                f"Fold {fold} train/val overlap: {len(overlap)} positions"
            )

        result.append((train_pos, val_pos))
        all_val_positions.extend(val_pos.tolist())

    # every dev drug appears in exactly one validation fold
    if sorted(all_val_positions) != list(range(len(dev_lids))):
        counts = {i: all_val_positions.count(i) for i in range(len(dev_lids))
                  if all_val_positions.count(i) != 1}
        raise ValueError(
            f"Not every dev drug appears exactly once across validation folds. "
            f"Problem positions (expected count 1): {dict(list(counts.items())[:5])}"
        )

    return result
