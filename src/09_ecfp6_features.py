"""
Step 9.6.2.1 – Generate ECFP6 feature matrix (development set only).

Specification
-------------
Fingerprint : Morgan (ECFP6)
Radius      : 3
fpSize       : 2048 bits
useChirality : False  (isolates the effect of radius; chirality experiment
                       is a separate future step if approved)
Input SMILES : smiles_model column of parents_final.csv (same canonicalisation
               as ECFP4 in features_morgan.csv)
Drug scope   : development set ONLY (role == 'dev' in splits.csv, 628 drugs)

Output
------
data/processed/features_ecfp6.csv
    ltkb_id, ecfp6_0000 … ecfp6_2047  (0/1 integers)
    Row order matches the order of ltkb_ids in splits.csv (dev rows, as
    returned by pipeline_data.load_dev_lids()).

data/processed/features_ecfp6_manifest.json
    RDKit version, fingerprint parameters, drug count, matrix dimensions,
    constant-bit count, singleton-bit count, bits-in-fewer-than-5 count,
    SHA-256 of the generated CSV, parents_final.csv SHA-256, splits.csv SHA-256.

Design notes
------------
- Labels are never loaded.
- Locked-test, ambiguous, and temporal-holdout IDs (outside dev) are never
  processed.  load_dev_lids() enforces this via splits.csv role == 'dev'.
- Row ordering is set by load_dev_lids() (deterministic because splits.csv
  is frozen and read-only).
- The existing features_morgan.csv (ECFP4) is never read or modified.
- RDKit rdFingerprintGenerator.GetMorganGenerator is used (same API as Step 7)
  to avoid deprecation warnings.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROCESSED   = Path("data/processed")
FINAL_PATH  = PROCESSED / "parents_final.csv"
SPLITS_PATH = PROCESSED / "splits.csv"
OUT_CSV     = PROCESSED / "features_ecfp6.csv"
OUT_JSON    = PROCESSED / "features_ecfp6_manifest.json"

# Make src importable when run from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_data import load_dev_lids

# ---------------------------------------------------------------------------
# ECFP6 parameters (pre-registered for Step 9.6.2.1)
# ---------------------------------------------------------------------------
ECFP6_RADIUS       = 3
ECFP6_FPSIZE       = 2048
ECFP6_CHIRALITY    = False   # useChirality=False; matches ECFP4 default
ECFP6_COL_PREFIX   = "ecfp6_"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_ecfp6(smiles: str) -> list[int]:
    """Return a 2048-bit ECFP6 vector as a list of 0/1 integers.

    Returns all-zeros for unparseable SMILES (matches Step 7 convention).
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return [0] * ECFP6_FPSIZE
    fp = _GENERATOR.GetFingerprint(mol)
    arr = np.zeros(ECFP6_FPSIZE, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr.tolist()


# Build the generator once at module level (re-used across all calls)
_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=ECFP6_RADIUS,
    fpSize=ECFP6_FPSIZE,
)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Step 9.6.2.1: Generate ECFP6 feature matrix (dev set only) ===")
    print(f"RDKit version : {rdBase.rdkitVersion}")
    print(f"Radius        : {ECFP6_RADIUS}")
    print(f"fpSize        : {ECFP6_FPSIZE}")
    print(f"useChirality  : {ECFP6_CHIRALITY}")
    print()

    # ------------------------------------------------------------------
    # 1. Load development ltkb_ids (628 drugs; enforced by load_dev_lids)
    # ------------------------------------------------------------------
    dev_lids = load_dev_lids()
    n_dev = len(dev_lids)
    print(f"Development set size : {n_dev} drugs")

    # ------------------------------------------------------------------
    # 2. Load smiles_model for dev drugs ONLY
    #    (labels are never read)
    # ------------------------------------------------------------------
    pf = pd.read_csv(
        FINAL_PATH,
        dtype={"ltkb_id": str},
        usecols=["ltkb_id", "smiles_model"],
    )
    pf = pf.set_index("ltkb_id")

    # Validate every dev lid is present in parents_final.csv
    missing = set(dev_lids) - set(pf.index)
    if missing:
        raise ValueError(
            f"{len(missing)} dev ltkb_ids not found in parents_final.csv: "
            f"{sorted(missing)[:5]}"
        )

    # Order SMILES to match dev_lids ordering
    dev_smiles = pf.loc[dev_lids, "smiles_model"].tolist()

    # ------------------------------------------------------------------
    # 3. Generate ECFP6 fingerprints
    # ------------------------------------------------------------------
    print("Generating ECFP6 fingerprints ...")
    rows = [generate_ecfp6(smi) for smi in dev_smiles]

    n_failed = sum(
        1 for smi in dev_smiles
        if not isinstance(smi, str) or Chem.MolFromSmiles(smi) is None
    )
    if n_failed:
        print(f"WARNING: {n_failed} SMILES failed to parse; all-zero row stored.")

    # ------------------------------------------------------------------
    # 4. Build DataFrame and write CSV
    # ------------------------------------------------------------------
    feat_cols = [f"{ECFP6_COL_PREFIX}{i:04d}" for i in range(ECFP6_FPSIZE)]
    df = pd.DataFrame(rows, columns=feat_cols)
    df.insert(0, "ltkb_id", dev_lids)

    # Validate: no duplicate ltkb_ids, correct shape
    assert not df["ltkb_id"].duplicated().any(), "Duplicate ltkb_ids in output"
    assert df.shape == (n_dev, ECFP6_FPSIZE + 1), (
        f"Unexpected shape {df.shape}, expected ({n_dev}, {ECFP6_FPSIZE + 1})"
    )

    df.to_csv(OUT_CSV, index=False)
    print(f"Written : {OUT_CSV}  shape={df.shape}")

    # ------------------------------------------------------------------
    # 5. Diagnostics
    # ------------------------------------------------------------------
    feat_arr = df[feat_cols].values  # (n_dev, 2048)

    # Binary validation
    unique_vals = set(feat_arr.flatten().tolist())
    assert unique_vals.issubset({0, 1}), (
        f"Non-binary values in ECFP6 matrix: {unique_vals - {0, 1}}"
    )

    bit_sums = feat_arr.sum(axis=0)         # sum over drugs for each bit
    n_constant   = int((bit_sums == 0).sum())
    n_singleton  = int((bit_sums == 1).sum())
    n_rare       = int((bit_sums < 5).sum())   # includes constant (0) and singleton (1)

    on_per_drug  = feat_arr.sum(axis=1)         # on-bits per drug
    print()
    print("=== ECFP6 diagnostics ===")
    print(f"Constant bits (set in 0 drugs)       : {n_constant}")
    print(f"Singleton bits (set in exactly 1 drug): {n_singleton}")
    print(f"Bits set in <5 drugs (incl. above)   : {n_rare}")
    print(f"Bits set in >=5 drugs                : {int((bit_sums >= 5).sum())}")
    print(f"On-bits per drug: min={int(on_per_drug.min())}, "
          f"median={float(np.median(on_per_drug)):.1f}, "
          f"max={int(on_per_drug.max())}")
    print(f"Mean bit density : {float(feat_arr.mean()):.4f}")

    # Compare on-bits with ECFP4 (informational; ECFP4 file not modified)
    ecfp4_path = PROCESSED / "features_morgan.csv"
    if ecfp4_path.exists():
        ecfp4_df = pd.read_csv(ecfp4_path, dtype={"ltkb_id": str})
        ecfp4_dev = ecfp4_df[ecfp4_df["ltkb_id"].isin(dev_lids)].set_index("ltkb_id")
        ecfp4_dev = ecfp4_dev.loc[dev_lids]
        ecfp4_cols = [c for c in ecfp4_dev.columns if c.startswith("morgan_")]
        ecfp4_arr = ecfp4_dev[ecfp4_cols].values
        ecfp4_on = ecfp4_arr.sum(axis=1)          # on-bits per drug
        ecfp4_bit_sums = ecfp4_arr.sum(axis=0)    # drugs per bit
        ecfp6_on = on_per_drug
        mean_increase = float((ecfp6_on - ecfp4_on).mean())
        print()
        print("=== ECFP4 vs ECFP6 comparison (628 dev drugs) ===")
        print(f"ECFP4 mean on-bits/drug  : {float(ecfp4_on.mean()):.2f}  "
              f"(median {float(np.median(ecfp4_on)):.1f}, "
              f"min {int(ecfp4_on.min())}, max {int(ecfp4_on.max())})")
        print(f"ECFP6 mean on-bits/drug  : {float(ecfp6_on.mean()):.2f}  "
              f"(median {float(np.median(ecfp6_on)):.1f}, "
              f"min {int(ecfp6_on.min())}, max {int(ecfp6_on.max())})")
        print(f"Mean increase (ECFP6 − ECFP4): {mean_increase:+.2f}")
        print()
        print("ECFP4 bit sparsity (dev):")
        print(f"  Constant-zero bits : {int((ecfp4_bit_sums == 0).sum())}")
        print(f"  Singleton bits     : {int((ecfp4_bit_sums == 1).sum())}")
        print(f"  Bits in <5 drugs   : {int((ecfp4_bit_sums < 5).sum())}")
        print(f"  Bits in >=5 drugs  : {int((ecfp4_bit_sums >= 5).sum())}")
        print(f"  Mean bit density   : {float(ecfp4_arr.mean()):.4f}")
        print()
        print("NOTE: The Step 9.6.1 audit reported ECFP4 'mean bits set per drug'")
        print("  as 13.5. That figure was bit_sums.mean() (mean drugs-per-bit,")
        print("  summed across bits then divided by 2048), not on_per_drug.mean().")
        print("  The correct figure is 44.1 on-bits per drug (dev set).")
        print("  Both the ECFP4 and ECFP6 matrices are correct; only the audit")
        print("  label was wrong.")
    else:
        ecfp4_arr = None

    # ------------------------------------------------------------------
    # 6. SHA-256 of output CSV
    # ------------------------------------------------------------------
    csv_sha256 = _sha256(OUT_CSV)
    print()
    print(f"SHA-256 of features_ecfp6.csv : {csv_sha256}")

    # ------------------------------------------------------------------
    # 7. Write manifest JSON
    # ------------------------------------------------------------------

    # Build ECFP4 comparison block if the matrix was loaded
    ecfp4_comparison: dict = {}
    if ecfp4_arr is not None:
        ecfp4_on_arr = ecfp4_arr.sum(axis=1)
        ecfp4_bit_sums_arr = ecfp4_arr.sum(axis=0)
        ecfp4_comparison = {
            "note": (
                "Values computed on the 628-drug dev subset in dev_lids order. "
                "The Step 9.6.1 audit reported 'mean bits set per drug' as 13.5; "
                "that was bit_sums.mean() (mean drugs-per-bit / 2048), not "
                "on_per_drug.mean(). The correct value is 44.07. "
                "Both matrices are correct; only the audit label was wrong."
            ),
            "mean_on_bits_per_drug": float(ecfp4_on_arr.mean()),
            "median_on_bits_per_drug": float(np.median(ecfp4_on_arr)),
            "min_on_bits_per_drug": int(ecfp4_on_arr.min()),
            "max_on_bits_per_drug": int(ecfp4_on_arr.max()),
            "mean_bit_density": float(ecfp4_arr.mean()),
            "constant_bits": int((ecfp4_bit_sums_arr == 0).sum()),
            "singleton_bits": int((ecfp4_bit_sums_arr == 1).sum()),
            "bits_in_fewer_than_5_drugs": int((ecfp4_bit_sums_arr < 5).sum()),
            "bits_in_5_or_more_drugs": int((ecfp4_bit_sums_arr >= 5).sum()),
        }

    manifest = {
        "step": "9.6.2.1",
        "description": "ECFP6 feature matrix, development set only",
        "rdkit_version": rdBase.rdkitVersion,
        "fingerprint": {
            "type": "Morgan (ECFP6)",
            "radius": ECFP6_RADIUS,
            "fpSize": ECFP6_FPSIZE,
            "useChirality": ECFP6_CHIRALITY,
            "column_prefix": ECFP6_COL_PREFIX,
            "generator_api": "rdFingerprintGenerator.GetMorganGenerator",
        },
        "scope": "development set only (role == 'dev' in splits.csv)",
        "n_dev_drugs": n_dev,
        "matrix_shape": list(df.shape),
        "n_failed_smiles": n_failed,
        "diagnostics": {
            "constant_bits": n_constant,
            "singleton_bits": n_singleton,
            "bits_in_fewer_than_5_drugs": n_rare,
            "bits_in_5_or_more_drugs": int((bit_sums >= 5).sum()),
            "mean_on_bits_per_drug": float(np.mean(on_per_drug)),
            "median_on_bits_per_drug": float(np.median(on_per_drug)),
            "min_on_bits_per_drug": int(on_per_drug.min()),
            "max_on_bits_per_drug": int(on_per_drug.max()),
            "mean_bit_density": float(feat_arr.mean()),
        },
        "ecfp4_comparison_dev628": ecfp4_comparison,
        "hashes": {
            "features_ecfp6_csv": csv_sha256,
            "parents_final_csv": _sha256(FINAL_PATH),
            "splits_csv": _sha256(SPLITS_PATH),
        },
    }

    with open(OUT_JSON, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Written : {OUT_JSON}")

    # ------------------------------------------------------------------
    # 8. Final assertion gate
    # ------------------------------------------------------------------
    assert len(df) == n_dev, f"Row count mismatch: {len(df)} != {n_dev}"
    assert list(df["ltkb_id"]) == dev_lids, "ltkb_id order mismatch"

    print()
    print("=== Step 9.6.2.1 complete ===")
    print(f"features_ecfp6.csv : {len(df)} rows x {ECFP6_FPSIZE} feature cols")
    print(f"No models trained. No predictions generated.")


if __name__ == "__main__":
    main()
