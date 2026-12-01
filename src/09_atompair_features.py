"""
Step 9.6.2.2 – Generate AtomPair fingerprint feature matrix (development set only).

Specification
-------------
Fingerprint      : AtomPair (hashed, fixed-size binary bit-vector)
fpSize           : 2048 bits
minDistance      : 1 bond  (RDKit default)
maxDistance      : 30 bonds (RDKit default; 'maxPathLen-1')
includeChirality : False  (consistent with ECFP4 and ECFP6; enantiomers produce
                           identical bit vectors when this is False — confirmed
                           by API inspection in Step 9.6.2.2)
use2D            : True   (topological / bond-graph distances, not 3-D)
countSimulation  : False  (approved in Step 9.6.2.2 audit: conventional
                           presence/absence bit-vector — each atom-pair
                           feature activates exactly one bit regardless of
                           how many times that pair appears in the molecule.
                           This is directly comparable to ECFP4/6 and matches
                           the binary hashed AtomPair convention in the
                           cheminformatics literature.  countSimulation=True
                           was the initial RDKit default but was rejected
                           because it encodes approximate counts via secondary
                           bit-setting, inflating density and complicating
                           interpretation.)
Generator API    : rdFingerprintGenerator.GetAtomPairGenerator
                   (modern API; avoids deprecation warnings from the legacy
                    rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect)
Input SMILES     : smiles_model column of parents_final.csv (same canonicalisation
                   as ECFP4 in features_morgan.csv and ECFP6)
Drug scope       : development set ONLY (role == 'dev' in splits.csv, 628 drugs)

Representation note
-------------------
AtomPair fingerprints encode pairs of atoms along with the topological distance
(shortest-path length) between them and local atom invariants (atomic number,
degree, number of hydrogens, charge, in-ring status).  The hashed bit-vector
maps each (atom_i_invariant, atom_j_invariant, distance) triple to exactly one
bit in a fixed-size 2048-bit vector (countSimulation=False).  AtomPair encodes
global-topology information that ECFP4/6 (which are local-environment encodings)
do not capture directly.

Output
------
data/processed/features_atompair.csv
    ltkb_id, ap_0000 … ap_2047  (0/1 integers)
    Row order matches the order of ltkb_ids in splits.csv (dev rows, as
    returned by pipeline_data.load_dev_lids()).

data/processed/features_atompair_manifest.json
    RDKit version, all fingerprint parameters including countSimulation,
    drug count, matrix dimensions, sparsity diagnostics, SHA-256 of the
    generated CSV, parents_final.csv SHA-256, splits.csv SHA-256.

Design notes
------------
- Labels are never loaded.
- Locked-test, ambiguous, and temporal-holdout IDs (outside dev) are never
  processed.  load_dev_lids() enforces this via splits.csv role == 'dev'.
- Row ordering is set by load_dev_lids() (deterministic because splits.csv
  is frozen and read-only).
- No existing feature file is read or modified.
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
OUT_CSV     = PROCESSED / "features_atompair.csv"
OUT_JSON    = PROCESSED / "features_atompair_manifest.json"

# Make src importable when run from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_data import load_dev_lids

# ---------------------------------------------------------------------------
# AtomPair parameters (pre-registered for Step 9.6.2.2)
# ---------------------------------------------------------------------------
AP_FPSIZE            = 2048
AP_MIN_DISTANCE      = 1      # RDKit default
AP_MAX_DISTANCE      = 30     # RDKit default
AP_INCLUDE_CHIRALITY = False   # consistent with ECFP4 / ECFP6; enantiomers → same bits
AP_USE_2D            = True    # topological distances (not 3-D conformer)
AP_COUNT_SIMULATION  = False   # presence/absence only; each feature → exactly 1 bit
AP_COL_PREFIX        = "ap_"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Build the generator once at module level (re-used across all calls)
_GENERATOR = rdFingerprintGenerator.GetAtomPairGenerator(
    fpSize=AP_FPSIZE,
    minDistance=AP_MIN_DISTANCE,
    maxDistance=AP_MAX_DISTANCE,
    includeChirality=AP_INCLUDE_CHIRALITY,
    use2D=AP_USE_2D,
    countSimulation=AP_COUNT_SIMULATION,
)


def generate_atompair(smiles: str) -> list[int]:
    """Return a 2048-bit AtomPair hashed bit-vector as a list of 0/1 integers.

    Returns all-zeros for unparseable SMILES (matches Step 7 / ECFP6 convention).
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return [0] * AP_FPSIZE
    fp = _GENERATOR.GetFingerprint(mol)
    arr = np.zeros(AP_FPSIZE, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr.tolist()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Step 9.6.2.2: Generate AtomPair feature matrix (dev set only) ===")
    print(f"RDKit version    : {rdBase.rdkitVersion}")
    print(f"fpSize           : {AP_FPSIZE}")
    print(f"minDistance      : {AP_MIN_DISTANCE}")
    print(f"maxDistance      : {AP_MAX_DISTANCE}")
    print(f"includeChirality : {AP_INCLUDE_CHIRALITY}")
    print(f"use2D            : {AP_USE_2D}")
    print(f"countSimulation  : {AP_COUNT_SIMULATION}")
    print(f"Generator info   : {_GENERATOR.GetInfoString()}")
    print()

    # ------------------------------------------------------------------
    # 1. Load development ltkb_ids (628 drugs; enforced by load_dev_lids)
    # ------------------------------------------------------------------
    dev_lids = load_dev_lids()
    n_dev = len(dev_lids)
    print(f"Development set size : {n_dev} drugs")

    # ------------------------------------------------------------------
    # 2. Load smiles_model for dev drugs ONLY  (labels never read)
    # ------------------------------------------------------------------
    pf = pd.read_csv(
        FINAL_PATH,
        dtype={"ltkb_id": str},
        usecols=["ltkb_id", "smiles_model"],
    )
    pf = pf.set_index("ltkb_id")

    missing = set(dev_lids) - set(pf.index)
    if missing:
        raise ValueError(
            f"{len(missing)} dev ltkb_ids not found in parents_final.csv: "
            f"{sorted(missing)[:5]}"
        )

    dev_smiles = pf.loc[dev_lids, "smiles_model"].tolist()

    # ------------------------------------------------------------------
    # 3. Generate AtomPair fingerprints
    # ------------------------------------------------------------------
    print("Generating AtomPair fingerprints ...")
    rows = [generate_atompair(smi) for smi in dev_smiles]

    n_failed = sum(
        1 for smi in dev_smiles
        if not isinstance(smi, str) or Chem.MolFromSmiles(smi) is None
    )
    if n_failed:
        print(f"WARNING: {n_failed} SMILES failed to parse; all-zero row stored.")

    # ------------------------------------------------------------------
    # 4. Build DataFrame and write CSV
    # ------------------------------------------------------------------
    feat_cols = [f"{AP_COL_PREFIX}{i:04d}" for i in range(AP_FPSIZE)]
    df = pd.DataFrame(rows, columns=feat_cols)
    df.insert(0, "ltkb_id", dev_lids)

    assert not df["ltkb_id"].duplicated().any(), "Duplicate ltkb_ids in output"
    assert df.shape == (n_dev, AP_FPSIZE + 1), (
        f"Unexpected shape {df.shape}, expected ({n_dev}, {AP_FPSIZE + 1})"
    )

    df.to_csv(OUT_CSV, index=False)
    print(f"Written : {OUT_CSV}  shape={df.shape}")

    # ------------------------------------------------------------------
    # 5. Diagnostics
    # ------------------------------------------------------------------
    feat_arr = df[feat_cols].values   # (n_dev, 2048)

    unique_vals = set(feat_arr.flatten().tolist())
    assert unique_vals.issubset({0, 1}), (
        f"Non-binary values in AtomPair matrix: {unique_vals - {0, 1}}"
    )

    bit_sums   = feat_arr.sum(axis=0)   # drugs per bit
    on_per_drug = feat_arr.sum(axis=1)  # on-bits per drug

    n_constant  = int((bit_sums == 0).sum())
    n_singleton = int((bit_sums == 1).sum())
    n_rare      = int((bit_sums < 5).sum())

    print()
    print("=== AtomPair diagnostics ===")
    print(f"Constant bits (set in 0 drugs)        : {n_constant}")
    print(f"Singleton bits (set in exactly 1 drug): {n_singleton}")
    print(f"Bits set in <5 drugs (incl. above)    : {n_rare}")
    print(f"Bits set in >=5 drugs                 : {int((bit_sums >= 5).sum())}")
    print(f"On-bits per drug : min={int(on_per_drug.min())}, "
          f"median={float(np.median(on_per_drug)):.1f}, "
          f"max={int(on_per_drug.max())}")
    print(f"Mean bit density : {float(feat_arr.mean()):.4f}")

    # ------------------------------------------------------------------
    # 6. SHA-256 of output CSV
    # ------------------------------------------------------------------
    csv_sha256 = _sha256(OUT_CSV)
    print()
    print(f"SHA-256 of features_atompair.csv : {csv_sha256}")

    # ------------------------------------------------------------------
    # 7. Write manifest JSON
    # ------------------------------------------------------------------
    manifest = {
        "step": "9.6.2.2",
        "description": "AtomPair hashed bit-vector feature matrix, development set only",
        "rdkit_version": rdBase.rdkitVersion,
        "fingerprint": {
            "type": "AtomPair (hashed bit-vector)",
            "fpSize": AP_FPSIZE,
            "minDistance": AP_MIN_DISTANCE,
            "maxDistance": AP_MAX_DISTANCE,
            "includeChirality": AP_INCLUDE_CHIRALITY,
            "use2D": AP_USE_2D,
            "countSimulation": AP_COUNT_SIMULATION,
            "column_prefix": AP_COL_PREFIX,
            "generator_api": "rdFingerprintGenerator.GetAtomPairGenerator",
            "generator_info_string": _GENERATOR.GetInfoString(),
            "representation_note": (
                "Presence/absence hashed bit-vector (countSimulation=False): "
                "each (atom_i_invariant, atom_j_invariant, topological_distance) "
                "triple activates exactly one bit in the 2048-bit vector, "
                "regardless of how many times that pair appears in the molecule. "
                "Directly comparable to ECFP4/6 binary fingerprints."
            ),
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
        "hashes": {
            "features_atompair_csv": csv_sha256,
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
    assert len(df) == n_dev,              f"Row count mismatch: {len(df)} != {n_dev}"
    assert list(df["ltkb_id"]) == dev_lids, "ltkb_id order mismatch"

    print()
    print("=== Step 9.6.2.2 complete ===")
    print(f"features_atompair.csv : {len(df)} rows x {AP_FPSIZE} feature cols")
    print("No models trained. No predictions generated.")


if __name__ == "__main__":
    main()
