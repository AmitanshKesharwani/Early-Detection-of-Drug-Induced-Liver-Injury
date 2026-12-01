"""
Step 9.6.2.3 – Generate Topological Torsion fingerprint feature matrix
              (development set only).

Specification
-------------
Fingerprint       : Topological Torsion (hashed, fixed-size binary bit-vector)
fpSize            : 2048 bits
torsionAtomCount  : 4  (default; each feature is a path of 4 consecutively
                        bonded atoms with their invariants and the bond types
                        connecting them)
includeChirality  : False  (consistent with ECFP4, ECFP6, AtomPair)
countSimulation   : False  (presence/absence encoding; each torsion path
                            activates exactly one bit regardless of frequency.
                            Consistent with AtomPair convention adopted in
                            Step 9.6.2.2 audit)
Generator API     : rdFingerprintGenerator.GetTopologicalTorsionGenerator
                    (modern API; avoids deprecation warnings)
Input SMILES      : smiles_model column of parents_final.csv (same
                    canonicalisation as ECFP4, ECFP6, and AtomPair)
Drug scope        : development set ONLY (role == 'dev' in splits.csv,
                    628 drugs)

Representation note
-------------------
Topological Torsion fingerprints enumerate all 4-atom paths (sequences of
4 consecutively bonded heavy atoms) in the molecule.  Each path is encoded
using atom invariants (atomic number, degree, number of Hs, in-ring status)
and bond types, then hashed into the fixed-size bit-vector.  Unlike ECFP
(which encodes circular environments) or AtomPair (which encodes arbitrary
atom-pair distances), Topological Torsion captures linear connectivity and
local bond-sequence context, providing complementary structural information.

Molecules with fewer than 4 heavy atoms produce all-zero vectors (no valid
4-atom path exists); this is documented in the manifest.

Output
------
data/processed/features_torsion.csv
    ltkb_id, tt_0000 … tt_2047  (0/1 integers)
    Row order matches the order of ltkb_ids in splits.csv (dev rows, as
    returned by pipeline_data.load_dev_lids()).

data/processed/features_torsion_manifest.json
    RDKit version, all fingerprint parameters including countSimulation and
    torsionAtomCount, drug count, matrix dimensions, sparsity diagnostics
    (mean/median/min/max on-bits per drug, mean bit density, constant-zero
    bits, constant-one bits, singleton bits, bits-in-fewer-than-5-drugs),
    SHA-256 of the generated CSV, parents_final.csv SHA-256,
    splits.csv SHA-256.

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
OUT_CSV     = PROCESSED / "features_torsion.csv"
OUT_JSON    = PROCESSED / "features_torsion_manifest.json"

# Make src importable when run from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_data import load_dev_lids

# ---------------------------------------------------------------------------
# Topological Torsion parameters (pre-registered for Step 9.6.2.3)
# ---------------------------------------------------------------------------
TT_FPSIZE            = 2048
TT_TORSION_ATOM_COUNT = 4      # default; each feature = 4-atom bonded path
TT_INCLUDE_CHIRALITY = False   # consistent with ECFP4 / ECFP6 / AtomPair
TT_COUNT_SIMULATION  = False   # presence/absence; each path → exactly 1 bit
TT_COL_PREFIX        = "tt_"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Build the generator once at module level (re-used across all calls)
_GENERATOR = rdFingerprintGenerator.GetTopologicalTorsionGenerator(
    fpSize=TT_FPSIZE,
    includeChirality=TT_INCLUDE_CHIRALITY,
    countSimulation=TT_COUNT_SIMULATION,
    torsionAtomCount=TT_TORSION_ATOM_COUNT,
)


def generate_torsion(smiles: str) -> list[int]:
    """Return a 2048-bit Topological Torsion bit-vector as a list of 0/1 ints.

    Returns all-zeros for unparseable SMILES or molecules with fewer than 4
    heavy atoms (no valid 4-atom torsion path exists).
    Matches the Step 7 / ECFP6 / AtomPair convention for failed parses.
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return [0] * TT_FPSIZE
    fp = _GENERATOR.GetFingerprint(mol)
    arr = np.zeros(TT_FPSIZE, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr.tolist()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Step 9.6.2.3: Generate Torsion feature matrix (dev set only) ===")
    print(f"RDKit version      : {rdBase.rdkitVersion}")
    print(f"fpSize             : {TT_FPSIZE}")
    print(f"torsionAtomCount   : {TT_TORSION_ATOM_COUNT}")
    print(f"includeChirality   : {TT_INCLUDE_CHIRALITY}")
    print(f"countSimulation    : {TT_COUNT_SIMULATION}")
    print(f"Generator info     : {_GENERATOR.GetInfoString()}")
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
    # 3. Generate Topological Torsion fingerprints
    # ------------------------------------------------------------------
    print("Generating Topological Torsion fingerprints ...")
    rows = [generate_torsion(smi) for smi in dev_smiles]

    n_failed = sum(
        1 for smi in dev_smiles
        if not isinstance(smi, str) or Chem.MolFromSmiles(smi) is None
    )
    if n_failed:
        print(f"WARNING: {n_failed} SMILES failed to parse; all-zero row stored.")

    # Count drugs that parsed OK but have zero torsion bits (< 4 heavy atoms)
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None
            for s in dev_smiles]
    n_all_zero = sum(
        1 for mol, row in zip(mols, rows)
        if mol is not None and sum(row) == 0
    )

    # ------------------------------------------------------------------
    # 4. Build DataFrame and write CSV
    # ------------------------------------------------------------------
    feat_cols = [f"{TT_COL_PREFIX}{i:04d}" for i in range(TT_FPSIZE)]
    df = pd.DataFrame(rows, columns=feat_cols)
    df.insert(0, "ltkb_id", dev_lids)

    assert not df["ltkb_id"].duplicated().any(), "Duplicate ltkb_ids in output"
    assert df.shape == (n_dev, TT_FPSIZE + 1), (
        f"Unexpected shape {df.shape}, expected ({n_dev}, {TT_FPSIZE + 1})"
    )

    df.to_csv(OUT_CSV, index=False)
    print(f"Written : {OUT_CSV}  shape={df.shape}")

    # ------------------------------------------------------------------
    # 5. Diagnostics
    # ------------------------------------------------------------------
    feat_arr = df[feat_cols].values   # (n_dev, 2048)

    unique_vals = set(feat_arr.flatten().tolist())
    assert unique_vals.issubset({0, 1}), (
        f"Non-binary values in Torsion matrix: {unique_vals - {0, 1}}"
    )

    bit_sums    = feat_arr.sum(axis=0)   # drugs per bit
    on_per_drug = feat_arr.sum(axis=1)   # on-bits per drug

    n_const_zero = int((bit_sums == 0).sum())
    n_const_one  = int((bit_sums == n_dev).sum())
    n_singleton  = int((bit_sums == 1).sum())
    n_rare       = int((bit_sums < 5).sum())

    print()
    print("=== Topological Torsion diagnostics ===")
    print(f"Drugs with zero torsion bits (< 4 heavy atoms, valid SMILES): "
          f"{n_all_zero}")
    print(f"Constant-zero bits (set in 0 drugs)        : {n_const_zero}")
    print(f"Constant-one  bits (set in all {n_dev} drugs): {n_const_one}")
    print(f"Singleton bits (set in exactly 1 drug)     : {n_singleton}")
    print(f"Bits set in <5 drugs (incl. above)         : {n_rare}")
    print(f"Bits set in >=5 drugs                      : {int((bit_sums >= 5).sum())}")
    print(f"Mean active bits per drug   : {float(on_per_drug.mean()):.4f}")
    print(f"Median active bits per drug : {float(np.median(on_per_drug)):.1f}")
    print(f"Min active bits per drug    : {int(on_per_drug.min())}")
    print(f"Max active bits per drug    : {int(on_per_drug.max())}")
    print(f"Mean bit density            : {float(feat_arr.mean()):.6f}")

    # ------------------------------------------------------------------
    # 6. SHA-256 of output CSV
    # ------------------------------------------------------------------
    csv_sha256 = _sha256(OUT_CSV)
    print()
    print(f"SHA-256 of features_torsion.csv : {csv_sha256}")

    # ------------------------------------------------------------------
    # 7. Write manifest JSON
    # ------------------------------------------------------------------
    manifest = {
        "step": "9.6.2.3",
        "description": (
            "Topological Torsion hashed bit-vector feature matrix, "
            "development set only"
        ),
        "rdkit_version": rdBase.rdkitVersion,
        "fingerprint": {
            "type": "TopologicalTorsion (hashed bit-vector)",
            "fpSize": TT_FPSIZE,
            "torsionAtomCount": TT_TORSION_ATOM_COUNT,
            "includeChirality": TT_INCLUDE_CHIRALITY,
            "countSimulation": TT_COUNT_SIMULATION,
            "column_prefix": TT_COL_PREFIX,
            "generator_api": (
                "rdFingerprintGenerator.GetTopologicalTorsionGenerator"
            ),
            "generator_info_string": _GENERATOR.GetInfoString(),
            "representation_note": (
                "Presence/absence hashed bit-vector (countSimulation=False): "
                "each ordered 4-atom bonded path (atom invariants + bond types) "
                "activates exactly one bit in the 2048-bit vector, regardless of "
                "how many times that path appears in the molecule.  Molecules "
                "with fewer than 4 heavy atoms produce all-zero vectors.  "
                "Encodes linear connectivity context, complementary to circular "
                "ECFP environments and atom-pair distance distributions."
            ),
        },
        "scope": "development set only (role == 'dev' in splits.csv)",
        "n_dev_drugs": n_dev,
        "matrix_shape": list(df.shape),
        "n_failed_smiles": n_failed,
        "n_valid_all_zero": n_all_zero,
        "diagnostics": {
            "mean_on_bits_per_drug": float(np.mean(on_per_drug)),
            "median_on_bits_per_drug": float(np.median(on_per_drug)),
            "min_on_bits_per_drug": int(on_per_drug.min()),
            "max_on_bits_per_drug": int(on_per_drug.max()),
            "mean_bit_density": float(feat_arr.mean()),
            "constant_zero_bits": n_const_zero,
            "constant_one_bits": n_const_one,
            "singleton_bits": n_singleton,
            "bits_in_fewer_than_5_drugs": n_rare,
            "bits_in_5_or_more_drugs": int((bit_sums >= 5).sum()),
        },
        "hashes": {
            "features_torsion_csv": csv_sha256,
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
    assert len(df) == n_dev,               f"Row count mismatch: {len(df)} != {n_dev}"
    assert list(df["ltkb_id"]) == dev_lids, "ltkb_id order mismatch"
    assert n_const_one == 0,               "Unexpected constant-one bits"

    print()
    print("=== Step 9.6.2.3 complete ===")
    print(f"features_torsion.csv : {len(df)} rows x {TT_FPSIZE} feature cols")
    print("No models trained. No predictions generated.")


if __name__ == "__main__":
    main()
