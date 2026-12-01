"""
Step 9.6.2.4 – Generate RDKit Path fingerprint feature matrix
              (development set only).

Specification
-------------
Fingerprint         : RDKit Path fingerprint (hashed, fixed-size binary bit-vector)
fpSize              : 2048 bits
minPath             : 1 bond   (minimum path length in bonds; RDKit default)
maxPath             : 7 bonds  (maximum path length in bonds; RDKit default)
useHs               : True     (include explicit Hs in paths if present; RDKit default)
branchedPaths       : True     (generate branched subgraphs, not just linear paths;
                                RDKit default)
useBondOrder        : True     (include bond orders in path hashes; RDKit default)
numBitsPerFeature   : 2        (number of bits set per path/subgraph found; RDKit default)
countSimulation     : False    (presence/absence encoding; each distinct subgraph
                                activates bits regardless of how many times it appears.
                                Consistent with ECFP4/ECFP6/AtomPair/Torsion convention
                                adopted in earlier steps.  countSimulation=True was
                                rejected because it encodes approximate counts via
                                secondary bit-setting, inflating density and complicating
                                interpretation.)
includeChirality    : False    (enantiomers produce identical bit vectors; consistent
                                with all earlier fingerprint steps)
Generator API       : rdFingerprintGenerator.GetRDKitFPGenerator
                      (modern API; avoids deprecation warnings)
Input SMILES        : smiles_model column of parents_final.csv (same canonicalisation
                      as ECFP4, ECFP6, AtomPair, and Torsion)
Drug scope          : development set ONLY (role == 'dev' in splits.csv, 628 drugs)

Representation note
-------------------
The RDKit Path fingerprint (also called RDKit fingerprint or Daylight-style path
fingerprint) enumerates all linear and branched subgraphs of bonds up to maxPath
bonds long.  Each subgraph is hashed using atom types and bond orders into the
fixed-size bit-vector.  By default, numBitsPerFeature=2 means each distinct
subgraph sets two bits (chosen by folding the hash), which increases the density
compared to single-bit encodings.  This fingerprint encodes path-level topology
(like Topological Torsion but longer, up to 7 bonds) and is complementary to
circular ECFP fingerprints and atom-pair distance descriptors.

Molecules with no bonds (single heavy atom, e.g. methane C) produce all-zero
vectors because minPath=1 requires at least one bond.  This is documented in the
manifest.

Output
------
data/processed/features_rdkit_path.csv
    ltkb_id, rdkit_path_0000 … rdkit_path_2047  (0/1 integers)
    Row order matches the order of ltkb_ids in splits.csv (dev rows, as
    returned by pipeline_data.load_dev_lids()).

data/processed/features_rdkit_path_manifest.json
    RDKit version, all fingerprint parameters including countSimulation and
    numBitsPerFeature, drug count, matrix dimensions, sparsity diagnostics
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
OUT_CSV     = PROCESSED / "features_rdkit_path.csv"
OUT_JSON    = PROCESSED / "features_rdkit_path_manifest.json"

# Make src importable when run from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_data import load_dev_lids

# ---------------------------------------------------------------------------
# RDKit Path fingerprint parameters (pre-registered for Step 9.6.2.4)
# ---------------------------------------------------------------------------
RP_FPSIZE               = 2048
RP_MIN_PATH             = 1       # minimum path length in bonds
RP_MAX_PATH             = 7       # maximum path length in bonds (RDKit default)
RP_USE_HS               = True    # include explicit Hs in paths
RP_BRANCHED_PATHS       = True    # generate branched subgraphs (not just linear)
RP_USE_BOND_ORDER       = True    # include bond orders in path hashes
RP_COUNT_SIMULATION     = False   # presence/absence; consistent with all prior steps
RP_NUM_BITS_PER_FEATURE = 2       # bits set per path/subgraph found (RDKit default)
RP_COL_PREFIX           = "rdkit_path_"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Build the generator once at module level (re-used across all calls)
_GENERATOR = rdFingerprintGenerator.GetRDKitFPGenerator(
    minPath=RP_MIN_PATH,
    maxPath=RP_MAX_PATH,
    useHs=RP_USE_HS,
    branchedPaths=RP_BRANCHED_PATHS,
    useBondOrder=RP_USE_BOND_ORDER,
    countSimulation=RP_COUNT_SIMULATION,
    fpSize=RP_FPSIZE,
    numBitsPerFeature=RP_NUM_BITS_PER_FEATURE,
)


def generate_rdkit_path(smiles: str) -> list[int]:
    """Return a 2048-bit RDKit Path bit-vector as a list of 0/1 ints.

    Returns all-zeros for unparseable SMILES or molecules with no bonds
    (single heavy atom; minPath=1 requires at least one bond).
    Matches the convention for failed parses used in ECFP6/AtomPair/Torsion.
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return [0] * RP_FPSIZE
    fp = _GENERATOR.GetFingerprint(mol)
    arr = np.zeros(RP_FPSIZE, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr.tolist()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Step 9.6.2.4: Generate RDKit Path feature matrix (dev set only) ===")
    print(f"RDKit version        : {rdBase.rdkitVersion}")
    print(f"fpSize               : {RP_FPSIZE}")
    print(f"minPath              : {RP_MIN_PATH}")
    print(f"maxPath              : {RP_MAX_PATH}")
    print(f"useHs                : {RP_USE_HS}")
    print(f"branchedPaths        : {RP_BRANCHED_PATHS}")
    print(f"useBondOrder         : {RP_USE_BOND_ORDER}")
    print(f"countSimulation      : {RP_COUNT_SIMULATION}")
    print(f"numBitsPerFeature    : {RP_NUM_BITS_PER_FEATURE}")
    print(f"Generator info       : {_GENERATOR.GetInfoString()}")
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
    # 3. Generate RDKit Path fingerprints
    # ------------------------------------------------------------------
    print("Generating RDKit Path fingerprints ...")
    rows = [generate_rdkit_path(smi) for smi in dev_smiles]

    n_failed = sum(
        1 for smi in dev_smiles
        if not isinstance(smi, str) or Chem.MolFromSmiles(smi) is None
    )
    if n_failed:
        print(f"WARNING: {n_failed} SMILES failed to parse; all-zero row stored.")

    # Count drugs that parsed OK but have zero path bits (no bonds, minPath=1)
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None
            for s in dev_smiles]
    n_all_zero = sum(
        1 for mol, row in zip(mols, rows)
        if mol is not None and sum(row) == 0
    )

    # ------------------------------------------------------------------
    # 4. Build DataFrame and write CSV
    # ------------------------------------------------------------------
    feat_cols = [f"{RP_COL_PREFIX}{i:04d}" for i in range(RP_FPSIZE)]
    df = pd.DataFrame(rows, columns=feat_cols)
    df.insert(0, "ltkb_id", dev_lids)

    assert not df["ltkb_id"].duplicated().any(), "Duplicate ltkb_ids in output"
    assert df.shape == (n_dev, RP_FPSIZE + 1), (
        f"Unexpected shape {df.shape}, expected ({n_dev}, {RP_FPSIZE + 1})"
    )

    df.to_csv(OUT_CSV, index=False)
    print(f"Written : {OUT_CSV}  shape={df.shape}")

    # ------------------------------------------------------------------
    # 5. Diagnostics
    # ------------------------------------------------------------------
    feat_arr = df[feat_cols].values   # (n_dev, 2048)

    unique_vals = set(feat_arr.flatten().tolist())
    assert unique_vals.issubset({0, 1}), (
        f"Non-binary values in RDKit Path matrix: {unique_vals - {0, 1}}"
    )

    bit_sums    = feat_arr.sum(axis=0)   # drugs per bit
    on_per_drug = feat_arr.sum(axis=1)   # on-bits per drug

    n_const_zero = int((bit_sums == 0).sum())
    n_const_one  = int((bit_sums == n_dev).sum())
    n_singleton  = int((bit_sums == 1).sum())
    n_rare       = int((bit_sums < 5).sum())

    print()
    print("=== RDKit Path diagnostics ===")
    print(f"Drugs with zero path bits (no bonds, valid SMILES): {n_all_zero}")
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
    print(f"SHA-256 of features_rdkit_path.csv : {csv_sha256}")

    # ------------------------------------------------------------------
    # 7. Write manifest JSON
    # ------------------------------------------------------------------
    manifest = {
        "step": "9.6.2.4",
        "description": (
            "RDKit Path hashed bit-vector feature matrix, "
            "development set only"
        ),
        "rdkit_version": rdBase.rdkitVersion,
        "fingerprint": {
            "type": "RDKitFP (hashed path bit-vector)",
            "fpSize": RP_FPSIZE,
            "minPath": RP_MIN_PATH,
            "maxPath": RP_MAX_PATH,
            "useHs": RP_USE_HS,
            "branchedPaths": RP_BRANCHED_PATHS,
            "useBondOrder": RP_USE_BOND_ORDER,
            "countSimulation": RP_COUNT_SIMULATION,
            "numBitsPerFeature": RP_NUM_BITS_PER_FEATURE,
            "includeChirality": False,
            "column_prefix": RP_COL_PREFIX,
            "generator_api": (
                "rdFingerprintGenerator.GetRDKitFPGenerator"
            ),
            "generator_info_string": _GENERATOR.GetInfoString(),
            "representation_note": (
                "Presence/absence hashed bit-vector (countSimulation=False): "
                "enumerates all linear and branched subgraphs of bonds from "
                "minPath to maxPath bonds long.  Each distinct subgraph sets "
                "numBitsPerFeature=2 bits (determined by folding the hash), "
                "regardless of how many times that subgraph appears in the "
                "molecule.  Molecules with no bonds (single heavy atom) produce "
                "all-zero vectors because minPath=1 requires at least one bond.  "
                "Encodes path-level topology (up to 7 bonds), complementary to "
                "circular ECFP environments, atom-pair distances, and 4-atom "
                "torsion paths."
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
            "features_rdkit_path_csv": csv_sha256,
            "parents_final_csv": _sha256(FINAL_PATH),
            "splits_csv": _sha256(SPLITS_PATH),
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Written : {OUT_JSON}")

    # ------------------------------------------------------------------
    # 8. Final assertion gate
    # ------------------------------------------------------------------
    assert len(df) == n_dev,               f"Row count mismatch: {len(df)} != {n_dev}"
    assert list(df["ltkb_id"]) == dev_lids, "ltkb_id order mismatch"
    assert n_const_one == 0,               "Unexpected constant-one bits"

    print()
    print("=== Step 9.6.2.4 complete ===")
    print(f"features_rdkit_path.csv : {len(df)} rows x {RP_FPSIZE} feature cols")
    print("No models trained. No predictions generated.")


if __name__ == "__main__":
    main()
