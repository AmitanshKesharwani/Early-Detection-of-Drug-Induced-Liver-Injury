"""
src/step99_features.py
======================
Deterministic development-only molecular representation generation and
fold-local preprocessing for Step 9.9.

Representations (6 arms, n = 628 dev drugs in load_dev_lids() order):
1. rdkit_path  : 2,048-bit RDKit Path FP (must match features_rdkit_path.csv exactly)
2. ecfp4       : 2,048-bit Morgan FP radius=2, chirality=False
3. ecfp6       : 2,048-bit Morgan FP radius=3, chirality=False (matches features_ecfp6.csv)
4. maccs       : 167-bit RDKit MACCS keys (bit 0 always 0 by RDKit design)
5. descriptors : 217 RDKit molecular descriptors (Descriptors.CalcMolDescriptors)
6. ecfp4_desc  : Concatenated ecfp4 (2,048 bits) + descriptors (217 cols) = 2,265 cols

Notes
-----
- Importing this module performs NO feature generation and NO file writes.
- Only development rows (role == 'dev' in splits.csv) are ever loaded or processed.
- RepresentationPreprocessor fits median imputation (for descriptor columns only)
  and TrainFitColumnSelector exclusively on training rows.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline_data import FINAL_PATH, N_DEV, RDKIT_PATH_PATH, SPLITS_PATH, load_dev_lids
from pipeline_preprocessing import TrainFitColumnSelector

PROCESSED = Path("data/processed")
ECFP6_PATH = PROCESSED / "features_ecfp6.csv"

REPRESENTATION_ORDER: tuple[str, ...] = (
    "rdkit_path",
    "ecfp4",
    "ecfp6",
    "maccs",
    "descriptors",
    "ecfp4_desc",
)

REPRESENTATION_LABELS: dict[str, str] = {
    "rdkit_path": "RDKit Path (2048b)",
    "ecfp4": "Morgan ECFP4 (r=2, 2048b)",
    "ecfp6": "Morgan ECFP6 (r=3, 2048b)",
    "maccs": "MACCS Keys (167b)",
    "descriptors": "RDKit Descriptors (217)",
    "ecfp4_desc": "ECFP4 + Descriptors (2265)",
}

DESCRIPTOR_NAMES: tuple[str, ...] = tuple(name for name, _ in Descriptors._descList)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_representation_specs() -> dict[str, dict[str, Any]]:
    """Return explicit, auditable parameter definitions for all 6 representations."""
    return {
        "rdkit_path": {
            "type": "RDKitFP",
            "api": "rdFingerprintGenerator.GetRDKitFPGenerator",
            "fpSize": 2048,
            "minPath": 1,
            "maxPath": 7,
            "useHs": True,
            "branchedPaths": True,
            "useBondOrder": True,
            "countSimulation": False,
            "numBitsPerFeature": 2,
            "includeChirality": False,
            "n_features": 2048,
        },
        "ecfp4": {
            "type": "Morgan",
            "api": "rdFingerprintGenerator.GetMorganGenerator",
            "radius": 2,
            "fpSize": 2048,
            "includeChirality": False,
            "n_features": 2048,
        },
        "ecfp6": {
            "type": "Morgan",
            "api": "rdFingerprintGenerator.GetMorganGenerator",
            "radius": 3,
            "fpSize": 2048,
            "includeChirality": False,
            "n_features": 2048,
        },
        "maccs": {
            "type": "MACCSKeys",
            "api": "MACCSkeys.GenMACCSKeys",
            "n_features": 167,
            "note": "167-bit RDKit MACCS keys; bit 0 is always 0 by RDKit design",
        },
        "descriptors": {
            "type": "RDKitDescriptors",
            "api": "Descriptors.CalcMolDescriptors",
            "n_features": len(DESCRIPTOR_NAMES),
            "descriptor_names": [f"desc_{n}" for n in DESCRIPTOR_NAMES],
        },
        "ecfp4_desc": {
            "type": "Concatenated(ecfp4 + descriptors)",
            "fp_cols": 2048,
            "desc_cols": len(DESCRIPTOR_NAMES),
            "n_features": 2048 + len(DESCRIPTOR_NAMES),
        },
    }


def _bitvect_to_array(fp: Any, n_bits: int) -> np.ndarray:
    arr = np.zeros(n_bits, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr


def _load_dev_smiles(dev_lids: list[str]) -> list[str]:
    """Load smiles_model strictly for dev_lids in exact dev_lids order."""
    df = pd.read_csv(
        FINAL_PATH,
        dtype={"ltkb_id": str, "smiles_model": str},
        usecols=["ltkb_id", "smiles_model"],
    )
    if df["ltkb_id"].duplicated().any():
        raise ValueError("Duplicate ltkb_id in parents_final.csv")
    df = df.set_index("ltkb_id")
    missing = set(dev_lids) - set(df.index)
    if missing:
        raise ValueError(f"{len(missing)} dev_lids missing from parents_final.csv")
    smiles = df.loc[dev_lids, "smiles_model"].tolist()
    if any(not isinstance(s, str) or not s.strip() for s in smiles):
        raise ValueError("Empty or non-string smiles_model found in dev cohort")
    return smiles


def compute_all_representations(
    dev_lids: list[str] | None = None,
    verify_incumbents: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compute all 6 representation matrices deterministically for dev drugs only."""
    lids = dev_lids if dev_lids is not None else load_dev_lids()
    if len(lids) != N_DEV:
        raise ValueError(f"Expected {N_DEV} dev_lids, got {len(lids)}")

    smiles_list = _load_dev_smiles(lids)
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    n_parse_failed = sum(1 for m in mols if m is None)
    if n_parse_failed > 0:
        raise ValueError(f"{n_parse_failed} dev SMILES failed RDKit MolFromSmiles")

    path_gen = rdFingerprintGenerator.GetRDKitFPGenerator(
        fpSize=2048,
        minPath=1,
        maxPath=7,
        useHs=True,
        branchedPaths=True,
        useBondOrder=True,
        countSimulation=False,
        numBitsPerFeature=2,
    )
    ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ecfp6_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)

    X_path = np.vstack(
        [_bitvect_to_array(path_gen.GetFingerprint(m), 2048) for m in mols]
    ).astype(np.float64)
    X_ecfp4 = np.vstack(
        [_bitvect_to_array(ecfp4_gen.GetFingerprint(m), 2048) for m in mols]
    ).astype(np.float64)
    X_ecfp6 = np.vstack(
        [_bitvect_to_array(ecfp6_gen.GetFingerprint(m), 2048) for m in mols]
    ).astype(np.float64)
    X_maccs = np.vstack(
        [_bitvect_to_array(MACCSkeys.GenMACCSKeys(m), 167) for m in mols]
    ).astype(np.float64)

    desc_rows = []
    n_desc_failures = 0
    for m in mols:
        try:
            d = Descriptors.CalcMolDescriptors(m)
            row = [float(d.get(name, np.nan)) for name in DESCRIPTOR_NAMES]
        except Exception:
            row = [np.nan] * len(DESCRIPTOR_NAMES)
            n_desc_failures += 1
        desc_rows.append(row)
    X_desc = np.asarray(desc_rows, dtype=np.float64)
    X_desc = np.where(np.isinf(X_desc), np.nan, X_desc)

    X_comb = np.hstack([X_ecfp4, X_desc])

    cols_path = [f"rdkit_path_{i:04d}" for i in range(2048)]
    cols_ecfp4 = [f"morgan_{i:04d}" for i in range(2048)]
    cols_ecfp6 = [f"ecfp6_{i:04d}" for i in range(2048)]
    cols_maccs = [f"maccs_{i:03d}" for i in range(167)]
    cols_desc = [f"desc_{name}" for name in DESCRIPTOR_NAMES]
    cols_comb = cols_ecfp4 + cols_desc

    if verify_incumbents:
        inc_path_df = pd.read_csv(RDKIT_PATH_PATH, dtype={"ltkb_id": str})
        if inc_path_df["ltkb_id"].tolist() != lids:
            raise AssertionError("features_rdkit_path.csv ltkb_id alignment mismatch")
        inc_path = inc_path_df[cols_path].to_numpy(dtype=np.float64)
        if not np.array_equal(X_path, inc_path):
            raise AssertionError(
                "Regenerated rdkit_path matrix does NOT match features_rdkit_path.csv!"
            )

        if ECFP6_PATH.exists():
            inc_e6_df = pd.read_csv(ECFP6_PATH, dtype={"ltkb_id": str})
            if inc_e6_df["ltkb_id"].tolist() != lids:
                raise AssertionError("features_ecfp6.csv ltkb_id alignment mismatch")
            inc_e6 = inc_e6_df[cols_ecfp6].to_numpy(dtype=np.float64)
            if not np.array_equal(X_ecfp6, inc_e6):
                raise AssertionError(
                    "Regenerated ecfp6 matrix does NOT match features_ecfp6.csv!"
                )

    mats = {
        "rdkit_path": (X_path, cols_path, np.zeros(2048, dtype=bool)),
        "ecfp4": (X_ecfp4, cols_ecfp4, np.zeros(2048, dtype=bool)),
        "ecfp6": (X_ecfp6, cols_ecfp6, np.zeros(2048, dtype=bool)),
        "maccs": (X_maccs, cols_maccs, np.zeros(167, dtype=bool)),
        "descriptors": (X_desc, cols_desc, np.ones(len(cols_desc), dtype=bool)),
        "ecfp4_desc": (
            X_comb,
            cols_comb,
            np.concatenate(
                [np.zeros(2048, dtype=bool), np.ones(len(cols_desc), dtype=bool)]
            ),
        ),
    }

    out: dict[str, dict[str, Any]] = {}
    for rep_name, (mat, cols, desc_mask) in mats.items():
        n_nan = int(np.isnan(mat).sum())
        n_inf = int(np.isinf(mat).sum())
        out[rep_name] = {
            "X": mat,
            "columns": cols,
            "desc_mask": desc_mask,
            "shape": list(mat.shape),
            "n_nan_raw": n_nan,
            "n_inf_raw": n_inf,
            "n_desc_failures": int(n_desc_failures) if desc_mask.any() else 0,
            "array_sha256": sha256_bytes(np.ascontiguousarray(mat).tobytes()),
        }
    return out


def save_representation_artifacts(
    reps: dict[str, dict[str, Any]],
    dev_lids: list[str],
    out_dir: Path,
) -> dict[str, str]:
    """Save Step 9.9 dev-only representation CSVs and manifest under out_dir/features/."""
    feat_dir = out_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    specs = get_representation_specs()
    manifest: dict[str, Any] = {
        "step": "9.9",
        "scope": "development set only (role == 'dev' in splits.csv)",
        "n_dev": int(len(dev_lids)),
        "rdkit_version": rdBase.rdkitVersion,
        "input_sha256": {
            "parents_final.csv": sha256_file(FINAL_PATH),
            "splits.csv": sha256_file(SPLITS_PATH),
        },
        "representations": {},
    }
    csv_hashes: dict[str, str] = {}

    for rep_name in REPRESENTATION_ORDER:
        info = reps[rep_name]
        mat = info["X"]
        cols = info["columns"]
        desc_mask = info["desc_mask"]
        if desc_mask.any():
            col_data: dict[str, Any] = {"ltkb_id": dev_lids}
            for j, c in enumerate(cols):
                col_data[c] = (
                    mat[:, j].astype(np.float64)
                    if desc_mask[j]
                    else mat[:, j].astype(np.uint8)
                )
            df = pd.DataFrame(col_data)
        else:
            df = pd.DataFrame(mat.astype(np.uint8), columns=cols)
            df = pd.concat([pd.DataFrame({"ltkb_id": dev_lids}), df], axis=1)
        csv_path = feat_dir / f"rep_{rep_name}.csv"
        df.to_csv(csv_path, index=False)
        fhash = sha256_file(csv_path)
        csv_hashes[f"features/rep_{rep_name}.csv"] = fhash
        manifest["representations"][rep_name] = {
            "spec": specs[rep_name],
            "shape": info["shape"],
            "n_fp_cols": int((~desc_mask).sum()),
            "n_desc_cols": int(desc_mask.sum()),
            "n_nan_raw": info["n_nan_raw"],
            "n_inf_raw": info["n_inf_raw"],
            "n_desc_failures": info["n_desc_failures"],
            "array_sha256": info["array_sha256"],
            "csv_sha256": fhash,
        }

    mpath = feat_dir / "features_manifest.json"
    with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2)
    csv_hashes["features/features_manifest.json"] = sha256_file(mpath)
    return csv_hashes


class RepresentationPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-local preprocessor: train-only descriptor imputation + column selector.

    - Fingerprint columns remain binary and unscaled.
    - Descriptor columns have +/-inf converted to NaN, then median-imputed using
      SimpleImputer fitted exclusively on training rows. (All-NaN descriptor
      columns in a training fold fall back to 0.0 before constant-col removal.)
    - TrainFitColumnSelector then removes zero-variance and exact-duplicate
      columns using training rows only.
    """

    def __init__(self, desc_mask: np.ndarray | None = None):
        self.desc_mask = desc_mask

    def fit(self, X: np.ndarray, y: Any = None) -> "RepresentationPreprocessor":
        X_arr = np.asarray(X, dtype=np.float64).copy()
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2-D matrix, got shape {X_arr.shape}")
        n_cols = X_arr.shape[1]
        if self.desc_mask is None:
            mask = np.zeros(n_cols, dtype=bool)
        else:
            mask = np.asarray(self.desc_mask, dtype=bool)
            if mask.shape != (n_cols,):
                raise ValueError("desc_mask shape mismatch")
        self.desc_mask_fitted_ = mask

        self.n_nonfinite_train_ = 0
        self.imputer_: SimpleImputer | None = None
        self.all_nan_desc_mask_: np.ndarray | None = None

        if mask.any():
            Xd = X_arr[:, mask]
            Xd = np.where(np.isinf(Xd), np.nan, Xd)
            self.n_nonfinite_train_ = int(np.isnan(Xd).sum())
            all_nan = np.isnan(Xd).all(axis=0)
            self.all_nan_desc_mask_ = all_nan
            if all_nan.any():
                Xd[:, all_nan] = 0.0
            self.imputer_ = SimpleImputer(strategy="median")
            X_arr[:, mask] = self.imputer_.fit_transform(Xd)

        self.selector_ = TrainFitColumnSelector()
        self.selector_.fit(X_arr)
        self.n_features_in_ = int(self.selector_.n_features_in_)
        self.n_features_out_ = int(self.selector_.n_features_out_)
        self.const_cols_ = list(self.selector_.const_cols_)
        self.dup_cols_ = list(self.selector_.dup_cols_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["selector_", "desc_mask_fitted_"])
        X_arr = np.asarray(X, dtype=np.float64).copy()
        mask = self.desc_mask_fitted_
        if mask.any():
            Xd = X_arr[:, mask]
            Xd = np.where(np.isinf(Xd), np.nan, Xd)
            if self.all_nan_desc_mask_ is not None and self.all_nan_desc_mask_.any():
                Xd[:, self.all_nan_desc_mask_] = 0.0
            assert self.imputer_ is not None
            X_arr[:, mask] = self.imputer_.transform(Xd)
        X_sel = self.selector_.transform(X_arr)
        if not np.isfinite(X_sel).all():
            raise ValueError("Non-finite values remain after RepresentationPreprocessor")
        return X_sel
