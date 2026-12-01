"""
src/pipeline_preprocessing.py
==============================
Training-fold-fitted column selector for the Step 9 modelling pipeline.

The only transformer used in the approved protocol.  No scaling, no Ipc
transformation, no variance threshold beyond constant-column removal.

class TrainFitColumnSelector
    Removes (a) zero-variance columns and (b) exact duplicate non-constant
    columns from a feature matrix, using ONLY the training records seen at
    fit() time.  Labels are never used.

    Two removal categories are mutually exclusive:
      const_cols_  – max == min in training data
      dup_cols_    – byte-identical to an earlier non-constant column in
                     training data; first occurrence is the representative

    The keep_mask_ fitted on training data is applied unchanged to validation
    or any other downstream data.  A validation column that diverges from its
    training-fold duplicate is still excluded.

    Floating-point: canonicalises -0.0 -> +0.0 before byte comparison so
    that columns differing only in the sign of zero are recognised as
    duplicates.

Input/output combinations
    fit(DataFrame)  -> transform(DataFrame) : validates column names and order
    fit(ndarray)    -> transform(ndarray)   : positional mask; returns ndarray
    fit(ndarray)    -> transform(DataFrame) : positional mask; retains
                                             incoming DataFrame column names
    fit(DataFrame)  -> transform(ndarray)   : positional mask; returns ndarray

get_feature_names_out()
    Returns a NumPy object-dtype array.
    Without arguments when fit on a DataFrame; validates supplied
    input_features against fitted names when both are present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class TrainFitColumnSelector(BaseEstimator, TransformerMixin):
    """Remove constant and exact-duplicate columns using training data only."""

    def fit(self, X, y=None) -> "TrainFitColumnSelector":
        """Fit the selector on training records X (labels y are ignored)."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_: np.ndarray | None = np.asarray(
                X.columns, dtype=object
            )
            Xc = X.to_numpy()
        else:
            self.feature_names_in_ = None
            Xc = np.asarray(X)

        if Xc.ndim != 2:
            raise ValueError(f"Expected 2-D input, got shape {Xc.shape}")
        if not np.issubdtype(Xc.dtype, np.number):
            Xc = Xc.astype(np.float64)
        self.n_features_in_: int = Xc.shape[1]

        # -0.0 -> +0.0 on a comparison copy (no-op for all other finite values)
        comp = Xc + 0.0 if np.issubdtype(Xc.dtype, np.floating) else Xc.copy()

        # 1. constant columns
        self.const_mask_: np.ndarray = Xc.max(axis=0) == Xc.min(axis=0)

        # 2. duplicate non-constant columns (mutually exclusive with constant)
        nonconst_idx = np.flatnonzero(~self.const_mask_)
        seen: dict[bytes, int] = {}
        self.dup_mask_: np.ndarray = np.zeros(self.n_features_in_, dtype=bool)
        self.dup_of_: dict = {}       # dropped column id -> representative id
        for j in nonconst_idx:
            key = np.ascontiguousarray(comp[:, j]).tobytes()
            if key in seen:
                self.dup_mask_[j] = True
                self.dup_of_[self._colid(j)] = self._colid(seen[key])
            else:
                seen[key] = j

        self.keep_mask_: np.ndarray = ~(self.const_mask_ | self.dup_mask_)
        self.n_features_out_: int = int(self.keep_mask_.sum())
        self.const_cols_: list = self._ids(self.const_mask_)
        self.dup_cols_: list = self._ids(self.dup_mask_)
        return self

    def transform(self, X, y=None):
        """Apply the fitted keep_mask_ to X."""
        check_is_fitted(self, "keep_mask_")

        if isinstance(X, pd.DataFrame):
            Xv = X.to_numpy()
            if Xv.ndim != 2:
                raise ValueError(f"Expected 2-D input, got shape {Xv.shape}")
            if Xv.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"X has {Xv.shape[1]} features, expected {self.n_features_in_}"
                )
            if self.feature_names_in_ is not None:
                incoming = np.asarray(X.columns, dtype=object)
                if not np.array_equal(incoming, self.feature_names_in_):
                    raise ValueError(
                        "DataFrame column names or order do not match those "
                        "seen during fit.\n"
                        f"  fit      : {list(self.feature_names_in_)}\n"
                        f"  transform: {list(incoming)}"
                    )
                out_names = self.get_feature_names_out()
            else:
                # ndarray fit -> DataFrame transform: use incoming column names
                out_names = np.asarray(X.columns, dtype=object)[self.keep_mask_]

            return pd.DataFrame(
                Xv[:, self.keep_mask_], index=X.index, columns=out_names
            )
        else:
            Xv = np.asarray(X)
            if Xv.ndim != 2:
                raise ValueError(f"Expected 2-D input, got shape {Xv.shape}")
            if Xv.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"X has {Xv.shape[1]} features, expected {self.n_features_in_}"
                )
            return Xv[:, self.keep_mask_]

    # --- sklearn API -------------------------------------------------------

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return retained feature names as a NumPy object-dtype array.

        Parameters
        ----------
        input_features : list[str] or None
            When None and fit on a DataFrame, uses stored feature_names_in_.
            When supplied and feature_names_in_ is known, validates that they
            match.  Required when fit on a plain array.
        """
        check_is_fitted(self, "keep_mask_")

        if input_features is None:
            if self.feature_names_in_ is None:
                raise ValueError(
                    "Transformer was fit on a plain array without feature names. "
                    "Pass input_features explicitly."
                )
            source = list(self.feature_names_in_)
        else:
            provided = list(input_features)
            if len(provided) != self.n_features_in_:
                raise ValueError(
                    f"input_features has {len(provided)} elements, "
                    f"expected {self.n_features_in_}"
                )
            if self.feature_names_in_ is not None:
                expected = list(self.feature_names_in_)
                if provided != expected:
                    raise ValueError(
                        "Supplied input_features do not match names seen during fit.\n"
                        f"  fit      : {expected}\n"
                        f"  supplied : {provided}"
                    )
            source = provided

        return np.asarray(
            [n for n, k in zip(source, self.keep_mask_) if k], dtype=object
        )

    # --- internal helpers --------------------------------------------------

    def _colid(self, j: int):
        if self.feature_names_in_ is not None:
            return str(self.feature_names_in_[j])
        return int(j)

    def _ids(self, mask: np.ndarray) -> list:
        if self.feature_names_in_ is not None:
            return [str(self.feature_names_in_[j]) for j in np.flatnonzero(mask)]
        return [int(j) for j in np.flatnonzero(mask)]
