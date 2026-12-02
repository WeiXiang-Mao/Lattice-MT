"""Train-fitted feature encoding for target-group prediction."""

from __future__ import annotations


import numpy as np
from sklearn.preprocessing import OrdinalEncoder



class FeatureEncoder:
    """Fit categorical encodings and column types on the support rows."""

    MAX_CELLS = 3000000
    MAX_ONEHOT_CARD = 20
    ONEHOT_WIDTH = 300

    def __init__(self, categorical_indices=None):
        self.categorical_indices = categorical_indices

    @staticmethod
    def _array(X):
        if hasattr(X, "to_numpy"):
            # Nullable pandas dtypes need explicit conversion of pd.NA.
            try:
                array = X.to_numpy(dtype=object, na_value=np.nan, copy=True)
            except ValueError:
                # Pandas can hand back a read-only buffer for mixed-dtype blocks.
                frame = X.astype(object).where(X.notna(), np.nan)
                array = np.array(frame, dtype=object, copy=True)
        else:
            array = np.asarray(X)
        if array.ndim != 2 or not array.shape[1]:
            raise ValueError(
                "X must be a two-dimensional table with at least one feature"
            )
        if array.dtype.kind == "O":
            array = array.copy()
            array[array == None] = np.nan
        return array

    def fit(self, X, y=None):
        array = self._array(X)
        width = array.shape[1]
        self.n_features_in_ = width
        explicit = self.categorical_indices
        if explicit is not None:
            if len(set(explicit)) != len(explicit) or any(
                isinstance(i, (bool, np.bool_))
                or not isinstance(i, (int, np.integer))
                or i < 0
                or i >= width
                for i in explicit
            ):
                raise ValueError(
                    "categorical_indices must contain unique valid column indices"
                )
            cat = np.array([i in explicit for i in range(width)])
        else:
            cat = []
            for i in range(width):
                dtype = X.dtypes.iloc[i] if hasattr(X, "dtypes") else array[:, i].dtype
                kind = getattr(dtype, "kind", "O")
                categorical = kind not in "iuf"
                # Object NumPy columns containing numbers are numeric; strings
                # remain categorical (including numeric-looking strings).
                if not hasattr(X, "dtypes") and kind == "O":
                    values = array[:, i]
                    categorical = any(isinstance(v, (str, bytes)) for v in values)
                if not categorical and len(array) >= 151:
                    categorical = len(np.unique(array[:, i].astype(float))) <= 3
                cat.append(categorical)
            cat = np.asarray(cat)
        self.numeric_indices_ = np.flatnonzero(~cat)
        self.category_indices_ = np.flatnonzero(cat)
        self.ordinal_ = None
        self.code_cols_ = []
        self.onehot_ = []
        if cat.any():
            self.ordinal_ = OrdinalEncoder(
                dtype=np.float64,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-1,
            )
            self.ordinal_.fit(array[:, cat])
            for j, categories in enumerate(self.ordinal_.categories_):
                # NaN is not part of AlignCategories' fitted vocabulary.
                n = len(categories) - int(
                    any(
                        isinstance(v, (float, np.floating)) and np.isnan(v)
                        for v in categories
                    )
                )
                if n <= self.MAX_ONEHOT_CARD:
                    self.onehot_.append((j, n))
                    continue
                self.code_cols_.append(j)
            if sum(n for _, n in self.onehot_) > self.ONEHOT_WIDTH:
                # Width budget: keep the cheapest blocks, code the rest.
                keep, used = [], 0
                for j, n in sorted(self.onehot_, key=lambda t: (t[1], t[0])):
                    if used + n <= self.ONEHOT_WIDTH:
                        keep.append((j, n))
                        used += n
                    else:
                        self.code_cols_.append(j)
                self.onehot_ = sorted(keep)
                self.code_cols_.sort()
            total_width = (
                len(self.numeric_indices_)
                + len(self.code_cols_)
                + sum(n for _, n in self.onehot_)
            )
            if len(array) * max(total_width, 1) > self.MAX_CELLS:
                # Tall wide tables cost more compute than the columns return.
                self.code_cols_.extend(j for j, _ in self.onehot_)
                self.code_cols_.sort()
                self.onehot_ = []
        return self

    def transform(self, X):
        array = self._array(X)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("Query feature count differs from fit")
        numeric = array[:, self.numeric_indices_].astype(np.float64)
        parts = [numeric]
        if self.ordinal_ is None:
            return numeric
        codes = self.ordinal_.transform(array[:, self.category_indices_])
        if self.code_cols_:
            parts.append(codes[:, self.code_cols_])
        for j, n in self.onehot_:
            block = np.zeros((len(array), n))
            valid = codes[:, j]
            keep = (valid >= 0) & (valid < n)
            block[np.flatnonzero(keep), valid[keep].astype(np.int64)] = 1.0
            parts.append(block)
        return np.concatenate(parts, axis=1)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
