from __future__ import annotations
import numpy as np
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.validation import check_is_fitted
from .sklearn_utils import validate_data


class TransformToNumerical(TransformerMixin, BaseEstimator):
    """Transform non-numerical data in a DataFrame to numerical representations.

    This transformer automatically detects and converts categorical variables, text features,
    and boolean data types into numerical representations suitable for machine learning models.

    Parameters
    ----------
    verbose : bool, default=False
        Whether to print information about column classifications.

    Attributes
    ----------
    tfm_ : ColumnTransformer or FunctionTransformer
        The fitted transformer that handles the conversion of different column types.

        - If input is a DataFrame: a ``ColumnTransformer`` with ``OrdinalEncoder``
          for categorical columns and ``SimpleImputer`` for numeric columns.
        - If input is not a DataFrame: a ``FunctionTransformer`` that passes data
          through unchanged.
    """

    def __init__(self, verbose: bool = False, categorical_indices=None):
        self.verbose = verbose
        self.categorical_indices = categorical_indices

    def fit(self, X, y=None):
        """Configure transformers for different column types in the input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training data. If a DataFrame, column types are used to determine
            appropriate transformations.

        y : None
            Ignored.

        Returns
        -------
        self : TransformToNumerical
            Returns self.
        """

        cat_tfm = OrdinalEncoder(
            dtype=np.int64, handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
        )
        num_tfm = SimpleImputer()

        if self.categorical_indices is not None:
            width = np.shape(X)[1]
            cat_pos = list(self.categorical_indices)
            if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0 or i >= width for i in cat_pos):
                raise ValueError("categorical_indices must contain valid original-column indices.")
            if len(set(cat_pos)) != len(cat_pos):
                raise ValueError("categorical_indices must not contain duplicates.")
            numeric_pos = [i for i in range(width) if i not in cat_pos]
            self.tfm_ = ColumnTransformer(
                transformers=[("categorical", cat_tfm, cat_pos), ("continuous", num_tfm, numeric_pos)]
            )
        elif not hasattr(X, "columns"):  # proxy way to check whether X is a dataframe without importing pandas
            # no dataframe, so we can't do column-wise transformations. Instead, we check if it's already numeric and if not, raise an error.

            # For compatibility with sklearn's tests
            if issparse(X):
                raise TypeError(
                    "Sparse input is not supported by Lattice. "
                    "Convert X to a dense array, e.g. with X.toarray()."
                )
            X_arr = np.asarray(X)
            try:
                X_arr.astype(np.float64)
            except (ValueError, TypeError) as e:
                # Preserve the original exception type so that, e.g., object arrays
                # holding non-string/non-number elements still raise a TypeError.
                raise type(e)(
                    "NumPy arrays passed to Lattice must be castable to a numeric dtype, "
                    f"but casting to float64 failed with: {e}. "
                    "If your data contains categorical or string columns, pass it as a pandas "
                    "DataFrame instead, so each column can be typed and preprocessed accordingly."
                ) from None
            self.tfm_ = num_tfm

        else:

            cat_cols = make_column_selector(dtype_include=["string", "object", "category", "boolean"])(X)
            cat_pos = [X.columns.get_loc(col) for col in cat_cols]

            high_cardinality_cols = [col for col in cat_cols if X[col].nunique() > 40]
            if high_cardinality_cols:
                import warnings

                warnings.warn(
                    f"The following categorical columns have a cardinality above 40: {high_cardinality_cols}. "
                    "High-cardinality columns might benefit from a better encoding than ordinal encoding, "
                    "e.g. Skrub's TableVectorizer for strings."
                )

            numeric_cols = make_column_selector(dtype_include="number")(X)
            numeric_pos = [X.columns.get_loc(col) for col in numeric_cols]

            self.tfm_ = ColumnTransformer(
                transformers=[("categorical", cat_tfm, cat_pos), ("continuous", num_tfm, numeric_pos)]
            )

        self.tfm_.fit(X)

        # ColumnTransformer reorders columns; imputation can also drop empty ones.
        width = self.tfm_.transform(X[:1]).shape[1]
        self.categorical_mask_ = np.zeros(width, dtype=bool)
        if hasattr(self.tfm_, "output_indices_"):
            self.categorical_mask_[self.tfm_.output_indices_["categorical"]] = True

        if self.verbose and hasattr(X, "columns") and hasattr(self.tfm_, "transformers_"):
            selected_cols = []
            for name, tfm, pos in self.tfm_.transformers_:
                if tfm != "drop":
                    cols = list(X.columns[pos])
                    selected_cols.extend(cols)
                    print(f"Columns classified as {name}: {cols}")

            dropped_cols = set(X.columns).difference(set(selected_cols))
            if len(dropped_cols) >= 1:
                print(f"The following columns are not used due to their data type: {list(dropped_cols)}")

        return self

    def transform(self, X):
        """Transform features using the fitted transformer.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The data to transform.

        Returns
        -------
        X_out : ndarray of shape (n_samples, n_features)
            Transformed array with numerical representations.
        """
        return self.tfm_.transform(X)


class UniqueFeatureFilter(TransformerMixin, BaseEstimator):
    """Filter that removes features with only one unique value in the training set.

    Parameters
    ----------
    threshold : int, default=1
        Features with unique values less than or equal to this threshold will be removed.

    Attributes
    ----------
    n_features_in_ : int
        Number of features in the training data.

    n_features_out_ : int
        Number of features after filtering.

    features_to_keep_ : ndarray
        Boolean mask for features to keep.

    Notes
    -----
    1. Features with unique values <= ``threshold`` are removed.
    2. When the input dataset has very few samples
       (:math:`n_{\\text{samples}} \\le \\text{threshold}`), all features are preserved
       regardless of their unique value counts. This is a safety mechanism because:

       - With few samples, it's difficult to reliably assess feature variability.
       - A feature might appear constant in few samples but vary in the complete dataset.
    """

    def __init__(self, threshold: int = 1):
        self.threshold = threshold

    def fit(self, X, y=None):
        """Learn which features to keep based on unique value counts.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training data.

        y : None
            Ignored.

        Returns
        -------
        self : object
            Returns self.
        """
        X = validate_data(self, X)

        # If there are very few samples, keep all features
        if X.shape[0] <= self.threshold:
            self.features_to_keep_ = np.ones(self.n_features_in_, dtype=bool)
        else:
            # For each feature, check if it has more than threshold unique values
            self.features_to_keep_ = np.array(
                [len(np.unique(X[:, i])) > self.threshold for i in range(self.n_features_in_)]
            )

        self.n_features_out_ = np.sum(self.features_to_keep_)

        return self

    def transform(self, X):
        """Filter features according to unique value counts.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data.

        Returns
        -------
        X_out : ndarray of shape (n_samples, n_features_out_)
            Transformed array with selected features.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)

        return X[:, self.features_to_keep_]
