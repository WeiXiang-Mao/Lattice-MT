"""Support and query feature views for the published checkpoint."""

import numpy as np

from .ensemble import FeatureEncoder
from .numerical import NumericView


def fill_pair(support, query):
    valid = np.isfinite(support)
    fill = np.where(valid, support, 0.0).sum(0) / np.maximum(valid.sum(0), 1)
    return np.where(valid, support, fill), np.where(np.isfinite(query), query, fill)


def encode(X, query, categorical_indices):
    encoder = FeatureEncoder(categorical_indices)
    support = encoder.fit_transform(X)
    query = encoder.transform(query)
    numeric_width = len(encoder.numeric_indices_)
    return (
        support[:, :numeric_width], query[:, :numeric_width],
        support[:, numeric_width:], query[:, numeric_width:],
    ), encoder


def feature_arrays(parts, threshold):
    support, query, support_categorical, query_categorical = parts
    support, query = fill_pair(support, query)
    blocks, queries = [], []
    for start in range(0, support.shape[1], 32):
        features = slice(start, start + 32)
        view = NumericView(threshold).fit(support[:, features])
        fitted, transformed = fill_pair(view.X_transformed_, view.transform(query[:, features]))
        blocks.append(fitted)
        queries.append(transformed)

    numeric_width = sum(block.shape[1] for block in blocks)
    keep = (support_categorical != support_categorical[:1]).any(0)
    blocks.append(support_categorical[:, keep])
    queries.append(query_categorical[:, keep])
    X, query = np.column_stack(blocks), np.column_stack(queries)
    mask = np.arange(X.shape[1]) >= numeric_width
    if not X.shape[1]:
        X, query = np.zeros((len(X), 1)), np.zeros((len(query), 1))
        mask = np.array([False])
    return (
        np.ascontiguousarray(X, dtype=np.float32),
        np.ascontiguousarray(query, dtype=np.float32),
        mask,
        numeric_width,
    )
