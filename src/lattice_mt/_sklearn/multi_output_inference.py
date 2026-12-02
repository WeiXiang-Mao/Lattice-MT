"""Typed multi-output predictions in fitted target order."""
from dataclasses import dataclass

import numpy as np


@dataclass
class TargetMatrix:
    name: str
    values: np.ndarray
    kind: str
    classes: tuple | None = None


@dataclass
class MultiTargetPrediction:
    prediction: np.ndarray
    target_matrices: list[TargetMatrix]
    metadata: dict
    quantiles: dict


def assemble_prediction(support, values, quantiles, metadata):
    columns, matrices = [], []
    for j, value in enumerate(values):
        if support.target_types_[j] == 1:
            classes = support.target_encoders_[j].classes_
            if value.shape[1] != len(classes) or not np.isfinite(value).all() or (value < 0).any():
                raise ValueError("Invalid classification probabilities")
            if not np.allclose(value.sum(-1), 1., atol=1e-5):
                raise ValueError("Classification probability rows must sum to one")
            columns.append(classes[value.argmax(-1)])
            matrices.append(TargetMatrix(support.target_names_[j], value, "class_probability", tuple(classes)))
        else:
            if value.ndim != 2 or value.shape[1] != 1 or not np.isfinite(value).all():
                raise ValueError("Regression point prediction must be finite with shape (N, 1)")
            columns.append(value[:, 0])
            matrices.append(TargetMatrix(support.target_names_[j], value, "point_prediction"))
    # Never coerce numeric regression outputs into strings when mixed with labels.
    if all(np.issubdtype(c.dtype, np.number) for c in columns):
        prediction = np.column_stack(columns)
    else:
        prediction = np.empty((len(columns[0]), support.n_targets_), dtype=object)
        for j, c in enumerate(columns):
            prediction[:, j] = c
    return MultiTargetPrediction(prediction, matrices, metadata,
                                 {support.target_names_[j]: q for j, q in quantiles.items()})
