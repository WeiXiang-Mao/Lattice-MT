"""Checkpoint loading and labeled context preparation."""
from __future__ import annotations
from pathlib import Path
from typing import Iterable
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator
from sklearn.preprocessing import LabelEncoder, StandardScaler
from lattice_mt._model_multioutput import LatticeNetwork
from .preprocessing import TransformToNumerical, UniqueFeatureFilter
from .sklearn_utils import validate_data


CLASSIFICATION_TARGET = 1
REGRESSION_TARGET = 2
MODEL_IMPL = "lattice-multioutput-v1"


def _normalize_target_type(value: str | int) -> int:
    if isinstance(value, (int, np.integer)):
        value = int(value)
        if value in (CLASSIFICATION_TARGET, REGRESSION_TARGET):
            return value
    normalized = str(value).strip().lower().replace("-", "_")
    if normalized in {"classification", "classifier", "class", "categorical", "cls"}:
        return CLASSIFICATION_TARGET
    if normalized in {"regression", "regressor", "continuous", "numeric", "reg"}:
        return REGRESSION_TARGET
    raise ValueError(
        f"Unknown target type {value!r}; expected 'classification' or 'regression'."
    )


class SupportEstimator(BaseEstimator):
    """Load a frozen checkpoint and prepare its labeled context."""

    def __init__(self, model_path, *, target_types, target_names, device, categorical_indices):
        self.model_path = model_path
        self.target_types = target_types
        self.target_names = target_names
        self.device = device
        self.categorical_indices = categorical_indices

    def _resolve_device(self) -> None:
        requested = self.device
        if requested is None:
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(requested)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        elif device.type == "cpu":
            device = torch.device("cpu")
        self.device_ = device

    def _load_model(self) -> None:
        path = Path(self.model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Multi-output checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "config" not in checkpoint or "state_dict" not in checkpoint:
            raise ValueError("Checkpoint must contain 'config' and 'state_dict'.")
        model_impl = checkpoint.get("model_impl", MODEL_IMPL)
        if model_impl != MODEL_IMPL:
            raise ValueError(
                f"Expected model_impl={MODEL_IMPL!r}, found {model_impl!r}."
            )
        task_mode = checkpoint.get("task_mode", "multi_output")
        if task_mode != "multi_output":
            raise ValueError(
                f"Expected a multi_output checkpoint, found task_mode={task_mode!r}."
            )
        self.model_config_ = dict(checkpoint["config"])
        self.model_ = LatticeNetwork(
            **self.model_config_
        )
        self.model_.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model_.to(self.device_).eval()
        self.model_path_ = path

    @staticmethod
    def _as_target_matrix(y) -> np.ndarray:
        array = np.asarray(y)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2:
            raise ValueError("y must have shape (n_samples,) or (n_samples, n_targets).")
        if array.shape[1] < 1:
            raise ValueError("y must contain at least one target.")
        return array

    def _resolve_target_types(self, target_count: int) -> np.ndarray:
        configured = self.target_types
        if configured is None:
            raise ValueError(
                "target_types is required. Use 'classification', 'regression', or one entry per target."
            )
        if isinstance(configured, (str, int, np.integer)):
            values: Iterable[str | int] = [configured] * target_count
        else:
            values = list(configured)
            if len(values) != target_count:
                raise ValueError(
                    f"target_types has {len(values)} entries, but y has {target_count} targets."
                )
        return np.asarray([_normalize_target_type(value) for value in values], dtype=np.int64)

    def _resolve_target_names(self, target_count: int) -> tuple[str, ...]:
        if self.target_names is None:
            return tuple(f"target_{idx}" for idx in range(target_count))
        names = tuple(str(name) for name in self.target_names)
        if len(names) != target_count:
            raise ValueError(
                f"target_names has {len(names)} entries, but y has {target_count} targets."
            )
        if len(set(names)) != len(names):
            raise ValueError("target_names must be unique.")
        return names

    def fit(self, X, y):
        """Store and preprocess support data for in-context prediction."""
        if y is None:
            raise ValueError("y is required.")
        X, y = validate_data(self, X, y, dtype=None, skip_check_array=True)
        Y = self._as_target_matrix(y)
        if len(X) != len(Y):
            raise ValueError("X and y have inconsistent numbers of samples.")
        if len(X) < 2:
            raise ValueError("At least two support rows are required.")
        self._resolve_device()
        self._load_model()
        self.n_targets_ = Y.shape[1]
        self.target_types_ = self._resolve_target_types(self.n_targets_)
        self.target_names_ = self._resolve_target_names(self.n_targets_)

        encoder = TransformToNumerical(categorical_indices=self.categorical_indices)
        numeric = np.asarray(encoder.fit_transform(X), dtype=np.float32)
        if UniqueFeatureFilter().fit_transform(numeric).shape[1] < 1:
            raise ValueError("No non-constant input features remain after preprocessing.")

        self.target_encoders_ = []
        self.target_num_classes_ = np.zeros(self.n_targets_, dtype=np.int64)
        Y_encoded = np.empty((len(Y), self.n_targets_), dtype=np.float32)
        for target_idx, kind in enumerate(self.target_types_):
            column = Y[:, target_idx]
            if kind == CLASSIFICATION_TARGET:
                encoder = LabelEncoder().fit(column)
                class_count = len(encoder.classes_)
                if class_count > self.model_.max_classes:
                    raise ValueError(
                        f"Classification target {self.target_names_[target_idx]!r} has {class_count} classes; "
                        f"the checkpoint supports at most {self.model_.max_classes}."
                    )
                Y_encoded[:, target_idx] = encoder.transform(column)
                self.target_num_classes_[target_idx] = class_count
            else:
                try:
                    numeric = np.asarray(column, dtype=np.float32)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Regression target {self.target_names_[target_idx]!r} must be numeric."
                    ) from error
                if not np.isfinite(numeric).all():
                    raise ValueError(
                        f"Regression target {self.target_names_[target_idx]!r} contains non-finite values."
                    )
                encoder = StandardScaler().fit(numeric.reshape(-1, 1))
                Y_encoded[:, target_idx] = encoder.transform(
                    numeric.reshape(-1, 1)
                ).ravel()
            self.target_encoders_.append(encoder)
        self.Y_support_ = Y_encoded
        return self

    def _random_code_kwargs(self, ensemble_idx: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator(device="cpu").manual_seed(1 + ensemble_idx)
        kwargs: dict[str, torch.Tensor] = {}
        if self.model_.random_target_id:
            target_ids = torch.randn(
                1, self.n_targets_, self.model_.target_id_dim, generator=generator
            )
            target_ids = F.normalize(target_ids, dim=-1) * np.sqrt(self.model_.target_id_dim)
            kwargs["target_ids"] = target_ids.to(self.device_)
        return kwargs
