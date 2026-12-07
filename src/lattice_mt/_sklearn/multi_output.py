"""Multi-target inference with fixed checkpoint and group-specific recipes."""

import copy
import math
from numbers import Integral

import numpy as np
import torch
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from .adaptive_batching import Job, predict_jobs
from .lattice_preprocessing.catalog import load_checkpoint_path, resolve_recipe
from .lattice_preprocessing.member_features import MemberFeatures
from .member_inference import predict_member
from .multi_output_inference import assemble_prediction
from .support import CLASSIFICATION_TARGET, REGRESSION_TARGET, SupportEstimator


def _class_views(support, members):
    """Reproduce the frozen cyclic permutations of aligned target labels."""
    labels = [support.Y_support_.copy() for _ in range(members)]
    mappings = [{} for _ in range(members)]
    for target, kind in enumerate(support.target_types_):
        if kind != CLASSIFICATION_TARGET:
            continue
        codes = support.Y_support_[:, target].astype(np.int64)
        count = support.target_num_classes_[target]
        seed = int(np.random.SeedSequence([1, target, 137]).generate_state(1)[0])
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # LabelEncoder already aligns codes by value and observes every code.
        # Draw a new cycle only when ShuffleCategories runs out of offsets.
        offsets = ()
        for member in range(members):
            if member % count == 0:
                offsets = torch.randperm(count, generator=generator).tolist() if count > 1 else [0]
            permutation = (np.arange(count) - offsets[member % count]) % count
            labels[member][:, target] = permutation[codes]
            mappings[member][target] = permutation
    return labels, mappings


class LatticeMT(BaseEstimator):
    """Predict tabular classification and regression targets jointly in context.

    Each of eight balanced rounds covers every target. The checkpoint and
    group_size select a frozen preprocessing recipe. Fit prepares the labeled
    context without updating network weights.
    """

    def __init__(
        self,
        *,
        target_types,
        group_size=8,
        target_names=None,
        categorical_indices=None,
        device=None,
        model_path=None,
        repo_id=None,
        revision=None,
    ):
        self.target_types = target_types
        self.group_size = group_size
        self.target_names = target_names
        self.categorical_indices = categorical_indices
        self.device = device
        self.model_path = model_path
        self.repo_id = repo_id
        self.revision = revision

    def fit(self, X, y):
        """Prepare a labeled context. Targets follow the column order of y."""
        if np.ndim(X) != 2 or not np.shape(X)[1]:
            raise ValueError("X must be a nonempty 2D feature table")
        recipe = resolve_recipe(self.group_size)
        path = load_checkpoint_path(
            recipe, model_path=self.model_path, repo_id=self.repo_id, revision=self.revision
        )
        X_fit = copy.deepcopy(X)
        Y_fit = SupportEstimator._as_target_matrix(y).copy()
        support = SupportEstimator(
            path,
            target_types=self.target_types,
            target_names=self.target_names,
            device=self.device,
            categorical_indices=self.categorical_indices,
        ).fit(X_fit, Y_fit)

        self._recipe_ = recipe
        self._support_ = support
        self._X_fit_ = X_fit
        self._Y_fit_ = Y_fit
        self._input_columns_ = tuple(X_fit.columns) if hasattr(X_fit, "columns") else None
        self.n_features_in_ = np.shape(X_fit)[1]
        return self

    def predict_multi_target(self, X, *, group_size=None, query_chunk_size=None):
        """Return predictions, per-target matrices and regression quantiles."""
        check_is_fitted(self, "_support_")
        if np.ndim(X) != 2 or np.shape(X)[1] != self.n_features_in_ or not len(X):
            raise ValueError("Expected one or more query rows matching the fitted feature width")
        if self._input_columns_ is not None and tuple(getattr(X, "columns", ())) != self._input_columns_:
            raise ValueError("Query feature names and order must match fit")

        spec = self._recipe_ if group_size is None else resolve_recipe(group_size)
        recipe = spec["second"]
        settings = spec["common"]
        if query_chunk_size is None:
            query_chunk_size = settings["query_chunk_size"]
        elif isinstance(query_chunk_size, Integral) and not isinstance(query_chunk_size, bool) and query_chunk_size > 0:
            query_chunk_size = int(query_chunk_size)
        else:
            raise ValueError("query_chunk_size must be a positive integer")
        members = settings["ensemble_members"]
        support = self._support_
        features = MemberFeatures(
            self._X_fit_, X, support.categorical_indices, threshold=recipe["threshold"], width=recipe["width"]
        )
        target_views = (
            _class_views(support, members)
            if recipe["target"] == 2 and CLASSIFICATION_TARGET in support.target_types_
            else None
        )
        cap = spec["max_targets_per_group"] or support.n_targets_
        group_count = math.ceil(support.n_targets_ / cap)
        group_rng = np.random.default_rng(settings["group_seed"])
        order_rng = np.random.default_rng(settings["within_group_seed"])
        totals, quantiles = {}, {}

        for member, (X_support, query, mask) in enumerate(features.prepare(spec["third_id"], members=members)):
            view = copy.copy(support)
            view.X_support_, view.categorical_mask_ = X_support, mask
            if target_views is not None:
                view.Y_support_ = target_views[0][member]
            groups = np.array_split(group_rng.permutation(support.n_targets_), group_count)
            orders = [tuple(map(int, order_rng.permutation(sorted(group)))) for group in groups]
            codes = support._random_code_kwargs(member)
            jobs = [Job(view, query, order, codes) for order in sorted(orders, key=lambda o: (len(o), o))]
            results = predict_jobs(
                jobs,
                fallback=predict_member,
                batch_size=settings["member_batch_size"],
                query_chunk_size=query_chunk_size,
                support_chunk_size=settings["support_chunk_size"],
                max_batch_cells=settings["max_batch_cells"],
            )
            for values, member_quantiles in results:
                for target, value in values.items():
                    if target_views is not None and target in target_views[1][member]:
                        value = value[:, target_views[1][member][target]]
                    if member == 0:
                        totals[target] = value.astype(np.float64)
                    else:
                        totals[target] += value
                for target, value in member_quantiles.items():
                    if member == 0:
                        quantiles[target] = value.astype(np.float64)
                    else:
                        quantiles[target] += value

        values = [totals[target] / members for target in range(support.n_targets_)]
        quantiles = {target: value / members for target, value in quantiles.items()}
        for target, kind in enumerate(support.target_types_):
            labels = self._Y_fit_[:, target]
            if kind == REGRESSION_TARGET and np.unique(labels).size == 1:
                values[target].fill(float(labels[0]))
                if target in quantiles:
                    quantiles[target].fill(float(labels[0]))
        return assemble_prediction(
            support,
            values,
            quantiles,
            dict(
                model=spec["model"],
                group=spec["group"],
                second=spec["second_id"],
                third=spec["third_id"],
                inference_ensemble_size=members,
                checkpoint_sha256=spec["checkpoint"]["sha256"],
                preprocessing="selected",
            ),
        )

    def predict(self, X, *, group_size=None, query_chunk_size=None):
        """Return a matrix of labels and point predictions."""
        return self.predict_multi_target(X, group_size=group_size, query_chunk_size=query_chunk_size).prediction
