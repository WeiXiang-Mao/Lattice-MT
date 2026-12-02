"""Heterogeneous multi-output Lattice with H-only cross-row ICL."""

from __future__ import annotations

import os
from contextlib import nullcontext
import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from lattice_mt._model.layers import OneHotAndLinear
from lattice_mt._model.inference_config import InferenceConfig
from lattice_mt._model.kv_cache import LatticeCache
from lattice_mt._model_interleave import LatticeFourierHybridAttnResInterleave
from .learning import MultiOutputICLearning
from .row import MultiOutputInterleavedRowInteraction


CLASSIFICATION_TARGET = 1
REGRESSION_TARGET = 2


class LatticeNetwork(LatticeFourierHybridAttnResInterleave):
    """One shared table encoder with explicit per-target query tokens."""

    def __init__(
        self,
        *args,
        random_target_id: bool = False,
        target_id_dim: int = 32,
        row_rope: str = "slot",
        **kwargs,
    ) -> None:
        if int(kwargs.get("max_classes", 0)) <= 0:
            raise ValueError("The multi-output model requires max_classes > 0.")
        if row_rope != "slot":
            raise ValueError(f"Unsupported row rotary encoding {row_rope!r}.")
        # The column encoder leaves target conditioning to explicit target tokens.
        kwargs["col_target_aware"] = False
        super().__init__(*args, **kwargs)
        if target_id_dim < 1:
            raise ValueError("target_id_dim must be positive.")
        self.random_target_id = bool(random_target_id)
        self.target_id_dim = int(target_id_dim)

        icl_dim = self.embed_dim * self.row_num_cls
        base_row = self.row_interactor
        self.row_interactor = MultiOutputInterleavedRowInteraction(
            col_blocks=base_row.col_blocks,
            row_blocks=base_row.row_blocks,
            cls_tokens=base_row.cls_tokens,
            out_ln=base_row.out_ln,
            embed_dim=self.embed_dim,
            num_cls=self.row_num_cls,
            rope=base_row.rope,
        )

        self.class_target_encoder = OneHotAndLinear(self.max_classes, self.embed_dim)
        self.regression_target_encoder = nn.Linear(1, self.embed_dim)
        self.target_type_embedding = nn.Embedding(3, self.embed_dim)
        self.target_cardinality_embedding = nn.Embedding(self.max_classes + 1, self.embed_dim)
        self.target_observed_embedding = nn.Embedding(2, self.embed_dim)
        self.target_mask_token = nn.Parameter(torch.zeros(self.embed_dim))
        # A random signature is a table-local identity, not a learned slot
        # embedding. It is shared by every row of one target and resampled for
        # every forward, so the model must use equality of signatures to bind
        # support evidence to the corresponding query target.
        self.target_id_projection = (
            nn.Linear(self.target_id_dim, self.embed_dim, bias=False)
            if self.random_target_id
            else None
        )

        self.target_to_icl = nn.Linear(self.embed_dim, icl_dim)
        self.icl_predictor = MultiOutputICLearning(
            max_classes=self.max_classes,
            num_quantiles=self.num_quantiles,
            d_model=icl_dim,
            num_blocks=self.icl_num_blocks,
            nhead=self.icl_nhead,
            dim_feedforward=icl_dim * self.ff_factor,
            dropout=self.dropout,
            activation=self.activation,
            norm_first=self.norm_first,
            bias_free_ln=self.bias_free_ln,
            ssmax=self.icl_ssmax,
            zero_init=self.zero_init,
            attn_res_block_size=self.attn_res_block_size,
            attn_res_softmax=self.attn_res_softmax,
            ffn_impl=self.ffn_impl,
            sandwich_post_norm=self.sandwich_post_norm,
            qk_norm=self.qk_norm,
        )


    def _target_tokens(
        self,
        Y_train: Tensor,
        n_rows: int,
        target_mask: Tensor,
        target_types: Tensor,
        target_num_classes: Tensor,
        target_ids: Optional[Tensor] = None,
    ) -> Tensor:
        B, train_size, target_count = Y_train.shape
        values = torch.zeros(B, n_rows, target_count, device=Y_train.device, dtype=Y_train.dtype)
        values[:, :train_size] = Y_train
        cls_values = values.clamp(min=0, max=self.max_classes - 1)
        cls_encoded = self.class_target_encoder(cls_values)
        reg_encoded = self.regression_target_encoder(values.unsqueeze(-1))
        is_cls = target_types[:, None, :, None] == CLASSIFICATION_TARGET
        value_encoded = torch.where(is_cls, cls_encoded, reg_encoded)

        observed = torch.zeros(B, n_rows, target_count, dtype=torch.long, device=Y_train.device)
        observed[:, :train_size] = target_mask[:, None, :]
        mask_token = self.target_mask_token.view(1, 1, 1, -1)
        token = torch.where(observed[..., None].bool(), value_encoded, mask_token)
        token = (
            token
            + self.target_type_embedding(target_types)[:, None]
            + self.target_cardinality_embedding(
                target_num_classes.clamp(min=0, max=self.max_classes)
            )[:, None]
            + self.target_observed_embedding(observed)
        )
        if self.target_id_projection is not None:
            if target_ids is None:
                # Unit-normalized Gaussian signatures have a fixed scale while
                # retaining continuous, almost surely distinct target IDs.
                target_ids = torch.randn(
                    B,
                    target_count,
                    self.target_id_dim,
                    device=Y_train.device,
                    dtype=token.dtype,
                )
                target_ids = F.normalize(target_ids, dim=-1) * math.sqrt(self.target_id_dim)
            if target_ids.shape != (B, target_count, self.target_id_dim):
                raise ValueError(
                    "target_ids must have shape (B, T, target_id_dim) when random_target_id is enabled."
                )
            token = token + self.target_id_projection(target_ids.to(token)).unsqueeze(1)
        return token.masked_fill(~target_mask[:, None, :, None], 0.0)

    def _query_chunk_size(self) -> int:
        """Return the maximum number of query rows processed at once.

        This is intentionally a row limit, not an ensemble batch size.  The
        interleaved column FFN materializes ``(rows, features, ff_dim)``
        activations, which is the allocation that caused OOM even when the
        sklearn ensemble batch size was one.  Users with unusually small GPUs
        can lower the limit without changing predictions.
        """
        raw = getattr(self, "inference_query_chunk_size", None)
        if raw is None:
            raw = os.environ.get("LATTICE_MULTI_OUTPUT_QUERY_CHUNK_SIZE", "256")
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(
                "LATTICE_MULTI_OUTPUT_QUERY_CHUNK_SIZE must be a positive integer, "
                f"got {raw!r}."
            ) from exc
        if value < 1:
            raise ValueError("LATTICE_MULTI_OUTPUT_QUERY_CHUNK_SIZE must be a positive integer.")
        return value

    def _support_chunk_size(self) -> int:
        """Return the support-row chunk for row-local cache construction.

        The support context itself is never split semantically: each ISAB
        first forms its inducing K/V from all support rows.  This limit only
        chunks the following row-local FFN and row-attention work.  Defaulting
        to the query limit gives a safe bound without another required knob.
        """
        raw = getattr(self, "inference_support_chunk_size", None)
        if raw is None:
            raw = os.environ.get("LATTICE_MULTI_OUTPUT_SUPPORT_CHUNK_SIZE")
        if raw is None:
            return self._query_chunk_size()
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(
                "LATTICE_MULTI_OUTPUT_SUPPORT_CHUNK_SIZE must be a positive integer, "
                f"got {raw!r}."
            ) from exc
        if value < 1:
            raise ValueError("LATTICE_MULTI_OUTPUT_SUPPORT_CHUNK_SIZE must be a positive integer.")
        return value

    @staticmethod
    def _validate_target_metadata(
        target_mask: Tensor,
        target_types: Tensor,
        target_num_classes: Tensor,
        batch_size: int,
    ) -> None:
        if target_mask.ndim != 2 or target_mask.shape[0] != batch_size:
            raise ValueError("target_mask must have shape (B, T).")
        if target_types.shape != target_mask.shape or target_num_classes.shape != target_mask.shape:
            raise ValueError("target_mask/types/num_classes must have identical (B, T) shapes.")

    def _finalize_outputs(
        self,
        target_out: Tensor,
        target_mask: Tensor,
        target_types: Tensor,
        target_num_classes: Tensor,
    ) -> dict[str, Tensor]:
        """Decode per-target tokens and apply the public output masks."""
        outputs = {
            "classification_logits": self.icl_predictor.class_decoder(target_out),
            "regression_quantiles": self.icl_predictor.regression_decoder(target_out),
        }
        class_ids = torch.arange(self.max_classes, device=target_out.device).view(1, 1, 1, -1)
        valid_classes = class_ids < target_num_classes[:, None, :, None]
        is_classification = (target_types == CLASSIFICATION_TARGET)[:, None, :, None]
        logits = outputs["classification_logits"]
        # Under AMP/float16 the logits are half precision, where -1e9 overflows.
        neg_fill = max(-1e9, torch.finfo(logits.dtype).min)
        valid_logits = logits.masked_fill(is_classification & ~valid_classes, neg_fill)
        outputs["classification_logits"] = torch.where(
            is_classification, valid_logits, torch.zeros_like(valid_logits)
        )
        outputs["regression_quantiles"] = outputs["regression_quantiles"].masked_fill(
            ~((target_types == REGRESSION_TARGET) & target_mask)[:, None, :, None],
            0.0,
        )
        return outputs

    def forward(
        self,
        X: Tensor,
        Y_train: Tensor,
        target_mask: Tensor,
        target_types: Tensor,
        target_num_classes: Tensor,
        d: Optional[Tensor] = None,
        cat_mask: Optional[Tensor] = None,
        target_ids: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        B, n_rows, n_features = X.shape
        if Y_train.ndim != 3 or Y_train.shape[0] != B:
            raise ValueError("Y_train must have shape (B, train_size, T).")
        if Y_train.shape[-1] != target_mask.shape[-1]:
            raise ValueError("Y_train and target metadata disagree on target count.")
        self._validate_target_metadata(target_mask, target_types, target_num_classes, B)
        train_size = Y_train.shape[1]
        if not 0 < train_size < n_rows:
            raise ValueError("train_size must leave at least one query row.")
        if d is not None and len(d.unique()) == 1 and d[0] == n_features:
            d = None

        target_tokens = self._target_tokens(
            Y_train,
            n_rows,
            target_mask,
            target_types,
            target_num_classes,
            target_ids=target_ids,
        )
        # target_aware=False, so this y only communicates train_size to the
        # existing feature embedder and is never added to X representations.
        dummy_y = Y_train[..., 0]
        embeddings = self.col_embedder(
            X,
            y_train=dummy_y,
            d=d,
            embed_with_test=False,
            cat_mask=cat_mask,
        )
        H, Z = self.row_interactor(
            embeddings, target_tokens=target_tokens, target_mask=target_mask,
            d=d, train_size=train_size,
        )
        outputs = self.icl_predictor(
            H,
            self.target_to_icl(Z),
            target_mask=target_mask,
            train_size=train_size,
        )
        # Keep the uncached training/evaluation path structurally identical to
        # old checkpoints; only centralize the output validity masks.
        class_ids = torch.arange(self.max_classes, device=X.device).view(1, 1, 1, -1)
        valid_classes = class_ids < target_num_classes[:, None, :, None]
        is_classification = (target_types == CLASSIFICATION_TARGET)[:, None, :, None]
        logits = outputs["classification_logits"]
        # Under AMP/float16 the logits are half precision, where -1e9 overflows.
        neg_fill = max(-1e9, torch.finfo(logits.dtype).min)
        valid_logits = logits.masked_fill(is_classification & ~valid_classes, neg_fill)
        outputs["classification_logits"] = torch.where(
            is_classification, valid_logits, torch.zeros_like(valid_logits)
        )
        outputs["regression_quantiles"] = outputs["regression_quantiles"].masked_fill(
            ~((target_types == REGRESSION_TARGET) & target_mask)[:, None, :, None],
            0.0,
        )
        return outputs

    def _cache_store(
        self,
        X_train: Tensor,
        Y_train: Tensor,
        target_mask: Tensor,
        target_types: Tensor,
        target_num_classes: Tensor,
        *,
        target_ids: Optional[Tensor],
        cat_mask: Optional[Tensor],
        inference_config: InferenceConfig,
    ) -> None:
        """Build every support-side cache without ever sampling support rows."""
        B, train_size, n_features = X_train.shape
        if Y_train.shape[:2] != (B, train_size):
            raise ValueError("X_train and Y_train must contain the same support rows.")
        self._validate_target_metadata(target_mask, target_types, target_num_classes, B)
        if Y_train.shape[-1] != target_mask.shape[-1]:
            raise ValueError("Y_train and target metadata disagree on target count.")

        self._cache = LatticeCache(
            train_shape=tuple(X_train.shape),
            target_ids=target_ids.detach().clone() if target_ids is not None else None,
            target_mask=target_mask.detach().clone(),
            target_types=target_types.detach().clone(),
            target_num_classes=target_num_classes.detach().clone(),
        )
        target_tokens = self._target_tokens(
            Y_train,
            train_size,
            target_mask,
            target_types,
            target_num_classes,
            target_ids=target_ids,
        )
        embeddings = self.col_embedder.forward_with_cache(
            X_train,
            col_cache=self._cache.col_cache,
            y_train=Y_train[..., 0],
            use_cache=False,
            store_cache=True,
            mgr_config=inference_config.COL_CONFIG,
            cat_mask=cat_mask,
        )
        H, Z = self.row_interactor.forward_with_cache(
            embeddings,
            target_tokens,
            target_mask,
            self._cache.col_cache,
            train_size=train_size,
            use_cache=False,
            store_cache=True,
            support_chunk_size=self._support_chunk_size(),
        )
        # The ICL cache needs H/Z, not the full feature grid or input target tokens.
        del embeddings, target_tokens
        self.icl_predictor.forward_with_cache(
            H,
            self.target_to_icl(Z),
            target_mask,
            self._cache.icl_cache,
            train_size=train_size,
            use_cache=False,
            store_cache=True,
        )

    def _cache_predict_chunk(
        self,
        X_test: Tensor,
        *,
        target_mask: Tensor,
        target_types: Tensor,
        target_num_classes: Tensor,
        target_ids: Optional[Tensor],
        cat_mask: Optional[Tensor],
        inference_config: InferenceConfig,
    ) -> dict[str, Tensor]:
        """Predict one query-only chunk from the cached full support context."""
        if self._cache is None:
            raise ValueError("No multi-output cache is available.")
        B = X_test.shape[0]
        self._validate_target_metadata(target_mask, target_types, target_num_classes, B)
        if target_ids is None:
            target_ids = self._cache.target_ids
        empty_targets = X_test.new_empty(B, 0, target_mask.shape[-1])
        target_tokens = self._target_tokens(
            empty_targets,
            X_test.shape[1],
            target_mask,
            target_types,
            target_num_classes,
            target_ids=target_ids,
        )
        embeddings = self.col_embedder.forward_with_cache(
            X_test,
            col_cache=self._cache.col_cache,
            use_cache=True,
            store_cache=False,
            mgr_config=inference_config.COL_CONFIG,
            cat_mask=cat_mask,
        )
        H, Z = self.row_interactor.forward_with_cache(
            embeddings,
            target_tokens,
            target_mask,
            self._cache.col_cache,
            use_cache=True,
            store_cache=False,
        )
        target_out = self.icl_predictor.forward_with_cache(
            H,
            self.target_to_icl(Z),
            target_mask,
            self._cache.icl_cache,
            use_cache=True,
            store_cache=False,
        )
        return self._finalize_outputs(target_out, target_mask, target_types, target_num_classes)

    def forward_with_cache(
        self,
        X_train: Optional[Tensor] = None,
        Y_train: Optional[Tensor] = None,
        X_test: Optional[Tensor] = None,
        target_mask: Optional[Tensor] = None,
        target_types: Optional[Tensor] = None,
        target_num_classes: Optional[Tensor] = None,
        *,
        target_ids: Optional[Tensor] = None,
        use_cache: bool = False,
        store_cache: bool = True,
        cache: Optional[LatticeCache] = None,
        cache_mode: str = "kv",
        inference_config: Optional[InferenceConfig] = None,
        cat_mask: Optional[Tensor] = None,
    ) -> Optional[dict[str, Tensor]]:
        """Exact full-support inference with query-side row chunking.

        Support rows are processed once to create column and ICL K/V caches.
        Each query chunk then sees the same complete support K/Vs as the
        unchunked causal forward.  No support subsampling, approximation, or
        target dropping is used.
        """
        if cache is not None:
            self._cache = cache
            use_cache, store_cache = True, False
        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True.")
        if cache_mode != "kv":
            raise NotImplementedError("Multi-output cached inference currently supports cache_mode='kv' only.")
        if inference_config is None:
            inference_config = InferenceConfig()

        if store_cache:
            if any(value is None for value in (X_train, Y_train, target_mask, target_types, target_num_classes)):
                raise ValueError(
                    "X_train, Y_train, target_mask, target_types, and target_num_classes are required "
                    "when store_cache=True."
                )
            autocast = (
                torch.autocast(device_type="cuda")
                if X_train.is_cuda and inference_config.COL_CONFIG.use_amp
                else nullcontext()
            )
            with autocast:
                self._cache_store(
                    X_train,
                    Y_train,
                    target_mask,
                    target_types,
                    target_num_classes,
                    target_ids=target_ids,
                    cat_mask=cat_mask,
                    inference_config=inference_config,
                )
            if X_test is None:
                return None

        if X_test is None:
            raise ValueError("X_test is required when use_cache=True or when requesting predictions.")
        if self._cache is None or self._cache.is_empty():
            raise ValueError("No populated multi-output cache is available.")
        if target_mask is None:
            target_mask = self._cache.target_mask
        if target_types is None:
            target_types = self._cache.target_types
        if target_num_classes is None:
            target_num_classes = self._cache.target_num_classes
        if any(value is None for value in (target_mask, target_types, target_num_classes)):
            raise ValueError("Target metadata is required when cache metadata is unavailable.")

        pieces: dict[str, list[Tensor]] = {}
        chunk_size = self._query_chunk_size()
        for start in range(0, X_test.shape[1], chunk_size):
            # Build a fresh context for every chunk; context-manager instances
            # are not generally reusable after ``__exit__``.
            with (
                torch.autocast(device_type="cuda")
                if X_test.is_cuda and inference_config.COL_CONFIG.use_amp
                else nullcontext()
            ):
                chunk = self._cache_predict_chunk(
                    X_test[:, start : start + chunk_size],
                    target_mask=target_mask,
                    target_types=target_types,
                    target_num_classes=target_num_classes,
                    target_ids=target_ids,
                    cat_mask=cat_mask,
                    inference_config=inference_config,
                )
            for key, value in chunk.items():
                # Prediction tensors are small compared with the feature-grid
                # intermediates.  Offloading them immediately ensures a long
                # test set cannot accumulate GPU output memory across chunks.
                pieces.setdefault(key, []).append(value.float().cpu())
            del chunk
        return {key: torch.cat(values, dim=1) for key, values in pieces.items()}
