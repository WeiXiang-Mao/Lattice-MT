"""Interleaved table encoder that carries target tokens only in row attention."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from lattice_mt._model.kv_cache import KVCache, KVCacheEntry


def _chunk_len(total: int, seq_len: int, budget: int, batch: int = 1) -> int:
    """Number of ``total`` items that keep the chunk under ``budget`` cells.

    A chunk holds ``batch * items * seq_len`` cells, so the budget has to be
    shared across the leading batch dimension as well (an ensemble of ``E``
    tables otherwise overshoots it by ``E``). Chunks are kept equally sized, so
    a table that barely exceeds the budget does not degenerate into one full
    chunk plus a nearly empty tail.
    """
    if budget <= 0 or seq_len <= 0 or total <= 0:
        return total
    step = max(1, budget // (seq_len * max(1, batch)))
    if step >= total:
        return total
    n_chunks = -(-total // step)
    return -(-total // n_chunks)


class MultiOutputInterleavedRowInteraction(nn.Module):
    """Alternate feature-only column attention and target-aware row attention."""

    def __init__(
        self,
        *,
        col_blocks: nn.ModuleList,
        row_blocks: nn.ModuleList,
        cls_tokens: nn.Parameter,
        out_ln: nn.Module,
        embed_dim: int,
        num_cls: int,
        rope: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if len(col_blocks) != len(row_blocks) or not len(col_blocks):
            raise ValueError("Multi-output interleave requires equal, non-empty col/row stacks.")
        self.col_blocks = col_blocks
        self.row_blocks = row_blocks
        self.cls_tokens = cls_tokens
        self.out_ln = out_ln
        self.embed_dim = embed_dim
        self.num_cls = num_cls
        self.rope = rope

    def _column_pass(
        self,
        features: Tensor,
        train_size: Optional[int],
        index: int,
        *,
        col_cache: Optional[KVCache] = None,
        use_cache: bool = False,
        store_cache: bool = False,
    ) -> Tensor:
        # Only X feature streams cross rows. Target streams never enter this
        # path, which is the central H/feature-bus constraint of the model.
        budget = getattr(self, "inference_max_batch_cells", 0)
        if budget > 0 and not self.training and not torch.is_grad_enabled():
            return self._column_pass_chunked(
                features, train_size, index, budget, col_cache, use_cache, store_cache
            )
        src = features.transpose(1, 2)
        if col_cache is None:
            if use_cache or store_cache:
                raise ValueError("col_cache is required for cached interleaved inference.")
            out = self.col_blocks[index](src, train_size)
        else:
            out = self.col_blocks[index].forward_with_cache(
                src,
                col_cache=col_cache,
                block_idx=index,
                train_size=train_size,
                use_cache=use_cache,
                store_cache=store_cache,
            )
        return out.transpose(1, 2)

    def _column_pass_chunked(
        self,
        features: Tensor,
        train_size: Optional[int],
        index: int,
        budget: int,
        col_cache: Optional[KVCache] = None,
        use_cache: bool = False,
        store_cache: bool = False,
    ) -> Tensor:
        """Column block over feature-group chunks, written back in place.

        Every feature group owns its own inducing points, so a group's output
        does not depend on which other groups share the batch: splitting ``G``
        is exact. The per-chunk K/V entries of the cached path are re-assembled
        into the single per-block entry the rest of the pipeline expects.
        """
        B, T, G, _ = features.shape
        step = _chunk_len(G, T, budget, B)

        if step >= G:
            src = features.transpose(1, 2)
            if col_cache is None:
                out = self.col_blocks[index](src, train_size)
            else:
                out = self.col_blocks[index].forward_with_cache(
                    src, col_cache, index, train_size, use_cache, store_cache
                )
            return out.transpose(1, 2)

        if col_cache is None:
            for g0 in range(0, G, step):
                chunk = features[:, :, g0 : g0 + step]
                out = self.col_blocks[index](chunk.transpose(1, 2), train_size)
                chunk.copy_(out.transpose(1, 2))
            return features

        if use_cache:
            entry = col_cache.kv[index]
            # Entries keep the full batch shape: (B, G, num_heads, seq, head_dim).
            col_dim = entry.key.dim() - 4
            for g0 in range(0, G, step):
                g1 = min(g0 + step, G)
                shim = KVCache()
                shim.kv[index] = KVCacheEntry(
                    key=entry.key.narrow(col_dim, g0, g1 - g0),
                    value=entry.value.narrow(col_dim, g0, g1 - g0),
                )
                chunk = features[:, :, g0:g1]
                out = self.col_blocks[index].forward_with_cache(
                    chunk.transpose(1, 2), shim, index, train_size, True, False
                )
                chunk.copy_(out.transpose(1, 2))
            return features

        entries = []
        for g0 in range(0, G, step):
            tmp = KVCache()
            chunk = features[:, :, g0 : g0 + step]
            out = self.col_blocks[index].forward_with_cache(
                chunk.transpose(1, 2), tmp, index, train_size, False, True
            )
            chunk.copy_(out.transpose(1, 2))
            entries.append(tmp.kv[index])
        col_cache.kv[index] = KVCacheEntry.concat(entries, dim=entries[0].key.dim() - 4)
        return features

    def _prepare_column_cache(self, features, col_cache, index, train_size):
        # Split independent feature groups, NEVER the support-row attention context.
        B, N, G, _ = features.shape
        step = _chunk_len(G, N, getattr(self, "inference_max_batch_cells", 0), B)
        entries = []
        for start in range(0, G, step):
            temporary = KVCache()
            self.col_blocks[index].prepare_cache(
                features[:, :, start:start + step].transpose(1, 2),
                temporary, index, train_size,
            )
            entries.append(temporary.kv[index])
        col_cache.kv[index] = KVCacheEntry.concat(entries, dim=entries[0].key.dim() - 4)

    def _row_block(
        self, index: int, tokens: Tensor, key_mask: Optional[Tensor]
    ) -> Tensor:
        return self.row_blocks[index](tokens, key_padding_mask=key_mask, rope=self.rope)

    def _row_block_final(
        self,
        index: int,
        queries: Tensor,
        memory: Tensor,
        key_mask: Optional[Tensor],
    ) -> Tensor:
        # The readout stays position-free: its queries are [class, target] while
        # the memory is [class, feature, target], so arange positions would put
        # every target query in a frame shifted by the feature count. Memory
        # already carries the row positions from the rotated rounds above.
        return self.row_blocks[index](
            q=queries,
            k=memory,
            v=memory,
            key_padding_mask=key_mask,
            rope=None,
        )

    def _round(
        self,
        index: int,
        cls: Tensor,
        features: Tensor,
        targets: Tensor,
        key_mask: Optional[Tensor],
        train_size: Optional[int],
        col_cache: Optional[KVCache] = None,
        use_cache: bool = False,
        store_cache: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        features = self._column_pass(
            features,
            train_size,
            index,
            col_cache=col_cache,
            use_cache=use_cache,
            store_cache=store_cache,
        )
        tokens = torch.cat((cls, features, targets), dim=2)
        tokens = self._row_block(index, tokens, key_mask)
        feature_end = self.num_cls + features.shape[2]
        return (
            tokens[..., : self.num_cls, :],
            tokens[..., self.num_cls : feature_end, :],
            tokens[..., feature_end:, :],
        )

    def _final_round(
        self,
        index: int,
        cls: Tensor,
        features: Tensor,
        targets: Tensor,
        key_mask: Optional[Tensor],
        train_size: Optional[int],
        col_cache: Optional[KVCache] = None,
        use_cache: bool = False,
        store_cache: bool = False,
    ) -> Tensor:
        features = self._column_pass(
            features,
            train_size,
            index,
            col_cache=col_cache,
            use_cache=use_cache,
            store_cache=store_cache,
        )
        memory = torch.cat((cls, features, targets), dim=2)
        queries = torch.cat((cls, targets), dim=2)
        return self._row_block_final(index, queries, memory, key_mask)

    def forward(
        self,
        embeddings: Tensor,
        target_tokens: Tensor,
        target_mask: Tensor,
        d: Optional[Tensor] = None,
        train_size: Optional[int] = None,
    ) -> tuple[Tensor, Tensor]:
        B, N, _HC, _E = embeddings.shape
        features = embeddings[:, :, self.num_cls :, :]
        cls = self.cls_tokens.to(features).expand(B, N, self.num_cls, self.embed_dim)
        targets = target_tokens

        feature_count = features.shape[2]
        target_count = targets.shape[2]
        if d is None:
            feature_padding = torch.zeros(B, feature_count, dtype=torch.bool, device=features.device)
        else:
            indices = torch.arange(feature_count, device=features.device).view(1, feature_count)
            feature_padding = indices >= d.clamp(max=feature_count).view(B, 1)
        token_padding = torch.cat(
            (
                torch.zeros(B, self.num_cls, dtype=torch.bool, device=features.device),
                feature_padding,
                ~target_mask,
            ),
            dim=-1,
        )
        key_mask = token_padding[:, None, :].expand(B, N, self.num_cls + feature_count + target_count)

        last = len(self.col_blocks) - 1
        for index in range(last):
            cls, features, targets = self._round(
                index, cls, features, targets, key_mask, train_size
            )

        output = self._final_round(
            last, cls, features, targets, key_mask, train_size
        )
        output = self.out_ln(output)
        cls_out = output[..., : self.num_cls, :].flatten(-2)
        target_out = output[..., self.num_cls :, :]
        target_out = target_out.masked_fill(~target_mask[:, None, :, None], 0.0)
        return cls_out, target_out

    def forward_with_cache(
        self,
        embeddings: Tensor,
        target_tokens: Tensor,
        target_mask: Tensor,
        col_cache: KVCache,
        d: Optional[Tensor] = None,
        train_size: Optional[int] = None,
        *,
        use_cache: bool = False,
        store_cache: bool = True,
        support_chunk_size: Optional[int] = None,
    ) -> tuple[Tensor, Tensor]:
        """Run interleaved rounds with support-side column K/V reuse.

        ``store_cache`` consumes support rows and records the small inducing
        K/V tensors for every ISAB.  ``use_cache`` consumes only query rows;
        no support row is concatenated back into the large feature tensor.
        The row blocks are row-local, so this is numerically the same
        causal computation as the full support-plus-query path.
        """
        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True.")
        if store_cache and train_size is None:
            raise ValueError("train_size is required when storing an interleaved cache.")
        if support_chunk_size is not None and support_chunk_size < 1:
            raise ValueError("support_chunk_size must be positive when provided.")

        B, N, _HC, _E = embeddings.shape
        features = embeddings[:, :, self.num_cls :, :]
        cls = self.cls_tokens.to(features).expand(B, N, self.num_cls, self.embed_dim)
        targets = target_tokens

        feature_count = features.shape[2]
        target_count = targets.shape[2]
        if d is None:
            feature_padding = torch.zeros(B, feature_count, dtype=torch.bool, device=features.device)
        else:
            indices = torch.arange(feature_count, device=features.device).view(1, feature_count)
            feature_padding = indices >= d.clamp(max=feature_count).view(B, 1)
        token_padding = torch.cat(
            (
                torch.zeros(B, self.num_cls, dtype=torch.bool, device=features.device),
                feature_padding,
                ~target_mask,
            ),
            dim=-1,
        )
        key_mask = token_padding[:, None, :].expand(B, N, self.num_cls + feature_count + target_count)

        budget = getattr(self, "inference_max_batch_cells", 0)
        if store_cache and budget > 0:
            # Count every target token as well as CLS and feature tokens.
            cell_chunk = _chunk_len(N, self.num_cls + feature_count + target_count, budget, B)
            support_chunk_size = min(support_chunk_size or N, cell_chunk)

        if store_cache and support_chunk_size is not None and N > support_chunk_size:
            return self._store_cache_in_row_chunks(
                cls=cls,
                features=features,
                targets=targets,
                target_mask=target_mask,
                key_mask=key_mask,
                col_cache=col_cache,
                train_size=train_size,
                chunk_size=support_chunk_size,
            )

        last = len(self.col_blocks) - 1
        for index in range(last):
            # Cached evaluation is inference-only; activation checkpointing is
            # neither useful nor compatible with mutating the K/V cache.
            cls, features, targets = self._round(
                index,
                cls,
                features,
                targets,
                key_mask,
                train_size,
                col_cache=col_cache,
                use_cache=use_cache,
                store_cache=store_cache,
            )

        output = self._final_round(
            last,
            cls,
            features,
            targets,
            key_mask,
            train_size,
            col_cache=col_cache,
            use_cache=use_cache,
            store_cache=store_cache,
        )
        output = self.out_ln(output)
        cls_out = output[..., : self.num_cls, :].flatten(-2)
        target_out = output[..., self.num_cls :, :]
        target_out = target_out.masked_fill(~target_mask[:, None, :, None], 0.0)
        return cls_out, target_out

    def _store_cache_in_row_chunks(
        self,
        *,
        cls: Tensor,
        features: Tensor,
        targets: Tensor,
        target_mask: Tensor,
        key_mask: Tensor,
        col_cache: KVCache,
        train_size: int,
        chunk_size: int,
    ) -> tuple[Tensor, Tensor]:
        """Build a full-support cache while chunking row-local work.

        An ISAB's first attention stage is the only part that intrinsically
        needs every support row.  It has ``num_inds`` queries and is relatively
        small.  Once it creates the K/Vs for the second stage, that stage's
        FFN and every row block are independent across rows.  Updating one
        support chunk at a time therefore preserves the exact full-context
        result while avoiding a ``(support, features, ff_dim)`` activation.
        """
        B, N, _feature_count, _width = features.shape
        cls = cls.clone()  # ``expand`` creates overlapping row views.
        targets = targets.clone()
        last = len(self.col_blocks) - 1

        for index in range(last):
            self._prepare_column_cache(features, col_cache, index, train_size)
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                cls_chunk, feature_chunk, target_chunk = self._round(
                    index,
                    cls[:, start:end],
                    features[:, start:end],
                    targets[:, start:end],
                    key_mask[:, start:end],
                    train_size,
                    col_cache=col_cache,
                    use_cache=True,
                    store_cache=False,
                )
                cls[:, start:end] = cls_chunk
                features[:, start:end] = feature_chunk
                targets[:, start:end] = target_chunk

        self._prepare_column_cache(features, col_cache, last, train_size)
        cls_out = torch.empty(
            B, N, self.num_cls * self.embed_dim, dtype=features.dtype, device=features.device
        )
        target_out = torch.empty_like(targets)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            output = self._final_round(
                last,
                cls[:, start:end],
                features[:, start:end],
                targets[:, start:end],
                key_mask[:, start:end],
                train_size,
                col_cache=col_cache,
                use_cache=True,
                store_cache=False,
            )
            output = self.out_ln(output)
            cls_out[:, start:end] = output[..., : self.num_cls, :].flatten(-2)
            target_out[:, start:end] = output[..., self.num_cls :, :]

        target_out = target_out.masked_fill(~target_mask[:, None, :, None], 0.0)
        return cls_out, target_out
