"""Alternate column-wise context mixing and per-row feature mixing at each depth."""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch
from torch import nn, Tensor
from torch.utils.checkpoint import checkpoint


class InterleavedRowInteraction(nn.Module):
    """Alternate column and row attention blocks over shared feature tokens.

    Parameters
    ----------
    col_blocks : nn.ModuleList
        ``InducedSelfAttentionBlock`` stack lifted from
        ``col_embedder.tf_col.blocks``; each block sees ``(B, G, T, E)`` and
        restricts its inducing-point keys/values to ``train_size`` rows.
    row_blocks : nn.ModuleList
        ``MultiheadAttentionBlock`` stack lifted from
        ``RowInteraction.tf_row.blocks``; each block sees ``(B, T, C+G, E)``
        with RoPE over the token axis.
    cls_tokens : nn.Parameter
        Learnable class-token seeds of shape ``(C, E)``.
    out_ln : nn.Module
        Final LayerNorm (or Identity) applied to the class-token outputs.
    rope : Optional[nn.Module]
        Rotary position embedding shared by the row blocks.
    embed_dim : int
        Embedding width ``E``.
    num_cls : int
        Number of class tokens ``C``.
    recompute : bool, default=False
        Wrap each interleaved round in gradient checkpointing.
    """

    def __init__(
        self,
        col_blocks: nn.ModuleList,
        row_blocks: nn.ModuleList,
        cls_tokens: nn.Parameter,
        out_ln: nn.Module,
        rope: Optional[nn.Module],
        embed_dim: int,
        num_cls: int,
        recompute: bool = False,
    ) -> None:
        super().__init__()
        if len(col_blocks) != len(row_blocks):
            raise ValueError(
                "interleave requires equal column and row block counts, got "
                f"{len(col_blocks)} and {len(row_blocks)}."
            )
        if len(col_blocks) < 1:
            raise ValueError("interleave requires at least one block pair.")
        self.col_blocks = col_blocks
        self.row_blocks = row_blocks
        self.cls_tokens = cls_tokens
        self.out_ln = out_ln
        self.rope = rope
        self.embed_dim = embed_dim
        self.num_cls = num_cls
        self.num_blocks = len(col_blocks)
        self.recompute = recompute

    def _column_pass(
        self, features: Tensor, train_size: Optional[int], index: int
    ) -> Tensor:
        """Mix rows within each feature group: (B, T, G, E) -> (B, T, G, E)."""
        src = features.transpose(1, 2)  # (B, G, T, E)
        src = self.col_blocks[index](src, train_size)
        return src.transpose(1, 2)

    def _round(
        self,
        index: int,
        cls: Tensor,
        features: Tensor,
        key_mask: Optional[Tensor],
        train_size: Optional[int],
    ) -> tuple[Tensor, Tensor]:
        """One full interleaved round; the class tokens keep evolving."""
        features = self._column_pass(features, train_size, index)
        x = torch.cat((cls, features), dim=2)  # (B, T, C+G, E)
        x = self.row_blocks[index](x, key_padding_mask=key_mask, rope=self.rope)
        return x[..., : self.num_cls, :], x[..., self.num_cls :, :]

    def _final_round(
        self,
        index: int,
        cls: Tensor,
        features: Tensor,
        key_mask: Optional[Tensor],
        train_size: Optional[int],
    ) -> Tensor:
        """Last round: the row block queries only with the class tokens."""
        features = self._column_pass(features, train_size, index)
        x = torch.cat((cls, features), dim=2)  # (B, T, C+G, E)
        return self.row_blocks[index](
            q=cls, k=x, v=x, key_padding_mask=key_mask, rope=self.rope
        )

    def forward(
        self,
        embeddings: Tensor,
        d: Optional[Tensor] = None,
        mgr_config: Optional[dict] = None,
        train_size: Optional[int] = None,
    ) -> Tensor:
        """Map (B, T, num_cls + G, E) feature tokens to (B, T, num_cls * E).

        ``train_size`` restricts the column blocks' inducing-point
        keys/values to the leading rows, preserving the baseline's
        information-leak guard inside the interleaved schedule.
        """
        # mgr_config is accepted for signature compatibility with RowInteraction;
        # this module uses a single execution path for training and evaluation.
        B, T, HC, E = embeddings.shape

        # Drop the reserved (-100) class-token slots: like the baseline, the
        # class tokens come from the learnable parameter, not the column pass.
        features = embeddings[:, :, self.num_cls :, :]  # (B, T, G, E)
        cls = self.cls_tokens.to(features).expand(B, T, self.num_cls, self.embed_dim)

        # Same padding-mask construction as RowInteraction (inactive when
        # d is None, e.g. the default --ignore_d True training configuration).
        key_mask: Optional[Tensor] = None
        if d is not None:
            d = d + self.num_cls
            indices = torch.arange(HC, device=embeddings.device).view(1, 1, HC)
            key_mask = indices.expand(B, T, HC) >= d.view(B, 1, 1)  # (B, T, HC)

        last = self.num_blocks - 1
        for i in range(self.num_blocks):
            if i < last:
                if self.recompute:
                    cls, features = checkpoint(
                        partial(
                            self._round, i, key_mask=key_mask, train_size=train_size
                        ),
                        cls,
                        features,
                        use_reentrant=False,
                    )
                else:
                    cls, features = self._round(i, cls, features, key_mask, train_size)
            else:
                if self.recompute:
                    cls = checkpoint(
                        partial(
                            self._final_round,
                            i,
                            key_mask=key_mask,
                            train_size=train_size,
                        ),
                        cls,
                        features,
                        use_reentrant=False,
                    )
                else:
                    cls = self._final_round(i, cls, features, key_mask, train_size)

        return self.out_ln(cls).flatten(-2)  # (B, T, C*E)
