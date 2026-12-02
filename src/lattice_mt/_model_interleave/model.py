"""Interleaved column and row encoders with hybrid Fourier features."""

from __future__ import annotations

from torch import nn

from lattice_mt._model_fourier_hybrid_attn_res import LatticeFourierHybridAttnRes

from .row import InterleavedRowInteraction


class LatticeFourierHybridAttnResInterleave(LatticeFourierHybridAttnRes):
    """Interleave column and row encoders before the in-context prediction stack."""

    def __init__(self, *args, **kwargs) -> None:
        recompute = kwargs.get("recompute", False)
        super().__init__(*args, **kwargs)
        if self.col_num_blocks != self.row_num_blocks:
            raise ValueError(
                "interleave requires col_num_blocks == row_num_blocks, got "
                f"{self.col_num_blocks} and {self.row_num_blocks}."
            )
        col_blocks = self.col_embedder.tf_col.blocks
        self.col_embedder.tf_col.blocks = nn.ModuleList()
        base = self.row_interactor
        self.row_interactor = InterleavedRowInteraction(
            col_blocks=col_blocks,
            row_blocks=base.tf_row.blocks,
            cls_tokens=base.cls_tokens,
            out_ln=base.out_ln,
            rope=base.tf_row.rope,
            embed_dim=self.embed_dim,
            num_cls=self.row_num_cls,
            recompute=recompute,
        )
