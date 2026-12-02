"""Lattice ICL encoder using Block Attention Residuals."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from lattice_mt._model.kv_cache import KVCache, KVCacheEntry
from lattice_mt._model.layers import MultiheadAttentionBlock
from lattice_mt._model.rope import RotaryEmbedding

from .attn_res import AttentionResidual, empty_block_residual


class AttnResBlock(MultiheadAttentionBlock):
    """Lattice transformer layer with routing before each sublayer."""

    def __init__(self, *args, use_self_attention_res: bool = True, attn_res_softmax: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        d_model = self.norm1.normalized_shape[0]
        self.self_attention_res = (
            AttentionResidual(d_model, use_softmax=attn_res_softmax) if use_self_attention_res else None
        )
        self.mlp_res = AttentionResidual(d_model, use_softmax=attn_res_softmax)


class AttnResEncoder(nn.Module):
    """A shape-preserving transformer stack with Block AttnRes."""

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str | callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        use_rope: bool = False,
        rope_base: int = 100000,
        rope_interleaved: bool = True,
        ssmax: bool | str = False,
        zero_init: bool = True,
        recompute: bool = False,
        attn_res_block_size: int = 2,
        attn_res_softmax: bool = True,
        ffn_impl: str = "mlp",
        sandwich_post_norm: bool = False,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})"
            )
        if not norm_first:
            raise ValueError("Attention Residuals require a pre-norm transformer.")
        if attn_res_block_size <= 0:
            raise ValueError("attn_res_block_size must be greater than zero.")
        if num_blocks <= 0:
            raise ValueError("num_blocks must be greater than zero for AttnRes.")

        self.blocks = nn.ModuleList(
            [
                AttnResBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    norm_first=norm_first,
                    bias_free_ln=bias_free_ln,
                    ssmax=ssmax,
                    zero_init=zero_init,
                    use_self_attention_res=layer_idx > 0,
                    attn_res_softmax=attn_res_softmax,
                    ffn_impl=ffn_impl,
                    sandwich_post_norm=sandwich_post_norm,
                    qk_norm=qk_norm,
                )
                for layer_idx in range(num_blocks)
            ]
        )
        self.output_attn_res = AttentionResidual(d_model, use_softmax=attn_res_softmax)
        self.attn_res_block_size = attn_res_block_size
        self.attn_res_softmax = attn_res_softmax
        self.rope = (
            RotaryEmbedding(
                dim=d_model // nhead, theta=rope_base, interleaved=rope_interleaved
            )
            if use_rope
            else None
        )
        self.recompute = recompute

    @staticmethod
    def _append_completed_block(block_residual: Tensor, prefix_sum: Tensor) -> Tensor:
        return torch.cat((block_residual, prefix_sum.unsqueeze(-2)), dim=-2)

    def _forward_layer(
        self,
        block: AttnResBlock,
        layer_idx: int,
        prefix_sum: Tensor,
        block_residual: Tensor,
        train_size: Optional[int] = None,
        cached_kv: Optional[KVCacheEntry] = None,
        need_kv: bool = False,
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        hidden_states = (
            prefix_sum
            if block.self_attention_res is None
            else block.self_attention_res(prefix_sum, block_residual)
        )

        if layer_idx % self.attn_res_block_size == 0:
            block_residual = self._append_completed_block(block_residual, prefix_sum)
            prefix_sum = None

        hidden_states = block.norm1(hidden_states)
        if cached_kv is not None:
            attention_result = block._attn_block(
                hidden_states,
                cached_kv=cached_kv,
                rope=self.rope,
            )
        else:
            key_value_states = (
                hidden_states
                if train_size is None
                else hidden_states[..., :train_size, :]
            )
            attention_result = block._attn_block(
                hidden_states,
                key_value_states,
                key_value_states,
                rope=self.rope,
                need_kv=need_kv,
            )

        key_projection = value_projection = None
        if need_kv:
            attention_output, key_projection, value_projection = attention_result
        else:
            attention_output = attention_result

        # Sandwich post-norm ablation: normalize the sublayer output before
        # the residual add (Identity when the ablation is off).
        attention_output = block.post_attn_norm(attention_output)
        prefix_sum = (
            attention_output if prefix_sum is None else prefix_sum + attention_output
        )
        hidden_states = block.mlp_res(prefix_sum, block_residual)
        mlp_output = block._ff_block(block.norm2(hidden_states))
        prefix_sum = prefix_sum + block.post_ff_norm(mlp_output)
        return prefix_sum, block_residual, key_projection, value_projection

    def forward(self, src: Tensor, train_size: Optional[int] = None) -> Tensor:
        """Encode the table using attention to the support rows."""
        prefix_sum = src
        block_residual = empty_block_residual(src)
        for layer_idx, block in enumerate(self.blocks):
            prefix_sum, block_residual, _, _ = self._forward_layer(
                block, layer_idx, prefix_sum, block_residual, train_size=train_size,
            )
        return self.output_attn_res(prefix_sum, block_residual)

    def forward_with_cache(
        self,
        src: Tensor,
        icl_cache: KVCache,
        train_size: Optional[int] = None,
        use_cache: bool = False,
        store_cache: bool = True,
    ) -> Tensor:
        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True")
        if store_cache and train_size is None:
            raise ValueError("train_size must be provided when store_cache=True")

        prefix_sum = src
        block_residual = empty_block_residual(src)
        for layer_idx, block in enumerate(self.blocks):
            cached_kv = icl_cache.kv[layer_idx] if use_cache else None
            prefix_sum, block_residual, key_projection, value_projection = (
                self._forward_layer(
                    block,
                    layer_idx,
                    prefix_sum,
                    block_residual,
                    train_size=train_size if store_cache else None,
                    cached_kv=cached_kv,
                    need_kv=store_cache,
                )
            )
            if store_cache:
                icl_cache.kv[layer_idx] = KVCacheEntry(
                    key=key_projection, value=value_projection
                )

        return self.output_attn_res(prefix_sum, block_residual)
