# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import Optional, Tuple

import torch
from torch import Tensor

from mmdeploy.core import FUNCTION_REWRITER
from mmdeploy.utils.constants import Backend


class ScaledDotProductAttentionTRT(torch.autograd.Function):
    """Caller of scale dot product attention."""

    @staticmethod
    def forward(ctx,
                q: Tensor,
                k: Tensor,
                v: Tensor,
                attn_mask: Optional[Tensor] = None):
        """forward function."""
        B, Nt, E = q.shape
        q = q / math.sqrt(E)
        # (B, Nt, E) x (B, E, Ns) -> (B, Nt, Ns)
        attn = torch.bmm(q, k.transpose(-2, -1))
        if attn_mask is not None:
            attn += attn_mask

        attn = attn.softmax(-1)

        # (B, Nt, Ns) x (B, Ns, E) -> (B, Nt, E)
        output = torch.bmm(attn, v)
        return output, attn

    @staticmethod
    def symbolic(g, q, k, v, mask):
        """Symbolic function."""
        inputs = [q, k, v]
        if mask is not None:
            inputs += [mask]
        return g.op(
            'mmdeploy::ScaledDotProductAttentionTRT', *inputs, outputs=2)


@FUNCTION_REWRITER.register_rewriter(
    func_name='torch.nn.functional._scaled_dot_product_attention',
    backend=Backend.TENSORRT.value)
def _scaled_dot_product_attention__tensorrt(q: Tensor,
                                            k: Tensor,
                                            v: Tensor,
                                            attn_mask: Optional[Tensor] = None,
                                            dropout_p: float = 0.0,
                                            **kwargs) -> Tuple[Tensor, Tensor]:
    """Rewrite for custom ops."""
    return ScaledDotProductAttentionTRT.apply(q, k, v, attn_mask)


@FUNCTION_REWRITER.register_rewriter(
    func_name='torch.nn.functional.scaled_dot_product_attention',
    backend=Backend.DEFAULT.value)
def scaled_dot_product_attention__default(query,
                                          key,
                                          value,
                                          attn_mask=None,
                                          dropout_p=0.,
                                          scale=None,
                                          is_causal=False):
    """Rewrite to export to onnx on torch>=2.0.0.

    Follows ``torch.nn.functional.scaled_dot_product_attention``: ``scale``
    multiplies the scores, ``is_causal`` masks out future positions and a
    boolean ``attn_mask`` marks the positions that take part in attention.
    """
    if is_causal:
        # Same as ones(L, S).tril(), without Trilu (needs opset 14).
        attn_mask = torch.arange(
            query.size(-2), device=query.device)[:, None] >= torch.arange(
                key.size(-2), device=query.device)[None, :]
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        attn_mask = torch.zeros_like(
            attn_mask, dtype=query.dtype).masked_fill(attn_mask.logical_not(),
                                                      -float('inf'))

    if scale is None:
        attn_weight = query @ key.transpose(-2, -1) / query.size(-1)**0.5
    else:
        attn_weight = query @ key.transpose(-2, -1) * scale
    if attn_mask is not None:
        attn_weight += attn_mask
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, True)
    return attn_weight @ value


@FUNCTION_REWRITER.register_rewriter(
    func_name='torch.nn.functional.multi_head_attention_forward')
def multi_head_attention_forward__default(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        embed_dim_to_check: int,
        num_heads: int,
        in_proj_weight: Optional[Tensor],
        in_proj_bias: Optional[Tensor],
        bias_k: Optional[Tensor],
        bias_v: Optional[Tensor],
        add_zero_attn: bool,
        dropout_p: float,
        out_proj_weight: Tensor,
        out_proj_bias: Optional[Tensor],
        training: bool = True,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[Tensor] = None,
        use_separate_proj_weight: bool = False,
        q_proj_weight: Optional[Tensor] = None,
        k_proj_weight: Optional[Tensor] = None,
        v_proj_weight: Optional[Tensor] = None,
        static_k: Optional[Tensor] = None,
        static_v: Optional[Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False) -> Tuple[Tensor, Optional[Tensor]]:
    """Export ``nn.MultiheadAttention`` with dynamic sequence lengths.

    PyTorch's implementation splits the packed projection with
    ``aten::unflatten`` (ONNX opset 13 or newer only) and turned a sequence
    length into a constant of a Reshape, so a model exported with dynamic
    shapes (SegFormer) failed for other input sizes. This computes the same
    with the shapes of the inputs: unbatched or batched (sequence first)
    inputs, packed or separate projections, float or boolean masks. Other
    features (bias_k/bias_v, add_zero_attn, static_k/static_v, causal masks,
    dropout in training) use PyTorch's implementation.
    """
    ctx = FUNCTION_REWRITER.get_context()
    if (bias_k is not None or bias_v is not None or add_zero_attn
            or static_k is not None or static_v is not None or is_causal
            or (training and dropout_p > 0) or query.dim() not in (2, 3)):
        return ctx.origin_func(query, key, value, embed_dim_to_check,
                               num_heads, in_proj_weight, in_proj_bias, bias_k,
                               bias_v, add_zero_attn, dropout_p,
                               out_proj_weight, out_proj_bias, training,
                               key_padding_mask, need_weights, attn_mask,
                               use_separate_proj_weight, q_proj_weight,
                               k_proj_weight, v_proj_weight, static_k,
                               static_v, average_attn_weights, is_causal)

    unbatched = query.dim() == 2
    if unbatched:
        query, key, value = (x.unsqueeze(1) for x in (query, key, value))
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.unsqueeze(0)

    embed_dim = query.size(-1)
    head_dim = embed_dim // num_heads
    if use_separate_proj_weight:
        w_q, w_k, w_v = q_proj_weight, k_proj_weight, v_proj_weight
    else:
        w_q, w_k, w_v = in_proj_weight.chunk(3)
    if in_proj_bias is None:
        b_q = b_k = b_v = None
    else:
        b_q, b_k, b_v = in_proj_bias.chunk(3)
    q = torch.nn.functional.linear(query, w_q, b_q)
    k = torch.nn.functional.linear(key, w_k, b_k)
    v = torch.nn.functional.linear(value, w_v, b_v)

    # (L, B, E) -> (B * num_heads, L, head_dim), with the input's shapes
    tgt_len, bsz = query.size(0), query.size(1)
    src_len = key.size(0)

    def heads(x, length):
        return x.reshape(length, bsz * num_heads, head_dim).transpose(0, 1)

    q, k, v = heads(q, tgt_len), heads(k, src_len), heads(v, src_len)

    attn = torch.bmm(q * (float(head_dim)**-0.5), k.transpose(1, 2))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_mask = torch.zeros_like(
                attn_mask,
                dtype=attn.dtype).masked_fill(attn_mask, -float('inf'))
        if attn_mask.dim() == 2:
            attn_mask = attn_mask.unsqueeze(0)
        attn = attn + attn_mask
    if key_padding_mask is not None:
        # (B, S) -> (B * num_heads, 1, S)
        if key_padding_mask.dtype == torch.bool:
            pad = torch.zeros_like(
                key_padding_mask,
                dtype=attn.dtype).masked_fill(key_padding_mask, -float('inf'))
        else:
            pad = key_padding_mask.to(attn.dtype)
        pad = pad.unsqueeze(1).repeat_interleave(num_heads, dim=0)
        attn = attn + pad
    attn = attn.softmax(dim=-1)
    if training and dropout_p > 0:
        attn = torch.nn.functional.dropout(attn, p=dropout_p)

    out = torch.bmm(attn, v)
    out = out.transpose(0, 1).reshape(tgt_len, bsz, embed_dim)
    out = torch.nn.functional.linear(out, out_proj_weight, out_proj_bias)
    if unbatched:
        out = out.squeeze(1)

    weights = None
    if need_weights:
        weights = attn.reshape(bsz, num_heads, tgt_len, src_len)
        if average_attn_weights:
            weights = weights.mean(dim=1)
        if unbatched:
            weights = weights.squeeze(0)
    return out, weights
