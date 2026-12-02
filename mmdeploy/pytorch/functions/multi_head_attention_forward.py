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
