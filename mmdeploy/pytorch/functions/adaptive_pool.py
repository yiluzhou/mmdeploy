# Copyright (c) OpenMMLab. All rights reserved.

import torch
import torch.nn.functional as F
from torch.nn.modules.utils import _pair

from mmdeploy.core import FUNCTION_REWRITER
from mmdeploy.utils import Backend, is_dynamic_shape


def _adaptive_avg_matrix(size, bins: int, like: torch.Tensor):
    """The (bins, size) matrix that averages a dimension of ``size`` over.

    adaptive pooling's bins: bin i covers [floor(i * size / bins),
    ceil((i + 1) * size / bins)), as PyTorch's adaptive_avg_pool2d. ``size``
    may be traced, so the matrix follows the input size of an exported
    model.
    """
    dtype, device = like.dtype, like.device
    index = torch.arange(size, device=device).to(dtype)
    i = torch.arange(bins, device=device).to(dtype)
    start = torch.floor(i * size / bins)
    end = torch.ceil((i + 1) * size / bins)
    inside = (index[None, :] >= start[:, None]) & (
        index[None, :] < end[:, None])
    return inside.to(dtype) / (end - start)[:, None]


@FUNCTION_REWRITER.register_rewriter(
    func_name='torch.nn.functional.adaptive_avg_pool2d')
def adaptive_avg_pool2d__default(input, output_size):
    """Rewrite `adaptive_avg_pool2d` for default backend.

    Global pooling (output size 1) is kept. With static shapes divisible by
    the output size, it is an ``avg_pool2d`` (kernel = stride = size / output
    size), as before. Otherwise (dynamic shapes, or sizes not divisible, as
    PSPNet's 3x3 bins of a 64x64 feature map) it is computed exactly as
    averaging matrices from the input's size times the input; the former
    ``avg_pool2d`` with a kernel taken from the traced size gave wrong
    results there.
    """
    ctx = FUNCTION_REWRITER.get_context()
    output_size = _pair(output_size)
    if output_size[0] is None or output_size[1] is None:
        return ctx.origin_func(input, output_size)
    oh, ow = int(output_size[0]), int(output_size[1])
    if oh == ow == 1:
        return ctx.origin_func(input, output_size)
    size = input.shape[-2:]
    h, w = int(size[0]), int(size[1])
    if not is_dynamic_shape(ctx.cfg) and h % oh == 0 and w % ow == 0:
        k = [h // oh, w // ow]
        return F.avg_pool2d(
            input,
            kernel_size=k,
            stride=k,
            padding=0,
            ceil_mode=False,
            count_include_pad=False)
    rows = _adaptive_avg_matrix(size[0], oh, input)
    cols = _adaptive_avg_matrix(size[1], ow, input)
    return torch.matmul(torch.matmul(rows, input), cols.transpose(0, 1))


@FUNCTION_REWRITER.register_rewriter(
    func_name='torch.nn.functional.adaptive_avg_pool2d',
    backend=Backend.NCNN.value)
@FUNCTION_REWRITER.register_rewriter(
    func_name='torch.nn.functional.adaptive_avg_pool2d',
    backend=Backend.TORCHSCRIPT.value)
def adaptive_avg_pool2d__ncnn(input, output_size):
    ctx = FUNCTION_REWRITER.get_context()
    """Rewrite `adaptive_avg_pool2d` for ncnn and torchscript backend."""
    return ctx.origin_func(input, output_size)
