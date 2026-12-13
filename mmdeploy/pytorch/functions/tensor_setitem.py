# Copyright (c) OpenMMLab. All rights reserved.
from typing import Sequence

import torch
from packaging.version import parse

from mmdeploy.core import FUNCTION_REWRITER, SYMBOLIC_REWRITER


def _graph_bound(bound, size_value, size: int, default):
    """A slice bound for the graph, normalized like Python's but written with
    the (possibly traced) size of the dimension: negative bounds count from the
    end, bounds beyond the size are clipped."""
    if bound is None:
        return default
    value = int(bound)
    if value >= 0:
        return bound if value <= size else size_value
    return size_value + bound if -value <= size else 0


@FUNCTION_REWRITER.register_rewriter(func_name='torch.Tensor.__setitem__')
def tensor__setitem__default(self, key, value):
    """Rewrite `setitem` to ease the index put.

    Only keys of plain slices (integer or None bounds, step 1) are rewritten;
    anything else uses the original op. Slices are normalized as Python does
    (``slice.indices``): negative bounds count from the end, out-of-range
    bounds are clipped, and an empty slice sets nothing.
    """
    ctx = FUNCTION_REWRITER.get_context()

    # only support torch>=1.9.0
    if parse(torch.__version__) < parse('1.9.0'):
        return ctx.origin_func(self, key, value)

    if isinstance(key, slice):
        key = (key, )

    if not isinstance(key, Sequence) or len(key) > self.dim():
        return ctx.origin_func(self, key, value)

    def _plain(bound):
        # None, an int, or an integer scalar tensor (traced shapes)
        if bound is None:
            return True
        if isinstance(bound, torch.Tensor):
            return bound.dim() == 0 and not bound.is_floating_point() \
                and bound.dtype != torch.bool
        return isinstance(bound, int) and not isinstance(bound, bool)

    for k in key:
        if not isinstance(k, slice) or k.step not in (None, 1) \
                or not _plain(k.start) or not _plain(k.stop):
            return ctx.origin_func(self, key, value)

    def _int(bound):
        return None if bound is None else int(bound)

    self_shape = self.shape
    bounds = []
    for i, k in enumerate(key):
        size = int(self_shape[i])
        start, stop, _ = slice(_int(k.start), _int(k.stop)).indices(size)
        stop = max(start, stop)
        if start == stop:
            # an empty slice: nothing to set
            return
        # the bounds for the graph: from the (possibly traced) size, so a
        # model exported with dynamic shapes stays right for other sizes
        bounds.append(
            (start, stop, _graph_bound(k.start, self_shape[i], size, 0),
             _graph_bound(k.stop, self_shape[i], size, self_shape[i]), size))
    norm_key = tuple(slice(b[2], b[3]) for b in bounds)

    out = value

    # value could be scalar or single value Tensor
    if not isinstance(out, torch.Tensor):
        out = torch.full_like(self[norm_key], out)
    elif out.numel() == 1:
        out = out.reshape([1] * self.dim()).expand_as(self[norm_key])

    for i, (start, stop, start_b, stop_b, size) in enumerate(bounds):
        if start == 0 and stop == size:
            continue

        cat_list = []

        # slice self start
        if start > 0:
            self_slice_start = (slice(None), ) * i + (slice(
                0, start_b), ) + norm_key[i + 1:]
            cat_list.append(self[self_slice_start])

        # add value
        cat_list.append(out)

        # slice self end
        if stop < size:
            self_slice_end = (slice(None), ) * i + (slice(
                stop_b, None), ) + norm_key[i + 1:]
            cat_list.append(self[self_slice_end])

        # concate
        out = torch.cat(cat_list, dim=i)

    # self assign
    # Note that set item does not return any value
    self[...] = out


if parse(torch.__version__) >= parse('1.12.0'):

    @SYMBOLIC_REWRITER.register_symbolic('copy', is_pytorch=True)
    def copy__default(g, x, y, non_blocking):
        return x
