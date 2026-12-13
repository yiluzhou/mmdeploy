# Copyright (c) OpenMMLab. All rights reserved.
from typing import Sequence

import torch
from packaging.version import parse

from mmdeploy.core import FUNCTION_REWRITER, SYMBOLIC_REWRITER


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
        # keep a bound as given (it may be traced) when it is already the
        # normalized one, so dynamic shapes stay dynamic in the graph
        start_b = k.start if k.start is not None and _int(
            k.start) == start else start
        stop_b = k.stop if k.stop is not None and _int(
            k.stop) == stop else stop
        bounds.append((start, stop, start_b, stop_b, size))
    norm_key = tuple(slice(b[2], b[3]) for b in bounds)

    out = value

    # value could be scalar or single value Tensor
    out_shape = list(self_shape)
    for i, (_, _, start_b, stop_b, _) in enumerate(bounds):
        out_shape[i] = stop_b - start_b

    if not isinstance(out, torch.Tensor):
        out = self.new_full(out_shape, out)
    elif out.numel() == 1:
        out = out.expand(out_shape)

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
