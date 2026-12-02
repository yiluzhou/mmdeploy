# Copyright (c) OpenMMLab. All rights reserved.
import functools

import torch

from mmdeploy.utils import get_torch_onnx_export_kwargs

# The tests call torch.onnx.export directly and rely on MMDeploy's TorchScript
# symbolic functions and passes. PyTorch 2.9+ defaults to the dynamo exporter,
# so default the tests to the TorchScript exporter like mmdeploy.apis does.
_export_kwargs = get_torch_onnx_export_kwargs()
if _export_kwargs:
    _torch_onnx_export = torch.onnx.export

    @functools.wraps(_torch_onnx_export)
    def _export_torchscript(*args, **kwargs):
        for key, value in _export_kwargs.items():
            kwargs.setdefault(key, value)
        return _torch_onnx_export(*args, **kwargs)

    torch.onnx.export = _export_torchscript
