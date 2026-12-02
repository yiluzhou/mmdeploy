# Copyright (c) OpenMMLab. All rights reserved.
import torch

from mmdeploy.core import SYMBOLIC_REWRITER
from mmdeploy.utils import Backend


@SYMBOLIC_REWRITER.register_symbolic(
    'mmcv.ops.multi_scale_deform_attn.MultiScaleDeformableAttnFunction')
def ms_deform_attn_default(
    g,
    value,
    value_spatial_shapes,
    value_level_start_index,
    sampling_locations,
    attention_weights,
    im2col_step=64,
):
    """Rewrite msda symbolic function for all backend."""
    return g.op(
        'mmdeploy::MMCVMultiScaleDeformableAttention',
        value,
        value_spatial_shapes,
        value_level_start_index,
        sampling_locations,
        attention_weights,
        im2col_step_i=im2col_step,
    )


@SYMBOLIC_REWRITER.register_symbolic(
    'mmcv.ops.multi_scale_deform_attn.MultiScaleDeformableAttnFunction',
    backend=Backend.TENSORRT.value)
def ms_deform_attn__tensorrt(
    g,
    value,
    value_spatial_shapes,
    value_level_start_index,
    sampling_locations,
    attention_weights,
    im2col_step=64,
):
    """Rewrite msda symbolic function for TensorRT.

    The plugin reads int32 spatial shapes and level start indices. TensorRT 10+
    keeps int64 tensors instead of narrowing them in the parser, so cast them
    here.
    """
    int32 = torch.onnx.TensorProtoDataType.INT32
    return g.op(
        'mmdeploy::MMCVMultiScaleDeformableAttention',
        value,
        g.op('Cast', value_spatial_shapes, to_i=int32),
        g.op('Cast', value_level_start_index, to_i=int32),
        sampling_locations,
        attention_weights,
        im2col_step_i=im2col_step,
    )
