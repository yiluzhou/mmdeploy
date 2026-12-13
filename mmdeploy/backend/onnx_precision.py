# Copyright (c) OpenMMLab. All rights reserved.
"""Reduced precision (FP16, INT8) for ONNX models.

Shared by the ONNX Runtime backend (``precision='fp16'|'int8'`` in the backend
config) and the TensorRT backend on TensorRT 10.x/11.x strongly typed networks,
where the precision has to be in the ONNX model itself instead of in builder
flags.
"""
import contextlib
import os
import os.path as osp
import shutil
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import onnx

from mmdeploy.utils import get_root_logger

# ONNX domains that hold standard operators. Nodes of any other domain are
# MMDeploy/backend custom ops, which only have FP32 kernels.
_STANDARD_DOMAINS = ('', 'ai.onnx')


def _load(model: Union[str, onnx.ModelProto]) -> onnx.ModelProto:
    if isinstance(model, str):
        return onnx.load(model)
    return model


def name_unnamed_nodes(model: onnx.ModelProto) -> onnx.ModelProto:
    """Give every node a unique name, so nodes can be listed in block or
    exclude lists."""
    used = set(node.name for node in model.graph.node if node.name)
    for idx, node in enumerate(model.graph.node):
        if not node.name:
            name = f'{node.op_type}_{idx}'
            while name in used:
                name = f'{name}_'
            node.name = name
            used.add(name)
    return model


def get_custom_op_nodes(model: onnx.ModelProto) -> List[str]:
    """Names of the nodes whose op is not a standard ONNX op."""
    return [
        node.name for node in model.graph.node
        if node.domain not in _STANDARD_DOMAINS
    ]


def _constant_value(model: onnx.ModelProto, name: str) -> Optional[np.ndarray]:
    """The value of an initializer or a Constant node output, else None."""
    from onnx import numpy_helper
    for init in model.graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    for node in model.graph.node:
        if node.op_type == 'Constant' and node.output[0] == name:
            for attr in node.attribute:
                if attr.name == 'value':
                    return numpy_helper.to_array(attr.t)
    return None


def get_variance_nodes(model: onnx.ModelProto) -> List[str]:
    """Names of the nodes that compute a variance in decomposed normalization.

    Below opset 17, LayerNorm (and the LayerNorm2d of ConvNeXt) is exported as
    ``ReduceMean``, ``Sub``, ``Pow(x, 2)``, ``ReduceMean``, ``Add(eps)``,
    ``Sqrt`` and ``Div``. The square and its mean can exceed the FP16 range
    (65504) even when the activations themselves fit: ConvNeXt-T reaches 2e6
    before its last downsampling layer, which gives inf/NaN on TensorRT FP16.
    This returns the ``Pow`` -> ``ReduceMean`` [-> ``Add`` [-> ``Sqrt``]]
    chains so they can stay in FP32.
    """
    consumers: Dict[str, list] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    names = []
    for node in model.graph.node:
        if node.op_type != 'Pow' or len(node.input) < 2:
            continue
        exponent = _constant_value(model, node.input[1])
        if exponent is None or exponent.size != 1 or float(
                exponent.reshape(-1)[0]) != 2.0:
            continue
        chain, cur = [node], node
        for op_type in ('ReduceMean', 'Add', 'Sqrt'):
            nxt = consumers.get(cur.output[0], [])
            if len(nxt) != 1 or nxt[0].op_type != op_type:
                break
            cur = nxt[0]
            chain.append(cur)
        if len(chain) >= 2:
            names += [n.name for n in chain]
    return names


def get_masked_attention_nodes(model: onnx.ModelProto) -> List[str]:
    """Names of the nodes of masked attention scores: ``[Mul(scale) ->]
    MatMul(q, k) -> Add(Where(mask, -inf, 0)) -> Softmax -> MatMul(v)``.

    TensorRT FP16 runs this chain with too little precision when the mask hides
    most keys: Mask2Former's masked cross-attention (each query sees only its
    predicted mask) lost 2.5 mIoU on ADE20K (43.85 against 46.29 in FP32); with
    these nodes in FP32, 46.25. ONNX Runtime FP16 was not affected. The chain
    is a small part of the compute.
    """
    producers = {o: n for n in model.graph.node for o in n.output}
    consumers: Dict[str, list] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def neg_inf_where(name):
        node = producers.get(name)
        if node is None or node.op_type != 'Where':
            return False
        for idx in (1, 2):
            value = _constant_value(model, node.input[idx])
            if value is not None and value.size == 1 and np.isneginf(
                    value.reshape(-1)[0]):
                return True
        return False

    names = []
    for node in model.graph.node:
        if node.op_type != 'Softmax':
            continue
        add = producers.get(node.input[0])
        if add is None or add.op_type != 'Add':
            continue
        masks = [i for i in add.input if neg_inf_where(i)]
        scores = [
            producers.get(i) for i in add.input
            if i not in masks and producers.get(i) is not None
        ]
        if not masks or not scores or scores[0].op_type != 'MatMul':
            continue
        chain = [scores[0], add, node, producers[masks[0]]]
        scale = producers.get(scores[0].input[0])
        if scale is not None and scale.op_type == 'Mul':
            chain.append(scale)
        chain += [
            n for n in consumers.get(node.output[0], [])
            if n.op_type == 'MatMul'
        ]
        names += [n.name for n in chain]
    return names


def get_activation_matmuls(model: onnx.ModelProto) -> List[str]:
    """Names of the MatMul nodes none of whose inputs is a constant: products
    of two activations (attention), not linear layers."""
    constants = {i.name for i in model.graph.initializer}
    constants |= {
        o
        for n in model.graph.node if n.op_type == 'Constant' for o in n.output
    }
    return [
        n.name for n in model.graph.node
        if n.op_type == 'MatMul' and not any(i in constants for i in n.input)
    ]


def get_few_channel_convs(model: onnx.ModelProto,
                          max_channels: int = 4) -> List[str]:
    """Names of the non-grouped Conv nodes with at most ``max_channels`` input
    channels, i.e. the convolutions on the input image.

    TensorRT 11 has no INT8 kernel for ResNet's stem (3-channel 7x7 Conv, ReLU
    and MaxPool fused): "Could not find any implementation". These layers are a
    small part of the compute, so they stay in floating point.
    """
    from onnx import numpy_helper
    shapes = {init.name: list(init.dims) for init in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == 'Constant':
            for attr in node.attribute:
                if attr.name == 'value':
                    shapes[node.output[0]] = list(
                        numpy_helper.to_array(attr.t).shape)
    names = []
    for node in model.graph.node:
        if node.op_type != 'Conv' or len(node.input) < 2:
            continue
        group = [a.i for a in node.attribute if a.name == 'group']
        shape = shapes.get(node.input[1])
        if (not group or group[0] == 1) and shape and len(shape) > 1 and \
                shape[1] <= max_channels:
            names.append(node.name)
    return names


def convert_onnx_to_fp16(model: Union[str, onnx.ModelProto],
                         keep_io_types: bool = True,
                         op_block_list: Optional[Sequence[str]] = None,
                         node_block_list: Optional[Sequence[str]] = None,
                         block_custom_ops: bool = True,
                         keep_variance_fp32: bool = True,
                         keep_masked_attention_fp32: bool = True,
                         min_positive_val: float = 1e-7,
                         max_finite_val: float = 1e4,
                         disable_shape_infer: bool = False,
                         **kwargs) -> onnx.ModelProto:
    """Convert an FP32 ONNX model to FP16 with onnxconverter-common.

    Args:
        model (str | onnx.ModelProto): The FP32 model or its path.
        keep_io_types (bool): Keep the graph inputs and outputs in FP32 and
            cast inside the graph. The Python wrappers and the SDK feed FP32.
            Defaults to True.
        op_block_list (Sequence[str] | None): Op types to keep in FP32.
            ``None`` uses onnxconverter-common's default list.
        node_block_list (Sequence[str] | None): Node names to keep in FP32.
        block_custom_ops (bool): Keep custom ops (non-ONNX domains, e.g.
            MMDeploy's ORT/TRT ops) in FP32; they have FP32 kernels only.
            Defaults to True.
        keep_variance_fp32 (bool): Keep the variance of decomposed
            normalization layers (see :func:`get_variance_nodes`) in FP32,
            where it cannot overflow. Defaults to True.
        keep_masked_attention_fp32 (bool): Keep the scores of masked
            attention (see :func:`get_masked_attention_nodes`) in FP32.
            Defaults to True.
        min_positive_val (float): Smaller positive weights are clipped to it.
        max_finite_val (float): Larger weights are clipped to it.
        disable_shape_infer (bool): Skip ONNX shape inference.

    Returns:
        onnx.ModelProto: The FP16 model.
    """
    from onnxconverter_common import float16

    model = _remove_initializer_inputs(name_unnamed_nodes(_load(model)))
    output_types = {
        out.name: out.type.tensor_type.elem_type
        for out in model.graph.output
    }
    node_block_list = list(node_block_list or [])
    if block_custom_ops:
        node_block_list += get_custom_op_nodes(model)
    if keep_variance_fp32:
        node_block_list += get_variance_nodes(model)
    if keep_masked_attention_fp32:
        node_block_list += get_masked_attention_nodes(model)
    if op_block_list is None:
        op_block_list = float16.DEFAULT_OP_BLOCK_LIST
    origin_cleanup = float16.remove_unnecessary_cast_node
    float16.remove_unnecessary_cast_node = _remove_unnecessary_cast_node
    try:
        model = float16.convert_float_to_float16(
            model,
            min_positive_val=min_positive_val,
            max_finite_val=max_finite_val,
            keep_io_types=keep_io_types,
            disable_shape_infer=disable_shape_infer,
            op_block_list=list(op_block_list),
            node_block_list=node_block_list or None)
    finally:
        float16.remove_unnecessary_cast_node = origin_cleanup
    model = _fix_cast_to_float(model, set(op_block_list), set(node_block_list))
    model = _fix_output_consumers(model, set(op_block_list),
                                  set(node_block_list))
    if keep_io_types:
        model = _fix_output_types(model, output_types)
    model = _fix_fp32_feeds(model, set(op_block_list), set(node_block_list))
    return _fix_fp16_feeds_of_blocked(model, set(op_block_list),
                                      set(node_block_list))


def _remove_unnecessary_cast_node(graph: onnx.GraphProto):
    """onnxconverter-common's ``remove_unnecessary_cast_node`` (1.16), also for
    a ``Cast(to=FLOAT)`` read by several nodes.

    It removes ``Cast(to=FLOAT16) -> Cast(to=FLOAT)`` pairs and connects the
    nodes after the pair to the node before it. With several nodes after the
    pair it raised ``AttributeError: 'list' object has no attribute 'input'``
    (SegNeXt). The pairs found are the same; all readers are reconnected.
    """
    FLOAT, FLOAT16 = onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16
    casts = [n for n in graph.node if n.op_type == 'Cast']
    by_name = {n.name: n for n in casts}
    cast_of_input = {i: n for n in casts for i in n.input}
    cast_of_output = {o: n for n in casts for o in n.output}
    downstream, upstream = {}, {}
    for node in graph.node:
        for name in node.input:
            if name in cast_of_output:
                downstream.setdefault(cast_of_output[name].name,
                                      []).append(node)
        for name in node.output:
            if name in cast_of_input:
                upstream[cast_of_input[name].name] = node
    removable = [
        n for n in casts
        if not (n.name in upstream and upstream[n.name].op_type == 'Constant')
    ]

    def to(node):
        return node.attribute[0].i

    pairs = []
    for name, nodes in downstream.items():
        first = by_name[name]
        # as onnxconverter-common: only a Cast read by exactly one node
        if len(nodes) != 1:
            continue
        second = nodes[0]
        if second.op_type == 'Cast' and to(first) == FLOAT16 and \
                to(second) == FLOAT and first in removable and \
                second in removable:
            pairs.append((first, second))
    for first, second in pairs:
        up = upstream.get(first.name)
        readers = downstream.get(second.name, [])
        if up is not None and not readers:
            raise ValueError('The downstream node of the second cast node '
                             'should be graph output')
        source = first.input[0]
        for reader in readers:
            for i, name in enumerate(reader.input):
                if name in second.output:
                    reader.input[i] = source
    for first, second in pairs:
        graph.node.remove(first)
        graph.node.remove(second)


def _remove_initializer_inputs(model: onnx.ModelProto) -> onnx.ModelProto:
    """Remove the initializers from the graph inputs.

    The TorchScript exporter with ``keep_initializers_as_inputs=True`` (as in
    MMDeploy's op tests) lists the weights as graph inputs too. onnxconverter-
    common then converts the initializers to FP16 but treats them as FP32
    inputs, so a blocked node (a TensorRT plugin) that reads them gets FP16
    weights with FP32 activations, and TensorRT finds no format for it. Nothing
    feeds these inputs, so they are plain weights.
    """
    inits = set(init.name for init in model.graph.initializer)
    inputs = [i for i in model.graph.input if i.name not in inits]
    if len(inputs) != len(model.graph.input):
        del model.graph.input[:]
        model.graph.input.extend(inputs)
    return model


def _fix_output_types(model: onnx.ModelProto,
                      output_types: Dict[str, int]) -> onnx.ModelProto:
    """Keep the FP32 graph outputs that a blocked node writes in FP32.

    With ``keep_io_types``, when a blocked node (e.g. a TensorRT plugin) writes
    a graph output, onnxconverter-common leaves a ``Cast(to=FLOAT16)`` between
    the node and the output and declares the output FP16. Make that Cast cast
    to FP32, so the output keeps its type.
    """
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(model.graph.value_info) + list(model.graph.input)
    }
    producers = {o: n for n in model.graph.node for o in n.output}
    FLOAT, FLOAT16 = onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16
    for out in model.graph.output:
        if output_types.get(out.name) != FLOAT or \
                out.type.tensor_type.elem_type != FLOAT16:
            continue
        cast = producers.get(out.name)
        if cast is None or cast.op_type != 'Cast' or \
                types.get(cast.input[0]) != FLOAT:
            continue
        for attr in cast.attribute:
            if attr.name == 'to':
                attr.i = FLOAT
        out.type.tensor_type.elem_type = FLOAT
        for value in model.graph.value_info:
            if value.name == out.name:
                value.type.tensor_type.elem_type = FLOAT
    return model


def _fix_fp32_feeds(model: onnx.ModelProto, op_block_list: set,
                    node_block_list: set) -> onnx.ModelProto:
    """Cast the FP32 outputs of blocked nodes to FP16 for converted nodes.

    onnxconverter-common puts a ``Cast(to=FLOAT16)`` after each blocked node
    (e.g. a custom op), and its cleanup then removes that Cast together with a
    ``Cast(to=FLOAT)`` of the original model that follows it, so the next
    converted node reads FP32 while its output is declared FP16. TensorRT's
    strongly typed parser rejects that (RetinaNet: GatherTopk -> Cast ->
    Reshape -> Mul). Insert the missing Cast for such nodes.
    """
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(model.graph.value_info) + list(model.graph.output)
    }
    FLOAT, FLOAT16 = onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16

    def blocked(node):
        return node.op_type in op_block_list or node.name in node_block_list

    fp32_outputs = set(
        out for node in model.graph.node if blocked(node)
        for out in node.output if types.get(out) == FLOAT)
    # custom ops (FP32 kernels, fed FP32) whose output type shape inference
    # does not know; the nodes after them were not typed either (GroupNorm:
    # TRTInstanceNormalization -> Reshape -> Mul with an FP16 weight)
    untyped_custom = set(
        out for node in model.graph.node
        if blocked(node) and node.domain not in ('', 'ai.onnx')
        for out in node.output if not types.get(out))
    fp32_outputs |= untyped_custom
    # FP32 graph outputs (see _fix_output_types) read inside the graph
    fp32_outputs |= set(out.name for out in model.graph.output
                        if out.type.tensor_type.elem_type == FLOAT)
    # inputs that stay FP32 in a converted model (Resize roi and scales)
    fp32_inputs = {'Resize': (1, 2), 'Upsample': (1, )}
    nodes, casts = [], {}
    for node in model.graph.node:
        converted = any(types.get(out) == FLOAT16 for out in node.output) or (
            any(name in untyped_custom for name in node.input)
            and not any(types.get(out) == FLOAT for out in node.output))
        if not blocked(node) and node.op_type != 'Cast' and converted:
            for idx, name in enumerate(node.input):
                if name not in fp32_outputs or idx in fp32_inputs.get(
                        node.op_type, ()):
                    continue
                if name not in casts:
                    casts[name] = f'{name}_to_fp16'
                    nodes.append(
                        onnx.helper.make_node(
                            'Cast', [name], [casts[name]],
                            name=f'{name}_to_fp16_cast',
                            to=FLOAT16))
                    model.graph.value_info.append(
                        onnx.helper.make_tensor_value_info(
                            casts[name], FLOAT16, None))
                node.input[idx] = casts[name]
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return model


def _fix_fp16_feeds_of_blocked(model: onnx.ModelProto, op_block_list: set,
                               node_block_list: set) -> onnx.ModelProto:
    """Cast the FP16 inputs of blocked nodes to FP32.

    onnxconverter-common puts a ``Cast(to=FLOAT)`` before a blocked node only
    for inputs that shape inference typed FP32 in the original model. After a
    custom op (whose output type it does not know) nothing downstream is typed,
    so a later custom op reads the FP16 output of a converted node while its
    weights stay FP32. TensorRT finds no format for it (SMOKE:
    TRTInstanceNormalization in DLA-34, then MMCVModulatedDeformConv2d in the
    neck). Types are taken from shape inference of the converted model.
    """
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:
        inferred = model
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(inferred.graph.value_info) + list(inferred.graph.input) +
        list(inferred.graph.output)
    }
    types.update({i.name: i.data_type for i in model.graph.initializer})
    FLOAT, FLOAT16 = onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16
    nodes, casts = [], {}
    for node in model.graph.node:
        if (node.op_type in op_block_list or node.name in node_block_list) \
                and node.op_type != 'Cast':
            for idx, name in enumerate(node.input):
                if not name or types.get(name) != FLOAT16:
                    continue
                if name not in casts:
                    casts[name] = f'{name}_to_fp32'
                    nodes.append(
                        onnx.helper.make_node(
                            'Cast', [name], [casts[name]],
                            name=f'{name}_to_fp32_cast',
                            to=FLOAT))
                    model.graph.value_info.append(
                        onnx.helper.make_tensor_value_info(
                            casts[name], FLOAT, None))
                node.input[idx] = casts[name]
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return model


def _fix_output_consumers(model: onnx.ModelProto, op_block_list: set,
                          node_block_list: set) -> onnx.ModelProto:
    """Feed FP16 to the converted nodes that read a graph output.

    With ``keep_io_types`` onnxconverter-common renames the producer of an
    output and adds a ``Cast(to=FLOAT)`` that writes the output, but nodes
    inside the graph that also read the output keep reading the FP32 tensor
    while their own outputs are declared FP16, and ONNX Runtime refuses to load
    the model. Mask R-CNN's mask head slices ``dets``. Point those nodes to the
    FP16 tensor before the Cast; blocked (FP32) nodes keep the output.
    """
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(model.graph.value_info) + list(model.graph.output)
    }
    producers = {o: n for n in model.graph.node for o in n.output}
    fp16_source = {}
    for out in model.graph.output:
        cast = producers.get(out.name)
        if cast is None or cast.op_type != 'Cast' or \
                out.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            continue
        if types.get(cast.input[0]) == onnx.TensorProto.FLOAT16:
            fp16_source[out.name] = cast.input[0]
    for node in model.graph.node:
        if node.op_type in op_block_list or node.name in node_block_list:
            continue
        for idx, name in enumerate(node.input):
            if name in fp16_source and producers.get(name) is not node:
                node.input[idx] = fp16_source[name]
    return model


def _fix_cast_to_float(model: onnx.ModelProto, op_block_list: set,
                       node_block_list: set) -> onnx.ModelProto:
    """Make converted ``Cast(to=FLOAT)`` nodes cast to FLOAT16.

    onnxconverter-common turns every FP32 value_info into FP16 but leaves the
    ``to`` attribute of Cast nodes at FLOAT, so a Cast(to=FLOAT) that is not
    blocked produces FP32 where the graph now declares (and its consumers
    expect) FP16, and ONNX Runtime refuses to load the model ("Type
    (tensor(float16)) of output arg ... does not match expected type"). Swin's
    attention mask has such a Cast.
    """
    fp16_values = set()
    fp32_values = set()
    for value in list(model.graph.value_info) + list(model.graph.output):
        elem_type = value.type.tensor_type.elem_type
        if elem_type == onnx.TensorProto.FLOAT16:
            fp16_values.add(value.name)
        elif elem_type == onnx.TensorProto.FLOAT:
            fp32_values.add(value.name)
    for node in model.graph.node:
        if node.op_type != 'Cast' or node.op_type in op_block_list or \
                node.name in node_block_list:
            continue
        to = [a for a in node.attribute if a.name == 'to'][0]
        out = node.output[0]
        if to.i == onnx.TensorProto.FLOAT and (out in fp16_values
                                               or out not in fp32_values):
            to.i = onnx.TensorProto.FLOAT16
    return model


class HDF5CalibrationDataReader:
    """Feed MMDeploy's calibration file (``calib_data.h5``, written by
    ``mmdeploy.apis.create_calib_input_data``) to ONNX Runtime calibration.

    Args:
        calib_file (str): Path of the HDF5 calibration file.
        input_names (Sequence[str]): Graph input names of the ONNX model.
        model_type (str): Group of the calibration file, ``'end2end'`` for
            a model without partition.
        num_samples (int | None): Use at most this many samples.
    """

    def __init__(self,
                 calib_file: str,
                 input_names: Sequence[str],
                 model_type: str = 'end2end',
                 num_samples: Optional[int] = None):
        import h5py
        self._file = h5py.File(calib_file, mode='r')
        calib_data = self._file['calib_data'][model_type]
        groups = list(calib_data.keys())
        # A model with one input stores it under the group 'input'.
        if len(input_names) == 1 and input_names[0] not in calib_data:
            assert len(groups) == 1, \
                f'Cannot map {groups} to model input {input_names[0]}.'
            self._groups = {input_names[0]: calib_data[groups[0]]}
        else:
            self._groups = {name: calib_data[name] for name in input_names}
        length = min(len(g) for g in self._groups.values())
        if num_samples is not None:
            length = min(length, int(num_samples))
        self.length = length
        self._index = 0

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        """Return the next sample, or None at the end."""
        if self._index >= self.length:
            return None
        key = str(self._index)
        self._index += 1
        return {
            name: group[key][...].astype(np.float32)
            for name, group in self._groups.items()
        }

    def rewind(self):
        """Restart from the first sample."""
        self._index = 0

    def close(self):
        """Close the file."""
        self._file.close()


def _graph_input_names(model: onnx.ModelProto) -> List[str]:
    initializers = set(init.name for init in model.graph.initializer)
    return [i.name for i in model.graph.input if i.name not in initializers]


_CALIB_METHODS = ('minmax', 'entropy', 'percentile', 'distribution')


def _get_opset(model: onnx.ModelProto) -> int:
    for opset in model.opset_import:
        if opset.domain in _STANDARD_DOMAINS:
            return opset.version
    return 0


def _ensure_opset(model: onnx.ModelProto, min_opset: int) -> onnx.ModelProto:
    """Raise the default-domain opset to at least `min_opset`.

    QuantizeLinear/DequantizeLinear need opset 10, and opset 13 for per-channel
    scales (the `axis` attribute). MMDeploy exports opset 11 by default; onnx's
    version converter upgrades the model.
    """
    opset = _get_opset(model)
    if opset >= min_opset:
        return model
    try:
        from onnx import version_converter
        converted = version_converter.convert_version(model, min_opset)
        # the converter drops custom-domain opset imports in some versions
        domains = set(o.domain for o in converted.opset_import)
        for o in model.opset_import:
            if o.domain not in domains:
                converted.opset_import.append(o)
        get_root_logger().info(
            f'Converted the model from opset {opset} to {min_opset} for '
            'quantization.')
        return converted
    except Exception as e:
        raise RuntimeError(
            f'INT8 quantization needs opset >= {min_opset}, the model has '
            f'opset {opset} and onnx could not convert it ({e}). Export with '
            f'onnx_config=dict(opset_version={min_opset}).') from e


@contextlib.contextmanager
def _working_dir(path: str):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _pre_process(src_path: str, tmp_dir: str, has_custom_ops: bool) -> str:
    """Run ``quant_pre_process``; return the path of the model to quantize.

    Symbolic shape inference cannot handle custom ops, and on models it cannot
    finish (e.g. data-dependent shapes after NMS) it fails; then run the pre-
    processing without it. It runs in ``tmp_dir`` because ONNX Runtime dumps a
    debug model into the working directory when symbolic shape inference fails.
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process
    logger = get_root_logger()
    pre_path = osp.join(tmp_dir, 'pre.onnx')
    with _working_dir(tmp_dir):
        try:
            try:
                quant_pre_process(
                    src_path, pre_path, skip_symbolic_shape=has_custom_ops)
            except Exception as e:
                if has_custom_ops:
                    raise
                logger.info(f'Symbolic shape inference failed ({e}); '
                            'pre-processing without it.')
                quant_pre_process(src_path, pre_path, skip_symbolic_shape=True)
        except Exception as e:
            logger.warning(f'quant_pre_process failed ({e}); '
                           'quantizing the model as exported.')
            return src_path
    return pre_path


def quantize_onnx_int8(model_path: str,
                       output_path: str,
                       quant_mode: str = 'static',
                       calib_file: Optional[str] = None,
                       model_type: str = 'end2end',
                       num_samples: Optional[int] = None,
                       calibrate_method: str = 'minmax',
                       per_channel: bool = True,
                       reduce_range: bool = False,
                       activation_type: str = 'uint8',
                       weight_type: str = 'int8',
                       symmetric_activation: bool = False,
                       symmetric_weight: bool = True,
                       op_types_to_quantize: Optional[Iterable[str]] = None,
                       nodes_to_exclude: Optional[Iterable[str]] = None,
                       quantize_activation_matmul: bool = True,
                       pre_process: bool = True,
                       extra_options: Optional[Dict] = None,
                       **kwargs) -> str:
    """Quantize an FP32 ONNX model to INT8 with onnxruntime.quantization.

    Args:
        model_path (str): The FP32 model.
        output_path (str): Where to write the INT8 model (may equal
            ``model_path``).
        quant_mode (str): ``'static'`` (QDQ format, activations calibrated
            on ``calib_file``) or ``'dynamic'`` (INT8 weights, activations
            quantized at run time; no calibration).
        calib_file (str | None): MMDeploy calibration file, required for
            static quantization.
        model_type (str): Group in the calibration file.
        num_samples (int | None): Calibrate on at most this many samples.
        calibrate_method (str): 'minmax', 'entropy', 'percentile' or
            'distribution'.
        per_channel (bool): Per-channel weight scales.
        reduce_range (bool): 7-bit weights; helps U8S8 on CPUs without VNNI.
        activation_type (str): 'uint8' or 'int8' (static only).
        weight_type (str): 'int8' or 'uint8'.
        symmetric_activation (bool): Zero-point 0 for activations (TensorRT
            needs it).
        symmetric_weight (bool): Zero-point 0 for weights.
        op_types_to_quantize (Iterable[str] | None): Op types to quantize.
            ``None``: all supported ops (static) or MatMul/Gemm (dynamic).
        nodes_to_exclude (Iterable[str] | None): Node names to keep in FP32.
            Custom ops are never quantized.
        quantize_activation_matmul (bool): Also quantize MatMuls of two
            activations (attention scores and values, OCRNet's object
            context, SegNeXt's matrix decomposition). False keeps them in FP32
            and quantizes only MatMuls with a constant (weight) input, the
            linear layers. Defaults to True.
        pre_process (bool): Run ``quant_pre_process`` (shape inference and
            graph optimization) first.
        extra_options (dict | None): More options for onnxruntime.

    Returns:
        str: ``output_path``.
    """
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat,
                                          QuantType, quantize_dynamic,
                                          quantize_static)
    logger = get_root_logger()
    quant_mode = quant_mode.lower()
    assert quant_mode in ('static', 'dynamic'), \
        f'quant_mode must be static or dynamic, got {quant_mode}'
    qtypes = {'int8': QuantType.QInt8, 'uint8': QuantType.QUInt8}

    tmp_dir = tempfile.mkdtemp(prefix='mmdeploy_quant_')
    try:
        model = name_unnamed_nodes(onnx.load(model_path))
        custom_nodes = get_custom_op_nodes(model)
        model = _ensure_opset(model, 13 if per_channel else 10)
        src_path = osp.join(tmp_dir, 'named.onnx')
        onnx.save(model, src_path)
        if pre_process:
            src_path = _pre_process(src_path, tmp_dir, len(custom_nodes) > 0)
        exclude = list(nodes_to_exclude or []) + custom_nodes
        if not quantize_activation_matmul:
            exclude += get_activation_matmuls(onnx.load(src_path))
        options = dict(extra_options or {})

        if quant_mode == 'dynamic':
            if op_types_to_quantize is None:
                op_types_to_quantize = ['MatMul', 'Gemm']
            quantize_dynamic(
                src_path,
                output_path,
                op_types_to_quantize=list(op_types_to_quantize),
                per_channel=per_channel,
                reduce_range=reduce_range,
                weight_type=qtypes[weight_type],
                nodes_to_exclude=exclude,
                extra_options=options)
        else:
            assert calib_file is not None and osp.exists(calib_file), \
                'Static INT8 quantization needs a calibration file; set ' \
                'calib_config=dict(create_calib=True, ...) in the deploy ' \
                'config.'
            method = calibrate_method.lower()
            assert method in _CALIB_METHODS, \
                f'calibrate_method must be one of {_CALIB_METHODS}'
            method = {
                'minmax': CalibrationMethod.MinMax,
                'entropy': CalibrationMethod.Entropy,
                'percentile': CalibrationMethod.Percentile,
                'distribution': CalibrationMethod.Distribution
            }[method]
            options.setdefault('ActivationSymmetric', symmetric_activation)
            options.setdefault('WeightSymmetric', symmetric_weight)
            if method != CalibrationMethod.MinMax and (num_samples is None or
                                                       int(num_samples) > 32):
                logger.warning(
                    f'{calibrate_method} calibration keeps the activations '
                    'of every sample in host memory (ResNet-50 at 224x224: '
                    '~5 GB for 32 samples); consider num_samples <= 32.')
            reader = HDF5CalibrationDataReader(
                calib_file,
                _graph_input_names(onnx.load(src_path)),
                model_type=model_type,
                num_samples=num_samples)
            logger.info(f'Calibrating on {reader.length} samples '
                        f'({calibrate_method}).')
            try:
                with _calibration_with_custom_ops(len(custom_nodes) > 0):
                    quantize_static(
                        src_path,
                        output_path,
                        reader,
                        quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=None
                        if op_types_to_quantize is None else
                        list(op_types_to_quantize),
                        per_channel=per_channel,
                        reduce_range=reduce_range,
                        activation_type=qtypes[activation_type],
                        weight_type=qtypes[weight_type],
                        nodes_to_exclude=exclude,
                        calibrate_method=method,
                        extra_options=options)
            finally:
                reader.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return output_path


def _bicubic_twin(node: onnx.NodeProto,
                  model: onnx.ModelProto) -> List[onnx.NodeProto]:
    """``mmdeploy::TRTBicubicInterpolate`` as ONNX ``Resize`` (cubic, as
    PyTorch's bicubic interpolation)."""
    attrs = {
        a.name: onnx.helper.get_attribute_value(a)
        for a in node.attribute
    }
    scale = list(attrs.get('scale_factor', [1.0, 1.0]))
    align_corners = bool(attrs.get('align_corners', 0))
    scales_name = node.name + '_twin_scales'
    model.graph.initializer.append(
        onnx.numpy_helper.from_array(
            np.array([1.0, 1.0] + scale, dtype=np.float32), scales_name))
    return [
        onnx.helper.make_node(
            'Resize', [node.input[0], '', scales_name],
            list(node.output),
            name=node.name,
            mode='cubic',
            cubic_coeff_a=-0.75,
            coordinate_transformation_mode='align_corners'
            if align_corners else 'pytorch_half_pixel')
    ]


def _instance_norm_twin(node: onnx.NodeProto,
                        model: onnx.ModelProto) -> List[onnx.NodeProto]:
    """``mmdeploy::TRTInstanceNormalization`` as ONNX ``InstanceNormalization``
    (same inputs and epsilon)."""
    attrs = {
        a.name: onnx.helper.get_attribute_value(a)
        for a in node.attribute
    }
    return [
        onnx.helper.make_node(
            'InstanceNormalization',
            list(node.input),
            list(node.output),
            name=node.name,
            epsilon=float(attrs.get('epsilon', 1e-5)))
    ]


# TensorRT-only custom ops with a standard ONNX equivalent: used to calibrate
# INT8 in ONNX Runtime, which has no kernels for them
_TRT_OP_TWINS = {
    'TRTBicubicInterpolate': _bicubic_twin,
    'TRTInstanceNormalization': _instance_norm_twin,
}


def standard_op_twin(model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace TensorRT-only custom ops by standard ONNX ops computing the
    same, keeping every tensor name.

    INT8 calibration runs the model in ONNX Runtime to collect activation
    ranges; the quantized model keeps the original ops (custom ops are not
    quantized), only the calibration model uses the twins.
    """
    nodes = []
    changed = False
    for node in model.graph.node:
        twin = _TRT_OP_TWINS.get(node.op_type)
        if twin is not None and node.domain not in ('', 'ai.onnx'):
            nodes += twin(node, model)
            changed = True
        else:
            nodes.append(node)
    if changed:
        del model.graph.node[:]
        model.graph.node.extend(nodes)
    return model


def get_custom_ops_library() -> Optional[str]:
    """Path of MMDeploy's ONNX Runtime custom ops, if built."""
    from mmdeploy.backend.onnxruntime.init_plugins import get_ops_path
    path = get_ops_path()
    return path if path and os.path.exists(path) else None


@contextlib.contextmanager
def _calibration_with_custom_ops(has_custom_ops: bool = True):
    """Calibration sessions for models with custom ops.

    onnxruntime.quantization builds its calibration session with fresh
    SessionOptions. TensorRT-only ops are replaced by their standard ONNX twins
    (``standard_op_twin``) in the calibration model; other custom ops (NMS,
    RoIAlign, ...) need MMDeploy's ORT custom ops, registered when the library
    is built. Models without custom ops calibrate as they are.
    """
    from onnxruntime.quantization import calibrate
    if not has_custom_ops:
        yield
        return
    lib = get_custom_ops_library()
    origin = calibrate.CalibraterBase.create_inference_session

    def create_inference_session(self):
        import onnxruntime
        model = onnx.load(self.augmented_model_path)
        if any(n.op_type in _TRT_OP_TWINS for n in model.graph.node):
            standard_op_twin(model)
            onnx.save(model, self.augmented_model_path)
        sess_options = onnxruntime.SessionOptions()
        sess_options.graph_optimization_level = \
            onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        if lib is not None:
            sess_options.register_custom_ops_library(lib)
        self.infer_session = onnxruntime.InferenceSession(
            self.augmented_model_path,
            sess_options=sess_options,
            providers=self.execution_providers)

    calibrate.CalibraterBase.create_inference_session = \
        create_inference_session
    try:
        yield
    finally:
        calibrate.CalibraterBase.create_inference_session = origin
