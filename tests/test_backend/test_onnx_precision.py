# Copyright (c) OpenMMLab. All rights reserved.
import os
import os.path as osp

import numpy as np
import pytest

onnx = pytest.importorskip('onnx')
ort = pytest.importorskip('onnxruntime')
pytest.importorskip('onnxruntime.quantization')

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from mmdeploy.backend import onnx_precision  # noqa: E402


def _make_model(tmp_path, with_custom_op=False):
    """input [1, 3, 8, 8] -> Conv -> Relu -> (custom op) -> Flatten -> MatMul.

    -> output [1, 4].
    """
    rng = np.random.default_rng(0)
    w = rng.standard_normal((8, 3, 3, 3)).astype(np.float32) * 0.2
    b = rng.standard_normal(8).astype(np.float32) * 0.1
    fc = rng.standard_normal((8 * 6 * 6, 4)).astype(np.float32) * 0.05
    nodes = [
        helper.make_node('Conv', ['input', 'w', 'b'], ['conv']),
        helper.make_node('Relu', ['conv'], ['relu']),
    ]
    last = 'relu'
    if with_custom_op:
        nodes.append(
            helper.make_node(
                'MyOp', ['relu'], ['custom'], domain='mmdeploy', name='my_op'))
        last = 'custom'
    nodes += [
        helper.make_node('Flatten', [last], ['flat']),
        helper.make_node('MatMul', ['flat', 'fc'], ['output']),
    ]
    graph = helper.make_graph(
        nodes,
        'test', [
            helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                          [1, 3, 8, 8])
        ],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 4])],
        initializer=[
            numpy_helper.from_array(w, 'w'),
            numpy_helper.from_array(b, 'b'),
            numpy_helper.from_array(fc, 'fc')
        ])
    opsets = [helper.make_opsetid('', 13)]
    if with_custom_op:
        opsets.append(helper.make_opsetid('mmdeploy', 1))
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = 8
    path = str(tmp_path / 'model.onnx')
    onnx.save(model, path)
    return path


def _run(path, x):
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    return sess.run(None, {'input': x})[0]


def _write_calib(tmp_path, n=8):
    h5py = pytest.importorskip('h5py')
    path = str(tmp_path / 'calib.h5')
    rng = np.random.default_rng(1)
    with h5py.File(path, 'w') as f:
        group = f.create_group('calib_data').create_group(
            'end2end').create_group('input')
        for i in range(n):
            group.create_dataset(
                str(i), data=rng.random((1, 3, 8, 8), dtype=np.float32))
    return path


def test_convert_onnx_to_fp16_keeps_io_and_custom_ops(tmp_path):
    path = _make_model(tmp_path, with_custom_op=True)
    model = onnx_precision.convert_onnx_to_fp16(path)
    for value in list(model.graph.input) + list(model.graph.output):
        assert value.type.tensor_type.elem_type == TensorProto.FLOAT
    fp16_inits = [
        i.name for i in model.graph.initializer
        if i.data_type == TensorProto.FLOAT16
    ]
    assert 'w' in fp16_inits or any('w' in n for n in fp16_inits)
    # the custom op keeps FP32 inputs and outputs: it is fed by a Cast to
    # FP32 and feeds a Cast to FP16
    custom = [n for n in model.graph.node if n.op_type == 'MyOp'][0]
    producers = {o: n for n in model.graph.node for o in n.output}
    assert producers[custom.input[0]].op_type == 'Cast'
    assert producers[custom.input[0]].attribute[0].i == TensorProto.FLOAT


def test_convert_onnx_to_fp16_runs(tmp_path):
    path = _make_model(tmp_path)
    x = np.random.default_rng(2).random((1, 3, 8, 8), dtype=np.float32)
    ref = _run(path, x)
    fp16_path = str(tmp_path / 'fp16.onnx')
    onnx.save(onnx_precision.convert_onnx_to_fp16(path), fp16_path)
    out = _run(fp16_path, x)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ref, rtol=1e-2, atol=1e-2)


def test_quantize_dynamic(tmp_path):
    path = _make_model(tmp_path)
    out_path = str(tmp_path / 'int8.onnx')
    onnx_precision.quantize_onnx_int8(path, out_path, quant_mode='dynamic')
    model = onnx.load(out_path)
    ops = {n.op_type for n in model.graph.node}
    assert 'MatMulInteger' in ops or 'DynamicQuantizeMatMul' in ops
    x = np.random.default_rng(3).random((1, 3, 8, 8), dtype=np.float32)
    np.testing.assert_allclose(
        _run(out_path, x), _run(path, x), rtol=0.1, atol=0.05)


@pytest.mark.parametrize('per_channel', [True, False])
def test_quantize_static_qdq(tmp_path, per_channel):
    path = _make_model(tmp_path)
    out_path = str(tmp_path / 'int8.onnx')
    onnx_precision.quantize_onnx_int8(
        path,
        out_path,
        quant_mode='static',
        calib_file=_write_calib(tmp_path),
        per_channel=per_channel,
        reduce_range=True)
    model = onnx.load(out_path)
    ops = [n.op_type for n in model.graph.node]
    assert 'QuantizeLinear' in ops and 'DequantizeLinear' in ops
    x = np.random.default_rng(4).random((1, 3, 8, 8), dtype=np.float32)
    np.testing.assert_allclose(
        _run(out_path, x), _run(path, x), rtol=0.1, atol=0.05)


def test_quantize_static_needs_calib_file(tmp_path):
    path = _make_model(tmp_path)
    with pytest.raises(AssertionError):
        onnx_precision.quantize_onnx_int8(
            path, str(tmp_path / 'int8.onnx'), quant_mode='static')


def test_quantize_excludes_custom_ops(tmp_path):
    path = _make_model(tmp_path, with_custom_op=True)
    out_path = str(tmp_path / 'int8.onnx')
    # MyOp has no kernel, so calibration cannot run; dynamic mode only
    # rewrites MatMul and must leave the custom op as it is.
    onnx_precision.quantize_onnx_int8(path, out_path, quant_mode='dynamic')
    model = onnx.load(out_path)
    custom = [n for n in model.graph.node if n.op_type == 'MyOp']
    assert len(custom) == 1 and custom[0].domain == 'mmdeploy'


def test_pre_process_retries_without_symbolic_shape(tmp_path, monkeypatch):
    from onnxruntime.quantization import shape_inference
    path = _make_model(tmp_path)
    calls = []

    def fake_pre_process(src, dst, skip_symbolic_shape=False, **kwargs):
        calls.append(skip_symbolic_shape)
        if not skip_symbolic_shape:
            # what ONNX Runtime does when symbolic shape inference fails
            with open('sym_shape_infer_temp.onnx', 'w') as f:
                f.write('debug dump')
            raise Exception('Incomplete symbolic shape inference')
        onnx.save(onnx.load(src), dst)

    monkeypatch.setattr(shape_inference, 'quant_pre_process', fake_pre_process)
    work_dir = tmp_path / 'work'
    work_dir.mkdir()
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    out = onnx_precision._pre_process(path, str(work_dir), False)
    assert calls == [False, True]
    assert out == osp.join(str(work_dir), 'pre.onnx')
    assert osp.exists(out)
    # the debug dump stays out of the caller's working directory
    assert os.listdir(cwd) == []


def test_convert_onnx_to_fp16_cast_to_float(tmp_path):
    # Swin's attention mask has Cast(to=FLOAT) on a float path; after the
    # conversion it must produce FP16 like the value_info says.
    nodes = [
        helper.make_node('Mul', ['input', 'two'], ['mul']),
        helper.make_node('Cast', ['mul'], ['cast'], to=TensorProto.FLOAT),
        helper.make_node('Add', ['cast', 'input'], ['output']),
    ]
    graph = helper.make_graph(
        nodes,
        'cast',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [2, 3])],
        initializer=[
            numpy_helper.from_array(np.array(2, dtype=np.float32), 'two')
        ])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    path = str(tmp_path / 'cast.onnx')
    onnx.save(model, path)
    fp16_path = str(tmp_path / 'cast_fp16.onnx')
    onnx.save(onnx_precision.convert_onnx_to_fp16(path), fp16_path)
    x = np.random.default_rng(5).random((2, 3), dtype=np.float32)
    sess = ort.InferenceSession(fp16_path, providers=['CPUExecutionProvider'])
    out = sess.run(None, {'input': x})[0]
    np.testing.assert_allclose(out, 3 * x, rtol=1e-3, atol=1e-3)


def _layer_norm_model(tmp_path):
    """LayerNorm as exported below opset 17: x - mean(x), divided by
    sqrt(mean((x - mean(x)) ** 2) + eps)."""
    nodes = [
        helper.make_node('ReduceMean', ['input'], ['mean'], axes=[-1]),
        helper.make_node('Sub', ['input', 'mean'], ['centered']),
        helper.make_node('Pow', ['centered', 'two'], ['square']),
        helper.make_node('ReduceMean', ['square'], ['var'], axes=[-1]),
        helper.make_node('Add', ['var', 'eps'], ['var_eps']),
        helper.make_node('Sqrt', ['var_eps'], ['std']),
        helper.make_node('Div', ['centered', 'std'], ['output']),
    ]
    graph = helper.make_graph(
        nodes,
        'layer_norm',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [2, 8])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [2, 8])],
        initializer=[
            numpy_helper.from_array(np.array(2, dtype=np.float32), 'two'),
            numpy_helper.from_array(np.array(1e-6, dtype=np.float32), 'eps')
        ])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    path = str(tmp_path / 'layer_norm.onnx')
    onnx.save(model, path)
    return path


@pytest.mark.parametrize('keep_variance_fp32', [True, False])
def test_convert_onnx_to_fp16_keeps_variance_fp32(tmp_path,
                                                  keep_variance_fp32):
    # (x - mean) ** 2 of ConvNeXt activations exceeds the FP16 range
    path = _layer_norm_model(tmp_path)
    model = onnx_precision.convert_onnx_to_fp16(
        path, keep_variance_fp32=keep_variance_fp32)
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(model.graph.value_info) + list(model.graph.output)
    }
    expected = TensorProto.FLOAT if keep_variance_fp32 else \
        TensorProto.FLOAT16
    # the converter renames the outputs of blocked nodes, so check by node
    nodes = [n for n in model.graph.node if n.op_type != 'Cast']
    by_op = [(n.op_type, types[n.output[0]]) for n in nodes]
    assert by_op[2:6] == [('Pow', expected), ('ReduceMean', expected),
                          ('Add', expected), ('Sqrt', expected)]
    # the rest is still converted
    assert by_op[1] == ('Sub', TensorProto.FLOAT16)
    fp16_path = str(tmp_path / 'layer_norm_fp16.onnx')
    onnx.save(model, fp16_path)
    x = np.random.default_rng(6).random((2, 8), dtype=np.float32) * 1000
    out = _run_named(fp16_path, {'input': x})
    ref = (x - x.mean(
        -1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
    if keep_variance_fp32:
        np.testing.assert_allclose(out, ref, rtol=1e-2, atol=1e-2)


def _run_named(path, feeds):
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    return sess.run(None, feeds)[0]


def test_convert_onnx_to_fp16_output_read_inside(tmp_path):
    # Mask R-CNN's mask head reads the `dets` output again
    nodes = [
        helper.make_node('Mul', ['input', 'two'], ['dets']),
        helper.make_node('Relu', ['dets'], ['relu']),
        helper.make_node('Add', ['relu', 'input'], ['output']),
    ]
    graph = helper.make_graph(
        nodes,
        'output_read_inside',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [2, 3])], [
            helper.make_tensor_value_info('dets', TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info('output', TensorProto.FLOAT, [2, 3])
        ],
        initializer=[
            numpy_helper.from_array(np.array(2, dtype=np.float32), 'two')
        ])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    path = str(tmp_path / 'outputs.onnx')
    onnx.save(model, path)
    fp16_path = str(tmp_path / 'outputs_fp16.onnx')
    onnx.save(onnx_precision.convert_onnx_to_fp16(path), fp16_path)
    x = np.random.default_rng(7).random((2, 3), dtype=np.float32)
    sess = ort.InferenceSession(fp16_path, providers=['CPUExecutionProvider'])
    dets, out = sess.run(['dets', 'output'], {'input': x})
    assert dets.dtype == np.float32 and out.dtype == np.float32
    np.testing.assert_allclose(dets, 2 * x, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(out, 3 * x, rtol=1e-3, atol=1e-3)


def test_convert_onnx_to_fp16_custom_op_then_cast(tmp_path):
    # RetinaNet on TensorRT: GatherTopk (custom, FP32) -> Cast(to=FLOAT) ->
    # Reshape -> Mul. The converter drops its Cast(to=FLOAT16) together with
    # the original Cast, and Reshape read FP32 while declared FP16.
    nodes = [
        helper.make_node('Relu', ['input'], ['relu']),
        helper.make_node(
            'MyOp', ['relu'], ['custom'], domain='mmdeploy', name='my_op'),
        helper.make_node('Cast', ['custom'], ['cast'], to=TensorProto.FLOAT),
        helper.make_node('Reshape', ['cast', 'shape'], ['reshape']),
        helper.make_node('Mul', ['reshape', 'two'], ['output']),
    ]
    graph = helper.make_graph(
        nodes,
        'custom_cast',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [6])],
        initializer=[
            numpy_helper.from_array(np.array([6], dtype=np.int64), 'shape'),
            numpy_helper.from_array(np.array(2, dtype=np.float32), 'two')
        ],
        value_info=[
            helper.make_tensor_value_info('custom', TensorProto.FLOAT, [2, 3])
        ])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid('', 13),
            helper.make_opsetid('mmdeploy', 1)
        ])
    model.ir_version = 8
    path = str(tmp_path / 'custom_cast.onnx')
    onnx.save(model, path)
    model = onnx_precision.convert_onnx_to_fp16(path)
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(model.graph.value_info) + list(model.graph.output)
    }
    producers = {o: n for n in model.graph.node for o in n.output}
    reshape = [n for n in model.graph.node if n.op_type == 'Reshape'][0]
    assert types[reshape.output[0]] == TensorProto.FLOAT16
    src = producers[reshape.input[0]]
    assert src.op_type == 'Cast' and src.attribute[0].i == TensorProto.FLOAT16
    onnx.checker.check_model(model)


def test_convert_onnx_to_fp16_custom_op_output(tmp_path):
    # tests/test_ops on TensorRT FP16: the weights of a plugin are also graph
    # inputs (keep_initializers_as_inputs) and the plugin writes the output.
    # The weights must stay FP32 like the activations, and the output FP32.
    w = np.ones((4, 3, 3, 3), dtype=np.float32)
    nodes = [
        helper.make_node(
            'MyOp', ['input', 'w'], ['output'],
            domain='mmdeploy',
            name='my_op'),
        helper.make_node('Relu', ['output'], ['relu']),
    ]
    graph = helper.make_graph(
        nodes,
        'custom_output', [
            helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                          [1, 3, 8, 8]),
            helper.make_tensor_value_info('w', TensorProto.FLOAT, [4, 3, 3, 3])
        ], [
            helper.make_tensor_value_info('output', TensorProto.FLOAT,
                                          [1, 4, 6, 6]),
            helper.make_tensor_value_info('relu', TensorProto.FLOAT,
                                          [1, 4, 6, 6])
        ],
        initializer=[numpy_helper.from_array(w, 'w')])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid('', 13),
            helper.make_opsetid('mmdeploy', 1)
        ])
    model.ir_version = 8
    path = str(tmp_path / 'custom_output.onnx')
    onnx.save(model, path)
    model = onnx_precision.convert_onnx_to_fp16(path)
    assert [i.name for i in model.graph.input] == ['input']
    assert [i.data_type
            for i in model.graph.initializer] == [TensorProto.FLOAT]
    for value in model.graph.output:
        assert value.type.tensor_type.elem_type == TensorProto.FLOAT
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(model.graph.value_info) + list(model.graph.input) +
        list(model.graph.output)
    }
    producers = {o: n for n in model.graph.node for o in n.output}
    custom = [n for n in model.graph.node if n.op_type == 'MyOp'][0]
    assert all(
        types.get(i, TensorProto.FLOAT) == TensorProto.FLOAT
        for i in custom.input)
    cast = producers['output']
    assert cast.op_type == 'Cast' and cast.attribute[0].i == TensorProto.FLOAT
    # Relu is converted and reads the output through a Cast to FP16
    relu = [n for n in model.graph.node if n.op_type == 'Relu'][0]
    src = producers[relu.input[0]]
    assert src.op_type == 'Cast' and src.attribute[0].i == TensorProto.FLOAT16
    onnx.checker.check_model(model)


def test_get_few_channel_convs(tmp_path):
    model = onnx_precision.name_unnamed_nodes(onnx.load(_make_model(tmp_path)))
    # the only Conv reads the 3-channel input
    assert onnx_precision.get_few_channel_convs(model) == ['Conv_0']
    assert onnx_precision.get_few_channel_convs(model, max_channels=2) == []


def _custom_op_model(tmp_path, op_type, attrs, inputs, initializers, in_shape):
    nodes = [
        helper.make_node(
            op_type, ['input'] + inputs, ['output'],
            domain='mmdeploy',
            name='custom',
            **attrs)
    ]
    graph = helper.make_graph(
        nodes,
        'test',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, None)],
        initializer=initializers)
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid('', 13),
            helper.make_opsetid('mmdeploy', 1)
        ])
    model.ir_version = 8
    return model


@pytest.mark.parametrize('align_corners', [0, 1])
def test_standard_op_twin_bicubic(tmp_path, align_corners):
    torch = pytest.importorskip('torch')
    model = _custom_op_model(
        tmp_path, 'TRTBicubicInterpolate',
        dict(scale_factor=[2.0, 3.0], align_corners=align_corners), [], [],
        [1, 2, 6, 5])
    path = str(tmp_path / 'twin.onnx')
    onnx.save(onnx_precision.standard_op_twin(model), path)
    x = np.random.default_rng(5).random((1, 2, 6, 5), dtype=np.float32)
    ref = torch.nn.functional.interpolate(
        torch.from_numpy(x),
        scale_factor=(2.0, 3.0),
        mode='bicubic',
        align_corners=bool(align_corners)).numpy()
    np.testing.assert_allclose(_run(path, x), ref, rtol=1e-4, atol=1e-5)


def test_standard_op_twin_instance_norm(tmp_path):
    torch = pytest.importorskip('torch')
    rng = np.random.default_rng(6)
    w = rng.random(4, dtype=np.float32)
    b = rng.random(4, dtype=np.float32)
    model = _custom_op_model(
        tmp_path, 'TRTInstanceNormalization', dict(epsilon=1e-5), ['w', 'b'],
        [numpy_helper.from_array(w, 'w'),
         numpy_helper.from_array(b, 'b')], [2, 4, 10])
    path = str(tmp_path / 'twin.onnx')
    onnx.save(onnx_precision.standard_op_twin(model), path)
    x = rng.random((2, 4, 10), dtype=np.float32)
    ref = torch.nn.functional.instance_norm(
        torch.from_numpy(x),
        weight=torch.from_numpy(w),
        bias=torch.from_numpy(b),
        eps=1e-5).numpy()
    np.testing.assert_allclose(_run(path, x), ref, rtol=1e-4, atol=1e-5)


def test_quantize_static_with_trt_only_op(tmp_path):
    """Static INT8 calibrates in ONNX Runtime, which has no kernel for
    TensorRT-only ops: the calibration model uses their standard twins, the
    quantized model keeps them."""
    rng = np.random.default_rng(7)
    w = rng.standard_normal((4, 3, 3, 3)).astype(np.float32) * 0.2
    nodes = [
        helper.make_node('Conv', ['input', 'w'], ['conv'], pads=[1] * 4),
        helper.make_node(
            'TRTBicubicInterpolate', ['conv'], ['up'],
            domain='mmdeploy',
            name='bicubic',
            scale_factor=[2.0, 2.0],
            align_corners=0),
        helper.make_node('Conv', ['up', 'w2'], ['output'], pads=[1] * 4),
    ]
    graph = helper.make_graph(
        nodes,
        'test', [
            helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                          [1, 3, 8, 8])
        ], [
            helper.make_tensor_value_info('output', TensorProto.FLOAT,
                                          [1, 2, 16, 16])
        ],
        initializer=[
            numpy_helper.from_array(w, 'w'),
            numpy_helper.from_array(
                rng.standard_normal((2, 4, 3, 3)).astype(np.float32), 'w2')
        ])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid('', 13),
            helper.make_opsetid('mmdeploy', 1)
        ])
    model.ir_version = 8
    path = str(tmp_path / 'model.onnx')
    onnx.save(model, path)
    out_path = str(tmp_path / 'int8.onnx')
    onnx_precision.quantize_onnx_int8(
        path,
        out_path,
        quant_mode='static',
        calib_file=_write_calib(tmp_path),
        symmetric_activation=True,
        activation_type='int8')
    out = onnx.load(out_path)
    ops = [n.op_type for n in out.graph.node]
    assert ops.count('TRTBicubicInterpolate') == 1
    assert 'QuantizeLinear' in ops and 'Resize' not in ops


def test_convert_onnx_to_fp16_casts_untyped_custom_op_outputs(tmp_path):
    """GroupNorm for TensorRT: TRTInstanceNormalization (blocked, FP32, output
    type unknown to shape inference) -> Reshape -> Mul with a weight.

    The Mul must not mix FP32 and FP16 (TensorRT's strongly typed parser
    rejects it).
    """
    rng = np.random.default_rng(8)
    nodes = [
        helper.make_node('Reshape', ['input', 'shape3'], ['r1']),
        helper.make_node(
            'TRTInstanceNormalization', ['r1', 'gamma', 'beta'], ['norm'],
            domain='mmdeploy',
            name='inorm',
            epsilon=1e-5),
        helper.make_node('Shape', ['input'], ['in_shape']),
        helper.make_node('Reshape', ['norm', 'in_shape'], ['r2']),
        helper.make_node('Mul', ['r2', 'weight'], ['output']),
    ]
    graph = helper.make_graph(
        nodes,
        'test', [
            helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                          [1, 4, 3, 3])
        ], [
            helper.make_tensor_value_info('output', TensorProto.FLOAT,
                                          [1, 4, 3, 3])
        ],
        initializer=[
            numpy_helper.from_array(np.array([0, 2, -1], np.int64), 'shape3'),
            numpy_helper.from_array(np.ones(2, np.float32), 'gamma'),
            numpy_helper.from_array(np.zeros(2, np.float32), 'beta'),
            numpy_helper.from_array(
                rng.random((1, 4, 1, 1), dtype=np.float32), 'weight')
        ])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid('', 13),
            helper.make_opsetid('mmdeploy', 1)
        ])
    model.ir_version = 8
    fp16 = onnx.shape_inference.infer_shapes(
        onnx_precision.convert_onnx_to_fp16(model))
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(fp16.graph.value_info) + list(fp16.graph.output)
    }
    types.update({i.name: i.data_type for i in fp16.graph.initializer})
    mul = [n for n in fp16.graph.node if n.op_type == 'Mul'][0]
    assert [types.get(i) for i in mul.input] == [TensorProto.FLOAT16] * 2


def test_convert_onnx_to_fp16_custom_op_after_untyped_custom_op(tmp_path):
    """SMOKE for TensorRT: TRTInstanceNormalization (output type unknown) ->
    Relu -> MMCVModulatedDeformConv2d with FP32 weights.

    The Relu is converted, so the second custom op must get a Cast to FP32: all
    its inputs FP32 (TensorRT finds no format for mixed types).
    """
    nodes = [
        helper.make_node(
            'TRTInstanceNormalization', ['input', 'gamma', 'beta'], ['norm'],
            domain='mmdeploy',
            name='inorm',
            epsilon=1e-5),
        helper.make_node('Relu', ['norm'], ['relu']),
        helper.make_node(
            'MMCVModulatedDeformConv2d', ['relu', 'weight'], ['dcn'],
            domain='mmdeploy',
            name='dcn'),
        helper.make_node('Relu', ['dcn'], ['output']),
    ]
    graph = helper.make_graph(
        nodes,
        'test', [
            helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                          [1, 2, 3, 3])
        ], [
            helper.make_tensor_value_info('output', TensorProto.FLOAT,
                                          [1, 2, 3, 3])
        ],
        initializer=[
            numpy_helper.from_array(np.ones(2, np.float32), 'gamma'),
            numpy_helper.from_array(np.zeros(2, np.float32), 'beta'),
            numpy_helper.from_array(
                np.ones((2, 2, 1, 1), np.float32), 'weight')
        ])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid('', 13),
            helper.make_opsetid('mmdeploy', 1)
        ])
    model.ir_version = 8
    fp16 = onnx.shape_inference.infer_shapes(
        onnx_precision.convert_onnx_to_fp16(model))
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(fp16.graph.value_info) + list(fp16.graph.input)
    }
    types.update({i.name: i.data_type for i in fp16.graph.initializer})
    dcn = [n for n in fp16.graph.node if n.name == 'dcn'][0]
    relu = [n for n in fp16.graph.node if n.op_type == 'Relu'][0]
    assert types[relu.output[0]] == TensorProto.FLOAT16
    assert [types.get(i) for i in dcn.input] == [TensorProto.FLOAT] * 2


def test_convert_onnx_to_fp16_keeps_masked_attention_fp32():
    """Mask2Former's masked attention: Mul(scale) -> MatMul(q, k) ->
    Add(Where(mask, -inf, 0)) -> Softmax -> MatMul(v) stays FP32; an attention
    without the -inf mask is converted."""
    q = helper.make_tensor_value_info('q', TensorProto.FLOAT, [1, 4, 8])
    k = helper.make_tensor_value_info('k', TensorProto.FLOAT, [1, 8, 6])
    v = helper.make_tensor_value_info('v', TensorProto.FLOAT, [1, 6, 8])
    mask = helper.make_tensor_value_info('mask', TensorProto.BOOL, [1, 4, 6])
    nodes = [
        helper.make_node('Mul', ['q', 'scale'], ['qs'], name='scale'),
        helper.make_node('MatMul', ['qs', 'k'], ['s'], name='qk'),
        helper.make_node(
            'Where', ['mask', 'ninf', 'zero'], ['m'], name='where'),
        helper.make_node('Add', ['s', 'm'], ['sm'], name='add'),
        helper.make_node('Softmax', ['sm'], ['p'], axis=-1, name='softmax'),
        helper.make_node('MatMul', ['p', 'v'], ['out'], name='pv'),
        helper.make_node('MatMul', ['q', 'k'], ['s2'], name='qk2'),
        helper.make_node('Softmax', ['s2'], ['out2'], axis=-1, name='sm2'),
    ]
    graph = helper.make_graph(
        nodes,
        'test', [q, k, v, mask], [
            helper.make_tensor_value_info('out', TensorProto.FLOAT, [1, 4, 8]),
            helper.make_tensor_value_info('out2', TensorProto.FLOAT, [1, 4, 6])
        ],
        initializer=[
            numpy_helper.from_array(np.array(0.35, np.float32), 'scale'),
            numpy_helper.from_array(np.array(-np.inf, np.float32), 'ninf'),
            numpy_helper.from_array(np.array(0, np.float32), 'zero')
        ])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    assert sorted(onnx_precision.get_masked_attention_nodes(model)) == \
        sorted(['scale', 'qk', 'add', 'softmax', 'where', 'pv'])
    fp16 = onnx.shape_inference.infer_shapes(
        onnx_precision.convert_onnx_to_fp16(model))
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(fp16.graph.value_info) + list(fp16.graph.output)
    }
    nodes = {n.name: n for n in fp16.graph.node}
    assert types[nodes['softmax'].input[0]] == TensorProto.FLOAT
    assert types[nodes['pv'].input[0]] == TensorProto.FLOAT
    assert types[nodes['qk2'].output[0]] == TensorProto.FLOAT16


def test_remove_cast_pair_with_several_readers():
    """Cast(to=FLOAT16) -> Cast(to=FLOAT) read by two nodes: the pair is
    removed and both read the tensor before it (onnxconverter-common 1.16
    raised AttributeError on this, SegNeXt)."""
    nodes = [
        helper.make_node('Relu', ['x'], ['a'], name='relu0'),
        helper.make_node('Cast', ['a'], ['a16'], name='c16', to=10),
        helper.make_node('Cast', ['a16'], ['a32'], name='c32', to=1),
        helper.make_node('Relu', ['a32'], ['y1'], name='relu1'),
        helper.make_node('Relu', ['a32'], ['y2'], name='relu2'),
    ]
    graph = helper.make_graph(
        nodes, 'test',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2])], [
            helper.make_tensor_value_info('y1', TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info('y2', TensorProto.FLOAT, [2])
        ])
    onnx_precision._remove_unnecessary_cast_node(graph)
    assert [n.op_type for n in graph.node] == ['Relu'] * 3
    readers = {n.name: list(n.input) for n in graph.node}
    assert readers['relu1'] == ['a'] and readers['relu2'] == ['a']


def test_quantize_activation_matmul_option(tmp_path):
    """quantize_activation_matmul=False keeps MatMuls of two activations
    (attention) in FP32 and still quantizes the linear layers."""
    rng = np.random.default_rng(9)
    nodes = [
        helper.make_node('MatMul', ['input', 'w'], ['lin'], name='linear'),
        helper.make_node('Transpose', ['lin'], ['lin_t'], perm=[0, 2, 1]),
        helper.make_node('MatMul', ['lin', 'lin_t'], ['output'], name='attn'),
    ]
    graph = helper.make_graph(
        nodes,
        'test',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 8])],
        [
            helper.make_tensor_value_info('output', TensorProto.FLOAT,
                                          [1, 3, 3])
        ],
        initializer=[
            numpy_helper.from_array(
                rng.standard_normal((8, 8)).astype(np.float32), 'w')
        ])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    assert onnx_precision.get_activation_matmuls(model) == ['attn']
    path = str(tmp_path / 'model.onnx')
    onnx.save(model, path)
    h5py = pytest.importorskip('h5py')
    calib = str(tmp_path / 'calib.h5')
    with h5py.File(calib, 'w') as f:
        group = f.create_group('calib_data/end2end/input')
        for i in range(4):
            group.create_dataset(
                str(i), data=rng.random((1, 3, 8), dtype=np.float32))

    def quantized_tensors(**kwargs):
        out = str(tmp_path / 'int8.onnx')
        onnx_precision.quantize_onnx_int8(
            path,
            out,
            quant_mode='static',
            calib_file=calib,
            op_types_to_quantize=['Conv', 'ConvTranspose', 'MatMul', 'Gemm'],
            **kwargs)
        return {
            n.input[0]
            for n in onnx.load(out).graph.node if n.op_type == 'QuantizeLinear'
        }

    # the attention's own input (the transposed keys) is quantized by
    # default, not with the option; the linear layer is quantized in both
    assert 'lin_t' in quantized_tensors()
    kept = quantized_tensors(quantize_activation_matmul=False)
    assert 'lin_t' not in kept and 'input' in kept
