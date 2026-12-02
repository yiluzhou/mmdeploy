# Copyright (c) OpenMMLab. All rights reserved.
import ctypes
import os.path as osp
from typing import Dict, Optional, Sequence

import numpy as np
import onnxruntime as ort
import torch

from mmdeploy.utils import Backend, get_root_logger, parse_device_id
from mmdeploy.utils.timer import TimeCounter
from ..base import BACKEND_WRAPPER, BaseWrapper
from .init_plugins import get_lib_path, get_ops_path


@BACKEND_WRAPPER.register_module(Backend.ONNXRUNTIME.value)
class ORTWrapper(BaseWrapper):
    """ONNXRuntime wrapper for inference.

     Args:
         onnx_file (str): Input onnx model file.
         device (str): The device to input model.
         output_names (Sequence[str] | None): Names of model outputs in order.
            Defaults to `None` and the wrapper will load the output names from
            model.
         cuda_graph (bool): On a CUDA device, let the CUDA execution
            provider capture the model as a CUDA graph per input shape and
            replay it. The graph launches the same kernels with much less
            CPU work per call, so the outputs are identical. It needs every
            node on the CUDA execution provider (no CPU custom ops) and
            output shapes that follow from the input shapes; otherwise the
            model runs without a graph. Defaults to False.
         max_cuda_graphs (int): Capture at most this many input shapes;
            other shapes run without a graph. Defaults to 8.

     Examples:
         >>> from mmdeploy.backend.onnxruntime import ORTWrapper
         >>> import torch
         >>>
         >>> onnx_file = 'model.onnx'
         >>> model = ORTWrapper(onnx_file, 'cpu')
         >>> inputs = dict(input=torch.randn(1, 3, 224, 224, device='cpu'))
         >>> outputs = model(inputs)
         >>> print(outputs)
    """

    def __init__(self,
                 onnx_file: str,
                 device: str,
                 output_names: Optional[Sequence[str]] = None,
                 cuda_graph: bool = False,
                 max_cuda_graphs: int = 8):
        # get the custom op path
        ort_custom_op_path = get_ops_path()
        session_options = ort.SessionOptions()
        # register custom op for onnxruntime
        logger = get_root_logger()
        if osp.exists(ort_custom_op_path):
            # load ort lib before custom ops lib
            lib_path = get_lib_path()
            if osp.exists(lib_path):
                ctypes.CDLL(lib_path)

            session_options.register_custom_ops_library(ort_custom_op_path)
            logger.info('Successfully loaded onnxruntime custom ops from '
                        f'{ort_custom_op_path}')
        else:
            logger.warning('The library of onnxruntime custom ops does'
                           f'not exist: {ort_custom_op_path}')
        device_id = parse_device_id(device)
        providers = ['CPUExecutionProvider'] \
            if device == 'cpu' else \
            [('CUDAExecutionProvider', {'device_id': device_id})]
        sess = None
        self._cuda_graph = cuda_graph and device != 'cpu'
        if self._cuda_graph:
            self._cuda_graph = self._graph_shapes_ok(onnx_file)
            if not self._cuda_graph:
                logger.warning('Outputs of this model have shapes that do '
                               'not follow from the input shapes: no CUDA '
                               'graph.')
        if self._cuda_graph:
            graph_providers = [('CUDAExecutionProvider', {
                'device_id': device_id,
                'enable_cuda_graph': '1'
            })]
            try:
                sess = ort.InferenceSession(
                    onnx_file, session_options, providers=graph_providers)
            except Exception as e:  # noqa: E722 fall back without graph
                logger.warning(f'No CUDA graph for this model ({e}).')
                self._cuda_graph = False
        if sess is None:
            sess = ort.InferenceSession(
                onnx_file, session_options, providers=providers)
        if output_names is None:
            output_names = [_.name for _ in sess.get_outputs()]
        self.sess = sess
        self._input_metas = {_.name: _ for _ in sess.get_inputs()}
        self.io_binding = sess.io_binding()
        self.device_id = device_id
        self.device_type = 'cpu' if device == 'cpu' else 'cuda'
        self._max_cuda_graphs = max_cuda_graphs
        # input shapes and dtypes -> (graph id, io binding, inputs, outputs)
        self._graphs = {}
        super().__init__(output_names)

    @staticmethod
    def _graph_shapes_ok(onnx_file: str) -> bool:
        """Whether the output shapes follow from the input shapes, as a
        replayed graph writes outputs of the captured shapes.

        ONNX Runtime's symbolic shape inference names every output dimension in
        terms of the input dimensions; a dimension it cannot (e.g. the number
        of boxes after NMS) gets a new name.
        """
        import contextlib
        import io

        import onnx
        from onnxruntime.tools.symbolic_shape_infer import \
            SymbolicShapeInference
        model = onnx.load(onnx_file)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                model = SymbolicShapeInference.infer_shapes(
                    model, auto_merge=True)
        except Exception:  # noqa: E722 e.g. custom ops: no graph
            return False
        init = set(i.name for i in model.graph.initializer)

        def dims(value):
            return value.type.tensor_type.shape.dim

        input_params = set(
            d.dim_param for v in model.graph.input if v.name not in init
            for d in dims(v) if d.dim_param)
        for value in model.graph.output:
            for d in dims(value):
                if not d.HasField('dim_value') and \
                        d.dim_param not in input_params:
                    return False
        return True

    def forward(self, inputs: Dict[str,
                                   torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run forward inference.

        Args:
            inputs (Dict[str, torch.Tensor]): The input name and tensor pairs.

        Returns:
            Dict[str, torch.Tensor]: The output name and tensor pairs.
        """
        if self._cuda_graph:
            return self.__ort_execute(None, graph_inputs=inputs)
        for name, input_tensor in inputs.items():
            # set io binding for inputs/outputs
            input_type = self._input_metas[name].type
            if 'float16' in input_type:
                input_tensor = input_tensor.to(torch.float16)
            input_tensor = input_tensor.contiguous()
            if self.device_type == 'cpu':
                input_tensor = input_tensor.cpu()
            # Avoid unnecessary data transfer between host and device
            element_type = input_tensor.new_zeros(
                1, device='cpu').numpy().dtype
            self.io_binding.bind_input(
                name=name,
                device_type=self.device_type,
                device_id=self.device_id,
                element_type=element_type,
                shape=input_tensor.shape,
                buffer_ptr=input_tensor.data_ptr())

        for name in self._output_names:
            self.io_binding.bind_output(name)
        # run session to get outputs
        if self.device_type == 'cuda':
            torch.cuda.synchronize()
        self.__ort_execute(self.io_binding)
        output_list = self.io_binding.copy_outputs_to_cpu()
        outputs = {}
        for output_name, numpy_tensor in zip(self._output_names, output_list):
            if numpy_tensor.dtype == np.float16:
                numpy_tensor = numpy_tensor.astype(np.float32)
            outputs[output_name] = torch.from_numpy(numpy_tensor)

        return outputs

    def __forward_graph(
            self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run with a CUDA graph of the CUDA execution provider.

        Each input shape gets its own graph id, input buffers and output
        buffers at fixed addresses, as ONNX Runtime replays the graph on them.
        Outputs are returned on the CPU in FP32, as without a graph.
        """
        device = f'cuda:{self.device_id}'
        tensors = {}
        for name, tensor in inputs.items():
            if 'float16' in self._input_metas[name].type:
                tensor = tensor.to(torch.float16)
            tensors[name] = tensor.to(device).contiguous()
        key = tuple(
            (name, tuple(t.shape), t.dtype) for name, t in tensors.items())
        entry = self._graphs.get(key)
        if entry is None:
            graph_id = len(self._graphs) if len(
                self._graphs) < self._max_cuda_graphs else -1
            entry = self.__bind_graph(tensors, graph_id)
            self._graphs[key] = entry
        graph_id, io_binding, static_in, static_out = entry
        for name, tensor in tensors.items():
            static_in[name].copy_(tensor)
        run_options = ort.RunOptions()
        run_options.add_run_config_entry('gpu_graph_id', str(graph_id))
        torch.cuda.synchronize()
        self.sess.run_with_iobinding(io_binding, run_options)
        return {
            name: (static_out[name].float() if static_out[name].dtype
                   == torch.float16 else static_out[name]).cpu()
            for name in self._output_names
        }

    def __bind_graph(self, tensors: Dict[str, torch.Tensor], graph_id: int):
        """Run once without a graph to get the output shapes, then bind fixed
        input and output buffers for ``graph_id``."""
        io_binding = self.sess.io_binding()
        static_in = {name: t.clone() for name, t in tensors.items()}
        for name, tensor in static_in.items():
            io_binding.bind_input(
                name=name,
                device_type='cuda',
                device_id=self.device_id,
                element_type=tensor.new_zeros(1, device='cpu').numpy().dtype,
                shape=tensor.shape,
                buffer_ptr=tensor.data_ptr())
        for name in self._output_names:
            io_binding.bind_output(name, 'cuda', self.device_id)
        run_options = ort.RunOptions()
        run_options.add_run_config_entry('gpu_graph_id', '-1')
        torch.cuda.synchronize()
        self.sess.run_with_iobinding(io_binding, run_options)
        static_out = {}
        for name, value in zip(self._output_names, io_binding.get_outputs()):
            out = torch.from_dlpack(value).clone()
            static_out[name] = out
        io_binding.clear_binding_outputs()
        for name, out in static_out.items():
            io_binding.bind_output(
                name=name,
                device_type='cuda',
                device_id=self.device_id,
                element_type=out.new_zeros(1, device='cpu').numpy().dtype,
                shape=out.shape,
                buffer_ptr=out.data_ptr())
        return graph_id, io_binding, static_in, static_out

    @TimeCounter.count_time(Backend.ONNXRUNTIME.value)
    def __ort_execute(self,
                      io_binding: Optional[ort.IOBinding],
                      graph_inputs: Optional[Dict[str, torch.Tensor]] = None):
        """Run inference with ONNXRuntime session.

        Args:
            io_binding (ort.IOBinding): To bind input/output to a specified
                device, e.g. GPU.
            graph_inputs (dict[str, Tensor] | None): With a CUDA graph, the
                inputs: the whole call (copies included, as without a graph)
                runs here so that the timer measures the same work.
        """
        if graph_inputs is not None:
            return self.__forward_graph(graph_inputs)
        self.sess.run_with_iobinding(io_binding)
