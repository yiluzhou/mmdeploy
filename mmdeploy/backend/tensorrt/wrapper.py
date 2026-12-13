# Copyright (c) OpenMMLab. All rights reserved.
from typing import Any, Dict, Optional, Sequence, Union

import tensorrt as trt
import torch

from mmdeploy.utils import Backend, get_root_logger
from mmdeploy.utils.timer import TimeCounter
from ..base import BACKEND_WRAPPER, BaseWrapper
from .init_plugins import load_tensorrt_plugin
from .torch_allocator import TorchAllocator
from .utils import load


def torch_dtype_from_trt(dtype: trt.DataType) -> torch.dtype:
    """Convert pytorch dtype to TensorRT dtype.

    Args:
        dtype (str.DataType): The data type in tensorrt.

    Returns:
        torch.dtype: The corresponding data type in torch.
    """

    if dtype == trt.bool:
        return torch.bool
    elif dtype == trt.int8:
        return torch.int8
    elif dtype == trt.int32:
        return torch.int32
    elif dtype == trt.float16:
        return torch.float16
    elif dtype == trt.float32:
        return torch.float32
    elif hasattr(trt, 'int64') and dtype == trt.int64:
        return torch.int64
    elif hasattr(trt, 'uint8') and dtype == trt.uint8:
        return torch.uint8
    elif hasattr(trt, 'bfloat16') and dtype == trt.bfloat16:
        return torch.bfloat16
    else:
        raise TypeError(f'{dtype} is not supported by torch')


def torch_device_from_trt(device: trt.TensorLocation):
    """Convert pytorch device to TensorRT device.

    Args:
        device (trt.TensorLocation): The device in tensorrt.
    Returns:
        torch.device: The corresponding device in torch.
    """
    if device == trt.TensorLocation.DEVICE:
        return torch.device('cuda')
    elif device == trt.TensorLocation.HOST:
        return torch.device('cpu')
    else:
        return TypeError(f'{device} is not supported by torch')


@BACKEND_WRAPPER.register_module(Backend.TENSORRT.value)
class TRTWrapper(BaseWrapper):
    """TensorRT engine wrapper for inference.

    Args:
        engine (tensorrt.ICudaEngine): TensorRT engine to wrap.
        output_names (Sequence[str] | None): Names of model outputs  in order.
            Defaults to `None` and the wrapper will load the output names from
            model.
        device_id (int): The GPU of the engine. Defaults to 0.
        cuda_graph (bool): Replay the engine as a CUDA graph, captured once
            per input shape. The graph launches the same kernels with less
            CPU work per call, so the outputs are identical; it helps most
            for small models and small batches. The inputs are copied into
            the graph's buffers and the outputs out of them. Engines whose
            output shapes depend on the data, or whose plugins cannot be
            captured, run without a graph. Defaults to False.
        max_cuda_graphs (int): Capture at most this many input shapes; other
            shapes run without a graph (each graph keeps its own buffers).
            Defaults to 8.

    Note:
        If the engine is converted from onnx model. The input_names and
        output_names should be the same as onnx model.

    Examples:
        >>> from mmdeploy.backend.tensorrt import TRTWrapper
        >>> engine_file = 'resnet.engine'
        >>> model = TRTWrapper(engine_file)
        >>> inputs = dict(input=torch.randn(1, 3, 224, 224))
        >>> outputs = model(inputs)
        >>> print(outputs)
    """

    def __init__(self,
                 engine: Union[str, trt.ICudaEngine],
                 output_names: Optional[Sequence[str]] = None,
                 device_id: int = 0,
                 cuda_graph: bool = False,
                 max_cuda_graphs: int = 8):
        super().__init__(output_names)
        load_tensorrt_plugin()
        self.engine = engine
        self.allocator = TorchAllocator(device_id)
        if isinstance(self.engine, str):
            self.engine = load(engine)

        if not isinstance(self.engine, trt.ICudaEngine):
            raise TypeError(f'`engine` should be str or trt.ICudaEngine, \
                but given: {type(self.engine)}')

        self._register_state_dict_hook(TRTWrapper.__on_state_dict)
        self.context = self.engine.create_execution_context()
        # Name-based tensor API (TensorRT 8.5+); the binding-index API it
        # replaces was removed in TensorRT 10.
        self._use_tensor_api = hasattr(self.engine, 'num_io_tensors')

        if hasattr(self.context, 'temporary_allocator'):
            self.context.temporary_allocator = self.allocator

        self.__load_io_names()
        # CUDA graphs need the name-based tensor API (enqueueV3)
        self._cuda_graph = cuda_graph and self._use_tensor_api
        self._max_cuda_graphs = max_cuda_graphs
        # input names, shapes and dtypes -> captured graph, or None when the
        # shape is not captured (failure or too many shapes)
        self._graphs: Dict[tuple, Optional[_CudaGraph]] = {}

    def __load_io_names(self):
        """Load input/output names from engine."""
        if self._use_tensor_api:
            names = [
                self.engine.get_tensor_name(i)
                for i in range(self.engine.num_io_tensors)
            ]
            input_names = [
                name for name in names
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            ]
        else:
            names = [_ for _ in self.engine]
            input_names = list(filter(self.engine.binding_is_input, names))
        self._input_names = input_names

        if self._output_names is None:
            output_names = list(set(names) - set(input_names))
            self._output_names = output_names

    def __on_state_dict(self, state_dict: Dict[str, Any], prefix: str):
        """State dict hook
        Args:
            state_dict (Dict[str, Any]): A dict to save state information
                such as the serialized engine, input/output names.
            prefix (str): A string to be prefixed at the key of the
                state dict.
        """
        state_dict[prefix + 'engine'] = bytearray(self.engine.serialize())
        state_dict[prefix + 'input_names'] = self._input_names
        state_dict[prefix + 'output_names'] = self._output_names

    def forward(self, inputs: Dict[str,
                                   torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run forward inference.

        Args:
            inputs (Dict[str, torch.Tensor]): The input name and tensor pairs.

        Return:
            Dict[str, torch.Tensor]: The output name and tensor pairs.
        """
        assert self._input_names is not None
        assert self._output_names is not None
        if self._use_tensor_api:
            return self.__forward_tensor_api(inputs)
        bindings = [None] * (len(self._input_names) + len(self._output_names))

        profile_id = 0
        inputs = dict((name, data.contiguous().int() if data.dtype ==
                       torch.long else data.contiguous())
                      for name, data in inputs.items())
        for input_name, input_tensor in inputs.items():
            # check if input shape is valid
            profile = self.engine.get_profile_shape(profile_id, input_name)
            assert input_tensor.dim() == len(
                profile[0]), 'Input dim is different from engine profile.'
            for s_min, s_input, s_max in zip(profile[0], input_tensor.shape,
                                             profile[2]):
                assert s_min <= s_input <= s_max, \
                    'Input shape should be between ' \
                    + f'{profile[0]} and {profile[2]}' \
                    + f' but get {tuple(input_tensor.shape)}.'
            idx = self.engine.get_binding_index(input_name)

            # All input tensors must be gpu variables
            assert 'cuda' in input_tensor.device.type
            input_tensor = input_tensor.contiguous()
            if input_tensor.dtype == torch.long:
                input_tensor = input_tensor.int()
            self.context.set_binding_shape(idx, tuple(input_tensor.shape))
            bindings[idx] = input_tensor.contiguous().data_ptr()

        # create output tensors
        outputs = {}
        for output_name in self._output_names:
            idx = self.engine.get_binding_index(output_name)
            dtype = torch_dtype_from_trt(self.engine.get_binding_dtype(idx))
            shape = tuple(self.context.get_binding_shape(idx))

            device = torch_device_from_trt(self.engine.get_location(idx))
            output = torch.empty(size=shape, dtype=dtype, device=device)
            outputs[output_name] = output
            bindings[idx] = output.data_ptr()

        self.__trt_execute(bindings=bindings)

        return outputs

    def __forward_tensor_api(
            self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run forward inference with the name-based tensor API."""
        profile_id = 0
        # keep references to converted inputs until the launch
        inputs = dict(inputs)
        for input_name, input_tensor in inputs.items():
            # check if input shape is valid
            profile = self.engine.get_tensor_profile_shape(
                input_name, profile_id)
            assert input_tensor.dim() == len(
                profile[0]), 'Input dim is different from engine profile.'
            for s_min, s_input, s_max in zip(profile[0], input_tensor.shape,
                                             profile[2]):
                assert s_min <= s_input <= s_max, \
                    'Input shape should be between ' \
                    + f'{profile[0]} and {profile[2]}' \
                    + f' but get {tuple(input_tensor.shape)}.'

            # All input tensors must be gpu variables
            assert 'cuda' in input_tensor.device.type
            # Feed the type the engine expects (int64 inputs became int32
            # before TensorRT 10 and may stay int64 since).
            dtype = torch_dtype_from_trt(
                self.engine.get_tensor_dtype(input_name))
            input_tensor = input_tensor.to(dtype).contiguous()
            inputs[input_name] = input_tensor

        if self._cuda_graph:
            key = tuple((name, tuple(t.shape), t.dtype, t.device)
                        for name, t in inputs.items())
            if key not in self._graphs:
                self._graphs[key] = self.__capture(inputs) if len(
                    self._graphs) < self._max_cuda_graphs else None
            graph = self._graphs[key]
            if graph is not None:
                return self.__trt_execute(graph=graph, inputs=inputs)

        for input_name, input_tensor in inputs.items():
            self.context.set_input_shape(input_name, tuple(input_tensor.shape))
            self.context.set_tensor_address(input_name,
                                            input_tensor.data_ptr())

        # create output tensors
        outputs = {}
        for output_name in self._output_names:
            dtype = torch_dtype_from_trt(
                self.engine.get_tensor_dtype(output_name))
            shape = tuple(self.context.get_tensor_shape(output_name))

            device = torch_device_from_trt(
                self.engine.get_tensor_location(output_name))
            output = torch.empty(size=shape, dtype=dtype, device=device)
            outputs[output_name] = output
            self.context.set_tensor_address(output_name, output.data_ptr())

        self.__trt_execute()

        return outputs

    def __capture(self, inputs: Dict[str,
                                     torch.Tensor]) -> Optional['_CudaGraph']:
        """Capture the engine for the shapes of ``inputs`` as a CUDA graph.

        Returns None when it cannot be captured; the shape then runs without a
        graph.
        """
        logger = get_root_logger()
        shapes = {name: tuple(t.shape) for name, t in inputs.items()}
        try:
            # Each graph gets its own execution context: TensorRT keeps state
            # for the input shapes in the context (and its device memory), so
            # a graph captured on the shared context could read the state of
            # another shape after that shape ran (dynamic OCRNet, TensorRT
            # FP32: 96.9 % of pixels as PyTorch instead of 99.6 %). Its
            # device memory is sized for this shape only.
            context = self.engine.create_execution_context(
                trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            if hasattr(context, 'temporary_allocator'):
                context.temporary_allocator = self.allocator
            static_inputs = {name: t.clone() for name, t in inputs.items()}
            device = static_inputs[next(iter(static_inputs))].device
            for name, tensor in static_inputs.items():
                context.set_input_shape(name, tuple(tensor.shape))
                context.set_tensor_address(name, tensor.data_ptr())
            memory_size = context.update_device_memory_size_for_shapes()
            memory = torch.empty(
                max(int(memory_size), 1), dtype=torch.uint8, device=device)
            context.set_device_memory(memory.data_ptr(), int(memory_size))
            static_outputs = {}
            for name in self._output_names:
                shape = tuple(context.get_tensor_shape(name))
                if any(dim < 0 for dim in shape) or \
                        self.engine.get_tensor_location(name) != \
                        trt.TensorLocation.DEVICE:
                    logger.warning(
                        f'TensorRT output {name} has a data-dependent shape '
                        f'or is on the host: no CUDA graph for {shapes}.')
                    return None
                output = torch.empty(
                    size=shape,
                    dtype=torch_dtype_from_trt(
                        self.engine.get_tensor_dtype(name)),
                    device=device)
                static_outputs[name] = output
                context.set_tensor_address(name, output.data_ptr())
            # enqueueV3 must run once after a shape change before capture
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                if not context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError('enqueueV3 failed')
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                if not context.execute_async_v3(
                        torch.cuda.current_stream().cuda_stream):
                    raise RuntimeError('enqueueV3 failed during capture')
        except Exception as e:  # noqa: E722 any capture failure falls back
            logger.warning(f'Cannot capture the TensorRT engine as a CUDA '
                           f'graph for {shapes} ({e}); running without.')
            return None
        logger.info(f'Captured the TensorRT engine as a CUDA graph for '
                    f'{shapes}.')
        return _CudaGraph(graph, static_inputs, static_outputs, context,
                          memory)

    @TimeCounter.count_time(Backend.TENSORRT.value)
    def __trt_execute(
        self,
        bindings: Optional[Sequence[int]] = None,
        graph: Optional['_CudaGraph'] = None,
        inputs: Optional[Dict[str, torch.Tensor]] = None
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Run inference with TensorRT.

        Args:
            bindings (list[int] | None): A list of integer binding the
                input/output for the binding-index API; None for the tensor
                API, whose addresses are set on the context (enqueueV3).
            graph (_CudaGraph | None): Replay this CUDA graph instead: copy
                ``inputs`` into its buffers and return copies of its
                outputs.
            inputs (dict[str, Tensor] | None): The inputs of ``graph``.
        """
        if graph is not None:
            for name, tensor in inputs.items():
                graph.inputs[name].copy_(tensor)
            graph.graph.replay()
            return {
                name: graph.outputs[name].clone()
                for name in self._output_names
            }
        stream = torch.cuda.current_stream().cuda_stream
        if bindings is None:
            self.context.execute_async_v3(stream)
        else:
            self.context.execute_async_v2(bindings, stream)


class _CudaGraph:
    """A captured engine launch with the buffers it reads and writes."""

    def __init__(self,
                 graph: torch.cuda.CUDAGraph,
                 inputs: Dict[str, torch.Tensor],
                 outputs: Dict[str, torch.Tensor],
                 context=None,
                 memory: Optional[torch.Tensor] = None):
        self.graph = graph
        self.inputs = inputs
        self.outputs = outputs
        # kept alive as long as the graph: the graph's kernels use them
        self.context = context
        self.memory = memory
