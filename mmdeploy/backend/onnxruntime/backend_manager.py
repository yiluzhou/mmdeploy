# Copyright (c) OpenMMLab. All rights reserved.
import logging
import os.path as osp
from typing import Any, Callable, Optional, Sequence

from mmdeploy.utils import get_backend_config, get_common_config
from ..base import BACKEND_MANAGERS, BaseBackendManager


@BACKEND_MANAGERS.register('onnxruntime')
class ONNXRuntimeManager(BaseBackendManager):

    @classmethod
    def build_wrapper(cls,
                      backend_files: Sequence[str],
                      device: str = 'cpu',
                      input_names: Optional[Sequence[str]] = None,
                      output_names: Optional[Sequence[str]] = None,
                      deploy_cfg: Optional[Any] = None,
                      **kwargs):
        """Build the wrapper for the backend model.

        Args:
            backend_files (Sequence[str]): Backend files.
            device (str, optional): The device info. Defaults to 'cpu'.
            input_names (Optional[Sequence[str]], optional): input names.
                Defaults to None.
            output_names (Optional[Sequence[str]], optional): output names.
                Defaults to None.
            deploy_cfg (Optional[Any], optional): The deploy config. Defaults
                to None.
        """

        from .wrapper import ORTWrapper
        cuda_graph = False
        if deploy_cfg is not None:
            from mmdeploy.utils import get_backend_config
            cuda_graph = get_backend_config(deploy_cfg).get(
                'cuda_graph', False)
        return ORTWrapper(
            onnx_file=backend_files[0],
            device=device,
            output_names=output_names,
            cuda_graph=cuda_graph)

    @classmethod
    def is_available(cls, with_custom_ops: bool = False) -> bool:
        """Check whether backend is installed.

        Args:
            with_custom_ops (bool): check custom ops exists.
        Returns:
            bool: True if backend package is installed.
        """
        import importlib
        ret = importlib.util.find_spec('onnxruntime') is not None

        if ret and with_custom_ops:
            from .init_plugins import get_ops_path
            ops_path = get_ops_path()
            custom_ops_exist = osp.exists(ops_path)
            ret = ret and custom_ops_exist

        return ret

    @classmethod
    def get_version(cls) -> str:
        """Get the version of the backend."""
        if not cls.is_available():
            return 'None'
        else:
            import importlib.metadata
            try:
                ort_version = importlib.metadata.version('onnxruntime')
            except Exception:
                ort_version = 'None'
            try:
                ort_gpu_version = importlib.metadata.version('onnxruntime-gpu')
            except Exception:
                ort_gpu_version = 'None'

            if ort_gpu_version != 'None':
                return ort_gpu_version
            else:
                return ort_version

    @classmethod
    def check_env(cls, log_callback: Callable = lambda _: _) -> str:
        """Check current environment.

        Returns:
            str: Info about the environment.
        """
        import importlib.metadata

        try:
            if cls.is_available():
                ops_available = cls.is_available(with_custom_ops=True)
                ops_available = 'Available' \
                    if ops_available else 'NotAvailable'

                try:
                    ort_version = importlib.metadata.version('onnxruntime')
                except Exception:
                    ort_version = 'None'
                try:
                    ort_gpu_version = importlib.metadata.version(
                        'onnxruntime-gpu')
                except Exception:
                    ort_gpu_version = 'None'

                ort_info = f'ONNXRuntime:\t{ort_version}'
                log_callback(ort_info)
                ort_gpu_info = f'ONNXRuntime-gpu:\t{ort_gpu_version}'
                log_callback(ort_gpu_info)
                ort_ops_info = f'ONNXRuntime custom ops:\t{ops_available}'
                log_callback(ort_ops_info)

                info = f'{ort_info}\n{ort_gpu_info}\n{ort_ops_info}'
            else:
                info = 'ONNXRuntime:\tNone'
                log_callback(info)
        except Exception:
            info = f'{cls.backend_name}:\tCheckFailed'
            log_callback(info)
        return info

    @classmethod
    def to_backend(cls,
                   ir_files: Sequence[str],
                   work_dir: str,
                   deploy_cfg: Any,
                   log_level: int = logging.INFO,
                   device: str = 'cpu',
                   **kwargs) -> Sequence[str]:
        """Convert intermediate representation to given backend.

        Args:
            ir_files (Sequence[str]): The intermediate representation files.
            work_dir (str): The work directory, backend files and logs should
                be saved in this directory.
            deploy_cfg (Any): The deploy config.
            log_level (int, optional): The log level. Defaults to logging.INFO.
            device (str, optional): The device type. Defaults to 'cpu'.
        Returns:
            Sequence[str]: Backend files.
        """
        backend_cfg = get_backend_config(deploy_cfg)

        precision = backend_cfg.get('precision', 'fp32')
        if precision == 'fp16':
            import onnx

            from ..onnx_precision import convert_onnx_to_fp16
            common_cfg = get_common_config(deploy_cfg)
            for ir_file in ir_files:
                model_fp16 = convert_onnx_to_fp16(ir_file, **common_cfg)
                onnx.save(model_fp16, ir_file)
        elif precision == 'int8':
            from mmdeploy.utils import get_calib_filename
            from ..onnx_precision import quantize_onnx_int8
            quant_cfg = dict(backend_cfg.get('quant_config', dict()))
            calib_file = None
            calib_filename = get_calib_filename(deploy_cfg)
            if calib_filename is not None:
                calib_file = osp.join(work_dir, calib_filename)
            model_types = ['end2end'] if len(ir_files) == 1 else [
                osp.splitext(osp.basename(f))[0] for f in ir_files
            ]
            for ir_file, model_type in zip(ir_files, model_types):
                quantize_onnx_int8(
                    ir_file,
                    ir_file,
                    calib_file=calib_file,
                    model_type=model_type,
                    **quant_cfg)
        elif precision != 'fp32':
            raise ValueError(f'Unsupported precision {precision} for '
                             'onnxruntime, expect fp32, fp16 or int8.')
        return ir_files
