# Copyright (c) OpenMMLab. All rights reserved.
import copy
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from mmengine import Config
from mmengine.model import BaseDataPreprocessor
from mmengine.registry import Registry

from mmdeploy.apis.utils import build_task_processor
from mmdeploy.codebase.base import CODEBASE, BaseTask, MMCodebase
from mmdeploy.utils import Codebase, Task

MMRAZOR_TASK = Registry('mmrazor_tasks')


@CODEBASE.register_module(Codebase.MMRAZOR.value)
class MMRazor(MMCodebase):
    """MMRazor codebase class."""
    task_registry = MMRAZOR_TASK

    @classmethod
    def register_deploy_modules(cls):
        """Register all rewriters for mmrazor."""
        pass

    @classmethod
    def register_all_modules(cls):
        """Register all related modules and rewriters for mmrazor."""
        from mmrazor.utils import register_all_modules
        register_all_modules(True)

    @classmethod
    def build_task_processor(cls, model_cfg: Config, deploy_cfg: Config,
                             device: str):
        """Build task processor for mmrazor.

        Now we use ModelCompress by default.
        """
        return ModelCompress(
            model_cfg=model_cfg, deploy_cfg=deploy_cfg, device=device)


@MMRAZOR_TASK.register_module(Task.ModelCompress.value)
class ModelCompress(BaseTask):
    """General model compress task for mmrazor.

    Wraps the task of the architecture's codebase (``self.base_task``): the
    compressed model is built from the MMRazor config, everything else (input,
    backend model, visualization, SDK pipeline) is done by the wrapped task.

    Supported model configs: ``architecture`` or ``algorithm.architecture``
    (for example ``GroupFisherDeploySubModel``) and ``sub_model`` (subnets of
    NAS and pruning, ``cfg`` is the architecture).

    Args:
        model_cfg (Config): Original PyTorch model config file
        deploy_cfg (Config): Deployment config file or loaded Config
            object.
        device (str):  A string represents device type.
        experiment_name (str, optional): Name of current experiment.
            If not specified, timestamp will be used as
            ``experiment_name``. Defaults to ``None``.
    """

    def __init__(self,
                 model_cfg: Config,
                 deploy_cfg: Config,
                 device: str,
                 experiment_name: str = 'BaseTask'):

        super().__init__(model_cfg, deploy_cfg, device, experiment_name)
        self.origin_model_cfg = self.revert_model_cfg(model_cfg)
        self.base_task = build_task_processor(self.origin_model_cfg,
                                              deploy_cfg, device)

    @staticmethod
    def _architecture_cfg(model: Dict) -> Dict:
        """The config of the architecture inside a compressed model config."""
        if model.get('type') == 'sub_model' and 'cfg' in model:
            return model['cfg']
        if 'architecture' in model:
            return model['architecture']
        if 'algorithm' in model and 'architecture' in model['algorithm']:
            return model['algorithm']['architecture']
        raise NotImplementedError(
            'The MMRazor model config needs `architecture`, '
            '`algorithm.architecture` or `type="sub_model"` with `cfg`; got '
            f'{model.get("type")}')

    @staticmethod
    def _builds_architecture(model: Dict) -> bool:
        """Whether the model config builds the bare architecture (a subnet or a
        pruned deploy model) rather than an algorithm around it."""
        model_type = str(model.get('type', ''))
        return model_type == 'sub_model' or model_type.endswith(
            'DeploySubModel')

    def revert_model_cfg(self, model_cfg: Config):
        """Restore the original model config from the model config of the
        compressed model."""
        origin_model_cfg = copy.deepcopy(model_cfg)
        origin_model = copy.deepcopy(
            self._architecture_cfg(model_cfg['model']))
        origin_model_cfg['model'] = origin_model
        if 'data_preprocessor' in origin_model:
            origin_model_cfg['data_preprocessor'] = origin_model[
                'data_preprocessor']
        elif model_cfg['model'].get('type') == 'sub_model':
            # sub_model builds `cfg` alone: an architecture without its own
            # data preprocessor gets its codebase's default (no
            # normalization), whatever the top-level config says; the backend
            # model must see the same input
            origin_model_cfg['data_preprocessor'] = dict()
        return origin_model_cfg

    # the methods of the wrapped task

    def build_backend_model(self,
                            model_files=None,
                            data_preprocessor_updater=None,
                            **kwargs) -> torch.nn.Module:
        """Build backend model for using base task."""
        return self.base_task.build_backend_model(model_files,
                                                  data_preprocessor_updater,
                                                  **kwargs)

    def build_data_preprocessor(self):
        """Build the data preprocessor using base task."""
        return self.base_task.build_data_preprocessor()

    def create_input(self,
                     imgs: Union[str, np.ndarray],
                     input_shape=None,
                     data_preprocessor: Optional[BaseDataPreprocessor] = None,
                     **kwargs) -> Tuple[Dict, torch.Tensor]:
        """Create input using base task."""
        return self.base_task.create_input(imgs, input_shape,
                                           data_preprocessor, **kwargs)

    def get_visualizer(self, name: str, save_dir: str):
        """Get the visualizer using base task."""
        return self.base_task.get_visualizer(name, save_dir)

    def visualize(self, *args, **kwargs):
        """Visualize a result using base task."""
        return self.base_task.visualize(*args, **kwargs)

    def get_tensor_from_input(self, *args, **kwargs):
        """Get the input tensor using base task."""
        return self.base_task.get_tensor_from_input(*args, **kwargs)

    def get_model_name(self, *args, **kwargs) -> str:
        """Get model name using base task."""
        return self.base_task.get_model_name(*args, **kwargs)

    def get_preprocess(self, *args, **kwargs) -> Dict:
        """Get data preprocess name using base task."""
        return self.base_task.get_preprocess(*args, **kwargs)

    def get_postprocess(self, *args, **kwargs) -> Dict:
        """Get data poseprocess name using base task."""
        return self.base_task.get_postprocess(*args, **kwargs)

    def get_partition_cfg(self, *args, **kwargs) -> Dict:
        """Get a certain partition config using base task."""
        return self.base_task.get_partition_cfg(*args, **kwargs)

    def build_pytorch_model(self,
                            model_checkpoint: Optional[str] = None,
                            cfg_options: Optional[Dict] = None,
                            **kwargs) -> torch.nn.Module:
        """Build PyTorch model for mmrazor and execute post process for
        mmdeploy.

        The model is built as MMRazor builds it. The architecture of an
        ``architecture`` / ``algorithm`` config (such as
        ``GroupFisherDeploySubModel``) gets the data preprocessor of the config
        (mean, std, to_rgb), as the algorithm it was trained in had it;
        ``sub_model`` builds ``cfg`` with its own data preprocessor only. When
        the config builds the bare architecture, a checkpoint saved by the
        algorithm (keys ``architecture.*``) is loaded without that prefix.
        """
        model_cfg = copy.deepcopy(self.model_cfg)
        architecture = self._architecture_cfg(model_cfg['model'])
        if isinstance(architecture,
                      dict) and model_cfg['model'].get('type') != 'sub_model':
            preprocess_cfg = copy.deepcopy(model_cfg.get('preprocess_cfg', {}))
            preprocess_cfg.update(
                copy.deepcopy(model_cfg.get('data_preprocessor', {})))
            architecture.setdefault('data_preprocessor', preprocess_cfg)
        if model_checkpoint is not None and model_cfg['model'].get(
                'type') == 'sub_model':
            # sub_model initializes its weights when it is built; the
            # checkpoint is loaded afterwards, so do not fetch init_cfg's
            model_cfg['model'].pop('init_cfg', None)
        if self._builds_architecture(model_cfg['model']):
            kwargs.setdefault('revise_keys', [(r'^module\.', ''),
                                              (r'^architecture\.', '')])
        original_cfg, self.model_cfg = self.model_cfg, model_cfg
        try:
            model = super().build_pytorch_model(model_checkpoint, cfg_options,
                                                **kwargs)
        finally:
            self.model_cfg = original_cfg
        if hasattr(model, 'post_process_for_mmdeploy'):
            model.post_process_for_mmdeploy()
            # it replaces modules (divisible channels); the new ones are in
            # training mode, which made BatchNorm use the batch statistics
            model.to(self.device)
            model.eval()

        return model
