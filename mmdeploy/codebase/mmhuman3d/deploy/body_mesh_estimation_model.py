# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Optional, Sequence, Union

import mmengine
import torch
from mmengine.registry import Registry
from torch import nn

from mmdeploy.codebase.base import BaseBackendModel
from mmdeploy.utils import (Backend, get_backend, get_codebase_config,
                            load_config)

__BACKEND_MODEL = Registry('backend_body_mesh_estimators')


@__BACKEND_MODEL.register_module('end2end')
class End2EndModel(BaseBackendModel):
    """Backend model of a body mesh estimator.

    It returns what ``ImageBodyModelEstimator.forward_test`` returns
    (``keypoints_3d``, ``smpl_pose``, ``smpl_beta``, ``camera``,
    ``vertices``, ``image_path``, ``image_idx``), so that MMHuman3D's
    ``HumanMeshMetric`` evaluates it. Unless the backend model contains SMPL
    (``export_body_model``), SMPL (``body_model_test`` of the model config)
    runs in PyTorch after the backend.

    Args:
        backend (Backend): The backend enum, specifying backend type.
        backend_files (Sequence[str]): Paths to the backend files.
        device (str): A string specifying device type.
        deploy_cfg (str | mmengine.Config): Deployment config.
        model_cfg (str | mmengine.Config): Model config.
        data_preprocessor (dict | nn.Module | None): The data preprocessor.
    """

    def __init__(self,
                 backend: Backend,
                 backend_files: Sequence[str],
                 device: str,
                 deploy_cfg: Union[str, mmengine.Config] = None,
                 model_cfg: Union[str, mmengine.Config] = None,
                 data_preprocessor: Optional[Union[dict, nn.Module]] = None,
                 **kwargs):
        super().__init__(
            deploy_cfg=deploy_cfg, data_preprocessor=data_preprocessor)
        self.deploy_cfg = deploy_cfg
        self.model_cfg = model_cfg
        self.device = device
        self.wrapper = BaseBackendModel._build_wrapper(
            backend=backend,
            backend_files=backend_files,
            device=device,
            input_names=[self.input_name],
            output_names=self.output_names,
            deploy_cfg=deploy_cfg,
            **kwargs)
        self.export_body_model = get_codebase_config(deploy_cfg).get(
            'export_body_model', False)
        self.body_model = None
        if not self.export_body_model:
            from mmhuman3d.models.body_models.builder import build_body_model
            self.body_model = build_body_model(
                model_cfg.model['body_model_test']).to(device).eval()

    def forward(self,
                img: torch.Tensor,
                img_metas: Optional[List[Dict]] = None,
                sample_idx=None,
                mode: str = 'predict',
                **kwargs) -> Dict:
        """Run the backend (and SMPL) on a batch of crops."""
        outputs = self.wrapper({self.input_name: img.to(self.device)})
        # some backends return their outputs on the host; SMPL runs on
        # self.device
        outputs = {k: v.to(self.device) for k, v in outputs.items()}
        pose = outputs['smpl_pose'].float()
        betas = outputs['smpl_beta'].float()
        camera = outputs['camera'].float()
        if self.export_body_model:
            keypoints_3d = outputs['keypoints_3d'].float()
            vertices = outputs['vertices'].float()
        else:
            with torch.no_grad():
                output = self.body_model(
                    betas=betas,
                    body_pose=pose[:, 1:],
                    global_orient=pose[:, 0].unsqueeze(1),
                    pose2rot=False)
            keypoints_3d, vertices = output['joints'], output['vertices']
        results = dict(
            keypoints_3d=keypoints_3d.detach().cpu().numpy(),
            smpl_pose=pose.detach().cpu().numpy(),
            smpl_beta=betas.detach().cpu().numpy(),
            camera=camera.detach().cpu().numpy(),
            vertices=vertices.detach().cpu().numpy())
        results['image_path'] = [m['image_path'] for m in img_metas or []]
        results['image_idx'] = sample_idx
        return results

    def test_step(self, data: Dict) -> List[Dict]:
        """Predict a batch, as ``BaseArchitecture.test_step``."""
        data = self.data_preprocessor(data, False)
        data = {k: v for k, v in data.items() if k != 'data_samples'}
        return [self(**data, mode='predict')]


def build_body_mesh_model(model_files: Sequence[str],
                          model_cfg: Union[str, mmengine.Config],
                          deploy_cfg: Union[str, mmengine.Config],
                          device: str,
                          data_preprocessor=None,
                          **kwargs):
    """Build the backend model of a body mesh estimator."""
    deploy_cfg, model_cfg = load_config(deploy_cfg, model_cfg)
    backend = get_backend(deploy_cfg)
    model_type = get_codebase_config(deploy_cfg).get('model_type', 'end2end')
    return __BACKEND_MODEL.build(
        dict(
            type=model_type,
            backend=backend,
            backend_files=model_files,
            device=device,
            deploy_cfg=deploy_cfg,
            model_cfg=model_cfg,
            data_preprocessor=data_preprocessor,
            **kwargs))
