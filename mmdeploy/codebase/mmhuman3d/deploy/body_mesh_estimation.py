# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import mmengine
import numpy as np
import torch
from mmengine.model import BaseDataPreprocessor
from mmengine.registry import Registry

from mmdeploy.codebase.base import CODEBASE, BaseTask, MMCodebase
from mmdeploy.utils import Codebase, Task

MMHUMAN3D_TASK = Registry('mmhuman3d_tasks')


@CODEBASE.register_module(Codebase.MMHUMAN3D.value)
class MMHuman3d(MMCodebase):
    """MMHuman3D codebase class."""
    task_registry = MMHUMAN3D_TASK

    @classmethod
    def register_deploy_modules(cls):
        """Register the rewriters of MMHuman3D models."""
        import mmdeploy.codebase.mmhuman3d.models  # noqa: F401

    @classmethod
    def register_all_modules(cls):
        """Register the modules of MMHuman3D and the rewriters."""
        from mmhuman3d.utils.setup_env import register_all_modules
        cls.register_deploy_modules()
        register_all_modules(True)


def _box_center_scale(bbox_xyxy: np.ndarray,
                      aspect_ratio: float = 1.0,
                      padding: float = 1.25) -> Tuple[np.ndarray, np.ndarray]:
    """Center and scale (box size in pixels, padded and of the input's aspect
    ratio) of a box, as MMHuman3D's ``box2cs``."""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    w, h = x2 - x1, y2 - y1
    center = np.array([x1 + w * 0.5, y1 + h * 0.5], dtype=np.float32)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    else:
        w = h * aspect_ratio
    return center, np.array([w, h], dtype=np.float32) * padding


@MMHUMAN3D_TASK.register_module(Task.BODY_MESH_ESTIMATION.value)
class BodyMeshEstimation(BaseTask):
    """Body mesh estimation from person crops (HMR, SPIN, PARE).

    The backend model takes normalized crops of the person (``img_res`` of
    the model config) and outputs the SMPL pose (rotation matrices), shape
    and weak-perspective camera; SMPL runs in PyTorch after the backend,
    unless the deploy config exports it (``export_body_model=True``).

    Args:
        model_cfg (mmengine.Config): Model config of MMHuman3D.
        deploy_cfg (mmengine.Config): Deployment config.
        device (str): A string specifying device type.
    """

    def build_backend_model(
            self,
            model_files: Sequence[str] = None,
            data_preprocessor_updater: Optional[Callable] = None,
            **kwargs) -> torch.nn.Module:
        """Build the backend model.

        Args:
            model_files (Sequence[str]): Input model files.
            data_preprocessor_updater (Callable | None): A function to update
                the data_preprocessor. Defaults to None.

        Returns:
            nn.Module: The backend model.
        """
        from .body_mesh_estimation_model import build_body_mesh_model
        data_preprocessor = deepcopy(
            self.model_cfg.model.get('data_preprocessor',
                                     dict(type='BaseDataPreprocessor')))
        if data_preprocessor_updater is not None:
            data_preprocessor = data_preprocessor_updater(data_preprocessor)
        model = build_body_mesh_model(
            model_files,
            self.model_cfg,
            self.deploy_cfg,
            device=self.device,
            data_preprocessor=data_preprocessor,
            **kwargs)
        return model.to(self.device).eval()

    def build_pytorch_model(self,
                            model_checkpoint: Optional[str] = None,
                            cfg_options: Optional[Dict] = None,
                            **kwargs) -> torch.nn.Module:
        """Build the PyTorch model as MMHuman3D does: its estimators take no
        ``data_preprocessor`` (the test pipeline normalizes the crops)."""
        from mmengine.model import revert_sync_batchnorm
        from mmengine.registry import MODELS
        from mmengine.runner.checkpoint import load_checkpoint
        model = MODELS.build(deepcopy(self.model_cfg.model))
        if model_checkpoint is not None:
            load_checkpoint(model, model_checkpoint, map_location='cpu')
        model = revert_sync_batchnorm(model)
        return model.to(self.device).eval()

    def create_input(
        self,
        imgs: Union[str, np.ndarray, Sequence],
        input_shape: Optional[Sequence[int]] = None,
        data_preprocessor: Optional[BaseDataPreprocessor] = None,
        bboxes: Optional[np.ndarray] = None,
    ) -> Tuple[Dict, torch.Tensor]:
        """Create the input of a person crop, as MMHuman3D's inference.

        Args:
            imgs (str | np.ndarray | Sequence): Image(s), path or BGR array.
            input_shape (Sequence[int] | None): Unused; the crop size is the
                model config's ``img_res``.
            data_preprocessor (BaseDataPreprocessor | None): Applied when
                given.
            bboxes (np.ndarray | None): Person boxes (x1, y1, x2, y2), one per
                image. Defaults to the whole image.

        Returns:
            tuple: (data, img), the batch and the input tensor.
        """
        from mmcv.transforms import Compose
        from mmhuman3d.apis.inference import LoadImage
        from mmhuman3d.data.datasets import human_collate

        if not isinstance(imgs, (list, tuple)):
            imgs = [imgs]
        from mmengine.registry import DefaultScope
        with DefaultScope.overwrite_default_scope('mmhuman3d'):
            pipeline = Compose(
                [LoadImage()] +
                list(deepcopy(self.model_cfg.inference_pipeline)))
        img_res = self.model_cfg.get('img_res', 224)
        aspect_ratio = 1.0 if isinstance(img_res,
                                         int) else img_res[0] / img_res[1]
        batch = []
        for i, img in enumerate(imgs):
            if bboxes is not None:
                box = np.asarray(bboxes[i], dtype=np.float32)
            else:
                image = img if isinstance(img, np.ndarray) else \
                    mmengine.fileio.get(img)
                if not isinstance(image, np.ndarray):
                    import mmcv
                    image = mmcv.imfrombytes(image)
                h, w = image.shape[:2]
                box = np.array([0, 0, w, h], dtype=np.float32)
            center, scale = _box_center_scale(box, aspect_ratio)
            batch.append(
                pipeline(
                    dict(
                        image_path=img,
                        center=center,
                        scale=scale,
                        rotation=0,
                        bbox_score=1,
                        sample_idx=i)))
        data = human_collate(batch)
        # tools/deploy.py and pytorch2onnx read the data samples
        data['data_samples'] = data.get('img_metas', [])
        if data_preprocessor is not None:
            data = data_preprocessor(data, False)
        return data, data['img']

    def get_visualizer(self, name: str, save_dir: str):
        """A plain visualizer: MMHuman3D's configs define none, and the test
        runner needs one."""
        from mmengine.visualization import Visualizer
        if Visualizer.check_instance_created(name):
            return Visualizer.get_instance(name)
        return Visualizer.get_instance(name, save_dir=save_dir)

    def visualize(self,
                  image: Union[str, np.ndarray],
                  result: dict,
                  output_file: str,
                  window_name: str = '',
                  show_result: bool = False,
                  **kwargs):
        """Draw the 3D keypoints, projected with the predicted weak-perspective
        camera, on the image.

        Args:
            image (str | np.ndarray): The image.
            result (dict): The prediction (``keypoints_3d``, ``camera``).
            output_file (str): Where to save the drawing.
            window_name (str): Unused.
            show_result (bool): Unused.
        """
        import mmcv
        img = mmcv.imread(image).copy()
        if isinstance(result, (list, tuple)):
            result = result[0]
        keypoints = np.asarray(result['keypoints_3d'])[0]
        camera = np.asarray(result['camera'])[0]
        img_res = self.model_cfg.get('img_res', 224)
        h, w = img.shape[:2]
        center, scale = _box_center_scale(
            np.array([0, 0, w, h], dtype=np.float32))
        # crop coordinates in [-1, 1] -> crop pixels -> image pixels
        xy = camera[0] * (keypoints[:, :2] + camera[1:3])
        crop = (xy + 1) * img_res / 2
        points = center + (crop - img_res / 2) * scale / img_res
        import cv2
        for x, y in points:
            cv2.circle(img, (int(x), int(y)), max(2, w // 200), (0, 255, 0),
                       -1)
        mmcv.imwrite(img, output_file)

    @staticmethod
    def get_partition_cfg(partition_type: str, **kwargs) -> Dict:
        """Partitioning is not supported."""
        raise NotImplementedError('Not supported for MMHuman3D.')

    @staticmethod
    def get_tensor_from_input(input_data: Dict) -> torch.Tensor:
        """The input tensor of a batch."""
        return input_data['img']

    def get_preprocess(self, *args, **kwargs) -> Dict:
        """The SDK does not support MMHuman3D."""
        raise NotImplementedError('The SDK does not support MMHuman3D.')

    def get_postprocess(self, *args, **kwargs) -> Dict:
        """The SDK does not support MMHuman3D."""
        raise NotImplementedError('The SDK does not support MMHuman3D.')

    def get_model_name(self, *args, **kwargs) -> str:
        """The name of the model: its head type."""
        return str(self.model_cfg.model.head.type).lower()
