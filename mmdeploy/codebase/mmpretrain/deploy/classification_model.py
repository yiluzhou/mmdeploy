# Copyright (c) OpenMMLab. All rights reserved.
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import torch
from mmengine import Config
from mmengine.model import BaseDataPreprocessor
from mmengine.registry import Registry
from mmengine.structures import BaseDataElement
from torch import nn

from mmdeploy.codebase.base import BaseBackendModel
from mmdeploy.utils import (Backend, get_backend, get_codebase_config,
                            get_root_logger, load_config)

__BACKEND_MODEL = Registry('backend_classifiers')


@__BACKEND_MODEL.register_module('end2end')
class End2EndModel(BaseBackendModel):
    """End to end model for inference of classification.

    Args:
        backend (Backend): The backend enum, specifying backend type.
        backend_files (Sequence[str]): Paths to all required backend files(e.g.
            '.onnx' for ONNX Runtime, '.param' and '.bin' for ncnn).
        device (str): A string represents device type.
        deploy_cfg (str | Config): Deployment config file or loaded Config
            object.
        data_preprocessor (BaseDataPreprocessor): The data preprocessor
                of the model. Default to `None`.
    """

    def __init__(self,
                 backend: Backend,
                 backend_files: Sequence[str],
                 device: str,
                 model_cfg: Union[str, Config] = None,
                 deploy_cfg: Union[str, Config] = None,
                 data_preprocessor: Optional[Union[dict, nn.Module]] = None,
                 **kwargs):
        super(End2EndModel, self).__init__(
            deploy_cfg=deploy_cfg, data_preprocessor=data_preprocessor)
        self.deploy_cfg = deploy_cfg
        self._init_wrapper(
            backend=backend,
            backend_files=backend_files,
            device=device,
            **kwargs)
        self.model_cfg = model_cfg
        self.head = None
        if model_cfg is not None:
            self.head = self._get_head()
        self.device = device

    def _get_head(self):
        from mmpretrain.models import build_head
        head_config = self.model_cfg['model']['head']
        head = build_head(head_config)
        return head

    def _init_wrapper(self, backend: Backend, backend_files: Sequence[str],
                      device: str, **kwargs):
        output_names = self.output_names
        self.wrapper = BaseBackendModel._build_wrapper(
            backend=backend,
            backend_files=backend_files,
            device=device,
            input_names=[self.input_name],
            output_names=output_names,
            deploy_cfg=self.deploy_cfg,
            **kwargs)

    def forward(self,
                inputs: torch.Tensor,
                data_samples: Optional[List[BaseDataElement]] = None,
                mode: str = 'predict') -> Any:
        """Run forward inference.

        Args:
            inputs (torch.Tensor): The input tensors
            data_samples (List[BaseDataElement], optional): The data samples.
                Defaults to None.
            mode (str, optional): forward mode, only support `predict`.

        Returns:
            Any: Model output.
        """
        assert mode == 'predict', \
            'Backend model only support mode==predict,' f' but get {mode}'
        if inputs.device != torch.device(self.device):
            get_root_logger().warning(f'expect input device {self.device}'
                                      f' but get {inputs.device}.')
        inputs = inputs.to(self.device)
        cls_score = self.wrapper({self.input_name:
                                  inputs})[self.output_names[0]]

        from mmpretrain.models.heads import MultiLabelClsHead
        from mmpretrain.structures import DataSample
        pred_scores = cls_score

        if self.head is None or not isinstance(self.head, MultiLabelClsHead):
            pred_labels = pred_scores.argmax(dim=1, keepdim=True).detach()

            if data_samples is not None:
                for data_sample, score, label in zip(data_samples, pred_scores,
                                                     pred_labels):
                    data_sample.set_pred_score(score).set_pred_label(label)
            else:
                data_samples = []
                for score, label in zip(pred_scores, pred_labels):
                    data_samples.append(DataSample().set_pred_score(
                        score).set_pred_label(label))
        else:
            if data_samples is None:
                data_samples = [DataSample() for _ in range(cls_score.size(0))]

            for data_sample, score in zip(data_samples, pred_scores):
                if self.head.thr is not None:
                    # a label is predicted positive if larger than thr
                    label = torch.where(score >= self.head.thr)[0]
                else:
                    # top-k labels will be predicted positive for any example
                    _, label = score.topk(self.head.topk)
                data_sample.set_pred_score(score).set_pred_label(label)

        return data_samples


@__BACKEND_MODEL.register_module('sdk')
class SDKEnd2EndModel(End2EndModel):
    """SDK inference class, converts SDK output to mmpretrain format.

    The SDK classifier returns only the ``topk`` classes of ``pipeline.json``
    (often 1). To give the metrics a score for every class, the model is loaded
    with ``topk`` set to the number of classes of the model config (from a
    temporary folder that links the converted files); the scores are put at
    their class indices.
    """

    def __init__(self,
                 backend: Backend,
                 backend_files: Sequence[str],
                 device: str,
                 model_cfg: Union[str, Config] = None,
                 **kwargs):
        kwargs['data_preprocessor'] = None
        num_classes = _num_classes(model_cfg)
        backend_files = list(backend_files)
        tmp_dir = None
        if num_classes:
            tmp_dir = _with_topk(backend_files[0], num_classes)
            if tmp_dir is not None:
                backend_files[0] = tmp_dir.name
        super().__init__(
            backend, backend_files, device, model_cfg=model_cfg, **kwargs)
        self._tmp_dir = tmp_dir  # removed with the model
        self.num_classes = num_classes

    def forward(self,
                inputs: Sequence[torch.Tensor],
                data_samples: Optional[List[BaseDataElement]] = None,
                mode: str = 'predict',
                *args,
                **kwargs) -> list:
        """Run forward inference.

        Args:
            inputs (torch.Tensor): The input tensors
            data_samples (List[BaseDataElement], optional): The data samples.
                Defaults to None.
            mode (str, optional): forward mode, only support `predict`.
            *args: Other arguments.
            **kwargs: Other key-pair arguments.

        Returns:
            list: A list contains predictions.
        """
        preds = [
            np.asarray(
                self.wrapper.invoke(
                    input.permute(1, 2,
                                  0).contiguous().detach().cpu().numpy()),
                dtype=np.float32).reshape(-1, 2) for input in inputs
        ]
        num_classes = self.num_classes or int(
            max(p[:, 0].max() for p in preds)) + 1
        cls_score = [
            torch.from_numpy(_score_vector(p, num_classes)).to(self.device)
            for p in preds
        ]
        cls_score = torch.stack(cls_score, 0)
        from mmpretrain.models.heads.cls_head import ClsHead
        predict = ClsHead._get_predictions(
            None, cls_score, data_samples=data_samples)
        return predict


def _num_classes(model_cfg) -> Optional[int]:
    """Number of classes of the model config's head, or None."""
    if model_cfg is None:
        return None
    if isinstance(model_cfg, str):
        model_cfg = Config.fromfile(model_cfg)
    head = model_cfg.get('model', {}).get('head', {})
    if isinstance(head, (list, tuple)):
        head = head[-1] if head else {}
    num_classes = head.get('num_classes')
    return int(num_classes) if num_classes else None


def _with_topk(model_dir: str, topk: int):
    """Link an SDK model folder with ``topk`` raised to ``topk``.

    Returns a ``TemporaryDirectory`` (or None when the folder already gives
    that many classes or is not a folder with a pipeline.json).
    """
    import json
    import os
    import os.path as osp
    import tempfile
    pipeline_file = osp.join(model_dir, 'pipeline.json')
    if not osp.isfile(pipeline_file):
        return None
    with open(pipeline_file) as f:
        pipeline = json.load(f)
    changed = False
    for task in pipeline.get('pipeline', {}).get('tasks', []):
        params = task.get('params')
        if task.get('name') == 'postprocess' and isinstance(params, dict) \
                and params.get('topk', 1) < topk:
            params['topk'] = topk
            changed = True
    if not changed:
        return None
    tmp_dir = tempfile.TemporaryDirectory(prefix='mmdeploy_sdk_cls_')
    for name in os.listdir(model_dir):
        if name != 'pipeline.json':
            os.symlink(
                osp.abspath(osp.join(model_dir, name)),
                osp.join(tmp_dir.name, name))
    with open(osp.join(tmp_dir.name, 'pipeline.json'), 'w') as f:
        json.dump(pipeline, f, indent=4)
    return tmp_dir


def _score_vector(pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Turn the SDK's (label, score) pairs into a score per class.

    Classes the SDK did not return get -inf, so they rank below the returned
    ones.
    """
    scores = np.full(num_classes, -np.inf, dtype=np.float32)
    scores[pred[:, 0].astype(np.int64)] = pred[:, 1]
    return scores


@__BACKEND_MODEL.register_module('rknn')
class RKNNEnd2EndModel(End2EndModel):
    """RKNN inference class, converts RKNN output to mmpretrain format."""

    def forward(self,
                inputs: torch.Tensor,
                data_samples: Optional[List[BaseDataElement]] = None,
                mode: str = 'predict') -> Any:
        """Run forward inference.

        Args:
            inputs (Tensor): Inputs with shape (N, C, H, W).
            data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_label`, `pred_label`, `scores` and `logits`.
            mode (str, optional): forward mode, only support `predict`.

        Returns:
            Any: Model output.
        """
        assert mode == 'predict', \
            'Backend model only support mode==predict,' f' but get {mode}'
        if inputs.device != torch.device(self.device):
            get_root_logger().warning(f'expect input device {self.device}'
                                      f' but get {inputs.device}.')
        inputs = inputs.to(self.device)
        cls_score = self.wrapper({self.input_name: inputs})[0]

        from mmpretrain.models.heads.cls_head import ClsHead
        predict = ClsHead._get_predictions(
            None, cls_score, data_samples=data_samples)

        return predict


def build_classification_model(
        model_files: Sequence[str],
        model_cfg: Union[str, Config],
        deploy_cfg: Union[str, Config],
        device: str,
        data_preprocessor: Optional[Union[Config,
                                          BaseDataPreprocessor]] = None,
        **kwargs):
    """Build classification model for different backend.

    Args:
        model_files (Sequence[str]): Input model file(s).
        model_cfg (str | Config): Input model config file or Config
            object.
        deploy_cfg (str | Config): Input deployment config file or
            Config object.
        device (str):  Device to input model.
        data_preprocessor (BaseDataPreprocessor): The data preprocessor
                of the model. Default to `None`.
        **kwargs: Other key-pair arguments.

    Returns:
        BaseBackendModel: Classifier for a configured backend.
    """
    # load cfg if necessary
    deploy_cfg, model_cfg = load_config(deploy_cfg, model_cfg)

    backend = get_backend(deploy_cfg)
    model_type = get_codebase_config(deploy_cfg).get('model_type', 'end2end')

    backend_classifier = __BACKEND_MODEL.build(
        dict(
            type=model_type,
            backend=backend,
            backend_files=model_files,
            device=device,
            model_cfg=model_cfg,
            deploy_cfg=deploy_cfg,
            data_preprocessor=data_preprocessor,
            **kwargs))

    return backend_classifier
