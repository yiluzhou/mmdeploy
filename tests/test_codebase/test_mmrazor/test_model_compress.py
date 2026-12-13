# Copyright (c) OpenMMLab. All rights reserved.
import copy
import os.path as osp

import numpy as np
import pytest
import torch
from mmengine import Config

pytest.importorskip('mmrazor')
pytest.importorskip('mmpretrain')

from mmdeploy.apis.utils import build_task_processor  # noqa: E402
from mmdeploy.utils import load_config  # noqa: E402

NUM_CLASSES = 10
ARCHITECTURE = dict(
    _scope_='mmpretrain',
    type='ImageClassifier',
    backbone=dict(type='ResNet', depth=18, num_stages=4, out_indices=(3, )),
    neck=dict(type='GlobalAveragePooling'),
    head=dict(type='LinearClsHead', num_classes=NUM_CLASSES, in_channels=512))
DATA_PREPROCESSOR = dict(
    num_classes=NUM_CLASSES,
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True)
TEST_PIPELINE = [
    dict(type='mmpretrain.LoadImageFromFile'),
    dict(type='mmpretrain.ResizeEdge', scale=64, edge='short'),
    dict(type='mmpretrain.CenterCrop', crop_size=56),
    dict(type='mmpretrain.PackInputs')
]
DEPLOY_CFG = Config(
    dict(
        backend_config=dict(type='onnxruntime'),
        codebase_config=dict(type='mmpretrain', task='Classification'),
        onnx_config=dict(
            type='onnx',
            export_params=True,
            keep_initializers_as_inputs=False,
            opset_version=11,
            save_file='end2end.onnx',
            input_names=['input'],
            output_names=['output'],
            input_shape=None,
            optimize=True)))
IMG = osp.join(
    osp.dirname(__file__), '..', 'test_mmpretrain', 'data', 'imgs', 'val',
    'blank.jpg')


def _model_cfg(model):
    return Config(
        dict(
            model=model,
            data_preprocessor=DATA_PREPROCESSOR,
            test_dataloader=dict(
                dataset=dict(type='ImageNet', pipeline=TEST_PIPELINE)),
            test_pipeline=TEST_PIPELINE,
            visualizer=dict(type='mmpretrain.UniversalVisualizer')))


def _group_fisher_cfg():
    return _model_cfg(
        dict(
            _scope_='mmrazor',
            type='GroupFisherDeploySubModel',
            architecture=copy.deepcopy(ARCHITECTURE),
            fix_subnet={
                'backbone.conv1_(0, 64)_64': 20,
                'backbone.layer1.0.conv1_(0, 64)_64': 30,
                'backbone.layer4.1.conv1_(0, 512)_512': 100
            },
            divisor=8,
            parse_cfg=dict(
                _scope_='mmrazor',
                type='ChannelAnalyzer',
                demo_input=(1, 3, 56, 56),
                tracer_type='FxTracer')))


def _task(model_cfg):
    deploy_cfg, model_cfg = load_config(copy.deepcopy(DEPLOY_CFG), model_cfg)
    return build_task_processor(model_cfg, deploy_cfg, 'cpu')


def test_group_fisher_deploy_sub_model(tmp_path):
    from mmrazor.utils import register_all_modules
    register_all_modules(True)
    task = _task(_group_fisher_cfg())
    model = task.build_pytorch_model()

    # the pruned structure (divisor 8: 20 -> 24, 30 -> 32, 100 -> 104)
    assert model.backbone.conv1.out_channels == 24
    assert model.backbone.layer1[0].conv1.out_channels == 32
    assert model.backbone.layer4[1].conv1.out_channels == 104
    # the config's normalization, and every module in eval mode
    np.testing.assert_allclose(
        model.data_preprocessor.mean.flatten().tolist(),
        DATA_PREPROCESSOR['mean'],
        rtol=1e-6)
    assert not any(m.training for m in model.modules())

    # visualize is the wrapped (mmpretrain) task's
    data, _ = task.create_input(IMG, None)
    with torch.no_grad():
        result = model.test_step(data)[0]
    out_file = str(tmp_path / 'out.jpg')
    task.visualize(
        image=IMG, result=result, output_file=out_file, window_name='test')
    assert osp.exists(out_file)


def test_sub_model_checkpoint_and_preprocessor(tmp_path):
    """``sub_model``: built as MMRazor builds it, checkpoints of the algorithm
    (``architecture.*`` keys) load."""
    from mmrazor.utils import register_all_modules
    register_all_modules(True)
    model_cfg = _model_cfg(
        dict(
            _scope_='mmrazor',
            type='sub_model',
            cfg=copy.deepcopy(ARCHITECTURE),
            fix_subnet={},
            init_cfg=dict(
                type='Pretrained',
                checkpoint='https://example.invalid/never_loaded.pth')))
    task = _task(model_cfg)
    # the backend sees what the architecture sees: no data preprocessor of
    # its own here, so the default one (no normalization)
    assert task.base_task.model_cfg.data_preprocessor == {}

    from mmengine.registry import MODELS
    reference = MODELS.build(copy.deepcopy(ARCHITECTURE))
    ckpt = str(tmp_path / 'algorithm.pth')
    torch.save(
        dict(state_dict={
            f'architecture.{k}': v
            for k, v in reference.state_dict().items()
        }), ckpt)
    model = task.build_pytorch_model(ckpt)
    for k, v in reference.state_dict().items():
        torch.testing.assert_close(model.state_dict()[k], v)
    assert getattr(model.data_preprocessor, 'mean', None) is None


def test_unsupported_model_cfg():
    with pytest.raises(NotImplementedError):
        _task(_model_cfg(dict(_scope_='mmrazor', type='SomeAlgorithm')))
