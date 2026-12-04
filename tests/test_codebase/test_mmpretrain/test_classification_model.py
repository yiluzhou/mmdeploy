# Copyright (c) OpenMMLab. All rights reserved.

import numpy as np
import pytest
import torch
from mmengine import Config

import mmdeploy.backend.onnxruntime as ort_apis
from mmdeploy.codebase import import_codebase
from mmdeploy.utils import Backend, Codebase
from mmdeploy.utils.test import SwitchBackendWrapper, backend_checker

IMAGE_SIZE = 64
NUM_CLASS = 1000
MODEL_CFG_PATH = 'tests/test_codebase/test_mmpretrain/data/model.py'

try:
    import_codebase(Codebase.MMPRETRAIN)
except ImportError:
    pytest.skip(
        f'{Codebase.MMPRETRAIN} is not installed.', allow_module_level=True)


@backend_checker(Backend.ONNXRUNTIME)
class TestEnd2EndModel:

    @classmethod
    def setup_class(cls):
        # force add backend wrapper regardless of plugins
        from mmdeploy.backend.onnxruntime import ORTWrapper
        ort_apis.__dict__.update({'ORTWrapper': ORTWrapper})

        # simplify backend inference
        cls.wrapper = SwitchBackendWrapper(ORTWrapper)
        cls.outputs = {
            'outputs': torch.rand(1, NUM_CLASS),
        }
        cls.wrapper.set(outputs=cls.outputs)
        deploy_cfg = Config({'onnx_config': {'output_names': ['outputs']}})

        from mmdeploy.codebase.mmpretrain.deploy.classification_model import \
            End2EndModel
        cls.end2end_model = End2EndModel(
            Backend.ONNXRUNTIME, [''], device='cpu', deploy_cfg=deploy_cfg)

    @classmethod
    def teardown_class(cls):
        cls.wrapper.recover()

    def test_forward(self):
        imgs = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        from mmpretrain.structures import DataSample
        data_sample = DataSample(
            metainfo=dict(
                scale_factor=(1, 1),
                ori_shape=(IMAGE_SIZE, IMAGE_SIZE),
                img_shape=(IMAGE_SIZE, IMAGE_SIZE)))
        results = self.end2end_model.forward(
            imgs, [data_sample], mode='predict')
        assert results is not None, 'failed to get output using '\
            'End2EndModel'


@backend_checker(Backend.RKNN)
class TestRKNNEnd2EndModel:

    @classmethod
    def setup_class(cls):
        # force add backend wrapper regardless of plugins
        import mmdeploy.backend.rknn as rknn_apis
        from mmdeploy.backend.rknn import RKNNWrapper
        rknn_apis.__dict__.update({'RKNNWrapper': RKNNWrapper})

        # simplify backend inference
        cls.wrapper = SwitchBackendWrapper(RKNNWrapper)
        cls.outputs = [torch.rand(1, 1, IMAGE_SIZE, IMAGE_SIZE)]
        cls.wrapper.set(outputs=cls.outputs)
        deploy_cfg = Config({
            'onnx_config': {
                'output_names': ['outputs']
            },
            'backend_config': {
                'common_config': {}
            }
        })

        from mmdeploy.codebase.mmpretrain.deploy.classification_model import \
            RKNNEnd2EndModel
        class_names = ['' for i in range(NUM_CLASS)]
        cls.end2end_model = RKNNEnd2EndModel(
            Backend.RKNN, [''],
            device='cpu',
            class_names=class_names,
            deploy_cfg=deploy_cfg)

    def test_forward_test(self):
        imgs = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        results = self.end2end_model.forward_test(imgs)
        assert isinstance(results[0], np.ndarray)


@backend_checker(Backend.ONNXRUNTIME)
def test_build_classification_model():
    model_cfg = Config.fromfile(MODEL_CFG_PATH)
    deploy_cfg = Config(
        dict(
            backend_config=dict(type='onnxruntime'),
            onnx_config=dict(output_names=['outputs']),
            codebase_config=dict(type='mmpretrain')))

    from mmdeploy.backend.onnxruntime import ORTWrapper
    ort_apis.__dict__.update({'ORTWrapper': ORTWrapper})

    # simplify backend inference
    with SwitchBackendWrapper(ORTWrapper) as wrapper:
        wrapper.set(model_cfg=model_cfg, deploy_cfg=deploy_cfg)
        from mmdeploy.codebase.mmpretrain.deploy.classification_model import (
            End2EndModel, build_classification_model)
        classifier = build_classification_model([''], model_cfg, deploy_cfg,
                                                'cpu')
        assert isinstance(classifier, End2EndModel)


def test_sdk_end2end_model(tmp_path, monkeypatch):
    """The SDK model gives a score per class although the SDK classifier
    returns only the top-k classes of pipeline.json."""
    import json
    import os
    import os.path as osp

    from mmdeploy.codebase.base import BaseBackendModel
    from mmdeploy.codebase.mmpretrain.deploy.classification_model import \
        SDKEnd2EndModel
    model_cfg = Config.fromfile(MODEL_CFG_PATH)
    num_classes = model_cfg.model.head.num_classes
    pipeline = dict(
        pipeline=dict(tasks=[
            dict(name='Preprocess', type='Task'),
            dict(name='postprocess', type='Task', params=dict(topk=1))
        ]))
    (tmp_path / 'pipeline.json').write_text(json.dumps(pipeline))
    (tmp_path / 'end2end.onnx').write_bytes(b'')

    class FakeSDK:
        """Returns (label, score) pairs, best first, as the SDK does."""

        def __init__(self, model_file):
            with open(osp.join(model_file, 'pipeline.json')) as f:
                tasks = json.load(f)['pipeline']['tasks']
            self.topk = tasks[-1]['params']['topk']
            self.files = sorted(os.listdir(model_file))

        def invoke(self, img):
            scores = np.linspace(0.1, 0.9, num_classes)[::-1]
            labels = np.roll(np.arange(num_classes), 3)
            return [(int(labels[i]), float(scores[i]))
                    for i in range(self.topk)]

    monkeypatch.setattr(
        BaseBackendModel, '_build_wrapper',
        staticmethod(
            lambda backend, backend_files, **kw: FakeSDK(backend_files[0])))
    model = SDKEnd2EndModel(
        Backend.SDK, [str(tmp_path)],
        device='cpu',
        model_cfg=model_cfg,
        deploy_cfg=Config(dict(backend_config=dict(type='sdk'))))
    # loaded with every class; the user's folder is unchanged
    assert model.wrapper.topk == num_classes
    assert model.wrapper.files == ['end2end.onnx', 'pipeline.json']
    assert json.loads((tmp_path / 'pipeline.json').read_text()) == pipeline

    results = model.forward([torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)])
    labels = np.roll(np.arange(num_classes), 3)
    assert int(results[0].pred_label) == labels[0]
    score = results[0].pred_score
    assert score.shape == (num_classes, )
    # the same ranking as the SDK
    assert torch.equal(
        score.argsort(descending=True), torch.from_numpy(labels))
