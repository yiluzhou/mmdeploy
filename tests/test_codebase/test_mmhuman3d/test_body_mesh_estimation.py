# Copyright (c) OpenMMLab. All rights reserved.
"""MMHuman3D body mesh estimation with a small random body model (no SMPL
files: the SMPL model is licensed)."""
import os.path as osp
import pickle

import numpy as np
import pytest
import torch
from mmengine import Config

pytest.importorskip('mmhuman3d')
pytest.importorskip('onnxruntime')

from mmdeploy.apis import build_task_processor, torch2onnx  # noqa: E402
from mmdeploy.utils import load_config  # noqa: E402

IMG = osp.join(
    osp.dirname(__file__), '..', '..', '..', 'demo', 'resources',
    'human-pose.jpg')
NUM_VERTS = 6890  # SMPL picks extra joints by vertex index
IMG_RES = 64


@pytest.fixture(scope='module')
def body_models(tmp_path_factory):
    """A random body model in SMPL's file layout."""
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp('body_models')
    (root / 'smpl').mkdir()
    parents = np.array([
        -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18,
        19, 20, 21
    ])
    weights = rng.random((NUM_VERTS, 24))
    regressor = rng.random((24, NUM_VERTS))
    smpl = dict(
        v_template=rng.standard_normal((NUM_VERTS, 3)) * 0.3,
        shapedirs=rng.standard_normal((NUM_VERTS, 3, 10)) * 0.01,
        posedirs=rng.standard_normal((NUM_VERTS, 3, 207)) * 0.01,
        J_regressor=regressor / regressor.sum(1, keepdims=True),
        weights=weights / weights.sum(1, keepdims=True),
        kintree_table=np.stack([parents, np.arange(24)]),
        f=rng.integers(0, NUM_VERTS, (100, 3)))
    smpl = {
        k: v.astype(np.float32) if v.dtype == np.float64 else v
        for k, v in smpl.items()
    }
    with open(root / 'smpl' / 'SMPL_NEUTRAL.pkl', 'wb') as f:
        pickle.dump(smpl, f)
    h36m = rng.random((17, NUM_VERTS))
    np.save(root / 'J_regressor_h36m.npy',
            (h36m / h36m.sum(1, keepdims=True)).astype(np.float32))
    np.savez(
        root / 'smpl_mean_params.npz',
        pose=(rng.standard_normal(144) * 0.1).astype(np.float32),
        shape=np.zeros(10, np.float32),
        cam=np.array([0.9, 0.0, 0.0], np.float32))
    return root


def _model_cfg(root):
    body_model = dict(
        type='SMPL',
        keypoint_src='h36m',
        keypoint_dst='h36m',
        model_path=str(root / 'smpl'),
        joints_regressor=str(root / 'J_regressor_h36m.npy'))
    return Config(
        dict(
            img_res=IMG_RES,
            model=dict(
                type='mmhuman3d.ImageBodyModelEstimator',
                backbone=dict(type='ResNet', depth=18, out_indices=[3]),
                head=dict(
                    type='HMRHead',
                    feat_dim=512,
                    smpl_mean_params=str(root / 'smpl_mean_params.npz')),
                body_model_train=body_model,
                body_model_test=body_model,
                convention='h36m'),
            inference_pipeline=[
                dict(type='MeshAffine', img_res=IMG_RES),
                dict(
                    type='Normalize',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    to_rgb=True),
                dict(type='ImageToTensor', keys=['img']),
                dict(
                    type='Collect',
                    keys=['img', 'sample_idx'],
                    meta_keys=['image_path', 'center', 'scale', 'rotation'])
            ]))


def _deploy_cfg(with_smpl):
    outputs = ['smpl_pose', 'smpl_beta', 'camera']
    if with_smpl:
        outputs += ['keypoints_3d', 'vertices']
    return Config(
        dict(
            backend_config=dict(type='onnxruntime'),
            codebase_config=dict(
                type='mmhuman3d',
                task='BodyMeshEstimation',
                export_body_model=with_smpl),
            onnx_config=dict(
                type='onnx',
                export_params=True,
                keep_initializers_as_inputs=False,
                opset_version=13,
                save_file='end2end.onnx',
                input_names=['input'],
                output_names=outputs,
                input_shape=[IMG_RES, IMG_RES],
                dynamic_axes={
                    name: {
                        0: 'batch'
                    }
                    for name in ['input'] + outputs
                })))


@pytest.mark.parametrize('with_smpl', [False, True])
def test_body_mesh_estimation(body_models, tmp_path, with_smpl):
    """Export, build the backend model, and compare with forward_test."""
    deploy_cfg, model_cfg = load_config(
        _deploy_cfg(with_smpl), _model_cfg(body_models))
    task = build_task_processor(model_cfg, deploy_cfg, 'cpu')
    ckpt = str(tmp_path / 'model.pth')
    torch.save(dict(state_dict=task.build_pytorch_model().state_dict()), ckpt)
    torch2onnx(IMG, str(tmp_path), 'end2end.onnx', deploy_cfg, model_cfg, ckpt,
               'cpu')
    model = task.build_pytorch_model(ckpt)
    backend = task.build_backend_model([str(tmp_path / 'end2end.onnx')],
                                       task.update_data_preprocessor)
    # a batch of two crops of the image (another size than exported: the
    # batch is dynamic)
    boxes = np.array([[0, 0, 200, 300], [50, 40, 250, 400]], np.float32)
    data, _ = task.create_input([IMG, IMG], bboxes=boxes)
    with torch.no_grad():
        ref = model(
            img=data['img'],
            img_metas=data['img_metas'],
            sample_idx=data['sample_idx'],
            mode='predict')
        data, _ = task.create_input([IMG, IMG], bboxes=boxes)
        out = backend.test_step(data)[0]
    for key in [
            'smpl_pose', 'smpl_beta', 'camera', 'keypoints_3d', 'vertices'
    ]:
        np.testing.assert_allclose(out[key], ref[key], rtol=1e-4, atol=1e-5)
    assert list(np.asarray(out['image_idx']).reshape(-1)) == [0, 1]
    # visualization of the prediction
    out_file = str(tmp_path / 'vis.jpg')
    task.visualize(image=IMG, result=out, output_file=out_file)
    assert osp.exists(out_file)
    # tools/test.py's runner needs a visualizer; the configs have none
    assert task.get_visualizer('test', str(tmp_path)) is not None
