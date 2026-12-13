_base_ = ['../_base_/onnx_config.py']

# The network up to the SMPL parameters and the camera; SMPL runs in PyTorch
# after the backend. With export_body_model=True the model also outputs
# keypoints_3d and vertices, and contains SMPL's data (SMPL licence).
codebase_config = dict(
    type='mmhuman3d', task='BodyMeshEstimation', export_body_model=False)
# opset 13: the heads use einsum (opset 12)
onnx_config = dict(
    opset_version=13,
    input_shape=[224, 224],
    output_names=['smpl_pose', 'smpl_beta', 'camera'],
    dynamic_axes=dict(
        input=dict({0: 'batch'}),
        smpl_pose=dict({0: 'batch'}),
        smpl_beta=dict({0: 'batch'}),
        camera=dict({0: 'batch'})))
