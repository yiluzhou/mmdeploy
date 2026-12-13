# The backend model contains SMPL (template, blend shapes, regressors): it
# falls under the SMPL licence (non-commercial research only); do not
# distribute it.
_base_ = ['./body-mesh-estimation_onnxruntime_static-224x224.py']

codebase_config = dict(export_body_model=True)
onnx_config = dict(
    output_names=[
        'smpl_pose', 'smpl_beta', 'camera', 'keypoints_3d', 'vertices'
    ],
    dynamic_axes=dict(
        keypoints_3d=dict({0: 'batch'}), vertices=dict({0: 'batch'})))
