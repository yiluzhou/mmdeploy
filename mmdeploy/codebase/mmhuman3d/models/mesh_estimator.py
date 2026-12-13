# Copyright (c) OpenMMLab. All rights reserved.
from torch import Tensor

from mmdeploy.core import FUNCTION_REWRITER
from mmdeploy.utils import get_codebase_config


@FUNCTION_REWRITER.register_rewriter(
    'mmhuman3d.models.architectures.mesh_estimator.'
    'ImageBodyModelEstimator.forward')
def imagebodymodelestimator__forward(self, img: Tensor, *args, **kwargs):
    """Export the network of an image-based body model estimator.

    Outputs ``smpl_pose`` (B, 24, 3, 3, rotation matrices), ``smpl_beta`` (B,
    10) and ``camera`` (B, 3). With ``codebase_config.export_body_model=True``
    the SMPL layer is exported too and ``keypoints_3d`` and ``vertices``
    follow; the model file then contains SMPL's template, blend shapes and
    regressors and falls under the SMPL licence.
    """
    ctx = FUNCTION_REWRITER.get_context()
    features = self.backbone(img)
    if self.neck is not None:
        features = self.neck(features)
    predictions = self.head(features)
    pose = predictions['pred_pose']
    betas = predictions['pred_shape']
    camera = predictions['pred_cam']
    if not get_codebase_config(ctx.cfg).get('export_body_model', False):
        return pose, betas, camera
    output = self.body_model_test(
        betas=betas,
        body_pose=pose[:, 1:],
        global_orient=pose[:, 0].unsqueeze(1),
        pose2rot=False)
    return pose, betas, camera, output['joints'], output['vertices']
