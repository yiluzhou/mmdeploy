# Copyright (c) OpenMMLab. All rights reserved.
from torch import Tensor

from mmdeploy.core import FUNCTION_REWRITER


@FUNCTION_REWRITER.register_rewriter(
    'mmdet3d.models.detectors.single_stage_mono3d.'
    'SingleStageMono3DDetector.forward')
def singlestagemono3ddetector__forward(self, inputs: Tensor, **kwargs):
    """Rewrite to support feed inputs of Tensor type.

    Args:
        inputs (Tensor): Input image

    Returns:
        list: two torch.Tensor
    """

    x = self.extract_feat({'imgs': inputs})
    results = self.bbox_head.forward(x)
    if len(results) != 2:
        # the backend model decodes SMOKE's two outputs (cls_score, bbox_pred)
        raise NotImplementedError(
            f'{type(self.bbox_head).__name__} has {len(results)} outputs; '
            'MMDeploy exports monocular 3D heads with two outputs '
            '(cls_score, bbox_pred, as SMOKE) only. FCOS3D and PGD are not '
            'supported.')
    return results[0], results[1]
