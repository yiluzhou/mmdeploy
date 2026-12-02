_base_ = [
    './pose-detection_static.py', '../_base_/backends/onnxruntime-int8.py'
]

onnx_config = dict(
    output_names=['dets', 'keypoints'],
    dynamic_axes={
        'input': {
            0: 'batch',
        },
        'dets': {
            0: 'batch',
        },
        'keypoints': {
            0: 'batch'
        }
    })

# Quantize only the compute-heavy layers. With the default (every op that
# onnxruntime can quantize), the Concat that joins boxes and scores in the
# post-processing shares one INT8 scale between pixel coordinates and
# scores, which rounds all scores to 0: RetinaNet keeps no detection.
backend_config = dict(
    quant_config=dict(
        op_types_to_quantize=['Conv', 'ConvTranspose', 'MatMul', 'Gemm']))

codebase_config = dict(
    post_processing=dict(
        score_threshold=0.05,
        iou_threshold=0.5,
        max_output_boxes_per_class=200,
        pre_top_k=2000,
        keep_top_k=50,
        background_label_id=-1,
    ))
