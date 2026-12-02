_base_ = [
    '../_base_/base_instance-seg_dynamic.py',
    '../../_base_/backends/onnxruntime-int8.py'
]

# Quantize only the compute-heavy layers. With the default (every op that
# onnxruntime can quantize), the Concat that joins boxes and scores in the
# post-processing shares one INT8 scale between pixel coordinates and
# scores, which rounds all scores to 0: RetinaNet keeps no detection.
backend_config = dict(
    quant_config=dict(
        op_types_to_quantize=['Conv', 'ConvTranspose', 'MatMul', 'Gemm']))
