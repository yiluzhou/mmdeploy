# Dynamic INT8 quantization: INT8 weights, activations quantized at run time.
# No calibration. For MatMul/Gemm-heavy models (ViT, DeiT, Swin).
_base_ = ['./onnxruntime.py']

backend_config = dict(
    precision='int8',
    quant_config=dict(
        quant_mode='dynamic',
        op_types_to_quantize=['MatMul', 'Gemm'],
        per_channel=True,
        reduce_range=False,
        weight_type='int8',
        nodes_to_exclude=None,
        pre_process=True))
