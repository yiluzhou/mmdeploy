# Dynamic INT8 quantization: INT8 weights, activations quantized at run time.
# No calibration. For MatMul/Gemm-heavy models (ViT, DeiT, Swin).
_base_ = ['./onnxruntime.py']

backend_config = dict(
    precision='int8',
    quant_config=dict(
        quant_mode='dynamic',
        op_types_to_quantize=['MatMul', 'Gemm'],
        per_channel=True,
        # 7-bit weights, as in onnxruntime-int8.py. Without them the U8S8
        # kernels of x86 CPUs without VNNI saturate: DeiT-S per-channel gives
        # a wrong top-1 on the demo image on an i9-10850K (AVX2).
        reduce_range=True,
        weight_type='int8',
        nodes_to_exclude=None,
        pre_process=True))
