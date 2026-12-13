_base_ = [
    './segmentation_dynamic.py', '../_base_/backends/onnxruntime-int8.py'
]
# MatMuls of two activations (OCRNet's object context, SegNeXt's matrix
# decomposition, attention) stay FP32: their ranges are poorly covered by
# minmax calibration (ADE20K mIoU of OCRNet-HR18s 35.1 -> 8.1, SegNeXt-T 40.6
# -> 0.2 when quantized). Linear layers are still quantized.
backend_config = dict(quant_config=dict(quantize_activation_matmul=False))
