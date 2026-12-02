# Static INT8 quantization (QDQ format) with onnxruntime.quantization.
# Activation ranges come from `num_samples` images of the codebase's
# `val_dataloader` (or `--calib-dataset-cfg` of tools/deploy.py).
_base_ = ['./onnxruntime.py']

backend_config = dict(
    precision='int8',
    quant_config=dict(
        quant_mode='static',
        # 'minmax', 'entropy', 'percentile' or 'distribution'. The histogram
        # methods keep all activations of all samples in host memory in
        # onnxruntime (ResNet-50 at 224x224: ~5 GB for 32 samples, ~30 GB for
        # 256); use them with num_samples <= 32.
        calibrate_method='minmax',
        per_channel=True,
        # 7-bit weights. Needed for accuracy on x86 CPUs without VNNI (AVX2,
        # AVX-512 without VNNI), where the U8S8 kernels can saturate:
        # ResNet-50 top-1 on Imagenette val 80.6 -> 85.7 (FP32 86.1) on an
        # i9-10850K. Costs little on VNNI CPUs.
        reduce_range=True,
        activation_type='uint8',
        weight_type='int8',
        symmetric_activation=False,
        symmetric_weight=True,
        # Quantize only the compute-heavy layers. Quantizing every op that
        # onnxruntime can (None) costs accuracy where activations of
        # elementwise ops have outliers (Imagenette top-1: ConvNeXt-T 71.9
        # instead of 89.1, Swin-T 83.7 instead of 87.1), and a quantized
        # Concat of boxes and scores in detector post-processing shares one
        # scale and rounds every score to 0.
        op_types_to_quantize=['Conv', 'ConvTranspose', 'MatMul', 'Gemm'],
        nodes_to_exclude=None,
        pre_process=True))

calib_config = dict(
    create_calib=True,
    calib_file='calib_data.h5',
    dataset_type='val',
    num_samples=256)
