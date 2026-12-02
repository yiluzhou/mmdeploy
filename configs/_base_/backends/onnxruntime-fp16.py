# FP16 weights and compute; inputs/outputs stay FP32 (keep_io_types) as the
# wrappers and the SDK feed FP32. Custom ops stay FP32 (block_custom_ops).
backend_config = dict(
    type='onnxruntime',
    precision='fp16',
    common_config=dict(
        min_positive_val=1e-7,
        max_finite_val=1e4,
        keep_io_types=True,
        disable_shape_infer=False,
        op_block_list=None,
        node_block_list=None,
        block_custom_ops=True))
