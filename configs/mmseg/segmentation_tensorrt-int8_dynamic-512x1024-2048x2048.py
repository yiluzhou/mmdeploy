_base_ = ['./segmentation_dynamic.py', '../_base_/backends/tensorrt-int8.py']
backend_config = dict(
    common_config=dict(
        max_workspace_size=1 << 30,
        # MatMuls of two activations stay FP32 (see
        # segmentation_onnxruntime-int8_dynamic.py)
        int8_param=dict(quant_config=dict(quantize_activation_matmul=False))),
    model_inputs=[
        dict(
            input_shapes=dict(
                input=dict(
                    min_shape=[1, 3, 512, 1024],
                    opt_shape=[1, 3, 1024, 2048],
                    max_shape=[1, 3, 2048, 2048])))
    ])
