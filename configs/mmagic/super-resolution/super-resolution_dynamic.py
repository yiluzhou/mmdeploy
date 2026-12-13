_base_ = ['./super-resolution_static.py']
onnx_config = dict(
    dynamic_axes={
        'input': {
            0: 'batch',
            2: 'height',
            3: 'width'
        },
        # the output is larger than the input: its own names, or ONNX Runtime
        # plans its buffers with the input's size
        'output': {
            0: 'batch',
            2: 'out_height',
            3: 'out_width'
        }
    },
    input_shape=None)
