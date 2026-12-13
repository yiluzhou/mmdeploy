# onnxruntime Support

## Introduction of ONNX Runtime

**ONNX Runtime** is a cross-platform inference and training accelerator compatible with many popular ML/DNN frameworks. Check its [github](https://github.com/microsoft/onnxruntime) for more information.

## Installation

On the `modernize-2026` branch (ONNX Runtime 1.32), follow
[Python 3.13+ and PyTorch 2.10+](../get_started.md#python-313-and-pytorch-210-modernize-2026-branch):
`pip install onnxruntime==1.32.0` (CPU) or `onnxruntime-gpu==1.32.0` (CUDA 13),
and `tools/scripts/get_backend_sdks.sh ort-cpu` (or `ort-gpu`) for the C/C++
package that the custom ops are built against. The steps below are for the
older releases.

*Please note that only **onnxruntime>=1.8.1** of on Linux platform is supported by now.*

### Install ONNX Runtime python package

- CPU Version

```bash
pip install onnxruntime==1.8.1 # if you want to use cpu version
```

- GPU Version

```bash
pip install onnxruntime-gpu==1.8.1 # if you want to use gpu version
```

### Install float16 conversion tool (optional)

If you want to use float16 precision, install the tool by running the following script:

```bash
pip install onnx onnxconverter-common
```

## Build custom ops

### Download ONNXRuntime Library

Download `onnxruntime-linux-*.tgz` library from ONNX Runtime [releases](https://github.com/microsoft/onnxruntime/releases/tag/v1.8.1), extract it, expose `ONNXRUNTIME_DIR` and finally add the lib path to `LD_LIBRARY_PATH` as below:

- CPU Version

```bash
wget https://github.com/microsoft/onnxruntime/releases/download/v1.8.1/onnxruntime-linux-x64-1.8.1.tgz

tar -zxvf onnxruntime-linux-x64-1.8.1.tgz
cd onnxruntime-linux-x64-1.8.1
export ONNXRUNTIME_DIR=$(pwd)
export LD_LIBRARY_PATH=$ONNXRUNTIME_DIR/lib:$LD_LIBRARY_PATH
```

- GPU Version

In X64 GPU:

```bash
wget https://github.com/microsoft/onnxruntime/releases/download/v1.8.1/onnxruntime-linux-x64-gpu-1.8.1.tgz

tar -zxvf onnxruntime-linux-x64-gpu-1.8.1.tgz
cd onnxruntime-linux-x64-gpu-1.8.1
export ONNXRUNTIME_DIR=$(pwd)
export LD_LIBRARY_PATH=$ONNXRUNTIME_DIR/lib:$LD_LIBRARY_PATH
```

In Arm GPU:

```bash
# Arm not have 1.8.1 version package
wget https://github.com/microsoft/onnxruntime/releases/download/v1.10.0/onnxruntime-linux-aarch64-1.10.0.tgz

tar -zxvf onnxruntime-linux-aarch64-1.10.0.tgz
cd onnxruntime-linux-aarch64-1.10.0
export ONNXRUNTIME_DIR=$(pwd)
export LD_LIBRARY_PATH=$ONNXRUNTIME_DIR/lib:$LD_LIBRARY_PATH
```

You can also go to [ONNX Runtime Release](https://github.com/microsoft/onnxruntime/releases) to find corresponding release version package.

### Build on Linux

- CPU Version

```bash
cd ${MMDEPLOY_DIR} # To MMDeploy root directory
mkdir -p build && cd build
cmake -DMMDEPLOY_TARGET_DEVICES='cpu' -DMMDEPLOY_TARGET_BACKENDS=ort -DONNXRUNTIME_DIR=${ONNXRUNTIME_DIR} ..
make -j$(nproc) && make install
```

- GPU Version

```bash
cd ${MMDEPLOY_DIR} # To MMDeploy root directory
mkdir -p build && cd build
cmake -DMMDEPLOY_TARGET_DEVICES='cuda' -DMMDEPLOY_TARGET_BACKENDS=ort -DONNXRUNTIME_DIR=${ONNXRUNTIME_DIR} ..
make -j$(nproc) && make install
```

## FP16 and INT8

On the `modernize-2026` branch, the ONNX model can be converted to FP16 or
quantized to INT8 after the export, set by `precision` in the backend config.
The deploy configs that do it are named `*_onnxruntime-fp16_*` (FP16),
`*_onnxruntime-int8_*` (static INT8) and `*_onnxruntime-int8-dynquant_*`
(dynamic INT8); see
[Which precision to use](../get_started.md#which-precision-to-use) for when
to use which. The default is FP32. Install `onnxconverter-common` for FP16
and `h5py` for static INT8 (calibration data).

### FP16

`configs/_base_/backends/onnxruntime-fp16.py`:

```python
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
```

The conversion uses `onnxconverter-common`, with these options:

| Option                               | Default       | Meaning                                                                                                                                                                                                                                         |
| ------------------------------------ | ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `keep_io_types`                      | `True`        | Inputs and outputs stay FP32, with casts inside the model. The Python wrappers and the SDK feed FP32.                                                                                                                                           |
| `block_custom_ops`                   | `True`        | MMDeploy's custom operators (for example `TRTBatchedNMS`, `MMCVRoiAlign`) stay FP32; they have FP32 kernels only.                                                                                                                               |
| `keep_variance_fp32`                 | `True`        | The variance of normalization layers that the export decomposes (`Pow`, `ReduceMean`, `Add`, `Sqrt`, as in ConvNeXt's LayerNorm) stays FP32. In FP16 it overflows: ConvNeXt-T reaches 2e6 there and gives wrong classes.                        |
| `keep_masked_attention_fp32`         | `True`        | The scores of masked attention (`MatMul(q, k)`, `Add` of a `Where(mask, -inf, 0)`, `Softmax`, `MatMul` with `v`) stay FP32. TensorRT FP16 lost 2.5 mIoU on Mask2Former's masked cross-attention without it; ONNX Runtime FP16 was not affected. |
| `op_block_list`                      | `None`        | Op types to keep FP32; `None` is `onnxconverter-common`'s default list (`Resize`, `NonMaxSuppression`, `TopK`, ...).                                                                                                                            |
| `node_block_list`                    | `None`        | Node names to keep FP32.                                                                                                                                                                                                                        |
| `min_positive_val`, `max_finite_val` | `1e-7`, `1e4` | Weights are clipped to these magnitudes.                                                                                                                                                                                                        |

ONNX Runtime on the CPU fuses LayerNorm and computes it in FP32, so an
FP16 overflow there may show only on the CUDA execution provider or on
TensorRT. Check FP16 models on the device that runs them.

### INT8

Static quantization (`configs/_base_/backends/onnxruntime-int8.py`) writes a
QDQ model with `onnxruntime.quantization.quantize_static`; activation ranges
come from calibration images, which `tools/deploy.py` writes to
`calib_data.h5` in the work directory:

```python
backend_config = dict(
    type='onnxruntime',
    precision='int8',
    quant_config=dict(
        quant_mode='static',
        calibrate_method='minmax',
        per_channel=True,
        reduce_range=True,
        activation_type='uint8',
        weight_type='int8',
        symmetric_activation=False,
        symmetric_weight=True,
        op_types_to_quantize=['Conv', 'ConvTranspose', 'MatMul', 'Gemm'],
        nodes_to_exclude=None,
        pre_process=True))
calib_config = dict(
    create_calib=True, calib_file='calib_data.h5', dataset_type='val',
    num_samples=256)
```

By default the calibration images are the first `num_samples` images of the
model config's validation dataset, which must then be on disk where the
config expects it. `tools/deploy.py --calib-dataset-cfg my_calib.py` uses
another dataset (see [TensorRT INT8](tensorrt.md#int8-support) for an
example config). A few hundred images of the kind the model will see are
enough.

| Option                                     | Default                                       | Meaning                                                                                                                                                                                                                                                                                                                            |
| ------------------------------------------ | --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `quant_mode`                               | `'static'`                                    | `'static'` or `'dynamic'`.                                                                                                                                                                                                                                                                                                         |
| `calibrate_method`                         | `'minmax'`                                    | `'minmax'`, `'entropy'`, `'percentile'` or `'distribution'`. The last three keep the activations of all samples in memory (ResNet-50: about 5 GB for 32 images, 30 GB for 256); use them with `num_samples` of 32 or less.                                                                                                         |
| `num_samples`                              | `None`                                        | Calibrate on at most this many images of the calibration file (all by default).                                                                                                                                                                                                                                                    |
| `per_channel`                              | `True`                                        | One weight scale per output channel.                                                                                                                                                                                                                                                                                               |
| `reduce_range`                             | `True`                                        | 7-bit weights. x86 CPUs without VNNI (AVX2) saturate in their U8S8 kernels without it: ResNet-50 top-1 80.6 instead of 85.7.                                                                                                                                                                                                       |
| `activation_type`, `weight_type`           | `'uint8'`, `'int8'`                           | INT8 types.                                                                                                                                                                                                                                                                                                                        |
| `symmetric_activation`, `symmetric_weight` | `False`, `True`                               | Zero points of 0.                                                                                                                                                                                                                                                                                                                  |
| `op_types_to_quantize`                     | `['Conv', 'ConvTranspose', 'MatMul', 'Gemm']` | Op types to quantize; `None` quantizes all that ONNX Runtime can. Quantizing the elementwise ops as well costs accuracy (Imagenette top-1: ConvNeXt-T 71.9 instead of 89.1, Swin-T 83.7 instead of 87.1), and a quantized `Concat` of boxes and scores in detector post-processing gives every score one scale and rounds it to 0. |
| `nodes_to_exclude`                         | `None`                                        | Node names to keep FP32. Custom operators are never quantized.                                                                                                                                                                                                                                                                     |
| `pre_process`                              | `True`                                        | Run `quant_pre_process` (shape inference, graph optimization) first.                                                                                                                                                                                                                                                               |
| `extra_options`                            | `None`                                        | Passed to ONNX Runtime's quantizer.                                                                                                                                                                                                                                                                                                |

Dynamic quantization (`configs/_base_/backends/onnxruntime-int8-dynquant.py`,
`quant_mode='dynamic'`) quantizes the weights of `MatMul` and `Gemm` and the
activations at run time with `quantize_dynamic`; it needs no calibration
data. It suits transformers (ViT, DeiT, Swin); convolutional networks gain
little from it.

Known limits of static INT8 (accuracy lost even with the settings above):
models with CSPNeXt backbones (RTMDet, RTMPose, RTMO; RTMPose-m COCO AP 72.3
instead of 77.3) and EfficientNet (Imagenette top-1 64.6 instead of 85.8).
Use FP32 or FP16 for them. Percentile calibration
(`calibrate_method='percentile', num_samples=32` in `quant_config`) helps
models whose activations have outliers: EfficientNet-B0 72.4, MobileNetV3-L
89.9 instead of 87.8 (FP32 88.2), RTMPose-m 75.0. It keeps the activations of
every image in memory (see `calibrate_method` above), so keep `num_samples`
small.

## How to convert a model

- You could follow the instructions of tutorial [How to convert model](../02-how-to-run/convert_model.md)

## How to add a new custom op

## Reminder

- The custom operator is not included in [supported operator list](https://github.com/microsoft/onnxruntime/blob/master/docs/OperatorKernels.md) in ONNX Runtime.
- The custom operator should be able to be exported to ONNX.

#### Main procedures

Take custom operator `roi_align` for example.

1. Create a `roi_align` directory in ONNX Runtime source directory `${MMDEPLOY_DIR}/csrc/backend_ops/onnxruntime/`
2. Add header and source file into `roi_align` directory `${MMDEPLOY_DIR}/csrc/backend_ops/onnxruntime/roi_align/`
3. Add unit test into `tests/test_ops/test_ops.py`
   Check [here](../../../tests/test_ops/test_ops.py) for examples.

**Finally, welcome to send us PR of adding custom operators for ONNX Runtime in MMDeploy.** :nerd_face:

## References

- [How to export Pytorch model with custom op to ONNX and run it in ONNX Runtime](https://github.com/onnx/tutorials/blob/master/PyTorchCustomOperator/README.md)
- [How to add a custom operator/kernel in ONNX Runtime](https://onnxruntime.ai/docs/reference/operators/add-custom-op.html)
