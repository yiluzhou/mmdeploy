# Faster inference (optimize-2026 branch)

The `optimize-2026` branch adds options that make inference with the Python
backend wrappers faster and TensorRT engine builds shorter. They are off by
default: without them, this branch gives the same outputs as
`modernize-2026`. Install it as described in
[Python 3.13+ and PyTorch 2.10+](../get_started.md#python-313-and-pytorch-210-modernize-2026-branch),
with `git checkout optimize-2026` (or the Docker images, which build this
branch).

The options apply to `tools/test.py`, `tools/profiler.py`,
`mmdeploy.apis.inference_model` and the backend models of the Python API.
They do not change the SDK.

## CUDA graphs

A model with small layers spends much of each call launching kernels from
the CPU. With CUDA graphs the backend records the kernel launches of one call
once per input shape and replays them, which costs a fraction of the CPU
time. The kernels and their inputs are the same, so the outputs are the same
(see the check below the table).

Turn them on in the deploy config:

```python
_base_ = ['./classification_tensorrt-fp16_dynamic-224x224-224x224.py']
backend_config = dict(cuda_graph=True)
```

- **TensorRT:** works for every engine. Each new input shape is captured once
  (up to 8 shapes; more run without a graph). Engines whose output shapes
  depend on the data run without a graph, with a warning.
- **ONNX Runtime with the CUDA execution provider:** works when every node
  runs on the CUDA execution provider and the output shapes follow from the
  input shapes. Other models run without a graph, with a warning: detectors
  with NMS (MMDeploy's NMS operators run on the CPU, and the number of boxes
  depends on the image), and models in which ONNX Runtime places some nodes on
  the CPU (of the models below: DeiT-S, and the FP16 models of MobileNetV3-L
  and RTMPose-m).
- Each captured shape keeps its own input and output buffers on the GPU
  (a few MB for the models below).

Latency per image in ms at batch 1 with `tools/profiler.py` (median of 3
runs of 200 iterations) on an RTX 3090 with an i9-10850K, TensorRT 11.5 and
ONNX Runtime 1.32; the speed-up is in brackets:

| Model           | TensorRT FP32 | with graphs  | TensorRT FP16 | with graphs | ONNX Runtime CUDA FP32 | with graphs      |
| --------------- | ------------- | ------------ | ------------- | ----------- | ---------------------- | ---------------- |
| ResNet-50       | 1.77          | 1.63 (1.1x)  | 0.85          | 0.64 (1.3x) | 2.95                   | 1.53 (1.9x)      |
| Swin-T          | 2.38          | 1.81 (1.3x)  | 1.72          | 0.90 (1.9x) | 7.28                   | 2.47 (2.9x)      |
| ConvNeXt-T      | 1.86          | 1.50 (1.2x)  | 1.84          | 0.87 (2.1x) | 4.46                   | 1.93 (2.3x)      |
| EfficientNet-B0 | 2.00          | 0.85 (2.4x)  | 1.65          | 0.62 (2.7x) | 3.99                   | 1.09 (3.7x)      |
| MobileNetV3-L   | 2.20          | 0.62 (3.5x)  | 1.18          | 0.44 (2.7x) | 3.13                   | 0.81 (3.9x)      |
| DeiT-S          | 1.97          | 1.72 (1.1x)  | 1.23          | 0.96 (1.3x) | 4.03                   | 4.18 (no graph)  |
| Faster R-CNN    | 18.41         | 17.90 (1.0x) | 8.82          | 8.21 (1.1x) | 44.07                  | 44.44 (no graph) |
| YOLOX-S         | 6.38          | 5.94 (1.1x)  | 4.46          | 3.52 (1.3x) | 25.26                  | 25.00 (no graph) |
| RTMDet-s        | 7.57          | 7.05 (1.1x)  | 6.03          | 4.83 (1.2x) | 46.73                  | 47.36 (no graph) |
| HRNet-W32       | 5.84          | 5.08 (1.1x)  | 4.62          | 2.17 (2.1x) | 17.64                  | 5.70 (3.1x)      |
| RTMPose-m       | 3.04          | 2.24 (1.4x)  | 1.59          | 0.75 (2.1x) | 4.08                   | 1.61 (2.5x)      |

The gain is largest for small models and FP16, where the GPU work per call
is short. At batch 8 it is smaller (TensorRT FP16 per image: ResNet-50 0.21
to 0.19 ms, EfficientNet-B0 0.21 to 0.14 ms). The graphs add 10 to 30 MB of
GPU memory per shape. `tools/test.py` gave the same metrics with and without graphs for 9
models (the models above except Faster R-CNN and YOLOX-S) with TensorRT FP32
and FP16 and ONNX Runtime CUDA FP32 and FP16, except one: ConvNeXt-T FP16 on
ONNX Runtime classified one image of 3925 differently. Two ONNX Runtime
sessions without graphs differ as much (cuDNN picks its algorithms for each
session), so this is not caused by the graph.

## TensorRT timing cache

Most of a TensorRT engine build is timing candidate kernels. A timing cache
file stores the timings, and the next build with the same file reads them
instead of measuring again:

```python
_base_ = ['./classification_tensorrt-fp16_dynamic-224x224-224x224.py']
backend_config = dict(common_config=dict(timing_cache='trt_timing.cache'))
```

The file is created by the first build and updated by each build. A rebuild
with the cache picks the same kernels, so the engine runs the same. The
cache belongs to one GPU model and TensorRT version; TensorRT refuses a
cache from another one, and the timings are then measured again. Engine
builds on an RTX 3090 with TensorRT 11.5, FP16:

| Model         | First build | Rebuild with the cache |
| ------------- | ----------- | ---------------------- |
| ResNet-50     | 20 s        | 4 s                    |
| MobileNetV3-L | 54 s        | 5 s                    |
| Swin-T        | 66 s        | 8 s                    |
| RTMDet-s      | 88 s        | 10 s                   |
| RTMPose-m     | 59 s        | 6 s                    |

## Tried, not adopted

- TensorRT builder optimization level 5 (the default is 3): builds took 3.5 to
  4.5 times longer and the engines were not faster.
- Running TensorRT on a separate CUDA stream: no faster than the current
  stream.
- ONNX Runtime CPU session options (5, 10 or 20 intra-op threads, the
  parallel execution mode, no thread spinning, memory pattern or arena off):
  none was faster for every model. 20 threads made ResNet-50 13 % faster and
  Swin-T 29 % slower; 5 threads made MobileNetV3-L 22 % faster and RTMDet-s
  12 % slower; turning spinning off made all models slower. ONNX Runtime's
  default (one thread per physical core) stays. The outputs were the same with
  every option.

## Which options to use

| Your situation                                       | Use                                                                                          |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Outputs must match `modernize-2026`                  | Any option on this page; none changes the outputs.                                           |
| TensorRT, small or medium models, batch 1            | `cuda_graph=True`                                                                            |
| ONNX Runtime on the GPU, classifiers and pose models | `cuda_graph=True`                                                                            |
| You rebuild engines often (several configs, CI)      | `common_config=dict(timing_cache=...)`                                                       |
| Faster still, with a small loss of accuracy          | FP16 deploy configs (see [Which precision to use](../get_started.md#which-precision-to-use)) |
