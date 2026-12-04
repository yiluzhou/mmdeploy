# Get Started

MMDeploy provides useful tools for deploying OpenMMLab models to various platforms and devices.

With the help of them, you can not only do model deployment using our pre-defined pipelines but also customize your own deployment pipeline.

## Python 3.13+ and PyTorch 2.10+ (modernize-2026 branch)

The `modernize-2026` branch runs on Python 3.13 and 3.14, PyTorch 2.10 to
2.15, CUDA 13, NumPy 2, ONNX 1.23, ONNX Runtime 1.32 and TensorRT 11.5. The
released MMEngine, MMCV, MMPretrain, MMDetection and MMPose packages do not
support this stack, so they are installed from their `modernize-2026`
branches. The sections further down describe the older stack and do not apply
to this branch.

**This is the `optimize-2026` branch**: `modernize-2026` plus opt-in options
for faster inference with the Python backend wrappers and shorter TensorRT
engine builds, described in [Faster inference](02-how-to-run/faster_inference.md).
Without these options it gives the same results as `modernize-2026`. The
steps below install this branch of MMDeploy; MMEngine, MMCV and the
codebases still come from their `modernize-2026` branches.

Tested combinations (Linux):

| Python | PyTorch | CUDA       | ONNX Runtime       | TensorRT  | Where                     |
| ------ | ------- | ---------- | ------------------ | --------- | ------------------------- |
| 3.13   | 2.15.0  | 13.4       | 1.32.0 (CPU, CUDA) | 11.5.0.63 | RTX 3090                  |
| 3.13   | 2.15.0  | none (CPU) | 1.32.0 (CPU)       |           | i9-10850K, no GPU visible |
| 3.13   | 2.10.0  | none (CPU) | 1.32.0 (CPU)       |           | GitHub Actions            |
| 3.14   | 2.15.0  | none (CPU) | 1.32.0 (CPU)       |           | GitHub Actions            |

Supported on this branch:

- **Codebases:** MMPretrain, MMDetection and MMPose.
- **Backends:** ONNX Runtime on the CPU and with the CUDA execution
  provider, and TensorRT 11.5 on NVIDIA GPUs, each with MMDeploy's custom
  operators, in the model converter (`tools/deploy.py`, `tools/test.py`,
  `tools/profiler.py`) and in the SDK (C, C++ and Python APIs, `cpu` and
  `cuda` devices).
- **Precisions:** FP32 (the default), and opt-in FP16 and INT8 deploy
  configs for both backends; see
  [Which precision to use](#which-precision-to-use).

Not covered: the other codebases (MMSegmentation, MMOCR, MMagic, MMRotate,
MMAction2, MMDetection3D) and the other backends (ncnn, OpenVINO, PPLNN,
TorchScript, TVM, Core ML, RKNN, SNPE, Ascend, VACC). Their code is still
there, but they were not ported or tested; their tests skip when the package
is not installed.

Checked against MMDeploy 1.3.1 on Python 3.9, PyTorch 2.0, ONNX Runtime
1.15 and TensorRT 8.6:

- **Unit tests** (`tests/`, on the GPU machine): 333 passed, none failed.
  The 13 tests that fail in 1.3.1 on its own stack pass (modulated
  deformable convolution on ONNX Runtime, rotated NMS on TensorRT,
  `keep_top_k` of the NMS, scaled dot-product attention). The
  custom operator tests also pass with FP16 TensorRT engines.
- **Conversion** of 16 models (ResNet-50, Swin-T, ConvNeXt-T,
  EfficientNet-B0, MobileNetV3-L, DeiT-S, Faster R-CNN, Mask R-CNN,
  RetinaNet, YOLOX-S, RTMDet-s, RTMDet-m person, HRNet-W32, ViTPose-B,
  RTMPose-m, RTMO-s) with `tools/deploy.py` to ONNX Runtime (CPU and CUDA)
  and TensorRT, FP32, FP16 and INT8: all convert, and the FP32 outputs agree
  with PyTorch (classifier scores within 1.3e-3, the same boxes, keypoints
  within 1e-4 px). The R-CNN boxes move by up to 1.1 px (Faster R-CNN) and
  3.9 px (Mask R-CNN) on every backend, as with 1.3.1.
- **Accuracy** with `tools/test.py` (table below): FP32 gives the accuracy
  of 1.3.1 on every backend (within 0.03 points), and of PyTorch within
  0.05 points (RTMDet-s 0.1 box AP lower, as with 1.3.1). TensorRT FP16 is within 0.1
  points of FP32; with 1.3.1 it dropped ConvNeXt-T to 20.8 % and Swin-T to
  81.8 % (the variance of their normalization overflowed in FP16).
- **SDK**: the C, C++ and Python demos (classification, detection,
  instance segmentation, pose estimation, detection + pose, pose tracking)
  run on `cpu` with ONNX Runtime and on `cuda` with TensorRT and ONNX
  Runtime. Its accuracy is that of the Python backend wrappers
  (`tools/test.py`, TensorRT FP16; Python / SDK): COCO keypoint AP with
  ground-truth boxes RTMPose-m 77.30 / 77.30, HRNet-W32 75.80 / 75.83,
  ViTPose-B 77.38 / 77.37; Imagenette top-1 ResNet-50 86.04 / 86.06 %,
  EfficientNet-B0 85.76 / 85.76 %. Single keypoints can differ by a pixel or
  more where the heatmap has two nearly equal peaks: the SDK crops with the
  `warpAffine` of its own OpenCV build (ppl.cv on `cuda`), whose pixels differ
  slightly from OpenCV 5's in Python.
- **SDK limits**: the SDK has no Pillow resize, so for models whose test
  pipeline resizes with `backend='pillow'` its input differs a little from
  MMPretrain's (Imagenette top-1, Python / SDK: MobileNetV3-L 88.23 / 89.53 %,
  DeiT-S 87.54 / 87.11 %). Bottom-up pose models (RTMO, YOLOX-Pose:
  `BottomupResize`) are not supported by the SDK; creating such a model fails
  with an error (C API status, Python `RuntimeError`, C++ exception).
- **CPU only**: in an environment with CPU PyTorch, the `onnxruntime` CPU
  wheel and the SDK built for the `cpu` device, with no GPU visible: the unit
  tests pass (245 passed, none failed; the GPU tests skip), the 16 models
  convert to ONNX Runtime FP32, FP16 and INT8, all 54 ONNX files pass
  `onnx.checker` and shape inference and load in ONNX Runtime with its
  default optimizations, the SDK demos run, and the accuracy of all 33
  model and precision pairs is the same as on the GPU machine.

There are four ways to set it up; pick one:

- [Conda](#conda): an environment managed by Conda, which can also provide
  the CUDA toolkit.
- [uv](#uv): a virtual environment managed by
  [uv](https://docs.astral.sh/uv/); needs a CUDA toolkit on the system.
- [CPU only](#cpu-only): no GPU, CUDA or NVIDIA driver; ONNX Runtime on the
  CPU.
- [Docker](#docker): an image with everything built in, for the GPU or the
  CPU.

### Before you start

- **Operating system:** Linux x86-64, or Windows through WSL2. The steps
  were tested on Ubuntu 24.04 under WSL2.

- **GPU and driver** (not for the CPU-only setup): an NVIDIA GPU of compute
  capability 7.5 or newer (Turing, RTX 20 series, and later; CUDA 13 and
  TensorRT 11 no longer support older GPUs) and an NVIDIA driver for CUDA 13
  (release 580 or newer). Check with
  `nvidia-smi --query-gpu=name,compute_cap --format=csv`. Under WSL2, install
  the driver on Windows only.

- **Tools:** `git`, a C++ compiler, CMake, Ninja, `wget`, `unzip` and `zstd`,
  and the OpenCV C++ library for the SDK. On Ubuntu:

  ```shell
  sudo apt install build-essential cmake ninja-build git wget unzip zstd libopencv-dev
  ```

  The Conda setup below can take OpenCV and the compilers from Conda
  instead. Building MMCV's CUDA operators, MMDeploy's TensorRT operators and
  ppl.cv takes 15 to 40 minutes.

`TORCH_CUDA_ARCH_LIST` sets the GPU architectures MMCV compiles for, and
`CMAKE_CUDA_ARCHITECTURES` (the same numbers without the dot) the ones of
MMDeploy's TensorRT operators. Use your GPU's compute capability, for example
`7.5` (RTX 20 series, T4), `8.0` (A100), `8.6` (RTX 30 series), `8.9` (RTX 40
series, L4), `9.0` (H100) or `12.0` (RTX 50 series).

### Conda

```shell
conda create --name mmdeploy python=3.13 -y
conda activate mmdeploy

# a CUDA 13 toolkit (nvcc, cuBLAS) and the OpenCV C++ library
conda install -y -c conda-forge --override-channels cuda-toolkit=13.4 libopencv
export CUDA_HOME=$CONDA_PREFIX

pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

git clone -b optimize-2026 --recursive https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy

# MMEngine, MMCV (with CUDA operators), MMPretrain, MMDetection and MMPose
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8                    # parallel compile jobs; lower it if memory runs out
FORCE_CUDA=1 bash tools/scripts/install_openmmlab.sh

# ONNX Runtime and TensorRT (Python), and the FP16/INT8 converters
pip install onnx==1.23.2 onnxruntime-gpu==1.32.0 onnxconverter-common==1.16.0 \
    tensorrt-cu13==11.5.0.63 h5py
```

The PyTorch check should print `2.15.0+cu134 13.4 True`. `--override-channels`
keeps Conda from mixing packages of its `defaults` channel into the
environment. Depending on the solve, Conda's OpenCV also installs OpenCV's
Python module as a Conda package; `install_openmmlab.sh` then uses it instead
of installing `opencv-python-headless` with pip, which cannot replace a Conda
package (`uninstall-no-record-file`). To use a CUDA
toolkit installed on the system instead of Conda's, leave `cuda-toolkit` out
of the `conda install` line, set `CUDA_HOME` to it (for example
`/usr/local/cuda-13.4`) and add `$CUDA_HOME/bin` to `PATH`. The toolkit's
major version must be 13.

Then [build the custom operators and the SDK](#build-the-custom-operators-and-the-sdk).

### uv

With a CUDA 13 toolkit and the tools of [Before you start](#before-you-start)
installed on the system:

```shell
export CUDA_HOME=/usr/local/cuda-13.4   # or wherever your toolkit is
export PATH=$CUDA_HOME/bin:$PATH

git clone -b optimize-2026 --recursive https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy
uv venv --python 3.13
source .venv/bin/activate
uv pip install pip   # install_openmmlab.sh calls python -m pip

uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8
FORCE_CUDA=1 bash tools/scripts/install_openmmlab.sh
uv pip install onnx==1.23.2 onnxruntime-gpu==1.32.0 onnxconverter-common==1.16.0 \
    tensorrt-cu13==11.5.0.63 h5py
```

Then [build the custom operators and the SDK](#build-the-custom-operators-and-the-sdk).

### Build the custom operators and the SDK

MMDeploy's custom operators for ONNX Runtime and TensorRT, and the SDK, are
built against the C/C++ packages of the backends.
`tools/scripts/get_backend_sdks.sh` gets them into `backend_sdks/` and prints
the variables to set:

| Part      | What                                                                                                                                                               |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ort-cpu` | ONNX Runtime 1.32.0 C/C++ package for the CPU (the official NuGet package; GitHub no longer has release archives).                                                 |
| `ort-gpu` | The same with the CUDA and TensorRT execution providers.                                                                                                           |
| `trt`     | The headers of NVIDIA's TensorRT 11.5 tar package (a 3.7 GB download, of which only the headers are kept) and links to the libraries of the `tensorrt-cu13` wheel. |
| `cudnn`   | Links to cuDNN 9 from the `nvidia-cudnn-cu13` wheel that PyTorch installs.                                                                                         |
| `pplcv`   | Builds ppl.cv 0.7.1, the SDK's CUDA image operations, patched for CUDA 13. `PPLCV_CUDA_ARCHS="86"` builds for one GPU.                                             |

Downloads are checked against their SHA256 sums. If you have the TensorRT
tar package already, pass `TRT_TARBALL=/path/to/TensorRT-11.5.0.63-...tar.zst`;
with the headers installed from NVIDIA's apt repository
(`libnvinfer-headers-dev` and `libnvinfer-headers-plugin-dev` 11.5.0.63),
pass `TRT_INCLUDE=/usr/include/x86_64-linux-gnu` instead.

```shell
PPLCV_CUDA_ARCHS="86" bash tools/scripts/get_backend_sdks.sh ort-gpu trt cudnn pplcv
# copy the printed export lines into your shell (and ~/.bashrc), for example
export ONNXRUNTIME_DIR=$PWD/backend_sdks/onnxruntime-linux-x64-gpu-1.32.0
export LD_LIBRARY_PATH=$ONNXRUNTIME_DIR/lib:$LD_LIBRARY_PATH
export TENSORRT_DIR=$PWD/backend_sdks/TensorRT-11.5.0.63
export LD_LIBRARY_PATH=$TENSORRT_DIR/lib:$LD_LIBRARY_PATH
export CUDNN_DIR=$PWD/backend_sdks/cudnn
export LD_LIBRARY_PATH=$CUDNN_DIR/lib:$LD_LIBRARY_PATH
export PPLCV_DIR=$PWD/backend_sdks/ppl.cv-0.7.1

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DMMDEPLOY_TARGET_DEVICES="cpu;cuda" -DMMDEPLOY_TARGET_BACKENDS="ort;trt" \
    -DONNXRUNTIME_DIR=$ONNXRUNTIME_DIR -DTENSORRT_DIR=$TENSORRT_DIR \
    -DCUDNN_DIR=$CUDNN_DIR -Dpplcv_DIR=$PPLCV_DIR/lib/cmake/ppl \
    -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
    -DMMDEPLOY_BUILD_EXAMPLES=ON -DMMDEPLOY_CODEBASES="mmcls;mmdet;mmpose" \
    -DPython_EXECUTABLE=$(which python)
cmake --build build -j 8
cmake --install build
pip install --no-build-isolation -e .     # uv: uv pip install --no-build-isolation -e .

# the SDK's Python API (mmdeploy_runtime) and libraries
export PYTHONPATH=$PWD/build/lib:$PYTHONPATH
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
```

`cmake --install` puts the custom operator libraries into `mmdeploy/lib`,
where the Python package finds them. Without `-DMMDEPLOY_BUILD_SDK=ON` and
the options after it, only the custom operators are built, and OpenCV and
ppl.cv are not needed. Then [check the installation](#check-the-installation).

### CPU only

No GPU, CUDA toolkit or NVIDIA driver is needed; models run with ONNX Runtime
on the CPU. With the tools of [Before you start](#before-you-start) (Conda
can provide OpenCV: `conda install -c conda-forge --override-channels libopencv`):

```shell
conda create --name mmdeploy-cpu python=3.13 -y   # or: uv venv --python 3.13
conda activate mmdeploy-cpu

pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

git clone -b optimize-2026 --recursive https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy
export MAX_JOBS=8
bash tools/scripts/install_openmmlab.sh     # MMCV with its CPU operators
pip install onnx==1.23.2 onnxruntime==1.32.0 onnxconverter-common==1.16.0 h5py

bash tools/scripts/get_backend_sdks.sh ort-cpu
export ONNXRUNTIME_DIR=$PWD/backend_sdks/onnxruntime-linux-x64-1.32.0
export LD_LIBRARY_PATH=$ONNXRUNTIME_DIR/lib:$LD_LIBRARY_PATH

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DMMDEPLOY_TARGET_DEVICES=cpu -DMMDEPLOY_TARGET_BACKENDS=ort \
    -DONNXRUNTIME_DIR=$ONNXRUNTIME_DIR \
    -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
    -DMMDEPLOY_BUILD_EXAMPLES=ON -DMMDEPLOY_CODEBASES="mmcls;mmdet;mmpose" \
    -DPython_EXECUTABLE=$(which python)
cmake --build build -j 8
cmake --install build
pip install --no-build-isolation -e .
export PYTHONPATH=$PWD/build/lib:$PYTHONPATH
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
```

Check it with the CPU commands of [Check the installation](#check-the-installation).

### Docker

Only Docker (and, for the GPU image, the NVIDIA driver and the NVIDIA
Container Toolkit) is needed on the host. Both images build the branches from
GitHub inside the image, not your local files; rebuild with `--no-cache` to
pick up new commits.

**1. Docker with GPU access** (GPU image only). Install Docker Engine
([guide](https://docs.docker.com/engine/install/)) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
then check that containers see the GPU:

```shell
docker run --rm --gpus all ubuntu nvidia-smi -L
```

Docker Desktop for Windows supports GPUs through WSL2 without the toolkit.

**2. Build an image.** [docker/GPU/Dockerfile](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docker/GPU/Dockerfile)
starts from the official PyTorch image (PyTorch 2.15.0, CUDA 13.4, cuDNN 9,
Python 3.12) and adds ONNX Runtime GPU 1.32 and TensorRT 11.5;
[docker/CPU/Dockerfile](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docker/CPU/Dockerfile)
starts from `python:3.13-bookworm` with CPU PyTorch and ONNX Runtime 1.32.
Each builds MMCV, MMDeploy's custom operators and the SDK (C++ and Python):

```shell
git clone -b optimize-2026 https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy
docker build -t mmdeploy:gpu --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/GPU/
docker build -t mmdeploy:cpu docker/CPU/
```

| Build argument           | Default                             | Image | Meaning                                                                                            |
| ------------------------ | ----------------------------------- | ----- | -------------------------------------------------------------------------------------------------- |
| `TORCH_CUDA_ARCH_LIST`   | `7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX` | GPU   | GPUs to compile MMCV, the TensorRT operators and ppl.cv for. One value builds much faster.         |
| `PYTORCH`, `CUDA`        | `2.15.0`, `13.4`                    | GPU   | Base image `pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn9-devel`, for example `2.10.0` and `13.0`. |
| `PYTHON`                 | `3.13`                              | CPU   | Base image `python:${PYTHON}-bookworm`.                                                            |
| `PYTORCH`, `TORCHVISION` | `2.15.0`, `0.29.2`                  | CPU   | CPU PyTorch and torchvision versions.                                                              |
| `FORK`                   | `https://github.com/yiluzhou`       | both  | Where the repositories are cloned from.                                                            |
| `BRANCH`                 | `modernize-2026`                    | both  | Branch of MMEngine, MMCV, MMPretrain, MMDetection and MMPose.                                      |
| `MMDEPLOY_BRANCH`        | `optimize-2026`                     | both  | Branch of MMDeploy.                                                                                |
| `MAX_JOBS`               | `8`                                 | both  | Parallel compile jobs.                                                                             |

**3. Run a container**, with a folder for the converted models and the
checkpoint cache:

```shell
docker run --gpus all -it \
    -v $PWD/work_dirs:/mmdeploy/work_dirs \
    -v $HOME/.cache/torch:/root/.cache/torch \
    mmdeploy:gpu
docker run -it -v $PWD/work_dirs:/mmdeploy/work_dirs mmdeploy:cpu   # CPU
```

The container opens a shell in `/mmdeploy`, where you run the
[check below](#check-the-installation). TensorRT engines are built for the
GPU they are built on: build them in the container on the machine that runs
them. Files written from the container belong to `root`;
`sudo chown -R $USER work_dirs` takes them over.

### Check the installation

Convert Faster R-CNN to ONNX Runtime and run it on the CPU, with the model
converter and with the SDK:

```shell
MMDET=$(python -c "import mmdet, os; print(os.path.dirname(mmdet.__file__))")/.mim
wget -P checkpoints https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth

python tools/deploy.py configs/mmdet/detection/detection_onnxruntime_dynamic.py \
    $MMDET/configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py \
    checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
    demo/resources/det.jpg --work-dir work_dirs/faster-rcnn-ort --device cpu --dump-info

python demo/python/object_detection.py cpu work_dirs/faster-rcnn-ort demo/resources/det.jpg
```

`tools/deploy.py` writes `end2end.onnx`, the SDK files and
`output_onnxruntime.jpg` and `output_pytorch.jpg`, which should show the same
boxes. The SDK demo writes `output_detection.png`. On a GPU, also convert to
TensorRT FP16 and run it with the SDK:

```shell
python tools/deploy.py configs/mmdet/detection/detection_tensorrt-fp16_dynamic-320x320-1344x1344.py \
    $MMDET/configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py \
    checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
    demo/resources/det.jpg --work-dir work_dirs/faster-rcnn-trt --device cuda --dump-info

python demo/python/object_detection.py cuda work_dirs/faster-rcnn-trt demo/resources/det.jpg
```

The C++ demos are in `build/bin` (for example
`build/bin/object_detection cuda work_dirs/faster-rcnn-trt demo/resources/det.jpg`).
Evaluate a converted model on a dataset with `tools/test.py` as described in
[Evaluate Model](#evaluate-model).

### Which precision to use

FP32 is the default and gives the same results as PyTorch (within float
rounding). FP16 and INT8 are opt-in, through their deploy configs:

Accuracy / latency of each precision. Accuracy with `tools/test.py`: top-1 %
on the 3925 Imagenette validation images for the classifiers, box AP for
RTMDet-s and keypoint AP for the pose models on COCO val2017. Latency per
image with `tools/profiler.py` at batch 1, median of 3 runs of 200
iterations. On the CPU, ONNX Runtime on an i9-10850K (10 cores, AVX2, no
VNNI):

| Model           | FP32           | FP16           | INT8 static    | INT8 dynamic   |
| --------------- | -------------- | -------------- | -------------- | -------------- |
| ResNet-50       | 86.1 / 16.3 ms | 86.1 / 16.2 ms | 86.0 / 9.34 ms | 86.1 / 15.8 ms |
| Swin-T          | 86.9 / 29.7 ms | 86.9 / 32.4 ms | 87.1 / 30.8 ms | 86.6 / 24.0 ms |
| ConvNeXt-T      | 89.1 / 24.5 ms | 89.1 / 26.8 ms | 89.1 / 21.7 ms | 89.0 / 18.7 ms |
| EfficientNet-B0 | 85.7 / 8.42 ms | 85.7 / 8.71 ms | 64.6 / 9.25 ms | 85.8 / 8.07 ms |
| MobileNetV3-L   | 88.2 / 2.99 ms | 88.1 / 3.00 ms | 87.8 / 3.83 ms | 88.3 / 2.63 ms |
| DeiT-S          | 87.4 / 22.2 ms | 87.5 / 23.5 ms | 87.2 / 20.1 ms | 87.2 / 16.5 ms |
| RTMDet-s        | 44.6 / 99.4 ms | 44.7 / 99.6 ms | 0.0 / 102.1 ms |                |
| HRNet-W32       | 75.8 / 29.8 ms | 75.8 / 29.4 ms | 75.3 / 21.2 ms |                |
| RTMPose-m       | 77.3 / 9.26 ms | 77.3 / 9.31 ms | 72.3 / 10.4 ms |                |

On the GPU, an RTX 3090:

| Model           | ORT CUDA FP32  | ORT CUDA FP16  | TensorRT FP32  | TensorRT FP16  | TensorRT INT8  |
| --------------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| ResNet-50       | 86.1 / 2.95 ms | 86.1 / 2.87 ms | 86.1 / 1.77 ms | 86.1 / 0.85 ms | 85.2 / 1.05 ms |
| Swin-T          | 86.9 / 7.28 ms | 86.9 / 10.7 ms | 86.9 / 2.38 ms | 86.8 / 1.72 ms |                |
| ConvNeXt-T      | 89.1 / 4.46 ms | 89.1 / 6.09 ms | 89.1 / 1.86 ms | 89.1 / 1.84 ms |                |
| EfficientNet-B0 | 85.7 / 3.99 ms | 85.7 / 3.82 ms | 85.7 / 2.00 ms | 85.7 / 1.65 ms |                |
| MobileNetV3-L   | 88.2 / 3.13 ms | 88.1 / 3.47 ms | 88.2 / 2.20 ms | 88.1 / 1.18 ms |                |
| DeiT-S          | 87.5 / 4.03 ms | 87.5 / 7.18 ms | 87.4 / 1.97 ms | 87.5 / 1.23 ms |                |
| RTMDet-s        | 44.7 / 46.7 ms | 44.7 / 46.6 ms | 44.6 / 7.57 ms | 44.6 / 6.03 ms |                |
| HRNet-W32       | 75.8 / 17.6 ms | 75.8 / 21.4 ms | 75.8 / 5.84 ms | 75.9 / 4.62 ms |                |
| RTMPose-m       | 77.3 / 4.08 ms | 77.3 / 4.24 ms | 77.3 / 3.04 ms | 77.3 / 1.59 ms |                |

In PyTorch the classifiers have the same accuracy as ONNX Runtime FP32. The
PyTorch pose results are higher (HRNet-W32 77.1, RTMPose-m 77.8) because
their configs average the predictions of the image and its flip, which the
exported models do not do; without the flip, PyTorch gives 75.7 and 77.3.

| Your situation                                   | Use                                                                                                            |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| Results must match PyTorch                       | FP32 (the default deploy configs)                                                                              |
| CPU, CNNs such as ResNet and HRNet               | INT8 static: 1.4 to 1.7 times faster, at most 0.5 points lower                                                 |
| CPU, transformers and ConvNeXt (Swin, DeiT, ViT) | INT8 dynamic: 1.2 to 1.35 times faster, at most 0.3 points lower                                               |
| CPU, smaller model file                          | FP16: half the size, the same accuracy, up to 10 % slower                                                      |
| NVIDIA GPU                                       | TensorRT FP16: within 0.1 points of FP32, the fastest for most models                                          |
| EfficientNet, MobileNet, RTMDet, RTMPose, RTMO   | Not static INT8: MobileNet gets slower, EfficientNet and the CSPNeXt models lose much or all of their accuracy |

- **ONNX Runtime FP16** (`*_onnxruntime-fp16_*`): weights and compute in
  FP16, inputs and outputs in FP32, MMDeploy's custom operators and the
  variance of normalization layers in FP32. Half the model size, about the speed
  of FP32 on x86 CPUs (ONNX Runtime computes most ops in FP32 there). On the
  CUDA execution provider it is not faster than FP32 for most of these models
  at batch 1; for FP16 speed on the GPU use TensorRT.
- **ONNX Runtime INT8, static** (`*_onnxruntime-int8_*`): QDQ format,
  activation ranges calibrated on 256 images of the model config's
  validation dataset (or `--calib-dataset-cfg`); Conv, ConvTranspose,
  MatMul and Gemm are quantized, the other ops stay FP32. A quarter of the
  model size.
- **ONNX Runtime INT8, dynamic** (`*_onnxruntime-int8-dynquant_*`): INT8
  weights of MatMul and Gemm, activations quantized at run time; no
  calibration data needed. For transformer classifiers (ViT, DeiT, Swin).
- **TensorRT FP16 and INT8** (`*_tensorrt-fp16_*`, `*_tensorrt-int8_*`):
  TensorRT 11 builds only strongly typed networks, so MMDeploy writes the
  precision into the ONNX model before building: FP16 with the same rules as
  ONNX Runtime FP16, INT8 as Quantize/DequantizeLinear pairs calibrated on
  the same data as ONNX Runtime static INT8. Deploy configs are unchanged.

INT8 speed depends on the CPU: AVX-512 VNNI or AMX (Intel Ice Lake and
newer Xeons, AMD Zen 4 and newer) run INT8 much faster than AVX2. The numbers
above come from an i9-10850K (AVX2, no VNNI); the INT8 configs use 7-bit
weights (`reduce_range=True`), which this CPU needs for accuracy. The options
of the quantization and FP16 conversion are described in
[ONNX Runtime support](05-supported-backends/onnxruntime.md#fp16-and-int8).

## Introduction

In MMDeploy, the deployment pipeline can be illustrated by a sequential modules, i.e., Model Converter, MMDeploy Model and Inference SDK.

![deploy-pipeline](https://user-images.githubusercontent.com/4560679/172306700-31b4c922-2f04-42ed-a1d6-c360f2f3048c.png)

### Model Converter

Model Converter aims at converting training models from OpenMMLab into backend models that can be run on target devices.
It is able to transform PyTorch model into IR model, i.e., ONNX, TorchScript, as well as convert IR model to backend model. By combining them together, we can achieve one-click **end-to-end** model deployment.

### MMDeploy Model

MMDeploy Model is the result package exported by Model Converter.
Beside the backend models, it also includes the model meta info, which will be used by Inference SDK.

### Inference SDK

Inference SDK is developed by C/C++, wrapping the preprocessing, model forward and postprocessing modules in model inference.
It supports FFI such as C, C++, Python, C#, Java and so on.

## Prerequisites

In order to do an end-to-end model deployment, MMDeploy requires Python 3.6+ and PyTorch 1.8+.

**Step 0.** Download and install Miniconda from the [official website](https://docs.conda.io/en/latest/miniconda.html).

**Step 1.** Create a conda environment and activate it.

```shell
conda create --name mmdeploy python=3.8 -y
conda activate mmdeploy
```

**Step 2.** Install PyTorch following [official instructions](https://pytorch.org/get-started/locally/), e.g.

On GPU platforms:

```shell
conda install pytorch=={pytorch_version} torchvision=={torchvision_version} cudatoolkit={cudatoolkit_version} -c pytorch -c conda-forge
```

On CPU platforms:

```shell
conda install pytorch=={pytorch_version} torchvision=={torchvision_version} cpuonly -c pytorch
```

```{note}
On GPU platform, please ensure that {cudatoolkit_version} matches your host CUDA toolkit version. Otherwise, it probably brings in conflicts when deploying model with TensorRT.
```

## Installation

We recommend that users follow our best practices installing MMDeploy.

**Step 0.** Install [MMCV](https://github.com/open-mmlab/mmcv).

```shell
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0rc2"
```

**Step 1.** Install MMDeploy and inference engine

We recommend using MMDeploy precompiled package as our best practice. Currently, we support model converter and sdk inference pypi package, and the sdk c/cpp library is provided [here](https://github.com/open-mmlab/mmdeploy/releases). You can download them according to your target platform and device.

The supported platform and device matrix is presented as following:

<table>
<thead>
  <tr>
    <th>OS-Arch</th>
    <th>Device</th>
    <th>ONNX Runtime</th>
    <th>TensorRT</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td rowspan="2">Linux-x86_64</td>
    <td>CPU</td>
    <td>Y</td>
    <td>N/A</td>
  </tr>
  <tr>
    <td>CUDA</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
  <tr>
    <td rowspan="2">Windows-x86_64</td>
    <td>CPU</td>
    <td>Y</td>
    <td>N/A</td>
  </tr>
  <tr>
    <td>CUDA</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
</tbody>
</table>

**Note: if MMDeploy prebuilt package doesn't meet your target platforms or devices, please [build MMDeploy from source](01-how-to-build/build_from_source.md)**

Take the latest precompiled package as example, you can install it as follows:

<details open>
<summary><b>Linux-x86_64</b></summary>

```shell
# 1. install MMDeploy model converter
pip install mmdeploy==1.3.1

# 2. install MMDeploy sdk inference
# you can install one to install according whether you need gpu inference
# 2.1 support onnxruntime
pip install mmdeploy-runtime==1.3.1
# 2.2 support onnxruntime-gpu, tensorrt
pip install mmdeploy-runtime-gpu==1.3.1

# 3. install inference engine
# 3.1 install TensorRT
# !!! If you want to convert a tensorrt model or inference with tensorrt,
# download TensorRT-8.2.3.0 CUDA 11.x tar package from NVIDIA, and extract it to the current directory
pip install TensorRT-8.2.3.0/python/tensorrt-8.2.3.0-cp38-none-linux_x86_64.whl
pip install pycuda
export TENSORRT_DIR=$(pwd)/TensorRT-8.2.3.0
export LD_LIBRARY_PATH=${TENSORRT_DIR}/lib:$LD_LIBRARY_PATH
# !!! Moreover, download cuDNN 8.2.1 CUDA 11.x tar package from NVIDIA, and extract it to the current directory
export CUDNN_DIR=$(pwd)/cuda
export LD_LIBRARY_PATH=$CUDNN_DIR/lib64:$LD_LIBRARY_PATH

# 3.2 install ONNX Runtime
# you can install one to install according whether you need gpu inference
# 3.2.1 onnxruntime
wget https://github.com/microsoft/onnxruntime/releases/download/v1.8.1/onnxruntime-linux-x64-1.8.1.tgz
tar -zxvf onnxruntime-linux-x64-1.8.1.tgz
export ONNXRUNTIME_DIR=$(pwd)/onnxruntime-linux-x64-1.8.1
export LD_LIBRARY_PATH=$ONNXRUNTIME_DIR/lib:$LD_LIBRARY_PATH
# 3.2.2 onnxruntime-gpu
pip install onnxruntime-gpu==1.8.1
wget https://github.com/microsoft/onnxruntime/releases/download/v1.8.1/onnxruntime-linux-x64-gpu-1.8.1.tgz
tar -zxvf onnxruntime-linux-x64-gpu-1.8.1.tgz
export ONNXRUNTIME_DIR=$(pwd)/onnxruntime-linux-x64-gpu-1.8.1
export LD_LIBRARY_PATH=$ONNXRUNTIME_DIR/lib:$LD_LIBRARY_PATH
```

</details>

<details open>
<summary><b>Windows-x86_64</b></summary>
</details>

Please learn its prebuilt package from [this](02-how-to-run/prebuilt_package_windows.md) guide.

## Convert Model

After the installation, you can enjoy the model deployment journey starting from converting PyTorch model to backend model by running `tools/deploy.py`.

Based on the above settings, we provide an example to convert the Faster R-CNN in [MMDetection](https://github.com/open-mmlab/mmdetection) to TensorRT as below:

```shell
# clone mmdeploy to get the deployment config. `--recursive` is not necessary
git clone -b main https://github.com/open-mmlab/mmdeploy.git

# clone mmdetection repo. We have to use the config file to build PyTorch nn module
git clone -b 3.x https://github.com/open-mmlab/mmdetection.git
cd mmdetection
mim install -v -e .
cd ..

# download Faster R-CNN checkpoint
wget -P checkpoints https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth

# run the command to start model conversion
python mmdeploy/tools/deploy.py \
    mmdeploy/configs/mmdet/detection/detection_tensorrt_dynamic-320x320-1344x1344.py \
    mmdetection/configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py \
    checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
    mmdetection/demo/demo.jpg \
    --work-dir mmdeploy_model/faster-rcnn \
    --device cuda \
    --dump-info
```

The converted model and its meta info will be found in the path specified by `--work-dir`.
And they make up of MMDeploy Model that can be fed to MMDeploy SDK to do model inference.

For more details about model conversion, you can read [how_to_convert_model](02-how-to-run/convert_model.md). If you want to customize the conversion pipeline, you can edit the config file by following [this](02-how-to-run/write_config.md) tutorial.

```{tip}
You can convert the above model to onnx model and perform ONNX Runtime inference
just by changing 'detection_tensorrt_dynamic-320x320-1344x1344.py' to 'detection_onnxruntime_dynamic.py' and making '--device' as 'cpu'.
```

## Inference Model

After model conversion, we can perform inference not only by Model Converter but also by Inference SDK.

### Inference by Model Converter

Model Converter provides a unified API named as `inference_model` to do the job, making all inference backends API transparent to users.
Take the previous converted Faster R-CNN tensorrt model for example,

```python
from mmdeploy.apis import inference_model
result = inference_model(
  model_cfg='mmdetection/configs/faster_rcnn/faster_rcnn_r50_fpn_1x_coco.py',
  deploy_cfg='mmdeploy/configs/mmdet/detection/detection_tensorrt_dynamic-320x320-1344x1344.py',
  backend_files=['mmdeploy_model/faster-rcnn/end2end.engine'],
  img='mmdetection/demo/demo.jpg',
  device='cuda:0')
```

```{note}
'backend_files' in this API refers to backend engine file path, which MUST be put in a list, since some inference engines like OpenVINO and ncnn separate the network structure and its weights into two files.
```

### Inference by SDK

You can directly run MMDeploy demo programs in the precompiled package to get inference results.

```shell
wget https://github.com/open-mmlab/mmdeploy/releases/download/v1.3.1/mmdeploy-1.3.1-linux-x86_64-cuda11.8.tar.gz
tar xf mmdeploy-1.3.1-linux-x86_64-cuda11.8
cd mmdeploy-1.3.1-linux-x86_64-cuda11.8
# run python demo
python example/python/object_detection.py cuda ../mmdeploy_model/faster-rcnn ../mmdetection/demo/demo.jpg
# run C/C++ demo
# build the demo according to the README.md in the folder.
./bin/object_detection cuda ../mmdeploy_model/faster-rcnn ../mmdetection/demo/demo.jpg
```

```{note}
In the above command, the input model is SDK Model path. It is NOT engine file path but actually the path passed to --work-dir. It not only includes engine files but also meta information like 'deploy.json' and 'pipeline.json'.
```

In the next section, we will provide examples of deploying the converted Faster R-CNN model talked above with SDK different FFI (Foreign Function Interface).

#### Python API

```python
from mmdeploy_runtime import Detector
import cv2

img = cv2.imread('mmdetection/demo/demo.jpg')

# create a detector
detector = Detector(model_path='mmdeploy_models/faster-rcnn', device_name='cuda', device_id=0)
# run the inference
bboxes, labels, _ = detector(img)
# Filter the result according to threshold
indices = [i for i in range(len(bboxes))]
for index, bbox, label_id in zip(indices, bboxes, labels):
  [left, top, right, bottom], score = bbox[0:4].astype(int),  bbox[4]
  if score < 0.3:
      continue
  cv2.rectangle(img, (left, top), (right, bottom), (0, 255, 0))

cv2.imwrite('output_detection.png', img)
```

You can find more examples from [here](https://github.com/open-mmlab/mmdeploy/tree/main/demo/python).

#### C++ API

Using SDK C++ API should follow next pattern,

![image](https://user-images.githubusercontent.com/4560679/182554739-7fff57fc-5c84-44ed-b139-4749fae27404.png)

Now let's apply this procedure on the above Faster R-CNN model.

```C++
#include <cstdlib>
#include <opencv2/opencv.hpp>
#include "mmdeploy/detector.hpp"

int main() {
  const char* device_name = "cuda";
  int device_id = 0;
  std::string model_path = "mmdeploy_model/faster-rcnn";
  std::string image_path = "mmdetection/demo/demo.jpg";

  // 1. load model
  mmdeploy::Model model(model_path);
  // 2. create predictor
  mmdeploy::Detector detector(model, mmdeploy::Device{device_name, device_id});
  // 3. read image
  cv::Mat img = cv::imread(image_path);
  // 4. inference
  auto dets = detector.Apply(img);
  // 5. deal with the result. Here we choose to visualize it
  for (int i = 0; i < dets.size(); ++i) {
    const auto& box = dets[i].bbox;
    fprintf(stdout, "box %d, left=%.2f, top=%.2f, right=%.2f, bottom=%.2f, label=%d, score=%.4f\n",
            i, box.left, box.top, box.right, box.bottom, dets[i].label_id, dets[i].score);
    if (dets[i].score < 0.3) {
      continue;
    }
    cv::rectangle(img, cv::Point{(int)box.left, (int)box.top},
                  cv::Point{(int)box.right, (int)box.bottom}, cv::Scalar{0, 255, 0});
  }
  cv::imwrite("output_detection.png", img);
  return 0;
}
```

When you build this example, try to add MMDeploy package in your CMake project as following. Then pass `-DMMDeploy_DIR` to cmake, which indicates the path where `MMDeployConfig.cmake` locates. You can find it in the prebuilt package.

```Makefile
find_package(MMDeploy REQUIRED)
target_link_libraries(${name} PRIVATE mmdeploy ${OpenCV_LIBS})
```

For more SDK C++ API usages, please read these [samples](https://github.com/open-mmlab/mmdeploy/tree/main/demo/csrc/cpp).

For the rest C, C# and Java API usages, please read [C demos](https://github.com/open-mmlab/mmdeploy/tree/main/demo/csrc/c), [C# demos](https://github.com/open-mmlab/mmdeploy/tree/main/demo/csharp) and [Java demos](https://github.com/open-mmlab/mmdeploy/tree/main/demo/java) respectively.
We'll talk about them more in our next release.

#### Accelerate preprocessing（Experimental）

If you want to fuse preprocess for acceleration，please refer to this [doc](./02-how-to-run/fuse_transform.md)

## Evaluate Model

You can test the performance of deployed model using `tool/test.py`. For example,

```shell
python ${MMDEPLOY_DIR}/tools/test.py \
    ${MMDEPLOY_DIR}/configs/detection/detection_tensorrt_dynamic-320x320-1344x1344.py \
    ${MMDET_DIR}/configs/faster_rcnn/faster_rcnn_r50_fpn_1x_coco.py \
    --model ${BACKEND_MODEL_FILES} \
    --metrics ${METRICS} \
    --device cuda:0
```

```{note}
Regarding the --model option, it represents the converted engine files path when using Model Converter to do performance test. But when you try to test the metrics by Inference SDK, this option refers to the directory path of MMDeploy Model.
```

You can read [how to evaluate a model](02-how-to-run/profile_model.md) for more details.
