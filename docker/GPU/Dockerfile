# MMDeploy (optimize-2026 branch) for NVIDIA GPUs: Python, PyTorch, MMCV
# with CUDA operators, MMPretrain, MMDetection, MMPose, ONNX Runtime 1.32
# (CPU and CUDA) and TensorRT 11.5, the custom operators of both backends and
# the SDK (C++ and Python) for the cpu and cuda devices.
#
#   docker build -t mmdeploy:gpu --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/GPU/
#   docker run --gpus all -it mmdeploy:gpu
#
# Everything is built from the branches on GitHub (FORK, BRANCH,
# MMDEPLOY_BRANCH), not from the local files; rebuild with --no-cache to pick
# up new commits.
ARG PYTORCH="2.15.0"
ARG CUDA="13.4"
FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn9-devel

ARG FORK=https://github.com/yiluzhou
# MMEngine, MMCV and the codebases come from BRANCH (MMDetection and
# xtcocotools have no optimize-2026 branch), MMDeploy from MMDEPLOY_BRANCH.
ARG BRANCH=modernize-2026
ARG MMDEPLOY_BRANCH=optimize-2026
# GPUs to compile MMCV, the TensorRT operators and ppl.cv for. One value (your
# GPU's compute capability) builds much faster.
ARG TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX"
ARG MAX_JOBS=8
ARG TRT_VERSION=11.5.0.63
# CUDA suffix of the TensorRT header packages in NVIDIA's apt repository
ARG TRT_APT_CUDA=13.5

# The image's Python is the system Python 3.12 of Ubuntu 24.04
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS}

# libnvinfer-headers*-dev: the TensorRT headers only (the libraries come from
# the tensorrt-cu13 wheel)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git libopencv-dev ninja-build \
        unzip wget \
        libnvinfer-headers-dev=${TRT_VERSION}-1+cuda${TRT_APT_CUDA} \
        libnvinfer-headers-plugin-dev=${TRT_VERSION}-1+cuda${TRT_APT_CUDA} \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --recursive -b ${MMDEPLOY_BRANCH} ${FORK}/mmdeploy.git /mmdeploy
WORKDIR /mmdeploy

# MMEngine, MMCV (with CUDA operators), MMPretrain, MMDetection and MMPose
RUN FORK=${FORK} BRANCH=${BRANCH} bash tools/scripts/install_openmmlab.sh

RUN pip install onnx==1.23.2 onnxruntime-gpu==1.32.0 onnxconverter-common==1.16.0 \
        tensorrt-cu13==${TRT_VERSION} h5py

ENV ONNXRUNTIME_DIR=/opt/backend_sdks/onnxruntime-linux-x64-gpu-1.32.0 \
    TENSORRT_DIR=/opt/backend_sdks/TensorRT-${TRT_VERSION} \
    CUDNN_DIR=/opt/backend_sdks/cudnn \
    PPLCV_DIR=/opt/backend_sdks/ppl.cv-0.7.1
ENV LD_LIBRARY_PATH=${ONNXRUNTIME_DIR}/lib:${TENSORRT_DIR}/lib:${CUDNN_DIR}/lib:${LD_LIBRARY_PATH}

RUN export PPLCV_CUDA_ARCHS="$(echo "$TORCH_CUDA_ARCH_LIST" | sed 's/+PTX//g; s/\.//g')" && \
    PREFIX=/opt/backend_sdks TRT_INCLUDE=/usr/include/x86_64-linux-gnu \
        bash tools/scripts/get_backend_sdks.sh ort-gpu trt cudnn pplcv

# Custom operators of ONNX Runtime and TensorRT, and the SDK.
# The SDK calls the CUDA driver API, and the driver (libcuda.so.1) is only mounted when a
# container runs with --gpus, so the demos link against the toolkit's stub; the stub is
# visible to the linker only, never at run time.
RUN mkdir -p /tmp/cuda-stub && \
    ln -s /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cuda-stub/libcuda.so.1 && \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/tmp/cuda-stub" \
        -DCMAKE_CUDA_ARCHITECTURES="$(echo "$TORCH_CUDA_ARCH_LIST" | sed 's/+PTX//g; s/\.//g; s/ /;/g')" \
        -DMMDEPLOY_TARGET_DEVICES="cpu;cuda" -DMMDEPLOY_TARGET_BACKENDS="ort;trt" \
        -DONNXRUNTIME_DIR=${ONNXRUNTIME_DIR} -DTENSORRT_DIR=${TENSORRT_DIR} \
        -DCUDNN_DIR=${CUDNN_DIR} -Dpplcv_DIR=${PPLCV_DIR}/lib/cmake/ppl \
        -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
        -DMMDEPLOY_BUILD_EXAMPLES=ON -DMMDEPLOY_CODEBASES="mmcls;mmdet;mmpose" \
        -DPython_EXECUTABLE="$(which python)" && \
    cmake --build build -j ${MAX_JOBS} && cmake --install build && \
    pip install --no-build-isolation -e .

# mmdeploy_runtime (the SDK's Python API) and the SDK libraries
ENV PYTHONPATH=/mmdeploy/build/lib \
    LD_LIBRARY_PATH=/mmdeploy/build/lib:${LD_LIBRARY_PATH}
