# MMDeploy (optimize-2026 branch) for the CPU only: Python 3.13, CPU
# PyTorch, MMCV with CPU operators, MMPretrain, MMDetection, MMPose, ONNX
# Runtime 1.32 with MMDeploy's custom operators, and the SDK (C++ and Python)
# for the cpu device. No GPU or NVIDIA driver is needed.
#
#   docker build -t mmdeploy:cpu docker/CPU/
#   docker run -it mmdeploy:cpu
#
# Everything is built from the branches on GitHub (FORK, BRANCH,
# MMDEPLOY_BRANCH), not from the local files; rebuild with --no-cache to pick
# up new commits.
ARG PYTHON="3.13"
FROM python:${PYTHON}-bookworm

ARG FORK=https://github.com/yiluzhou
# MMEngine, MMCV and the codebases come from BRANCH (MMDetection and
# xtcocotools have no optimize-2026 branch), MMDeploy from MMDEPLOY_BRANCH.
ARG BRANCH=modernize-2026
ARG MMDEPLOY_BRANCH=optimize-2026
ARG PYTORCH=2.15.0
ARG TORCHVISION=0.29.2
ARG MAX_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    MAX_JOBS=${MAX_JOBS}

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git libopencv-dev ninja-build \
        unzip wget \
    && rm -rf /var/lib/apt/lists/*

RUN pip install torch==${PYTORCH} torchvision==${TORCHVISION} \
        --index-url https://download.pytorch.org/whl/cpu

RUN git clone --depth 1 --recursive -b ${MMDEPLOY_BRANCH} ${FORK}/mmdeploy.git /mmdeploy
WORKDIR /mmdeploy

# MMEngine, MMCV (CPU operators), MMPretrain, MMDetection and MMPose
RUN FORK=${FORK} BRANCH=${BRANCH} bash tools/scripts/install_openmmlab.sh

RUN pip install onnx==1.23.2 onnxruntime==1.32.0 onnxconverter-common==1.16.0 h5py

ENV ONNXRUNTIME_DIR=/opt/backend_sdks/onnxruntime-linux-x64-1.32.0
ENV LD_LIBRARY_PATH=${ONNXRUNTIME_DIR}/lib
RUN PREFIX=/opt/backend_sdks bash tools/scripts/get_backend_sdks.sh ort-cpu

# Custom operators of ONNX Runtime, and the SDK
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DMMDEPLOY_TARGET_DEVICES=cpu -DMMDEPLOY_TARGET_BACKENDS=ort \
        -DONNXRUNTIME_DIR=${ONNXRUNTIME_DIR} \
        -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
        -DMMDEPLOY_BUILD_EXAMPLES=ON -DMMDEPLOY_CODEBASES="mmcls;mmdet;mmpose" \
        -DPython_EXECUTABLE="$(which python)" && \
    cmake --build build -j ${MAX_JOBS} && cmake --install build && \
    pip install --no-build-isolation -e .

# mmdeploy_runtime (the SDK's Python API) and the SDK libraries
ENV PYTHONPATH=/mmdeploy/build/lib \
    LD_LIBRARY_PATH=/mmdeploy/build/lib:${LD_LIBRARY_PATH}
