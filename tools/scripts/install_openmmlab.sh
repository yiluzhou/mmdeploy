#!/usr/bin/env bash
# Install MMEngine, MMCV, MMPretrain, MMDetection and MMPose for MMDeploy on
# the modernize-2026 stack (Python 3.13+, NumPy 2, PyTorch 2.10+).
#
# Upstream MMEngine, MMCV, MMPretrain, MMDetection, MMPose and xtcocotools have
# no releases for this stack, so they are installed from the forks' branches.
# PyTorch and torchvision must already be installed. MMCV compiles its CUDA
# operators when FORCE_CUDA=1 or a GPU is visible (set TORCH_CUDA_ARCH_LIST
# and MAX_JOBS), and only its CPU operators otherwise.
#
#   [FORK=https://github.com/<user>] [BRANCH=modernize-2026] \
#       bash tools/scripts/install_openmmlab.sh
set -euxo pipefail
FORK=${FORK:-https://github.com/yiluzhou}
BRANCH=${BRANCH:-modernize-2026}

python -m pip install -U pip setuptools wheel ninja cmake numpy packaging \
    cython
# Any OpenCV Python module will do. Conda's OpenCV may already have installed
# one as a Conda package, which pip cannot replace (uninstall-no-record-file).
python -c "import cv2" 2>/dev/null || \
    python -m pip install opencv-python-headless
python -m pip install "mmengine @ git+${FORK}/mmengine.git@${BRANCH}"
python -m pip install --no-build-isolation -v \
    "mmcv @ git+${FORK}/mmcv.git@${BRANCH}"
python -m pip install "xtcocotools @ git+${FORK}/xtcocoapi.git@${BRANCH}"
# The codebases are installed without their pinned requirements; their
# runtime dependencies are listed below. Their setup.py imports torch.
python -m pip install --no-deps --no-build-isolation \
    "mmpretrain @ git+${FORK}/mmpretrain.git@${BRANCH}" \
    "mmdet @ git+${FORK}/mmdetection.git@${BRANCH}" \
    "mmpose @ git+${FORK}/mmpose.git@${BRANCH}"
python -m pip install einops mat4py modelindex rich pycocotools scipy shapely \
    six terminaltables tqdm json_tricks munkres matplotlib
