#!/usr/bin/env bash
# Install the dependencies of MMDeploy's CPU tests on the modernize-2026 stack.
#
# Upstream MMEngine, MMCV, MMPretrain, MMDetection, MMPose and xtcocotools have
# no releases for Python 3.13+, NumPy 2 and PyTorch 2.10+, so they are
# installed from the forks' branches. PyTorch and torchvision must already be
# installed. MMCV compiles only its CPU operators when CUDA is not visible.
#
#   FORK=https://github.com/<user> BRANCH=modernize-2026 bash install_deps.sh
set -euxo pipefail
FORK=${FORK:-https://github.com/yiluzhou}
BRANCH=${BRANCH:-modernize-2026}

python -m pip install -U pip setuptools wheel ninja cmake numpy packaging \
    cython opencv-python-headless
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
