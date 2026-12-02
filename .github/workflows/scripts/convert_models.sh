#!/usr/bin/env bash
# Convert small MMPretrain, MMDetection and MMPose models to ONNX Runtime
# (FP32, FP16 and dynamic INT8) with tools/deploy.py and run them on the CPU.
# deploy.py exits with an error when the export, the conversion or the
# inference of the backend model fails.
#
#   WORK_DIR=/tmp/convert bash convert_models.sh
set -euxo pipefail
WORK_DIR=${WORK_DIR:-work_dirs/convert}
URL=https://download.openmmlab.com
mkdir -p "$WORK_DIR/checkpoints"

mim_dir() {
    python -c "import os, $1; print(os.path.join(os.path.dirname($1.__file__), '.mim'))"
}
PRETRAIN=$(mim_dir mmpretrain)
DET=$(mim_dir mmdet)
POSE=$(mim_dir mmpose)

fetch() {
    local out="$WORK_DIR/checkpoints/$(basename "$1")"
    [ -f "$out" ] || wget -q -O "$out" "$1"
    echo "$out"
}

convert() {  # name deploy_cfg model_cfg checkpoint image
    python tools/deploy.py "$2" "$3" "$4" "$5" --work-dir "$WORK_DIR/$1" \
        --device cpu --dump-info
    ls "$WORK_DIR/$1"/end2end.onnx
}

R18=$(fetch $URL/mmclassification/v0/resnet/resnet18_8xb32_in1k_20210831-fbbb1da6.pth)
R18_CFG=$PRETRAIN/configs/resnet/resnet18_8xb32_in1k.py
convert r18_fp32 configs/mmpretrain/classification_onnxruntime_static.py \
    "$R18_CFG" "$R18" tests/data/tiger.jpeg
convert r18_fp16 configs/mmpretrain/classification_onnxruntime-fp16_dynamic.py \
    "$R18_CFG" "$R18" tests/data/tiger.jpeg
convert r18_int8dyn configs/mmpretrain/classification_onnxruntime-int8-dynquant_dynamic.py \
    "$R18_CFG" "$R18" tests/data/tiger.jpeg

YOLOX=$(fetch $URL/mmdetection/v2.0/yolox/yolox_tiny_8x8_300e_coco/yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth)
YOLOX_CFG=$DET/configs/yolox/yolox_tiny_8xb8-300e_coco.py
convert yolox_fp32 configs/mmdet/detection/detection_onnxruntime_dynamic.py \
    "$YOLOX_CFG" "$YOLOX" demo/resources/det.jpg
convert yolox_fp16 configs/mmdet/detection/detection_onnxruntime-fp16_dynamic.py \
    "$YOLOX_CFG" "$YOLOX" demo/resources/det.jpg

RTMPOSE=$(fetch $URL/mmpose/v1/projects/rtmposev1/rtmpose-tiny_simcc-coco_pt-aic-coco_420e-256x192-e613ba3f_20230127.pth)
RTMPOSE_CFG=$POSE/configs/body_2d_keypoint/rtmpose/coco/rtmpose-t_8xb256-420e_coco-256x192.py
convert rtmpose_fp32 configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py \
    "$RTMPOSE_CFG" "$RTMPOSE" demo/resources/human-pose.jpg
convert rtmpose_fp16 configs/mmpose/pose-detection_simcc_onnxruntime-fp16_dynamic.py \
    "$RTMPOSE_CFG" "$RTMPOSE" demo/resources/human-pose.jpg
