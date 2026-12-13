# MMHuman3D Deployment

- [MMHuman3D Deployment](#mmhuman3d-deployment)
  - [Supported models](#supported-models)
  - [Convert a model](#convert-a-model)
  - [Where SMPL runs](#where-smpl-runs)
  - [Evaluate](#evaluate)
  - [Checked models](#checked-models)
  - [Not supported](#not-supported)

______________________________________________________________________

[MMHuman3D](https://github.com/open-mmlab/mmhuman3d) estimates 3D human body
meshes (SMPL) from images. MMDeploy's `mmhuman3d` codebase deploys its
image-based body model estimators (`ImageBodyModelEstimator`): task
`BodyMeshEstimation`.

## Supported models

HMR, SPIN and PARE: the backend model takes normalized person crops (224 x
224, the `img_res` of the model config; batch size 1 to 32 with TensorRT) and
outputs the SMPL pose (`smpl_pose`, 24 rotation matrices), shape (`smpl_beta`,
10\) and weak-perspective camera (`camera`, 3).

Deploy configs (`configs/mmhuman3d/`): ONNX Runtime FP32 and FP16, TensorRT
FP32 and FP16, ONNX opset 13.

## Convert a model

Run it from the MMHuman3D folder: the model configs refer to `data/` there
(body models, mean parameters).

```shell
cd mmhuman3d
python ${MMDEPLOY_DIR}/tools/deploy.py \
    ${MMDEPLOY_DIR}/configs/mmhuman3d/body-mesh-estimation_tensorrt-fp16_static-224x224.py \
    configs/hmr/resnet50_hmr_pw3d.py \
    resnet50_hmr_pw3d-04f40f58_20211201.pth \
    ${MMDEPLOY_DIR}/demo/resources/human-pose.jpg \
    --work-dir work_dirs/hmr-trt-fp16 --device cuda
```

SPIN: test it without its SMPLify registration, with a config that sets
`model = dict(registration=None)` on top of `configs/spin/resnet50_spin_pw3d.py`
(as MMHuman3D's test with `--cfg-options model.registration=None`).

## Where SMPL runs

By default the backend model ends with the SMPL parameters, and SMPL
(`body_model_test` of the model config: vertices and 3D keypoints) runs in
PyTorch after the backend, in MMDeploy's backend model. The backend model then
contains no SMPL data.

`body-mesh-estimation-with-smpl_onnxruntime_static-224x224.py`
(`codebase_config.export_body_model=True`) exports SMPL too: the model also
outputs `keypoints_3d` and `vertices`. **Such a model contains SMPL's template,
blend shapes and regressors and falls under the
[SMPL licence](https://smpl.is.tue.mpg.de/modellicense.html)** (non-commercial
research only): do not distribute it.

## Evaluate

```shell
cd mmhuman3d
python ${MMDEPLOY_DIR}/tools/test.py \
    ${MMDEPLOY_DIR}/configs/mmhuman3d/body-mesh-estimation_tensorrt-fp16_static-224x224.py \
    configs/hmr/resnet50_hmr_pw3d.py \
    --model work_dirs/hmr-trt-fp16/end2end.engine --device cuda
```

The backend model returns what MMHuman3D's `forward_test` returns, and
`HumanMeshMetric` evaluates it (MPJPE, PA-MPJPE).

## Checked models

MPJPE / PA-MPJPE (mm) on the 3DPW test set (35,515 crops) with
`tools/test.py`, SMPL in PyTorch after the backend (RTX 3090, ONNX Runtime
1.32 with the CUDA execution provider, TensorRT 11.5):

| Model | PyTorch      | ORT FP32     | ORT FP16     | TRT FP32     | TRT FP16     |
| :---- | :----------- | :----------- | :----------- | :----------- | :----------- |
| HMR   | 112.34/67.53 | 112.34/67.53 | 112.35/67.53 | 112.34/67.53 | 112.35/67.53 |
| SPIN  | 94.11/57.54  | 94.11/57.54  | -            | -            | 94.11/57.54  |
| PARE  | 93.43/58.78  | 93.43/58.78  | -            | 93.43/58.78  | 93.44/58.78  |

FP16 changes the results by less than 0.02 mm. On the CPU (one image), the
3D keypoints and vertices of the backend model differ from PyTorch's by at
most 0.001 mm.

## Not supported

- The SDK (`--dump-info` writes no SDK files).
- Other MMHuman3D models: HybrIK (five inputs, 256 x 256), CLIFF (bounding box
  information as a second input), video-based models (VIBE), ExPose and
  PyMAF-X.
