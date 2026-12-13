# MMRazor Deployment

- [MMRazor Deployment](#mmrazor-deployment)
  - [What can be deployed](#what-can-be-deployed)
  - [Convert a compressed model](#convert-a-compressed-model)
  - [Distilled models](#distilled-models)
  - [Checked models](#checked-models)
  - [Not supported](#not-supported)

______________________________________________________________________

[MMRazor](https://github.com/open-mmlab/mmrazor) is OpenMMLab's model
compression toolkit: knowledge distillation, pruning, neural architecture
search (NAS) and quantization. MMDeploy has no deploy configs of its own for
MMRazor: a compressed model is deployed with the deploy config of the
codebase of its architecture (MMPretrain, MMDetection, MMSegmentation,
MMPose), and the MMRazor model config.

## What can be deployed

When the model config has `_scope_='mmrazor'`, MMDeploy's `ModelCompress`
task builds the compressed model from the MMRazor config, and the task of the
architecture's codebase does the rest (input, backend model, SDK files,
visualization). These model configs are supported:

| Kind                   | Model config                                                                                                                                                                                                                                                                                                   |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pruned models          | the deploy config of the pruning method, `model.type` ending in `DeploySubModel` with `architecture`, for example `configs/pruning/mmpretrain/group_fisher/resnet50/group_fisher_act_deploy_resnet50_8xb32_in1k.py` and the checkpoint of its fine-tuning (see the pruning method's README, "Deploy")          |
| Subnets (NAS, pruning) | `model.type='sub_model'` with `cfg` (the architecture) and `fix_subnet`, for example `configs/nas/mmpretrain/spos/spos_shufflenet_subnet_8xb128_in1k.py` and `configs/pruning/mmpretrain/dmcp/dmcp_mbv2_subnet_32xb64.py`; checkpoints saved by the algorithm (keys `architecture.*`) load without that prefix |
| Distilled models       | the student, as an ordinary model of its codebase (see [Distilled models](#distilled-models))                                                                                                                                                                                                                  |

The model is built as MMRazor builds it, also its data preprocessor: an
`architecture` / `algorithm` config gives the architecture the config's
`data_preprocessor` (mean, std, `to_rgb`), as the algorithm it was trained in
had it; a `sub_model` config uses the data preprocessor of `cfg` only, and
without one the codebase's default (no normalization), as MMRazor's
`tools/test.py` does. The backend model gets the same preprocessing.

## Convert a compressed model

Use `tools/deploy.py` with the deploy config of the architecture's codebase,
the MMRazor model config and the checkpoint. Run it from the MMRazor folder,
as the configs refer to files there (`fix_subnet` files):

```shell
cd mmrazor
python ${MMDEPLOY_DIR}/tools/deploy.py \
    ${MMDEPLOY_DIR}/configs/mmpretrain/classification_onnxruntime_dynamic.py \
    configs/pruning/mmpretrain/group_fisher/resnet50/group_fisher_act_deploy_resnet50_8xb32_in1k.py \
    group_fisher_act_finetune_resnet50_8xb32_in1k.pth \
    ${MMDEPLOY_DIR}/demo/resources/human-pose.jpg \
    --work-dir work_dirs/gf-r50-ort --device cpu --dump-info
```

The backend model, `tools/test.py`, `tools/profiler.py` and the SDK files are
then used as for any model of that codebase. Precision configs (FP16, INT8) of
the codebase apply too.

## Distilled models

A distillation checkpoint holds the teacher and the student. Extract the
student with MMRazor's
`tools/model_converters/convert_kd_ckpt_to_student.py`, then deploy it with
the student's own config (for example `resnet18_8xb32_in1k.py` of MMPretrain)
like any model of that codebase.

## Checked models

Imagenette validation (3925 images, ImageNet labels), top-1 %, MMDeploy's
`tools/test.py`; the PyTorch column is MMRazor's `tools/test.py` with the same
config and checkpoint:

| Model                                   | Config                                                                 | PyTorch | ONNX Runtime FP32 | TensorRT FP16 |
| --------------------------------------- | ---------------------------------------------------------------------- | ------- | ----------------- | ------------- |
| Group Fisher pruned ResNet-50 (16.5 M)  | `pruning/mmpretrain/group_fisher/resnet50/group_fisher_act_deploy_...` | 83.16   | 83.16             | 83.24         |
| SPOS ShuffleNetV2 subnet                | `nas/mmpretrain/spos/spos_shufflenet_subnet_8xb128_in1k.py`            | 82.11   | 82.11             | 82.06         |
| DMCP MobileNetV2 100M subnet            | `pruning/mmpretrain/dmcp/dmcp_mbv2_subnet_32xb64.py`                   | 70.85   | 70.85             | 70.83         |
| ResNet-18 distilled from ResNet-34 (KD) | student of `distill/mmpretrain/kd/kd_logits_resnet34_resnet18_...`     | 79.03   | 79.01             | 79.08         |

The PyTorch model that MMDeploy builds (the reference of `tools/deploy.py`)
gives the same top-1 as the ONNX Runtime model on every image checked.

## Not supported

- **Quantized models** (MMRazor's `configs/quantization/deploy_cfgs`, OpenVINO
  and TensorRT QDQ): exporting them needs MMRazor's quantization export, which
  uses PyTorch 1.13's `torch.ao.quantization` interfaces that PyTorch 2
  changed (see MMRazor's installation notes). Not supported with PyTorch 2.10
  and newer. MMDeploy's own INT8 configs quantize an ordinary or pruned model
  instead (see [ONNX Runtime support](../05-supported-backends/onnxruntime.md)).
- Supernets (before a subnet is fixed) and algorithm configs other than those
  above: export the subnet or the pruned model first.
