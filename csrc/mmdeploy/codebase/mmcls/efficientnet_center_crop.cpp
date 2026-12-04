// Copyright (c) OpenMMLab. All rights reserved.

#include <algorithm>
#include <cmath>

#include "mmdeploy/core/utils/formatter.h"
#include "mmdeploy/operation/managed.h"
#include "mmdeploy/operation/vision.h"
#include "mmdeploy/preprocess/transform/transform.h"

namespace mmdeploy::mmcls {

// MMPretrain's `EfficientNetCenterCrop`: crop a centred square of
// crop_size / (crop_size + crop_padding) of the shorter side, then resize it to
// crop_size x crop_size.
class EfficientNetCenterCrop : public transform::Transform {
 public:
  explicit EfficientNetCenterCrop(const Value& args) {
    if (!args.contains("crop_size") || !args["crop_size"].is_number_integer()) {
      MMDEPLOY_ERROR("'crop_size' (an integer) is expected");
      throw_exception(eInvalidArgument);
    }
    crop_size_ = args["crop_size"].get<int>();
    crop_padding_ = args.value("crop_padding", 32);
    auto interp = args.value<std::string>("interpolation", "bicubic");
    crop_ = operation::Managed<operation::Crop>::Create();
    if (interp == "bicubic" && operation::gContext().device().is_device()) {
      // ppl.cv has no bicubic resize: resize on the host, as MMPretrain does
      operation::Context host(Device(0));
      resize_ = operation::Managed<operation::Resize>::Create(interp);
    } else {
      resize_ = operation::Managed<operation::Resize>::Create(interp);
    }
  }

  Result<void> Apply(Value& data) override {
    MMDEPLOY_DEBUG("input: {}", data);
    auto tensor = data["img"].get<Tensor>();
    int h = (int)tensor.shape(1);
    int w = (int)tensor.shape(2);

    // as mmpretrain.datasets.transforms.EfficientNetCenterCrop + mmcv.imcrop
    double crop = crop_size_ * 1.0 / (crop_size_ + crop_padding_) * std::min(h, w);
    int y1 = std::max(0, (int)std::round((h - crop) / 2.));
    int x1 = std::max(0, (int)std::round((w - crop) / 2.));
    int y2 = std::min(h - 1, (int)(y1 + crop - 1));  // truncated, as astype(np.int32)
    int x2 = std::min(w - 1, (int)(x1 + crop - 1));

    Tensor cropped;
    OUTCOME_TRY(crop_.Apply(tensor, cropped, y1, x1, y2, x2));
    Tensor dst;
    OUTCOME_TRY(resize_.Apply(cropped, dst, crop_size_, crop_size_));

    data["img"] = std::move(dst);
    data["img_shape"] = {1, crop_size_, crop_size_, tensor.shape(3)};
    MMDEPLOY_DEBUG("output: {}", data);
    return success();
  }

 private:
  int crop_size_{};
  int crop_padding_{32};
  operation::Managed<operation::Crop> crop_;
  operation::Managed<operation::Resize> resize_;
};

MMDEPLOY_REGISTER_TRANSFORM(EfficientNetCenterCrop);

}  // namespace mmdeploy::mmcls
