// Copyright (c) OpenMMLab. All rights reserved.

#include "mmdeploy/archive/value_archive.h"
#include "mmdeploy/core/registry.h"
#include "mmdeploy/core/tensor.h"
#include "mmdeploy/core/utils/device_utils.h"
#include "mmdeploy/core/utils/formatter.h"
#include "mmdeploy/operation/managed.h"
#include "mmdeploy/operation/vision.h"
#include "mmdeploy/preprocess/transform/transform.h"

using namespace std;

namespace mmdeploy::mmpose {

// Crops the person box with an affine warp, as MMPose 1.x `TopdownAffine` does
// (`get_warp_matrix`, or `get_udp_warp_matrix` with `use_udp=True`), so the model sees
// the same pixels as with the Python pipeline. `center` and `scale` are passed on
// unchanged for the keypoint decoders.
class TopDownAffine : public transform::Transform {
 public:
  explicit TopDownAffine(const Value& args) {
    assert(args.contains("image_size"));
    from_value(args["image_size"], image_size_);
    use_udp_ = args.value("use_udp", false);
    warp_affine_ = operation::Managed<operation::WarpAffine>::Create("bilinear");
  }

  ~TopDownAffine() override = default;

  Result<void> Apply(Value& data) override {
    MMDEPLOY_DEBUG("top_down_affine input: {}", data);

    auto img = data["img"].get<Tensor>();

    vector<float> c;  // center
    vector<float> s;  // scale, in units of 200 px
    if (data.contains("center") && data.contains("scale")) {
      from_value(data["center"], c);
      from_value(data["scale"], s);
    } else {
      vector<float> bbox;
      from_value(data["bbox"], bbox);
      Box2cs(bbox, c, s);
    }

    const float w = image_size_[0];
    const float h = image_size_[1];
    const float src_w = s[0] * 200.f;
    const float src_h = s[1] * 200.f;
    float m[6]{};
    if (use_udp_) {
      // maps [c - s/2, c + s/2] onto [0, size - 1]
      const float ax = (w - 1.f) / src_w;
      const float ay = (h - 1.f) / src_h;
      m[0] = ax;
      m[2] = ax * (0.5f * src_w - c[0]);
      m[4] = ay;
      m[5] = ay * (0.5f * src_h - c[1]);
    } else {
      // maps c onto size / 2 and src_w onto w (the aspect ratio is already fixed)
      const float a = w / src_w;
      m[0] = a;
      m[2] = 0.5f * w - a * c[0];
      m[4] = a;
      m[5] = 0.5f * h - a * c[1];
    }

    Tensor dst;
    OUTCOME_TRY(warp_affine_.Apply(img, dst, m, image_size_[1], image_size_[0]));

    data["img"] = std::move(dst);
    data["img_shape"] = {1, image_size_[1], image_size_[0], img.shape(3)};
    data["center"] = to_value(c);
    data["scale"] = to_value(s);
    MMDEPLOY_DEBUG("output: {}", data);
    return success();
  }

  void Box2cs(vector<float>& box, vector<float>& center, vector<float>& scale) {
    // bbox_xywh2cs
    float x = box[0];
    float y = box[1];
    float w = box[2];
    float h = box[3];
    float aspect_ratio = image_size_[0] * 1.0 / image_size_[1];
    center.push_back(x + w * 0.5);
    center.push_back(y + h * 0.5);
    if (w > aspect_ratio * h) {
      h = w * 1.0 / aspect_ratio;
    } else if (w < aspect_ratio * h) {
      w = h * aspect_ratio;
    }
    scale.push_back(w / 200 * 1.25);
    scale.push_back(h / 200 * 1.25);
  }

 protected:
  vector<int> image_size_;
  bool use_udp_{false};
  operation::Managed<operation::WarpAffine> warp_affine_;
};

MMDEPLOY_REGISTER_TRANSFORM(TopDownAffine);

}  // namespace mmdeploy::mmpose
