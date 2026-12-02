// Copyright (c) OpenMMLab. All rights reserved.
#ifndef ORT_MMCV_UTILS_H
#define ORT_MMCV_UTILS_H
#include <onnxruntime_cxx_api.h>

#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace mmdeploy {

typedef std::unordered_map<std::string, std::vector<OrtCustomOp*>> CustomOpsTable;

// Thin wrapper over the ONNX Runtime C API with the methods of the former
// `OrtCustomOpApi`, which ONNX Runtime 1.16 removed. It works with old and
// new ONNX Runtime releases.
class OrtCustomOpApi {
 public:
  OrtCustomOpApi(const OrtApi& api) : api_(&api) {}  // NOLINT

  template <typename T>
  T KernelInfoGetAttribute(const OrtKernelInfo* info, const char* name) const {
    Ort::ConstKernelInfo kernel_info{info};
    if constexpr (std::is_same<T, std::vector<int64_t>>::value) {
      return kernel_info.GetAttributes<int64_t>(name);
    } else if constexpr (std::is_same<T, std::vector<float>>::value) {
      return kernel_info.GetAttributes<float>(name);
    } else {
      return kernel_info.GetAttribute<T>(name);
    }
  }

  const OrtValue* KernelContext_GetInput(OrtKernelContext* context, size_t index) const {
    const OrtValue* out = nullptr;
    Ort::ThrowOnError(api_->KernelContext_GetInput(context, index, &out));
    return out;
  }

  OrtValue* KernelContext_GetOutput(OrtKernelContext* context, size_t index,
                                    const int64_t* dim_values, size_t dim_count) const {
    OrtValue* out = nullptr;
    Ort::ThrowOnError(api_->KernelContext_GetOutput(context, index, dim_values, dim_count, &out));
    return out;
  }

  template <typename T>
  const T* GetTensorData(const OrtValue* value) const {
    T* data = nullptr;
    Ort::ThrowOnError(
        api_->GetTensorMutableData(const_cast<OrtValue*>(value), reinterpret_cast<void**>(&data)));
    return data;
  }

  template <typename T>
  T* GetTensorMutableData(OrtValue* value) const {
    T* data = nullptr;
    Ort::ThrowOnError(api_->GetTensorMutableData(value, reinterpret_cast<void**>(&data)));
    return data;
  }

  OrtTensorTypeAndShapeInfo* GetTensorTypeAndShape(const OrtValue* value) const {
    OrtTensorTypeAndShapeInfo* out = nullptr;
    Ort::ThrowOnError(api_->GetTensorTypeAndShape(value, &out));
    return out;
  }

  std::vector<int64_t> GetTensorShape(const OrtTensorTypeAndShapeInfo* info) const {
    size_t count = 0;
    Ort::ThrowOnError(api_->GetDimensionsCount(info, &count));
    std::vector<int64_t> shape(count);
    Ort::ThrowOnError(api_->GetDimensions(info, shape.data(), count));
    return shape;
  }

  void ReleaseTensorTypeAndShapeInfo(OrtTensorTypeAndShapeInfo* info) const {
    api_->ReleaseTensorTypeAndShapeInfo(info);
  }

 private:
  const OrtApi* api_;
};

struct OrtTensorDimensions : std::vector<int64_t> {
  OrtTensorDimensions(const OrtCustomOpApi& ort, const OrtValue* value) {
    OrtTensorTypeAndShapeInfo* info = ort.GetTensorTypeAndShape(value);
    std::vector<int64_t>::operator=(ort.GetTensorShape(info));
    ort.ReleaseTensorTypeAndShapeInfo(info);
  }
};

CustomOpsTable& get_mmdeploy_custom_ops();

template <char const* domain, typename T>
class OrtOpsRegistry {
 public:
  OrtOpsRegistry() { get_mmdeploy_custom_ops()[domain].push_back(&instance); }

 private:
  T instance{};
};

#define REGISTER_ONNXRUNTIME_OPS(domain, name)     \
  static char __domain_##domain##name[] = #domain; \
  static OrtOpsRegistry<__domain_##domain##name, name> ort_ops_registry_##domain##name {}

}  // namespace mmdeploy
#endif  // ORT_MMCV_UTILS_H
