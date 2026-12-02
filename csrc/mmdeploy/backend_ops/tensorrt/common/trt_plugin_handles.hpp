// Copyright (c) OpenMMLab. All rights reserved.
#ifndef TRT_PLUGIN_HANDLES_HPP
#define TRT_PLUGIN_HANDLES_HPP
#include <cublas_v2.h>
#include <cudnn.h>

namespace mmdeploy {

// TensorRT 10 passes null cuBLAS and cuDNN handles to
// IPluginV2Ext::attachToContext unless the deprecated cuBLAS/cuDNN tactic
// sources are enabled, and TensorRT 11 removed those sources. A plugin keeps
// one of these per execution context: it hands back the handle TensorRT gave,
// or else creates its own and destroys it on release().
//
// Copies start empty, so a cloned plugin never shares (or double-frees) the
// handle of the plugin it was cloned from.
template <typename Handle, typename Status, Status (*Create)(Handle *), Status (*Destroy)(Handle),
          Status kSuccess>
class PluginHandle {
 public:
  PluginHandle() = default;
  PluginHandle(const PluginHandle &) {}
  PluginHandle &operator=(const PluginHandle &) { return *this; }
  ~PluginHandle() { release(); }

  Handle get(Handle given) {
    if (given != nullptr) {
      release();
      return given;
    }
    if (owned_ == nullptr && Create(&owned_) != kSuccess) {
      owned_ = nullptr;
    }
    return owned_;
  }

  void release() {
    if (owned_ != nullptr) {
      Destroy(owned_);
      owned_ = nullptr;
    }
  }

 private:
  Handle owned_{nullptr};
};

using PluginCublasHandle = PluginHandle<cublasHandle_t, cublasStatus_t, cublasCreate, cublasDestroy,
                                        CUBLAS_STATUS_SUCCESS>;
using PluginCudnnHandle =
    PluginHandle<cudnnHandle_t, cudnnStatus_t, cudnnCreate, cudnnDestroy, CUDNN_STATUS_SUCCESS>;

}  // namespace mmdeploy
#endif  // TRT_PLUGIN_HANDLES_HPP
