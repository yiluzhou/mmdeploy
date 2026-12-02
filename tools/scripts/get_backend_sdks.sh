#!/usr/bin/env bash
# Get the C/C++ parts that MMDeploy's custom ops and SDK are built against,
# for ONNX Runtime 1.32 and TensorRT 11.5, and print the variables to export.
#
#   bash tools/scripts/get_backend_sdks.sh [ort-cpu] [ort-gpu] [trt] [cudnn]
#
#   ort-cpu  ONNX Runtime C/C++ package for the CPU
#            -> $PREFIX/onnxruntime-linux-x64-1.32.0
#   ort-gpu  ONNX Runtime C/C++ package with the CUDA and TensorRT providers
#            -> $PREFIX/onnxruntime-linux-x64-gpu-1.32.0
#   trt      TensorRT headers from NVIDIA's tar package and the libraries of
#            the tensorrt-cu13 pip wheel (install it first)
#            -> $PREFIX/TensorRT-11.5.0.63
#   cudnn    cuDNN from the nvidia-cudnn-cu13 pip wheel that PyTorch installs
#            -> $PREFIX/cudnn
#
# PREFIX defaults to ./backend_sdks. The ONNX Runtime packages are the
# official NuGet packages (Microsoft.ML.OnnxRuntime[.Gpu.Linux]), laid out
# like the onnxruntime-linux-x64 release archives. Downloads are checked
# against the SHA256 sums below. The TensorRT tar package is about 3.7 GB
# (downloaded to a temporary folder); only its include/ folder is kept.
# TRT_TARBALL=<path> uses a tar package that is already downloaded.
set -euo pipefail

PREFIX=$(mkdir -p "${PREFIX:-backend_sdks}" && cd "${PREFIX:-backend_sdks}" && pwd)
PYTHON=${PYTHON:-python}
ORT_VERSION=1.32.0
ORT_CPU_SHA256=a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db
ORT_GPU_SHA256=3d01949bc846d41961b37988d1e63d782a6effcb93b650a6e0577fef982d38b5
TRT_VERSION=11.5.0.63
TRT_URL=https://developer.download.nvidia.com/compute/machine-learning/tensorrt/11.5.0/tars/TensorRT-Enterprise-11.5.0.63-Linux-x86_64-cuda-13.5-Release-external.tar.zst
TRT_SHA256=ebeaadd0e259e461c2c39d21ca8232f6a575241006eb0d93050e38d6b324d7bc
EXPORTS=()

get_ort() {  # nuget id, sha256, target folder
    local dir=$PREFIX/$3 tmp
    if [ -f "$dir/lib/libonnxruntime.so.$ORT_VERSION" ]; then
        echo "found $dir"
    else
        tmp=$(mktemp -d)
        local id=${1,,}
        wget -q -O "$tmp/ort.nupkg" \
            "https://api.nuget.org/v3-flatcontainer/$id/$ORT_VERSION/$id.$ORT_VERSION.nupkg"
        echo "$2  $tmp/ort.nupkg" | sha256sum -c -
        unzip -q "$tmp/ort.nupkg" -d "$tmp/pkg"
        mkdir -p "$dir/lib"
        cp -r "$tmp/pkg/build/native/include" "$dir/"
        cp "$tmp/pkg/runtimes/linux-x64/native/"*.so "$dir/lib/"
        (cd "$dir/lib" && mv libonnxruntime.so "libonnxruntime.so.$ORT_VERSION" &&
            ln -s "libonnxruntime.so.$ORT_VERSION" libonnxruntime.so.1 &&
            ln -s libonnxruntime.so.1 libonnxruntime.so)
        rm -rf "$tmp"
    fi
    EXPORTS+=("export ONNXRUNTIME_DIR=$dir")
    EXPORTS+=("export LD_LIBRARY_PATH=\$ONNXRUNTIME_DIR/lib:\$LD_LIBRARY_PATH")
}

get_trt() {
    local dir=$PREFIX/TensorRT-$TRT_VERSION libs tmp
    libs=$("$PYTHON" -c 'import os, tensorrt_libs; print(os.path.dirname(tensorrt_libs.__file__))') || {
        echo "install the TensorRT wheel first: pip install tensorrt-cu13==$TRT_VERSION" >&2
        exit 1
    }
    if [ ! -f "$dir/include/NvInfer.h" ]; then
        tmp=$(mktemp -d)
        mkdir -p "$dir"
        local tarball=${TRT_TARBALL:-$tmp/trt.tar.zst}
        [ -n "${TRT_TARBALL:-}" ] || wget -q -O "$tarball" "$TRT_URL"
        echo "$TRT_SHA256  $tarball" | sha256sum -c -
        zstd -dc "$tarball" | tar -x -C "$tmp" --wildcards '*/include/*'
        mv "$tmp"/TensorRT-*/include "$dir/"
        rm -rf "$tmp"
    fi
    mkdir -p "$dir/lib"
    for lib in nvinfer nvinfer_plugin nvonnxparser; do
        ln -sf "$libs/lib$lib.so.${TRT_VERSION%%.*}" "$dir/lib/lib$lib.so"
    done
    EXPORTS+=("export TENSORRT_DIR=$dir")
    EXPORTS+=("export LD_LIBRARY_PATH=$libs:\$LD_LIBRARY_PATH")
}

get_cudnn() {
    local dir=$PREFIX/cudnn root
    root=$("$PYTHON" -c 'import os, nvidia.cudnn as m; print(os.path.dirname(m.__file__) if m.__file__ else list(m.__path__)[0])')
    mkdir -p "$dir/lib"
    ln -sfn "$root/include" "$dir/include"
    for f in "$root"/lib/libcudnn*.so.*; do
        ln -sf "$f" "$dir/lib/$(basename "$f")"
        ln -sf "$f" "$dir/lib/$(basename "$f" | sed 's/\.so\..*/.so/')"
    done
    EXPORTS+=("export CUDNN_DIR=$dir")
}

[ $# -gt 0 ] || set -- ort-cpu
for tool in wget unzip sha256sum $([[ " $* " == *" trt "* ]] && echo zstd); do
    command -v "$tool" > /dev/null || {
        echo "$tool is needed (Ubuntu: sudo apt install wget unzip zstd)" >&2
        exit 1
    }
done
for part in "$@"; do
    case $part in
        ort-cpu) get_ort Microsoft.ML.OnnxRuntime "$ORT_CPU_SHA256" "onnxruntime-linux-x64-$ORT_VERSION" ;;
        ort-gpu) get_ort Microsoft.ML.OnnxRuntime.Gpu.Linux "$ORT_GPU_SHA256" "onnxruntime-linux-x64-gpu-$ORT_VERSION" ;;
        trt) get_trt ;;
        cudnn) get_cudnn ;;
        *) echo "unknown part: $part" >&2; exit 1 ;;
    esac
done
echo
echo "# add to your shell (or ~/.bashrc):"
printf '%s\n' "${EXPORTS[@]}"
