#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Pure-C++20 Tenstorrent Blackhole P150A TT-Metalium Native Build Script (Zero Python).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET="${1:-p150_medgemma2_worker}"

TT_TOOL="/bulk/qwen38-fp4-hetero/toolchains"
CLANG="${TT_TOOL}/llvm-20/bin/clang++"
TT_METAL_RT="${TT_TOOL}/ttnn-0.80.0rc6"
TT_METAL_SRC="/data/qwen38-fp4-hetero/engine/engine/experimental_native_tt/tt-metal-src"
TT_DEPS="/data/qwen38-fp4-hetero/engine/engine/experimental_native_tt/deps"
TT_LIBS="${TT_TOOL}/ttnn.libs"

export LD_LIBRARY_PATH="${TT_TOOL}/llvm-deps/usr/lib/x86_64-linux-gnu:${TT_TOOL}/llvm-20/lib:${TT_METAL_RT}/build/lib:${TT_LIBS}:${LD_LIBRARY_PATH:-}"

if [[ ! -x "${CLANG}" ]]; then
    echo "error: clang++ not found at ${CLANG}" >&2
    exit 1
fi

INCS=(
    "-I${ROOT_DIR}/src"
    "-I${ROOT_DIR}/p150"
    "-isystem" "${TT_METAL_SRC}"
    "-isystem" "${TT_METAL_SRC}/tt_metal"
    "-isystem" "${TT_METAL_SRC}/tt_metal/api"
    "-isystem" "${TT_METAL_SRC}/tt_metal/hostdevcommon/api"
    "-isystem" "${TT_METAL_SRC}/tt_metal/hw/inc"
    "-isystem" "${TT_METAL_SRC}/tt_metal/third_party/umd/device/api"
    "-isystem" "${TT_METAL_SRC}/tt_metal/third_party/tracy/public"
    "-isystem" "${TT_METAL_SRC}/tt_stl"
    "-isystem" "${TT_METAL_SRC}/ttnn"
    "-isystem" "${TT_METAL_SRC}/ttnn/api"
    "-isystem" "${TT_METAL_SRC}/ttnn/cpp"
    "-isystem" "${TT_DEPS}/fmt-11.1.4/include"
    "-isystem" "${TT_DEPS}/spdlog-1.15.2/include"
    "-isystem" "${TT_DEPS}/json-3.11.3/include"
    "-isystem" "${TT_DEPS}/enchantum-8ca5b0eb7e7ebe0252e5bc6915083f1dd1b8294e/enchantum/include"
    "-isystem" "${TT_DEPS}/reflect-1.2.6"
    "-isystem" "${TT_DEPS}/tt-logger-1.1.8/include"
)

PREFIX_FLAGS=(
    "-ffile-prefix-map=${ROOT_DIR}=."
    "-fmacro-prefix-map=${ROOT_DIR}=."
    "-ffile-prefix-map=${TT_METAL_SRC}=/opt/tt-metal-src"
    "-fmacro-prefix-map=${TT_METAL_SRC}=/opt/tt-metal-src"
)

CXXFLAGS=(
    "-std=c++20" "-O3" "-march=native" "-pthread" "-fopenmp=libgomp"
    "--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11"
    "-isystem" "/usr/include/c++/11"
    "-isystem" "/usr/include/x86_64-linux-gnu/c++/11"
    "-Wall" "-Wextra" "-Werror" "-Wno-unused-command-line-argument"
    "-DNTEST"
    "-DFMT_HEADER_ONLY=1"
    "-DSPDLOG_FMT_EXTERNAL"
    "-DTENSOR_ACCESSOR_ENABLE_TRACY=0"
    "${PREFIX_FLAGS[@]}"
    "${INCS[@]}"
)

LIB_DIRS=(
    "-L${TT_METAL_RT}/build/lib"
    "-L${TT_LIBS}"
)

RPATHS=(
    "-Wl,-rpath,${TT_METAL_RT}/build/lib"
    "-Wl,-rpath,${TT_LIBS}"
)

LIBS=(
    "${TT_METAL_RT}/build/lib/_ttnncpp.so"
    "${TT_METAL_RT}/build/lib/libtt_metal.so"
    "${TT_METAL_RT}/build/lib/libtt-umd.so"
    "${TT_METAL_RT}/build/lib/libtt_stl.so"
    "-Wl,--allow-shlib-undefined"
    "-lgomp" "-lstdc++" "-lpthread" "-ldl" "-lrt" "-lm"
)

mkdir -p "${ROOT_DIR}/bin"
OUT_BIN="${ROOT_DIR}/bin/${TARGET}"
echo "[p150/build.sh] Building ${OUT_BIN} with clang++-20 (C++20, -Wall -Wextra -Werror)..."
"${CLANG}" "${CXXFLAGS[@]}" \
    "${ROOT_DIR}/p150/p150_medgemma_worker.cpp" \
    "${ROOT_DIR}/src/mg_tokenizer.cpp" \
    "${LIB_DIRS[@]}" "${RPATHS[@]}" "${LIBS[@]}" \
    -o "${OUT_BIN}"

echo "[p150/build.sh] Built ${OUT_BIN} cleanly."
