#!/usr/bin/env bash
# Builds sdma_arm_trigger against an RCCL build tree configured with ENABLE_ROCSHMEM_GIN=ON, which
# holds the processed copy of rocSHMEM's Anvil (gin/sdma/anvil.{hpp,cpp}) and its headers.
#   RCCL_BUILD=<rccl build dir> ROCM_PATH=<rocm> ARCH=gfx942 ./build.sh
set -euo pipefail
: "${RCCL_BUILD:?}" "${ROCM_PATH:?}"
ARCH=${ARCH:-gfx942}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/build-$ARCH}
mkdir -p "$OUT"
CXX=$ROCM_PATH/llvm/bin/amdclang++
INC=(-I"$RCCL_BUILD/gin/sdma" -I"$RCCL_BUILD/include" -I"$RCCL_BUILD/include/nccl_device/gin/rocshmem_gda"
     -isystem "$ROCM_PATH/include" -D__HIP_PLATFORM_AMD__=1)
"$CXX" -std=c++17 -O2 -x hip --offload-host-only "${INC[@]}" -c "$RCCL_BUILD/gin/sdma/anvil.cpp" -o "$OUT/anvil.o"
"$CXX" -std=c++17 -O2 -x hip --offload-arch="$ARCH" "${INC[@]}" -c "$HERE/sdma_arm_trigger.cpp" -o "$OUT/sdma_arm_trigger.o"
"$CXX" --hip-link --offload-arch="$ARCH" "$OUT/sdma_arm_trigger.o" "$OUT/anvil.o" -o "$OUT/sdma_arm_trigger" \
  -L"$ROCM_PATH/lib" -Wl,-rpath,"$ROCM_PATH/lib" "$ROCM_PATH/lib/libhsakmt.a" -lhsa-runtime64 -lamdhip64 \
  -ldrm -ldrm_amdgpu -lnuma -lpthread -ldl
echo "built $OUT/sdma_arm_trigger"
