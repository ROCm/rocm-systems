#!/usr/bin/env bash
# usage: probe.sh ARCH BC INCLUDE_DIR [SRC]  -> per-kernel VGPR/SGPR/stack/dynstack/occupancy
# Mirrors ROCM-35690's vgpr_repro.sh but with explicit bc/include so two builds can be compared.
set -euo pipefail
arch=$1; bc=$2; inc=$3; src=${4:-/tmp/rse/probe/vgpr_repro.hip}
llvm=/opt/rocm/lib/llvm/bin
out=$(mktemp -d)
"$llvm/clang++" --rocm-path=/opt/rocm --offload-device-only -fgpu-rdc --offload-arch="$arch" -O3 -std=c++17 \
  -I"$inc" -Xclang -mlink-bitcode-file -Xclang "$bc" -x hip -c "$src" -o "$out/k.bc"
"$llvm/ld.lld" -m elf64_amdgpu --no-undefined -shared -plugin-opt=mcpu="$arch" \
  --export-dynamic-symbol=ROCSHMEM_CTX_DEFAULT "$out/k.bc" -o "$out/k.hsaco"
"$llvm/llvm-readelf" --notes "$out/k.hsaco" | awk '
  /\.name:/                       { name = $2 }
  /\.private_segment_fixed_size:/ { stack = $2 }
  /\.uses_dynamic_stack:/         { dyn = $2 }
  /\.sgpr_count:/                 { sgpr = $2 }
  /\.vgpr_count:/                 { vgpr = $2 }
  /\.wavefront_size:/ && match(name, /^_Z[0-9]+/) {
    n = substr(name, 3, RLENGTH - 2); nm = substr(name, RLENGTH + 1, n)
    if (nm ~ /^k_/) printf "%-22s %4s %4s %5s %s\n", nm, vgpr, sgpr, stack, dyn }' | sort
size=$(stat -c %s "$out/k.hsaco"); echo "hsaco_bytes $size"
[[ -n "${KEEP:-}" ]] && cp "$out/k.hsaco" "$KEEP"
rm -rf "$out"
