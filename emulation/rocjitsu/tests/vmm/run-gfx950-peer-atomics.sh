#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
set -euo pipefail

if (( $# < 4 || $# > 5 )); then
  echo "usage: $0 CORPUS GUEST_WORK GUEST_SDK ROCJITSU [GPU_COUNT]" >&2
  exit 2
fi
guest=$(realpath "$1/corpus/system-cts/guest")
guest_work=$(realpath "$2")
guest_sdk=$(realpath "$3")
rocjitsu=$(realpath "$4")
n=${5:-2}
source_dir=$(cd "$(dirname "$0")/../.." && pwd)
cd "$source_dir"

# QEMU uses socket paths under this directory even in deep CI checkouts.
work=$(mktemp -d /tmp/g950.XXXXXX)
echo "gfx950 guest files: $work"
overlay=$work/overlay
mkdir -p "$overlay/lib/firmware/amdgpu"
"$guest_sdk/lib/llvm/bin/amdclang++" -x hip --rocm-path="$guest_sdk" \
  --offload-arch=gfx950 -O2 tests/vmm/hip_peer_atomics.hip -o "$overlay/probe"
PYTHONPATH="$guest" python3 -B - "$work" "$n" <<'PY'
import itertools
import json
from pathlib import Path
import struct
import sys

from firmware_fixtures import (
    FIXED_HEADER_BYTES, SENTINEL, common_header, padded_header, rlc_fixture,
)

work = Path(sys.argv[1])
n = int(sys.argv[2])
if n < 2:
    sys.exit("peer atomics require at least two GPUs")
fw = work / "overlay/lib/firmware/amdgpu"
rlc = bytearray(rlc_fixture())
struct.pack_into("<HH", rlc, 12, 9, 5)  # IP major and minor
(fw / "gc_9_5_0_rlc.bin").write_bytes(rlc)
payload = struct.pack("<I", SENTINEL)
for name, major, minor, size in (("gc_9_5_0_mec", 9, 5, 44), ("sdma_4_4_5", 4, 4, 48)):
    header = common_header(
        total_size=FIXED_HEADER_BYTES + len(payload), header_size=size,
        header_major=1, header_minor=0, ip_major=major, ip_minor=minor,
        ucode_size=len(payload), ucode_offset=FIXED_HEADER_BYTES, payload=payload,
    )
    (fw / f"{name}.bin").write_bytes(padded_header(header, bytes(size - len(header))) + payload)

config = json.loads(Path("configs/gfx950_mi350x_kmd_2gpu.json").read_text())
gpu = config["vm"]["gpu"]
gpu.pop("num_gpus")
gpu["pci"] = {"vram_aperture_bytes": 1 << 30}
config["local_node"] = "node0"
config["system"] = {
    "nodes": [{"id": "node0", "gpus": [
        {"id": f"g{i}", "gpu_id": 0x9500 + i, "unique_id": 0x9501 + i,
         "location_id": (3 + i) << 8, "drm_render_minor": 128 + i}
        for i in range(n)
    ]}],
    "endpoints": [{"id": f"e{i}", "kind": "gpu", "gpu": f"g{i}"} for i in range(n)],
    "links": [
        {"src": f"e{i}", "dst": f"e{j}", "link_class": "infinity_fabric"}
        for i, j in itertools.combinations(range(n), 2)
    ],
    "coherence_domains": [{"id": "local", "gpus": [f"g{i}" for i in range(n)]}],
}
(work / "config.json").write_text(json.dumps(config, indent=2))
PY
sed -n '1,/^export LD_LIBRARY_PATH=/p' "$guest/hip_owner_peer_refetch_init" > "$overlay/init"
cat >> "$overlay/init" <<'SH'
trap 'poweroff -f' EXIT
timeout -s KILL 300 /probe || exit $?
echo "peer probe exited successfully"
sleep 4
SH
chmod +x "$overlay/init"
cp "$guest_work/images/peer.cpio.gz" "$work/peer.cpio.gz"
(cd "$overlay" && find . -print0 | cpio --quiet --null -o -H newc | gzip -1) >> "$work/peer.cpio.gz"

sockets=()
for ((i=0; i<n; ++i)); do sockets+=(--socket "$work/run/$i"); done
timeout --foreground 360s python3 scripts/run-vfio-guest.py \
  --qemu "$guest_work/base/qemu/bin/qemu-system-x86_64" \
  --kernel "$guest_work/base/vmlinuz" --initramfs "$work/peer.cpio.gz" \
  --rocjitsu "$rocjitsu" --config "$work/config.json" \
  --output "$work/run" "${sockets[@]}" --accel tcg --smp 2 --memory 12G \
  --p2v-switch-topology --p2v-atomic-root \
  --append "console=ttyS0 rdinit=/init panic=-1 amdgpu.discovery=1 amdgpu.emu_mode=1 \
amdgpu.fw_load_type=0 amdgpu.vm_update_mode=3 amdgpu.vramlimit=1024 \
amdgpu.gpu_recovery=0 amdgpu.ip_block_mask=0x1f amdgpu.dpm=0 amdgpu.cg_mask=0 \
amdgpu.sched_policy=2 amdgpu.num_kcq=0 amdgpu.cwsr_enable=0" \
  --expect-log "peer atomics PASS on $n GPUs" --expect-log "peer probe exited successfully" \
  --reject-log 'Kernel panic'
grep -E '^(GPU |peer atomics PASS|peer probe exited successfully)' "$work/run/guest.log"
