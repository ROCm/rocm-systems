# Vulkan compute through RADV

rocjitsu runs native compute shaders emitted by Mesa RADV for its RDNA1,
RDNA2, RDNA3, RDNA3.5, and RDNA4 models. The Vulkan loader, RADV, ACO, and libdrm run
normally. The Linux interposer supplies the DRM device and sends PM4 submissions
through the existing command processor and wavefront execution path. Supported commands
include direct/indirect dispatch, shader registers, DMA copy/fill, memory waits
and timestamps on compute and graphics-capable queues.

## Running a workload

Build rocjitsu with the shared interposer and use the same executable, shader
inputs, RADV and libdrm for simulator and hardware runs. From this directory's
parent, a typical Linux invocation is:

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
LD_LIBRARY_PATH=/lib/x86_64-linux-gnu DRI_PRIME= \
/path/to/build/tools/rocjitsu/rocjitsu \
  --config configs/gfx1100_w7900.json -- /path/to/compute-workload
```

The RX 5700 XT and RX 6800 XT use `gfx1010_rx5700xt.json` and
`gfx1030_rx6800xt.json`. Use `gfx1151_8060s.json` for Strix Halo or
`gfx1201_r9700.json` for RDNA4. For
hardware, omit the rocjitsu launcher and select the corresponding physical device
with `DRI_PRIME`. Run IREE workloads
from a build with the Vulkan runtime driver and SPIR-V compiler backend enabled.
Compare individual test results as well as suite results: an additional skipped
case does not establish parity.

The release corpus workflow runs qualified Vulkan CTS compute, texel-buffer,
and storage-image cases on `gfx1010`, `gfx1030`, `gfx1100`, `gfx1151`, and
`gfx1201`. See the
[corpus test guide](../tests/corpus/README.md#vulkan-compute-texel-buffer-and-storage-image-cts)
for a local smoke command using the same runner and dependencies as CI.

## Scope and limitations

The Vulkan compute and texel-buffer CTS selection has been validated on W7900
(`gfx1100`), Radeon 8060S (`gfx1151`), and R9700 (`gfx1201`).

Local runs of the compute, texel-buffer, and storage-image CTS selection also
cover the simulated RX 5700 XT and RX 6800 XT with Mesa RADV and AMDVLK.

Texel-buffer loads, stores and atomics use the buffer instruction path, including
packed format conversion. The storage-image selection exercises image
atomics, size queries, and a subset of loads and stores. Graphics rendering,
display, SDMA command streams, and general Vulkan conformance remain outside
this selection.

Timestamps use a synthetic 1 GHz host monotonic clock; durations
measure simulator execution on the host.

DRM files share the process GPU address space. Submitted mappings must remain
unchanged until completion; submission-owned BO references preserve backing after
handle closure. Freeing a context or closing its final DRM file cancels accepted
work with failed fences and releases its queues. Dispatches on different queues
with overlapping scratch address ranges execute serially.

Indirect buffers are limited to 64 nesting levels and 4,096 expansions per
submission. Cyclic or excessively nested streams fail their fence with `EIO`.
