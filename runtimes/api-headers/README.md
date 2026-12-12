<!-- Copyright (c) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# Runtime API Headers

This directory contains static, dependency-free API headers intended for both
C++ consumers and Rust API bindings.

The headers are organized by API family under `include/`.

- [ABCE](include/abce/README.md), the header-only Accelerated Blit Copy Engine
- [AMDF](include/amdf/), the AMD Fabric API
- [HSA](include/hsa/), the Heterogeneous System Architecture API
- [Linux UAPI](include/uapi/), the userspace API headers used by ROCm runtimes

**HSA image callers** should use the
[provider's image attribute widths](../ddi/libhsa/README.md#image-attributes-and-linear-layouts).
The mirrored [image header](include/hsa/hsa_ext_image.h) describes attributes
`0x3000` through `0x300B` as `size_t` values. This provider writes
`uint32_t` elements for those limits to preserve the deployed ROCr ABI.
The row pitch alignment remains `size_t` and image support remains `bool`.

## Source authority

| Headers | Authoritative source |
|---|---|
| AMDF | `libamdf/include/amdf` in `hrx-system@5fbb30ba847ffadf872e3f2fe527ad4f36f69180` |
| HSA | `projects/rocr-runtime/runtime/hsa-runtime/inc` in this repository |
| DRM | `projects/rocr-runtime/libhsakmt/include/hsakmt/drm` in this repository |
| KFD ioctl and UDMABUF | `projects/rocr-runtime/libhsakmt/include/hsakmt/linux` in this repository |
| KFD sysfs | [Linux `include/uapi/linux/kfd_sysfs.h`](https://github.com/torvalds/linux/blob/e83f63da2ac776fbc30861e4ce8b798df6ee8a7a/include/uapi/linux/kfd_sysfs.h) at `e83f63da2ac776fbc30861e4ce8b798df6ee8a7a` |
| ABCE | `include/abce/` in this directory |

When mirroring AMDF, replace only the leading copyright and license notice
with the AMD/MIT notice. Preserve every other byte, including comments.
From `runtimes`, verify the complete mirror and the Rust bindings against
the pinned HRX System checkout.

```sh
python3 ddi/libamdf/tests/abi/check_layout.py --hrx-system /path/to/hrx-system
```

The [Rust AMDF provider](../ddi/libamdf/docs/api-support.md) negotiates core
ABI v20 only, GPU extension v1–v6 and observation extension v1. It does not
advertise XDNA. The HSA, DRM, and UDMABUF mirrors are byte-identical to their
primary files in this checkout. `kfd_ioctl.h` differs only in its DRM include
path, which points to the shared `uapi/linux/drm` location.

`kfd_sysfs.h` contains KFD topology capability definitions used by rocjitsu.
It is copied verbatim from the Linux revision above. Refresh it from that
upstream file so the per-queue reset and CAP2 definitions remain in sync.

The HSA headers and [Rust HSA provider](../ddi/libhsa/README.md) expose AMD
extension revision 1.41, including rectangular batches, managed SVM pointer
classification, the `HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS` query and
the `HSA_AMD_SIGNAL_UNCACHED` flag for device-pool signal batches.
The loader 1.04 table includes caller-owned executable destinations, and the
image table includes sampler v3. Builds inside this repository check the HSA
mirrors against their primary files.

Signal batches are supported in fine-grained system pools and in qualified
host-visible GPU pools. PCIe-backed GPU signal stores use a readback to flush
posted writes. Async copy and SVM completion signals require host atomic
support, so PCIe-backed batch members cannot serve as completions. Query
`HSA_AMD_MEMORY_POOL_INFO_SIGNAL_CAPABLE` for each pool. Completion hints
require the `HSA_AMD_AQL_PROPERTY_SIGNAL_HINTS` bit index in
`HSA_AMD_AGENT_INFO_AQL_EXTENSIONS`. The provider probes CP with a completed
AQL packet before reporting this capability.

## Standalone public AMDF package

`cmake -S runtimes/api-headers -B build/runtime-api-headers` configures a header-only installation without runtime binaries, Rust or a native compiler. Install it with `cmake --install build/runtime-api-headers --prefix <absolute-prefix>`.

Native consumers use `find_package(ROCmRuntimeAPI CONFIG REQUIRED COMPONENTS AMDF)` and `ROCmRuntimeAPI::AMDF`. This target exposes only the installed AMDF headers and stays valid after relocation. The package includes this source-provenance document. HSA and private/UAPI targets are not published by this initial package; the existing `rocm_runtime::runtime_headers` source-tree umbrella is retained for implementation consumers.

The [KFD contract test](../testing/drivers/kfd/uapi/README.md) uses the shared
KFD/DRM declarations and records their hashes when built. Its expected
GET_VERSION behavior remains explicit in the test and is retained by each
completed CTS artifact independently of candidate runtime builds.
