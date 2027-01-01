.. meta::
     :description: Storage-stack requirements, platform prerequisites, and the storage paths AMD GPU Driver (amdgpu) 31.50.0 recognizes for AIS.
     :keywords: ROCm, hipFile, AMD Infinity Storage, AIS, requirements, prerequisites, supported storage paths

.. _ais-requirements-and-supported-paths:

====================================
Requirements and supported paths
====================================

This page lists what your storage stack and platform must provide for AIS to work, and the storage paths AMD GPU Driver 31.50.0 currently recognizes. Confirm these before validating your integration against the contract described in the preceding pages.

Storage-stack requirements
====================================

The storage stack must:

- preserve the P2P pages from the ``ITER_BVEC`` iterator through conversion to the scatterlist;
- map the scatterlist with the DMA API for the storage endpoint that performs the transfer;
- keep the mapping valid until all device DMA has completed;
- unmap the request during completion, before the result is returned up the stack; and
- return an error rather than silently bounce or submit an invalid mapping.

**The fast path does not support CPU data transformations.** Any feature
that requires the CPU to inspect or modify payload bytes — including
CPU-based copying, checksumming, encryption, compression, or integrity
generation/verification — cannot operate on the hipFile/AIS fast path. Such
a feature requires a separate non-fast-path implementation and must not
silently claim GPU-direct operation.

Platform prerequisites
====================================

AIS requires the following platform conditions to be in place:

- A PCIe-connected AMD discrete GPU with PCIe Large BAR enabled.
- ``CONFIG_PCI_P2PDMA`` enabled in the kernel.
- The GPU and storage endpoint must be P2P-reachable according to the kernel P2PDMA subsystem.
- For NVMe/RDMA and NFS/RDMA, the RNIC must support DMA to GPU VRAM BAR memory.

Storage paths recognized by AMD GPU Driver (amdgpu) 31.50.0
============================================================

.. list-table::
    :header-rows: 1
    :widths: 30 35 35

    * - Path
      - How AIS identifies the PCI device(s)
      - Current notes
    * - Local NVMe block device or filesystem
      - Block-device PCI parent walk
      - Direct local-storage path
    * - NVMe/RDMA
      - Target address → route → NIC PCI device
      - 31.50 target-address parsing is IPv4-only
    * - NFS / NFS4
      - Each RPC transport → route → NIC PCI device
      - Every transport is checked
    * - Device-mapper over supported block devices
      - Enumerate and check leaf devices
      - Nested device-mapper depth is limited
