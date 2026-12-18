.. meta::
     :description: Overview of the AMD Infinity Storage (AIS) partner integration guide for storage hardware and driver vendors.
     :keywords: ROCm, hipFile, AMD Infinity Storage, AIS, partner integration, storage driver, P2P DMA

.. _ais-partner-integration:

==================================================
AMD Infinity Storage (AIS) partner integration
==================================================

.. note::

    This guide applies to `ROCm 10.0.0 <https://rocm.docs.amd.com/en/docs-10.0.0/about/release-notes.html#>`_ bundled with `AMD GPU Driver 31.50.0 <https://instinct.docs.amd.com/projects/amdgpu-docs/en/docs-31.50.0/documentation/release-notes.html>`_. It describes the supported integration path for that release. Any changes that is expected in a later ROCm release is called out explicitly where it applies.

Purpose and scope
=====================

AMD Infinity Storage (AIS) enables applications to move data directly between
GPU device memory and storage without copying the payload through host DRAM.

This guide discusses AIS on PCIe-connected discrete GPUs that support PCIe
Large BAR. It is intended for storage hardware and driver teams working on
local NVMe, NVMe over Fabrics, Fibre Channel, NFS/RDMA, and custom block or
filesystem paths.

If a product already uses the Linux DMA API correctly for P2P pages on an
existing NVMe, InfiniBand, or FC path, it may already be compatible. A private
mapping, copying, or data-transformation path requires additional integration
work.

Release and source baseline
===============================

AIS requires two software components: 

* The hipFile userspace library, and 
* The ``amdgpu`` kernel module. 

Both these components are provided by the
ROCm software stack. This guide refers to `ROCm 10.0.0 <https://rocm.docs.amd.com/en/docs-10.0.0/about/release-notes.html#>`_ bundled with `AMD GPU Driver 31.50.0 <https://instinct.docs.amd.com/projects/amdgpu-docs/en/docs-31.50.0/documentation/release-notes.html>`_. The
AND GPU Drive 31.50.0 source tree is based on **Linux 7.1.0**.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    *   - Component
        - Source
    *   - ROCm 10.0.0
        - `TheRock therock-10.0 <https://github.com/ROCm/TheRock/tree/therock-10.0>`__
    *   - AMD GPU Driver (amdgpu) 31.50.0 / Linux 7.1.0 source
        - `ROCm/amdgpu releases/amd-31.50.0 <https://github.com/ROCm/amdgpu/tree/releases/amd-31.50>`__
          `kernel version in Makefile <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/Makefile>`__
    *   - Upstream Linux baseline
        - `Linux v7.1 <https://github.com/torvalds/linux/tree/v7.1>`__

Kernel behavior, including P2P registration, file-to-PCI-device lookup, the distance check, and the VFS downcall, is primarily implemented in `drivers/gpu/drm/amd/amdkfd/kfd_ais.c <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c>`__.

Linux P2PDMA and DMA-mapping APIs live in the kernel.

ROCm 10.0.0 builds hipFile from ``projects/hipfile`` in the ``rocm-systems``
submodule, as declared by `TheRock storage-libs/CMakeLists.txt <https://github.com/ROCm/TheRock/blob/therock-10.0/storage-libs/CMakeLists.txt>`__ and `TheRock .gitmodules <https://github.com/ROCm/TheRock/blob/therock-10.0/.gitmodules>`__.

What this guide covers
====================================

The following topics are covered under this guide: 

- :doc:`architecture-and-call-path`: The AIS system model, the end-to-end hipFile call path, and the forward-looking XGMI direction.
- :doc:`device-lookup-and-topology`: How AIS resolves and validates the storage device before any I/O is submitted.
- :doc:`dma-mapping-contract`: How AIS submits I/O to the VFS, the P2P page semantics your driver receives, and the DMA-mapping contract it must follow.
- :doc:`requirements-and-supported-paths`: The storage-stack requirements, platform prerequisites, and the storage paths `amdgpu`` recognizes.
- :doc:`validation-and-troubleshooting`: How to diagnose integration failures and validate your storage driver.
- :doc:`upcoming-changes`: Previews the planned AIS support changes for upcoming releases. 

.. _ais-source-map:

Source map
=============

For quick-reference to the ROCm 10.0.0 / AMD GPU Driver 31.50.0 kernel source locations for the AIS partner integration guide.

.. list-table::
    :header-rows: 1
    :widths: 35 65

    * - Topic
      - ROCm 10.0 / AMD GPU Driver 31.50.0 source
    * - Register VRAM as P2P memory
      - `kfd_ais_init <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L313>`__
    * - Storage-type classification
      - `kfd_ais_get_storage_type <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L864>`__
    * - Block / NVMe-RDMA PCI lookup
      - `get_pci_dev_from_file <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L219>`_, `get_rdma_nic_pci_dev <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L161>`__
    * - Device-mapper lookup
      - `get_pci_dev_from_dm <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L742>`__
    * - NFS transport lookup
      - `nfs_check_all_transports_p2p <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L1140>`__
    * - P2P bvec construction
      - `amdgpu_init_bvec <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L267>`__
    * - ``ITER_BVEC`` and VFS downcall
      - `kfd_ais_rw_file <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L1454>`__
    * - NVMe map / unmap ordering
      - ``nvme_map_data`` / ``nvme_unmap_data`` in `drivers/nvme/host/pci.c <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/nvme/host/pci.c>`__
    * - Complete AIS implementation
      - `kfd_ais.c <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c>`__
    * - hipFile userspace build integration
      - `TheRock storage-libs/CMakeLists.txt <https://github.com/ROCm/TheRock/blob/therock-10.0/storage-libs/CMakeLists.txt>`__
