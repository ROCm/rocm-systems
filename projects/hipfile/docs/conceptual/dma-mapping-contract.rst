.. meta::
    :description: How AIS submits I/O to the VFS, the P2P page semantics it hands to the storage stack, and the DMA-mapping contract storage drivers must follow.
    :keywords: ROCm, hipFile, AMD Infinity Storage, AIS, DMA mapping, ITER_BVEC, P2P pages

.. _ais-dma-mapping-contract:

====================================
DMA mapping contract
====================================

This page describes the DMA-mapping contract between AIS and your storage driver: how AIS submits I/O to the VFS, the P2P page semantics it hands to the storage stack, and the mapping and lifetime rules your driver must follow in response. The storage-stack requirements and supported paths described next assume your driver already meets this contract.

How AIS submits I/O to VFS
====================================

AIS submits each transfer as direct I/O. It initializes a synchronous
``kiocb``, sets ``IOCB_DIRECT``, constructs an ``ITER_BVEC`` iterator over
the P2P pages, and calls the VFS iterator interface.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Property
      - ROCm 10.0.0 / AMD GPU Driver 31.50.0 behavior
    * - VFS entry points
      - ``vfs_iocb_iter_read`` / ``vfs_iocb_iter_write``
    * - ``iov_iter`` type
      - ``ITER_BVEC``, constructed by ``iov_iter_bvec()``
    * - Iterator direction
      - ``ITER_DEST`` for read; ``ITER_SOURCE`` for write
    * - Iterator contents
      - One or more ``struct bio_vec`` entries
    * - Page type
      - ``MEMORY_DEVICE_PCI_P2PDMA`` pages; each page satisfies
        ``is_pci_p2pdma_page()``
    * - I/O mode
      - ``O_DIRECT`` file and ``IOCB_DIRECT`` kiocb
    * - Buffer placement
      - VRAM (``AMDGPU_GEM_DOMAIN_VRAM``)
    * - Pinning
      - ``amdgpu`` ensures that the buffer is pinned and will not be migrated for the duration of the VFS downcall

The relevant source is
`amdgpu_init_bvec <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L267>`__
and the `iov_iter_bvec / VFS downcall
<https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L1454>`__.

.. note::

    In AMD GPU Driver 31.50.0 the ``IOCB_DIRECT`` flag is set from the file flags, so AIS does not currently reject a file that was opened without ``O_DIRECT``. Non-\ ``O_DIRECT`` I/O will be rejected by AIS in a future ROCm version. Storage partners should integrate and validate against ``O_DIRECT`` files.

P2P page semantics and lifetime
====================================

`kfd_ais_init <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L313>`__
calls ``pci_p2pdma_add_resource()``, which creates the ``ZONE_DEVICE`` region
and the ``MEMORY_DEVICE_PCI_P2PDMA`` pages for the GPU VRAM BAR. The I/O
stack can then describe that memory with ``bio_vec`` and scatterlist
structures.

PFN and ``struct page`` conversion works for these P2P pages. In fact,
``amdgpu_init_bvec`` uses ``pfn_to_page()``, ``page_to_pfn()``, and
``__pfn_to_phys()`` while constructing each ``bio_vec``.

That does **not** mean a storage driver should program raw PFN-derived
addresses into its hardware descriptors. The DMA API maps the scatterlist
for the consuming storage device and supplies the DMA addresses that are
valid for that device, including any device-specific DMA mask or IOMMU translation.

* The CPU must not read, write, copy, checksum, encrypt, or otherwise transform the payload in the hipFile/AIS fast path.
* The storage driver must not cache DMA mappings. Buffer locations can change between I/O operations.
* The buffer is fixed in place only for the duration of the current I/O operation. Mapping and unmapping must follow that lifetime.

Mapping P2P pages for the storage device
--------------------------------------------

The storage stack converts the request into a scatterlist and maps it using
the DMA API for the PCI device that will issue the DMA transactions. In
concrete terms, the ``struct device *`` passed to ``dma_map_sg()`` (directly
or through a subsystem wrapper) must represent the storage endpoint: the
NVMe controller, RNIC, or FC HBA.

This matters because a DMA mapping is device-specific. The returned
addresses are valid for the selected device's DMA mask and IOMMU domain.
Mapping the same pages for a different device can produce addresses that
the storage endpoint cannot use.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Storage path
      - Mapping source in Linux 7.1 / AMD GPU Driver (amdgpu) 31.50.0
    * - Local NVMe
      - ``nvme_map_data()`` in `drivers/nvme/host/pci.c <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/nvme/host/pci.c>`__
    * - NVMe/RDMA
      - ``ib_dma_map_sg()`` use in `drivers/nvme/host/rdma.c <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/nvme/host/rdma.c>`__
    * - NVMe/FC
      - ``fc_dma_map_sg()`` in `drivers/nvme/host/fc.c <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/nvme/host/fc.c>`__
    * - NFS/RDMA
      - ``ib_dma_map_sg()`` use in `net/sunrpc/xprtrdma/frwr_ops.c <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/net/sunrpc/xprtrdma/frwr_ops.c>`__
    * - InfiniBand DMA wrapper
      - ``ib_dma_map_sg()`` in `include/rdma/ib_verbs.h <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/include/rdma/ib_verbs.h>`__

Mapping lifetime and completion ordering
-----------------------------------------

Follow this order for every request:

#. Map the P2P pages when the request starts.
#. Keep the mapping valid until the endpoint has completed all DMA for the request.
#. Unmap during request completion, before the result returns up the stack.

The in-tree NVMe PCI driver follows this order and is the reference implementation:

.. list-table::
    :header-rows: 1
    :widths: 20 30 50

    * - Step
      - Function
      - Called from
    * - Map
      - ``nvme_map_data()``
      - ``nvme_prep_rq()``
    * - Unmap
      - ``nvme_unmap_data()``
      - ``nvme_pci_complete_rq()`` (the blk-mq ``.complete`` handler) and ``nvme_pci_complete_batch()`` for batched completions

Because NVMe unmaps during completion, the mapping is already released by the time ``vfs_iocb_iter_read()`` / ``vfs_iocb_iter_write()`` returns to AIS. ``amdgpu`` unpins the buffer only after that.

Do not:

* access or transform the payload from the CPU;
* copy the payload into host bounce buffers;
* reuse a DMA mapping for a later I/O operation;
* program endpoint descriptors from raw PFN/physical addresses instead of the device's DMA mapping.
