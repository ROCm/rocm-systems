.. meta::
     :description: The AIS system model and the end-to-end hipFile call path, from hipFileRead/hipFileWrite down to the VFS downcall.
     :keywords: ROCm, hipFile, AMD Infinity Storage, AIS, call path, system model, XGMI

.. _ais-architecture-and-call-path:

====================================
Architecture and call path
====================================

This page describes how AIS moves data between a storage device and GPU memory: the kernel P2P memory model ``amdgpu`` registers at initialization, the ``hipFileRead``/ ``hipFileWrite`` entry points applications call, and the full call path from ROCm user space through the AMD GPU Kernel driver (``amdgpu``) down to the VFS boundary that storage drivers operate under. The device-lookup, DMA-mapping, and requirements pages that follow all build on the model described here.

System model
====================================

During AMD Infinity Storage (AIS) initialization, ``amdgpu`` calls ``pci_p2pdma_add_resource()`` for the
GPU VRAM BAR. The call creates a ``ZONE_DEVICE`` region for the BAR and creates ``MEMORY_DEVICE_PCI_P2PDMA`` ``struct page`` objects covering the region. These pages describe the PCI device memory in the GPU VRAM BAR, but does not describe the host DRAM.

There can be two I/O failure stages:

- **Before submission:** AIS cannot map the file to the appropriate PCI device(s), or ``pci_p2pdma_distance()`` rejects the device pair. The request does not reach Virtual File System (), and no I/O is submitted.
- **After submission:** The request reaches the storage stack, where the driver must map and execute it correctly.

End-to-end path
====================================

hipFile exposes two synchronous entry points for GPU-direct storage I/O:

.. code-block:: c

    /// Read data from file to GPU buffer
    ssize_t hipFileRead(hipFileHandle_t fh, void *buffer_base, size_t size,
                        hoff_t file_offset, hoff_t buffer_offset);

    /// Write data from GPU buffer to file
    ssize_t hipFileWrite(hipFileHandle_t fh, void *buffer_base, size_t size,
                        hoff_t file_offset, hoff_t buffer_offset);

An application calls ``hipFileRead`` or ``hipFileWrite``. The request
descends through the ROCm stack into ``amdgpu``. ``amdgpu`` then:

#. Resolves the device(s) backing the file. ``amdgpu`` returns ``-ENODEV`` if:

   a. the backing device(s) cannot be resolved, or
   b. a backing device is not a PCI NVMe or PCI RDMA device.

#. Ensures that the GPU buffer is pinned and cannot be migrated for the duration of the VFS downcall.
#. Builds a ``bio_vec`` containing P2P pages and an ``ITER_BVEC`` ``iov_iter``.
#. Calls ``vfs_iocb_iter_read`` or ``vfs_iocb_iter_write``.
#. The filesystem, block, and storage transport layers map the pages for the storage device and perform DMA.
#. After completion, the storage mapping is released and ``amdgpu`` can unpin the buffer.

Call path
==============

The following diagram traces a single ``hipFileRead``/ ``hipFileWrite`` call from ROCm user space through ``amdgpu`` to the VFS downcall, naming the kernel functions involved at each step:

.. image:: ../data/conceptual/hipfile-ais-callpath.svg
   :alt: hipFile/AIS call path
   :width: 800px
   :align: center

The partner-relevant boundary is at and below the VFS downcall. ``amdgpu`` supplies the storage stack with an iterator of P2P pages. However it does not program storage-device descriptors.

.. note::

    In `AMD GPU Driver 31.50.0 <https://instinct.docs.amd.com/projects/amdgpu-docs/en/docs-31.50.0/documentation/release-notes.html>`_, AIS initialization requires ``CONFIG_PCI_P2PDMA`` and a PCIe Large BAR discrete GPU. APUs, small-BAR GPUs, and SR-IOV VFs do not register VRAM through this P2P path.

.. seealso::

    :doc:`upcoming-changes` for planned AIS support on XGMI-connected GPUs. The content is informational only and is not part of the ROCm 10.0.0 bundled with AMD GPU Drive 31.50.0, integration contract described on this page.
