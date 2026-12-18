.. meta::
     :description: Planned AIS support for XGMI-connected GPUs. Informational only, not part of the ROCm 10.0.0 (AMD GPU Drive 31.50.0) integration contract.
     :keywords: ROCm, hipFile, AMD Infinity Storage, AIS, XGMI, upcoming changes, roadmap, MEMORY_DEVICE_COHERENT, MEMORY_DEVICE_GENERIC

.. _ais-upcoming-changes:

==========================
Upcoming changes
==========================

.. important::

    This section previews planned XGMI support. It is not part of the ROCm 10.0.0 bundled with AMD GPU Driver 31.50.0 integration contract.

XGMI-connected GPUs
------------------------------------

On an XGMI-connected GPU, GPU memory is exposed in a system physical address
range mapped to VRAM rather than through a PCIe BAR. Consequently, this path
does not use the Linux PCI P2P memory-registration mechanism described elsewhere in this guide.

XGMI I/O path
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The XGMI I/O path retains the same general flow as the PCIe path:

#. A client calls ``hipFileRead`` or ``hipFileWrite``.
#. The request descends through the ROCm user space stack (HIP Runtime → ROCr Runtime / HSA → libhsakmt) and enters ``amdgpu`` through the AIS ioctl, where it is handled by the amdkfd ioctl handler.
#. ``amdgpu`` resolves the file to the PCI device or devices responsible for the storage path.
#. ``amdgpu`` validates that those devices can safely access the GPU-memory system physical address range. If a device cannot be resolved or fails this check, AIS returns an error and no I/O is submitted.
#. ``amdgpu`` ensures that the GPU buffer is pinned for the duration of the VFS downcall, constructs a ``bio_vec`` array containing ``MEMORY_DEVICE_COHERENT`` or ``MEMORY_DEVICE_GENERIC`` pages, and submits it through an ``ITER_BVEC`` iterator to ``vfs_iocb_iter_read`` or ``vfs_iocb_iter_write``.
#. The filesystem or block layer converts the iterator into the request and ``bio`` structures used by the storage stack.
#. The storage driver maps the request with the normal DMA API for the device performing the transfer.
#. The device performs DMA directly to or from the GPU-memory system physical address range.
#. The mapping is released during request completion, before control returns to amdgpu.
#. ``amdgpu`` unpins the buffer, and the result is returned up through the ROCm stack to ``hipFileRead`` / ``hipFileWrite``.

Although the I/O path is otherwise similar, the memory and topology models differ:

.. list-table::
    :header-rows: 1
    :widths: 50 50

    * - PCIe-connected GPU
      - CPU-XGMI-connected GPU
    * - GPU VRAM is exposed through a PCIe Large BAR.
      - GPU VRAM is exposed through an XGMI-backed system physical address range.
    * - ``pci_p2pdma_add_resource()`` creates ``MEMORY_DEVICE_PCI_P2PDMA`` pages.
      - ``amdgpu`` creates ``MEMORY_DEVICE_COHERENT`` or ``MEMORY_DEVICE_GENERIC`` pages.
    * - ``pci_p2pdma_distance()`` validates PCI P2P reachability.
      - ``amdgpu`` uses an XGMI-specific topology and reachability check; PCI P2P distance is not applicable.
    * - The iterator contains ``MEMORY_DEVICE_PCI_P2PDMA`` pages.
      - The iterator contains ``MEMORY_DEVICE_COHERENT`` or ``MEMORY_DEVICE_GENERIC`` pages.

Storage-Driver implications
-----------------------------

The storage-driver contract remains largely unchanged:

* Preserve the pages supplied through the ITER_BVEC path.
* Map them with the DMA API for the NVMe controller, RNIC, FC HBA, or other endpoint performing DMA.
* Use only the DMA addresses returned by that mapping.
* Keep the mapping valid until all device DMA has completed.
* Unmap the request during completion.
* Do not cache mappings or derive hardware addresses directly from PFNs.

Storage drivers must not assume that every hipFile page is a ``MEMORY_DEVICE_PCI_P2PDMA`` page. Future XGMI support will supply ``MEMORY_DEVICE_COHERENT`` or ``MEMORY_DEVICE_GENERIC`` pages while retaining the same VFS and DMA-mapping interfaces. The precise page type, topology validation, supported storage paths, and release baseline will be documented when XGMI support is finalized.
