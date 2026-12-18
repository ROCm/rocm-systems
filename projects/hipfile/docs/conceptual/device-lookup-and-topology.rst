.. meta::
     :description: How AIS resolves the PCI device behind a storage path and validates PCIe P2P topology before submitting I/O.
     :keywords: ROCm, hipFile, AMD Infinity Storage, AIS, P2PDMA distance, PCI device lookup

.. _ais-device-lookup-and-topology:

==============================================
File-to-PCI-device lookup and P2PDMA distance
==============================================

Before the VFS downcall,
`kfd_ais_rw_file <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L1291>`__
identifies the PCI device(s) associated with the file's storage path. AIS
then calls ``pci_p2pdma_distance()`` for each of those devices and the GPU.
If the backing PCI device(s) cannot be resolved, or the distance check
fails, AIS returns ``-ENODEV`` and no I/O is submitted.

Why lookup is required
====================================

The P2PDMA subsystem needs the GPU and the storage-side PCI device(s) in
order to evaluate the PCIe topology. A successful result is cached per
process-device and peer BDF; later I/O can reuse that result through
`kfd_ais_check_p2p_cached <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L501>`__.

.. warning::

    Issuing an I/O to a device that does not support PCI P2P DMA is not a
    benign failure. The device may accept descriptors containing peer
    addresses that it cannot translate, which can result in undefined
    behavior — including silent data corruption, an unrecoverable device
    hang, or a system hang requiring a reboot. AIS therefore validates the
    storage device before submitting the request rather than relying on the
    device to reject it.

Lookup paths in AMD GPU Driver 31.50.0
=======================================

.. list-table::
    :header-rows: 1
    :widths: 30 35 35

    *   - Storage path
        - Lookup
        - Source
    *   - Local block device or filesystem backed by a block device
        - Walk the block-device parent chain to a PCI device
        - `get_pci_dev_from_file <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L219>`__
    *   - NVMe/RDMA
        - Read the NVMe-oF target address, route it to a network device, and find the NIC's PCI device
        - `get_rdma_nic_pci_dev <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L161>`__
    *   - Device-mapper / LVM
        - Enumerate leaf devices and verify every leaf
        - `get_pci_dev_from_dm <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L742>`__
    *   - NFS / NFS4
        - Resolve each RPC transport to a NIC PCI device and verify every transport
        - `nfs_check_all_transports_p2p <https://github.com/ROCm/amdgpu/blob/releases/amd-31.50/drivers/gpu/drm/amd/amdkfd/kfd_ais.c#L1140>`__

Other storage types fail with ``-ENODEV``.

Unsupported storage devices and topologies
===========================================

ROCm 10.0.0 does not provide a supported mechanism to bypass the topology
lookup or distance check.

If ``amdgpu``/hipFile returns ``-ENODEV`` for a partner's storage device, AMD
must work with the vendor to identify the device and topology and, where
appropriate, add or special-case the lookup. Useful diagnostic information
includes AIS kernel messages and the PCI BDFs of the GPU and storage device
or NIC, together with a full PCI topology (for example ``lspci -tvvv``) so
that the path between the GPU and the storage device can be evaluated.

.. seealso::

    :doc:`validation-and-troubleshooting` for the full list of diagnostic data to capture when reporting an integration failure.
