  .. meta::
     :description: How to diagnose AIS integration failures and validate a storage driver against AIS.
     :keywords: ROCm, hipFile, AMD Infinity Storage, AIS, troubleshooting, validation, ENODEV

.. _ais-validation-and-troubleshooting:

====================================
Validation and troubleshooting
====================================

This page covers two related tasks: diagnosing why an AIS integration fails, and validating that a working integration behaves correctly. Use the failure taxonomy below to narrow down where in the call path a problem occurred, then run the validation checklist to confirm your storage driver meets the contract described in the preceding pages.

Diagnosing integration failures
====================================

Use kernel messages to distinguish these stages:

#. **Lookup failure:** AIS could not identify supported PCI device(s) for the storage path. No I/O is submitted.
#. **Distance failure:** the PCI device(s) were identified, but ``pci_p2pdma_distance()`` rejected the device pair. No I/O is submitted.
#. **VFS or device failure:** the request was submitted, but mapping or I/O failed later.

For joint AMD/vendor investigation, capture the AIS kernel messages, GPU
BDF, storage-device or NIC BDF, full PCI topology, ROCm/AMD GPU Driver version,
kernel version, and storage-driver/firmware version.

Partner validation
====================================

Partner validation should focus on the vendor's storage path after AIS
submits the request:

- Run direct read and write tests and verify payload correctness end-to-end.
- Exercise multiple transfer sizes and offsets that meet the storage device and filesystem direct-I/O alignment requirements.
- Exercise transfers that produce **multi-segment DMA mappings**:

  - You cannot request a specific ``bio_vec`` count directly. AIS builds one entry per contiguous VRAM range backing the GPU buffer, and a single ``bio_vec`` can span many pages.
  - Use large GPU allocations and large transfers to produce multiple segments. Any transfer larger than the device's maximum DMA segment size forces multiple segments, regardless of the ``bio_vec`` count.
  - Confirm by instrumenting the DMA-mapping path and observing more than one segment for the request.

- Verify that each request is mapped and unmapped exactly once and that no mapping is retained after completion. The NVMe PCI driver is the reference: it maps in ``nvme_prep_rq()`` and unmaps in ``nvme_pci_complete_rq()`` on every I/O.
- Verify repeated I/O, mixed reads and writes, and relevant queue depths without data corruption, device reset, or timeout.
- Confirm that the fast path does not invoke a CPU payload-copy or data-transformation path.

Topology lookup and ``pci_p2pdma_distance()`` behavior are owned jointly
with AMD. A partner should report an early ``-ENODEV`` with the diagnostic
information listed above; the partner is not expected to alter or bypass
the checks.

.. seealso::

    :doc:`../troubleshooting/known-issues`, :doc:`../troubleshooting/troubleshooting`, and :doc:`../troubleshooting/limitations` for guidance on other generic troubleshooting, known issues, and limitations when using hipFile.

