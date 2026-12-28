.. meta::
   :description: Limitations of hipFile's direct GPU-to-storage I/O path.
   :keywords: hipFile, limitations, NVMe, direct storage, GPU I/O, compat mode

**********************************
Limitations
**********************************

hipFile requires a Linux kernel built with ``CONFIG_PCI_P2PDMA=y``. On a kernel
without peer-to-peer DMA support, hipFile always goes to fallback mode,
regardless of the storage configuration. See :ref:`hipfile-kernel-p2pdma`.

hipFile doesn't support the fastpath on Windows Subsystem for Linux (WSL2). On
WSL2, the ROCm runtime accesses the GPU through the DirectX graphics kernel
driver (``/dev/dxg``) instead of the amdgpu driver, and that path doesn't
implement AMD Infinity Storage.

hipFile also requires a direct path from the GPU to the storage device. A
block-backed filesystem must reside on an NVMe device or its partition,
or be stacked on it through LVM or MD software RAID. Alternatively,
for storage accessed over NVMe-oF, use the RDMA transport described in
:doc:`/how-to/setup-nvmeof`. Any other interposing block layer between the
filesystem and the device breaks the direct path and forces a fallback to
compatibility mode. This includes, but is not limited to:

- multipath
- dm-crypt (encrypted volumes)
- parity RAID (RAID 4, RAID 5, RAID 6), whether MD or LVM RAID
- loopback devices

NFS mounts must be mounted with ``proto=rdma`` or ``proto=rdma6`` and use
a hardware RDMA NIC.

LVM logical volumes
===================

Logical Volume Manager (LVM) volumes are supported for the fastpath when their
underlying physical volumes are all NVMe devices. A volume whose physical
volumes include any non-NVMe or multipath device falls back to compatibility
mode.

This includes RAID logical volumes, with the same restrictions as apply to MD
arrays.

LVM implements a RAID LV with the ``dm-raid`` target, which
runs the MD personality code. A RAID LV qualifies for the fastpath only when
it uses a pass-through RAID level (``raid0``, ``raid1``, or ``raid10``) and
every member resides on an NVMe physical volume. A parity RAID LV
(``raid4``, ``raid5``, ``raid6``) falls back to compatibility mode, as does a
volume with any member on a non-NVMe physical volume.

Use the following command to check the level of a RAID LV::

   lvs -o lv_name,segtype vg

``ais-check`` reads the same information from the device-mapper table and needs
the privileges ``dmsetup`` requires. Without these privileges, ``ais-check``
reports a RAID LV as ``unverified``. Plain linear and striped volumes are
unaffected.

MD software RAID
================

MD software RAID arrays (``mdadm``, ``/dev/md*``) are supported for the
fastpath when both of the following hold:

- The array runs one of the pass-through personalities, ``linear``, ``raid0``,
  ``raid1``, or ``raid10``, and
- Every member device of the array is an NVMe device.

The pass-through personalities remap the original request onto a member device
without interposing a buffer, so the direct path survives. An array with any
non-NVMe or multipath member falls back to compatibility mode. Because reads
from a mirrored array can be served by any mirror, and different regions of a
striped array reside on different members, a single unsupported member
disqualifies the whole array.

The parity personalities, ``raid4``, ``raid5``, and ``raid6``, are not
supported and always fall back to compatibility mode even when every member is
an NVMe device. They route the transfer through the MD stripe cache to
compute parity, copying it into host memory instead of handing the original
request to a member device, so there is no direct path left to use. This is the
same code an LVM parity RAID LV runs, which is why both are excluded. The same
applies to any other personality, such as ``faulty`` or ``multipath``.

Use the following command to check the personality of an array::

   cat /sys/block/md0/md/level

Stacking LVM and MD RAID
========================

LVM and MD RAID can be combined in either order, to any depth, as long as every
RAID layer uses a pass-through level and every device at the bottom of the
stack is an NVMe device. An LVM volume group built on MD arrays, or an MD array
assembled from logical volumes, both keep the direct path. Inserting any other
layer anywhere in the stack, such as multipath, dm-crypt, or a parity array,
forces the fallback to compatibility mode.

Run ``ais-check`` to see how a given mount is classified. For more information,
see :doc:`/how-to/checking-system-compatibility`.

File types
==========

``hipFileHandleRegister()`` only registers regular files and block devices.
For any other type of file, such as a directory, a pipe or FIFO, a socket, or
a character device, it returns ``hipFileInvalidFileType``. For more
information, see :doc:`/reference/hipFile-file-registration`.

Open flags
==========

``hipFileHandleRegister()`` doesn't register a file that's open with
``O_APPEND``, whatever its access mode, and returns
``hipFileInvalidFileOpenFlag``. Linux writes to an ``O_APPEND`` file at its end
rather than at the offset requested.

Setting ``O_APPEND`` on the file descriptor while the file is registered, such
as with ``fcntl(F_SETFL)``, is an error that hipFile doesn't detect. It only
checks for ``O_APPEND`` at registration, so writes can then go to the end of
the file rather than to the offset requested. This includes setting it through
another descriptor that shares the same open file description, such as one
made with ``dup()``. For more information, see
:doc:`/reference/hipFile-file-registration`.

File descriptor limits
======================

hipFile opens file descriptors of its own, which count toward the process's
open file limit (``RLIMIT_NOFILE``):

- ``hipFileHandleRegister()`` opens a second file descriptor for each
  registered file, one with ``O_DIRECT`` and one without. It is closed by
  ``hipFileHandleDeregister()``. For more information, see
  :doc:`/reference/hipFile-file-registration`.
- hipFile also opens file descriptors internally, some for the lifetime of
  the process and some only temporarily.

If the process reaches its open file limit, or the system-wide limit is
reached, hipFile API calls that need a new file descriptor, such as
``hipFileHandleRegister()``, return ``hipFileGetNewFDFailed``.

To register a large number of files, allow about two file descriptors per
registered file plus the descriptors the application uses itself. Check the
current limits with:

.. code-block:: text

  $ ulimit -Sn
  $ ulimit -Hn

The soft limit can be raised up to the hard limit, for example with
``ulimit -n <limit>`` before starting the application.

Host memory buffers
===================

Asynchronous I/O doesn't support a buffer registered from host memory with
``hipFileBufRegister()``. ``hipFileReadAsync()`` and ``hipFileWriteAsync()``
return ``hipFileAsyncNotSupported`` for a host buffer; use ``hipFileRead()``
and ``hipFileWrite()`` instead.
