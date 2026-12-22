.. meta::
   :description: Step-by-step instructions for running ais-check to verify that a system supports hipFile's direct-to-GPU fastpath.
   :keywords: hipFile, ais-check, compatibility, fastpath, O_DIRECT, P2PDMA, ROCm, GPU I/O, AMD

******************************************
Check system compatibility with ais-check
******************************************

The ``ais-check`` tool reports whether the kernel, driver, runtime, and mounted
volumes meet hipFile fastpath requirements. If any component is missing or if
no volume qualifies, hipFile uses the fallback path instead.

``ais-check`` is located under ``tools/ais-check`` in the hipFile source tree
and is installed in the ``bin`` directory of your ROCm installation unless
hipFile was built with ``HIPFILE_INSTALL_TOOLS=OFF``.

``ais-check`` must be run as root to produce accurate information.

.. code:: shell

   sudo ais-check [-v|--verbose] [-q|--quiet]

Optional flags:

| ``-v`` or ``--verbose``: Lists discovered HIP runtime libraries and whether
  each exports AIS symbols.
| ``-q`` or ``--quiet``: Suppresses output and returns only an exit code.

``ais-check`` exits with ``0`` when at least one volume is fastpath capable. It
exits with a non-zero code otherwise. It will also output a short report that
includes a table of mounted volumes and a summary block.

When run with the verbose option, a list of discovered HIP runtime libraries is
also included in the output.

The mounted volumes table indicates whether hipFile can use Fastpath with
each mount point. Each row in the table describes one block-backed or Network
File System (NFS) mount. Pseudo file systems are omitted. A ``HIPFILE``
result of ``yes`` or ``yes*`` satisfies the volume check.

For example, this table shows that ``/``, ``/home``, ``/data``, and
``/mnt/raid10`` are eligible for fastpath, while ``/mnt/raid5`` and
``/mnt/secure`` are not:

.. code-block:: shell-session

   Mounted volumes:
   MOUNTPOINT   FSTYPE          DEVICE                BACKING  O_DIRECT  HIPFILE
   /            ext4 (ordered)  nvme0n1                nvme     yes       yes
   /home        xfs             nvme1n1                nvme     yes       yes
   /data        ext4 (ordered)  dm-0                   lvm      yes       yes
   /mnt/raid10  xfs             md0                    md       yes       yes
   /mnt/raid5   xfs             md1                    md       yes       no
   /mnt/secure  xfs             dm-1                   crypt    yes       no
   /mnt/nfs     nfs4            192.168.2.10:/mnt/nfs  nfs      yes       yes*
   * NFS requires a hardware RDMA NIC

For the mounts shown above, the columns mean the following:

| ``MOUNTPOINT``: Location where the file system is mounted.
| ``FSTYPE``: The file system type. For block-backed mounts, hipFile's Fastpath
  accepts only ``xfs`` or ``ext4`` with ``data=ordered`` journaling. When ext4
  uses the default mode, ``ais-check`` labels it ``ext4 (ordered)``. NFS mounts
  must be mounted with proto=rdma or proto=rdma6 and use a hardware RDMA NIC.
| ``DEVICE``: The underlying block device.
| ``BACKING``: The type of block device or remote protocol that backs the
  mount. For example ``nvme``, ``lvm``, ``md``, ``mpath`` or ``nfs``. Direct
  NVMe backing is required for block-backed mounts, either raw or through LVM
  logical volumes and non-parity MD RAID arrays whose member devices are all
  NVMe. NFS mounts show ``nfs``.
| ``O_DIRECT``: Whether an ``O_DIRECT`` open succeeded on the volume.
| ``HIPFILE``: Will be ``yes`` when the file system qualifies, the backing
  is direct NVMe (raw, or LVM or a non-parity MD RAID array on NVMe), and
  ``O_DIRECT`` works. For an NFS mount using ``proto=rdma`` or ``proto=rdma6``,
  it will be ``yes*``, meaning Fastpath is available only if the client also
  has a hardware RDMA NIC. Will be ``no`` otherwise.

For ``lvm`` and ``md`` backing, ``ais-check`` follows the block stack and
reports the volume as capable only when every layer is an LVM target or an
MD RAID array, every RAID layer runs a pass-through personality (``linear``,
``raid0``, ``raid1``, ``raid10``), and all of the devices underneath them
are NVMe. The LVM target and RAID array can be stacked on each other in
either order. The parity personalities (``raid4``, ``raid5``, ``raid6``)
are always reported as not capable because they stage the transfer in the MD
stripe cache rather than passing it to a member device. This applies to an
LVM RAID logical volume just as it does to an MD array, since LVM implements
a RAID LV with the ``dm-raid`` target, which runs the same personality code.

The RAID level of an LVM volume is not exposed in sysfs. ``ais-check``
reads it from the device-mapper table. When it cannot run ``dmsetup`` with
enough privilege, a RAID LV is reported as ``unverified``. Linear and
striped volumes are classified from sysfs alone and are unaffected.

The ``AIS support in`` table at the end of the report is a final pass or fail
summary. It shows whether the four parts of the fastpath stack are present:
kernel P2PDMA, a HIP runtime with AIS symbols, the amdgpu driver hook, and at
least one qualifying mounted volume. Each line reads ``True`` or ``False``.
hipFile uses fastpath only when all four read ``True``.

.. code-block:: shell-session

   AIS support in:
           Kernel P2PDMA support   : True
           HIP runtime             : True
           amdgpu                  : True
           hipFile-capable volume  : True

| ``Kernel P2PDMA support``: Peer-to-peer DMA between the GPU and storage
  is available. On recent ``amdgpu`` DKMS builds, ``ais-check`` reads
  the AIS capability bit exposed by the KFD topology. On older builds,
  or when the driver version can't be determined, ``ais-check`` looks for
  ``CONFIG_PCI_P2PDMA=y`` in the running kernel's configuration.
| ``HIP runtime``: A discovered HIP runtime library exports
  ``hipAmdFileRead()`` and ``hipAmdFileWrite()``.
| ``amdgpu``: The loaded amdgpu kernel driver exposes ``kfd_ais_rw_file``
  in ``/proc/kallsyms``.
| ``hipFile-capable volume``: At least one row in the mounted volumes table
  has ``HIPFILE`` set to ``yes`` or ``yes*``.

``Kernel P2PDMA support : False`` most often means the distribution's kernel
was built without ``CONFIG_PCI_P2PDMA``. For example, the Ubuntu 22.04 LTS
default 5.15 kernel is not built with ``CONFIG_PCI_P2PDMA``. For that case,
including how to boot a kernel that has the option,
see :ref:`hipfile-ubuntu-2204-fastpath`. To check the running kernel on another
distribution, see :ref:`hipfile-check-p2pdma`. For the list of tested
distribution kernels, see :doc:`/reference/hipFile-kernel-p2pdma-support`.

.. note::

   hipFile's fastpath is only supported on GPU physical functions (PFs). When a
   GPU is an SR-IOV virtual function (VF), the fastpath is disabled and I/O falls
   back to the compatibility path. ``ais-check`` uses ``amd-smi`` to detect VFs.
   If ``amd-smi`` is not installed, the check is skipped. If a VF is present,
   ``amd-smi`` will print a warning to stderr. This warning won't affect the exit
   code. VFs can be identified by a device name that ends in ``VF``, such as
   ``AMD Instinct MI300X VF``.

