.. meta::
  :description: rocSHMEM intra-kernel networking runtime for AMD dGPUs on the ROCm platform.
  :keywords: rocSHMEM, API, ROCm, documentation, HIP, Networking, Communication

.. _rocshmem-api-init:

---------------------------------------
Library setup, exit, and query routines
---------------------------------------

ROCSHMEM_INIT
-------------

.. cpp:function:: __host__ void rocshmem_init(void)

  :Parameters: None.
  :returns: None.

**Description:**
This routine initializes the rocSHMEM library and underlying transport layer.
Before ``rocshmem_init`` is called,
you must select the device that this PE is associated to by calling
`hipSetDevice
<https://rocm.docs.amd.com/projects/HIP/en/docs-6.0.0/doxygen/html/group___device.html#ga43c1e7f15925eeb762195ccb5e063eae>`_.

.. WARNING::
   Routine `rocshmem_wg_init` has been deprecated.

.. cpp:function:: [[deprecated]] __device__ void rocshmem_wg_init(void)

  :Parameters: None.
  :returns: None.

**Description:**
This routine has been deprecated, please do not use.
This routine initializes device-side rocSHMEM resources.
It must be called before any threads in this work-group invoke other rocSHMEM functions.
It must be called collectively by all threads in the work-group.

ROCSHMEM_FINALIZE
-----------------
.. cpp:function:: __host__ void rocshmem_finalize(void)

  :Parameters: None.
  :returns: None.

**Description:**
This routine finalizes the rocSHMEM library.

.. WARNING::
   Routine `rocshmem_wg_finalize` has been deprecated.

.. cpp:function:: [[deprecated]] __device__ void rocshmem_wg_finalize(void)

  :Parameters: None.
  :returns: None.

**Description:**
This routine has been deprecated, please do not use.
This routine finalizes device-side rocSHMEM resources.
It must be called before work-group completion if the work-group also called ``rocshmem_wg_init``.
It must be called collectively by all threads in the work-group.

ROCSHMEM_INIT_ATTR
------------------
.. cpp:function:: __host__ int rocshmem_init_attr(unsigned int flags, rocshmem_init_attr_t *attr)

  :param flags: The initialization method to be used.
  :param attr:  Attribute structure specifying input characteristics.

  :returns int: Returns ``0`` on success; otherwise, returns a nonzero value.

**Description:**
This routine initializes the rocSHMEM runtime and underlying transport layer using
the provided mode and attributes.
The parameter ``flags`` can be either
``ROCSHMEM_INIT_WITH_UNIQUEID`` or ``ROCSHMEM_INIT_WITH_MPI_COMM``.

.. note::

  When using the VMM POSIX memory allocator (``ROCSHMEM_HEAP_ALLOCATOR_TYPE=vmm_posix``),
  you must use ``ROCSHMEM_INIT_WITH_UNIQUEID`` initialization.
  MPI-based initialization (``ROCSHMEM_INIT_WITH_MPI_COMM``) is not compatible
  with the VMM POSIX allocator and will result in a runtime error.

ROCSHMEM_GET_UNIQUEID
---------------------
.. cpp:function:: __host__ int rocshmem_get_uniqueid(rocshmem_uniqueid_t *uid)

  :param uid: Pointer to a unique ID handle.
  :returns:   Returns ``0`` on success; otherwise, returns a nonzero value.

**Description:**
This routine returns a unique ID.

ROCSHMEM_SET_ATTR_UNIQUEID_ARGS
-------------------------------
.. cpp:function:: __host__ int rocshmem_set_attr_uniqueid_args(int rank, int nranks, rocshmem_uniqueid_t *uid, rocshmem_init_attr_t *attr)

  :param rank:   Rank of the calling process.
  :param nranks: Number of PEs.
  :param uid:    Unique ID used to identify the group processes.
  :param attr:   Attribute structure to be passed to ``rocshmem_init_attr_t``.

  :returns:      Returns ``0`` on success; otherwise, returns a nonzero value.

**Description:**
This routine initializes the ``rocshmem_init_attr_t`` struct.

ROCSHMEM_SET_ENCRYPTION
-----------------------
.. cpp:function:: __host__ int rocshmem_set_encryption(const rocshmem_encryption_config_t *config)

  :param config: Configuration initialized with ``ROCSHMEM_ENCRYPTION_CONFIG_INITIALIZER``, or
                 ``nullptr`` (equivalent to ``ROCSHMEM_ENCRYPTION_MODE_NONE``).

  :returns:      Returns ``ROCSHMEM_SUCCESS`` on success; ``ROCSHMEM_ERROR`` if the configuration is
                 invalid, TLS support is unavailable, or rocSHMEM is already initialized.

**Description:**
This routine selects how the TCP bootstrap used by ``rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, ...)``
is protected. With ``ROCSHMEM_ENCRYPTION_MODE_PSK``, every bootstrap connection is authenticated and
encrypted with TLS 1.3 keyed by ``config->psk``, a NUL-terminated secret of at least
``ROCSHMEM_ENCRYPTION_PSK_MIN_BYTES`` (32) bytes. Every rank must set the same secret, and must call
this routine before ``rocshmem_init_attr``. ``ROCSHMEM_ENCRYPTION_MODE_NONE`` (the default) uses the
plaintext bootstrap.

This routine does not affect MPI-based initialization or the RDMA and GPU-to-GPU data paths.
It requires a rocSHMEM build with ``-DROCSHMEM_TLS_BACKEND=OPENSSL3`` and ``libssl.so.3`` at runtime;
use ``rocshmem_encryption_supported`` to check beforehand.
For details, see :ref:`rocshmem-securing-bootstrap`.

ROCSHMEM_ENCRYPTION_SUPPORTED
-----------------------------
.. cpp:function:: __host__ int rocshmem_encryption_supported()

  :returns: A ``rocshmem_encryption_support_t`` value:

            * ``ROCSHMEM_ENCRYPTION_SUPPORTED`` (``0``): TLS 1.3 bootstrap encryption can be used.
            * ``ROCSHMEM_ENCRYPTION_NOT_BUILT`` (``1``): rocSHMEM was built without
              ``-DROCSHMEM_TLS_BACKEND=OPENSSL3``.
            * ``ROCSHMEM_ENCRYPTION_RUNTIME_UNAVAILABLE`` (``2``): the OpenSSL 3 runtime libraries
              (``libssl.so.3`` and ``libcrypto.so.3``) cannot be loaded or used on this node.

**Description:**
This routine reports whether ``rocshmem_set_encryption`` with ``ROCSHMEM_ENCRYPTION_MODE_PSK`` can
succeed in this process, and if not, why. It can be called at any time, before or after
initialization, and never logs an error, so applications can use it to decide whether to request
bootstrap encryption.

.. note::

  ``ROCSHMEM_ENCRYPTION_SUPPORTED`` is ``0``. Compare the result with the named constants instead of
  testing it as a boolean.

ROCSHMEM_N_PES
--------------

.. cpp:function:: __host__ int rocshmem_n_pes(void)

  :Parameters: None.
  :returns: Total number of PEs.

**Description:**
This routine queries the total number of PEs.
It can be called before ``rocshmem_init``.

.. cpp:function:: __device__ int rocshmem_n_pes(void)
.. cpp:function:: __device__ int rocshmem_ctx_n_pes(rocshmem_ctx_t ctx)

  :param ctx: GPU side context handle.
  :returns: Total number of PEs.

**Description:**
This routine queries the total number of PEs for a given context.
It can be called per thread with no performance penalty.

ROCSHMEM_MY_PE
--------------

.. cpp:function:: __host__ int rocshmem_my_pe(void)

  :Parameters: None.
  :returns: PE ID of the caller.

**Description:**
This routine queries the PE ID of the caller.
It can be called before ``rocshmem_init``.

.. cpp:function:: __device__ int rocshmem_my_pe(void)
.. cpp:function:: __device__ int rocshmem_ctx_my_pe(rocshmem_ctx_t ctx)

  :param ctx: GPU side context handle.
  :returns: PE ID of the caller.

**Description:**
This routine queries the PE ID of the caller.
It can be called per thread with no performance penalty.

ROCSHMEM_INFO_GET_VERSION
-------------------------

.. cpp:function:: __host__ void rocshmem_info_get_version(int *major, int *minor)

  :param major: Returns ``ROCSHMEM_MAJOR_VERSION``.
  :param minor: Returns ``ROCSHMEM_MINOR_VERSION``.
  :returns: None.

**Description:**
This routine returns the major and minor version of the OpenSHMEM
specification that this library implements.  Upon return, ``major``
and ``minor`` contain ``ROCSHMEM_MAJOR_VERSION`` and
``ROCSHMEM_MINOR_VERSION``, respectively.

ROCSHMEM_INFO_GET_NAME
----------------------

.. cpp:function:: __host__ void rocshmem_info_get_name(char *name)

  :param name: Buffer of at least ``ROCSHMEM_MAX_NAME_LEN`` bytes.
               Receives ``ROCSHMEM_VENDOR_STRING``.
  :returns: None.

**Description:**
This routine returns the vendor-defined string associated with this
library.  The string is copied into the ``name`` argument, which must
be able to hold at least ``ROCSHMEM_MAX_NAME_LEN`` bytes.  The string
is null-terminated and contains the value of ``ROCSHMEM_VENDOR_STRING``.

ROCSHMEM_VENDOR_GET_VERSION_INFO
--------------------------------

.. cpp:function:: __host__ void rocshmem_vendor_get_version_info(int *major, int *minor, int *patch)

  :param major: Returns ``ROCSHMEM_VENDOR_MAJOR_VERSION``.
  :param minor: Returns ``ROCSHMEM_VENDOR_MINOR_VERSION``.
  :param patch: Returns ``ROCSHMEM_VENDOR_PATCH_VERSION``.
  :returns: None.

**Description:**
This routine returns the vendor-specific version of rocSHMEM.  Upon
return, ``major``, ``minor``, and ``patch`` contain
``ROCSHMEM_VENDOR_MAJOR_VERSION``, ``ROCSHMEM_VENDOR_MINOR_VERSION``,
and ``ROCSHMEM_VENDOR_PATCH_VERSION``, respectively.

ROCSHMEM_PTR
--------------

.. cpp:function:: __host__ void* rocshmem_ptr(const void *dest, int pe);
.. cpp:function:: __device__ void* rocshmem_ptr(const void *dest, int pe);

  :param dest: Local symmetric heap allocation pointer for current PE.
  :param pe:   Remote PE.
  :returns:    Returns remote symmetric heap device pointer from host-side API.
               ``NULL`` is returned if a valid device pointer cannot be provided.
               This pointer can be used to issue load/store from custom kernels
               instead of using rocshmem device side get/put APIs for RMA operations.

**Description:**
This routine queries rocSHMEM remote symmetric heap pointer.
