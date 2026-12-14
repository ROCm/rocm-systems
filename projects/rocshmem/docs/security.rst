.. meta::
  :description: rocSHMEM security model, bootstrap network exposure, and how to authenticate the TCP bootstrap with a pre-shared key
  :keywords: rocSHMEM, security, bootstrap, TLS, PSK, authentication, trust model

.. _rocshmem-security:

****************************
Security considerations
****************************

rocSHMEM is a high-performance communication library designed to run inside a
cluster whose network is trusted. This page describes what rocSHMEM does and does
not protect, how it exposes itself on the network, and how to authenticate the TCP
bootstrap with a pre-shared key (PSK).

Trust model
===========

rocSHMEM assumes that:

* every process that takes part in a job belongs to the same user and job, and
* the networks it uses for bootstrap and for data movement are reachable only by
  trusted hosts. Typically this is a private cluster fabric, isolated from user-facing,
  management, and public networks.

Under these assumptions, rocSHMEM favors performance. The RDMA, GPU-to-GPU (XGMI
and PCIe peer-to-peer), and IPC data paths are **neither encrypted nor
authenticated**, and no rocSHMEM setting changes that. This is the same posture as
other GPU communication libraries such as NCCL and RCCL. It is the operator's
responsibility to run rocSHMEM on a network that matches these assumptions.

Communication paths
===================

.. list-table::
    :header-rows: 1
    :widths: 25 35 40

    * - Path
      - Used by
      - Protection
    * - MPI-based initialization
      - ``rocshmem_init()``, ``rocshmem_init_attr(ROCSHMEM_INIT_WITH_MPI_COMM, ...)``
      - Whatever the MPI library and launcher provide. rocSHMEM does not open its own
        bootstrap sockets on this path.
    * - TCP bootstrap
      - ``rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, ...)``
      - Plaintext by default. Optionally authenticated and encrypted with TLS 1.3 and a
        PSK. See :ref:`rocshmem-securing-bootstrap`.
    * - Data path (RDMA, GPU-to-GPU, IPC)
      - All one-sided and collective operations
      - None. Relies on network isolation.

The TCP bootstrap carries more than the initial rendezvous. Backends also use it
during initialization to exchange the information that sets up the data path, such
as queue-pair parameters, memory registration keys, and remote heap addresses.
Protecting the bootstrap therefore also protects the integrity of that setup
information, even though the data path itself stays unprotected.

TCP bootstrap network exposure
==============================

Listening sockets
-----------------

Bootstrap sockets bind to the address of one specific network interface, never to
the wildcard address (``0.0.0.0`` / ``::``). The port is an ephemeral port chosen by
the kernel.

Listeners opened by other libraries
-----------------------------------

A rocSHMEM process also contains MPI and UCX, which open their own network
listeners for their transports and runtime. Some of these listen on all
interfaces (``0.0.0.0`` or ``::``). For example, with UCX's InfiniBand transport
a listener is created by the verbs stack when devices are probed, and Open
MPI's TCP components listen on all interfaces unless they are restricted.

These listeners are not part of the rocSHMEM bootstrap. They are not covered
by ``ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME`` or by the bootstrap pre-shared key, and
they are outside the scope of this page. Restrict them through MPI and UCX
configuration, for example Open MPI's ``btl_tcp_if_include`` and
``oob_tcp_if_include`` parameters or UCX's ``UCX_NET_DEVICES``, as described in
the documentation of those libraries.

Interface selection
-------------------

If ``ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME`` is not set, rocSHMEM picks the first
interface that is not loopback or Docker, and falls back to Docker and then to
loopback. On a host whose first such interface is a management or public network,
the bootstrap would listen there.

.. important::

  Set ``ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME`` to the private cluster fabric interface
  for every job that uses ``ROCSHMEM_INIT_WITH_UNIQUEID``. For example:

  .. code-block:: bash

    export ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME=ib0

  Where possible, also restrict the ephemeral port range on that interface to cluster
  hosts with a host or network firewall.

The job identifier is not authentication
----------------------------------------

The unique ID returned by ``rocshmem_get_uniqueid()`` contains a random 64-bit
value that every bootstrap connection presents. Without a PSK, this value travels in
plaintext on every bootstrap connection. Anyone who can observe the bootstrap
network learns it, and anyone who knows it can impersonate a rank. Treat it as a
job identifier that prevents accidental cross-talk between jobs, not as a security
control.

A connection that presents a wrong identifier, sends malformed data, closes early,
or stalls is dropped without affecting the job.

.. _rocshmem-securing-bootstrap:

Securing the TCP bootstrap with a pre-shared key
================================================

When every rank installs the same secret with ``rocshmem_set_encryption()`` before
``rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, ...)``, every TCP bootstrap
connection runs TLS 1.3 with an external pre-shared key:

* **Mutual authentication.** Both ends must prove they hold the key. A peer that
  cannot is disconnected, and the job keeps serving legitimate ranks.
* **Confidentiality and integrity** of all bootstrap traffic, including the job
  identifier and the data-path setup information described above.
* **Forward secrecy.** Every connection also performs an ephemeral (EC)DHE key
  exchange, so a key disclosed later does not decrypt previously recorded traffic.

The protocol is TLS 1.3 only with the ``TLS_AES_128_GCM_SHA256`` cipher suite. The
TLS PSK is derived from your secret with HKDF-SHA256, so the secret itself is never
used directly as TLS key material.

Requirements
------------

* rocSHMEM built with ``-DROCSHMEM_TLS_BACKEND=OPENSSL3``. This needs the OpenSSL 3
  development headers at build time only. See :ref:`install-rocshmem`.
* ``libssl.so.3`` and ``libcrypto.so.3`` available at runtime on every node. They are
  loaded on first use, and rocSHMEM does not link against them.

``rocshmem_encryption_supported()`` reports whether both requirements are met
on the current node, and if not, which one is missing
(``ROCSHMEM_ENCRYPTION_NOT_BUILT`` or ``ROCSHMEM_ENCRYPTION_RUNTIME_UNAVAILABLE``). If either is missing, ``rocshmem_set_encryption()`` returns
``ROCSHMEM_ERROR`` with an error message that names the cause, and rocSHMEM never
falls back to an unauthenticated bootstrap. Bootstrap encryption is off unless
the application requests it, so applications that never call
``rocshmem_set_encryption()`` do not need OpenSSL at runtime.

Usage
-----

.. code-block:: cpp

  int support = rocshmem_encryption_supported();
  if (support != ROCSHMEM_ENCRYPTION_SUPPORTED) {
    // ROCSHMEM_ENCRYPTION_NOT_BUILT or ROCSHMEM_ENCRYPTION_RUNTIME_UNAVAILABLE:
    // fail, or choose to run without encryption by not calling
    // rocshmem_set_encryption().
  }

  rocshmem_encryption_config_t cfg = ROCSHMEM_ENCRYPTION_CONFIG_INITIALIZER;
  cfg.mode = ROCSHMEM_ENCRYPTION_MODE_PSK;
  cfg.psk = secret;  // NUL-terminated, at least 32 bytes, identical on every rank
  if (rocshmem_set_encryption(&cfg) != ROCSHMEM_SUCCESS) {
    // TLS unavailable or invalid configuration: do not continue unauthenticated
  }

  rocshmem_init_attr_t attr;
  rocshmem_set_attr_uniqueid_args(rank, nranks, &uid, &attr);
  rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, &attr);

``rocshmem_set_encryption()`` must be called before ``rocshmem_init_attr()``; calls
made after initialization are rejected. Passing ``nullptr`` or
``ROCSHMEM_ENCRYPTION_MODE_NONE`` restores the default plaintext bootstrap.

Choosing and distributing the secret
------------------------------------

* Use at least 32 bytes from a cryptographically secure source, for example
  ``openssl rand -base64 48``. Generate a new secret per job.
* Distribute it the way the job's other secrets are distributed, through a channel
  that only the job's processes can read, such as a file readable only by the job
  owner, or the launcher's or scheduler's secret store.
* Do not put the secret on a command line, where other users can see it through the
  process list. rocSHMEM deliberately does not read the secret from an environment
  variable.

What a PSK does not cover
-------------------------

* The RDMA, GPU-to-GPU, and IPC data paths. See `Trust model`_.
* MPI-based initialization, which does not use the TCP bootstrap.
* Network listeners opened by MPI or UCX in the same process. See
  `Listeners opened by other libraries`_.
* Denial of service. An attacker who can reach the bootstrap port can still open
  connections. Each connection that fails to authenticate is dropped within
  ``ROCSHMEM_BOOTSTRAP_HANDSHAKE_TIMEOUT`` (one second by default), but the
  connection attempts themselves are not prevented.

Troubleshooting
---------------

* ``rocshmem_set_encryption: bootstrap encryption is not available: ...``: the
  message names the cause. Either rocSHMEM was built without
  ``-DROCSHMEM_TLS_BACKEND=OPENSSL3``, or the OpenSSL 3 runtime library named in
  the message (``libssl.so.3`` or ``libcrypto.so.3``) is not installed on that
  node.

* ``TLS handshake with <address> failed; is the same pre-shared key set on every
  rank?``: a rank holds a different secret.
* ``accept timeout (bootstrap TLS is enabled: peers without the same pre-shared
  key are refused)``: at least one rank did not call ``rocshmem_set_encryption()``.
  Such a rank itself reports only a plain ``accept timeout`` or ``connect timeout``.

Performance
-----------

The PSK adds a TLS handshake to each bootstrap connection and encrypts bootstrap
traffic. It does not affect the data path. In single-host measurements that
simulated up to 512 ranks, enabling the PSK did not measurably change bootstrap
initialization time. At 1024 simulated ranks it added about 4 seconds to the
slowest rank.

Large jobs can need more than the default ``ROCSHMEM_BOOTSTRAP_TIMEOUT`` of 5
seconds even without a PSK. Increase it for jobs with many hundreds of ranks or
more, and allow additional headroom when using a PSK. For example:

.. code-block:: bash

  export ROCSHMEM_BOOTSTRAP_TIMEOUT=60
