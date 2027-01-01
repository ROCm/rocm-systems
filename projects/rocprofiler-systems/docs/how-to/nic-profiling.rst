.. meta::
   :description: ROCm Systems Profiler network performance profiling
   :keywords: rocprof-sys, rocprofiler-systems, ROCm, tips, how to, profiler, tracking, NIC, network, AMD

********************************************
Network performance profiling
********************************************

`ROCm Systems Profiler <https://github.com/ROCm/rocm-systems/tree/develop/projects/rocprofiler-systems>`_ supports network performance profiling. It can be performed using two methods:

* :ref:`event-based-profiling`
* :ref:`AINIC-metric-collection`

.. _event-based-profiling:

Sampling conventional NIC metrics using PAPI
============================================

Network performance profiling for conventional network interfaces that support TCP/IP is done using Performance Application Programming Interface (PAPI). This method profiles standard network events. You can sample the events based on standard network interface counters. Follow the steps to list all the network events, sample them using configuration parameters, instrument and run the generated binary, and visualize the Perfetto trace.

List available network events
-------------------------------

List all the network events that can be traced on the system by running the command:

.. code-block:: shell

    rocprof-sys-avail -H -r net

For example, if the name of system's NIC is ``enp7s0``, the output is:

.. code-block:: shell

  |-------------------------------|---------|-----------|-------------------------------|
  |       HARDWARE COUNTER        | DEVICE  | AVAILABLE |            SUMMARY            |
  |-------------------------------|---------|-----------|-------------------------------|
  | net:::enp7s0:rx:byte          |   CPU   |   true    | enp7s0 receive byte           |
  | net:::enp7s0:rx:packet        |   CPU   |   true    | enp7s0 receive packet         |
  | net:::enp7s0:rx:error         |   CPU   |   true    | enp7s0 receive error          |
  | net:::enp7s0:rx:droppe        |   CPU   |   true    | enp7s0 receive droppe         |
  | net:::enp7s0:rx:fif           |   CPU   |   true    | enp7s0 receive fif            |
  | net:::enp7s0:rx:fram          |   CPU   |   true    | enp7s0 receive fram           |
  | net:::enp7s0:rx:compresse     |   CPU   |   true    | enp7s0 receive compresse      |
  | net:::enp7s0:rx:multicas      |   CPU   |   true    | enp7s0 receive multicas       |
  | net:::enp7s0:tx:byte          |   CPU   |   true    | enp7s0 transmit byte          |
  | net:::enp7s0:tx:packet        |   CPU   |   true    | enp7s0 transmit packet        |
  | net:::enp7s0:tx:error         |   CPU   |   true    | enp7s0 transmit error         |
  | net:::enp7s0:tx:droppe        |   CPU   |   true    | enp7s0 transmit droppe        |
  | net:::enp7s0:tx:fif           |   CPU   |   true    | enp7s0 transmit fif           |
  | net:::enp7s0:tx:coll          |   CPU   |   true    | enp7s0 transmit coll          |
  | net:::enp7s0:tx:carrie        |   CPU   |   true    | enp7s0 transmit carrie        |
  | net:::enp7s0:tx:compresse     |   CPU   |   true    | enp7s0 transmit compresse     |
  |-------------------------------|---------|-----------|-------------------------------|


Configure the parameters
---------------------------

To track bytes and packets sent and received by NIC ``enp7s0``, configure the parameters as follows:

.. code-block:: shell

  ROCPROFSYS_PAPI_EVENTS = net:::enp7s0:tx:byte net:::enp7s0:rx:byte net:::enp7s0:tx:packet net:::enp7s0:rx:packet

Sample configuration parameter settings look like:

.. code-block:: shell

  ROCPROFSYS_SAMPLING_FREQ=10
  ROCPROFSYS_USE_SAMPLING=ON
  ROCPROFSYS_USE_PROCESS_SAMPLING=ON
  ROCPROFSYS_TIMEMORY_COMPONENTS=wall_clock network_stats
  ROCPROFSYS_NETWORK_INTERFACE=enp7s0
  ROCPROFSYS_PAPI_EVENTS=net:::enp7s0:tx:byte net:::enp7s0:rx:byte net:::enp7s0:rx:packet net:::enp7s0:tx:packet
  PAPI_NET_REFRESH_LATENCY=100000

Details of the configuration parameter settings configured in the example are:

* **Sampling Frequency**: 10 samples per second
* **Process sampling**: Required. It collects the ``ROCPROFSYS_PAPI_EVENTS`` counters.
  Each value in the trace is the change since the previous sample.
* **TIMEMORY**:  Outputs the summaries for the ``wall_clock`` and ``network_stats`` components.
* **Network Interface**: ``enp7s0`` is the predictable network interface device name.
* **Events for the network device to be sampled**: Bytes transmitted, bytes received, packets transmitted, and packets received.
* **PAPI_NET_REFRESH_LATENCY**: The shortest latency (in microseconds) with which PAPI updates network statistics. The default value is 1000000 (1s).

You can save the configuration parameter settings in a configuration file. For example, ``rocprofsys.cfg``:

.. code-block:: shell

  ROCPROFSYS_VERBOSE=1
  ROCPROFSYS_DL_VERBOSE=1
  ROCPROFSYS_SAMPLING_FREQ=10
  ROCPROFSYS_SAMPLING_DELAY=0.05
  ROCPROFSYS_SAMPLING_CPUS=0-9
  ROCPROFSYS_SAMPLING_GPUS=all
  ROCPROFSYS_TRACE=ON
  ROCPROFSYS_PROFILE=ON
  ROCPROFSYS_USE_SAMPLING=ON
  ROCPROFSYS_USE_PROCESS_SAMPLING=ON
  ROCPROFSYS_TIME_OUTPUT=OFF
  ROCPROFSYS_FILE_OUTPUT=ON
  ROCPROFSYS_TIMEMORY_COMPONENTS=wall_clock network_stats
  ROCPROFSYS_USE_PID=OFF
  ROCPROFSYS_OUTPUT_PREFIX=foo/
  ROCPROFSYS_NETWORK_INTERFACE=enp7s0
  ROCPROFSYS_PAPI_EVENTS=net:::enp7s0:tx:byte net:::enp7s0:rx:byte net:::enp7s0:rx:packet net:::enp7s0:tx:packet
  PAPI_NET_REFRESH_LATENCY=100000

To specify the configuration file, use the ``ROCPROFSYS_CONFIG_FILE`` setting:

.. code-block:: shell

  ROCPROFSYS_CONFIG_FILE=/path/to/rocprofsys.cfg

This setting defines the location of the ROCm Systems Profiler configuration file.

.. note::

   PAPI network counters (``net:::`` events) read ``/proc/net/dev`` directly and
   do not require kernel perf event access. They work regardless of the value of
   ``/proc/sys/kernel/perf_event_paranoid``, so no special privileges or kernel
   configuration changes are needed.

Instrument and run the binary
-------------------------------------

1. Instrument the binary file using the ``rocprof-sys-instrument`` command:

.. code-block:: shell

  rocprof-sys-instrument -o foo.inst  \
    --log-file mylog.log --verbose --debug \
    "--print-instrumented" "functions" "-e" "-v" "2" "--caller-include" \
    "inner" "-i" "4096" "--" ./foo

This command generates an instrumented binary ``foo.inst``.

2. Run the instrumented binary using the following command:

.. code-block:: shell

  rocprof-sys-sample -- ./foo.inst


Visualize the event-based profiling results
---------------------------------------------

To view the generated ``.pftrace`` file in the browser, follow the steps:

1. Open the `Perfetto UI page <https://ui.perfetto.dev/>`_.

2. Click ``Open trace file`` and select the ``.pftrace`` file. In the browser, it looks like:

.. image:: ../data/rocprof-sys-perfetto-nic-trace.png
   :alt: Visualization of a performance graph in Perfetto with network tracks
   :width: 800

.. _AINIC-metric-collection:

Sampling AI NIC metrics using amd-smi
=========================================

On a host system that has AI network interface cards (NICs), ROCm Systems Profiler
samples the RDMA hardware counters of every RDMA port of each selected NIC, through
``amd-smi``. The counters are the ones the NIC's RDMA driver exposes in sysfs, so their
names depend on the driver: for example, the AMD Pensando ``ionic`` driver reports
``tx_rdma_ucast_bytes``, and the Broadcom ``bnxt_re`` driver reports ``tx_bytes``. By
default, a small set of key counters is sampled; see :ref:`ainic-counter-selection`.

AI NIC support in ROCm Systems Profiler
---------------------------------------
AI NIC interfaces support the Remote Direct Memory Access (RDMA) standard. RDMA
enables one computer to access another computer’s memory directly, without
operating-system involvement. This capability provides high-throughput, low‑latency
data transfer, which is needed for large-scale clusters and high-performance
networking. You can measure AI NIC network performance by using ``amd-smi``.

AI NIC sampling is controlled in two places:

* **At build time**, the CMake option ``ROCPROFSYS_USE_AINIC`` (default ``ON``) compiles
  AI NIC support in. To build without it, set:

  .. code-block:: shell

     -D ROCPROFSYS_USE_AINIC=OFF

* **At run time**, the setting ``ROCPROFSYS_USE_AINIC`` (default ``OFF``) turns AI NIC
  sampling on for a run; see :ref:`ainic-turning-on`. AI NIC sampling also needs
  ``ROCPROFSYS_USE_AMD_SMI`` and ``ROCPROFSYS_USE_PROCESS_SAMPLING``, which are on by
  default.

Verifying AI NIC compile-time support
---------------------------------------

AI NIC metric collection requires ``ROCPROFSYS_BUILD_AINIC=ON`` at build time.
This flag is set automatically when the AMD SMI library version is 26.3 or
later and the CMake option ``ROCPROFSYS_USE_AINIC=ON`` (the default).

The AI NIC settings (``ROCPROFSYS_USE_AINIC``, ``ROCPROFSYS_SAMPLING_AINICS``, and
``ROCPROFSYS_AINIC_METRICS``) are only available when the ROCm Systems Profiler is
compiled with ``ROCPROFSYS_BUILD_AINIC=ON``. Their presence in the output of
``rocprof-sys-avail --settings`` is therefore a direct indicator of whether AI NIC
support was compiled in. This check requires no AI NIC hardware.

.. code-block:: shell

   rocprof-sys-avail --settings | grep ROCPROFSYS_USE_AINIC

If ``ROCPROFSYS_USE_AINIC`` is listed, AI NIC support is compiled in. If the
command produces no output, the binaries were built without AI NIC support.

List available AI NICs
------------------------

List all the available AI NICs with their unique identifiers by running ``amd-smi list``:

.. code-block:: shell

   $ sudo amd-smi list
   AI_NIC: 0
       BDF: 0000:e2:00.0
       PERMANENT_ADDRESS: 04:90:81:2c:77:b0
       PRODUCT_NAME: POLLARA 1x400G QSFP112
       PART_NUMBER: POLLARA-1Q400P
       SERIAL_NUMBER: FPL250300A1EC0V2
       VENDOR_NAME: AMD Pensando Systems, Inc.

List the NETDEV name and more details of each available AI NIC by running ``amd-smi static``:

.. code-block:: shell

   $ sudo amd-smi static
   AI_NIC: 0
       NIC:
   ...
           RDMA_DEVICES:
               RDMA_DEVICE_0:
                   NAME: rocep229s0
                   NODE_GUID: 0690:81ff:fe2c:77b0
                   NODE_TYPE: CA
                   SYS_IMAGE_GUID: 0690:81ff:fe2c:77b0
                   FW_VER: 1.110.1-a-1
                   PORT_0:
                       NETDEV: enp229s0
                       PORT_NUM: 1
                       STATE: DOWN
                       MAX_MTU: N/A
                       ACTIVE_MTU: N/A

From this output, use the ``NETDEV`` value (here, ``enp229s0``) as the name of
the AI NIC. A NIC with several network interfaces is named by the first one.

Sampling the AI NICs
-----------------------

``ROCPROFSYS_SAMPLING_AINICS`` selects the AI NICs to sample, by name. Its default,
``all``, samples every AI NIC. Naming NICs also turns AI NIC sampling on, so no other
setting is needed (see :ref:`ainic-turning-on`). For example, if the host has an AI NIC
named ``enp229s0``, there are multiple options to sample it:

* **Option 1:** Set ``ROCPROFSYS_SAMPLING_AINICS`` in the configuration file.

  Example:

  .. code-block:: shell

     ROCPROFSYS_SAMPLING_AINICS=enp229s0

* **Option 2:** Set ``ROCPROFSYS_SAMPLING_AINICS`` as an environment variable.

  Example:

  .. code-block:: shell

     export ROCPROFSYS_SAMPLING_AINICS=enp229s0

.. _ai_nics_option_3:

* **Option 3:** Pass ``--ai-nics`` to ``rocprof-sys-sample`` on the command line. (Preferred)

  Example:

  .. code-block:: shell

     rocprof-sys-sample --ai-nics=enp229s0 -- <your command>

  * If you use ``rocprof-sys-sample`` to profile the AI NIC interface ``enp229s0`` while running the command
    ``wget -O /dev/null --no-check-certificate https://example.com``, the full command is:

    .. code-block:: shell

       rocprof-sys-sample --ai-nics=enp229s0 --device -- \ wget -O /dev/null --no-check-certificate https://example.com

  * If you want to track multiple NICs on the host, provide them as a comma-separated list:

    .. code-block:: shell

       rocprof-sys-sample --ai-nics=enp229s0,enp229s1 --device -- \ wget -O /dev/null --no-check-certificate https://example.com


  The value of the ``--ai-nics`` parameter can also be:

  * all: sampling every AI NIC on the host (the default).
  * none: not sampling any AI NIC.

A NIC that you name but that is not found, or that cannot be sampled (for example,
because it has no RDMA counters), is reported with an error that gives the reason.
Profiling continues without it.

.. note::

   ``ROCPROFSYS_SAMPLING_AINICS`` takes the same values as ``ROCPROFSYS_SAMPLING_GPUS``
   and ``ROCPROFSYS_SAMPLING_CPUS``: ``all`` or an empty value selects every device,
   ``none`` or ``off`` selects none, and a list selects the devices it names. An empty
   value selected no NIC before ROCm Systems Profiler 1.12.0, so a run that left the
   setting empty to keep NIC sampling off must now set it to ``none``.

.. _ainic-turning-on:

Turning AI NIC sampling on
--------------------------

AI NIC sampling is off unless you turn it on, with ``ROCPROFSYS_USE_AINIC=ON`` or by
naming NICs in ``ROCPROFSYS_SAMPLING_AINICS``. ``--ai-nics`` does both: it names the
NICs and turns the switch on. When you set both settings yourself,
``ROCPROFSYS_USE_AINIC`` decides:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Settings
     - Result
   * - Neither
     - No AI NIC is sampled.
   * - ``ROCPROFSYS_SAMPLING_AINICS=enp229s0``
     - ``enp229s0`` is sampled.
   * - ``ROCPROFSYS_USE_AINIC=ON``
     - Every AI NIC is sampled.
   * - ``ROCPROFSYS_USE_AINIC=OFF`` and a list of NICs
     - No AI NIC is sampled, and a warning says that the list is ignored.
   * - ``ROCPROFSYS_USE_AINIC=ON`` and ``ROCPROFSYS_SAMPLING_AINICS=none``
     - No AI NIC is sampled, and a warning says that no NIC is selected.

.. _ainic-counter-selection:

Selecting the counters
----------------------

``ROCPROFSYS_AINIC_METRICS`` selects the counters to sample on each RDMA port. Set it in
the configuration file or the environment, with ``--ai-nic-metrics`` on the command line,
or with the ``sampling.ainic_metrics`` key of a JSON configuration file. Its value is:

* Empty or unset: the default counters (see the table below).
* ``all``: every counter of each RDMA port.
* ``none``: no counter, so no AI NIC is sampled.
* Otherwise, a list of counter names or shell-style patterns (``*``, ``?``, ``[...]``),
  separated by commas or semicolons. Each entry is matched against the whole counter
  name, ignoring case. So ``TX_BYTES``, as the ``amd-smi`` command line displays it,
  selects ``tx_bytes``, but ``bytes`` selects nothing.

The default counters cover the names of each supported driver:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Metric
     - Default patterns
   * - RDMA bytes
     - ``[tr]x_bytes``, ``[tr]x_rdma_ucast_bytes``
   * - RDMA packets
     - ``[tr]x_pkts``, ``[tr]x_rdma_ucast_pkts``
   * - Congestion notifications
     - ``[tr]x_rdma_cnp_pkts``, ``np_cnp_pkts``, ``rp_cnp_handled``
   * - Sequence errors
     - ``*seq_err*``, ``out_of_sequence``
   * - ACK timeouts
     - ``*ack_timeout*``

To list the counters of a NIC, run ``amd-smi metric --nic --rdma``, or list its sysfs
counters:

.. code-block:: shell

   ls /sys/class/infiniband/*/ports/*/hw_counters

For example, to sample the byte counters and the retry error counters of the Pensando NIC
``enp229s0`` (on a Broadcom NIC, the byte counters are ``tx_bytes`` and ``rx_bytes``):

.. code-block:: shell

   rocprof-sys-sample --ai-nics=enp229s0 --ai-nic-metrics='[tr]x_rdma_ucast_bytes,*retry*' -- <your command>

A NIC whose counters are all left out by the list is not sampled, and a warning names the
NIC and says how many counters it reported. An entry that matches no counter of the
selected NICs is reported with its own warning, because one list can name the counters of
several drivers. Both warnings are written once per run, and NICs with the same problem
share one message. Set ``ROCPROFSYS_LOG_LEVEL=debug`` to see the counter names behind
them.

RDMA ports and RDMA traffic
---------------------------

Every RDMA port of a selected NIC is sampled. With an AMD SMI library older than
version 27.3.0, only RDMA port 0 of each NIC is sampled, and an informational message
says so.

The counters count RDMA traffic. On the Broadcom ``bnxt_re`` driver, for example, TCP
traffic such as the ``wget`` download above leaves them unchanged. To see them change,
run an RDMA workload, for example ``ib_write_bw`` from the ``perftest`` package.

Sampling AI NICs in MPI jobs
----------------------------

The counters belong to the NIC, not to a process. If every rank of an MPI job samples
every AI NIC, each rank records the same counters, which multiplies the sampling cost and
the size of the output. Instead, select a different NIC in each rank, or sample in one
rank per node. For example, with Open MPI, a wrapper script can select one NIC per local
rank, and none in the ranks past the end of the list (an empty value would select every
NIC):

.. code-block:: shell

   #!/bin/bash
   nics=(enp229s0 enp230s0)
   export ROCPROFSYS_SAMPLING_AINICS=${nics[${OMPI_COMM_WORLD_LOCAL_RANK}]:-none}
   exec "$@"

Visualize the AI NIC profiling results
------------------------------------------

To view the ``.pftrace`` file generated by ``rocprof-sys-sample`` in the browser, follow the steps :

1. Open the `Perfetto UI page <https://ui.perfetto.dev/>`_.

2. Click ``Open trace file`` and select the ``.pftrace`` file. The tracks for AI NIC in the generated ``.pftrace`` file look like:

.. image:: ../data/rocprof-sys-ai-nic-perfetto.png
   :alt: Visualization of a performance graph in Perfetto with AI NIC network tracks
   :width: 800

Each sampled counter has a counter track named ``NIC [<n>] <netdev> <counter>[port=<k>]
(S)``, for example ``NIC [0] enp229s0 tx_bytes[port=0] (S)``. ``<n>`` is the NIC's index
among the sampled NICs, ``<netdev>`` is the network interface of the counter's RDMA port,
and ``<k>`` is the index of that port in the NIC. The values are the driver's cumulative
counts, in bytes for the counters whose names end in ``_bytes`` and in counts for the
others. While profiling is paused, no AI NIC sample is recorded.

Save the profiling output to rocpd
-------------------------------------

To save the output to ``rocpd``, run ``rocprof-sys-sample`` as described above in
:ref:`Option 3 <ai_nics_option_3>` with the ``--output-format rocpd`` argument. This
generates a ``.db`` file, for example ``rocpd-2594634.db``.

.. code-block:: shell

   rocprof-sys-sample --output-format rocpd -- ./your_application

In the database, each counter is a PMC of its NIC's agent, named
``<counter>[port=<k>]``, where ``<k>`` is the index of the RDMA port in the NIC, for
example ``tx_bytes[port=0]``. Its symbol is ``<netdev> <counter>``, and its track has the
same name as in Perfetto.

You can view the generated file in `ROCm Optiq <https://rocm.docs.amd.com/projects/roc-optiq/en/latest/what-is-optiq.html>`_.
The AI NIC tracks look like this:

.. image:: ../data/rocprof-sys-ai-nic-optiq.png
   :alt: Visualization of a performance graph in Perfetto with AI NIC network tracks
   :width: 800
