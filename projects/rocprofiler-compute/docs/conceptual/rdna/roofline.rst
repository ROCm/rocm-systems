.. meta::
   :description: ROCm Compute Profiler Roofline metrics for RDNA3.5 and RDNA4.
   :keywords: ROCm Compute Profiler, RDNA3.5, RDNA4, Roofline, arithmetic intensity

.. _rdna4-roofline:

========
Roofline
========

Profile mode runs the roofline benchmark unless you select blocks with ``-b`` or ``--set`` that do not include block 4. Before you compare runs, set ``STABLE_STD`` and use the same performance state for every run. See :ref:`profiling power-gating requirements <profile-rdna-power-gating>`.

The benchmark measures the roofs in the
performance state that is active, and ``STABLE_STD`` fixes lower clocks than
the default state, so roofs measured under ``STABLE_STD`` are lower than under the default state. Do not compare ``roofline.csv``
files or roofline percentages across performance states.

On RDNA4, the benchmark measures three bandwidth roofs: VRAM, GL0, and LDS. It
also measures VALU roofs (FP16, FP32, FP64, and I32) and WMMA roofs (FP8, FP16, and BF16). The ``roofline.csv`` columns ``L1Bw``, ``L2Bw``, and ``MALLBw`` are 0,
because RDNA4 has no kernel point for those levels.

* ``VRAM`` (column ``VRAMBw``) is the measured device-memory bandwidth. The
  benchmark streams a dataset far larger than the Infinity Cache.
* ``L0`` and ``LDS`` are measured with working sets that stay resident in GL0
  and LDS.
* There is no ``L1`` roof, because GL1 is a write-combining buffer, not a cache.
* There is no ``L2`` roof and no ``MALL`` (Infinity Cache) roof.

The ``AI VRAM`` point counts 32-byte GL2 Cache/Graphics Core Efficiency Arbiter (GCEA) requests destined for memory.
The Infinity Cache can serve those requests, and no counter separates its hits
from traffic to physical VRAM. The plot marks the point once, at the ``VRAM``
level. A working set that fits in the Infinity Cache can therefore sit above the
``VRAM`` roof, and such a kernel is not limited by VRAM. The **Limited by** mode
and the hover text consider the ``VRAM`` level only.

The VALU metrics work as follows:

* The VALU instruction count subtracts the WMMA instruction count from the aggregate VALU instruction count, then multiplies the result by the wave size. Integer and floating-point instructions both count toward this total.

* An FMA counts as one instruction issue, but the measured FP32 peak counts it as two FLOPs.

* These metrics, and the arithmetic intensity built from them, are estimates, not precision-specific FLOP counts. They are most reliable for Wave32 FP16 16x16x16 WMMA kernels.

* One WMMA counter covers FP16, BF16, FP8, and BF8, and counts per vec32. The WMMA metric therefore assumes 16x16x16 FP16 inputs with FP32 accumulation, and is compared against the FP16 WMMA peak.

GL0 bytes count 128 bytes per ``TCP_REQ`` cache-line request. This is an upper
bound, because a request does not always use the full line, so ``AI L0`` reads
low.

The WMMA counter needs an installation of ROCprofiler-SDK and AQLprofile that
provides the ``SQ_WMMA_VALU_INSTS`` counter. Check profiling diagnostics before
relying on WMMA points. At the Workgroup Processor (WGP), ``SQ_INST_CYCLES_VALU`` counts the cycles needed to execute VALU
operations. It is not elapsed GPU time, a FLOP count, or a utilization
percentage. Measured wave counts can exceed the application launch geometry.

Roofline performance rates
--------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-roofline-performance-rates-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-roofline-performance-rates-gfx120x
         :file: _templates/metrics_table.j2

Roofline plot points
--------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-roofline-plot-points-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-roofline-plot-points-gfx120x
         :file: _templates/metrics_table.j2
