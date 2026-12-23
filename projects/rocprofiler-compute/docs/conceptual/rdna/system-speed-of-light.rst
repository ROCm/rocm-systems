.. meta::
    :description: ROCm Compute Profiler performance model: System Speed-of-Light (RDNA3-RDNA4)
    :keywords: ROCm Compute Profiler, RDNA, RDNA3, RDNA3.5, RDNA4, gfx110x, gfx115x, gfx120x, system speed of light

.. _sys-sol-rdna:

======================
System Speed-of-Light
======================

The page lists the System Speed-of-Light metrics for RDNA3 (gfx110x),
RDNA3.5 (gfx115x) and RDNA4 (gfx120x). System Speed-of-Light is a high-level summary of workload
performance. It highlights the most important metrics for how your workload
is performing on the target GPU, so you can spot bottlenecks before diving
into block-specific panels.

For AMD Instinct GPUs (CDNA-CDNA4), see :doc:`../cdna/system-speed-of-light`.

.. note::

   * Peaks use the system specs that ``rocprof-compute --specs`` prints (see
     :ref:`global-options`), such as ``CU per GPU``, ``SIMD per CU``,
     ``Wave Size``, ``SQC per GPU``, ``Total L2 Channels``, and ``Max SCLK``.
   * ``CU per GPU`` counts CUs, not WGPs. Each WGP pairs two CUs, and HIP
     reports WGPs as multiprocessors. Peak FLOPs scale with CUs.
   * ``Max SCLK`` is the maximum shader clock, in MHz, that the GPU reports.
     Sustained clocks under your workload can be lower. ``STABLE_STD`` also fixes
     lower clocks, so the percentage of peak reads lower. See
     :ref:`profiling power-gating requirements <profile-rdna-power-gating>`.

GPU Speed-of-Light
==================

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-sys-sol-gpu-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: sys-sol-gpu-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-sys-sol-gpu-gfx120x
         :file: _templates/metrics_table.j2

Compute Throughput
==================

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-sys-sol-compute-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: sys-sol-compute-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-sys-sol-compute-gfx120x
         :file: _templates/metrics_table.j2

Memory Throughput
=================

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-sys-sol-memory-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: sys-sol-memory-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-sys-sol-memory-gfx120x
         :file: _templates/metrics_table.j2

RDNA3 and RDNA3.5 metrics
=========================

The ``VALU FLOPs`` metrics use aggregate VALU instruction counters, which include FP16,
FP32, and FP64 contributions together. Wave Matrix Multiply-Accumulate (WMMA) instructions follow a separate Instruction Set Architecture (ISA)
path and are not broken out in this panel.

On RDNA3, ``VALU FLOPs (F64)`` reports FP64 operations from a dedicated FP64 instruction counter.

Wavefronts and FLOPs accounting
-------------------------------

RDNA3 and RDNA3.5 support both Wave32 (wavefront size 32: primary execution mode) and Wave64 (wavefront size 64).
The wavefront size is fixed per kernel at compile time. The profiler reads
``Wave Size`` from the hardware specs reported by ``rocminfo``, however a given
kernel may also been compiled for the other size. When that happens, treat the
peak rates here as approximations. The ``VALU FLOPs`` metric in this panel scales as
``wave_size * SQ_INSTS_VALU_sum / time``.

.. _rdna-dual-issue-valu:

Dual-issue VALU (VOPD)
----------------------

RDNA3 and RDNA3.5 support a dual-issue path to the VALU. A pair of independent
VALU operations can be encoded into a single instruction and issued together in
the same cycle. The RDNA ISA refers to this encoding as Vector Operation - Dual (VOPD). Hardware
accepts the pairing only when register, opcode, and operand constraints are
satisfied, and the compiler emits VOPD when those constraints hold.

The aggregate ``VALU FLOPs`` metric in this panel uses the ``FP32`` single-issue Fused Multiply-Add (FMA) ceiling as the peak. A workload that leverages heavy VALU dual-issue,
or that runs packed FP16, can therefore report a percentage of peak above
100%. To gauge how much of the throughput is coming from VOPD, inspect the
``Instructions - Dual VALU (VOPD)`` metric on the :doc:`wgp` panel, which counts
``SQ_INSTS_DUAL_VALU_WAVE32``.

Peak theoretical VALU rates
---------------------------

The values below are per CU, before multiplying by the CU count and the shader
clock. These values anchor the percentage of peak reported for the FLOPs metrics.

* FP32 FMA single-issue: 128 FLOPs/CU/cycle. Two SIMD32 lanes per CU
  (``SIMD per CU``), Wave32 (``Wave Size`` 32), multiplied by two for FMA.
* FP32 VOPD dual-issue: 256 FLOPs/CU/cycle. Paired dual-VALU instructions such
  as ``V_DUAL_ADD_F32`` and ``V_DUAL_MUL_F32``.
* FP16 packed FMA single-issue: 256 FLOPs/CU/cycle. Packed FP16 runs at twice
  the FP32 rate.
* FP16 packed VOPD dual-issue: 512 FLOPs/CU/cycle. Dual-issue packed FP16
  pairings.
* FP64 FMA: 4 FLOPs/CU/cycle. RDNA3 and RDNA3.5 run FP64 FMA at 1/32 of the FP32
  single-issue FMA rate.
* Mixed FP32 single-issue with FP16 packed dual-issue (illustrative ceiling):
  about 384 FLOPs/CU/cycle combined (128 + 256).

Bandwidth and cache metrics
---------------------------

The peaks of the GL0 (TCP Cache), GL1, GL2 and SQC throughput metrics are estimates,
so their percentage of peak is approximate. No public RDNA3.5 table gives them. The
memory hierarchy runs GL0 (TCP Cache) -> GL1 -> GL2 -> GCEA. GCEA leads to VRAM on
gfx1100, gfx1101 and gfx1102, and to system memory on gfx1103 and gfx115x. Each level's
ceiling is one peak transfer per cycle, scaled by instance count and
``Max SCLK``:

* GL0 (TCP Cache): One 128-byte cacheline per cycle per CU:
  ``CU per GPU * 128 B/cycle * Max SCLK``
* GL1: One 128-byte request per cycle per GL1 cache, with one GL1 per shader
  array: ``SE per GPU * SA per SE * 128 B/cycle * Max SCLK``
* GL2: One 128-byte request per cycle per L2 bank:
  ``Total L2 Channels * 128 B/cycle * Max SCLK``
* SQC (scalar data cache and instruction cache): One 64-byte Texture Cache (TC) request per
  cycle per SQC instance: ``SQC per GPU * 64 B/cycle * Max SCLK``

RDNA4 metrics
=============

``VALU FLOPs`` is an estimate. It counts each VALU instruction as one operation
per work-item of the wavefront. Integer instructions also count, and FP16, FP32
and FP64 are counted together. Wave Matrix Multiply-Accumulate (WMMA)
instructions are not included. They have their own metric, ``WMMA FLOPs``, which
assumes 16x16x16 FP16 inputs with FP32 accumulation.

Wavefronts and issue accounting
-------------------------------

RDNA4 supports both Wave32 (wavefront size 32: primary execution mode) and Wave64 (wavefront size 64).
The wavefront size is fixed per kernel at compile time. The profiler reads
``Wave Size`` from the hardware specs reported by ``rocminfo``, but a given
kernel can be compiled for the other size.

The ``WMMA FLOPs`` metric counts 8192 FLOPs per WMMA instruction, the work of one
16x16x16 multiply-accumulate. The counter increments once per vec32, so a Wave64
WMMA counts twice. The counter does not separate FP16, BF16, FP8, and BF8 WMMA.
The metric compares with 1024 FLOPs/CU/cycle. Treat that conversion and the
percentage of peak as approximations.

Dual-issue VALU (VOPD)
----------------------

RDNA4 keeps the dual-issue VALU path of RDNA3 and RDNA3.5, described in
:ref:`rdna-dual-issue-valu`. ``VALU FLOPs`` counts a dual-issued pair as one
instruction.

Bandwidth and cache metrics
---------------------------

The memory hierarchy runs GL0 (TCP) -> GL1 write-combining buffer -> GL2 -> Infinity Cache (MALL) -> VRAM.
Metrics that have a peak use one transfer per cycle per instance, scaled by instance
count and ``Max SCLK``.

* Scalar data cache: One 64-byte request per cycle per SQC instance, so the peak is
  ``SQC per GPU * 64 B/cycle * Max SCLK``.

The RDNA4 Speed-of-Light panel has no ``Instruction Cache BW`` or
``GL1 Cache Hit Rate`` metric.

Do not subtract WMMA issues from the Speed-of-Light VALU metrics to infer FP32
FLOPs, and do not combine those counts into an independent instruction total.
The roofline metrics subtract WMMA by design, as an estimate described in
:ref:`rdna4-roofline`.

``Wavefront Occupancy`` and WGP ``Wave Life`` use ``SQ_WAVE_CYCLES``, which follows
the number of live waves. ``Wavefront Occupancy`` is still an estimate. The occupancy peak is not validated,
and measured wave counts can exceed the application launch geometry. Do not infer
exact resident-wave counts, shader cycles, or occupancy limits from these values.
