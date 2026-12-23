.. meta::
   :description: ROCm Compute Profiler - RDNA3, RDNA3.5 and RDNA4 WGP metrics
   :keywords: ROCm Compute Profiler, RDNA, gfx110x, gfx115x, gfx120x, WGP

.. _rdna-wgp:

=========================
Workgroup Processor (WGP)
=========================

Within each shader engine, Workgroup Processors (WGPs) pair two Compute Units (CUs) that share resources and execute dispatched waves after the Workgroup Manager (SPI) hands off work.
On RDNA3 and RDNA3.5 architecture-based GPUs/APUs, compute kernels are typically tracked with Wave32-oriented waves; the gfx110x and gfx115x WGP panels cover occupancy, dispatch, instruction mix, and local caches at that WGP/CU-pair granularity.

The sections below list WGP metric descriptions for RDNA3 (gfx110x), RDNA3.5 (gfx115x) and RDNA4 (gfx120x). RDNA4 runs matrix operations as WMMA instructions.

.. Note::
   The CDNA architecture-based AMD Instinct GPUs use a different execution hierarchy and panel grouping.
   For Instinct-only pipeline metrics (for example, VALU / VMEM / MFMA-style tables), see :doc:`../cdna/cdna-performance-model`-without assuming RDNA WGPs or CUs map directly to those layouts.

WGP block metrics
=================

WGP utilization
---------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-wgp-utilization-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-wgp-utilization-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wgp-utilization-gfx120x
         :file: _templates/metrics_table.j2

Wavefront launch stats
----------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-wavefront-launch-stats-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-wavefront-launch-stats-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wavefront-launch-stats-gfx120x
         :file: _templates/metrics_table.j2

Wave dispatch
-------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-wave-dispatch-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-wave-dispatch-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wave-dispatch-gfx120x
         :file: _templates/metrics_table.j2

Wave life
---------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-wave-life-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-wave-life-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wave-life-gfx120x
         :file: _templates/metrics_table.j2

Wave instruction mix
--------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-wave-instruction-mix-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-wave-instruction-mix-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wave-instruction-mix-gfx120x
         :file: _templates/metrics_table.j2

.. note::

   The **Instructions - Dual VALU (VOPD)** row counts ``SQ_INSTS_DUAL_VALU_WAVE32``,
   the number of VOPD-encoded Wave32 instructions issued.
   Each unit corresponds to one dual-issue VALU slot consumed; kernels that use VOPD
   heavily typically show a large value relative to the **Instructions - VALU** row.
   The exact ratio depends on ISA counting semantics for paired operations, so treat
   the two rows as complementary signals rather than a fixed ceiling relationship.
   For peak-rate theory and FLOPs ceilings see :ref:`rdna-dual-issue-valu`.

VALU instruction mix
--------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      RDNA3 has no VALU instruction mix table.

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      RDNA3.5 has no VALU instruction mix table.

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-valu-instruction-mix-gfx120x
         :file: _templates/metrics_table.j2

WMMA instruction counting
-------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      RDNA3 has no WMMA instruction counting table.

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      RDNA3.5 has no WMMA instruction counting table.

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wmma-instruction-counting-gfx120x
         :file: _templates/metrics_table.j2

VMEM instruction mix
--------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-vmem-instruction-mix-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-vmem-instruction-mix-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-vmem-instruction-mix-gfx120x
         :file: _templates/metrics_table.j2

LDS instruction mix
-------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-lds-instruction-mix-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-lds-instruction-mix-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-lds-instruction-mix-gfx120x
         :file: _templates/metrics_table.j2

Wait state analysis
-------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-wait-state-analysis-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-wait-state-analysis-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no wait-state table.

WGP instruction cache
---------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-wgp-instruction-cache-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-wgp-instruction-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wgp-instruction-cache-gfx120x
         :file: _templates/metrics_table.j2

WGP scalar data cache
---------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-wgp-scalar-data-cache-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-wgp-scalar-data-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wgp-scalar-data-cache-gfx120x
         :file: _templates/metrics_table.j2
