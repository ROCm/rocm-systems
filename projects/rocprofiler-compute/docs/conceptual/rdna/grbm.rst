.. meta::
   :description: ROCm Compute Profiler - RDNA3 (gfx110x), RDNA3.5 (gfx115x) and RDNA4 (gfx120x) GRBM GPU and shader-engine utilization.
   :keywords: ROCm Compute Profiler, RDNA, RDNA3, RDNA3.5, gfx110x, gfx115x, GRBM, RDNA4, gfx120x

.. _rdna-grbm:

==========================================
Graphics Register Bus Manager (GRBM)
==========================================

The Graphics Register Bus Manager (GRBM) exposes coarse-grained utilization for the whole GPU and for individual Shader engines (SEs).
These counters summarize how busy the graphics/compute complex is; pair them with Workgroup Manager (SPI), Workgroup processor (WGP), and cache chapters when you need root-cause detail.

The sections below list GRBM utilization tables. On RDNA4, GRBM Metrics reports GPU Busy.

.. Note::
   For AMD Instinct-centric Shader engine metrics, see :doc:`../cdna/shader-engine`.

GPU utilization
---------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gpu-utilization-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gpu-utilization-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-grbm-metrics-gfx120x
         :file: _templates/metrics_table.j2

Shader engine utilization
---------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-shader-engine-utilization-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-shader-engine-utilization-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no shader engine utilization table.
