.. meta::
   :description: ROCm Compute Profiler - RDNA3.5 and RDNA4 Workgroup Manager (SPI) metrics
   :keywords: ROCm Compute Profiler, RDNA, RDNA3.5, gfx115x, SPI, Shader Processor, RDNA4, gfx120x

.. _rdna-spi:

================================
Workgroup Manager (SPI)
================================

The Shader Processor Input (SPI) is the RDNA front-end unit that accepts dispatched work from the command processor and schedules wavefronts onto Workgroup processors (WGPs). In profiler terminology it fills the Workgroup Manager role: Bridges the kernel launches to runnable waves and tracks SPI-side utilization.

The sections below list SPI metric descriptions. Select the RDNA3.5 or RDNA4 tab on each table.

.. Note::

   For AMD Instinct-centric Shader engine coverage, see :doc:`../cdna/shader-engine`.

SPI utilization
---------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-spi-utilization-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no SPI utilization table.

Wave dispatch statistics
------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-wave-dispatch-statistics-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-wave-dispatch-statistics-gfx120x
         :file: _templates/metrics_table.j2
