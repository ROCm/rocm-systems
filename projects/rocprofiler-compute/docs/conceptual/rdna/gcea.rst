.. meta::
   :description: ROCm Compute Profiler - RDNA3.5 (gfx115x) and RDNA4 (gfx120x) GCEA and DRAM interface metrics
   :keywords: ROCm Compute Profiler, RDNA, gfx115x, GCEA, DRAM, RDNA3.5, gfx115x, RDNA4, gfx120x 

.. _rdna-gcea:

=========================================
Graphics Core Efficiency Arbiter (GCEA)
=========================================

Graphics Core Efficiency Arbiter (GCEA) names the stage where traffic leaves the on-chip cache hierarchy after GL2.
On RDNA3.5, the published tables are the DRAM read and write interfaces, the system arbiter (SARB), and the return path toward system memory.
On RDNA4, GCEA sends requests toward the Infinity Cache (MALL) and VRAM.
Use these panels when analyzing bandwidth limits or memory-controller behavior after GL2.

The sections below list the metric tables for both generations. Select the architecture tab on each table.

For on-chip GL2 cache tables, see :doc:`gl2-cache`.

.. note::

   Panel YAMLs label DRAM read/write, SARB, and return-interface metrics together under this memory hierarchy stage.

DRAM read interface
-------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-dram-read-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GCEA panel. See :doc:`memory-chart` for its L2-to-memory traffic.

DRAM write interface
--------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-dram-write-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GCEA panel. See :doc:`memory-chart` for its L2-to-memory traffic.

System arbiter (SARB)
---------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-system-arbiter-sarb-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GCEA panel. See :doc:`memory-chart` for its L2-to-memory traffic.

Return interface
----------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-return-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GCEA panel. See :doc:`memory-chart` for its L2-to-memory traffic.

See :doc:`memory-chart` for the Memory Chart metrics at this stage.
