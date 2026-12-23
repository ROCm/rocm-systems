.. meta::
   :description: ROCm Compute Profiler - RDNA3 (gfx110x), RDNA3.5 (gfx115x) and RDNA4 (gfx120x) GCEA and DRAM interface metrics
   :keywords: ROCm Compute Profiler, RDNA, gfx110x, gfx115x, GCEA, DRAM, RDNA3, RDNA3.5, RDNA4, gfx120x

.. _rdna-gcea:

=========================================
Graphics Core Efficiency Arbiter (GCEA)
=========================================

Graphics Core Efficiency Arbiter (GCEA) names the stage where traffic leaves the on-chip cache hierarchy after GL2.
On RDNA3 and RDNA3.5, the published tables are the DRAM read and write interfaces, the system arbiter (SARB), and the return path from memory. Device memory is VRAM on gfx1100, gfx1101 and gfx1102, and system memory on gfx1103 and gfx115x.
On RDNA4, GCEA sends requests toward the Infinity Cache (MALL) and VRAM.
Use these panels when analyzing bandwidth limits or memory-controller behavior after GL2.

The sections below list the metric tables for each architecture.

For on-chip GL2 cache tables, see :doc:`gl2-cache`.

.. note::

   Panel YAMLs label DRAM read/write, SARB, and return-interface metrics together under this memory hierarchy stage.

DRAM read interface
-------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-dram-read-interface-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-dram-read-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      The gfx120x configuration has no separate GCEA panel. See
      :ref:`L2-to-memory metrics <rdna-memory-chart-l2-to-memory>` for GL2 read/write
      request counts and bandwidth toward memory, including Infinity Cache traffic.

DRAM write interface
--------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-dram-write-interface-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-dram-write-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      The gfx120x configuration has no separate GCEA panel. See
      :ref:`L2-to-memory metrics <rdna-memory-chart-l2-to-memory>` for GL2 read/write
      request counts and bandwidth toward memory, including Infinity Cache traffic.

System arbiter (SARB)
---------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-system-arbiter-sarb-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-system-arbiter-sarb-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      The gfx120x configuration has no separate GCEA panel. See
      :ref:`L2-to-memory metrics <rdna-memory-chart-l2-to-memory>` for GL2 read/write
      request counts and bandwidth toward memory, including Infinity Cache traffic.

Return interface
----------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-return-interface-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-return-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      The gfx120x configuration has no separate GCEA panel. See
      :ref:`L2-to-memory metrics <rdna-memory-chart-l2-to-memory>` for GL2 read/write
      request counts and bandwidth toward memory, including Infinity Cache traffic.

See :ref:`Memory chart - GCEA to system memory <rdna-memory-chart-l2-to-memory>`
for the Memory chart metrics at this stage.
