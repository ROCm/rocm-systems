.. meta::
   :description: Learn about GL2 Cache metrics in ROCm Compute Profiler, including cache performance, bandwidth, and request statistics on RDNA3 (gfx110x), RDNA3.5 (gfx115x) and RDNA4 (gfx120x).
   :keywords: ROCm Compute Profiler, RDNA, RDNA3, RDNA3.5, gfx110x, gfx115x, GL2, GL2 Cache, GL2C, RDNA4, gfx120x

.. _rdna-gl2:

=========
GL2 cache
=========

GL2 cache (RDNA naming for what Instinct documentation refers to as L2/TCC) is the final on-chip cache for most clients before traffic reaches the memory system.
On gfx1103 and RDNA3.5, traffic then proceeds toward system memory through GCEA. On gfx1100, gfx1101, gfx1102 and RDNA4, traffic then goes through GCEA toward the Infinity Cache and VRAM. See :doc:`gcea` for the arbiter panels and :doc:`memory-chart` for memory traffic.

For Instinct L2 (TCC) coherence, channel hashing, and fabric metrics on CDNA
architecture-based AMD Instinct MI-Series GPUs, see :doc:`../cdna/l2-cache` under
CDNA-CDNA4.

.. note::

   The GL2 Cache is also referred to as GL2C in some contexts. Hardware counter
   names (for example, ``GL2C_HIT_sum``) retain the GL2C prefix.

GL2 cache panels
================

GL2 cache performance
---------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gl2-cache-performance-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gl2-cache-performance-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-gl2-cache-performance-gfx120x
         :file: _templates/metrics_table.j2

GL2 cache request statistics
----------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gl2-cache-request-statistics-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gl2-cache-request-statistics-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-gl2-request-statistics-gfx120x
         :file: _templates/metrics_table.j2

GL2 cache bandwidth
-------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gl2-cache-bandwidth-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gl2-cache-bandwidth-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL2 cache bandwidth table.

See :doc:`memory-chart` for the Memory Chart metrics at this stage.
