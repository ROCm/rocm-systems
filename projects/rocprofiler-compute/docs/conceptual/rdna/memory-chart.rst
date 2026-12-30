.. meta::
   :description: ROCm Compute Profiler Memory chart metrics for RDNA3, RDNA3.5 and RDNA4.
   :keywords: ROCm Compute Profiler, RDNA3, RDNA3.5, RDNA4, Memory chart, caches

.. _rdna-memory-chart:

============
Memory chart
============

The Memory chart summarizes traffic through the RDNA memory hierarchy.
The tables below follow the path from workgroup processors and local caches
through GL0, GL1, and GL2 to device memory. Device memory is the GPU's local
memory, the memory that ``hipMalloc`` allocates.

For hardware panel metrics, see :doc:`wgp`, :doc:`gl0-cache`, :doc:`gl1-cache`,
:doc:`gl2-cache`, and :doc:`gcea`.

Memory chart - Workgroup Processors (WGPs)
------------------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-wgps-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      RDNA3.5 has no WGP Memory chart table.

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-wgps-gfx120x
         :file: _templates/metrics_table.j2

Memory chart - instruction cache
---------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-instruction-cache-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-instruction-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-instruction-cache-gfx120x
         :file: _templates/metrics_table.j2

Memory chart - scalar data cache
---------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-scalar-data-cache-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-scalar-data-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-scalar-data-cache-gfx120x
         :file: _templates/metrics_table.j2

Memory chart - TCP cache (GL0 vector cache)
--------------------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-tcp-cache-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-tcp-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-gl0-cache-gfx120x
         :file: _templates/metrics_table.j2

Memory chart - LDS (Local Data Share)
--------------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-lds-local-data-share-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-lds-local-data-share-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-lds-gfx120x
         :file: _templates/metrics_table.j2

On RDNA4, two CUs share a workgroup processor's LDS, so a saturated LDS reads well below 100% on ``LDS Utilization``.

Memory chart - GL0 (TCP)-GL1 interface
---------------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-tcp-gl1-interface-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-tcp-gl1-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL0-GL1 interface Memory chart table.

Memory chart - GL1 cache
------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-gl1-cache-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-gl1-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL1 cache Memory chart table.

Memory chart - GL1-GL2 interface
--------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-gl1-gl2-interface-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-gl1-gl2-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL1-GL2 interface Memory chart table.

Memory chart - GL2 cache
------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-gl2-cache-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-gl2-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-gl2-cache-gfx120x
         :file: _templates/metrics_table.j2

.. _rdna-memory-chart-l2-to-memory:

Memory chart - GCEA to device memory
------------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-memory-chart-gcea-to-vram-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-memory-chart-gcea-to-system-memory-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-l2-to-memory-gfx120x
         :file: _templates/metrics_table.j2

``Memory Read Bandwidth`` and ``Memory Write Bandwidth`` count requests that L2 sends
toward memory, including requests served or absorbed by the Infinity Cache. They
do not measure the bytes that physically reach VRAM. A value above the VRAM
peak does not by itself indicate an invalid counter. The same applies to
``DRAM Read Bandwidth`` and ``DRAM Write Bandwidth`` on RDNA3 and RDNA3.5 GPUs
with an Infinity Cache.

Memory chart - Infinity Cache and VRAM
--------------------------------------

On RDNA4, the Memory chart draws Infinity Cache and VRAM boxes with no metrics values,
because no counter measures them. Do not infer the Infinity Cache hit rate or the
VRAM bandwidth from the traffic destined for memory in the table above.
