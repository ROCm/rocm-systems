.. meta::
   :description: ROCm Compute Profiler Memory Chart metrics for RDNA3.5 and RDNA4.
   :keywords: ROCm Compute Profiler, RDNA3.5, RDNA4, Memory Chart, caches

.. _rdna-memory-chart:

============
Memory Chart
============

The Memory Chart summarizes traffic through the RDNA memory hierarchy.
The tables below follow the path from workgroup processors and local caches
through GL0, GL1 and GL2 to memory. Select the architecture tab on each table.
For hardware panel metrics, see :doc:`wgp`, :doc:`gl0-cache`, :doc:`gl1-cache`,
:doc:`gl2-cache` and :doc:`gcea`.

Memory chart - Workgroup processors (WGPs)
------------------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      RDNA3.5 has no WGP Memory Chart table.

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-wgps-gfx120x
         :file: _templates/metrics_table.j2

Memory chart - instruction cache
---------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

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

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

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

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-memory-chart-tcp-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-gl0-cache-gfx120x
         :file: _templates/metrics_table.j2

Memory chart - LDS (local data share)
--------------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-memory-chart-lds-local-data-share-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-lds-gfx120x
         :file: _templates/metrics_table.j2

On RDNA4, two CUs share the LDS of a workgroup processor, so a saturated LDS reads well below 100% on ``LDS Utilization``.

Memory chart - TCP-GL1 interface
---------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-memory-chart-tcp-gl1-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL0-GL1 interface Memory Chart table.

Memory chart - GL1 cache
------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-memory-chart-gl1-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL1 cache Memory Chart table.

Memory chart - GL1-GL2 interface
--------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-memory-chart-gl1-gl2-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL1-GL2 interface Memory Chart table.

Memory chart - GL2 cache
------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-memory-chart-gl2-cache-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-gl2-cache-gfx120x
         :file: _templates/metrics_table.j2

Memory chart - GCEA to system memory
------------------------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3.5
      :sync: gfx115x
      :selected:

      .. jinja:: rdna115x-memory-chart-gcea-to-system-memory-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-memory-chart-l2-to-memory-gfx120x
         :file: _templates/metrics_table.j2

``Memory Read Bandwidth`` and ``Memory Write Bandwidth`` count requests that L2 sends
toward memory, including requests served or absorbed by the Infinity Cache. They
do not measure the bytes that physically reach VRAM. A value above the VRAM
peak does not by itself indicate an invalid counter.

Memory chart - Infinity Cache and VRAM
--------------------------------------

gfx115x does not publish an Infinity Cache or VRAM table. Device memory on these
APUs is system memory, in the table above.

On RDNA4, the Memory Chart draws Infinity Cache and VRAM boxes without metrics,
because no counter measures them. Do not infer the Infinity Cache hit rate or the
VRAM bandwidth from the memory-destined traffic in the table above.
