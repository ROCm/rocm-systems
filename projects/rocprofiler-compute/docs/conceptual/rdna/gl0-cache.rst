.. meta::
   :description: ROCm Compute Profiler RDNA3 (gfx110x), RDNA3.5 (gfx115x) and RDNA4 (gfx120x) GL0 (TCP vector cache) metrics.
   :keywords: ROCm Compute Profiler, RDNA, RDNA3, RDNA3.5, gfx110x, gfx115x, GL0, TCP, L0, RDNA4, gfx120x

.. _rdna-gl0:

=========================
GL0 (TCP Vector Cache)
=========================

**GL0** is the vector L0 cache immediately in front of GL1. Hardware counters keep the ``TCP_*`` prefix.
On RDNA4, each CU has one 32 KB GL0 with a 128-byte cache line. Each WGP also has a 128 KB LDS.

For GL1 panels, see :doc:`gl1-cache`.
The handoff toward GL2 cache is under :doc:`gl2-cache`.

.. note::

   On RDNA3 and RDNA3.5, GL0 and TCP refer to the same cache. Hardware counter names (for example, ``TCP_REQ_sum``) retain the TCP prefix.

GL0 cache panels
================

GL0 utilization
---------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gl0-utilization-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gl0-utilization-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL0 utilization table.

GL0 request statistics
----------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gl0-request-statistics-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gl0-request-statistics-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-gl0-request-statistics-gfx120x
         :file: _templates/metrics_table.j2

GL0 cache performance
---------------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gl0-cache-performance-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gl0-cache-performance-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-gl0-cache-performance-gfx120x
         :file: _templates/metrics_table.j2

GL0-GL1 interface
-----------------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gl0-gl1-interface-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gl0-gl1-interface-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      RDNA4 has no GL0-GL1 interface table.

GL0 stalls
----------

.. tab-set::
   :sync-group: rdna-arch

   .. tab-item:: RDNA3
      :sync: gfx110x
      :selected:

      .. jinja:: rdna3-gl0-stalls-gfx110x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA3.5
      :sync: gfx115x

      .. jinja:: rdna115x-gl0-stalls-gfx115x
         :file: _templates/metrics_table.j2

   .. tab-item:: RDNA4
      :sync: gfx120x

      .. jinja:: rdna4-gl0-stalls-gfx120x
         :file: _templates/metrics_table.j2

See :doc:`memory-chart` for the Memory Chart metrics at this stage.
