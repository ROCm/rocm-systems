.. meta::
   :description: Performance model overview in ROCm Compute Profiler, covering CDNA and RDNA architectures, GPU metrics, panel layouts, and profiling concepts.
   :keywords: ROCm Compute Profiler, performance model, CDNA, RDNA, Instinct, Radeon

*****************
Performance model
*****************

ROCm Compute Profiler exposes detailed metrics for CDNA™ architecture-based AMD Instinct™
MI-series GPUs, for select RDNA™ architecture-based AMD Ryzen™ APUs, and for
RDNA3 and RDNA4 architecture-based AMD Radeon™ GPUs with the supported analysis configurations.

Use the following pages for architecture-specific naming, panel layout, and conceptual
overview:

* **CDNA-CDNA4** - :doc:`AMD CDNA architecture (CDNA-CDNA4) <cdna/cdna-performance-model>`:
  Architecture and data-type tables, top-level CDNA block diagrams, MI-series terminology,
  and chapters for:

  * :doc:`cdna/cdna-performance-model`

  * :doc:`cdna/system-speed-of-light`

  * :doc:`cdna/compute-unit`

  * :doc:`cdna/l2-cache`

  * :doc:`cdna/shader-engine`

  * :doc:`cdna/command-processor`

  * :doc:`cdna/references`

* **RDNA3-RDNA4** - :doc:`AMD RDNA architecture (RDNA3-RDNA4) <rdna/rdna-performance-model>`:
  Architecture, top-level block diagram, metric descriptions and chapters for each block.
  RDNA3 support covers discrete GPUs and Ryzen APUs. RDNA3.5 support covers Ryzen APUs only, and RDNA4 support covers discrete GPUs only.

  * :doc:`rdna/system-speed-of-light`

  * :doc:`rdna/roofline`

  * :doc:`rdna/memory-chart`

  * :doc:`rdna/shader-engine` (overview)

    * :doc:`rdna/spi`

    * :doc:`rdna/wgp`

    * :doc:`rdna/gl0-cache`

    * :doc:`rdna/gl1-cache`

  * :doc:`rdna/gl2-cache`

  * :doc:`rdna/gcea`

  * :doc:`rdna/command-processor`

  * :doc:`rdna/grbm`

  * :doc:`rdna/references`

For practical profiling walkthroughs, see :doc:`/tutorial/profiling-by-example`.
