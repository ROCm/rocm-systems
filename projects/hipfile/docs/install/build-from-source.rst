.. meta::
   :description: Step-by-step instructions for building hipFile from source using CMake on AMD ROCm platforms.
   :keywords: hipFile, build from source, CMake, ROCm, install, direct-to-GPU I/O, AMD

**************************************
Build and install hipFile from source
**************************************

To build hipFile as part of the ROCm Core SDK, see `TheRock build instructions <https://github.com/ROCm/TheRock/blob/main/docs/development/README.md>`__.
TheRock is the supported path for full-stack ROCm source builds.

Alternatively, you can build hipFile standalone from ``rocm-systems`` using the
steps below. For ROCm meta packages instead of compiling, see :doc:`./install`.

Prerequisites
=============

hipFile targets Linux with ROCm HIP. For supported GPUs and system
requirements, see
:ref:`ROCm installation prerequisites <rocm:rocm-prerequisites>`.

- CMake 3.25.2 or later (3.30 or later with ``HIPFILE_CXX_STANDARD=26``)
- A C++ compiler that matches the ``HIPFILE_CXX_STANDARD`` value you select. The
  default is C++20.
- A C++ standard library that provides ``<format>``, such as libstdc++ 13
  (GCC 13) or later
- HIP and HSA packages from ROCm so CMake can locate ``hip`` and
  ``hsa-runtime64``
- ``libmount`` from ``util-linux`` for mount metadata parsing
- A Linux kernel built with ``CONFIG_PCI_P2PDMA=y`` for the peer-to-peer DMA
  fastpath. hipFile builds and runs without it, but all I/O uses the fallback
  path. See :ref:`hipfile-check-p2pdma` for how to check the running kernel,
  and :doc:`/reference/hipFile-kernel-p2pdma-support` for which distribution
  kernels enable the option.


Build and install
=================

1. hipFile lives under ``projects/hipfile`` in the `ROCm rocm-systems repository <https://github.com/ROCm/rocm-systems>`__. Clone with a sparse checkout so you only fetch that subtree.

   .. code:: shell

      git clone --no-checkout --filter=blob:none https://github.com/ROCm/rocm-systems.git
      cd rocm-systems
      git sparse-checkout init --cone
      git sparse-checkout set projects/hipfile

2. Check out the branch you intend to build, then enter the hipFile tree.

   .. code:: shell

      git checkout develop
      cd projects/hipfile

3. Configure, compile, and install with CMake. The defaults wire
   ``CMAKE_INSTALL_PREFIX`` to ``ROCM_PATH`` so libraries and headers land next
   to your ROCm install.

   .. code:: shell

      cmake -B build -DCMAKE_HIP_PLATFORM=amd
      cmake --build build -j
      sudo cmake --install build

   After installation, ``libhipfile.so`` and ``hipfile.h`` appear under the ``lib``
   and ``include`` directories beneath ``CMAKE_INSTALL_PREFIX``, typically
   ``/opt/rocm`` when you don't override ``ROCM_PATH``.

4. Optional CTest pass from the build tree:

   .. code:: shell

      cd build
      ctest --output-on-failure

   You can also run ``cmake --build . --target test`` from ``build`` if you
   prefer Make-driven test targets.

CMake options
=============

The table lists the most common CMake cache entries for hipFile. Other flags
exist for sanitizers, clang-tidy, and documentation generation. Inspect
``CMakeCache.txt`` after the first configure pass for the full set.

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - Description
   * - ``CMAKE_HIP_PLATFORM``
     - ``amd``
     - HIP platform selector. Use ``amd``.
   * - ``ROCM_PATH``
     - ``/opt/rocm`` or derived from ``ROCM_VERSION``
     - ROCm root used for ``CMAKE_PREFIX_PATH`` and the default install prefix.
   * - ``ROCM_VERSION``
     - Read from ``${ROCM_PATH}/.info/version``, or from
       ``${ROCM_PATH}/core/.info/version`` in the ROCm 7.11+ layout, when
       unset or empty
     - ROCm version string for path logic and compatibility checks.
   * - ``CMAKE_INSTALL_PREFIX``
     - ``${ROCM_PATH}`` when left at the CMake default
     - Install root for libraries, headers, and tools.
   * - ``BUILD_SHARED_LIBS``
     - ``ON``
     - Builds shared libraries when ``ON`` and static libraries when ``OFF``.
   * - ``HIPFILE_CXX_STANDARD``
     - ``20``
     - C++ dialect. Allowed values are ``20``, ``23``, and ``26``. ``26``
       requires CMake 3.30 or later.
   * - ``HIPFILE_INSTALL_EXAMPLES``
     - ``ON``
     - Installs sample binaries such as ``aiscp`` when enabled.
   * - ``HIPFILE_INSTALL_TOOLS``
     - ``ON``
     - Installs host tools such as ``ais-stats`` when enabled on AMD builds.
   * - ``HIPFILE_BUILD_DOCS``
     - ``OFF``
     - Enables the ``hipfile-doc`` target when ``ON``. Requires Doxygen in your
       environment. The target writes the API reference as HTML, XML, and
       LaTeX to ``docs`` in the build directory, and fails if Doxygen warns.
       When CMake also finds ``pdflatex``, ``makeindex``, and ``make``, the
       target builds a PDF too, ``docs/latex/refman.pdf``.
   * - ``HIPFILE_USE_CODE_COVERAGE``
     - ``OFF``
     - Adds LLVM coverage instrumentation. Requires Clang as the C++
       compiler; configuring with any other compiler fails.
   * - ``HIPFILE_WERROR``
     - ``OFF``
     - Treats compiler warnings as errors in hipFile's own targets (the
       library, tests, examples, and tools), but not in third-party code. It
       sets CMake's ``COMPILE_WARNING_AS_ERROR`` target property, so
       ``cmake --compile-no-warning-as-error`` turns it off again. It's off
       by default so that a compiler that hipFile hasn't been tested with
       can't break the build with a new warning. CI turns it on.
   * - ``BUILD_TESTING``
     - ``ON`` unless you pass ``-DBUILD_TESTING=OFF``
     - Controls whether the hipFile test binaries are built.
   * - ``CMAKE_BUILD_TYPE``
     - ``RelWithDebInfo``
     - CMake build flavor. Other common values are ``Debug``, ``Release``,
       ``MinSizeRel``, and ``None``. Multi-configuration generators, such as
       Ninja Multi-Config, ignore it and choose the configuration at build
       time.

.. note::

   The ``HIPFILE_`` options were previously named with an ``AIS_`` prefix (for
   example, ``AIS_CXX_STANDARD``). The ``AIS_`` names still work but are
   deprecated, and CMake prints a deprecation warning when you use them.
