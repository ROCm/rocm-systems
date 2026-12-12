.. meta::
   :description: ROCm Systems Profiler binary instrumentation and rewrite documentation and reference
   :keywords: rocprof-sys, rocprofiler-systems, Omnitrace, ROCm, binary instrumentation, binary rewrite, profiler, tracking, visualization, tool, Instinct, accelerator, AMD

****************************************************
Instrumenting and rewriting a binary application
****************************************************

There are two ways to perform instrumentation with the ``rocprof-sys-instrument`` executable:

* Runtime instrumentation
* Binary rewrite

.. note::

   The experimental ``rocsys`` command exposes these two modes as
   ``rocsys instrument`` and ``rocsys rewrite``. See :doc:`using-rocsys`.

Here is a comparison of the two modes:

* Runtime instrumentation of the application using the ``rocprof-sys-instrument`` executable
  (analogous to ``gdb --args <program> <args>``)

  * This mode is the default if the ``-o`` command-line option is not used
  * Runtime instrumentation supports instrumenting not only the target executable but also
    the shared libraries loaded by the target executable. Consequently, this mode consumes more memory,
    takes longer to perform the instrumentation, and tends to add more significant overhead to the
    runtime of the application.
  * This mode is recommended if you want to analyze not only the performance of your executable and/or
    libraries but also the performance of the library dependencies

  .. note::

     To attach to and profile an already running process, use the ``rocprof-sys-attach``
     executable instead. See :doc:`Attaching to a running process <./attaching-to-running-process>`.

* Binary rewrite to generate a new executable or library with the instrumentation built-in

  * This mode is activated through the ``-o <output-file>`` option
  * Binary rewriting is limited to the text section of the target executable or library. It does not instrument
    the dynamically-linked libraries. Consequently, this mode performs the
    instrumentation significantly faster
    and has a much lower overhead when running the instrumented executable and libraries.
  * Binary rewriting is the recommended mode when the target executable uses
    process-level parallelism (for example, MPI)
  * If the target executable has a minimal ``main`` routine and the bulk of your
    application is in one specific dynamic library,
    see :ref:`binary-rewriting-library-label` for help

The rocprof-sys-instrument executable
========================================

Instrumentation is performed with the ``rocprof-sys-instrument`` executable. For more details, use the ``-h`` or ``--help`` option to
view the help menu.

.. code-block:: shell

   $ rocprof-sys-instrument --help
   [rocprof-sys-instrument] Usage: rocprof-sys-instrument [ --help (count: 0, dtype: bool)
                                                         --version (count: 0, dtype: bool)
                                                         --verbose (max: 1, dtype: bool)
                                                         --error (max: 1, dtype: boolean)
                                                         --debug (max: 1, dtype: bool)
                                                         --log (count: 1)
                                                         --log-file (count: 1)
                                                         --simulate (max: 1, dtype: boolean)
                                                         --dump-info (max: 0)
                                                         --print-format (min: 1, dtype: string)
                                                         --print-dir (count: 1, dtype: string)
                                                         --print-available (count: 1)
                                                         --print-instrumented (count: 1)
                                                         --print-coverage (count: 1)
                                                         --print-excluded (count: 1)
                                                         --print-overlapping (count: 1)
                                                         --print-instructions (max: 1, dtype: bool)
                                                         --output (min: 0, dtype: string)
                                                         --mode (count: 1)
                                                         --force (max: 1, dtype: bool)
                                                         --command (count: 1)
                                                         --prefer (count: 1)
                                                         --library (count: unlimited)
                                                         --main-function (count: 1)
                                                         --load (count: unlimited, dtype: string)
                                                         --load-instr (count: unlimited, dtype: filepath)
                                                         --init-functions (count: unlimited, dtype: string)
                                                         --fini-functions (count: unlimited, dtype: string)
                                                         --all-functions (max: 1, dtype: boolean)
                                                         --function-include (count: unlimited)
                                                         --function-exclude (count: unlimited)
                                                         --function-restrict (count: unlimited)
                                                         --caller-include (count: unlimited)
                                                         --module-include (count: unlimited)
                                                         --module-exclude (count: unlimited)
                                                         --module-restrict (count: unlimited)
                                                         --internal-function-include (count: unlimited)
                                                         --internal-module-include (count: unlimited)
                                                         --instruction-exclude (count: unlimited)
                                                         --internal-library-deps (min: 0, dtype: boolean)
                                                         --internal-library-append (count: unlimited)
                                                         --internal-library-remove (count: unlimited)
                                                         --linkage (min: 1)
                                                         --visibility (min: 1)
                                                         --label (count: unlimited, dtype: string)
                                                         --config (min: 1, dtype: string)
                                                         --env (count: unlimited)
                                                         --mpi (max: 1, dtype: bool)
                                                         --instrument-loops (max: 1, dtype: boolean)
                                                         --min-instructions (count: 1, dtype: int)
                                                         --min-address-range (count: 1, dtype: int)
                                                         --min-instructions-loop (count: 1, dtype: int)
                                                         --min-address-range-loop (count: 1, dtype: int)
                                                         --max-library-functions (count: 1, dtype: int)
                                                         --coverage (max: 1, dtype: bool)
                                                         --dynamic-callsites (max: 1, dtype: boolean)
                                                         --traps (max: 1, dtype: boolean)
                                                         --loop-traps (max: 1, dtype: boolean)
                                                         --allow-overlapping (max: 1, dtype: bool)
                                                         --exclude-internal-lib-paths (max: 1, dtype: boolean)
                                                         --exe-only (max: 1, dtype: boolean)
                                                         --batch-size (count: 1, dtype: int)
                                                         --dyninst-rt (min: 1, dtype: filepath)
                                                         --dyninst-options (count: unlimited)
                                                       ] -- <CMD> <ARGS>

Options:
    -h, -?, --help                 Shows this page (count: 0, dtype: bool)
    --version                      Prints the version and exit (count: 0, dtype: bool)

    [DEBUG OPTIONS]

    -v, --verbose                  Verbose output (max: 1, dtype: bool)
    -e, --error                    All warnings produce runtime errors (max: 1, dtype: boolean)
    --debug                        Debug output (max: 1, dtype: bool)
    --log                          Number of log entries to display after an error. Any value < 0 will emit the entire log
                                   (count: 1)
    --log-file                     Write the log out the specified file during the run (count: 1)
    --simulate                     Exit after outputting diagnostic {available,instrumented,excluded,overlapping} module
                                   function lists, e.g. available.txt (max: 1, dtype: boolean)
    --dump-info                    Write diagnostic module function reports (available, instrumented, excluded, coverage,
                                   overlapping) to {print-dir}/instrumentation/. Includes per-function heuristic constraint
                                   results in {print-format} formats (max: 0)
    --print-format [ json | txt | xml ]
                                   Output file format(s) for --dump-info diagnostic reports, e.g.
                                   {print-dir}/instrumentation/available.txt (min: 1, dtype: string)
    --print-dir                    Output directory for --dump-info diagnostic reports. Files are written to
                                   {print-dir}/instrumentation/ (count: 1, dtype: string)
    --print-available [ functions | functions+ | modules | pair | pair+ ]
                                   Print the available entities for instrumentation (functions, modules, or module-function
                                   pair) to stdout after applying regular expressions (count: 1)
    --print-instrumented [ functions | functions+ | modules | pair | pair+ ]
                                   Print the instrumented entities (functions, modules, or module-function pair) to stdout
                                   after applying regular expressions (count: 1)
    --print-coverage [ functions | functions+ | modules | pair | pair+ ]
                                   Print the instrumented coverage entities (functions, modules, or module-function pair) to
                                   stdout after applying regular expressions (count: 1)
    --print-excluded [ functions | functions+ | modules | pair | pair+ ]
                                   Print the entities for instrumentation (functions, modules, or module-function pair)
                                   which are excluded from the instrumentation to stdout after applying regular expressions
                                   (count: 1)
    --print-overlapping [ functions | functions+ | modules | pair | pair+ ]
                                   Print the entities for instrumentation (functions, modules, or module-function pair)
                                   which overlap other function calls or have multiple entry points to stdout after applying
                                   regular expressions (count: 1)
    --print-instructions           Print the instructions for each basic-block in the JSON/XML outputs (max: 1, dtype: bool)

    [MODE OPTIONS]

    -o, --output                   Enable generation of a new executable (binary-rewrite). If a filename is not provided,
                                   rocprof-sys will use the basename and output to the cwd, unless the target binary is in
                                   the cwd. In the latter case, rocprof-sys will either use ${PWD}/<basename>.inst
                                   (non-libraries) or ${PWD}/instrumented/<basename> (libraries) (min: 0, dtype: string)
    -M, --mode [ coverage | sampling | trace ]
                                   Instrumentation mode. 'trace' mode instruments the selected functions, 'sampling' mode
                                   only instruments the main function to start and stop the sampler. (count: 1)
    -f, --force                    Force the command-line argument configuration, i.e. don't get cute. Useful for forcing
                                   runtime instrumentation of an executable that [A] Dyninst thinks is a library after
                                   reading ELF and [B] whose name makes it look like a library (e.g. starts with 'lib'
                                   and/or ends in '.so', '.so.*', or '.a') (max: 1, dtype: bool)
    -c, --command                  Input executable and arguments (if '-- <CMD>' not provided) (count: 1)

    [LIBRARY OPTIONS]

    --prefer [ shared | static ]   Prefer this library types when available (count: 1)
    -L, --library                  Libraries with instrumentation routines (default: "librocprof-sys-dl") (count: unlimited)
    -m, --main-function            The primary function to instrument around, e.g. 'main' (count: 1)
    --load                         Supplemental instrumentation library names w/o extension (e.g. 'libinstr' for
                                   'libinstr.so' or 'libinstr.a') (count: unlimited, dtype: string)
    --load-instr                   Load {available,instrumented,excluded,overlapping}-instr JSON or XML file(s) and override
                                   what is read from the binary (count: unlimited, dtype: filepath)
    --init-functions               Initialization function(s) for supplemental instrumentation libraries (see '--load'
                                   option) (count: unlimited, dtype: string)
    --fini-functions               Finalization function(s) for supplemental instrumentation libraries (see '--load' option)
                                   (count: unlimited, dtype: string)
    --all-functions                When finding functions, include the functions which are not instrumentable. This is
                                   purely diagnostic for the available/excluded functions output (max: 1, dtype: boolean)

    [SYMBOL SELECTION OPTIONS]

    -I, --function-include         Regex(es) for including functions (despite heuristics) (count: unlimited)
    -E, --function-exclude         Regex(es) for excluding functions (always applied) (count: unlimited)
    -R, --function-restrict        Regex(es) for restricting functions only to those that match the provided
                                   regular-expressions (count: unlimited)
    --caller-include               Regex(es) for including functions that call the listed functions (despite heuristics)
                                   (count: unlimited)
    -MI, --module-include          Regex(es) for selecting modules/files/libraries (despite heuristics) (count: unlimited)
    -ME, --module-exclude          Regex(es) for excluding modules/files/libraries (always applied) (count: unlimited)
    -MR, --module-restrict         Regex(es) for restricting modules/files/libraries only to those that match the provided
                                   regular-expressions (count: unlimited)
    --internal-function-include    Regex(es) for including functions which are (likely) utilized by rocprof-sys itself. Use
                                   this option with care. (count: unlimited)
    --internal-module-include      Regex(es) for including modules/libraries which are (likely) utilized by rocprof-sys
                                   itself. Use this option with care. (count: unlimited)
    --instruction-exclude          Regex(es) for excluding functions containing certain instructions (count: unlimited)
    --internal-library-deps        Treat the libraries linked to the internal libraries as internal libraries. This increase
                                   the internal library processing time and consume more memory (so use with care) but may
                                   be useful when the application uses Boost libraries and Dyninst is dynamically linked
                                   against the same boost libraries (min: 0, dtype: boolean)
    --internal-library-append      Append to the list of libraries which rocprof-sys treats as being used internally, e.g.
                                   rocprof-sys will find all the symbols in this library and prevent them from being
                                   instrumented. (count: unlimited)
    --internal-library-remove [ ld-linux-x86-64.so.2
                                libBrokenLocale.so.1
                                libLLVM.so
                                libamd_comgr.so
                                libamd_smi.so
                                libanl.so.1
                                libbfd.so
                                libbz2.so
                                libc.so.6
                                libcaliper.so
                                libclang-cpp.so
                                libcommon.so
                                libdl.so.2
                                libdw.so
                                libdwarf.so
                                libdyninstAPI_RT.so
                                libelf.so
                                libgcc_s.so.1
                                libgotcha.so
                                libhsa-runtime64.so
                                liblikwid.so
                                liblzma.so
                                libnsl.so.1
                                libnss_compat.so.2
                                libnss_db.so.2
                                libnss_dns.so.2
                                libnss_files.so.2
                                libnss_hesiod.so.2
                                libnss_ldap.so.2
                                libpapi.so
                                libpfm.so
                                libprofiler.so
                                libpthread.so.0
                                libresolv.so.2
                                librocm_smi64.so
                                librocmtools.so
                                librocprofiler-register.so
                                librocprofiler-sdk-roctx.so
                                librocprofiler-sdk.so
                                librocprofiler64.so
                                libroctracer64.so
                                libroctx64.so
                                librt.so.1
                                libstdc++.so.6
                                libtcmalloc.so
                                libtcmalloc_and_profiler.so
                                libtcmalloc_debug.so
                                libtcmalloc_minimal.so
                                libtcmalloc_minimal_debug.so
                                libthread_db.so.1
                                libunwind-coredump.so
                                libunwind-generic.so
                                libunwind-ptrace.so
                                libunwind-setjmp.so
                                libunwind-x86_64.so
                                libunwind.so
                                libutil.so.1
                                libz.so
                                libzstd.so ]
                                   Remove the specified libraries from being treated as being used internally, e.g.
                                   rocprof-sys will permit all the symbols in these libraries to be eligible for
                                   instrumentation. (count: unlimited)
    --linkage [ global | local | unique | unknown | weak ]
                                   Only instrument functions with specified linkage (default: global, local, unique) (min:
                                   1)
    --visibility [ default | hidden | internal | protected | unknown ]
                                   Only instrument functions with specified visibility (default: default, internal, hidden,
                                   protected) (min: 1)

    [RUNTIME OPTIONS]

    --label [ args | file | line | return ]
                                   Labeling info for functions. By default, just the function name is recorded. Use these
                                   options to gain more information about the function signature or location of the
                                   functions (count: unlimited, dtype: string)
    -C, --config                   Read in a configuration file and encode these values as the defaults in the executable
                                   (min: 1, dtype: string)
    --env                          Environment variables to add to the runtime in form VARIABLE=VALUE. E.g. use '--env
                                   ROCPROFSYS_PROFILE=ON' to default to using timemory instead of perfetto (count:
                                   unlimited)
    --mpi                          Enable MPI support (requires rocprof-sys built w/ full or partial MPI support). NOTE:
                                   this will automatically be activated if MPI_Init, MPI_Init_thread, MPI_Finalize,
                                   MPI_Comm_rank, or MPI_Comm_size are found in the symbol table of target (max: 1, dtype:
                                   bool)

    [GRANULARITY OPTIONS]

    -l, --instrument-loops         Instrument at the loop level (max: 1, dtype: boolean)
    -i, --min-instructions         If the number of instructions in a function is less than this value, exclude it from
                                   instrumentation (count: 1, dtype: int)
    -r, --min-address-range        If the address range of a function is less than this value, exclude it from
                                   instrumentation (count: 1, dtype: int)
    --min-instructions-loop        If the number of instructions in a function containing a loop is less than this value,
                                   exclude it from instrumentation (count: 1, dtype: int)
    --min-address-range-loop       If the address range of a function containing a loop is less than this value, exclude it
                                   from instrumentation (count: 1, dtype: int)
    --max-library-functions        Skip shared libraries whose procedure count exceeds this threshold. Useful for keeping
                                   instrumentation overhead manageable. The target executable is never gated by this. This
                                   check is bypassed by module include/restrict regexes (--module-include/-MI,
                                   --module-restrict/-MR) and function include/restrict regexes (--function-include/-I,
                                   --function-restrict/-R). 0 = disabled. (count: 1, dtype: int)
    --coverage [ basic_block | function | none ]
                                   Enable recording the code coverage. If instrumenting in coverage mode ('-M converage'),
                                   this simply specifies the granularity. If instrumenting in trace or sampling mode, this
                                   enables recording code-coverage in addition to the instrumentation of that mode (if any).
                                   (max: 1, dtype: bool)
    --dynamic-callsites            Force instrumentation if a function has dynamic callsites (e.g. function pointers) (max:
                                   1, dtype: boolean)
    --traps                        Instrument points which require using a trap. On the x86 architecture, because
                                   instructions are of variable size, the instruction at a point may be too small for
                                   Dyninst to replace it with the normal code sequence used to call instrumentation. Also,
                                   when instrumentation is placed at points other than subroutine entry, exit, or call
                                   points, traps may be used to ensure the instrumentation fits. In this case, Dyninst
                                   replaces the instruction with a single-byte instruction that generates a trap. (max: 1,
                                   dtype: boolean)
    --loop-traps                   Instrument points within a loop which require using a trap (only relevant when
                                   --instrument-loops is enabled). (max: 1, dtype: boolean)
    --allow-overlapping            Allow dyninst to instrument either multiple functions which overlap (share part of same
                                   function body) or single functions with multiple entry points. For more info, see Section
                                   2 of the DyninstAPI documentation. (max: 1, dtype: bool)
    --exclude-internal-lib-paths
                                   By default, each internal library is excluded only at the path linked at startup. When
                                   enabled, every on-disk path matching an internal library's filename is excluded. Useful
                                   when the application dlopen()s a different copy at runtime. (max: 1, dtype: boolean)
    --exe-only                     Shorthand for excluding every shared library from instrumentation, leaving only the main
                                   executable. Only takes effect during runtime instrumentation; ignored in binary-rewrite
                                   mode. (max: 1, dtype: boolean)

    [DYNINST OPTIONS]

    -b, --batch-size               Dyninst supports batch insertion of multiple points during runtime instrumentation. If
                                   one large batch insertion fails, this value will be used to create smaller batches.
                                   Larger batches generally decrease the instrumentation time (count: 1, dtype: int)
    --dyninst-rt                   Path(s) to the dyninstAPI_RT library (min: 1, dtype: filepath)
    --dyninst-options [ BaseTrampDeletion
                        DebugParsing
                        DelayedParsing
                        InstrStackFrames
                        MergeTramp
                        SaveFPR
                        TrampRecursive
                        TypeChecking ]
                                   Advanced dyninst options: BPatch::set<OPTION>(bool), e.g. bpatch->setTrampRecursive(true)
                                   (count: unlimited)

``rocprof-sys-instrument`` uses a similar syntax as LLVM to separate command-line arguments from the
application's arguments. It uses a standalone
double-hyphen (``--``) as a separator.
All arguments preceding the double-hyphen
are interpreted as belonging to ROCm Systems Profiler and all arguments following the
double-hyphen are interpreted as being part of the
application and its arguments. In binary rewrite mode, all application arguments after the first argument
are ignored. As an example, ``./rocprof-sys-instrument -o ls.inst -- ls -l`` interprets ``ls`` as
the target to instrument, ignoring the ``-l`` argument,
and generates a ``ls.inst`` executable that you can subsequently run using the
``rocprof-sys-run -- ls.inst -l`` command.

Runtime instrumentation example
========================================

The following example shows how to enable runtime instrumentation.

.. code-block:: shell

   rocprof-sys-instrument <rocprof-sys-options> -- <exe> [<exe-options>...]

Binary rewrite
========================================

This example demonstrates how to rewrite a binary.

.. code-block:: shell

   rocprof-sys-instrument <rocprof-sys-options> -o <name-of-new-exe-or-library> -- <exe-or-library>

.. _binary-rewriting-library-label:

Binary rewrite of a library
-----------------------------------

Many applications bundle the bulk of their functionality into one or more
dynamic libraries and have a relatively simple ``main``
which links to these libraries and serves as the "driver" for
setting up the workflow. If you perform a binary rewrite of an
executable like this and find there is insufficient information, you
can either switch to runtime instrumentation or perform a
binary rewrite on the relevant libraries.

Support for stand-alone binary rewriting of a dynamic library without a binary rewrite of
the executable is a beta feature.
In general, it is supported as long as the library contains the ``_init`` and
``_fini`` symbols but these symbols are not
standardized to the extent of ``main`` in an executable.

Here is the recommended workflow for the binary rewrite of a library:

#. Determine the names of the dynamically linked libraries of interest using ``ldd``
#. Generate a binary rewrite of the executable
#. Generate a binary rewrite of the desired libraries with the same base name as the
   original library, for example, ``libfoo.so.2`` instead of ``libfoo.so``,  and output the instrumented
   library into a different folder than the original library.

#. Prefix the ``LD_LIBRARY_PATH`` executable with the output folder from the previous step
#. Use ``ldd`` to verify that the instrumented executable can resolve the location of the instrumented library

Binary rewrite of a library example
-----------------------------------

The ``foo`` executable is dynamically linked to ``libfoo.so.2``:

.. code-block:: shell

   $ pwd
   /home/user
   $ which foo
   /usr/local/bin/foo
   $ ldd /usr/local/bin/foo
         ...
         libfoo.so.2 => /usr/local/lib/libfoo.so.2 (...)
         ...

Generate binary rewrites of ``foo`` and ``libfoo.so.2``:

.. code-block:: shell

   rocprof-sys-instrument -o ./foo.inst -- foo
   rocprof-sys-instrument -o ./libfoo.so.2 -- /usr/local/lib/libfoo.so.2

At this point, the instrumented ``foo.inst`` executable still dynamically loads the
original ``libfoo.so.2`` in ``/usr/local/lib``:

.. code-block:: shell

   $ ldd ./foo.inst
         ...
         libfoo.so.2 => /usr/local/lib/libfoo.so.2 (...)
         ...

Prefix the ``LD_LIBRARY_PATH`` environment variable with the folder containing
the instrumented ``libfoo.so.2``:

.. code-block:: shell

   export LD_LIBRARY_PATH=/home/user:${LD_LIBRARY_PATH}

``foo.inst`` now loads the instrumented library when it runs:

.. code-block:: shell

   $ ldd ./foo.inst
         ...
         libfoo.so.2 => /home/user/libfoo.so.2 (...)
         ...

.. _selective-instrumentation:

Selective instrumentation
========================================

The default behavior of ``rocprof-sys-instrument`` does not instrument every symbol in the binary.
The default rules are:

* Skip instrumenting large shared libraries

  * Processing a large amount of functions for instrumentation is expensive in time.
    By default, to reduce this cost, libraries with more than 20000 functions are excluded.
    This limit can be modified with the ``--max-library-functions`` option. Setting it to ``0`` disables the limit.

* Skip instrumenting dynamic call-sites (such as function pointers)

  * The ``--dynamic-callsites`` option forces instrumentation for all dynamic call-sites

* The cost of a function can be loosely approximated by the number of
  instructions. By default, ``rocprof-sys-instrument`` only instruments functions
  with at least 1024 instructions

  * The  ``--min-instructions`` option modifies this heuristic for all functions which do not contain loops
  * The ``--min-instructions-loop`` option modifies this heuristic for functions which contain loops.

* The cost of a function can be also be loosely approximated by the size of the function
  in the binary so this heuristic can be used in lieu of or in addition to the
  minimum number of instructions

  * The ``--min-address-range`` option modifies this heuristic for all functions which do not contain loops
  * The ``--min-address-range-loop`` option modifies this heuristic for functions which contain loops

* Skip instrumentation points which require using a trap

  * See the description for the ``--traps`` and ``--loop-traps`` options for more information

* Skip instrumenting loops within the body of a function

  * The ``--instrument-loops`` option enables this behavior

* Skip instrumenting functions with overlapping function bodies and single
  functions with multiple entry point

  * These behaviors arise from various optimizations. Enable instrumenting for these functions
    by using the ``--allow-overlapping`` option

.. note::

   The separate loop options ``--min-instructions-loop`` and ``--min-address-range-loop``
   are provided because functions with loops can be compact in the binary while also being costly

Viewing the available, instrumented, excluded, and overlapping functions
-------------------------------------------------------------------------

When ``--dump-info`` is passed to ``rocprof-sys-instrument``,
it generates files that detail which functions
were available for instrumentation (along with the module they were defined in), actually instrumented,
excluded, and which contained overlapping function bodies.
By default, these files are saved to the ``rocprofsys-<NAME>-output/instrumentation/`` folder
where ``<NAME>`` is the base name of the targeted binary (or
the base name of the resulting executable in the case of binary rewrite). For example,
``rocprof-sys-instrument --dump-info -- ls`` outputs these files to
``rocprofsys-ls-output/instrumentation/``
whereas ``rocprof-sys-instrument --dump-info -o ls.inst -- ls`` places them in
``rocprofsys-ls.inst-output/instrumentation/``.
The output directory can be changed with ``--print-dir`` and the file format(s) with ``--print-format``.

To generate these files without running or generating an
executable, combine ``--dump-info`` with the ``--simulate`` option:

.. code-block:: shell

   rocprof-sys-instrument --dump-info --simulate -- foo
   rocprof-sys-instrument --dump-info --simulate -o foo.inst -- foo

Excluding and including modules and functions
----------------------------------------------

ROCm Systems Profiler has a set of six command-line options which each accept one or more
regular expressions for customizing the scope of which module and/or functions are
instrumented. Multiple regex patterns per option are treated as an OR operation,
for example, ``--module-include libfoo libbar`` is effectively the same as ``--module-include 'libfoo|libbar'``.

To force the inclusion of certain modules and/or function
without changing any of the heuristics, use the ``--module-include`` and/or ``--function-include`` options.
These options do not exclude modules or functions which do
not satisfy their regular expression.

To narrow the scope of the instrumentation to a specific set
of libraries and/or functions, use the ``--module-restrict`` and ``--function-restrict`` options.
These options let you exclusively select the union of one or more
regular expressions, regardless of whether or not the functions satisfy the
previously-mentioned default heuristics. Any function or module that is not within
the union of these regular expressions is excluded from instrumentation.

To avoid instrumenting a set of modules and/or functions,
use the ``--module-exclude`` and ``--function-exclude`` options.
These options are always applied, even if the module or function
satisfies the "restrict" or "include" regular expression.

.. _available-module-function-output:

An example of the available module and function info output
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: shell

   rocprof-sys-instrument -o par.inst --dump-info --simulate -- ./parallel-overhead

.. code-block:: shell

     StartAddress   AddressRange  #Instructions  Ratio Linkage Visibility  Module                                                                                   Function                                                                                 FunctionSignature
           0x24c2             60             20   3.00  unknown    unknown .../examples/parallel-...                                                                fib                                                                                      fib
           0x270f           1422            309   4.60  unknown    unknown .../examples/parallel-...                                                                main                                                                                     main
           0x24fe            529            128   4.13  unknown    unknown .../examples/parallel-...                                                                run                                                                                      run
           0x2cee            692            175   3.95  unknown    unknown .../examples/parallel-...                                                                std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>...         std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>...
           0x2c98              5              2   2.50  unknown    unknown .../examples/parallel-...                                                                std::thread::_M_thread_deps_never_run                                                    std::thread::_M_thread_deps_never_run
           0x26e2             45             15   3.00  unknown    unknown .../examples/parallel-...                                                                std::thread::_State_impl<std::thread::_Invoker<std::tuple<main::{lambda(unsig...         std::thread::_State_impl<std::thread::_Invoker<std::tuple<main::{lambda(unsig...
           0x2480             28              7   4.00  unknown    unknown .../examples/parallel-...                                                                std::thread::_State_impl<std::thread::_Invoker<std::tuple<main::{lambda(unsig...         std::thread::_State_impl<std::thread::_Invoker<std::tuple<main::{lambda(unsig...
           0x249c             38             11   3.45  unknown    unknown .../examples/parallel-...                                                                std::thread::_State_impl<std::thread::_Invoker<std::tuple<main::{lambda(unsig...         std::thread::_State_impl<std::thread::_Invoker<std::tuple<main::{lambda(unsig...
   ...

An example of instrumented module and function info output
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: shell

   rocprof-sys-instrument -o par2.inst --dump-info --simulate -I fib run main -- ./parallel-overhead

After the heuristics are applied based on the pattern in :ref:`available-module-function-output`,
the selected module and functions are:

.. code-block:: shell

     StartAddress   AddressRange  #Instructions  Ratio Linkage Visibility  Module                                                                                   Function    FunctionSignature
           0x24c2             60             20   3.00  unknown    unknown .../examples/parallel-...                                                                fib         fib

Sampling
========================================

.. note::

   This capability has been deprecated in favor of :doc:`Call stack sampling <./sampling-call-stack>`.

By default, ``rocprof-sys-instrument`` uses ``--mode trace`` for instrumentation. The ``--mode sampling`` option
only instruments ``main`` in an executable. It activates both CPU call-stack sampling and
background system-level thread sampling by default.
Tracing capabilities which do not rely on instrumentation, such as the HIP API and kernel tracing
are still available.

The ROCm Systems Profiler sampling capabilities are always available, even in trace mode, but are deactivated by default.
To activate sampling in trace mode, set ``ROCPROFSYS_USE_SAMPLING=ON`` in the environment
or in an ROCm Systems Profiler configuration file.

Embedding a default configuration
========================================

Use the ``--env`` option to embed a default configuration into the target. Although this option
works for runtime instrumentation, it is most useful when generating new binaries because the generated
binary can be used later on in a different login session when the environment might have changed.

For example, if the following commands are run,
the configuration settings are not be preserved for subsequent sessions:

.. code-block:: shell

   rocprof-sys-instrument -o ./foo.inst -- ./foo
   export ROCPROFSYS_USE_SAMPLING=ON
   export ROCPROFSYS_SAMPLING_FREQ=5
   rocprof-sys-run -- ./foo.inst

Whereas the following command preserves those environment variables:

.. code-block:: shell

   rocprof-sys-instrument -o ./foo.samp --env ROCPROFSYS_USE_SAMPLING=ON ROCPROFSYS_SAMPLING_FREQ=5 -- ./foo

They can now be used in future sessions.

.. code-block:: shell

   # will sample 5x per second
   rocprof-sys-run -- ./foo.samp

Even though the environment variables are preserved, subsequent sessions can still override those defaults:

.. code-block:: shell

   # will sample 100x per second
   export ROCPROFSYS_SAMPLING_FREQ=100
   rocprof-sys-run -- ./foo.samp

.. _rpath-troubleshooting:

Troubleshooting
----------------------------------------------

Checking for RPATH
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If ``ldd ./foo.inst`` from the :ref:`binary-rewriting-library-label`
section still returns ``/usr/local/lib/libfoo.so.2``, the executable could have
an rpath encoded in the binary.
This ELF entry results in the dynamic linker ignoring ``LD_LIBRARY_PATH`` if
it finds ``libfoo.so.2`` in the rpath.
Using the ``objdump`` tool, perform the following query:

.. code-block:: shell

   objdump -p <exe-or-library> | egrep 'RPATH|RUNPATH'

If this produces output that appears similar to this output.:

.. code-block:: shell

   RUNPATH              $ORIGIN:$ORIGIN/../lib

Remove or modify the rpath to get ``foo.inst`` to resolve
to the instrumented ``libfoo.so.2`` as explained in the next section.

Modifying an RPATH
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This code snippet uses the ``patchelf`` tool to modify the rpath of the given executable
or library to ``/home/user``, which is where the instrumented libraries are located.

.. note::

   This functionality requires the ``patchelf`` package.

.. code-block:: shell

   patchelf --remove-rpath <exe-or-library>
   patchelf --set-rpath '/home/user' <exe-or-library>

Main function detection issues
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If ROCm Systems Profiler fails to detect or instrument your program's main function, you can explicitly specify it using the ``--main-function`` (or ``-m``) option.

.. code-block:: shell

   rocprof-sys-instrument --main-function '<function-symbol-name>' -o ./foo.inst -- ./foo

Failed to transform trace error
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

During instrumentation, it is possible for Dyninst to fail to process certain sequences of instructions in a function.
When this occurs, an error message is always logged to the console that reads:

.. code-block:: shell

   Failed to transform trace <N> in function '<func>' in module '<module>' in object '<object>' at address <address>

If instrumentation then fails, it may be possible to fix the issue by excluding ``<func>`` from instrumentation.

.. code-block:: shell

   rocprof-sys-instrument --function-exclude '<func>' -- ./foo

.. note::

   Even with ``--function-exclude``, this error may still appear for ``<func>``. While
   it may not be fatal, Dyninst must relocate all functions that share basic blocks
   (overlapping functions) together. If an instrumented function shares code with
   ``<func>``, Dyninst will pull ``<func>`` into the relocation set regardless of the
   exclude list.

   To resolve this, exclude the overlapping neighbors as well, or use
   ``--module-exclude '<module>'`` or ``--module-exclude '<object>'`` to exclude the
   entire module or object containing the problematic function. Be aware that doing so
   will exclude other functions that reside in the same module or object.
