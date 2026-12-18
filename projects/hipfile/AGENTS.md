# AGENTS.md

Guidance for AI coding agents working on hipFile. hipFile is AMD's Infinity
Storage (AIS) library for direct-to-GPU file I/O on ROCm, with C and Python
APIs for synchronous, asynchronous, and batch I/O; see [README.md](README.md)
for scope and
[docs/install/build-from-source.rst](docs/install/build-from-source.rst) for
building.

hipFile lives in the [rocm-systems](https://github.com/ROCm/rocm-systems)
monorepo, under `projects/hipfile`. Unless a section says otherwise, run
commands from `projects/hipfile`; paths are relative to it. The CI workflows
are at the top of the monorepo, in
[`.github/workflows/hipfile-*.yml`](../../.github/workflows).

Ignore `nvidia_detail` directories (`src/nvidia_detail`,
`test/nvidia_detail`) and the `CMAKE_HIP_PLATFORM=nvidia` build. That code
isn't production code, isn't well maintained, and CI no longer builds it.

## Current practice and where it's heading

hipFile is older than its sister project hipObject (see
[Sister projects](#sister-projects)), and some of the rules below describe
where hipFile is heading rather than what all of its code does today. Those
rules are marked **Advisory**: existing code doesn't pass them yet, so no
build or CI job can enforce them. Follow them in new and changed code, and
don't make the existing count of findings worse, but don't rewrite unrelated
code to satisfy them unless you're asked to. An advisory rule becomes
mandatory once the code passes it. Rules without the mark apply to
everything.

## Project direction

hipFile is built by [TheRock](https://github.com/ROCm/TheRock), ROCm's build
system, as part of a much larger superproject build. Make changes that keep
working there:

- **Ask before changing compile or link options, dependency handling, or any
  other non-trivial CMake.** A superproject build has requirements that a
  standalone build doesn't show, so a change that works here can break there.
  For example, the GoogleTest programs are compiled and linked with
  `-pthread`, even though it looks redundant, because TheRock's sanitizer
  builds need it.
  Never remove it, and add it to any new GoogleTest program.
- **Link only against libraries TheRock already provides.** Getting a new
  link-time C dependency into TheRock is extremely difficult, and TheRock is
  moving to hermetic builds, where every dependency has to be declared and
  supplied by the build itself. A library from ROCm or one that TheRock
  vendors in its
  [`third-party`](https://github.com/ROCm/TheRock/tree/main/third-party)
  directory (system libraries are under `third-party/sysdeps`) is fine to
  use. Don't add any other link-time dependency without asking, and only
  after very careful consideration.
- **Don't assume hipFile is the top-level CMake project.** Use
  `PROJECT_SOURCE_DIR`/`PROJECT_BINARY_DIR`,
  `CMAKE_CURRENT_SOURCE_DIR`/`CMAKE_CURRENT_BINARY_DIR`, or the
  `HIPFILE_*_PATH` variables the top-level `CMakeLists.txt` sets, not
  `CMAKE_SOURCE_DIR`/`CMAKE_BINARY_DIR`. Prefix new cache variables with
  `HIPFILE_` and new CMake functions with `hipfile_`, and set flags per
  target, as `hipfile_set_compiler_flags()`
  ([`cmake/HipFileCompilerOptions.cmake`](cmake/HipFileCompilerOptions.cmake))
  does, rather than globally.
- **The `AIS_*` CMake options are deprecated** aliases for the `HIPFILE_*`
  ones ([`cmake/HipFileDeprecatedOptions.cmake`](cmake/HipFileDeprecatedOptions.cmake)).
  Don't add new `AIS_*` options or new uses of the old names. The
  `AIS_TESTING` compile definition is separate, and is still the name the
  code uses.
- **rocprofiler-sdk depends on hipFile's API dispatch table.** Its
  `hipfile/abi.cpp` checks the table's layout and version with its own
  `static_assert`s, so a change to the table can break the profiler's build
  after hipFile's PR merges. See [Public API](#public-api).

### Sister projects

The same team writes two sister projects:

- **hipObject**, RDMA-accelerated S3 object I/O for AMD GPUs, in its own
  repository for now ([ROCm/hipObject](https://github.com/ROCm/hipObject)),
  and expected to move into rocm-systems. It started from hipFile's
  conventions (its `.clang-format` and warning-suppression header came from
  here), but it's newer and its code and checks are stricter: dependencies
  passed in rather than looked up globally, Clang thread safety annotations,
  a coverage target, and more linters. It's the
  model for most of the **Advisory** rules here.
- **rocm-ernic**, in its own repository
  ([ROCm/rocm-ernic](https://github.com/ROCm/rocm-ernic)).

Borrow ideas from them freely. Ideas can flow the other way too. If you find
something in hipFile that one of them should adopt, or a bug or improvement in
them, ask whether to create a to-do file for it; don't create one or edit the
other project without asking.

## Toolchain and paths

- **ROCm**: If `ROCM_PATH` isn't set as a CMake or environment variable, it
  defaults to `/opt/rocm/core` when that holds a ROCm installation (the ROCm
  7.11+ layout) and to `/opt/rocm` otherwise; setting `ROCM_VERSION` changes
  this (see the top-level [`CMakeLists.txt`](CMakeLists.txt)). Put
  `/opt/rocm/bin` on `PATH` when running binaries you build.
- **Compiler**: hipFile is C++20 plus one HIP kernel
  (`test/system/amd/io-data-modification-kernel.hip`), so the project enables the C,
  CXX, and HIP languages, and configuring needs ROCm's HIP compiler.
  `amdclang++` is the usual C++ compiler, and the one TheRock uses, but the
  code has to build with upstream Clang and GCC too (see
  [C and C++](#c-and-c)). The standard library has to provide `<format>`:
  libstdc++ 13 (GCC 13) or later, which is the oldest that CI's images and
  TheRock use. Set `CMAKE_HIP_ARCHITECTURES` to limit the GPU
  targets the kernel is built for; CI's list is in
  [hipfile-build.yml](../../.github/workflows/hipfile-build.yml).

## Configure and build (default agent flow)

```bash
cmake -S . -B <build-dir> -DCMAKE_CXX_COMPILER=amdclang++
cmake --build <build-dir> --parallel
```

The library is `src/amd_detail/libhipfile.so` in the build directory.

**Delete your build directories when you're done with them**, unless you're
asked to keep them. Leftover builds fill `/tmp` and break other work on the
machine.

Notes:

- The default build type is `RelWithDebInfo`, and `BUILD_TESTING` is on by
  default.
- `HIPFILE_CXX_STANDARD` selects C++20 (the default), 23, or 26. C++26
  needs CMake 3.30 or later; configuring fails with older versions.
- CI's build workflow
  ([hipfile-build.yml](../../.github/workflows/hipfile-build.yml), started
  by [hipfile-ci-toplevel.yml](../../.github/workflows/hipfile-ci-toplevel.yml))
  builds with `amdclang++` across several Linux distributions and ROCm
  versions, and with `clang++` and `g++` on one distribution and ROCm
  version (the matrix is in `hipfile-ci-toplevel.yml`). Each job builds
  `Debug` and `Release`, both with `-DHIPFILE_WERROR=ON`, runs the unit
  tests in each, then packages the Debug build with `cpack`, installs the
  package, and builds the installed examples against it
  ([`util/ci-build-installed-examples.sh`](util/ci-build-installed-examples.sh)).
  The CI images are built from
  [`util/docker`](util/docker).
- One fixed image also runs the sanitizer builds
  ([hipfile-sanitizers.yml](../../.github/workflows/hipfile-sanitizers.yml)),
  clang-tidy
  ([hipfile-clang-tidy.yml](../../.github/workflows/hipfile-clang-tidy.yml)),
  CodeQL
  ([hipfile-codeql.yml](../../.github/workflows/hipfile-codeql.yml)), and the
  profiler ABI check
  ([hipfile-profiler-abi.yml](../../.github/workflows/hipfile-profiler-abi.yml)).

## Tests

- After a successful build, from the build directory:
  `ctest --output-on-failure -L unit`. The ctest labels are:
  - `unit`: the GoogleTest suites that don't need a GPU (`internal_tests`,
    which tests the library's internals with mocks, plus the CMake test of the
    deprecated `AIS_*` options). CI runs these in a plain container.
  - `system`: `hipfile_system_tests`, which needs a GPU and does real I/O in
    `HIPFILE_CAPABLE_DIR` (default `/tmp`). The fastpath tests need storage
    that supports it (check with `tools/ais-check/ais-check`); they fail
    without it unless configured with
    `-DHIPFILE_ALLOW_SKIP_FASTPATH_TESTS=ON`.
  - `stress`: short concurrency tests run under `gdb`: `state_mt`,
    `batch_mt`, and `hipfileread-cpu-visibility`, which runs once with only
    fastpath and once with only fallback in `HIPFILE_CAPABLE_DIR`. The
    `hipfileread-cpu-visibility` tests are skipped on GPUs whose VRAM the CPU
    can't map, and `-DHIPFILE_ALLOW_SKIP_FASTPATH_TESTS=ON` also skips its
    fastpath run where fastpath is unavailable. A build with
    `-DHIPFILE_USE_SANITIZERS=ON` runs them without `gdb`, since
    LeakSanitizer can't run under ptrace. The stress tests can pass for
    a while after a bug lands, so a failure may not come from the change
    you're looking at.

  System and stress tests may not work on every machine. CI runs them on
  self-hosted AIS runners
  ([hipfile-ci-system.yml](../../.github/workflows/hipfile-ci-system.yml))
  on several kinds of storage, along with
  [`util/ci-aiscp-test.sh`](util/ci-aiscp-test.sh), which copies files with
  the `aiscp` example on both I/O paths. To save runner time, they run only
  in the `amdclang++` C++20 builds; the `clang++`, `g++`, and C++23 builds
  run just the unit tests.
- **Every change to library behavior needs tests**
  ([STYLEGUIDE.md](STYLEGUIDE.md)): new functionality gets tests, including
  its error paths, and a bug fix gets a test that fails before the fix and
  passes after. Tests must run unattended.
- **Unit tests mock the outside world through `Context<T>`**
  ([`src/amd_detail/context.h`](src/amd_detail/context.h)). Library code
  reaches the system and the HIP runtime through `Context<Sys>::get()` and
  `Context<Hip>::get()` (and the library's own singletons, such as
  `Context<DriverState>`, the same way). In builds with `BUILD_TESTING` on
  (`AIS_TESTING` defined), a test replaces one with a Google Mock object for
  its lifetime: the mocks in `test/amd_detail/m*.h`, such as `MSys` in
  [`msys.h`](test/amd_detail/msys.h), hold a `ContextOverride<T>` that does
  it. Some tests share process-wide state through these singletons, so each
  test case runs in its own process (`gtest_discover_tests()`); don't rely on
  running a whole test binary at once.
- **Code coverage** isn't held to a target yet, but don't let it drop: cover
  the lines a change adds. To measure it, configure with Clang and
  `-DHIPFILE_USE_CODE_COVERAGE=ON`, run the unit tests, then run
  [`util/llvm-coverage.sh`](util/llvm-coverage.sh) `-b <build dir>` with
  ROCm's `llvm-profdata` and `llvm-cov` on `PATH`
  (`/opt/rocm/llvm/bin`). It writes `coverage-report.txt` (per file) and
  `coverage-lines.txt` (per line) in the build directory. CI's `amdclang++`
  C++20 jobs on Ubuntu put the report on the run's summary page.
- **Python**: the bindings' tests ([python/tests](python/tests/README.md))
  and the `ais-check` tests ([tools/ais-check/tests](tools/ais-check/tests/README.md))
  are hermetic pytest suites that need no GPU or ROCm: `python3 -m pytest` in
  either directory. `python/tests/main.py` is a separate end-to-end check
  that needs a GPU and AIS-capable storage. See [Python](#python) for
  building the bindings.

## Public API

- **Don't change the API in the public headers,
  [`include/hipfile.h`](include/hipfile.h) and
  [`include/hipfile-api-trace.h`](include/hipfile-api-trace.h), without
  explicit permission.** The API is everything that a consumer's code
  compiles or links against: the functions and their signatures, the types
  and struct layouts, the enumerators and their values, and the macros. Don't
  rename, move, reorder, or restyle declarations as a side effect of other
  work. If a change seems to need an API change, ask first.
- **The headers' documentation comments can change without asking**, and
  should, whenever a change makes them wrong or incomplete, such as a new
  requirement on callers or a new error a function can return. Change only
  the comments, not the declarations they document. Every public symbol in
  `hipfile.h` needs Doxygen markup, in the right `@defgroup` group, since the
  API reference pages (`docs/reference/api-*.rst`) pull in whole groups.
  `hipfile-api-trace.h` is for profilers, and isn't in the API reference.
  Check that the documentation still builds (see
  [Spelling and documentation](#spelling-and-documentation)).
- **The public headers are C**, and C11 and C++11 consumers both have to be
  able to include them. Keep them free of C++-isms and of anything newer than
  C11 or C++11, and keep each one self-contained. Every build with
  `BUILD_TESTING=ON`, including CI's, compiles both headers as C11 and as
  C++11 with `-Wall -Wextra -Werror -pedantic`
  ([`test/header`](test/header)), so a violation breaks the build. A macro is
  only checked where it's expanded, so when you add a macro to `hipfile.h`,
  use it in [`test/header/header-check.c`](test/header/header-check.c),
  and when you add one to `hipfile-api-trace.h`, use it in
  [`test/header/api-trace-header-check.c`](test/header/api-trace-header-check.c).
- **hipFile mirrors NVIDIA's cuFile API**, and HIPIFY maps cuFile calls onto
  it. Keep the two compatible, and update
  [docs/reference/hipFile-cuFile-compatibility.rst](docs/reference/hipFile-cuFile-compatibility.rst)
  when they differ.
- **Keep the ABI stable within a major version.** The shared library's
  `SOVERSION` is the major version, so minor and patch releases must never
  break the ABI, including by reordering struct fields.
- **A new public function also needs a dispatch table entry.** Every public
  call goes through `hipFileDispatchTable` so that profilers can intercept
  it; [`src/amd_detail/api_trace/README.md`](src/amd_detail/api_trace/README.md)
  has the steps and the versioning rules. Never reorder or change existing
  members. A table change also needs a matching change to rocprofiler-sdk's
  `abi.cpp`, which [`util/check-profiler-abi.sh`](util/check-profiler-abi.sh)
  checks (CI:
  [hipfile-profiler-abi.yml](../../.github/workflows/hipfile-profiler-abi.yml)).
- **The Python bindings wrap the C API**
  ([`python/hipfile/_chipfile.pxd`](python/hipfile/_chipfile.pxd) and
  [`_hipfile.pyx`](python/hipfile/_hipfile.pyx)), so an API change usually
  needs a change there too, with an entry in
  [python/CHANGELOG.md](python/CHANGELOG.md).
- **API changes are user-facing, and so are documentation changes that
  change what callers can rely on or have to do**, so both need a
  [changelog](#changelog) entry. Fixing a typo or rewording without changing
  the meaning doesn't.
- **The library's version is set only by the `HIPFILE_VERSION_MAJOR`,
  `_MINOR`, and `_PATCH` macros in `hipfile.h`.** The top-level
  `CMakeLists.txt` and `docs/conf.py` read them, so keep each a plain
  `#define` of a number. The Python bindings report them as
  `hipfile.__version__`. The Python package's own version, `version` in
  [`python/pyproject.toml`](python/pyproject.toml), is set separately, with
  a `.devN` suffix; keep the rest of it in step with the header.
- **The examples in [`examples/`](examples/) show how consumers use the
  API.** The build compiles them as C++20 with the full warning set, but
  they're installed with `CMakeLists.install.cmake` files that build them as
  C++17 against the installed hipFile, so keep them to C++17. Add a new
  example directory to `HIPFILE_EXAMPLE_DIRS` in
  [`cmake/HipFileInstall.cmake`](cmake/HipFileInstall.cmake) and to the
  top-level `CMakeLists.txt`. CI builds the installed copies, with warnings
  as errors, and fails if an example directory is installed without its
  `CMakeLists.txt`.

## Thread safety

Every public function can be called from any thread, at the same time as any
other; hipFile has no API-wide lock. Shared state is guarded by the locks of
the objects that own it:

- `DriverState::state_mutex`
  ([`src/amd_detail/state.h`](src/amd_detail/state.h)): the reference count
  and the maps of registered files, buffers, and streams, but not the objects
  in them.
- `BatchContextMap::batch_mutex`
  ([`src/amd_detail/batch/batch.h`](src/amd_detail/batch/batch.h)): the
  batch contexts. `BatchContext::context_mutex`: a context's operations.
  `BatchOperation::state_mutex`: an operation's state.
- A stream's lock, `IStream::getMutex()`
  ([`src/amd_detail/stream.h`](src/amd_detail/stream.h)): whether the stream
  is retired, and its signal targets and slot.
- `BounceStreamPool::mtx`
  ([`src/amd_detail/backend/fallback.h`](src/amd_detail/backend/fallback.h)):
  the fallback backend's bounce streams.
- The task group's lock
  ([`src/amd_detail/thread-pool.cpp`](src/amd_detail/thread-pool.cpp)): its
  generation and count of outstanding tasks.
- In test builds, `Context<T>::m`
  ([`src/amd_detail/context.h`](src/amd_detail/context.h)): the mock that
  replaces `T`.

Batch operations run on an internal thread pool (Taskflow, in
[`third-party/taskflow`](third-party/taskflow)), and asynchronous I/O on
another.

- **Lookups return a `std::shared_ptr` copy**, which keeps a file, buffer, or
  stream alive for as long as the call holds it, even if another thread
  deregisters it. Don't keep a raw pointer or reference into a locked
  container after its lock is released.
- **Take locks in this order**, and only those a step needs:
  `DriverState::state_mutex`, then `BatchContextMap::batch_mutex`,
  `BatchContext::context_mutex`, `BatchOperation::state_mutex`, and the task
  group's lock; or `DriverState::state_mutex`, then `BounceStreamPool::mtx`.
  A stream's lock is never held with another of hipFile's locks.
  `Context<T>::m` is taken last, except that the first `Context<T>::get()`
  constructs `T`'s default implementation while holding it, and that can
  call `Context<U>::get()`. The analysis (below) only checks the order of
  locks in the same class, which none of these are, so keep to it by hand.
- **Advisory: hold a lock only while you find or change what it guards**,
  and don't hold one across a HIP call, a blocking system call, or a wait on
  another thread. One function does on purpose: `enqueueAsync()`
  ([`src/amd_detail/async.cpp`](src/amd_detail/async.cpp)) holds the
  stream's lock across allocating the stream's signal slot and queuing an
  operation's host function and stream wait, so that they reach the stream
  in the order of their signal targets. The host functions never take it.
  These hold one today, and are to be fixed:
  - `DriverState::registerBuffer()` holds `state_mutex` exclusively while
    the new `Buffer` queries HIP about the pointer, and `getBuffer()`,
    `getFileAndBuffer()`, and `getFileBufferAndStream()` hold it shared
    while they do the same for a buffer that isn't registered, which is on
    the I/O path.
  - `DriverState::deregisterFile()` holds `state_mutex` exclusively while
    the `File` it removes closes its file descriptors.
  - `DriverState::decrRefCount()`, when the count reaches zero, holds
    `state_mutex` exclusively while it waits for every batch context's
    running operations to finish, closes the registered files' descriptors,
    and destroys the fallback backend's bounce streams.
  - `BounceStreamPool::getStream()` holds `mtx` while it creates a bounce
    stream, and `BounceStreamPool::clear()` while it destroys them.

  If you find another, say so rather than changing it as a side effect.
- **Declare what each lock guards, for Clang's thread safety analysis.** Use
  the wrappers in
  [`src/amd_detail/thread-safety.h`](src/amd_detail/thread-safety.h)
  (`Mutex`, `SharedMutex`, `ScopedLock`, `SharedLock`, and
  `ConditionVariable`), not the standard library's locks, which carry no
  annotations. Mark guarded data with `HIPFILE_GUARDED_BY()`, or
  `HIPFILE_PT_GUARDED_BY()` for what a pointer points to; a function that
  needs a lock held with `HIPFILE_REQUIRES()` or
  `HIPFILE_REQUIRES_SHARED()`; and one that takes its class's lock with
  `HIPFILE_REQUIRES(!mutex)`. Every Clang build checks these
  (`-Wthread-safety`), so CI's Clang jobs fail on a finding. Only Clang
  checks them, and the analysis misses what the header lists, such as
  constructors and destructors, so it doesn't replace ThreadSanitizer.
- **Document what each lock guards**, and which locks a function expects its
  caller to hold, in comments as well, as `batch.h` and `file.h` do,
  including anything shared that isn't guarded and why that's safe.
- **Test concurrency changes with ThreadSanitizer** (see
  [C and C++](#c-and-c)) and the `stress` tests, and add concurrency tests
  for new shared state to `state_mt` or `batch_mt` where they fit.

## C++ code

- **The library, tests, and tools are C++20**, without GNU extensions
  (`HIPFILE_CXX_STANDARD`, which also accepts 23 and 26).
- **Follow [STYLEGUIDE.md](STYLEGUIDE.md).** In short: hyphens, not
  underscores, in file names; `#pragma once`; quoted local includes before
  angle-bracket system ones, each block in alphabetical order; Doxygen markup
  on public symbols, and `@internal` on private ones.
- **Write modern C++.** hipFile is a C++ library with a C API, and only the
  public headers have to look like C.
  - Use RAII to own resources: `std::unique_ptr` (or `std::shared_ptr` when
    ownership really is shared), not raw owning pointers, `new`/`delete`, or
    `malloc`/`free`. Wrap file descriptors and other handles from C APIs in a
    small RAII class or a `std::unique_ptr` with a custom deleter, as
    [`file-descriptor.h`](src/amd_detail/file-descriptor.h) does, so they're
    released on every path.
  - Use raw pointers only for non-owning access, such as the pointers the C
    API passes in and out.
  - Prefer the standard library and C++ language features to C idioms:
    `std::string` and `std::string_view` rather than `char` buffers;
    `std::array`, `std::vector`, and `std::span` rather than C arrays and
    pointer-and-length pairs; `std::optional` rather than sentinel values;
    `enum class`; `constexpr` rather than macros; and C++ casts rather than C
    casts.
  - Include the C++ versions of C standard library headers (`<cstdlib>`,
    `<cstring>`, `<cstdint>`, not `<stdlib.h>`, `<string.h>`, `<stdint.h>`).
    Only headers that C code includes, such as the public headers, use the C
    names. POSIX and system headers (`<unistd.h>`, `<sys/stat.h>`, and so on)
    have no C++ versions.
- **Don't let exceptions cross the C API.** The public functions in
  [`src/amd_detail/hipfile.cpp`](src/amd_detail/hipfile.cpp) and
  [`src/common/hipfile-common.cpp`](src/common/hipfile-common.cpp) are
  function-`try` blocks that catch everything and turn it into a
  `hipFileError_t`, mostly through `handle_exception()`; keep it that way.
  Inside the library, report errors by throwing.
- **Go through the wrappers for the outside world.** Call system functions
  through `Sys` ([`src/amd_detail/sys.h`](src/amd_detail/sys.h)), whose
  methods throw `std::system_error` on failure, and the HIP runtime through
  `Hip` ([`src/amd_detail/hip.h`](src/amd_detail/hip.h)), both reached
  through `Context<T>`, so that tests can mock them (see [Tests](#tests)).
  Add a wrapper method, and its mock, for a new system or HIP call rather
  than calling it directly. Log through `Sys::syslog()`.
- **Advisory: pass dependencies in, rather than looking them up.**
  `Context<T>` is a set of global accessors. hipObject instead gives each
  object what it uses through its constructor or parameters, and replaces
  the outside world only at the top, so tests run the same code as
  production. Don't add new `Context<T>` lookups where passing the
  dependency in is practical, and don't start converting existing code
  without asking.
- **Use `PassKey<T>`** ([`src/amd_detail/passkey.h`](src/amd_detail/passkey.h))
  to limit who can construct a class, as the registered file and buffer
  classes do, rather than making a whole class a friend.
- **Don't do arithmetic on raw pointers.** Clang's
  `-Wunsafe-buffer-usage` flags pointer arithmetic, indexing through a raw
  pointer, the C library's memory and string functions, and building a
  `std::span` from a pointer and a separate length. Use the bounded
  equivalents: compare strings as `std::string_view`s, not with `strcmp()`;
  use `std::ranges::copy()`, `fill()`, and `equal()`, not `memcpy()`,
  `memset()`, and `memcmp()`; and index through a container, or a
  `std::span` built from an array, which takes its size from the array's
  type. A pointer and length that arrive from C (the public API, libmount,
  `argv`) become a view once, where they enter, through the helpers in
  [`shared/hipfile-span.h`](shared/hipfile-span.h), rather than suppressing
  the warning where they're used. Every Clang build turns the warning on,
  so CI's Clang jobs, which build with `-DHIPFILE_WERROR=ON`, fail on a new
  one. Clang versions disagree on some cases, so check with upstream Clang
  as well as `amdclang++`. HIP kernel code and the examples, which are
  C++17, are exempt.
- **Advisory: avoid `reinterpret_cast`.** If a conversion is
  unavoidable, such as a pointer to an integer address, put it in one small,
  named helper rather than repeating it.
- **Don't convert numbers with the C library's functions** (`atoi()` and the
  rest of the `ato*` family, the `strto*` family, or `sscanf()`). They
  report errors badly or not at all. Use `std::from_chars`, and check both
  the error code and that it consumed all the text.
- **Format text with `std::format()`, not `printf()` and its relatives.**
  `printf()`'s arguments arrive without their types. `std::format()`'s
  format string is checked against the arguments when it compiles, and `{}`
  works for any type, so there's no `%ld`-style specifier to get wrong. Use
  it as well when you build text from pieces, rather than a string stream or
  a chain of `+` and `std::to_string()`.
  - `std::print()` is C++23. To print, write the formatted string to a
    stream (`std::cerr << std::format(...)`) or pass it to `Sys::syslog()`.
  - To append to a string, use `std::format_to(std::back_inserter(text), ...)`.
    To fill a fixed-size buffer, use `std::format_to_n()`, which doesn't
    NUL-terminate what it writes.
  - `<<` can stay where it only streams a value, with no text or formatting
    around it, such as `std::cerr << e.what() << '\n'`.
  - `std::format()` allocates its result, so keep it off the hot path (see
    [Data path performance](#data-path-performance)).
  - The examples are the exception, since they're C++17, and so is
    `test/legacy`, which is temporary.

## Portability

hipFile only builds on Linux today, and some of the public header already
anticipates Windows, so don't add assumptions that only hold on Linux's data
model.

- **Don't use `long` or `unsigned long` for sizes, offsets, or anything that
  has to be 64 bits.** `long` is 64 bits on Linux but 32 bits on Windows. Use
  `size_t` for sizes, `ptrdiff_t` for pointer differences, the fixed-width
  types from `<cstdint>` for everything with a defined width, and `hoff_t`
  for file offsets at the API.
- **Watch the APIs that are tied to `long`**: `printf()`'s `%ld`/`%lu`,
  where `printf()` is still used (use the `<cinttypes>` macros, or `%zu` for
  `size_t`), and integer literal suffixes (`L`, `UL`).
- **Keep Linux-specific code behind the wrappers.** System calls go through
  `Sys`, and mount information through `MountInfo`
  ([`src/amd_detail/mountinfo.h`](src/amd_detail/mountinfo.h)). Don't
  scatter direct system calls, `/proc` or `/sys` parsing, or `libmount`
  calls through the library.

## Security

**Security is critical.** hipFile moves data between files and GPU memory,
sometimes by direct DMA, on behalf of whatever process calls it. A bug here
can corrupt files or memory, or read or write memory the caller didn't ask
for, so security takes priority over speed and convenience.

- **Treat everything the library reads from outside as untrusted.** That
  includes the arguments to public functions, environment variables, the
  configuration, and what the library reads from `/proc` and `/sys`. Check
  pointers, lengths, offsets, flags, and enum values before using them, and
  reject bad input with an error rather than truncating, clamping, or
  guessing. A C caller can pass an enum value that isn't one of its
  enumerators; read it as its underlying integer type first, as
  `hipFileHandleRegister()` does.
- **Integer arithmetic must be safe.**
  - Check for wrap-around before it happens, not after. `offset + size`,
    size multiplications, and buffer-end calculations need an explicit
    overflow check (`__builtin_add_overflow`, `__builtin_mul_overflow`, or
    comparing against the limit first).
  - Check ranges before narrowing, and use `std::in_range` and the
    `std::cmp_*` functions from `<utility>` for signed/unsigned comparisons.
    Remember that `hoff_t` is signed, and that I/O sizes are `size_t` but
    their results are `ssize_t`.
  - Avoid undefined behavior: signed overflow, shifts by a negative amount or
    by the type's width or more, and casts of out-of-range values.
  - UBSan catches signed overflow, but unsigned wrap-around is defined
    behavior, so no sanitizer reports it. That part is on you.
- **Bound every buffer.** No `strcpy`, `sprintf`, or unbounded `strcat`.
  Where the library fills a caller's buffer, respect its length and always
  NUL-terminate strings.
- **Keep I/O inside the registered region.** An I/O with a registered buffer
  must stay within the range that was registered.
- **Fully initialize structures handed to the kernel or the HIP runtime**
  (`T x{}`), and don't let uninitialized memory reach a file or a caller.
- **Keep the hardening flags.** Don't remove or weaken `_FORTIFY_SOURCE`, the
  standard library hardening (`_GLIBCXX_ASSERTIONS` and
  `_LIBCPP_HARDENING_MODE`), the stack protector, `-fstack-clash-protection`,
  `-ftrivial-auto-var-init=pattern`, or the `-z noexecstack` link option
  ([`cmake/`](cmake/)). Ask before changing any compile or link options (see
  [Project direction](#project-direction)).
- **Fix security scan findings.** CodeQL
  ([hipfile-codeql.yml](../../.github/workflows/hipfile-codeql.yml), plus
  the monorepo's own CodeQL for Python and Actions) runs on PRs, and its
  findings get fixed, not dismissed. The exception is findings that can't be
  fixed in the code, such as the unused static functions that GoogleTest's
  `INSTANTIATE_TEST_SUITE_P` defines, or `ais-stats` running the program it's
  given.
  [`util/codeql-filter-sarif.py`](util/codeql-filter-sarif.py) removes them,
  one query in one directory at a time, before CI uploads the results. Add
  an entry there, with the reason, only for a finding that can't be fixed in
  the code.

## Data path performance

**Keep the overhead on the I/O path low.** On the fastpath, data moves by DMA
between storage and GPU memory, so what an I/O costs beyond the device is
mostly what hipFile adds. The hot path is everything that runs once per I/O:
`hipFileRead()` and `hipFileWrite()`, the async and batch submissions, backend
selection, and stats collection. Opening the driver, registering files,
buffers, and streams, and shutdown are setup, and can afford more.

- **Do expensive work once, at setup**: querying pointer attributes, reading
  mount information, checking whether a file can use the fastpath, and
  allocating bounce buffers. Don't move any of it onto the hot path.
- **Keep the hot path lean.** Avoid heap allocations, copying the payload
  (the fallback path is the only one that copies it), string formatting and
  logging on success, unneeded system calls, and HIP calls that synchronize.
  Don't add locks without a reason, and hold them briefly (see
  [Thread safety](#thread-safety)).
- **Modern C++ is compatible with this.** `std::unique_ptr`, `std::span`, and
  `std::string_view` cost nothing over their C equivalents. Watch for the
  constructs that do cost something, such as copying a `std::shared_ptr` (an
  atomic reference count update), a `std::function` that allocates, or a
  `std::string` built per I/O.
- **Don't give up correctness or safety for speed.** If a change has to add
  work to the hot path, say so and explain why.

## Linters, warnings, and sanitizers (mandatory)

**Every change must pass every check below that covers the files it touches.
These checks are not optional or advisory.** A change with an outstanding
finding isn't finished, so don't hand it back. CI doesn't run all of these
checks, and several CI jobs only run when files matching a path filter change,
so a green PR doesn't prove a change is clean. Run the checks yourself. Where a
check says existing code doesn't pass it yet, hold the files you touch to it
and leave the rest alone.

Fix the code rather than suppressing a finding (`// NOLINT`,
`# shellcheck disable=`, `# pylint: disable=`, `-Wno-…`, and so on). Only
suppress a finding when it's unavoidable, for example because of how a
framework such as Google Test or pytest works, and comment why. Compiler
warnings have their own suppression mechanism, described under
[C and C++](#c-and-c).

### C and C++

- **clang-format 18**, with [`.clang-format`](.clang-format). Reformat with
  `util/format-source.sh 18`, or check without changing anything:

  ```bash
  git ls-files -z '*.c' '*.h' '*.cpp' ':!third-party' \
    | xargs -0 clang-format-18 --dry-run -Werror
  ```

  CI:
  [hipfile-clang-format.yml](../../.github/workflows/hipfile-clang-format.yml).
- **No compiler warnings, with both GCC and Clang.** They warn about
  different things, so build with each (`-DCMAKE_CXX_COMPILER=g++`, and
  `amdclang++` or `clang++`) in separate build directories. The build turns
  on a long list of warnings
  ([`HipFileGNUCompilerOptions.cmake`](cmake/HipFileGNUCompilerOptions.cmake),
  [`HipFileClangCompilerOptions.cmake`](cmake/HipFileClangCompilerOptions.cmake))
  but doesn't make them errors unless you configure with
  `-DHIPFILE_WERROR=ON`, as CI does. Turn it on, or read the build output.
  It covers hipFile's own targets, including the HIP kernel, but not
  third-party code. Build both `Debug` and an optimized type: some warnings
  (and `_FORTIFY_SOURCE`) only appear with optimization.
- **Suppress a warning only when it's unavoidable**, and then only with the
  macros in [`shared/hipfile-warnings.h`](shared/hipfile-warnings.h), never
  with raw `#pragma`s, `-Wno-…` flags, or changes to the warning lists. Add an
  `HIPFILE_WARN_<THING>_OFF`/`_ON` pair for the specific warning there,
  following the instructions at the top of the file, add both to
  `StatementMacros` in [`.clang-format`](.clang-format), wrap the smallest
  region you can, and comment why the warning can't be fixed. The per-file
  GCC options on `thread-pool.cpp` in
  [`src/amd_detail/CMakeLists.txt`](src/amd_detail/CMakeLists.txt), for
  warnings that come from Taskflow, are an existing exception; don't add
  others without asking. Third-party code (`third-party/`, and GoogleTest
  fetched with `FetchContent`) is included as `SYSTEM`, so its warnings
  don't count.
- **clang-tidy**: configure with `-DHIPFILE_USE_CLANG_TIDY=ON` and Clang as
  the C++ compiler, and build; it must report nothing (every finding is an
  error). [`.clang-tidy`](.clang-tidy) enables whole groups of checks
  (`bugprone-*`, `clang-analyzer-*`, `cppcoreguidelines-*`, `modernize-*`,
  `readability-*`, and more) and turns off the ones that aren't wanted, with
  the reason for each; [`examples/.clang-tidy`](examples/.clang-tidy) turns
  off the ones that don't suit C++17 examples. ROCm's clang-tidy is built
  without the `clang-analyzer-*` checks and silently skips them, so point
  `HIPFILE_CLANG_TIDY_EXECUTABLE` at an upstream clang-tidy, version 19 or
  later, whose LLVM major version matches ROCm's (the CI workflow sets the
  version it uses). CI:
  [hipfile-clang-tidy.yml](../../.github/workflows/hipfile-clang-tidy.yml).
  **Advisory:** the checks in `.clang-tidy`'s TODO section still report
  existing code, so they're turned off. Keep new and changed code clean of
  what they report: delete a check's line, build, and read what it reports
  for the files you touched. When a check reports nothing, delete its line
  for good.
- **include-what-you-use (IWYU)**: configure with `-DHIPFILE_USE_IWYU=ON`
  (Clang only) in a separate build directory, and build; IWYU prints the
  `#include` lines it suggests adding or removing for each file. Unlike the
  other checks, it doesn't have to report nothing, since some of its
  suggestions are wrong. Make the suggestions that are right for the files
  you touch, and ignore the ones that are wrong. Fix a suggestion that
  names a library's internal header, rather than its public one, with a
  mapping in a `cmake/iwyu-*.imp` file, as
  [`cmake/iwyu-libc.imp`](cmake/iwyu-libc.imp) does. CMake hides IWYU's own
  failures, so to check that IWYU ran cleanly, build through
  [`util/iwyu-wrapper.sh`](util/iwyu-wrapper.sh) and check the result with
  [`util/check-iwyu.sh`](util/check-iwyu.sh) (the wrapper's comments show
  how). CI: [hipfile-iwyu.yml](../../.github/workflows/hipfile-iwyu.yml),
  which fails only when IWYU itself fails, and lists its suggestions without
  acting on them.
- **Sanitizer-clean**: the unit tests must run without a report from any
  sanitizer, and any change that involves pointers, memory, or concurrency
  must be tested this way. The sanitizers work with Clang (`amdclang++` or
  `clang++`) and GCC, but GCC has fewer of the checks, so use Clang if you
  build with only one. Build in two build directories, one configured with
  `-DHIPFILE_USE_SANITIZERS=ON` (AddressSanitizer, LeakSanitizer,
  UndefinedBehaviorSanitizer, and the other checks listed in
  [`HipFileSanitizers.cmake`](cmake/HipFileSanitizers.cmake)) and one with
  `-DHIPFILE_USE_THREAD_SANITIZER=ON`, then run `ctest -L unit` in each.
  Every report is fatal, so a test with one fails. A sanitizer build always
  fetches GoogleTest to instrument it, so it needs network access the first
  time it's configured. If ThreadSanitizer aborts at startup with an
  "unexpected memory mapping" error, lower the address-space randomization
  with `sudo sysctl vm.mmap_rnd_bits=28`. The LeakSanitizer suppressions in
  [`cmake/lsan-suppressions.supp`](cmake/lsan-suppressions.supp) and the
  ThreadSanitizer suppressions in
  [`cmake/tsan-suppressions.supp`](cmake/tsan-suppressions.supp) cover only
  the ROCm runtime; don't add suppressions for hipFile's own code. Don't add
  sanitizer flags or runtime options anywhere but `HipFileSanitizers.cmake`.
  Tests get the runtime options, suppressions included, through the
  environment: `hipfile_gtest_discover_tests()` sets them on the GoogleTest
  cases, and a test registered with `add_test()` that runs a hipFile program
  needs a call to `hipfile_set_sanitizer_test_environment()`. They're added
  ahead of any options already in the environment, so you can override them
  with `ASAN_OPTIONS`, `TSAN_OPTIONS`, and the rest. CI:
  [hipfile-sanitizers.yml](../../.github/workflows/hipfile-sanitizers.yml),
  with `amdclang++` and `g++`, which also runs the `batch_mt` stress test
  under AddressSanitizer and ThreadSanitizer with both, and the `state_mt`
  stress test under ThreadSanitizer with
  `amdclang++` on an AIS runner, since it needs a GPU.
- **Valgrind-clean.** Valgrind's memcheck finds reads of uninitialized
  memory, which the sanitizers don't look for. Run it on the unit tests in a
  GCC build without the sanitizers (valgrind can't run a program built with
  them); it must report nothing:

  ```bash
  ctest --test-dir <gcc-build-dir> -L unit -T memcheck --output-on-failure \
    --parallel "$(nproc)" \
    --overwrite "MemoryCheckCommand=$(command -v valgrind)" \
    --overwrite "MemoryCheckCommandOptions=--leak-check=full --track-origins=yes --num-callers=40 --error-exitcode=1"
  ```

  It's slow, since every test loads the HIP runtime under valgrind. The
  reports go to `Testing/Temporary/MemoryChecker.*.log` in the build
  directory, not to ctest's output. Don't run valgrind on an optimized Clang
  build: with `-ftrivial-auto-var-init=pattern`, Clang at `-O1` and above can
  emit x87 instructions that valgrind emulates with too few bits, which
  produces bogus results. CI:
  [hipfile-valgrind.yml](../../.github/workflows/hipfile-valgrind.yml),
  with `g++` in a `RelWithDebInfo` build. It runs nightly, not on pull
  requests, so check a change yourself before handing it back.
- **Lifetime safety, when a change could leave something dangling.** Clang's
  `-Wlifetime-safety` looks for use-after-free, use-after-scope, and
  dangling references, but reports too many false positives to leave on.
  When a change creates or moves a pointer, reference, iterator, or view
  (`std::string_view`, `std::span`) into memory that something else owns,
  stores one in an object or lambda that outlives the call, or destroys,
  moves, or resizes an object that other code may still point into, build
  once with it on and read what it reports for the files you touched:

  ```bash
  cmake -S . -B <build-dir> -DCMAKE_CXX_COMPILER=amdclang++ \
    -DCMAKE_CXX_FLAGS=-Wlifetime-safety
  cmake --build <build-dir> --parallel
  ```

  Fix the reports that are real, and leave the code alone for the false
  positives; don't rewrite code just to quiet the check, and don't add
  suppressions for it. Most false positives come from its
  `-Wlifetime-safety-invalidation` subgroup, which treats changing a
  container as invalidating references to the container itself, not just
  pointers into it. Nothing in CI runs it.

### Shell

Shell scripts are bash, not POSIX sh: start them with `#!/usr/bin/env bash`
(see [STYLEGUIDE.md](STYLEGUIDE.md)).

- **shellcheck** on every shell script:

  ```bash
  git ls-files -z '*.sh' | xargs -0 shellcheck
  ```

  CI: [hipfile-shellcheck.yml](../../.github/workflows/hipfile-shellcheck.yml),
  when a `.sh` file or the workflow file changes.
- **actionlint** on the hipFile workflows, with
  [`.actionlint.yaml`](.actionlint.yaml).
  [actionlint](https://github.com/rhysd/actionlint) finds mistakes that keep
  GitHub from running a workflow, such as a duplicate step ID or a reference
  to a job or step that doesn't exist. GitHub doesn't report these as
  failures on a PR; the workflow's checks just never appear. actionlint also
  runs shellcheck on every `run:` block in `.github/workflows/hipfile-*.yml`,
  which the shellcheck workflow doesn't look at. Run it from the top of the
  monorepo, with shellcheck on `PATH`:

  ```bash
  actionlint -config-file projects/hipfile/.actionlint.yaml \
    .github/workflows/hipfile-*.yml
  ```

  The configuration declares the self-hosted `AIS` runner label. Neither
  tool sees the scripts passed to `bash -c` inside `docker exec`, so hold
  those to the same standard by hand. CI:
  [hipfile-actionlint.yml](../../.github/workflows/hipfile-actionlint.yml),
  which sets the actionlint and ShellCheck versions it uses, when a hipFile
  workflow or `.actionlint.yaml` changes.

### CMake

- **cmakelint**, with [`.cmakelintrc`](.cmakelintrc):

  ```bash
  git ls-files -z 'CMakeLists.txt' '*/CMakeLists.txt' '*.cmake' \
    | xargs -0 cmakelint
  ```

  CI: [hipfile-cmakelint.yml](../../.github/workflows/hipfile-cmakelint.yml),
  when a CMake file, `.cmakelintrc`, or the workflow file changes.
- Use modern, target-based CMake, and keep to the minimum CMake version in
  the top-level `CMakeLists.txt` (3.25.2); hipFile hasn't moved to CMake 4.

### Python

Python code must run on **Python 3.10**. Don't use anything newer, such as
`tomllib`, `except*`, or `typing.Self` (all 3.11).

- **black** and **pylint**, over every Python file, including the
  extensionless `tools/ais-check/ais-check`:

  ```bash
  git ls-files -z '*.py' tools/ais-check/ais-check \
    | xargs -0 black --check --target-version py310
  git ls-files -z '*.py' tools/ais-check/ais-check \
    | xargs -0 pylint --py-version=3.10
  ```

  CI: [hipfile-pylint.yml](../../.github/workflows/hipfile-pylint.yml), when
  a Python file or the workflow file changes. Neither tool reads the Cython
  sources (`.pyx`, `.pxd`), so keep them consistent with the Python code by
  hand.
- **vermin**, since black and pylint don't catch most uses of newer language
  features or modules. It prints `Target versions not met` if the code needs
  a newer Python:

  ```bash
  git ls-files -z '*.py' tools/ais-check/ais-check \
    | xargs -0 vermin -t=3.10- --violations --no-tips
  ```

- **Building the bindings**: they're built by scikit-build-core from
  [`python/`](python/), and need an installed hipFile or the paths to a
  built one. Install them as an editable package in a virtual environment
  (`.venv`, if one exists):

  ```bash
  pip install -e python
  ```

  If that can't find hipFile, give the paths explicitly, with
  `HIPFILE_LIBRARY` naming the library file in your build directory:

  ```bash
  pip install -e python \
    -Ccmake.define.HIPFILE_INCLUDE_DIR="$PWD/include" \
    -Ccmake.define.HIPFILE_LIBRARY=<build-dir>/src/amd_detail/libhipfile.so \
    -Ccmake.define.HIP_INCLUDE_DIR=/opt/rocm/include
  ```

  CI builds an sdist, installs it, and runs the tests
  ([hipfile-python-bindings.yml](../../.github/workflows/hipfile-python-bindings.yml)).
  The `ais-check` tests run separately
  ([hipfile-ais-check.yml](../../.github/workflows/hipfile-ais-check.yml)),
  on Python 3.10 and the latest release.

### Spelling and documentation

- **codespell**, with [`.codespellrc`](.codespellrc), over the tracked files,
  Markdown included:

  ```bash
  git ls-files -z ':!third-party' | xargs -0 codespell
  ```

  CI: [hipfile-codespell.yml](../../.github/workflows/hipfile-codespell.yml),
  which uses [`.codespellignore`](.codespellignore) as its word list; keep
  that file and `ignore-words-list` in `.codespellrc` in step.
- **doc8** over the reStructuredText files. It checks that they're valid
  reStructuredText, and for lines longer than 80 characters, trailing
  whitespace, tab indentation, Windows line endings, and a missing final
  newline:

  ```bash
  git ls-files -z '*.rst' | xargs -0 doc8 --max-line-length 80
  ```

  Pass it the tracked files, not `docs/`: a local Sphinx build leaves copies
  of the sources in `docs/_build` that it would check too.
  CI: [hipfile-doc8.yml](../../.github/workflows/hipfile-doc8.yml), when a
  `.rst` file or the workflow file changes.
- **The documentation must build.** Read the Docs builds it
  ([`.readthedocs.yaml`](.readthedocs.yaml)) by running doxygen in
  `docs/doxygen` and then Sphinx on `docs/conf.py`. To build it locally
  (with the packages in `docs/sphinx/requirements.txt` installed):

  ```bash
  (cd docs/doxygen && doxygen Doxyfile)
  python3 -m sphinx -b html docs docs/_build/html
  ```

  [`docs/doxygen/Doxyfile`](docs/doxygen/Doxyfile) is the Doxygen
  configuration, and doxygen must not warn. `-DHIPFILE_BUILD_DOCS=ON` adds a
  `hipfile-doc` target that runs only doxygen, and fails on any warning. It
  writes HTML, XML, and LaTeX to `docs` in the build directory, and builds
  `docs/latex/refman.pdf` too when CMake finds `pdflatex`, `makeindex`, and
  `make`. Its configuration,
  [`docs/doxygen/Doxyfile.in`](docs/doxygen/Doxyfile.in), includes
  `Doxyfile` and overrides only what a build in the build directory needs,
  so put new settings in `Doxyfile`. CI:
  [hipfile-doxygen.yml](../../.github/workflows/hipfile-doxygen.yml), which
  builds the target, PDF included. It's started with the C++ build, so it
  doesn't run when only Markdown or reStructuredText files change.

  Sphinx must not warn either. The packages in
  `docs/sphinx/requirements.txt` need Python 3.10 to 3.12, the versions
  Read the Docs uses. To build the way CI does, with warnings as errors:

  ```bash
  python3 -m sphinx -b html -W --keep-going \
    -D external_projects_remote_repository= docs docs/_build/html
  ```

  `-D external_projects_remote_repository=` makes `rocm_docs` use the list
  of ROCm projects bundled with it, rather than fetching it from GitHub,
  which warns when GitHub rate-limits the request. CI:
  [hipfile-sphinx.yml](../../.github/workflows/hipfile-sphinx.yml), when
  anything in `docs`, `hipfile.h` (which holds the version), or the
  workflow file changes.
- **Document user-visible behavior.** A new environment variable or
  configuration setting goes in
  [docs/reference/hipFile-environment-variables.rst](docs/reference/hipFile-environment-variables.rst),
  and a new limitation in
  [docs/troubleshooting](docs/troubleshooting).

## Changelog

**Every user-facing change needs an entry in [CHANGELOG.md](CHANGELOG.md),
in the same change.** User-facing means anything someone building,
installing, or calling hipFile could notice: the public API, what its
documentation promises or requires (see [Public API](#public-api)), library
behavior, environment variables, CMake options and variables, the installed
files and packages, the tools (`ais-check`, `ais-stats`), dependencies and
supported platforms, and the examples. CI-only, test-only, and internal
refactoring changes don't need an entry. Changes to the Python bindings go in
[python/CHANGELOG.md](python/CHANGELOG.md) instead.

Add the entry to the topmost (unreleased) version, under the matching
heading: `Added`, `Changed`, `Fixed`, `Removed`, or `Known issues`.
Write it for users, like the existing entries: say what changed, and what
users have to do differently, if anything.

## Commits and pull requests

rocm-systems uses [Conventional Commits](https://www.conventionalcommits.org/)
for commit subjects and PR titles, with the project as the scope:
`type(hipfile): summary`, as in `fix(hipfile): Attribute IO stats to the
buffer's GPU`. The type is one of `feat`, `fix`, `docs`, `test`,
`refactor`, `perf`, `build`, `ci`, `chore`, or `revert`. Write the summary
in the imperative, without a trailing period. PRs are squash-merged, so the
PR title becomes the commit subject.

Fill in the sections of the monorepo's
[pull request template](../../.github/pull_request_template.md), including
a JIRA ID or issue reference; the Systems PR Bot
([`tools/systems_pr_bot`](../../tools/systems_pr_bot)) checks the
description, and that a PR changing code also changes a test, and fails
the PR until they're fixed.
