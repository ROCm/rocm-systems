---
myst:
    html_meta:
        "description": "Install and build rocjitsu, the AMD ROCm Just-in-Time Suite for GPU emulation, binary translation, and instrumentation."
        "keywords": "rocjitsu, ROCm, install, build, CMake, GPU emulation, binary translation"
---
# Install and build rocjitsu

## Prerequisites

rocjitsu requires:

-   **CMake** 3.22 or later (3.28 or later when
    `ROCJITSU_ENABLE_VFIO=ON`)
-   **C++20 compiler**: GCC 13 or later, or Clang 16 or later
-   **pthreads** (found automatically by CMake `find_package(Threads)`)
-   **zlib development package** (for example, `zlib1g-dev` on Debian or
    Ubuntu)

Optional prerequisites:

-   **zstd development package** (for example, `libzstd-dev` on Debian or
    Ubuntu). If CMake cannot find the package, it downloads Zstandard 1.5.7
    and links it statically. For an offline build, set
    `-DFETCHCONTENT_SOURCE_DIR_RJ_ZSTD=/path/to/zstd-1.5.7`.
-   **Python 3.10 or later** --- required for ISA code generation with the
    `amdisa` pipeline, the VFIO guest launcher, and the Python execution API. See
    [Regenerate ISA and DBT source files](../how-to/regenerate-isa-codegen.md)
    and [Run a VFIO guest with QEMU](../how-to/qemu-vfio.md) for details.
-   **AMD ROCm toolchain** (`hipcc`, `libhsa-runtime64`) --- required
    only for HIP kernel tests and daemon-mode tests. When the ROCm
    toolchain is not found, those tests are disabled automatically.

Third-party dependencies (Google Test v1.15.2 and FlatBuffers v24.3.25)
are fetched automatically through CMake `FetchContent`. No manual
download is needed.

## Building from source

### Source download

rocjitsu lives in the `rocm-systems` super-repository. Use a sparse
checkout to download only the rocjitsu project:

``` shell
git clone --filter=blob:none --sparse \
    https://github.com/ROCm/rocm-systems.git
cd rocm-systems
git sparse-checkout set emulation/rocjitsu runtimes/api-headers
cd emulation/rocjitsu
```

### Build commands

Configure and build with CMake and Ninja:

``` shell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Run the test suite:

``` shell
ctest --test-dir build
```

#### `ROCM_PATH` configuration

When `BUILD_TESTING=ON`, CMake resolves the ROCm installation path for
optional ROCm-dependent tests in this order:

1.  The `ROCM_PATH` CMake variable, if set explicitly.
2.  The `ROCM_PATH` environment variable, if set.
3.  `/opt/rocm`, if the directory exists.

When `ROCM_PATH` is set explicitly (by variable or environment) and the
nonempty directory path does not exist, the configure step fails with an
error. An explicitly empty CMake value (`-DROCM_PATH=`) disables the
environment and `/opt/rocm` fallbacks. Some test tools and libraries can
still be found through normal system search paths.

`ROCM_PATH` does not select the compiler used to build rocjitsu. Use
`CMAKE_C_COMPILER` and `CMAKE_CXX_COMPILER`, or the `CC` and `CXX`
environment variables, to select those compilers.

#### Install prefix

The install destination is controlled by `CMAKE_INSTALL_PREFIX`, using
CMake's default when it is not set explicitly. It is independent of
`ROCM_PATH`.

#### Install targets

After building, install with:

``` shell
cmake --install build
```

This installs:

-   Public headers to `<prefix>/include/rocjitsu/`
-   Shared libraries (`librocjitsu.so`, `librocjitsu_waitcheck.so`, `librocjitsu_hooks.so`,
    `librocjitsu_kmd.so` on Linux) to `<prefix>/lib/`
-   The `rocjitsu` and `rj_waitcheck` CLI binaries to `<prefix>/bin/` (Linux only)
-   GPU topology JSON configuration files to
    `<prefix>/share/rocjitsu/configs/`
-   FlatBuffers schema files to `<prefix>/share/rocjitsu/schemas/`

For a source build, install the Python package with `pip install ./python`
from `emulation/rocjitsu/`;
see the [Python execution API](../reference/python-api.md) for package setup.

Bundled wheels containing the Python package and native runtime require
follow-up TheRock packaging support. Wheel builders can explicitly install the
Linux-only `rocjitsu-python` component to stage package sources under
`<prefix>/<CMAKE_INSTALL_LIBDIR>/python3/site-packages/rocjitsu/` and packaging
metadata under `<prefix>/<CMAKE_INSTALL_DATADIR>/rocjitsu/python/`:

```shell
cmake --install build --prefix /path/to/staging --component rocjitsu-python
```

The staged sources are not on Python's import path. This component is excluded
from ordinary native installs and does not build or publish a wheel itself.

#### Third-party dependencies

Google Test and FlatBuffers use the `_deps/` directory in each CMake build
tree by default. To relocate their sources and build files, pass
`-DFETCHCONTENT_BASE_DIR=/path/to/deps`. Use a separate path for each
build tree. To reset a previously cached path, reconfigure with
`-UFETCHCONTENT_BASE_DIR`.

### CMake options

| Option | Default | Description |
|--------|---------|-------------|
| `RJ_SANITIZER` | *(empty)* | Enable a sanitizer build. Accepted values: `asan`, `ubsan`, `tsan`, `msan`. |
| `RJ_RUNTIME_API_HEADERS_SOURCE_DIR` | `../../runtimes/api-headers` | Source directory of the shared runtime API headers. For detached rocjitsu checkouts, use a matching revision. |
| `LTO` | `OFF` | Enable link-time optimization (IPO) for `Release` and `RelWithDebInfo` configurations. Incompatible with `RJ_SANITIZER`; setting both causes a fatal error. |
| `ROCJITSU_ENABLE_VFIO` | `OFF` | Build Linux VFIO-user support. Requires an x86-64 host, CMake 3.28 or later and Linux 6.1 or later UAPI headers. |
| `RJ_ENABLE_EXPENSIVE_CHECKS` | `OFF` | Enable expensive tests of overlapping MFMA register tuples. |
| `BUILD_TESTING` | `ON` | Standard CMake option. Set to `OFF` to skip building the test suite. |

### Sanitizer builds

rocjitsu supports four sanitizer modes. Each is activated by passing the
corresponding value to `RJ_SANITIZER`. Sanitizer builds are incompatible
with `LTO`.

**AddressSanitizer (ASan)**

``` shell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DRJ_SANITIZER=asan
cmake --build build
```

**UndefinedBehaviorSanitizer (UBSan)**

``` shell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DRJ_SANITIZER=ubsan
cmake --build build
```

**ThreadSanitizer (TSan)**

``` shell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DRJ_SANITIZER=tsan
cmake --build build
```

**MemorySanitizer (MSan)**

``` shell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DRJ_SANITIZER=msan
cmake --build build
```

### Clang-tidy setup

Configure a Clang build and generate the schema headers. From the rocjitsu
source directory, point `run-clang-tidy` at the directory containing
`compile_commands.json` and select the source paths to check. This example checks the simulator and its project headers.

```sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++
cmake --build build --target flatbuffers_schemas
run-clang-tidy -p build -config-file .clang-tidy '/lib/rocjitsu/src/rocjitsu/vm/.*\.cpp$'
```

### Pre-commit formatting hooks

The repository uses pre-commit hooks for formatting: `clang-format` for
C++, `black` for Python, and `gersemi` for CMake files. The
configuration lives at the repository root
(`rocm-systems/.pre-commit-config.yaml`).

``` shell
pip install pre-commit
pre-commit install
pre-commit run --all-files
```

## Container setup for PyTorch workloads

To run PyTorch workloads under rocjitsu, use a container with AMD ROCm
and PyTorch pre-installed:

``` shell
docker run -it --name rocjitsu-dev \
  -v $PWD:/workspace \
  rocm/pytorch:latest bash
```

Inside the container, build rocjitsu and launch a workload in daemon
mode:

``` shell
cd /workspace
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
rocjitsu --daemon --config configs/gfx950_mi350x_kmd.json -- \
  python3 -c "import torch; print(torch.randn(4,4,device='cuda'))"
```

For additional information about the `rocjitsu` CLI modes, see
[rocjitsu CLI reference](../reference/rocjitsu-cli.md). For JSON
topology configuration, see
[JSON topology configuration](../conceptual/json-configuration.md).
