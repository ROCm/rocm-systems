<!-- Copyright (c) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# Measuring Linux runtime coverage

Run from `runtimes/` in a fixed source tree. Prepare the
[CMake prerequisites](../../README.md#build-with-cmake), including Ninja
and Python 3.11 or newer, and the
[offline build inputs](../../README.md#dependency-inputs). Put
`llvm-profdata` and `llvm-cov` compatible with the LLVM version in
`rustc -vV` on PATH. Use a new output directory outside the checkout for
each run. The collector selects Ninja and builds a Debug shared library
and separate Rust test binaries.

```sh
python3 -m unittest discover -s tools
python3 tools/runtime_coverage.py /tmp/runtime-host
python3 tools/runtime_coverage.py /tmp/runtime-device --gfx1201
```

Both modes run the shared ABI CTests and enabled workspace tests. The host
mode does not require a GPU. Tests that discover an available GPU can still
use it. Record the visible devices and environment when comparing results.
Check `ctest.xml` for skipped ABI tests. CTest can succeed with skips.

The device mode requires one visible GFX1201, Linux KFD and DRM access,
host-visible VRAM, GNU `dd`, C and C++17 compilers, ROCm LLVM tools and the
facilities used by the [HSA probes](../../ddi/libhsa/tests/gpu/README.md)
and [AMDF examples](../../ddi/libamdf/examples/README.md). It also runs the
[listed ignored Rust tests](../../tools/gfx1201-tests.txt) in fresh
processes. Review a new test's device requirements before adding its exact
target and name to the list. Each listed test must pass and produce its own
profile that hits at least one line mapped in the shared image. Missing
listed tests fail the run. The collector prints the remaining ignored tests.

The isolated diagnostic test needs enough space for the entire ELF file
under both the inherited hard `RLIMIT_CORE` and soft `RLIMIT_FSIZE`.
The test requests a 16 MiB soft core limit, capped by the inherited hard
limit. Allow 16 MiB for both limits to give the test its full budget.

Additional device options are independent.

- `--compare-kernel` builds the HIP fixture, checks dispatch results against
  installed ROCr and exercises scratch reclaim. Put `hipcc` on PATH.
- `--ais-dir DIR` adds a file-to-VRAM round trip. Use an existing writable
  directory on storage supported by KFD AIS. The test creates and removes
  its own temporary file.
- `--stopped-pc-sampling` requires an available session on agents supporting
  sampling. The probe installs and retires the process handler, checks
  exclusive ownership and flushes without starting a trace. By default
  only queries and rejected requests run. See the
  [GFX1201 sampling limitation](../../ddi/libhsa/README.md#debugger-and-trap-ownership)
  before running a live session separately.

For a custom workload, repeat `--native EXECUTABLE` as needed. Each
executable receives the staged library directory as its only argument.
Load that shared library and preserve `LLVM_PROFILE_FILE` in child processes.
Each invocation must produce a fresh profile with a runtime hit. The
collector puts the staged library directory first on `LD_LIBRARY_PATH` for
CTest and custom workloads. The HIP comparison keeps the original search
path and loads the staged and reference libraries by explicit path.
Run custom workloads in a separate measurement if comparing in-tree tests.

## Reading the reports

`components.csv` gives component totals. `files.csv` also lists inclusive
missed line ranges. Keep the log and the source revision with each report.

`hsa-entries.csv` records which instrumented `__hsa_impl_*` functions the
native clients reached. These include tool table entries and legacy aliases.
An unsupported request or argument rejection also counts as a call. Check
the probe assertions for the actual outcome. Use the public headers and
export map to determine which operations the library exposes.

- **Mapped** counts distinct Rust source file and line pairs emitted by
  LLVM for the staged shared image under the runtime source directories.
  This includes mapped error paths. Uncompiled targets, functions omitted
  by code generation, C/C++ code and device instructions are outside this
  denominator.
- **Native** counts mapped lines reached by clients of the shared image.
  The static smoke test is excluded to keep its counters separate.
- **Combined** adds hits from workspace test binaries at those same source
  locations. Each binary has its own profile and LCOV export. Duplicate
  source records count once if any instance executed. Test-only lines
  outside the shared image cannot increase the numerator or denominator.

The output also retains the build, merged profiles and LCOV files for
inspection. A changed compiler, feature set or source tree can change the
denominator. Compare the counts alongside the percentages. A line hit can
come from one branch, one instantiation or a simulated driver. Record
hardware execution, modeled cases and any proof bounds separately.
