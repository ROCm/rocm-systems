# hipFile Development Utilities

The tests for the Python scripts are in `tests`; run `python3 -m pytest`
there. See [`tests/README.md`](tests/README.md).

## assemble-changelog.py

Folds the changelog fragments in `changelog.d` into `CHANGELOG.md` and deletes
them. With `--check`, it only checks that they can be folded, and that the
newest release in `CHANGELOG.md` names the version that `include/hipfile.h`
sets; with `--check-entries`, that a change adds no entries to `CHANGELOG.md`
directly; and with `--verify`, that a merged fold added only the entries of the
fragments it deleted. See [`changelog.d/README.md`](../changelog.d/README.md).
Used by CI.

## hipfile-release.py

Takes hipFile from one release to the next: `ready` marks the release in
development as ready before ROCm's snap, and `start` starts the next version
after it. Used by the `hipFile release` workflows; see
[`changelog.d/README.md`](../changelog.d/README.md#releases).

## check-iwyu.sh

Checks the include-what-you-use runs that `iwyu-wrapper.sh` recorded. Fails
if IWYU didn't run or any run failed, and lists the files IWYU suggests
changing without failing on them. Used by CI.

## check-profiler-abi.sh

Compile-only guard that the hipFile dispatch-table ABI still satisfies the
`rocprofiler-sdk` profiler's static asserts. Compiles the profiler's
`abi.cpp` against hipFile's real headers so a forgotten ABI version bump fails
at hipFile PR time instead of breaking the profiler build post-merge. Requires
a ROCm/HIP toolchain; run inside a hipFile CI container. Used by CI.

## ci-build-installed-examples.sh

Checks the installed examples: that every example directory was installed
with a `CMakeLists.txt`, and that each one configures and builds standalone
against the installed hipFile with warnings as errors. Runs the `get-version`
example, which needs no GPU, and checks that its header and library versions
match. Used by CI after it installs the hipFile packages.

## ci-pytorch-gds.py

Runs PyTorch's `TestGDS` suite against a hipFile built from source: installs
the PyTorch wheel that runs on a given ROCm version, swaps the hipFile build
into the ROCm wheels it runs on, and runs the tests once with only the
fastpath and once with only the fallback path. Fails unless every test ran and
passed; a skip counts as a failure unless the test needs hardware the machine
lacks.

## codeql-filter-sarif.py

Removes the CodeQL results for findings that can't be fixed in the code, such
as the unused static functions that GoogleTest's `INSTANTIATE_TEST_SUITE_P`
defines and anything in `third-party/`, from SARIF files before CI uploads
them. Each exclusion covers one query in one directory, or every query in a
directory of vendored code, and the script says why each one is there. Used
by CI.

## files-changed.sh

Determines if important files changed. Used by CI.

## format-source.sh

Formats applicable source in the repo using a specific version
of `clang-format`. Run it from the root.

## iwyu-wrapper.sh

Runs include-what-you-use for CMake and records each run's command, output,
and exit status for `check-iwyu.sh`, since CMake ignores IWYU's failures.
Used by CI.

## llvm-coverage.sh

Code coverage script used by CI.
