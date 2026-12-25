# Changelog for the ROCTx Fortran binding

## Unreleased

### Added

* Fortran binding for the ROCTx API in the `roctx` module. Use `use roctx` and link
  `roc::roctx_fortran`.
* A standalone CMake project in `bindings/fortran/roctx`. It builds against an installed
  `rocprofiler-sdk-roctx` and does not need HIP.
* `BUILD_FORTRAN_BINDINGS` builds the binding. It is `ON` on Linux and `OFF` on Windows where
  ROCm ships no Fortran compiler.
* `BUILD_FORTRAN_CLIENTS` builds the test in `test/`.
* `find_package(roctx-fortran)` finds the binding. The package sets `roctx_Fortran_LIBRARIES` to
  the target to link and `roctx_Fortran_INCLUDE_DIRS` to the directory of the `.mod` files.
* The archive installs under `<libdir>/fortran/<compiler>` and the `.mod` files under
  `<includedir>/fortran/<compiler>`. The test installs under `<bindir>/roctx-fortran`.
* The archive has one section per procedure. Link with `-Wl,--gc-sections` to keep only the
  wrappers you call.
