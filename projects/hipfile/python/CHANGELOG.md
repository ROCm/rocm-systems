# Changelog

All notable changes to the hipFile Python bindings will be documented in this file.

## [0.8.0.dev0]

### Changed

- `FileHandle.open()` now raises `HipFileException` with
  `OpError.INVALID_FILE_OPEN_FLAG` when `flags` includes `os.O_APPEND`, because
  hipFile no longer registers a file that's open with `O_APPEND`. Previously,
  writes to such a file went to the end of the file instead of the offset
  requested.

## [0.7.0.dev0]

### Changed

- Building the bindings now requires CMake 3.25.2 or later, instead of 3.21,
  to match the hipFile library.

### Fixed

- The `FileHandle.read_async`, `FileHandle.write_async`, and `Stream`
  docstrings said a stream must be registered before async I/O can use it.
  Registering a stream is optional, as it is in the C API, and only improves
  performance. The `read_async` docstring also no longer lists `OSError`,
  which it never raised.
- The `get_version()` docstring now says that it returns the hipFile library
  version, not the driver version.

## [0.6.0.dev0]

## [0.5.0.dev0]

## [0.4.0.dev0]

### Added

- Cython and Python API support for the hipFile async stream I/O APIs.
- High-level `FileHandle.read_async` / `FileHandle.write_async` methods for
  submitting asynchronous I/O on a stream.
- `Stream` context manager for registering and deregistering a HIP stream.
- `AsyncIOHandle` holding the async operation's I/O parameters and receiving
  the transferred byte count once the stream completes.
- `supports_async()` to report whether the loaded library implements the async
  API.

## [0.3.0.dev0]

### Added

- Docstrings for the public Python API.

## [0.2.0.dev1]

### Fixed

- Release the Python GIL during all C function calls to prevent blocking other
  threads during GPU IO operations. This resolves a performance regression
  observed in multi-threaded applications (e.g., LMCache) when switching from
  ctypes-based bindings to the Cython bindings.

### Added

- Complete typing hints for the public API.

## [0.2.0.dev0]

### Added

- Initial release of the hipFile Python bindings.
- Cython-based low-level wrappers for the hipFile C API (`_hipfile.pyx`).
- High-level Pythonic API: `Driver`, `FileHandle`, `Buffer` classes with
  context manager support.
- `hipMalloc` / `hipFree` helpers for GPU memory allocation.
- Error handling via `HipFileException` with hipFile and HIP driver error codes.
- `FileHandleType` and `OpError` enums.
- `get_version()` and `driver_get_properties()` utility functions.
- scikit-build-core based build system.
