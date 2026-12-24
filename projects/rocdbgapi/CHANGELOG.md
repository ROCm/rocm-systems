# Changelog for AMD Debugger API (ROCdbgapi)

Full documentation for AMD Debugger API is available at
[rocm.docs.amd.com/rocdbgapi](https://rocm.docs.amd.com/projects/ROCdbgapi/en/latest/index.html).

## rocm-dbgapi-0.84.0 for ROCm-X

### Added

- Support for the following architectures:
  - `gfx12-5-generic`

- `amd_dbgapi_architecture_is_compatible` to check if a code object compiled
  for one architecture can be loaded and debugged on an agent with a different
  architecture. This enables proper handling of generic code objects
  (gfx9-generic, gfx9-4-generic, gfx10-1-generic, gfx10-3-generic,
  gfx11-generic, gfx11-7-generic, gfx12-generic, gfx12-5-generic) which are
  compatible with multiple specific architectures within the same family.

- A CMake based GoogleTest and GMock unit test suite under `test/`, controlled
  by the new `ENABLE_TESTS` and `ENABLE_UNIT_TESTS` options (both off by
  default). Building the suite requires GoogleTest and GMock, provided by
  either a `GTest::*` providing parent project or a system install. Pass
  `-DENABLE_TESTS=ON` to opt in. See `test/README.md` for details.

### Changed

- The Windows DLL is now named after the library's major and minor version, as
  in `rocm-dbgapi-0-84.dll`. Windows has no equivalent of ELF symbol
  versioning, so a consumer built against one version would otherwise load a
  later, incompatible DLL of the same name. The import library keeps its
  unversioned name, so nothing changes at link time.

## rocm-dbgapi-0.83.0

### Added

- Debugging properties through `amd_dbgapi_property_id_t`. They can be
  listed, queried, and set through:
  - `amd_dbgapi_property_list()`
  - `amd_dbgapi_property_get_info()`
  - `amd_dbgapi_process_set_property()`

  Currently, three properties, all process related, are dealt:
  - Precise memory exception reporting
  - Precise ALU exception reporting
  - Local memory out-of-range access reporting

### Changed

- Host memory transfers on Windows no longer fail when the requested size
  extends past the end of the containing memory region. This fixes intermittent
  fatal errors when attaching to processes with a large number of code objects.

## rocm-dbgapi-0.82.1 for ROCm-10.2

### Added

- Support for the following architectures:
  - `gfx1170`
  - `gfx1171`
  - `gfx1172`
  - `gfx11-7-generic`

## rocm-dbgapi-0.82.0

### Added

- `amd_dbgapi_cluster_get_info` to query various information about a given
  cluster.

- A new error code, `AMD_DBGAPI_STATUS_ERROR_INVALID_CLUSTER_ID`
  that is returned when the cluster id passed to an API function is invalid.

- `amd_dbgapi_workgroup_get_info` adds a new query named
  `AMD_DBGAPI_WORKGROUP_INFO_CLUSTER` to get the cluster a workgroup belongs
  to and a query named `AMD_DBGAPI_WORKGROUP_INFO_WORKGROUP_COORD_IN_CLUSTER`
  to get the workgroup's coordinates within its cluster.

- `amd_dbgapi_wave_get_info` adds a query named
  `AMD_DBGAPI_WAVE_INFO_CLUSTER_COORD` to get the cluster coordinates
  of a wave, `AMD_DBGAPI_WAVE_INFO_WORKGROUP_COORD_IN_CLUSTER` to get the
  wave's workgroup's coordinates within its cluster, and a query named
  `AMD_DBGAPI_WAVE_INFO_CLUSTER` to get the cluster a wave's workgroup belongs
  to.

- `amd_dbgapi_dispatch_get_info` adds a query named
  `AMD_DBGAPI_DISPATCH_INFO_CLUSTER_MODE` to get the cluster mode of
  a dispatch and another query named `AMD_DBGAPI_DISPATCH_INFO_CLUSTER_SIZES`
  to get the cluster sizes in work-items.

- `amd_dbgapi_architecture_get_info` adds a query named
  `AMD_DBGAPI_ARCHITECTURE_INFO_CLUSTERS_SUPPORTED` to get if an
  architecture supports clusters.

## rocm-dbgapi-0.81

### Changed

- Add `process_id` argument to `amd_dbgapi_convert_address_space`.
- Multi-GPU configurations on Windows now show a clear error message
  when attaching. This restriction was already documented in 0.78; it
  is now enforced before any GPU interaction takes place.

## rocm-dbgapi-0.80

### Added

- amd_dbgapi_process_get_info() adds a new query to get a mask spanning
  over all the bits used by all the address spaces. The query is called
  `AMD_DBGAPI_PROCESS_INFO_SIGNIFICANT_ADDRESS_BITS`.

## rocm-dbgapi-0.79

### Changed

- Add `process_id` and `wave_id` arguments to `amd_dbgapi_address_dependency`.

## rocm-dbgapi-0.78

### Added

- Initial support to debug HIP applications on Windows OS. Windows is
  supported only on the gfx120x architectures (gfx1200 and gfx1201) with no
  support for multi-GPU configurations.

### Changed

- The `amd_dbgapi_read_memory` and `amd_dbgapi_write_memory` methods can return
  the new `AMD_DBGAPI_STATUS_ERROR_MEMORY_UNAVAILABLE` error code.

## rocm-dbgapi-0.77.4 for ROCm-7.0

### Added

- Support for the following architectures:
  - `gfx950`
  - `gfx1150`
  - `gfx1151`

### Removed

- Support for the following architectures:
  - `gfx940`
  - `gfx941`

## rocm-dbgapi-0.77.2 for ROCm-6.4

### Added

- Support for generic code object targets:
  - `gfx9-generic`
  - `gfx9-4-generic`
  - `gfx10-1-generic`
  - `gfx10-3-generic`
  - `gfx11-generic`
  - `gfx12-generic`

## Changed

- The name reported for detected agents is now based on the `amdgpu.ids`
  database provided by `libdrm`.

## rocm-dbgapi-0.77.0 for ROCm-6.3

### Added

- Support for gfx1200 and gfx1201 architectures.
- Support for setting precise ALU exception reporting.

## rocm-dbgapi-0.76.0

### Resolved issues

- Before ROCr ABI version 10, there where configurations where a debugger
  would generate unreliable core dumps. If such configuration is detected
  by rocm-dbgapi, `amd_dbgapi_process_get_info` now returns
  `AMD_DBGAPI_STATUS_ERROR_RESTRICTION` for the
  `AMDGPU_DBGAPI_PROCESS_INFO_CORE_STATE` request.

## rocm-dbgapi-0.75.0 for ROCm 6.2

### Changed

- Rename (AMD_DBGAPI_EXCEPTION_WAVE,AMD_DBGAPI_WAVE_STOP_REASON)\_APERTURE_VIOLATION
  -> (AMD_DBGAPI_EXCEPTION_WAVE,AMD_DBGAPI_WAVE_STOP_REASON)\_ADDRESS_ERROR.
  Old names are still available but deprecated.

## rocm-dbgapi-0.74.0

### Added

- Added support to create and open core dumps.

## rocm-dbgapi-0.71.0 for ROCm 6.0

### Added

- Add support for gfx940, gfx941 and gfx942 architectures.

## rocm-dbgapi-0.70.0 for ROCm 5.6

### Changed

- The name reported for each agent is now based on the information stored
  in the [`pci.ids`](https://pci-ids.ucw.cz/) database.
- Return `AMD_DBGAPI_STATUS_ERROR_NOT_AVAILABLE` when querying
  `AMD_DBGAPI_REGISTER_INFO_DWARF` for a valid register which does not have
  an associated DWARF register number.

### Known Issues

- Does not support debugging programs that use cooperative groups or CU masking
  for gfx1100, gfx1101, and gfx11102. A restriction will be reported when
  attaching to a process that has already created cooperative group queues or
  CU masked queues. Any attempt by the process to create a cooperative queue
  or CU masked queue when attached will fail.

- On gfx1100, gfx1101 and gfx1102, the library cannot debug a program past a
  `s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)` instruction. If an exception is
  delivered to a wave in an attached process after the wave has executed this
  instruction, the wave is killed and the exception is not reported in the
  debugger.

## rocm-dbgapi-0.68.0

### Added

- Expose SGPRs mapped under `flat_scratch`/`xnack_mask`/`vcc`.
