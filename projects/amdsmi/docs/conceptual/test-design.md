---
myst:
  html_meta:
    "description lang=en": "AMD SMI test suite design: structure, conventions, and migration guide for C++ and Python tests."
    "keywords": "system, management, interface, test, unit, functional, gpu, cpu, nic, ifoe, amdsmitst, googletest, unittest, design"
---

# Test suite design

This document describes the design of the AMD SMI test suite: how tests are organized by
component and test type, the naming conventions used, how to build and run subsets of tests,
and the migration path from the previous flat file layout.

## Goals

The test suite redesign has four goals:

1. **Discoverability** — A developer looking for power-management tests should immediately know
   where to find them without searching the codebase.
2. **Scalability** — Adding tests for a new feature or component requires adding one file in the
   correct location; nothing else changes.
3. **Selective execution** — CI and developers can run only the tests relevant to a component or
   feature without maintaining manual filter lists.
4. **Test-type clarity** — Unit tests (no hardware) and functional tests (require hardware) are
   structurally separated so they can run in different environments.

## Component taxonomy

| Component | Abbreviation | Coverage |
| :--- | :--- | :--- |
| GPU | `gpu` | AMD Instinct GPU accelerators |
| CPU | `cpu` | AMD EPYC CPU sockets and cores |
| NIC / Switch | `nic` | Network interface cards and PCIe switches |
| Infinity Fabric over Ethernet | `ifoe` | IFoE links and endpoints |
| System | `system` | Multi-device topology, initialization, host platform |

`switch` devices are not a separate component; their tests live under `nic/`.

## Test type taxonomy

| Type | Directory | Hardware required | Framework |
| :--- | :--- | :--- | :--- |
| **Unit** | `unit/` | No — pure logic, static data, no device calls | C++: `TEST()` macro · Python: `unittest` |
| **Functional** | `functional/` | Yes — runs against a live device | C++: `TestBase` lifecycle · Python: `unittest` |

Performance benchmarks belong in `functional/` because they require a real device to produce
meaningful timing data.

## C++ test structure

### Directory layout

> **Notation.** In the tree below, `<name>{.h,_test.cc}` is shorthand for the pair
> `<name>.h` and `<name>_test.cc`. See [Naming conventions](#naming-conventions) for the rules.

```text
tests/amd_smi_test/
├── main.cc                          # GTest entry point; registers all TestBase tests
├── test_base.{h,cc}                 # TestBase lifecycle (SetUp / Run / Close / DisplayResults)
├── test_common.{h,cc}               # Verbosity macros, enum-to-string helpers
├── test_utils.{h,cc}                # Additional enum helpers
├── amdsmitst.exclude                # Global ASIC blacklist for --gtest_filter
├── detect_asic_filter.sh            # ASIC detection and per-ASIC exclusion
│
├── unit/                            # No hardware required; pure TEST() macro tests
│   ├── gpu/
│   │   ├── dynamic_metrics_test.cc  # Metric struct versioning and compatibility checks
│   │   ├── driver_info_v2_test.cc   # amdsmi_driver_info_v2_t layout and amdsmi_get_gpu_driver_info_v2() errors
│   │   ├── cper_read_test.cc        # CPER read path: synthetic edge cases (no fixtures)
│   │   ├── mock_cper_test.cc        # CPER parse/severity filtering vs mock_cper/ fixtures
│   │   └── mock_cper/               # Sanitized real CPER fixtures used by mock_cper_test.cc
│   │       ├── README.md            # Fixture provenance and scrubbing notes
│   │       ├── sanitize_cper.py     # Regenerates fixtures from raw captures
│   │       ├── cper_corrected.cper
│   │       ├── cper_fatal.cper
│   │       ├── cper_mixed.cper
│   │       └── cper_uncorrected.cper
│   ├── nic/
│   │   ├── nic_unit_fixture.h       # The one NicUnit fixture; swaps the discovery getters for tests
│   │   ├── nic_transport_test.cc    # Permanent-address parser, and SmiNicPort over an injected fake transport
│   │   ├── nic_type_test.cc         # NIC type enum values and the amdsmi_nic_asic_info_t layout pins
│   │   ├── rdma_status_test.cc      # Which getter statuses drop a NIC and which are tolerated
│   │   ├── nic_socket_test.cc       # A socket frees the NIC processors it holds
│   │   ├── nic_rdma_resolver_test.cc # Flat RDMA port index to (port, IB device, RDMA port)
│   │   ├── nic_stats_copy_test.cc   # Statistics array copy, two-call protocol and scope mapping
│   │   └── nic_driver_stats_test.cc # ethtool -S read: retry on a changing count, headroom, errno
│   └── system/
│       ├── driver_versions_test.cc  # amdgpu version split, DKMS and amdgpu-kmod lookup against a temp tree and a stand-in rpm
│       └── lib_loader_test.cc       # Library loader soname fallback (no hardware; uses libm)
│
└── functional/                      # Requires live hardware; uses TestBase lifecycle
    ├── gpu/
    │   ├── clock/
    │   │   ├── frequencies_read{.h,_test.cc}
    │   │   └── frequencies_read_write{.h,_test.cc}
    │   ├── events/
    │   │   └── evt_notif_read_write{.h,_test.cc}
    │   ├── identity/
    │   │   ├── driver_info_read{.h,_test.cc}
    │   │   ├── id_info_read{.h,_test.cc}
    │   │   └── version_read{.h,_test.cc}
    │   ├── memory/
    │   │   ├── mem_page_info_read{.h,_test.cc}
    │   │   ├── mem_util_read{.h,_test.cc}
    │   │   └── memory_read_write{.h,_test.cc}
    │   ├── metrics/
    │   │   ├── gpu_busy_read{.h,_test.cc}
    │   │   ├── gpu_cache_read{.h,_test.cc}
    │   │   ├── gpu_metrics_read{.h,_test.cc}
    │   │   ├── gpu_partition_metrics_read{.h,_test.cc}
    │   │   ├── metrics_counter_read{.h,_test.cc}
    │   │   └── process_info_read{.h,_test.cc}
    │   ├── partition/
    │   │   ├── computepartition_read_write{.h,_test.cc}
    │   │   ├── computepartition_memallocmode_read_write{.h,_test.cc}
    │   │   └── memorypartition_read_write{.h,_test.cc}
    │   ├── pci/
    │   │   └── pci_read_write{.h,_test.cc}
    │   ├── perf/
    │   │   ├── overdrive_read{.h,_test.cc}
    │   │   ├── overdrive_read_write{.h,_test.cc}
    │   │   ├── perf_cntr_read_write{.h,_test.cc}
    │   │   ├── perf_determinism{.h,_test.cc}
    │   │   ├── perf_level_read{.h,_test.cc}
    │   │   ├── perf_level_read_write{.h,_test.cc}
    │   │   ├── volt_freq_curv_read{.h,_test.cc}
    │   │   └── volt_read{.h,_test.cc}
    │   ├── power/
    │   │   ├── power_cap_read_write{.h,_test.cc}
    │   │   ├── power_read{.h,_test.cc}
    │   │   └── power_read_write{.h,_test.cc}
    │   ├── ras/
    │   │   └── err_cnt_read{.h,_test.cc}
    │   ├── thermal/
    │   │   ├── fan_read{.h,_test.cc}
    │   │   ├── fan_read_write{.h,_test.cc}
    │   │   └── temp_read{.h,_test.cc}
    │   └── xgmi/
    │       └── xgmi_read_write{.h,_test.cc}
    ├── system/
    │   ├── cross_process_serialization{.h,_test.cc}
    │   ├── hw_topology_read{.h,_test.cc}
    │   ├── init_shutdown_refcount{.h,_test.cc}
    │   ├── kfd_atfork_read{.h,_test.cc}
    │   ├── mutual_exclusion{.h,_test.cc}
    │   └── sys_info_read{.h,_test.cc}
    ├── cpu/
    │   ├── clock/
    │   │   └── placeholder_test.cc  # Stub — CPU clock C++ tests added here
    │   └── power/
    │       └── placeholder_test.cc  # Stub — CPU power C++ tests added here
    ├── nic/
    │   ├── nic_handles.h            # Shared helper: the NIC handles of every socket
    │   ├── discovery/
    │   │   └── placeholder_test.cc  # Stub — NIC/switch discovery C++ tests added here
    │   ├── identity/
    │   │   ├── nic_type_read{.h,_test.cc}  # NIC type through the getter and the asic info
    │   │   └── placeholder_test.cc  # Stub — NIC/switch identity C++ tests added here
    │   ├── telemetry/
    │   │   └── telemetry_read{.h,_test.cc} # Telemetry and firmware info; skips firmware when unsupported
    │   └── transport/
    │       └── nic_transport_read_test.cc  # Transport reads on a live port; GTEST_SKIP without a NIC
    └── ifoe/
        ├── fabric/
        │   └── fabric_read{.h,_test.cc}   # IFoE fabric link reads
        └── identity/
            └── ifoe_info_read{.h,_test.cc} # IFoE endpoint info reads
```

### Component subdirectory depth

Each component groups tests into per-feature subdirectories (`<component>/<feature>/`, like `gpu/`).
A feature gets its own subdirectory even for a single test. A `placeholder_test.cc` holds a feature
directory until its first real test lands.

`system/` is the exception: it is a flat component (the component *is* the feature), so its tests
live directly under `functional/system/` with no per-feature leaf. Unit tests are likewise flat,
sitting directly under `unit/<component>/`.

The names below are suggestions that mirror the Python suite's `test_<feature>.py` files. Sharing
names lets a feature line up across both suites. Adapt them as the APIs warrant.

| Component | Suggested feature subdirectories |
| :--- | :--- |
| `cpu/` | `clock/`, `dimm/`, `energy/`, `hsmp/`, `identity/`, `power/`, `thermal/` |
| `nic/` | `discovery/`, `identity/`, `telemetry/`, `transport/` |
| `ifoe/` | `fabric/`, `identity/` |

### Naming conventions

**Files**:

- `<feature>_<operation>_test.cc` — the test implementation. Keep the `_test` suffix — some CI checks
  use it to identify tests.
- `<feature>_<operation>.h` — fixture header, functional tests only (unit tests have none).
- `<feature>` — for example: `fan`, `clock`, or `dynamic_metrics`.
- `<operation>` — for example: `read` or `read_write`.

**Classes**: `Test<FeatureName><Operation>` derived from `TestBase` for functional tests; plain
`TEST(Suite, Name)` for unit tests.

**GTest suites registered in `main.cc` follow the `<Component><Type>[<Operation>]` scheme**:

| Suite pattern | Type | When used |
| :--- | :--- | :--- |
| `<Component>FunctionalReadOnly` | functional | Only reads device/host state; no root required |
| `<Component>FunctionalReadWrite` | functional | Modifies device/host state; root typically required |
| `<Component>Unit` | unit | Pure logic; no device required |

`<Component>` is the PascalCase name from the source path — one of `Gpu`, `Cpu`, `Nic`, `Ifoe`, or
`System` (see [Component taxonomy](#component-taxonomy)). Functional suites always carry a `ReadOnly`
or `ReadWrite` operation suffix; unit suites omit it. Only combinations that have tests are
registered — currently `GpuFunctionalReadOnly`, `GpuFunctionalReadWrite`, `SystemFunctionalReadOnly`,
`NicFunctionalReadOnly`, `IfoeFunctionalReadOnly`, `GpuUnit`, `NicUnit`, and `SystemUnit`. This keeps component, type, and operation
independently filterable via `--gtest_filter` wildcards.

**Tests that use the network have `__NETWORK__` in their name**, after the feature prefix:
`<FEATURE>__NETWORK__<Name>`, for example `KFD_EVENT_FMT__NETWORK__MatchesMainlineKernelHeader`.
Only such tests may download, so `--gtest_filter='-*__NETWORK__*'` runs the tests offline. Two
checks keep the name honest:

- `check_test_conventions.py` (pre-commit) flags a test that calls `FetchUpstream()`, directly or
  through a function in the same file, without the tag, unless it fakes the download (a fake curl,
  or a local copy set with `ScopedEnvVar`). It also flags a test that has the tag but never downloads.
- At run time, a download from a test without the tag fails that test.

### Mocked unit tests and fixtures

Mocking is a *technique*, not a separate test level: a test that supplies canned input instead
of touching hardware is still a **unit test**. Mocked and non-mocked unit tests therefore live
side by side under `unit/<component>/`, organized by *what* they test rather than *how* they are
isolated.

#### Preferred approach: faking an entire external interface

When a unit test needs to fake an entire external interface — sysfs, a synthetic registered
device — rather than replaying a static fixture blob, follow the two-layer pattern established
by the RAS `unit/gpu/` tests instead of designing an unrelated approach: reuse the universal,
already-built processor-registration layer as-is, then investigate and seam only the
backend-specific layer underneath (sysfs, ESMI, etc.) for the device type under test. This is
the required convention for that category of test: see `docs/design/faking-external-interfaces.md`
in the repository (internal design note, not part of the published docs) before writing one.

#### Older approach: static fixture blobs

The cper suite predates the pattern above and shows the older, still-supported style of
replaying committed byte blobs instead of faking the interface that produced them:

- `unit/gpu/cper_read_test.cc` — builds CPER byte blobs in memory at runtime (no fixtures); covers
  read-path edge cases and error handling (zero-size file, empty ring, partial reads, buffer
  overflow, invalid args).
- `unit/gpu/mock_cper_test.cc` — drives the same API against committed `.cper` fixtures and validates
  record counting and severity-mask filtering on realistic records.

**To add a mocked unit test in this style**, follow the `mock_cper` pattern:

1. Put the test at `unit/<component>/mock_<feature>_test.cc` and its fixtures in a sibling
   `unit/<component>/mock_<feature>/` folder — one folder per test, no shared catch-all.
2. Load fixtures relative to the per-test folder; the existing `MockDir()` helper finds it
   next to the installed binary or via the `AMDSMI_TEST_MOCK_DIR` build define.
3. Add an `install(DIRECTORY …)` line for the new fixture folder in `CMakeLists.txt`.

Fixtures should be static, sanitized blobs so the tests stay deterministic and **run on any
machine regardless of GPU** (see `mock_cper/README.md` for provenance).

### Upstream drift checks

A drift check compares a file copied into this repository, such as a Linux kernel header, with its
upstream original, so a change upstream is noticed here instead of by a user. Its purpose is to
find the places where our code needs to handle something better, in coordination with the owner of
the original (for a kernel header, the driver). It is a unit test (no hardware), and the one kind
of unit test that is allowed to use the network. The shared helper is `test_upstream_drift_utils.h`;
`unit/gpu/kfd_event_formats_test.cc` is the reference example.

**Use one when** the repository keeps a copy of a definition owned elsewhere (a kernel header, a
wire format), our code compiles against the copy or mirrors it by hand, and a change upstream
could make the code wrong or incomplete.

**What to compare.** A drift check is a targeted selection: only the definitions that matter to
amd-smi's functionality, meaning the ones our code has to handle. Name each one with the code that
depends on it and why a difference matters, so a failure tells the reader what to review. For
example, for the KFD events:

| Compared definitions | Code that depends on them | Why a difference matters |
| :--- | :--- | :--- |
| Event message formats (`KFD_EVENT_FMT_*`) | `FormatEvtNotifMessage()` | The parser mirrors each format by hand. A changed field, width, base or separator makes it read wrong values or miss fields. |
| Event and trigger enums (`kfd_smi_event` and the trigger enums) | The events the library reports (`AMDSMI_EVT_NOTIF_*`) | A new event goes unreported ("Unknown event received"); a renumbered one is reported as the wrong event. |
| SMI ioctl definitions (request numbers, argument structs, message size, mask macro) | `rsmi_event_notification_init()` and `check_evt_notif_support()` | A different request number or struct makes the ioctl fail or read the wrong fields, and event notification stops working. The message size and mask macro bound line length and event selection. |

Do not widen the comparison to the whole file to be safe: that would flag changes we have no reason
to act on.

**Do not use one** to test our own logic: drive that against the committed copy, with no network.
Do not compare definitions the code does not depend on, and prefer a local comparison when the
original is already on the machine.

**What a failure means.** Upstream changed something our code relies on, one of the definitions
listed under "What to compare". The code under test did not break, and the PR that shows the
failure did not cause it. The failure message lists the differences. To fix it:

1. Open a new PR for the change instead of working around it in an unrelated one.
2. Review how the code should handle the change, with the owners of the original where that
   applies (for a kernel header, the driver).
3. Refresh the committed copy from upstream and update the last verified commit and dates, as the
   failure message describes.

**The upstream commit line.** Each run prints the newest upstream commit that changed the file
next to the last verified one. It is informational: a different commit only means the file changed
somewhere, often in comments or in an interface we do not use. Only a difference in the compared
definitions fails the test.

**When upstream cannot be fetched** (offline, rate limited), the test prints `UNVERIFIED` with the
reason and passes. The tests that fetch have `__NETWORK__` in their name (see
[Naming conventions](#naming-conventions)), so `--gtest_filter='-*__NETWORK__*'` leaves them out.
The variable named by the source's `local_file_env` points it at a local copy; a copy that is
missing, empty or not the file fails the test, since it was asked for.

**How the original is fetched.** `FetchUpstream()` fetches each source once per test run and
caches the result by URL, failures included, so every test that compares the same file shares one
download. It tries `url` (kernel.org) first and `fallback_url` (GitHub) if that fails; after a
successful fetch from `url` it reads `history_feed_url` for the newest upstream commit. Downloads
use the first of curl, wget and python3 on `PATH`, run directly without a shell and over https
only. Before each download the test prints `[  FETCHING  ]` with the URL, the tool and its time
limit. A download that runs past its limit is killed and the fetch fails with that reason; curl
also has a limit on how long it waits to connect. Both limits are defined in
`test_upstream_drift_utils.cc` (`kDownloadTimeoutSeconds` and `kConnectTimeoutSeconds`). A source
makes at most two downloads, so on a slow or unreachable network it adds at most twice the download
limit to a run; a working link takes well under a second.

A download can succeed and still not be the file: a proxy or login page answers 200 with its own
page. Each source lists `expected_text`, lines that identify the file such as its include guard,
and a fetch whose text contains none of them counts as failed, with that reason: the next source is
tried, and if none is the file the test is `UNVERIFIED`. One line is enough, so a rename upstream
does not hide a change. List lines that identify the file, never the definitions the test
compares, and keep them in the committed copy (`KFD_EVENT_FMT__CommittedHeaderHasEveryExpectedText`
checks this for `kfd_ioctl.h`).

**To add one:**

1. Describe the file with an `UpstreamSource`: its URLs, the offline variable, the last verified
   upstream commit and dates, and `expected_text`. `history_feed_url` is kernel.org cgit's Atom
   feed and is required today.
2. Get the original with `FetchUpstream()`. If `unable_reason` is not empty, call
   `ReportUnableToVerify()` and return.
3. Name the test `<FEATURE>__NETWORK__<Name>`, since it downloads (see
   [Naming conventions](#naming-conventions)).
4. Compare the definitions the code relies on with `ParseEnum`, `ExtractDefine` and
   `ExtractStruct`. On a mismatch, end the failure message with `UpstreamRefreshSteps()`.
5. Install the committed copy next to the test binary, as `kfd_headers/` is, so the packaged tests
   find it.
6. Update the last verified commit and dates whenever the copy is refreshed from upstream.

### Standalone NIC suites (`tests/nic/`)

The NIC library (`amdsminic`) also has C++ suites that are not part of `amdsmitst`. Each
`test_nic_*_suite.cpp` is its own executable that reports through the shared `nic_check.h` harness,
links `amdsminic` directly, and needs no hardware or root. They cover what a GTest fixture would only wrap: sysfs
and VPD parsing against temporary trees, the discovery plugins, the statistics tables, and the
debug-log masking.

| Suite | Covers |
| :--- | :--- |
| `test_nic_telemetry_suite` | temperature, health and port split decoding |
| `test_nic_discovery_suite` | vendor plugins, driver binding, VPD identity and its cache |
| `test_nic_stats_suite` | per-vendor counter tiers, FEC merge, sysfs error handling |
| `test_nic_log_suite` | debug-log seam, value masking, sysfs reads including large counters |
| `test_nic_vpd_suite` | PCI VPD tag walk, truncation safety, ASCII-only output |
| `test_nic_check_suite` | the `nic_check.h` harness itself: counting, PASS and FAIL lines, exit code |

CMake registers all six with `add_test()` (run `ctest -R nic`) and installs them beside
`amdsmitst`; CI does not run them yet. `tests/nic/build_tests.sh` is a separate manual build,
without CMake, against an existing `libamdsminic.a`. It builds all six suites plus the tools that
need a live interface (`test_nic_transport_suite`, `benchmark_nic_transport`, `probe_devlink_*`).

### CMake integration

`tests/amd_smi_test/CMakeLists.txt` uses `file(GLOB_RECURSE ... CONFIGURE_DEPENDS)` to collect all
sources under `unit/` and `functional/` automatically. `CONFIGURE_DEPENDS` re-globs at build time,
so a new test file added to any subdirectory is picked up on the next build with no manual `cmake`
re-run:

```cmake
file(GLOB_RECURSE unitSources  CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/unit/*.cc)
file(GLOB_RECURSE functSources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/functional/*.cc)

add_executable(amdsmitst
    main.cc test_base.cc test_common.cc test_utils.cc
    ${unitSources} ${functSources}
)
```

`main.cc` include paths use the new subdirectory structure:

```cpp
// Before
#include "functional/power_read_write.h"

// After
#include "functional/gpu/power/power_read_write.h"
```

### Running C++ tests

All examples use `amdsmitst` directly with `--gtest_filter`. The binary is at
`<build>/tests/amd_smi_test/amdsmitst` or `/opt/rocm/share/amd_smi/tests/amdsmitst` after install.

The suite naming scheme `<Component><Type>[<Operation>]` keeps every axis independently filterable:
- **Component**: `Gpu*`, `Cpu*`, `Nic*`, `Ifoe*`, `System*`
- **Type**: `*Unit*`, `*Functional*`
- **Operation**: `*ReadOnly*`, `*ReadWrite*` for functional suites

```shell
# List all available tests
./amdsmitst --gtest_list_tests

# All tests
sudo ./amdsmitst
```

**By type:**

```shell
# Unit tests only — no hardware required
./amdsmitst --gtest_filter="*Unit*"

# All functional tests (read-only + read/write)
sudo ./amdsmitst --gtest_filter="*Functional*"

# Functional read-only only — no root required
./amdsmitst --gtest_filter="*FunctionalReadOnly*"

# Functional read/write only — root required
sudo ./amdsmitst --gtest_filter="*FunctionalReadWrite*"
```

**By component:**

```shell
# All GPU tests (unit + functional)
sudo ./amdsmitst --gtest_filter="Gpu*"

# GPU functional only
sudo ./amdsmitst --gtest_filter="GpuFunctional*"

# GPU unit only
./amdsmitst --gtest_filter="GpuUnit*"

# Any component unit tests
./amdsmitst --gtest_filter="*Unit*"

# CPU tests (when added)
./amdsmitst --gtest_filter="Cpu*"
```

**By feature** (wildcard on test name, `:` is OR, `-` negates):

```shell
# Thermal (fan + temperature)
./amdsmitst --gtest_filter="*.*Fan*:*.*Temp*"

# Power
sudo ./amdsmitst --gtest_filter="*.*Power*"

# Clock / frequency
sudo ./amdsmitst --gtest_filter="*.*Freq*"

# Partition
sudo ./amdsmitst --gtest_filter="*.*Partition*"

# RAS / ECC
./amdsmitst --gtest_filter="*.*Err*"

# XGMI
sudo ./amdsmitst --gtest_filter="*.*XGMI*"
```

#### Filtering tests

`--gtest_filter` matches each test's full name, `Suite.Name`:

- `*` matches any text, and `?` any one character.
- `:` separates patterns; a test runs if it matches any of them.
- Patterns after `-` leave tests out. With nothing before the `-`, every other test runs.
- Quote the filter, so the shell does not expand the `*`.

**Combining filters:**

```shell
# GPU functional read-only power tests
./amdsmitst --gtest_filter="GpuFunctionalReadOnly.*Power*"
```

**Leaving tests out:**

```shell
# All functional except partition
sudo ./amdsmitst --gtest_filter="*Functional*:-*.*Partition*"

# Remove all tests related to the network (see Naming conventions for __NETWORK__)
sudo ./amdsmitst --gtest_filter='-*__NETWORK__*'
```

**Apply ASIC-specific exclusions** (as done in CI):

```shell
source amdsmitst.exclude
source detect_asic_filter.sh
./amdsmitst --gtest_filter="-${GTEST_EXCLUDE}"
```

## Python test structure

### Directory layout

```text
tests/python/
├── common/
│   ├── __init__.py
│   ├── common.py                      # Common base class, device enumeration, error mapping, runner machinery
│   └── runcmd.py                      # CLI subprocess wrapper
│
├── unit/                              # No hardware required — pure logic tests only
│   ├── __init__.py
│   ├── gpu/
│   │   ├── test_apu_metrics.py            # APU metrics interface helpers (unit conversions, N/A parity)
│   │   └── test_cli_metric_partition.py   # amd-smi metric --partition clock assembly (mock-based, stubs amdsmi)
│   └── system/
│       ├── test_bdf.py                # BDF string parsing and formatting
│       └── test_*nic*.py              # NIC CLI and interface behavior against a stubbed amdsmi (list, metric, init, selection, type, statistics)
│
├── functional/                        # Requires live hardware
│   ├── __init__.py
│   ├── gpu/
│   │   ├── test_clock.py              # clk_freq get/set, clock_info, PCI bandwidth get/set
│   │   ├── test_events.py             # gpu_event, gpu_counter
│   │   ├── test_identity.py           # asic_info, board_info, id, revision, vbios
│   │   ├── test_memory.py             # vram, bad_pages, reserved pages, UMA carveout, TTM
│   │   ├── test_metrics.py            # gpu_metrics, pm_metrics, partition metrics
│   │   ├── test_partition.py          # compute_partition, memory_partition, set, xgmi_plpd
│   │   ├── test_pci.py                # PCI bandwidth, throughput, replay counter
│   │   ├── test_overdrive.py          # perf_level, overdrive, od_volt, set_overdrive, set_perf_level
│   │   ├── test_power.py              # power_profile, power_cap get/set
│   │   ├── test_process.py            # process_info
│   │   ├── test_ras.py                # ras, ecc error counts
│   │   ├── test_system.py             # GPU system-level info
│   │   ├── test_thermal.py            # fan_rpms, fan_speed get/set
│   │   ├── test_xgmi.py               # xgmi_link, xcd_counter
│   │   └── test_benchmark.py          # per-API latency benchmarks with timing assertions
│   ├── cpu/
│   │   ├── test_clock.py              # clk_freq, clock_info, core_current_freq, fclk_mclk, soc_pstate
│   │   ├── test_dimm.py               # dimm_power, dimm_thermal, dimm_temp_range
│   │   ├── test_energy.py             # core_energy, socket_energy, energy_count
│   │   ├── test_hsmp.py               # hsmp_driver_version, hsmp_proto_ver, esmi_err_msg
│   │   ├── test_identity.py           # CPU socket identity
│   │   ├── test_power.py              # socket_power, power_cap get/set, boostlimit set
│   │   ├── test_thermal.py            # socket_temperature, prochot_status
│   │   └── test_benchmark.py          # per-API latency benchmarks with timing assertions
│   ├── ifoe/
│   │   └── test_fabric_lazy_init.py   # UALoE fabric query resolves without hanging (needs the package's __init__.py to be discovered)
│   └── system/
│       ├── test_init.py               # amdsmi init / shutdown lifecycle
│       └── test_topology.py           # socket, processor, and utilization count discovery
│
├── cli/                               # CLI tests — one module per command (command-first: a
│   │                                  # single command spans GPU/CPU/NIC; class Test<Command>)
│   ├── __init__.py
│   ├── base.py                        # TestCliBase: shared scaffolding + cached setUpClass (--json baseline)
│   ├── test_general.py                # help, invalid-args
│   ├── test_default.py                # bare amd-smi (default command)
│   ├── test_version.py
│   ├── test_list.py
│   ├── test_static.py                 # static (+ mem-carveout)
│   ├── test_firmware.py
│   ├── test_bad_pages.py
│   ├── test_metric.py
│   ├── test_monitor.py
│   ├── test_process.py
│   ├── test_event.py
│   ├── test_set.py
│   ├── test_reset.py
│   ├── test_topology.py
│   ├── test_xgmi.py
│   ├── test_partition.py
│   ├── test_node.py
│   ├── test_fabric.py
│   └── test_ras.py                    # ras (+ afid folder)
│
├── integration_test.py               # Runner: discovers and runs functional/ tests
├── cli_unit_test.py                  # Runner: discovers and runs cli/ tests
├── unit_tests.py                     # Runner: discovers and runs unit/ tests
├── CMakeLists.txt                    # Installs this tree into the python_unittest/ path
└── README.md                         # Prerequisites + pointer to this design doc
```

### Naming conventions

**Files**: `test_{feature}.py` within the appropriate component subdirectory.

**Classes**: One `unittest.TestCase` subclass per file, named `Test{Component}{Feature}`
(for example, `TestGpuPower`, `TestCpuClock`, `TestSystemInit`). Classes inherit from
`common.common.Common` for device enumeration and error-handling helpers.

**Methods**: `test_{operation}[_{qualifier}]` (for example, `test_get_power_cap`,
`test_set_power_cap_dry_run`).

### Running Python tests

Three top-level runner scripts install under `python_unittest/`, keeping the same path as before.
All support `-v`, `-b`, `-q`, `-k "pattern"` (include), and `-x "pattern"` (exclude — the inverse
of `-k`, skips tests whose id contains the pattern). Run from source by substituting
`tests/python/` for the install path.

**List all available tests** (no hardware, no execution):

```shell
/opt/rocm/share/amd_smi/tests/python_unittest/unit_tests.py --list
/opt/rocm/share/amd_smi/tests/python_unittest/integration_test.py --list
/opt/rocm/share/amd_smi/tests/python_unittest/cli_unit_test.py --list
```

**All unit tests** (no hardware required):

```shell
/opt/rocm/share/amd_smi/tests/python_unittest/unit_tests.py -v
/opt/rocm/share/amd_smi/tests/python_unittest/unit_tests.py -b -v
/opt/rocm/share/amd_smi/tests/python_unittest/unit_tests.py -k "bdf" -v
/opt/rocm/share/amd_smi/tests/python_unittest/unit_tests.py -k "metric" -v
```

**All functional (integration) tests** (live hardware, root may be required):

```shell
/opt/rocm/share/amd_smi/tests/python_unittest/integration_test.py -v
/opt/rocm/share/amd_smi/tests/python_unittest/integration_test.py -b -v
/opt/rocm/share/amd_smi/tests/python_unittest/integration_test.py -k "power" -v
```

**All CLI tests**:

```shell
/opt/rocm/share/amd_smi/tests/python_unittest/cli_unit_test.py -v
/opt/rocm/share/amd_smi/tests/python_unittest/cli_unit_test.py -k "gpu" -v
```

**Narrow to a single feature file** with `-k` on the matching runner. The individual
`test_*.py` files are *not* meant to be run directly — they are plain unittest modules that
the three runners discover, import, and execute. The runners own path resolution, verbosity,
filtering, and the amdsmi import, so a leaf file has no `sys.path` bootstrap of its own;
invoking one with `python test_power.py` simply raises `ModuleNotFoundError: common`, the same
as running a pytest test file directly. Always go through a runner with a `-k` filter:

```shell
# functional/gpu/test_power.py -> integration_test.py with a -k filter
/opt/rocm/share/amd_smi/tests/python_unittest/integration_test.py -k "functional.gpu.test_power" -v
/opt/rocm/share/amd_smi/tests/python_unittest/integration_test.py -k "test_power" -v

# unit/system/test_bdf.py -> unit_tests.py
/opt/rocm/share/amd_smi/tests/python_unittest/unit_tests.py -k "unit.system.test_bdf" -v
```

**Equivalent matrix between Python and C++.**  
The two suites are structurally asymmetric: Python has **three independent runners** (`unit_tests.py`, `integration_test.py`, `cli_unit_test.py`),
while C++ is a **single `amdsmitst` binary** filtered with `--gtest_filter`. Some concepts map only
one way — **CLI tests are Python-only**, and the **read-only/read-write split is C++-only**.

| Intent | Python | C++ (`amdsmitst`) |
| :--- | :--- | :--- |
| List all tests | `--list` / `-l` on each runner (`unit_tests.py`, `integration_test.py`, `cli_unit_test.py`) | `--gtest_list_tests` |
| Unit only (no hardware) | `unit_tests.py -v` | `--gtest_filter="*Unit*"` |
| All functional | `integration_test.py -v` | `--gtest_filter="*Functional*"` |
| Functional read-only / read-write | Not distinguished — Python groups functional tests by component/feature, not by RO/RW | `--gtest_filter="*FunctionalReadOnly*"` / `"*FunctionalReadWrite*"` |
| CLI tests | `cli_unit_test.py -v` | _Python-only — no C++ equivalent_ |
| Feature filter (e.g. power) | `integration_test.py -k power -v` (use the runner that owns that test type) | `--gtest_filter="*.*Power*"` |
| Exclude / negate | `integration_test.py -x partition -v` (skip tests whose id contains `partition`) | `--gtest_filter="-*.*Partition*"` |
| Everything | `unit_tests.py -v && integration_test.py -v && cli_unit_test.py -v` | `./amdsmitst` |

### CMake integration

`tests/python/CMakeLists.txt` installs its own `tests/python/` tree into the legacy
`python_unittest/` install path. The source directory was consolidated into `tests/python/`,
but the install location is unchanged, so existing invocations keep working:

```cmake
install(
    DIRECTORY ./
    DESTINATION ${SHARE_INSTALL_PREFIX}/tests/python_unittest/
    COMPONENT ${TESTS_COMPONENT}
    USE_SOURCE_PERMISSIONS
    FILES_MATCHING
    PATTERN "*.py"
)
```

The top-level `CMakeLists.txt` wires this in with `add_subdirectory("tests/python")`.

## Migration reference

### C++ file mapping

> **Note.** `<name>{.h,_test.cc}` in the *New path* column denotes the pair `<name>.h` + `<name>_test.cc`
> (see [Directory layout](#directory-layout)).

| Old path (`tests/amd_smi_test/`) | New path (`tests/amd_smi_test/`) |
| :--- | :--- |
| `functional/api_support_read.{h,cc}` | _Removed_ — amd-smi has no supported-function iterator API to exercise (support is reported per call via `AMDSMI_STATUS_NOT_SUPPORTED`), so the ported test had an empty `Run()`. |
| `functional/computepartition_read_write.{h,cc}` | `functional/gpu/partition/computepartition_read_write{.h,_test.cc}` |
| `functional/dynamic_metrics_test.cc` | `unit/gpu/dynamic_metrics_test.cc` |
| `functional/cper_read.cc` | `unit/gpu/cper_read_test.cc` |
| `functional/mock_cper.cc` | `unit/gpu/mock_cper_test.cc` |
| `functional/mock_values/` | `unit/gpu/mock_cper/` |
| `functional/cross_process_serialization.{h,cc}` | `functional/system/cross_process_serialization{.h,_test.cc}` |
| `functional/kfd_atfork_read.{h,cc}` | `functional/system/kfd_atfork_read{.h,_test.cc}` |
| `functional/fabric_read.{h,cc}` | `functional/ifoe/fabric/fabric_read{.h,_test.cc}` |
| `functional/ifoe_info_read.{h,cc}` | `functional/ifoe/identity/ifoe_info_read{.h,_test.cc}` |
| `functional/computepartition_memallocmode_read_write.{h,cc}` | `functional/gpu/partition/computepartition_memallocmode_read_write{.h,_test.cc}` |
| `functional/err_cnt_read.{h,cc}` | `functional/gpu/ras/err_cnt_read{.h,_test.cc}` |
| `functional/evt_notif_read_write.{h,cc}` | `functional/gpu/events/evt_notif_read_write{.h,_test.cc}` |
| `functional/fan_read.{h,cc}` | `functional/gpu/thermal/fan_read{.h,_test.cc}` |
| `functional/fan_read_write.{h,cc}` | `functional/gpu/thermal/fan_read_write{.h,_test.cc}` |
| `functional/frequencies_read.{h,cc}` | `functional/gpu/clock/frequencies_read{.h,_test.cc}` |
| `functional/frequencies_read_write.{h,cc}` | `functional/gpu/clock/frequencies_read_write{.h,_test.cc}` |
| `functional/gpu_busy_read.{h,cc}` | `functional/gpu/metrics/gpu_busy_read{.h,_test.cc}` |
| `functional/gpu_cache_read.{h,cc}` | `functional/gpu/metrics/gpu_cache_read{.h,_test.cc}` |
| `functional/gpu_metrics_read.{h,cc}` | `functional/gpu/metrics/gpu_metrics_read{.h,_test.cc}` |
| `functional/gpu_partition_metrics_read.{h,cc}` | `functional/gpu/metrics/gpu_partition_metrics_read{.h,_test.cc}` |
| `functional/hw_topology_read.{h,cc}` | `functional/system/hw_topology_read{.h,_test.cc}` |
| `functional/id_info_read.{h,cc}` | `functional/gpu/identity/id_info_read{.h,_test.cc}` |
| `functional/init_shutdown_refcount.{h,cc}` | `functional/system/init_shutdown_refcount{.h,_test.cc}` |
| `functional/mem_page_info_read.{h,cc}` | `functional/gpu/memory/mem_page_info_read{.h,_test.cc}` |
| `functional/mem_util_read.{h,cc}` | `functional/gpu/memory/mem_util_read{.h,_test.cc}` |
| `functional/memory_read_write.{h,cc}` | `functional/gpu/memory/memory_read_write{.h,_test.cc}` |
| `functional/memorypartition_read_write.{h,cc}` | `functional/gpu/partition/memorypartition_read_write{.h,_test.cc}` |
| `functional/metrics_counter_read.{h,cc}` | `functional/gpu/metrics/metrics_counter_read{.h,_test.cc}` |
| `functional/mutual_exclusion.{h,cc}` | `functional/system/mutual_exclusion{.h,_test.cc}` |
| `functional/overdrive_read.{h,cc}` | `functional/gpu/perf/overdrive_read{.h,_test.cc}` |
| `functional/overdrive_read_write.{h,cc}` | `functional/gpu/perf/overdrive_read_write{.h,_test.cc}` |
| `functional/pci_read_write.{h,cc}` | `functional/gpu/pci/pci_read_write{.h,_test.cc}` |
| `functional/perf_cntr_read_write.{h,cc}` | `functional/gpu/perf/perf_cntr_read_write{.h,_test.cc}` |
| `functional/perf_determinism.{h,cc}` | `functional/gpu/perf/perf_determinism{.h,_test.cc}` |
| `functional/perf_level_read.{h,cc}` | `functional/gpu/perf/perf_level_read{.h,_test.cc}` |
| `functional/perf_level_read_write.{h,cc}` | `functional/gpu/perf/perf_level_read_write{.h,_test.cc}` |
| `functional/power_cap_read_write.{h,cc}` | `functional/gpu/power/power_cap_read_write{.h,_test.cc}` |
| `functional/power_read.{h,cc}` | `functional/gpu/power/power_read{.h,_test.cc}` |
| `functional/power_read_write.{h,cc}` | `functional/gpu/power/power_read_write{.h,_test.cc}` |
| `functional/process_info_read.{h,cc}` | `functional/gpu/metrics/process_info_read{.h,_test.cc}` |
| `functional/sys_info_read.{h,cc}` | `functional/system/sys_info_read{.h,_test.cc}` |
| `functional/temp_read.{h,cc}` | `functional/gpu/thermal/temp_read{.h,_test.cc}` |
| `functional/version_read.{h,cc}` | `functional/gpu/identity/version_read{.h,_test.cc}` |
| `functional/volt_freq_curv_read.{h,cc}` | `functional/gpu/perf/volt_freq_curv_read{.h,_test.cc}` |
| `functional/volt_read.{h,cc}` | `functional/gpu/perf/volt_read{.h,_test.cc}` |
| `functional/xgmi_read_write.{h,cc}` | `functional/gpu/xgmi/xgmi_read_write{.h,_test.cc}` |

### Python file mapping

One row per old file. Monolithic files were split into one `test_<feature>.py`
per feature under the matching component directory; representative examples are
shown in parentheses.

| Old file (`tests/python_unittest/`) | New location (`tests/python/`) |
| :--- | :--- |
| `unit_tests.py` | `unit/<component>/test_<feature>.py` (e.g. `unit/system/test_bdf.py`, `unit/gpu/test_apu_metrics.py`) |
| `integration_test.py` | `functional/<component>/test_<feature>.py` (e.g. `functional/system/test_init.py`, `functional/gpu/test_power.py`, `functional/nic/test_discovery.py`) |
| `partition_metric_unit_test.py` | `unit/gpu/test_cli_metric_partition.py` |
| `cli_unit_test.py` | `cli/test_<command>.py`, one per command (shared scaffolding in `cli/base.py`) |
| `perf_tests.py` | `functional/gpu/test_benchmark.py` |
| `perf_cputests.py` | `functional/cpu/test_benchmark.py` |
| `common.py` | `common/common.py` |
| `runcmd.py` | `common/runcmd.py` |
