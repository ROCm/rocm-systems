# Requirements: which struct a writer call accepts

## Goal

A client picks one API version and writes with the structs of that version. A struct of the other version is a compile error, and the error names the struct that was passed.

## Terms

| Term | What it is |
|---|---|
| API version | The contract the client compiles against. `api_v1` or `api_v2`. |
| Schema | The RocPD table layout created in the database file. |
| Writer | `writer_t<api_version::v1>` or `writer_t<api_version::v2>`. |

| API version | Structs | Schema the writer creates |
|---|---|---|
| v1 | `profiler_hub::api::v1` | 3.0.4 |
| v2 | `profiler_hub::api::v2` | 3.1.1 |

## Requirements

**R1.** The client selects the version with the tag. `writer_t writer{ path, uuid, api_v1 }` is `writer_t<api_version::v1>`. `api_v2` selects `writer_t<api_version::v2>`.

**R2.** The client passes the API version to storage. `storage_t{ path, uuid, api_version::v1 }` creates schema 3.0.4. `api_version::v2` creates schema 3.1.1. The two-argument constructor is API v1. A writer throws `std::invalid_argument` when the storage was created for the other API version.

**R3.** Each insert method has one function that takes the struct of its own version. On a v1 writer, `region_data_t` means `api::v1::region_data_t`.

**R4.** Next to that function, a deleted template takes every other type. Passing `api::v2::region_data_t` to a v1 writer selects the deleted function. The compiler reports it as deleted and prints `T` as `api::v2::region_data_t`.

The v1 declarations are in `include/cpp/writer/writer_v1.hpp`:

```cpp
void insert_region_data(const region_data_t&       region_data,
                        const trace_environment_t& trace_environment);

template <typename T>
void insert_region_data(const T&, const trace_environment_t&) = delete;
```

`writer_v2.hpp` has the same pair. There the real function takes `api::v2::region_data_t`, and the deleted template is what an `api::v1::region_data_t` matches.

## Example

### Call the v1 writer accepts

The argument is `api::v1::region_data_t`, so the compiler uses the real function and the row is written.

```cpp
#include <profiler-hub/cpp/writer/writer_v1.hpp>

void accepted(profiler_hub::writer_t<profiler_hub::api_version::v1>& writer)
{
    profiler_hub::api::v1::region_data_t       region;
    profiler_hub::api::v1::trace_environment_t env;
    writer.insert_region_data(region, env);
}
```

The same writer is created with the tag. The storage the client builds takes the API version, and the writer checks that the storage is the same version:

```cpp
using namespace profiler_hub;
auto storage = std::make_unique<storage_t>("trace.db", uuid, api_version::v1);
writer_t writer{ std::move(storage), api_v1 };
api::v1::region_data_t region;
api::v1::trace_environment_t env;
writer.insert_region_data(region, env);
```

`writer_t writer{ "trace.db", uuid, api_v1 }` does the same thing: it creates the storage of API v1, which is schema 3.0.4. Passing a storage of `api_version::v2` to this writer throws `std::invalid_argument`.

### Call the v1 writer rejects

`api::v2::region_data_t` does not fit the real function. It fits the deleted template, with `T` set to that struct.

```cpp
#include <profiler-hub/cpp/writer/writer_v1.hpp>
#include <profiler-hub/cpp/writer/api_v2.hpp>

void rejected(profiler_hub::writer_t<profiler_hub::api_version::v1>& writer)
{
    profiler_hub::api::v2::region_data_t       region;
    profiler_hub::api::v1::trace_environment_t env;
    writer.insert_region_data(region, env);
}
```

Compiling `rejected` produces:

```text
error: use of deleted function
  ‘void profiler_hub::writer_t<profiler_hub::api_version::v1>::insert_region_data(
       const T&, const trace_environment_t&)
   [with T = profiler_hub::api::v2::region_data_t]’
note: declared here
    void insert_region_data(const T&, const trace_environment_t&) = delete;
```

### The other direction

A v2 writer accepts `api::v2::region_data_t` and rejects `api::v1::region_data_t` the same way. Include `writer/writer_v2.hpp` and construct with `api_v2`:

```cpp
using namespace profiler_hub;
writer_t writer{ "trace.db", uuid, api_v2 };  // schema 3.1.1
api::v2::region_data_t region;
api::v2::trace_environment_t env;
writer.insert_region_data(region, env);
```

Passing `api::v1::region_data_t` to this writer is the deleted overload, and the error names `T` as `api::v1::region_data_t`.

The same deleted template is declared for every insert on that writer: kernel dispatch, memory copy, memory alloc, PMC info, PMC event, graph launch, and HIP event on v1; region, PMC info, PMC event, kernel dispatch, and memory copy on v2.

## Counter readings of a kernel dispatch (API v1)

The views `counters_collection`, `pmc_events` and `spm_counters` join a counter reading and a kernel dispatch on one event row. Every insert makes its own event row, so a reading could not share the event of a dispatch. `api::v1::pmc_event_data_t` has `dispatch_id` for this.

| Call | Result |
|---|---|
| Reading with `dispatch_id`, no location | Stored on the event of the dispatch, no sample row. Rows in `counters_collection` and `pmc_events`. |
| Reading with `dispatch_id` and a location (`xcc`, `shader_engine`, `instance`) | Stored on the event of the dispatch, with a sample row. Row in `spm_counters` and `pmc_events`. |
| `dispatch_id` of a dispatch that was not inserted, or inserted without an event | `std::runtime_error` (`Kernel dispatch with an event not inserted ...`) |
| `dispatch_id` and `event` together | `std::invalid_argument` |
| No `dispatch_id` | As before: the reading has an event of its own. |

Tests: `tests/writer/api_v1/api_v1_counter_collection_test.cpp`. API v2 has no `dispatch_id` yet, and its writer does not write kernel dispatches.

## Requirements found by break tests (API v1 writer)

`tests/writer/api_v1/api_v1_break_test.cpp` feeds the v1 writer odd input and reads the file back with SQLite. The tests below fail today. Each is `DISABLED_` in that file and has a `// BUG:` comment. Run them with:

```text
profiler-hub_writer_tests --gtest_also_run_disabled_tests --gtest_filter='api_v1_break_test.DISABLED_*'
```

Remove `DISABLED_` from a test when its requirement is met. Status of R5 to R12: open.

The writer of API v2 shares the code behind R5 to R12, so `tests/writer/api_v2/api_v2_break_test.cpp` has the same tests with the same names, run with `--gtest_filter='api_v2_break_test.DISABLED_*'`. It has one more for R8 (`a_location_above_the_int64_range_does_not_wrap_to_negative`) and tests of what API v2 changed: the parent of an event and the location of a counter.

**R5. A writer is used by many threads.** Concurrent calls of the insert and register methods do not lose a record and do not crash. Today eight threads that insert regions together crash the writer with SIGSEGV, because the writer has no lock. Either the writer locks internally, or `writer_v1.hpp` states that it is single-threaded.
Test: `eight_threads_inserting_together_lose_no_record`.

**R6. A writer after flush rejects every call.** After `flush_in_memory_data_to_disk()`, each insert and register method throws. Today they succeed and the record never reaches the file.
Tests: `an_insert_after_flush_is_an_error_not_a_silent_loss`, `a_registration_after_flush_is_an_error_not_a_silent_loss`.

**R7. An id that repeats under another node or process is a new record.** Two machines can run a process with the same pid, and each process counts queue ids, stream ids and thread ids from its own start. Today a record is keyed by its id alone, so the second one is dropped and a later record of the second node refers to the row of the first. The key of a record includes the node, and for a process-scoped record the process.

| Record | Key today | Key required |
|---|---|---|
| process | `pid` | node, `pid` |
| thread | `thread_id` | node, process, `thread_id` |
| queue | `queue_id` | node, process, `queue_id` |
| stream | `stream_id` | node, process, `stream_id` |
| code object | `id` | node, process, `id` |
| kernel symbol | `id` | node, process, `id` |

Tests: `the_same_pid_on_two_nodes_is_two_processes`, `the_same_queue_id_in_two_processes_is_two_queues`, `the_same_thread_id_in_two_processes_is_two_threads`, `the_same_kernel_id_in_two_processes_is_two_kernels`.

**R8. A number is stored as it is, or rejected.** SQLite keeps 64-bit signed integers. A `size_t` above `INT64_MAX` throws `std::out_of_range` and does not wrap. Today `size_t` max in a timestamp or an address is stored as `-1`.
Tests: `a_timestamp_above_the_int64_range_does_not_wrap_to_negative`, `an_address_above_the_int64_range_does_not_wrap_to_negative` (v1 only), `a_location_above_the_int64_range_does_not_wrap_to_negative` (v2 only).

**R9. A counter value is never lost.** A value that is NaN is rejected with `std::invalid_argument`, or stored as a value. Today NaN is stored as NULL and the reading has no value.
Test: `a_counter_value_that_is_not_a_number_is_not_stored_as_null`.

**R10. A writer needs a path.** `writer_t{ "", uuid, api_v1 }` throws `std::invalid_argument`. Today the constructor succeeds and the records stay in memory. The empty path stays valid for `storage_t{ "", "" }`, which rocprofiler-systems uses to learn the library version.
Test: `an_empty_path_is_rejected`.

**R11. A mandatory text is not empty.** A call without `machine_id` (node), `symbol` or `name` (PMC info) is rejected today only when the string_view is default constructed, because SQLite then gets NULL. An empty `""` is stored. The writer rejects both with `std::invalid_argument` that names the field.
Cases: `register_node_with_an_empty_machine_id`, `register_pmc_info_with_an_empty_symbol`, `register_pmc_info_with_an_empty_name`.

**R12. A rejected record leaves nothing in the registries.** When an insert throws, the transaction is rolled back, so the string row of its name is gone. Today the string registry keeps the name and its id. The next record with that name refers to a string row that does not exist (`PRAGMA foreign_key_check` fails). The registries change only when the insert succeeds, or the rollback undoes them.
Test: `a_name_of_a_rejected_region_is_usable_by_the_next_one`.

### Mandatory values of each call

`tests/writer/api_v1/api_v1_mandatory_value_test.cpp` has one case per call and value. A call with every value is accepted. A call without one mandatory value, or with an id that is not registered, throws. A call without one optional value is accepted. The cases of R11 are skipped, because they show a bug. Run them with:

```text
PROFILER_HUB_RUN_KNOWN_BUGS=1 profiler-hub_writer_tests --gtest_filter='calls/api_v1_mandatory_value_test.*'
```

| Call | Mandatory (the call throws without it) |
|---|---|
| `register_node_info` | `machine_id`, unique `hash`, unique `machine_id` |
| `register_process_info` | registered node |
| `register_thread_info` | registered node, registered process |
| `register_agent_info` | registered node, registered process, agent type `CPU`, `GPU` or `NIC` when set |
| `register_stream_info`, `register_queue_info` | registered node, registered process |
| `register_code_object_info` | registered node, registered process, registered agent when set, storage type `FILE` or `MEMORY` when set |
| `register_kernel_symbol_info` | registered node, registered process, registered code object |
| `register_track_info` | registered node, registered process and thread when set |
| `register_pmc_info` | `name`, `symbol`, registered node, registered process, registered agent when set, target arch and value type from the allowed list when set |
| `insert_region_data` | node, process, thread, `name`; an event when it has arguments; `type` and `name` of each argument |
| `insert_kernel_dispatch_data` | node, process, thread, agent, queue, stream, registered kernel symbol |
| `insert_memory_copy_data` | node, process, `name`, registered source and destination agent when set |
| `insert_memory_alloc_data` | node, process, type and level from the allowed list when set |
| `insert_graph_launch_data` | node, process |
| `insert_hip_event_data` | node, process, `name`, registered source queue when set |
| `insert_pmc_event_data` | registered counter; a registered track when the reading has an event; an event when the reading has a location |

Every id above means the id is set in the environment and refers to a registered record.

### Mandatory values of each call of API v2

`tests/writer/api_v2/api_v2_mandatory_value_test.cpp` has the same cases for the calls of the common records, and these for the calls that API v2 writes:

| Call | Mandatory (the call throws without it) |
|---|---|
| `register_pmc_info` | as v1. The location is optional. A location with only `instance` and a location with every dimension are accepted. |
| `insert_region_data` | as v1. A `parent_event_id` that is not an inserted event throws, and so does the id of the event itself. A parent that was inserted is accepted. |
| `insert_pmc_event_data` | as v1. A counter at a location that was not registered throws. A counter with a location needs an event. A `parent_event_id` that is not an inserted event throws. |
| `insert_kernel_dispatch_data`, `insert_memory_copy_data` | not written yet: the call throws `std::logic_error`, with every value. |

### Minimum values of each call (example)

`examples/writer/usage.cpp` shows the smallest accepted call of each writer: `use_api_v1_minimal` and `use_api_v2_minimal`, with `register_minimal_context` for the records that both versions share. A struct starts as `{}`, so every field not named below keeps its default (0, empty, `{}` or no value). The run writes `v1_minimal.db` and `v2_minimal.db` and dumps them to `v1_minimal_content.txt` and `v2_minimal_content.txt` in the binary folder.

The context, the same in both versions (the ids are the ones the data records refer to):

| Call | Values set |
|---|---|
| `register_node_info` | `node_id`, `hash`, `machine_id` |
| `register_process_info` | `pid`, `node_id` |
| `register_thread_info` | `thread_id`, `node_id`, `process_id` |
| `register_stream_info` | `stream_id`, `node_id`, `process_id` |
| `register_queue_info` | `queue_id`, `node_id`, `process_id` |
| `register_agent_info` | `unique_id` (type and index), `node_id`, `process_id` |
| `register_code_object_info` | `id`, `node_id`, `process_id`, `agent_id` |
| `register_kernel_symbol_info` | `id`, `code_obj_id`, `node_id`, `process_id` |
| `register_track_info` | `name`, `node_id`, `process_id`, `thread_id` |

The trace environment of the data records names `node_id`, `process_id`, `thread_id`, `agent_id`, `queue_id` and `stream_id`. A region needs the node, process and thread. A kernel dispatch needs all six.

The calls of the versions:

| Call | Values set | v1 | v2 |
|---|---|---|---|
| `register_pmc_info` | `unique_id` (name and agent), `symbol`, `node_id`, `process_id` | 1 row | 1 row |
| `insert_region_data` | `name`, `start_timestamp`, `end_timestamp` | 1 row | 1 row |
| `insert_pmc_event_data` | `value`, and the counter `unique_id` | 1 row | 1 row |
| `insert_kernel_dispatch_data` | `dispatch_id`, `start_timestamp`, `end_timestamp`, `kernel_symbol_id`, `code_object_id` | 1 row | not written yet |
| `insert_memory_copy_data` | `start_timestamp`, `end_timestamp`, `size`, `name` | 1 row | not written yet |
| `insert_memory_alloc_data` | `start_timestamp`, `end_timestamp`, `size` | 1 row | no call yet |
| `insert_graph_launch_data` | `start_timestamp`, `end_timestamp`, `graph_exec_id` | 1 row | no call yet |
| `insert_hip_event_data` | `name`, `start_timestamp`, `end_timestamp` | 1 row | no call yet |

A reading without an event has no sample row. A reading with a location needs an event (see the table of API v2 above).

### Also observed (no test yet)

- A region or a memory copy without a name fails with `Primary key not found for key: `. The writer should say that the name is empty.
- A default `node_info_t` fails with a raw SQLite error (`NOT NULL constraint failed: ...machine_id`). The writer should say that `machine_id` is empty.

### What the break tests show works

Text that looks like SQL, an embedded NUL, unicode, a name of 1 MB and an `extdata` that is not JSON are stored as given. A uuid with hyphens, quotes, a space or 1000 characters is rejected or makes a whole file. A rejected insert leaves no event, sample or argument row. A file that exists, a directory and an unwritable path are rejected. 50 000 regions get contiguous ids, and a call stack of 10 000 frames and a region of 5 000 arguments are stored whole.

## Benchmark of the versioned writer, API v1

Baseline for a later comparison with the writer that was there before the versioned API. Both designs are measured with the same program, `build2411/bin/profiler-hub_benchmarks` (`tests/benchmarks/writer_bench.cpp` and `tests/benchmarks/writer_parallel_bench.cpp`). Each case ran once.

Measured on 2026-12-10, on the working tree of `profiler-hub/flat-structure` (base commit `76880447294`, the versioned writer is not committed). The machine was 16 cores at 3800 MHz with CPU scaling enabled, so the times can be noisy. The full console output is in `tests/benchmarks/results/api_v1_versioned_writer_2026-12-10.txt`.

### One million records, one thread

| Call | Time | Rate | File |
|---|---|---|---|
| Region | 2.70 s | 375k/s | 28.08 MB |
| Counter reading | 2.68 s | 380k/s | 23.11 MB |
| Kernel dispatch | 3.17 s | 320k/s | 52.30 MB |
| Memory copy | 3.16 s | 320k/s | 49.99 MB |
| Mixed trace (700k regions, 200k dispatches, 50k copies, 50k allocations) | 3.03 s | 334k/s | 34.94 MB |
| Memory allocation | 6.58 s | 153k/s | 49.08 MB |
| Region with arguments | 10.6 s | 95k/s | 155.94 MB |

The same calls at 10 000 and 100 000 records stay at the same rate. Every size is in the comparison section below.

### Registration, 100 000 records

| Call | Time | Rate |
|---|---|---|
| Threads | 0.247 s | 467k/s |
| Kernel symbols | 0.291 s | 390k/s |
| Counters | 0.770 s | 136k/s |

### One writer, several threads, one million events

The events are split across the threads. Adding threads made this writer slower.

| Threads | Time | Events per second | File |
|---|---|---|---|
| 1 | 2.67 s | 375k/s | 27.03 MB |
| 2 | 6.84 s | 146k/s | 54.05 MB |
| 4 | 13.7 s | 73k/s | 108.11 MB |
| 8 | 31.1 s | 32k/s | 216.22 MB |

## Comparison: versioned API v1 and the writer on develop

Both columns are the same program, `tests/benchmarks/writer_bench.cpp` and `tests/benchmarks/writer_parallel_bench.cpp`, each case once, on the same machine, on 2026-12-10. CPU scaling was enabled.

| | Versioned API v1 | Develop |
|---|---|---|
| Tree | `profiler-hub/flat-structure`, base `76880447294` | `develop` at `945a98de96f` |
| Build | `build2411` | `build-develop` (Release) |
| Output | `tests/benchmarks/results/api_v1_versioned_writer_2026-12-10.txt` | `develop_writer_benchmark_2026-12-10.txt` (workspace root) |

The comparison uses the time and, where the benchmark reports a file, the file size. The smaller value is the better one. A saving under 10% is Slightly better. A saving of 10% or more is Better. Equal printed values are Same. Registration has no file, so it has the time column only. A short case (10 000 records, or a few dozen milliseconds) moves more than a case of one million records.

### Registration

| Call | Records | Versioned time | Versioned rate | Develop time | Develop rate | Time comparison |
|---|---|---|---|---|---|---|
| Threads | 10 000 | 0.054 s | 444k/s | 0.046 s | 435k/s | Better develop |
| Threads | 100 000 | 0.247 s | 467k/s | 0.252 s | 459k/s | Slightly better v1 |
| Kernel symbols | 10 000 | 0.040 s | 395k/s | 0.041 s | 387k/s | Slightly better v1 |
| Kernel symbols | 100 000 | 0.291 s | 390k/s | 0.296 s | 382k/s | Slightly better v1 |
| Counters | 10 000 | 0.082 s | 147k/s | 0.086 s | 148k/s | Slightly better v1 |
| Counters | 100 000 | 0.770 s | 136k/s | 0.745 s | 140k/s | Slightly better develop |

### Full schema registration

Threads and kernel symbols registered together.

| Threads | Kernels | Versioned time | Versioned rate | Develop time | Develop rate | Time comparison |
|---|---|---|---|---|---|---|
| 12 | 100 | 0.017 s | 89k/s | 0.015 s | 107k/s | Better develop |
| 64 | 1 000 | 0.020 s | 289k/s | 0.024 s | 297k/s | Better v1 |
| 256 | 10 000 | 0.043 s | 372k/s | 0.045 s | 362k/s | Slightly better v1 |

The 12-thread case lasts about 15 ms, so that one gap is a short run.

### Region

| Records | Versioned time | Versioned rate | Versioned file | Develop time | Develop rate | Develop file | Time comparison | Size comparison |
|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.041 s | 376k/s | 420 KB | 0.042 s | 369k/s | 400 KB | Slightly better v1 | Slightly better develop |
| 100 000 | 0.297 s | 378k/s | 2.91 MB | 0.295 s | 377k/s | 2.89 MB | Slightly better develop | Slightly better develop |
| 1 000 000 | 2.70 s | 375k/s | 28.08 MB | 2.73 s | 371k/s | 28.06 MB | Slightly better v1 | Slightly better develop |

### Region with arguments

| Records | Versioned time | Versioned rate | Versioned file | Develop time | Develop rate | Develop file | Time comparison | Size comparison |
|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.128 s | 97k/s | 1.59 MB | 0.133 s | 98k/s | 1.57 MB | Slightly better v1 | Slightly better develop |
| 100 000 | 1.08 s | 95k/s | 15.41 MB | 1.08 s | 96k/s | 15.39 MB | Same | Slightly better develop |
| 1 000 000 | 10.6 s | 95k/s | 155.94 MB | 10.6 s | 95k/s | 155.92 MB | Same | Slightly better develop |

### Counter reading

| Records | Versioned time | Versioned rate | Versioned file | Develop time | Develop rate | Develop file | Time comparison | Size comparison |
|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.041 s | 377k/s | 380 KB | 0.040 s | 387k/s | 320 KB | Slightly better develop | Better develop |
| 100 000 | 0.287 s | 379k/s | 2.38 MB | 0.287 s | 395k/s | 1.97 MB | Same | Better develop |
| 1 000 000 | 2.68 s | 380k/s | 23.11 MB | 2.60 s | 390k/s | 19.24 MB | Slightly better develop | Better develop |

The versioned file is larger at every size. API v1 writes schema 3.0.4, and each reading stores the location columns (`xcc`, `shader_engine`, `instance`). The writer on develop writes the earlier schema, which has no location columns.

### Kernel dispatch

| Records | Versioned time | Versioned rate | Versioned file | Develop time | Develop rate | Develop file | Time comparison | Size comparison |
|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.046 s | 318k/s | 664 KB | 0.047 s | 313k/s | 620 KB | Slightly better v1 | Slightly better develop |
| 100 000 | 0.346 s | 320k/s | 5.31 MB | 0.344 s | 321k/s | 5.09 MB | Slightly better develop | Slightly better develop |
| 1 000 000 | 3.17 s | 320k/s | 52.30 MB | 3.20 s | 316k/s | 50.28 MB | Slightly better v1 | Slightly better develop |

### Memory copy

| Records | Versioned time | Versioned rate | Versioned file | Develop time | Develop rate | Develop file | Time comparison | Size comparison |
|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.046 s | 322k/s | 640 KB | 0.051 s | 331k/s | 600 KB | Slightly better v1 | Slightly better develop |
| 100 000 | 0.338 s | 329k/s | 5.03 MB | 0.327 s | 331k/s | 4.83 MB | Slightly better develop | Slightly better develop |
| 1 000 000 | 3.16 s | 320k/s | 49.99 MB | 3.06 s | 331k/s | 48.13 MB | Slightly better develop | Slightly better develop |

### Memory allocation

| Records | Versioned time | Versioned rate | Versioned file | Develop time | Develop rate | Develop file | Time comparison | Size comparison |
|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.081 s | 151k/s | 640 KB | 0.080 s | 153k/s | 620 KB | Slightly better develop | Slightly better develop |
| 100 000 | 0.688 s | 153k/s | 5.03 MB | 0.683 s | 154k/s | 5.01 MB | Slightly better develop | Slightly better develop |
| 1 000 000 | 6.58 s | 153k/s | 49.08 MB | 6.66 s | 151k/s | 49.06 MB | Slightly better v1 | Slightly better develop |

### Mixed trace

700k regions, 200k kernel dispatches, 50k memory copies and 50k memory allocations, scaled down for the smaller counts.

| Records | Versioned time | Versioned rate | Versioned file | Develop time | Develop rate | Develop file | Time comparison | Size comparison |
|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.045 s | 325k/s | 496 KB | 0.045 s | 325k/s | 472 KB | Same | Slightly better develop |
| 100 000 | 0.320 s | 336k/s | 3.54 MB | 0.328 s | 339k/s | 3.47 MB | Slightly better v1 | Slightly better develop |
| 1 000 000 | 3.03 s | 334k/s | 34.94 MB | 3.00 s | 337k/s | 34.42 MB | Slightly better develop | Slightly better develop |

### One writer, several threads

The events are split across the threads. The rate is events per second.

| Events | Threads | Versioned time | Versioned rate | Versioned file | Develop time | Develop rate | Develop file | Time comparison | Size comparison |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 1 | 0.059 s | 169k/s | 0.40 MB | 0.051 s | 196k/s | 0.38 MB | Better develop | Slightly better develop |
| 10 000 | 2 | 0.103 s | 97k/s | 0.80 MB | 0.088 s | 114k/s | 0.77 MB | Better develop | Slightly better develop |
| 10 000 | 4 | 0.176 s | 57k/s | 1.61 MB | 0.165 s | 61k/s | 1.53 MB | Slightly better develop | Slightly better develop |
| 10 000 | 8 | 0.338 s | 30k/s | 3.22 MB | 0.345 s | 29k/s | 3.06 MB | Slightly better v1 | Slightly better develop |
| 100 000 | 1 | 0.301 s | 332k/s | 2.82 MB | 0.306 s | 327k/s | 2.80 MB | Slightly better v1 | Slightly better develop |
| 100 000 | 2 | 0.728 s | 137k/s | 5.64 MB | 0.737 s | 136k/s | 5.60 MB | Slightly better v1 | Slightly better develop |
| 100 000 | 4 | 1.39 s | 72k/s | 11.28 MB | 1.40 s | 72k/s | 11.20 MB | Slightly better v1 | Slightly better develop |
| 100 000 | 8 | 3.13 s | 32k/s | 22.56 MB | 3.16 s | 32k/s | 22.41 MB | Slightly better v1 | Slightly better develop |
| 1 000 000 | 1 | 2.67 s | 375k/s | 27.03 MB | 2.69 s | 372k/s | 27.00 MB | Slightly better v1 | Slightly better develop |
| 1 000 000 | 2 | 6.84 s | 146k/s | 54.05 MB | 7.03 s | 142k/s | 54.01 MB | Slightly better v1 | Slightly better develop |
| 1 000 000 | 4 | 13.7 s | 73k/s | 108.11 MB | 13.8 s | 73k/s | 108.02 MB | Slightly better v1 | Slightly better develop |
| 1 000 000 | 8 | 31.1 s | 32k/s | 216.22 MB | 31.3 s | 32k/s | 216.03 MB | Slightly better v1 | Slightly better develop |

Adding threads slows both writers by the same amount. At one million events the rate falls from about 375k/s on one thread to about 32k/s on eight threads.

## Comparison: sibling version writers and the CRTP writer on develop

Both columns are the same program, `tests/benchmarks/writer_bench.cpp` and `tests/benchmarks/writer_parallel_bench.cpp`, each case once, on the same machine, run one after the other on 2026-12-10. Every case calls API v1 (schema 3.0.4 on the sibling writer). CPU scaling was enabled.

| | Siblings | CRTP |
|---|---|---|
| Design | Sibling version writers under a shared core. One statement struct for each table. Concepts and `static_assert` state the contract of a version. | The existing writer on develop. CRTP interfaces and a writer policy. |
| Tree | branch `profiler-hub/versioned-writer-api-siblings`, base `945a98de96f`, changes not committed | `develop` at `945a98de96f` |
| Build | `build2411` (Release) | `git archive develop`, built in `/tmp/ph_develop_build` (Release, tests off) |
| Command | `./bin/profiler-hub_benchmarks` | `./bin/profiler-hub_benchmarks` |
| Output | `sibling_writer_benchmark_2026-12-10.txt` (workspace root) | `crtp_develop_writer_benchmark_2026-12-10.txt` (workspace root) |

The comparison uses the time and, where the benchmark reports a file, the file size. The smaller value is the better one. A saving under 10% is Slightly better. A saving of 10% or more is Better. Equal printed values are Same. The last column is the exact difference in rate, siblings against CRTP: a plus sign means the sibling writer is faster, a minus sign means it is slower. Registration has no file, so it has the time column only. A short case (10 000 records, or a few dozen milliseconds) moves more than a case of one million records. The rate is items divided by CPU time, and the time columns are wall time, so a short case can show a different order in the two.

### Registration

| Call | Records | Siblings time | Siblings rate | CRTP time | CRTP rate | Time comparison | Rate diff |
|---|---|---|---|---|---|---|---|
| Threads | 10 000 | 0.038 s | 444k/s | 0.047 s | 440k/s | Better siblings | +1.0% |
| Threads | 100 000 | 0.241 s | 462k/s | 0.266 s | 428k/s | Slightly better siblings | +8.0% |
| Kernel symbols | 10 000 | 0.040 s | 386k/s | 0.048 s | 386k/s | Better siblings | +0.2% |
| Kernel symbols | 100 000 | 0.283 s | 390k/s | 0.293 s | 387k/s | Slightly better siblings | +0.7% |
| Counters | 10 000 | 0.082 s | 151k/s | 0.080 s | 153k/s | Slightly better CRTP | -1.7% |
| Counters | 100 000 | 0.742 s | 139k/s | 0.740 s | 142k/s | Slightly better CRTP | -1.8% |

### Full schema registration

Threads and kernel symbols registered together.

| Threads | Kernels | Siblings time | Siblings rate | CRTP time | CRTP rate | Time comparison | Rate diff |
|---|---|---|---|---|---|---|---|
| 12 | 100 | 0.018 s | 85k/s | 0.015 s | 133k/s | Better CRTP | -35.8% |
| 64 | 1 000 | 0.020 s | 282k/s | 0.018 s | 327k/s | Better CRTP | -13.9% |
| 256 | 10 000 | 0.044 s | 368k/s | 0.042 s | 378k/s | Slightly better CRTP | -2.7% |

The 12-thread case lasts about 15 ms, so that one gap is a short run.

### Region

| Records | Siblings time | Siblings rate | Siblings file | CRTP time | CRTP rate | CRTP file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.041 s | 381k/s | 420 KB | 0.040 s | 379k/s | 400 KB | Slightly better CRTP | Slightly better CRTP | +0.6% |
| 100 000 | 0.295 s | 384k/s | 2.91 MB | 0.297 s | 380k/s | 2.89 MB | Slightly better siblings | Slightly better CRTP | +0.9% |
| 1 000 000 | 2.68 s | 379k/s | 28.08 MB | 2.68 s | 378k/s | 28.06 MB | Same | Slightly better CRTP | +0.3% |

### Region with arguments

| Records | Siblings time | Siblings rate | Siblings file | CRTP time | CRTP rate | CRTP file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.127 s | 97k/s | 1.59 MB | 0.129 s | 95k/s | 1.57 MB | Slightly better siblings | Slightly better CRTP | +2.5% |
| 100 000 | 1.07 s | 97k/s | 15.41 MB | 1.05 s | 98k/s | 15.39 MB | Slightly better CRTP | Slightly better CRTP | -1.5% |
| 1 000 000 | 10.8 s | 93k/s | 155.94 MB | 10.6 s | 95k/s | 155.92 MB | Slightly better CRTP | Slightly better CRTP | -1.4% |

### Counter reading

| Records | Siblings time | Siblings rate | Siblings file | CRTP time | CRTP rate | CRTP file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.042 s | 373k/s | 380 KB | 0.040 s | 393k/s | 320 KB | Slightly better CRTP | Better CRTP | -5.2% |
| 100 000 | 0.297 s | 379k/s | 2.38 MB | 0.288 s | 392k/s | 1.97 MB | Slightly better CRTP | Better CRTP | -3.3% |
| 1 000 000 | 2.71 s | 375k/s | 23.11 MB | 2.57 s | 394k/s | 19.24 MB | Slightly better CRTP | Better CRTP | -5.0% |

The sibling file is larger at every size. API v1 writes schema 3.0.4, and each reading stores the location columns (`xcc`, `shader_engine`, `instance`). The writer on develop writes the earlier schema, which has no location columns.

### Kernel dispatch

| Records | Siblings time | Siblings rate | Siblings file | CRTP time | CRTP rate | CRTP file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.046 s | 315k/s | 664 KB | 0.045 s | 323k/s | 620 KB | Slightly better CRTP | Slightly better CRTP | -2.3% |
| 100 000 | 0.351 s | 316k/s | 5.31 MB | 0.340 s | 327k/s | 5.09 MB | Slightly better CRTP | Slightly better CRTP | -3.4% |
| 1 000 000 | 3.23 s | 314k/s | 52.30 MB | 3.15 s | 322k/s | 50.28 MB | Slightly better CRTP | Slightly better CRTP | -2.5% |

### Memory copy

| Records | Siblings time | Siblings rate | Siblings file | CRTP time | CRTP rate | CRTP file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.046 s | 329k/s | 640 KB | 0.044 s | 336k/s | 600 KB | Slightly better CRTP | Slightly better CRTP | -1.9% |
| 100 000 | 0.339 s | 327k/s | 5.03 MB | 0.332 s | 334k/s | 4.83 MB | Slightly better CRTP | Slightly better CRTP | -2.1% |
| 1 000 000 | 3.08 s | 329k/s | 49.99 MB | 3.05 s | 332k/s | 48.13 MB | Slightly better CRTP | Slightly better CRTP | -1.0% |

### Memory allocation

| Records | Siblings time | Siblings rate | Siblings file | CRTP time | CRTP rate | CRTP file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.088 s | 137k/s | 640 KB | 0.079 s | 154k/s | 620 KB | Better CRTP | Slightly better CRTP | -11.5% |
| 100 000 | 0.683 s | 154k/s | 5.03 MB | 0.693 s | 153k/s | 5.01 MB | Slightly better siblings | Slightly better CRTP | +0.6% |
| 1 000 000 | 6.50 s | 155k/s | 49.08 MB | 6.60 s | 152k/s | 49.06 MB | Slightly better siblings | Slightly better CRTP | +1.5% |

### Mixed trace

700k regions, 200k kernel dispatches, 50k memory copies and 50k memory allocations, scaled down for the smaller counts.

| Records | Siblings time | Siblings rate | Siblings file | CRTP time | CRTP rate | CRTP file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.044 s | 338k/s | 496 KB | 0.044 s | 338k/s | 472 KB | Same | Slightly better CRTP | +0.2% |
| 100 000 | 0.326 s | 342k/s | 3.54 MB | 0.315 s | 344k/s | 3.47 MB | Slightly better CRTP | Slightly better CRTP | -0.6% |
| 1 000 000 | 2.97 s | 341k/s | 34.94 MB | 2.98 s | 340k/s | 34.42 MB | Slightly better siblings | Slightly better CRTP | +0.3% |

### One writer, several threads

The events are split across the threads. The rate is events per second.

| Events | Threads | Siblings time | Siblings rate | Siblings file | CRTP time | CRTP rate | CRTP file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 1 | 0.047 s | 213k/s | 0.40 MB | 0.047 s | 213k/s | 0.38 MB | Same | Slightly better CRTP | +0.0% |
| 10 000 | 2 | 0.107 s | 93k/s | 0.80 MB | 0.096 s | 104k/s | 0.77 MB | Better CRTP | Slightly better CRTP | -10.3% |
| 10 000 | 4 | 0.166 s | 60k/s | 1.61 MB | 0.165 s | 61k/s | 1.53 MB | Slightly better CRTP | Slightly better CRTP | -0.6% |
| 10 000 | 8 | 0.328 s | 30k/s | 3.22 MB | 0.341 s | 29k/s | 3.06 MB | Slightly better siblings | Slightly better CRTP | +4.0% |
| 100 000 | 1 | 0.293 s | 341k/s | 2.82 MB | 0.302 s | 331k/s | 2.80 MB | Slightly better siblings | Slightly better CRTP | +3.1% |
| 100 000 | 2 | 0.723 s | 138k/s | 5.64 MB | 0.724 s | 138k/s | 5.60 MB | Slightly better siblings | Slightly better CRTP | +0.1% |
| 100 000 | 4 | 1.41 s | 71k/s | 11.28 MB | 1.42 s | 70k/s | 11.20 MB | Slightly better siblings | Slightly better CRTP | +1.1% |
| 100 000 | 8 | 3.14 s | 32k/s | 22.56 MB | 3.16 s | 32k/s | 22.41 MB | Slightly better siblings | Slightly better CRTP | +0.7% |
| 1 000 000 | 1 | 2.65 s | 378k/s | 27.03 MB | 2.71 s | 369k/s | 27.00 MB | Slightly better siblings | Slightly better CRTP | +2.4% |
| 1 000 000 | 2 | 6.88 s | 145k/s | 54.05 MB | 7.06 s | 142k/s | 54.01 MB | Slightly better siblings | Slightly better CRTP | +2.6% |
| 1 000 000 | 4 | 13.7 s | 73k/s | 108.11 MB | 13.6 s | 74k/s | 108.02 MB | Slightly better CRTP | Slightly better CRTP | -1.4% |
| 1 000 000 | 8 | 31.2 s | 32k/s | 216.22 MB | 31.4 s | 32k/s | 216.03 MB | Slightly better siblings | Slightly better CRTP | +0.8% |

### Summary

The two writers write at the same speed within the noise of one run. Three calls are slower on the sibling writer by a small, steady amount: counter reading (-3.3% to -5.2%), kernel dispatch (-2.3% to -3.4%) and memory copy (-1.0% to -2.1%). An earlier run of the sibling writer on the same machine shows the same direction for these three. The large gaps in the table (full schema registration with 12 threads, memory allocation with 10 000 records, two threads with 10 000 events) are cases of a few milliseconds, and they changed sign or shrank between runs. The cause of the small, steady gaps has not been measured.

Over all 42 cases the rate differs by -1.9% on average (median -0.3%). The cases of one million records differ by -0.3% on average.

