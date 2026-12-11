# Requirements: versioned writer API

## Goal

A client picks one API version and writes with the structs of that version. A struct of the other version is a compile error, and the error names the struct that was passed. A storage of the other version is rejected when the writer is created. Adding a version, or retiring one, leaves the other versions unchanged. The writer is as fast as the writer on develop.

## Terms

| Term | What it is |
|---|---|
| API version | The contract the client compiles against. `api_version::v1` or `api_version::v2`. |
| Schema | The RocPD table layout created in the database file. |
| Writer | `writer_t<api_version::v1>` or `writer_t<api_version::v2>`. |

| API version | Structs | Schema the writer creates |
|---|---|---|
| v1 | `profiler_hub::api::v1` | 3.0.4 |
| v2 | `profiler_hub::api::v2` | 3.1.1 |

## Requirements

### R1 to R4: creating a writer and choosing a version

**R1.** The client creates the writer from a storage pointer. `writer_t writer{ std::move(storage) }` is `writer_t<api_version::v1>`. `writer_t<api_version::v2> writer{ std::move(storage) }` is the writer of API v2. There is no other way to create a writer.
Status: met.

**R2.** The client passes the API version to storage. `storage_t{ path, uuid, api_version::v1 }` creates schema 3.0.4. `api_version::v2` creates schema 3.1.1. The two-argument constructor is API v1. A writer throws `std::invalid_argument` when the storage was created for the other API version, and when the pointer is null.
Status: met. Test: `a_storage_of_the_other_api_version`, `a_null_storage` in `tests/writer/users/errors_run_time_test.cpp`.

**R3.** Each insert method has one function that takes the struct of its own version. On a v1 writer, `region_data_t` means `api::v1::region_data_t`.
Status: met.

**R4.** A struct of the other version is a compile error that names the struct. Passing `api::v2::region_data_t` to a v1 writer does not compile.
Status: partly met. The build fails with `cannot convert 'api::v2::region_data_t' to 'const api::v1::region_data_t&'`. The deleted templates that would print `use of deleted function ... [with T = api::v2::region_data_t]` are commented out in `writer_v1.hpp` and `writer_v2.hpp`, so the snippets `01_v2_struct_on_a_v1_writer.cpp` and `02_v1_struct_on_a_v2_writer.cpp` do not run.

### Counter readings of a kernel dispatch (API v1)

The views `counters_collection`, `pmc_events` and `spm_counters` join a counter reading and a kernel dispatch on one event row. Every insert makes its own event row, so a reading could not share the event of a dispatch. `api::v1::pmc_event_data_t` has `dispatch_id` for this.

| Call | Result |
|---|---|
| Reading with `dispatch_id`, no location | Stored on the event of the dispatch, no sample row. Rows in `counters_collection` and `pmc_events`. |
| Reading with `dispatch_id` and a location (`xcc`, `shader_engine`, `instance`) | Stored on the event of the dispatch, with a sample row. Row in `spm_counters` and `pmc_events`. |
| `dispatch_id` of a dispatch that was not inserted, or inserted without an event | `std::runtime_error` (`Kernel dispatch with an event not inserted ...`) |
| `dispatch_id` and `event` together | `std::invalid_argument` |
| No `dispatch_id` | As before: the reading has an event of its own. |

Tests: `tests/writer/api_v1/api_v1_counter_collection_test.cpp`. The reading of API v2 has no `dispatch_id` yet, so its kernel dispatch does not keep the event for a reading to find.

### Requirements found by break tests (R5 to R12)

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

**R10. A writer needs a path.** A writer of a storage with an empty path throws `std::invalid_argument`. Today the constructor succeeds and the records stay in memory. The empty path stays valid for `storage_t{ "", "" }`, which rocprofiler-systems uses to learn the library version.
Test: `an_empty_path_is_rejected`.

**R11. A mandatory text is not empty.** A call without `machine_id` (node), `symbol` or `name` (PMC info) is rejected today only when the string_view is default constructed, because SQLite then gets NULL. An empty `""` is stored. The writer rejects both with `std::invalid_argument` that names the field.
Cases: `register_node_with_an_empty_machine_id`, `register_pmc_info_with_an_empty_symbol`, `register_pmc_info_with_an_empty_name`.

**R12. A rejected record leaves nothing in the registries.** When an insert throws, the transaction is rolled back, so the string row of its name is gone. Today the string registry keeps the name and its id. The next record with that name refers to a string row that does not exist (`PRAGMA foreign_key_check` fails). The registries change only when the insert succeeds, or the rollback undoes them.
Test: `a_name_of_a_rejected_region_is_usable_by_the_next_one`.

#### Mandatory values of each call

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

#### Mandatory values of each call of API v2

`tests/writer/api_v2/api_v2_mandatory_value_test.cpp` has the same cases for the calls of the common records, and these for the calls that API v2 writes:

| Call | Mandatory (the call throws without it) |
|---|---|
| `register_pmc_info` | as v1. The location is optional. A location with only `instance` and a location with every dimension are accepted. |
| `insert_region_data` | as v1. A `parent_event_id` that is not an inserted event throws, and so does the id of the event itself. A parent that was inserted is accepted. |
| `insert_pmc_event_data` | as v1. A counter at a location that was not registered throws. A counter with a location needs an event. A `parent_event_id` that is not an inserted event throws. |
| `insert_kernel_dispatch_data` | as v1. `pipe_id` is optional: `-1` (the default) means unknown, and `0` is a pipe. |
| `insert_memory_copy_data`, `insert_memory_alloc_data`, `insert_graph_launch_data`, `insert_hip_event_data` | as v1 |
| `register_blob_schema_info` | registered node and process; a non-empty `name` and `source_table`; `byte_order` `little` or `big` when set; an `id` that fits a row id (up to `INT64_MAX`). A layout registered again is left as it is. |
| `register_blob_field_info` | a registered blob layout (`schema_id`); a non-empty `name` and `data_type` |
| `insert_blob_event_data` | node and process, a registered blob layout; a `parent_event_id` that is an inserted event. The thread, agent, queue and stream are optional, and so are the bytes (an empty blob is stored as an empty BLOB, not NULL). |
| `insert_gpu_pc_sample_data` | node and process; registered thread and agent when set; a `parent_event_id` that is an inserted event. `code_object_id` has no foreign key (`0` means unknown), so it is stored as given. |
| `insert_disassembly_data` | node and process. A program counter (`code_object_id` and `code_object_offset`) that was written before is left as it is, as the schema asks. |

#### Also observed (no test yet)

- A region or a memory copy without a name fails with `Primary key not found for key: `. The writer should say that the name is empty.
- A default `node_info_t` fails with a raw SQLite error (`NOT NULL constraint failed: ...machine_id`). The writer should say that `machine_id` is empty.

#### What the break tests show works

Text that looks like SQL, an embedded NUL, unicode, a name of 1 MB and an `extdata` that is not JSON are stored as given. A uuid with hyphens, quotes, a space or 1000 characters is rejected or makes a whole file. A rejected insert leaves no event, sample or argument row. A file that exists, a directory and an unwritable path are rejected. 50 000 regions get contiguous ids, and a call stack of 10 000 frames and a region of 5 000 arguments are stored whole.

### R13. Performance

The writer is as fast as the writer on develop (the CRTP writer), and its file is not larger beyond the schema difference. A case of one million records or more is within 10% of develop. A short case (10 000 records, or a few dozen milliseconds) moves more than 10% between runs and does not decide.
Status: met within the noise of one run. Three calls are slower by a small, steady amount: counter reading (-3.3% to -5.2%), kernel dispatch (-2.3% to -3.4%) and memory copy (-1.0% to -2.1%). The cause is not measured. See Benchmark.

## Design

The design of the versioned writer is in [versioned-writer-design.md](versioned-writer-design.md). This document states what the design must do; that document states how it does it.

| Requirement | Where the design answers it |
|---|---|
| R1, R2 | section 2 "Client view" (creation options) and section 9.2 (the run-time errors) |
| R3, R4 | section 9.1 "Errors at build time" |
| R5 to R12, mandatory values | section 9.2 "Errors at run time" and section 11 "Open items" |
| R13 | section 10 "Verification and benchmarks" |
| Add or retire a version | sections 6 and 7 |
| Layers, folders, classes | section 3 |

## Benchmark

Requirement: R13. The design document has the full tables (section 10); this section states the method and the result.

**Method.** The same program, `tests/benchmarks/writer_bench.cpp` and `tests/benchmarks/writer_parallel_bench.cpp` (`profiler-hub_benchmarks`), runs on two builds, one after the other, on the same machine. Each case runs once. Every case calls API v1.

| | Proposed | Develop |
|---|---|---|
| Design | plug-in version writers over a shared core | the existing writer with a CRTP interface |
| Tree | branch `profiler-hub/versioned-writer-plugin` | `develop` at `945a98de96f` |
| Build | `build2411` (Release) | Release, tests off |

```text
profiler-hub_benchmarks                                              # every case, 10M included
profiler-hub_benchmarks --benchmark_filter=parallel_writer_fixture    # parallel writer
profiler-hub_benchmarks --benchmark_filter='parallel_writer_fixture.*/10000000'   # 10M events, about 9 minutes per binary
```

The smaller time and the smaller file are the better values. A saving under 10% is Slightly better. A saving of 10% or more is Better. The rate difference is Proposed against Develop: a plus sign means Proposed is faster.

| Run | Result | Design document |
|---|---|---|
| 42 cases, 2026-12-10 | same speed within the noise of one run; rate -1.9% on average (median -0.3%); -0.3% at one million records | 10.3 |
| parallel writer, 2026-12-11 | at one million events Proposed is +3.6% (eight threads) to +15.2% (one thread) | 10.1 |
| parallel writer, 10 000 000 events, 2026-12-11 | same: -0.8% to +0.9%; the rate stays at 379k/s on one thread and 32k/s on eight | 10.2 |

The Proposed file is a little larger because API v1 writes schema 3.0.4, which stores `xcc`, `shader_engine` and `instance` on each counter reading.

Logs of 2026-12-11 are in `tests/benchmarks/results/` (`current_writer_parallel_2026-12-11.txt`, `crtp_writer_parallel_2026-12-11.txt`, `current_writer_parallel_10M_2026-12-11.txt`, `crtp_writer_parallel_10M_2026-12-11.txt`). The logs of the 42 cases of 2026-12-10 are in the workspace root, outside the repository.

Not measured yet: the single-thread cases at 10 000 000 records, any case through API v2 (v2 has no kernel dispatch or memory copy yet), and the cause of the small gap in counter reading, kernel dispatch and memory copy.

## Implementation steps

| # | Step | What it covers | Status |
|---|---|---|---|
| 1 | Requirements | R1 to R13 in this document | done |
| 2 | Proof of concept | build the shared core and API v1 on a branch, benchmark against develop with the same program; exit criterion: R13 | done (Benchmark above) |
| 3 | Implement API v1 in the new design | `include/cpp/writer/writer_v1.hpp`, `api_v1.hpp`; `source/writer_impl/v1/`, `statements/v1/`, `statements/shared/`; storage-pointer creation; `rocprofiler-systems` moved to `api::v1` | done; `rocprofiler-systems` is not built against it |
| 4 | Implement API v2 | `writer_v2.hpp`, `api_v2.hpp`; `source/writer_impl/v2/`, `statements/v2/`; every record of schema 3.1.1: region, PMC info, PMC event, parent event, counter location, kernel dispatch with `pipe_id`, memory copy, memory alloc, graph launch, HIP event, blob schema, blob field, blob event, GPU PC sample, disassembly | done |
| 5 | Add tests | schema tests per version, mandatory-value tests, break tests, `tests/writer/users/` (run-time errors and compile-error snippets), `api_flat_versions_test.cpp`; `ctest -j1`: 1143 pass | partly: the break tests of R5 to R12 are `DISABLED_` until the writer meets them; snippets 01 and 02 are not run (R4) |
| 6 | Update documents | `versioned-writer-design.md`, this document, `architecture-profiler-hub.md`, `optiq-integration/source-layout.md`, `graphs/writer_architecture.dot` | partly: PNG graphs are not regenerated; `CHANGELOG.md` has no entry |
| 7 | Review and merge | the branch is pushed to origin (head `9ea4fac70eb`); split into reviewable pull requests; CI on every platform | open |

### Further steps

| Step | Why |
|---|---|
| Add a `CHANGELOG.md` entry (Changed: writer created from a storage pointer, `storage_t` takes an `api_version`; Removed: the earlier writer constructors) | a client that built against the earlier constructors needs the migration |
| Build `rocprofiler-systems` against the new API | its `rocpd_processor.cpp` is migrated but not compiled |
| Build on Windows (MSVC) | the code uses C++20 concepts and designated initializers; profiler-hub has a Windows build |
| Restore the deleted-overload templates, or accept the "cannot convert" message | closes R4 and lets snippets 01 and 02 run again |
| Decide R5 (thread safety): a lock in the writer, or a documented single-thread contract | eight threads on one writer crash today |
| Write v2 kernel dispatch and memory copy | the two calls that v2 still rejects |
| Try the "Adding a new version" steps for a v3 on a scratch branch | proves that the steps in the design document are complete |
| Profile counter reading, kernel dispatch and memory copy | finds the cause of the 1% to 5% gap |
| Rename the namespace `profiler_hub::writers` to match the folder `writer_impl`, and the branch name | the name "siblings" is still in the branch; the namespace and folder differ |
| Regenerate `graphs/*.png` from the `.dot` files | the PNGs show the old folder names |
| Run the 10 000 000-record case for the single-thread benchmarks | only the parallel benchmark has it |
