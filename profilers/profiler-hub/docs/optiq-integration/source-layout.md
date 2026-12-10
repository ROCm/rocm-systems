# Profiler Hub Source Layout

This document lists every profiler-hub source file and what it is for. Paths
are relative to `profilers/profiler-hub/`. See
[reader-architecture.md](reader-architecture.md) for how the files work
together.

Each file has one role, the side it mainly serves:

| Role | Meaning |
|---|---|
| Reader | Reads a trace through the C or C++ reader API. |
| Writer | Writes a trace through `writer_t`. |
| Shared | Used by both, or by the C interface as a whole. |
| Cache | Keeps timeline or catalog data in memory or on disk. |
| Trim | Writes a time-window copy of a trace. |
| Build | CMake and code generation. |

## Directory tree

```text
profiler-hub/
  CMakeLists.txt
  include/
    c/                 public C API (reader, types, trim)
    cpp/               public C++ API (reader, writer, storage, types)
  source/
    *.cpp, *.hpp       context, C API, caches, catalog, queries, trim, writer core
    common/            connections, pools, threads, logging, helpers
    data_storage/      SQLite backend, schema-3 statements, schema SQL template
    formats/           format registry
      rocpd_v2/        legacy rocpd (.rpd, schema 2) reader and trim rules
      rocpd_v3/        rocpd schema 3 reader, histogram, tables, trim rules
    queries/           fluent SQL builders
    writers/           version writers and table writers of every API version
  tests/
    unit/              Google Test unit tests
    benchmarks/        writer benchmarks
    find_package/      installed-package smoke consumer
  docs/                architecture documents and graphs
```

## Root

| File | Role | Purpose |
|---|---|---|
| `CMakeLists.txt` | Build | Configures the C++20 project, the object library, the schema options, the per-format switches `PROFILER_HUB_ENABLE_ROCPD_V2` / `_V3`, and install rules. |

## include/c

| File | Role | Purpose |
|---|---|---|
| `profiler_hub.h` | Reader | Public C reader API: probe a trace, open a context, query tracks, events, samples, details, tables, summaries, and text. |
| `profiler_hub_trim.h` | Trim | `ph_trim_trace`, which writes a time-window copy of an opened trace. |
| `profiler_hub_types.h` | Shared | C result codes, opaque handles, track categories, events, filters, and histogram structs. |

## include/cpp

| File | Role | Purpose |
|---|---|---|
| `CMakeLists.txt` | Build | Lists the public C++ headers exported by the library. |
| `reader.hpp` | Reader | `reader_t` and `probe_file`: catalog, timeline, detail, table, and summary queries. |
| `reader_types.hpp` | Reader | Reader enums and structs for events, filters, tracks, histograms, probe results, and `trace_format_t`. |
| `shared_types.hpp` | Shared | Call-stack, program-counter, and source-line types used by the writer and the reader. |
| `storage.hpp` | Shared | `storage_t`, which owns one SQLite trace path and UUID for a writer or reader. Also `api_storage_t<V>`, a storage whose type names the API version, and `make_writer(storage)`, which creates the writer of that version. |
| `trimmer.hpp` | Trim | C++ include that re-exports the C trim API. |
| `version.hpp` | Shared | `version_t`, plus `api_version`, the `api_v1` and `api_v2` tags, the `writer_t` declaration, and `schema_version_of`. |
| `writer/api_common.hpp` | Writer | Structs that are the same in every API version: ids, info records, `event_data_t`, `region_data_t`, `memory_copy_data_t`. |
| `writer/api_v1.hpp` | Writer | Structs of API v1 only. |
| `writer/writer_v1.hpp` | Writer | Clients include this for API v1. `writer_t<api_version::v1>`, which takes the structs of `api_v1.hpp`. |
| `writer/api_v2.hpp` | Writer | Structs of API v2 only. |
| `writer/writer_v2.hpp` | Writer | Clients include this for API v2. `writer_t<api_version::v2>`, which takes the structs of `api_v2.hpp`. |
| `writer/writer_base.hpp` | Writer | `writer_base`, the writer operations that are the same in every API version. |

## source: context and C API

| File | Role | Purpose |
|---|---|---|
| `profiler_hub_c_api.cpp` | Shared | Every C function. Checks arguments, runs work now or on a future, catches exceptions, and calls `ph_ctx`. |
| `ph_ctx.hpp`, `ph_ctx.cpp` | Reader | The opaque context. Loads one or more traces, builds the published track list and global ids, owns caches and result buffers, and serves every query. |
| `ph_future.hpp`, `ph_future.cpp` | Shared | The opaque `ph_future`: progress, cancel, and completion for one operation. |
| `pending_futures.hpp`, `pending_futures.cpp` | Reader | Futures that were submitted but not finished. Cancels them when the context is destroyed. |

## source: format-neutral reader

| File | Role | Purpose |
|---|---|---|
| `reader.cpp` | Reader | `reader_t` methods. Forwards each query to the format-specific implementation. Holds the catalog getters and default empty results. |
| `reader_impl.hpp` | Reader | `reader_t::impl`, the abstract per-format backend: catalog build, timeline, details, correlation, tables, summaries, and histograms. |
| `reader_catalog.hpp`, `reader_catalog.cpp` | Reader | The shared in-memory catalog of strings, info rows, tracks, and lookup maps, and its schema-3 builders. |
| `populate_reader_catalog.hpp`, `populate_reader_catalog.cpp` | Reader | Fills one catalog in parallel across the pool's connections. |
| `file_probe.cpp`, `file_probe_failure.hpp` | Reader | Detects a rocpd SQLite file and reads its schema family and version without loading it. The exception carries a failed probe result. |
| `event_query.hpp`, `event_query.cpp` | Reader | The resolved table query (time window, tracks, string and kernel-symbol ids) and case-insensitive term matching. |
| `event_partitions.hpp`, `event_partitions.cpp` | Reader | Splits an event id span into ranges for parallel reads and merges the results by start time. |
| `depth_tracker.hpp` | Reader | Gives each event the lowest free nesting level as events are added in start order. |
| `histogram_grid.hpp` | Reader | Histogram bucket bounds and per-track overlap counts. Shared by the formats and the timeline cache. |
| `track_window.hpp` | Reader | Turns a C time window into a reader filter. |
| `track_read_options.hpp` | Reader | Event-count threshold and part count for parallel whole-track reads. |
| `track_row_reader.hpp` | Reader | Track reads on one leased connection, returned on destruction. |
| `connection_source.hpp` | Reader | Interface that leases a `track_row_reader` from a connection. |
| `pooled_connection_source.hpp`, `pooled_connection_source.cpp` | Reader | `connection_source` that borrows readers from a `connection_pool`. |

## source: caches

| File | Role | Purpose |
|---|---|---|
| `cache_directory.hpp`, `cache_directory.cpp` | Cache | Names the per-trace cache folder: `<date>_<format>_<version>_<name>_<size>`. |
| `cached_track_reader.hpp`, `cached_track_reader.cpp` | Cache | In-memory per-track cache of sorted events, nesting depth, and samples. Uses the timeline files when they are attached. |
| `track_file_store.hpp`, `track_file_store.cpp` | Cache | The `timeline/` folder: per-track event, sample, and depth-index files, strings, and the stored histogram. |
| `catalog_aggregate_store.hpp`, `catalog_aggregate_store.cpp` | Cache | The `catalog/` folder: schema-2 aggregates (PHC1) and schema-3 derived tracks (PHD1). |

## source: trim

| File | Role | Purpose |
|---|---|---|
| `trace_trim.hpp`, `trace_trim.cpp` | Trim | Copies tables, views, and indexes into a new database, keeping only rows the trim rules allow. |
| `trim_schema.hpp` | Trim | Interface for per-table trim SQL and the copy-phase order. |

## source: storage and writer core

| File | Role | Purpose |
|---|---|---|
| `storage.cpp`, `storage_impl.hpp`, `storage_impl.cpp` | Shared | `storage_t`: path, UUID, lazy database creation, and the cached schema version. |
| `version_parser.hpp` | Shared | Parses `major[.minor[.patch]]` text into `version_t`. |
| `json_serializers.hpp`, `json_serializers.cpp` | Shared | Converts call stacks and source context to and from JSON text. |
| `CMakeLists.txt` | Build | Adds the library sources, including the optional rocpd v2 and v3 readers. |

## source/common

| File | Role | Purpose |
|---|---|---|
| `connection.hpp`, `connection.cpp` | Reader | One reader connection: a `reader_t` built for the probed format. |
| `connection_pool.hpp`, `connection_pool.cpp` | Reader | Blocking pool of reader connections that share one catalog. |
| `helper_group.hpp` | Reader | Submits helper tasks and waits for them without deadlocking the same pool. |
| `natural_merge_sort.hpp` | Reader | Stable merge of already-sorted runs, used to join event partitions. |
| `thread_pool.hpp`, `thread_pool.cpp` | Shared | Fixed worker pool with a FIFO of cancellable tasks. |
| `debug.hpp`, `logger.hpp` | Shared | `LOG_*` macros (compiled out unless logging is on) and the spdlog singleton. |
| `directory.hpp` | Shared | Parent-directory, existence, and create-directory helpers. |
| `traits.hpp` | Shared | Compile-time traits for optionals, maps, string literals, and SQLite bind types. |
| `string_conversions.hpp` | Writer | Key and string helpers for writer entity validation. |
| `types.hpp` | Writer | Owning copies of writer ids used inside the entity registry. |

## source/data_storage

| File | Role | Purpose |
|---|---|---|
| `schema_version.hpp` | Shared | Reads rocpd metadata version tags into a schema version. |
| `schema/rocpd_schema.in` | Build | CMake template that turns one schema SQL fragment into a constexpr string. |
| `schema_v3/read_statements.hpp` | Reader | Schema-3 SELECT result structs, prepared read statements, and the indexes the reads rely on. |
| `backends/database_backend.hpp` | Shared | SQLite engine templated on a C API policy: open, execute, bind, flush. |
| `backends/sqlite_api_policy.hpp` | Shared | Production policy that calls the sqlite3 C API. |
| `backends/sqlite_backend.hpp`, `backends/sqlite_backend.cpp` | Shared | The production backend alias and its explicit instantiation. |
| `backends/sqlite_backend_impl.hpp` | Shared | Opens the database, applies schema SQL, and runs statements. |
| `CMakeLists.txt` | Build | Adds the backend source to the object library. |

## source/formats

| File | Role | Purpose |
|---|---|---|
| `trace_formats.hpp`, `trace_formats.cpp` | Shared | The format registry. Maps a probed schema and major version to a reader factory and a trim-rule factory. Entries are compiled in by the format switches. |

### source/formats/rocpd_v2 (legacy .rpd)

| File | Role | Purpose |
|---|---|---|
| `rocpd_v2_reader.hpp` | Reader | `rocpd_v2_reader` and the row types for API calls and GPU operations. |
| `rocpd_v2_reader.cpp` | Reader | Timeline, details, correlation, call stack, samples, histogram, counts, and topology indexes over `rocpd_api`, `rocpd_op`, `rocpd_api_ops`, and `rocpd_monitor`. |
| `rocpd_v2_catalog.cpp` | Reader | Builds the catalog. Synthesizes the node, processes, threads, agents, and queues the schema does not store. Loads the catalog cache when it matches. |
| `rocpd_v2_table_events.cpp` | Reader | Paged table rows and the SQL name-duration summary. |
| `rocpd_v2_trim_schema.cpp` | Trim | Trim rules: overlapping API, operation, and monitor rows, then their links. |

### source/formats/rocpd_v3

| File | Role | Purpose |
|---|---|---|
| `rocpd_v3_reader.hpp`, `rocpd_v3_reader.cpp` | Reader | Catalog categories, timeline, details, correlation, call stack, and counts over GUID-suffixed tables. Loads the derived-track cache when it matches. |
| `rocpd_v3_histogram.cpp` | Reader | SQL that buckets region, kernel, memory, and HIP durations. |
| `rocpd_v3_table_events.cpp` | Reader | Paged table rows and the SQL name-duration summary. |
| `rocpd_v3_trim_schema.cpp` | Trim | Trim rules by table prefix: intervals, samples, events, and child rows. |

## source/queries

| File | Role | Purpose |
|---|---|---|
| `query_builder_base.hpp`, `query_builder_base.cpp` | Shared | Base class that appends keywords and text to the SQL string. |
| `query_common.hpp` | Shared | `sort_order` and `join_type` enums. |
| `select/select_query_builders.hpp`, `select/select_query_builders.cpp` | Reader | SELECT, FROM, JOIN, WHERE, GROUP BY, ORDER BY, and LIMIT clause builders, with clause order checked at compile time. |
| `select/table_select_query.hpp` | Reader | Entry point for a fluent SELECT. |
| `insert/insert_query_builders.hpp` | Writer | Parenthesized INSERT value lists, including optional NULLs. |
| `insert/table_insert_query.hpp` | Writer | Fluent `INSERT INTO table (columns) VALUES ...` builder. |
| `CMakeLists.txt` | Build | Builds the `profiler-hub_queries` static library. |

## source/writers

| File | Role | Purpose |
|---|---|---|
| `shared/writer_base.cpp` | Writer | `writer_base` methods, the records that are the same in every API version. Forward to the info writer of the engine. |
| `shared/writer_resources.hpp` | Writer | `writer_resources`: storage, context, info writer, flush. The version writers of every version derive from it. |
| `shared/info_writer.hpp` | Writer | Registers node, process, agent, thread, stream, queue, code-object, kernel-symbol and track rows, and strings. The same in every API version. |
| `shared/writer_context.hpp`, `shared/writer_context.cpp` | Writer | Shared backend, entity registry, key providers, validator, and UUID, and the factory that builds them from a storage. |
| `api_v1/version_writers.hpp` | Writer | `writers::v1::version_writers`: the statements, the event operations, and one writer per table. |
| `api_v1/common_insert_operations.hpp` | Writer | Schema-3 inserts for event, string, argument, and sample rows. |
| `api_v1/insert_statements.hpp` | Writer | Prepared INSERT statements for schema 3.0.4. API v2 derives from this class. |
| `api_v1/region_writer.hpp`, `api_v1/kernel_dispatch_writer.hpp`, `api_v1/memory_copy_writer.hpp`, `api_v1/memory_alloc_writer.hpp`, `api_v1/graph_launch_writer.hpp`, `api_v1/hip_event_writer.hpp`, `api_v1/pmc_event_writer.hpp` | Writer | Insert one event row of a table, with its event and sample rows. |
| `api_v1/pmc_info_writer.hpp` | Writer | Registers a schema-3 counter. |
| `api_v1/writer_v1.cpp` | Writer | `writer_t<api_version::v1>` methods. |
| `api_v2/version_writers.hpp` | Writer | `writers::v2::version_writers`: the API v2 statements, event operations, and the writers of the changed structs. |
| `api_v2/common_insert_operations.hpp` | Writer | Derives from the API v1 operations. Its event has `parent_event_id`. |
| `api_v2/insert_statements.hpp` | Writer | The statements of API v2 whose columns changed. Derives from the API v1 statements. |
| `api_v2/region_writer.hpp`, `api_v2/pmc_info_writer.hpp`, `api_v2/pmc_event_writer.hpp` | Writer | The API v2 writers for the changed structs: the event with `parent_event_id`, the counter with its location, and the reading without one. |
| `api_v2/writer_v2.cpp` | Writer | `writer_t<api_version::v2>` methods. |
| `shared/autoincrementer.hpp` | Writer | Atomic counter that hands out the next primary key. |
| `shared/primary_key_providers.hpp` | Writer | One autoincrementer per table the writer inserts into. |
| `shared/entity_registry.hpp` | Writer | Per-entity registries of nodes, processes, agents, strings, and other info rows. |
| `entity_utility.hpp` | Writer | Thread-safe set or map of registered entities and their primary keys. The query builders use it too, so it stays in `writers/`. |
| `shared/insert_validator.hpp`, `shared/insert_validator.cpp` | Writer | Rejects an insert that names an entity that was never registered. |

## tests

| Path | Purpose |
|---|---|
| `tests/unit/` | Google Test coverage of readers, the C API, SQL builders, pools, and the timeline cache. Built when `PROFILER_HUB_BUILD_TESTS` is on. |
| `tests/writer/` | Google Test coverage of the writer API v1 and v2: one test per schema, break and mandatory-value tests, and `users/` with usage examples and the errors of each wrong call. Built when `PROFILER_HUB_BUILD_TESTS` is on. |
| `tests/benchmarks/` | Google Benchmark timings of single-threaded and parallel writing. Built when `PROFILER_HUB_BUILD_BENCHMARKS` is on. |
| `tests/find_package/` | Standalone consumer that finds an installed profiler-hub and opens an in-memory `storage_t`. |

| Unit test | Covers |
|---|---|
| `c_api_test.cpp` | Context create, free, version, and track list. |
| `c_api_track_test.cpp` | Track events, time windows, and storage reuse. |
| `c_api_future_test.cpp` | Future create, attach, wait, and cancel. |
| `cached_track_reader_test.cpp` | In-memory whole-track cache, windows, and concurrent first reads. |
| `connection_pool_test.cpp` | Connection lease, release, blocking acquire, and the shared catalog. |
| `connection_source_test.cpp` | `with_reader` and pooled track-row readers. |
| `depth_tracker_test.cpp` | Nesting levels for sequential, nested, and abutting events. |
| `entity_utility_test.cpp` | Entity key lookup and missing-key errors. |
| `event_partitions_test.cpp` | Id-range planning and start-time merge. |
| `insert_query_builders_test.cpp` | INSERT value lists, including NULLs. |
| `json_serializer_test.cpp` | Call-stack and source-context JSON round trip. |
| `natural_merge_sort_test.cpp` | Stable merge of sorted runs. |
| `ph_ctx_test.cpp` | Context load of schema version, nodes, and tracks. |
| `populate_reader_catalog_test.cpp` | Parallel catalog fill against a standalone reader. |
| `reader_test.cpp` | Tracks, details, call stacks, and time range after a flush. |
| `reader_id_range_test.cpp` | Id-range visits match a full track query. |
| `sqlite_backend_impl_test.cpp` | Schema SQL and metadata version, UUID, and GUID substitution. |
| `table_insert_query_test.cpp`, `table_select_query_test.cpp` | Generated INSERT and SELECT SQL. |
| `thread_pool_test.cpp` | Task run, cancel, exceptions, and shutdown. |
| `track_file_store_test.cpp` | Timeline cache windows, including events that start before a checkpoint. |
| `track_window_test.cpp` | C window bounds to reader filters. |
| `trace_fixtures.hpp` | Temporary-trace and writer helpers shared by the tests. |
| `writer_test.cpp` | Register and insert round trip, validation errors, and flush. |

## Optiq integration files

These files are in the Optiq repository (`rocprofiler-visualizer`), not in
profiler-hub. They are the Optiq side of the paths in this branch.

| File | Purpose |
|---|---|
| `src/model/src/database/rocprofvis_db_profiler_hub.h`, `.cpp` | Optiq's `ProfilerHub` database class. Opens traces through the C API, converts tracks, slices, tables, flows, call stacks, and details into Optiq's data model, runs summaries, and deletes the cache folder on cleanup. |
| `src/model/src/database/rocprofvis_db_table_processor.h`, `.cpp` | Runs compound table queries. Detects the fixed kernel-summary GROUP and runs it as a SQL summary instead of loading rows. |
| `src/model/src/database/rocprofvis_db_systems.h` | Base `SystemDatabase`. Declares `SummarizeNameDurations` and `EventSummaryInSqlite` with defaults that keep the load-all path. |
| `src/model/src/database/rocprofvis_db_query_manager.h`, `.cpp` | Legacy SQLite databases. Wraps their table SQL in a `GROUP BY` for the summary. |
| `src/model/src/database/rocprofvis_db_trace_processor.h` | Chrome and Perfetto traces. Keeps summaries on the load-all path. |
| `src/model/src/database/rocprofvis_db_summary_cache.h`, `.cpp` | Reads and writes `summary.bin` in the trace cache folder. |
