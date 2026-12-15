# Using the writer API

The error a user gets for each mistake with API v1 and API v2. The plain usage of both
versions is in `examples/writer/usage.cpp`.

| Folder or file | What it shows |
| --- | --- |
| `../../../examples/writer/usage.cpp` | Plain usage of API v1 and API v2, without tests |
| `errors_run_time_test.cpp` | The exception of each wrong call |
| `compile_errors/` | Code that does not compile, and the compiler message |

Run them with `ctest -L users`.

## The version of a writer

The user picks the version with the header and the storage:

```cpp
#include "profiler-hub/rocpd/writer_v1.hpp"   // or writer_v2.hpp
using namespace rocprofiler::profiler_hub::rocpd;

// API v1, schema 3.0.4
writer_t writer{ std::make_unique<storage_t>(path, uuid, api_version::v1) };

// API v2, schema 3.1.1
writer_t<api_version::v2> writer{
    std::make_unique<storage_t>(path, uuid, api_version::v2) };
```

API v1 and API v2 share the records that did not change. The records that changed
(`region_data_t`, `pmc_info_unique_id_t`, `kernel_dispatch_data_t`, ...) have one struct
per version. A struct of the other version is a compile error.

## Errors at compile time

Each case is a snippet in `compile_errors/`. The test compiles the snippet alone and
checks the compiler message (`// error:` lines of the snippet).

| Case | Snippet | Message of the compiler |
| --- | --- | --- |
| Every call written with the right struct | `00_control_every_call_compiles` | none |
| A struct of API v2 given to the writer of API v1 | `01_v2_struct_on_a_v1_writer` (disabled, see below) | use of deleted function, `[with T = ...v2::region_data_t]` |
| A struct of API v1 given to the writer of API v2 | `02_v1_struct_on_a_v2_writer` (disabled, see below) | use of deleted function, `[with T = ...v1::region_data_t]` |
| The program asks for a version and does not include its header | `03_header_of_the_version_is_not_included` | incomplete type `writer_t<api_version::v2>` |
| A field of API v2 set on a struct of API v1 (`parent_event_id`) | `04_a_field_of_v2_on_a_v1_struct` | no member named `parent_event_id` |
| A field of API v1 set on a struct of API v2 (`xcc` of a reading) | `05_a_field_of_v1_on_a_v2_struct` | no member named `xcc` |
| A record that only API v2 has, used with API v1 (`blob_schema_info_t`) | `06_a_record_that_only_v2_has` | not a member of `api::v1` |
| A call that only API v2 has, used with the writer of API v1 (`register_blob_schema_info`) | `07_a_call_that_only_v2_has` | no member named `register_blob_schema_info` |
| A path and a uuid instead of a storage | `08_a_path_instead_of_a_storage` | no matching constructor, deduction failed |
| A copy of a writer | `09_a_writer_is_not_copied` | use of deleted function (copy constructor) |

The deleted overloads in `writer_v1.hpp` and `writer_v2.hpp` are commented out. A struct
of the other version is still a compile error, and the message is now `cannot convert
... to const ...::region_data_t&`. The snippets `01` and `02` expect the old message
(`deleted`), so `CMakeLists.txt` does not run them.

## Errors at run time

The compiler cannot see these. The data, the path or the order of the calls is wrong.
Tests are in `errors_run_time_test.cpp`. Cases of both versions are the same, unless the
table says otherwise.

### Making the writer

| Case | Exception | Message has |
| --- | --- | --- |
| The path is a file that is not a database | `std::runtime_error` | `file is not a database` |
| The path is a directory | `std::runtime_error` | `unable to open database file` |
| The uuid has a hyphen (it is part of the table names) | `std::runtime_error` | `syntax error` |
| A storage made for the other version | `std::invalid_argument` | `writes schema 3.0.4, got schema 3.1.1` (and the reverse) |
| A null storage | `std::invalid_argument` | `Provided pointer to a non-existing storage!` |
| The path is a trace of an earlier writer | no error | the trace is opened again |

### Registering the context

| Case | Exception | Message has |
| --- | --- | --- |
| A process of a node that is not registered | `std::runtime_error` | `Node not registered` |
| A thread of a process that is not registered | `std::runtime_error` | `Process not registered` |
| A node with the hash of another node | `std::runtime_error` | `UNIQUE constraint failed` |
| A node without a `machine_id` | `std::runtime_error` | `NOT NULL constraint failed` |
| An agent of a type that is not CPU, GPU or NIC | `std::invalid_argument` | `Invalid agent type` |
| A track of a thread that is not registered | `std::runtime_error` | `Thread not registered` |
| A code object of an agent that is not registered | `std::runtime_error` | `Agent not registered` |
| A kernel symbol of a code object that is not registered | `std::runtime_error` | `Code object not registered` |
| An empty string | `std::runtime_error` | `Trying to register empty string` |

### Registering a counter

| Case | Exception | Message has |
| --- | --- | --- |
| An unknown target arch | `std::invalid_argument` | `Invalid PMC target_arch` |
| An agent that is not registered | `std::runtime_error` | `Agent not registered` |
| No symbol | `std::runtime_error` | `NOT NULL constraint failed` |
| An unknown value type | `std::runtime_error` | `CHECK constraint failed` |

### Inserting a region and a reading

| Case | Exception | Message has |
| --- | --- | --- |
| A region without a name | `std::runtime_error` | `Primary key not found` |
| A region of a thread that is not registered | `std::runtime_error` | `Thread not registered` |
| An environment without a node | `std::runtime_error` | `Node not registered` |
| Arguments without an event | `std::runtime_error` | `Writing args require providing event data` |
| An argument without a type or a name | `std::runtime_error` | `Type or name is empty` |
| An event on a track that is not registered | `std::runtime_error` | `Track not registered` |
| A reading of a counter that is not registered | `std::runtime_error` | `PMC Info not registered` |

### API v1 only

| Case | Exception | Message has |
| --- | --- | --- |
| A kernel dispatch on a queue that is not registered | `std::runtime_error` | `Queue not registered` |
| A memory copy without a name | `std::runtime_error` | `Primary key not found` |
| A memory allocation of an unknown type | `std::runtime_error` | `Invalid type value` |
| A HIP event without a name | `std::runtime_error` | `HIP event data requires a non-empty name` |

### API v2 only

| Case | Exception | Message has |
| --- | --- | --- |
| A parent event that is not inserted yet | `std::runtime_error` | `0 events so far` |
| An event as its own parent | `std::runtime_error` | `is not an inserted event` |
| A reading of a counter with a location, without an event | `std::runtime_error` | `SPM PMC event data requires event data` |
| A reading of a counter at another location than the registered one | `std::runtime_error` | `PMC Info not registered` |
| A kernel dispatch on a queue that is not registered | `std::runtime_error` | `Queue not registered` |
| A blob of a layout that is not registered | `std::runtime_error` | `Blob schema not registered` |
| A blob field of a layout that is not registered | `std::runtime_error` | `Blob schema not registered` |
| A blob layout with a byte order that is not little or big | `std::invalid_argument` | `Invalid blob schema byte_order` |

## Calls that are not an error today

| Case | What happens | Requirement |
| --- | --- | --- |
| An insert or a register call after `flush_in_memory_data_to_disk()` | Accepted, the record never reaches the file | R6 |
| A writer destroyed without a flush | No file, no exception | R6 |
