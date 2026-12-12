# Versioned writer API: plug-in version design

This document describes how profiler-hub writes rocpd files in more than one schema
version. A client selects the version with the storage it creates and the writer type
it names. A struct of another version fails at compile time. A storage of another
version throws `std::invalid_argument` when the writer is created. A new version is a
new directory that leaves the others unchanged.

Contents:

1. Problem and goals
2. Client view
3. Layered design
4. What is shared and what is per version
5. Design patterns
6. Adding a new version
7. Retiring a version
8. Cross-version insertion
9. Compile-time and run-time safety
10. Verification and benchmarks
11. Open items
12. Related documents

## 1. Problem and goals

The rocpd schema exists in two versions that clients write today: 3.0.4 and 3.1.1.
The schema will keep changing.

| Goal | How the design meets it |
|---|---|
| The client picks the version once | the storage of the version, and the writer type, at construction |
| A wrong-version struct fails at build time | `writer_t<V>` accepts only the structs of `V` |
| A wrong-version storage fails at creation | the writer checks the schema of the storage and throws `std::invalid_argument` |
| Adding a version is small and isolated | one version directory per layer and one public header pair |
| Common code is written once | the common files of `source/writer_impl` and `statements/shared` |
| Retiring a version is a deletion | delete the version directories and its headers |

| API version | Schema version |
|---|---|
| `api_version::v1` | 3.0.4 |
| `api_version::v2` | 3.1.1 |

## 2. Client view

A client writes the version in three places: the header it includes, the storage it
creates and the writer type it names. The options below keep that short. A and B work
today; C is a proposal.

### 2.1 Plain form

```cpp
#include <profiler-hub/cpp/writer/writer_v2.hpp>   // includes api_v2.hpp

auto storage = std::make_unique<profiler_hub::storage_t>(
    path, uuid, profiler_hub::api_version::v2);
profiler_hub::writer_t<profiler_hub::api_version::v2> writer{ std::move(storage) };

profiler_hub::api::v2::trace_environment_t env{ /* node, process, thread */ };
writer.insert_region_data(profiler_hub::api::v2::region_data_t{ /* ... */ }, env);
```

The insert call takes the record and the trace environment.

### 2.2 Option A: a namespace alias and a type alias

No library change. The client shortens the names once.

```cpp
#include <profiler-hub/cpp/writer/writer_v2.hpp>

namespace ph = profiler_hub;
using writer_t = ph::writer_t<ph::api_version::v2>;

auto storage = std::make_unique<ph::storage_t>(path, uuid, ph::api_version::v2);
writer_t writer{ std::move(storage) };

ph::api::v2::trace_environment_t env{ .node_id = 1, .process_id = 100, .thread_id = 1 };
writer.insert_region_data(ph::api::v2::region_data_t{ .name = "kernel_a" }, env);
```

### 2.3 Option B: the structs come from the writer type

No library change. `writer_t<V>` has an alias for each of its structs
(`region_data_t`, `trace_environment_t`, `pmc_info_t`, and so on), so the version
appears in one place, the alias of the writer. A struct of the wrong version cannot be
picked by mistake.

```cpp
#include <profiler-hub/cpp/writer/writer_v2.hpp>

using writer_t = profiler_hub::writer_t<profiler_hub::api_version::v2>;

auto storage = std::make_unique<profiler_hub::storage_t>(
    path, uuid, profiler_hub::api_version::v2);
writer_t writer{ std::move(storage) };

writer_t::trace_environment_t env{ .node_id = 1, .process_id = 100, .thread_id = 1 };
writer.insert_region_data(writer_t::region_data_t{ .name = "kernel_a" }, env);
```

The storage still names the version once more. A storage of another version throws
`std::invalid_argument` when the writer is created.

### 2.4 Option C: a creation helper (proposal, not implemented)

One template argument creates the storage and the writer, so the version is written
once and a storage of another version cannot occur.

```cpp
auto writer = profiler_hub::make_writer<profiler_hub::api_version::v2>(path, uuid);
```

This adds a second way to create a writer. The current design has one, the storage
pointer, so the helper is added only if that rule is dropped.

| Option | Library change | Version written | Wrong-version struct | Wrong-version storage |
|---|---|---|---|---|
| Plain form | none | 3 times | build error | `std::invalid_argument` |
| A: aliases | none | 3 times, shorter names | build error | `std::invalid_argument` |
| B: structs from the writer | none | 2 times (storage, writer alias) | not possible | `std::invalid_argument` |
| C: `make_writer` | new function | once | not possible | not possible |

### 2.5 The common v1 form

A plain storage pointer gives the writer of API v1, so no template argument is written.
(`rocprofiler-systems` writes `writer_t<api_version::v1>` out, which is the same type.)

```cpp
#include <profiler-hub/cpp/writer/writer_v1.hpp>

auto storage = std::make_unique<profiler_hub::storage_t>(path, uuid);
profiler_hub::writer_t writer{ std::move(storage) };
writer.insert_region_data(profiler_hub::api::v1::region_data_t{ .name = "kernel_a" },
                          profiler_hub::api::v1::trace_environment_t{});
```

### 2.6 Rules

- The client includes the headers of one version.
- The only way to create a writer is from a `std::unique_ptr<storage_t>`. A plain
  `writer_t writer{ std::move(storage) }` gives the writer of API v1 (a deduction
  guide); `writer_t<api_version::v2>` names the other version.
- A storage of the other version, or a null pointer, throws `std::invalid_argument`.
- `storage_t` is a pimpl (`m_impl`); the writer takes it over through the internal
  `writer_context_factory`.
- The client never includes anything under `source/`.

`examples/writer/usage.cpp` shows every way to create storage, writer and structs.

## 3. Layered design

```mermaid
flowchart TB
  CLIENT["Client<br/>includes one version's headers, calls writer_t"]

  subgraph L1["1. Public API (include/cpp)"]
    direction LR
    A1["Common<br/>version.hpp, api_common.hpp"]
    A2["v1 structs and writer"]
    A3["v2 structs and writer"]
  end

  subgraph L2["2. Version writers (source/writer_impl/vN)"]
    direction LR
    B1["v1"]
    B2["v2"]
    B3["v3 (future)"]
  end

  subgraph L3["3. Shared (source/writer_impl)"]
    direction LR
    C1["Common inserts<br/>sample, arg, string"]
    C2["Common tables<br/>info, region"]
    C3["Statement builder"]
    C4["Ids, validation"]
  end

  subgraph L4["4. Storage (source/data_storage, source/queries)"]
    D1["SQLite backend"]
  end

  DB[("SQLite .db")]

  CLIENT --> L1 --> L2 --> L3 --> L4 --> DB

  style B3 stroke-dasharray: 5 5
```

| Layer | Role | Directory |
|---|---|---|
| Client | includes the headers of one version and uses `writer_t` | outside the library |
| 1. Public API | common records, per-version structs, `writer_t` specialisations | `include/cpp` |
| 2. Version writers | one directory per version; holds only what differs between versions | `source/writer_impl/v1`, `source/writer_impl/v2` |
| 3. Shared | code common to all versions | `source/writer_impl` (the files next to `v1/`, `v2/` and `statements/`) and `source/writer_impl/statements/shared` |
| 4. Storage | SQLite, prepared statements, insert queries | `source/data_storage`, `source/queries` |

Rules:

- A layer depends only on the layer below it.
- Plug-in version writers never include each other.
- `shared` includes only the public struct headers and knows no version.

### 3.1 Folders and the future v3

Dashed boxes are the files a future version adds.

```mermaid
flowchart TB
  subgraph client["Client"]
    C1["storage_t(path, uuid, api_version)"]
    C2["writer_t of vN { move(storage) }"]
  end

  subgraph pub["Public API: include/cpp"]
    PB["writer_base.hpp, api_common.hpp<br/>records that are the same in every version"]
    P1["api_v1.hpp, writer_v1.hpp"]
    P2["api_v2.hpp, writer_v2.hpp"]
    P3["api_v3.hpp, writer_v3.hpp<br/>(future)"]
  end

  subgraph impl["source/writer_impl"]
    V1["v1/<br/>version_writers, table writers"]
    V2["v2/<br/>version_writers, table writers"]
    V3["v3/<br/>(future)"]
    ST["statements/<br/>shared, v1, v2, v3 (future)"]
    COM["common files<br/>writer_resources, writer_context, info_writer,<br/>insert_operations, registry, validator"]
  end

  DB[("data_storage and queries, SQLite")]

  C1 --> C2
  C2 --> P1
  C2 --> P2
  C2 -.-> P3
  P1 --> PB
  P2 --> PB
  P3 -.-> PB
  P1 --> V1
  P2 --> V2
  P3 -.-> V3
  V1 --> COM
  V2 --> COM
  V3 -.-> COM
  V1 --> ST
  V2 --> ST
  V3 -.-> ST
  COM --> DB
  ST --> DB

  style P3 stroke-dasharray: 5 5
  style V3 stroke-dasharray: 5 5
```

The source tree:

```text
source/writer_impl/
  writer_base.cpp, writer_context.{hpp,cpp}, writer_resources.hpp
  info_writer.hpp, insert_operations.hpp, insert_validator.{hpp,cpp}
  entity_registry.hpp, primary_key_providers.hpp, autoincrementer.hpp
  version_writers_concept.hpp
  v1/          version_writers, common_insert_operations, table writers, writer_v1.cpp
  v2/          version_writers, common_insert_operations, table writers, writer_v2.cpp
  statements/
    shared/    statement_builder, info, region, string/arg/sample,
               memory copy, memory alloc, graph launch, hip event
    v1/        event, pmc info, pmc event, kernel dispatch
    v2/        event, pmc info, pmc event, kernel dispatch,
               blob schema, blob field, blob event, gpu pc sample, disassembly
```

### 3.2 Classes and inheritance

The writer facade, the version writers and the insert operations each form one
inheritance tree. A table writer is held by composition.

```mermaid
classDiagram
  direction LR
  class writer_base {
    register_node_info()
    register_process_info()
    flush_in_memory_data_to_disk()
    m_writers
  }
  class writer_t_v1
  class writer_t_v2
  class writer_t_v3 {
    <<future>>
  }
  writer_base <|-- writer_t_v1
  writer_base <|-- writer_t_v2
  writer_base <|-- writer_t_v3

  class writer_resources {
    storage
    ctx
    info
    flush()
  }
  writer_base o-- writer_resources : owns

  class version_writers_v1
  class version_writers_v2
  class version_writers_v3 {
    <<future>>
  }
  writer_resources <|-- version_writers_v1
  writer_resources <|-- version_writers_v2
  writer_resources <|-- version_writers_v3
  writer_t_v1 ..> version_writers_v1 : static_cast
  writer_t_v2 ..> version_writers_v2 : static_cast
  writer_t_v3 ..> version_writers_v3 : static_cast

  class insert_operations
  class common_insert_operations_v1
  class common_insert_operations_v2
  class common_insert_operations_v3 {
    <<future>>
  }
  insert_operations <|-- common_insert_operations_v1
  insert_operations <|-- common_insert_operations_v2
  insert_operations <|-- common_insert_operations_v3
  version_writers_v1 *-- common_insert_operations_v1
  version_writers_v2 *-- common_insert_operations_v2
  version_writers_v3 *-- common_insert_operations_v3

  writer_resources *-- writer_context
  writer_resources *-- info_writer
```

### 3.3 Creating a writer and inserting a region (API v2)

```mermaid
sequenceDiagram
  participant Client
  participant W as writer_t v2
  participant VW as v2 version_writers
  participant R as region_writer
  participant X as validator and registry
  participant OPS as common_insert_operations
  participant DB as sqlite_backend

  Client->>W: writer_t of v2 { move(storage) }
  W->>W: schema of storage equals schema_version_of(v2), else invalid_argument
  W->>VW: build version writers (context, schema, statements)
  Client->>W: insert_region_data(region, env)
  W->>R: region.insert(region, env)
  R->>DB: begin_transaction
  R->>X: require node, process, thread
  R->>OPS: ensure_string_registered(name)
  R->>OPS: insert_event (checks parent_event_id)
  R->>DB: region statement
  R->>OPS: insert_arg, maybe_insert_sample
  R->>DB: end of transaction block
```

### 3.4 Detailed layers with API v3

The same layers as section 3, split further, with the files each layer holds. Dashed
boxes are what API v3 adds. Every other box stays unchanged when v3 is added.

```mermaid
flowchart TB
    subgraph L1["Layer 1: Client code (rocprofiler-systems, examples, tests)"]
        direction LR
        C1["writer_t&lt;v1&gt; writer{path, uuid, api_v1}"]
        C2["writer_t&lt;v2&gt; writer{path, uuid, api_v2}"]
        C3["writer_t&lt;v3&gt; writer{path, uuid, api_v3}"]
    end

    subgraph L2["Layer 2: Public API (include/cpp)"]
        direction TB
        VER["version.hpp<br/>enum api_version, api_tag&lt;V&gt;, schema_version_of()"]
        STO["storage.hpp<br/>storage_t, api_storage_t&lt;V&gt;, make_writer()"]
        subgraph PUB["Versioned writer headers (include/cpp/writer)"]
            direction LR
            W1["writer_v1.hpp + api_v1.hpp<br/>writer_t&lt;v1&gt;, api::v1 structs"]
            W2["writer_v2.hpp + api_v2.hpp<br/>writer_t&lt;v2&gt;, api::v2 structs"]
            W3["writer_v3.hpp + api_v3.hpp<br/>writer_t&lt;v3&gt;, api::v3 structs"]
        end
        BASE["writer_base.hpp<br/>shared operations: node, process, agent, thread,<br/>stream, queue, code object, string, flush"]
        COMMON["api_common.hpp<br/>api::common structs, same in every version"]
        LEG["writer.hpp (legacy shim, forwards to v1)"]
    end

    subgraph L3["Layer 3: Writer facades (source/writer_impl/vN/writer_vN.cpp)"]
        direction LR
        F1["writer_t&lt;v1&gt;<br/>checks schema 3.0.4"]
        F2["writer_t&lt;v2&gt;<br/>checks schema 3.1.1"]
        F3["writer_t&lt;v3&gt;<br/>checks schema 3.x.y"]
    end

    subgraph L4["Layer 4: Version writers (internal, source/writer_impl/vN)"]
        direction LR
        V1["writers::v1::version_writers<br/>region, kernel_dispatch, memory_copy,<br/>memory_alloc, hip_event, graph_launch,<br/>pmc_info, pmc_event"]
        V2["writers::v2::version_writers<br/>region, pmc_info, pmc_event<br/>(other writers are TODO and throw)"]
        V3["writers::v3::version_writers<br/>only the writers whose structs changed"]
    end

    subgraph L5["Layer 5: Shared writer resources (source/writer_impl)"]
        direction LR
        RES["writer_resources<br/>storage, ctx, info_writer, flush()"]
        CON["version_writers_contract<br/>concept: info, region, pmc_info, pmc_event, flush()"]
        SH["shared statements, insert_validator,<br/>entity_registry, primary_key_providers,<br/>writer_context"]
    end

    subgraph L6["Layer 6: Query and statement builders"]
        QB["source/queries/insert, statements/shared/statement_builder"]
    end

    subgraph L7["Layer 7: Data storage (source/data_storage)"]
        direction LR
        SI["storage_impl + schema_version"]
        BK["database_backend / sqlite_backend + sqlite_api_policy"]
        SCH["embedded schema per API<br/>v1 = 3.0.4, v2 = 3.1.1, v3 = new"]
    end

    DB[("RocPD SQLite file")]

    C1 --> W1
    C2 --> W2
    C3 --> W3
    LEG -.-> W1
    VER --> W1 & W2 & W3
    STO --> W1 & W2 & W3
    W1 & W2 & W3 --> BASE
    BASE --> COMMON
    W1 --> F1
    W2 --> F2
    W3 --> F3
    F1 --> V1
    F2 --> V2
    F3 --> V3
    V1 & V2 & V3 --> RES
    CON -. "static_assert" .-> V1 & V2 & V3
    RES --> SH
    V1 & V2 & V3 --> QB
    SH --> QB
    QB --> BK
    SI --> BK
    BK --> SCH
    SCH --> DB

    classDef future stroke-dasharray: 5 5,stroke-width:2px
    class C3,W3,F3,V3 future
```

| Layer | v1 | v2 | v3 (future) |
|---|---|---|---|
| 1 Client | existing call site | existing call site | new call site |
| 2 Public API | `api_v1.hpp`, `writer_v1.hpp` | `api_v2.hpp`, `writer_v2.hpp` | new `api_v3.hpp`, `writer_v3.hpp`; `version.hpp` gets `v3`, `api_v3`, a `schema_version_of` case |
| 3 Facade | `writer_impl/v1/writer_v1.cpp` | `writer_impl/v2/writer_v2.cpp` | new `writer_impl/v3/writer_v3.cpp` |
| 4 Version writers | `writer_impl/v1/` and `statements/v1/` | `writer_impl/v2/` and `statements/v2/` | new `writer_impl/v3/` and `statements/v3/`, only for the structs that changed |
| 5 to 7 | reused | reused | reused; layer 7 gets the schema of v3 |

Layers 5 and 6, `writer_base` and `api_common.hpp` know no version. v1 and v2 never
include v3, so adding v3 changes none of their files. The steps are in section 6.

## 4. What is shared and what is per version

| Table | Where its statement struct lives |
|---|---|
| info, string, arg, sample, region | `statements/shared` |
| memory copy, memory alloc, graph launch, hip event (the same in 3.0.4 and 3.1.1) | `statements/shared` |
| event (v1 and v2 differ) | `statements/v1`, `statements/v2` |
| kernel dispatch (v2 adds `pipe_id`) | `statements/v1`, `statements/v2` |
| pmc info, pmc event | `statements/v1`, `statements/v2` |
| blob schema, blob field, blob event, gpu pc sample, disassembly (added in 3.1.0) | `statements/v2` |

Common code directly under `source/writer_impl`:

| Part | Purpose |
|---|---|
| `insert_operations` | sample, arg and string inserts; each version derives from it and adds `insert_event` |
| `info_writer` | writes the info row |
| `statement_builder` | `statement_t` and `statement_builder<Backend>`; every statement struct is built with `prepare(target, table, columns...)` |
| `version_writers_concept` | `version_writers_contract`, checked by `static_assert` in each version |
| `writer_base`, `writer_resources`, `writer_context` | storage handle, transaction and flush logic |
| `entity_registry`, `primary_key_providers`, `autoincrementer` | ids, and entities already written |
| `insert_validator` | checks a record before insert |

The rule for a table: one statement struct per table. A table that is the same in
every version is in `statements/shared`. A table that differs is in each version that writes it.

## 5. Design patterns

| Pattern | Where | Purpose |
|---|---|---|
| Layered architecture | layers 1 to 4 | each layer depends on the one below |
| Facade | `writer_t<api_version::vN>` in `writer_vN.cpp` | one small interface over writers, validators and storage |
| Class template specialisation | `writer_t<api_version>`, one deduction guide | the version is chosen at compile time |
| Explicit template specialisation | `writer_t<api_version>` | each version exposes only its own methods and structs |
| Builder | `statement_builder<Backend>` | builds each prepared insert statement |
| Policy-based design | `statement_t<Backend, Ts...>` | the backend is a template parameter |
| Bridge / Strategy | `sqlite_backend` | writers do not depend on the database |
| Concept-based static interface | `version_writers_contract` | compile-time contract; replaces the CRTP base |
| Template method / inheritance | `insert_operations` and `vN/common_insert_operations` | shared inserts once, each version adds its own |
| Table Data Gateway | one statement struct and one writer per table | the SQL of a table is in one place |
| Registry | `entity_registry`, `primary_key_providers` | hands out ids, remembers written entities |
| Validator | `insert_validator` | checks a record before insert |
| Pimpl | `storage_t` (`m_impl`) | the public header hides the backend and the writer context |
| Factory | `writer_context_factory` | builds the writer context of a storage and takes it over |
| RAII | storage, statements, transactions | automatic release |
| Plug-in version | `v1/`, `v2/`, future `v3/` | open/closed: a version is added without editing the others |

Principles: open/closed, dependency inversion (writers depend on the
`statement_builder` template and the contract concept), single responsibility, and
compile-time safety over runtime checks.

## 6. Adding a new version (v3)

| Layer | Add | Existing files touched |
|---|---|---|
| 1. Public API | `api_v3.hpp`, `writer_v3.hpp`, enum value, `schema_version_of` case | three small lines in `version.hpp` |
| 2. Version writers | `source/writer_impl/v3/` with `version_writers`, a writer for each changed table, `common_insert_operations`, `static_assert(version_writers_contract<...>)`, and `writer_v3.cpp` (schema check and forwarding). Statement structs for changed tables go in `source/writer_impl/statements/v3/` | none |
| 3. Shared | nothing | none |
| 4. Storage | nothing | none |

```mermaid
flowchart LR
  NEW["Add API v3"]
  A["include/cpp<br/>api_v3.hpp, writer_v3.hpp,<br/>enum value, schema_version_of case"]
  B["source/writer_impl/v3/<br/>version_writers, writers of changed tables,<br/>common_insert_operations, writer_v3.cpp"]
  C["statements/v3/<br/>statements of changed tables"]
  D["CMake lists<br/>writer_v3.cpp and the new headers"]
  OK["Unchanged<br/>v1/, v2/, common files,<br/>statements/shared, tests of other versions"]

  NEW --> A
  NEW --> B
  NEW --> C
  NEW --> D
  A --> OK
  B --> OK
  C --> OK
  D --> OK
```

A client names `writer_t<api_version::v3>`; the deduction guide only deduces v1 from
a plain storage pointer. A change to a record of `api::common` is the one case that
touches the common files; it also splits `info_writer`, which is shared today.

How v3 treats a table:

```mermaid
flowchart TD
  T["Table in the v3 schema"] --> Q{"What does v3 do with it?"}
  Q -->|"keeps a table of statements/shared"| S1["reuse the shared statement"]
  Q -->|"changes a table of statements/shared"| S2["move the old struct to statements/v1 and v2 once,<br/>then add statements/v3"]
  Q -->|"keeps a table that v2 changed"| S3["move the v2 statement to statements/shared"]
  Q -->|"adds a new table"| S4["add statements/v3 and a writer in v3/"]
```

| Case | Action |
|---|---|
| v3 keeps the table as in `statements/shared` | reuse the shared statement struct |
| v3 changes a table that is in `statements/shared` | move the old struct into `statements/v1` and `statements/v2` once, then add v3's struct |
| v3 keeps a table that v2 changed | move v2's struct into `statements/shared`; only the v2 include path changes |
| v3 adds a table | add its statement struct in `statements/v3` and its writer in `v3/` |

## 7. Retiring a version

Delete `source/writer_impl/v1/`, `source/writer_impl/statements/v1/`, `api_v1.hpp`,
`writer_v1.hpp`, the enum value, and any conversion overload that takes v1 structs.
The deduction guide in `version.hpp` names v1, so it points to a remaining version.
`statements/shared` and the other versions still compile.

## 8. Cross-version insertion

Records in `api::common` (info, string, arg, sample and others that did not change)
are the same type in v1 and v2, so any writer accepts them.

Changed structs are distinct types: region, event, kernel dispatch, memory copy,
pmc info and pmc event. A v2 writer does not accept `api::v1::region_data_t` today.

Proposal, not implemented: an overload on `writer_t<api_version::v2>` that takes a
forward-declared `api::v1::region_data_t` and converts it in `writer_v2.cpp`. The
conversion code lives in the facade (layer 2) and uses the public v1 struct header
only. Explicit converting constructors on the structs are rejected: `explicit`
blocks implicit conversion, constructors break aggregate and designated
initialisation, and `api_v2.hpp` would have to include `api_v1.hpp`.

| From | To | Possible |
|---|---|---|
| v1 | v2, region | yes |
| v2 | v1 | no: `parent_event_id` and `pipe_id` have no column in 3.0.4 |
| pmc info, pmc event | any | no: `xcc`, `shader_engine` and `instance` move from the reading (3.0.4 and earlier) to the counter (3.0.5 and later) |

## 9. Compile-time and run-time safety

### 9.1 Errors at build time

The messages are from g++ 13.3 (`-std=c++20`). Each snippet is in
`tests/writer/users/compile_errors/`. `Example` is the code that fails; `Usage` is the
code that compiles. A writer is neither copied nor moved, so it is used by reference or
held in a `std::unique_ptr`.

| Error | Example | Compiler message | Usage | Snippet |
|---|---|---|---|---|
| a struct of another version passed to a writer | `writer_t<api_version::v1>& w;`<br>`w.insert_region_data(api::v2::region_data_t{}, env);` | `cannot convert 'api::v2::region_data_t' to 'const api::v1::region_data_t&'` | `w.insert_region_data(api::v1::region_data_t{}, api::v1::trace_environment_t{});` | 01, 02 (not run) |
| a field of another version | `api::v1::event_data_t e;`<br>`e.parent_event_id = 0;` | `'struct api::v1::event_data_t' has no member named 'parent_event_id'` | `api::v2::event_data_t e;`<br>`e.parent_event_id = 0;` | 04, 05 |
| a record that the version lacks | `api::v1::blob_schema_info_t blob;` | `'blob_schema_info_t' is not a member of 'api::v1'` | `api::v2::blob_schema_info_t blob;` | 06 |
| a call that the version lacks | `writer_t<api_version::v2>& w;`<br>`w.insert_memory_alloc_data(data, env);` | `'class writer_t<api_version::v2>' has no member named 'insert_memory_alloc_data'` | the call on `writer_t<api_version::v1>` | 07 |
| the header of the version is not included | only `writer_v1.hpp` is included<br>`writer_t<api_version::v2> w{ std::move(storage) };` | `variable 'writer_t<api_version::v2> writer' has initializer but incomplete type` | `#include <profiler-hub/cpp/writer/writer_v2.hpp>` | 03 |
| a path instead of a storage pointer | `writer_t writer{ "trace.db", "uuid" };` | `class template argument deduction failed`<br>`no matching function for call to 'writer_t(const char [9], const char [5])'` | `auto storage = std::make_unique<storage_t>("trace.db", "uuid");`<br>`writer_t writer{ std::move(storage) };` | 08 |
| a copied writer | `auto second = writer;` | `use of deleted function 'writer_t<api_version::v1>::writer_t(const writer_t<api_version::v1>&)'` | `auto& second = writer;` | 09 |
| a version writers type that misses a member of the contract | `static_assert(version_writers_contract<T>);` in `vN/version_writers.hpp`, `T` has no `pmc_event` | `static assertion failed`<br>`the required expression 'v.pmc_event' is invalid` | add the member `pmc_event` to `T` | none (checked once by hand) |

The snippets 01 and 02 are not run: the overloads that give a precise message
(`deleted`) are commented out in `writer_v1.hpp` and `writer_v2.hpp`, so the error
says only that the struct cannot be converted. Snippet 00 is the control: the calls
of the other snippets compile with the right struct.

### 9.2 Errors at run time

A required field that is missing compiles: the structs are aggregates, and an unset
field takes its default (checked with `g++ -Wall -Wextra`, no warning). The writer
throws when the call is made. The messages below are those that
`tests/writer/users/errors_run_time_test.cpp` checks, for both API versions.

| Error | Example | Exception and message | Usage |
|---|---|---|---|
| a storage of another version | `writer_t<api_version::v2> w{ std::move(storage_of_v1) };` | `std::invalid_argument`: `writes schema 3.1.1, got schema 3.0.4` | `std::make_unique<storage_t>(path, uuid, api_version::v2)` |
| a null storage | `writer_t<api_version::v1> w{ std::unique_ptr<storage_t>{} };` | `std::invalid_argument`: `Provided pointer to a non-existing storage!` | `writer_t w{ std::make_unique<storage_t>(path, uuid) };` |
| a region without a name | `region.name = {};` | `std::runtime_error`: `Primary key not found for key` | `region.name = "my_region";` |
| an environment without a node | `env.node_id.reset();` | `std::runtime_error`: `Node not registered: node_id: [NULL]` | `env.node_id = 1;` after `register_node_info` of node 1 |
| a region on an unregistered thread | `env.thread_id = 99;` | `std::runtime_error`: `Thread not registered: thread_id: 99` | `register_thread_info(thread)` first, then `env.thread_id = thread.thread_id;` |
| arguments without an event | `region.args.push_back(arg);` with no `region.event` | `std::runtime_error`: `Writing args require providing event data for correlation` | `region.event.emplace();` before the arguments |
| an argument without a type | `arg.name = "a";` and no `arg.type` | `std::runtime_error`: `Type or name is empty for Arg Data` | `arg.type = "int"; arg.name = "a";` |
| a node without a `machine_id` | `register_node_info(node);` | `std::runtime_error`: `NOT NULL constraint failed: rocpd_info_node_u.machine_id` | `node.machine_id = "machine-1";` |
| a process of an unregistered node | `process.node_id = 99;` | `std::runtime_error`: `Node not registered: node_id: 99` | `register_node_info(node)` first, then `process.node_id = node.node_id;` |
| an agent of an unknown type | `agent.unique_id = { "TPU", 0 };` | `std::invalid_argument`: `Invalid agent type: TPU` | `agent.unique_id = { "GPU", 0 };` |
| a counter of an unknown target arch | `pmc.target_arch = "TPU";` | `std::invalid_argument`: `Invalid PMC target_arch: TPU` | `pmc.target_arch = "GPU";` |
| a counter of an unknown value type | `pmc.value_type = "MAYBE";` | `std::runtime_error`: `CHECK constraint failed: value_type` | `pmc.value_type = "ABS";` |
| an empty string | `register_string("");` | `std::runtime_error`: `Trying to register empty string` | `register_string("name");` |

The mandatory values of every call are in `requirements-writer-calls.md`, section
"Mandatory values of each call". The run-time cases of API v2 only (parent event,
location of a counter, blob calls) are in the same test file.

## 10. Verification and benchmarks

- `ctest -j1` in `build2411`: 1143 tests pass.
- The tests verify the `.db` file with SQL.
- Benchmarks: `./bin/profiler-hub_benchmarks`, every case through API v1, each case
  once, on the same machine, one binary after the other.

| | Proposed | Develop |
|---|---|---|
| Design | plug-in version writers over a shared core, concepts and `static_assert` | the existing writer with a CRTP interface |
| Tree | branch `profiler-hub/versioned-writer-plugin` (head `9ea4fac70eb`) | `develop` at `945a98de96f` |
| Build | `build2411` (Release) | `/tmp/ph_develop_build` (Release, tests off) |

The smaller time and the smaller file are the better values. A saving under 10% is
Slightly better. A saving of 10% or more is Better. Equal printed values are Same.
The last column is Proposed against Develop: a plus sign means Proposed is faster.

### 10.1 Parallel writer, 2026-12-11

The events are split across the threads. The rate is events per second. Run after the
storage-pointer constructor and the move to `source/writer_impl`.

| Events | Threads | Proposed time | Proposed rate | Proposed file | Develop time | Develop rate | Develop file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 1 | 0.068 s | 147k/s | 0.40 MB | 0.056 s | 179k/s | 0.38 MB | Better Develop | Slightly better Develop | -17.6% |
| 10 000 | 2 | 0.100 s | 100k/s | 0.80 MB | 0.109 s | 92k/s | 0.77 MB | Slightly better Proposed | Slightly better Develop | +9.0% |
| 10 000 | 4 | 0.165 s | 61k/s | 1.61 MB | 0.185 s | 54k/s | 1.53 MB | Better Proposed | Slightly better Develop | +12.1% |
| 10 000 | 8 | 0.346 s | 29k/s | 3.22 MB | 0.353 s | 28k/s | 3.06 MB | Slightly better Proposed | Slightly better Develop | +2.0% |
| 100 000 | 1 | 0.297 s | 337k/s | 2.82 MB | 0.293 s | 341k/s | 2.80 MB | Slightly better Develop | Slightly better Develop | -1.3% |
| 100 000 | 2 | 0.724 s | 138k/s | 5.64 MB | 0.774 s | 129k/s | 5.60 MB | Slightly better Proposed | Slightly better Develop | +6.9% |
| 100 000 | 4 | 1.41 s | 71k/s | 11.28 MB | 1.44 s | 69k/s | 11.20 MB | Slightly better Proposed | Slightly better Develop | +2.2% |
| 100 000 | 8 | 3.11 s | 32k/s | 22.56 MB | 3.27 s | 31k/s | 22.41 MB | Slightly better Proposed | Slightly better Develop | +5.2% |
| 1 000 000 | 1 | 2.67 s | 375k/s | 27.03 MB | 3.07 s | 326k/s | 27.00 MB | Better Proposed | Slightly better Develop | +15.2% |
| 1 000 000 | 2 | 6.94 s | 144k/s | 54.05 MB | 7.81 s | 128k/s | 54.01 MB | Better Proposed | Slightly better Develop | +12.4% |
| 1 000 000 | 4 | 13.9 s | 72k/s | 108.11 MB | 14.4 s | 69k/s | 108.02 MB | Slightly better Proposed | Slightly better Develop | +3.8% |
| 1 000 000 | 8 | 31.0 s | 32k/s | 216.22 MB | 32.2 s | 31k/s | 216.03 MB | Slightly better Proposed | Slightly better Develop | +3.6% |

At one million events Proposed is faster than Develop on every thread count, from
+3.6% (eight threads) to +15.2% (one thread). The Proposed file is a little larger on
every row, because API v1 writes schema 3.0.4. The 10 000-event cases last under a
third of a second, so their gaps move more between runs.

### 10.2 Ten million events, 2026-12-11

Same setup as 10.1, one run of each binary after the other, on the same machine. The
parallel benchmark has four new cases of 10 000 000 events (`COUNT_10000K` in
`tests/benchmarks/writer_parallel_bench.cpp`). Logs:
`tests/benchmarks/results/current_writer_parallel_10M_2026-12-11.txt` (Proposed) and
`crtp_writer_parallel_10M_2026-12-11.txt` (Develop).

| Events | Threads | Proposed time | Proposed rate | Proposed file | Develop time | Develop rate | Develop file | Time comparison | Size comparison | Rate diff |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 000 000 | 1 | 26.4 s | 379k/s | 308.48 MB | 26.6 s | 376k/s | 308.40 MB | Slightly better Proposed | Slightly better Develop | +0.9% |
| 10 000 000 | 2 | 69.6 s | 144k/s | 616.97 MB | 69.0 s | 145k/s | 616.80 MB | Slightly better Develop | Slightly better Develop | -0.8% |
| 10 000 000 | 4 | 137 s | 73k/s | 1233.94 MB | 138 s | 72k/s | 1233.61 MB | Slightly better Proposed | Slightly better Develop | +0.7% |
| 10 000 000 | 8 | 314 s | 32k/s | 2467.87 MB | 316 s | 32k/s | 2467.22 MB | Slightly better Proposed | Slightly better Develop | +0.7% |

At ten million events the two writers are the same within the noise of one run: the
rate differs by -0.8% to +0.9%. The rate stays at the level of one million events
(379k/s on one thread, 32k/s on eight), so the writers do not slow down as the file
grows to 2.5 GB. The Proposed file is 0.07 to 0.65 MB larger (under 0.03%).

## 11. Open items

- The v1 to v2 region conversion is not implemented.
- `rocprofiler-systems` is migrated to `api::v1` and the storage-pointer writer but not built.
- The namespace is still `profiler_hub::writers` (and `writers::v1`, `writers::v2`)
  while the folder is `writer_impl`.
- `graphs/writer_architecture.png` is not regenerated after the folder rename.
- The changes are on `profiler-hub/versioned-writer-plugin` (head `9ea4fac70eb`,
  base develop `945a98de96f`), pushed to origin.

## 12. Related documents

| Document | Content |
|---|---|
| `requirements-writer-calls.md` | requirements, benchmark method, implementation steps |
| `architecture-profiler-hub.md` | system architecture |
| `optiq-integration/source-layout.md` | source tree |
| `graphs/public_api_ownership.png` | who owns each public header |
| `graphs/schema_statement_correspondence.png` | tables and statement structs |
| `graphs/writer_architecture.png`, `graphs/system_layers.png` | writer and system layers |
| `examples/writer/usage.cpp` | client usage |
| `tests/writer/users/` | compile-error checks |
