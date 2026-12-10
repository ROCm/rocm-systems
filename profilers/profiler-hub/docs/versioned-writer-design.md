# Versioned writer API: sibling design

This document describes how profiler-hub writes rocpd files in more than one schema
version. A client selects the version with one tag. A wrong-version call fails at
compile time. A new version is a new directory that leaves the others unchanged.

Contents:

1. Problem and goals
2. Client view
3. Layered design
4. What is shared and what is per version
5. Design patterns
6. Adding a new version
7. Retiring a version
8. Cross-version insertion
9. Compile-time safety
10. Verification and benchmarks
11. Open items
12. Related documents

## 1. Problem and goals

The rocpd schema exists in two versions that clients write today: 3.0.4 and 3.1.1.
The schema will keep changing.

| Goal | How the design meets it |
|---|---|
| The client picks the version once | `api_v1` or `api_v2` tag at construction |
| A wrong-version call fails at build time | `writer_t<V>` accepts only the structs of `V` |
| Adding a version is small and isolated | one sibling directory and one public header |
| Common code is written once | the `shared` layer |
| Retiring a version is a deletion | delete the version directory and its headers |

| Tag | Schema version |
|---|---|
| `api_v1` | 3.0.4 |
| `api_v2` | 3.1.1 |

## 2. Client view

```cpp
#include <profiler-hub/cpp/writer/writer_v2.hpp>
#include <profiler-hub/cpp/writer/api_v2.hpp>

profiler_hub::writer_t writer{ path, uuid, profiler_hub::api_v2 };
writer.insert_region_data(profiler_hub::api::v2::region_data_t{ /* ... */ });
```

- The client includes the headers of one version.
- A client that already owns the storage builds `api_storage_t<V>` and calls
  `make_writer`.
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

  subgraph L2["2. Version writers (source/writers/api_vN)"]
    direction LR
    B1["api_v1"]
    B2["api_v2"]
    B3["api_v3 (future)"]
  end

  subgraph L3["3. Shared (source/writers/shared)"]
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
| 2. Version writers | one sibling per version; holds only what differs between versions | `source/writers/api_v1`, `api_v2` |
| 3. Shared | code common to all versions | `source/writers/shared` |
| 4. Storage | SQLite, prepared statements, insert queries | `source/data_storage`, `source/queries` |

Rules:

- A layer depends only on the layer below it.
- Sibling version writers never include each other.
- `shared` includes only the public struct headers and knows no version.

## 4. What is shared and what is per version

| Table | Where its statement struct lives |
|---|---|
| info, string, arg, sample, region | `shared/statements` |
| event (v1 and v2 differ) | `api_v1/statements`, `api_v2/statements` |
| kernel dispatch, memory copy, memory alloc, graph launch, hip event | `api_v1/statements` |
| pmc info, pmc event | `api_v1/statements`, `api_v2/statements` |

Common code in `shared`:

| Part | Purpose |
|---|---|
| `insert_operations` | sample, arg and string inserts; each version derives from it and adds `insert_event` |
| `info_writer` | writes the info row |
| `statement_support` | `statement_t` and `statement_builder<Backend>`; every statement struct is built with `prepare(target, table, columns...)` |
| `version_writers_concept` | `version_writers_contract`, checked by `static_assert` in each version |
| `writer_base`, `writer_resources`, `writer_context` | storage handle, transaction and flush logic |
| `entity_registry`, `primary_key_providers`, `autoincrementer` | ids, and entities already written |
| `insert_validator` | checks a record before insert |

The rule for a table: one statement struct per table. A table that is the same in
every version is in `shared`. A table that differs is in each version that writes it.

## 5. Design patterns

| Pattern | Where | Purpose |
|---|---|---|
| Layered architecture | layers 1 to 4 | each layer depends on the one below |
| Facade | `writer_t<api_version::vN>` in `writer_vN.cpp` | one small interface over writers, validators and storage |
| Tag dispatch | `api_tag<V>`, `api_v1`, `api_v2`, deduction guides | the version is chosen at compile time |
| Explicit template specialisation | `writer_t<api_version>` | each version exposes only its own methods and structs |
| Factory function | `make_writer`, `api_storage_t<V>` | builds a writer of the right version |
| Builder | `statement_builder<Backend>` | builds each prepared insert statement |
| Policy-based design | `statement_t<Backend, Ts...>` | the backend is a template parameter |
| Bridge / Strategy | `sqlite_backend` | writers do not depend on the database |
| Concept-based static interface | `version_writers_contract` | compile-time contract; replaces the CRTP base |
| Template method / inheritance | `shared/insert_operations` and `api_vN/common_insert_operations` | shared inserts once, each version adds its own |
| Table Data Gateway | one statement struct and one writer per table | the SQL of a table is in one place |
| Registry | `entity_registry`, `primary_key_providers` | hands out ids, remembers written entities |
| Validator | `insert_validator` | checks a record before insert |
| RAII | storage, statements, transactions | automatic release |
| Plug-in by sibling | `api_v1`, `api_v2`, future `api_v3` | open/closed: a version is added without editing the others |

Principles: open/closed, dependency inversion (writers depend on the
`statement_builder` template and the contract concept), single responsibility, and
compile-time safety over runtime checks.

## 6. Adding a new version (v3)

| Layer | Add | Existing files touched |
|---|---|---|
| 1. Public API | `api_v3.hpp`, `writer_v3.hpp`, enum value, tag, `schema_version_of` case | three small lines in `version.hpp` |
| 2. Version writers | `source/writers/api_v3/` with `version_writers`, a writer and statement struct for each changed table, `common_insert_operations`, `static_assert(version_writers_contract<...>)`, and `writer_v3.cpp` (schema check and forwarding) | none |
| 3. Shared | nothing | none |
| 4. Storage | nothing | none |

How v3 treats a table:

| Case | Action |
|---|---|
| v3 keeps the table as in `shared` | reuse the shared statement struct |
| v3 changes a table that is in `shared` | move the old struct into `api_v1/statements` and `api_v2/statements` once, then add v3's struct |
| v3 keeps a table that v2 changed | move v2's struct into `shared`; only the v2 include path changes |

## 7. Retiring a version

Delete `source/writers/api_v1/`, `api_v1.hpp`, `writer_v1.hpp`, the enum value, the
tag, and any conversion overload that takes v1 structs. `shared` and the other
versions still compile.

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

## 9. Compile-time safety

| Error | Result |
|---|---|
| a struct of another version passed to a writer | build error |
| a required field missing | build error |
| a version writers type that misses a member of the contract | build error (`static_assert`) |

Snippets in `tests/writer/users/` hold the client code that must fail to build. They
run through `tests/writer/users/check_compile_error.cmake`.

## 10. Verification and benchmarks

- `ctest -j1` in `build2411`: 1010 tests pass.
- The tests verify the `.db` file with SQL.
- Benchmarks: `./bin/profiler-hub_benchmarks`, every case through API v1, each case
  once, on the same machine. The comparison is the sibling writer against the CRTP
  writer on develop.

Result over 42 cases: the two writers write at the same speed within the noise of
one run. The rate differs by -1.9% on average (median -0.3%). At one million
records it differs by -0.3% on average. Three calls are slower on the sibling writer
by a small, steady amount: counter reading (-3.3% to -5.2%), kernel dispatch
(-2.3% to -3.4%) and memory copy (-1.0% to -2.1%). The cause has not been measured.

The counter reading file is larger on the sibling writer because API v1 writes
schema 3.0.4, which stores `xcc`, `shader_engine` and `instance` on each reading.

Full tables: `requirements-writer-calls.md`, section "Comparison: sibling version
writers and the CRTP writer on develop".

## 11. Open items

- v2 kernel dispatch and memory copy still throw `logic_error`.
- The v1 to v2 region conversion is not implemented.
- `rocprofiler-systems` is migrated to `api::v1` and `make_writer` but not built.
- The cause of the small steady slowdown in counter reading, kernel dispatch and
  memory copy is not measured.
- The changes are staged on `profiler-hub/versioned-writer-api-siblings` (base
  develop `945a98de96f`) and not committed.

## 12. Related documents

| Document | Content |
|---|---|
| `requirements-writer-calls.md` | requirements and benchmark tables |
| `architecture-profiler-hub.md` | system architecture |
| `optiq-integration/source-layout.md` | source tree |
| `graphs/public_api_ownership.png` | who owns each public header |
| `graphs/schema_statement_correspondence.png` | tables and statement structs |
| `graphs/writer_architecture.png`, `graphs/system_layers.png` | writer and system layers |
| `examples/writer/usage.cpp` | client usage |
| `tests/writer/users/` | compile-error checks |
