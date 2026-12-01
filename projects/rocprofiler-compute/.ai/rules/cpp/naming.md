# C++ Naming

One rule:

> Types are PascalCase or `*_t` snake case.

Classes, structs, enums, and type aliases. `CountersWriter`, `SdkWrapper`,
`ProcessState`, `InstallState`, or `dispatch_record_t`, `pc_sampling_collector_t`.

That is the whole rule. There is no rule here about file names, namespaces,
member prefixes, or function names. Follow whatever the file you are editing
already does.

## Why only this

The tree has two type-naming styles. `pc_sampling_collector/` uses `*_t` snake
case, following rocprofiler-sdk's own style, and so do some types in
`rocprofiler_compute_tool/` that sit directly on the sdk's API. Everything
written since uses PascalCase.

Both styles are accepted, so nothing existing has to move. A new type reads best
when it matches the types around it. Do not rename existing types, and do not
open a PR that inventories them.
