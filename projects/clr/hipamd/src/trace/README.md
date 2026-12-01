# rocm_hip API events

With `HIP_ENABLE_ROCM_TRACE=ON`, every HIP API call that goes through the dispatch tables writes
`<api>_enter` and `<api>_exit` through TraceLogging: LTTng-UST on Linux, ETW on Windows. A
profiler outside the process records them from a trace session; nothing is loaded into the
application. The events follow the ROCm runtime contract (RC-API-1, RC-API-2); the API tracing
design and plan are in sdk-future-design (`proposals/api-tracing-hld.md`,
`proposals/api-tracing-plan.md`).

| File | |
|---|---|
| `rocm_trace_hip.yaml` | What the generator cannot read from the headers: outputs, strings, kernel names |
| `hip_trace_probes.h`, `.cpp` | Generated from the dispatch tables and `rocm_trace_hip.yaml`: one probe per entry and the install functions; the header also asserts the tables' sizes and is included in every build. Do not edit |
| `hip_trace_probes.json` | Generated with them: the probe schema, every event field with its C type, enum names and capture rule. Installed as `share/rocm-trace/rocm_hip.json` for tools that read the trace. Do not edit |
| `hip_trace.hpp`, `.cpp` | The `rocm_hip` provider, `ROCM_TRACE_DISABLE`, `ROCM_TRACE_CAPTURE`, and the install call |

## Behaviour

- The probes are installed when the runtime fills its dispatch tables
  (`GetDispatchTableImpl` in `hip_api_trace.cpp`), before the tables are handed to tools, so
  a tool that wraps the tables calls the probe and the probe calls the implementation.
- With no session, an event costs one enabled check.
- `ROCM_TRACE_DISABLE=1` installs nothing.
- `ROCM_TRACE_CAPTURE=scalars` records no strings and no output values; `none` keeps only
  `result` and `exception`.
- **fork without exec (Linux):** the runtime registers `pthread_atfork` handlers that call
  lttng-ust's fork hooks, so the child of `fork()` (or `daemon()`, which calls it) gets its own
  trace instead of writing over its parent's. `liblttng-ust-fork.so`, when preloaded, also covers
  `clone()` without `CLONE_VM` and resets the user, group and namespace contexts after `setuid` and
  `setns`; the handlers do not. They are registered when the runtime loads, so a process that forks
  before its first HIP call is covered. They are not registered with `ROCM_TRACE_DISABLE=1`, or
  when `fork()` resolves to a wrapper that already calls this runtime's lttng-ust; a wrapper
  linked against another lttng-ust copy hooks only that copy, so the handlers stay. Preloading a
  distribution's `liblttng-ust-fork.so` is not supported: its unversioned `liblttng-ust` takes over
  part of the runtime's lttng-ust calls when it is loaded first, and tracing does not work in that
  process, fork or not. The parent's `fork()` takes about 0.1 ms longer. The child
  re-registers with lttng-ust before `fork()` returns in it: about 5 ms with no session and about
  140 ms while traced, the wait that records its first calls. A child that calls `exec` right away
  pays it too; `posix_spawn` and `vfork` do not run the handlers. `LTTNG_UST_REGISTER_TIMEOUT=0`
  skips the wait, in children and at process start, at the cost of the first calls.

## Building

- **Linux:** needs the LTTng flavour of [microsoft/tracelogging](https://github.com/microsoft/tracelogging)
  (`LTTng/`, built and installed with CMake, at commit `d8e68c94` or later, which TheRock pins)
  and liblttng-ust 2.13 or later; CMake finds them with `find_package(tracelogging)`.
- **Windows:** TraceLogging is in the Windows SDK.

## Recording

```sh
lttng create hip && lttng enable-event --userspace 'rocm_hip:*' && lttng start
./app
lttng stop && lttng destroy && babeltrace2 ~/lttng-traces/hip*
```

```bat
logman start hip -p {07416523-fe27-5716-e852-d18774a03743} 0x1 4 -o hip.etl -ets
app.exe
logman stop hip -ets && tracerpt hip.etl -o hip.xml -of XML
```

## Regenerating

After changing `rocm_trace_hip.yaml`, or when `hip_api_trace.hpp` gains or changes an entry,
regenerate and commit the result. A new entry fails every build, with `HIP_ENABLE_ROCM_TRACE` on
or off, with "HipDispatchTable changed after the trace probes were generated; regenerate them":
`hip_api_trace.cpp` includes `hip_trace_probes.h`, which asserts the tables' sizes. A changed
signature fails only a build with the probes, and a changed configuration only the codegen check
below, which CI should run.

In any CLR build directory:

```sh
pip install -r shared/rocm-trace/scripts/requirements.txt   # once: libclang, PyYAML
cmake --build <build> --target rocm_trace_hip_regenerate
```

This rewrites `hip_trace_probes.h`, `.cpp` and `.json` here; commit them with the change. If the
new entry returns values through pointers, list them as `out` in `rocm_trace_hip.yaml` and
regenerate: an output belongs there only if the implementation writes it on every success path.
Otherwise its inputs and result are recorded, and the outputs are not. When two changes add
entries at once, resolve a conflict in the generated files by regenerating, not by merging them.

The target needs a clang resource directory (libclang's builtin headers). CMake takes it from the
compiler when it is clang, or from a clang in `ROCM_PATH`; otherwise set
`CLR_ROCM_TRACE_RESOURCE_DIR` to the output of `clang -print-resource-dir`.
`-DCLR_ROCM_TRACE_CODEGEN_CHECK=ON` makes every build run the generator with `--check` and fail if
the checked-in files differ. Without a CLR build, from the repository root:

```sh
python3 shared/rocm-trace/scripts/rocm_trace_gen.py \
    --config projects/clr/hipamd/src/trace/rocm_trace_hip.yaml \
    --output-dir projects/clr/hipamd/src/trace \
    -I projects/clr/hipamd/include -I projects/hip/include -I <build>/hipamd/include \
    -D __HIP_PLATFORM_AMD__ --resource-dir "$(clang -print-resource-dir)"
```

`<build>/hipamd/include` holds the build's `hip/hip_version.h`. It goes last: it also holds copies
of the HIP headers, made at build time, which are stale after a table change.
