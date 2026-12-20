---
myst:
    html_meta:
        "description": "Runtime environment variables for rocjitsu path resolution and diagnostics."
        "keywords": "rocjitsu, ROCm, environment variables, runtime directory, diagnostics"
---
# Environment variable reference

rocjitsu reads environment variables at runtime for path resolution and
diagnostics. This page documents each variable's default value, allowed values,
and effect. Plugin selection uses JSON config entries or the rocjitsu CLI
`--plugin` flag; plugin sinks are configured with the JSON `sinks` object.

See the [execution plugin guide](../conceptual/execution-plugins.md) for plugin
configuration, including [wait checking for the race plugin](../conceptual/execution-plugins.md#race-detector).
The [rocjitsu CLI reference](rocjitsu-cli.md) lists the command-line options.

## Diagnostic logging

### `RJ_LOG`

Sets the runtime severity level for rocjitsu diagnostic output.

| | |
|---|---|
| **Default** | `warn` (unset) |
| **Allowed values** | `quiet`, `error`, `warn`, `info`, `debug` (case-insensitive). `1` selects `warn`. |
| **Effect** | Messages less severe than the selected level are suppressed. Log group output (see `RJ_LOG_GROUPS`) requires `info` or higher. `debug` output is only available in Debug builds. Plugins are loaded through JSON configuration, not through this variable. |

### `RJ_LOG_GROUPS`

Selects which trace log groups print at runtime.

| | |
|---|---|
| **Default** | All groups compiled in (unset) |
| **Allowed values** | `OFF`, `ALL`, a comma-separated list of `VM`, `CP`, `DBT_HOOKS`, `PLUGINS`, `DRIVER` (case-insensitive), or a numeric bitmask such as `0x3` |
| **Effect** | Enables the listed groups when `RJ_LOG` is `info` or higher. A group prints only if it was also compiled in with the CMake option `-DRJ_LOG_GROUPS=...` (default `OFF`, which compiles every group out). |

## Host signal waits

### `RJ_HOST_SIGNAL_WAIT`

Selects how host threads wait on HSA signals while the in-process simulator runs.

| | |
|---|---|
| **Default** | `sleep` |
| **Allowed values** | `sleep`, `spin` |
| **Effect** | With `sleep`, `hsa_signal_wait_scacquire`, `hsa_signal_wait_relaxed` and `hsa_signal_wait_acquire` sleep until a simulated completion (an interrupt or an SDMA signal decrement) or a 1 ms poll interval instead of spinning, while the local simulated KFD is the active driver. With `spin`, every wait is forwarded to ROCr unchanged. Any other value terminates the process with a diagnostic on its first signal wait. The value changes only how host threads wait, not how the simulator executes work, but where the simulated timeline depends on when the host submits work, the wake-up latency of `sleep` shifts it like any host jitter. Remote (daemon) and guest drivers always forward to ROCr, as does every wait unless the loaded runtime is known to have ROCr's watchdog disabled. ROCr calls the interposer's `OnLoad` tool callback, which records `HSA_SIGNAL_WAIT_ABORT_TIMEOUT`, for every load, including loads through a handle to ROCr, and its `OnUnload` callback, which forgets it, when the last reference is released. When ROCr skips loaded tools, as with an active rocprofiler-sdk tool, every wait forwards. A sleeping wait never calls ROCr's wait and samples the signal through ROCr's `hsa_signal_load_scacquire` or `hsa_signal_load_relaxed`, so an HSA API tracer that wraps ROCr's API table, such as ROCTracer, records no callbacks for the `hsa_signal_wait_*` call and one load callback for each sample. Set `spin` when tracing HSA calls to record each wait's entry and exit without the extra loads. `hsa_amd_signal_wait_any` and `hsa_amd_signal_wait_all` are not overridden. |

## Path resolution

### `ROCM_PATH`

Path to the AMD ROCm installation.

| | |
|---|---|
| **Default** | System-dependent |
| **Allowed values** | Any valid directory path pointing to a ROCm installation |
| **Effect** | Used to locate ROCm libraries and tools for optional ROCm-dependent tests when `BUILD_TESTING=ON`. An explicitly empty CMake `ROCM_PATH` disables environment and `/opt/rocm` fallbacks. It does not select the host compiler or install destination. |

### `ROCJITSU_RUNTIME_DIR`

Override for the runtime directory used by daemon socket resolution.

| | |
|---|---|
| **Default** | None (falls back to `XDG_RUNTIME_DIR`) |
| **Allowed values** | Any valid directory path |
| **Effect** | When set, the default daemon socket path resolves to `$ROCJITSU_RUNTIME_DIR/daemon.sock`. This takes priority over `XDG_RUNTIME_DIR`. `rocjitsu --attach default` and attach IDs use this runtime directory; explicit attach paths override it. |

### `XDG_RUNTIME_DIR`

Standard XDG base directory for runtime files.

| | |
|---|---|
| **Default** | System-dependent (typically set by the session manager) |
| **Allowed values** | Any valid directory path |
| **Effect** | When `ROCJITSU_RUNTIME_DIR` is not set, the daemon socket path resolves to `$XDG_RUNTIME_DIR/rocjitsu/daemon.sock`. If neither `ROCJITSU_RUNTIME_DIR` nor `XDG_RUNTIME_DIR` is set, the fallback path is `/tmp/rocjitsu-<uid>/daemon.sock`. |
