---
myst:
    html_meta:
        "description": "Runtime environment variables for rocjitsu, including logging, race detection, output sinks, and path configuration."
        "keywords": "rocjitsu, ROCm, environment variables, RJ_RACE, RJ_LOG, RJ_SINKS, configuration"
---
# Environment variable reference

rocjitsu reads environment variables at runtime to control execution
plugins, diagnostic output, and path resolution. This page documents
each variable, its default value, allowed values, and effect.

For details on how plugins use these variables, see
[Execution plugin system](../conceptual/execution-plugins.md). For
command-line options that interact with these variables, see
[rocjitsu CLI reference](rocjitsu-cli.md).

## Execution plugins

### `RJ_RACE`

Enables the race detection plugin.

| | |
|---|---|
| **Default** | Disabled (unset) |
| **Allowed values** | `1` to enable |
| **Effect** | When set to `1`, the race detection plugin hooks memory instructions, register reads, barriers, and `s_waitcnt` to detect data races within a workgroup. Reports violations with disassembly traces. |

### `RJ_LOG`

Sets the runtime severity level for rocjitsu diagnostic output.

| | |
|---|---|
| **Default** | `warn` (unset) |
| **Allowed values** | `quiet`, `error`, `warn`, `info`, `debug` (case-insensitive). `1` selects `warn`. |
| **Effect** | Messages less severe than the selected level are suppressed. Log group output (see `RJ_LOG_GROUPS`) requires `info` or higher. `debug` output is only available in Debug builds. Plugins are loaded through JSON configuration, not through this variable. |

## Output sinks

### `RJ_SINKS`

Selects where plugin diagnostic output is written.

| | |
|---|---|
| **Default** | `stderr` |
| **Allowed values** | Comma-separated list of: `stderr`, `stdout`, `file` |
| **Effect** | Controls the destination for plugin output such as race reports and kernel logs. Multiple sinks can be active simultaneously. When `file` is included, each plugin writes to `<RJ_SINK_DIR>/<plugin_name>.log`. Plugin names are fixed: `race` for the race detection plugin, `logging` for the kernel logging plugin. |

### `RJ_SINK_DIR`

Directory path for file-based sinks.

| | |
|---|---|
| **Default** | None |
| **Allowed values** | Any valid directory path |
| **Effect** | Required when `file` is included in `RJ_SINKS`. Plugin output files are written to this directory. For example, race reports are written to `<RJ_SINK_DIR>/race.log`. |

## Log groups

### `RJ_LOG_GROUPS`

Selects which trace log groups print at runtime.

| | |
|---|---|
| **Default** | All groups compiled in (unset) |
| **Allowed values** | `OFF`, `ALL`, a comma-separated list of `VM`, `CP`, `DBT_HOOKS`, `PLUGINS`, `DRIVER` (case-insensitive), or a numeric bitmask such as `0x3` |
| **Effect** | Enables the listed groups when `RJ_LOG` is `info` or higher. A group prints only if it was also compiled in with the CMake option `-DRJ_LOG_GROUPS=...` (default `OFF`, which compiles every group out). |

## Execution mode

### `RJ_FORCE_SCALAR`

```{note}
The default value, allowed values, and precise effect of
`RJ_FORCE_SCALAR` are not yet documented. Documenting this variable
requires inspection of the simulation engine's scalar execution path.
```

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
