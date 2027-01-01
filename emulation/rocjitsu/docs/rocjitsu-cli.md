# rocjitsu CLI and Transport Layer Design

## Overview

The `rocjitsu` CLI is the primary entry point for running applications on
the simulated GPU. It operates in four modes:

- **Local mode**: Sets `LD_PRELOAD` and `execve`s the target application.
  The simulator runs in-process via the interposer.
- **Daemon mode**: Spawns a daemon child process that hosts the simulation
  engine, then `LD_PRELOAD` + `execve`s the target. Client processes
  communicate with the daemon via RPC over a Unix domain socket. GPU memory
  is shared using backing descriptors passed via SCM_RIGHTS. After a
  successful KFD open, losing this connection terminates the client process,
  even if its GPU work has finished. An orderly daemon stop or restart also
  terminates attached clients that are idle or doing only host work. The
  interposer calls `_Exit(EXIT_FAILURE)`, which skips `atexit` handlers and
  stdio flushing.
- **Attach mode**: Launches an application against an already-running daemon.
- **VFIO-user mode**: Serves each configured local GPU as a PCI function to an
  external VMM through its own AF_UNIX socket. This mode is available only in
  builds configured with `ROCJITSU_ENABLE_VFIO=ON`.

Use `--bit-exact` to prefer bit-exact CPU arithmetic with approximate fallback
(`bit_exact_best_effort`). For strict policies and the default, see
[CPU arithmetic policy](configuration.md#cpu-arithmetic-policy).

Daemon mode supports vLLM's multiprocessing spawn, torchrun, torch.distributed,
and NCCL --- workloads where multiple processes share a single simulated GPU.

Daemon mode transfers KFD dma-buf exports to clients. HIP VMM allocation,
shareable-handle import and export, mapping, and access use remote DRM render
files. GEM_VA sends the backing descriptor to the daemon, which maps it in the
client's simulated GPU page table and retains it until unmap or client close.

For HIP IPC between daemon clients (`hipIpcGetMemHandle` and
`hipIpcOpenMemHandle`), set `HSA_ENABLE_IPC_MODE_LEGACY=1` before launching the
clients to select the supported legacy KFD IPC path. The current runtime's
default dma-buf IPC path fails at handle creation in both local and daemon
mode; switching to local mode does not resolve that limitation.

### Fatal instruction failures

In native KFD/AQL execution, an instruction that the simulator cannot decode or
execute terminates the simulation engine with a failure result. The affected
queue cancels its outstanding dispatches without publishing successful kernel
or barrier completion. When available, the queue owner also receives an
illegal-instruction exception for a decode failure, or a queue-abort exception
for a decoded instruction the simulator cannot execute. Runtime acceptance of
that notification does not recover the simulator. A debugger-owned
illegal-instruction stop is different: the debugger may repair the instruction
and resume the wave without terminating the engine.

The daemon hosts one shared simulation engine, not an isolated engine per
client. A fatal instruction therefore shuts down the daemon and disconnects
**every connected client**, including clients whose kernels are valid. Each
interposer diagnoses the lost daemon connection and exits with failure; the
faulting client's HIP queue-error callback may abort it first. Disconnect
monitoring also interrupts clients waiting on shared-memory completion signals,
which cannot complete successfully after engine shutdown.

This policy prevents native clients from hanging or observing success after
unsupported execution. Queue-error publication alone does not establish that
the shared engine can safely continue. Recovering one client while preserving
the others requires a separate queue/process recovery mechanism.

### The fork boundary

A child created with `fork()` before the parent has started a GPU backend can
initialize its own rocjitsu context. This supports Python forkserver workers.
The child handler replaces unused interposer bookkeeping and the host mapping
lock, while preserving the invocation metadata used to find the configuration
and daemon. It does not acquire or destroy inherited locks. Before a fork,
rocjitsu allows up to 100 ms in total to acquire the private descriptor
lock and let mappings, socket redirects and procfs reads release their
temporary pins. A concurrent operation can likewise wait up to
100 ms for the fork before proceeding. An ordinary process maps
reader can proceed after the deadline if the descriptor registry
is free. If a concurrent open still holds that lock, the reader
returns `EAGAIN` instead of waiting for an operation that may need
the child. This also applies to prepare callbacks on the forking
thread after the deadline. Readers that need a rewritten snapshot or an isolated
file table can also return `EAGAIN` until fork completes. A reader
that already owns a descriptor may still wait to retire it, and a
blocking file such as a FIFO still needs a peer. If the requesting thread
exits, it waits for any outstanding isolated read before releasing the
storage used by the request. During a fork, a reader can stop its worker
and let it detach itself. The slot stays reserved until Linux confirms the
thread has exited. If no slot is available, an isolated read can return
`EAGAIN`. The parent callback never waits for a worker. No lock is held
across fork handlers. If lock acquisition times out, private descriptor ownership
changes during fork, or private files (including placeholders for pending
redirects) are still live, the child must `exec` before GPU
use. It leaves inherited files alone because earlier child handlers
may have reused their numbers or acquired record locks.

rocjitsu defers signal delivery while a fixed redirect installs a file and
publishes the result. Retirement of private files can delay
delivery through the native close, including a socket linger wait.
KFD and DRM retirement restores the caller's signal mask when waiting
for a detached daemon connection. When the daemon remains live, a
worker started with the connection can finish unmapping leaked GEM
ranges even if the caller exits. If either daemon worker cannot
start, the first remote KFD open reports the startup error.
Ordinary native redirects, file mappings, resizes and unmaps preserve
the caller’s `SIGSYS` mask during the syscall so an application can handle
a seccomp trap. This applies to forwarded application calls. A handler
that re-enters rocjitsu from a trap on an internal syscall can deadlock.
While a private redirect or native mapping holds interposer locks,
a handler sees native file metadata, including the backing of a
simulated render node. Recursive opens, closes, duplicates, ioctls,
message receipts and mapping changes fail with EBUSY before taking
the locks again. This includes a maps snapshot and closing the last
daemon file, even on an unrelated descriptor. Retry outside the handler.
If a thread exits before reporting a private redirect, cleanup checks
the inode, event identity and access mode for evidence of installation.
Keep the source stable through the redirect when there is no private copy.
Same-inode replacements with indistinguishable properties can leave
the application descriptor assigned to a private owner. Internal file
identity and event probes must be permitted by the syscall policy.
With a full descriptor table and a handled seccomp trap, a fixed native
mapping reserves the original file against interposed closes and
redirects so the caller can run the syscall. A close from the handler
on the reserved file fails with `EBUSY`. During an unlocked public redirect a handler
can open a new file in the vacant target. Operations that need the interrupted
redirect to finish first, such as duplicating its target, return
`EBUSY` on the calling thread. The application must
exclude unobserved changes to that descriptor, such as a raw close.
File mappings defer signals during driver lookup and while draining
active GPU accesses. Live driver updates defer other signals
until driver locks and references have been released. A full-table
fallback can also defer delivery until its worker has finished. These
operations can wait for other threads to release files or locks. On
thread exit, rollback is limited to kernel-selected bare file views
whose address was returned with no intervening host mapping change.
An asynchronous `SIGSYS` handler that exits the thread on return from
`mmap` can leave the new view mapped before rocjitsu learns its address.
On an unreported local fixed map, GPU translations can be restored
if every affected client view remains caller-owned and maps the same
readable and writable shared file bytes. If a page cannot be verified,
the operation retires the affected translations. Other views can
remain mapped to avoid removing a replacement installed
by another thread. If the thread exits before reporting a mapping change,
the daemon client retains the original preview and its growth checks.
Before moving a retained alias it checks the backing file and offset.
If an interrupted resize could have added pages or moved an alias, new
views and growth for that allocation fail with `EAGAIN` until it is
freed. Growth of another mapping also fails if its backing cannot be
distinguished from the affected allocation.

A deferred GPU writeback error belongs to the operation that detached
the file. If a stream close and an independent reopen overlap a fixed
redirect, distinguishing their order can require F_DUPFD_QUERY on a
stable source and target. Without that evidence a stream may miss
the delayed error. Keep both slots stable until the close and
redirect return. Serialize these operations if the comparison is
unavailable.

Only read-only maps and smaps on procfs are eligible for path
rewriting. A regular file or FIFO reached through a link such as
/proc/self/root keeps its original contents and native open semantics.
Requests to create or truncate a file bypass rewriting. If a path
changes filesystems between the initial check and the private open,
rocjitsu refuses to read the new file with EAGAIN.
Exit while returning a native open can leave a descriptor open.
Cleanup avoids closing a possibly reused slot if a close or redirect
was observed. It cannot track descriptor changes that bypass the
interposer.
When publishing a snapshot, rocjitsu defers signals until it detaches
the descriptor and releases the registry and lifecycle locks.

Rewritten procfs snapshots share 128 MiB of virtual address space reserved
in the loaded library. Only the pages used by readers need physical memory.
Reservations use aligned power-of-two groups of 2 MiB blocks. A snapshot
larger than 64 MiB needs the entire pool. A reader returns `ENOMEM`
if it cannot reserve a group of the required size, even if smaller
groups elsewhere are free. Ordinary seekable maps reads without GPU markers do not use this pool.

**After the parent starts a backend, forked children must `exec` before using
rocjitsu.** The child may inherit locks held by threads that no longer exist, so
GPU endpoint opens fail with `ENODEV` until `exec` initializes a fresh context.
This restriction applies to local and daemon clients, including after their GPU
descriptors have been closed. Inheriting real GPU descriptors also prevents
unused-context initialization.

`vfork()` and `posix_spawn()` do not run this child handler and require `exec`
before GPU access. The usual fork/spawn followed by exec, including Python's
`subprocess`, continues to work.

Use daemon mode (`--daemon`) when multiple processes need to share a simulated
GPU. Each client still needs a fresh context: a process forked after its parent
used a backend must exec before attaching to the daemon. These restrictions are
a cooperative API contract; interposition does not prevent raw syscalls or
receiving real GPU descriptors over a Unix socket.

## Command-Line Options

```
Usage: rocjitsu [options] -- <app> [args...]
       rocjitsu [options] --daemon
       rocjitsu --attach <id_or_path> [options] -- <app> [args...]
       rocjitsu ps [--json]
       rocjitsu paths [--json]
       rocjitsu [options] --vfio-socket <path> [--vfio-socket <path> ...]
```

| Option | Description |
|--------|-------------|
| `--config <path>` | Path to simulation config JSON. Cannot be combined with `--profile`. |
| `--profile <name>` | Bundled profile config to run. Defaults to `mi350x` when neither `--config` nor `--profile` is supplied outside attach mode. |
| `--node <id>` | Select a local node from a multi-node system manifest. Legacy `vm.gpu.num_gpus` configs need no node selector. Not available with `--attach` or `dbt_guest` mode. |
| `--exec-mode <mode>` | Override top-level `exec_mode` for this launch. Supported values are `functional` and `clocked`. Not available with `--attach` or `dbt_guest` mode. |
| `--gpus-per-node <n>` | Set `vm.gpu.num_gpus` for legacy configs. With a system manifest, the selected node must already have this GPU count. Not available with `--attach` or `dbt_guest` mode. |
| `--plugin <name>` | Require an execution plugin for this launch, using built-in defaults when the config has no entry for the plugin. Repeatable. Not available with `--attach`, `--vfio-socket`, or `dbt_guest` mode. |
| `--cpu-thread-budget <n>`, `--cpu-thread-budget=<n>` | Replace `cpu_thread_budget` for this launch only; the source JSON is left unchanged. Zero selects automatic sizing. Not available with `--attach`. Dedicated flags win over `--option`, regardless of argument order. |
| `--wait-checking <mode>`, `--wait-checking=<mode>` | Override wait checking for this launch only. `on` enables ordinary checks, `off` disables them, and `all` also enables gfx1250 XCNT checks. The source JSON is left unchanged. Not available with `--attach`. Dedicated flags win over `--option`, regardless of argument order. |
| `--component-config TYPE:KEY=VALUE[,KEY=VALUE...]` | Apply settings to all topology components of the specified type. Repeatable. The last value for a key wins, then top-level CU policies apply. Unavailable with `--attach`, hardware DBT, or an external `simulator_config`. |
| `--option KEY=VALUE`, `-o KEY=VALUE` | Override a supported top-level config value for this launch. Supported keys are `cpu_thread_budget` and `wait_checking`; `--cpu-thread-budget` and `--wait-checking` take precedence. |
| `--env KEY=VALUE` | Add or replace an environment variable for the launched app/debugger. Attach socket lookup uses these child runtime-directory overrides before validating the socket. |
| `--clear-env-vars` | Start the launched app/debugger from a scrubbed environment that keeps only basic process/session variables needed for executable lookup, home/terminal/locale behavior, and temporary files: `PATH`, `HOME`, `TERM`, `USER`, `LOGNAME`, `SHELL`, `LANG`, `LC_ALL`, and `TMPDIR`. Apply `--env` afterward to replace or remove values. |
| `--workdir <dir>` | Change to an existing directory before executing the target. Relative app paths are resolved from this directory. |
| `--gdb` | Run the launched app under `rocgdb`. Unless `--attach` is used, debugger launches implicitly start a daemon so ROCgdb and the inferior share one simulated GPU backend. |
| `--gdb-ex <cmd>` | Add a `rocgdb` command before the program. May be repeated, implies `--gdb`, and runs ROCgdb in batch mode when commands are present. |
| `--thread-budget-table` | Print engine and dispatch allocations without running a VM. |
| `--daemon` | Run in daemon mode: fork a daemon process hosting the simulation engine, then launch the application with the interposer. Without `-- <app>`, runs the daemon server only. |
| `--attach <id_or_path>` | Attach to a running daemon. Use `default` for the current runtime directory, a daemon ID under that runtime directory, a runtime directory path, or a `daemon.sock` path. |
| `--vfio-socket <path>` | Serve a local GPU as a PCI function over VFIO-user. Repeat once per local GPU in ordinal order for a multi-GPU node. The number of sockets must match the selected node's local GPU count, and paths must be distinct. The VMM must share guest RAM through mmap-able file descriptors. |
| `--check-vfio-user` | Exit successfully only when this binary was built with VFIO-user support. |
| `--help`, `-h` | Print usage and exit. |
| `--version`, `-v` | Print version, Git revision, commit date, and commit title, then exit. |
| `ps [--json]` | List live daemon sockets in the current runtime directory. The text output shows the attach target, state, peer PID/UID/GID when available, runtime directory, and socket path. Default and named daemons use stable attach IDs when the attach syntax can name them unambiguously; invocation-scoped daemons and reserved names use their runtime path as the target. `--json` must follow `ps`, as in `rocjitsu ps --json`. |
| `paths [--json]` | Print config/runtime search paths, the daemon socket, and `config_handoff_path`, the process-independent fallback config handoff opened by the interposer when no invocation directory is set. A launch writes its own handoff under `$ROCJITSU_INVOCATION_DIR/config_path` inside the exec'd app. `--json` must follow `paths`, as in `rocjitsu paths --json`. |
| `--` | Separator between rocjitsu options and the target application command line. |

When `--attach` is combined with `--clear-env-vars` and no child runtime override remains, rocjitsu keeps the launcher-selected daemon by exporting the resolved invocation directory. An explicit empty `--env ROCJITSU_RUNTIME_DIR=` follows the normal child fallback through `XDG_RUNTIME_DIR` and then `/tmp/rocjitsu-<uid>`.

### Usage Examples

```bash
# Local mode with a bundled profile
rocjitsu --profile mi350x -- ./app

# Local mode with an explicit config
rocjitsu --config configs/gfx950_mi350x_kmd.json -- ./app

# Inspect runtime and config locations
rocjitsu paths --json

# List live daemons you can pass to --attach
rocjitsu ps
rocjitsu ps --json

# Show launch-time CPU thread allocation without starting a VM
rocjitsu --profile mi350x --cpu-thread-budget 8 --thread-budget-table

# Override app environment and working directory
rocjitsu --profile mi350x --env HIP_VISIBLE_DEVICES=0 --workdir /tmp/run -- ./app

# Debug through ROCgdb; this implicitly starts a daemon unless --attach is used
rocjitsu --profile mi350x --gdb-ex 'break add_one' --gdb-ex run -- ./app

# Propagate the app's exit status from a scripted ROCgdb run
rocjitsu --profile mi350x --gdb-ex run --gdb-ex 'quit $_exitcode' -- ./app

# Daemon mode: fork daemon + launch app
rocjitsu --daemon --config configs/gfx950_mi350x_kmd.json -- ./app args...

# Daemon-only: run server (no app launched)
rocjitsu --daemon --config configs/gfx950_mi350x_kmd.json

# Multi-node manifest: start one daemon per local node with a distinct runtime
ROCJITSU_RUNTIME_DIR=/tmp/rocjitsu-node-a \
  rocjitsu --daemon --config configs/system_manifest.json --node node-a
ROCJITSU_RUNTIME_DIR=/tmp/rocjitsu-node-b \
  rocjitsu --daemon --config configs/system_manifest.json --node node-b

# Connect a client to a specific node daemon
rocjitsu --attach /tmp/rocjitsu-node-a -- ./rank0

# Attach to the daemon in the current runtime directory
rocjitsu --attach default -- ./app

# Attach to a running daemon while validating an explicit config. The client
# still uses the daemon's already-running machine.
rocjitsu --attach /run/user/$UID/rocjitsu --config configs/gfx950_mi350x_kmd.json -- ./app

# Serve the gfx1250 PCI function to a VMM
rocjitsu --config configs/gfx1250_mi455x.json \
  --vfio-socket /tmp/rocjitsu-vfio/vfio-user.sock

# Argument-order example: this fixture has synthetic PCI IDs and is not a guest profile
rocjitsu --config tests/fixtures/fabric_node_projection.json --node tray7 \
  --vfio-socket /tmp/rocjitsu-vfio/gpu0.sock \
  --vfio-socket /tmp/rocjitsu-vfio/gpu1.sock
```

See [QEMU VFIO-user compute](qemu-vfio.md) for the supported guest contract and
launcher.

### Daemon lifecycle and process cleanup

Daemon-only mode (`rocjitsu --daemon --config ...`) runs the daemon in the
foreground process. It owns the simulation engine directly, handles `SIGINT` and
`SIGTERM`, stops the daemon object, and exits. A service manager or test harness
that starts this form should wait for that foreground process like any other
server.

Daemon launch mode (`rocjitsu --daemon --config ... -- ./app`) forks one daemon
child, waits until the child reports that the socket is ready, and then `exec`s
the application in the original process. If the daemon fails before it is ready,
the launcher kills and `waitpid`s the child before returning an error. Once the
application has been exec'd, the daemon child has `PR_SET_PDEATHSIG` set to
`SIGTERM`, so the kernel terminates the daemon when the application process
exits. The daemon's exit status is then collected by whichever process adopts
it, usually PID 1 or a supervising child subreaper. A supervisor that runs
repeated launches and adopts rocJITsu daemon children must reap them with
`waitpid`; otherwise an exited daemon can remain visible as a zombie until that
supervisor collects it. If the daemon exits first, daemon-client disconnect
handling terminates the interposed client process. In either direction,
rocJITsu does not leave a live launcher-owned daemon behind.

The runtime files are separate from process lifetime. Launches that `exec` an
application cannot run C++ cleanup after a successful `exec`, so rocJITsu writes
per-invocation files under a reserved `invocations/<pid>` runtime directory and
later reclaims stale invocation directories opportunistically. The reaper removes
only numeric directories under `invocations/` whose PID no longer exists and
does not follow symlinks; named daemon directories directly under the runtime
root are left alone.

### Attach mode and runtime state

`rocjitsu --attach <id_or_path>` does not create or reconfigure a daemon. It
starts the application with the interposer and points it at one existing daemon
socket. `default` selects the current runtime directory, resolved from
`ROCJITSU_RUNTIME_DIR`, then `$XDG_RUNTIME_DIR/rocjitsu`, then
`/tmp/rocjitsu-<uid>`. Any other identifier selects a subdirectory under that
runtime directory. A path selects that runtime directory directly; for example,
`--attach ./daemon.sock` selects a socket in the current directory while bare
`--attach daemon.sock` is treated as a daemon ID. A path ending in `daemon.sock`
selects its parent directory. Use `rocjitsu ps` to list live attach targets in
the current runtime directory, and use `rocjitsu paths` or `rocjitsu paths
--json` to inspect the default paths. Daemons created for a single launcher
invocation are listed with their runtime directory path as the attach target
because they do not have a stable bare ID. A daemon in a child directory named
`default` is also listed by path because `--attach default` is reserved for
the default daemon socket in the runtime directory itself. Flag-like child
names such as `--daemon` are likewise listed by path because they would
otherwise be parsed as launcher flags.

Linux pathname Unix sockets are limited to 107 bytes. `rocjitsu ps` probes
using the runtime-directory spelling in the current environment, so it may find
a daemon through a short relative path or symlink even when the normalized
display path is longer. Until attach mode uses an fd-based handoff, choose a
physical runtime directory whose `<runtime>/daemon.sock` path fits that limit
for clients you plan to attach; otherwise the attached application can fail
when it first opens `/dev/kfd` with `ENAMETOOLONG`.

`--attach --clear-env-vars` still uses the daemon socket selected by the
launcher. If the child environment has no runtime-directory override, attach
exports the launcher's resolved runtime directory to the interposer. An explicit
`--env ROCJITSU_RUNTIME_DIR=` is a child override: it clears that variable for
attach lookup, so selection falls through to the child `XDG_RUNTIME_DIR` and
then `/tmp/rocjitsu-<uid>`.

The daemon has already built its machine from the config it was started with.
For that reason, attach rejects launch-only settings that would otherwise mutate
the machine being built, including `--profile`, `--node`, `--exec-mode`,
`--gpus-per-node`, `--plugin`, `--cpu-thread-budget`, and `--wait-checking`.
`--attach <target> --config <path>` validates the named config, but it does not
write a per-PID config handoff and does not change the running daemon's config.
The attached client gets its active machine state from the daemon it connects to.

The only shared state selected by attach is the runtime directory and its
well-known daemon socket. The default runtime directory is selected from
`ROCJITSU_RUNTIME_DIR`, then `$XDG_RUNTIME_DIR/rocjitsu`, then
`/tmp/rocjitsu-<uid>`. `--attach` selects `default`, an ID under that default,
or an explicit runtime/socket path. To attach a second client to a daemon
started by `rocjitsu --daemon -- ./app`, pass the full path to that launch's
invocation directory, for example `<runtime>/invocations/4242` for an app with
PID 4242. A bare `--attach 4242` looks for a named daemon at
`<runtime>/4242/daemon.sock`, and `--attach invocations/4242` resolves relative
to the client's working directory. To run independent daemons for the same user,
give each session its own runtime directory and pass that path to `--attach`.
Daemon launch mode passes the exact daemon PID to the exec'd client for ptrace
authorization. Plain attach mode cannot know a launcher-owned daemon PID, so
after the daemon handshake it trusts the same-user socket peer in the selected
runtime directory. A nested `rocjitsu` command still chooses its own launch
mode: without `--attach`, it starts a new independent simulation instead of
joining the parent daemon.

Batch debugger launches return ROCgdb's exit status by default. Use
`--gdb-ex 'quit $_exitcode'` after `--gdb-ex run` when a script should receive
the debuggee's exit status instead.

The daemon reads host execution settings from its own simulation config.
For example, `"host_cpu_level": "scalar"` in the config passed to
`rocjitsu --daemon --config machine.json` selects the baseline implementations
for that daemon and its attached clients.

## Architecture

```
Client Process (HIP application)          Daemon Process
+-----------------------------------+     +-----------------------------------+
| HIP Runtime                       |     | SimulationEngine (background)     |
| ROCR (HSA Runtime)                |     |   VirtualMachine (topology root)  |
| libhsakmt (KFD thunk)             |     |     SoC -> XCD -> CP, CUs, L2     |
|   |                               |     |   SimulatedDriver (KFD ioctls)    |
|   v                               |     |     EventState, allocations       |
| LD_PRELOAD interposer             |     +-----------------------------------+
|   |-- open("/dev/kfd")            |                    |
|   |     RemoteDriver (RPC stub) --+----- Unix socket --+
|   |-- ioctl(kfd_fd, ...)          |     (RPC_IOCTL)
|   |-- mmap(drm_fd, offset)        |     (RPC_MMAP + SCM_RIGHTS)
|   |-- close(kfd_fd)               |     (RPC_CLOSE)
|   `-- madvise/mprotect/munmap     |
+-----------------------------------+
```

### Ownership Chain

```
rj_vm_t (C API handle)
  |-- engine (unique_ptr<SimulationEngine>)
  |     `-- topology
  |           `-- root (unique_ptr<VirtualMachine>)
  |                 |-- SoC (adopted children: XCD, GpuMemory, ...)
  |                 `-- driver_ (unique_ptr<SimulatedDriver>)
  `-- engine_config
```

No circular ownership. Destroying `rj_vm_t` destroys the engine, which
destroys the topology root (VirtualMachine), which destroys the driver.

### Process Modes

| Mode | Entry Point | Driver | Engine |
|------|------------|--------|--------|
| Local | `rocjitsu -- ./app` | SimulatedDriver (in-process) | Background thread |
| Daemon (server) | `rocjitsu --daemon -- ./app` | SimulatedDriver (in-process) | Background thread |
| Daemon (client) | LD_PRELOAD interposer | RemoteDriver (RPC stub) | In daemon process |
| VFIO-user server | `rocjitsu --config ... --vfio-socket ...` (repeat per local GPU) | Guest AMDGPU driver through PCI/VFIO | rocjitsu process |

## RPC Protocol

### Message Format

All messages use a fixed 16-byte header followed by an opcode-specific payload.

| Byte offset | Type | Field | Meaning |
| --- | --- | --- | --- |
| 0 | `uint16_t` | `opcode` | Operation number |
| 2 | `uint16_t` | `reserved` | Must be zero |
| 4 | `uint32_t` | `request_id` | ID echoed by the response |
| 8 | `uint32_t` | `payload_bytes` | Number of bytes following the header |
| 12 | `int32_t` | `result` | Zero in requests, return code in responses |

Fields use native byte order. For an allocation decision, set `opcode` to 9
(`RPC_ACCEPT_ALLOCATION`) or 10 (`RPC_ABORT_ALLOCATION`), copy the full
`request_id` from the offer and set the other fields to zero.

### Opcodes

| Opcode | Direction | Payload | Backing descriptor |
|--------|-----------|---------|--------------------|
| `RPC_HANDSHAKE` | C->D->C | `RpcHandshakeResponse`, KFD and DRM paths, then additional GPU records | No |
| `RPC_CLOSE` | C->D->C | None | No |
| `RPC_MMAP` | C->D->C | `RpcMmapRequest` / `RpcMmapResponse` | Optional |
| `RPC_HOST_VMA_REPLACED` | C->D->C | `RpcHostVmaReplacedRequest` | No |
| `RPC_MUNMAP` | C->D->C | `RpcMunmapRequest` | No |
| `RPC_IOCTL` | C->D->C | `RpcIoctlRequest` + raw args + inlined arrays | Optional |
| `RPC_ACCEPT_ALLOCATION` | D->C | Allocation, IPC import or dma-buf export arguments | Yes |
| `RPC_ACCEPT_ALLOCATION` | C->D->C | Accept the backing, then acknowledge | No |
| `RPC_CHECK_ALLOCATION` | C->D->C | One `uint64_t` handle | No |
| `RPC_ABORT_ALLOCATION` | C->D->C | Reject the backing, then acknowledge | No |
| `RPC_GEM_VA` | C->D->C | `RpcGemVaRequest` | On MAP |

### Embedded Pointer Serialization

KFD ioctls like `WAIT_EVENTS`, `MAP_MEMORY_TO_GPU`, and
`GET_PROCESS_APERTURES_NEW` contain pointer fields that reference inline
arrays. The client serializes these by inlining the pointed-to array after
the struct. The daemon reconstructs the pointer to its local buffer. The
client saves and restores original pointers across the RPC round-trip.

### File Descriptor Passing

Backing descriptors (memfds or fallback socket tokens) are passed via
`sendmsg()`/`recvmsg()` with `SCM_RIGHTS` ancillary data.
This is the standard Unix mechanism for cross-process file descriptor
sharing (same pattern as QEMU vhost-user and CRIU).

Backing descriptors have different lifetimes depending on the reply.

- `RPC_ACCEPT_ALLOCATION` replies to `ALLOC_MEMORY`, `IPC_IMPORT_HANDLE` and
  `EXPORT_DMABUF` carry the ioctl arguments and a provisional descriptor. Under
  protocol 10 the next request on the connection must be `RPC_ACCEPT_ALLOCATION`
  or `RPC_ABORT_ALLOCATION`. Send only the header with the original request ID.
  Read the matching acknowledgement before sending another request.
- For an allocation or import, the acknowledgement has no payload. Acceptance
  claims the GPU range. The client keeps the descriptor until free or driver
  cleanup. Rejection or disconnect before acceptance releases the allocation and
  preserves the previous access policy.
  The IPC import offer appends a `uint64_t` reservation size to the ioctl
  arguments. An external file may since have grown. Before an anonymous
  fixed mapping reuses a cached backing, opcode 11 (`RPC_CHECK_ALLOCATION`)
  checks for a sibling free. Its empty reply has result 1 for a live
  handle or 0 for an absent or provisional handle.
- For a dma-buf export, successful acceptance commits the sharing policy. The
  acknowledgement header is followed by one `uint32_t` of mapping flags for
  later PRIME imports. Rejection or a negative acceptance result has no payload.
  Discard the provisional descriptor on failure.
- The 16-byte `RPC_MMAP` response contains the daemon address and
  a 64-bit `first_new_page`. Zero requires no check or decision.
  The low 63 bits of a nonzero value are a one-based page index.
  Bit 63 means the backing already permits device or shared writes.
  For this fixed mapping at the explicit allocation address, check
  pages from that index which have never been mapped at the
  reservation. On a conflict, preserve the CPU bytes and return
  `EAGAIN`. Send the same decision as for initialization but never
  copy to the backing. Queues with existing grants can proceed.
  With bit 63 clear, a nonzero value reserves pages from that index
  in an unshared, explicitly addressed, host-visible backing. Only
  a fixed view at the allocation address can initialize it. Preserve
  each resident page in full, even if the requested view ends partway
  through a page. USERPTR promotion also preserves full pages and
  requires uniform, readable CPU permissions across the range. Before
  exposing those offsets elsewhere, including by growing or cloning
  a shared alias, check the reservation for resident private bytes.
  If present, abort with `EAGAIN` and map those pages at the
  allocation address first.
  An alias can have writes even after unmap. If a later fixed view
  finds private CPU bytes at offsets that another view has exposed,
  abort with `EAGAIN`. Save and release the conflicting CPU pages
  before retrying. FMM mappings at their original offset already
  replaced the reservation and cannot supply initial bytes again.
  While initialization is possible, a sibling gets `EAGAIN` until
  the allocating session accepts a full-length fixed `RPC_MMAP`
  at the allocation address. Previews and local FMM or `mremap`
  coverage cannot complete that step. If the allocating session
  closes first, the sibling gets `ESTALE`. Free the
  allocation and create a new one in the surviving session.
  Competing render views, device grants, event adoption, sharing and
  free return `EAGAIN` until completion. Send `RPC_ACCEPT_ALLOCATION`
  after successful mapping or `RPC_ABORT_ALLOCATION` on failure, with
  the mmap request ID and no payload. Wait for the matching empty
  acknowledgement. An abort permits a retry. Only acceptance of a fixed
  view at the reservation advances the prefix. Losing the connection with an offer
  outstanding leaves the previous prefix in force. Optional reply
  descriptors are temporary aliases of allocation, doorbell or event-page
  backing. `RemoteDriver::mmap` closes the received alias on every exit, including
  size-check and mapping failures. If the reply has no descriptor, it borrows
  the stored allocation or import descriptor and leaves that descriptor open.
- `RPC_GEM_VA` MAP requests: the client sends the PRIME-imported backing to the
  daemon. The daemon retains its mapping until UNMAP or process close, after its
  GPU page-table entries have been removed.
- KFD `GET_DMABUF_INFO` and `IMPORT_DMABUF` requests each carry one backing
  descriptor. The query reports the original VRAM or GTT placement and zero
  bytes of graphics metadata. Tagged VRAM reports the original exporting GPU
  ID even after the allocation is freed or re-exported. Older flags-only VRAM
  reports the first configured GPU ID. Untagged files default to GTT.
  Imports require backing sealed against shrink and an eight-byte aligned GPU
  VA. For a nonzero GPU VA the daemon maps a shared host view as uncached GTT. For a
  read-only rocjitsu PRIME export the daemon uses a temporary read-write
  descriptor for that mapping. It retains the public access mode for DMA-BUF
  and IPC re-export, and keeps the backing until free or process close.

### Thread Safety

The client serializes each request and reply with `rpc_mutex_`. For
`WAIT_EVENTS`, it sends zero-timeout polls to the daemon and releases
the mutex between polls. It waits up to 5 ms on the `wait_closed_`
condition variable. `request_close` wakes all pollers.

## Memory Sharing

The socket client and daemon share backing storage. The daemon creates an
internal CPU view at an address chosen by the host. The client's CPU address,
the daemon's CPU address and the GPU virtual address can differ. The simulated
GPU resolves addresses in AQL packets, kernel arguments and queues through
the process's GPU page tables.

### Allocation Flow

A socket allocation that returns backing uses the following sequence.

```
Client                                      Daemon
------                                      ------
Reserve the client address range
ALLOC_MEMORY(request_id)              --->  Create backing and an internal CPU view
                                      <---  RPC_ACCEPT_ALLOCATION + fd (SCM_RIGHTS)
Copy resident USERPTR pages and remap if needed
RPC_ACCEPT_ALLOCATION(same request_id) --->  Commit allocation
                                      <---  Acknowledge acceptance
For a promoted USERPTR
RPC_HOST_VMA_REPLACED                 --->  Update policy at the original CPU address
                                      <---  Acknowledge replacement
Publish handle and register range

For an ordinary CPU mapping
mmap(drm_fd, MAP_FIXED, offset)        --->  Look up the existing view
                                      <---  First new page + optional temporary fd
Try to map the backing
If first_new_page is nonzero, send one decision with the mmap request ID
  On success, RPC_ACCEPT_ALLOCATION      --->  Retain the initialized view
  On failure, RPC_ABORT_ALLOCATION       --->  Allow a retry
                                      <---  Empty acknowledgement
On successful fixed replacement
RPC_HOST_VMA_REPLACED                 --->  Update policy for the replaced CPU range
                                      <---  Acknowledge replacement
Close any temporary fd

MAP_MEMORY_TO_GPU                     --->  Install GPU mappings on requested devices
```

After the acceptance acknowledgement for a promoted USERPTR, send
`RPC_HOST_VMA_REPLACED` with the original CPU address, allocation length
and `preserve_userptr_handle` set to the accepted handle. The GPU address
may be different.

If preparation fails, the client sends `RPC_ABORT_ALLOCATION` with the
original request ID and waits for the acknowledgement. A disconnect before
acceptance also discards the pending allocation. No other request may
intervene on that connection.

The private helper sizes ordinary memfds when its inherited hard file limit
allows. Larger allocations use System V shared RAM retained by Unix socket
tokens, which travel through the same `SCM_RIGHTS` path. The mapping and metadata
adapters support both representations; tokens require those adapters and do not
support `pread`/`pwrite`. The PCI `VramStore` uses separate file-backed storage.
See [memory backing](memory-backing.md) for keeper-lifetime and credential
constraints, the same-UID trust assumption, and shared-memory budgets.

### GPU Access

The daemon reserves the address range while the client prepares the backing.
Acceptance makes the handle available and commits the automatic address
cursor. CPU mappings alone do not grant GPU access. Before submitting work
that uses the allocation, the client must map it with `MAP_MEMORY_TO_GPU`.

### USERPTR Sharing

For USERPTR allocations (ring buffer, rptr/wptr), the client receives the
daemon's backing descriptor, copies committed pages via mincore, then MAP_FIXED
replaces the anonymous pages with shared backing. The interposer suppresses
MADV_HUGEPAGE and MADV_DONTFORK on GPUVM addresses to prevent kernel 6.17
shmem fault failures.

### Trust Model

The RPC protocol assumes a trusted, version-matched client (i.e., the
same rocjitsu build on both sides). The handshake rejects version
mismatches, but payload contents are not validated beyond size checks.
Untrusted or adversarial clients are out of scope.

## Transport Layer

### Abstract Interface

```cpp
class Transport {
public:
  virtual bool send(const void *data, size_t len) = 0;
  virtual bool recv(void *data, size_t len) = 0;
  virtual ssize_t send_with_handle(const void *data, size_t len, int handle) = 0;
  virtual ssize_t recv_with_handle(void *data, size_t len,
                                   int *handle_out, size_t *num_handles) = 0;
  virtual void close() = 0;
};
```

### Unix Implementation

`UnixTransport` wraps a Unix domain socket with SCM_RIGHTS for handle passing.
Static factory methods:

- `UnixTransport::listen(endpoint)` --- create a listening socket
- `UnixTransport::connect(endpoint)` --- connect to a daemon
- `transport->accept()` --- accept a client connection

The endpoint is `$XDG_RUNTIME_DIR/rocjitsu/daemon.sock` by default.

### Platform Portability

The transport abstraction enables future Windows support:

- Unix: Unix domain socket + SCM_RIGHTS
- Windows: Named pipe + DuplicateHandle

The RPC message format (header + payload) is platform-independent. Only the
transport and shared-memory handle mechanism change per platform.

## Event System

### Auto-Reset Semantics in Daemon Mode

In daemon mode, WAIT_EVENTS uses timeout=0 polling via RPC. Multiple client
threads poll the same event independently. Auto-reset is skipped on timeout=0
polls to prevent one poller from "stealing" the event signal from others.
This matches the real kernel's behavior where `wake_up_all()` wakes all
waiters simultaneously.

### Shutdown Sequence

1. ROCR calls SET_EVENT on wake signals during `AsyncEventsControl::Shutdown()`
2. All client-side pollers see the event (no auto-reset on polls)
3. ROCR's async threads exit their loops, thread joins succeed
4. ROCR calls DESTROY_QUEUE, DESTROY_EVENT, close(kfd_fd)
5. `RemoteDriver::close()` sends RPC_CLOSE to daemon
6. Daemon calls `SimulatedDriver::close()` -> `notify_closing()`

### Host Signal Waits

HIP waits for kernel completion with an active HSA signal wait by default.
For the GPU-only signals HIP creates, ROCr spins in user space without making
a syscall. In local mode that spin occupies a host core for the whole
simulated kernel, competing with the engine threads for the same cores.

The interposer exports `hsa_signal_wait_scacquire`, `hsa_signal_wait_relaxed`
and the deprecated `hsa_signal_wait_acquire`. When the active driver is the
in-process `SimulatedKfd`, these waits sleep on a process-wide notifier
(`HostSignalWaitNotifier`), a generation counter with a condition variable.
The simulated KFD bumps that notifier on every interrupt and on every SDMA
signal decrement. The command processor raises an interrupt after every
signal-decrementing AQL completion (dispatch, barrier), including GPU-only
signals whose event id is zero. SDMA interrupts only for signals with an event
id, so its packet processor reports each signal decrement separately. A 1 ms
poll interval bounds the latency for values that another host thread stores,
which never notify. Remote (daemon) and guest drivers complete signals in
another process, so those modes always forward to ROCr. Only ROCr's own wait
checks ROCr's signal wait watchdog, so every wait also forwards unless the
loaded runtime is known to have the watchdog disabled. ROCr reads
`HSA_SIGNAL_WAIT_ABORT_TIMEOUT` each time `hsa_init()` loads the runtime. The
interposer exports `HSA_AMD_TOOL_PRIORITY`, so ROCr treats it as a loaded tool:
it calls the interposer's `OnLoad` while loading the runtime, after reading the
variable, and its `OnUnload` when the last reference is released, however the
client reached `hsa_init()`, including through `dlsym()` on a handle to ROCr.
`OnLoad` records the value and `OnUnload` forgets it; neither calls into ROCr.
Setting the variable only around `hsa_init()` therefore keeps the watchdog,
and a new value takes effect after `hsa_shut_down()` and a new `hsa_init()`.
Waits forward when ROCr skips loaded tools, as it does when a rocprofiler-sdk
tool is active. A thread cancelled during a sleeping wait releases the
notifier's lock and registration. ROCr's internal waits, such as its async
event handler and internal blit copies, call ROCr directly and keep ROCr's own
wait, as do `hsa_amd_signal_wait_any` and `hsa_amd_signal_wait_all`, which are
not overridden.

The `RJ_HOST_SIGNAL_WAIT` environment variable selects the behaviour:

| Value | Behaviour |
| --- | --- |
| `sleep` (default) | Sleep until a simulated completion or the poll interval. |
| `spin` | Forward every wait to ROCr unchanged (previous behaviour). |

Any other value terminates the process with a diagnostic on its first signal
wait. The mode changes only how host threads wait, not how the simulator
executes work. A program whose host thread submits work synchronously
simulates identically in both modes. When the simulated timeline depends on
when the host submits work, such as a runtime copy overlapping a kernel, the
wake-up latency of `sleep` shifts that timing the way any host jitter does.

Use `spin` when tracing HSA calls with an API tracer that wraps ROCr's API
table, such as ROCTracer. A sleeping wait never calls ROCr's wait and samples
the signal through ROCr's `hsa_signal_load_scacquire` or
`hsa_signal_load_relaxed`, so the tracer records no callbacks for the
`hsa_signal_wait_*` call and one load callback for each sample. With `spin`
it records each wait's entry and exit and no extra loads. An active
rocprofiler-sdk tool makes ROCr skip loaded tools, so waits already forward.

## Descriptor ownership

Allocate a backing into a vacant slot and register its owner with
`PrivateKfdFd` before publishing it. A preferred high slot may be
unavailable. The interposer protects live private descriptors from
application closes regardless of their number.

An idle private backing can move when an application redirects its
descriptor with `dup2` or `dup3`. Protect the number while a host call
uses it. For a managed backing, `SimulatedKfd::replace_backing_fd` holds
the allocation lock through relocation. Update every index and cached
descriptor before releasing that lock, including the imported buffer
records and the GPU's canonical doorbell descriptor. A failed redirect
leaves the original owner and indexes intact.

When the caller has exhausted its file descriptors, a Linux worker can
read procfs, validate and install a fixed mapping or send a keeper
request through a separate file table. This fallback requires
`close_range(CLOSE_RANGE_UNSHARE)`. Linux can flush copies of unrelated
files when it drops them. Check the files the kernel may copy and
return `EMFILE` on FUSE, overlay, network or unrecognized filesystems.
An overlay can forward a flush to a remote file. On recognized mounts
reject block devices and unknown character devices by device number.
This check uses `statmount` by descriptor where available. Otherwise
it accepts vacant slots, kernel-generated names for anonymous files,
the usual null and zero devices, and private `/proc/self/fdinfo`
readers used to identify eventfds. Unknown mounts can prevent the
fallback even on local storage. The check assumes the standard Linux
mount layout. It never queries a filesystem server with `fstatfs`.
During capture, interposed opens, receives and new redirects cannot
install files. Check the possible sources of earlier fixed redirects
before the targets. If a native open or receive is already in flight
or a pending source cannot be classified, return `EBUSY`. Raw
syscalls and libc internals outside these hooks can bypass the check.
Keep a spare descriptor or serialize those changes if a flush could
block. Parsing and heap allocation for procfs reads stay on the caller.
A rewritten maps file can be prepared privately and delivered read-only
even if only a standard slot is free. If substituting the caller's
task ID would exceed Linux's pathname limit and the isolated reader
has only one slot, the reader uses a private working directory.
Denying `unshare(CLONE_FS)` or `fchdir` can cause `EMFILE` for these paths.

When a read-only PRIME export outlives the GEM handle and the table
cannot hold both the pin and the upgrade, retain the file in the
worker's table and reopen it in the caller's vacated slot. Preserve
the exported GPU and cache policy. For a System V segment, either
token pins the object. Confirm the keeper grants write access to that
same segment at import and retain the original pin if only one slot
fits. The daemon verifies the grant independently when it receives
the token. The kernel still checks IPC permissions on every attach.
Direct mappings keep the public descriptor's original access.
The keeper can relay a public export through one private socket when
only standard slots remain for the delivered file.

If both procfs readers are unavailable due to descriptor contention
or exhaustion, Linux 5.14 and later can test write access with
`MADV_POPULATE_WRITE`. This can fault in one host page or break
copy-on-write. Only a successful call confirms access, and only
through the end of that page. Failure leaves permission unknown.

The loaded image reserves 32 MiB of virtual address space for
16 worker stacks so that concurrent
mappings cannot replace a stack in a hole in a GPU reservation. The
caller releases the resident stack pages after kernel thread exit.
Isolated readers run detached. Reclamation requires a signal-0 probe
of the worker TID to return ESRCH. A denied probe or a reused TID
can delay reclamation and subsequent operations can return EAGAIN.
One slot is reserved for VM permission and identity queries. They
serialize when they need this slot. Other operations return `EAGAIN`
if all 15 general slots are busy.

## Limitations

### Kernel 6.17 shmem Bug

MAP_SHARED at GPUVM addresses can trigger SIGBUS on kernel 6.17 due to a
shmem large folio regression. The interposer suppresses MADV_HUGEPAGE and
MADV_DONTFORK on GPUVM addresses as a workaround. Upstream fixes are in
kernel 6.12.59+ and 6.15+.

## File Map

| File | Role |
|------|------|
| `rpc.h` | Protocol types, send/recv helpers |
| `transport.h/.cpp` | Abstract transport + Unix socket implementation |
| `remote_driver.h/.cpp` | Client-side RPC stub |
| `simulated_kfd.h/.cpp` | KFD ioctl dispatch, allocation table, events |
| `interposer.cpp` | LD_PRELOAD syscall intercepts |
| `events.h/.cpp` | KFD event subsystem (create, set, wait, destroy) |
| `host_signal_wait.h/.cpp` | Sleeping host HSA signal waits woken by simulated completions |
| `tools/rocjitsu/main.cpp` | CLI entry point, RPC dispatch loop (daemon mode) |
| `tests/daemon_test.cpp` | Gtest fixture for daemon end-to-end tests |
| `virtual_machine.h/.cpp` | VM component owning SoC and driver |

## Future Work

- **Windows**: Named pipe transport, KMD escape driver backend
- **RDMA**: Rack-scale transport for distributed simulation
- **Platform-independent commands**: Abstract command enum for cross-platform
