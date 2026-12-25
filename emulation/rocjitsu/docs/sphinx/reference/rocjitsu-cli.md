---
myst:
    html_meta:
        "description": "rocjitsu CLI reference covering command-line options, execution modes, environment variables, socket path resolution, RPC opcodes, and daemon lifecycle."
        "keywords": "rocjitsu, CLI, ROCm, daemon, attach, local, RPC, environment variables, socket, GPU emulation"
---

# rocjitsu CLI reference

The `rocjitsu` command is the primary entry point for running applications on a simulated GPU. It supports local, daemon, attach, and VFIO-user modes and manages the relevant simulation engine and transport.

For details on how KMD emulation and the interposer layer work, see [GPU virtual machine design](/conceptual/gpu-vm-design.md).

## Command-line options

``` text
rocjitsu [--config <config.json>|--profile <name>] [--daemon] [--] <app> [args...]
rocjitsu --attach <id_or_path> [--config <config.json>] -- <app> [args...]
rocjitsu [--config <config.json>|--profile <name>] [--node <id>] --vfio-socket <path> [--vfio-socket <path> ...]
rocjitsu ps [--json]
rocjitsu paths [--json]
```

| Option | Description |
| --- | --- |
| `--config <path>` | Path to the simulation configuration JSON file. Cannot be combined with `--profile`. |
| `--profile <name>` | Bundled profile config to run. Defaults to `mi350x` when neither `--config` nor `--profile` is supplied outside attach mode. |
| `--node <id>` | Select a local node from a multi-node system manifest. Legacy `vm.gpu.num_gpus` configs need no node selector. Not available with `--attach` or `dbt_guest` mode. |
| `--exec-mode <mode>` | Override top-level `exec_mode` for this launch. Supported values are `functional` and `clocked`. Not available with `--attach` or `dbt_guest` mode. |
| `--gpus-per-node <n>` | Set `vm.gpu.num_gpus` for legacy configs. With a system manifest, the selected node must already have this GPU count. Not available with `--attach` or `dbt_guest` mode. |
| `--plugin <name>` | Require an execution plugin for this launch, using built-in defaults when the config has no entry for the plugin. Repeatable. Not available with `--attach`, `--vfio-socket`, or `dbt_guest` mode. |
| `--daemon` | Run in daemon mode: fork a daemon process hosting the simulation engine, then launch the application with the interposer. Without `-- <app>`, runs the daemon server only (no application is launched). |
| `--attach <id_or_path>` | Attach to a running daemon. Use `default` for the current runtime directory, a daemon ID under that runtime directory, a runtime directory path, or a `daemon.sock` path. |
| `--vfio-socket <path>` | Serve a local GPU as a PCI function over VFIO-user. Repeat once per local GPU in ordinal order for a multi-GPU node. The socket count must match the selected node's local GPU count, and paths must be distinct. Requires a build configured with `ROCJITSU_ENABLE_VFIO=ON` and a VMM that shares guest RAM through mmap-able file descriptors. |
| `--cpu-thread-budget <n>` | Override the launch's CPU thread budget without rewriting the source config. Zero selects automatic sizing. Not available with `--attach`. |
| `--wait-checking <off|on|all>` | Override wait-checking for this launch without rewriting the source config. Not available with `--attach`. |
| `--component-config TYPE:KEY=VALUE[,KEY=VALUE...]` | Apply settings to every component of the specified type. Repeatable. Top-level CU policies apply last. Unavailable with `--attach`, hardware DBT, or an external `simulator_config`. |
| `--thread-budget-table` | Print engine and dispatch thread allocations for the selected config, then exit without launching an application. |
| `--check-vfio-user` | Exit successfully only when the selected binary includes VFIO-user support. |
| `ps [--json]` | List live daemon sockets in the current runtime directory. Text output shows the attach target, state, peer PID/UID/GID when available, runtime directory, and socket path. Default and named daemons use stable attach IDs when the attach syntax can name them unambiguously; invocation-scoped daemons and reserved names use their runtime path as the target. |
| `paths [--json]` | Print the default runtime directory, daemon socket, and config handoff path in text or JSON form. |
| `--help`, `-h` | Print usage information and exit. |
| `--version`, `-v` | Print the version string and exit. |
| `--` | Separator between rocjitsu options and the target application command line. |

## Execution modes

### Local mode

``` bash
rocjitsu --config configs/gfx950_mi350x_kmd.json -- ./app
```

The simulator runs in-process. `rocjitsu` sets `LD_PRELOAD` and calls `execve` on the target application. The interposer routes `/dev/kfd` operations to a `SimulatedDriver` within the same process, and a background thread runs the simulation engine.

This mode corresponds to `RJ_VM_MODE_LOCAL` in the C API.

### Daemon mode

``` bash
# Fork daemon + launch application
rocjitsu --daemon --config configs/gfx950_mi350x_kmd.json -- ./app args...

# Daemon-only (no application launched)
rocjitsu --daemon --config configs/gfx950_mi350x_kmd.json
```

A child daemon process is forked to host the simulation engine and `SimulatedDriver`. The parent then `execve`'s the target application with `LD_PRELOAD` set. Client processes communicate with the daemon over a Unix domain socket using the RPC protocol described below.

GPU memory allocations use backing descriptors shared between the daemon and client processes via `SCM_RIGHTS`. These descriptors are ordinary memfds, or socket tokens retaining System V shared RAM when an allocation exceeds the private memory helper's inherited hard file-size limit. The client and daemon can map the shared storage at different CPU addresses. After the client accepts the backing, `MAP_MEMORY_TO_GPU` installs GPU translations to the daemon's view.

This mode corresponds to `RJ_VM_MODE_DAEMON` in the C API. It supports multi-process workloads such as PyTorch, `torchrun`, `torch.distributed`, and RCCL.

The daemon hosts one shared simulation engine. A fatal instruction decode or execution failure stops that engine and disconnects every client, including clients whose GPU work is valid. The affected queue cancels its outstanding dispatches without publishing successful kernel or barrier completion. Runtime acceptance of a queue-error notification does not recover the engine; a debugger-owned illegal-instruction stop can still be repaired and resumed.

After a successful KFD open, any daemon disconnect terminates the attached native process via `_Exit(EXIT_FAILURE)`. This includes an orderly daemon stop or restart while clients are idle or doing only host work, even after their GPU work has finished. `_Exit` skips `atexit` handlers and stdio flushing. Disconnect monitoring also interrupts clients waiting on shared-memory completion signals, so those waits cannot remain blocked after engine shutdown. The faulting client's HIP queue-error callback may abort it before the interposer handles the disconnect.

### Attach mode

``` bash
# Attach to the daemon in the current runtime directory
rocjitsu --attach default -- ./app

# Attach to a daemon by runtime directory while validating an explicit config
rocjitsu --attach /run/user/$UID/rocjitsu --config configs/gfx950_mi350x_kmd.json -- ./app
```

Connects to an already-running daemon. Attach mode does not create or reconfigure the daemon; the application uses the daemon machine it connects to. `--config` may validate a config for the client launch, but it does not change the running daemon. Use `rocjitsu ps` to list live targets in the current runtime directory. The target syntax is described in [Environment variables and attach target resolution](#socket-path-resolution).

### VFIO-user mode

``` bash
rocjitsu --config configs/gfx1250_mi455x.json \
  --vfio-socket /tmp/rocjitsu-vfio/vfio-user.sock

# Argument-order example: this fixture has synthetic PCI IDs and is not a guest profile
rocjitsu --config tests/fixtures/fabric_node_projection.json --node tray7 \
  --vfio-socket /tmp/rocjitsu-vfio/gpu0.sock \
  --vfio-socket /tmp/rocjitsu-vfio/gpu1.sock
```

rocjitsu exposes each configured local GPU as a PCI function to an external
VMM. The guest AMDGPU driver owns queue setup through BAR and DMA operations;
the PCI adapter routes that state into the same GPU VM, command processor, MES,
SDMA scheduler, and compute units used by the other front ends. See
[Run a QEMU VFIO-user compute guest](/how-to/qemu-vfio.md) for the complete
host and guest contract.

(socket-path-resolution)=
## Environment variables and attach target resolution

### Environment variables

| Variable | Description |
| --- | --- |
| `ROCJITSU_RUNTIME_DIR` | If set, selects the default runtime directory used by `--attach default` and daemon socket fallback. |
| `XDG_RUNTIME_DIR` | If `ROCJITSU_RUNTIME_DIR` is not set, the default runtime directory is `$XDG_RUNTIME_DIR/rocjitsu`. |

### Attach target resolution

When `--attach <id_or_path>` is used, the launcher validates one existing daemon socket before starting the application:

1.  `default` selects the default runtime directory: `$ROCJITSU_RUNTIME_DIR`, then `$XDG_RUNTIME_DIR/rocjitsu`, then `/tmp/rocjitsu-<uid>`.
2.  Any other identifier selects a subdirectory under that default runtime directory. A bare `daemon.sock` is an identifier and resolves to `<runtime>/daemon.sock/daemon.sock`.
3.  A path selects that runtime directory directly.
4.  A path ending in `daemon.sock` selects its parent directory. Use `--attach ./daemon.sock` to select a socket in the current directory.

`rocjitsu ps` lists live sockets under the current runtime directory. The `target` column is the value to pass to `--attach`: `default` for the default daemon, a named daemon ID for direct children of the runtime directory, or the runtime directory path when no unambiguous bare ID exists. This includes invocation-scoped daemons, flag-like child names such as `--daemon`, and a child daemon directory named `default`, since `--attach default` is reserved for the daemon socket in the runtime directory itself. The runtime directory and socket path columns can also be used for explicit path attachment.

Linux pathname Unix sockets are limited to 107 bytes. `rocjitsu ps` probes using the runtime-directory spelling in the current environment, so it may find a daemon through a short relative path or symlink even when the normalized display path is longer. Until attach mode uses an fd-based handoff, choose a physical runtime directory whose `<runtime>/daemon.sock` path fits that limit for clients you plan to attach; otherwise the attached application can fail when it first opens `/dev/kfd` with `ENAMETOOLONG`.

The launched application receives the selected runtime directory through `ROCJITSU_INVOCATION_DIR`, so descendants that use the interposer directly connect to the same daemon. A nested `rocjitsu` command still chooses its own launch mode: without `--attach`, it starts a new independent simulation instead of joining the parent daemon. To attach a second client to a daemon started by `rocjitsu --daemon -- ./app`, pass the full path to that launch's invocation directory, for example `<runtime>/invocations/4242` for an app with PID 4242. A bare `--attach 4242` looks for a named daemon at `<runtime>/4242/daemon.sock`, and `--attach invocations/4242` resolves relative to the client's working directory. A process using the interposer without a launcher still falls back to the default socket path order above.

For additional environment variables that control simulation plugins, see [Environment variable reference](/reference/environment-variables.md).

## RPC protocol

Daemon mode uses a fixed 16-byte message header followed by an opcode-specific payload. All communication flows over a Unix domain socket.

### Message header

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

### RPC opcodes

| Opcode | Direction | Payload | Backing descriptor |
| --- | --- | --- | --- |
| `RPC_HANDSHAKE` | C→D→C | `RpcHandshakeResponse`, KFD and DRM paths, then additional GPU records | No |
| `RPC_CLOSE` | C→D→C | None | No |
| `RPC_MMAP` | C→D→C | `RpcMmapRequest` / `RpcMmapResponse` | Optional |
| `RPC_HOST_VMA_REPLACED` | C→D→C | `RpcHostVmaReplacedRequest` | No |
| `RPC_MUNMAP` | C→D→C | `RpcMunmapRequest` | No |
| `RPC_IOCTL` | C→D→C | `RpcIoctlRequest` + raw args + inlined arrays | Optional |
| `RPC_ACCEPT_ALLOCATION` | D→C | Allocation, IPC import or dma-buf export arguments | Yes |
| `RPC_ACCEPT_ALLOCATION` | C→D→C | Accept the backing, then acknowledge | No |
| `RPC_CHECK_ALLOCATION` | C→D→C | One `uint64_t` handle | No |
| `RPC_ABORT_ALLOCATION` | C→D→C | Reject the backing, then acknowledge | No |

Backing descriptors (memfds or fallback socket tokens) are passed via `sendmsg()`/`recvmsg()` with `SCM_RIGHTS` ancillary data. Backing descriptors have different lifetimes depending on the reply.

-   `RPC_ACCEPT_ALLOCATION` replies to `ALLOC_MEMORY`, `IPC_IMPORT_HANDLE` and
    `EXPORT_DMABUF` carry the ioctl arguments and a provisional descriptor.
    Under protocol 10 the next request on the connection must be
    `RPC_ACCEPT_ALLOCATION` or `RPC_ABORT_ALLOCATION`. Send only the header with
    the original request ID. Read the matching acknowledgement before sending
    another request.
-   For an allocation or import, the acknowledgement has no payload. Acceptance
    claims the GPU range. Before a queue uses it, issue `MAP_MEMORY_TO_GPU`
    for the requested devices. The client keeps the descriptor until free or driver
    cleanup. Rejection or disconnect before acceptance releases the allocation
    and preserves the previous access policy.
    The IPC import offer appends a `uint64_t` reservation size to the ioctl
    arguments. An external file may since have grown. Before an anonymous
    fixed mapping reuses a cached backing, opcode 11 (`RPC_CHECK_ALLOCATION`)
    checks for a sibling free. Its empty reply has result 1 for a live
    handle or 0 for an absent or provisional handle.
-   After the acceptance acknowledgement for a promoted USERPTR, send
    `RPC_HOST_VMA_REPLACED` with the original CPU address, allocation length
    and `preserve_userptr_handle` set to the accepted handle.
-   For a dma-buf export, successful acceptance commits the sharing policy. The
    acknowledgement header is followed by one `uint32_t` of mapping flags for
    later PRIME imports. Rejection or a negative acceptance result has no
    payload. Discard the provisional descriptor on failure.
-   The 16-byte `RPC_MMAP` response contains the daemon address and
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
    backing. `RemoteDriver::mmap` closes the received alias on every exit, including size-check and mapping failures. If the reply has no descriptor, it borrows the stored allocation or import descriptor and leaves that descriptor open.

## Daemon startup and shutdown sequence

### Startup

1.  `rocjitsu --daemon` forks a child process.
2.  The child creates the VM with `RJ_VM_MODE_DAEMON`, which initializes the simulation engine, topology, driver, and shared GPU memory backing.
3.  The child creates a listening Unix domain socket at the resolved socket path.
4.  The child begins accepting client connections and dispatching RPC messages.
5.  The parent sets `LD_PRELOAD` and `execve`'s the target application (if one was specified with `--`).

### Shutdown

During normal client shutdown:

1.  The HSA runtime calls `SET_EVENT` on wake signals during its async control shutdown.
2.  All client-side pollers observe the event (auto-reset is skipped on `timeout=0` polls).
3.  The runtime's async threads exit, and thread joins succeed.
4.  The runtime calls `DESTROY_QUEUE`, `DESTROY_EVENT`, and `close(kfd_fd)`.
5.  The client's `RemoteDriver` sends `RPC_CLOSE` to the daemon.
6.  The daemon closes the client connection and, when all clients have disconnected, shuts down the simulation engine.

Stopping the daemon while clients remain connected closes every client socket. After a successful KFD open, those clients immediately terminate via `_Exit(EXIT_FAILURE)`, including idle clients; their `atexit` handlers and stdio flushing are skipped. A fatal instruction failure also stops the shared engine and disconnects every client, as described in [Daemon mode](#daemon-mode).
