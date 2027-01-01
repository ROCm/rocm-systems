# NCCL Profiler Plugin Documentation

This page describes the NCCL Profiler plugin API and how to implement a profiler plugin for NCCL.

# Overview

To allow NCCL to better integrate with DL frameworks, NCCL v2.23 introduced a profiler plugin
interface. Any NCCL user can write profiler plugins to extract performance data from NCCL and
use it for debugging and analysis.

Similarly to other plugins (e.g., network plugin), the profiler plugins come as a shared library
called `librccl-profiler.so`. That shared library contains one or more implementations of the
NCCL PROFILER API, in the form of versioned structs, filled with pointers to all required
functions.

# Plugin architecture

## RCCL proxy-trace plugin (`plugins/profiler/proxytrace`)

The historical **ProxyTrace** implementation (FIFO-style proxy counters and `ncclCommDump` text)
is shipped as **`librccl-profiler-proxytrace.so`**, a **profiler v6** plugin (`ncclProfiler_v6`; RCCL extends
`ncclProfilerEventDescr_v6_t` for proxy trace). RCCL core records a
single hot path via `ncclProfileProxyDiag` and `ncclProfilerProxyDiagUpdate`. See
`plugins/profiler/proxytrace/README.md` for build and `RCCL_ENABLE_PROXY_TRACE` auto-load behavior.

## Plugin name and supporting multiple profiler plugins

When NCCL is initialized, it loads `librccl-profiler.so` by default if `NCCL_PROFILER_PLUGIN`
is unset or empty, and looks for a supported `ncclProfiler_vX` symbol.

`NCCL_PROFILER_PLUGIN` can instead contain a comma-separated list of up to two plugin suffixes,
library names, or paths. For a suffix such as `trace`, NCCL tries `trace` and then
`librccl-profiler-trace.so`. Empty, missing, unsupported, and duplicate entries are skipped while
later entries are still considered. Whitespace around commas is ignored. `none` disables profiler
loading.

Each plugin supplies its own activation mask through the pointer passed to its `init()` callback.
A later write through that pointer (`exampleProfilerStart`) updates that plugin only; NCCL rebuilds
the union on the next API event or task snapshot.

## Struct versioning

Once a library is found, NCCL will look for a symbol named `ncclProfiler_vX`, with `X` increasing
over time. The versioning ensures that the plugin and the NCCL core are compatible.

Plugins are encouraged to provide multiple of those symbols, implementing multiple versions of the
NCCL PROFILER API, so that the same plugin can be compiled and support a wide range of NCCL versions.

Conversely, and to ease transition, NCCL can choose to support different plugin versions, looking
for the latest ncclProfiler struct version, but also looking for older ones so that older plugins
would still work.

## Headers management

To help users build plugins effortlessly, plugins should copy the `ncclProfiler_vX` definitions
they support to their internal includes. An example is shown in `plugins/profiler/example` where we
keep all headers in the `nccl/` directory and provide thin layers to implement old version on top
of newer ones.

The `nccl/` directory is populated with `profiler_vX.h` files extracting all relevant definitions
from old API versions. It also provides error codes in `err.h`.

# API (v5)

Below is the main `ncclProfiler_v5` struct. Each function is explained in later sections.

```
typedef struct {
  const char* name;

  // init - initialize the profiler plugin
  // Input
  //  - context        : opaque profiler context object for separating profiler behavior across comms
  //  - commId         : communicator id
  //  - commName       : user assigned communicator name
  //  - nNodes         : number of nodes in communicator
  //  - nranks         : number of ranks in communicator
  //  - rank           : rank identifier in communicator
  //  - logfn          : logger function
  // Output
  //  - eActivationMask: bitmask of active events set by the plugin
  ncclResult_t (*init)(void** context, uint64_t commId, int* eActivationMask, const char* commName, int nNodes, int nranks, int rank, ncclDebugLogger_t logfn);

  // startEvent - initialize and start a new event for the supplied event descriptor inside the eventset
  // Input
  //  - context: opaque profiler context object
  //  - eDescr : pointer to ncclProfilerEventDescr_t object
  // Output
  //  - eHandle: return event handle for supplied event descriptor object
  ncclResult_t (*startEvent)(void* context, void** eHandle, ncclProfilerEventDescr_v5_t* eDescr);

  // stopEvent - stop/finalize an event inside and event set
  // Input
  //  - eHandle: handle to event object
  ncclResult_t (*stopEvent)(void* eHandle);

  // recordEventState - record event state transitions and event attribute updates
  // Input
  //  - eHandle   : handle to event object created through startEvent
  //  - eStateArgs: optional argument used to capture event attribute updates associated with the state transition
  //  - eState    : event state transition
  ncclResult_t (*recordEventState)(void* eHandle, ncclProfilerEventState_v5_t eState, ncclProfilerEventStateArgs_v5_t* eStateArgs);

  // finalize - finalize the profiler plugin
  // Input
  //  - context: opaque profiler context object
  ncclResult_t (*finalize)(void* context);
} ncclProfiler_v5_t;
```

## Error codes

As rule of thumb, profiler generated errors should not be propagated to NCCL and alter its normal
functioning. Nevertheless, the profiler interface returns NCCL error codes, in case any need for
them arises in the future. For now, any profiler interface call should only return `ncclSuccess`.
The only exception is `init` that can return an error so that NCCL can disable the plugin.

## Operation overview

NCCL will call the `init` function first for every new communicator that is initialized. The profiler
returns an opaque context handle that is used to isolate profiler instances across communicators.
Similarly, NCCL will call `finalize` to destroy the profiler context, thus freeing resources.

The NCCL core code is instrumented with calls to `startEvent`, `stopEvent` and `recordEventState`.
These are used to start, stop and update events in the profiler, respectively.

## API Functions

### Initialization

#### name

The `name` field should point to a character string with the name of the profiler plugin. This will
be used for all logging, especially when `NCCL_DEBUG=INFO` is set.

#### init

As soon as NCCL finds the plugin and the correct ncclProfiler symbol, it calls its `init` function.
This allows the plugin to initialize its internal context, used during profiling of NCCL events.
If the `init` function does not return `ncclSuccess`, NCCL disables the plugin.

#### finalize

When the profiler is no longer needed, a call to `finalize` destroys the profiler context and frees
up resources.

### Profiling

#### startEvent

When NCCL needs to start profiling a new event it calls `startEvent`. `startEvent` takes the profiler
context, previously created by `init`, an event descriptor of type `ncclProfilerEventDescr_t` and
returns an opaque profiler event handle that can be passed to other profiler functions, as discussed
later in the document.


The event descriptor contains all the event metadata. Every event type has its own descriptor. Below
is the `ncclProfilerEventDescr_t` struct.

```
typedef struct {
  uint64_t type;             // event type descriptor: ncclProfileGroupApi, ncclProfileCollApi, ...
  void* parentObj;           // pointer to parent event used to expose the event hierarchy to the profiler
  int rank;                  // rank that generated the event
  union {
    struct {                 // GroupAPI event metadata
      bool graphCaptured;    // Set to true if the Group API event is emitted inside a CUDA graph capture
      int groupDepth;        // Determines the depth of a ncclGroup. A depth of 1 implies that the Group API call is implicit (internal to NCCL)
                             // and not called by the user. Any depth greater than 1 means that the user made the Group API call.
    } groupApi;

    struct {                 // Collective API call metadata
      const char* func;      // string containing name of the collective operation during
      size_t count;          // data count
      const char* datatype;  // string containing the name of the datatype
      int root;              // root rank
      void* stream;          // Opaque handle that points to the CUDA stream that the operation is enqueued in
      bool graphCaptured;    // Set to true if the Collective API event is emitted inside a CUDA graph capture
    } collApi;

    struct {                // Point-to-point API call metadata
      const char* func;     // string containing name of the p2p operation
      size_t count;         // data count
      const char* datatype; // string containing the name of the datatype
      void* stream;         // Opaque handle that points to a CUDA stream object
      bool graphCaptured;   // Set to true if the Collective API event is emitted inside a CUDA graph capture
    } p2pApi;

    struct {                // Kernel Launch event metadata
      void* stream;         // Opaque handle that points to the CUDA stream that the operation is enqueued in
    } kernelLaunch;

    struct {                // collective events metadata
      uint64_t seqNumber;   // sequence number of this collective operation in the communicator
      const char* func;     // string containing name of the collective
      void const* sendBuff; // address of send buffer
      void* recvBuff;       // address of recv buffer
      size_t count;         // data count
      int root;             // root rank
      const char* datatype; // string containing the name of the datatype
      uint8_t nChannels;    // number of channels for this collective
      uint8_t nWarps;       // number of GPU warps for this collective
      const char* algo;     // string containing name of the algorithm for this collective
      const char* proto;    // string containing name of the protocol for this collective
      void* parentGroup;    // for backward compatibility with v4 - this points to the legacy v4 group parent
    } coll;

    struct {                // point-to-point events metadata
      const char* func;
      void* buff;
      const char* datatype;
      size_t count;
      int peer;             // peer rank for this point-to-point
      uint8_t nChannels;    // number of channels for this p2p
      void* parentGroup;    // for backward compatibility with v4 - this points to the legacy v4 group parent
    } p2p;

    struct {                // proxyOp events metadata
      pid_t pid;            // process id that generated the associated `ncclProxyOp` object
      uint8_t channelId;    // id of the channel used by the associated `ncclProxyOp` object
      int peer;             // peer rank
      int nSteps;           // number of network transfers/steps required by the `ncclProxyOp`
      int chunkSize;        // chunk size for this `ncclProxyOp`
      int isSend;           // type of network operation
    } proxyOp;

    struct {                // proxyStep events metadata
      int step;             // individual step in `ncclProxyOp`
    } proxyStep;

    struct {
      uint8_t channelId;    // id of the channel used by the kernel
      uint64_t ptimer;      // kernel supplied timestamp
    } kernelCh;

    struct {
      int64_t id;           // net plugin id (used by net and profiler plugins to agree on event definitions)
      void* data;           // pointer to network plugin defined event
    } netPlugin;
  };
} ncclProfilerEventDescr_v5_t;
```

NCCL defines the following events: `ncclProfileGroupApi`, `ncclProfileCollApi`, `ncclProfileP2pApi`, `ncclProfileKernelLaunch`,
`ncclProfileGroup`, `ncclProfileColl`, `ncclProfileP2p`,`ncclProfileProxyOp`, `ncclProfileProxyStep`, `ncclProfileProxyCtrl`,
`ncclProfileKernelCh` and `ncclProfileNetPlugin`.

#### stopEvent

`stopEvent` takes the event handle returned by `startEvent` to stop the event. After the event
has been stopped the handle can no longer be used with other profiler calls. Using the event
handle after `eventStop` is undefined behavior.

#### recordEventState

Some events can only be started and stopped. For example, `ncclProfileP2pApi`, `ncclProfileCollApi`, `ncclProfileGroup`,
`ncclProfileColl`, `ncclProfileP2p` cannot be updated through calls to `recordEventState`.

`ncclProfileGroupApi`, `ncclProfileProxyOp`, `ncclProfileProxyStep`, `ncclProfileNetPlugin`, `ncclProfileKernelCh`, and
`ncclProfileProxyCtrl` can be updated through calls to `recordEventState`.

The state of these events can be updated, along with event attributes, using `recordEventState`.
These events can go through several states during their lifecycle.

The list of supported states for the updatable events is reported below.

```
typedef enum {
  // ncclProfileProxyOp event states
  ncclProfilerProxyOpSendPosted        = 0, // deprecated in v4
  ncclProfilerProxyOpSendRemFifoWait   = 1, // deprecated in v4
  ncclProfilerProxyOpSendTransmitted   = 2, // deprecated in v4
  ncclProfilerProxyOpSendDone          = 3, // deprecated in v4
  ncclProfilerProxyOpRecvPosted        = 4, // deprecated in v4
  ncclProfilerProxyOpRecvReceived      = 5, // deprecated in v4
  ncclProfilerProxyOpRecvTransmitted   = 6, // deprecated in v4
  ncclProfilerProxyOpRecvDone          = 7, // deprecated in v4
  ncclProfilerProxyOpInProgress_v4     = 19,// state marks transition of proxy op to progress

  // ncclProfileProxyStep event states
  ncclProfilerProxyStepSendGPUWait     = 8, // state marks the waiting of send data from GPU for given network transfer/step
  ncclProfilerProxyStepSendPeerWait_v4 = 20,// state marks the waiting of recv clear to send credits for given network transfer/step
  ncclProfilerProxyStepSendWait        = 9, // state marks the waiting of send data from network for given network transfer/step
  ncclProfilerProxyStepRecvWait        = 10,// state marks the waiting of recv data from network for given network transfer/step
  ncclProfilerProxyStepRecvFlushWait   = 11,// state marks the waiting of recv data flush to GPU for given network transfer/step
  ncclProfilerProxyStepRecvGPUWait     = 12,// state marks the waiting of recv data consumption from GPU for given network transfer/step

  // ncclProfileProxyCtrl event states
  ncclProfilerProxyCtrlIdle            = 13,// state marks proxy progress thread idle
  ncclProfilerProxyCtrlActive          = 14,// state marks proxy progress thread active
  ncclProfilerProxyCtrlSleep           = 15,// state marks proxy progress thread sleeping
  ncclProfilerProxyCtrlWakeup          = 16,// state marks proxy progress thread waking up
  ncclProfilerProxyCtrlAppend          = 17,// state marks append of new network work item begin
  ncclProfilerProxyCtrlAppendEnd       = 18,// state marks append of new network work item end

  // ncclProfileNetPlugin event states
  ncclProfilerNetPluginUpdate          = 21,// state marks update of network defined event

  // ncclProfileKernelCh event states
  ncclProfilerKernelChStop             = 22,// state marks stop of kernelCh event and timestamp update

  // Group API States
  ncclProfilerGroupStartApiStop        = 23,// state marks the end of a ncclGroupStart() API call
  ncclProfilerGroupEndApiStart         = 24 // state marks the start of a ncclGroupEnd() API call
} ncclProfilerEventState_v5_t;
```

NCCL profile API events are generated when the API calls are made, right after NCCL checks
for graph capture information. They parent collective, point-to-point and kernel launch events
and persist across multiple operations in a group.

`ncclProfileKernelLaunch` events are generated when the CUDA call to a kernel launch is made. In the
case of graph capture, the event start indicates that the kernel launch operation has been recorded,
not launched.

`ncclProfileProxyOp` events are generated by the proxy progress thread while it is processing
network requests for the GPU kernel. ProxyOp events are generated for every active channel and
provide a summary of the activity of the proxy progress thread for that channel. Most of the
states for this event were duplicated with `ncclProfileProxyStep` events. Therefore, starting
with version 4 of the profiler interface these states have been deprecated. The same level of
information can still be obtained through the `ncclProfileProxyStep` events.

`ncclProfileProxyStep` events are generated by the proxy progress thread while it is processing
network requests for the GPU kernel. ProxyStep events describe individual network transfer in
the channel. Thus, they provide a more fine-grained view w.r.t. ProxyOp events.

`ncclProfileProxyCtrl` events are generated by the proxy progress thread while it is not processing
network requests for the GPU kernel. This includes everything else that the proxy thread might be
doing, including appending new `ncclProxyOp` objects to the list of work elements to process.

`ncclProfileKernelCh` events are generated by the profiler proxy progress function while the kernel
processes work items for the enqueued NCCL operations.

The `ncclProfileNetPlugin` events emitted by the built-in IB and socket transports are compiled out
unless the build is configured with `-DENABLE_NET_PROFILING=ON`, because the instrumentation sits in
the network data path. Without it, no `NET_IB` or `NET_SOCK` events are reported no matter what the
event mask requests.

`ncclProfileNetPlugin` events are generated by the network plugin. Network plugins are free to define
their own set of events and communicate them to the profiler plugin using `ncclProfileNetPlugin` and
the `ncclProfilerCallback\_t` NCCL core callback. The network and profiler plugin can agree on the
network defined event definition using the plugin id in the event descriptor. The plugin identifier
is a 64-bit integer that has two parts: the 16 LSB are assigned to the plugin event version, the next
16 bits are assigned to the plugin type (NCCL\_PROFILER\_NET\_TYPE\_IB, ...). The rest of the bits are
unused and available for future extensions.

For profiler API v6 and newer, this implementation allows NetPlugin events to be enabled independently
of ProxyOp and ProxyStep events. When a NetPlugin event is started, its `parentObj` is the active
ProxyStep handle when one exists, or `NULL` when the ProxyStep event is disabled or its handle is
unavailable. A non-NULL parent always represents a ProxyStep; it is never replaced with a ProxyOp
handle. Profiler plugins must check for a NULL parent before dereferencing it and may discard events
they cannot retain without a parent. For pre-v6 plugins that support NetPlugin events, NCCL preserves
implicit proxy ancestor activation.

A network IB plugin can use this infrastructure to define a QP event as:

```C
#define NCCL_PROFILER_NET_IB_VER 1

enum {
  ncclProfileQp = (1 << 0),
};

// The data structure version is encoded in the plugin identifier bitmask and
// passed to NCCL core through the profiler callback. NCCL copies the plugin
// identifier in the event descriptor before calling the profiler startEvent
// function. The profiler should inspect the plugin id to find out the source
// plugin as well as the version of the event struct
typedef struct {
  uint8_t type;        // event type (plugin defined)
  union {
    struct {
      int device;      // network device id
      uint64_t wr_id;  // work request id
      int opcode;      // ibv opcode
      int qpNum;       // QP number
      size_t length;   // work request data length
    } qp;
  };
} ncclProfilerNetIbDescr_v1_t;
```

The network event infrastructure is network agnostic. A different network socket plugin can
use it to define a socket event as:

```C
#define NCCL_PROFILER_NET_SOCKET_VER 1

enum {
  ncclProfileSocket = (1 << 0),
};

// The data structure version is encoded in the plugin identifier bitmask and
// passed to NCCL core through the profiler callback. NCCL copies the plugin
// identifier in the event descriptor before calling the profiler startEvent
// function. The profiler should inspect the plugin id to find out the source
// plugin as well as the version of the event struct
typedef struct {
  uint8_t type;        // event type (plugin defined)
  union {
    struct {
      int fd;
      int op;
      size_t length;
    } sock;
  };
} ncclProfilerNetSockDescr_v1_t;
```

The network plugin creates an event (descriptor) and passes it to the profiler callback,
along with the network type and version (plugin id). NCCL then creates a `ncclProfileNetPlugin`
event descriptor, attaches the network plugin defined event as external data, and calls
the profiler `startEvent` function.

```C
ncclResult_t isend(..., void* phandle, ...) {
  ...
  int pluginId = NCCL_PROFILER_NET_TYPE_IB | NCCL_PROFILER_NET_IB_VER;
  ncclProfilerNetIbDescr_v1_t eDescr = { };
  eDescr.type = ncclProfileQp;
  eDescr.qp = { ... };
  ncclProfilerCallback(&eHandle, 0 /* start net event */, phandle, pluginId, &eDescr);
  ...
}
```

State transitions for the events described can also come with event attribute updates. For this
reason the profiler defines the `ncclProfilerEventStateArgs_t` struct, reported below.

```
typedef union {
  struct {                // attributes for update for ncclProfileProxyStep events
    size_t transSize;     // transfer size field for this proxy step
  } proxyStep;

  struct {                // attributes to update for ncclProfileProxyCtrl events
    int appendedProxyOps; // number of appended proxy ops thus far
  } proxyCtrl;

  struct {                // attributes to update for ncclProfileNetPlugin events
    void* data;           // network plugin opaque update data field
  } netPlugin;

  struct {                // attribute to update for ncclProfileKernelCh events
    uint64_t pTimer;      // timestamp provided by the NCCL kernel
  } kernelCh;
} ncclProfilerEventStateArgs_v5_t;
```

The example profiler in `plugins/profiler/example` contains details on how to capture and use the events above.

### Event hierarchy

NCCL core events (reported above) are organized into a hierarchy as reported below:

```
Group API event
   |
   +- Collective API event
   |  |
   |  +- Collective event
   |     |
   |     +- ProxyOp event
   |     |  |
   |     |  +- ProxyStep event
   |     |     |
   |     |     +- NetPlugin event (when ProxyStep is available)
   |     |
   |     +- KernelCh event
   |
   +- Point-to-point API event
   |  |
   |  +- Point-to-point event
   |     |
   |     +- ProxyOp event
   |     |  |
   |     |  +- ProxyStep event
   |     |     |
   |     |     +- NetPlugin event (when ProxyStep is available)
   |     |
   |     +- KernelCh event
   |
   +- Kernel Launch event

ProxyCtrl event

NetPlugin event (with a NULL parent when ProxyStep is unavailable)
```

RCCL can run AlltoAll, Gather, Scatter and Direct AllGather as per-peer Send/Recv tasks, which
report Point-to-point API and Point-to-point events. Such a call reports a Collective API event
only to plugins whose mask includes both `ncclProfileCollApi` and `ncclProfileP2pApi`. That event
has no Collective event child. The Point-to-point API events of the call's tasks start and stop
inside it, on the same thread, which is how a plugin can tell which call the tasks belong to. A
plugin that releases a Collective API event when its last child completes must release this one
at its stop.

# Profiler instrumentation and logging

## Profiling of collective and p2p operations

The NCCL code is instrumented with profiler callbacks at different levels to capture start/stop of groups,
collective and point-to-point operations, as well as proxy, kernel and network activity. Due to the asynchronous nature
of NCCL operations, events associated to collective and point-to-point operations are not easy to delimit
precisely. For example, without both proxy and/or kernel activity it is impossible for the profiler to
figure out when a collective operation completes. Therefore, `stopEvent` for collectives simply indicates to
the profiler that the collective has been enqueued. The profiler can leverage proxy and/or kernel event information, if
these are enabled, to estimate when the collective ends. For example, the profiler can look at the `stopEvent`
call of the last `ncclProfileProxyOp` event to mark the completion of the associated collective event. This
can be achieved by reference counting the collective event and letting calls to `startEvent` and `stopEvent`
increment and decrement the reference counter, respectively.

### `nChannels`: how many `ncclProfileKernelCh` events to expect

`coll.nChannels` and `p2p.nChannels` are the number of `ncclProfileKernelCh` events the operation
will deliver, not just a statistic. A plugin that releases its per-operation record when the
operation stops and its children have all stopped must take `nChannels` as the child count to wait
for. `stopEvent` for a collective only means it was enqueued, and the `ncclProfileKernelCh` events
are delivered afterwards, from the profiler thread, so releasing the record earlier means those
events arrive for a record the plugin has already let go. What that costs depends on how the
plugin holds its records: it is a use-after-free in a plugin that frees them, and a
mis-attribution, where the events are charged to whichever operation holds the record now, in a
plugin that reuses them from a pool.

This is a child count only for a plugin whose activation mask sets `ncclProfileKernelCh`. The field
is filled whenever the collective or point-to-point event itself is enabled, while the channel
events are delivered only to a plugin that asked for them, so a plugin that leaves that bit clear
receives none and must not wait for any; waiting on the count there retains every record for the
life of the process.

Both fields are `uint8_t` in every descriptor version, while RCCL raises `MAXCHANNELS` to 256 (512
in an `ENABLE_WARP_SPEED` build). A collective count that does not fit is reported as **0, meaning
"unknown: wait for your own maximum channel count"**, and RCCL logs a notice once per process,
visible from `NCCL_DEBUG=ATTN` upwards. Every value the field can hold, 255 included, is an exact
count. A plugin that keys its record lifetime on the count must promote a 0 to its own maximum, as
both in-tree plugins that key on it do (the ACCL plugin and the Inspector); such a record is
released late at worst, which is the safe direction. Taking a 0 literally releases the record at
`stopEvent` while every one of its children is still being delivered.

That maximum has to be at least the count the core can run, or the promotion does not help: a
plugin that tracks 128 channels and promotes a 0 to 128 releases a 256-channel record after 128
children, which is the failure it was avoiding. `MAXCHANNELS` is a build-time property of RCCL and
is not carried in the descriptor, so a plugin that cannot bound it should hold such a record until
its own end-of-run drain rather than complete it. Note that the channel events
of one operation are not all started before the first of them stops, so the number of children seen
so far is not a safe completion test either.

**This rule is for collectives only.** `p2p.nChannels` is always an exact count: with
`ncclProfileKernelCh` enabled it comes from the operation's channel mask, a single 64-bit word, so
it never exceeds 64, and with those events disabled no channel events are delivered at all. A
point-to-point descriptor also carries no `nWarps`, so a 0 there could not be told apart from the
sentinel below in any case.

RCCL Addon collectives (DDA, GIN-SDMA) deliver no `ncclProfileKernelCh` events at all and report
`nChannels == 0` together with `nWarps == 0`. **Only the pair separates the two readings of 0**: a
collective that launches warps has channels, and one that reports none of either has no children to
wait for. A plugin must promote `nChannels == 0` with `nWarps != 0`, and must not promote the pair,
or it waits forever for an Addon collective's children and holds its record for the life of the
process.

A collective that will deliver no channel events at all reports the Addon pair, no channels and
no warps, even when its real channel count does not fit the field. Otherwise a plugin would be
told to wait for its own maximum and would hold the record for children that cannot arrive. A
plan replayed from a graph capture is the case that matters: it delivers its collective events
again on every replay while posting no channel events. Note that a count the field *can* hold is
still reported as itself on such a plan, so a plugin waiting on it waits for channels that will
not arrive; that is the plugin's own reading of an exact count, and nothing in the descriptor
distinguishes it.

Reporting 0 rather than a truncated count is what makes an older plugin binary safe. 0 is the value
such a binary already receives for these operations, because the count used to wrap, and a binary
that promotes it stays correct without being rebuilt. Truncation would be worse than the wrap it
replaces: a 257-channel collective would report 1, an exact-looking count that releases the record
after its first child. A plugin that takes 0 literally is no worse off than before, and should
adopt the pair rule above.

## PXN

PXN causes some proxy operations to be processed in a remote proxy thread that differs from the one that
generated the operation. When this happens, the event hierarchy reported above breaks. Because the
profiler can use the hierarchy information, provided by NCCL in the event descriptor, to dereference the
parent event during `startEvent`, the remote proxy thread must be in the same address space of the proxy
thread originating the operation. To avoid the profiler instance in the remote proxy address space to
dereference a pointer from another address space the event descriptor includes the PID of the originator.
The profiler plugin needs to check that the originator PID matches the local PID before dereferencing the
parent event.

# Known Limitations

In intra-node communication, or whenever a rank does not have any network activity for which proxy events
are unavailable, the profiler will only report the enqueue events (e.g., ncclAllReduce). The events from
enqueue can be time stamped by the profiler (at start and stop) to reconstruct the execution time of the
collective. However, this time only represents the launch time of the collective and not the actual
execution time. To reconstruct the execution time more accurately proxy and kernel events are provided.

With version 3 of the profiler interface network activity is no longer required to do intra-node profiling.
Kernel events instrumentation leverages counters exposed by the kernel to the host and the proxy progress
thread. Thus, the proxy progress thread infrastructure is shared between the network and the profiler. If
the proxy is serving network requests the kernel profiling probing can be delayed, causing loss of
accuracy. Similarly, if the CPU is under heavy load and the scheduling of the proxy progress thread is
delayed, a similar loss of accuracy can be encountered.

The `uint8_t` `coll.nChannels` descriptor field cannot express a channel count above 255, which
RCCL's `MAXCHANNELS` of 256 (512 in an `ENABLE_WARP_SPEED` build) allows. Such a count is reported
as the unknown value 0, so a plugin promoting it to its own maximum has no exact child count for
an operation above that maximum. Up to 256 channels the record lifetime is safe, because the
plugin waits for at least as many children as arrive; above it, see the next paragraph.

The point-to-point count has its own ceiling, which no mapping lifts. With `ncclProfileKernelCh`
enabled the count is taken from the operation's channel mask, a single 64-bit word, so it is exact
and never exceeds 64. With those events disabled it is taken from the task's own channel count,
which is itself an 8-bit field, so a point-to-point task on 256 channels or more arrives at the
descriptor already wrapped, whatever the descriptor field can hold.

**The guarantee stops at 256 channels.** `kernelCh.channelId` is `uint8_t` as well, so in a
512-channel build the ids of channels 256 and above alias onto 0-255. Neither the count nor the id
then distinguishes those channels, so a plugin keyed on the count expects at most its own maximum,
sees events for every channel with the upper half aliased onto the lower half, completes once that
maximum has reported, and takes the remaining events into a record it has already released — the
very failure the unknown value removes at 256 channels and below. For the two in-tree plugins the
cost of that is a mis-attribution and not a use-after-free, because their records come from a pool
that lives as long as the communicator: a late event is charged to whichever operation holds the
record then, which can complete that operation an event early and gives it a channel reading that
belongs to another one. A plugin that frees its records instead would be reading freed memory. An
id range check does not help, since a `uint8_t` cannot hold a value of 256 or more in the first
place. Closing this needs wider count and id fields, which means a new descriptor version.
Reaching it needs both a
512-channel build and `NCCL_MAX_NCHANNELS` above 256; note that `ENABLE_WARP_SPEED` defaults off in
CMake but `install.sh` enables it for the architectures that support it, so such a build is not
necessarily a deliberate choice.

A plugin that reuses its per-operation records should also expect a channel event for an operation
it has already completed, whatever the cause. Such an event is only harmless if the plugin can tell
that it is late. A plugin keyed on a per-channel slot inside the record cannot, once that record
has been reissued and the new operation has started the same channel id: the two events then share
one slot, and nothing in it distinguishes them, so a per-record generation counter does not help
either. Keeping the per-event state outside the reusable record, as this profiler's own
`ncclProfileProxyStep` events do, is what makes a late event detectable.

To mitigate this effect, with version 4 of the profiler NCCL uses a per-channel ring buffer of 64 elements.
Every counter is complemented by two timestamps (ptimers) supplied by the NCCL kernel (one for start and one
for stop of the operation in the kernel). NCCL propagates these timestamps to the profiler plugin that it can
convert them to CPU time domain.
