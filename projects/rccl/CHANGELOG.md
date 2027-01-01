# Changelog for RCCL

Full documentation for RCCL is available at [https://rccl.readthedocs.io](https://rccl.readthedocs.io)

## RCCL 2.32.3 for ROCm 10.3.0 (Unreleased)

### Added
* Documentation for the unified cost model (`docs/how-to/rccl-cost-model.rst`), covering the candidate ID space, the `NCCL_DEBUG_SUBSYS=TUNING` log records, which selections it drives today, and the tuner plugin boundary.
* gfx1250 DDA fabric (VMM) `ncclAlltoAll` push kernels, selected by `RCCL_DDA_A2A_PUSH` (default `1`; `0` restores the previous pull kernel): each rank writes its chunks straight into its peers' DDA scratch buffers and syncs all ranks before finishing, so a following LL or LL128 collective cannot reuse the scratch early. `RCCL_DDA_A2A_TDM` (default `1`) moves the data through the tensor data mover; `0`, like in-place calls, uses vector loads and stores. The gfx1250 SPX and DPX tables enable the AlltoAll VMM tier up to 256 MiB, above each table's LL128 ceiling.
* `RCCL_P2P_CE_CHANNELS_PER_PEER` (default `16`): caps gfx1250 Copy Engine P2P channels per peer to avoid per-channel VMM resource exhaustion. The channels share one non-blocking stream per proxy thread to avoid SDMA completion stalls.
* `NCCL_P2P_CE_CHUNK_SIZE` (default 4 MiB, at most 32 MiB): sets the gfx1250 Copy Engine P2P step size when `NCCL_P2P_USE_CUDA_MEMCPY=1`.
* Timeouts for `ncclGin::flush` and `ncclGin::wait` (the overloads that take `timeoutCycles`) on the rocSHMEM GDA and Anvil SDMA GIN backends, along with `ncclGin::flushAsync` and `ncclGin::wait` on rocSHMEM GDA. Flush and wait on both backends also return when the communicator is aborted, except blocking flush on Anvil SDMA.
* `RCCL_BCM_LINKS_PATH`: fallback directory path for Broadcom PEX890xx multi-host switch inter-switch-link topology. On systems where a single physical PEX switch is partitioned across multiple CPU domains (upstream ports), RCCL needs to know which ports share the same switch so it can classify cross-partition PCIe paths as `PXB` instead of `PHB` and enable GDR across them. The `switch_discovery` kernel module exposes this via sysfs (`/sys/kernel/pci_switch_link/virtual_switch_links`); when that path is not available, RCCL reads the same directory layout from `RCCL_BCM_LINKS_PATH`. The companion userspace tool `rccl_bcm_isl_discover.sh` discovers the switch groups by reading the PCIe Device Serial Number (DSN) from extended config space (vendor `1000`, device `c030`) and populates this directory.
* `NCCL_GIN_MLOPART`: allows GIN on MLO/CPX partitions. A partition reaches xGMI and the network over the physical device's paths, so GIN is as available to a partition as to the whole GPU. By default a single-node partitioned communicator keeps GIN, and one spanning several nodes does not, because past one node admitting a partition also reaches the hierarchical Copy Engine path. Set `1` to allow GIN on partitions on any number of nodes, or `0` to restore the previous partition exclusion.
* `NCCL_TREE_COMPACT` (default `0`): builds the inter-node trees with a half-interleave node remapping, for jobs whose nodes are ordered by network domain. Both trees keep cross-domain hops at the leaves only when the nodes split evenly into two domains; with an uneven split, the first tree does so when the first domain holds at least half of the nodes, and the second tree still crosses domains. All ranks in a communicator must use the same value; initialization fails with `ncclInvalidUsage` otherwise.
* `RCCL_FABRIC_TELEMETRY_ENABLE` (default `0`): samples every amd-smi fabric telemetry category for the GPUs this process opens communicators on and logs the counters that moved, plus a closing report over the whole sampled span when a device's last communicator is destroyed. Diagnostic only, and off by default. Also needs `RCCL_USE_AMD_SMI_LIB=1` and `render`-group access to the IFoE config character device; without either, RCCL logs why telemetry was skipped and initialization continues.
* `RCCL_FABRIC_TELEMETRY_INTERVAL_MS` (default `1000`): sampling period for `RCCL_FABRIC_TELEMETRY_ENABLE`, clamped to a 100 ms floor and a one-hour ceiling. A non-positive value disables telemetry entirely.
* Hierarchical symmetric `ncclAllGather` for multi-node using GIN and LSA (`AllGather_RailRing_LsaST`): a GIN ring over the rails team moves data between nodes and LSA stores broadcast it to the other GPUs in each node.
* Hierarchical symmetric `ncclAllGather` for partition mode in gfx1250 scale-up domain using LSA (`AllGather_HierLsaST`): each rank stores its data once to its counterpart partition on every other GPU, which forwards it to the other partitions there, so data crosses to each GPU once instead of once per partition.
* `NCCL_GIN_ALLREDUCE_GFX1250_ENABLE` (default `0`): opt in to GinScatter AllReduce on gfx1250 for symmetric sum messages from 64 MiB through 4 GiB. Left off, gfx1250 keeps the pre-existing AllReduce selectors.
* `NCCL_GIN_ALLREDUCE_SCRATCH_BYTES` (default 512 MiB): GinScatter incoming scratch. `0` skips the allocation and GinScatter is not selected. The buffer is allocated only on the GinScatter path.
* `RCCL_GIN_TYPE_LIST` (RCCL-only): a comma-separated list of GIN backend types that may be active together on a communicator, so DevComms on different backends can share it. For example, `6,7` enables rocSHMEM GDA alongside Anvil SDMA, and `6,2` enables it alongside the IB proxy. Types not in the list are not registered. `NCCL_GIN_TYPE` still forces exactly one backend and overrides the list when both are set. When Anvil SDMA and rocSHMEM GDA are both active, Anvil SDMA is the default backend; a DevComm selects rocSHMEM GDA by requesting `ginType = NCCL_GIN_TYPE_ROCSHMEM_GDA`. Without either variable, the active backends are unchanged and rocSHMEM GDA stays off. Entries must be types `2` through `7`; others are dropped with a warning. The listed backends connect together, so one that fails to connect fails GIN on the communicator for all of them.
* `RCCL_TUNING_PARTITION_MODE` (`auto`, `SPX` or `DPX`; default `auto`): selects the gfx1250 tuning table for the GPU's compute-partition mode. `auto` uses the DPX table when the GPU reports DPX, and the SPX table otherwise. A communicator uses the DPX table only when every rank selects it. The DPX table is currently a copy of the SPX table, so tuning is unchanged.
* `RCCL_IB_MAX_MSG_SIZE` (default `-1`): caps each data work request posted by the `IB-CAST` transport. A GIN `iput`, `iget`, or `iputSignal`, or a point-to-point send, larger than the cap is posted as several work requests on the same queue pair, and only the last data work request is signaled. A positive value explicitly sets the cap, overriding the automatic gfx1250 and port limits. The result is raised to at least 128 MiB and rounded down to a multiple of 128 bytes. When unset, gfx1250 is limited to 256 MiB and every architecture is limited by the smallest non-zero port `max_msg_sz` across devices (a port reporting 0 does not participate), with the same floor and rounding.
* `RCCL_IB_UDMA_POLICY` (default `0`): selects how QPs are assigned to the two uDMA pipelines of an AINIC with the `IB-CAST` transport. `0` pins each channel's send QPs, and separately its receive QPs, to one pipeline per device, `1` round-robins P2P QPs, `2` leaves the choice to the driver, and `3` splits each connection across both pipelines (the default of two QPs per connection is enough; splitting is lost with one QP per connection and on RMA comms). Out-of-range values log a warning and fall back to `0`.
* `RCCL_DDA_LL128_ASYNC_WIRE` (default `0`): opt in to the LDS-staged writer for the gfx1250 DDA LL128 two-shot `ncclAllReduce`, taken from 2 MiB per-rank shards on wave32 communicators. It stages each warp's wire stores in two 2 KiB LDS windows through async LDS stores. The default keeps the cooperative writer and no dynamic LDS. Other architectures are unaffected.
* `RCCL_CE_AR_2SHOT_MIN_BYTES` (default `-1`): overrides the minimum message size for the CE 2-shot AllReduce path. When `-1`, resolved from `ceNonRegMin[AllReduce]` in the per-arch table.
* `RCCL_CE_REDUCESCATTER` (default `0`): opt-in Copy Engine ReduceScatter on a single-node symmetric communicator with `CTA_POLICY_ZERO`. Always stages through `ceARTmpBuf`; user-buffer registration is not required. No message-size cap (large messages are pipelined). Inside `ncclGroupStart`/`ncclGroupEnd` only BF16 `ncclAvg` is eligible. Messages below `RCCL_CE_COLL_MIN_BYTES` skip CE; that variable is shared with the other non-AllReduce CE collectives, and the arch tables set no ReduceScatter floor.
* `RCCL_CE_REDUCE_PER_CHUNK` (default `0`): launch a finite reducer after each staged ReduceScatter chunk instead of keeping a persistent grid resident while SDMA is in flight. The opt-in mode reserves `RCCL_CE_REDUCE_PER_CHUNK_SLOTS` staging slots; the default path remains double-buffered.
* `RCCL_CE_REDUCE_PER_CHUNK_SLOTS` (default `2`): number of CE staging slots reserved when `RCCL_CE_REDUCE_PER_CHUNK=1`. Values below 2 are raised to 2, values above 8 are lowered to 8, and non-positive values keep the default.
* `RCCL_CE_REDUCE_MAX_BLOCKS` (default `46`): cap the CE local-reduction grid at runtime, clamped to the compiled range of 1 through 92 blocks. The default comes from the compile-time macro `NCCL_CE_REDUCE_DEFAULT_BLOCKS`.
* `RCCL_CE_COLL_MAX_BYTES` (default `-1`): overrides the CE registered-window and 2-shot size cap for all non-AllReduce collectives (AllGather, AlltoAll, etc.). When `-1`, resolved from `ceRegMax[func]` or `ceNonRegMax[func]` in the per-arch table.
* `RCCL_CE_COLL_MIN_BYTES` (default `-1`): overrides the minimum message size for CE non-AllReduce paths (both registered-window and scratch). When `-1`, resolved from `ceNonRegMin[func]` in the per-arch table.
* `RCCL_SYM_K_MAX_BYTES` (default `-1`): overrides the symmetric-kernel upper bound for all collectives. When `-1`, resolved from `symMaxR2[func]` (eager) or `symMaxR2Graph[func]` (graph-capture) in the per-arch table. `kThreshUnlimited` (SIZE_MAX) in the table means no suppression.
* `RCCL_SYM_K_MIN_BYTES` (default `-1`): overrides the symmetric-kernel lower bound for all collectives. When `-1`, resolved from `symMinR2[func]` in the per-arch table. Below this size, DDA is preferred over symk.
* `RCCL_IB_GDR_FLUSH_FLAG` (default `0`): replaces the GPUDirect RDMA flush of Simple-protocol receives in the `IB` network transport. Instead of the proxy fencing each receive with an RDMA read and waiting for it, the sender writes a per-QP flag into GPU memory after the payload without relaxed ordering, and the GPU waits for it. A communicator uses it only when every rank enables it and can use it (gfx942 or gfx950, the `IB` transport, and no adaptive routing, out-of-order receive queues, ID-based receive matching (`NCCL_IB_RECEIVER_SIDE_MATCHING_SCHEME=1`) or port-failover resiliency (`NCCL_IB_RESILIENCY_PORT_FAILOVER`)); otherwise every rank keeps the RDMA read flush. Connections over a fused NIC (NIC Fusion, including a fused vNIC chosen by subnet-aware routing), with more than 8 QPs per request, or that cannot register the flag memory also keep it. On gfx950 with 2 to 8 nodes of 8 GPUs, such a communicator also selects Ring/LL128 from 16 MB per node, Tree/Simple from 32 MB per node and Ring/Simple from 64 MB per node for `ncclAllReduce`, and switches `ncclReduceScatter` from LL128 to Simple above 6 MB per rank instead of 8 MB, unless `NCCL_ALGO` or `NCCL_PROTO` is set. On MI355X it raises large `ncclAllReduce` and `ncclReduceScatter` bandwidth by 10 to 22% and 1 to 8 MB `ncclAlltoAll` by 4 to 12%.
* `RCCL_IB_GDR_FLUSH_FLAG_TUNE` (default `0`): additional tuning for communicators that use `RCCL_IB_GDR_FLUSH_FLAG` on gfx950 with 8 GPUs per node on 2 to 8 or 16 nodes. Ring and tree connections get a 4x LL128 buffer (send/recv keeps the default, and `NCCL_LL128_BUFFSIZE` disables it); `ncclAllReduce` selects Ring/LL128 from 12 MB per node up to what one ring loop carries, then Tree/Simple up to 64 MB per node and Ring/Simple on 48 channels up to 128 MB per node, and Tree/Simple from 8 to 64 MB per node on 16 nodes; `ncclReduceScatter` keeps LL128 up to 7 MB per rank, then Simple, on 16 nodes too. All ranks must use the same value.
* `RCCL_PCIE_ORDERED_RING` (default `1`, also accepted as `NCCL_PCIE_ORDERED_RING`): pins the ring graph search to the order GPUs appear in the topology array, so every channel uses the same ring. Without it the search picks a different permutation per channel, so a device exchanges with many different peers; pinning the order reduces fan-out to one peer per direction per device across all rings, which cuts the connections, FIFO buffers and setup work each device carries. On gfx1250 partitioned (DPX) GPUs the unpinned search also mixes scale-up and scale-in hops between channels; pinning keeps the two partitions of a die adjacent, though ring throughput is bounded by its slowest hop either way. This constrains GPU visitation order only: path validation, bandwidth constraints and backtracking are unchanged. It applies to gfx1250 ring graphs on a single host where every rank is a GPU of that topology, so trees, CollNet, other architectures and multi-host communicators are unaffected, and `NCCL_GRAPH_FILE` and `NCCL_RINGS` still take precedence. Set `0` to restore the unconstrained search, or `2` to fail communicator initialization instead of falling back when no ordered ring passes validation.
* `RCCL_DDA_BC` (default `-1`): controls DDA `ncclBroadcast` on the gfx1250 fabric path and the single-node 8-rank IPC path on gfx950 and gfx942. When unset, Broadcast follows the per-architecture table, which turns it on for gfx1250, gfx950 and gfx942 and leaves other archs on their previous path. `0` turns it off and a positive value turns it on. The tier ceilings still apply. On gfx1250, `RCCL_DDA_LL_THRESHOLD` and `RCCL_DDA_LL128_THRESHOLD` replace the table's Broadcast ceilings; they apply to every collective, so setting them for another collective also changes these ceilings. On gfx950 and gfx942, the IPC Broadcast is the DDA Simple one-shot, and `RCCL_DDA_THRESHOLD` replaces its ceiling.
* `RCCL_DDA_BC_MAX_BLOCKS` (default `0`): on gfx1250, lowers the per-rank block count of the DDA `ncclBroadcast` kernels below the CU-derived cap; 0 keeps the cap. gfx950 and gfx942 ignore it.
* `RCCL_DDA_LL_BC_THREADS` (default `256`): block size of the DDA LL one-shot `ncclBroadcast` kernel. Values that are not a multiple of the wave size or exceed 512 fall back to the default.
* `RCCL_DDA_LL128_BC_THREADS` (default `512`): block size of the DDA LL128 one-shot `ncclBroadcast` kernel. Values that are not a multiple of the LL128 warp (32 on gfx1250) or exceed 512 fall back to the default.
* Compatibility with NCCL 2.32.6.
* NCCL profiler plugin API v8. A plugin can ask NCCL to stamp a CPU timestamp (`tsCpu`) on each event, on the clock it selects with `cpuClock` at init; by default NCCL reads no clock and the plugin times events itself, as in v7. Plugins built against v1 to v7 still load.
* Two profiler plugins at once: `NCCL_PROFILER_PLUGIN` accepts a comma-separated list of up to two plugins, and each plugin receives only the event types it enabled.
* The `DIAG` debug subsystem (`NCCL_DEBUG_SUBSYS=DIAG`), which logs detailed results from the active and RAS diagnostics. It is not in the default subsystem set.
* `NCCL_CE_BATCH_CAPTURE_ENABLE` (default `0`): opt-in use of the Copy Engine batch-copy API (`hipMemcpyBatchAsync`) for batched copies captured into a graph; also requires `RCCL_CE_BATCH_ASYNC_ENABLE` and runtime batch-API support.
* `NCCL_CFT_UC_TEAM_SIZE` / `NCCL_CFT_MC_TEAM_SIZE` (default `0`): upstream unicast/multicast CFT team-size overrides. No-op on RCCL: ROCm has no logical endpoints, so CFT teams stay one rank regardless of these values.
* `NCCL_USE_CMAKE`: build-time switch read by `device/general/generate.py` to print the generated kernel-file list for a CMake build instead of writing `rules.mk`. Not an RCCL runtime variable; RCCL's own build does not use this path.
* `NCCL_RUBIN_SM_BW` (default `24`): per-CTA bandwidth upstream uses to size ring compute channels on Rubin and later GPUs. Compiled out on HIP, so it has no effect on RCCL.
* `NCCL_SYM_GENK_ENABLE` (default `0`): enables upstream's generic symmetric-kernel (GENK) path. RCCL builds without it, so setting it only logs that it is ignored.
* `NCCL_RMA_RANK_STRIDE` (default unset): temporary override for the RMA-context rank stride, used when the stride RCCL derives automatically does not fit. An explicit invalid value still fails initialization.
* `NCCL_SYMK_LL_SCRATCH_SIZE` (default `256 << 10`): size of the scratch buffer the symmetric LL kernels stage through.
* `NCCL_GIN_GDAKI_CQ_TYPE` (default `0`): completion-queue type for the GDAKI IB GIN backend.
* `NCCL_GIN_GDAKI_Q_COUNTER` (default `1`): diagnostic only. Gives GDAKI queue pairs a dedicated GIN-owned queue-counter set; `0` leaves them on the device's default counter set.
* `NCCL_NVLS_FIFO_LAYOUT` (default `-1`): selects the NVLS staging-FIFO slot-addressing layout (`0`, `1` or `2`); `-1` picks automatically by topology and architecture.
* `NCCL_EMIT_LTO_IR` CMake option (default `OFF`): builds and installs `librccl_device.ltoir` to `lib/rccl`, the AMDGPU counterpart of NCCL's LTO IR library. It has the same device API surface as `librccl_device.bc` (`NCCL_EMIT_LLVM_IR=ON`), but is compiled without running the optimizer, so inlining happens at the consumer's device link with the real call sites visible. Link it the same way as the `.bc` (`-Xoffload-linker librccl_device.ltoir`). `LTO_IR_ARCH` and `LTO_IR_CXX_STD` select its target and C++ standard; when left empty they follow `BITCODE_LIB_ARCH` and `BITCODE_CXX_STD`. Either option can be enabled without the other.
* `NCCL_SYM_AG_HIER_CTAS` (default `0`): block count for `AllGather_HierLsaST`. `0` uses 64 blocks when the gathered size is below 1 GiB and 72 from 1 GiB up, raised to `NCCL_MIN_CTAS` when that is higher. A positive value uses that count for every size, clamped to `MAXCHANNELS`. `NCCL_SYM_CTAS`, when set, is used instead, capped at this limit. The launch can still drop blocks that do not fill a package group. All ranks must set the same value; on a partitioned communicator, initialization fails when they do not.
* `NCCL_SYM_AG_HIER_CHUNK_BYTES` (default `0`): largest chunk one block of `AllGather_HierLsaST` or `AllGather_HierLsaTmaST` pushes. `0` uses 256 KiB. A positive value replaces that, clamped to 1 GiB, and is read once when the communicator is created. All ranks must set the same value; on a partitioned communicator, initialization fails when they do not.
* The gfx1250 DDA LL128 `ncclAllReduce` adds peer-parallel one-shot and two-shot kernels, on by default; the new `RCCL_DDA_LL128_AR_PEER_PARALLEL=0` restores the previous kernels.
* Added `RCCL_DDA_LL128_BC_THREADS`: overrides the thread count per block for the DDA fabric Broadcast LL128 two-shot kernel on gfx1250. Must be a multiple of 32 (the LL128 warp size) between 32 and 512 inclusive; e.g. `RCCL_DDA_LL128_BC_THREADS=256`. Out-of-range or non-multiple values are silently ignored and 512 is used instead.
* Added `RCCL_DDA_LL128_BC_FANOUT`: controls the fan-out degree of the scatter phase of the DDA fabric Broadcast LL128 two-shot collective on gfx1250 (default 0, which uses a flat scatter to all peers).
* `NCCL_GIN_ALLGATHER_ENABLE` (default `1`): selects the single-node GIN AllGather on gfx950 and gfx1250 when the buffers are single-segment `NCCL_WIN_COLL_SYMMETRIC` device windows. Set `0` to keep the previous AllGather algorithms.
* `NCCL_GIN_ALLGATHER_MIN_BYTES` (default `0`): per-rank byte floor below which GIN AllGather is not selected.
* `NCCL_GIN_ALLGATHER_SDMA_MIN_BYTES` (default 8 MiB): per-rank byte threshold at or above which GIN AllGather uses SDMA puts instead of LSA copies.
* `NCCL_GIN_ALLGATHER_GFX1250_ENABLE` (default `0`): opt in to GIN AllGather on gfx1250, including DPX. Left off, gfx1250 keeps the pre-existing AllGather selectors.
* Documentation for `NCCL_NET_GDR_MLOPART` (default `1`), which controls GPU Direct RDMA for MLO partitions. Setting `0` opts MLO partitions out of GPU Direct RDMA, except partition 0 on PCI function 0, which keeps it. The variable was missing from the environment-variable reference.
* `RCCL_ADDON_DONE_EVENT_ORDERING` to disable done event ordering for addon collectives that launch on the user's stream through `rcclAddonLaunch` (DDA, hierarchical, GIN SDMA, and Copy Engine 2-shot AllReduce and ReduceScatter). It is on by default. With `RCCL_ADDON_DONE_EVENT_ORDERING=0`, those launches neither wait on nor record the communicator's done event, and the application must order collectives issued on different streams itself. Collectives on the native enqueue path, including Copy Engine collectives launched by `ncclLaunchCeColl`, are unaffected and still wait on and record the done event. With `0`, destroy and abort use a device-wide sync, because the done event no longer covers in-flight addon work on the user's stream.
* `RCCL_GIN_ANVIL_FABRIC_MEM` (default `0`): registers symmetric windows of the Anvil SDMA GIN backend (`NCCL_GIN_TYPE=7`) through exported fabric VMM handles instead of the LSA window, on gfx1250 + MNNVL communicators with one clique covering every rank and cuMem enabled. Registrations are reference-counted per buffer, and every rank votes on each setup step, so one rank's failure fails the registration on all of them instead of leaving peers blocked in an allgather. Every rank must opt in; otherwise every rank keeps LSA registration and the ranks that opted in log a warning. Default runs keep LSA registration; each Anvil SDMA connect now runs one small allgather for the vote.
* `RCCL_GIN_ANVIL_FABRIC_POD` (default `0`): lets the Anvil SDMA GIN backend (`NCCL_GIN_TYPE=7`, or `NCCL_GIN_TYPE` unset) serve MI450 (gfx1250) communicators of up to 16 ranks that span hosts within one fabric pod (MNNVL, one clique covering every rank, cuMem enabled). Requires `RCCL_GIN_ANVIL_FABRIC_MEM=1` and a full GIN connection (not `NCCL_CROSS_NIC=0`, which connects GIN by rail), and every rank must set both. Ranks agree on it with one small allgather during init of a multi-host communicator of up to 16 ranks with a full GIN connection and Anvil SDMA on every rank, so a rank outside the pod votes no rather than leaving its peers waiting. In a pod, peers on other hosts are reached through their fabric-mapped memory using this host's SDMA engines, each peer with its own SDMA queue per local GPU, and the existing signal connectivity check fails `ncclDevCommCreate` if those copies cannot reach a peer. Without the opt-in, and always on MI300X (gfx942) and MI350 (gfx950), which have no scale-up fabric between hosts, RCCL removes Anvil SDMA from multi-host communicators as before, now logging the reason at `NCCL_DEBUG=INFO`, and PROXY or rocSHMEM GDA serves them. Queue setup also refuses peers on another host outside a pod instead of mapping them onto a local GPU. The pod serves the device API; the host-API GIN SDMA `ncclAlltoAll`, `ncclAllGather` and `ncclAllReduce` stay on single-host communicators, so in a pod those calls use the other algorithms.
* gfx1170 and gfx1171 GPU target support, in RCCL and rccl-tests. Like gfx1151, they are APUs deployed one GPU per node, so they take the gfx1151 host policies: load-balanced ring construction and connection, and the tuning table's channel thresholds with one GPU per node.
* `tuning_model_12`: a separate tuning table for gfx1170 and gfx1171. Its values are currently copied from the gfx1151 table (`tuning_model_9`), as placeholders until gfx117x sweep data is available.
* `NCCL_HIER_CE_COLL_AG_RAIL_RING_THRESHOLD` (default `-1`, which selects 2 MiB): per-rank bytes at and above which the automatic selection of `NCCL_HIER_CE_COLL_AG_RAIL_RING_ENABLE=-1` uses the ring on three or more nodes. 2 MiB per rank is 64 MiB of total AllGather size on 4 nodes, 128 MiB on 8 and 256 MiB on 16 with eight GPUs per node.
* `RCCL_DDA_AR_TREE_KERNEL_COPY_MAX_BYTES` sets the largest DDA IPC tree `ncclAllReduce` message whose kernel copies the send buffer itself, overriding the 4 MiB gfx942 and gfx950 default; `0` keeps every tree message on the copy before the launch.
* RAS diagnostics report `amdgpu` GPU faults from the host kernel log: GPU resets, failed GPU resets, ring timeouts, GPU page faults, and uncorrectable hardware errors, including RAS poison events. The findings appear in the `Xid/SXid` check of `NCCL_RUN_RAS_DIAGNOSTICS=1` and `rcclras -D`, with the PCI addresses of the affected GPUs. The check previously found only NVIDIA Xid and SXid events and so always reported `[OK]` on AMD GPUs.
* `rccl_ep` internode dispatch and combine: a group spanning several nodes keeps load/store access within each node and reaches the other nodes with `ncclSend`/`ncclRecv`, so any RCCL network transport works. It is opt-in: the Python `ElasticBuffer` takes it only when every rank passes `allow_internode=True`, and refuses a group spanning nodes otherwise. New C entry points `ep_create_nodes`, `ep_inter_counts` and `ep_inter_bind`; up to 64 ranks, 16 per node and 16 nodes.
* Multi-segment DMA-BUF registration for NET transfers on `IB-MSEG` with `NCCL_MULTI_SEGMENT_REGISTER=1`: a send or receive buffer spanning several physical segments registers one memory region per segment, up to the build-time limit `RCCL_IB_REG_SEG_DEFAULT` within the device's `max_mr`, and uses GPUDirect RDMA instead of staging; GIN and port-failover connections still stage it. When the two ends of a connection reach different multi-segment decisions from `NCCL_MULTI_SEGMENT_REGISTER`, `NCCL_DMABUF_ENABLE` or `NCCL_IB_RESILIENCY_PORT_FAILOVER`, the accepting rank fails with `ncclInvalidUsage` and its peer sees the connection close. Per multi-segment connection, each side's 128 KiB CTS FIFO becomes a 512 KiB slot array (about 384 KiB more per side) and the send side adds about 11 KiB of segmented-send state.
* Multi-segment DMA-BUF registration for GIN and RMA on `IB-MSEG` with `NCCL_MULTI_SEGMENT_REGISTER=1` and `NCCL_DMABUF_ENABLE=1`: a symmetric window spanning several physical segments registers one memory region per segment, up to 1,024 segments within the device's `max_mr`, and RMA operations split at segment boundaries. Every rank needs the same segment count and ranks times segments must stay within 1,048,576; otherwise a device-memory window is left unregistered with GIN, and a GIN-only window or one with a host segment fails with `ncclInvalidUsage` on every rank. Windows with a host segment also need `NCCL_SYM_REUSE_SYSMEM_HANDLES=1`, and with the switch on the GIN and RMA proxies cap in-flight requests per peer at 32.
* `RCCL_DDA_IPC_BANKED_SCRATCH` (default `-1`, per-arch table): `0` turns the banked DDA IPC scratch off, any other value turns it on.
* Added the hierarchical symmetric AllReduce kernel `AllReduce_HierLsaLDST` for gfx1250 partitioned communicators. Where it can run, symmetric `ncclAllReduce` selects it unless `NCCL_SYM_KERNEL` forces another kernel.
* `NCCL_SYM_HIER_PIPELINE` (default `-1`, size schedule) sets whether `AllReduce_HierLsaLDST` splits its warps into concurrent roles (`1`) or runs every role on all warps in turn (`0`). All ranks must set the same value. On a partitioned communicator, initialization fails with `ncclInvalidUsage` when they do not.
* On DPX communicators, registered `float32` and `bfloat16` sum AllReduce takes `AllReduce_HierLsaLDST` from 8 MiB, or from 2 MiB when the communicator spans more than one host, with no upper size limit. Smaller sizes and other communicators keep their previous selection.
* Host-hierarchical AllReduce, controlled by `RCCL_HOST_HIER_ALLREDUCE`: a ReduceScatter within each physical host, an AllReduce across hosts, and an AllGather within each host, on communicators split by host hash. By default (`-1`) it is used on gfx1250 when every rank is in one MNNVL clique and the communicator set up DDA fabric (communicators made by `ncclCommSplit` do not), for FP32 sum AllReduce on buffers outside registered windows, with eight ranks per host (DPX tuning table) on two, four or eight hosts, at the message sizes where it measured faster than the default path. `1` enables it for every eligible AllReduce and `0` disables it. It reports as `HierAR` through `rcclGetAlgoName()` (new `rcclAddonAlgos_t` value `RCCL_HOST_HIER_ALLREDUCE`).
* `coll_pool_high_water`, `proxy_op_pool_high_water` and `proxy_step_pool_high_water` fields in the ACCL profiler plugin summary line.
* Added `RCCL_FP8_RS_WIDEN_MIN_RANKS` (default `0`, off) to sum fp8 `ncclReduceScatter` (`ncclSum`, `ncclAvg`) in float and round once on communicators of at least that many ranks. The default fp8 ring loses precision as the rank count grows. The float sum moves 2x to 4x the network bytes of the fp8 ring. `RCCL_FP8_RS_WIDEN_SCRATCH_MB` (default `64`) sets the size of its scratch, allocated at init.
* `RCCL_IB_WRITE_ONLY` (default `-1`): selects the write-only GIN protocol for the GIN proxy over the `IB-CAST` transport on NICs that cannot complete RDMA READ or ATOMIC FETCH_ADD. Get and Signal are emulated with RDMA WRITE and WRITE_WITH_IMM, so GIN works on those NICs. `-1` switches to write-only only when a loopback probe reports a missing verb, so NICs that support both keep the native path. `0` forces native verbs and `1` forces write-only. Every rank must use the same mode. A GPU-window flush keeps the RDMA READ fence on NICs where only FETCH_ADD failed. Without a working READ RCCL has no fence of its own for GPU windows. On AINIC with the default `NCCL_GDR_FLUSH_DISABLE=1` such a flush completes at once and relies on the driver's GDR flush, as the IB-CAST P2P path does. On other NICs, or with `NCCL_GDR_FLUSH_DISABLE=0`, it is declined with `ncclInvalidUsage`.
* Added a hierarchical DDA AllGather for the fabric path on gfx1250 in DPX mode, for unregistered buffers on communicators whose ranks form two or more devices of consecutive ranks. Each rank pushes its chunk to the matching rank on every other device and to the other ranks on its own device, and forwards each chunk it receives to those ranks, so every chunk crosses into each device once. It runs ahead of the DDA LL128 tier, from 32 MiB of total receive on communicators of up to 16 ranks and from 16 MiB above that, up to 1 GiB on communicators of fewer than 4 nodes and up to 512 MiB on 4 or more nodes. Larger or smaller messages use the other tiers.
* Added `RCCL_DDA_AG_HIER`: set to `1` to enable the hierarchical DDA AllGather. It is off by default (`0`) and applies only inside the window of the architecture table. Setting `RCCL_DDA_THRESHOLD`, `RCCL_DDA_LL_THRESHOLD` or `RCCL_DDA_LL128_THRESHOLD` also turns it off, so those thresholds keep their meaning.
* Added `RCCL_DDA_AG_HIER_BLOCKS`: overrides the number of blocks (workgroups) the hierarchical DDA AllGather launches, capped by the communicator's fabric block limit. The default is `0`, which uses 72 blocks when the total message size (per-rank bytes times ranks) is up to 32 MiB and 96 blocks above that. Must be the same on every rank.
* Added `RCCL_DDA_AG_HIER_CHUNK_BYTES`: overrides the largest chunk in bytes that a block of the hierarchical DDA AllGather moves between synchronization flags. The default is `0`, which uses 32768 (32 KiB). Other values are rounded down to a multiple of 16 bytes, with a minimum of 16. Must be the same on every rank.
* `RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE` (default 512 MiB), `RCCL_DDA_FABRIC_LL_BUFFER_SIZE` (default 256 MiB) and
  `RCCL_DDA_FABRIC_LL128_BUFFER_SIZE` (default 576 MiB): fixed sizes of the per-protocol regions of the gfx1250 DDA
  fabric scratch. CE-scratch shares the Simple region. The defaults cover every DDA tier limit in the gfx1250 arch
  tables: the LL region up to 32 ranks, the Simple region at any rank count, and the LL128 region at any rank count
  except SPX `ncclReduceScatter` from 32 ranks above about 270 MiB, which takes the non-DDA path. `0` disables a region
  and every DDA tier that stages through it. A message that does not fit its region falls back to the next tier. The
  sizes must match on every rank; when they differ, every rank skips the fabric DDA path.
* Added an opt-in gfx1151 full-mesh AllReduce fast path, gated by `RCCL_DIRECT_A2A_ENABLE` (default off). Messages up to a per-rank-count maximum (64 KiB at 2 ranks, 128 KiB at 3, 16 MiB at 4) take it: one-shot up to `RCCL_DIRECT_A2A_ONESHOT_THRESHOLD` (default 64 KiB; always at 2 ranks), two-shot above. `RCCL_DIRECT_A2A_MAX_BYTES` overrides the maximum for every rank count (0 disables, cap 32 MiB). All ranks use the smallest threshold and maximum set on any rank. The data path is hand-validated on gfx1151; host eligibility tests run in CI.
* `RCCL_GRAPH_PROXY_BATCH` (default `0`): in a captured graph, one host node per communicator uploads the proxy ops of all of that communicator's collectives in the graph at the start of each replay, instead of one host node per collective. Communicators split with `splitShare` share one host node, so their proxy ops are posted in capture order.
* `RCCL_DIRECT_A2A_GRAPH` (default `0`): also selects the DIRECT_A2A AllReduce path under graph capture (requires `RCCL_DIRECT_A2A_ENABLE=1`); used only if every rank sets it.
* `librccl_device.bc` (`NCCL_EMIT_LLVM_IR=ON`) exports the device-API entry points a scalar-only FFI such as FlyDSL needs, declared in `nccl_device_wrapper.h`: the `ncclDevComm` accessors; the barrier sessions, through `ncclLsaBarrierSession{InitH,Arrive,Wait,Sync}_P`, `ncclGinBarrierSession{Init,Sync}_P` and `ncclBarrierSession{Init,InitWorld,Sync}_P` (the existing `Destroy` exports already take a pointer); the GIN data path (`ncclGinPut_P`, `ncclGinPutValue_P`, `ncclGinSignal_P`, `ncclGinFlush_P`, and the signal and counter reads, waits and resets); the resource-buffer pointers, `ncclGetResourceBuffer{Local,Lsa,Peer}Pointer_X`; and `sizeof`/`alignof` getters for `ncclGin_C` and the session types. Structs passed by value in the C++ API are passed by pointer or flattened: a team as `{nRanks, rank, stride}`, a scope as 0=thread, 1=block, 2=device, 3=system (HIP's numbering), a signal op as 0=inc, 1=add. These are the FFI route to GIN; the C++ `ncclGin` API is the route for C++ code.

### Changed
* An empty `NCCL_GIN_TYPE` now counts as unset for the in-tree GIN backends, as it already did for the backend filter: Anvil SDMA initializes and `RCCL_GIN_TYPE_LIST` applies. Previously an empty value turned Anvil SDMA off.
* On gfx1250, cuMem auto-detection (`NCCL_CUMEM_ENABLE=-2`, the default) no longer requires Linux kernel 6.8 or later; it enables cuMem whenever the ROCm version, VMM support and runtime probe checks pass. The runtime probe now also exports a DMA-BUF, so hosts that cannot export one keep cuMem off. Kernel 6.8 or later is still recommended for performance, and RCCL logs a warning when cuMem runs on an older kernel. Set `NCCL_CUMEM_ENABLE=0` to keep cuMem off.
* On gfx1250 SPX and CPX (not DPX), registered sum AllReduce from 8 MiB, where the symmetric kernel gives way, runs on DDA in graph capture where Ring would run, up to max(32 MiB, nRanks x 2 MiB), and on the DDA LL128 two-shot instead of CE-registered outside capture for per-rank shards of 512 KiB to 1 MiB when the LL128 tier is on; either launch stays within the blocks and threads of the backend it replaces. These bounds come from the arch table, so `RCCL_IGNORE_ARCH_TABLE=1` restores the previous selection.
* `NCCL_MULTI_SEGMENT_REGISTER` default changed `1` -> `0` on HIP and stays `1` on other builds. On HIP, multi-segment registration stays off until a job sets the variable. Set `1` to register one DMA-BUF memory region per physical segment where the transport supports it.
* NET registration counts physical segments over the whole registered buffer, not only the range a collective touches. With `NCCL_MULTI_SEGMENT_REGISTER=0`, a collective on any part of a multi-segment registration skips NET registration and stages, instead of retrying a single-region registration on every collective.
* GIN window registration on HIP fails with `ncclInvalidUsage` when the window spans several device-memory segments, instead of registering a memory region that covers only the first segment, and when it contains host VMM memory and `NCCL_DMABUF_ENABLE=0`.
* `install.sh --all_unrolls` (`-DBUILD_ALL_UNROLLS=ON`) now adds the unroll factors the multi-arch default skips (8 and 16) on top of each architecture's existing set. It no longer replaces that set or clears the gfx1250 pin on unroll 32. The flag stays off by default, so a normal build does not compile unroll 8 or 16.
* The GIO topology model is applied only to systems with exactly 16 GPUs. It was previously applied to any system with 16 or more GPUs, where the 16-GPU model does not describe the topology; such systems now fall through to the other models.
* Enabled the single-node one-slice optimization for gfx1250, which was previously limited to gfx942 and gfx950. Ring Simple AllGather, AllReduce and ReduceScatter now use one slice per chunk instead of two, halving the per-chunk peer handshakes. The gain is largest below about 128 MB and tapers to a few percent at multi-GB sizes, where the ring is already near the link bandwidth. LL, LL128 and non-ring algorithms are unaffected.
* On gfx1250, the DDA LL128 `ncclAllGather`, `ncclAllReduce` and `ncclReduceScatter` receivers keep each line's payload from the cooperative load that saw its flag instead of reading the slice a second time. The DDA scratch bank is now floored to 128 bytes instead of 16, so an LL128 wire line never straddles two 128-byte lines when `RCCL_DDA_FABRIC_BUFFER_SIZE` sets an unaligned size. Results are unchanged. Other architectures are unaffected.
* `fp8_e4m3` and `fp8_e5m2` sum reductions on gfx1250 convert eight elements per instruction using the packed conversion instructions, instead of two. Results are unchanged. Other architectures and reduction operators are unaffected.
* The rocSHMEM GDA GIN backend (`NCCL_GIN_TYPE=6`) now sets the RoCE traffic class of its queue pairs from `NCCL_GIN_IB_TC`, then `NCCL_IB_TC`, then the communicator traffic class, matching the IB proxy backend. It previously read `ROCSHMEM_GDA_TRAFFIC_CLASS`, which no longer affects these queue pairs. The default remains traffic class 0 when none of these is set.
* `NCCL_SYM_TMA_ENABLE` now defaults to `1`, matching NCCL 2.31.2, so on gfx1250 (MI450) the Tensor Data Mover symmetric kernels (`AllGather_TmaST`, `AllReduce_RSxTmaLD_AGxTmaST`, `ReduceScatter_TmaLD`) are offered to the symmetric cost model whenever an application uses symmetric registered memory. The cost model selects them only where their deep loop engages, and launches them at the widest allowed block count. They require 16-byte aligned buffers and a build with gfx1250 in `GPU_TARGETS` and a ROCm SDK that ships the TDM descriptor header. For in-place AllGather and ReduceScatter the per-rank slice must also be a multiple of 16 bytes, so that every rank selects the same kernel. Other architectures are unaffected. Set `NCCL_SYM_TMA_ENABLE=0` to restore the previous behavior.
* rccl-tests `-A 1` (and `rcclGetCollImplInfo` / `rcclSymKGetInfo`) now report a symmetric collective that selects a Tensor Data Mover kernel as `SymTDM` instead of `SYM`. The symmetric reporting query also accounts for buffer alignment, so it no longer omits the TDM kernels that the live dispatch would pick.
* The AMD Pensando 'ionic' RDMA provider for the rocSHMEM GDA GIN backend (`NCCL_GIN_TYPE=6`) now properly enforces the required support for creation of 'collapsed' single-entry completion queues. If network driver and firmware support for this feature is unavailable, an initialization failure will occur rather than a silent fallback to plain completion queues.
* DDA LL128 eligibility functions (`ddaLL128ArOneShotEligible`, `ddaLL128ArTwoShotEligible`) no longer check `RCCL_DDA_LL`. LL and LL128 are now independently gated: `RCCL_DDA_LL=0` disables only the LL tier; `RCCL_DDA_LL128=0` disables only the LL128 tier. Both checks are enforced via `rcclDdaLLThresholdTab` / `rcclDdaLL128ThresholdTab` at the selector level, which return 0 when the respective param is disabled.
* The gfx1250 arch table enables DDA LL128 for ReduceScatter (`ddaLL128Max[RS]`, up to 224 MiB total) and AlltoAll (`ddaLL128Max[A2A]`, up to 64 MiB total on the SPX table).
* With `NCCL_CTA_POLICY=2` (`NCCL_CTA_POLICY_ZERO`), AllReduce on registered symmetric windows now takes the registered CE path whenever it is available, even when the symmetric kernel is eligible, matching AllGather and upstream NCCL. A non-zero arch-table `ceRegMax[AllReduce]` no longer caps it under this policy; a zero entry and an explicit `RCCL_CE_AR_REG_MAX_MSG_BYTES` still apply.
* `RCCL_FORCE_CE` (default `1`): acts as a prerequisite gate for CE-scratch selection. When `RCCL_FORCE_CE=0`, CE-scratch is disabled entirely for all collectives regardless of other flags. When non-zero, CE-scratch fires if `CTA_POLICY_ZERO` (`-x 2`) is set (bypassing the size window) or if the message size falls within the arch-table `ceNonRegMax` window. AlltoAll CE-scratch now has a size window (`ceNonRegMax[AlltoAll]` in the per-arch table, currently 0 on all arches).
* Registered-window CE AllReduce is now eligible without requiring ``NCCL_CTA_POLICY=2``
  (``CTA_POLICY_ZERO``); it is gated only by the per-arch table window and ``RCCL_CE_ALLREDUCE``.
  ``RCCL_FORCE_CE_ALLREDUCE`` now applies exclusively to the non-registered (2-shot/staged) CE
  AllReduce path.
* `RCCL_FORCE_SYMMETRIC` (default `0`): when set to a non-zero value, biases the `ncclAllReduce`
  backend selector to prefer the symmetric kernel path over all other candidates. The selector
  still requires the operand buffers to be registered symmetric windows; if the symmetric
  path is ineligible the selector falls back normally.
* `RCCL_FORCE_DDA` (default `0`): when set to a non-zero value, biases the `ncclAllReduce`
  backend selector to prefer DDA (Direct Data Access) paths over all other candidates,
  including symmetric and Copy Engine. If no DDA path is eligible for the given message
  size and communicator the selector falls back normally.
* `hipcc` is no longer accepted as the CMake CXX compiler for RCCL builds. Use `amdclang++` directly (`-DCMAKE_CXX_COMPILER=amdclang++` or set `ROCM_PATH`). `hipcc` was a wrapper around `amdclang++` that is being phased out across the ROCm stack.
* gfx1250 DDA LL128 `ncclAlltoAll` (SPX table) takes messages up to 64 MiB total (was 1 MiB); larger messages take DDA VMM up to its 256 MiB ceiling, and Direct p2p above that.
* The AMD EPYC inter-socket link is modeled by Zen generation: 16 GB/s on Zen 1/2 (Naples, Rome), 24 GB/s on Zen 3/4 (Milan, Genoa, Bergamo), and 32 GB/s on Zen 5 (Turin). Graph search uses that weight when a path crosses CPU sockets, such as PCIe GPUs on different sockets or a GPU reaching a NIC on the other socket. xGMI GPU-to-GPU traffic does not cross this link. `NCCL_GRAPH_FILE` still overrides the computed graph.
* On gfx1250 DPX, the DDA LL128 `ncclAllGather` takes its block size and block cap from the DPX tuning table: 256 threads for gathered sizes of 4 MiB to 32 MiB, and at most 75 blocks from 1 MiB to 32 MiB. `RCCL_DDA_LL128_AG_THREADS` now defaults to `0` (unset) instead of `512`, so the table picks the block size, and 512 threads are used where it sets none. Setting it to a multiple of 32 up to 1024 still overrides the table. SPX, CPX and `RCCL_IGNORE_ARCH_TABLE=1` keep 512 threads and the fabric block cap.
* A graph XML file supplied through `NCCL_GRAPH_FILE` is now rejected with `ncclInvalidUsage` if its `nchannels` attribute does not match the number of `<channel>` elements present, instead of reading uninitialized channel data.
* A `<gpu>` element in an `NCCL_GRAPH_FILE` graph naming a `dev` the topology does not contain now returns `ncclInvalidUsage` rather than `ncclSystemError`, matching the other rejections of malformed graph files.
* gfx1250 AllToAll on MNNVL communicators uses a new register-packed DDA fabric LL128 kernel whose slots sit in the shared scratch bank layout.
* On gfx1250 DPX, AllToAll takes DDA LL128 above 128 KiB up to 16 MiB total. DDA LL now stops at 128 KiB (it ran to 2 MiB), and LL128 was capped at 1 MiB, below the old LL ceiling, so p2p took 2 to 16 MiB.
* The gfx1250 AllToAll DDA fabric LL128 kernel caps its grid at the communicator's CU budget, so every block is co-resident. On DPX, the tuning table caps it further at 72 blocks from 256 KiB to 16 MiB total.
* gfx1250 AllToAll skips the DDA fabric paths under `NCCL_CHECK_MODE` or on a suspended or revoked communicator, and takes the next path.
* `RCCL_DDA_LL128_A2A_THREADS` now defaults to `0`, which reads the arch table and keeps 256 threads where it sets none. It still overrides the table with a multiple of 32 up to 1024 (it took a multiple of 16 before). `RCCL_DDA_LL128_A2A_MAXBPP` (was default `64`) and `RCCL_DDA_LL128_A2A_LPB` (was default `4`) are now unset by default, so each warp moves one slice and the block budget alone caps the grid; when set, MAXBPP caps the blocks per peer column and LPB sizes them from 120-byte lines, both within the block budget.
* On gfx1250, a single-node FP8 e4m3 or e5m2 `ncclAllReduce` with more than 8 ranks no longer gets the 1024x ring penalty at or above the DDA LL128 ceiling, so the tuner can select Ring. The penalty stays when that ceiling is zero and for every other FP8 ring above 8 ranks.
* Updated the tuner plugin interface to v7, whose cost-model constants (`ncclTunerConstants_v7_t`) add a fifth compute-capability row. Plugins built against v2 to v6 still load.
* Updated the GIN plugin interface to v15. `ncclGinProperties_v15_t` adds `barrierOptions`, the context config replaces `rankStride` with a sorted `peerArray` of the peers to connect, and `connect` takes an abort flag. Plugins built against v13 or v14 still load.
* Updated the RMA plugin interface to v17. The context config replaces `rankStride` with `peerArray`, and `connect` takes an abort flag. Plugins built against v13 to v16 still load.
* The RCCL-only `NCCL_VERBS` debug subsystem flag moved from `0x40000` to `0x80000`, because NCCL 2.32.6 assigns `0x40000` to `NCCL_DIAG`. External plugins built against older RCCL headers that log with `NCCL_VERBS` are now shown under `DIAG`; rebuild them against the current headers.
* The CMake option that builds the LLVM bitcode library is now `NCCL_EMIT_LLVM_IR`, matching NCCL 2.32.6. `EMIT_LLVM_IR` is still accepted as an alias.
* `NCCL_SYM_NOWIN_ENABLE` is now also read by the symmetric-kernel cost model's candidate search. When set, symmetric LL kernels that do not need registered windows may run without one.
* `NCCL_P2P_NET_CHUNKSIZE` / `NCCL_P2P_PCI_CHUNKSIZE` / `NCCL_P2P_NVL_CHUNKSIZE` default changed from the literals `1 << 17` / `1 << 17` / `1 << 19` to `-2`, a sentinel for the built-in default. The resolved default on RCCL is unchanged, and RCCL's gfx942/gfx950 P2P net chunk-size override still applies first.
* `NCCL_IB_GID_INDEX` / `NCCL_IB_SL` / `NCCL_IB_TC` / `NCCL_IB_FIFO_TC` default changed `-1` -> `NCCL_PARAM_VAL_AUTO`, a renamed sentinel for the same automatic value; behavior is unchanged.
* `NCCL_IB_USE_INLINE` / `NCCL_IB_ECE_ENABLE` / `NCCL_IB_WARN_RAIL_LOCAL` / `NCCL_GDR_FLUSH_DISABLE` default literals changed from `0`/`1` to the equivalent `false`/`true`; behavior is unchanged.
* The GPUDirect RDMA flush in the `IB` and `IB-CAST` transports posts the RO=0 scratchpad RDMA_WRITE and the flush RDMA_READ in one `ibv_post_send` instead of two, when the scratchpad is in use (`RCCL_GDR_FLUSH_GPU_MEM_NO_RELAXED_ORDERING`, default `1`). The RC send queue still executes the write before the read, so the fence is kept, and each flush rings one doorbell instead of two.
* `RCCL_DDA_LL128_RS_THREADS` now defaults to `0`, which reads the arch table (it was `1024`). The gfx1250 DDA LL128 `ncclReduceScatter` adds a peer-parallel kernel for smaller messages, up to an arch-table cap that the new `RCCL_DDA_LL128_RS_PEER_MAX_BYTES` overrides (`0` turns it off), and its DDA LL and LL128 caps are retuned.
* On gfx1250, in-place AllToAll (`sendbuff == recvbuff`) no longer takes the DDA fabric tiers (LL, LL128 or VMM); it takes per-peer Send/Recv at every size. Out-of-place AllToAll is unchanged.
* The gfx1250 DDA fabric AllToAll LL kernel caps its blocks per peer at the communicator's CU budget divided by the rank count, so the grid stays within the budget, as the AllToAll LL128 grid does, whenever the rank count is at most the budget. Each peer keeps at least one block, so a larger communicator still launches one block per peer. The grid is unchanged at the default thresholds.
* On gfx1250 SPX, the AllToAll DDA ceilings are raised: DDA LL up to 128 KiB total (was 64 KiB), DDA LL128 above it up to 16 MiB (was 8 MiB), and the DDA fabric VMM push above that up to 256 MiB (was off). Larger messages take per-peer Send/Recv as before. `RCCL_DDA_LL_THRESHOLD`, `RCCL_DDA_LL128_THRESHOLD` and `RCCL_DDA_THRESHOLD` still override the table.
* Aligned the net proxy progress loops and the IB send, receive and completion polling functions to 64 bytes. A nearby change in code size was shifting those loops and slowing a 2-node 2 MiB `ncclReduceScatter` by about 4%.
* On gfx1250 DPX, where the hierarchical LSA AllGather (`AllGather_HierLsaST`) can run, symmetric `ncclAllGather` is now selected from 16 MiB total with no upper bound, in eager and graph mode, instead of from 128 KiB to 2 MiB. From 128 KiB to 16 MiB these communicators no longer use symmetric kernels. `RCCL_SYM_K_MIN_BYTES` and `RCCL_SYM_K_MAX_BYTES` still override this window. Communicators where the hierarchical kernel cannot run keep the previous window.
* On a gfx1250 partitioned communicator, where the hierarchical AllGather can run, initialization now fails with `ncclInvalidUsage` when ranks resolve different `minCTAs` or `maxCTAs` (`NCCL_MIN_CTAS`, `NCCL_MAX_CTAS` or the communicator config), `NCCL_SYM_CTAS`, `NCCL_SYM_AG_HIER_CTAS` or `NCCL_SYM_AG_HIER_CHUNK_BYTES`. The hierarchical AllGather pairs blocks across ranks, so these mismatches would hang it.
* On gfx1250 SPX, `ncclAllReduce` defaults change with the peer-parallel DDA LL128 kernels: unset `RCCL_DDA_LL128_ONESHOT_THRESHOLD` now means 4 MiB / `nRanks` (set, it applies at every rank count), unset `RCCL_DDA_LL_THRESHOLD` now means a 1 MiB DDA LL ceiling at every rank count (it was 32 MiB, or `nRanks` x 1 MiB from 8 ranks), and from 32 ranks DDA VMM no longer goes ahead of the LL tiers between 2 MiB and `nRanks` x 512 KiB.
* On gfx1250, a scale-out communicator (several hosts that are not one MNNVL clique) now models each GPU's link to the UALoE fabric switch with the value the platform reports, instead of a per-peer placeholder. Topologies without that value, such as older XML dumps, and intra-clique and single-host communicators are unchanged.
* On gfx1250, a single-node FP8 e4m3 or e5m2 `ncclAllReduce` with more than 8 ranks no longer gets the 1024x ring penalty at any size when DDA LL128 is enabled, not only at or above the DDA LL128 ceiling. Sizes that DDA declines, such as byte counts not divisible by the rank count, can now use Ring. The penalty stays when the DDA LL128 ceiling is zero and for every other FP8 ring above 8 ranks.
* On gfx1250 builds with `-DENABLE_TDM_SIMPLE=ON` and `RCCL_TDM_SIMPLE_ENABLE=1`, a Simple-protocol copy to two or more destinations, such as a ring AllGather step or the all-gather half of a ring AllReduce with unregistered buffers, now reads its source once and stores it to every destination, instead of running one TDM copy per destination. The whole copy goes through the TDM mover, split evenly across the warps.
* On gfx1250, Ring Simple's start-of-step barrier orders LDS only, and `reduceCopy` stores 16-byte packs as buffer stores. The CMake options `ENABLE_SIMPLE_STORE_FREE_STEP_START` and `ENABLE_SIMPLE_BUFFER_STORE` (default `ON`) restore the previous behavior when set to `OFF`.
* On gfx1250 SPX comms of up to 16 ranks, the `ncclAllReduce` DDA LL one-shot runs 256-thread blocks (previously 512), with 10-30% lower latency at 4 KiB-1 MiB on 4, 8 and 16 ranks. The spread two-shot keeps 512 threads and is chosen against the 256-thread one-shot block, so 16-rank messages of 4-128 KiB now run the one-shot instead. DPX and larger SPX comms keep 512 threads.
* On gfx1250 SPX, `ncclAllReduce` on 32 ranks (8 nodes of 4 GPUs) runs the DDA LL spread up to 2 MiB (previously DDA LL128 above 1 MiB), and Ring LL128 above 64 MiB (previously DDA LL128 up to 256 MiB), with 11-13% lower latency at 2 MiB, 128 MiB and 256 MiB. Other rank counts and DPX are unchanged.
* On gfx1250 SPX, `ncclReduceScatter` on 8, 16 and 32 ranks (2, 4 and 8 nodes of 4 GPUs) runs Ring LL128 up to 32 MiB per rank (previously 8 MiB per rank) before Ring Simple. Above the DDA LL128 caps this moves 512 MiB on 16 ranks and 1 GiB on 32 ranks from Ring Simple to Ring LL128, with about 9% lower latency. Other rank counts and DPX are unchanged.
* On MI350X (gfx950), multi-node AllReduce with 8 GPUs per node runs Tree instead of Ring up to 4 MiB per rank (32 MiB per node). Tree/LL128 is 12-32% faster than Ring/LL128 there on 4 and 8 nodes.
* On gfx1170 and gfx1171 integrated GPUs (APUs), GPU Direct RDMA is now allowed by default for a NIC up to `PHB` distance instead of `PXB`. The GPU sits on the CPU root complex, so every NIC is at least `PHB` away and was previously always refused GPU Direct RDMA; its memory is system memory, so there is no peer PCIe traffic for the `PXB` limit to avoid. The topology marks integrated GPUs with an `integrated="1"` attribute (from `hipDeviceAttributeIntegrated`), which discrete GPUs do not get. Other integrated GPUs, such as gfx1151, keep the `PXB` default and can opt in with `NCCL_NET_GDR_LEVEL=PHB`. A NIC on another socket (`SYS`) is still refused, and `NCCL_NET_GDR_LEVEL` still overrides the default.
* On gfx1250 DPX, the DDA `ncclReduceScatter` runs the peer-parallel LL128 kernel and 256-thread LL128 blocks (the DPX defaults of `RCCL_DDA_LL128_RS_PEER_MAX_BYTES` and `RCCL_DDA_LL128_RS_THREADS`), and its DDA LL cap is retuned.
* `NCCL_HIER_CE_COLL_AG_RAIL_RING_ENABLE` (default `-1`): the default now selects the inter-node rail algorithm of hierarchical Copy Engine `ncclAllGather` automatically instead of always using the direct path: direct on two nodes, and on three or more nodes ring once each rank contributes at least `NCCL_HIER_CE_COLL_AG_RAIL_RING_THRESHOLD` bytes. A positive value forces the ring and `0` forces the direct path, the previous default.
* On gfx942 and gfx950, single-node 8-rank `ncclAllReduce` on the DDA IPC tree path (above 256 KiB, up to 4 MiB) now copies the send buffer into the DDA scratch inside the kernel instead of with a separate copy before the launch, so each call is a single kernel. Larger messages keep the copy before the launch. Set `RCCL_DDA_AR_TREE_KERNEL_COPY_MAX_BYTES` to change the 4 MiB limit, or to `0` to turn the in-kernel copy off.
* In an MI450 (gfx1250) fabric pod (`RCCL_GIN_ANVIL_FABRIC_POD=1`), the Anvil SDMA GIN backend now shares SDMA queues between GPUs on other hosts once a GPU's local and remote queues would outnumber its SDMA engines, instead of opening more queues than engines. The scheduler puts two busy queues on one engine past that point, which is far slower than one queue carrying two peers. Each GPU keeps the queues it was given across communicators, so a later communicator, in another rank order or over a subset, reuses them. Layouts that fit, up to 4P12G, are unchanged.
* Multi-segment buffers (a VA range backed by several VMM allocations) are registered only with `NCCL_MULTI_SEGMENT_REGISTER=1`, DMA-BUF enabled and a network or RMA plugin that registers one memory region per segment; no plugin in this change does. Otherwise network user-buffer registration stages such a buffer and RMA registration skips such a symmetric window, as it also does when ranks have different segment counts, a rank has more than 1024 segments, or ranks times segments exceeds 2^20. An RMA put on a window without an RMA registration fails with `ncclInvalidUsage` at launch, not at the `ncclPut` call. With `NCCL_SYM_REUSE_SYSMEM_HANDLES=1`, GIN registers a host segment through its owner's fd. Symmetric windows share each segment with a handle type its allocation has, so with `NCCL_MNNVL_ENABLE=1` a window that mixes FABRIC device segments and POSIX-only host segments now registers, while a window whose POSIX segment would have to reach an LSA peer on another host fails with `ncclInvalidUsage` on every rank. The `RCCL_RMA_USE_DMABUF=0` default no longer strips DMA-BUF from an RMA NIC that cannot register GPU memory by virtual address (no `NCCL_PTR_CUDA`), since DMA-BUF is its only way to register GPU memory.
* `rccl_ep` C entry points check their arguments and fail with one `[rccl_ep] <fn>: <reason>` line before launching anything or changing any state, and `ep_create` fails on every rank of the group when any rank's device is not wave64. The standalone `rccl_ep` build compiles gfx9 targets only, and configuring with `ENABLE_RCCL_EP_TESTS` but without `ENABLE_MPI_TESTS` is an error instead of silently building no `rccl_ep` tests. For the MPI tests, the test-only hooks `RCCL_EP_FAKE_WAVE_SIZE`, `RCCL_EP_FAKE_WAVE_SIZE_RANK` and `RCCL_EP_FAKE_ALLOC_FAIL_RANK` fake a non-wave64 device or a failed scratch allocation on one rank.
* On HIP, `NCCL_MULTI_SEGMENT_REGISTER=1` selects `IB-MSEG`, a separate copy of the IB transport for multi-segment support, and its RMA backend in place of the internal IB plugin; a request for `IB` is served by `IB-MSEG`, while `NCCL_NET=IB-CAST`, `ROCM-IB` and AINIC autodetection keep IB-CAST unless `NCCL_NET_PLUGIN` names an external plugin. `IB-MSEG` reads the same `NCCL_IB_*` and `RCCL_IB_*` variables as IB. `IB-MSEG` uses GPU Direct RDMA through a loaded peer memory client only when a registration probe on the first NIC succeeds; `RCCL_FORCE_ENABLE_GDRDMA=1` skips the probe. `NCCL_NET=IB-MSEG` is a temporary developer selector that will be removed when the code moves back into the IB plugin. While `IB-MSEG` is selected, RAS reports link speed from the device properties and the active network bandwidth diagnostic does not run.
* `rccl_ep` dispatch no longer synchronizes the host between pushing tokens and compacting them, the routing plan scans each destination with a block of waves instead of one wave, and combine reduces a token's rows lane-parallel. Results are bit-identical; the EP window is 256 bytes smaller.
* Single-node `ncclBroadcast` uses a per-architecture Ring LL ceiling that scales with channel and hop counts on gfx950 and gfx942. It applies to two through eight ranks, one per unpartitioned GPU, with all-pairs XGMI and P2P enabled. Other communicators keep the tuning model, and gfx1250 DPX retains its own Broadcast ceilings. `NCCL_PROTO`, a tuner plugin match, and a per-call algorithm selection without Ring LL take precedence. Use `NCCL_PROTO=LL` or `NCCL_PROTO=Simple` for explicit protocol measurements; no new threshold environment variable is required.
* GIN Anvil SDMA puts of at least 4 MiB are split across SDMA queues when peers share queues, for example in a 4P16G MI450 fabric pod, so every engine carries the same bytes. Set `NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES` to change the size, or to `0` to disable splitting. Layouts with a queue per peer are unchanged.
* GIN Anvil SDMA puts larger than 128 MiB now shorten their first 128 MiB copy by an amount that depends on the peer, so one GPU's SDMA queues no longer start new copies at the same time. This raises the bandwidth of a 4 GiB all-to-all on 4 MI450 nodes with 3 GPUs each (4P12G). Puts of 128 MiB or less are unchanged.
* On gfx1250, registered (`-R 2`) AllReduce and AllGather no longer take the CE-registered path where symk or Ring is faster, in SPX and DPX. AllReduce keeps CE-registered up to 4 MiB, for ops that symk and DDA cannot run, then runs symk up to a per-rank element cap that grows with the communicator to at most 32 MiB, and Ring above it. AllGather keeps CE-registered only up to 32 MiB in SPX, where it serves types DDA cannot run, and no longer uses it in DPX. `CTAPolicy=ZERO` still selects CE-registered at every size, and `RCCL_CE_AR_REG_MAX_MSG_BYTES`, `RCCL_CE_COLL_MAX_BYTES` and `RCCL_SYM_K_MAX_BYTES` still override the table. Raising `RCCL_CE_AR_REG_MAX_MSG_BYTES` widens only the AllReduce CE-registered window, and symk and DDA still run ahead of CE inside it. On communicators of up to 8 ranks this gives back the previous selection; on 16 or more ranks the new eager symk window still takes its sizes. `RCCL_SYM_K_MAX_BYTES` also turns off the eager symk window, but it sets the symk cap for every collective.
* In an MI450 (gfx1250) fabric pod (`RCCL_GIN_ANVIL_FABRIC_POD=1`), the Anvil SDMA GIN backend now serves communicators of up to 72 ranks (previously 16), for example 8P32G and 18P72G. Pods whose SDMA queues carry uneven rank counts, such as 6P24G and 9P36G, split large puts in two across the queues. Single-host communicators still stop at 16 ranks.
* gfx950 and gfx942 single-node 8-rank DDA IPC flat `ncclAllReduce`, `ncclAllGather`, `ncclReduceScatter` and `ncclAllToAll` alternate between two 8 MiB staging banks and skip their end-of-call barrier, leaving 16 MiB less scratch for Simple and copy-engine paths.
* `NCCL_SYM_HIER_CTAS` and `NCCL_SYM_HIER_CHUNK_BYTES` replace `NCCL_SYM_AG_HIER_CTAS` and `NCCL_SYM_AG_HIER_CHUNK_BYTES`.
* The renamed variables apply to every hierarchical LSA kernel: `AllGather_HierLsaST`, `AllGather_HierLsaTmaST`, `ReduceScatter_HierLsaLDST` and `AllReduce_HierLsaLDST`.
* `NCCL_SYM_HIER_CTAS` (default `0`, each kernel's size schedule) sets the block count for every size, clamped to `MAXCHANNELS`. The TDM AllGather never exceeds 48. The communicator sizes the kernels' flags and slots for it when it is created.
* `NCCL_SYM_HIER_CHUNK_BYTES` (default `0`, each kernel's default) caps the AllGather's pushed chunk, clamped to 1 GiB. For a ReduceScatter or AllReduce block it sets the bytes sent to each other package per round, capped at what the slots hold.
* All ranks must set the same values. On a partitioned communicator, initialization fails with `ncclInvalidUsage` when they do not.
* On gfx1250, the DDA LL128 `ncclAllGather` now stages its wire slices in LDS and sends them to the peers with async LDS stores once a block pushes at least 80 KiB of payload. Only wave32 blocks of 512 threads stage. `RCCL_DDA_LL128_AG_ASYNC_WIRE_MIN_BYTES` sets the threshold, and `0` turns staging off.
* On gfx1250, AllGather with symmetric-registered buffers across trays keeps the symmetric TDM kernel up to 1 GiB under graph capture (was 512 MiB), where it is faster than Ring.
* When rank 0 queues init-time RAS diagnostics, communicator teardown allows up to 100 ms for delivery. Once the request arrives, each process waits for its reply to be sent, and rank 0 waits for the report to be written, within the original request window (5 seconds times `NCCL_RAS_TIMEOUT_FACTOR`). Nonblocking finalize waits in the background. Abort skips or interrupts the wait.
* `RCCL_HOST_HIER_ALLREDUCE`: the default (`-1`) now also uses host-hierarchical AllReduce for FP16 and BF16 `ncclSum` on two gfx1250 hosts with eight ranks each, at the FP32 window sizes.
* `RCCL_HOST_HIER_ALLREDUCE`: the default (`-1`) now uses host-hierarchical AllReduce for more datatypes on gfx1250, at the same message sizes as FP32 `ncclSum`: with eight ranks per host (DPX), `ncclSum` on FP16 and BF16 is now also used on four and eight hosts, and `ncclSum` on FP8 on two, four and eight hosts.
* The Anvil SDMA GIN backend (`NCCL_GIN_TYPE=7`) no longer keeps an IPC lookup table: device code reaches a peer's signals through the context's `signal_remote_addrs` and its windows through the window handle, as wide fabric pods already did. A process is no longer limited to 16 registered Anvil buffers. Outside a fabric pod the backend still stops at 16 ranks.
* The ACCL profiler plugin now also subscribes to `ncclProfileCollApi`, `ncclProfileP2pApi` and `ncclProfileP2p`, and writes one record per launch of each `AlltoAll`, `Gather`, `Scatter` and Direct `AllGather` call that RCCL runs as per-peer Send/Recv tasks, with `coll_algo` set to `"P2P"` and an empty `coll_proto`.
* The ACCL profiler plugin now releases a proxy operation's pool slot when the operation stops instead of holding it until the collective finalizes.
* Profiler plugins whose event mask includes both `ncclProfileCollApi` and `ncclProfileP2pApi` now receive a Collective API event around each `AlltoAll`, `Gather`, `Scatter` and Direct `AllGather` call that RCCL runs as per-peer Send/Recv tasks. The event has no Collective event child, and the call's Point-to-point API events start and stop inside it on the same thread.
* gfx950 and gfx942 single-node 8-rank `ncclBroadcast` runs the DDA Simple one-shot over IPC up to 256 KiB on messages of whole 16-byte lines; `RCCL_DDA_BC=0` turns it off.
* `ncclAllReduce` up to 256 KiB and `ncclReduceScatter` with shards under 1 MiB now sum `ncclBfloat16` in fp32 and round once on gfx950 and gfx942 single-node 8-rank communicators, so the last bit of the result can differ from before.
* The gfx1250 DDA fabric scratch is one allocation split into separate Simple, LL and LL128 regions, sized by the
  `RCCL_DDA_FABRIC_*_BUFFER_SIZE` variables instead of from the tuning thresholds and rank count. With the defaults
  each fabric communicator allocates 1352 MiB of scratch per GPU; lowering the variables reduces it, and the tiers that
  no longer fit fall back.
* With `NCCL_CTA_POLICY=2` (`NCCL_CTA_POLICY_ZERO`) on gfx1250 fabric communicators, unregistered `ncclAllGather`
  and `ncclAlltoAll` stay on CE-scratch only while the whole received message fits
  `RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE` (512 MiB by default). The scratch used to be the larger of about 546 MiB and
  `nRanks x 64 MiB`, so the larger messages up to that size, which stayed on the Copy Engine, now run a kernel.
  Register the buffers (the registered-window CE path does not use the scratch) or raise
  `RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE` to keep them on the Copy Engine.
* gfx1250 CE-scratch `ncclAllGather`, `ncclAlltoAll`, `ncclGather` and `ncclScatter` sync all ranks once more after
  copying the result out of the DDA scratch, so the scratch is free when the call returns.
* gfx1250 DDA fabric LL `ncclReduceScatter` sizes its per-rank slot from the LL region, as the other LL tiers do,
  instead of a fixed 1 MiB slot. The fixed per-call caps of the ReduceScatter LL (1 MiB per rank) and AlltoAll LL
  (32 MiB) tiers are removed, so the arch-table thresholds and the region alone bound them.
* On gfx1250 (SPX and DPX), DDA fabric LL128 `ncclAllReduce` runs to 128 MiB instead of 256 MiB, and Ring takes
  larger messages. The old shared scratch only fit 256 MiB on 32 or more ranks, so smaller communicators already
  switched to Ring at 256 MiB; with the fixed LL128 region the 256 MiB cap would apply at every rank count. From 32
  DPX ranks and 64 SPX ranks, messages from 128 MiB to 256 MiB now run Ring instead of DDA LL128.
* GIN Anvil SDMA puts at or below `NCCL_GIN_ANVIL_SDMA_THRESHOLD` (128 bytes by default), and Gets that fall back to loads and stores, copy faster. The copy no longer stores the part that is not a multiple of 16 bytes one byte at a time, and it loads up to 128 bytes before storing them, so it waits for the peer to acknowledge its stores once per 128 bytes instead of once per store. Put+signal latency from 8 to 128 bytes is up to 4.7 microseconds lower on MI300X and MI355X (128 bytes: 9.3 to 6.6 microseconds on MI300X, 8.5 to 5.5 on MI355X); 16 bytes stays within 0.2 microseconds.
* On gfx1250 DPX, the AllGather and ReduceScatter selection thresholds are retuned, and the DPX table turns on its large-comm range from 16 ranks. AllGather keeps DDA LL up to 512 KiB on 8 ranks and moves to DDA LL128 above 128 KiB on 16 ranks and 256 KiB on 32 (was 512 KiB); it moves from DDA LL128 to Ring above 32 MiB (was 64 MiB). The ReduceScatter DDA VMM tier ends at 8 MiB (was 16 MiB). Registered (`-R 2`), ungrouped `ncclSum` ReduceScatter uses the symmetric kernel from 32 MiB below 16 ranks and from nRanks x 1 MiB from 16 ranks (16 MiB at 16, 32 MiB at 32; was 2 MiB), with the DDA tiers and then Ring below that; registered `ncclAvg` and grouped calls keep the 2 MiB bound. Registered fp8 `ncclSum` ReduceScatter no longer uses the symmetric kernel, so it accumulates in fp8 on the DDA and Ring paths, as unregistered fp8 ReduceScatter already does, rather than in float. New arch-table fields `symMinR2NoDda` and `symMinR2LargeCommPerRank`.

### Removed
* `overflow_proxy_ops` and `max_proxy_ops_per_coll` fields from the ACCL profiler plugin summary line. The plugin no longer limits a collective to 256 proxy operations.
* The GIN device-API C entry points, following NCCL 2.32.6: `ncclGin_C_init`, `ncclGin_C_initWithResourceSharingMode`, `ncclGinPut`, `ncclGinPutValue` and `ncclGinSignal` (each also `_v2` and `_v3`), `ncclGinGet` and `ncclGinFlush` (each also `_v2`), `ncclGinFlushTimeout`, `ncclGinFlushAsync`, `ncclGinWait`, `ncclGinWaitTimeout`, `ncclGinReadCounter`, `ncclGinWaitCounter`, `ncclGinWaitCounterTimeout`, `ncclGinResetCounter`, `ncclGinReadSignal`, `ncclGinWaitSignal`, `ncclGinWaitSignalTimeout` and `ncclGinResetSignal` (each also with a `VA` suffix), `ncclGinGetSignalShadowPtr`, `ncclGinIncreaseSignalShadow`, `ncclGinWaitSignalMeetShadow` and `ncclGinWaitSignalFollowShadow`. `nccl_device/gin.h` also no longer declares the `ncclGin_C` type they took; the LLVM IR bindings' `nccl_device_wrapper.h` still does. Use the C++ `ncclGin` constructor and members instead. They take the same operation arguments, and `flush`, `wait`, `waitSignal` and `waitCounter` have overloads that take `timeoutCycles` and return `ncclTimeout`. The entry points were inline device functions that `librccl_device.bc` never exported, so applications that are already built are not affected, but source that calls them no longer compiles.
* `RCCL_DDA_FABRIC_BUFFER_SIZE`: the fabric DDA scratch is sized per region, so the variable is no longer read. To
  turn the gfx1250 fabric DDA path off, set `RCCL_DDA_ENABLE=0`, or set all three `RCCL_DDA_FABRIC_*_BUFFER_SIZE`
  variables to `0`.

### Resolved issues
* Fixed wrong results, hangs and memory access faults in `ncclAllReduceConfig`, `ncclAllGatherConfig` and `ncclReduceScatterConfig` on single-node gfx950 communicators when they select Ring/Simple, typically from 16 MiB per rank. The single-node gfx950 kernels move one 512 KiB step per chunk, but the `nccl*Config` entry points sized chunks for four steps, so ranks read and wrote at the wrong offsets. This happened with any `ncclCollConfig_t`, including `ctaPolicy = 0` without a CTA bound; the plain entry points and `NCCL_MAX_CTAS` were not affected. The Config entry points, and the intra-node step of hierarchical `ncclAllGather` and `ncclReduceScatter`, now pass the same chunk and slice steps as the plain entry points on every architecture.
* Fixed gfx1250 DDA fabric `ncclAllReduce`, `ncclAllGather` and `ncclReduceScatter` hanging when some ranks pass user buffers that are not 16-byte aligned and others pass aligned ones. LL128 eligibility checked each rank's own buffer addresses, so ranks chose different algorithms and waited on each other forever. Eligibility now depends only on the message, as for `ncclBroadcast`, and each rank picks unaligned-safe loads and stores for its own buffers when they are not 16-byte aligned. Misaligned buffers now also use LL128 instead of falling back to a slower path.
* Fixed `NCCL_CE_BATCH_CAPTURE_ENABLE=1` producing wrong results under HIP graph capture. `hipMemcpyBatchAsync` does not support graph capture, so Copy Engine copies recorded into a graph now always use per-copy `hipMemcpyAsync`, as with the variable unset, and RCCL logs once that it ignored the variable.
* Fixed hierarchical Copy Engine `ncclAlltoAllv` failing with `ncclInvalidArgument` on rail-only host RMA (`NCCL_CROSS_NIC=0`). Like `ncclAlltoAll`, it puts to every remote rank, so it now falls back to the kernel path unless host RMA reaches every rank.
* When mlx5 data-direct DMA-BUF registration is missing or fails, RCCL uses `ibv_reg_dmabuf_mr` and reports a failed data-direct attempt once per protection domain. A missing `mlx5dv_reg_dmabuf_mr` leaves data-direct off.
* Fixed a GIN IB-proxy hang on builds that write queue descriptors without the dwordx4 stores (AICOMRCCL-3634). That is `-DDWORDX4_INTRINSICS=OFF`, and also every target other than gfx942, gfx950 and gfx1250, which always take this path. The fallback wrote each descriptor with non-temporal stores that can stay in the GPU's L2 until the kernel exits, so the CPU proxy never saw the descriptor and a `gin.flush()` (or a wait for a reply to a put) in the same kernel timed out. The fallback now uses system-scope relaxed stores, matching the dwordx4 path. gfx942, gfx950 and gfx1250 builds with the dwordx4 stores are unchanged.
* Fixed `RCCL_REPLAY_FILE` output paths containing dotted directories, relative path components or multiple filename dots. Failed output-file opens now produce a warning.
* Fixed `ibv_reg_mr_iova2 failed with error Invalid argument` on AMD AINIC when several communicators open P2P network connections without GPU Direct RDMA, for example Direct AllGather with `NCCL_PXN_DISABLE=1`. The host-memory shared P2P pools used 4 KiB pages, so each 256 MiB pool took 65,536 of the NIC's per-LIF page-table entries. They now use 2 MiB pages; `RCCL_NET_SHARED_HOST_HUGEPAGES` (default `1`) set to `0` restores the previous allocation.
* Fixed `ncclDevrFinalize` freeing the LSA flat virtual-address reservation on gfx1250 while peer maps can still be live. That `cuMemAddressFree` can hang or double-free. gfx1250, and `NCCL_CUMEM_SKIP_FREE=1`, skip the free until process exit again. gfx950 still frees the reservation when skip-free is left on automatic. `NCCL_CUMEM_SKIP_FREE=0` forces the free on every architecture.
* Fixed a hang in DDA fabric memory setup when one rank fails to export its allocation handle. `ncclFabricMemHandler::exchangeMemPtrs` returned before the handle allgather and left its peers blocked in it. It now joins the allgather. A gathered entry with size 0 is an empty handle; every rank rejects the exchange before importing, so peers do not continue while the failing rank has returned. After importing, the ranks also vote, so a failed import, mapping or handle release on one rank fails the exchange on every rank. These failures no longer leave the HIP last error set for the application after RCCL falls back from the fabric path.
* Fixed DDA IPC initialization failing with `hipErrorInvalidDevicePointer` on every rank of a single-node communicator created after another one was destroyed, most often with cuMem enabled. DDA was silently disabled for the new communicator, and the HIP error stayed pending, so the application's next kernel launch check reported it. Each DDA IPC barrier mailbox is now a separate allocation.
* Fixed the calling thread's HIP stream-capture mode remaining relaxed when device-communicator GIN setup fails. `ncclDevCommCreate` still switches to relaxed mode while it builds the device communicator, and a failed `ncclGinDevCommSetup` now returns through the same cleanup path that restores the mode the application had set. Matches upstream NCCL 2.31.2 (PR 2229).
* Fixed hangs with `NCCL_P2P_USE_CUDA_MEMCPY=1`. Copy Engine connections use one shared non-blocking stream per proxy thread, cross-process staging buffers use legacy IPC instead of the slow cuMem/VMM import path, and the Copy Engine transport carries only send/recv-based operations, so collectives keep the kernel P2P transport.
* Fixed a large-message `ncclAllToAll` bandwidth loss of about 21% on communicators whose P2P rounds fill most of the kernel-argument batch budget, such as 4 ranks with 64 P2P channels per peer. The P2P planner reserved room for two work items per round although a round always emits one, so the last round moved to a second kernel launch.
* Fixed ordinary collectives paying up to about 0.8 ms per operation in single-process multi-rank jobs. RCCL now creates concurrent task-preparation threads only for the first collective that can initialize a symmetric kernel, instead of for every collective whenever the communicator supports symmetric memory.
* Fixed the device linker dropping feature suffixes such as `xnack+` from `GPU_TARGETS`, which left address sanitizer builds without instrumented device code.
* Fixed `NCCL_CUMEM_ENABLE=1` being ignored on Linux kernels older than 6.8 (for example 6.6 on MI308X). cuMem stayed off, so RCCL buffers bypassed the memory manager and `ncclCommSuspend` released no GPU memory.
* Fixed the GIN Anvil SDMA backend (`NCCL_GIN_TYPE=7`, or `NCCL_GIN_TYPE` unset when Anvil is the selected backend) publishing signal addresses outside the mapped LSA window for GIN peers that are not in the rank's LSA team, for example an MI300X CPX communicator spanning two OAMs with `NCCL_LSA_TEAM_SIZE=4`, or any `NCCL_GIN_CONNECTION_RAIL` team with more than one rank. Such peers have no address in the window, so binding Anvil signals now fails with `ncclInvalidUsage` and a warning naming the peer, instead of warning and continuing. `ncclDevCommCreate` calls that request GIN in these configurations previously succeeded and now fail; set `NCCL_LSA_TEAM_SIZE` to cover the GIN team or select another GIN type. The symmetric GIN kernels, which address rail peers outside the LSA team, are no longer used with Anvil SDMA, so communicator initialization and collectives are unaffected.
* Fixed AMD EPYC Rome, Milan and Genoa hosts no longer being recognized as Rome-class since the NCCL 2.31 CPU family detection change. The Rome topology presets (including the 4H4P and 1H16P models) and GDR between a GPU and a NIC on the same CPU root complex apply to these hosts again. Turin hosts stay outside the Rome class.
* Fixed topology GPU indices that followed the HIP device order instead of the PCI order. This reordered rings and NIC selection, causing an `ncclGather` performance regression on multi-node MI355X systems, and made communicator initialization fail when each rank sees only its own GPU.
* Fixed LL-protocol latency on gfx950 when RCCL is built against a ROCm older than 7.0.2 without the 128-bit global load/store builtins (for example ROCm 7.0.1, or `-DDWORDX4_INTRINSICS=OFF`). Every store to the user output buffer was followed by a release fence and an L2 writeback, which made 4 KB to 64 KB `ncclBroadcast` about 30% slower on MI355X. Builds against ROCm 7.0.2 or later were not affected and are unchanged.
* Fixed a 15 to 30% `ncclScatter` bandwidth loss from 16 MB upward on multi-node AINIC jobs, caused by the move to two network channels per peer (for example on 4 nodes of 8 GPUs). Scatter now uses and connects the most channels per peer whose flows still fit the P2P channel pool. Point-to-point operations and the other collectives keep their channel count.
* Fixed an `ncclAlltoAll` bandwidth loss on multi-node AINIC jobs from the same move to two network channels per peer. Each rank drives `nRanks - 1` peers at once, so on 4 nodes of 8 GPUs (a 32-channel P2P pool) the second channel per peer oversubscribed the pool. Kernel AlltoAll now uses and connects channels per peer under the same rule as `ncclScatter`, which restores one channel per peer on 4 and 8 nodes of 8 GPUs. A user-set `NCCL_NCHANNELS_PER_NET_PEER` is kept. `ncclAlltoAllv`, point-to-point operations and the other collectives keep their channel count.
* Fixed `ncclCommAbort` and `ncclCommRevoke` hanging when a DDA collective (IPC on gfx942/gfx950, fabric LL/LL128/VMM on gfx1250) was waiting on a peer that never joined. DDA kernels now observe the communicator abort flag while waiting. A parent communicator shrunk with `NCCL_SHRINK_ABORT` no longer uses DDA for later collectives.
* Fixed an intermittent hang, and possible wrong results, in the first DDA fabric LL all-reduces after communicator initialization on gfx1250 (`NCCL_MNNVL_ENABLE=1`). Initialization zeroed the LL scratch buffer and epoch counters with an asynchronous null-stream memset that could land after a rank's first LL kernel, resetting its epoch so that rank used a different flag and scratch bank than its peers. Initialization now waits for the zero fills, and the ranks agree that every rank zeroed its buffers before any rank can launch an LL kernel. If any rank fails to set up its LL buffers or GPU barrier, every rank disables the fabric DDA path together.
* Fixed memory corruption, uninitialized reads and a division by zero when parsing malformed or oversized `NCCL_RINGS` values. A ring list with more channels than `MAXCHANNELS`, a ring naming more GPUs or more NET endpoints than supported, or a GPU or NET number too large for an `int` wrote past the channel and parser arrays or wrapped around; NET slots a ring did not name were copied into the graph uninitialized; and input from which no channel could be parsed divided the system bandwidth by zero channels. Such input is now rejected with `ncclInvalidUsage`, and bandwidth is zero when no channel is parsed. Parsing a `NULL` ring string returns `ncclInvalidArgument` instead of dereferencing it. A ring that names its NETs between its GPUs rather than at its ends, for example `"0 N0 1 2 N1 3"`, no longer stores a negative NET id in the graph, which failed multi-node initialization; such a channel is ignored.
* Fixed a crash and silent misconfiguration when parsing malformed `RCCL_TREES` values. A tree not terminated by `)`, for example `"(1)(2)(3)(4)(5)(6"`, searched past the end of the string and segfaulted; a GPU number larger than an `int` wrapped around and built a tree over an unintended GPU, as `"(4294967299)"` did over GPU 3; and a stray non-digit character resolved to a GPU number left over from the previous tree, so `"(5)(6)|(0)(x)"` parsed as `"(0)(6)"`. The number of trees, the GPUs per tree, the transcribed tree length and the GPU index used for remapping are now bounded. Invalid input is rejected with `ncclInvalidUsage`, and a `NULL` tree string returns `ncclInvalidArgument`.
* Fixed wrong results and hangs in application kernels that use the GIN device API, such as the `07_kernel_fusion` GIN and hybrid RMSNorm examples. `nccl_device/coop.h` selected `__syncwarp` from `ROCM_VERSION`, which only RCCL's own build defines, so in application code the thread and warp cooperative groups synchronized the whole block with `__syncthreads()`. The GIN barrier calls them from a subset of threads, which left the block's waves out of step. The headers now fall back to the HIP version when `ROCM_VERSION` is not defined.
* Fixed the GIN plugin never being finalized for a communicator that had connected a GIN backend, leaking the plugin's per-communicator context and leaving its reference count one too high after every `ncclCommDestroy`. `ncclGinHostFinalize` closed the GIN connections and then zeroed the whole `ncclGinState`, so the `ncclGinFinalize` that follows it in `commFree` saw no active backend and skipped the plugin `finalize()` call. Host finalize now clears only the per-connection state and hands the backend records to `ncclGinFinalize`, which finalizes each one on the last shared-resource reference. `commFree` returns the first of a `closeColl` or plugin-finalize error after those frees; if both fail, the `closeColl` error is the one reported. An `ncclRmaProxyFinalize` error still aborts the rest of teardown immediately. On the Anvil SDMA backend (`NCCL_GIN_TYPE=7`) this was one leaked init context per connected communicator.
* Fixed UALoE fabric topology detection for communicators that span more than one MNNVL clique (scale-out). As a result, rings/trees are properly created for scale-out executions. Communicators within a single clique keep their previous topology.
* Fixed a crash (`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`) on gfx110x and gfx120x when the Tree algorithm runs over shared memory with more channels than the Tree graph search found, for example with `NCCL_ALGO=Tree` and `NCCL_P2P_DISABLE=1`. Channels added after `ncclTopoPreset` had no intra-node tree links; `ncclTopoPostset` now sets the tree and CollNet chain links on every channel, as it already did for rings.
* Fixed the host one-sided RMA API being unavailable on multi-node communicators whose ranks had fused NICs. NIC fusion merges devices for the regular transport only; GIN and RMA select from their own topology node types and never receive a fused device.
* Fixed Anvil SDMA GIN small-message AllToAll latency after `ncclGinFenceLevel` support. A sub-threshold `gin.put`, a `gin.putValue`, or a standalone `gin.signal` emitted two system-scope fences per peer: one in `fenceBeforeSignal` and one in `signalPeer`. `signalPeer` now emits a single system-scope release immediately before the remote atomic, rather than an agent-scope release before it and a system-scope fence after it, which also stops payload stores from passing the signal cell. A clean-queue IPC `SignalInc` skips `fenceBeforeSignal` entirely, since it would only repeat that release. The SDMA `quiet()` before a signal now runs only when the call itself issued SDMA; previously any call carrying a signal or counter quieted the peer queue, including an IPC put after an earlier SDMA put to the same peer, which now relies on `Flush` to drain that queue. The `NCCL_GIN_ANVIL_SDMA_IPC_AGENT_FENCE` debug knob is removed. Each `Flush` thread drains the peers it owns and then clears exactly the bits it drained, over a mask disjoint from every other thread's. Previously `Flush` loaded a snapshot, quieted it, and cleared the whole word on the coop's leading thread, on every rank, which could drop a concurrent mark whose doorbell had not yet fired and then skip the quiet that mark needed. Clearing after the drain also keeps the invariant that a clear bit means a drained queue, so a second coop flushing the same context cannot return from `Flush` while the first is still inside `quiet()`.
* Fixed out-of-bounds writes when importing a graph from the file named by `NCCL_GRAPH_FILE`. Channel indices beyond `MAXCHANNELS`, more than two `<net>` sub-nodes in a channel, and more `<gpu>` sub-nodes than the system has GPUs now return `ncclInvalidUsage` instead of writing past the end of the graph's channel data.
* Fixed the `rank` attribute in an `NCCL_GRAPH_FILE` graph being accepted without checking it against the topology. A rank the topology does not contain was written into the graph and later used as an array index during ring connection; such files now return `ncclInvalidUsage`.
* Fixed a crash in `ncclInit()` when `/proc/version` cannot be opened. `ncclGetUniqueId()`, `ncclCommInitRank()`, `ncclCommInitAll()`, `ncclCommInitRankConfig()`, `ncclCommInitRankScalable()`, and `ncclCommGrow()` now return `ncclSystemError` instead of calling `strstr` on a null kernel-version string.
* Scoped the unset `RCCL_P2P_BATCH_THRESHOLD` to gfx950 at 16 or more nodes. The NCCL 2.31.2 sync applied the 64 KiB per-peer cutoff on every architecture, so with `RCCL_P2P_BATCH_ENABLE=1` several AllToAll peer rounds shared one channel and ran one after another above 64 KiB per peer. On MI300X (gfx942), 4 nodes and 32 ranks, in-place AllToAll from 4 MiB to 16 MiB was about 6–16% slower. The parameter now defaults to `-1`. A negative value, including an explicit `-1`, selects that architecture default: 64 KiB on gfx950 with 16 or more nodes, and no size cutoff elsewhere. A non-negative value is the cutoff on every architecture. The variable does not itself turn batching on.
* Fixed `ncclCommShrink` accepting an exclusion list with negative, out-of-range or duplicate ranks and building a child communicator with an inconsistent rank count, which could hang or access memory out of bounds. Such a list now returns `ncclInvalidArgument`.
* Fixed `ncclCommSplit` and `ncclCommShrink` crashing when `newcomm` is `NULL`. They now return `ncclInvalidArgument`.
* Fixed `ncclCommSplit` and `ncclCommShrink` leaking the child communicator when a late initialization step failed, for example with an invalid `RCCL_UNROLL_FACTOR`. The error is still returned, and the child handle is now returned too so it can be released with `ncclCommDestroy`.
* Fixed communicator initialization leaking memory when connecting rings or trees failed.
* Fixed communicator creation with socket encryption (`ncclSetEncryption`) failing intermittently on 2-rank communicators, including one process driving 2 GPUs, and on any communicator with `NCCL_BOOTSTRAP_BIDIR_ALLGATHER=0`. The TLS server sent session tickets that bootstrap clients which only write never read, so closing such a socket reset the connection and dropped the bootstrap data still queued. RCCL no longer sends TLS session tickets.
* Fixed a Socket communicator's cached "no GPU Direct RDMA" verdict being reused by later IB communicators on the same GPU, including `ncclCommSplit` children.
* Fixed collectives failing with `unspecified launch failure` when `NCCL_ENQUEUE_REARCH_ENABLE=1`. The re-architected enqueue path sized thread blocks for NVIDIA's 32-thread warp plus a sync warp, so ring and tree collectives launched up to 576 threads per block on 64-lane AMD GPUs, past the 256 that RCCL kernels are built for. With `NCCL_PROTO=LL128` it also requested `ncclAllReduce`, `ncclAllGather` and `ncclBroadcast` kernels that RCCL does not build. The path now sizes blocks, slices single-node rings and selects kernels the way the default path does, and keeps the `ncclAllReduceWithBias` accumulator, which it used to drop and so returned wrong results. Direct ReduceScatter is not used on this path, because the path does not issue the per-peer transfers that Direct ReduceScatter needs.
* Fixed `gin.putValue` on the GIN Anvil SDMA backend (`NCCL_GIN_TYPE=7`) hanging when `NCCL_GIN_ANVIL_SDMA_THRESHOLD` is smaller than the value (below 8 for a 64-bit value). The SDMA engine was given the address of the calling thread's private copy of the value, which it cannot read. `putValue` now always stores the value directly, as it already did at the default threshold (128), and never fuses its signal into an SDMA transfer. Runs with the default threshold are unchanged.
* Fixed mid-size multi-node Simple send latency on builds without the 128-bit global load/store builtins (for example ROCm older than 7.0.2, or `-DDWORDX4_INTRINSICS=OFF`). On these builds every Simple send took the full system-scope fence, which writes back and invalidates the L2 cache, even when the cheap post-send fence was enabled. Simple sends to unregistered buffers use the cheap post-send fence again. Registered user buffers and point-to-point sends keep the full fence.
* Fixed PCI device lookup with `RCCL_USE_AMD_SMI_LIB=1` for device numbers `0x10` through `0x1f`, which previously lost their high bit and could select the wrong GPU or fail lookup.
* Fixed AlltoAllv leaving its internal group open or replay recording suppressed after a failed send/receive, and dropping `ncclInProgress` from group completion. If any rank is nonblocking, all ranks use the point-to-point path instead of the synchronous CE metadata exchange. Replay suppression is thread-local so overlapping calls cannot leave recording disabled.
* Fixed P2P protocol selection on single-node all-XGMI gfx942 and gfx950. The NCCL 2.29 channel estimate counted SIMPLE channels, which is 1 below 64 KiB per peer, so the 4 KiB `NCCL_P2P_LL_THRESHOLD` never selected legacy LL and transfers in that range lost the low-latency path. With the variable unset or empty, legacy LL is now used up to the smaller of the SIMPLE part size (`NCCL_P2P_NVL_CHUNKSIZE / 8`, 64 KiB by default) and 64 KiB per peer. A non-empty `NCCL_P2P_LL_THRESHOLD` still uses the per-channel rule, and the LL128 path is unchanged. Other architectures, PCIe-only pairs, and multi-node communicators are unchanged.
* Fixed a memory fault in symmetric collectives, such as `ncclAllReduce` on registered symmetric windows, when a group contains many operations of the same type. The symmetric scheduler filled each launch up to the 5 KB kernel-argument budget, but the symmetric kernels take a 4 KB argument, so the kernel read past its argument. Symmetric launches are now capped at 4 KB, and the scheduler returns `ncclInternalError` instead of launching a symmetric batch that does not fit.
* Fixed gfx1250 DDA fabric AllToAll LL placing its second scratch bank at a fixed `nRanks * 32 MiB` offset rather than at half the scratch, where every other DDA tier puts it. When the scratch is larger than that, as on DPX communicators of 2 to 8 ranks, AllToAll LL's second bank lay inside the other tiers' first bank. AllToAll LL now carves its per-peer slots from the shared bank layout.
* Fixed a multi-node gfx942 `ncclAlltoAll` bandwidth loss from 4 MiB to 256 MiB. On 2x8 MI300X, sizing each remote peer as if it owned the NIC raised the count from 2 channels per peer to 4 and ran that range at 64.5 GB/s instead of 70.9 GB/s. AlltoAll now requests 2 channels for a remote peer when the stored per-peer count is still above 2, including when `NCCL_P2P_DISABLE` is set. Same-node peers, Send, Recv, SendRecv and the other collectives keep their channel count. A stored count of 2 or below is unchanged, and so is a user-set `NCCL_NCHANNELS_PER_NET_PEER` or `RCCL_SATURATE_P2P_NCHANNELS`. Other architectures are unaffected.
* Fixed GIN proxy traffic on AINIC hosts running over the generic IB RMA backend when `NCCL_NET` is `ROCM-IB` or unset, although the data path uses IB-CAST. The internal RMA backend is now IB-CAST whenever the data path uses the IB-CAST NET plugin, with the generic IB backend as a fallback if IB-CAST cannot initialize. Set `NCCL_NET=IB` to keep the generic IB backend.
* Fixed GIN proxy queue pairs on AINIC all sharing one uDMA pipeline, which limited GIN proxy bandwidth. Each GIN or RMA proxy context now gets its own channel id, so under the default `RCCL_IB_UDMA_POLICY` consecutive contexts use different uDMA pipelines.
* Fixed `net_ib_cast` ignoring `NCCL_IB_SPLIT_DATA_ON_QPS` and `RCCL_IB_SPLIT_DATA_THRESHOLD` when the CAST QP scheduler is off (the default on AINIC). Every request was split over every QP of every device. A request now uses one QP per device (`NCCL_IB_SPLIT_DATA_ON_QPS=0`, the default) or all QPs (`1`), as `net_ib` does, and sends smaller than `RCCL_IB_SPLIT_DATA_THRESHOLD` (default 128 bytes) go on a single QP.
* Fixed an AlltoAll bandwidth regression on MI300X (gfx942) with `RCCL_P2P_BATCH_ENABLE=1` and `RCCL_P2P_BATCH_THRESHOLD` unset, seen at 512 MiB to 2 GiB on 8 nodes. Leaving `RCCL_P2P_BATCH_THRESHOLD` unset had removed the fusion size limit everywhere except gfx950 at 16 or more nodes, so peer rounds of several MiB were fused into one work batch. On gfx942 the unset default is now 1 MiB per peer. gfx950 at 16 or more nodes keeps 64 KiB, other architectures keep no limit, and a non-negative `RCCL_P2P_BATCH_THRESHOLD` still sets the limit on every architecture.
* Fixed AMD MNNVL env overrides being ignored in the ROCm `fillInfo` path. `NCCL_MNNVL_CLIQUE_ID` and `NCCL_MNNVL_UUID` are now applied for MNNVL-capable ranks, enabling soft partitioning of MNNVL domains on AMD as documented.
* Fixed `NCCL_LAUNCH_ORDER_IMPLICIT=1` (or `launchOrderImplicit=1`) silently disabling the DDA AllReduce, AllGather, ReduceScatter, Broadcast and AlltoAll paths. Addon collective launches now join the per-device implicit launch order like native kernel launches, so DDA stays eligible. Before the fix, setting the variable moved small collectives onto the ring kernels, which changed bf16 reduction order and results (for example, vLLM data-parallel + expert-parallel serving gave different greedy outputs per replica). With the variable on, every addon launch (DDA, CE, hierarchical and GIN-SDMA) is serially ordered: CE collectives perform at parity with the previous behavior, DDA paths are faster than the ring kernels they replaced, and GIN-SDMA has not yet been measured.
* Reduced the cost of the GPU Direct RDMA flush fence (`RCCL_GDR_FLUSH_GPU_MEM_NO_RELAXED_ORDERING`, default `1`) in the `IB` transport on hosts that use peermem. Since the flush scratchpad was registered through peermem, multi-node `ncclReduceScatter` and `ncclAllReduce` lost bus bandwidth from 8 MB to 128 MB, for example on 2 nodes of 8 MI300X. The scratchpad RDMA write of each flush is now posted inline, so the NIC no longer reads its payload from host memory before issuing it. The fence itself is unchanged.
* Fixed WarpSpeed channel adjustment for collectives other than AllReduce, AllGather and ReduceScatter on single-node 8-GPU gfx950. It now restores only counts halved during initialization, including when `NCCL_MAX_NRINGS`, `NCCL_MAX_NCHANNELS` or `NCCL_WORK_ARGS_BYTES` is set.
* Fixed `ncclGroupSimulateEnd` reporting an `estimatedTime` of 0 for single-node 8-GPU AllReduce and -1 for Direct AllGather. The CSV tuner writes 0 into a cost-table cell to force its choice, and that sentinel was returned as the estimate; Direct AllGather is lowered to per-peer sends, so no collective was costed and the estimate stayed unset. The reported time is now the cost-model estimate for the collective the caller issued. Algorithm selection is unchanged.
* Fixed an extra `hipEventRecord` of the parent done event after every hierarchical `ncclReduceScatter`. The shuffle runs first and cannot carry the stop event, and the intra-node and inter-node collectives fuse their own communicators' done events, so the addon epilogue recorded the parent event on the user stream after the call. The last inter-node kernel now takes that event as its stop event, and the epilogue does not record it again. On 8 nodes of MI350X (64 GPUs) with hierarchical ReduceScatter enabled, float ReduceScatter from 1 KB to 1 MB was about 10 to 13% slower than before the addon launch ordering; with this change it stays within 2% of that baseline.
* Fixed profiler plugin host event tracing for collectives that select the RCCL DDA path; tracing for device events is not yet implemented. Under graph capture, these events are emitted once when the graph is captured, but not on subsequent graph replay. `RCCL_DDA_ENABLE=0` can be used to route the collectives through the fully-instrumented path while profiling.
* Fixed missing, duplicate or out-of-bounds collective latency reporting when local rank counts differ from eight or HIP device IDs differ from local ranks. The exchange buffer uses the actual local rank count, and periodic reports and the final flush come from local rank 0 on each node.
* Fixed a hang when a `splitShare=1` child communicator that does not cover its parent's ranks in the parent's order used the Anvil SDMA GIN backend. The child connected through the parent's plugin context, whose allgathers run on the parent's bootstrap. `ncclDevCommCreate` with GIN on such a child now returns `ncclInvalidUsage`, and the GIN SDMA `ncclAlltoAll` and `ncclAllReduce` paths fall back to the other algorithms on it. Split with `splitShare=0` to use Anvil SDMA GIN on the child.
* Fixed `ncclAllGather` returning `ncclInvalidArgument` instead of falling back to another algorithm when `RCCL_DDA_THRESHOLD` is raised above the DDA scratch size and the gathered total does not fit the scratch. The DDA IPC and fabric AllGather eligibility checks now test the gathered total, as their launchers do.
* Fixed DDA kernels launching with `blockDim.x=0` for payloads of 64 GiB or more, which `RCCL_DDA_THRESHOLD` can make reachable on the DDA fabric path.
* Fixed `IB` and `IB-CAST` memory-registration caches losing address order after deregistration, which could register a still-cached range again instead of reusing it.
* A hang in the ring path of hierarchical Copy Engine `ncclAllGather` (`NCCL_HIER_CE_COLL_AG_RAIL_RING_ENABLE=1`) during the per-round intra-node fan-out, on HIP runtimes before 7.18.26461 that never complete a `hipMemcpyBatchAsync` batch holding several copies per destination. On those runtimes the fan-out now sends at most one copy per destination per batch.
* Fixed DMA-BUF support being turned off when the first kernel config file RCCL finds is empty, for example a zero-length `/boot/config-$(uname -r)`. Empty files are now skipped and the search continues.
* Fixed `RCCL_P2P_SHIFT_SIZE` values that leave fewer channels than parts per peer (for example `2` with 8 P2P channels and 4 parts on 3 or more nodes). Parts shared a channel, so send/recv and AlltoAll could move stale data or hang. RCCL now falls back to the default channel mapping for such values.
* Fixed the NET/Socket transport losing request and handshake state across calls. A receive whose inline payload arrives after the size header no longer re-reads payload bytes as the header, a rejected socket index during accept no longer leaves the listen comm pointing at a freed socket, and a failed task split no longer lets a later poll move the payload over the control socket.
* Fixed `NCCL_TOPO_FILE` and `NCCL_GRAPH_FILE` XML files indented or separated with tabs failing to load with `expecting '<'`. Tabs are now treated as whitespace between elements and between attributes, and runs of spaces or tabs between attributes no longer add empty attributes.
* Fixed a host/device algorithm mismatch for multi-node gfx950 `ncclReduceScatter` with a negative `RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD`. A negative value now disables direct ReduceScatter on the host, matching the device limit.
* On gfx950 with the legacy IPC P2P path (`NCCL_CUMEM_ENABLE=0`), a communicator created after an earlier one was destroyed in the same process could return wrong AllReduce data: a receive buffer that reused memory a freed cacheable allocation had written could return that old data to its owning GPU. The owning GPU now reads every cache line of each new legacy IPC P2P buffer once, right after it is zeroed and before it is exported, which prevents this. Controlled by `RCCL_P2P_PRIME` (internal; default `-1` = on for gfx950 only, `0` = off, `1` = on for every architecture).
* Fixed `rccl_ep` combine reading top-k weights past the EP window for a top-k id of `num_experts` or more. Such ids are now ignored on that path, as on every other.
* Fixed the workgroup size of a kernel that runs several collectives of different sizes (for example a PAT collective followed by a ring collective on gfx1250): it took the last collective's size, which could leave an earlier collective short of threads. It now launches the largest.
* Fixed `rcclGetCollImplInfo` reporting a DDA, hierarchical or other RCCL backend for AllReduce, AllGather, ReduceScatter and AlltoAll on communicators in check mode (`NCCL_CHECK_MODE`), where that backend does not run. It now reports the kernel that runs.
* Fixed a hang in group launch when a collective needs more work batches than the kernel arguments can hold. The launch now fails with `ncclInvalidUsage` and a warning.
* Every process now raises its open-file soft limit to the hard limit when the library initializes, not only the process that hosts the bootstrap root thread. With `NCCL_CUMEM_ENABLE=1` and a low soft limit, ranks other than that one can fail in `ncclGroupEnd` with `UDS: Socket creation error : Too many open files`.
* Fixed the RAS Xid/SXid check missing kernel-log events when the kernel log clock lags the system clock, or when the kernel overwrote old records during the scan. With `/dev/kmsg`, the check now follows kernel log sequence numbers instead of timestamps, and on an overrun it keeps reading the newer records instead of stopping with "recent-event scan was truncated".
* On gfx1250, GIN and RMA now pick only the NIC in the GPU's own PCI domain. Before, with one rank per node on Helios, GPU 0 also opened GIN connections on a NIC in another PCI domain, which cannot reach its memory, and multi-context GIN tests hard-hung the host. If the only NIC left is in another domain (for example because of `NCCL_IB_HCA`), RCCL now fails with `ncclInvalidUsage` and a warning that names the NIC and the GPU, instead of hanging the host. The new `RCCL_ALLOW_CROSS_DOMAIN_NIC=1` turns off this check.
* Fixed the `ib_write_bw` network bandwidth diagnostics never running with RCCL's IB-CAST network transport, the default on AMD AINIC (Pollara). The check accepted only IB-type plugins and reported `selected network plugin does not support IB`; it now accepts IB-CAST as well and opens as many queue pairs per connection as IB-CAST does (`NCCL_IB_QPS_PER_CONNECTION`, default 2).
* Fixed the IB write-bandwidth check of `NCCL_RUN_DIAGNOSTICS` passing `--use_cuda` to `ib_write_bw`, which fails on ROCm nodes because a CUDA build of perftest needs `libcuda.so`. It now measures from GPU memory with `--use_rocm` (and `--use_rocm_dmabuf` when DMA-BUF is supported) when the installed `ib_write_bw` lists it, and from host memory otherwise.
* Fixed device code built from RCCL's device API headers failing to compile in upstream-LLVM toolchains such as Triton (`Unknown type!`). The GIN proxy descriptor store, the LL all-to-all and flow LL/LL128 FIFO accesses, and the 128-bit helpers in `hip_compat.h` now use `__builtin_amdgcn_av_store_b128` / `av_load_b128` when the compiler provides them, instead of the AMD-LLVM-only `__builtin_amdgcn_global_store_b128` / `global_load_b128`. Both produce the same instructions on gfx942, gfx950 and gfx1250.
* Fixed `ncclReduceScatter` with `ncclAvg` returning the sum instead of the mean when `NCCL_ENQUEUE_REARCH_ENABLE=1` and `NCCL_PAT_ENABLE=1` let it run on PAT. PAT ReduceScatter does not apply the avg scale. The rearch tuner now keeps avg off PAT, as the legacy path already does. When `NCCL_ALGO=PAT` leaves no other algorithm, avg falls back to Ring/Simple instead of failing. Sum, prod, min and max still run on PAT, and the default configuration is unaffected.
* Fixed `ENABLE_RCCL_EP_IN_LIBRCCL` having no effect: the NCCL 2.31.2 sync dropped the device-linker rule that compiles `rccl_ep` into `librccl.so`, so the option built nothing and `librccl.so` exported no `ep_*` entry points. A build with the option on now fails if `librccl.so` does not export them, and the option needs `ENABLE_DEVICE_LINKER` and gfx942 or gfx950 in `GPU_TARGETS`, the targets rccl_ep is written for.
* P2P IPC buffer registration now exports and imports each physical segment with a handle type that segment's allocation supports, preferring the communicator's. With `NCCL_MNNVL_ENABLE=1`, a segment that can only be shared as a POSIX file descriptor, such as host VMM in a hybrid buffer, now registers for peers on the same host instead of falling back to an unregistered copy. Such a segment is not registered for a peer on another host; an INFO line reports it and the buffer stays unregistered for that peer.
* Fixed a cross-process Copy Engine P2P deadlock on gfx942 and gfx950 with `NCCL_P2P_USE_CUDA_MEMCPY=1` (AICOMRCCL-4050). Direct `ncclSend`/`ncclRecv` through the Copy Engine proxy hung from the first payload step: with one non-blocking proxy stream per connection, SDMA completions stalled and the proxy threads stayed in KFD event waits that never fired. The shared non-blocking proxy stream that #13348 had applied to gfx1250 now applies to every architecture, so `P2pMPITest.P2pWithMemcpyTest` passes on MI350X again.
* Fixed GIN proxy bandwidth on AINIC being limited to about half of each NIC when a kernel issues all of its GIN puts on one context, as the rccl-tests GIN alltoall (`-D 3`, `-D 4`) does. IB-CAST RMA queue pairs now pick their uDMA pipeline round-robin over the connections of each GIN context, separately for send and receive queue pairs and apart from all other queue pairs, so the peers of one context use both pipelines. This applies with every `RCCL_IB_UDMA_POLICY` value except `2`.
* Fixed incomplete RAS reports on short jobs with `NCCL_RUN_RAS_DIAGNOSTICS=1` or `rcclras -D`. Processes forward diagnostics requests before collecting their own results.
* Fixed multi-node symmetric `ncclReduceScatter` with `ncclAvg` on `ncclFloat16` returning `inf` on registered symmetric windows. The GIN RailA2A ReduceScatter kernels store each node's partial sum in the user dtype before applying the avg scale, so the partial overflows once the ranks per node times the value passes the dtype maximum. When a node has more than one rank, those kernels are no longer selected for avg on `ncclFloat16`, `ncclFloat8e4m3` and `ncclFloat8e5m2`, and the call runs on ring instead. fp8 avg on ring still has the separate fp8 ring accumulation precision issue. Sum, avg on `ncclFloat32` and `ncclBfloat16`, and jobs with one rank per node still use the GIN kernels.
* Fixed a collective in a group being scheduled on both the symmetric and the legacy path, which failed the group with an internal error. When one batch of symmetric tasks found no usable symmetric kernel and a later batch of the same function, operation and datatype did, the list of tasks handed back for the legacy kernels was left unterminated and ran on into a task already queued for the symmetric kernels.
* Fixed the ACCL profiler plugin writing no records for `AlltoAll`, `Gather`, `Scatter` and Direct `AllGather` calls that RCCL runs as per-peer Send/Recv tasks.
* Fixed the ACCL profiler plugin dropping proxy operations and reporting `complete: false` when kernel-channel stop events arrive late.
* Fixed `RCCL_IB_QP_SCHED_WRR_ENABLE=0` being ignored by the `IB-CAST` scheduler in split-data mode. With WRR disabled or not yet initialized, single-QP sends rotate by request ID instead of staying on one QP. When WRR is enabled but not yet initialized, this lets every QP acquire the timing samples needed to initialize WRR. Disabled-scheduler QP accounting is unchanged.
* The RMA/Socket backend now initializes on AMD GPUs. It no longer needs GDRCopy to map device buffers. It moves data through host staging chunks instead. When `NCCL_NET` is `Socket`, or `NCCL_IB_DISABLE` is non-zero, RCCL no longer registers the IB-family RMA backends, so RMA/Socket is selected.
* With `NCCL_TOPO_FILE` set, a NIC with no PCI path (for example `lo`, `veth` or `bond`) gets its `<rma>` node on the first `<cpu>`. If that `<cpu>` has no `arch` (or no `vendor` on x86), initialization fails with "Attribute arch of node cpu not found". Give that `<cpu>` `arch` and `vendor` attributes, or add `<rma name="..."/>` beside the existing `<net>`. Topologies detected from sysfs are not affected.
* Fixed the first PAT `ncclReduceScatter` failing with `Rank N has no transport for send|recv peer M` (`ncclInternalError`) at 3 or more nodes with one rank per node when `NCCL_ENQUEUE_REARCH_ENABLE=1` and `NCCL_PAT_ENABLE=1`. PAT connections are created lazily by default (`NCCL_PAT_LAZY_INIT=1`), and the rearch path did not connect PAT on first use as the legacy path does. The default configuration is unaffected. With rearch enabled, every on-demand collective connect in the enqueue path, including the Ring connect for `ncclAllGatherV`, now runs in relaxed stream-capture mode, as the legacy path already does, so a first collective inside a HIP graph capture can connect.
* Fixed the NET/Socket transport leaking a half-built communicator and its open sockets when a connect or accept step failed, and when a listen comm was closed while an accept was still in progress.
* Fixed LL-protocol Flow transfers hanging in device API kernels. `ncclFlowLLLoad` polled the FIFO line with a nontemporal load, which the compiler hoisted out of the spin loop; it now polls with a system-scope load on every spin.
* Fixed gfx1151 and gfx1101 using the default tuning table instead of their own when an AMD Pensando AI NIC is the primary NIC.
* Fixed Copy Engine AllGather, AlltoAll and AllReduce on the legacy null stream issuing one more intra-batch barrier than on other streams when the batch count was even. Ranks mixing the null stream and created streams could hang.
* The CMake option `IR_ARCH`, the alias for `BITCODE_LIB_ARCH`, now also applies when reconfiguring a build directory that already caches `BITCODE_LIB_ARCH`, and an empty `IR_ARCH` is ignored. When both options are given, `IR_ARCH` wins.
* Fixed RCCL initialization on gfx1250 when the cuMem runtime probe stalls. The probe (`ncclCuMemFunctionalProbe`) ran even with `NCCL_CUMEM_ENABLE=0`, so a driver that does not return from `hipMemSetAccess` (observed on the FFM simulator) hung every communicator init. With `NCCL_CUMEM_ENABLE=0`, RCCL now skips the probe. Other values of `NCCL_CUMEM_ENABLE` run the probe as before.
* Fixed `ncclCommInitAll` crashing with a segmentation fault when called with `ndev = 0`. It now returns `ncclInvalidArgument`, as it already did for a negative `ndev`.
* Fixed gfx1250 DDA fabric LL and LL128 collectives returning wrong results when an earlier call of another
  protocol left data in the shared scratch whose words matched the LL or LL128 epoch flag. Each protocol now has its
  own scratch region.
* Fixed the gfx1250 DDA fabric LL128 one-shot `ncclBroadcast` start tokens, which sat on LL128 payload words of the
  other LL128 tiers: payload whose words matched the Broadcast's epoch could pass for a token and let a rank reuse a
  bank a slower peer was still reading. Each token is now the flag word of an LL128 line.
* Fixed hfi1 adapters sharing a system image GUID being counted against the same network bandwidth budget.
* Fixed per-call `algSelection` in `ncclCollConfig_t` running a different algorithm or protocol than selected while returning `ncclSuccess`, for example on gfx1200 and gfx1201. A selection that cannot run, such as `SYMK` without symmetric memory, now returns `ncclInvalidArgument` unless `forceAlgSelection` is `0`.
* Fixed a GPU memory fault, or a misleading `ncclRemoteError`, when a collective, send, receive, or signal operation was issued on a communicator after `ncclCommFinalize`. These calls now return `ncclInvalidUsage`.
* Fixed later communicators on the same thread never initializing, and a later `ncclGroupEnd` call hanging, after `ncclCommInitAll` was called with a `NULL` device list and more devices than are visible. That call now returns `ncclInvalidArgument` instead of `ncclUnhandledCudaError`.
* Fixed collectives failing with remote or local access errors when NIC Fusion is used with the `IB-CAST` transport on AINIC. On AINIC, any non-zero `NCCL_IB_MERGE_NICS` (default `1`) now enables NIC Fusion, as with the `IB` transport.
* With `ENABLE_ROCSHMEM_GIN=ON`, the `llvm_ir` and `ltoir` targets now wait for the copied rocSHMEM GDA headers. Building either target alone no longer fails on `gda/queue_pair_provider.hpp`.
* `ncclAllReduceWithBias` calls grouped with `ncclAllReduce`, or with each other, between `ncclGroupStart` and `ncclGroupEnd` now each apply their own bias. Previously, calls with the same datatype and reduction operator and with similar sizes could all run with the bias of one of them, or with none, and return wrong results with `ncclSuccess`.

### Known issues
* With ROCm 7.14 (HIP 7.14.x) and cuMem enabled (`NCCL_CUMEM_ENABLE=1`, or on gfx1250, where cuMem is on by default), RCCL fails with a `cuMemSetAccess` invalid argument error: at communicator init in the P2P transport, or at the first collective that sets up symmetric memory. HIP 7.14 rejects `hipMemSetAccess` on memory whose POSIX file descriptor the importing or exporting process has already closed, and RCCL closes these descriptors as CUDA allows. Only HIP 7.14 is affected: ROCm 7.13 (HIP 7.13) and ROCm 7.15 or later, including ROCm 10.x (HIP 7.15 or later), are not. With HIP 7.14, set `NCCL_CUMEM_ENABLE=0`. This also turns off symmetric memory: `ncclDevCommCreate` returns `ncclInvalidUsage`, GIN and `rccl_ep` are unavailable, and gfx1250 does not use the DDA fabric path. Applications that need these features have no workaround on HIP 7.14 and must use a different ROCm version.

## RCCL 2.32.3 for ROCm 10.2.0

### Added
* Compatibility with NCCL 2.32.3.
* `ncclSetEncryption()` and `ncclEncryptionConfig_t` (initialize with `NCCL_ENCRYPTION_CONFIG_INITIALIZER`) to encrypt NCCL-owned TCP socket traffic with TLS using a pre-shared key of at least 32 bytes. Requires a build configured with `-DTLS_BACKEND=OPENSSL3`; `libssl.so.3` is loaded at run time. Encryption is off by default and covers only traffic sent through RCCL's TCP sockets, not RDMA or GPU-to-GPU transfers.
* `launchCompletionEvent` in the per-collective config (`ncclCollConfig_t`, now `ncclCollConfig_v23200`): a caller-owned event that RCCL records for the collective's kernel launch. Every rank must pass an event, or every rank must pass `NULL`. HIP has no launch-completion launch attribute, so on ROCm the event is recorded on the stream immediately before the kernel launch.
* `NCCL_WIN_GIN_ONLY` window registration flag, which registers a window for GIN access only.
* GIN device-API C entry points for the timeout waits (`ncclGinWaitTimeout`, `ncclGinWaitSignalTimeout`, `ncclGinWaitSignalTimeoutVA`, `ncclGinWaitCounterTimeout`, `ncclGinFlushTimeout`), which return `ncclTimeout` after `timeoutCycles` `clock64()` cycles, and for `ncclGinFlushAsync`, `ncclGinWait` and the VA-signal operations (`ncclGinReadSignalVA`, `ncclGinResetSignalVA`, `ncclGinWaitSignalVA`). The equivalent C++ `ncclGin` members were already available.
* ReduceSum and ReduceCopy device APIs (`ncclLsaReduceSum`, `ncclLsaCopy`, `ncclLsaReduceSumCopy`, `ncclLocalReduceSumCopy`) in the LLVM bitcode library (`EMIT_LLVM_IR=ON`, `librccl_device.bc`) for 8-, 32- and 64-bit integer, FP16, BF16, FP32 and FP64 types.
* `NCCL_DEBUG_LEVELS` and the `ATTN` log level. `ATTN` reports non-fatal conditions that need attention, such as configuration fallbacks and plugin initialization failures. `NCCL_DEBUG_LEVELS` adds individual levels (`VERSION`, `WARN`, `ATTN`, `INFO`, `ABORT`, `TRACE`) to the selection made by `NCCL_DEBUG`.
* Device progress counters (`NCCL_PROGRESS_COUNTERS`, default `0`; also requires `NCCL_RAS_ENABLE=1`, the default) mirrored to host memory, and a RAS progress monitor that warns when a communicator's counters stop advancing (`NCCL_PROGRESS_COUNTER_MONITOR_POLL_MS`, `NCCL_PROGRESS_COUNTER_MONITOR_STALE_MS`, `NCCL_PROGRESS_COUNTER_MONITOR_STALE_WARN_SEC`).
* New RAS diagnostics checks (`NCCL_RUN_RAS_DIAGNOSTICS`) for PCI topology (`rdma_topo check`), the IOMMU mode and groups and the ATS state of GPU/NIC pairs, and the path types each communicator uses.
* An IB write-bandwidth check in the communicator init diagnostics (`NCCL_RUN_DIAGNOSTICS`). It runs perftest's `ib_write_bw` between hosts of multi-node communicators, with a per-run timeout set by `NCCL_DIAGNOSTICS_IB_BW_TIMEOUT` (default 5 seconds). It measures from GPU memory only when the installed `ib_write_bw` supports `--use_cuda`; otherwise it measures from host memory.
* Communicator initialization reports, at the `ATTN` level, ranks that run RCCL builds from different git revisions.
* Inspector plugin ring-buffer drop counters: a single warning per process when events are dropped, a `dump_stats` record with operation and drop counts in JSON output, and `NCCL_INSPECTOR_PROM_DUMP_STATS` (default `0`) to add the same counters to Prometheus output.
* `NCCL_CE_CHUNK_SIZE` (default 8 MiB): chunk size for the round-robin chunking that host RMA Copy Engine batches use when per-peer transfer sizes differ.
* `NCCL_CE_INTRA_GPU_MEMCPY_ENABLE` (default `1`): controls whether batched Copy Engine collective copies pass `hipMemcpyFlagPreferOverlapWithCompute`. RCCL previously always set this flag, so the default keeps the previous behavior; set `0` to omit it.
* `NCCL_HIER_CE_COLL_AG_RAIL_RING_ENABLE` (default `-1`): a positive value selects a ring for the inter-node rail phase of hierarchical Copy Engine `ncclAllGather`. The default keeps the direct path.
* `NCCL_IB_SORT_MERGE_NICS`: sorts the sub-devices of a merged IB device by plane ID. RCCL defaults it to `0` (NCCL defaults to `1`), so merged-device order and names are unchanged.
* nccl4py: per-call collective configuration (`NCCLCollConfig`, `VendorOption`) including the launch completion event, communicator properties (`NCCLCommProperties`), and the `GIN_ONLY` window flag. On ROCm, the HIP `Event` shim provides only an event handle; `record()`, `sync()` and `query` are not implemented.
* `RCCL_TUNER_EMBEDDED_CONFIG` (default `1`): the built-in CSV tuner configurations in `tuner/*.csv` are now compiled into `librccl.so` and used as the stock tuning defaults, so a cluster no longer has to stage the CSV on every node or on NFS. Set `0` to ignore the embedded configurations. `NCCL_TUNER_CONFIG_FILE` and the on-disk tuner directories still take precedence, and `NCCL_TUNER_PLUGIN=none` still disables the tuner entirely.
* `RCCL_CE_AR_2SHOT_MAX_BYTES` (default `-1`): overrides the 2-shot AllReduce size cap from the arch table. Set to a positive value to override `ceNonRegMax[AR]`. Renamed from `RCCL_CE_AR_MAX_MSG_BYTES`.
* `RCCL_CE_AR_REG_MAX_MSG_BYTES` (default `-1`): overrides the registered CE AllReduce size cap from the arch table.
* `RCCL_CE_AR_STAGING_BYTES` (default `-1`): overrides the CE AllReduce staging buffer allocation size; when unset, `NCCL_CE_AR_STAGING_BYTES` is used. CE ReduceScatter shares this buffer.
* Per-architecture dispatch table (`rcclArchThresholds`) centralizing algo/proto selection for DDA protocol, CE, and symmetric kernel per collective, replacing scattered hardcoded defaults. Tables are defined for gfx1250, gfx950, and gfx942; the lookup `rcclGetArchThresholds()` maps GCN arch strings to the appropriate entry. The `symMinR2[func]` field sets a per-collective lower bound for registered buffers.
* `RCCL_IGNORE_ARCH_TABLE` (default `0`): when set to `1`, bypasses the `rcclArchThresholds` dispatch table and falls back to compile-time constants for all DDA, CE, and symmetric-kernel thresholds. Has no effect on gfx942 and gfx950, which always use the arch table.
* New `rcclAddonAlgos_t` values: `RCCL_CE_SCRATCH` (CE via DDA scratch, distinct from `RCCL_CE_REGISTERED`), `RCCL_A2A_PIVOT`, `RCCL_A2A_GDA`, `RCCL_A2A_GIN_SDMA`, and `RCCL_DIRECT_ALLTOALL`, with corresponding `rcclGetAlgoName()` labels.
* rccl-tests: AlltoAll now reports algo/protocol in VERSION output, consistent with other collectives.
* Compatibility with NCCL 2.31.2.
* `net_ib_cast` refreshes local GIDs after `IBV_EVENT_GID_CHANGE` and applies them to data, flush, probing and port recovery QPs during IB port recovery, matching `net_ib` in NCCL 2.31.2.
* Per-collective configuration APIs (`ncclCollConfig_t` / `nccl*Config()` entry points) and the `ncclConfigExt_t` vendor extension list. Initialize configs with `NCCL_COLLCONFIG_INITIALIZER`.
* Communicator config (`ncclConfig_v23100`) fields for implicit launch ordering (`launchOrderImplicit`), RMA signal count (`numRmaSig`), eager RMA init (`rmaEagerInit`), and host collective fault tolerance (`hostCftMode`).
* NCCL profiler plugin API v7, with per-call user profiler tags and symmetric-kernel phase events.
* RAS diagnostics (`NCCL_RUN_RAS_DIAGNOSTICS`, `rcclras -D`) covering GPU inventory, HIP and `amdgpu` driver versions, ECC counters, XGMI link state, and `NCCL_*` environment consistency. The GPU checks read AMD SMI (`libamd_smi.so`) in place of NVML; with `NCCL_RUN_RAS_DIAGNOSTICS=1` the library is loaded at the first communicator initialization, otherwise on the first diagnostics request. `NCCL_RUN_RAS_DIAGNOSTICS` defaults to `0`.
* Communicator init diagnostics (`NCCL_RUN_DIAGNOSTICS`) with an active P2P connectivity check.
* Multiple GIN proxy progress threads via `NCCL_GIN_PROXY_NTHREADS`.
* Enabled hierarchical Copy Engine `ncclAllGather`, `ncclAlltoAll`, and `ncclAlltoAllv` on multi-node communicators: the intra-node phase runs over SDMA/CE across the LSA team and the inter-node phase over one-sided RMA through the CPU (GIN) proxy. The path is off by default and takes two opt-ins: `NCCL_CTA_POLICY=2` (equivalently `config.CTAPolicy = NCCL_CTA_POLICY_ZERO`), and symmetric registration of both the send and the receive buffer through `ncclCommWindowRegister`. On architectures other than gfx1250 (MI450) a third is needed, `NCCL_CUMEM_ENABLE=1`, because symmetric memory depends on cuMem and cuMem auto-detection enables itself only on gfx1250. `NCCL_GIN_ENABLE`, `NCCL_NUM_RMA_CTX`, `NCCL_WIN_ENABLE` and `NCCL_DMABUF_ENABLE` need no change, since their defaults already qualify; the inter-node rail draws from the internal RMA context pool (`NCCL_NUM_RMA_INT_CTX`, default 4) rather than the user-addressable contexts, so `numRmaCtx` only has to stay above zero. Selection also requires an available GIN backend and the same number of ranks on every node; communicators that do not qualify keep using the kernel path. `ncclAlltoAllv` walks the gathered per-peer size matrix, skips zero-length peers, and chunks each inter-node put; single-node AlltoAllv stays on the existing CE path. Validated for correctness and path selection from 1 to 32 nodes.
* Added `ncclGinFenceLevel` barrier semantics on the Anvil SDMA GIN backend (`NCCL_GIN_TYPE=7`). `gin.get`, `flushAsync` and `wait` are implemented instead of trapping, and a barrier's signal is now ordered behind the payload on the peer's SDMA queue, so `Put`, `Get` and the default `Put | Get` fences drain what they promise. `Put` covers a rank's puts to itself, and `ncclGinAllContexts` fences every GIN context. Single-node validated on gfx950.
* Added gfx1250 (MI450) Tensor Data Mover staging to the symmetric AllGather, AllReduce and ReduceScatter kernels, where NCCL uses NVIDIA's TMA. Their deep loops move each tile through the warp's shared-memory scratch with the DMA engine instead of per-lane vector loads; on ROCm that path previously compiled out entirely, so the `Tma` kernels were never generated. Launch tuning was also corrected so these kernels can use up to a quarter of a GPU's WGPs, where only 14 were reached before, which is where most of the large-message gain comes from. Reached only when the application opts into symmetric memory; `NCCL_SYM_TMA_ENABLE` now defaults to `1` (see Changed in RCCL 2.32.3). `NCCL_SYM_TMA_ENABLE=2` additionally forces these kernels wherever the collective has one, skipping both the tuner's cost comparison and the deep-loop size bar, which is intended for A/B measurement rather than production. The new kernels are generated only when gfx1250 is in `GPU_TARGETS`, and every other architecture keeps the vector path unchanged.
* Removed GIN rocSHMEM GDA dependency on rocSHMEM GDA bitcode: GIN rocSHMEM GDA is now header-only. The CMake `roc::rccl` target provides the required include directories in its `INSTALL_INTERFACE` property.
* Added `RCCL_TDM_LL128_ENABLE` (default `0`): an experimental gfx1250 (MI450) Tensor Data Mover path for the LL128 protocol's user destination buffer, staging each warp slice in LDS and pushing it out as one bulk transfer instead of per-lane vector stores. Excluded from the default build: it requires `--enable-tdm-prim-ll128` at build time and `RCCL_TDM_LL128_ENABLE=1` at runtime, and compiles only on gfx1250 with an SDK providing the tensor data mover builtins. The runtime flag is captured once in the primitive's constructor rather than read from `ncclShmem` per slice, so the disabled case costs one register test per slice. Only the destination leg is staged: an async source load through the same per-warp window corrupted one slice in roughly 2% of 2-node ReduceScatter runs at 4 GiB and measured no faster, so it was removed rather than fixed. The receive and send FIFO legs are not eligible either, because both interleave protocol flag words into the payload. Measured on gfx1250 under forced RING/LL128 (out-of-place bus bandwidth, median of 3, 4 and 8 ranks): AllGather gains 5-10% above 256 MiB, AllReduce 3-5%, ReduceScatter 1-2%, while messages below roughly 32 MiB lose 2-5% to the staging overhead. With the tuner left to choose algorithm and protocol the path is not selected and throughput is unchanged, because LL128 is not the winning protocol in the size range where the staging pays off. The accumulator load is deliberately kept off this path because it has no spin to overlap; the accumulator-reduced store still goes through it.
* Added host-side and device-side tests for the LL128 Tensor Data Mover store leg (`Ll128TdmStoreTest`): the build flag reaching the device pass, the slot indices tiling the staged window exactly once, and the staged store compared byte-for-byte against the scalar path it replaces. These require one GPU rather than the eight the existing LL128 suites need.
* Added a reduction path to the experimental gfx1250 (MI450) Tensor Data Mover support for the SIMPLE protocol. Slices that carry a reduction, or a pre-op or post-op that is not the identity, now move whole 8 KiB tiles of each source into the warp's LDS staging window with the TDM, reduce them there, and write the result to every destination with the TDM; the rest of each slice stays on the vector path. Only the SIMPLE primitives' main reduce-copy calls can reach it, every source and destination must be 256-byte aligned, and the bias, pipelined and multimem variants are excluded. Like the copy path it requires `--enable-tdm-simple` at build time, and it has its own runtime switch, `RCCL_TDM_SIMPLE_REDUCE_ENABLE=1`, independent of `RCCL_TDM_SIMPLE_ENABLE`. Double buffering is not implemented.

### Changed
* Host-side device API declarations (`ncclDevCommCreate`, `ncclDevCommDestroy`, `ncclCommQueryProperties`, `ncclGetPeerDevicePointer`, the `*CreateRequirement` helpers, the `ncclDevCommRequirements` and `ncclCommProperties` structs and their initializers) moved to `nccl_device/host.h`. `nccl_device.h` still includes it; code that includes individual `nccl_device/*.h` headers directly must also include `nccl_device/host.h`.
* Profiler `ncclProfileKernelPhase` events are emitted only by symmetric kernels, matching NCCL 2.32. Regular and P2P kernels report only `ncclProfileKernelCh` start and stop.
* Updated the RMA plugin interface to v16, which adds a per-communicator `getRmaProperties` query. Plugins built against v13, v14 or v15 still load.
* `NCCL_DEBUG_TIMESTAMP_LEVELS` now timestamps `ATTN` messages as well as `WARN` messages by default.
* The internal IB RMA proxy chains work requests and rings the doorbell once per batch of up to `NCCL_RMA_IB_WR_BATCHSIZE` (default `64`) requests, which raises the small-message rate.
* Communicator initialization at large scale is faster because the proxy no longer scans inactive poll descriptors.
* Network devices for each GPU are now chosen by rail and plane assignment, replacing the previous start-device scattering.
* `NCCL_MLOPART_RDMA_ENABLE` (default `0`) is kept. NCCL 2.32 removed it and treats buffers on partitioned GPUs as RDMA-capable on all non-ARM hosts; RCCL keeps network buffer registration for partitioned (CPX/DPX) GPUs opt-in.
* The CSV tuner configurations are no longer installed to `${ROCM_PATH}/share/rccl/tuner/` or copied into the build tree; they ship inside `librccl.so`. A CSV placed in that directory, or in `<librccl.so dir>/tuner/`, still overrides the built-in defaults. A copy left behind by an earlier build or by `cmake --install` over an existing prefix also still takes precedence, so delete it to pick up the embedded defaults; package upgrades remove it automatically.
* Retuned the symmetric AllReduce, ReduceScatter and AllGather kernels for gfx950. The block width is now selected per collective and message size instead of a fixed 256 threads, and the work partitioning and unroll factors in the load-direct kernels and the AllGather store kernel were refitted to the 64-lane wavefront. AllGather also switches from LL to the store kernel from 1 MB instead of 16 MB. The multi-node GIN kernels and all other architectures are unchanged. To fit the wider LL blocks, the shared LL scratch buffer on gfx950 grows from 4 MiB to 8 MiB per 8-rank communicator.
* gfx1250 no longer forces unregistered `ncclAllGather`, `ncclAlltoAll`, `ncclGather` and `ncclScatter` through the Copy Engine scratch path (CE-Scratch), because it was slower than the kernel paths it replaced. Whether CE-Scratch is forced by default now comes from the per-architecture table: gfx942 and gfx950 still force it. A communicator-level `NCCL_CTA_POLICY_ZERO` still forces it on every architecture; an explicit `RCCL_FORCE_CE=1` still forces it and `RCCL_FORCE_CE=0` still turns it off. gfx1250 `ncclAllGather` now uses DDA LL128 up to 128 MiB.
* gfx1250 `ncclAllReduce` on single-node communicators keeps the LL128 protocol at larger sizes: Tree at every size, Ring up to nRanks x 32 MiB, and the DDA LL128 tier up to 256 MiB. The DDA LL128 two-shot ceiling now follows that tier ceiling (`RCCL_DDA_LL128_TWOSHOT_THRESHOLD` still overrides it); the DDA scratch slot lets two-shot reach 256 MiB from 32 ranks, about 240 MiB at 16 and 128 MiB at 2 to 8. On gfx1250 communicators of 2 to 8 ranks, the DDA fabric scratch buffer grows to about 546 MiB.
* On gfx1250 single-node communicators of 8 or more ranks, the DDA tier, algorithm and protocol crossovers now scale with the rank count. Communicators below 8 ranks keep the previous thresholds.
  * `ncclAllReduce`: DDA LL two-shot up to nRanks x 1 MiB (`RCCL_DDA_LL_TWOSHOT_THRESHOLD` still overrides it); from 32 ranks, DDA VMM between 2 MiB and nRanks x 512 KiB for unregistered buffers unless `RCCL_DDA_THRESHOLD` or `RCCL_DDA_LL_THRESHOLD` is set; Tree instead of Ring up to nRanks x 1 MiB unless `NCCL_ALGO` or `NCCL_PROTO` is set, with LL up to nRanks x 32 KiB.
  * `ncclAllGather`: DDA LL up to nRanks x 16 KiB, DDA LL128 up to 256 MiB from 16 ranks, and Ring LL128 up to 64 MiB per rank.
  * `ncclReduceScatter`: DDA LL up to nRanks x 256 KiB, DDA LL128 up to nRanks x 512 KiB, then DDA VMM up to nRanks x 2 MiB; Ring LL up to 512 KiB per rank and LL128 up to 8 MiB per rank (32 MiB for 1-byte types); Ring Simple on at most 128 channels between 8 and 32 MiB per rank unless `NCCL_MIN_NCHANNELS` or `NCCL_MAX_NCHANNELS` is set.
  * DDA VMM `ncclAllReduce` and `ncclReduceScatter` launch 2048 / nRanks blocks, clamped to 32 to 128 and never more than before.
* Vendored `{fmt}` 10.2.1 as a header-only tree under `external/fmt`. RCCL, its tests, and the `topo_expl` tool now always build against this copy instead of looking for a system `fmt` package or downloading one through `FetchContent` or `git clone`.
* `rcclSelectAllGather` signature changed — it now takes a `cudaStream_t stream` parameter (for live dispatch) and a `bool query` mode that uses `graphCapturingHint` instead of probing the stream. The comment block was updated too.
* `RCCL_DDA_THRESHOLD`, `RCCL_DDA_LL_THRESHOLD`, and `RCCL_DDA_LL128_THRESHOLD` now default to `-1` (unset), resolved at runtime from the arch dispatch table instead of being hardcoded to 128 MiB and 64 KiB respectively (RCCL_DDA_LL128_THRESHOLD had no pre-table default; the LL128 tier was off by default). Setting these env vars explicitly still takes precedence over the table.
* `RCCL_DDA_LL128` now defaults to `-1` (auto): the LL128 tier is enabled only for architectures whose arch-table row has a non-zero `ddaLL128Max` for the collective (currently gfx1250 only).
* `RCCL_CE_ALLREDUCE` now defaults to `-1` (auto/enabled) instead of `0` (disabled). CE AllReduce is therefore on by default for gfx1250 communicators that meet all other eligibility criteria.
* CE-2-Shot AllReduce size cap is now resolved at runtime via `rcclCeAr2ShotMax()` (env var wins, then arch table `ceNonRegMax[AR]`, then the 256 MiB `NCCL_CE_AR_TMPBUF_DEFAULT_BYTES` fallback) rather than from a compile-time constant.
* `RCCL_FORCE_CE_ALLREDUCE=1` no longer overrides the CE AllReduce 2-shot selector cap. It bypasses the `CTA_POLICY_ZERO` check only; the selector cap is enforced regardless.
* `tuning_model_11` registered for gfx1250 single-node; gfx1250 added to the AINIC tuning index map.
* Extended `ncclFunc_t` enum in rccl-tests `common.h` to match the librccl internal ABI: renumbered existing values and added `ncclFuncAlltoAll` (8), `ncclFuncScatter` (9), `ncclFuncGather` (10), `ncclFuncAllToAllPivot` (11), `ncclFuncAlltoAllGda` (12), `ncclFuncAlltoAllvGda` (13), `ncclFuncAllGatherV` (14), `ncclFuncPutSignal` (15), `ncclFuncSignal` (16), `ncclFuncWaitSignal` (17), `ncclFuncAlltoAllv` (18); `ncclNumFuncs` updated to 19.
* AlltoAll index variables in `alltoall_dda.h` and `alltoall_dda_fabric.h` widened from `int` to `size_t` to prevent overflow on large message sizes.
* DDA fabric and IPC AlltoAll launchers refactored to derive launch geometry from a single inline helper (`ddaAllToAllFabricGeom`, `ddaAllToAllFabricLLGeom`, `ddaAllToAllFabricLL128Geom`, `ddaAllToAllIpcGeom`) shared between the dispatch path and the new block-count query functions.
* `rcclGetCollImplInfo` now covers ReduceScatter and AlltoAll (previously both fell back to `rcclGetAlgoInfo()`); rccl-tests reports accurate algo/proto for all four collective types.
* Algorithm selectors (`rcclSelectAllReduce`, `rcclSelectAllGather`, `rcclSelectReduceScatter`, `rcclSelectAlltoAll`) now tag the task with `rcclSymkExtract` (`ALLOW`/`DENY`) so `taskAppend` does not re-derive the symmetric kernel decision. Setting `NCCL_ALGO=Ring` now correctly prevents the symmetric kernel from being extracted even when both buffers are registered.
* **Breaking: `NCCL_GIN_TYPE` values for AMD backends are not compatible with 2.30.7.** NCCL 2.31 inserted EFA GDA at value 5, so rocSHMEM GDA moved 5→6 and Anvil SDMA moved 6→7. The IB proxy remains `2`. Jobs that still set `NCCL_GIN_TYPE=6` now select rocSHMEM GDA, not Anvil SDMA. See `src/gin/README.md`.
* `ncclDevComm.ginContextCount` reports the allocated GIN context count after rounding up to a multiple of the GIN connection count. The request in `ncclDevCommRequirements.ginContextCount` can be smaller. Device code should index contexts with the returned count (NCCL 2.31.2, NVIDIA/nccl#2301).
* One-sided RMA supports multiple contexts and signals; the previous restriction to context 0 and signal index 0 has been lifted (`numRmaCtx` / `numRmaSig`).
* Updated the RMA plugin interface to v15.
* Reduced communicator host memory by allocating topology path link arrays to their actual length.
* Widened the LL128 per-thread shared-memory slice from 8 to 32 elements on gfx1250 (MI450/MI455); other architectures are unchanged. Forced Ring/LL128 bandwidth roughly doubles at 16 MB and above. Per-block LDS rises from 36448 to 85472 bytes, and because the scratch region is shared across protocols this applies to every kernel launch, not only LL128 ones. The tuner's protocol selection is unchanged, so the gain is only visible when LL128 is selected explicitly.

### Removed
* `NCCL_TOPO_SCATTER_START_NET`, which selected how the first network device was scattered across GPUs. Rail and plane assignment replaces it.

### Resolved issues
* Fixed `RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD` being ignored. `rcclUseReduceScatterDirect` compared the `size_t` threshold against `-1`, which promotes to `SIZE_MAX`, so the guard was never taken and the threshold was always the hardcoded 8 MiB default. Lowering the variable had no effect, and the threshold reported in the `INFO` log was always `8388608`. `RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD` and `RCCL_DIRECT_REDUCE_SCATTER_DISABLE` are now documented in the env-var reference.
* Fixed an intermittent hang, and possible wrong results, in the first DDA fabric LL all-reduces after communicator initialization on gfx1250 (`NCCL_MNNVL_ENABLE=1`). Initialization zeroed the LL scratch buffer and epoch counters with an asynchronous null-stream memset that could land after a rank's first LL kernel, resetting its epoch so that rank used a different flag and scratch bank than its peers. Initialization now waits for the zero fills, and the ranks agree that every rank zeroed its buffers before any rank can launch an LL kernel. If any rank fails to set up its LL buffers or GPU barrier, every rank disables the fabric DDA path together.
* Fixed topology GPU indices that followed the HIP device order instead of the PCI order. This reordered rings and NIC selection, causing an `ncclGather` performance regression on multi-node MI355X systems, and made communicator initialization fail when each rank sees only its own GPU.
* Anvil SDMA (`NCCL_GIN_TYPE=7`) honours strong GIN signals. A strong signal drains every SDMA queue to that peer before it is sent, including puts that are no longer marked dirty. When the signal is fused with its SDMA put (gfx950), the drain covers only the earlier queue entries and the caller does not wait for the fused put itself. Legacy `ncclGin_SignalInc` is strong by default, so a caller that only needs to order the put it just issued should use `ncclGin_WeakSignalInc`. A barrier on this backend still flushes once and sends weak signals.
* Fixed profiler overhead when no profiler plugin is loaded or only kernel-channel events are enabled.
* Fixed profiler API events reporting rank 0 instead of the originating communicator rank.
* Fixed P2P IPC registration reuse producing out-of-bounds remote addresses when a registered allocation spans multiple cuMem segments.
* Fixed non-thread-safe token parsing that could corrupt configuration parsed concurrently from multiple threads.
* Fixed tuner plugins receiving uninitialized cost-model constants.
* Fixed GIN proxy descriptor shared-memory sizing and alignment.
* Fixed virtual address space exhaustion when symmetric windows backed by the same physical allocation are registered repeatedly.
* Fixed `NCCL_P2P_DISABLE` and `NCCL_P2P_LEVEL` being ignored on Intel, ARM and Zhaoxin hosts, where the CPU-based default P2P level overwrote the user setting. On such hosts `NCCL_P2P_DISABLE=1` now falls back to SHM as documented, and `NCCL_P2P_LEVEL` is honored.
* Fixed Copy Engine `ncclAlltoAllv` hanging on intra-node communicators of more than 8 ranks with uneven send sizes. Each rank decided from its own send sizes whether to add intra-batch barriers, so ranks could issue different barrier counts. The decision now uses the full send-size matrix, which every rank shares.
* Fixed intermittent data corruption in multi-node collectives, seen as out-of-bounds values in 8-node AllToAll, on hosts that use GPU Direct RDMA through peermem. Since RCCL 2.30.4 the GDR flush scratchpad was registered only through dma-buf, so on peermem hosts the flush degraded to a single RDMA read of the receive buffer, which does not order earlier relaxed-ordering writes. The scratchpad is now also registered through peermem, restoring the strictly ordered RDMA write that precedes the flush read.
* Fixed FP8 E4M3 and E5M2 `ncclAvg` returning wrong values for every element of every reduction collective on gfx942, and on architectures that use the software FP8 fallback. The `1/nRanks` scale was packed as an FP8 value in the host's OCP encoding, which those devices decode as FNUZ, so every result came out half as large. The scale is now carried as `float` on all architectures, which also keeps it exact at rank counts FP8 cannot represent: in OCP E4M3, `1/384` was off by 25% and `1/1024` rounded to zero. Single-rank FP8 reductions on gfx942 no longer fail to launch the `oneRankReduce` kernel, and rccl-tests no longer skips FP8 `avg` for `all_reduce`, `all_reduce_bias` and `reduce`.
* Restored topo tuning-model init (`ncclTopoTuneModel`) after the 2.31 `ncclTuningInit` switch so multi-node kernels do not launch with `blockDim.x=0`.
* Grouped multi-rank finalize to match the v2.31 teardown barrier.
* Fixed Copy Engine `ncclAllGather`, `ncclAlltoAll`, `ncclScatter` and `ncclGather` returning incorrect data, and no error, when `NCCL_LSA_TEAM_SIZE` was set below the number of ranks on the node. These routines index both their peer list and their buffer offsets by LSA rank, so a communicator wider than its LSA team exchanged data only within that team and placed it at LSA rather than communicator offsets, leaving the slices owned by every other rank unwritten. Copy Engine selection now requires the LSA team to cover the whole communicator on the scratch (`RCCL_FORCE_CE`) path as well as the registered-window path, so such communicators use the kernel path instead. Runs that leave `NCCL_LSA_TEAM_SIZE` unset are unaffected, because the LSA team then spans every rank on the node.
* Fixed hierarchical Copy Engine collectives dereferencing a NULL RMA proxy context when `NCCL_RMA_DISABLE=1` was combined with the hierarchical opt-ins. `NCCL_RMA_DISABLE` suppresses the window registration that creates those contexts, but the hierarchical availability check did not consult it, so a multi-node communicator with `NCCL_CTA_POLICY=2` and symmetric send and receive windows admitted the path and then crashed at launch. The internal RMA context predicate now defers to `ncclRmaProxyEnabled`, so such a communicator declines the hierarchical path and uses the kernel path instead.
* Fixed Copy Engine `ncclAllReduce` hanging when one thread drives several GPUs, as in rccl-tests `-g 4`. The staging buffer was set up on first launch, and that setup is a collective window registration, so the first rank waited for peers the same thread had not launched yet. The setup is now queued when the collective is enqueued and runs in each communicator's own group job at `ncclGroupEnd`.
* Anvil SDMA (`NCCL_GIN_TYPE=7`) honours strong GIN signals. A strong signal drains every SDMA queue to that peer before it is sent, including puts that are no longer marked dirty. When the signal is fused with its SDMA put (gfx950), the drain covers only the earlier queue entries and the caller does not wait for the fused put itself. Legacy `ncclGin_SignalInc` is strong by default, so a caller that only needs to order the put it just issued should use `ncclGin_WeakSignalInc`. A barrier on this backend still flushes once and sends weak signals.
* Fixed VA GIN signals (`ncclGin_VASignalInc`, `ncclGin_VASignalAdd` and their strong and weak forms) on Anvil SDMA (`NCCL_GIN_TYPE=7`). The backend read the VA descriptor as an indexed signal ID and incremented an unrelated signal cell, so the VA signal never arrived. VA signals now update the window cell on the peer, follow the same strong, weak and fused-signal rules as indexed signals, and `ncclGin::resetSignal` on a VA signal clears the local cell.
* Fixed `NCCL_P2P_DISABLE=1` selecting the P2P transport between ranks that share a topology device node, such as MI300X CPX partitions with `NCCL_TOPO_SPLIT_MLOPART=0`. Transport selection now falls back to SHM while preserving zero-hop GPU self paths.
* Fixed queue evictions on every GPU at process exit: RCCL took a ROCr reference with `hsa_init()` when it checked DMA-BUF support and never released it, so ROCr was not torn down before its GPU-mapped buffers were unmapped.
* Fixed multi-receive `irecv` failing with a fatal network error in the `IB` transport when `NCCL_IB_USE_INLINE=1`.
* Fixed Anvil SDMA (`NCCL_GIN_TYPE=7`) GIN contexts sharing signal cells across logical contexts on a connection, which let a consecutive `ncclGinAllContexts` barrier return early on a stale count. Each logical context now has its own signals.
* Fixed GIN signal shadows being sized for the requested context count instead of the rounded-up `ginContextCount`, which let the last contexts write past the shadow region when the GIN connection count does not divide the requested context count.
* Fixed a memory leak when Device API communicator creation fails. `ncclDevCommCreate` copies the caller's `ncclDevCommRequirements_t`, including its resource and team lists, and did not free that copy when it then rejected the request, for example for `cftCaps` the communicator does not support. A request that `ncclDevCommCreate` itself rejects now releases its copy, so an application can retry after such a failure.

### Known issues
* The FP8 ReduceSum and ReduceCopy device APIs are not exported in the LLVM bitcode library.
* On the Anvil SDMA (`NCCL_GIN_TYPE=7`) and rocSHMEM GDA (`NCCL_GIN_TYPE=6`) GIN backends, `ncclGinFlushTimeout` ignores the timeout and blocks until the flush completes; `ncclGinWaitTimeout` does the same on Anvil SDMA. rocSHMEM GDA does not support `ncclGinFlushAsync` or waiting on a GIN request, and those calls trap on the device. The signal and counter wait timeouts work on all backends.
* The following NCCL 2.31 features are NVIDIA-specific and are not available in RCCL: Compute Fabric Transport, the GDAKI and EFA GDA GIN backends, PAT combined with NVLS, NVLink-multicast AllGather, and the CuTeDSL and `nccl4rust` bindings.

## RCCL 2.30.7 for ROCm 10.1.0

### Added
* Compatibility with NCCL 2.30.7.
* Added scalable AllGatherV pattern: grouped `ncclBroadcast` calls with distinct roots are fused into a single ring kernel, improving performance at large scale. Gated by `NCCL_ALLGATHERV_ENABLE` (default off).
* Added communicator suspend and resume (`ncclCommSuspend`, `ncclCommResume`, `ncclCommMemStats`), which releases the dynamic GPU memory of an idle communicator and reacquires it later without destroying the communicator.
* Added accl-profiler profiler plugin for per-collective timing decomposition (`ACCL_PROFILER_OUTPUT_DIR`, `ACCL_PROFILER_MIN_SIZE_BYTES`).
* Added DDA AllReduce and AllGather on the gfx1250 (MI450) fabric path in both LL and LL128 protocols. AllReduce adds one-shot and two-shot tiers per protocol, AllGather one tier each. Gated by `RCCL_DDA_ENABLE` and `RCCL_DDA_LL`, both default on.
* Added an experimental gfx1250 (MI450) Tensor Data Mover path for copy-shaped SIMPLE-protocol transfers. All collectives can reach it, but reduction collectives only qualify on slices that carry no reduction operation. Excluded from the default build: it requires `--enable-tdm-simple` at build time and `RCCL_TDM_SIMPLE_ENABLE=1` at runtime. Reduction into LDS staging buffers and double buffering are not yet implemented.
* Added `install.sh --all_unrolls` (`-DBUILD_ALL_UNROLLS=ON`) to generate every unroll factor (1, 2, 4, 8, 16, 32) for the targeted GPU architecture(s), for measuring unroll factors that the default per-arch matrix does not build. The flag also drops the per-architecture pin, so such a build accepts every `RCCL_UNROLL_FACTOR` value on any targeted architecture.
* Added the strict `--enable-full-coverage` install flag for unified host + device LLVM source-based code coverage. It requires `--debug`, the device linker, and ROCm 7.15 or newer. The test runner uses the CMake-level `ENABLE_FULL_COVERAGE=AUTO` mode, which falls back to host-only coverage when device instrumentation is unavailable.
* Enabled the Copy-Engine profiler path (`ncclProfiler_v6`): Copy-Engine events are emitted for CE collectives, and the example profiler plugin reports them.

### Changed
* Adapted the device-initiated GIN backends (Anvil SDMA and rocSHMEM GDA) to the NCCL 2.30.7 GIN API v14: added the new `getGinProperties` host op, dropped the data-path ops (`iput`/`iputSignal`/`iget`/`iflush`/`test`) that moved out of GIN under the GIN/RMA split, switched `createContext` to `ncclGinConfig_v14_t`, updated the device dispatch signatures, and matched the GIN type renumbering (`ROCSHMEM_GDA` and `ANVIL_SDMA` shifted after the new `GIN_GPI` type). The plugins now use the generic (unversioned) `ncclGin_t` / `ncclGinConfig_t` / `ncclGinProperties_t` typedefs so future ABI bumps do not require touching call sites.
* Updated the ROCSHMEM GIN plugin registration to the v14 layout (corrected struct field names and the conditional that previously only compiled without ROCSHMEM GIN).
* Adapted the InfiniBand transports (`net_ib` and `net_ib_cast`) to the v14 GIN/RMA split: the host/proxy backend is now registered as an `ncclRma_t` vtable (`RMA_IB_PROXY`) that owns the `iput`/`iputSignal`/`iget`/`iflush`/`test` data-path ops, with GIN layered on top through the generic `ncclGinProxy`.
* Raised the default channel count on single-node gfx1250 (MI450) to 256 for both collectives and P2P. The count is still clamped by the GPU CU count and by `NCCL_MAX_NCHANNELS` / `NCCL_MAX_CTAS` / `NCCL_MAX_P2P_NCHANNELS`. Multi-node gfx1250 keeps the 64-channel cap on the NET path. `RCCL_SATURATE_P2P_NCHANNELS` now defaults to on for gfx1250 so the per-peer channel count tiles the larger pool; set it to `0` to restore the previous behavior.
* Narrowed unroll-factor kernel generation: gfx1250 (MI450/MI455) local builds now generate only unroll 32, its runtime default, instead of 8/16/32, and a multi-arch build generates 1/2/4/32 instead of all six factors. This cuts the multi-arch kernel count by roughly a third; use `--all_unrolls` to build 8 and 16.
* Capped DDA fabric SIMPLE kernels by each GPU's CU count and use the clique-wide minimum so every rank launches matching barrier blocks. `RCCL_DDA_FABRIC_MAXBLOCKS` can lower this cap but cannot raise it; invalid, nonpositive, and excessive values now produce diagnostics.
* Raised `kDdaMaxNranks` from 72 to 144, extending DDA fabric path support to larger DPX cliques.

### Resolved issues
* `NCCL_MAX_P2P_NCHANNELS` opt-in is now detected from the environment rather than from the parameter value. The value defaults to `MAXCHANNELS`, so every unset run was treated as an opt-in past the historical `4*CHANNEL_LIMIT` (64) bound. As a result, P2P channels on non-gfx1250 architectures were limited only by the collective channel count, and the gfx950 (MI350) multi-node P2P caps never applied. Set `NCCL_MAX_P2P_NCHANNELS` explicitly to restore a higher bound.
* Fixed `ncclConfig_t::maxP2pPeers` and `NCCL_P2P_MAX_PEERS` having no effect. The field was plumbed through configuration parsing, validation, the version gate, the communicator-size cap and the rank exchange, but the resolved `comm->p2pMaxPeers` was never read: the NCCL consumer sits inside `ncclTopoComputeP2pChannels`, which RCCL rewrites, so the NCCL 2.30.4 sync landed the producer without the consumer. Both P2P per-peer channel heuristics, the `RCCL_SATURATE_P2P_NCHANNELS` tiling and the multi-node per-peer reduction, now divide by `maxP2pPeers` instead of the full rank count, so limiting the number of concurrent P2P peers raises the number of channels each of those peers receives. Library behavior is unchanged when the knob is left unset, where `maxP2pPeers` resolves to the communicator size. Note that rccl-tests `sendrecv_perf` sets `maxP2pPeers = 2` through the communicator config, so its per-peer channel count, and therefore its reported bandwidth, does change. Two `NCCL_ENV` log lines also named the variable `NCCL_MAX_P2P_PEERS`; the variable is, and always was, `NCCL_P2P_MAX_PEERS`.
* Fixed `NCCL_CHECK_MODE` having no effect. `commAlloc` reset `comm->checkMode` from the deprecated `NCCL_CHECK_POINTERS` after `NCCL_CHECK_MODE` had already been parsed, so `DEBUG_LOCAL` was only reachable through the deprecated variable and `DEBUG_GLOBAL`, which validates symmetric buffer registration across ranks, was unreachable entirely.
* `RCCL_UNROLL_FACTOR` is now rejected when the requested unroll factor's device functions were not compiled for the running architecture, instead of being accepted and then dispatching into an empty device function table. Unroll factor 32 is compiled for gfx1250 only, but a multi-arch build reported every unroll factor as available, so requesting it on another GPU crashed on the device. That value now fails communicator initialization with a warning naming the architecture, and the default selection falls back to the highest unroll factor actually compiled for the GPU rather than trusting the heuristic's choice. The WarpSpeed auto-tuner's preference for unroll factor 2 is subject to the same check, so it no longer replaces a validated unroll factor with one this build cannot dispatch. gfx1250 is unaffected and still defaults to 32.
* Fixed the per-unroll device function tables being misaligned in multi-arch builds. The LL128 `SendRecv` kernel was skipped for unrolls 8/16/32, so every function after `SendRecv` in those tables sat one index below the id the host had computed from the unroll-1 ordering, and the last entry of the host lookup table was dropped. `AlltoAllPivot`, `AlltoAllGda`, `AlltoAllvGda` and `AllGatherV` were affected on gfx1250.
* Fixed the AMD SMI fabric ABI guard rejecting the layout amd_smi 27.x introduced, which broke the RCCL build outright. The fabric payload union gained a second member, enlarging `amdsmi_fabric_info_t` without moving the v1 fields RCCL reads. RCCL now recognizes that layout, identifies the loaded runtime by how much of the probe buffer it writes, and falls back to the sysfs fabric backend on a 27.x runtime rather than reading a payload it does not model. Fabric topology on such a runtime therefore comes from sysfs, and RCCL warns once per process when it makes that switch.
* Fixed gfx1250 LL and LL128 comm-FIFO hangs on sibling DPX partitions. The FIFO store now uses system-scope b128 (`RCCL_LL_FIFO_SYS_SCOPE`) alongside the existing system-scope load, preventing hangs at slot reuse starting from the 9th collective operation.
* Fixed DDA fabric AllToAll validation race by staging send data into scratch with a host-launched `cudaMemcpyAsync` before the peer exchange kernel.
* Fixed DDA fabric barrier publication race causing sporadic validation errors by using release-acquire semantics on the prologue barrier.

### Known issues
* On gfx90a (MI210/MI250/MI250X) with ROCm 7.13 or later, per-launch scratch-memory reclaim in the runtime degrades RCCL performance. Set `HSA_NO_SCRATCH_RECLAIM=1` to restore performance.
* The improved AllGatherV support breaks the NCCL profiler support for ncclBroadcast operations, limiting visibility to API events. `NCCL_ALLGATHERV_ENABLE=0` can be used as a workaround until it is fixed in a future release.
* Multi-node multi-segment and Elastic Buffer symmetric-window registration is not yet enabled; NET and LSA+GIN multi-segment paths depend on runtime support for exporting contiguous DMA-BUF handles across all physical segments.
* Collectives that select the RCCL DDA path are not traced by the profiler plugins. `RCCL_DDA_ENABLE=0` can be used to route the collectives through the instrumented path while profiling.

## RCCL 2.30.4 for ROCm 10.0.0

### Added
* Added GPU-only multi-segment registration for symmetric memory windows, enabling contiguous VA ranges backed by multiple physical segments (single-node validated).
* Added Elastic Buffer support for symmetric windows spanning device and host/`HOST_NUMA` memory segments (`NCCL_ELASTIC_BUFFER_REGISTER`, `NCCL_SYM_REUSE_SYSMEM_HANDLES`). Single-node path validated; multi-node registration remains limited pending HIP/HSA multi-segment DMA-BUF export support.

### Resolved issues
* Retagged the RCCL-only `COLLTRACE` destroy-time log lines from `NCCL_INIT` to `NCCL_DESTROY` and documented the `DESTROY` `NCCL_DEBUG_SUBSYS` subsystem. The NCCL 2.30.3 sync added `NCCL_DESTROY` and retagged the shared comm-destroy/plugin-unload log lines, but missed these RCCL-specific lines since `COLLTRACE` has no upstream equivalent; they are now excluded from `NCCL_DEBUG=INFO` output by default, consistent with the other destroy-time lines.

### Known issues
* On gfx90a (MI210/MI250/MI250X) with ROCm 7.13 or later, per-launch scratch-memory reclaim in the runtime degrades RCCL performance. Set `HSA_NO_SCRATCH_RECLAIM=1` to restore performance.
* Multi-node multi-segment and Elastic Buffer symmetric-window registration is not yet enabled; NET and LSA+GIN multi-segment paths depend on runtime support for exporting contiguous DMA-BUF handles across all physical segments.

## RCCL 2.30.4 for ROCm 7.14.0

### Added
* Compatibility with NCCL 2.30.4.
* Compatibility with NCCL 2.29.7.
* Compatibility with NCCL 2.28.9.
* Added proxytrace profiler plugin and core proxy-diagnostics hooks (`RCCL_PROXYTRACE`).
* Added `ncclBarrierSession` LSA validation for barrier sessions.
* Added GPU-Initiated Networking (GIN) InfiniBand proxy backend for device-initiated collectives on RDMA-capable NICs. Select with `NCCL_GIN_TYPE=2` (proxy). Requires symmetric window registration and Linux kernel ≥ 6.8 for expected performance.
* Added symmetric-memory ReduceScatter kernel (`RailA2A_LsaLD`) on gfx942/gfx950.
* Added bias (accumulation) AllReduce on gfx1250 (MI450).
* Added scale-up Direct AllReduce (one-shot and two-shot) for single-node/XGMI topologies, using IPC-backed temp buffers without symmetric window registration. Improves single-node AllReduce performance for messages under ~64 MB.
* Added optimized scale-up ReduceScatter, AllGather, and AllToAll kernels.
* Added ROCProfiler-SDK coverage for `ncclCommGrow` and `ncclCommGetUniqueId`.
* P2P batching auto-enabled for gfx950 in combination with non-AINIC NICs.
* Display HIP/ROCm runtime versions in `NCCL_DEBUG` output.
* Detect ROCm version via core symlink for multi-architecture installs.
* Skip DDA IPC initialization for directMode and MNNVL topologies.
* Load versioned `libamd_smi` SONAME instead of an unversioned symlink.
* Added Pythonic API bindings under `bindings/nccl4py/` (RCCL fork of NVIDIA `nccl4py` v0.2.0). Provides Python access to RCCL collectives via Cython bindings, an on-disk `cuda.core` HIP shim for ROCm hosts without `cuda-bindings` / `cuda-core`, and RCCL-only collective wrappers (`ncclAllReduceWithBias`, `ncclAllToAllv`).
* Added RCCL examples to the repository.
* Added `RCCL host API` pull-in from NCCL 2.30.

### Changed
* Enabled WarpSpeed auto mode for grow communicators.
* Refactored AllGather algorithm selection; hierarchical AllGather now enabled by default for multi-node.
* Swapped legacy `net_ib` with the `net_ib` implementation from NCCL 2.29.
* Skip per-warp channel LDS copy when `warpComm` is disabled.
* Hardened proxy RPC setup against malformed peer input.
* The bootstrap AllGather now uses the bidirectional ring (N/2 steps) by default on the socket OOB path. `NCCL_BOOTSTRAP_BIDIR_ALLGATHER` now defaults to `1`; set it to `0` to fall back to the unidirectional ring. The net OOB path (`NCCL_OOB_NET_ENABLE`) and its bidirectional variant (`NCCL_BOOTSTRAP_BIDIR_NET`) remain off by default.
* `NCCL_PXN_C2C` is kept default-off (`0`); upstream NCCL defaults it to `1` since 2.28. The C2C PXN routing path is NVIDIA-specific and is not currently applicable on AMD hardware.

### Removed
* Removed NPKit profiling support (build option ``ENABLE_NPKIT``, headers, device and proxy instrumentation, install script flag ``--npkit-enable``, and related documentation and tooling). Use the profiler plugin API for profiling instead.
* Removed kernel COLLTRACE support, including the `COLLTRACE` build option, device-side collective trace buffers, debug kernel variants, and related install/CI wiring. The host latency profiler is unchanged.
* Removed legacy `ENABLE_PROFILING` device profiling support and the `PROFILE` build option. Use the profiler plugin API instead.

### Optimized
* Tuned symmetric memory kernels.
* Parallelized communicator destruction across child processes to reduce teardown latency.

### Resolved issues
* Fixed `ncclCommGrow` channel-count divergence causing incorrect collective routing.
* Fixed `ncclCommGrow` hang when growing to an 8-rank single-node communicator.
* Fixed symmetric LDS under-reservation in legacy (non-device-linker) builds.
* Fixed LL128 protocol correctness for gfx1250 (MI450).
* Fixed XGMI topology mapping for multi-system (NPS) nodes.
* Fixed gfx950 collective hang caused by a tuner race condition.
* Fixed `net_ib_cast`: gate CTS offload path on per-connection state.
* Fixed `net_ib`: avoid flagging a non-fatal Isend CTS no-match as a fatal error.
* Fixed acquire-tail polling for gfx950 P2P host staging.
* Fixed LDS overflow in device-linker builds.
* Fixed symmetric memory correctness issues.
* Fixed `ncclCommFree` to free symmetric window objects automatically (NCCL 2.29.7 defect).
* Fixed DDA IPC initialization skip on architectures that do not run DDA.
* Fixed static build (`BUILD_SHARED_LIBS=OFF`) failing with `install(EXPORT "rccl-targets" ...)` error when `fmt` is fetched via `FetchContent`. The `fmt-header-only` target is now scoped to the build interface and excluded from RCCL's exported usage requirements.
* Fixed proxy channel staging buffers ignoring the new GDR mode selection on HIP < 7.12 builds. The legacy `#else` branch in `sendProxyConnect` / `recvProxyConnect` now honors `resources->useDmaBuf`, so peermem-equipped hosts on older HIP no longer fall through to `hsa_amd_portable_export_dmabuf` when peermem was selected in `*ProxySetup`. Workaround for affected RCCL builds: `NCCL_DMABUF_ENABLE=0`.
* Fixed RCCL initialization failing (`Failed to find ROCm runtime library`) on runtime-only ROCm trees that ship no unversioned `libhsa-runtime64.so` developer symlink (e.g. TheRock multi-arch pip-wheel `/opt/rocm-less` deployments). RCCL no longer `dlopen`s the HSA runtime by name; instead it directly links `hsa-runtime64::hsa-runtime64` (already a hard transitive dependency via the HIP runtime) and binds `hsa_init`, `hsa_system_get_info`, `hsa_status_string`, and `hsa_amd_portable_export_dmabuf` to those symbols. The linker records `DT_NEEDED libhsa-runtime64.so.1` and resolves it through librccl's existing RPATH, removing the SONAME version-string fragility and load-scope (`RTLD_LOCAL`) issues. The `RCCL_ROCR_PATH` override is no longer needed and has been removed.

### Known issues
* On gfx90a (MI210/MI250/MI250X) with ROCm 7.13 or later, per-launch scratch-memory reclaim in the runtime degrades RCCL performance. Set `HSA_NO_SCRATCH_RECLAIM=1` to restore performance.
* Elastic-buffer support for GIN (multi-segment symmetric memory windows backed by a mix of device and CPU/`HOST_NUMA` memory, exposed through `NCCL_ELASTIC_BUFFER_REGISTER` and `NCCL_SYM_REUSE_SYSMEM_HANDLES`) was newly synced from upstream and compiles on ROCm, but is unverified on AMD hardware.
* The `librccl_device.bc` LLVM IR/bitcode artifact and its `nccl_device_wrapper.h` header (used to call RCCL device APIs without linking the full C++ library) are not currently included in official ROCm RCCL packages. To obtain them, rebuild RCCL from source with `-DEMIT_LLVM_IR=ON -DBITCODE_LIB_ARCH=<gfx target>`.

## RCCL 2.28.3 for ROCm 7.13

### Added
* Added CAST network transport (`ncclNetCast` / `net_ib_cast`) for AMD AINIC hardware.
* Added built-in CSV tuner for runtime algorithm/protocol/channel selection without rebuilds.
* Added multi-node hierarchical AllGather algorithm for MI350. Hierarchical AllGather is enabled by default for 8 or more nodes. The message size threshold is 64MB on 8 nodes and 128MB for more than 8 nodes. Set `RCCL_HIERARCHICAL_ALLGATHER=0` to disable.
* Initial support for symmetric memory kernels on gfx942 and gfx950.
* Added `RCCL_IB_SPLIT_DATA_THRESHOLD` to split payload across multiple QPs/NICs in `ncclIbMultiSend`.
* Round-robin single-QP payload and fifo-head-based QP selection in `ncclIbMultiSend`.
* Added User Buffer and Graph Registration (`NCCL_NVLS_ENABLE` / CUMEM) gated on Linux kernel version.
* Added runtime QP tracking with atomic counters in `net_ib` and `net_ib_cast`.
* Enable Copy Engine (CE) collectives support in RCCL.
* Added gfx1250 (MI450) GPU target support in RCCL and RCCL-Tests.
* Strix-Halo (gfx1151) tuning support.
* Add `amd-smi` wrapper functions for projected scale-up support, fabric capability dumping, and MNNVL fabric checks.
* Added `RCCL_IB_P2P_DISABLE_CTS` to disable CTS offload for P2P connections on AINIC. Defaults to 1 (disabled). When `RCCL_CTS_OFFLOAD_ENABLED=1` is explicitly set, it overrides this flag and forces CTS on all connections including P2P.
* Merged `RCCL_CTS_INLINE_DATA` into `RCCL_CTS_OFFLOAD_ENABLED`. CTS offload and CTS inline data are now controlled by a single tri-state variable: `-1` (default, auto-enable on AINIC), `0` (force disable), `1` (force enable for all connections).

### Changed
* Removed MSCCL and MSCCL++ collective integration; legacy `mscclLoadAlgo`, `mscclRunAlgo`, and `mscclUnloadAlgo` APIs remain as no-ops for link compatibility.
* Removed roc-obj tools and perl build dependency.
* Disable P2P batching by default on MI350.
* Disable AMD-SMI (`amdsmi_init`) by default due to a concurrency issue in `amdsmi_init`; enable explicitly for ROCm 7.0 and above when the issue is addressed.
* `RCCL_ENABLE_CONTEXT_TRACKING` replaced by `NCCL_LAUNCH_ORDER_IMPLICIT` for controlling launch-order tracking.
* Moved tuning log messages from `NCCL_INIT` to the `NCCL_TUNING` debug subsystem.
* Gate multi-node Direct AllGather on PXN enablement.
* Use 256 threads per block on gfx950 (increased from 512).
* Set algorithm to Ring for Navi4x (gfx1100/gfx1101) AllReduce.
* Proxy busy-spin loop replaced with architecture-specific pause instruction on GDA-eligible topologies.
* RCCL adds a NCCL CMake alias shim layer for CMake-based build compatibility.
* CTS offload is now controlled per-connection rather than globally, allowing P2P connections to fall back to standard RDMA writes while non-P2P traffic continues to use CTS.

### Resolved issues
* Fixed `netOverride` being skipped when rail-optimized trees are enabled (restores desired NIC mapping for targeted 4-NIC systems).
* Fixed RCCL Inspector plugin teardown segfault/hang and collective-count correctness.
* Fixed `ncclGroupSimulateEnd` planner state leak and resource cleanup.
* Fixed validation errors with `all_reduce_bias` kernel on gfx950.
* WarpSpeed now errors out with a warning when the requested channel count exceeds the maximum supported.
* Fixed `--generate-sym-kernels` option when used with the default `--device-linker`.
* Fixed `CUCHECK` and `CUCHECKGOTO` macros to clear the HIP error state before returning.
* Fixed `amd-smi`/`rocm-smi` enum mismatch.
* Fixed CTS-offload corner cases in `net_ib_rocm` and `net_ib_cast` (including mutual dependency enforcement with NIC fusion).
* Fixed IPC registration incorrect `#ifdef` guard that disabled registration.
* Fixed symmetric kernels validation errors on gfx942 and gfx950.

### Known issues
* On gfx90a (MI210/MI250/MI250X) with ROCm 7.13 or later, per-launch scratch-memory reclaim in the runtime degrades RCCL performance. Set `HSA_NO_SCRATCH_RECLAIM=1` to restore performance.

## RCCL 2.28.3 for ROCm 7.12

### Added
* Added gfx1151 (Strix-Halo) GPU target support.
* Added AMD AINIC support within the RCCL default internal network plugin.
* Added `RCCL_P2P_SHIFT_SIZE` environment variable for advanced tuning of P2P channel and part mapping.
* Added Direct Reduce Scatter implementation for improved multi-node performance.
* Added WarpSpeed support for single-node AllGather and ReduceScatter.
* Added virtual device enablement support (minimal changes for virtual GPU topology).
* Added Navi4 (gfx1100) LL protocol enablement and tuning.
* Added add-smi wrapper for firmware version queries (switched from rocm-smi to amd-smi).

### Changed
* Changed GPU Direct RDMA mode selection logic to prefer peermem over DMAbuf by default. `NCCL_DMABUF_ENABLE` now defaults to 1 (previously 0). When both peermem and DMAbuf are available, RCCL will use peermem. If peermem is unavailable, RCCL will automatically fall back to DMAbuf (if available and enabled). Setting `RCCL_FORCE_ENABLE_DMABUF=1` forces DMAbuf usage exclusively, skipping peermem even if available, and disables GPU Direct RDMA if DMAbuf is unavailable.
* Remove P2P batching node-count cap; P2P batching now applies for all node counts (previously capped at 32 nodes).
* Halved default CU usage for gfx950 single-node all-reduce for better resource efficiency.
* Set default maximum channels to 48 for gfx950 multi-node collectives.
* Set default maximum channels to 48 for MI350 multi-node collectives.
* WarpSpeed auto-mode handling improved; WarpSpeed enabled for MI350 single-node.
* `NCCL_LAUNCH_ORDER_IMPLICIT` replaces `RCCL_ENABLE_CONTEXT_TRACKING` for controlling implicit launch ordering.
* Disable Direct Reduce Scatter automatically when PXN is disabled.
* Tuning: constant values used for CorrectionFactor tables for improved consistency.
* DMABUF disabled configurations now correctly respected in `rocm_net_ib`.

### Resolved issues
* Fixed shutdown ordering race condition and use-after-free crash in proxy cleanup.
* Fixed DMABUF support check failure (SWDEV-579889 / ROCM-2855).
* Fixed `qpIndex` selection in `ncclIbIrecv` for AINIC mode.
* Fixed per-device UD map indexing for NIC fusion configurations.
* Fixed potential segfaults from `malloc` failure paths.
* Fixed bfloat16 reduce kernel bug for ROCm >= 6.0.
* Fixed memory leak in `ncclCommInitRankFunc`.
* Fixed memory leaks (ROCM-1721, ROCM-1722).

### Known issues
* The upstream one-sided RMA subsystem (`src/rma`) was newly synced and uses RCCL's direct-HIP batch memory-operation path (`hipStreamBatchMemOp`, in place of the upstream CUDA `ncclCuStreamBatchMemOp` driver wrapper which is not built on ROCm). It is unverified at scale on ROCm.
* The upstream Copy-Engine (CE) collective redesign (device-side sequence-number buffer driven by `cuStreamWriteValue32`/`cudaMemcpyAsync`) is not adopted. RCCL retains its existing self-consistent HIP Copy-Engine implementation, which is structurally incompatible with the new upstream path.
* The Copy-Engine profiler path (`ncclProfiler_v6`) is not enabled; RCCL remains on `ncclProfiler_v5`. The profiler plugin needs to be verified on ROCm.
* GIN GDAKI host support now uses the shared InfiniBand context (`ibv_context`/`ibv_pd`) rather than opening its own device. The GDAKI path is DOCA/Mellanox-specific and is unverified on AMD NICs.
* The RCCL InfiniBand GIN proxy backend was ported to the reworked NCCL 2.30.3 `ncclGin_v13_t` interface (opaque per-communicator context with mandatory `createContext`/`destroyContext`), but does not implement GIN GET or FLUSH (`iget`/`iflush` are left unset); the GIN host proxy reports an unsupported-op error if a device kernel requests one.
* Elastic-buffer support for GIN (multi-segment symmetric memory windows backed by a mix of device and CPU/`HOST_NUMA` memory, exposed through `NCCL_ELASTIC_BUFFER_REGISTER` and `NCCL_SYM_REUSE_SYSMEM_HANDLES`) was newly synced from upstream and compiles on ROCm, but is unverified on AMD hardware.

## RCCL 2.28.3 for ROCm 7.11

### Known issues
* AllToAllv and AllToAll for a single GPU is hanging.
* AllGather regression for small message sizes (less than 1 MB) due to the Direct algorithm.
* ROCTx feature needs to be verified.
* Profiler plugin needs to be verified.

### Added
* Compatibility with NCCL 2.28.3.
* Added `ncclAllReduceWithBias` API for fused all-reduce with elementwise accumulation-bias operations.
* Added collective latency profiler tool (`--latency-profiler` in `install.sh`) for per-collective timing analysis.
* Added dynamic pipelining for reduction collectives via the Simple protocol to improve single-node performance.
* Added `unroll=2` device-code variant for gfx950 multi-node collectives.
* Enable LL128 protocol for gfx942 with 4-NIC configurations using a unified tuning table.
* Added reduce/broadcast algorithm and protocol selection tuning table for multi-node gfx940.
* Pass `NET_OPTIONAL_RECV_COMPLETION` hint to the network plugin to enable potential network-side optimizations.
* Expose symbols for RCCL algorithm, protocol, and channels selection functions (`rcclOverrideAlgorithm`, `rcclOverrideProtocol`).
* Added rail-optimized tree topology support for MI3XX nodes with 4 NICs.
* Added single-node AllGather and ReduceScatter performance optimizations.
* Enable GDRCopy option for gfx950.
* Enable single-node one-slice optimization for gfx950 and MI300A.
* Added environment variable to cap the number of QPs created for send/recv collectives.
* Added support for additional paths when loading the RCCL DMABUF kernel configuration file.
* Added `ncclCommDump` API for communicator state inspection.
* Added rocSHMEM GDA alltoall integration (GDA-accelerated alltoall via rocSHMEM).

### Changed
* PIX and PXB are now treated as equivalent GDR distances for more consistent topology detection.
* Optimized AllToAll for 64 or more GPUs on gfx942.
* Optimize `threadfence` for the LL64 protocol on the sender side.
* Disable `__threadfence` on the sender side of the Simple protocol when it is not needed for correctness.
* Use rocm-smi API instead of CLI invocation for firmware version querying.
* Adjusted gfx950 thread-block size to improve LL64 and Simple protocol performance for AllReduce, AllGather, and ReduceScatter.
* `__threadfence` bypass on the multinode gfx950 sender side is now the default.
* Updated multi-node LL/LL128 tuning for gfx950 to improve large-message bandwidth.
* Disabled graph mode memory registration and user buffer registration as unsupported features on current hardware.
* Updated Direct AllGather threshold for single-node and multi-node cases.
* Experimental support for traffic shaping using warp specialization (also known as WarpSpeed) is now available for the Ring algorithm.
* Enabling WarpSpeed in auto mode using RCCL_WARP_SPEED_AUTO optimizes performance and reduces the CU count by 50% on a single node for AllReduce, AllGather from 64MB, and ReduceScatter from 256MB.
* The following configuration knobs control WarpSpeed behavior for debugging purposes: `RCCL_WARP_SPEED_ENABLE`, `RCCL_UNROLL_FACTOR`, `RCCL_WARP_SPEED_CU_COUNT`, and `RCCL_THREADS_PER_BLOCK`. Note that the effective unroll factor is calculated as 2 raised to the value of `RCCL_UNROLL_FACTOR`.

### Resolved issues
* Fixed missing memory fence in the LL protocol for gfx950, which caused collective hangs.
* Fixed segmentation fault in the external profiler plugin on communicator teardown.
* Fixed LL128 protocol selection to respect the user's explicit protocol override setting.
* Fixed `rcclNetP2pPolicy` returning incorrect policy for multi-NIC configurations.
* Fixed missing proxy-counter updates in the proxy loop leading to stalled counters.
* Fixed P2P batching hang when using batch operations.
* Fixed P2P self-copy for batched operations to prevent hangs when communicator size exceeds 32 nodes.
* Fixed WarpSpeed auto mode selection bug.

## RCCL 2.27.7 for ROCm 7.2.0

### Changed
* RCCL error messages have been made more verbose in several cases. RCCL now prints out fatal error messages by default. Fatal error messages can be suppressed by setting `NCCL_DEBUG=NONE`.
* Disabled `reduceCopyPacks` pipelining for `gfx950`.

### Known issues
* AllToAllv/AlltoAll for single GPU is hanging.

## RCCL 2.27.7 for ROCm 7.1.1

### Changed
* Enabling P2P batching with `RCCL_P2P_BATCH_ENABLE=1` is only applicable up to 32 nodes.

### Resolved issues

* Fixed crash when using the librccl-profiler plugin with the all-to-all collective after the 2.27 update.

## RCCL 2.27.7 for ROCm 7.1.0

### Added
* Added `RCCL_IB_QPS_PER_P2P` to set the number of QPs per connection for P2P operations. When set (≥1), P2P operations (Send/Recv) use `RCCL_IB_QPS_PER_P2P`, while other collective operations continue to use `NCCL_IB_QPS_PER_CONNECTION`. When not set, `NCCL_IB_QPS_PER_CONNECTION` applies to all operations.
* Added `RCCL_FORCE_ENABLE_DMABUF` as a debugging feature if the user wants to explicitly enable DMABUF and forego system/kernel checks.
* Added `RCCL_P2P_BATCH_THRESHOLD` to set the message size limit for batching P2P operations. This mainly affects small message performance for alltoall at a large scale but also applies to alltoallv.
* Added `RCCL_P2P_BATCH_ENABLE` to enable batching P2P operations to receive performance gains for smaller messages up to 4MB for alltoall when the workload requires it. This is to avoid performance dips for larger messages.
* Added `RCCL_CHANNEL_TUNING_ENABLE` to enable channel tuning that overrides RCCL's internal adjustments based on threadThreshold.


### Changed

* The MSCCL++ feature is now disabled by default. The `--disable-mscclpp` build flag is replaced with `--enable-mscclpp` in the `rccl/install.sh` script.
* Compatibility with NCCL 2.27.7.

### Optimized
* Enabled and optimized batched P2P operations to improve small message performance for AllToAll and AllGather.
* Optimized channel count selection to improve efficiency for small to medium message sizes in ReduceScatter.
* Changed code inlining to improve latency for small message sizes for AllReduce, AllGather, and ReduceScatter.

### Known issues
* Symmetric memory kernels are currently disabled due to ongoing CUMEM enablement work.
* When running this version of RCCL using ROCm versions earlier than 6.4.0, the user must set the environment flag `HSA_NO_SCRATCH_RECLAIM=1`.

## RCCL 2.26.6 for ROCm 7.0.0

### Resolved issues

* Resolved an issue when using more than 64 channels when multiple collectives are used in the same `ncclGroup()` call.
* Fixed unit test failures in tests ending with `ManagedMem` and `ManagedMemGraph` suffixes.
* Suboptimal algorithmic switching point for AllReduce on MI300x.
* Fixed the known issue "When splitting a communicator using `ncclCommSplit` in some GPU configurations, MSCCL initialization can cause a segmentation fault." with a design change to use `comm` instead of `rank` for `mscclStatus`. The Global map for `comm` to `mscclStatus` is still not thread safe but should be explicitly handled by mutexes for read writes. This is tested for correctness, but there is a plan to use a thread-safe map data structure in upcoming changes.
* Fixed broken functionality within the LL protocol on gfx950 by disabling inlining of LLGenericOp kernels.

### Added

* Added new GPU target `gfx950`.
* Added support for `unroll=1` in device-code generation to improve performance,
* Set a default of 112 channels for a single node with `8 * gfx950`,
* Enabled LL128 protocol on `gfx950`.
* Added MSCCL support for AllGather multinode gfx942/gfx950 (i.e., 16 and 32 GPUs). To enable, set the environment variable `RCCL_MSCCL_FORCE_ENABLE=1`. Max message size for MSCCL AllGather usage is `12292 * sizeof(datatype) * nGPUs`.
* Thread thresholds for LL/LL128 are selected in Tuning Models for the MI300X. This impacts the number of channels used for AG and RS. Channel tuning model is bypassed if `NCCL_THREAD_THRESHOLDS`, `NCCL_MIN_NCHANNELS', or 'NCCL_MAX_NCHANNELS` are set.
* Multi-node tuning for AllGather, AllReduce, and ReduceScatter that leverages LL/LL64/LL128 protocol to use nontemporal vector load/store for tunable message size ranges.
* LL/LL128 usage ranges for AR, AG, and RS are part of the tuning models, which enable architecture-specific tuning in conjunction with the existing Rome Models scheme in RCCL.
* Two new APIs are exposed as part of an initiative to separate RCCL code. These APIs are `rcclGetAlgoInfo` and `rcclFuncMaxSendRecvCount`. However, user-level invocation requires that RCCL be built with `RCCL_EXPOSE_STATIC` enabled.
* Enabled double-buffering in `reduceCopyPacks` to trigger pipelining, especially to overlap `bf16` arithmetic and bridge the gap between `fp32` performance and `bf16` for both `gfx942` and `gfx950`. Pipelining has been made tunable via `rcclSetPipelining`, similar to algorithms/protocols so that regression is avoided in certain message sizes.
* Added a direct allgather algorithm. This is enabled by default for multi-node if there are 16 nodes or fewer. The message size threshold is 4MB.
* Added `RCCL_OVERRIDE_PROTO` and `RCCL_OVERRIDE_ALGO` to allow direct replacement of protocol and algorithm choices. Unlike `NCCL_PROTO` and `NCCL_ALGO`, which re-run the model across enabled combinations and may not guarantee the intended override, these new options enforce the specified selections explicitly.

### Changed

* Compatibility with NCCL 2.23.4.
* Compatibility with NCCL 2.24.3.
* Compatibility with NCCL 2.25.1.
* Compatibility with NCCL 2.26.6.

### Optimized
* Improved the performance of the `FP8` Sum operation by upcasting to `FP16`.

### Known issues
* When running this version of RCCL using ROCm versions earlier than 6.4.0, the user must set the environment flag `HSA_NO_SCRATCH_RECLAIM=1`.

## RCCL 2.22.3 for ROCm 6.4.2

### Added

* Added support for the LL128 protocol on gfx942.

## RCCL 2.22.3 for ROCm 6.4.1

### Resolved issues

* Fixed the accuracy issue for MSCCLPP `allreduce7` kernel in graph mode.
* Fixed IntraNet performance.
* Fixed an issue where, in rare circumstances, the application could stop responding due to a proxy thread synchronization issue.

### Known issues

* When splitting a communicator using `ncclCommSplit` in some GPU configurations, MSCCL initialization can cause a segmentation fault.
  The recommended workaround is to disable MSCCL with `export RCCL_MSCCL_ENABLE=0`.
* Within the RCCL-UnitTests test suite, failures occur in tests ending with the `ManagedMem` and `ManagedMemGraph` suffixes. These failures only affect the test results and do not affect the RCCL component itself. This issue will be resolved in the next major release.

## RCCL 2.22.3 for ROCm 6.4.0

### Added

* `RCCL_SOCKET_REUSEADDR` and `RCCL_SOCKET_LINGER` environment parameters.
* Setting `NCCL_DEBUG=TRACE NCCL_DEBUG_SUBSYS=VERBS` will generate traces for fifo and data `ibv_post_sends`.
* Added `--log-trace` flag to enable traces through the install.sh script (e.g. `./install.sh --log-trace`).

### Changed

* Compatibility with NCCL 2.22.3
* Added support for the rail-optimized tree algorithm for the MI300 series. This feature requires the use of all eight GPUs within
  each node. It limits NIC traffic to use only GPUs of the same index across nodes and should not impact performance
  on non-rail-optimized network topologies. The original method of building trees can be enabled by setting the
  environment variable `RCCL_DISABLE_RAIL_TREES=1`.
* Additional debug information about how the trees are built can be logged to the GRAPH logging subsys by setting
  `RCCL_OUTPUT_TREES=1`.
* Added documentation about the NPS4 and CPX partition modes performance benefits on the MI300X.

## RCCL 2.21.5 for ROCm 6.3.1

### Added

### Changed

* Enhanced user documentation

### Resolved issues

* Corrected user help strings in `install.sh`

## RCCL 2.21.5 for ROCm 6.3.0

### Added

* MSCCL++ integration for AllReduce and AllGather on gfx942
* Performance collection to rccl_replayer
* Tuner Plugin example for MI300
* Tuning table for large number of nodes
* Support for amdclang++
* Allow NIC ID remapping using `NCCL_RINGS_REMAP` environment variable

### Changed

* Compatibility with NCCL 2.21.5
* Increased channel count for MI300X multi-node
* Enabled MSCCL for single-process multi-threaded contexts
* Enabled gfx12
* Enabled CPX mode for MI300X
* Enabled tracing with rocprof
* Improved version reporting
* Enabled GDRDMA for Linux kernel 6.4.0+

### Resolved issues

* Fixed model matching with PXN enable

## RCCL 2.20.5 for ROCm 6.2.1
### Fixed
- GDR support flag now set with DMABUF
### Known issues
- On systems running Linux kernel 6.8.0, such as Ubuntu 24.04, Direct Memory Access (DMA) transfers between the GPU and NIC are disabled and impacts multi-node RCCL performance.
  - This issue was reproduced with RCCL 2.20.5 (ROCm 6.2.0 and 6.2.1) on systems with Broadcom Thor-2 NICs and affects other systems with RoCE networks using Linux 6.8.0 or newer.
  - Older RCCL versions are also impacted.
  - This issue will be addressed in a future ROCm release.

## RCCL 2.20.5 for ROCm 6.2.0
### Changed
- Compatibility with NCCL 2.20.5
- Compatibility with NCCL 2.19.4
- Performance tuning for some collective operations on MI300
- Enabled NVTX code in RCCL
- Replaced rccl_bfloat16 with hip_bfloat16
- NPKit updates:
  - Removed warm-up iteration removal by default, need to opt in now
  - Doubled the size of buffers to accommodate for more channels
- Modified rings to be rail-optimized topology friendly
- Replaced ROCmSoftwarePlatform links with ROCm links
### Added
- Support for fp8 and rccl_bfloat8
- Support for using HIP contiguous memory
- Implemented ROC-TX for host-side profiling
- Enabled static build
- Added new rome model
- Added fp16 and fp8 cases to unit tests
- New unit test for main kernel stack size
- New -n option for topo_expl to override # of nodes
- Improved debug messages of memory allocations
### Fixed
- Bug when configuring RCCL for only LL128 protocol
- Scratch memory allocation after API change for MSCCL

## RCCL 2.18.6 for ROCm 6.1.0
### Changed
- Compatibility with NCCL 2.18.6

## RCCL 2.18.3 for ROCm 6.0.0
### Changed
- Compatibility with NCCL 2.18.3

## RCCL 2.17.1-1 for ROCm 5.7.0
### Changed
- Compatibility with NCCL 2.17.1-1
- Performance tuning for some collective operations
### Added
- Minor improvements to MSCCL codepath
- NCCL_NCHANNELS_PER_PEER support
- Improved compilation performance
- Support for gfx94x
### Fixed
- Potential race-condition during ncclSocketClose()

## RCCL 2.16.2 for ROCm 5.6.0
### Changed
- Compatibility with NCCL 2.16.2
### Fixed
- Remove workaround and use indirect function call

## RCCL 2.15.5 for ROCm 5.5.0
### Changed
- Compatibility with NCCL 2.15.5
- Unit test executable renamed to rccl-UnitTests
### Added
- HW-topology aware binary tree implementation
- Experimental support for MSCCL
- New unit tests for hipGraph support
- NPKit integration
### Fixed
- rocm-smi ID conversion
- Support for HIP_VISIBLE_DEVICES for unit tests
- Support for p2p transfers to non (HIP) visible devices
### Removed
- Removed TransferBench from tools.  Exists in standalone repo: https://github.com/ROCm/TransferBench

## RCCL-2.13.4 for ROCm 5.4.0
### Changed
- Compatibility with NCCL 2.13.4
- Improvements to RCCL when running with hipGraphs
- RCCL_ENABLE_HIPGRAPH environment variable is no longer necessary to enable hipGraph support
- Minor latency improvements
### Fixed
- Resolved potential memory access error due to asynchronous memset

## RCCL-2.12.10 for ROCm 5.3.0
### Changed
- Improvements to LL128 algorithms
### Added
- Adding initial hipGraph support via opt-in environment variable RCCL_ENABLE_HIPGRAPH
- Integrating with NPKit (https://github.com/microsoft/NPKit) profiling code

## RCCL-2.12.10 for ROCm 5.2.3
### Added
- Compatibility with NCCL 2.12.10
- Packages for test and benchmark executables on all supported OSes using CPack.
- Adding custom signal handler - opt-in with RCCL_ENABLE_SIGNALHANDLER=1
  - Additional details provided if Binary File Descriptor library (BFD) is pre-installed
- Adding support for reusing ports in NET/IB channels
  - Opt-in with NCCL_IB_SOCK_CLIENT_PORT_REUSE=1 and NCCL_IB_SOCK_SERVER_PORT_REUSE=1
  - When "Call to bind failed : Address already in use" error happens in large-scale AlltoAll
    (e.g., >=64 MI200 nodes), users are suggested to opt-in either one or both of the options
    to resolve the massive port usage issue
  - Avoid using NCCL_IB_SOCK_SERVER_PORT_REUSE when NCCL_NCHANNELS_PER_NET_PEER is tuned >1
### Removed
- Removed experimental clique-based kernels

## RCCL-2.11.4 for ROCm 5.2.0
### Changed
- Unit testing framework rework
- Minor bug fixes
### Known issues
- Managed memory is not currently supported for clique-based kernels

## RCCL-2.11.4 for ROCm 5.1.0
### Added
- Compatibility with NCCL 2.11.4
### Known issues
- Managed memory is not currently supported for clique-based kernels

## RCCL-2.10.3 for ROCm 5.0.0
### Added
- Compatibility with NCCL 2.10.3
### Known issues
- Managed memory is not currently supported for clique-based kernels

## RCCL-2.9.9 for ROCm 4.5.0
### Changed
- Packaging split into a runtime package called rccl and a development package called rccl-devel. The development package depends on runtime. The runtime package suggests the development package for all supported OSes except CentOS 7 to aid in the transition. The suggests feature in packaging is introduced as a deprecated feature and will be removed in a future rocm release.
### Added
- Compatibility with NCCL 2.9.9
### Known issues
- Managed memory is not currently supported for clique-based kernels

## [RCCL-2.8.4 for ROCm 4.3.0]
### Added
- Ability to select the number of channels to use for clique-based all reduce (RCCL_CLIQUE_ALLREDUCE_NCHANNELS).  This can be adjusted to tune for performance when computation kernels are being executed in parallel.
### Optimizations
- Additional tuning for clique-based kernel AllReduce performance (still requires opt in with RCCL_ENABLE_CLIQUE=1)
- Modification of default values for number of channels / byte limits for clique-based all reduce based on device architecture
### Changed
- Replaced RCCL_FORCE_ENABLE_CLIQUE to RCCL_CLIQUE_IGNORE_TOPO
- Clique-based kernels can now be enabled on topologies where all active GPUs are XGMI-connected
- Topologies not normally supported by clique-based kernels require RCCL_CLIQUE_IGNORE_TOPO=1
### Fixed
- Install script '-r' flag invoked alone no longer incorrectly deletes any existing builds.
### Known issues
- Managed memory is not currently supported for clique-based kernels

## [RCCL-2.8.4 for ROCm 4.2.0]
### Added
- Compatibility with NCCL 2.8.4

### Optimizations
- Additional tuning for clique-based kernels
- Enabling GPU direct RDMA read from GPU
- Fixing potential memory leak issue when re-creating multiple communicators within same process
- Improved topology detection
### Known issues
- None

## [RCCL-2.7.8 for ROCm 4.1.0]
### Added
- Experimental support for clique-based kernels (opt in with RCCL_ENABLE_CLIQUE=1)
- Clique-based kernels may offer better performance for smaller input sizes
- Clique-based kernels are currently only enabled for AllReduce under a certain byte limit (controlled via RCCL_CLIQUE_ALLREDUCE_BYTE_LIMIT)
### Optimizations
- Performance improvements for Rome-based systems
### Known issues
- Clique-based kernels are currently experimental and have not been fully tested on all topologies.  By default, clique-based kernels are disabled if the detected topology is not supported (override with RCCL_FORCE_ENABLE_CLIQUE)
- Clique-based kernels may hang if there are differences between environment variables set across ranks.
- Clique-based kernels may fail if the input / output device pointers are not the base device pointers returned by hipMalloc.


## [RCCL-2.7.8 for ROCm 3.9.0]
### Added
- Adding support for alltoallv RCCL kernel
### Optimizations
- Modifications to topology based on XGMI links
### Known issues
- None

## [RCCL-2.7.6 for ROCm 3.8.0]
### Added
- Support for static library builds
### Known issues
- None

## [RCCL-2.7.6 for ROCm 3.7.0]
### Added
- Updated to RCCL API version of 2.7.6
- Added gather, scatter and all-to-all collectives

## [RCCL-2.7.0 for ROCm 3.6.0]
### Added
- Updated to RCCL API version of 2.6.4

## [RCCL-2.7.0 for ROCm 3.5.0]
### Added
- Compatibility with NCCL 2.6
- Network interface improvements with API v3
### Optimizations
- Fixing issues and built time improvements for hip-clang
- Network topology detection
- Improved CPU type detection
- Infiniband adaptive routing support
### Changed
- Switched to hip-clang as default compiler
### Deprecated
- Deprecated hcc build
