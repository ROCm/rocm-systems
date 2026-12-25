# Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
# Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
#
# RCCL Source Directory CMakeLists.txt
# This file handles source collection, hipification, and library creation
#==================================================================================================

# When RCCL is included as a subproject (e.g. rocm-systems), CMAKE_SOURCE_DIR points to the
# super-repo root. Use PROJECT_SOURCE_DIR for RCCL-relative paths.
set(RCCL_SOURCE_DIR "${PROJECT_SOURCE_DIR}")

# net_ib_cast: populate NET_IB_CAST_SOURCES and NET_IB_CAST_INCLUDE_DIRS
add_subdirectory(transport/net_ib_cast)
# net_ib_multiseg: populate NET_IB_MULTISEG_SOURCES
add_subdirectory(transport/net_ib_multiseg)

# devcomm: populate DEVCOMM_SOURCES and DEVCOMM_INCLUDE_DIRS
add_subdirectory(devcomm)

# Collect list of all source files
#==================================================================================================
# E.g: find src -type f \( -name "*.cc" -o -name "*.h" -o -name "*.hpp" \) | sort
set(SRC_FILES
  allocator.cc
  bootstrap.cc
  ce_coll.cc
  cft_dev_runtime.cc
  channel.cc
  collectives.cc
  commDump.cc
  config/algorithm_parser.cc
  config/algorithm_registry.cc
  config/collconfig.cc
  algorithms/dda/all_gather/dda_all_gather_fabric.cu
  algorithms/dda/all_gather/dda_all_gather_fabric_hier.cu
  algorithms/dda/all_gather/dda_all_gather_fabric_ll.cu
  algorithms/dda/all_gather/dda_all_gather_fabric_ll128.cu
  algorithms/dda/all_gather/dda_all_gather_ipc.cu
  algorithms/dda/all_reduce/dda_all_reduce_fabric.cu
  algorithms/dda/all_reduce/dda_all_reduce_fabric_ll.cu
  algorithms/dda/all_reduce/dda_all_reduce_ipc.cu
  algorithms/dda/alltoall/dda_alltoall_fabric.cu
  algorithms/dda/alltoall/dda_alltoall_fabric_ll.cu
  algorithms/dda/alltoall/dda_alltoall_fabric_ll128.cu
  algorithms/dda/alltoall/dda_alltoall_ipc.cu
  algorithms/dda/broadcast/dda_broadcast_ipc.cu
  algorithms/dda/broadcast/dda_broadcast_fabric_ll.cu
  algorithms/dda/broadcast/dda_broadcast_fabric_ll128.cu
  algorithms/dda/reduce_scatter/dda_reduce_scatter_fabric.cu
  algorithms/dda/reduce_scatter/dda_reduce_scatter_fabric_ll.cu
  algorithms/dda/reduce_scatter/dda_reduce_scatter_fabric_ll128.cu
  algorithms/dda/reduce_scatter/dda_reduce_scatter_ipc.cu
  algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.cu
  debug.cc
  dev_runtime.cc
  dev_runtime_internal.h
  dev_runtime_segments.cc
  device/all_gather.h
  device/all_gather_v.h
  device/all_reduce.h
  device/alltoall_gda.h
  device/alltoall_pivot.h
  device/alltoallv_gda.h
  device/broadcast.h
  device/ce_reduce.cc
  device/common.cu
  device/common.h
  device/common_kernel.h
  device/hierarchical_shuffle.h
  device/kernel_profiler.cuh
  device/network/unpack/unpack.h
  device/network/unpack/unpack_defs.h
  device/ll128Layout.h
  device/onerank.cu
  device/op128.h
  device/primitives.h
  device/prims_ll.h
  device/prims_ll128.h
  device/prims_simple.h
  device/rccl_metadata.h
  device/reduce.h
  device/reduce_kernel.h
  device/reduce_scatter.h
  device/sendrecv.h
  device/symmetric/all_gather.cuh
  device/symmetric/all_gather_gin.cuh
  device/symmetric/all_reduce.cuh
  device/symmetric/alltoall_LL.cuh
  device/symmetric/data_ops.cuh
  device/symmetric/gin_scratch.h
  device/symmetric/gin_scratch__funcs.h
  device/symmetric/gin_scratch__types.h
  device/symmetric/hier.cuh
  device/symmetric/kernel.cuh
  device/symmetric/reduce_scatter.cuh
  device/symmetric/reduce_scatter_gin.cuh
  device/symmetric/symk.cuh
  device/tdm/asyncCopy.h
  device/tdm/cachePolicy.h
  device/tdm/ll128Tdm.h
  device/tdm/syncPolicy.h
  device/tdm/tdmCopy.h
  device/tdm/tdmReduce.h
  device/uniform.h
  device/general/all_gather.cuh
  device/general/all_reduce.cuh
  device/general/broadcast.cuh
  device/general/flow_reduce.cuh
  device/general/genk.cuh
  device/general/kernel.cuh
  device/general/reduce.cuh
  device/general/reduce_scatter.cuh
  device/work.cuh
  algorithms/dda/device/device_buffer.cc
  diagnostics.cc
  diagnostics.h
  diagnostics/device/p2p.cu
  diagnostics/p2p.cc
  diagnostics/p2p.h
  diagnostics/ib_write_bw.cc
  diagnostics/ib_write_bw.h
  enqueue/enqueue.cc
  enqueue/mgmt_task_enq.cc
  enqueue/task_prep/task_classify.cc
  enqueue/task_prep/task_posttuning.cc
  enqueue/task_prep/task_prep.cc
  enqueue/task_prep/task_pretuning.cc
  enqueue/task_sched/allgatherv_sched.cc
  enqueue/task_sched/ce_sched.cc
  enqueue/task_sched/legacy_sched.cc
  enqueue/task_sched/p2p_sched.cc
  enqueue/task_sched/rma_sched.cc
  enqueue/task_sched/sym_sched.cc
  enqueue/task_sched/task_sched.cc
  algorithms/dda/fabric/fabric_gpu_barrier.cu
  algorithms/dda/fabric/fabric_init.cu
  algorithms/dda/fabric/fabric_mem_handler.cc
  gin/gin_anvil_reach.cc
  gin/gin_host.cc
  gin/gin_host_proxy.cc
  gin/proxy_gpucontext/gpucontext.cc
  gin/proxy_gpucontext/gpucontext.h
  gin/proxy_gpucontext/gpucontext_v1.cc
  gin/proxy_gpucontext/gpucontext_v1.h
  gin/proxy_gpucontext/gpucontext_v2.cc
  gin/proxy_gpucontext/gpucontext_v2.h
  graph/connect.cc
  graph/rccl_graph_gen.cc
  graph/paths.cc
  graph/rings.cc
  graph/rings.h
  graph/rome_models.cc
  graph/rome_models.h
  graph/rome_topo_consensus.cc
  graph/rome_topo_consensus.h
  graph/search.cc
  graph/topo.cc
  graph/topo.h
  graph/trees.cc
  graph/tuning.cc
  graph/xml.cc
  graph/xml.h
  genk_runtime.cc
  group.cc
  hier_host.cc
  include/BfdBacktrace.hpp
  algorithms/dda/device/CollCommon.h
  algorithms/dda/device/CollCommon_ll128.h
  algorithms/dda/device/dda_kernel_params.h
  algorithms/dda/all_gather/all_gather_dda.h
  algorithms/dda/all_gather/all_gather_dda_fabric.h
  algorithms/dda/all_gather/all_gather_dda_fabric_hier.h
  algorithms/dda/all_gather/all_gather_dda_fabric_ll.h
  algorithms/dda/all_gather/all_gather_dda_fabric_ll128.h
  algorithms/dda/all_reduce/all_reduce_dda.h
  algorithms/dda/all_reduce/all_reduce_dda_fabric.h
  algorithms/dda/all_reduce/all_reduce_dda_ll.h
  algorithms/dda/all_reduce/all_reduce_dda_ll128.h
  algorithms/dda/all_reduce/all_reduce_dda_ll128_twoshot.h
  algorithms/dda/all_reduce/all_reduce_dda_ll128_peerpar.h
  algorithms/dda/all_reduce/all_reduce_dda_ll_spread.h
  algorithms/dda/all_reduce/all_reduce_dda_ll_twoshot.h
  algorithms/dda/alltoall/alltoall_dda.h
  algorithms/dda/alltoall/alltoall_dda_fabric.h
  algorithms/dda/alltoall/alltoall_dda_fabric_tdm.h
  algorithms/dda/alltoall/alltoall_dda_fabric_ll.h
  algorithms/dda/alltoall/alltoall_dda_fabric_ll128.h
  algorithms/dda/broadcast/broadcast_dda_fabric_ll.h
  algorithms/dda/broadcast/broadcast_dda_fabric_ll128.h
  algorithms/dda/reduce_scatter/reduce_scatter_dda.h
  algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric.h
  algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll.h
  algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128.h
  algorithms/gin/gin_all_gather.h
  algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128_peerpar.h
  algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll_spread.h
  algorithms/gin/gin_alltoall.h
  algorithms/gin/gin_all_reduce.h
  algorithms/gin/gin_all_reduce_policy.h
  algorithms/gin/sdma/all_reduce_gin_sdma.h
  algorithms/gin/sdma/gin_scatter_reduce.h
  include/alloc.h
  include/allocator.h
  include/alltoallv_meta.h
  include/alt_rsmi.h
  include/api_trace.h
  include/archinfo.h
  include/argcheck.h
  include/bitops.h
  include/bootstrap.h
  include/bootstrap_agree.h
  include/ce_coll.h
  include/ce_fault_inject.h
  include/channel.h
  include/checks.h
  include/coll_sizes.h
  include/coll_net.h
  include/collectives.h
  include/comm.h
  include/compiler.h
  include/compiler/gcc.h
  include/compiler/msvc.h
  include/config/algorithm_parser.h
  include/config/algorithm_registry.h
  include/config/collconfig.h
  include/core.h
  include/cpuset.h
  include/crypt.h
  include/cudawrap.h
  algorithms/dda/all_gather/dda_all_gather.h
  algorithms/dda/all_reduce/dda_all_reduce.h
  algorithms/dda/alltoall/dda_alltoall.h
  algorithms/dda/broadcast/dda_broadcast.h
  algorithms/dda/broadcast/broadcast_dda_fabric_ll128_twoshot.h
  algorithms/dda/dda_init_detail.h
  algorithms/dda/reduce_scatter/dda_reduce_scatter.h
  algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.h
  include/debug.h
  include/dev_runtime.h
  include/device.h
  algorithms/dda/device/device_buffer.h
  include/diagnostics_log.h
  include/enqueue.h
  include/enqueue/mgmt_task_enq.h
  include/enqueue/raw_task.h
  include/enqueue/task_classify.h
  include/enqueue/task_posttuning.h
  include/enqueue/task_pretuning.h
  include/enqueue/task_sched.h
  include/env.h
  algorithms/dda/fabric/fabric_gpu_barrier.h
  algorithms/dda/fabric/fabric_init.h
  algorithms/dda/fabric/fabric_mem_handler.h
  include/gdr_peermem.h
  include/gdrwrap.h
  include/gin.h
  include/gin/gin_anvil_conn_check.h
  include/gin/gin_anvil_reach.h
  include/gin/gin_host.h
  include/gin/gin_host_anvil_sdma.h
  include/gin/gin_host_proxy.h
  include/gin/gin_host_rocshmem_gda.h
  include/gin/gin_rocshmem_gda_factory.h
  include/gin/gin_type_env.h
  include/dv_dlopen.h
  include/gin/gin_anvil_sdma_factory.h
  include/gin/gin_anvil_queue_plan.h
  include/git_version.h
  include/graph.h
  include/group.h
  include/hier_host.h
  include/hier_scale_in.h
  include/hip_rocm_version_info.h
  include/ib_gid_utils.h
  include/ibvcore.h
  include/ibvsymbols.h
  include/ibvwrap.h
  include/info.h
  include/ionic/ionicdvcore.h
  include/ionic/ionicdvsymbols.h
  include/ionic/ionicdvwrap.h
  algorithms/dda/ipc/ipc_gpu_barrier.h
  algorithms/dda/ipc/ipc_init.h
  algorithms/dda/ipc/ipc_mem_handler.h
  include/ipcsocket.h
  include/rccl_graph_gen.h
  include/kernel_config.h
  include/latency_profiler/CollTrace.h
  include/latency_profiler/CollTraceEvent.h
  include/latency_profiler/CollTraceFunc.h
  include/latency_profiler/CollTraceUtils.h
  include/latency_profiler/EventQueue.h
  include/mc_arena.h
  include/mem_manager.h
  include/mlx5/mlx5dvcore.h
  include/mlx5/mlx5dvsymbols.h
  include/mlx5/mlx5dvwrap.h
  include/mnnvl.h
  include/multicast.h
  include/nccl_common.h
  include/nccl_device.h
  include/nccl_device/barrier.h
  include/nccl_device/cft.h
  include/nccl_device/cft_barrier.h
  include/nccl_device/comm.h
  include/nccl_device/coop.h
  include/nccl_device/core.h
  include/nccl_device/flow.h
  include/nccl_device/gin.h
  include/nccl_device/gin/gdaki/gin_gdaki.h
  include/nccl_device/gin/gdaki/gin_gdaki_device_host_common.h
  include/nccl_device/gin/gin_device_api.h
  include/nccl_device/gin/gin_device_common.h
  include/nccl_device/gin/gin_device_host_common.h
  include/nccl_device/gin/proxy/gin_proxy.h
  include/nccl_device/gin/proxy/gin_proxy_device_host_common.h
  # rocshmem GDA + Anvil SDMA device headers are GIN-only: appended in the
  # ENABLE_ROCSHMEM_GIN block below, not shipped by a non-GIN build.
  include/nccl_device/gin_barrier.h
  include/nccl_device/gin_flow.h
  include/nccl_device/host.h
  include/nccl_device/impl/barrier__funcs.h
  include/nccl_device/impl/barrier__types.h
  include/nccl_device/impl/cft__funcs.h
  include/nccl_device/impl/cft__types.h
  include/nccl_device/impl/cft_barrier__funcs.h
  include/nccl_device/impl/cft_barrier__types.h
  include/nccl_device/impl/comm__funcs.h
  include/nccl_device/impl/comm__types.h
  include/nccl_device/impl/core__funcs.h
  include/nccl_device/impl/core__types.h
  include/nccl_device/impl/flow__funcs.h
  include/nccl_device/impl/flow__internals.h
  include/nccl_device/impl/flow__ll128_funcs.h
  include/nccl_device/impl/flow__ll_funcs.h
  include/nccl_device/impl/flow__simple_funcs.h
  include/nccl_device/impl/flow__types.h
  include/nccl_device/impl/gin__funcs.h
  include/nccl_device/impl/gin__types.h
  include/nccl_device/impl/gin_barrier__funcs.h
  include/nccl_device/impl/gin_barrier__types.h
  include/nccl_device/impl/gin_flow__funcs.h
  include/nccl_device/impl/gin_flow__types.h
  include/nccl_device/impl/ll_a2a__funcs.h
  include/nccl_device/impl/ll_a2a__types.h
  include/nccl_device/impl/ll128__types.h
  include/nccl_device/impl/ll__types.h
  include/nccl_device/impl/lsa_barrier__funcs.h
  include/nccl_device/impl/lsa_barrier__types.h
  include/nccl_device/impl/lsa_flow__funcs.h
  include/nccl_device/impl/lsa_flow__types.h
  include/nccl_device/impl/multimem__funcs.h
  include/nccl_device/impl/ptr__funcs.h
  include/nccl_device/impl/ptr__types.h
  include/nccl_device/impl/reduce_copy__funcs.h
  include/nccl_device/impl/reduce_copy__impl.h
  include/nccl_device/impl/reduce_copy__types.h
  include/nccl_device/impl/vector__funcs.h
  include/nccl_device/impl/vector__types.h
  include/nccl_device/ll_a2a.h
  include/nccl_device/lsa_barrier.h
  include/nccl_device/lsa_flow.h
  include/nccl_device/net_device.h
  include/nccl_device/ptr.h
  include/nccl_device/rccl_ptr.h
  include/nccl_device/reduce_copy.h
  include/nccl_device/utility.h
  include/net.h
  include/net_telemetry.h
  include/nvmlwrap.h
  include/nvtx.h
  include/nvtx3/nvToolsExt.h
  include/nvtx3/nvToolsExtCounters.h
  include/nvtx3/nvToolsExtCuda.h
  include/nvtx3/nvToolsExtCudaRt.h
  include/nvtx3/nvToolsExtMem.h
  include/nvtx3/nvToolsExtMemCudaRt.h
  include/nvtx3/nvToolsExtOpenCL.h
  include/nvtx3/nvToolsExtPayload.h
  include/nvtx3/nvToolsExtPayloadHelper.h
  include/nvtx3/nvToolsExtSemanticsCounters.h
  include/nvtx3/nvToolsExtSemanticsScope.h
  include/nvtx3/nvToolsExtSync.h
  include/nvtx3/nvtx3.hpp
  include/nvtx3/nvtxDetail/nvtxExtHelperMacros.h
  include/nvtx3/nvtxDetail/nvtxExtImpl.h
  include/nvtx3/nvtxDetail/nvtxExtImplCounters_v1.h
  include/nvtx3/nvtxDetail/nvtxExtImplMemCudaRt_v1.h
  include/nvtx3/nvtxDetail/nvtxExtImplMem_v1.h
  include/nvtx3/nvtxDetail/nvtxExtImplPayload_v1.h
  include/nvtx3/nvtxDetail/nvtxExtInit.h
  include/nvtx3/nvtxDetail/nvtxExtPayloadHelperInternal.h
  include/nvtx3/nvtxDetail/nvtxExtPayloadTypeInfo.h
  include/nvtx3/nvtxDetail/nvtxExtTypes.h
  include/nvtx3/nvtxDetail/nvtxImpl.h
  include/nvtx3/nvtxDetail/nvtxImplCore.h
  include/nvtx3/nvtxDetail/nvtxImplCudaRt_v3.h
  include/nvtx3/nvtxDetail/nvtxImplCuda_v3.h
  include/nvtx3/nvtxDetail/nvtxImplOpenCL_v3.h
  include/nvtx3/nvtxDetail/nvtxImplSync_v3.h
  include/nvtx3/nvtxDetail/nvtxInit.h
  include/nvtx3/nvtxDetail/nvtxInitDecls.h
  include/nvtx3/nvtxDetail/nvtxInitDefs.h
  include/nvtx3/nvtxDetail/nvtxLinkOnce.h
  include/nvtx3/nvtxDetail/nvtxTypes.h
  include/nvtx_payload_schemas.h
  include/nvtx_stub.h
  include/nvls_ub.h
  include/os.h
  include/os/linux.h
  include/os/windows.h
  include/os_socket_pair.h
  include/p2p.h
  include/param.h
  include/param/common.h
  include/param/param.h
  include/param/param_registry.h
  include/param/parser_bitset.h
  include/param/parser_combo.h
  include/param/parser_common.h
  include/param/parser_default.h
  include/param/parser_enum.h
  include/param/parser_list.h
  include/param/parsers.h
  include/param/utils.h
  include/plugin/env/env_v1.h
  include/plugin/env/env_v2.h
  include/plugin/gin/gin_v13.h
  include/plugin/gin/gin_v14.h
  include/plugin/gin/gin_v15.h
  include/plugin/nccl_env.h
  include/plugin/nccl_gin.h
  include/plugin/nccl_net.h
  include/plugin/nccl_profiler.h
  include/plugin/nccl_rma.h
  include/plugin/nccl_tuner.h
  include/plugin/net/net_v10.h
  include/plugin/net/net_v11.h
  include/plugin/net/net_v12.h
  include/plugin/net/net_v6.h
  include/plugin/net/net_v7.h
  include/plugin/net/net_v8.h
  include/plugin/net/net_v9.h
  include/plugin/plugin.h
  include/plugin/profiler/net_ib.h
  include/plugin/profiler/net_ib_v1.h
  include/plugin/profiler/net_socket.h
  include/plugin/profiler/net_socket_v1.h
  include/plugin/profiler/profiler_v1.h
  include/plugin/profiler/profiler_v2.h
  include/plugin/profiler/profiler_v3.h
  include/plugin/profiler/profiler_v4.h
  include/plugin/profiler/profiler_v5.h
  include/plugin/profiler/profiler_v6.h
  include/plugin/profiler/profiler_v7.h
  include/plugin/profiler/profiler_v8.h
  include/plugin/rma/rma_v13.h
  include/plugin/rma/rma_v14.h
  include/plugin/rma/rma_v15.h
  include/plugin/rma/rma_v16.h
  include/plugin/rma/rma_v17.h
  include/plugin/tuner/tuner_v2.h
  include/plugin/tuner/tuner_v3.h
  include/plugin/tuner/tuner_v4.h
  include/plugin/tuner/tuner_v5.h
  include/plugin/tuner/tuner_v6.h
  include/plugin/tuner/tuner_v7.h
  include/profiler.h
  include/profiler_event.h
  include/progress_monitor.h
  include/proxy.h
  include/proxy_diag_counters.h
  include/ras.h
  include/rccl_arch_thresholds.h
  include/rccl_common.h
  include/rccl_decision.h
  include/rccl_float8.h
  include/rccl_vars.h
  include/recorder.h
  include/register.h
  include/register_inline.h
  include/rma.h
  include/rma/rma.h
  include/rma/rma_ce.h
  include/rma/rma_proxy.h
  include/rma/rma_proxy_mem.h
  include/rocmwrap.h
  include/roctx.h
  include/scheduler.h
  include/shm.h
  include/shmutils.h
  include/signals.h
  include/socket.h
  include/strongstream.h
  include/sym_kernels.h
  include/timer.h
  include/transport.h
  include/trees.h
  include/tuner.h
  include/tuning.h
  include/tuning_mask.h
  include/utils.h
  include/warp_speed_plan.h
  init.cc
  init_nvtx.cc
  algorithms/dda/ipc/ipc_gpu_barrier.cu
  algorithms/dda/ipc/ipc_init.cu
  algorithms/dda/ipc/ipc_mem_handler.cc
  mem_manager.cc
  misc/alt_rsmi.cc
  misc/api_trace.c
  misc/api_trace.cc
  misc/archinfo.cc
  misc/argcheck.cc
  misc/crypt.cc
  misc/gdr_peermem.cc
  misc/gdr_probe.cc
  misc/ibvsymbols.cc
  misc/ibvwrap.cc
  misc/ionicdvsymbols.cc
  misc/ionicdvwrap.cc
  misc/kernel_config.cc
  misc/latency_profiler/CollTrace.cc
  misc/latency_profiler/CollTraceEvent.cc
  misc/latency_profiler/CollTraceFunc.cc
  misc/latency_profiler/CollTraceUtils.cc
  misc/mlx5dvsymbols.cc
  misc/mlx5dvwrap.cc
  misc/nvmlwrap_stub.cc
  misc/param.cc
  misc/recorder.cc
  misc/rocmwrap.cc
  misc/roctx.cc
  misc/shmutils.cc
  misc/signals.cc
  misc/socket.cc
  misc/strongstream.cc
  misc/utils.cc
  mnnvl.cc
  nccl_device/cft_barrier.cc
  nccl_device/core.cc
  nccl_device/gin_barrier.cc
  nccl_device/gin_scratch.cc
  nccl_device/ll_a2a.cc
  nccl_device/lsa_barrier.cc
  os/linux.cc
  os/linux_ipcsocket.cc
  os/linux_socket_pair.cc
  param/c_api.cc
  param/param.cc
  param/param_registry.cc
  plugin/env.cc
  plugin/env/default_env.cc
  plugin/env/env_v1.cc
  plugin/env/env_v2.cc
  plugin/gin.cc
  plugin/gin/gin_v13.cc
  plugin/gin/gin_v14.cc
  plugin/gin/gin_v15.cc
  plugin/net.cc
  plugin/net/net_v10.cc
  plugin/net/net_v11.cc
  plugin/net/net_v12.cc
  plugin/net/net_v6.cc
  plugin/net/net_v7.cc
  plugin/net/net_v8.cc
  plugin/net/net_v9.cc
  plugin/plugin_open.cc
  plugin/profiler.cc
  plugin/profiler/profiler_v1.cc
  plugin/profiler/profiler_v2.cc
  plugin/profiler/profiler_v3.cc
  plugin/profiler/profiler_v4.cc
  plugin/profiler/profiler_v5.cc
  plugin/profiler/profiler_v6.cc
  plugin/profiler/profiler_v7.cc
  plugin/profiler/profiler_shim.h
  plugin/profiler/profiler_v8.cc
  plugin/rma.cc
  plugin/rma/rma_v13.cc
  plugin/rma/rma_v14.cc
  plugin/rma/rma_v15.cc
  plugin/rma/rma_v16.cc
  plugin/rma/rma_v17.cc
  plugin/tuner.cc
  plugin/tuner/csv_tuner.cc
  plugin/tuner/tuner_v2.cc
  plugin/tuner/tuner_v3.cc
  plugin/tuner/tuner_v4.cc
  plugin/tuner/tuner_v5.cc
  plugin/tuner/tuner_v6.cc
  plugin/tuner/tuner_v7.cc
  proxy.cc
  ras/client.cc
  ras/client_support.cc
  ras/collectives.cc
  ras/diagnostics.cc
  ras/diagnostics.h
  ras/diagnostics_checks.h
  ras/diagnostics_checks_common.cc
  ras/diagnostics_checks_common.h
  ras/diagnostics_env.cc
  ras/diagnostics_gpu.cc
  ras/diagnostics_net.cc
  ras/diagnostics_paths.cc
  ras/diagnostics_pci.cc
  ras/diagnostics_xid.cc
  ras/peers.cc
  ras/progress_monitor.cc
  ras/ras.cc
  ras/ras_internal.h
  ras/ras_param.cc
  ras/ras_param.h
  ras/rasnet.cc
  rccl_arch_thresholds.cc
  rccl_dev_runtime.cc
  rccl_wrap.cc
  register/coll_reg.cc
  register/register.cc
  register/sendrecv_reg.cc
  rma/rma.cc
  rma/rma_ce.cc
  rma/rma_proxy.cc
  rma/rma_proxy_launch.cc
  rma/rma_proxy_progress.cc
  scheduler/allgatherv_sched.cc
  scheduler/symmetric_sched.cc
  sym_kernels.cc
  transport.cc
  transport/coll_net.cc
  transport/generic.cc
  transport/mc_arena.cc
  transport/multicast.cc
  transport/net.cc
  transport/net_telemetry.cc
  transport/rccl_mseg.h
  transport/rccl_mseg_rma.h
  transport/net_ib/common.cc
  transport/net_ib/common.h
  transport/net_ib/connect.cc
  transport/net_ib/connect.h
  transport/net_ib/gdaki/gin_host_gdaki.h
  transport/net_ib/gdr.cc
  transport/net_ib/gin.cc
  transport/net_ib/gin.h
  transport/net_ib/init.cc
  transport/net_ib/net_ib_gid_inspect.cc
  transport/net_ib/net_ib_wqe_lat_inspect.cc
  transport/net_ib/p2p.cc
  transport/net_ib/p2p.h
  transport/net_ib/p2p_resiliency.cc
  transport/net_ib/p2p_resiliency.h
  transport/net_ib/p2p_resiliency_recovery.cc
  transport/net_ib/p2p_resiliency_recovery.h
  transport/net_ib/reg.cc
  transport/net_ib/wqe_lat_mon.cc
  transport/net_ib/wqe_lat_mon.h
  transport/net_ib_cast/net_ib_cast_inspect.h
  transport/net_ib_cast/net_ib_qp_sharing_inspect.h
  transport/net_ib_cast/net_ib_fault_inject.h
  transport/net_ib_gid_inspect.h
  transport/net_ib_limits.h
  transport/net_ib_wqe_lat_inspect.h
  transport/net_socket.cc
  transport/net_socket/common.cc
  transport/net_socket/common.h
  transport/nvls.cc
  transport/nvls_ub.cc
  transport/p2p.cc
  transport/p2p_prime.cu
  transport/rma_socket.cc
  transport/rma_socket.h
  transport/rma_socket_mem.cc
  transport/rma_socket_progress_recver.cc
  transport/rma_socket_setup.cc
  transport/shm.cc
  tuning/ce_model.cc
  tuning/collnet.cc
  tuning/cost_model.cc
  tuning/cost_model.h
  tuning/genk_model.cc
  tuning/nvls.cc
  tuning/pat.cc
  tuning/pipeline_model/nvls.cc
  tuning/pipeline_model/pipeline_model.cc
  tuning/pipeline_model/pipeline_model.h
  tuning/pipeline_model/ring.cc
  tuning/pipeline_model/tree.cc
  tuning/platforms/platforms.h
  tuning/platforms/rubin.h
  tuning/ring.cc
  tuning/sym_model.cc
  tuning/sym_model/gin.cc
  tuning/sym_model/lsa.cc
  tuning/sym_model/lsa_a2a.cc
  tuning/sym_model/lsa_base.cc
  tuning/sym_model/model.h
  tuning/model.h
  tuning/tree.cc
  tuning/tuning.cc
  tuning/tuning_general.cc
  tuning/tuning_int.h
)

# Prepend src/ to all source files for proper paths from root
list(TRANSFORM SRC_FILES PREPEND "src/")

# Conditional source files based on build options
#==================================================================================================
if(ENABLE_ROCSHMEM_GIN)
  list(APPEND SRC_FILES
    src/gin/gin_plugin_rocshmem_gda.cc
    src/gin/gin_rocshmem_gda_factory.cc
    src/gin/gin_rocshmem_gda_ibv_shim.cc
    src/gin/gin_rocshmem_gda_inspect.h
    src/gin/gin_plugin_anvil_sdma.cc
    src/gin/gin_anvil_sdma_factory.cc
    src/gin/gin_anvil_conn_check_device.cc
    src/algorithms/gin/sdma/gin_all_gather_sdma.cu
    src/algorithms/gin/sdma/gin_alltoall_sdma.cu
    src/algorithms/gin/sdma/gin_all_reduce_sdma.cu
  )
  # GIN shim headers: in SRC_FILES so hipify copies them to the build tree.
  list(APPEND SRC_FILES
    src/include/gin/gin_rocshmem_gda_ibv_shim.h
    src/include/gin/gin_rocshmem_gda_host_utils.h
    src/include/gin/gin_rocshmem_gda_debug_ibv.h
    src/include/nccl_device/gin/rocshmem_gda/log.hpp
    src/include/nccl_device/gin/rocshmem_gda/util.hpp
    src/include/nccl_device/gin/rocshmem_gda/containers/free_list.hpp
    src/include/nccl_device/gin/rocshmem_gda/gda/ibv_core.hpp
    # rocshmem GDA + Anvil SDMA device entry/support headers: GIN-only, so they
    # are hipified + installed solely in this build. gin_device_api.h reaches them
    # only under #if NCCL_GIN_{ROCSHMEM_GDA,ANVIL_SDMA}_ENABLE, which self-detect
    # the headers' presence via __has_include (gin_device_common.h).
    src/include/nccl_device/gin/anvil_sdma/gin_anvil_ipc_copy.h
    src/include/nccl_device/gin/anvil_sdma/gin_anvil_sdma.h
    src/include/nccl_device/gin/anvil_sdma/gin_anvil_sdma_put_policy.h
    src/include/nccl_device/gin/anvil_sdma/gin_anvil_sdma_device_host_common.h
    src/include/nccl_device/gin/rocshmem_gda/gin_rocshmem_device_host_common_gda.h
    src/include/nccl_device/gin/rocshmem_gda/gin_rocshmem_gda.h
  )
  # anvil.cpp is compiled from rocshmem source via target_sources after
  # add_library (bypasses SRC_FILES/hipify). See block after add_library.
endif()

if(USE_AMDSMI)
  set(SMI_SOURCES
    src/include/amdsmi_wrap.h
    src/misc/amdsmi_wrap.cc
  )
else()
  set(SMI_SOURCES
    src/include/amdsmi_wrap.h
    src/misc/amdsmi_wrap.cc
    src/include/rocm_smi_wrap.h
    src/misc/rocm_smi_wrap.cc
  )
endif()
list(APPEND SRC_FILES ${SMI_SOURCES})
# NET_IB_CAST_SOURCES already carry the src/ prefix (set by transport/net_ib_cast/CMakeLists.txt)
list(APPEND SRC_FILES ${NET_IB_CAST_SOURCES})
list(APPEND SRC_FILES ${NET_IB_MULTISEG_SOURCES})
# DEVCOMM_SOURCES already carry the src/ prefix (set by devcomm/CMakeLists.txt)
list(APPEND SRC_FILES ${DEVCOMM_SOURCES})

# Hipify source files (copy of source generated into hipify directory)
#==================================================================================================
find_program(hipify-perl_executable hipify-perl)
if(NOT hipify-perl_executable)
  message(FATAL_ERROR "hipify-perl not found")
endif()
# Use PROJECT_BINARY_DIR to keep hipify at project root level
set(HIPIFY_DIR "${PROJECT_BINARY_DIR}/hipify")
set(NCCL_DEVICE_HIP_FILES "")

## Loop over each source file to hipify
foreach(SRC_FILE ${SRC_FILES})
  # Check that file exists
  if (NOT EXISTS ${RCCL_SOURCE_DIR}/${SRC_FILE})
    message(FATAL_ERROR "Unable to find file listed in CMakeLists.txt: ${RCCL_SOURCE_DIR}/${SRC_FILE}")
  endif()

  # Establish hipified copy of the source file
  set(HIP_FILE "${HIPIFY_DIR}/${SRC_FILE}")
  get_filename_component(HIP_FILE_DIR ${HIP_FILE} DIRECTORY)

  # Make sure the file name is unique and there is no duplicate
  add_file_unique(HIP_SOURCES ${HIP_FILE})

  # Convert .cu files to .cpp so that they get processed properly
  string(REPLACE "\.cuh" "\.h" HIP_FILE ${HIP_FILE})
  string(REPLACE "\.cu" "\.cu.cpp" HIP_FILE ${HIP_FILE})
  list(APPEND HIP_SOURCES ${HIP_FILE})

  if(SRC_FILE STREQUAL "src/include/nccl_device.h" OR SRC_FILE MATCHES "^src/include/nccl_device/")
    list(APPEND NCCL_DEVICE_HIP_FILES ${HIP_FILE})
  endif()

  # Create a custom command to create hipified source code
  if (FAULT_INJECTION)
    add_custom_command(
      OUTPUT ${HIP_FILE}
      COMMAND mkdir -p ${HIP_FILE_DIR}
              && ${hipify-perl_executable} -experimental -quiet-warnings ${RCCL_SOURCE_DIR}/${SRC_FILE} -o ${HIP_FILE}
              && ${CMAKE_COMMAND} -E env bash ${RCCL_SOURCE_DIR}/cmake/scripts/add_unroll.sh ${HIP_FILE}
              && ${CMAKE_COMMAND} -E env bash ${RCCL_SOURCE_DIR}/cmake/scripts/add_faults.sh ${HIP_FILE}
      MAIN_DEPENDENCY ${RCCL_SOURCE_DIR}/${SRC_FILE}
      COMMENT "Hipifying ${SRC_FILE} -> ${HIP_FILE}"
    )
  else()
    add_custom_command(
      OUTPUT ${HIP_FILE}
      COMMAND mkdir -p ${HIP_FILE_DIR}
              && ${hipify-perl_executable} -experimental -quiet-warnings ${RCCL_SOURCE_DIR}/${SRC_FILE} -o ${HIP_FILE}
              && ${CMAKE_COMMAND} -E env bash ${RCCL_SOURCE_DIR}/cmake/scripts/add_unroll.sh ${HIP_FILE}
      MAIN_DEPENDENCY ${RCCL_SOURCE_DIR}/${SRC_FILE}
      COMMENT "Hipifying ${SRC_FILE} -> ${HIP_FILE}"
    )
  endif()
endforeach()

set(NCCL_DEVICE_HEADER "${PROJECT_BINARY_DIR}/include/nccl_device.h")
set(NCCL_DEVICE_HEADER_STAMP "${PROJECT_BINARY_DIR}/include/.nccl_device_headers.stamp")
# Copy hip_compat.h as-is (no hipification — contains both CUDA and HIP paths)
set(HIP_COMPAT_SRC "${RCCL_SOURCE_DIR}/src/include/nccl_device/hip_compat.h")
set(HIP_COMPAT_DST "${HIPIFY_DIR}/src/include/nccl_device/hip_compat.h")
add_custom_command(
  OUTPUT ${HIP_COMPAT_DST}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${HIP_COMPAT_SRC} ${HIP_COMPAT_DST}
  MAIN_DEPENDENCY ${HIP_COMPAT_SRC}
  COMMENT "Copying hip_compat.h (no hipification)"
)
list(APPEND HIP_SOURCES ${HIP_COMPAT_DST})
list(APPEND NCCL_DEVICE_HIP_FILES ${HIP_COMPAT_DST})

# GIN backend availability for consumers (see rccl_gin_config.h.in). Generated
# into the hipify include tree (not hipified) so the hipified gin headers resolve
# it with no extra -I and copy_nccl_device_headers stages + installs it.
if (ENABLE_ROCSHMEM_GIN)
  set(NCCL_GIN_ROCSHMEM_GDA_AVAILABLE 1)
  set(NCCL_GIN_ANVIL_SDMA_AVAILABLE 1)
else()
  set(NCCL_GIN_ROCSHMEM_GDA_AVAILABLE 0)
  set(NCCL_GIN_ANVIL_SDMA_AVAILABLE 0)
endif()
set(RCCL_GIN_CONFIG_DST "${HIPIFY_DIR}/src/include/nccl_device/gin/rccl_gin_config.h")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/include/nccl_device/gin/rccl_gin_config.h.in"
  "${RCCL_GIN_CONFIG_DST}"
  @ONLY)
list(APPEND NCCL_DEVICE_HIP_FILES ${RCCL_GIN_CONFIG_DST})

# proxy_trace headers are not produced by hipify-perl; copy from src so the
# hipify include tree matches (unit tests search hipify paths before src/include).
set(PROXY_TRACE_HDR_SRC "${RCCL_SOURCE_DIR}/src/include/proxy_trace/proxy_trace.h")
set(PROXY_TRACE_HDR_DST "${HIPIFY_DIR}/src/include/proxy_trace/proxy_trace.h")
add_custom_command(
  OUTPUT ${PROXY_TRACE_HDR_DST}
  COMMAND ${CMAKE_COMMAND} -E make_directory "${HIPIFY_DIR}/src/include/proxy_trace"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PROXY_TRACE_HDR_SRC} ${PROXY_TRACE_HDR_DST}
  MAIN_DEPENDENCY ${PROXY_TRACE_HDR_SRC}
  COMMENT "Copying proxy_trace/proxy_trace.h (no hipification)"
)
list(APPEND HIP_SOURCES ${PROXY_TRACE_HDR_DST})

# copy_directory_if_different was added in CMake 3.26.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.26")
  add_custom_command(
    OUTPUT ${NCCL_DEVICE_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${HIPIFY_DIR}/src/include/nccl_device.h" "${PROJECT_BINARY_DIR}/include/"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${HIPIFY_DIR}/src/include/nccl_device" "${PROJECT_BINARY_DIR}/include/nccl_device"
    DEPENDS ${NCCL_DEVICE_HIP_FILES}
    VERBATIM
  )
  set(COPY_NCCL_DEVICE_HEADERS_OUTPUT ${NCCL_DEVICE_HEADER})
else()
  # On older CMake, copy_directory is unconditional and can retrigger rebuilds.
  # Use a touched stamp to keep OUTPUT >= DEPENDS after successful staging.
  add_custom_command(
    OUTPUT ${NCCL_DEVICE_HEADER_STAMP}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${HIPIFY_DIR}/src/include/nccl_device.h" "${PROJECT_BINARY_DIR}/include/"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${HIPIFY_DIR}/src/include/nccl_device" "${PROJECT_BINARY_DIR}/include/nccl_device"
    COMMAND ${CMAKE_COMMAND} -E touch "${NCCL_DEVICE_HEADER_STAMP}"
    DEPENDS ${NCCL_DEVICE_HIP_FILES}
    COMMENT "Staging nccl_device headers into include/"
    VERBATIM
  )
  set(COPY_NCCL_DEVICE_HEADERS_OUTPUT ${NCCL_DEVICE_HEADER_STAMP})
endif()
add_custom_target(copy_nccl_device_headers DEPENDS ${COPY_NCCL_DEVICE_HEADERS_OUTPUT})

# Adding custom target to hipify all the source files
# This is required to make sure that all the hipified source files are
# available before compiling the unit tests executable(s)
add_custom_target(hipify_all DEPENDS ${HIP_SOURCES})

# Serialize copy after full hipify: prevents previous race condition where copying of nccl device headers
# could proceed before hipify_all stage had completed.
add_dependencies(copy_nccl_device_headers hipify_all)

# net_ib/ headers collide with other basenames (common.h, gin.h, p2p.h) and are hipified
# with _tmp suffixes. Create symlinks so that #include "common.h" etc. resolve correctly
# when compiling files in hipify/src/transport/net_ib/.
set(NET_IB_HIPIFY_DIR "${HIPIFY_DIR}/src/transport/net_ib")
set(NET_IB_HEADER_SYMLINKS "")
foreach(_hdr common gin p2p)
  add_custom_command(
    OUTPUT  "${NET_IB_HIPIFY_DIR}/${_hdr}.h"
    DEPENDS "${NET_IB_HIPIFY_DIR}/${_hdr}_tmp.h"
    COMMAND ${CMAKE_COMMAND} -E create_symlink
            "${_hdr}_tmp.h" "${NET_IB_HIPIFY_DIR}/${_hdr}.h"
    COMMENT "Symlinking net_ib/${_hdr}_tmp.h -> ${_hdr}.h"
  )
  list(APPEND NET_IB_HEADER_SYMLINKS "${NET_IB_HIPIFY_DIR}/${_hdr}.h")
endforeach()
add_custom_target(net_ib_header_symlinks DEPENDS ${NET_IB_HEADER_SYMLINKS})

# The top-level include/rma.h and include/rma/rma.h share the basename "rma.h",
# so add_file_unique() renames the second-listed one (include/rma/rma.h) to
# include/rma/rma_tmp.h. comm.h (included nearly everywhere, host + device) does
# #include "rma/rma.h", so symlink it back to the _tmp output, same as net_ib.
set(RMA_HIPIFY_DIR "${HIPIFY_DIR}/src/include/rma")
add_custom_command(
  OUTPUT  "${RMA_HIPIFY_DIR}/rma.h"
  DEPENDS "${RMA_HIPIFY_DIR}/rma_tmp.h"
  COMMAND ${CMAKE_COMMAND} -E create_symlink
          "rma_tmp.h" "${RMA_HIPIFY_DIR}/rma.h"
  COMMENT "Symlinking rma/rma_tmp.h -> rma/rma.h"
)
add_custom_target(rma_header_symlinks DEPENDS "${RMA_HIPIFY_DIR}/rma.h")

# hipify_all is the contract for "the staged tree is ready to compile against",
# including for consumers that build it as a standalone prerequisite
# (test/host/run_host_tests.sh). The symlinks above are part of that tree: the
# hipified sources still #include the un-suffixed names, so staging without them
# yields a tree that cannot compile.
add_dependencies(hipify_all net_ib_header_symlinks rma_header_symlinks)

# nccl_device/{core,comm,gin}.h share basenames with the top-level src/include/
# {core,comm,gin}.h, so add_file_unique() renames the nccl_device copies to
# *_tmp.h in the hipify tree. Hipified sources have their #includes rewritten to
# the _tmp names, but the IR bitcode wrapper (bindings/ir/nccl_device_wrapper.h)
# is staged verbatim (not hipified) and includes "nccl_device/core.h" directly.
# Symlink the un-suffixed names back to the _tmp outputs, same as net_ib/ and
# rma/ above, so the NCCL_EMIT_LLVM_IR build can resolve them.
set(NCCL_DEVICE_HIPIFY_DIR "${HIPIFY_DIR}/src/include/nccl_device")
set(NCCL_DEVICE_HEADER_SYMLINKS "")
foreach(_hdr core comm gin)
  add_custom_command(
    OUTPUT  "${NCCL_DEVICE_HIPIFY_DIR}/${_hdr}.h"
    DEPENDS "${NCCL_DEVICE_HIPIFY_DIR}/${_hdr}_tmp.h"
    COMMAND ${CMAKE_COMMAND} -E create_symlink
            "${_hdr}_tmp.h" "${NCCL_DEVICE_HIPIFY_DIR}/${_hdr}.h"
    COMMENT "Symlinking nccl_device/${_hdr}_tmp.h -> ${_hdr}.h"
  )
  list(APPEND NCCL_DEVICE_HEADER_SYMLINKS "${NCCL_DEVICE_HIPIFY_DIR}/${_hdr}.h")
endforeach()
add_custom_target(nccl_device_header_symlinks DEPENDS ${NCCL_DEVICE_HEADER_SYMLINKS})
add_dependencies(hipify_all nccl_device_header_symlinks)

# NCCL 2.31 added src/include/param/ and src/include/p2p.h, whose basenames collide
# with earlier-listed files (param/utils.h vs utils.h, param/param.h vs param.h,
# param/common.h vs device/common.h, net_ib/p2p.h vs p2p.h). add_file_unique() gives
# the later-listed one the _tmp name, but consumers such as alloc.h still
# #include "utils.h", so symlink the un-suffixed names back, same as above.
# NCCL 2.32 added transport/net_socket/common.h (included by net_socket/common.cc and rma_socket.cc).
# NCCL 2.32.6 added tuning/model.h (included as "../model.h" by tuning/pipeline_model/*.cc), which
# collides with the earlier-listed tuning/sym_model/model.h.
set(COLLIDING_HEADER_SYMLINKS "")
foreach(_hdr include/utils include/p2p include/param/common include/param/param ras/diagnostics
        transport/net_socket/common tuning/model)
  get_filename_component(_dir "${HIPIFY_DIR}/src/${_hdr}" DIRECTORY)
  get_filename_component(_name "${_hdr}" NAME)
  add_custom_command(
    OUTPUT  "${_dir}/${_name}.h"
    DEPENDS "${_dir}/${_name}_tmp.h"
    COMMAND ${CMAKE_COMMAND} -E create_symlink
            "${_name}_tmp.h" "${_dir}/${_name}.h"
    COMMENT "Symlinking ${_hdr}_tmp.h -> ${_hdr}.h"
  )
  list(APPEND COLLIDING_HEADER_SYMLINKS "${_dir}/${_name}.h")
endforeach()
add_custom_target(colliding_header_symlinks DEPENDS ${COLLIDING_HEADER_SYMLINKS})
add_dependencies(hipify_all colliding_header_symlinks)

# Create the symlinks before the nccl_device headers are copied into
# ${PROJECT_BINARY_DIR}/include (consumed by the IR bitcode build).
add_dependencies(copy_nccl_device_headers nccl_device_header_symlinks)


# Generate device/host tables and all the collective functions that are going to be in librccl.so
#==================================================================================================

set(GEN_DIR "${HIPIFY_DIR}/gensrc")
set(GEN_SYM_DIR "${GEN_DIR}/symmetric")
set(GEN_CE_REDUCE_DIR "${GEN_DIR}/ce_reduce")

if(ONLY_FUNCS)
  message(WARNING "Using ONLY_FUNCS = ${ONLY_FUNCS}. Not meant for release builds.")
endif()

# Execute the python script to generate required collective functions
execute_process(
    COMMAND ${Python3_EXECUTABLE} ${RCCL_SOURCE_DIR}/src/device/generate.py ${GEN_DIR} "${IFC_ENABLED}" OFF "${BUILD_LOCAL_GPU_TARGET_ONLY}" "${ENABLE_ROCSHMEM}" "${BUILD_ALL_UNROLLS}" ${ONLY_FUNCS}
    WORKING_DIRECTORY ${RCCL_SOURCE_DIR}
    RESULT_VARIABLE gen_py_result
    ERROR_VARIABLE gen_py_error
)
if (gen_py_result)
  message(SEND_ERROR "Error: ${gen_py_error}")
  message(FATAL_ERROR "${RCCL_SOURCE_DIR}/src/device/generate.py failed")
endif()

if (GENERATE_SYM_KERNELS)
  # Execute the python script to generate required symmetric memory kernels.
  # GPU_TARGETS selects the arch-specific algos (the Tma* kernels need gfx1250's
  # Tensor Data Mover).
  execute_process(
    COMMAND ${Python3_EXECUTABLE} ${RCCL_SOURCE_DIR}/src/device/symmetric/generate.py ${GEN_SYM_DIR} "${GPU_TARGETS}"
    WORKING_DIRECTORY ${RCCL_SOURCE_DIR}
    RESULT_VARIABLE gen_sym_py_result
    ERROR_VARIABLE gen_sym_py_error
  )
  if (gen_sym_py_result)
    message(SEND_ERROR "Error: ${gen_sym_py_error}")
    message(FATAL_ERROR "${RCCL_SOURCE_DIR}/src/device/symmetric/generate.py failed")
  endif()
endif()

# Execute the python script to generate one TU per CE-reduce kernel
# instantiation (see src/device/ce_reduce/generate.py for why this is split
# out instead of living in a single ce_reduce.cc).
execute_process(
    COMMAND ${Python3_EXECUTABLE} ${RCCL_SOURCE_DIR}/src/device/ce_reduce/generate.py ${GEN_CE_REDUCE_DIR}
    WORKING_DIRECTORY ${RCCL_SOURCE_DIR}
    RESULT_VARIABLE gen_ce_reduce_py_result
    ERROR_VARIABLE gen_ce_reduce_py_error
)
if (gen_ce_reduce_py_result)
  message(SEND_ERROR "Error: ${gen_ce_reduce_py_error}")
  message(FATAL_ERROR "${RCCL_SOURCE_DIR}/src/device/ce_reduce/generate.py failed")
endif()

# Find the generated files in the output directory
file(GLOB_RECURSE GENERATED_FILES "${GEN_DIR}/*")

# Append all found generated files to the list
foreach(file ${GENERATED_FILES})
  list(APPEND HIP_SOURCES ${file})
endforeach()

# Specialized kernels are only used by the device linker pipeline;
# always exclude them from the normal HIP compilation to avoid
# duplicate symbols with the aggregate per-collective .cpp files.
list(FILTER HIP_SOURCES EXCLUDE REGEX "gensrc/specialized/")

# Device Linker: filter out device sources that are built by the pipeline
#==================================================================================================
if(ENABLE_DEVICE_LINKER)
  # Remove per-collective .cpp files from gensrc/ and any subdirs (replaced by specialized/symmetric pipelines)
  list(FILTER HIP_SOURCES EXCLUDE REGEX "gensrc/.*\\.cpp$")
  # Add back host-only generated files
  list(APPEND HIP_SOURCES "${GEN_DIR}/host_table.cpp")
  if(EXISTS "${GEN_DIR}/device_table.cpp")
    list(APPEND HIP_SOURCES "${GEN_DIR}/device_table.cpp")
  endif()
  # Remove files compiled separately by the device pipeline
  list(FILTER HIP_SOURCES EXCLUDE REGEX "common\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "onerank\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "collectives\\.cc$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "diagnostics/device/p2p\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "transport/p2p_prime\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "direct_a2a_all_reduce\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_all_reduce_ipc\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_reduce_scatter_ipc\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_all_gather_ipc\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_alltoall_ipc\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "gin_all_gather_sdma\\.cu\\.cpp$")
  # Contains the GIN-SDMA alltoall __global__ kernel and its launch site, so it
  # needs full HIP compilation rather than --offload-host-only.
  list(FILTER HIP_SOURCES EXCLUDE REGEX "gin_alltoall_sdma\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "gin_all_reduce_sdma\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "gin_anvil_conn_check_device\\.cc$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_all_reduce_fabric\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_all_reduce_fabric_ll\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_reduce_scatter_fabric\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_all_gather_fabric\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_all_gather_fabric_hier\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_all_gather_fabric_ll\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_all_gather_fabric_ll128\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_alltoall_fabric\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_alltoall_fabric_ll\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_alltoall_fabric_ll128\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_reduce_scatter_fabric_ll\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_reduce_scatter_fabric_ll128\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_broadcast_ipc\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_broadcast_fabric_ll\\.cu\\.cpp$")
  list(FILTER HIP_SOURCES EXCLUDE REGEX "dda_broadcast_fabric_ll128\\.cu\\.cpp$")
  # ce_reduce.cc is now pure host code (a dispatcher calling into the
  # per-instantiation launchers generated under gensrc/ce_reduce/, which are
  # excluded above by the "gensrc/.*\\.cpp$" filter and compiled separately
  # by cmake/DeviceLinker.cmake). It stays in the main target and is
  # compiled --offload-host-only like ce_coll.cc.
  message(STATUS "Device Linker: filtered HIP_SOURCES (removed device .cpp under gensrc/ + subdirs, common.cu, onerank.cu, collectives.cc, dda_all_reduce_ipc.cu.cpp, dda_reduce_scatter_ipc.cu.cpp, dda_all_gather_ipc.cu.cpp, dda_alltoall_ipc.cu.cpp, dda_all_reduce_fabric.cu.cpp, dda_all_reduce_fabric_ll.cu.cpp, dda_reduce_scatter_fabric.cu.cpp, dda_all_gather_fabric.cu.cpp, dda_all_gather_fabric_ll.cu.cpp, dda_alltoall_fabric.cu.cpp)")
endif()

# Create an initial git_version.cpp file (that will be updated with latest git version)
#==================================================================================================
# Create initial empty file at configure time
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/git_version.cpp "")

# Add a custom target that always runs at build time to update git version
add_custom_target(update_git_version
  ALL
  COMMAND ${CMAKE_COMMAND} -DRCCL_SOURCE_DIR=${RCCL_SOURCE_DIR} -DRCCL_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR} -P ${RCCL_SOURCE_DIR}/cmake/scripts/git_version.cmake
  BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/git_version.cpp
  COMMENT "Updating git version information"
  VERBATIM
)

list(APPEND HIP_SOURCES ${CMAKE_CURRENT_BINARY_DIR}/git_version.cpp)

# Set up RCCL library
#==================================================================================================
## Set RCCL source files
add_library(rccl ${HIP_SOURCES})

## Set RCCL dependencies
## Ensure git version is updated before building rccl
add_dependencies(rccl update_git_version copy_nccl_device_headers net_ib_header_symlinks rma_header_symlinks
                      rccl_embedded_tuner_configs)

## Set RCCL include directories
target_include_directories(rccl PRIVATE ${PROJECT_BINARY_DIR}/include)        # for generated rccl.h header
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src)                    # for hipified headers
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/device)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/device/network/unpack)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/include)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/include)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/include/mlx5)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/include/nccl_device)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/include/ionic)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/include/plugin)
target_include_directories(rccl PRIVATE ${NET_IB_CAST_INCLUDE_DIRS})
target_include_directories(rccl PRIVATE ${DEVCOMM_INCLUDE_DIRS})
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/transport)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/src/transport/net_ib)
target_include_directories(rccl PRIVATE ${HIPIFY_DIR}/gensrc)
target_include_directories(rccl PRIVATE ${HSA_INCLUDE_PATH})
target_include_directories(rccl PRIVATE ${SMI_INCLUDE_DIR})
target_include_directories(rccl PRIVATE ${ROCMCORE_PATH}/include)
if(DEMANGLE_DIR)
  target_include_directories(rccl PRIVATE ${DEMANGLE_DIR})
endif()
if(ROCTX_ENABLE)
  target_include_directories(rccl PRIVATE ${ROCTRACER_INCLUDE_DIR})
endif()

## Set RCCL compile definitions
if(NCCL_OS_LINUX)
  target_compile_definitions(rccl PRIVATE NCCL_OS_LINUX)
elseif(NCCL_OS_WINDOWS)
  target_compile_definitions(rccl PRIVATE NCCL_OS_WINDOWS)
endif()
if(USE_AMDSMI)
  target_compile_definitions(rccl PRIVATE USE_AMDSMI)
  if(AMDSMI_FABRIC_API)
    target_compile_definitions(rccl PRIVATE AMDSMI_FABRIC_DIRECT)
  endif()
  if(AMDSMI_HEADER_HAS_FABRIC_TELEMETRY)
    target_compile_definitions(rccl PRIVATE AMDSMI_HEADER_HAS_FABRIC_TELEMETRY)
  endif()
else()
  if(HAVE_ROCM_SMI64CONFIG)
    target_compile_definitions(rccl PRIVATE USE_ROCM_SMI64CONFIG)
  endif()
  if(HAVE_ROCM_SMI_THREAD_ONLY_MUTEX)
    target_compile_definitions(rccl PRIVATE USE_ROCM_SMI_THREAD_ONLY_MUTEX)
  endif()
endif()
if(ENABLE_WARP_SPEED)
  target_compile_definitions(rccl PRIVATE ENABLE_WARP_SPEED)
endif()
if(ENABLE_ROCSHMEM)
  target_compile_definitions(rccl PRIVATE ENABLE_ROCSHMEM)
endif()
if(ENABLE_ROCSHMEM_GIN)
  target_compile_definitions(rccl PRIVATE ENABLE_ROCSHMEM_GIN)
endif()
# Uncached (fine-grained) VMM/cuMem allocation type. Available natively on
# HIP >= 7.12.60540 and via the ROCm 7.0.2.x backport range [7.0.51831, 7.0.60000).
if(HIP_VMM_UNCACHED_MEMORY_AVAILABLE AND
   (("${hip_version_string}" VERSION_GREATER_EQUAL "7.12.60540") OR
    (("${hip_version_string}" VERSION_GREATER_EQUAL "7.0.51831") AND
     ("${hip_version_string}" VERSION_LESS "7.0.60000"))))
  target_compile_definitions(rccl PRIVATE HIP_VMM_UNCACHED_MEMORY)
  message(STATUS "HIP_VMM_UNCACHED_MEMORY enabled")
else()
  message(STATUS "HIP_VMM_UNCACHED_MEMORY disabled")
endif()

# ==== rocSHMEM integration (optional, mutually exclusive) ====
# ENABLE_ROCSHMEM: alltoall_wg offload.  Links librocshmem.a into librccl.so
#   via -fgpu-rdc --hip-link.  Does not enable GIN plugins.
# ENABLE_ROCSHMEM_GIN: GIN plugins (GDA, SDMA).  Device symbols (QueuePair)
#   resolved via per-arch bitcode in the device linker pipeline.  Host code is
#   self-contained: the rocshmem host code GIN needs is compiled directly into
#   librccl.so, so no host symbol is left unresolved.  Does not enable
#   alltoall_wg offload.
if (ENABLE_ROCSHMEM OR ENABLE_ROCSHMEM_GIN)
  add_rocshmem_targets()
  # Ensure rocSHMEM is fully built/installed before compiling rccl
  if (TARGET rocshmem_ext)
    add_dependencies(rccl rocshmem_ext)
  endif()

  # The rocshmem *source/install* include dirs are ONLY for ENABLE_ROCSHMEM:
  # its device collectives (AlltoAllGda) compile against rocshmem directly
  # (<rocshmem/rocshmem.hpp> etc.).
  if (ENABLE_ROCSHMEM)
    if (ROCSHMEM_INCLUDE_DIR)
      target_include_directories(rccl PRIVATE ${ROCSHMEM_INCLUDE_DIR})
    endif()
    if (ROCSHMEM_SOURCE_DIR)
      target_include_directories(rccl PRIVATE ${ROCSHMEM_SOURCE_DIR}/src)
      target_include_directories(rccl PRIVATE ${ROCSHMEM_SOURCE_DIR}/include)
      if (ROCSHMEM_BUILD_DIR)
        target_include_directories(rccl PRIVATE ${ROCSHMEM_BUILD_DIR})
      else()
        target_include_directories(rccl PRIVATE ${ROCSHMEM_SOURCE_DIR}/build/include ${ROCSHMEM_SOURCE_DIR}/build/include/rocshmem)
      endif()
    endif()
  endif()
endif()

if (ENABLE_ROCSHMEM_GIN)
  # The rccl-owned copied GIN header tree — the ONLY rocshmem header root on a GIN
  # build's include path. The rocshmem source tree is intentionally NOT added:
  # exposing it would let a stray include resolve an unshimmed rocshmem host
  # header instead of rccl's copy. The GIN TUs and the copied headers' internal
  # (bare) includes resolve from here.
  target_include_directories(rccl BEFORE PRIVATE ${PROJECT_BINARY_DIR}/include/nccl_device/gin/rocshmem_gda)
  target_include_directories(rccl BEFORE INTERFACE
    $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include/nccl_device/gin/rocshmem_gda>
  )

  # Add target for copying the rocSHMEM headers
  add_custom_target(copy_rocshmem_headers)
  add_dependencies(rccl copy_rocshmem_headers)

  # rccl-owned gda_config.h (from gda_config.h.in) replaces rocSHMEM's generated
  # config, so the GIN header path needs no rocSHMEM build. Flags are fixed by
  # rccl's design (all providers + GDA_MUX on, USE_CONSTMEM off); BUILD_DEBUG_DEVICE
  # tracks Debug builds (set below).
  set(GDA_IONIC ON)
  set(GDA_BNXT  ON)
  set(GDA_MLX5  ON)
  # GDA_MUX must be ON whenever >1 provider is enabled.
  set(_gda_provider_count 0)
  foreach(_p GDA_IONIC GDA_BNXT GDA_MLX5)
    if(${_p})
      math(EXPR _gda_provider_count "${_gda_provider_count} + 1")
    endif()
  endforeach()
  if(_gda_provider_count GREATER 1)
    set(GDA_MUX ON)
  else()
    set(GDA_MUX OFF)
  endif()
  # BUILD_DEBUG_DEVICE: enable the device-side GIN debug printf in Debug builds
  # (install.sh --debug sets CMAKE_BUILD_TYPE=Debug). Emits constmem-free device
  # printf from the provider QP headers via the LOGD shim. USE_CONSTMEM stays off.
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(BUILD_DEBUG_DEVICE ON)
  endif()
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/include/nccl_device/gin/rocshmem_gda/gda_config.h.in"
    "${PROJECT_BINARY_DIR}/include/nccl_device/gin/rocshmem_gda/gda_config.h"
    @ONLY)
  # ibvcore.h is transitively included from the GIN-GDA device headers; copy it
  # under rocshmem_gda/ so that nccl_device/-rooted include resolves for both the
  # build tree and an installed consumer, with no extra -I.
  add_custom_command(
    OUTPUT "${PROJECT_BINARY_DIR}/include/nccl_device/gin/rocshmem_gda/ibvcore.h"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${HIPIFY_DIR}/src/include/ibvcore.h"
            "${PROJECT_BINARY_DIR}/include/nccl_device/gin/rocshmem_gda/ibvcore.h"
    DEPENDS "${HIPIFY_DIR}/src/include/ibvcore.h"
    VERBATIM)
  add_custom_target(copy_rocshmem_include_headers
    DEPENDS "${PROJECT_BINARY_DIR}/include/nccl_device/gin/rocshmem_gda/gda_config.h"
            "${PROJECT_BINARY_DIR}/include/nccl_device/gin/rocshmem_gda/ibvcore.h")
  add_dependencies(copy_rocshmem_headers copy_rocshmem_include_headers)

  if (ROCSHMEM_SOURCE_DIR)
    # Copy rocSHMEM QueuePair device headers into RCCL
    set(ROCSHMEM_SOURCE_HEADERS
      # Queue Pair core
      gda/queue_pair/queue_pair_common.hpp
      gda/queue_pair/queue_pair_option.hpp
      gda/queue_pair/queue_pair_interface.hpp
      gda/queue_pair/queue_pair_shmem.hpp
      gda/queue_pair/queue_pair_device.hpp
      gda/queue_pair_provider.hpp
      # GDA_MUX (Multiplexing provider)
      gda/queue_pair_mux.hpp
      # GDA_IONIC (AMD Pensando IONIC RDMA provider)
      gda/ionic/queue_pair_ionic.hpp
      gda/ionic/provider_gda_ionic.hpp
      gda/ionic/ionic_dv.h
      gda/ionic/ionic_fw.h
      # GDA_BNXT (Broadcom BNXT RDMA provider)
      gda/bnxt/queue_pair_bnxt.hpp
      gda/bnxt/provider_gda_bnxt.hpp
      gda/bnxt/bnxt_re_dv.h
      gda/bnxt/bnxt_re_hsi.h
      # GDA_MLX5 (Mellanox MLX5 RDMA provider)
      gda/mlx5/queue_pair_mlx5.hpp
      gda/mlx5/provider_gda_mlx5.hpp
      gda/mlx5/mlx5dv_core.hpp
      gda/mlx5/mlx5_ifc_core.hpp
      # GDA_QUEUEPAIR_MOCK (QueuePair mock object)
      gda/queue_pair/queue_pair_mock.hpp
      # rocSHMEM internals / miscellaneous
      gda/endian.hpp
      gda/gda_enums.hpp
      bit.hpp
      constants.hpp
      # NOTE: constmem.hpp intentionally NOT copied — the rccl mux override reads
      # the provider from the QueuePair instance, so no copied header references it.
    )
    copy_files(
      ROCSHMEM_SOURCE_HEADERS
      "${ROCSHMEM_SOURCE_DIR}/src"
      "${PROJECT_BINARY_DIR}/include/nccl_device/gin/rocshmem_gda"
      GIN_GDA_ROCSHMEM_SOURCE_HEADERS
    )
    add_custom_target(copy_rocshmem_source_headers DEPENDS ${GIN_GDA_ROCSHMEM_SOURCE_HEADERS})
    add_dependencies(copy_rocshmem_headers copy_rocshmem_source_headers)

    # SDMA anvil host code: copied into build tree (no sed — host code needs
    # unqualified log.hpp to find the host shim via include path ordering).
    set(_GIN_SDMA_DIR "${PROJECT_BINARY_DIR}/gin/sdma")
    foreach(_f anvil.cpp anvil.hpp anvil_engine_map.hpp)
      add_custom_command(
        OUTPUT "${_GIN_SDMA_DIR}/${_f}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_GIN_SDMA_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ROCSHMEM_SOURCE_DIR}/src/sdma/${_f}" "${_GIN_SDMA_DIR}/${_f}"
        # Qualify device header includes so they resolve from the installed
        # layout (nccl_device/gin/anvil_sdma/sdma/) without extra include dirs.
        COMMAND sed -i
          "s|#include \"anvil_device\\.hpp\"|#include \"nccl_device/gin/anvil_sdma/sdma/anvil_device.hpp\"|g"
          "${_GIN_SDMA_DIR}/${_f}"
        COMMAND sed -i
          "s|#include \"sdma_pkt_struct\\.h\"|#include \"nccl_device/gin/anvil_sdma/sdma/sdma_pkt_struct.h\"|g"
          "${_GIN_SDMA_DIR}/${_f}"
        COMMAND sed -i
          "s|#include \"sdma_pkt_struct_mi4\\.h\"|#include \"nccl_device/gin/anvil_sdma/sdma/sdma_pkt_struct_mi4.h\"|g"
          "${_GIN_SDMA_DIR}/${_f}"
        COMMAND sed -i
          "s|#include \"sdma_opcodes\\.h\"|#include \"nccl_device/gin/anvil_sdma/sdma/sdma_opcodes.h\"|g"
          "${_GIN_SDMA_DIR}/${_f}"
        DEPENDS "${ROCSHMEM_SOURCE_DIR}/src/sdma/${_f}"
        COMMENT "Copying ${_f} -> ${_GIN_SDMA_DIR}/${_f}"
        VERBATIM)
      list(APPEND _GIN_SDMA_OUTPUTS "${_GIN_SDMA_DIR}/${_f}")
    endforeach()
    add_custom_target(copy_rocshmem_sdma_sources DEPENDS ${_GIN_SDMA_OUTPUTS})
    add_dependencies(copy_rocshmem_headers copy_rocshmem_sdma_sources)
    target_sources(rccl PRIVATE "${_GIN_SDMA_DIR}/anvil.cpp")
    # Apps that link librocshmem.a carry their own anvil.cpp. Keep this copy private even when
    # librccl exports its symbols, or both copies destroy the same globals at exit.
    set_source_files_properties("${_GIN_SDMA_DIR}/anvil.cpp" PROPERTIES COMPILE_OPTIONS "-fvisibility=hidden")
    # src/gin/ so host log.hpp wins over the device shim for anvil.cpp.
    target_include_directories(rccl BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/gin")
    # so anvil's #include "sdma/anvil.hpp" resolves from the rccl-copied tree,
    # not the rocshmem source (deliberately off the GIN include path).
    target_include_directories(rccl PRIVATE "${PROJECT_BINARY_DIR}/gin")

    # Copy SDMA device headers next to gin_anvil_sdma.h so "sdma/anvil_device.hpp"
    # resolves during build (same layout as the install tree).
    set(_SDMA_DEV_DST "${PROJECT_BINARY_DIR}/include/nccl_device/gin/anvil_sdma/sdma")
    foreach(_f anvil_device.hpp sdma_opcodes.h sdma_pkt_struct.h sdma_pkt_struct_mi4.h)
      add_custom_command(
        OUTPUT "${_SDMA_DEV_DST}/${_f}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_SDMA_DEV_DST}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ROCSHMEM_SOURCE_DIR}/src/sdma/${_f}" "${_SDMA_DEV_DST}/${_f}"
        DEPENDS "${ROCSHMEM_SOURCE_DIR}/src/sdma/${_f}"
        COMMENT "Copying sdma/${_f} -> ${_SDMA_DEV_DST}/${_f}"
        VERBATIM)
      list(APPEND _SDMA_DEV_OUTPUTS "${_SDMA_DEV_DST}/${_f}")
    endforeach()
    add_custom_target(copy_sdma_device_headers DEPENDS ${_SDMA_DEV_OUTPUTS})
    add_dependencies(copy_rocshmem_headers copy_sdma_device_headers)

    # Compile rocSHMEM's mlx5 provider (provider_gda_mlx5.cpp) into librccl.so.
    # It is the only provider with out-of-line QP construction (ionic/bnxt are
    # header-only + dlsym'd).
    set(_GIN_MLX5_DIR "${PROJECT_BINARY_DIR}/gin/mlx5")
    add_custom_command(
      OUTPUT "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${_GIN_MLX5_DIR}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ROCSHMEM_SOURCE_DIR}/src/gda/mlx5/provider_gda_mlx5.cpp"
        "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      # Redirect the two rocshmem includes: ibv_wrapper.hpp (the extern IBVWrapper
      # ibv link dep) -> rccl's verbs shim; util.hpp -> the private host-utils
      # header. gda_host_utils.hpp contains CHECK_* abort macros, which must not leak 
      # to the INSTALLED util.hpp (a public device header) or their generic
      # names would pollute consumer TUs.
      COMMAND sed -i
        "s|#include \"gda/ibv_wrapper\\.hpp\"|#include \"gin/gin_rocshmem_gda_ibv_shim.h\"|g;s|#include \"util\\.hpp\"|#include \"gin/gin_rocshmem_gda_host_utils.h\"|g"
        "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      # dmabuf probe: rccl's gin_ibv_is_dmabuf_supported takes a PD, but the
      # rocshmem original's did not. Thread qp.pd (in scope at the create_qp call)
      # down into mlx5_umem_reg, and give the probe that PD arg. The signature is
      # matched on its last parameters only: clang-format wraps it, and a
      # substitution that silently misses leaves `pd` undeclared.
      COMMAND sed -i
        "s|void\\* addr, size_t size) {|struct ibv_pd* pd, void* addr, size_t size) {|;s|mlx5_umem_reg(mlx5dv, qp.ctx, umem_buffer|mlx5_umem_reg(mlx5dv, qp.ctx, qp.pd, umem_buffer|;s|ibv\\.is_dmabuf_supported()|ibv.is_dmabuf_supported(pd)|"
        "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      COMMAND grep -qF "struct ibv_pd* pd, void* addr, size_t size) {" "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      COMMAND grep -qF "mlx5_umem_reg(mlx5dv, qp.ctx, qp.pd, umem_buffer" "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      COMMAND grep -qF "ibv.is_dmabuf_supported(pd)" "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      # Route every remaining ibv.<method>( call to the matching gin_ibv_<method>(
      # shim entry point (create_ah, destroy_ah, flow_label_to_udp_sport,
      # is_dmabuf_supported). \bibv\. is unambiguous here — the only matches are
      # these verbs calls.
      COMMAND sed -i "s|\\bibv\\.|gin_ibv_|g"
        "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      DEPENDS "${ROCSHMEM_SOURCE_DIR}/src/gda/mlx5/provider_gda_mlx5.cpp"
      COMMENT "Copying + shimming provider_gda_mlx5.cpp -> ${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      VERBATIM)
    add_custom_target(copy_rocshmem_mlx5_provider
      DEPENDS "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp")
    add_dependencies(copy_rocshmem_headers copy_rocshmem_mlx5_provider)
    target_sources(rccl PRIVATE "${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp")
    # Keep rocshmem::mlx5dv_funcs_t::* out of librccl's dynamic symbol table (as
    # for anvil.cpp above): under default visibility (coverage / ENABLE_MPI_TESTS /
    # Debug test builds) librccl's internal calls could otherwise bind to an app's
    # own rocSHMEM copy.
    set_source_files_properties("${_GIN_MLX5_DIR}/provider_gda_mlx5.cpp"
      PROPERTIES COMPILE_OPTIONS "-fvisibility=hidden")
  endif()

  # Add rule to install ibvcore.h so that it can be found by ibv_core.hpp
  rocm_install(FILES       ${HIPIFY_DIR}/src/include/ibvcore.h
               DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/nccl_device/gin/rocshmem_gda)
endif()

if (ENABLE_ROCSHMEM)
  target_link_libraries(rccl PRIVATE ${IBVERBS})
endif()

if(ROCTX_ENABLE)
  target_compile_definitions(rccl PRIVATE ROCTX_ENABLE)
else()
  target_compile_definitions(rccl PRIVATE NVTX_NO_IMPL)
  target_compile_definitions(rccl PRIVATE NVTX_DISABLE)
endif()
if(TRACE)
  target_compile_definitions(rccl PRIVATE ENABLE_TRACE)
endif()
if(QP_TRACKING)
  target_compile_definitions(rccl PRIVATE ENABLE_QP_TRACKING)
endif()
if(${HIP_CONTIGUOUS_MEMORY})
  target_compile_definitions(rccl PRIVATE HIP_CONTIGUOUS_MEMORY)
  message(STATUS "HIP_CONTIGUOUS_MEMORY enabled")
else()
  message(STATUS "HIP_CONTIGUOUS_MEMORY disabled")
endif()
if("${hip_version_string}" VERSION_GREATER_EQUAL "5.7.31920")
  target_compile_definitions(rccl PRIVATE HIP_UNCACHED_MEMORY)
  message(STATUS "HIP_UNCACHED_MEMORY enabled")
else()
  message(STATUS "HIP_UNCACHED_MEMORY disabled - requires HIP version >= 5.7.31920")
  # keep --hipcc-func-supp on older HIP and compiler
  if(NOT IFC_ENABLED)
    target_compile_options(rccl PRIVATE --hipcc-func-supp)
    message(STATUS "--hipcc-func-supp enabled")
  else()
    message(STATUS "--hipcc-func-supp disabled")
  endif()
endif()
if (HIP_HOST_UNCACHED_MEMORY)
  target_compile_definitions(rccl PRIVATE HIP_HOST_UNCACHED_MEMORY)
  message(STATUS "HIP_HOST_UNCACHED_MEMORY enabled")
else()
  message(STATUS "HIP_HOST_UNCACHED_MEMORY disabled")
endif()
if(HIP_FABRIC_API_FUNC AND HIP_FABRIC_HANDLE_TYPE)
  # HIP_FABRIC_API is used as both a cmake variable (ON/OFF, for status messages below)
  # and a compile definition (bare #define, for #ifdef guards in C++). The names are
  # intentionally identical; the cmake variable is not queried by any downstream cmake logic.
  set(HIP_FABRIC_API ON)
  target_compile_definitions(rccl PRIVATE HIP_FABRIC_API)
  message(STATUS "HIP Fabric API enabled (hipMemImportFromShareableHandle and hipMemFabricHandle_t found)")
else()
  set(HIP_FABRIC_API OFF)
  if(NOT HIP_FABRIC_API_FUNC)
    message(STATUS "hipMemImportFromShareableHandle not found - disabling HIP_FABRIC_API")
  endif()
  if(NOT HIP_FABRIC_HANDLE_TYPE)
    message(STATUS "hipMemFabricHandle_t type not found - disabling HIP_FABRIC_API")
  endif()
endif()
if (BUILD_BFD)
  if (HAVE_BFD)
    target_compile_definitions(rccl PRIVATE HAVE_BFD)
  endif()
  if (HAVE_DECL_BFD_GET_SECTION_FLAGS)
    target_compile_definitions(rccl PRIVATE HAVE_DECL_BFD_GET_SECTION_FLAGS)
  endif()
  if (HAVE_DECL_BFD_GET_SECTION_VMA)
    target_compile_definitions(rccl PRIVATE HAVE_DECL_BFD_GET_SECTION_VMA)
  endif()
  if (HAVE_TWO_ARG_BFD_SECTION_SIZE)
    target_compile_definitions(rccl PRIVATE HAVE_TWO_ARG_BFD_SECTION_SIZE)
  endif()
endif()
if (IFC_ENABLED)
  target_compile_definitions(rccl PRIVATE USE_INDIRECT_FUNCTION_CALL)
endif()
if(DEMANGLE_DIR)
  target_compile_definitions(rccl PRIVATE "HAVE_CPLUS_DEMANGLE=1")
  target_compile_definitions(rccl PRIVATE "HAVE_DECL_BASENAME=1")
endif()
if(LL128_ENABLED)
  target_compile_definitions(rccl PRIVATE ENABLE_LL128)
endif()
if(CE_ENABLED)
  target_compile_definitions(rccl PRIVATE CE_BATCH_ASYNC_SUPPORTED)
  message(STATUS "CE_BATCH_ASYNC_SUPPORTED compile definition enabled")
endif()
if(CUMEM_DMABUF_EXPORT_ENABLED)
  target_compile_definitions(rccl PRIVATE RCCL_CUMEM_DMABUF_EXPORT_SUPPORTED)
  message(STATUS "RCCL_CUMEM_DMABUF_EXPORT_SUPPORTED compile definition enabled")
endif()
if(HIP_MEM_LOCATION_TYPE_HOST)
  target_compile_definitions(rccl PRIVATE RCCL_HIP_MEM_LOCATION_HOST_SUPPORTED)
  message(STATUS "RCCL_HIP_MEM_LOCATION_HOST_SUPPORTED compile definition enabled")
endif()

## Set RCCL compile options
if (HAVE_PARALLEL_JOBS)
  target_compile_options(rccl PRIVATE -parallel-jobs=12)
endif()

if (ROCM_VERSION VERSION_GREATER_EQUAL "60200")
  target_compile_options(rccl PRIVATE --offload-compress)    # Compress GPU code at compile time.
  if(NOT ENABLE_DEVICE_LINKER)  # The device linker compresses through RULE_LAUNCH_LINK, below.
    target_link_libraries(rccl PRIVATE --offload-compress)   # Compress GPU code at link time.
  endif()
  message(STATUS "--offload-compress enabled - ROCm version >= 6.2.0")
else()
  message(STATUS "--offload-compress disabled - ROCm version < 6.2.0")
endif()

target_compile_options(rccl PRIVATE -Werror=uninitialized)
target_compile_options(rccl PRIVATE -Werror=sometimes-uninitialized)
target_compile_options(rccl PRIVATE -Wall)
target_compile_options(rccl PRIVATE -Werror=deprecated-copy-with-user-provided-copy)
target_compile_options(rccl PRIVATE -Wno-format-nonliteral)
target_compile_options(rccl PRIVATE -Wno-unused-function)
if(ENABLE_DEVICE_LINKER)
  target_compile_definitions(rccl PRIVATE RCCL_DEVICE_LINKER)
  target_compile_options(rccl PRIVATE --offload-host-only)
else()
  target_compile_options(rccl PRIVATE -fgpu-rdc)
endif()

if(QUIET_WARNINGS)
  target_compile_options(rccl PRIVATE -Wno-invalid-offsetof)
  target_compile_options(rccl PRIVATE -Wno-unused-result)
  target_compile_options(rccl PRIVATE -Wno-macro-redefined)
  target_compile_options(rccl PRIVATE -Wno-unused-label)
  target_compile_options(rccl PRIVATE -Wno-unused-variable)
  target_compile_options(rccl PRIVATE -Wno-unused-private-field)
  target_compile_options(rccl PRIVATE -Wno-null-conversion)
  target_compile_options(rccl PRIVATE -Wno-missing-braces)
endif()

## Add SQTT instrumentation support if enabled
if(SQTT_ENABLED)
  # Check if SQTT markers are already in source code
  execute_process(
    COMMAND grep -q "PRIM_SIMPLE_WAIT_PEER" "${CMAKE_CURRENT_SOURCE_DIR}/device/prims_simple.h"
    RESULT_VARIABLE MARKERS_PRESENT
    OUTPUT_QUIET ERROR_QUIET
  )

  target_compile_options(rccl PRIVATE "-fpass-plugin=/opt/rocm/lib/libsqttinstrumentpass.so")
  target_compile_definitions(rccl PRIVATE SQTT_ENABLED=1)
  message(STATUS "SQTT instrumentation pass plugin enabled for RCCL")
endif()

## Set RCCL compile and linker options for unit tests and code coverage
if(ENABLE_CODE_COVERAGE)
  if(NOT CMAKE_BUILD_TYPE MATCHES "Debug")
    message(FATAL_ERROR "Code coverage is enabled, but the build type is '${CMAKE_BUILD_TYPE}'. "
                        "Code coverage requires 'Debug' build types to expose internal symbols. "
                        "Please set CMAKE_BUILD_TYPE to 'Debug' and reconfigure.")
  endif()

  message(STATUS "Code coverage is enabled with build type '${CMAKE_BUILD_TYPE}'.")

  # Host-only and host+device coverage instrument with the same two flags and
  # differ only in whether the instrumentation is restricted to host code.
  # Device coverage (ROCm 7.15+) drops -Xarch_host so the flags also reach the
  # device compilation; host-only keeps -Xarch_host so device code is untouched.
  if(ENABLE_FULL_COVERAGE)
    message(STATUS "Device-side coverage is enabled (host + device instrumented).")
    set(_coverage_instr_flags
      -fprofile-instr-generate
      -fcoverage-mapping)
  else()
    set(_coverage_instr_flags
      "SHELL:-Xarch_host -fprofile-instr-generate"
      "SHELL:-Xarch_host -fcoverage-mapping")
  endif()
  target_compile_options(rccl PRIVATE
    -fvisibility=default
    ${_coverage_instr_flags})

  set(COVERAGE_SHARED_LINKER_FLAGS
    -fprofile-generate
    -Wl,--enable-new-dtags,--build-id=sha1,--rpath,$ORIGIN
  )

  target_link_options(rccl PRIVATE ${COVERAGE_SHARED_LINKER_FLAGS})

  # Expose explicit profile-flush wrappers so test harnesses that bypass
  # atexit() handlers (e.g. ProcessIsolatedTestRunner using _exit()) can
  # still flush librccl's private LLVM profile runtime instance.
  target_sources(rccl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/misc/coverage_flush.cc)

  # Force-link the HIP device-data drain symbol so the host profile RT's
  # InstrProfilingPlatformROCm.cpp.o gets pulled in (it's only included on
  # demand). That .o registers the atexit hook which walks loaded HSA code
  # objects, reads each one's __llvm_prf_cnts via HSA introspection,
  # and merges device counters into the same .profraw the host writes.
  # Without this, .profraw contains host counters only and llvm-cov reports
  # 0% on every device kernel.
  #
  # We add it on librccl's link rather than relying on the clang driver
  # heuristic (the driver only force-links it for explicit `-x hip` link
  # invocations; .o-only links from rccl-tests and friends don't qualify).
  # One reference anywhere in the process is sufficient — once librccl is
  # loaded, the atexit handler is registered for the whole process.
  if(ENABLE_FULL_COVERAGE)
    # Newer compiler-rt packages keep the ROCm collector and its interception
    # dependencies in a self-contained companion archive. Explicitly link it
    # for this object-only host link; older packages leave this path empty and
    # continue to use the generic profile runtime.
    if(RCCL_HOST_ROCM_PROFILE_RT)
      message(STATUS "Host ROCm profile runtime: ${RCCL_HOST_ROCM_PROFILE_RT}")
      target_link_libraries(rccl PRIVATE "${RCCL_HOST_ROCM_PROFILE_RT}")
    else()
      message(STATUS "Host ROCm profile runtime: none found, using the generic profile runtime")
    endif()
    target_link_options(rccl PRIVATE
      "LINKER:-u,__llvm_profile_hip_collect_device_data")
  endif()
elseif(BUILD_TESTS) # Enable default/hidden visibility based on build type and ROCM_VERSION
  # MPI tests include internal headers (comm.h, ce_coll, mem_manager, transports)
  # and link those symbols. Debug already exports them; Release must too when
  # ENABLE_MPI_TESTS=ON or the MPI binary fails to link (hidden shmTransport etc.).
  if(ENABLE_MPI_TESTS OR (ROCM_VERSION VERSION_GREATER_EQUAL "60400" AND CMAKE_BUILD_TYPE MATCHES "Debug"))
    target_compile_options(rccl PRIVATE -fvisibility=default)
  else()
    target_compile_options(rccl PRIVATE -fvisibility=hidden)
  endif()
else()  # Enable hidden visibility for library without tests/code coverage enabled
  target_compile_options(rccl PRIVATE -fvisibility=hidden)
endif()

if (HAVE_KERNARG_PRELOAD AND NOT DISABLE_KERNARG_PRELOAD)
  target_compile_options(rccl PRIVATE -mllvm --amdgpu-kernarg-preload-count=16)
endif()

if (REPORT_KERNEL_RESOURCE_USE)
  target_link_options(rccl PRIVATE -Rpass-analysis=kernel-resource-usage)
endif()

if (DUMP_ASM) # Save temporary files from kernel compilation
  message(STATUS "Disassembling librccl.so to asm")
  # Maintain symbols but without changing code.  Keep additional data in dwarf section of binary.
  target_compile_options(rccl PRIVATE -gline-tables-only)
  set(OBJ_DUMP ${ROCM_PATH}/llvm/bin/llvm-objdump)

  add_custom_command(TARGET rccl POST_BUILD
    COMMENT "Disassembling RCCL library"
    COMMAND /bin/bash -c "${OBJ_DUMP} --offload-fatbin librccl.so"
    VERBATIM
  )
  foreach(GPUARCH ${GPU_TARGETS})
    add_custom_command(TARGET rccl POST_BUILD
        COMMENT "Disassembling RCCL library to dump assembly for ${GPUARCH}"
        COMMAND /bin/bash -c "${OBJ_DUMP} -d -l --source --symbolize-operands librccl.so.0.hipv4-amdgcn-amd-amdhsa--${GPUARCH} > librccl.${GPUARCH}.s"
        VERBATIM
    )
  endforeach()
endif()

## NOTE: This is currently being handled by rocm-cmake, however may need to be re-enabled in the future
#foreach(target ${GPU_TARGETS})
#  target_compile_options(rccl PRIVATE --offload-arch=${target})
#endforeach()

if(BUILD_ADDRESS_SANITIZER)
  target_compile_options(rccl PRIVATE -fsanitize=address)
  target_link_options(rccl PRIVATE -fsanitize=address -shared-libasan)
  if(DEFINED ASAN_RUNTIME_DIR)
    target_link_options(rccl PRIVATE "LINKER:-rpath,${ASAN_RUNTIME_DIR}")
  endif()
endif()
if(TIMETRACE)
  target_compile_options(rccl PRIVATE -ftime-trace)
endif()
if (FAULT_INJECTION)
  target_compile_definitions(rccl PRIVATE ENABLE_FAULT_INJECTION)
  message(STATUS "Fault injection enabled")
endif()

if (NOT DWORDX4_INTRINSICS)
  message(STATUS "Force disable dwordx4 intrinsics")
  target_compile_definitions(rccl PRIVATE DWORDX4_INTRINSICS_FORCE_OFF)
endif()
## Set RCCL linked library directories
target_link_directories(rccl PRIVATE ${SMI_LIB_DIR})

if (ROCM_VERSION VERSION_GREATER_EQUAL "60100")
    option(RCCL_ROCPROFILER_REGISTER "Enable rocprofiler-register support" ON)
else()
    if(RCCL_ROCPROFILER_REGISTER)
        message(AUTHOR_WARNING "RCCL_ROCPROFILER_REGISTER is not valid option for ROCm < 6.2. Current ROCm version: ${ROCM_VERSION}")
    endif()
    set(RCCL_ROCPROFILER_REGISTER OFF CACHE BOOL "" FORCE)
endif()
if(RCCL_ROCPROFILER_REGISTER)
  find_package(rocprofiler-register REQUIRED)
  target_compile_definitions(rccl PRIVATE RCCL_ROCPROFILER_REGISTER=1)
  target_link_libraries(
      rccl PRIVATE rocprofiler-register::rocprofiler-register)
endif()

# Poison the __hip_atomic_* builtins
#==================================================================================================
# RCCL spells device atomics with the Clang scoped-atomic builtins so that memory
# scope is explicit at every call site. Force-include (rather than #include) the
# poison header so it also covers hipified and generated sources, and set it here,
# before DeviceLinker.cmake snapshots COMPILE_OPTIONS, so the per-kernel device
# compiles inherit it too. See src/include/poison_hip_atomics.h for the coverage
# this does and does not give.
if(RCCL_POISON_HIP_ATOMICS)
  # Joined --include=<file> rather than separate-argument -include <file>: as a
  # single token it needs no cooperation from anything that forwards flags one
  # at a time, so it survives rccl-device-compile's catch-all for unrecognized
  # `-*` tokens as-is. That script also parses the separate-argument spelling
  # (see the -include/-imacros branch in parse_compiler_flags), so either form
  # works today; the joined one is used because it does not depend on that.
  target_compile_options(rccl PRIVATE --include=${RCCL_SOURCE_DIR}/src/include/poison_hip_atomics.h)
  message(STATUS "RCCL_POISON_HIP_ATOMICS enabled - __hip_atomic_* builtins rejected in RCCL sources")
endif()

# Device Linker: include pipeline and wire up dependencies
# (placed after all target_compile_definitions so DeviceLinker.cmake
#  can read the rccl target's definitions directly)
#==================================================================================================
if(ENABLE_DEVICE_LINKER)
  include(${PROJECT_SOURCE_DIR}/cmake/DeviceLinker.cmake)
  add_dependencies(rccl device_linker_build)
  # device_linker_build compiles DDA sources that pull in comm.h -> rma/rma.h,
  # so it needs the rma_tmp.h symlink in place before it runs.
  add_dependencies(device_linker_build rma_header_symlinks)
  # clang-linker-wrapper links the device image from the device code the
  # DEVICE_LINKER_OBJECTS carry, and registers it. The new driver is the default
  # in newer compilers; ROCm 7.0 needs it named.
  set(_dl_device_link_flags -fgpu-rdc --hip-link --offload-new-driver ${DL_OFFLOAD_ARCH_FLAGS})
  if(NOT BUILD_SHARED_LIBS)
    # A static library has no link step, and a consumer's ordinary link would
    # not run clang-linker-wrapper. Do the device link here as a relocatable
    # link, which leaves one object carrying the image and its registration,
    # and archive that in librccl.a in place of the DEVICE_LINKER_OBJECTS.
    set(_dl_archive_object "${DEVICE_BUILD_DIR}/rccl_device.o")
    # rocSHMEM's device code has to join this link, as it joins librccl.so's.
    # Whole-archive: some members (e.g. the one defining logd_constants) are
    # referenced only by other rocSHMEM host code, so this link would skip them
    # and the consumer's link would pull them in with nothing to register
    # their device variables.
    set(_dl_archive_inputs ${DEVICE_LINKER_OBJECTS})
    set(_dl_archive_link_inputs ${DEVICE_LINKER_OBJECTS})
    if(ENABLE_ROCSHMEM)
      list(APPEND _dl_archive_inputs ${ROCSHMEM_LIBRARY})
      list(APPEND _dl_archive_link_inputs
           -Wl,--whole-archive ${ROCSHMEM_LIBRARY} -Wl,--no-whole-archive)
    endif()
    set(_dl_archive_env "")
    if(ENABLE_COMPRESS)
      set(_dl_archive_env ${CMAKE_COMMAND} -E env OFFLOAD_BUNDLER_COMPRESS=1)
    endif()
    # The flags CMake puts on librccl.so's link line, so the device code is
    # optimized (and instrumented) the same way in both builds.
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _dl_build_type)
    separate_arguments(_dl_archive_cxx_flags UNIX_COMMAND
      "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_dl_build_type}}")
    add_custom_command(
      OUTPUT  ${_dl_archive_object}
      COMMAND ${_dl_archive_env} ${CMAKE_CXX_COMPILER} ${_dl_archive_cxx_flags} -r
              ${_dl_device_link_flags} ${_dl_archive_link_inputs} -o ${_dl_archive_object}
      COMMAND ${Python3_EXECUTABLE}
              ${PROJECT_SOURCE_DIR}/cmake/scripts/check_single_device_image.py
              ${_dl_archive_object}
      DEPENDS ${_dl_archive_inputs} device_linker_build
              ${PROJECT_SOURCE_DIR}/cmake/scripts/check_single_device_image.py
      COMMENT "DL relocatable device link for librccl.a"
      VERBATIM
    )
    set_source_files_properties(${_dl_archive_object} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    target_sources(rccl PRIVATE ${_dl_archive_object})
  else()
    target_link_libraries(rccl PRIVATE ${DEVICE_LINKER_OBJECTS})
    target_link_options(rccl PRIVATE ${_dl_device_link_flags})
    add_custom_command(TARGET rccl POST_BUILD
      COMMAND ${Python3_EXECUTABLE}
              ${PROJECT_SOURCE_DIR}/cmake/scripts/check_single_device_image.py
              $<TARGET_FILE:rccl>
      COMMENT "Verifying librccl.so has one device image"
      VERBATIM
    )
  endif()
endif()

# ENABLE_RCCL_EP_IN_LIBRCCL is implemented by the device linker, and the rccl_ep tests compile the C
# ABI into their own binary, so a build where the option does nothing passes its tests: fail instead.
if(ENABLE_RCCL_EP_IN_LIBRCCL)
  if(NOT ENABLE_DEVICE_LINKER)
    message(FATAL_ERROR "ENABLE_RCCL_EP_IN_LIBRCCL needs ENABLE_DEVICE_LINKER=ON: the device linker "
                        "is what compiles rccl_ep into librccl.so")
  endif()
  if(BUILD_SHARED_LIBS)
    add_custom_command(TARGET rccl POST_BUILD
      COMMAND ${CMAKE_COMMAND} -DLIB=$<TARGET_FILE:rccl> -DNM=${CMAKE_NM}
              -P ${PROJECT_SOURCE_DIR}/cmake/scripts/check_rccl_ep_exports.cmake
      COMMENT "Verifying librccl.so exports the rccl_ep C ABI (ENABLE_RCCL_EP_IN_LIBRCCL)"
      VERBATIM)
  endif()
endif()

## Set RCCL linked libraries
if (HAVE_BFD)
  target_link_libraries(rccl PRIVATE bfd)
  if(HAVE_IBERTY)
    target_link_libraries(rccl PRIVATE iberty z)
  endif()
endif()
if (ROCTX_ENABLE)
  target_link_libraries(rccl PRIVATE ${ROCTX_LIB})
endif()
if(NOT ENABLE_DEVICE_LINKER)
  target_link_libraries(rccl PRIVATE   -fgpu-rdc)             # Required when linking relocatable device code
endif()
target_link_libraries(rccl PRIVATE   Threads::Threads)
target_link_libraries(rccl INTERFACE hip::host)
if(ENABLE_DEVICE_LINKER)
  # Device code is compiled separately by the DeviceLinker pipeline.
  # Link hip::host for the runtime library but add -x hip manually so HIP
  # builtins (warpSize, etc.) are available. Crucially, do NOT propagate
  # --offload-arch from hip::device — that would make the compiler try to
  # compile device code in host-only .cc files.
  target_link_libraries(rccl PRIVATE hip::host)
  target_compile_options(rccl PRIVATE -x hip)
  # api_trace.c exists only to include api_trace.h under strict C rules; global
  # -x hip makes Clang treat it as C++ and hits #error there. Per-file -x c is
  # appended after target flags so this unit is compiled as C (same driver).
  set_source_files_properties(
    "${HIPIFY_DIR}/src/misc/api_trace.c"
    PROPERTIES
      COMPILE_OPTIONS "-x;c"
  )
else()
  target_link_libraries(rccl PRIVATE hip::device)
endif()
target_link_libraries(rccl PRIVATE   dl)
# Direct-link the HSA runtime. RCCL already depends on it transitively through the
# HIP runtime, so this is runtime-neutral. The linker records DT_NEEDED
# libhsa-runtime64.so.1 automatically (no SONAME string in source) and it resolves
# via librccl's existing RPATH, the same entry that already resolves libamdhip64.
# This replaces the previous dlopen("libhsa-runtime64.so") which broke on runtime
# trees (e.g. TheRock pip wheels) that ship no unversioned developer symlink.
target_link_libraries(rccl PRIVATE   hsa-runtime64::hsa-runtime64)
target_link_libraries(rccl PRIVATE   ${SMI_LIBRARIES})
# librocm-core provides getROCmVersion() for reporting the runtime ROCm version.
if(ROCM_MAJOR_VERSION GREATER_EQUAL 6)
  find_package(rocm-core QUIET)
  if(TARGET rocm-core)
    target_link_libraries(rccl PRIVATE rocm-core)
  else()
    find_library(ROCM_CORE_LIB NAMES rocm-core
      HINTS "${ROCMCORE_PATH}" "${ROCM_PATH}"
      PATH_SUFFIXES lib lib64)
    if(NOT ROCM_CORE_LIB)
      message(FATAL_ERROR "Could not find librocm-core")
    endif()
    target_link_libraries(rccl PRIVATE ${ROCM_CORE_LIB})
  endif()
endif()
# Wrap fmt in $<BUILD_INTERFACE:...> so it's only used while building rccl
# and is omitted from the exported rccl-targets export set. Without this,
# a fmt-header-only target leaks into rccl's link interface and breaks
# install(EXPORT) for static builds.
target_link_libraries(rccl PRIVATE $<BUILD_INTERFACE:fmt::fmt-header-only>)
if(ENABLE_ROCSHMEM OR ENABLE_ROCSHMEM_GIN)
  # libhsakmt is a static archive. We link it as a plain library (not via
  # find_package(hsakmt) because the hsakmt-config.cmake is broken on many rocm
  # releases).
  # Used two ways below: ENABLE_ROCSHMEM links it alongside librocshmem.a (it's a
  # dependency of librocshmem.a); ENABLE_ROCSHMEM_GIN links it for anvil.cpp's
  # direct hsaKmt* calls. The symbols are absorbed into librccl.so so the
  # dependency does not propagate, and its drm/numa deps resolve at load time
  # via librccl's existing libhsa-runtime64 dependency.
  find_library(HSAKMT_LIBRARY NAMES hsakmt
    # Resolve to a full path: nothing on the link line supplies ${ROCM_PATH}/lib, so a bare
    # -lhsakmt would have no search path to resolve against.
    HINTS "${ROCM_PATH}"
    PATH_SUFFIXES lib lib64)
  if(NOT HSAKMT_LIBRARY)
    message(FATAL_ERROR "Could not find libhsakmt")
  endif()
endif()
if(ENABLE_ROCSHMEM)
  # librocshmem.a is compiled with -fgpu-rdc (relocatable device code).
  # --hip-link tells amdclang++ to perform the RDC device-link step as part
  # of the final librccl.so link. With the device linker that link is already
  # --hip-link, and rocSHMEM's device code joins RCCL's in its one image.
  # A static librccl.a already carries all of librocshmem.a in rccl_device.o, so
  # linking it again would export it to consumers and duplicate its symbols.
  if(NOT ENABLE_DEVICE_LINKER OR BUILD_SHARED_LIBS)
    target_link_libraries(rccl PRIVATE ${ROCSHMEM_LIBRARY})
  endif()
  target_link_libraries(rccl PRIVATE ${HSAKMT_LIBRARY})
  if(NOT ENABLE_DEVICE_LINKER)
    # Full target IDs, not bare names
    set(_rocshmem_offload_arch_flags "")
    foreach(_gpu_raw ${GPU_TARGETS})
      list(APPEND _rocshmem_offload_arch_flags "--offload-arch=${_gpu_raw}")
    endforeach()
    list(REMOVE_DUPLICATES _rocshmem_offload_arch_flags)
    target_link_options(rccl PRIVATE -fgpu-rdc --hip-link ${_rocshmem_offload_arch_flags})
  elseif(NOT TARGET rocshmem_ext AND EXISTS "${ROCSHMEM_LIBRARY}")
    # A pre-built rocSHMEM. The new-driver link takes device code only from new-driver
    # objects, so one built by ROCm 7.0's default old driver would leave its device
    # symbols undefined.
    execute_process(COMMAND "${DL_OBJDUMP}" --offloading "${ROCSHMEM_LIBRARY}"
      OUTPUT_VARIABLE _rocshmem_offloading ERROR_QUIET)
    if(NOT _rocshmem_offloading MATCHES "OFFLOADING IMAGE")
      message(FATAL_ERROR
        "${ROCSHMEM_LIBRARY} has no new-driver device code, which the device linker needs. "
        "Rebuild rocSHMEM with -DCMAKE_CXX_FLAGS=--offload-new-driver, or unset "
        "ROCSHMEM_INSTALL_DIR to let RCCL build it.")
    endif()
  endif()
elseif(ENABLE_ROCSHMEM_GIN)
  # GIN is self-contained: all rocshmem host code it needs is compiled directly
  # into librccl.so (SDMA and the GDA factory + mlx5 provider via src/gin).
  # Only real dependency: anvil.cpp calls hsaKmt* directly (see the HSAKMT_LIBRARY
  # detection above) so it must be added to librccl.so.
  target_link_libraries(rccl PRIVATE ${HSAKMT_LIBRARY})
endif()

## Set RCCL link options
## Find out available memory
execute_process(
  COMMAND bash "-c" "test -r /sys/fs/cgroup/memory.max && cat /sys/fs/cgroup/memory.max || echo"
  OUTPUT_VARIABLE memory_max_string)
if (${memory_max_string} MATCHES "^[0-9]+")
  math(EXPR detected_memory_gb "${memory_max_string} / (1024 * 1024 * 1024)")
else()
  execute_process(
    COMMAND bash "-c" "free | grep -o '[[:digit:]]*' | head -1"
    OUTPUT_VARIABLE memory_max_string)
  ## memory_max_string holds the free memory in KB
  if (${memory_max_string} MATCHES "^[0-9]+")
    math(EXPR detected_memory_gb "${memory_max_string} / (1024 * 1024)") ## KB to GB conversion
  else()
    cmake_host_system_information(RESULT memory_max_string QUERY AVAILABLE_PHYSICAL_MEMORY )
    math(EXPR detected_memory_gb "${memory_max_string} / 1024")
  endif()
endif()
set(RCCL_MAX_MEMORY ${detected_memory_gb} CACHE STRING "Maximum memory (in GB) during linking")
set(RCCL_MEMORY_PER_LINK_JOB 32 CACHE STRING "Memory (in GB) reserved for each linker job")
# Use the minimum of detected memory and user-specified memory
if (RCCL_MAX_MEMORY LESS detected_memory_gb)
  set(memory_in_gb ${RCCL_MAX_MEMORY})
else()
  set(memory_in_gb ${detected_memory_gb})
endif()

## Reserve 16GB for each linker job. Limit max number of linker jobs to 16
if (HAVE_PARALLEL_JOBS)
  math(EXPR num_linker_jobs "(${memory_in_gb} + ${RCCL_MEMORY_PER_LINK_JOB} - 1) / ${RCCL_MEMORY_PER_LINK_JOB}")
  if (${num_linker_jobs} GREATER_EQUAL "16")
    set(num_linker_jobs "16")
  elseif (${num_linker_jobs} LESS_EQUAL "0")
    set(num_linker_jobs "1")
  endif()
  message(STATUS "Use ${num_linker_jobs} jobs for linking")
  target_link_options(rccl PRIVATE -parallel-jobs=${num_linker_jobs})       # Use multiple threads to link
endif()
if(BUILD_ADDRESS_SANITIZER)
  target_link_options(rccl PRIVATE -fuse-ld=lld)
  if(NOT ENABLE_DEVICE_LINKER)
    ## ---- ASAN device-link acceleration ----------------------------------------
    ## With -fgpu-rdc, the offload linker merges device bitcode from all object
    ## files and performs full LTO (optimization + codegen) for each GPU target.
    ## --lto-O0 + --lto-CGO0: skip LTO optimization and backend optimization.
    ## --------------------------------------------------------------------------
    target_link_options(rccl PRIVATE "SHELL:-Xoffload-linker --lto-O0")
    target_link_options(rccl PRIVATE "SHELL:-Xoffload-linker --lto-CGO0")
  endif()
endif()
if(CMAKE_BUILD_SUBTYPE MATCHES "DebugFast" AND NOT ENABLE_DEVICE_LINKER)
  target_link_options(rccl PRIVATE "SHELL:-Xoffload-linker --lto-O0")
  target_link_options(rccl PRIVATE "SHELL:-Xoffload-linker --lto-CGO0")
endif()
if(TIMETRACE)
  target_link_options(rccl PRIVATE -ftime-trace)
endif()

# .hip_fatbin tail-placement linker script.
#
# Splices the merged .hip_fatbin output section to the end of librccl.so via
# lld's INSERT AFTER directive (the default linker script is preserved).
# Keeps text<->data distances small so host PC32/PLT32/GOTPCRELX/32S
# relocations stay in range when the bundled device image grows past
# INT32_MAX.  Applies to the host link only; the offload device-link does
# not see the script, so it works identically for ENABLE_DEVICE_LINKER=ON
# (custom pipeline) and OFF (-fgpu-rdc --hip-link).  No-op for static builds
# (which go through --emit-static-lib and never run ld).
if(BUILD_SHARED_LIBS AND RCCL_HIP_FATBIN_AT_TAIL)
  set(_rccl_fatbin_script "${PROJECT_SOURCE_DIR}/cmake/linker_scripts/hip_fatbin_tail.ld")
  if(NOT EXISTS "${_rccl_fatbin_script}")
    message(FATAL_ERROR "RCCL_HIP_FATBIN_AT_TAIL=ON but linker script not found: ${_rccl_fatbin_script}")
  endif()
  target_link_options(rccl PRIVATE "LINKER:-T,${_rccl_fatbin_script}")
  set_property(TARGET rccl APPEND PROPERTY LINK_DEPENDS "${_rccl_fatbin_script}")
  message(STATUS "RCCL: .hip_fatbin will be placed at end of librccl.so (${_rccl_fatbin_script})")

  # Post-build safety check: parse the ELF section table and confirm the
  # host sections (everything except the inert .hip_fatbin spacer) fit within
  # a 2 GiB window, which is the exact condition for small-code-model host
  # relocations (PC32/PLT32/GOTPCRELX/32S) to stay in range.  Fails the build
  # if the window exceeds 2 GiB -- e.g. if the linker silently ignored the
  # tail-placement script -- so the regression is caught here rather than as
  # a confusing relocation overflow once the fatbin grows.  Skips cleanly on
  # non-x86-64 hosts.
  add_custom_command(TARGET rccl POST_BUILD
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/cmake/scripts/check_hip_fatbin_tail.py
            $<TARGET_FILE:rccl>
    COMMENT "Verifying host sections stay within 2 GiB of each other in librccl.so"
    VERBATIM
  )
endif()

if(NOT BUILD_SHARED_LIBS)
  message(STATUS "Building static RCCL library")
else()
  message(STATUS "Building shared RCCL library")
endif()
if (HAVE_KERNARG_PRELOAD AND NOT ENABLE_DEVICE_LINKER AND NOT DISABLE_KERNARG_PRELOAD)
  target_link_options(rccl PRIVATE "SHELL:-Xoffload-linker -mllvm=-amdgpu-kernarg-preload-count=16")
endif()

## Track linking time
set(_rccl_link_launcher "${CMAKE_COMMAND} -E time")
if(ENABLE_DEVICE_LINKER AND ENABLE_COMPRESS)
  # The link bundles the device image. ROCm 7.0's clang fails that link under
  # --offload-compress (ld.lld: unknown argument '-compress'), while the bundler's
  # own switch works with every toolchain.
  set(_rccl_link_launcher "${CMAKE_COMMAND} -E env OFFLOAD_BUNDLER_COMPRESS=1 ${_rccl_link_launcher}")
endif()
set_property(TARGET rccl PROPERTY RULE_LAUNCH_LINK "${_rccl_link_launcher}")

## Setup librccl.so version
rocm_set_soversion(rccl "1.0")

if(NOT BUILD_SHARED_LIBS)
  # To create a static lib with `-fgpu-rdc`, you need `--emit-static-lib` and `--hip-link`.
  # You also need to invoke amdclang++ again to trigger GPU code generation.
  set(static_link_flags
    ${CXXFLAGS}
    --hip-link
    -fgpu-rdc
    --emit-static-lib
  )

  # Find all the libraries we need to link at link time to include them in the clang link
  # command line.
  get_target_property(rccl_libs rccl LINK_LIBRARIES)
  foreach(target ${rccl_libs})
    if(TARGET ${target})
      get_target_property(location ${target} LOCATION)
      if(location)
        LIST(APPEND static_link_flags -l${location})
      endif()
    endif()
  endforeach()

  foreach(target ${GPU_TARGETS})
    list(APPEND static_link_flags --offload-arch=${target})
  endforeach()
  list(JOIN static_link_flags " " flags_str)

  # Invoking amdclang++ this way will produce a static archive, so just override ARCHIVE_CREATE.
  set(CMAKE_CXX_ARCHIVE_CREATE "<CMAKE_CXX_COMPILER> ${flags_str} -o <TARGET> <OBJECTS>")
endif()

# Build RCCL RAS client executable
#==================================================================================================
message("Building rccl RAS client executable")

# client.cc gained calls to rasTimeoutFactorSec() in 2.31, so the standalone
# client needs its own copy of ras_param.cc; librccl does not export it. Building
# it with NCCL_RAS_CLIENT strips the debug/param dependencies, matching how
# upstream builds ras_param_client.o.
add_executable(rcclras "${HIPIFY_DIR}/src/ras/client.cc" "${HIPIFY_DIR}/src/ras/ras_param.cc")
target_compile_definitions(rcclras PRIVATE NCCL_RAS_CLIENT)

target_include_directories(rcclras PRIVATE ${PROJECT_BINARY_DIR}/include)
target_include_directories(rcclras PRIVATE ${HIPIFY_DIR}/src)
target_include_directories(rcclras PRIVATE ${HIPIFY_DIR}/src/include)

target_link_libraries(rcclras PRIVATE hip::host)
target_link_libraries(rcclras PRIVATE dl)

if(BUILD_SHARED_LIBS)
  target_link_libraries(rcclras PRIVATE rccl hip::device)
else()
  add_dependencies(rcclras rccl)
  target_link_libraries(rcclras PRIVATE dl rt -lrccl -L${CMAKE_CURRENT_BINARY_DIR} -lamdhip64 -L${ROCM_PATH}/lib)
endif()

# Export HIPIFY_DIR to parent scope for use in install rules
set(HIPIFY_DIR ${HIPIFY_DIR} PARENT_SCOPE)
