// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/rj_vm.h"

#include "embedded_schema.h"
#include "rocjitsu/config/checkpoint.h"
#include "rocjitsu/config/topology_provider.h"
#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/private_kfd_fd.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/stats/statistics.h"
#include "rocjitsu/vm/amdgpu/cu/decoded_instruction_cache.h"
#include "rocjitsu/vm/amdgpu/legacy_address_space.h"
#include "rocjitsu/vm/amdgpu/partitioning.h"
#include "rocjitsu/vm/gpu_info.h"
#include "rocjitsu/vm/plugins/plugin_loader.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "rocjitsu/vm/soc.h"
#include "rocjitsu/vm/topology_assembly.h"

#include "rocjitsu/base/rj_compiler.h"
#include "util/diagnostic.h"
#include "util/log.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <memory>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace rocjitsu;

namespace {

void record_vm_exit(rj_vm_t *vm, const simdojo::ExitStatus &exit) {
  vm->stop_requested.store(true, std::memory_order_release);
  if (!vm->vm || !vm->vm->statistics()) {
    return;
  }
  const auto &statistics = vm->vm->statistics();
  statistics->value.mark_run_complete();
  const bool orderly = exit.reason == simdojo::ExitReason::EXIT_REQUEST &&
                       vm->statistics_orderly_stop.load(std::memory_order_acquire);
  if (exit.code != 0 || (exit.reason != simdojo::ExitReason::COMPLETED && !orderly) ||
      exit.cause == simdojo::ExitCause::MAX_TICKS ||
      exit.cause == simdojo::ExitCause::ACTIVE_PRIMARY_STALL) {
    statistics->value.mark_incomplete();
  }
  for (uint32_t gpu = 0; gpu < vm->vm->num_socs(); ++gpu) {
    vm->vm->soc(gpu)->mark_statistics_incomplete_if_pending();
  }
}

void shutdown_plugin_group(rj_vm_t *vm) {
  // Host API preconditions keep this outside the simulation-callback interval:
  // either execution has not started, or the engine workers have stopped and
  // joined. callback_mutex_ is intentionally not lifecycle synchronization.
  if (vm && vm->soc && vm->plugin_group_active.exchange(false, std::memory_order_acq_rel)) {
    vm->soc->plugin_group().onShutdown();
  }
}

Sysfs::PeerLinks peer_discovery(const config::LoadedConfig &loaded, const VirtualMachine &vm,
                                bool daemon) {
  if (!loaded.system_graph.explicit_manifest) {
    return Sysfs::PeerLinks::LegacyXgmi;
  }
  const uint64_t n = vm.num_socs();
  // libhsakmt includes even NoPeerToPeerDMA links in the default VRAM
  // map. Keep local allocations owner-only unless the manifest opts in.
  if (!loaded.system_graph.advertise_sdma_peer_links || !daemon ||
      loaded.exec_mode != simdojo::ExecMode::FUNCTIONAL || n < 2 ||
      std::ranges::any_of(loaded.devices, [](const auto &dev) { return !dev.num_sdma_engines; })) {
    return Sysfs::PeerLinks::None;
  }
  // Sysfs advertises every peer. The installed projection contains at most
  // one route per unordered pair, excluding ambiguous and remote paths.
  const auto routes = vm.peer_routes().routes();
  if (routes.size() != n * (n - 1) / 2 || !std::ranges::all_of(routes, [](const auto &route) {
        return route.hop_classes.size() == 1 &&
               route.hop_classes.front() == config::SystemLinkClass::InfinityFabric;
      })) {
    return Sysfs::PeerLinks::None;
  }
  return Sysfs::PeerLinks::Pcie;
}

rj_status_t create_from_loaded(config::LoadedConfig &loaded, rj_vm_mode_t mode, rj_vm_t **handle,
                               util::DiagnosticEmitter emit_error,
                               rj_status_t admission_failure_status) {
  if (!loaded.soc()) {
    return ROCJITSU_STATUS_ERROR;
  }

  auto s = std::make_unique<rj_vm_t>();
  s->soc = loaded.soc();
  auto num_xcds = s->soc->num_xcds();
  std::vector<SoC *> partition_socs;
  partition_socs.reserve(loaded.extra_gpu_builds.size() + 1);
  partition_socs.push_back(s->soc);
  if (loaded.num_gpus > 1) {
    for (auto &eb : loaded.extra_gpu_builds) {
      if (auto *extra_soc = dynamic_cast<SoC *>(eb.root.get())) {
        partition_socs.push_back(extra_soc);
      }
    }
  }
  loaded.apply_cpu_dispatch_threads();
  // XCD partitions (config num_threads): run each XCD on its own engine
  // partition/thread so the XCDs execute concurrently across their separate L2s.
  const uint32_t num_threads_requested = loaded.engine_config.num_threads;
  const uint32_t num_threads_used =
      amdgpu::clamp_xcd_partition_count(partition_socs, num_threads_requested);
  if (num_threads_used != num_threads_requested) {
    util::Logger::warn("num_threads clamped: requested=", num_threads_requested,
                       ", effective=", num_threads_used);
  }
  loaded.engine_config.num_threads = num_threads_used;
  bool serve = (mode == RJ_VM_MODE_LOCAL || mode == RJ_VM_MODE_DAEMON);
  bool daemon = (mode == RJ_VM_MODE_DAEMON);
  if (serve) {
    loaded.engine_config.max_ticks = 0;
    loaded.engine_config.await_primaries = true;
  }

  s->engine_config = loaded.engine_config;
  s->engine = std::make_unique<simdojo::SimulationEngine>(loaded.engine_config);

  auto machine =
      assemble_virtual_machine_topology(loaded, s->engine->topology(), daemon, emit_error);
  if (machine.failed()) {
    return admission_failure_status;
  }
  s->vm = machine.value();
  if (num_threads_used > 1 && !amdgpu::partition_topology_by_xcds(
                                  s->engine->topology(), partition_socs, num_threads_used)) {
    emit_error.emit() << "multi-threaded VM requires at least one XCD";
    return admission_failure_status;
  }
  if (s->engine->create(emit_error).failed()) {
    return admission_failure_status;
  }

  // dispatch_wf() cannot enqueue work while a restored component tree is
  // detached from an engine. Once create() has assigned partitions and event
  // queues, resume any resident waves reconstructed from a checkpoint. The
  // schedule_work() guards make this a no-op for ordinary idle configurations.
  for (uint32_t i = 0; i < s->vm->num_socs(); ++i) {
    for (auto *cu : s->vm->soc(i)->all_cus()) {
      if (!cu->is_idle()) {
        cu->schedule_work();
      }
    }
  }

  if (serve) {
    s->engine->register_as_primary();
    const bool topology_ready =
        !loaded.devices.empty()
            ? s->vm->driver()->setup_topology(loaded.devices, num_xcds,
                                              peer_discovery(loaded, *s->vm, daemon),
                                              loaded.system_graph.explicit_manifest, loaded.pci)
            : s->vm->driver()->setup_topology(loaded.device, num_xcds, loaded.pci);
    // An embedded host needs only the in-memory device table. An
    // inherited hard file-size limit can prevent writing the topology,
    // while keeper-backed shared memory still works.
    if (!topology_ready && (rocjitsu::PrivateKfdFd::observes_replacements() ||
                            !s->vm->driver()->topology().metadata_limited())) {
      emit_error.emit() << "failed to generate simulated KFD topology";
      return ROCJITSU_STATUS_ERROR;
    }
    // Embedded hosts address processes by ID. They need no synthetic fd,
    // and their native dup2/dup3 calls bypass our ownership tracking.
    if (!s->vm->driver()->open_local_process()) {
      emit_error.emit() << "failed to open simulated KFD process";
      return ROCJITSU_STATUS_ERROR;
    }
  }

  s->vm->log_arithmetic_policy();
  s->loaded = std::move(loaded);
  *handle = s.release();
  return ROCJITSU_STATUS_SUCCESS;
}

bool reconstruct_embedded_pointers(uint32_t cmd, void *arg, size_t arg_size, size_t total_size) {
  if (total_size < arg_size) {
    return false;
  }
  auto *extra = static_cast<uint8_t *>(arg) + arg_size;
  const size_t inline_size = total_size - arg_size;
  auto has_entries = [inline_size](size_t count, size_t entry_size) {
    return entry_size == 0 || count <= inline_size / entry_size;
  };
  switch (cmd) {
  case AMDKFD_IOC_SET_CU_MASK: {
    auto *args = static_cast<kfd_ioctl_set_cu_mask_args *>(arg);
    if (args->num_cu_mask == 0 || args->num_cu_mask % 32 != 0 ||
        !has_entries(std::min(args->num_cu_mask, 1024u) / 32, sizeof(uint32_t))) {
      return false;
    }
    args->cu_mask_ptr = reinterpret_cast<uint64_t>(extra);
    break;
  }
  case AMDKFD_IOC_WAIT_EVENTS: {
    auto *args = static_cast<kfd_ioctl_wait_events_args *>(arg);
    if (!has_entries(args->num_events, sizeof(kfd_event_data))) {
      return false;
    }
    if (args->num_events > 0) {
      args->events_ptr = reinterpret_cast<uint64_t>(extra);
    }
    break;
  }
  case AMDKFD_IOC_MAP_MEMORY_TO_GPU:
  case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: {
    auto *args = static_cast<kfd_ioctl_map_memory_to_gpu_args *>(arg);
    if (!has_entries(args->n_devices, sizeof(uint32_t))) {
      return false;
    }
    if (args->n_devices > 0) {
      args->device_ids_array_ptr = reinterpret_cast<uint64_t>(extra);
    }
    break;
  }
  case AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: {
    auto *args = static_cast<kfd_ioctl_get_process_apertures_new_args *>(arg);
    if (!has_entries(args->num_of_nodes, sizeof(kfd_process_device_apertures))) {
      return false;
    }
    if (args->num_of_nodes > 0) {
      args->kfd_process_device_apertures_ptr = reinterpret_cast<uint64_t>(extra);
    }
    break;
  }
  case AMDKFD_IOC_DBG_TRAP: {
    auto *args = static_cast<kfd_ioctl_dbg_trap_args *>(arg);
    switch (args->op) {
    case KFD_IOC_DBG_TRAP_ENABLE: {
      const size_t required =
          std::min(static_cast<size_t>(args->enable.rinfo_size), sizeof(kfd_runtime_info));
      if (required > inline_size) {
        return false;
      }
      if (required > 0) {
        args->enable.rinfo_ptr = reinterpret_cast<uint64_t>(extra);
      }
      break;
    }
    case KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT:
      if (!has_entries(args->device_snapshot.num_devices, args->device_snapshot.entry_size)) {
        return false;
      }
      if (args->device_snapshot.num_devices > 0 && args->device_snapshot.snapshot_buf_ptr != 0) {
        args->device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(extra);
      }
      break;
    case KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT:
      if (!has_entries(args->queue_snapshot.num_queues, args->queue_snapshot.entry_size)) {
        return false;
      }
      if (args->queue_snapshot.num_queues > 0 && args->queue_snapshot.snapshot_buf_ptr != 0) {
        args->queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(extra);
      }
      break;
    case KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO:
      if (args->query_exception_info.info_size > inline_size) {
        return false;
      }
      if (args->query_exception_info.info_size > 0 && args->query_exception_info.info_ptr != 0) {
        args->query_exception_info.info_ptr = reinterpret_cast<uint64_t>(extra);
      }
      break;
    case KFD_IOC_DBG_TRAP_SUSPEND_QUEUES:
      if (!has_entries(args->suspend_queues.num_queues, sizeof(uint32_t))) {
        return false;
      }
      if (args->suspend_queues.num_queues > 0 && args->suspend_queues.queue_array_ptr != 0) {
        args->suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(extra);
      }
      break;
    case KFD_IOC_DBG_TRAP_RESUME_QUEUES:
      if (!has_entries(args->resume_queues.num_queues, sizeof(uint32_t))) {
        return false;
      }
      if (args->resume_queues.num_queues > 0 && args->resume_queues.queue_array_ptr != 0) {
        args->resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(extra);
      }
      break;
    default:
      break;
    }
    break;
  }
  default:
    break;
  }
  return true;
}

} // namespace

rj_status_t rj_vm_create(const char *json_path, rj_vm_mode_t mode, rj_vm_t **vm) {
  return rj_vm_create_for_node(json_path, nullptr, mode, vm);
}

rj_status_t rj_vm_create_for_node(const char *json_path, const char *node_id, rj_vm_mode_t mode,
                                  rj_vm_t **vm) {
  if (!json_path || !vm) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  util::StringDiagnostic diagnostic;
  auto loaded = config::load_config_for_node(json_path, rocjitsu::kEmbeddedSchema,
                                             node_id ? node_id : "", diagnostic.emitter());
  if (loaded.failed()) {
    util::Logger::warn("rj_vm_create_for_node failed: ", diagnostic.message());
    return ROCJITSU_STATUS_INVALID_FILE;
  }
  const auto status = create_from_loaded(loaded.value(), mode, vm, diagnostic.emitter(),
                                         ROCJITSU_STATUS_INVALID_FILE);
  if (status != ROCJITSU_STATUS_SUCCESS && !diagnostic.message().empty()) {
    util::Logger::warn("rj_vm_create_for_node failed: ", diagnostic.message());
  }
  return status;
}

rj_status_t rj_vm_create_from_string(const char *json, rj_vm_mode_t mode, rj_vm_t **vm) {
  return rj_vm_create_from_string_for_node(json, nullptr, mode, vm);
}

rj_status_t rj_vm_create_from_string_for_node(const char *json, const char *node_id,
                                              rj_vm_mode_t mode, rj_vm_t **vm) {
  if (!json || !vm) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  util::StringDiagnostic diagnostic;
  auto loaded = config::load_config_from_string_for_node(
      json, rocjitsu::kEmbeddedSchema, node_id ? node_id : "", diagnostic.emitter());
  if (loaded.failed()) {
    util::Logger::warn("rj_vm_create_from_string_for_node failed: ", diagnostic.message());
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  const auto status = create_from_loaded(loaded.value(), mode, vm, diagnostic.emitter(),
                                         ROCJITSU_STATUS_INVALID_ARGUMENT);
  if (status != ROCJITSU_STATUS_SUCCESS && !diagnostic.message().empty()) {
    util::Logger::warn("rj_vm_create_from_string_for_node failed: ", diagnostic.message());
  }
  return status;
}

rj_status_t rj_vm_load_plugins(rj_vm_t *vm, const char *config_json, const char *plugin_dir) {
  if (!vm || !config_json) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  if (!vm->soc) {
    return ROCJITSU_STATUS_ERROR;
  }
  util::StringDiagnostic diagnostic;
  util::FailureOr<std::shared_ptr<ExecutionPluginGroup>> configured =
      PluginLoader::configure_plugin_group(config_json, plugin_dir ? plugin_dir : "",
                                           diagnostic.emitter());
  if (configured.failed()) {
    util::Logger::warn("rj_vm_load_plugins failed: ", diagnostic.message());
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  std::shared_ptr<ExecutionPluginGroup> group = std::move(configured).value();
  if (group->observes_register_hazards()) {
    bool compatible = true;
    vm->soc->for_each_cu([&](const amdgpu::ComputeUnitCore *cu) {
      compatible &= cu->config().memory_wait_diagnostics != amdgpu::MemoryWaitDiagnostics::Off &&
                    cu->config().xcnt_diagnostics == amdgpu::MemoryWaitDiagnostics::Off;
    });
    if (!compatible) {
      util::Logger::warn("rj_vm_load_plugins failed: register-hazard observers require "
                         "ordinary wait checking enabled and XCNT disabled on every CU; "
                         "use --wait-checking=on");
      return ROCJITSU_STATUS_INVALID_ARGUMENT;
    }
  }
  // rj_vm_load_plugins() is a pre-run operation, so replacing and initializing
  // the group cannot overlap simulation callbacks.
  shutdown_plugin_group(vm);
  vm->soc->set_plugin_group(group);
  group->onInit();
  vm->plugin_group_active.store(true, std::memory_order_release);
  return ROCJITSU_STATUS_SUCCESS;
}

void rj_vm_retain(rj_vm_t *vm) {
  if (vm) {
    vm->retain();
  }
}

void rj_vm_release(rj_vm_t *vm) {
  if (!vm) {
    return;
  }
  if (vm->release()) {
    delete vm;
  }
}

rj_status_t rj_vm_destroy_checked(rj_vm_t *vm) {
  if (!vm) {
    return ROCJITSU_STATUS_SUCCESS;
  }
  // The API requires an asynchronous host to stop and join rj_vm_run() first.
  // Close while the VM still owns the driver, so a refused dirty writeback
  // leaves the handle, plugins, and reference-count state intact for retry.
  if (vm->vm && vm->vm->driver() && rj_vm_close_all_devices(vm) != ROCJITSU_STATUS_SUCCESS) {
    return ROCJITSU_STATUS_ERROR;
  }
  shutdown_plugin_group(vm);
  if (vm->destroy()) {
    delete vm;
  }
  return ROCJITSU_STATUS_SUCCESS;
}

void rj_vm_destroy(rj_vm_t *vm) {
  if (rj_vm_destroy_checked(vm) != ROCJITSU_STATUS_SUCCESS) {
    util::Logger::warn("rj_vm_destroy retained VM after failed process close: ",
                       std::strerror(errno));
  }
}

rj_status_t rj_vm_step(rj_vm_t *vm, int *active) {
  if (!vm) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  if (!vm->soc) {
    return ROCJITSU_STATUS_ERROR;
  }
  if (vm->engine_config.num_threads != 1) {
    return ROCJITSU_STATUS_UNSUPPORTED;
  }

  const amdgpu::LegacyAddressSpace::ScopedPteCache translation_cache;
  const SimulatedKfd::ScopedIngressCache ingress_cache;
  const amdgpu::GpuVmAccessBatchGuard::ScopedCache execution_cache;
  bool any_active = vm->engine->step();
  if (!any_active) {
    record_vm_exit(vm, vm->engine->last_exit());
  }
  if (vm->engine->exit_code() != 0) {
    return ROCJITSU_STATUS_ERROR;
  }
  if (active) {
    *active = any_active ? 1 : 0;
  }
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_run(rj_vm_t *vm, uint64_t *ticks_executed) {
  if (!vm) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  if (!vm->soc) {
    return ROCJITSU_STATUS_ERROR;
  }

  const amdgpu::LegacyAddressSpace::ScopedPteCache translation_cache;
  const SimulatedKfd::ScopedIngressCache ingress_cache;
  const amdgpu::GpuVmAccessBatchGuard::ScopedCache execution_cache;
  auto exit = vm->engine->run_with_worker_scope<amdgpu::WorkerDecodeCacheScope>();
  record_vm_exit(vm, exit);

  if (ticks_executed) {
    *ticks_executed = exit.tick;
  }

  // shutdown() joins all engine workers before plugin state is torn down.
  vm->engine->shutdown();
  shutdown_plugin_group(vm);
  return (exit.code == 0) ? ROCJITSU_STATUS_SUCCESS : ROCJITSU_STATUS_ERROR;
}

void rocjitsu::request_vm_shutdown(rj_vm_t *vm, const char *reason) {
  if (!vm || !vm->engine) {
    return;
  }
  // A component can stop the engine directly before run() reports its exit.
  if (vm->stop_requested.exchange(true, std::memory_order_acq_rel) || vm->engine->is_stopping()) {
    return;
  }
  config::drain_topology(std::as_const(*vm->engine).topology());
  if (vm->engine->is_stopping()) {
    return;
  }
  vm->statistics_orderly_stop.store(true, std::memory_order_release);
  vm->engine->request_exit(reason ? reason : "orderly shutdown");
}

void rj_vm_request_exit(rj_vm_t *vm, const char *reason) {
  if (!vm || !vm->engine) {
    return;
  }
  vm->stop_requested.store(true, std::memory_order_release);
  if (vm->vm && vm->vm->statistics()) {
    vm->vm->statistics()->value.mark_incomplete();
  }
  vm->engine->request_exit(reason ? reason : "shutdown");
}

rj_status_t rj_vm_save_checkpoint(const rj_vm_t *vm, const char *path, uint64_t tick) {
  if (!vm || !path) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  if (!vm->soc) {
    return ROCJITSU_STATUS_ERROR;
  }
  // The checkpoint format and restore path contain one SoC. Reject before
  // opening the output file rather than silently dropping other GPU state.
  if (vm->vm && vm->vm->num_socs() > 1) {
    return ROCJITSU_STATUS_UNSUPPORTED;
  }
  auto engine_config = vm->engine_config;
  if (engine_config.num_threads == vm->loaded.execution_threads.engines) {
    engine_config.num_threads = vm->loaded.requested_engine_threads;
  }
  util::StringDiagnostic diagnostic;
  if (config::save_checkpoint(path, *vm->soc, tick, engine_config, vm->loaded.cpu_dispatch_threads,
                              diagnostic.emitter(), vm->loaded.cpu_thread_budget,
                              vm->loaded.thread_allocations, vm->loaded.legacy_auto_dispatch,
                              vm->loaded.async_helper_threads)
          .failed()) {
    util::Logger::warn("rj_vm_save_checkpoint failed: ", diagnostic.message());
    return ROCJITSU_STATUS_ERROR;
  }
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_restore_checkpoint(const char *path, rj_vm_t **vm) {
  if (!path || !vm) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  util::StringDiagnostic diagnostic;
  util::FailureOr<config::LoadedConfig> loaded =
      config::restore_checkpoint(path, diagnostic.emitter());
  if (loaded.failed()) {
    util::Logger::warn("rj_vm_restore_checkpoint failed: ", diagnostic.message());
    return ROCJITSU_STATUS_INVALID_FILE;
  }
  const auto status = create_from_loaded(loaded.value(), RJ_VM_MODE_DEFAULT, vm,
                                         diagnostic.emitter(), ROCJITSU_STATUS_INVALID_FILE);
  if (status != ROCJITSU_STATUS_SUCCESS && !diagnostic.message().empty()) {
    util::Logger::warn("rj_vm_restore_checkpoint failed: ", diagnostic.message());
  }
  return status;
}

namespace {

rj_status_t execute_impl(SimulatedKfd *driver, uint32_t process_id, rj_vm_cmd_t *cmd) {
  auto arg_size = _IOC_SIZE(cmd->cmd);
  if (!reconstruct_embedded_pointers(cmd->cmd, cmd->buf, arg_size, cmd->buf_size)) {
    cmd->result = -EINVAL;
    cmd->shared_handle = -1;
    return ROCJITSU_STATUS_SUCCESS;
  }

  // For DBG_TRAP ENABLE the debugger's notifier pipe arrives as an SCM_RIGHTS
  // fd in cmd->in_handle (already in the daemon's fd space). Substitute it for
  // the client-side fd number in the payload so the driver signals the right
  // pipe when a wave stops (the kernel receives the same fd via the ioctl). On
  // success the debug session takes ownership (cmd->in_handle cleared so the
  // transport does not close it); otherwise the transport reclaims it. Only
  // daemon mode transfers the fd; local mode passes the debugger's own fd
  // through the interposer and leaves cmd->in_handle at -1.
  //
  // The client-supplied dbg_fd is a number in the *client's* fd table and is
  // never trusted in the daemon's namespace. Overwrite it unconditionally for
  // ENABLE: with the transferred fd when one arrived via SCM_RIGHTS, otherwise
  // with KFD_INVALID_FD so the handler's fcntl() check rejects it. Leaving the
  // client's integer in place would let a client that omits the ancillary fd
  // point the session at an arbitrary daemon-owned descriptor (a confused-deputy
  // fd substitution).
  bool adopting_notifier = false;
  if (driver->daemon_mode() && cmd->cmd == AMDKFD_IOC_DBG_TRAP) {
    auto *dbg = static_cast<kfd_ioctl_dbg_trap_args *>(cmd->buf);
    if (dbg->op == KFD_IOC_DBG_TRAP_ENABLE) {
      if (cmd->in_handle >= 0) {
        dbg->enable.dbg_fd = static_cast<uint32_t>(cmd->in_handle);
        adopting_notifier = true;
      } else {
        dbg->enable.dbg_fd = KFD_INVALID_FD;
      }
    }
  }

  // Queue creation may translate GPU memory on the embedding thread. A
  // persistent TLS cache would retain this DSO until that host thread exits.
  const amdgpu::LegacyAddressSpace::ScopedPteCache translation_cache;
  const SimulatedKfd::ScopedIngressCache ingress_cache;
  cmd->result =
      driver->ioctl(process_id, cmd->cmd, cmd->buf, &cmd->in_mem_handle, cmd->in_proc_handle);
  cmd->shared_handle = -1;
  if (adopting_notifier && cmd->result == 0) {
    cmd->in_handle = -1;
  }

  if (cmd->cmd == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU && cmd->result == 0) {
    auto *alloc_args = static_cast<kfd_ioctl_alloc_memory_of_gpu_args *>(cmd->buf);
    cmd->shared_handle =
        driver->get_mmap_backing(process_id, static_cast<off_t>(alloc_args->mmap_offset));
  } else if (cmd->cmd == AMDKFD_IOC_IPC_IMPORT_HANDLE && cmd->result == 0) {
    auto *import_args = static_cast<kfd_ioctl_ipc_import_handle_args *>(cmd->buf);
    cmd->shared_handle =
        driver->get_mmap_backing(process_id, static_cast<off_t>(import_args->mmap_offset));
  }

  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t unmap_status(int result) {
  if (result == 0) {
    return ROCJITSU_STATUS_SUCCESS;
  }
  if (result < -1) {
    errno = -result;
  } else if (result != -1 || errno == 0) {
    errno = EIO;
  }
  return ROCJITSU_STATUS_ERROR;
}

} // namespace

rj_status_t rj_vm_execute(rj_vm_t *vm, rj_vm_cmd_t *cmd) {
  if (!vm || !cmd || !cmd->buf || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  auto *driver = vm->vm->driver();
  return execute_impl(driver, driver->local_process_id(), cmd);
}

rj_status_t rj_vm_execute_as(rj_vm_t *vm, uint32_t process_id, rj_vm_cmd_t *cmd) {
  if (!vm || !cmd || !cmd->buf || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  return execute_impl(vm->vm->driver(), process_id, cmd);
}

rj_status_t rj_vm_device_open(rj_vm_t *vm, rj_client_pid_t client_pid, uint32_t *process_id) {
  if (!vm || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  auto *drv = dynamic_cast<SimulatedKfd *>(vm->vm->driver());
  if (!drv) {
    return ROCJITSU_STATUS_ERROR;
  }
  // client_pid == 0 (local mode) maps to SimulatedKfd::open_process()'s
  // default; a nonzero client_pid enables daemon-mode process reuse and
  // cross-process memory access. Narrow the fixed-width public type to the
  // platform pid_t at the Linux daemon boundary.
  uint32_t pid = drv->open_process(static_cast<pid_t>(client_pid));
  if (pid == 0) {
    return ROCJITSU_STATUS_ERROR;
  }
  if (process_id) {
    *process_id = pid;
  }
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_device_close(rj_vm_t *vm, uint32_t process_id) {
  if (!vm || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  errno = 0;
  const int result =
      process_id == 0 ? vm->vm->driver()->close() : vm->vm->driver()->close(process_id);
  return unmap_status(result);
}

rj_status_t rj_vm_close_all_devices(rj_vm_t *vm) {
  if (!vm || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  errno = 0;
  return unmap_status(vm->vm->driver()->close_all_processes());
}

rj_status_t rj_vm_device_map(rj_vm_t *vm, rj_vm_map_t *map) {
  if (!vm || !map || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  auto *driver = vm->vm->driver();
  auto *result = driver->mmap(reinterpret_cast<void *>(map->addr), static_cast<size_t>(map->length),
                              static_cast<int>(map->prot), static_cast<int>(map->flags),
                              static_cast<off_t>(map->offset));
  map->mapped_addr = reinterpret_cast<uint64_t>(result);
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_device_map_as(rj_vm_t *vm, uint32_t process_id, rj_vm_map_t *map) {
  if (!vm || !map || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  auto *result = vm->vm->driver()->mmap(
      process_id, reinterpret_cast<void *>(map->addr), static_cast<size_t>(map->length),
      static_cast<int>(map->prot), static_cast<int>(map->flags), static_cast<off_t>(map->offset));
  // Capture errno HERE, immediately after the driver mmap, before any bookkeeping
  // syscall on the way back out can clobber it. Callers (the daemon RPC path) relay
  // this to the client rather than reading their own errno across the API boundary.
  map->map_errno = (result == MAP_FAILED) ? errno : 0;
  map->mapped_addr = reinterpret_cast<uint64_t>(result);
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_device_unmap(rj_vm_t *vm, rj_vm_unmap_t *unmap) {
  if (!vm || !unmap || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  errno = 0;
  const int result = vm->vm->driver()->munmap(reinterpret_cast<void *>(unmap->addr),
                                              static_cast<size_t>(unmap->length));
  return unmap_status(result);
}

rj_status_t rj_vm_device_unmap_as(rj_vm_t *vm, uint32_t process_id, rj_vm_unmap_t *unmap) {
  if (!vm || !unmap || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  errno = 0;
  const int result = vm->vm->driver()->munmap(process_id, reinterpret_cast<void *>(unmap->addr),
                                              static_cast<size_t>(unmap->length));
  return unmap_status(result);
}

rj_status_t rj_vm_gpu_id(rj_vm_t *vm, uint32_t *gpu_id) {
  if (!vm || !gpu_id || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  *gpu_id = vm->vm->driver()->gpu_id();
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_topology_path(rj_vm_t *vm, const char **path) {
  if (!vm || !path || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  *path = vm->vm->driver()->topology().path().c_str();
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_drm_path(rj_vm_t *vm, const char **path) {
  if (!vm || !path || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  *path = vm->vm->driver()->topology().drm_path().c_str();
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_gpu_info(rj_vm_t *vm, rj_vm_gpu_info_t *info) {
  return rj_vm_gpu_info_at(vm, 0, info);
}

rj_status_t rj_vm_gpu_count(rj_vm_t *vm, uint32_t *count) {
  if (!vm || !count || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  *count = vm->vm->driver()->num_gpus();
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_gpu_info_at(rj_vm_t *vm, uint32_t ordinal, rj_vm_gpu_info_t *info) {
  if (!vm || !info || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }

  const auto *gpu_ptr = vm->vm->driver()->gpu_info_at(ordinal);
  if (!gpu_ptr && ordinal == 0) {
    gpu_ptr = &vm->vm->driver()->topology().gpu_info();
  }
  if (!gpu_ptr) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  const auto &gpu = *gpu_ptr;
  *info = gpu_info_to_c(gpu);
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_get_shared_mem(rj_vm_t *vm, int64_t offset, rj_handle_t *handle) {
  if (!vm || !handle || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  *handle = vm->vm->driver()->get_mmap_backing(static_cast<off_t>(offset));
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_get_shared_mem_as(rj_vm_t *vm, uint32_t process_id, int64_t offset,
                                    rj_handle_t *handle) {
  if (!vm || !handle || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  *handle = vm->vm->driver()->get_mmap_backing(process_id, static_cast<off_t>(offset));
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_map_shared_mem(rj_handle_t handle, rj_vm_map_t *map) {
  if (!map) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  map->mapped_addr = reinterpret_cast<uint64_t>(MAP_FAILED);
  map->map_errno = EINVAL;
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  if ((map->flags & MAP_TYPE) != MAP_SHARED || (map->flags & ~kMemoryBackingMappingFlags) ||
      !map->length || map->offset < 0 || static_cast<uint64_t>(map->offset) % page ||
      map->length > SIZE_MAX - static_cast<uint64_t>(map->offset)) {
    return ROCJITSU_STATUS_ERROR;
  }
  // Borrowed shared mappings may precede every VM constructor.
  libc_passthrough().resolve();
  const auto mapping_lock = host_mapping_lock().lock_exclusive();
  if (check_memory_backing_size(handle, static_cast<size_t>(map->offset) +
                                            static_cast<size_t>(map->length)) != 0) {
    map->map_errno = errno;
    return ROCJITSU_STATUS_ERROR;
  }
  void *result =
      map_memory_backing(reinterpret_cast<void *>(map->addr), static_cast<size_t>(map->length),
                         static_cast<int>(map->prot), static_cast<int>(map->flags), handle,
                         static_cast<off_t>(map->offset));
  map->map_errno = result == MAP_FAILED ? errno : 0;
  map->mapped_addr = reinterpret_cast<uint64_t>(result);
  return result == MAP_FAILED ? ROCJITSU_STATUS_ERROR : ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_vm_dup_shared_mem_as(rj_vm_t *vm, uint32_t process_id, int64_t offset,
                                    rj_handle_t *handle) {
  if (!vm || !handle || !vm->vm || !vm->vm->driver()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  const auto duplicated = vm->vm->driver()->dup_mmap_memfd(process_id, static_cast<off_t>(offset));
  *handle = duplicated.value_or(-1);
  return duplicated && *duplicated < 0 ? ROCJITSU_STATUS_ERROR : ROCJITSU_STATUS_SUCCESS;
}
