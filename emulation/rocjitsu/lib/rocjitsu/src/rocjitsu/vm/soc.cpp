// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/soc.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/stats/execution_statistics.h"
#include "rocjitsu/vm/amdgpu/target_profile.h"
#include "util/result.h"

#include "rocjitsu/vm/amdgpu/compute_queue_binding_factory.h"

#include "simdojo/sim/simulation.h"
#include "simdojo/sim/topology.h"

#include <algorithm>
#include <cassert>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rocjitsu {
SoC::SoC(std::string name, amdgpu::GpuMemory *memory, rocjitsu::IsaFamily arch)
    : simdojo::CompositeComponent(std::move(name)), arch_(arch),
      gpu_vm_(amdgpu::gpu_target_profile(arch).page_tables),
      sdma_queue_scheduler_(gpu_vm_, cache_coherence_, amdgpu::gpu_target_profile(arch).sdma),
      queue_registry_(gpu_vm_), memory_(memory) {
  set_weight(0);
  [[maybe_unused]] const bool installed = install_internal_address_space(memory_);
  assert(installed && "fresh SoC must accept its internal GPU address space");
}

SoC::~SoC() { release_vm_resources(); }

amdgpu::MesEngine *SoC::mes_engine() {
  const auto *protocol = amdgpu::gpu_target_profile(arch_).mes;
  if (!protocol) {
    return nullptr;
  }
  if (!mes_engine_) {
    amdgpu::ComputeQueueBindingProvider &bindings = *this;
    mes_engine_ =
        std::make_unique<amdgpu::MesEngine>(gpu_vm_, queue_registry_, bindings, *protocol);
  }
  return mes_engine_.get();
}

void SoC::set_statistics(StatisticsSessionHandle session, uint32_t gpu_index) {
  if (session == statistics_ && gpu_index == statistics_gpu_index_) {
    return;
  }
  if (execution_statistics_) {
    execution_statistics_->onShutdown();
    [[maybe_unused]] const bool removed = plugin_group_->remove(execution_statistics_);
    assert(removed && "the installed statistics adapter must belong to its plugin group");
    execution_statistics_ = nullptr;
  }
  statistics_ = std::move(session);
  statistics_gpu_index_ = gpu_index;
  if (statistics_) {
    statistics_->value.register_gpu(gpu_index);
  }
  const auto scope = [&](std::string path) {
    return statistics_ ? statistics_->value.scope(std::move(path), gpu_index) : nullptr;
  };
  for (amdgpu::Xcd *xcd : xcds_) {
    if (amdgpu::L2Cache *cache = xcd->l2_cache()) {
      cache->set_statistics(scope(cache->full_path()));
    }
  }
  for (amdgpu::ComputeUnitCore *cu : all_cus()) {
    cu->set_statistics(scope(cu->full_path()));
    cu->l1_scalar().set_statistics(scope(cu->full_path() + ".l1_scalar"));
    cu->l1_vector().set_statistics(scope(cu->full_path() + ".l1_vector"));
  }
  // Republish the retained user group even when removal made statistics disabled.
  std::shared_ptr<ExecutionPluginGroup> group = std::move(plugin_group_);
  set_plugin_group(std::move(group));
}

bool SoC::has_pending_statistics_work(std::optional<uint32_t> process_id,
                                      std::optional<uint32_t> queue_id) {
  if (!statistics_) {
    return false;
  }
  bool pending = sdma_queue_scheduler_.has_pending_statistics_work(process_id, queue_id);
  for_each_cp([&](amdgpu::CommandProcessor *cp) {
    pending |= cp->has_pending_statistics_work(process_id, queue_id);
  });
  for (const amdgpu::ComputeUnitCore *cu : all_cus()) {
    if (process_id ? cu->has_active_wfs_for_process(*process_id, queue_id) : cu->has_active_wfs()) {
      return true;
    }
  }
  return pending;
}

void SoC::mark_statistics_incomplete_if_pending(std::optional<uint32_t> process_id,
                                                std::optional<uint32_t> queue_id) {
  if (has_pending_statistics_work(process_id, queue_id)) {
    statistics_->value.mark_incomplete();
  }
}

void SoC::release_vm_resources() {
  if (vm_resources_released_) {
    return;
  }
  vm_resources_released_ = true;

  // Composite children (including CPs) may be adopted by VirtualMachine.
  // Release every child-held VM lease before either owner's child list starts
  // destroying components, while gpu_vm_ is still alive.
  if (mes_engine_) {
    (void)mes_engine_->teardown_queues();
  }
  queue_registry_.close_all();
  for_each_cp([](amdgpu::CommandProcessor *cp) { cp->shutdown(); });
  sdma_queue_scheduler_.shutdown();
  for (amdgpu::ComputeUnitCore *cu : all_cus()) {
    cu->finish_statistics();
  }
  if (execution_statistics_) {
    execution_statistics_->onShutdown();
  }
}

util::Result SoC::add_xcd(amdgpu::Xcd *xcd, util::DiagnosticEmitter emit_error) {
  if (xcd == nullptr) {
    return emit_error.emit() << "cannot add a null XCD";
  }
  // The domain is non-null by construction; null is the setter's only failure.
  (void)xcd->set_coherence_domain(cache_coherence_);
  if (xcd->l2_cache()) {
    xcd->l2_cache()->set_legacy_maintenance_memory(memory_);
    xcd->l2_cache()->set_legacy_maintenance_vm(&gpu_vm_);
    xcd->l2_cache()->set_gpu_vm(&gpu_vm_);
  }
  if (amdgpu::CommandProcessor *cp = xcd->command_processor()) {
    cp->set_gpu_vm(&gpu_vm_, internal_address_space_);
  }
  // GWS is device-global: share one store across every XCD so a dispatch that
  // fans out across XCDs still rendezvouses (see GwsDevice). Supersedes the XCD's
  // standalone default store. The XCD's CUs are already attached by this point.
  [[maybe_unused]] const util::Result wired = xcd->adopt_gws_store(gws_device_);
  assert(wired.succeeded() && "XCDs must accept the SoC's GWS store before execution");
  xcd->set_xcc_id(static_cast<uint32_t>(xcds_.size()));
  xcds_.push_back(xcd);
  return util::Result::success();
}

void SoC::wire_gws_to_xcds() {
  // Only the full constructor calls this helper, before any CU can execute.
  for (amdgpu::Xcd *xcd : xcds_) {
    [[maybe_unused]] const util::Result wired = xcd->adopt_gws_store(gws_device_);
    assert(wired.succeeded() && "XCDs must accept the SoC's GWS store before execution");
  }
}

util::Result SoC::add_iod(amdgpu::Iod *iod, util::DiagnosticEmitter emit_error) {
  if (iod == nullptr) {
    return emit_error.emit() << "cannot add a null IOD";
  }
  // The domain is non-null by construction; null is the setter's only failure.
  (void)iod->set_coherence_domain(cache_coherence_);
  iod->set_gpu_vm(&gpu_vm_);
  iod->set_legacy_maintenance_memory(memory_);
  iod->msc()->set_legacy_maintenance_vm(&gpu_vm_);
  iods_.push_back(iod);
  return util::Result::success();
}

bool SoC::install_internal_address_space(amdgpu::GpuMemory *memory) {
  const bool internal_registered =
      internal_address_space_ && gpu_vm_.lookup(internal_address_space_).has_value();
  if (memory == memory_ && (memory == nullptr || internal_registered)) {
    return true;
  }
  if (memory_ != nullptr && memory != memory_) {
    return false;
  }
  if (!internal_registered) {
    internal_address_space_ = {};
    internal_memory_access_.reset();
  }
  const std::size_t expected_address_spaces = internal_registered ? 1 : 0;
  if (gpu_vm_.active_address_spaces() != expected_address_spaces) {
    return false;
  }
  if (queue_registry_.active_queues() != 0 || sdma_queue_scheduler_.active_queues() != 0) {
    return false;
  }
  for (const amdgpu::Xcd *xcd : xcds_) {
    const amdgpu::CommandProcessor *cp = xcd->command_processor();
    if (cp != nullptr && cp->has_registered_queues()) {
      return false;
    }
  }
  if (internal_registered && !gpu_vm_.unregister_address_space(internal_address_space_)) {
    return false;
  }

  memory_ = memory;
  internal_memory_access_.reset();
  internal_address_space_ = {};
  if (memory_ != nullptr) {
    internal_memory_access_ = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*memory_);
    internal_address_space_ = gpu_vm_.register_unrouted_address_space(
        0, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), internal_memory_access_, {},
        true);
    if (!internal_address_space_) {
      internal_memory_access_.reset();
      memory_ = nullptr;
      return false;
    }
  }
  return true;
}

bool SoC::set_memory(amdgpu::GpuMemory *memory) {
  if (!install_internal_address_space(memory)) {
    return false;
  }
  for (amdgpu::Xcd *xcd : xcds_) {
    if (xcd->l2_cache()) {
      xcd->l2_cache()->set_legacy_maintenance_memory(memory_);
      xcd->l2_cache()->set_legacy_maintenance_vm(&gpu_vm_);
      xcd->l2_cache()->set_gpu_vm(&gpu_vm_);
    }
    if (amdgpu::CommandProcessor *cp = xcd->command_processor()) {
      cp->set_gpu_vm(&gpu_vm_, internal_address_space_);
    }
  }
  for (amdgpu::Iod *iod : iods_) {
    iod->set_legacy_maintenance_memory(memory_);
    iod->msc()->set_legacy_maintenance_vm(&gpu_vm_);
  }
  // Create a standalone HBM controller for the config-loader path where the
  // configured factory (which creates it) was not used.
  if (memory && !hbm_standalone_ && iods_.empty()) {
    hbm_standalone_ = std::make_unique<amdgpu::HbmController>(memory, &gpu_vm_);
  }
  return true;
}

void SoC::wire_backing(simdojo::Topology &topo) {
  if (!hbm_standalone_) {
    return;
  }
  for (auto *x : xcds_) {
    if (!x->l2_cache()) {
      continue;
    }
    auto *l2_req = x->l2_cache()->req_port();
    if (l2_req->link() == nullptr) {
      auto *hbm_cpl = hbm_standalone_->create_cpl_port(x->name());
      auto *link = topo.add_link(l2_req, hbm_cpl, /*latency=*/1);
      link->set_exec_mode(exec_mode_);
    }
  }
}

std::unique_ptr<SoC> SoC::create(std::string name, const Config &config,
                                 util::DiagnosticEmitter emit_error) {
  auto soc = std::make_unique<SoC>(std::move(name), nullptr, config.arch);
  if (soc->configure(config, emit_error).failed()) {
    return nullptr;
  }
  return soc;
}

util::Result SoC::configure(const Config &config, util::DiagnosticEmitter emit_error) {
  const auto &se = config.xcd.shader_engine;
  const uint32_t slots = se.compute_unit.num_wf_slots;
  const uint32_t stride = config.scratch_slots_per_cu ? config.scratch_slots_per_cu : slots;
  if (se.num_compute_units &&
      !amdgpu::ComputeUnitCore::scratch_id_range_fits(se.num_compute_units - 1, stride, slots)) {
    return emit_error.emit() << "Scratch ID range exceeds uint32 for shader engine";
  }
  exec_mode_ = config.exec_mode;
  set_weight(0); // Structural container, not a work-producing component.
  auto soc_name = this->name();

  // GPU memory is shared across all XCDs.
  auto mem = std::make_unique<amdgpu::GpuMemory>("vram");
  memory_ = mem.get();
  add_child(std::move(mem));
  [[maybe_unused]] const bool installed = install_internal_address_space(memory_);
  assert(installed && "fresh SoC must accept its internal GPU address space");

  if (config.num_iods > 0) {
    // Create IODs, each with its own memory-side cache and HBM controller.
    for (uint32_t j = 0; j < config.num_iods; ++j) {
      amdgpu::Iod::Config iod_config{};
      iod_config.num_hbm_stacks = 4; // Structural only in functional mode.
      auto iod_ptr = std::make_unique<amdgpu::Iod>(soc_name + ".iod" + std::to_string(j),
                                                   iod_config, memory_, cache_coherence_);
      iod_ptr->set_gpu_vm(&gpu_vm_);
      iod_ptr->msc()->set_legacy_maintenance_vm(&gpu_vm_);
      iods_.push_back(iod_ptr.get());
      add_child(std::move(iod_ptr));
    }

    // Create XCDs, each assigned to its parent IOD.
    for (uint32_t i = 0; i < config.num_xcds; ++i) {
      auto xcd_ptr =
          amdgpu::Xcd::create(soc_name + ".xcd" + std::to_string(i), config.xcd, config.arch,
                              memory_, config.exec_mode, cache_coherence_, emit_error);
      if (!xcd_ptr) {
        return util::Result::failure();
      }
      xcd_ptr->l2_cache()->set_legacy_maintenance_vm(&gpu_vm_);
      xcd_ptr->l2_cache()->set_gpu_vm(&gpu_vm_);
      xcd_ptr->set_xcc_id(i);
      xcds_.push_back(xcd_ptr.get());
      add_child(std::move(xcd_ptr));
    }
  } else {
    // No IOD modeling: XCDs connect directly to a standalone HBM controller.
    hbm_standalone_ = std::make_unique<amdgpu::HbmController>(memory_, &gpu_vm_);
    for (uint32_t i = 0; i < config.num_xcds; ++i) {
      auto xcd_ptr =
          amdgpu::Xcd::create(soc_name + ".xcd" + std::to_string(i), config.xcd, config.arch,
                              memory_, config.exec_mode, cache_coherence_, emit_error);
      if (!xcd_ptr) {
        return util::Result::failure();
      }
      xcd_ptr->l2_cache()->set_legacy_maintenance_vm(&gpu_vm_);
      xcd_ptr->l2_cache()->set_gpu_vm(&gpu_vm_);
      xcd_ptr->set_xcc_id(i);
      xcds_.push_back(xcd_ptr.get());
      add_child(std::move(xcd_ptr));
    }
  }
  // GWS is device-global: share one store across every XCD (see GwsDevice). The
  // XCDs above were pushed directly rather than through add_xcd, so wire here.
  wire_gws_to_xcds();
  if (config.scratch_slots_per_cu != 0) {
    for_each_cp([&](amdgpu::CommandProcessor *cp) {
      cp->set_scratch_slots_per_cu(config.scratch_slots_per_cu);
    });
  }
  return util::Result::success();
}

util::Result SoC::set_arch(rocjitsu::IsaFamily arch, util::DiagnosticEmitter emit_error) {
  const auto profile = amdgpu::gpu_target_profile(arch);
  const bool change_format = profile.page_tables != amdgpu::gpu_target_profile(arch_).page_tables;
  if (change_format &&
      gpu_vm_.active_address_spaces() != (gpu_vm_.lookup(internal_address_space_) ? 1u : 0u)) {
    return emit_error.emit() << "SoC page-table format cannot change with guest address spaces";
  }
  if (!sdma_queue_scheduler_.set_packet_dialect(profile.sdma)) {
    return emit_error.emit() << "SoC architecture cannot change while copy queues are active";
  }
  if (change_format) {
    gpu_vm_.configure_page_tables(profile.page_tables);
  }
  arch_ = arch;
  return util::Result::success();
}

std::optional<amdgpu::ComputeQueueBindingPlan>
SoC::make_compute_plan(uint32_t /*ordinal*/, amdgpu::QueuePacketFormat /*format*/,
                       amdgpu::Pm4PacketCallbacks callbacks) {
  // PCI discovery exposes one graphics instance. The guest only sizes
  // resources such as scratch for that instance. The simulated KFD path
  // enables fan-out separately when it publishes every XCD.
  amdgpu::CommandProcessor *owner = assign_queue_owner_cp(0);
  if (owner == nullptr) {
    return std::nullopt;
  }
  return amdgpu::ComputeQueueBindingPlan{
      .factory = amdgpu::make_compute_queue_binding_factory(*owner, std::move(callbacks)),
      .xcd_fanout = false};
}

void SoC::set_plugin_group(std::shared_ptr<ExecutionPluginGroup> plugin_group) {
  if (plugin_group && plugin_group == plugin_group_ && (!statistics_ || execution_statistics_)) {
    return;
  }
  ExecutionStatistics *incoming_statistics = nullptr;
  if (statistics_ && ExecutionStatistics::requested(statistics_->value)) {
    // Admission is a pre-run operation. Never append to the shared empty singleton.
    if (!plugin_group || plugin_group == ExecutionPluginGroup::empty_group()) {
      plugin_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    }
    auto adapter = std::make_unique<ExecutionStatistics>(statistics_, statistics_gpu_index_);
    incoming_statistics = adapter.get();
    if (!plugin_group->add(std::move(adapter))) {
      incoming_statistics = nullptr;
      statistics_->value.mark_incomplete();
      util::Logger::warn("statistics adapter rejected: reserved plugin name rocjitsu_statistics");
    }
  }
  if (execution_statistics_) {
    execution_statistics_->onShutdown();
  }
  execution_statistics_ = incoming_statistics;
  plugin_group_ = plugin_group ? plugin_group : ExecutionPluginGroup::empty_group();
  for (auto *xcd : xcds_) {
    xcd->set_plugin_group(plugin_group_);
  }
}

void SoC::set_dispatch_threads(uint32_t threads) {
  requested_dispatch_threads_ = std::max(threads, 1u);
  apply_dispatch_threads();
}

void SoC::limit_dispatch_threads(uint32_t ceiling) {
  dispatch_thread_limit_ = std::max(ceiling, 1u);
  if (dispatch_threads_ > dispatch_thread_limit_) {
    apply_dispatch_threads();
  }
}

uint32_t SoC::max_cp_dispatch_width() const {
  size_t widest = 1;
  for (const auto *xcd : xcds_) {
    if (const auto *cp = xcd->command_processor()) {
      widest = std::max(widest, cp->compute_units().size());
    }
  }
  return static_cast<uint32_t>(widest);
}

void SoC::apply_dispatch_threads() {
  // Each XCD caller uses at most CUs-1 workers. Concurrent callers share the
  // SoC pool, so its capacity is not limited to the largest individual XCD.
  // Fewer engine partitions can leave some of this maximum capacity unused; a
  // caller that runs a single partition limits the width to
  // max_cp_dispatch_width().
  size_t capacity = 1;
  for_each_cp([&capacity](auto *cp) {
    if (!cp->compute_units().empty()) {
      capacity += cp->compute_units().size() - 1;
    }
  });
  uint32_t effective_threads = static_cast<uint32_t>(
      std::min<size_t>({requested_dispatch_threads_, dispatch_thread_limit_, capacity}));
  if (exec_mode_ != simdojo::ExecMode::FUNCTIONAL) {
    effective_threads = 1;
  }

  // A pool of the wrong width is released before its replacement is built, so
  // the two sets of workers never exist together.
  const uint32_t pool_threads = dispatch_pool_ ? dispatch_pool_->thread_count() : 1;
  if (pool_threads != effective_threads) {
    for_each_cp([](auto *cp) { cp->set_shared_dispatch_pool(nullptr); });
    dispatch_pool_.reset();
    if (effective_threads > 1) {
      dispatch_pool_ = std::make_unique<amdgpu::CpuDispatchPool>(effective_threads);
    }
  }

  auto *pool = dispatch_pool_.get();
  for_each_cp([pool, effective_threads](auto *cp) {
    cp->set_shared_dispatch_pool(pool);
    cp->set_dispatch_threads(effective_threads);
  });
  dispatch_threads_ = effective_threads;
}

void SoC::flush_all() {
  // Flush all per-CU L1 caches (invalidate, since L1 is write-through).
  for (auto *x : xcds_) {
    for (uint32_t si = 0; si < x->num_shader_engines(); ++si) {
      auto *se = x->shader_engine(si);
      for (uint32_t ci = 0; ci < se->num_compute_units(); ++ci) {
        se->compute_unit(ci)->flush_l1();
      }
    }
  }

  // Flush each XCD's L2 once (L2 is shared across all CUs in an XCD).
  for (auto *x : xcds_) {
    x->l2_cache()->flush_all();
  }

  // Flush all IOD memory-side caches (MSC → HBM).
  for (auto *i : iods_) {
    i->msc()->flush_all();
  }
}

util::Result SoC::initialize(util::DiagnosticEmitter emit_error) {
  if (!cache_coherence_->has_legacy_maintenance_backing()) {
    return emit_error.emit() << "SoC cache hierarchy lacks legacy maintenance backing";
  }

  // Let every XCD's command processor see its siblings, so a queue marked for
  // fan-out can split its dispatches across the whole device. Each CP's rank is
  // its own XCD index, which fixes the workgroup-to-XCD mapping independently of
  // which XCD a given queue happened to be assigned to.
  {
    std::vector<amdgpu::CommandProcessor *> cps;
    cps.reserve(xcds_.size());
    // Several XCDs can share one engine thread. Number the threads that
    // can submit to this SoC's pool in order of their first XCD.
    std::unordered_map<simdojo::PartitionID, uint32_t> pool_partitions;
    for (auto *xcd_ptr : xcds_) {
      if (auto *cp = xcd_ptr->command_processor()) {
        cp->set_gpu_vm(&gpu_vm_, internal_address_space_);
        cps.push_back(cp);
        if (std::ranges::any_of(cp->compute_units(),
                                [](const auto *cu) { return !cu->externally_driven(); })) {
          pool_partitions.try_emplace(cp->partition_id(), pool_partitions.size());
        }
      } else {
        cps.push_back(nullptr);
      }
    }
    for_each_cp([&pool_partitions](auto *cp) {
      auto it = pool_partitions.find(cp->partition_id());
      if (it != pool_partitions.end()) {
        cp->set_pool_partition(it->second, static_cast<uint32_t>(pool_partitions.size()));
      }
    });
    if (std::ranges::find(cps, nullptr) == cps.end()) {
      for (uint32_t i = 0; i < cps.size(); ++i) {
        cps[i]->set_xcd_topology(i, cps);
      }
    }
  }

  if (iods_.empty()) {
    // No IOD modeling: wire each L2's req port directly to the standalone HBM controller.
    // Create the HBM controller lazily if set_memory() was called but the
    // configured factory (which creates it) was not used.
    if (!hbm_standalone_ && memory_) {
      hbm_standalone_ = std::make_unique<amdgpu::HbmController>(memory_, &gpu_vm_);
    }
    if (hbm_standalone_) {
      auto &topo = engine()->topology();
      for (auto *x : xcds_) {
        auto *l2_req = x->l2_cache()->req_port();
        if (l2_req->link() == nullptr) {
          auto *hbm_cpl = hbm_standalone_->create_cpl_port(x->name());
          auto *link = topo.add_link(l2_req, hbm_cpl, /*latency=*/1);
          link->set_exec_mode(exec_mode_);
        }
      }
    }
    return util::Result::success();
  }

  auto &topo = engine()->topology();
  uint32_t xcds_per_iod = static_cast<uint32_t>(xcds_.size()) / static_cast<uint32_t>(iods_.size());

  // Wire each XCD's L2 req port → its parent IOD's cpl port.
  // Skip if the port already has a link (set by the declarative topology config).
  for (uint32_t i = 0; i < xcds_.size(); ++i) {
    auto *xcd_out = xcds_[i]->l2_cache()->req_port();
    if (xcd_out->link() != nullptr) {
      continue;
    }
    uint32_t iod_idx = i / xcds_per_iod;
    if (iod_idx >= iods_.size()) {
      iod_idx = static_cast<uint32_t>(iods_.size()) - 1;
    }
    auto *iod_in = iods_[iod_idx]->create_cpl_port(xcds_[i]->name());
    auto *link = topo.add_link(xcd_out, iod_in, /*latency=*/1,
                               /*weight=*/3);
    link->set_exec_mode(exec_mode_);
  }

  // Wire IOD peer interconnect links (bidirectional between all IOD pairs).
  // Skip if already wired by the declarative topology config.
  for (uint32_t a = 0; a < iods_.size(); ++a) {
    if (iods_[a]->peer_req_port()->link() != nullptr) {
      continue;
    }
    for (uint32_t b = a + 1; b < iods_.size(); ++b) {
      auto *link_ab =
          topo.add_link(iods_[a]->peer_req_port(), iods_[b]->peer_cpl_port(), /*latency=*/1);
      link_ab->set_exec_mode(exec_mode_);
      auto *link_ba =
          topo.add_link(iods_[b]->peer_req_port(), iods_[a]->peer_cpl_port(), /*latency=*/1);
      link_ba->set_exec_mode(exec_mode_);
    }
  }
  return util::Result::success();
}

const std::vector<amdgpu::ComputeUnitCore *> &SoC::all_cus() {
  if (all_cus_cache_.empty()) {
    for (auto *x : xcds_) {
      for (uint32_t s = 0; s < x->num_shader_engines(); ++s) {
        for (auto *cu : x->shader_engine(s)->compute_units()) {
          all_cus_cache_.push_back(cu);
        }
      }
    }
  }
  return all_cus_cache_;
}

} // namespace rocjitsu
