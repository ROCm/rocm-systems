// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/virtual_machine.h"

#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rocjitsu/vm/peer_memory_fabric.h"
#include "util/log.h"

#include "simdojo/sim/topology.h"

#include <array>
#include <cassert>
#include <memory>
#include <sys/syscall.h>
#include <unistd.h>

namespace rocjitsu {

VirtualMachine::VirtualMachine() : simdojo::CompositeComponent("vm") { set_weight(0); }

std::unique_ptr<VirtualMachine> VirtualMachine::create(const Config &config,
                                                       util::DiagnosticEmitter emit_error) {
  auto soc = SoC::create("gpu_soc", config.soc, emit_error);
  if (!soc) {
    return nullptr;
  }
  auto vm = std::unique_ptr<VirtualMachine>(new VirtualMachine());
  vm->config_ = config;
  vm->soc_ = soc.get();
  vm->socs_.push_back(vm->soc_);
  vm->add_child(std::move(soc));
  return vm;
}

VirtualMachine::VirtualMachine(std::unique_ptr<SoC> soc, bool daemon_mode)
    : simdojo::CompositeComponent(soc->name()), soc_(soc.get()) {
  set_weight(0);
  socs_.push_back(soc_);
  soc->move_components_to(*this);
  add_child(std::move(soc));
  driver_ = std::make_unique<SimulatedKfd>(*soc_, daemon_mode);
}

VirtualMachine::VirtualMachine(std::vector<std::unique_ptr<SoC>> socs,
                               std::vector<uint32_t> gpu_ids, bool daemon_mode)
    : simdojo::CompositeComponent("vm") {
  set_weight(0);
  std::vector<SoC *> ptrs;
  ptrs.reserve(socs.size());
  for (size_t i = 0; i < socs.size(); ++i) {
    auto *p = socs[i].get();
    ptrs.push_back(p);
    socs_.push_back(p);
    if (i == 0) {
      soc_ = p;
    }
    auto wrapper = std::make_unique<simdojo::CompositeComponent>("gpu" + std::to_string(i));
    wrapper->set_weight(0);
    socs[i]->move_components_to(*wrapper);
    // Keep the now-emptied SoC alive/owned under its own uniquely-named gpuN
    // wrapper rather than directly under the VM: every SoC is named "soc" from
    // the config, so adding them at the VM level would recreate the duplicate-
    // name-in-tree hazard this change fixes (find_child returns the first match).
    wrapper->add_child(std::move(socs[i]));
    add_child(std::move(wrapper));
  }
  driver_ = std::make_unique<SimulatedKfd>(ptrs, std::move(gpu_ids), daemon_mode);
}

VirtualMachine::~VirtualMachine() {
  for (SoC *soc : socs_) {
    soc->mark_statistics_incomplete_if_pending();
  }
  // Drain frontend-owned processes, queues, and debugger state before the core
  // queue services close their registries and detach command processors.
  driver_.reset();
  for (SoC *soc : socs_) {
    soc->release_vm_resources();
  }
  finish_statistics();
}

void VirtualMachine::log_arithmetic_policy() const {
  if (util::Logger::runtime_level() < util::Logger::Level::INFO) {
    return;
  }
  std::array<bool, 8> modes{};
  for (SoC *soc : socs_) {
    for (auto *cu : soc->all_cus()) {
      modes[static_cast<unsigned>(cu->config().arithmetic.semantics)] = true;
    }
  }
  std::string semantics;
  for (unsigned i = 0; i < modes.size(); ++i) {
    if (modes[i]) {
      if (!semantics.empty()) {
        semantics += ", ";
      }
      semantics += amdgpu::arithmetic_semantics_name(static_cast<amdgpu::ArithmeticSemantics>(i));
    }
  }
  util::Logger::info(
      "CPU arithmetic semantics: ", semantics.empty() ? "no compute units" : semantics,
      ". Use --bit-exact to prefer bit-exact arithmetic with approximate fallback; "
      "arithmetic.semantics in JSON selects strict modes.");
}

void VirtualMachine::finish_statistics() {
  if (statistics_ && !statistics_finished_) {
    statistics_finished_ = true;
    for (uint32_t index = 0; index < socs_.size(); ++index) {
      for (amdgpu::Xcd *xcd : socs_[index]->xcds()) {
        amdgpu::L2Cache *cache = xcd->l2_cache();
        if (!cache) {
          continue;
        }
        auto scope = statistics_->value.scope(cache->full_path(), index);
        if (!scope) {
          continue;
        }
        if (auto counter = scope->value.counter(
                "cache.backing_read_attempts", "operations",
                "Existing L2 backing-read transaction attempts, including failed attempts")) {
          counter->value.add(cache->backing_read_transactions());
        }
        if (auto counter = scope->value.counter(
                "cache.backing_write_attempts", "operations",
                "Existing L2 backing-write transaction attempts, including failed attempts")) {
          counter->value.add(cache->backing_write_transactions());
        }
      }
    }
    statistics_->value.finish();
  }
}

util::Result VirtualMachine::initialize_statistics(const StatisticsConfig &config, std::string node,
                                                   simdojo::ExecMode mode,
                                                   util::DiagnosticEmitter emit_error) {
  auto session = StatisticsSession::create(
      config, std::move(node), mode == simdojo::ExecMode::FUNCTIONAL ? "functional" : "clocked",
      emit_error);
  if (session.failed()) {
    return util::Result::failure();
  }
  statistics_ = std::move(session).value();
  statistics_finished_ = false;
  for (uint32_t index = 0; index < socs_.size(); ++index) {
    socs_[index]->set_statistics(statistics_, index);
  }
  return util::Result::success();
}

util::Result VirtualMachine::install_peer_routes(config::SystemPeerRouteProjection routes,
                                                 simdojo::Topology &topology,
                                                 simdojo::ExecMode mode,
                                                 util::DiagnosticEmitter emit_error) {
  peer_routes_ = std::move(routes);
  if (peer_routes_.routes().empty() && !driver_) {
    return util::Result::success();
  }
  std::vector<config::SystemPeerRoute> route_copy(peer_routes_.routes().begin(),
                                                  peer_routes_.routes().end());
  std::vector<std::shared_ptr<amdgpu::DeviceCacheCoherence>> coherence_domains;
  std::vector<amdgpu::DeviceCacheDomain> prepared_domains;
  coherence_domains.reserve(socs_.size());
  if (driver_ && driver_->gpus_.size() != socs_.size()) {
    return emit_error.emit() << "fabric GPU and coherence domain counts differ";
  }
  prepared_domains.reserve(socs_.size());
  for (size_t i = 0; i < socs_.size(); ++i) {
    auto domain = socs_[i]->cache_coherence();
    coherence_domains.push_back(domain);
    if (driver_) {
      if (driver_->gpus_[i].soc != socs_[i]) {
        return emit_error.emit() << "fabric GPU and coherence domain order differs";
      }
      prepared_domains.push_back({std::move(domain), driver_->gpus_[i].gpu_id});
    }
  }
  auto fabric =
      PeerMemoryFabric::create(std::move(route_copy), std::move(coherence_domains), emit_error);
  if (!fabric) {
    return util::Result::failure();
  }
  if (driver_ && fabric
                     ->configure_cache_writeback(std::move(prepared_domains),
                                                 driver_->cache_writeback_resolver(), emit_error)
                     .failed()) {
    return util::Result::failure();
  }
  peer_memory_fabric_ = fabric.get();
  add_child(std::move(fabric));
  peer_memory_fabric_->wire(topology, mode);
  if (driver_) {
    driver_->attach_peer_memory_fabric(peer_memory_fabric_);
  }
  return util::Result::success();
}

} // namespace rocjitsu
