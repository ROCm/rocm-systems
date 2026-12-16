// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file execution_plugin_group.h
/// @brief Collection of plugins that delegates to each member.
///
/// ## Sink configuration
///
/// The group receives its complete, owned sink configuration at construction.
/// Sink destinations cannot be added after plugins have received their output
/// sink, so construction order and lifetime are explicit in the type.
///
/// When a plugin is added via add(), the group constructs an internal fanout sink
/// combining configured sinks + an optional per-plugin FileSink, and
/// assigns it to the plugin. Loader-created groups defer output to all sinks until
/// onInit(), after the outgoing group has shut down and been destroyed.
/// Every fanout in one group shares a sink mutex so
/// asynchronous plugin writers cannot concurrently enter a configured sink.

#pragma once

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/plugin_sink.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace rocjitsu {

namespace test {
class ExecutionPluginGroupTestAccess;
}

/// @brief Deleter for owned plugin instances.
///
/// Every plugin instance is freed through a destroy function, so allocation and
/// deallocation always stay on the same side of the plugin library boundary. For
/// dynamically loaded plugins, @c destroyFn is the plugin library's
/// `rocjitsu_plugin_destroy` export. For in-tree plugins created with `new`, it
/// is a small host trampoline that `delete`s the instance (see
/// delete_execution_plugin()). The pointer is only ever handed back to the
/// deleter that created it, and `std::unique_ptr` never invokes the deleter on
/// a null instance, so no null check is needed here.
struct PluginDeleter {
  void (*destroyFn)(void *) = nullptr;
  void operator()(ExecutionPlugin *p) const { destroyFn(static_cast<void *>(p)); }
};

/// @brief Owning pointer to a plugin instance with a boundary-aware deleter.
using OwnedPlugin = std::unique_ptr<ExecutionPlugin, PluginDeleter>;

/// @brief Host destroy trampoline for in-tree plugins created with `new`.
inline void delete_execution_plugin(void *p) { delete static_cast<ExecutionPlugin *>(p); }

/// @brief Move-only sink configuration transferred into an ExecutionPluginGroup.
struct PluginSinkConfig {
  /// Add an owned sink and return a reference to it.
  ///
  /// The reference remains valid while this configuration, or the
  /// ExecutionPluginGroup that receives it, owns the sink. Moving the
  /// configuration transfers ownership without moving the sink itself.
  template <typename Sink, typename... Args> Sink &emplace(Args &&...args) {
    static_assert(std::is_base_of_v<PluginSink, Sink>, "Sink must derive from PluginSink");
    auto sink = std::make_unique<Sink>(std::forward<Args>(args)...);
    Sink &result = *sink;
    sinks_.push_back(std::move(sink));
    return result;
  }

  /// Enable one per-plugin FileSink rooted at @p directory.
  void set_file_directory(std::string directory) { file_directory_ = std::move(directory); }

private:
  friend class ExecutionPluginGroup;
  std::vector<std::unique_ptr<PluginSink>> sinks_;
  std::string file_directory_;
};

/// @brief Immutable-after-publication collection of execution plugins.
///
/// Configure sinks at construction and call add() before handing the group to
/// simulation components. add() is not thread-safe; after publication, the
/// plugin collection and sampled hook policy must remain immutable while
/// callbacks may dispatch concurrently.
class ExecutionPluginGroup final {
public:
  explicit ExecutionPluginGroup(PluginSinkConfig config)
      : configured_sinks_(std::move(config.sinks_)), sink_dir_(std::move(config.file_directory_)) {}

  ~ExecutionPluginGroup() = default;

  /// Defer simulation output until plugin admission is complete. Call before add().
  void defer_sinks() { sinks_deferred_ = true; }

  /// Attach configured sinks after outgoing group destruction, before initialization.
  void activate_sinks() {
    if (!sinks_deferred_) {
      return;
    }
    sinks_deferred_ = false;
    for (auto &entry : plugins_) {
      entry.sink = build_sink_bundle(entry.plugin->name() + ".log");
      entry.plugin->sink_ = entry.sink.get() ? entry.sink.get() : &StderrSink::instance();
    }
  }

  /// Add a plugin owned with a boundary-aware deleter (see OwnedPlugin).
  bool add(OwnedPlugin p) {
    if (!p) {
      return false;
    }
    if (sinks_deferred_) {
      p->sink_ = &discard_sink_;
    }
    for (const auto &existing : plugins_) {
      if (existing.plugin->name() == p->name()) {
        return false;
      }
    }
    p->slot_index_ = static_cast<uint32_t>(plugins_.size());
    const bool observes_before_execute_instruction = p->observes_before_execute_instruction();
    const bool observes_after_execute_instruction = p->observes_after_execute_instruction();
    const uint64_t after_execute_instruction_flags =
        observes_after_execute_instruction ? p->after_execute_instruction_flags() : 0;
    const bool observes_async_instruction_issued = p->observes_async_instruction_issued();
    const bool observes_memory_instruction_routing = p->observes_memory_instruction_routing();
    const bool observes_vgpr_reads = p->observes_vgpr_reads();
    const bool observes_vgpr_writes = p->observes_vgpr_writes();
    const bool observes_sgpr_reads = p->observes_sgpr_reads();
    const bool observes_scalar_register_writes = p->observes_scalar_register_writes();
    const bool observes_memory_routing = p->observes_memory_routing();
    const bool observes_lds_direct_reads = p->observes_lds_direct_reads();
    const bool observes_tensor_dma_memory_access = p->observes_tensor_dma_memory_access();
    const bool observes_tensor_dma_issue = p->observes_tensor_dma_issue();
    const bool observes_lds_barrier_arrival = p->observes_lds_barrier_arrival();
    auto *hazards = dynamic_cast<AmdgpuRegisterHazardObserver *>(p.get());
    auto *routed_issue = dynamic_cast<AmdgpuRoutedMemoryIssueObserver *>(p.get());
    SinkBundle sink = sinks_deferred_ ? SinkBundle{} : build_sink_bundle(p->name() + ".log");
    if (auto *configured_sink = sink.get()) {
      p->sink_ = configured_sink;
    }
    plugins_.push_back(PluginEntry{std::move(sink),
                                   observes_before_execute_instruction,
                                   observes_after_execute_instruction,
                                   after_execute_instruction_flags,
                                   observes_async_instruction_issued,
                                   observes_memory_instruction_routing,
                                   observes_vgpr_reads,
                                   observes_vgpr_writes,
                                   observes_sgpr_reads,
                                   observes_scalar_register_writes,
                                   observes_memory_routing,
                                   observes_tensor_dma_memory_access,
                                   observes_tensor_dma_issue,
                                   observes_lds_direct_reads,
                                   observes_lds_barrier_arrival,
                                   p->requires_serial_hot_hooks(),
                                   p->supports_async_instructions(),
                                   hazards,
                                   routed_issue,
                                   std::move(p)});
    include_hook_policy(plugins_.back());
    return true;
  }

  /// Add an in-tree plugin freed with `delete` (host/test convenience).
  bool add(std::unique_ptr<ExecutionPlugin> p) {
    return add(OwnedPlugin(p.release(), PluginDeleter{&delete_execution_plugin}));
  }

  /// @brief Remove one plugin while the group and its consumers are quiescent.
  /// @details Call onShutdown() on the removed plugin first, then republish the
  /// group to refresh consumer hook policies before dispatching new waves.
  /// Existing wave-local plugin state must no longer be in use.
  bool remove(ExecutionPlugin *plugin) {
    const std::vector<PluginEntry>::iterator found = std::ranges::find(
        plugins_, plugin, [](const PluginEntry &entry) { return entry.plugin.get(); });
    if (found == plugins_.end())
      return false;
    // Destroy the removed plugin before its sink, including when erasing from
    // the middle would otherwise move-assign the sink ahead of the plugin.
    PluginEntry removed = std::move(*found);
    plugins_.erase(found);
    serialize_hot_hooks_ = false;
    observes_before_execute_instruction_ = false;
    observes_after_execute_instruction_ = false;
    after_execute_instruction_flags_ = 0;
    observes_async_instruction_issued_ = false;
    observes_memory_instruction_routing_ = false;
    observes_register_hazards_ = false;
    observes_vgpr_reads_ = false;
    observes_vgpr_writes_ = false;
    observes_sgpr_reads_ = false;
    observes_scalar_register_writes_ = false;
    observes_memory_routing_ = false;
    observes_routed_memory_issues_ = false;
    observes_tensor_dma_memory_access_ = false;
    observes_tensor_dma_issue_ = false;
    observes_lds_direct_reads_ = false;
    observes_lds_barrier_arrival_ = false;
    supports_async_instructions_ = true;
    for (size_t index = 0; index < plugins_.size(); ++index) {
      plugins_[index].plugin->slot_index_ = static_cast<uint32_t>(index);
      include_hook_policy(plugins_[index]);
    }
    return true;
  }

  uint32_t num_plugins() const { return static_cast<uint32_t>(plugins_.size()); }
  bool empty() const { return plugins_.empty(); }

  /// True only when every plugin opts into the async observation contract.
  bool supports_async_instructions() const { return supports_async_instructions_; }

  /// Whether high-frequency callbacks are serialized for this group. Plugin
  /// policy is sampled when each plugin is added so hot dispatch stays O(1).
  bool requires_serial_hot_hooks() const { return serialize_hot_hooks_; }

  bool observes_before_execute_instruction() const { return observes_before_execute_instruction_; }
  bool observes_after_execute_instruction() const { return observes_after_execute_instruction_; }
  uint64_t after_execute_instruction_flags() const { return after_execute_instruction_flags_; }
  static constexpr bool matches_after_execute_flags(uint64_t flags, uint64_t mask) {
    return mask == ExecutionPlugin::kAllAfterExecuteInstructions || (flags & mask) != 0;
  }
  bool observes_async_instruction_issued() const { return observes_async_instruction_issued_; }
  bool observes_memory_instruction_routing() const { return observes_memory_instruction_routing_; }
  bool observes_vgpr_reads() const { return observes_vgpr_reads_; }
  bool observes_vgpr_writes() const { return observes_vgpr_writes_; }
  bool observes_scalar_register_writes() const { return observes_scalar_register_writes_; }

  /// @brief Whether any contained plugin consumes the routed-memory hook.
  /// @details False for an empty group, so the caller's guard covers both.
  bool observes_memory_routing() const { return observes_memory_routing_; }
  bool observes_memory_routing(const amdgpu::Wavefront &wf) const {
    return memory_routing_subscriptions(wf).traffic;
  }
  bool has_memory_routing_observers() const {
    return observes_memory_routing_ || observes_routed_memory_issues_;
  }

  /// @brief Whether any contained plugin consumes the tensor-DMA memory hook.
  /// @details False for an empty group, so the caller's guard covers both.
  bool observes_tensor_dma_memory_access() const { return observes_tensor_dma_memory_access_; }

  /// @brief Whether any contained plugin consumes the tensor-DMA issue hook.
  /// @details False for an empty group, so the caller's guard covers both.
  bool observes_tensor_dma_issue() const { return observes_tensor_dma_issue_; }

  /// @brief Whether any contained plugin consumes the LDS barrier arrival hook.
  /// @details False for an empty group, so the caller's guard covers both.
  bool observes_lds_barrier_arrival() const { return observes_lds_barrier_arrival_; }

  /// Whether any contained plugin observes SGPR reads. Plugin policy is
  /// sampled when each plugin is added so SGPR access stays O(1).
  bool observes_sgpr_reads() const { return observes_sgpr_reads_; }

  // -- Lifecycle (non-virtual) --
  // The host calls these outside the simulation-callback interval: onInit()
  // completes before callbacks start, and onShutdown() starts after they stop.
  // callback_mutex_ orders simulation callbacks, not lifecycle teardown.
  void onInit() {
    activate_sinks();
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onInit();
      }
    });
  }

  void onShutdown() {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onShutdown();
      }
    });
  }

  // -- AMDGPU (non-virtual) --
  void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &inst,
                                        amdgpu::Wavefront &wf) {
    if (!observes_before_execute_instruction_) {
      return;
    }
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_before_execute_instruction &&
            plugin_observes_hot_hooks(index, &wf, cached)) {
          entry.plugin->onAmdgpuBeforeExecuteInstruction(pc, inst, wf);
        }
      }
    });
  }

  void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &inst, amdgpu::Wavefront &wf,
                                        std::span<const uint32_t> fetch_window) {
    if (!observes_before_execute_instruction_) {
      return;
    }
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_before_execute_instruction &&
            plugin_observes_hot_hooks(index, &wf, cached)) {
          entry.plugin->onAmdgpuBeforeExecuteInstruction(pc, inst, wf, fetch_window);
        }
      }
    });
  }

  void onAmdgpuAfterExecuteInstruction(uint64_t pc, const Instruction &inst,
                                       amdgpu::Wavefront &wf) {
    if (!observes_after_execute_instruction_) {
      return;
    }
    const bool requested = wf.take_plugin_after_execute();
    const uint64_t flags = inst.flags();
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_after_execute_instruction &&
            (requested ||
             matches_after_execute_flags(flags, entry.after_execute_instruction_flags)) &&
            plugin_observes_hot_hooks(index, &wf, cached)) {
          entry.plugin->onAmdgpuAfterExecuteInstruction(pc, inst, wf);
        }
      }
    });
  }

  void onAmdgpuAsyncInstructionIssued(uint64_t pc, const Instruction &inst, amdgpu::Wavefront &wf) {
    if (!observes_async_instruction_issued_) {
      return;
    }
    dispatch_async_hook(
        &wf, [&](ExecutionPlugin &plugin) { plugin.onAmdgpuAsyncInstructionIssued(pc, inst, wf); });
  }

  void onAmdgpuRouteMemoryInstruction(const Instruction &inst, amdgpu::Wavefront &wf) {
    if (!observes_memory_instruction_routing_) {
      return;
    }
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_memory_instruction_routing &&
            plugin_observes_hot_hooks(index, &wf, cached)) {
          entry.plugin->onAmdgpuRouteMemoryInstruction(inst, wf);
        }
      }
    });
  }

  struct MemoryRoutingSubscriptions {
    bool issue = false;
    bool traffic = false;
  };

  MemoryRoutingSubscriptions memory_routing_subscriptions(const amdgpu::Wavefront &wf) const {
    MemoryRoutingSubscriptions subscriptions;
    const bool cached = has_hot_hook_subscription_cache(&wf);
    for (size_t index = 0; index != plugins_.size(); ++index) {
      const auto &entry = plugins_[index];
      if (entry.observes_routed_memory() && plugin_observes_hot_hooks(index, &wf, cached)) {
        subscriptions.issue |= entry.routed_issue != nullptr;
        subscriptions.traffic |= entry.observes_memory_routing;
        if (subscriptions.issue == observes_routed_memory_issues_ &&
            subscriptions.traffic == observes_memory_routing_) {
          break;
        }
      }
    }
    return subscriptions;
  }

  void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access) {
    dispatch_with_optional_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        if (entry.observes_memory_routing) {
          entry.plugin->onAmdgpuMemoryAccessRouted(access);
        }
      }
    });
  }

  void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                  const Instruction &inst, amdgpu::Wavefront &wf) {
    dispatch_routed_memory(nullptr, &access, inst, wf);
  }

  void onAmdgpuRoutedMemoryIssue(const amdgpu::RoutedMemoryIssue &issue, const Instruction &inst,
                                 amdgpu::Wavefront &wf) {
    dispatch_routed_memory(&issue, nullptr, inst, wf);
  }

  /// Deliver both views of the issue in plugin registration order.
  void notify_routed_memory(const amdgpu::RoutedMemoryIssue &issue,
                            const amdgpu::MemoryAccessObservation &traffic, const Instruction &inst,
                            amdgpu::Wavefront &wf) {
    dispatch_routed_memory(&issue, &traffic, inst, wf);
  }

  void onAmdgpuMemoryAccessCancelled(const Instruction &inst, amdgpu::Wavefront &wf) {
    if (!has_memory_routing_observers()) {
      return;
    }
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_routed_memory() && plugin_observes_hot_hooks(index, &wf, cached)) {
          if (auto *observer =
                  dynamic_cast<AmdgpuMemoryCancellationObserver *>(entry.plugin.get())) {
            observer->onAmdgpuMemoryAccessCancelled(inst, wf);
          }
        }
      }
    });
  }

  void onAmdgpuMixedFlatLdsAccess(const Instruction &inst, amdgpu::Wavefront &wf) {
    if (!has_memory_routing_observers()) {
      return;
    }
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_routed_memory() && plugin_observes_hot_hooks(index, &wf, cached)) {
          if (auto *observer = dynamic_cast<AmdgpuMixedFlatLdsObserver *>(entry.plugin.get())) {
            observer->onAmdgpuMixedFlatLdsAccess(inst, wf);
          }
        }
      }
    });
  }

  void onAmdgpuLdsDestinationWritten(const Instruction &inst, amdgpu::Wavefront &wf) {
    if (!observes_memory_routing_) {
      return;
    }
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_memory_routing && plugin_observes_hot_hooks(index, &wf, cached)) {
          if (auto *observer =
                  dynamic_cast<AmdgpuLdsDestinationWriteObserver *>(entry.plugin.get())) {
            observer->onAmdgpuLdsDestinationWritten(inst, wf);
          }
        }
      }
    });
  }

  void onAmdgpuImageFeedbackQualified(const Instruction &inst, amdgpu::Wavefront &wf) {
    if (!has_memory_routing_observers()) {
      return;
    }
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_routed_memory() && plugin_observes_hot_hooks(index, &wf, cached)) {
          if (auto *observer = dynamic_cast<AmdgpuImageFeedbackObserver *>(entry.plugin.get())) {
            observer->onAmdgpuImageFeedbackQualified(inst, wf);
          }
        }
      }
    });
  }

  void onAmdgpuLdsDirectRead(const amdgpu::Wavefront &wf, uint32_t address, uint32_t bytes,
                             uint32_t lane) {
    if (!observes_lds_direct_reads_ || wf.observing_lds_direct_read_) {
      return;
    }
    // An observer may inspect this same operand while handling the notification.
    class Restore {
    public:
      explicit Restore(bool &flag) : flag_(flag) { flag_ = true; }
      ~Restore() { flag_ = false; }

    private:
      bool &flag_;
    } restore(wf.observing_lds_direct_read_);
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        const auto &entry = plugins_[index];
        if (entry.observes_lds_direct_reads && plugin_observes_hot_hooks(index, &wf, cached)) {
          entry.plugin->onAmdgpuLdsDirectRead(wf, address, bytes, lane);
        }
      }
    });
  }

  /// Whether any tensor-DMA observer is subscribed to this wavefront.
  bool observes_tensor_dma_memory_access(const amdgpu::Wavefront &wf) const {
    const bool cached = has_hot_hook_subscription_cache(&wf);
    for (size_t index = 0; index != plugins_.size(); ++index) {
      const auto &entry = plugins_[index];
      if (entry.observes_tensor_dma_memory_access &&
          plugin_observes_hot_hooks(index, &wf, cached)) {
        return true;
      }
    }
    return false;
  }

  void onAmdgpuTensorDmaMemoryAccess(const amdgpu::TensorDmaMemoryAccessObservation &access) {
    dispatch_with_optional_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        if (entry.observes_tensor_dma_memory_access) {
          entry.plugin->onAmdgpuTensorDmaMemoryAccess(access);
        }
      }
    });
  }

  void onAmdgpuTensorDmaMemoryAccess(const amdgpu::TensorDmaMemoryAccessObservation &access,
                                     const amdgpu::Wavefront &wf) {
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_tensor_dma_memory_access &&
            plugin_observes_hot_hooks(index, &wf, cached)) {
          entry.plugin->onAmdgpuTensorDmaMemoryAccess(access, wf);
        }
      }
    });
  }

  /// Whether any tensor-DMA issue observer is subscribed to this wavefront.
  bool observes_tensor_dma_issue(const amdgpu::Wavefront &wf) const {
    const bool cached = has_hot_hook_subscription_cache(&wf);
    for (size_t index = 0; index != plugins_.size(); ++index) {
      const auto &entry = plugins_[index];
      if (entry.observes_tensor_dma_issue && plugin_observes_hot_hooks(index, &wf, cached)) {
        return true;
      }
    }
    return false;
  }

  void onAmdgpuTensorDmaIssued(const amdgpu::TensorDmaIssueObservation &issue,
                               const amdgpu::Wavefront &wf) {
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_tensor_dma_issue && plugin_observes_hot_hooks(index, &wf, cached)) {
          entry.plugin->onAmdgpuTensorDmaIssued(issue, wf);
        }
      }
    });
  }

  /// Whether any LDS barrier arrival observer is subscribed to this wavefront.
  bool observes_lds_barrier_arrival(const amdgpu::Wavefront &wf) const {
    if (!observes_lds_barrier_arrival_) {
      return false;
    }
    const bool cached = has_hot_hook_subscription_cache(&wf);
    for (size_t index = 0; index != plugins_.size(); ++index) {
      const auto &entry = plugins_[index];
      if (entry.observes_lds_barrier_arrival && plugin_observes_hot_hooks(index, &wf, cached)) {
        return true;
      }
    }
    return false;
  }

  void onAmdgpuLdsBarrierArrived(const amdgpu::LdsBarrierArrivalObservation &arrival,
                                 const amdgpu::Wavefront &wf) {
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_lds_barrier_arrival && plugin_observes_hot_hooks(index, &wf, cached)) {
          entry.plugin->onAmdgpuLdsBarrierArrived(arrival, wf);
        }
      }
    });
  }

  /// Whether a plugin implements AmdgpuNamedBarrierObserver, so that a dispatch's named
  /// barriers are worth analyzing.
  bool observes_named_barrier_plans() const {
    return std::ranges::any_of(plugins_, [](const auto &entry) {
      return dynamic_cast<AmdgpuNamedBarrierObserver *>(entry.plugin.get()) != nullptr;
    });
  }

  void onAmdgpuNamedBarrierPlan(const std::shared_ptr<const NamedBarrierPlan> &plan,
                                std::span<amdgpu::Wavefront *> waves) {
    dispatch_with_plugin_lock([&] {
      for (auto &entry : plugins_) {
        if (auto *observer = dynamic_cast<AmdgpuNamedBarrierObserver *>(entry.plugin.get())) {
          observer->onAmdgpuNamedBarrierPlan(plan, waves);
        }
      }
    });
  }

  void onAmdgpuNamedBarrierLeave(const amdgpu::Wavefront &wf, uint32_t barrier_id) {
    dispatch_with_optional_plugin_lock([&] {
      for (auto &entry : plugins_) {
        if (auto *observer = dynamic_cast<AmdgpuNamedBarrierObserver *>(entry.plugin.get())) {
          observer->onAmdgpuNamedBarrierLeave(wf, barrier_id);
        }
      }
    });
  }

  void onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuDispatchPacketProcessed(info);
      }
    });
  }

  void onAmdgpuDispatchExecutionBegin(uint32_t dispatch_id) {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuDispatchExecutionBegin(dispatch_id);
      }
    });
  }

  /// Publish a shared dispatch begin only for the producer that wins @p claim.
  /// The claim runs under the same lock as every infrequent callback, so a peer
  /// producer cannot observe a won claim and publish workgroup or wave callbacks
  /// before the corresponding begin callback has finished.
  template <typename Claim>
  void onAmdgpuDispatchExecutionBeginOnce(uint32_t dispatch_id, Claim &&claim) {
    dispatch_with_plugin_lock([&]() {
      if (!claim()) {
        return;
      }
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuDispatchExecutionBegin(dispatch_id);
      }
    });
  }

  void onAmdgpuDispatchExecutionEnd(uint32_t dispatch_id) {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuDispatchExecutionEnd(dispatch_id);
      }
    });
  }

  void onAmdgpuWorkgroupDispatched(uint32_t dispatch_id, uint32_t wg_id,
                                   uint32_t physical_vgpr_count, uint32_t physical_sgpr_count,
                                   std::span<amdgpu::Wavefront *> wavefronts) {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuWorkgroupDispatched(dispatch_id, wg_id, physical_vgpr_count,
                                                  physical_sgpr_count, wavefronts);
      }
    });
  }

  void onAmdgpuWorkgroupCompleted(uint32_t dispatch_id, uint32_t wg_id) {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuWorkgroupCompleted(dispatch_id, wg_id);
      }
    });
  }

  void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) {
    invalidate_hot_hook_subscription_cache(wf);
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuWavefrontDispatched(wf);
      }
      publish_hot_hook_subscription_cache(wf);
    });
  }

  void onAmdgpuWavefrontHalted(amdgpu::Wavefront &wf) {
    // Halt callbacks still see live registers. Invalidate first so a reentrant
    // hot hook observes the plugin's current state rather than a stale decision.
    invalidate_hot_hook_subscription_cache(wf);
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuWavefrontHalted(wf);
      }
    });
  }

  void onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wf) {
    invalidate_hot_hook_subscription_cache(wf);
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuWavefrontCancelled(wf);
      }
    });
  }

  void onAmdgpuReadVgprLanes(const amdgpu::Wavefront *wf, uint32_t physical_reg, uint64_t lane_mask,
                             uint8_t byte_mask = ExecutionPlugin::kFullByteMask) {
    if (!observes_vgpr_reads_) {
      return;
    }
    dispatch_wave_hot_hook(wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_vgpr_reads && plugin_observes_hot_hooks(index, wf, cached)) {
          entry.plugin->onAmdgpuReadVgprLanes(wf, physical_reg, lane_mask, byte_mask);
        }
      }
    });
  }

  void onAmdgpuWriteVgprLanes(const amdgpu::Wavefront *wf, uint32_t physical_reg,
                              uint64_t lane_mask,
                              uint8_t byte_mask = ExecutionPlugin::kFullByteMask) {
    if (!observes_vgpr_writes_) {
      return;
    }
    dispatch_wave_hot_hook(wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_vgpr_writes && plugin_observes_hot_hooks(index, wf, cached)) {
          entry.plugin->onAmdgpuWriteVgprLanes(wf, physical_reg, lane_mask, byte_mask);
        }
      }
    });
  }

  void onAmdgpuReadSgpr(const amdgpu::Wavefront *wf, uint32_t physical_reg) {
    if (!observes_sgpr_reads_) {
      return;
    }
    dispatch_wave_hot_hook(wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_sgpr_reads && plugin_observes_hot_hooks(index, wf, cached)) {
          entry.plugin->onAmdgpuReadSgpr(wf, physical_reg);
        }
      }
    });
  }

  void onAmdgpuReadScalarRegister(const amdgpu::Wavefront *wf, RegisterRef reg) {
    if (!observes_sgpr_reads_) {
      return;
    }
    dispatch_wave_hot_hook(wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_sgpr_reads && plugin_observes_hot_hooks(index, wf, cached)) {
          entry.plugin->onAmdgpuReadScalarRegister(wf, reg);
        }
      }
    });
  }

  void onAmdgpuWriteScalarRegister(const amdgpu::Wavefront *wf, RegisterRef reg) {
    if (!observes_scalar_register_writes_) {
      return;
    }
    dispatch_wave_hot_hook(wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        if (entry.observes_scalar_register_writes && plugin_observes_hot_hooks(index, wf, cached)) {
          entry.plugin->onAmdgpuWriteScalarRegister(wf, reg);
        }
      }
    });
  }

  bool observes_register_hazards() const { return observes_register_hazards_; }

  bool observes_register_hazards_fast(const amdgpu::Wavefront &wf) const {
    if (!observes_register_hazards_) {
      return false;
    }
    if (has_hot_hook_subscription_cache(&wf)) {
      return wf.hot_hook_observes_register_hazards_;
    }
    return observes_register_hazards(wf);
  }

  [[gnu::cold]] RJ_NOINLINE bool observes_register_hazards(const amdgpu::Wavefront &wf) const {
    if (!observes_register_hazards_) {
      return false;
    }
    const bool cached = has_hot_hook_subscription_cache(&wf);
    for (size_t index = 0; index != plugins_.size(); ++index) {
      if (plugins_[index].hazards && plugin_observes_hot_hooks(index, &wf, cached)) {
        return true;
      }
    }
    return false;
  }

  void onAmdgpuRegisterHazard(const amdgpu::RegisterHazardObservation &finding,
                              const amdgpu::Wavefront &wf) {
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto *observer = plugins_[index].hazards;
        if (observer && plugin_observes_hot_hooks(index, &wf, cached)) {
          observer->onAmdgpuRegisterHazard(finding, wf);
        }
      }
    });
  }

  void onAmdgpuTrapEntered(amdgpu::Wavefront &wf) {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        if (auto *observer = dynamic_cast<AmdgpuTrapEntryObserver *>(entry.plugin.get())) {
          observer->onAmdgpuTrapEntered(wf);
        }
      }
    });
  }

  void onAmdgpuImplicitMemoryWait(amdgpu::Wavefront &wf, const amdgpu::WaitFields &fields) {
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto *observer =
            dynamic_cast<AmdgpuImplicitMemoryWaitObserver *>(plugins_[index].plugin.get());
        if (observer && plugin_observes_hot_hooks(index, &wf, cached)) {
          observer->onAmdgpuImplicitMemoryWait(wf, fields);
        }
      }
    });
  }

  void onAmdgpuBarrierResolved(std::span<amdgpu::Wavefront *> wavefronts, BarrierKind kind) {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuBarrierResolved(wavefronts, kind);
      }
    });
  }

  // Signal, state read and wait fire for one wave at a time, as often as its
  // barrier instructions execute, so like the per-instruction hooks they
  // serialize only for plugins that require serial hot hooks. Unlike those
  // hooks they are not filtered by a plugin's per-wave subscription.
  void onAmdgpuBarrierSignaled(const amdgpu::Wavefront &wf, const BarrierRound &round) {
    dispatch_with_optional_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuBarrierSignaled(wf, round);
      }
    });
  }

  void onAmdgpuBarrierStateRead(const amdgpu::Wavefront &wf, const BarrierRound &round) {
    dispatch_with_optional_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuBarrierStateRead(wf, round);
      }
    });
  }

  /// Report a completed round: onAmdgpuBarrierResolved() with every wave it
  /// notified, then onAmdgpuBarrierRoundCompleted() with those waves and the
  /// ones whose completion bit it set, under one acquisition of the callback
  /// lock. The simulator reports every completion through this entry.
  void onAmdgpuBarrierRoundResolved(std::span<amdgpu::Wavefront *> notified,
                                    std::span<amdgpu::Wavefront *> armed,
                                    const BarrierRound &round) {
    dispatch_with_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuBarrierResolved(notified, round.kind);
      }
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuBarrierRoundCompleted(notified, armed, round);
      }
    });
  }

  void onAmdgpuBarrierWaitPassed(const amdgpu::Wavefront &wf, const BarrierRound &round) {
    dispatch_with_optional_plugin_lock([&]() {
      for (auto &entry : plugins_) {
        entry.plugin->onAmdgpuBarrierWaitPassed(wf, round);
      }
    });
  }

  static std::shared_ptr<ExecutionPluginGroup> empty_group() {
#if defined(RJ_DISABLE_INTERPOSER)
    // Explicit hosts finish VM teardown before unloading the library.
    static auto instance = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    return instance;
#else
    // The interposer may defer joining its engine until HIP/ROCr close their
    // KFD references, after static destructors run. Retain the default group
    // through that process-teardown interval.
    static std::shared_ptr<ExecutionPluginGroup> *instance =
        new std::shared_ptr<ExecutionPluginGroup>(
            std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{}));
    return *instance;
#endif
  }

private:
  friend class test::ExecutionPluginGroupTestAccess;

  // Keep mutex handling out of the callbacks that run without serialization.
  template <typename Callback> RJ_NOINLINE void dispatch_with_plugin_lock(Callback &&callback) {
    if (plugins_.empty()) {
      return;
    }
    std::lock_guard<std::recursive_mutex> lock(callback_mutex_);
    ++callback_lock_acquisitions_;
    std::forward<Callback>(callback)();
  }

  template <typename Callback> void dispatch_with_optional_plugin_lock(Callback &&callback) {
    if (plugins_.empty()) {
      return;
    }
    if (serialize_hot_hooks_) {
      dispatch_with_plugin_lock(std::forward<Callback>(callback));
    } else {
      std::forward<Callback>(callback)();
    }
  }

  template <typename Callback>
  void dispatch_async_hook(const amdgpu::Wavefront *wf, Callback &&callback) {
    dispatch_wave_hot_hook(wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        const auto &entry = plugins_[index];
        if (entry.observes_async_instruction_issued &&
            plugin_observes_hot_hooks(index, wf, cached)) {
          callback(*entry.plugin);
        }
      }
    });
  }

  [[nodiscard]] bool has_hot_hook_subscription_cache(const amdgpu::Wavefront *wf) const {
    return wf != nullptr && wf->hot_hook_subscriptions_valid_ &&
           wf->hot_hook_subscriptions_.size() == plugins_.size();
  }

  void dispatch_routed_memory(const amdgpu::RoutedMemoryIssue *issue,
                              const amdgpu::MemoryAccessObservation *traffic,
                              const Instruction &inst, amdgpu::Wavefront &wf) {
    dispatch_wave_hot_hook(&wf, [&](bool cached) {
      for (size_t index = 0; index != plugins_.size(); ++index) {
        auto &entry = plugins_[index];
        const bool notify_issue = issue && entry.routed_issue;
        const bool notify_traffic = traffic && entry.observes_memory_routing;
        if ((notify_issue || notify_traffic) && plugin_observes_hot_hooks(index, &wf, cached)) {
          if (notify_issue) {
            entry.routed_issue->onAmdgpuRoutedMemoryIssue(*issue, inst, wf);
          }
          if (notify_traffic) {
            entry.plugin->onAmdgpuMemoryAccessRouted(*traffic, inst, wf);
          }
        }
      }
    });
  }

  [[nodiscard]] bool plugin_observes_hot_hooks(size_t index, const amdgpu::Wavefront *wf,
                                               bool cached) const {
    if (cached) {
      return wf->hot_hook_subscriptions_[index] != 0;
    }
    return plugins_[index].plugin->observes_hot_hooks_for_wavefront(wf);
  }

  static void invalidate_hot_hook_subscription_cache(amdgpu::Wavefront &wf) {
    wf.hot_hook_subscriptions_valid_ = false;
    wf.hot_hook_observer_count_ = 0;
    wf.hot_hook_observes_register_hazards_ = false;
  }

  void publish_hot_hook_subscription_cache(amdgpu::Wavefront &wf) const {
    wf.hot_hook_subscriptions_.resize(plugins_.size());
    uint32_t observers = 0;
    bool hazard_observers = false;
    for (size_t index = 0; index != plugins_.size(); ++index) {
      const bool observes = plugins_[index].plugin->observes_hot_hooks_for_wavefront(&wf);
      wf.hot_hook_subscriptions_[index] = static_cast<uint8_t>(observes);
      observers += static_cast<uint32_t>(observes);
      hazard_observers |= observes && plugins_[index].hazards != nullptr;
    }
    wf.hot_hook_observer_count_ = observers;
    wf.hot_hook_observes_register_hazards_ = hazard_observers;
    wf.hot_hook_subscriptions_valid_ = true;
  }

  template <typename Callback>
  void dispatch_wave_hot_hook(const amdgpu::Wavefront *wf, Callback &&callback) {
    if (plugins_.empty()) {
      return;
    }
    const bool cached = has_hot_hook_subscription_cache(wf);
    if (cached) {
      if (wf->hot_hook_observer_count_ == 0) {
        return;
      }
    } else {
      bool observed = false;
      for (const auto &entry : plugins_) {
        if (entry.plugin->observes_hot_hooks_for_wavefront(wf)) {
          observed = true;
          break;
        }
      }
      if (!observed) {
        return;
      }
    }
    if (serialize_hot_hooks_) {
      dispatch_with_plugin_lock([&]() { std::forward<Callback>(callback)(cached); });
    } else {
      std::forward<Callback>(callback)(cached);
    }
  }

  // Infrequent hooks may synchronously fire hot register hooks. Recursive
  // acquisition preserves one cross-hook serialization domain without
  // deadlocking that same-thread re-entry.
  std::recursive_mutex callback_mutex_;
  // Read only through the friend test seam. The mutex protects increments;
  // empty groups return before touching either the mutex or this counter.
  uint64_t callback_lock_acquisitions_ = 0;
  bool serialize_hot_hooks_ = false;
  bool observes_before_execute_instruction_ = false;
  bool observes_after_execute_instruction_ = false;
  uint64_t after_execute_instruction_flags_ = 0;
  bool observes_async_instruction_issued_ = false;
  bool observes_memory_instruction_routing_ = false;
  bool observes_register_hazards_ = false;
  bool observes_vgpr_reads_ = false;
  bool observes_vgpr_writes_ = false;
  bool observes_memory_routing_ = false;
  bool observes_routed_memory_issues_ = false;
  bool observes_lds_direct_reads_ = false;
  bool observes_tensor_dma_memory_access_ = false;
  bool observes_tensor_dma_issue_ = false;
  bool observes_lds_barrier_arrival_ = false;
  bool observes_sgpr_reads_ = false;
  bool observes_scalar_register_writes_ = false;
  bool supports_async_instructions_ = true;

  /// Internal fanout over sinks whose lifetime is guaranteed by the owning
  /// group or SinkBundle. It is deliberately not part of the public sink API.
  class FanoutSink final : public PluginSink {
  public:
    explicit FanoutSink(std::mutex &mutex) : mutex_(mutex) {}

    void add(PluginSink &sink) { children_.push_back(&sink); }
    void write(std::string_view msg) override {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto *sink : children_) {
        sink->write(msg);
      }
    }
    bool empty() const { return children_.empty(); }

  private:
    std::mutex &mutex_;
    std::vector<PluginSink *> children_;
  };

private:
  /// Owns one fanout sink and any per-fanout child sinks. Member order ensures
  /// the fanout is destroyed before the children it references.
  class SinkBundle {
  public:
    SinkBundle() = default;

    [[nodiscard]] PluginSink *get() const { return fanout_.get(); }

  private:
    friend class ExecutionPluginGroup;
    std::vector<std::unique_ptr<PluginSink>> children_;
    std::unique_ptr<FanoutSink> fanout_;
  };

  /// Build a sink combining configured sinks + optional file sink.
  /// Returns an empty bundle if no sinks are configured.
  [[nodiscard]] SinkBundle build_sink_bundle(const std::string &file_name) {
    const bool has_file = !sink_dir_.empty() && !file_name.empty();
    if (configured_sinks_.empty() && !has_file) {
      return {};
    }

    SinkBundle result;
    auto fanout = std::make_unique<FanoutSink>(sink_mutex_);
    for (const auto &s : configured_sinks_) {
      fanout->add(*s);
    }
    if (has_file) {
      auto fs = std::make_unique<FileSink>(sink_dir_ + "/" + file_name);
      if (fs->is_open()) {
        fanout->add(*fs);
        result.children_.push_back(std::move(fs));
      } else if (fanout->empty()) {
        // Preserve output when the file was the only requested destination.
        // Do not add stderr when another configured sink is already usable,
        // because doing so would unexpectedly duplicate output.
        auto fallback = std::make_unique<StderrSink>();
        fanout->add(*fallback);
        result.children_.push_back(std::move(fallback));
      }
    }
    result.fanout_ = std::move(fanout);
    return result;
  }

  // These sinks are declared before plugin entries so plugins and their local
  // fanouts are destroyed before the configured sinks they reference.
  std::mutex sink_mutex_;
  std::vector<std::unique_ptr<PluginSink>> configured_sinks_;
  std::string sink_dir_;
  struct DiscardSink final : PluginSink {
    void write(std::string_view) override {}
  } discard_sink_;
  bool sinks_deferred_ = false;
  /// Owns the sink assigned to one plugin. The plugin is declared last and is
  /// therefore destroyed before its sink bundle.
  struct PluginEntry {
    SinkBundle sink;
    bool observes_before_execute_instruction = true;
    bool observes_after_execute_instruction = true;
    uint64_t after_execute_instruction_flags = ExecutionPlugin::kAllAfterExecuteInstructions;
    bool observes_async_instruction_issued = true;
    bool observes_memory_instruction_routing = true;
    bool observes_vgpr_reads = true;
    bool observes_vgpr_writes = true;
    bool observes_sgpr_reads = true;
    bool observes_scalar_register_writes = true;
    bool observes_memory_routing = false;
    bool observes_tensor_dma_memory_access = false;
    bool observes_tensor_dma_issue = false;
    bool observes_lds_direct_reads = false;
    bool observes_lds_barrier_arrival = false;
    bool requires_serial_hot_hooks = false;
    bool supports_async_instructions = true;
    AmdgpuRegisterHazardObserver *hazards;
    AmdgpuRoutedMemoryIssueObserver *routed_issue;
    OwnedPlugin plugin;

    bool observes_routed_memory() const { return observes_memory_routing || routed_issue; }
  };

  void include_hook_policy(const PluginEntry &entry) {
    observes_register_hazards_ |= entry.hazards != nullptr;
    serialize_hot_hooks_ |= entry.requires_serial_hot_hooks;
    observes_before_execute_instruction_ |= entry.observes_before_execute_instruction;
    observes_after_execute_instruction_ |= entry.observes_after_execute_instruction;
    after_execute_instruction_flags_ |= entry.after_execute_instruction_flags;
    observes_async_instruction_issued_ |= entry.observes_async_instruction_issued;
    observes_memory_instruction_routing_ |= entry.observes_memory_instruction_routing;
    observes_vgpr_reads_ |= entry.observes_vgpr_reads;
    observes_vgpr_writes_ |= entry.observes_vgpr_writes;
    observes_sgpr_reads_ |= entry.observes_sgpr_reads;
    observes_scalar_register_writes_ |= entry.observes_scalar_register_writes;
    observes_memory_routing_ |= entry.observes_memory_routing;
    observes_routed_memory_issues_ |= entry.routed_issue != nullptr;
    observes_tensor_dma_memory_access_ |= entry.observes_tensor_dma_memory_access;
    observes_tensor_dma_issue_ |= entry.observes_tensor_dma_issue;
    observes_lds_direct_reads_ |= entry.observes_lds_direct_reads;
    observes_lds_barrier_arrival_ |= entry.observes_lds_barrier_arrival;
    supports_async_instructions_ &= entry.supports_async_instructions;
  }

  std::vector<PluginEntry> plugins_;
};

} // namespace rocjitsu
