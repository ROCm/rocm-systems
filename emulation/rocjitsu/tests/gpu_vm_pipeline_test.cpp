// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "async_vm_test_support.h"
#include "cdna5_sim_test_common.h"

#include "rocjitsu/isa/arch/amdgpu/shared/tensor_dma.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/kmd/linux/legacy_gpu_vm.h"
#include "rocjitsu/vm/amdgpu/cu/cluster_lds_multicast.h"
#include "rocjitsu/vm/amdgpu/cu/decoded_instruction_cache.h"
#include "rocjitsu/vm/amdgpu/cu/graphics/image_address.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4_packet_processor.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/plugins/plugin_config_resolver.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"
#include "util/statistics.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <latch>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace rocjitsu;
using namespace rocjitsu::test::cdna5;

class TestMemoryInstruction final : public Instruction {
public:
  explicit TestMemoryInstruction(std::unique_ptr<DynamicInstState> state)
      : Instruction("test_mem", nullptr) {
    flags_ |= MEMORY_OP;
    set_data(std::move(state));
  }
};

class MemoryLifecyclePlugin final : public ExecutionPlugin {
public:
  MemoryLifecyclePlugin() : ExecutionPlugin("vm-memory-lifecycle") {}

  void onAmdgpuBeforeExecuteInstruction(uint64_t, const Instruction &inst,
                                        amdgpu::Wavefront &) override {
    if (inst.mnemonic() == kMnemonic) {
      ++before_count;
    }
  }

  void onAmdgpuAfterExecuteInstruction(uint64_t, const Instruction &inst,
                                       amdgpu::Wavefront &) override {
    if (inst.mnemonic() == kMnemonic) {
      ++after_count;
    }
  }

  void onAmdgpuRouteMemoryInstruction(const Instruction &inst, amdgpu::Wavefront &) override {
    if (inst.mnemonic() == kMnemonic) {
      ++route_count;
    }
  }

  static constexpr std::string_view kMnemonic = "global_load_b32";
  uint32_t before_count = 0;
  uint32_t after_count = 0;
  uint32_t route_count = 0;
};

class InvalidAtomicOperationPlugin final : public ExecutionPlugin {
public:
  InvalidAtomicOperationPlugin() : ExecutionPlugin("invalid-atomic-operation") {}

  void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &,
                                        amdgpu::Wavefront &) override {
    if (pc == successor_pc) {
      ++successor_executions;
    }
  }

  uint64_t successor_pc = 0;
  uint32_t successor_executions = 0;

  void onAmdgpuRouteMemoryInstruction(const Instruction &inst, amdgpu::Wavefront &) override {
    // Inject a malformed operation after valid instruction execution prepares its state.
    auto *state = const_cast<amdgpu::VectorMemState *>(inst.data_as<amdgpu::VectorMemState>());
    state->atomic_op = static_cast<amdgpu::AtomicOp>(0xff);
  }
};

class TestExternalAddressSpace final : public amdgpu::AddressSpaceTranslator,
                                       public amdgpu::PhysicalMemoryAccess {
public:
  std::optional<uint64_t> unavailable_translation_address;

  struct AccessRecord {
    uint64_t address = 0;
    std::size_t size = 0;
  };

  explicit TestExternalAddressSpace(std::size_t size = 64 * 1024) : bytes_(size) {}

  amdgpu::VmDataRoute classify_data_route(uint64_t address, std::size_t size,
                                          amdgpu::VmAccessKind access) const override {
    if (data_route) {
      return data_route(address, size, access);
    }
    return amdgpu::VmDataRoute::Local;
  }

  amdgpu::VmTranslationResult translate(uint64_t address, std::size_t size,
                                        amdgpu::VmAccessKind access) const override {
    if (unavailable_translation_address == address) {
      return {.outcome = amdgpu::VmAccessOutcome::Unavailable, .translation = {}};
    }
    if (size == 0 || address > bytes_.size() || size > bytes_.size() - address) {
      return {.outcome = amdgpu::VmAccessOutcome::Faulted, .translation = {}};
    }
    if (access == amdgpu::VmAccessKind::Atomic && !atomic_allowed_) {
      return {.outcome = amdgpu::VmAccessOutcome::Faulted, .translation = {}};
    }
    uint64_t contiguous_bytes = bytes_.size() - address;
    if (translation_granule != 0) {
      const uint64_t granule_remaining = translation_granule - address % translation_granule;
      contiguous_bytes = std::min(contiguous_bytes, granule_remaining);
    }
    return {
        .outcome = amdgpu::VmAccessOutcome::Complete,
        .translation = {.domain = translation_domain,
                        .address = address,
                        .contiguous_bytes = contiguous_bytes,
                        .mtype = amdgpu::Mtype::RW,
                        .permissions = {.readable = true, .writable = true, .executable = true}}};
  }

  amdgpu::VmAccessOutcome read(amdgpu::VmMemoryDomain domain, uint64_t address,
                               std::span<std::byte> bytes) override {
    std::lock_guard lock(mutex_);
    ++read_calls;
    last_read = {.address = address, .size = bytes.size()};
    read_history.push_back(last_read);
    if (domain == amdgpu::VmMemoryDomain::Compatibility || !contains(address, bytes.size())) {
      return amdgpu::VmAccessOutcome::Faulted;
    }
    if (faulted_read_call == read_calls) {
      return amdgpu::VmAccessOutcome::Faulted;
    }
    if (unavailable_read_call == read_calls) {
      unavailable_read_call = 0;
      return amdgpu::VmAccessOutcome::Unavailable;
    }
    std::ranges::copy_n(bytes_.begin() + static_cast<std::ptrdiff_t>(address), bytes.size(),
                        bytes.begin());
    return amdgpu::VmAccessOutcome::Complete;
  }

  amdgpu::VmAccessOutcome write(amdgpu::VmMemoryDomain domain, uint64_t address,
                                std::span<const std::byte> bytes) override {
    std::lock_guard lock(mutex_);
    ++write_calls;
    last_write = {.address = address, .size = bytes.size()};
    write_history.push_back(last_write);
    if (domain == amdgpu::VmMemoryDomain::Compatibility || !contains(address, bytes.size())) {
      return amdgpu::VmAccessOutcome::Faulted;
    }
    if (faulted_write_call == write_calls) {
      return amdgpu::VmAccessOutcome::Faulted;
    }
    if (unavailable_write_call == write_calls) {
      unavailable_write_call = 0;
      return amdgpu::VmAccessOutcome::Unavailable;
    }
    std::ranges::copy(bytes, bytes_.begin() + static_cast<std::ptrdiff_t>(address));
    return amdgpu::VmAccessOutcome::Complete;
  }

  amdgpu::AtomicLoadResult atomic_load(amdgpu::VmMemoryDomain domain, uint64_t address,
                                       uint32_t width) override {
    std::lock_guard lock(mutex_);
    ++atomic_load_calls;
    if (unavailable_atomic_load_call == atomic_load_calls) {
      unavailable_atomic_load_call = 0;
      return {.outcome = amdgpu::VmAccessOutcome::Unavailable};
    }
    if (next_atomic_load_outcome != amdgpu::VmAccessOutcome::Complete) {
      const amdgpu::VmAccessOutcome outcome = next_atomic_load_outcome;
      next_atomic_load_outcome = amdgpu::VmAccessOutcome::Complete;
      return {.outcome = outcome};
    }
    if (!valid_atomic(domain, address, width)) {
      return {.outcome = amdgpu::VmAccessOutcome::Faulted};
    }
    uint64_t value = 0;
    std::memcpy(&value, bytes_.data() + address, width);
    return {.outcome = amdgpu::VmAccessOutcome::Complete, .value = value};
  }

  amdgpu::VmAccessOutcome atomic_store(amdgpu::VmMemoryDomain domain, uint64_t address,
                                       uint32_t width, uint64_t value) override {
    std::lock_guard lock(mutex_);
    ++atomic_store_calls;
    if (unavailable_atomic_store_address && address == *unavailable_atomic_store_address) {
      ++unavailable_atomic_store_hits;
      return amdgpu::VmAccessOutcome::Unavailable;
    }
    if (!valid_atomic(domain, address, width)) {
      return amdgpu::VmAccessOutcome::Faulted;
    }
    std::memcpy(bytes_.data() + address, &value, width);
    return amdgpu::VmAccessOutcome::Complete;
  }

  amdgpu::AtomicCompareExchangeResult compare_exchange(amdgpu::VmMemoryDomain domain,
                                                       uint64_t address, uint32_t width,
                                                       uint64_t expected,
                                                       uint64_t desired) override {
    std::lock_guard lock(mutex_);
    ++compare_exchange_calls;
    if (!valid_atomic(domain, address, width)) {
      return {.outcome = amdgpu::VmAccessOutcome::Faulted};
    }
    uint64_t observed = 0;
    std::memcpy(&observed, bytes_.data() + address, width);
    const uint64_t mask = width == sizeof(uint64_t) ? UINT64_MAX : UINT32_MAX;
    if (forced_compare_exchange_misses != 0) {
      --forced_compare_exchange_misses;
      observed = (observed + 1) & mask;
      std::memcpy(bytes_.data() + address, &observed, width);
      return {
          .outcome = amdgpu::VmAccessOutcome::Complete, .observed = observed, .exchanged = false};
    }
    const bool exchanged = (observed & mask) == (expected & mask);
    if (exchanged) {
      std::memcpy(bytes_.data() + address, &desired, width);
    }
    return {
        .outcome = amdgpu::VmAccessOutcome::Complete, .observed = observed, .exchanged = exchanged};
  }

  amdgpu::VmAccessOutcome atomic_modify(amdgpu::VmMemoryDomain domain, uint64_t address,
                                        uint32_t width, const AtomicMutation &mutation) override {
    std::lock_guard lock(mutex_);
    ++atomic_modify_calls;
    if (atomic_modify_calls == unavailable_atomic_modify_call) {
      return amdgpu::VmAccessOutcome::Unavailable;
    }
    if (!valid_atomic(domain, address, width)) {
      return amdgpu::VmAccessOutcome::Faulted;
    }
    mutation(std::span(bytes_).subspan(address, width));
    return amdgpu::VmAccessOutcome::Complete;
  }

  template <typename T> void store(uint64_t address, T value) {
    std::lock_guard lock(mutex_);
    ASSERT_TRUE(contains(address, sizeof(value)));
    std::memcpy(bytes_.data() + address, &value, sizeof(value));
  }

  template <typename T> T load(uint64_t address) const {
    std::lock_guard lock(mutex_);
    T value{};
    EXPECT_TRUE(contains(address, sizeof(value)));
    if (contains(address, sizeof(value))) {
      std::memcpy(&value, bytes_.data() + address, sizeof(value));
    }
    return value;
  }

  bool atomic_allowed_ = true;
  std::function<amdgpu::VmDataRoute(uint64_t, std::size_t, amdgpu::VmAccessKind)> data_route;
  amdgpu::VmMemoryDomain translation_domain = amdgpu::VmMemoryDomain::System;
  amdgpu::VmAccessOutcome next_atomic_load_outcome = amdgpu::VmAccessOutcome::Complete;
  uint64_t translation_granule = 0;
  uint32_t unavailable_read_call = 0;
  uint32_t faulted_read_call = 0;
  uint32_t unavailable_write_call = 0;
  uint32_t faulted_write_call = 0;
  uint32_t unavailable_atomic_load_call = 0;
  uint32_t read_calls = 0;
  uint32_t write_calls = 0;
  uint32_t atomic_load_calls = 0;
  uint32_t atomic_modify_calls = 0;
  uint32_t unavailable_atomic_modify_call = 0;
  uint32_t atomic_store_calls = 0;
  uint32_t unavailable_atomic_store_hits = 0;
  uint32_t compare_exchange_calls = 0;
  uint32_t forced_compare_exchange_misses = 0;
  std::optional<uint64_t> unavailable_atomic_store_address;
  AccessRecord last_read;
  AccessRecord last_write;
  std::vector<AccessRecord> read_history;
  std::vector<AccessRecord> write_history;

private:
  bool contains(uint64_t address, std::size_t size) const {
    return address <= bytes_.size() && size <= bytes_.size() - address;
  }

  bool valid_atomic(amdgpu::VmMemoryDomain domain, uint64_t address, uint32_t width) const {
    return domain == amdgpu::VmMemoryDomain::System &&
           (width == sizeof(uint16_t) || width == sizeof(uint32_t) || width == sizeof(uint64_t)) &&
           address % width == 0 && contains(address, width);
  }

  mutable std::mutex mutex_;
  std::vector<std::byte> bytes_;
};

class TranslatedPipelineContext {
public:
  Gfx1250Sim sim;
  std::shared_ptr<TestExternalAddressSpace> external = std::make_shared<TestExternalAddressSpace>();
  amdgpu::ComputeUnitCore *cu = nullptr;
  amdgpu::Wavefront *wf = nullptr;
  amdgpu::AddressSpaceHandle address_space;

  void initialize(bool legacy_cache_compatible = false, bool xcnt_checks = false) {
    if (xcnt_checks) {
      std::ifstream file(kGfx1250ConfigPath);
      ASSERT_TRUE(file.is_open());
      std::string config(std::istreambuf_iterator<char>{file}, {});
      const auto cu_config = config.find("\"type\": \"compute_unit\"");
      ASSERT_NE(cu_config, std::string::npos);
      const auto parameters = config.find('[', config.find("\"config\"", cu_config));
      ASSERT_NE(parameters, std::string::npos);
      config.insert(parameters + 1, R"({"key":"xcnt_diagnostics","value":"warn"},)");
      ASSERT_NO_FATAL_FAILURE(sim.initialize(config));
    } else {
      ASSERT_NO_FATAL_FAILURE(sim.initialize());
    }
    cu = sim.cu();
    address_space = sim.soc->gpu_vm().register_address_space(77, external, external, {},
                                                             legacy_cache_compatible);
    cu->set_gpu_vm(&sim.soc->gpu_vm());
    wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
    if (wf != nullptr) {
      wf->set_process_id(77);
      wf->set_address_space(address_space);
      wf->set_exec(0x3u);
    }
  }
};

class TrackedMemoryInstruction final : public Instruction {
public:
  explicit TrackedMemoryInstruction(uint32_t &destructions)
      : Instruction("tracked_memory", nullptr), destructions_(destructions) {
    flags_ |= MEMORY_OP;
  }
  ~TrackedMemoryInstruction() override { ++destructions_; }

private:
  uint32_t &destructions_;
};

class OwnershipTestPipeline final : public amdgpu::MemoryPipeline {
public:
  OwnershipTestPipeline() : MemoryPipeline(amdgpu::WaitCounterType::VMCNT) {}

  amdgpu::VmAccessOutcome access = amdgpu::VmAccessOutcome::Complete;
  amdgpu::MemoryAccessCompletion completion = amdgpu::MemoryAccessCompletion::Complete;
  bool complete_inline = false;
  uint32_t access_calls = 0;
  uint32_t writeback_calls = 0;
  uint8_t counters_at_writeback = 0;
  std::function<void(amdgpu::Wavefront &)> before_completion;

  void complete_pending() {
    ASSERT_TRUE(pending_completion_);
    amdgpu::MemoryAccessDeferredCompletion completion = std::move(pending_completion_);
    completion();
  }

protected:
  amdgpu::VmAccessOutcome initiate_access(Instruction &, amdgpu::Wavefront &) override {
    ++access_calls;
    return access;
  }

  amdgpu::MemoryAccessCompletion
  complete_access(Instruction &, amdgpu::Wavefront &wave,
                  const amdgpu::MemoryAccessCompletionFactory &take_completion) override {
    ++writeback_calls;
    counters_at_writeback = wave.wait_counters().vmcnt;
    if (before_completion) {
      before_completion(wave);
    }
    if (completion == amdgpu::MemoryAccessCompletion::Deferred) {
      if (complete_inline) {
        take_completion()();
      } else {
        pending_completion_ = take_completion();
      }
    }
    return completion;
  }

private:
  amdgpu::MemoryAccessDeferredCompletion pending_completion_;
};

TEST(GpuVmPipeline, SynchronousCompletionReturnsOwnerAfterWritebackAndCounterRelease) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  uint32_t destructions = 0;
  std::unique_ptr<Instruction> instruction =
      std::make_unique<TrackedMemoryInstruction>(destructions);
  Instruction *original = instruction.get();
  OwnershipTestPipeline pipeline;
  constexpr uint32_t kDestination = 10;
  const uint32_t destination = context.wf->sgpr_alloc().base + kDestination;
  pipeline.before_completion = [&](amdgpu::Wavefront &wave) {
    EXPECT_EQ(instruction, nullptr);
    context.cu->write_sgpr(destination, pipeline.writeback_calls);
    wave.set_state(amdgpu::WfState::VM_RETRY);
  };

  for (uint32_t issue = 1; issue <= 2; ++issue) {
    ASSERT_EQ(pipeline.issue_deferred(instruction, *context.wf), amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(instruction.get(), original);
    EXPECT_EQ(context.cu->read_sgpr_storage(destination), issue);
    EXPECT_EQ(pipeline.counters_at_writeback, 1u);
    EXPECT_TRUE(context.wf->wait_counters().empty());
    EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
    EXPECT_EQ(destructions, 0u);
  }
  instruction.reset();
  EXPECT_EQ(destructions, 1u);
}

TEST(GpuVmPipeline, FailedIssueAndWritebackDestroyCallerOwner) {
  for (amdgpu::VmAccessOutcome access :
       {amdgpu::VmAccessOutcome::Faulted, amdgpu::VmAccessOutcome::Malformed,
        amdgpu::VmAccessOutcome::Complete}) {
    SCOPED_TRACE(static_cast<unsigned>(access));
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    uint32_t destructions = 0;
    std::unique_ptr<Instruction> instruction =
        std::make_unique<TrackedMemoryInstruction>(destructions);
    OwnershipTestPipeline pipeline;
    pipeline.access = access;
    pipeline.completion = amdgpu::MemoryAccessCompletion::Failed;

    const amdgpu::VmAccessOutcome expected =
        access == amdgpu::VmAccessOutcome::Complete ? amdgpu::VmAccessOutcome::Malformed : access;
    EXPECT_EQ(pipeline.issue_deferred(instruction, *context.wf), expected);
    EXPECT_EQ(instruction, nullptr);
    EXPECT_EQ(destructions, 1u);
    EXPECT_EQ(pipeline.writeback_calls, access == amdgpu::VmAccessOutcome::Complete ? 1u : 0u);
    EXPECT_TRUE(context.wf->wait_counters().empty());
    EXPECT_TRUE(pipeline.empty());
  }
}

TEST(GpuVmPipeline, DeferredCompletionConsumesOwnerIncludingInlineCallback) {
  for (bool complete_inline : {false, true}) {
    SCOPED_TRACE(complete_inline);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    uint32_t destructions = 0;
    std::unique_ptr<Instruction> instruction =
        std::make_unique<TrackedMemoryInstruction>(destructions);
    OwnershipTestPipeline pipeline;
    pipeline.completion = amdgpu::MemoryAccessCompletion::Deferred;
    pipeline.complete_inline = complete_inline;

    EXPECT_EQ(pipeline.issue_deferred(instruction, *context.wf), amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(instruction, nullptr);
    EXPECT_EQ(pipeline.counters_at_writeback, 1u);
    if (!complete_inline) {
      EXPECT_EQ(destructions, 0u);
      EXPECT_EQ(context.wf->wait_counters().vmcnt, 1u);
      pipeline.complete_pending();
    }
    EXPECT_EQ(destructions, 1u);
    EXPECT_TRUE(context.wf->wait_counters().empty());
    EXPECT_TRUE(pipeline.empty());
  }
}

TEST(GpuVmPipeline, UnavailableIssueConsumesOwnerThroughRetryOrCancellation) {
  for (bool cancel : {false, true}) {
    SCOPED_TRACE(cancel);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    uint32_t destructions = 0;
    std::unique_ptr<Instruction> instruction =
        std::make_unique<TrackedMemoryInstruction>(destructions);
    OwnershipTestPipeline pipeline;
    pipeline.access = amdgpu::VmAccessOutcome::Unavailable;

    EXPECT_EQ(pipeline.issue_deferred(instruction, *context.wf), amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(instruction, nullptr);
    EXPECT_EQ(destructions, 0u);
    EXPECT_EQ(context.wf->wait_counters().vmcnt, 1u);
    EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
    EXPECT_FALSE(pipeline.empty());
    if (cancel) {
      pipeline.cancel(*context.wf);
      context.cu->free_wavefront_resources(*context.wf);
    } else {
      pipeline.access = amdgpu::VmAccessOutcome::Complete;
      pipeline.tick();
      EXPECT_EQ(pipeline.counters_at_writeback, 1u);
      EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
    }
    EXPECT_TRUE(pipeline.empty());
    EXPECT_TRUE(context.wf->wait_counters().empty());
    EXPECT_EQ(destructions, 1u);
  }
}

TEST(GpuVmPipeline, StaleCompletionDestroysOwnerWithoutTouchingReplacementWave) {
  for (bool deferred : {false, true}) {
    SCOPED_TRACE(deferred);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    uint32_t destructions = 0;
    std::unique_ptr<Instruction> instruction =
        std::make_unique<TrackedMemoryInstruction>(destructions);
    OwnershipTestPipeline pipeline;
    pipeline.completion = deferred ? amdgpu::MemoryAccessCompletion::Deferred
                                   : amdgpu::MemoryAccessCompletion::Complete;
    const uint64_t old_generation = context.wf->dispatch_generation();
    pipeline.before_completion = [&](amdgpu::Wavefront &wave) {
      context.cu->free_wavefront_resources(wave);
      amdgpu::Wavefront *replacement = context.cu->dispatch_wf(1, 0, kGfx1250ScalarSlots, 32);
      ASSERT_EQ(replacement, &wave);
      ASSERT_NE(replacement->dispatch_generation(), old_generation);
      replacement->wait_counters().vmcnt = 2;
      replacement->set_state(amdgpu::WfState::VM_RETRY);
    };

    EXPECT_EQ(pipeline.issue_deferred(instruction, *context.wf), amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(instruction, nullptr);
    if (deferred) {
      pipeline.complete_pending();
    }
    EXPECT_EQ(destructions, 1u);
    EXPECT_EQ(context.wf->wait_counters().vmcnt, 2u);
    EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  }
}

TEST(GpuVmPipeline, FinalCounterRetirementReturnsCompletedOwnerAfterWaveReset) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  uint32_t destructions = 0;
  std::unique_ptr<Instruction> instruction =
      std::make_unique<TrackedMemoryInstruction>(destructions);
  Instruction *original = instruction.get();
  OwnershipTestPipeline pipeline;
  pipeline.before_completion = [](amdgpu::Wavefront &wave) {
    wave.set_state(amdgpu::WfState::ENDING);
  };
  const uint64_t old_generation = context.wf->dispatch_generation();

  EXPECT_EQ(pipeline.issue_deferred(instruction, *context.wf), amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(instruction.get(), original);
  EXPECT_EQ(destructions, 0u);
  EXPECT_EQ(context.wf->dispatch_generation(), old_generation);
  EXPECT_TRUE(context.wf->is_halted());
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.wf->sgpr_alloc().count, 0u);
  EXPECT_EQ(context.wf->vgpr_alloc().count, 0u);
  instruction.reset();
  EXPECT_EQ(destructions, 1u);
}

class InstructionVmPlugin final : public ExecutionPlugin {
public:
  InstructionVmPlugin() : ExecutionPlugin("instruction-vm") {}
  void onAmdgpuBeforeExecuteInstruction(uint64_t, const Instruction &,
                                        amdgpu::Wavefront &wf) override {
    if (before_instruction) {
      before_instruction(wf);
    }
  }
  void onAmdgpuAfterExecuteInstruction(uint64_t, const Instruction &inst,
                                       amdgpu::Wavefront &wf) override {
    if (inst.mnemonic() == "s_nop") {
      ++nops;
    }
    if (after_instruction) {
      after_instruction(wf);
    }
  }
  uint32_t nops = 0;
  std::function<void(amdgpu::Wavefront &)> before_instruction;
  std::function<void(amdgpu::Wavefront &)> after_instruction;
};

void check_nested_step_preserves_outer_instruction_snapshot(bool retain, bool debugging = true) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  if (retain) {
    auto admitted = context.sim.soc->gpu_vm().snapshot_pinned(context.address_space);
    ASSERT_TRUE(admitted);
    context.wf->set_vm_access(
        util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(std::move(*admitted)));
  }
  constexpr uint64_t kCode = 0x1000, kData = 0x2000;
  constexpr uint32_t kValue = 0x12345678, kDestination = 1;
  constexpr auto load = cdna5::build_vglobal(
      cdna5::kGlobalLoadB32Vglobal, {.saddr = 0, .vdst = kDestination, .vaddr = 0, .ioffset = 0});
  context.external->store(kCode, std::array{load[0], load[1], load[2], S_ENDPGM_GFX12});
  context.external->store(kData, kValue);
  // A nested fetch fault must not replace the snapshot used to probe the
  // outer instruction's data access after its plugin callback returns.
  auto nested_backing = std::make_shared<TestExternalAddressSpace>(kData);
  const auto nested_handle =
      context.sim.soc->gpu_vm().register_translated(88, nested_backing, nested_backing);
  auto *nested = context.cu->dispatch_wf(1, kData, kGfx1250ScalarSlots, 32);
  ASSERT_NE(nested, nullptr);
  nested->set_dispatch_id(1);
  nested->set_process_id(88);
  nested->set_address_space(nested_handle);
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<InstructionVmPlugin>();
  bool entered = false;
  bool handle_nested_fault = !debugging;
  plugin->before_instruction = [&](amdgpu::Wavefront &wf) {
    if (&wf != context.wf || wf.pc != kCode || std::exchange(entered, true)) {
      return;
    }
    nested->set_debug_halted(false);
    wf.set_debug_halted(true);
    if (handle_nested_fault) {
      // A handled nested fetch fault leaves its PC available for retry.
      static_cast<void>(context.cu->step());
      EXPECT_EQ(nested->pc, kData);
      EXPECT_FALSE(handle_nested_fault);
    }
    static_cast<void>(context.cu->step());
    wf.set_debug_halted(false);
    // The recursive step must not retain its backing in the outer quantum.
    std::weak_ptr<TestExternalAddressSpace> retired = nested_backing;
    EXPECT_TRUE(context.sim.soc->gpu_vm().unregister_address_space(nested_handle));
    nested_backing.reset();
    EXPECT_TRUE(retired.expired());
  };
  plugin->after_instruction = [&](amdgpu::Wavefront &wf) {
    if (&wf == context.wf && entered) {
      context.cu->request_functional_yield();
    }
  };
  ASSERT_TRUE(group->add(std::move(plugin)));
  context.sim.soc->set_plugin_group(group);
  uint32_t faults = 0;
  context.cu->set_debug_active(debugging);
  context.cu->set_memory_violation_handler([&](amdgpu::Wavefront &wf, uint64_t, bool, uint64_t) {
    if (&wf != context.wf) {
      return std::exchange(handle_nested_fault, false);
    }
    ++faults;
    return true;
  });
  context.wf->pc = kCode;
  if (!debugging) {
    // Recurse on the second issue of the worker batch.
    constexpr uint32_t kNop = 0xBF800000u;
    context.wf->pc -= 4;
    context.external->store(context.wf->pc, kNop);
    nested->set_debug_halted(true);
  }
  context.wf->set_exec(1);
  context.cu->write_sgpr(context.wf->sgpr_alloc().base, kData);
  context.cu->write_sgpr(context.wf->sgpr_alloc().base + 1, 0);
  context.cu->write_vgpr(context.wf->vgpr_alloc().base, 0, 0);
  context.cu->set_functional_quantum(2);
  static_cast<void>(context.cu->run_quantum());
  EXPECT_TRUE(entered);
  EXPECT_EQ(faults, 0u);
  EXPECT_EQ(context.cu->read_vgpr_storage(context.wf->vgpr_alloc().base + kDestination, 0), kValue);
}

TEST(GpuVmPipeline, NestedStepPreservesOuterInstructionSnapshot) {
  check_nested_step_preserves_outer_instruction_snapshot(false);
}

TEST(GpuVmPipeline, NestedStepPreservesRetainedInstructionSnapshot) {
  check_nested_step_preserves_outer_instruction_snapshot(true);
}

TEST(GpuVmPipeline, NestedStepPreservesWorkerInstructionSnapshot) {
  amdgpu::WorkerDecodeCacheScope decode_cache;
  check_nested_step_preserves_outer_instruction_snapshot(/*retain=*/true, /*debugging=*/false);
  check_nested_step_preserves_outer_instruction_snapshot(/*retain=*/false, /*debugging=*/false);
}

TEST(GpuVmPipeline, QuantumInstructionFetchTracksAddressSpaceChanges) {
  enum class Change { ReplaceRoot, Invalidate, Unregister, ExplicitHandle, NumericVmid };
  for (Change change : {Change::ReplaceRoot, Change::Invalidate, Change::Unregister,
                        Change::ExplicitHandle, Change::NumericVmid}) {
    SCOPED_TRACE(static_cast<int>(change));
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    auto &vm = context.sim.soc->gpu_vm();
    constexpr uint64_t kCode = 0x1000;
    constexpr uint32_t kNop = 0xBF800000u;
    context.external->store(kCode, std::array{kNop, kNop, kNop, S_ENDPGM_GFX12});
    auto replacement = std::make_shared<TestExternalAddressSpace>();
    replacement->store(kCode, std::array{kNop, S_ENDPGM_GFX12, kNop, kNop});
    // The unrouted handle deliberately shares the routed binding's VMID.
    const auto other = vm.register_unrouted_address_space(77, replacement, replacement);
    ASSERT_TRUE(other);
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto plugin = std::make_unique<InstructionVmPlugin>();
    auto *events = plugin.get();
    bool changed = false;
    events->after_instruction = [&](amdgpu::Wavefront &wf) {
      if (std::exchange(changed, true)) {
        return;
      }
      switch (change) {
      case Change::ReplaceRoot:
        EXPECT_TRUE(vm.replace_translated(context.address_space, replacement, replacement));
        break;
      case Change::Invalidate:
        context.external->store(kCode + 4, S_ENDPGM_GFX12);
        EXPECT_TRUE(vm.invalidate(context.address_space));
        break;
      case Change::Unregister:
        EXPECT_TRUE(vm.unregister_address_space(context.address_space));
        break;
      case Change::ExplicitHandle:
        wf.set_address_space(other);
        break;
      case Change::NumericVmid:
        // Start on the unrouted handle, then resolve the same numeric VMID.
        context.external->store(kCode + 4, S_ENDPGM_GFX12);
        wf.set_address_space({});
        break;
      }
    };
    ASSERT_TRUE(group->add(std::move(plugin)));
    context.sim.soc->set_plugin_group(group);
    context.wf->pc = kCode;
    if (change == Change::NumericVmid) {
      replacement->store(kCode, std::array{kNop, kNop, kNop, S_ENDPGM_GFX12});
      context.wf->set_address_space(other);
    }
    context.cu->set_functional_quantum(16);
    EXPECT_TRUE(context.cu->run_quantum().ran);
    EXPECT_EQ(events->nops, 1u);
    EXPECT_FALSE(context.cu->has_active_wfs());
  }
}

TEST(GpuVmPipeline, QuantumReleasesInstructionSnapshotOnReturn) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t kCode = 0x1000;
  context.external->store(kCode, std::array<uint32_t, 4>{0xBF800000u, S_ENDPGM_GFX12, 0, 0});
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<InstructionVmPlugin>();
  ASSERT_TRUE(group->add(std::move(plugin)));
  context.sim.soc->set_plugin_group(group);
  context.wf->pc = kCode;
  context.cu->set_functional_quantum(1);
  EXPECT_TRUE(context.cu->run_quantum().ran);

  std::weak_ptr<TestExternalAddressSpace> old_backing = context.external;
  auto &vm = context.sim.soc->gpu_vm();
  ASSERT_TRUE(vm.unregister_address_space(context.address_space));
  context.external.reset();
  EXPECT_TRUE(old_backing.expired());

  auto replacement = std::make_shared<TestExternalAddressSpace>();
  replacement->store(kCode, std::array<uint32_t, 4>{S_ENDPGM_GFX12, 0, 0, 0});
  context.wf->set_address_space(vm.register_translated(77, replacement, replacement));
  context.wf->pc = kCode;
  static_cast<void>(context.cu->step());
  EXPECT_FALSE(context.cu->has_active_wfs());
}

TEST(GpuVmPipeline, QuantumRetainsAdmissionSnapshotAcrossReturn) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t kCode = 0x1000;
  constexpr uint32_t kNop = 0xBF800000u;
  context.external->store(kCode, std::array{kNop, kNop, S_ENDPGM_GFX12, 0u});
  auto &vm = context.sim.soc->gpu_vm();
  {
    auto admitted = vm.snapshot_pinned(context.address_space);
    ASSERT_TRUE(admitted);
    context.wf->set_vm_access(
        util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(std::move(*admitted)));
  }
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<InstructionVmPlugin>();
  auto *events = plugin.get();
  ASSERT_TRUE(group->add(std::move(plugin)));
  context.sim.soc->set_plugin_group(group);
  context.wf->pc = kCode;
  context.cu->set_functional_quantum(1);
  EXPECT_TRUE(context.cu->run_quantum().ran);

  auto replacement = std::make_shared<TestExternalAddressSpace>();
  replacement->store(kCode, std::array{kNop, S_ENDPGM_GFX12, 0u, 0u});
  ASSERT_TRUE(vm.replace_translated(context.address_space, replacement, replacement));
  std::weak_ptr<TestExternalAddressSpace> old_backing = context.external;
  context.external.reset();
  EXPECT_FALSE(old_backing.expired());

  // Resume after the callback.
  context.wf->pc = kCode + sizeof(uint32_t);
  context.cu->set_functional_quantum(4);
  EXPECT_TRUE(context.cu->run_quantum().ran);
  EXPECT_EQ(events->nops, 2u);
  EXPECT_FALSE(context.cu->has_active_wfs());
  EXPECT_TRUE(old_backing.expired());
}

TEST(GpuVmPipeline, WaveUsesAdmissionSnapshotAcrossRootReplacement) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kAddress = 0x100;
  constexpr uint32_t kOriginal = 0x11223344;
  constexpr uint32_t kReplacement = 0xaabbccdd;
  context.external->store(kAddress, kOriginal);

  std::optional<amdgpu::GpuVmAccess> admitted =
      context.sim.soc->gpu_vm().snapshot_pinned(context.address_space);
  ASSERT_TRUE(admitted);
  context.wf->set_vm_access(
      util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(std::move(*admitted)));

  auto replacement = std::make_shared<TestExternalAddressSpace>();
  replacement->store(kAddress, kReplacement);
  ASSERT_TRUE(context.sim.soc->gpu_vm().replace_translated(context.address_space, replacement,
                                                           replacement));

  std::array<uint8_t, sizeof(uint32_t)> bytes{};
  EXPECT_EQ(context.wf->read_gpu_memory(kAddress, bytes), amdgpu::VmAccessOutcome::Complete);
  uint32_t observed = 0;
  std::memcpy(&observed, bytes.data(), sizeof(observed));
  EXPECT_EQ(observed, kOriginal);
}

TEST(GpuVmPipeline, RebindingTheActiveSnapshotRetainsTheFirstExecutionRoot) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  auto &vm = context.sim.soc->gpu_vm();
  auto &wave = *context.wf;
  using Snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>;

  auto admitted = vm.snapshot_pinned(context.address_space);
  ASSERT_TRUE(admitted);
  wave.set_vm_access(Snapshot::make(std::move(*admitted)));
  auto replacement = std::make_shared<TestExternalAddressSpace>();
  ASSERT_TRUE(vm.replace_translated(context.address_space, replacement, replacement));
  auto next = vm.snapshot_pinned(context.address_space);
  ASSERT_TRUE(next);
  EXPECT_FALSE(wave.same_execution_root(*next));

  std::weak_ptr<TestExternalAddressSpace> original = context.external;
  context.external.reset();
  wave.set_vm_access(Snapshot::make(*next));
  EXPECT_FALSE(wave.same_execution_root(*next));
  wave.set_vm_access({});
  EXPECT_EQ(wave.vm_access(), nullptr);
  EXPECT_FALSE(wave.same_execution_root(*next));
  EXPECT_FALSE(original.expired());

  wave.set_address_space({});
  EXPECT_TRUE(original.expired());
  EXPECT_TRUE(wave.same_execution_root(*next));
}

TEST(GpuVmPipeline, RevokedWaveCannotFetchFromReplacementRoot) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t kCode = 0x1000;
  constexpr uint32_t kNop = 0xBF800000u;
  context.external->store(kCode, std::array{kNop, S_ENDPGM_GFX12, 0u, 0u});

  auto &vm = context.sim.soc->gpu_vm();
  auto admitted = vm.snapshot_pinned(context.address_space);
  ASSERT_TRUE(admitted);
  context.wf->set_vm_access(
      util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(std::move(*admitted)));
  context.wf->pc = kCode;
  ASSERT_TRUE(vm.invalidate(context.address_space));

  auto replacement = std::make_shared<TestExternalAddressSpace>();
  replacement->store(kCode, std::array{kNop, S_ENDPGM_GFX12, 0u, 0u});
  ASSERT_TRUE(vm.replace_translated(context.address_space, replacement, replacement));
  for (uint32_t step = 0; step < 4 && !context.cu->is_idle(); ++step) {
    static_cast<void>(context.cu->step());
  }

  EXPECT_TRUE(context.cu->is_idle());
  EXPECT_EQ(replacement->read_calls, 0u);
}

TEST(GpuVmPipeline, WaveAdmissionSnapshotRevocationTerminatesAfterUnregister) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  std::optional<amdgpu::GpuVmAccess> admitted =
      context.sim.soc->gpu_vm().snapshot_pinned(context.address_space);
  ASSERT_TRUE(admitted);
  context.wf->set_vm_access(
      util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(std::move(*admitted)));
  ASSERT_TRUE(context.sim.soc->gpu_vm().unregister_address_space(context.address_space));

  std::array<uint8_t, sizeof(uint32_t)> bytes{};
  EXPECT_EQ(context.wf->read_gpu_memory(0x100, bytes), amdgpu::VmAccessOutcome::Revoked);
  for (uint32_t step = 0; step < 4 && !context.cu->is_idle(); ++step) {
    static_cast<void>(context.cu->step());
  }
  EXPECT_TRUE(context.cu->is_idle());
  EXPECT_EQ(context.wf->vm_access(), nullptr);
}

TEST(GpuVmPipeline, TranslatedScalarLoadAndStoreUseExternalBacking) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kAddress = 0x100;
  constexpr uint32_t kExternalValue = 0x12345678u;
  constexpr uint32_t kLegacyValue = 0xdeadbeefu;
  constexpr uint32_t kStoredValue = 0xa5a55a5au;
  constexpr uint32_t kDestination = 4;
  context.external->store(kAddress, kExternalValue);
  context.sim.memory->write32(kAddress, kLegacyValue);

  auto load = std::make_unique<amdgpu::ScalarMemState>();
  load->addr = kAddress;
  load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, kDestination, 1};
  load->num_dwords = 1;
  load->is_load = true;
  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(load)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.cu->read_sgpr_storage(context.wf->sgpr_alloc().base + kDestination),
            kExternalValue);

  auto store = std::make_unique<amdgpu::ScalarMemState>();
  store->addr = kAddress;
  store->num_dwords = 1;
  store->is_load = false;
  store->store_data[0] = kStoredValue;
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);

  EXPECT_EQ(context.external->load<uint32_t>(kAddress), kStoredValue);
  EXPECT_EQ(context.sim.memory->read32(kAddress), kLegacyValue);
  EXPECT_EQ(context.external->read_calls, 1u);
  EXPECT_EQ(context.external->write_calls, 1u);
}

TEST(GpuVmPipeline, InvalidAtomicReportsOneExecutionFailureBeforeBackingOrSuccessor) {
  for (uint64_t exec : {uint64_t{0}, uint64_t{1}}) {
    for (bool outstanding : {false, true}) {
      SCOPED_TRACE(testing::Message() << "exec=" << exec << " outstanding=" << outstanding);
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize());
      ASSERT_NE(context.wf, nullptr);
      constexpr uint64_t kCode = 0x1000, kData = 0x2000;
      constexpr uint32_t kSentinel = 0x12345678, kDestination = 1;
      constexpr auto load = cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                 {.saddr = 0, .vdst = kDestination, .vaddr = 0});
      context.external->store(kCode, std::array{load[0], load[1], load[2], S_ENDPGM_GFX12});
      context.external->store(kData, kSentinel);
      auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      auto plugin = std::make_unique<InvalidAtomicOperationPlugin>();
      auto *events = plugin.get();
      events->successor_pc = kCode + 12;
      ASSERT_TRUE(group->add(std::move(plugin)));
      context.sim.soc->set_plugin_group(group);
      context.wf->pc = kCode;
      context.wf->set_exec(exec);
      auto &scoreboard = context.wf->ensure_memory_wait_scoreboard();
      if (outstanding) {
        scoreboard.bind(kCode - 12, nullptr, nullptr);
        scoreboard.issue(amdgpu::WaitCounterKind::Load, false, 0, 1);
      }
      context.cu->write_sgpr(context.wf->sgpr_alloc().base, kData);
      context.cu->write_sgpr(context.wf->sgpr_alloc().base + 1, 0);
      const uint32_t base = context.wf->vgpr_alloc().base;
      context.cu->write_vgpr(base, 0, 0);
      context.cu->write_vgpr(base + kDestination, 0, kSentinel);
      uint32_t failures = 0;
      context.cu->set_execution_failure_handler([&](amdgpu::Wavefront &wf) {
        ++failures;
        EXPECT_EQ(scoreboard.outstanding(amdgpu::WaitCounterKind::Load), outstanding ? 1u : 0u);
        EXPECT_EQ(wf.instruction_execution_error(),
                  amdgpu::InstructionExecutionError::UnsupportedOperandValue);
        EXPECT_EQ(context.cu->read_vgpr_storage(base + kDestination, 0), kSentinel);
        return true;
      });
      testing::internal::CaptureStderr();
      context.cu->step();
      context.cu->step();
      const std::string diagnostic = testing::internal::GetCapturedStderr();
      EXPECT_NE(diagnostic.find("could not execute global_load_b32"), std::string::npos)
          << diagnostic;
      const std::string reason = "unsupported atomic operation for this width or memory domain";
      const auto warning = diagnostic.find(reason);
      EXPECT_NE(warning, std::string::npos) << diagnostic;
      EXPECT_EQ(diagnostic.find(reason, warning == std::string::npos ? 0 : warning + 1),
                std::string::npos)
          << diagnostic;
      EXPECT_EQ(failures, 1u);
      EXPECT_FALSE(context.wf->debug_paused());
      EXPECT_TRUE(context.wf->is_halted());
      EXPECT_TRUE(context.wf->wait_counters().empty());
      EXPECT_EQ(events->successor_executions, 0u);
      EXPECT_EQ(context.external->atomic_load_calls, 0u);
      EXPECT_EQ(context.external->compare_exchange_calls, 0u);
      EXPECT_EQ(context.external->write_calls, 0u);
      for (const auto &read : context.external->read_history) {
        EXPECT_NE(read.address, kData);
      }
    }
  }
}

class CancellationTestPipeline : public amdgpu::GlobalMemPipeline {
public:
  using GlobalMemPipeline::GlobalMemPipeline;
  using MemoryPipeline::cancel_wait_check_issue;
  using MemoryPipeline::issue_counters;
};

class RejectingClusterMulticastEngine final : public amdgpu::ClusterLdsMulticastEngine {
public:
  amdgpu::ClusterLdsMulticastResult submit(amdgpu::ClusterLdsMulticastTransaction,
                                           amdgpu::ClusterLdsMulticastCompletion) override {
    ++calls;
    return amdgpu::ClusterLdsMulticastResult::InvalidTarget;
  }
  uint32_t calls = 0;
};

TEST(GpuVmPipeline, RejectedMulticastCancelsOnlyIssuedWaitPositions) {
  for (uint64_t exec : {uint64_t{0}, uint64_t{1}}) {
    for (bool outstanding : {false, true}) {
      SCOPED_TRACE(testing::Message() << "exec=" << exec << " outstanding=" << outstanding);
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize());
      ASSERT_NE(context.wf, nullptr);
      constexpr uint64_t kCode = 0x1000;
      context.external->store(kCode, std::array{0xEE1AC000u, 0u, 0u, S_ENDPGM_GFX12});
      context.wf->pc = kCode;
      context.wf->set_exec(exec);
      context.wf->set_cluster_info(0, 2);
      auto &scoreboard = context.wf->ensure_memory_wait_scoreboard();
      if (outstanding) {
        scoreboard.bind(kCode - 12, nullptr, nullptr);
        scoreboard.issue(amdgpu::WaitCounterKind::Async, false, 0, 1);
      }
      // Check the cancellation result directly as well: release builds omit
      // the pipeline assertion that enforces this internal contract.
      auto instruction =
          decode_gfx1250(std::array{0xEE1AC000u, 0u, 0u}, "cluster_load_async_to_lds_b32");
      ASSERT_NE(instruction, nullptr);
      context.cu->track_memory_wait(*instruction, *context.wf);
      instruction->execute(*instruction, context.wf);
      context.wf->set_exec(exec ? 0 : 1);
      CancellationTestPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
      EXPECT_TRUE(
          pipeline.cancel_wait_check_issue({.inst = instruction.get(),
                                            .wf = context.wf,
                                            .counters = pipeline.issue_counters(*instruction),
                                            .wave_generation = context.wf->dispatch_generation(),
                                            .issue_pc = kCode}));
      EXPECT_EQ(scoreboard.outstanding(amdgpu::WaitCounterKind::Async), outstanding ? 1u : 0u);
      context.wf->set_exec(exec);
      RejectingClusterMulticastEngine backend;
      context.cu->set_cluster_lds_multicast_engine(&backend);
      uint32_t failures = 0;
      context.cu->set_execution_failure_handler([&](amdgpu::Wavefront &wf) {
        ++failures;
        EXPECT_STREQ(wf.instruction_execution_error_detail(),
                     "cluster LDS multicast target out of range");
        EXPECT_EQ(scoreboard.outstanding(amdgpu::WaitCounterKind::Async), outstanding ? 1u : 0u);
        return true;
      });
      testing::internal::CaptureStderr();
      context.cu->step();
      static_cast<void>(testing::internal::GetCapturedStderr());
      EXPECT_EQ(backend.calls, 1u);
      EXPECT_EQ(failures, 1u);
      EXPECT_TRUE(context.wf->is_halted());
      EXPECT_TRUE(context.wf->wait_counters().empty());
      context.cu->set_cluster_lds_multicast_engine(nullptr);
    }
  }
}

TEST(GpuVmPipeline, RejectedMulticastChargesNothingAtIssue) {
  // The read succeeds and the backend rejects the writeback. The issue
  // releases its ASYNCCNT and no response follows, so a clocked driver must
  // see no charge for it.
  for (uint64_t exec : {uint64_t{0}, uint64_t{1}}) {
    SCOPED_TRACE(testing::Message() << "exec=" << exec);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    constexpr uint64_t kCode = 0x1000;
    // cluster_load_async_to_lds_b32
    context.external->store(kCode, std::array{0xEE1AC000u, 0u, 0u, S_ENDPGM_GFX12});
    context.wf->pc = kCode;
    context.wf->set_exec(exec);
    context.wf->set_cluster_info(0, 2);
    RejectingClusterMulticastEngine backend;
    context.cu->set_cluster_lds_multicast_engine(&backend);
    context.cu->set_execution_failure_handler([](amdgpu::Wavefront &) { return true; });
    // run_issue_cycle() requires the caller to own the CU's execution.
    context.cu->set_pool_driven(true);
    context.cu->set_on_pool_ready({});
    const uint64_t slot = uint64_t{1} << context.wf->wf_id();
    testing::internal::CaptureStderr();
    EXPECT_EQ(context.cu->run_issue_cycle(slot), slot);
    static_cast<void>(testing::internal::GetCapturedStderr());
    EXPECT_EQ(backend.calls, 1u);
    EXPECT_TRUE(context.wf->is_halted());
    EXPECT_TRUE(context.wf->wait_counters().empty());
    EXPECT_EQ(context.cu->issue_charges(context.wf->wf_id()).size, 0u);
    context.cu->set_cluster_lds_multicast_engine(nullptr);
  }
}

TEST(GpuVmPipeline, DdsStepReportsUnsupportedInstructionAndPcBeforeFaulting) {
  for (bool mixed : {false, true}) {
    for (bool load : {false, true}) {
      for (uint32_t dds_lane : {0u, 1u}) {
        SCOPED_TRACE(testing::Message()
                     << "mixed=" << mixed << " load=" << load << " DDS lane=" << dds_lane);
        TranslatedPipelineContext context;
        ASSERT_NO_FATAL_FAILURE(context.initialize());
        ASSERT_NE(context.wf, nullptr);
        constexpr uint64_t shared_base = uint64_t{1} << 48;
        constexpr uint64_t pc = 0x1000;
        context.wf->set_apertures(shared_base, shared_base + UINT32_MAX, 0, 0,
                                  /*override_launch=*/true);
        context.wf->pc = pc;
        context.wf->set_exec(mixed ? 3 : uint64_t{1} << dds_lane);
        const auto words = cdna5::build_vflat(
            load ? cdna5::kFlatLoadB32Vflat : cdna5::kFlatStoreB32Vflat,
            {.saddr = 124, .vdst = uint8_t(load ? 16 : 0), .vsrc = 8, .vaddr = 0});
        context.external->store(pc, std::array{words[0], words[1], words[2], S_ENDPGM_GFX12});
        const uint32_t vb = context.wf->vgpr_alloc().base;
        for (uint32_t lane = 0; lane < 2; ++lane) {
          const uint64_t address = lane == dds_lane ? shared_base + 0xffffffc0 : 0x2000;
          context.cu->write_vgpr(vb, lane, static_cast<uint32_t>(address));
          context.cu->write_vgpr(vb + 1, lane, static_cast<uint32_t>(address >> 32));
          context.cu->write_vgpr(vb + 8, lane, 42);
        }
        testing::internal::CaptureStderr();
        static_cast<void>(context.cu->step());
        const std::string diagnostic = testing::internal::GetCapturedStderr();
        const std::string prefix = "unsupported FLAT DDS execution: ";
        const auto warning = diagnostic.find(prefix);
        EXPECT_NE(warning, std::string::npos) << diagnostic;
        EXPECT_EQ(diagnostic.find(prefix, warning == std::string::npos ? 0 : warning + 1),
                  std::string::npos)
            << diagnostic;
        EXPECT_NE(diagnostic.find(load ? "flat_load_b32" : "flat_store_b32"), std::string::npos);
        EXPECT_NE(diagnostic.find("pc=0x1000"), std::string::npos);
        EXPECT_NE(diagnostic.find("DDS backing is not implemented"), std::string::npos);
        EXPECT_TRUE(context.wf->is_halted());
        EXPECT_TRUE(context.wf->wait_counters().empty());
        EXPECT_EQ(context.external->write_calls, 0u);
        for (const auto &read : context.external->read_history) {
          EXPECT_NE(read.address, 0x2000u);
        }
      }
    }
  }
}

TEST(GpuVmPipeline, NonlegacySystemReadsProbeThenOfferSampledBytesForCacheFill) {
  rocjitsu::test::AsyncVmHarness owner_sim;
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto memory =
      std::make_shared<rocjitsu::test::AsyncVmMemory>(*owner_sim.owner, 0x400, 0x100, 0x140);
  memory->backing->read_backing_id = 17;
  const auto address_space = sim.soc->gpu_vm().register_address_space(77, memory, memory);
  ASSERT_TRUE(address_space);
  auto *cu = sim.cu();
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(77);
  wf->set_address_space(address_space);
  wf->set_exec(1);

  constexpr uint64_t kScalarAddress = 0x100, kVectorAddress = 0x120;
  constexpr uint32_t kScalarValue = 0x11223344u, kVectorValue = 0x55667788u;
  memory->store(kScalarAddress, std::as_bytes(std::span(&kScalarValue, 1)));
  memory->store(kVectorAddress, std::as_bytes(std::span(&kVectorValue, 1)));
  std::vector<bool> scalar_fills, vector_fills;
  const auto probe = [&](uint64_t wanted, uint32_t prior_effects, std::vector<bool> &seen) {
    return [&, wanted, prior_effects](uint32_t process_id, const amdgpu::GpuVmAccess &access,
                                      uint64_t address, std::span<std::byte> bytes,
                                      const amdgpu::PendingCacheFill *fill) {
      EXPECT_EQ(process_id, 77u);
      EXPECT_EQ(address, wanted);
      EXPECT_EQ(bytes.size(), sizeof(uint32_t));
      EXPECT_FALSE(access.revoked());
      EXPECT_EQ(memory->backing->read_effects.load(), prior_effects + (fill ? 1u : 0u))
          << "each probe must bracket its own backing read";
      if (fill) {
        EXPECT_EQ(fill->backing_id, memory->backing->read_backing_id);
        EXPECT_EQ(fill->backing_offset, address);
        EXPECT_EQ(fill->size, bytes.size());
      }
      seen.push_back(fill != nullptr);
      return false;
    };
  };

  amdgpu::ScalarMemPipeline scalar(&cu->l1_scalar());
  scalar.set_peer_cache_read_handler(probe(kScalarAddress, 0, scalar_fills));
  auto scalar_load = std::make_unique<amdgpu::ScalarMemState>();
  scalar_load->addr = kScalarAddress;
  scalar_load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 8, 1};
  scalar_load->num_dwords = 1;
  scalar_load->is_load = true;
  EXPECT_EQ(scalar.issue_deferred(new TestMemoryInstruction(std::move(scalar_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(scalar_fills, (std::vector<bool>{false}));
  EXPECT_EQ(memory->backing->read_effects, 0u);
  (void)owner_sim.engine.step();
  scalar.tick();
  EXPECT_TRUE(scalar.empty());
  EXPECT_EQ(scalar_fills, (std::vector<bool>{false, true}));
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 8), kScalarValue);

  amdgpu::GlobalMemPipeline vector(&cu->l1_vector(), cu->l2());
  vector.set_peer_cache_read_handler(probe(kVectorAddress, 1, vector_fills));
  auto vector_load = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  vector_load->elem_size = sizeof(uint32_t);
  vector_load->num_elems = 1;
  vector_load->is_load = true;
  vector_load->wf_size = wf->wf_size();
  vector_load->exec_mask = 1;
  vector_load->lane_mask = 1;
  vector_load->dst_reg_base = wf->vgpr_alloc().base + 8;
  vector_load->per_lane_addr[0] = kVectorAddress;
  EXPECT_EQ(vector.issue_deferred(new TestMemoryInstruction(std::move(vector_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(vector_fills, (std::vector<bool>{false}));
  (void)owner_sim.engine.step();
  vector.tick();
  EXPECT_TRUE(vector.empty());
  EXPECT_EQ(vector_fills, (std::vector<bool>{false, true}));
  EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 8, 0), kVectorValue);

  // Poll an already completed peer reply after a synchronous prefix in the
  // same VM call. Only the peer dword may be offered for cache installation.
  memory->backing->submit_probe = [&] { EXPECT_TRUE(owner_sim.engine.step()); };
  unsigned offered = 0;
  scalar.set_peer_cache_read_handler([&](uint32_t, const amdgpu::GpuVmAccess &, uint64_t at,
                                         std::span<std::byte> data,
                                         const amdgpu::PendingCacheFill *fill) {
    if (fill) {
      ++offered;
      EXPECT_EQ(at, kScalarAddress);
      EXPECT_EQ(data.size(), sizeof(kScalarValue));
      EXPECT_TRUE(std::ranges::equal(data, std::as_bytes(std::span(&kScalarValue, 1))));
    }
    return false;
  });
  auto mixed_load = std::make_unique<amdgpu::ScalarMemState>();
  mixed_load->addr = kScalarAddress - sizeof(uint32_t);
  mixed_load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 8, 2};
  mixed_load->num_dwords = 2;
  mixed_load->is_load = true;
  EXPECT_EQ(scalar.issue_deferred(new TestMemoryInstruction(std::move(mixed_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  scalar.tick();
  EXPECT_EQ(offered, 1u);
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 8), 0u);
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 9), kScalarValue);

  const auto access = sim.soc->gpu_vm().snapshot(address_space);
  ASSERT_TRUE(access);
  std::array<uint8_t, sizeof(uint32_t)> cached{};
  EXPECT_FALSE(cu->l1_scalar().try_read_peer_cached(kScalarAddress, cached, 77, 1,
                                                    access->cache_identity()));
  EXPECT_FALSE(cu->l1_vector().try_read_peer_cached(kVectorAddress, cached, 77, 1,
                                                    access->cache_identity()));
  EXPECT_FALSE(
      cu->l2()->try_read_peer_cached(kScalarAddress, cached, 77, 1, access->cache_identity()));
  EXPECT_FALSE(
      cu->l2()->try_read_peer_cached(kVectorAddress, cached, 77, 1, access->cache_identity()));
}

TEST(GpuVmPipeline, NonlegacyLocalReadSkipsSystemCacheProbe) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  context.external->translation_domain = amdgpu::VmMemoryDomain::Local;
  constexpr uint64_t kAddress = 0x180;
  constexpr uint32_t kValue = 0x12345678u;
  context.external->store(kAddress, kValue);
  uint32_t probes = 0;
  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  pipeline.set_peer_cache_read_handler([&](uint32_t, const amdgpu::GpuVmAccess &, uint64_t,
                                           std::span<std::byte>, const amdgpu::PendingCacheFill *) {
    ++probes;
    return false;
  });
  auto load = std::make_unique<amdgpu::ScalarMemState>();
  load->addr = kAddress;
  load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 9, 1};
  load->num_dwords = 1;
  load->is_load = true;
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(load)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.cu->read_sgpr_storage(context.wf->sgpr_alloc().base + 9), kValue);
  EXPECT_EQ(context.external->read_calls, 1u);
  EXPECT_EQ(probes, 0u);
}

TEST(GpuVmPipeline, ScratchWithoutBackingIsATerminalFault) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  ASSERT_EQ(context.wf->scratch_base(), 0u);

  auto store = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  store->elem_size = sizeof(uint8_t);
  store->num_elems = 1;
  store->is_load = false;
  store->wf_size = context.wf->wf_size();
  store->exec_mask = 1;
  store->lane_mask = 1;
  store->scratch_swizzle = true;
  store->requires_scratch_backing = true;
  store->scratch_lane_mask = 1;
  store->scratch_addr_stride = context.wf->wf_size() * sizeof(uint32_t);
  store->store_data.resize(context.wf->wf_size());

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Faulted);
  EXPECT_TRUE(pipeline.empty());
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_NE(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(context.external->read_calls, 0u);
  EXPECT_EQ(context.external->write_calls, 0u);
}

TEST(GpuVmPipeline, ScratchRetryWithRevokedBackingReportsOneFault) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kScratchBase = 0x100;
  context.wf->set_scratch_base(kScratchBase);
  context.external->unavailable_write_call = 1;

  auto store = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  store->elem_size = sizeof(uint8_t);
  store->num_elems = 1;
  store->is_load = false;
  store->wf_size = context.wf->wf_size();
  store->exec_mask = 1;
  store->lane_mask = 1;
  store->scratch_swizzle = true;
  store->requires_scratch_backing = true;
  store->scratch_lane_mask = 1;
  store->scratch_addr_stride = context.wf->wf_size() * sizeof(uint32_t);
  store->per_lane_addr[0] = kScratchBase;
  store->store_data.resize(context.wf->wf_size());

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  uint32_t fault_count = 0;
  amdgpu::VmAccessOutcome fault_outcome = amdgpu::VmAccessOutcome::Complete;
  constexpr uint64_t kIssuingPc = 0x123456780040ULL;
  context.wf->pc = kIssuingPc;
  uint64_t reported_pc = 0;
  pipeline.set_fault_handler(
      [&](amdgpu::Wavefront &, amdgpu::VmAccessOutcome outcome, uint64_t pc) {
        ++fault_count;
        fault_outcome = outcome;
        reported_pc = pc;
      });

  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  ASSERT_FALSE(context.wf->wait_counters().empty());

  context.wf->pc += 64;
  context.wf->set_scratch_base(0);
  pipeline.tick();

  EXPECT_TRUE(pipeline.empty());
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(fault_count, 1u);
  EXPECT_EQ(fault_outcome, amdgpu::VmAccessOutcome::Faulted);
  EXPECT_EQ(reported_pc, kIssuingPc);
}

TEST(GpuVmPipeline, CompletionRetryOnOneQueueDoesNotStarveAnotherQueue) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto external = std::make_shared<TestExternalAddressSpace>();
  constexpr uint32_t kProcessId = 77;
  const amdgpu::AddressSpaceHandle address_space =
      sim.soc->gpu_vm().register_translated(kProcessId, external, external);
  ASSERT_TRUE(address_space);

  constexpr uint64_t kRingAddress = 0x1000;
  constexpr uint64_t kReadPointerAddress = 0x2000;
  constexpr uint64_t kWritePointerAddress = 0x2008;
  constexpr uint64_t kDoorbellAddress = 0x2010;
  constexpr uint64_t kSignalAddress = 0x3000;
  constexpr uint64_t kKernelAddress = 0x5000;
  constexpr uint64_t kStartTimestampOffset = 32;
  constexpr uint32_t kStalledQueueId = 1;
  constexpr uint32_t kRunnableQueueId = 2;
  constexpr uint32_t kEndpgm = S_ENDPGM_GFX12;

  ASSERT_EQ(sim.write_kernel(kKernelAddress, &kEndpgm, 1), kKernelAddress);
  std::array<std::byte, sizeof(rocjitsu::amdhsa::kernel_descriptor_t) + sizeof(kEndpgm)>
      kernel_image{};
  sim.memory->read_block(
      kKernelAddress,
      std::span<uint8_t>(reinterpret_cast<uint8_t *>(kernel_image.data()), kernel_image.size()));
  ASSERT_EQ(external->write(amdgpu::VmMemoryDomain::System, kKernelAddress, kernel_image),
            amdgpu::VmAccessOutcome::Complete);

  hsa_kernel_dispatch_packet_t stalled_packet{};
  stalled_packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  stalled_packet.setup = 1;
  stalled_packet.workgroup_size_x = 32;
  stalled_packet.workgroup_size_y = 1;
  stalled_packet.workgroup_size_z = 1;
  stalled_packet.grid_size_x = 32;
  stalled_packet.grid_size_y = 1;
  stalled_packet.grid_size_z = 1;
  stalled_packet.kernel_object = kKernelAddress;
  stalled_packet.completion_signal.handle = kSignalAddress;
  external->store(kRingAddress, stalled_packet);
  external->store(kReadPointerAddress, uint64_t{0});
  external->store(kWritePointerAddress, uint64_t{1});
  external->store(kDoorbellAddress, uint64_t{1});
  external->store(kSignalAddress + 8, uint64_t{1});

  amdgpu::ComputeQueueConfig stalled_queue{};
  stalled_queue.address_space = address_space;
  stalled_queue.process_id = kProcessId;
  stalled_queue.queue_id = kStalledQueueId;
  stalled_queue.ring_base_va = kRingAddress;
  stalled_queue.ring_size = 64;
  stalled_queue.read_ptr_va = kReadPointerAddress;
  stalled_queue.write_ptr_va = kWritePointerAddress;
  stalled_queue.doorbell_va = kDoorbellAddress;
  stalled_queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
  sim.cp()->register_queue(std::move(stalled_queue));

  external->unavailable_atomic_store_address = kSignalAddress + kStartTimestampOffset;
  sim.engine->schedule_event_now(sim.cp()->doorbell_event());
  for (uint32_t step = 0; step < 1000 && external->unavailable_atomic_store_hits == 0; ++step) {
    ASSERT_TRUE(sim.engine->step());
  }
  ASSERT_GT(external->unavailable_atomic_store_hits, 0u);
  ASSERT_EQ(sim.cp()->dispatched_count(), 1u);

  constexpr uint64_t kRunnableRingAddress = 0xF1000000;
  test::AqlQueue runnable_queue(sim.memory, sim.cp(), kRunnableRingAddress,
                                test::AqlQueue::DEFAULT_RING_SIZE, kRunnableRingAddress + 0x10000,
                                kRunnableRingAddress + 0x10008, kRunnableRingAddress + 0x10010,
                                false, kRunnableQueueId);
  const uint64_t runnable_kernel = sim.write_kernel(0xF2000000, &kEndpgm, 1);
  runnable_queue.dispatch(runnable_kernel, 32, 32);

  for (uint32_t step = 0; step < 1000 && sim.cp()->dispatched_count() != 2; ++step) {
    ASSERT_TRUE(sim.engine->step());
  }
  ASSERT_EQ(sim.cp()->dispatched_count(), 2u);
  // Dispatch IDs are partitioned by XCC; wait for this queue's externally
  // observable completion instead of assuming that its dispatch ID is 2.
  for (uint32_t step = 0; step < 1000 && sim.memory->read64(kRunnableRingAddress + 0x10000) != 1;
       ++step) {
    ASSERT_TRUE(sim.engine->step());
  }

  EXPECT_EQ(sim.cp()->accepted_entry_count_for_test(kRunnableQueueId, 0), 1u);
  EXPECT_FALSE(sim.cp()->queue_faulted_for_test(kRunnableQueueId, 0));
  EXPECT_EQ(sim.memory->read64(kRunnableRingAddress + 0x10000), 1u);
  EXPECT_EQ(external->load<uint64_t>(kSignalAddress + 8), 1u);
  EXPECT_GT(external->unavailable_atomic_store_hits, 1u);
}

TEST(GpuVmPipeline, InfrastructureFailuresDoNotReachTheArchitecturalFaultOwner) {
  enum class Failure { Unregistered, MissingVm, MissingVmWithSnapshot };
  for (auto failure : {Failure::Unregistered, Failure::MissingVm, Failure::MissingVmWithSnapshot}) {
    SCOPED_TRACE(static_cast<unsigned>(failure));
    const bool missing_vm = failure != Failure::Unregistered;
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    uint32_t faults = 0;
    context.cu->set_memory_violation_handler([&](amdgpu::Wavefront &wf, uint64_t, bool, uint64_t) {
      ++faults;
      wf.set_fatal_exception_pending(true);
      wf.set_debug_suspended(true);
      return true;
    });
    std::vector<uint64_t> exceptions;
    context.cu->set_queue_exception_handler(
        [&](uint32_t, uint32_t, uint64_t status, bool, amdgpu::QueueExceptionDeliveryPolicy) {
          exceptions.push_back(status);
          return true;
        });
    if (failure == Failure::MissingVmWithSnapshot) {
      auto access = context.sim.soc->gpu_vm().snapshot_pinned(context.address_space);
      ASSERT_TRUE(access);
      context.wf->set_vm_access(
          util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(std::move(*access)));
    }
    if (missing_vm) {
      context.cu->set_gpu_vm(nullptr);
    } else {
      ASSERT_TRUE(context.sim.soc->gpu_vm().unregister_address_space(context.address_space));
    }
    testing::internal::CaptureStderr();
    context.cu->step();
    const std::string warnings = testing::internal::GetCapturedStderr();
    EXPECT_EQ(faults, 0u);
    EXPECT_TRUE(context.wf->is_halted());
    EXPECT_FALSE(context.wf->fatal_exception_pending());
    // No VM fault reporter saw either failure, so cancelling the dispatch alone
    // would leave its waiter hanging; the queue owner receives a wave abort.
    EXPECT_EQ(exceptions, std::vector<uint64_t>{amdgpu::kAqlQueueWaveAbort});
    EXPECT_NE(warnings.find(missing_vm ? "translated wave has no GPU VM"
                                       : "address space retired before fetch"),
              std::string::npos)
        << warnings;
  }
}

// A DDS lane is rejected before translation, so no VM fault event follows.
// Offering it to the memory-violation owner made KFD publish a status ROCr
// pairs with that event, and the host waited forever. The queue owner
// receives a wave abort naming the failing instruction instead.
TEST(GpuVmPipeline, DdsRejectionAbortsTheQueueWithoutAMemoryViolation) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t shared_base = uint64_t{1} << 48, pc = 0x1000;
  context.cu->set_apertures(shared_base, shared_base + UINT32_MAX, 0, 0);
  context.wf->pc = pc;
  context.wf->set_exec(1);
  const auto words =
      cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 16, .vaddr = 0});
  context.external->store(pc, std::array{words[0], words[1], words[2], S_ENDPGM_GFX12});
  const uint32_t vb = context.wf->vgpr_alloc().base;
  const uint64_t dds_address = shared_base + 0xffffffc0;
  context.cu->write_vgpr(vb, 0, static_cast<uint32_t>(dds_address));
  context.cu->write_vgpr(vb + 1, 0, static_cast<uint32_t>(dds_address >> 32));
  uint32_t faults = 0;
  context.cu->set_memory_violation_handler([&](amdgpu::Wavefront &, uint64_t, bool, uint64_t) {
    ++faults;
    return true;
  });
  std::vector<uint64_t> exceptions;
  context.cu->set_queue_exception_handler(
      [&](uint32_t, uint32_t, uint64_t status, bool, amdgpu::QueueExceptionDeliveryPolicy) {
        exceptions.push_back(status);
        return true;
      });
  testing::internal::CaptureStderr();
  context.cu->step();
  const std::string warnings = testing::internal::GetCapturedStderr();
  EXPECT_EQ(faults, 0u);
  EXPECT_TRUE(context.wf->is_halted());
  EXPECT_EQ(exceptions, std::vector<uint64_t>{amdgpu::kAqlQueueWaveAbort});
  const std::string failure = "memory access failed: CDNA5 FLAT DDS backing is not implemented";
  const auto reported = warnings.find(failure);
  ASSERT_NE(reported, std::string::npos) << warnings;
  // Name the failing instruction, not the advanced resume PC.
  EXPECT_NE(warnings.find("pc=0x1000", reported), std::string::npos) << warnings;
}

TEST(GpuVmPipeline, ADeclinedFetchFaultIsOfferedOnlyOnce) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t kUnmappedCode = 0x20000;
  context.wf->pc = kUnmappedCode;
  uint32_t faults = 0;
  context.cu->set_memory_violation_handler(
      [&](amdgpu::Wavefront &, uint64_t address, bool write, uint64_t issue_pc) {
        ++faults;
        EXPECT_EQ(address, kUnmappedCode);
        EXPECT_EQ(issue_pc, kUnmappedCode);
        EXPECT_FALSE(write);
        return false;
      });
  context.cu->step();
  EXPECT_EQ(faults, 1u);
  EXPECT_TRUE(context.wf->is_halted());
}

TEST(GpuVmPipeline, Cdna5InstructionFetchPreservesTheFullPcWidth) {
  constexpr struct {
    bool drm;
    uint64_t pc;
    uint64_t va;
  } cases[] = {
      {true, 0x0000800012345000, 0x0000800012345000},
      {true, 0x01123456789ab000, 0xff123456789ab000},
      {false, 0x01123456789ab000, 0x01123456789ab000},
  };
  for (const auto &[drm, pc, va] : cases) {
    for (bool debug : {false, true}) {
      SCOPED_TRACE(::testing::Message() << std::hex << pc << " drm=" << drm << " debug=" << debug);
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize());
      ASSERT_NE(context.wf, nullptr);
      // Only this address requests a retry. Any other high VA faults the wave.
      context.external->unavailable_translation_address = va;
      context.wf->set_drm_shader_addresses(drm);
      context.wf->pc = pc;
      context.cu->set_debug_active(debug);
      context.cu->step();
      EXPECT_FALSE(context.wf->is_halted());
      EXPECT_EQ(context.wf->pc, pc);
    }
  }
}

// An async load doesn't read global memory for a lane whose LDS address is out
// of range, so that lane's global address may be unmapped. It still faults if
// the address is outside the global segments (ROCm/rocm-systems#18948). Lanes 0
// and 2 load mapped memory; lane 1 has the out-of-range LDS address.
TEST(GpuVmPipeline, AsyncLoadWithOutOfRangeLdsAddressFaultsOnlyOutsideGlobalSegments) {
  constexpr struct {
    uint64_t address;
    bool faults;
  } kLane1Cases[] = {
      {0, false},
      {0x20000, false},
      {0x00ff'ffff'ffff'fff0, false},
      {0x0100'0000'0000'0000, true},
      {uint64_t{1} << 60, true},
      {0xfeff'ffff'ffff'fff0, true},
      {0xff00'0000'0000'0000, false},
  };
  constexpr struct {
    uint16_t opcode;
    std::string_view mnemonic;
  } kLoads[] = {
      {cdna5::kGlobalLoadAsyncToLdsB32Vglobal, "global_load_async_to_lds_b32"},
      {cdna5::kClusterLoadAsyncToLdsB32Vglobal, "cluster_load_async_to_lds_b32"},
  };
  constexpr uint64_t kCode = 0x1000, kData = 0x2000;
  constexpr uint32_t kNullSaddr = 124, kOutOfRangeLdsAddress = 0x7fffffff;
  constexpr uint32_t kSentinel = 0xa5a5a5a5;
  constexpr std::array<uint32_t, 3> kValues{0x11111111, 0x22222222, 0x33333333};
  for (const auto &load : kLoads) {
    for (const auto &lane1 : kLane1Cases) {
      SCOPED_TRACE(testing::Message()
                   << load.mnemonic << " lane 1 at 0x" << std::hex << lane1.address);
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize());
      ASSERT_NE(context.wf, nullptr);
      const auto words = cdna5::build_vglobal(
          load.opcode, {.saddr = kNullSaddr, .vdst = 2, .vaddr = 0, .ioffset = 0});
      constexpr uint32_t kWaitAsyncCnt0 = 0xBFCA0000u;
      context.external->store(
          kCode, std::array{words[0], words[1], words[2], kWaitAsyncCnt0, S_ENDPGM_GFX12});
      constexpr uint64_t kEnd = kCode + 4 * sizeof(uint32_t);
      context.external->store(kData, kValues);
      context.wf->pc = kCode;
      context.wf->set_exec(0x7u);
      context.wf->set_lds_base(context.cu->allocate_lds(256));
      context.wf->set_lds_size(256);
      const uint32_t vgpr = context.wf->vgpr_alloc().base;
      for (uint32_t lane = 0; lane < 3; ++lane) {
        const uint32_t offset = lane * sizeof(uint32_t);
        const uint64_t address = lane == 1 ? lane1.address : kData + offset;
        context.cu->write_vgpr(vgpr, lane, static_cast<uint32_t>(address));
        context.cu->write_vgpr(vgpr + 1, lane, static_cast<uint32_t>(address >> 32));
        context.cu->write_vgpr(vgpr + 2, lane, lane == 1 ? kOutOfRangeLdsAddress : offset);
        context.cu->lds().write32(context.wf->lds_base() + offset, kSentinel);
      }
      uint32_t faults = 0;
      context.cu->set_memory_violation_handler(
          [&](amdgpu::Wavefront &wf, uint64_t, bool, uint64_t issue_pc) {
            ++faults;
            EXPECT_EQ(issue_pc, kCode);
            wf.set_fatal_exception_pending(true);
            wf.set_debug_suspended(true);
            return true;
          });
      constexpr uint32_t kMaxSteps = 16;
      for (uint32_t i = 0; i < kMaxSteps && faults == 0 && context.wf->pc != kEnd; ++i) {
        context.cu->step();
      }
      EXPECT_EQ(faults, lane1.faults ? 1u : 0u);
      if (lane1.faults) {
        continue;
      }
      EXPECT_EQ(context.wf->pc, kEnd);
      const uint32_t lds = context.wf->lds_base();
      EXPECT_EQ(context.cu->lds().read32(lds), kValues[0]);
      EXPECT_EQ(context.cu->lds().read32(lds + 4), kSentinel);
      EXPECT_EQ(context.cu->lds().read32(lds + 8), kValues[2]);
    }
  }
}

// A load from unmapped global memory faults once and does not complete, so it
// never arrives at its barrier. That holds even when its whole LDS destination
// lies past the wave's allocation: the global read still happens.
TEST(GpuVmPipeline, TensorDmaFaultReportsIssueAndResumePcs) {
  constexpr uint32_t kBarrierLdsAddr = 64;
  for (const uint32_t lds_offset : {0u, 256u}) { // In range, and fully clipped.
    for (const bool rewind : {false, true}) {
      SCOPED_TRACE(testing::Message() << "LDS offset " << lds_offset << ", rewind " << rewind);
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize());
      ASSERT_NE(context.wf, nullptr);
      constexpr uint64_t kCode = 0x1000, kUnmappedData = 0x20000;
      const std::array<uint32_t, 3> instruction{0xd0710001u, 0x7c000000u, 0x7c7c0c00u};
      context.external->store(kCode, instruction);
      context.wf->pc = kCode;
      context.wf->set_lds_base(context.cu->allocate_lds(256));
      context.wf->set_lds_size(256);
      const uint64_t unarrived = amdgpu::lds_barrier_cell_init_state(1);
      context.cu->lds().write64(context.wf->lds_base() + kBarrierLdsAddr, unarrived);
      const uint32_t base = context.wf->sgpr_alloc().base;
      context.cu->write_sgpr(base, 1);
      context.cu->write_sgpr(base + 1, lds_offset);
      context.cu->write_sgpr(base + 2, kUnmappedData);
      context.cu->write_sgpr(base + 3, 0x80000000u);
      context.cu->write_sgpr(base + 12, (2u << 16) | (1u << 18)); // i32, atomic barrier enabled.
      context.cu->write_sgpr(base + 13, (1u << 16) | (kBarrierLdsAddr >> 3));
      context.cu->write_sgpr(base + 15, 1u << 16);
      uint32_t faults = 0;
      context.cu->set_memory_violation_handler(
          [&](amdgpu::Wavefront &wf, uint64_t, bool, uint64_t issue_pc) {
            ++faults;
            EXPECT_EQ(issue_pc, kCode);
            EXPECT_EQ(wf.pc, kCode + sizeof(instruction));
            if (rewind) {
              wf.pc = issue_pc;
            }
            wf.set_fatal_exception_pending(true);
            wf.set_debug_suspended(true);
            return true;
          });
      context.cu->step();
      EXPECT_EQ(faults, 1u);
      EXPECT_TRUE(context.wf->fatal_exception_pending());
      EXPECT_EQ(context.wf->pc, rewind ? kCode : kCode + sizeof(instruction));
      EXPECT_EQ(context.cu->lds().read64(context.wf->lds_base() + kBarrierLdsAddr), unarrived);
    }
  }
}

TEST(GpuVmPipeline, DebuggerProbeDoesNotClaimUnavailableTranslation) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t kCode = 0x1000, kData = 0x2000;
  constexpr uint32_t kValue = 0x12345678, kDestination = 1;
  constexpr auto load = cdna5::build_vglobal(
      cdna5::kGlobalLoadB32Vglobal, {.saddr = 0, .vdst = kDestination, .vaddr = 0, .ioffset = 0});
  context.external->store(kCode, std::array{load[0], load[1], load[2], 0xBF800000u});
  context.external->store(kData, kValue);
  context.external->unavailable_translation_address = kData;
  context.wf->pc = kCode;
  context.wf->set_exec(1);
  context.cu->write_sgpr(context.wf->sgpr_alloc().base, kData);
  context.cu->write_sgpr(context.wf->sgpr_alloc().base + 1, 0);
  context.cu->write_vgpr(context.wf->vgpr_alloc().base, 0, 0);
  // Runtime exception owners now claim faults even without their own debugger.
  // A CU-wide probe must leave transient translation failures to memory retry.
  uint32_t faults = 0;
  context.cu->set_debug_active(true);
  context.cu->set_memory_violation_handler([&](amdgpu::Wavefront &wf, uint64_t, bool, uint64_t) {
    ++faults;
    wf.set_fatal_exception_pending(true);
    wf.set_debug_suspended(true);
    return true;
  });
  context.cu->step();
  EXPECT_EQ(faults, 0u);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_FALSE(context.wf->fatal_exception_pending());
  context.external->unavailable_translation_address.reset();
  for (unsigned i = 0; i < 4 && !context.wf->wait_counters().empty(); ++i) {
    context.cu->step();
  }
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.cu->read_vgpr_storage(context.wf->vgpr_alloc().base + kDestination, 0), kValue);
  EXPECT_EQ(faults, 0u);
}

TEST(GpuVmPipeline, UnavailableDataRetryDoesNotReplayInstructionPluginCallbacks) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  auto plugin_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<MemoryLifecyclePlugin>();
  MemoryLifecyclePlugin *events = plugin.get();
  ASSERT_TRUE(plugin_group->add(std::move(plugin)));
  context.sim.soc->set_plugin_group(plugin_group);

  constexpr uint64_t kCodeAddress = 0x1000;
  constexpr uint64_t kDataAddress = 0x2000;
  constexpr uint32_t kValue = 0x12345678u;
  constexpr uint32_t kDestination = 1;
  constexpr auto load = cdna5::build_vglobal(
      cdna5::kGlobalLoadB32Vglobal, {.saddr = 0, .vdst = kDestination, .vaddr = 0, .ioffset = 0});
  constexpr uint32_t kSNopGfx12 = 0xBF800000u;
  const std::array<uint32_t, 4> code = {load[0], load[1], load[2], kSNopGfx12};
  context.external->store(kCodeAddress, code);
  context.external->store(kDataAddress, kValue);

  context.wf->pc = kCodeAddress;
  context.wf->set_exec(1);
  context.cu->write_sgpr(context.wf->sgpr_alloc().base, static_cast<uint32_t>(kDataAddress));
  context.cu->write_sgpr(context.wf->sgpr_alloc().base + 1,
                         static_cast<uint32_t>(kDataAddress >> 32));
  context.cu->write_vgpr(context.wf->vgpr_alloc().base, 0, 0);
  context.external->unavailable_read_call = 2;

  EXPECT_TRUE(context.cu->step());
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(events->before_count, 1u);
  EXPECT_EQ(events->after_count, 1u);
  EXPECT_EQ(events->route_count, 1u);

  static_cast<void>(context.cu->step());
  EXPECT_EQ(events->before_count, 1u);
  EXPECT_EQ(events->after_count, 1u);
  EXPECT_EQ(events->route_count, 1u);
  EXPECT_EQ(context.external->read_calls, 3u);
  EXPECT_EQ(context.cu->read_vgpr_storage(context.wf->vgpr_alloc().base + kDestination, 0), kValue);
}

TEST(GpuVmPipeline, DeferredScalarFaultRetainsTheIssuingPc) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t kIssuingPc = 0x123456780040ULL;
  constexpr uint64_t kAddress = 0x2000;
  context.wf->pc = kIssuingPc;
  context.external->store(kAddress, 0x12345678u);
  context.external->unavailable_read_call = 1;
  context.external->faulted_read_call = 2;
  auto load = std::make_unique<amdgpu::ScalarMemState>();
  load->addr = kAddress;
  load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 1, 1};
  load->num_dwords = 1;
  load->is_load = true;
  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  uint32_t faults = 0;
  pipeline.set_fault_handler(
      [&](amdgpu::Wavefront &wave, amdgpu::VmAccessOutcome outcome, uint64_t pc) {
        EXPECT_EQ(&wave, context.wf);
        EXPECT_EQ(outcome, amdgpu::VmAccessOutcome::Faulted);
        EXPECT_EQ(pc, kIssuingPc);
        EXPECT_EQ(wave.pc, kIssuingPc + 64);
        ++faults;
      });
  ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(load)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  context.wf->pc += 64;
  pipeline.tick();
  EXPECT_EQ(faults, 1u);
  EXPECT_TRUE(pipeline.empty());
  EXPECT_TRUE(context.wf->wait_counters().empty());
}

enum class RetainedFaultPath { Immediate, Deferred, SnapshotRetry, DebuggerProbe };

TEST(GpuVmPipeline, ClaimedFaultResumesWithoutStaleMemoryWaits) {
  for (bool scalar : {false, true}) {
    for (const auto path : {RetainedFaultPath::Immediate, RetainedFaultPath::Deferred,
                            RetainedFaultPath::SnapshotRetry, RetainedFaultPath::DebuggerProbe}) {
      SCOPED_TRACE(scalar);
      SCOPED_TRACE(static_cast<unsigned>(path));
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize(/*legacy_cache_compatible=*/false,
                                                 /*xcnt_checks=*/true));
      ASSERT_NE(context.wf, nullptr);
      auto &wave = *context.wf;
      constexpr uint64_t kCode = 0x1000, kData = 0x2000, kUnmapped = 0x20000;
      constexpr uint32_t kDestination = 4, kValue = 0x12345678;
      const auto scalar_load = cdna5::build_smem(
          cdna5::kSLoadB32Smem, {.sbase = 0, .sdata = kDestination, .soffset = 124});
      const auto vector_load =
          cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                               {.saddr = 0, .vdst = kDestination, .vaddr = 0, .ioffset = 0});
      const auto load =
          scalar ? std::span<const uint32_t>(scalar_load) : std::span<const uint32_t>(vector_load);
      for (size_t i = 0; i < load.size(); ++i) {
        context.external->store(kCode + i * sizeof(uint32_t), load[i]);
      }
      const uint64_t next_pc = kCode + load.size_bytes();
      context.external->store(
          next_pc, cdna5::build_sopp(scalar ? cdna5::kSWaitKmcntSopp : cdna5::kSWaitLoadcntSopp,
                                     {.simm16 = 0}));
      context.external->store(next_pc + sizeof(uint32_t), S_ENDPGM_GFX12);
      context.external->store(kData, kValue);
      wave.pc = kCode;
      wave.set_queue_id(1);
      wave.set_exec(1);
      if (!scalar) {
        wave.set_mode_raw(wave.mode_raw() | (1u << 25));
      }
      const auto issuing_mode = wave.mode_raw();
      context.cu->write_sgpr(wave.sgpr_alloc().base,
                             path == RetainedFaultPath::DebuggerProbe ? kUnmapped : kData);
      context.cu->write_sgpr(wave.sgpr_alloc().base + 1, 0);
      context.cu->write_vgpr(wave.vgpr_alloc().base, 0, 0);
      // An earlier eagerly completed load still needs a software wait. Fault
      // cleanup must preserve that producer while removing only the new one.
      const auto counter = scalar ? amdgpu::WaitCounterKind::Km : amdgpu::WaitCounterKind::Load;
      auto &scoreboard = wave.ensure_memory_wait_scoreboard();
      const auto older_sequence = scoreboard.issue(counter, scalar);
      scoreboard.add({older_sequence,
                      kCode - 4,
                      scalar ? ~uint64_t{0} : 1,
                      {scalar ? RegClass::SGPR : RegClass::VGPR, 6, 1},
                      counter,
                      0xf});
      std::vector<uint64_t> issued_x_positions;
      auto observer = std::make_unique<InstructionVmPlugin>();
      observer->before_instruction = [&](amdgpu::Wavefront &observed) {
        if (observed.pc == kCode) {
          issued_x_positions.push_back(scoreboard.outstanding(amdgpu::WaitCounterKind::X));
        }
      };
      ASSERT_TRUE(context.sim.plugin_group->add(std::move(observer)));
      context.sim.soc->set_plugin_group(context.sim.plugin_group);
      // The first read fetches code; the second is the data access.
      if (path == RetainedFaultPath::DebuggerProbe) {
        context.cu->set_debug_active(true);
      } else if (path == RetainedFaultPath::Immediate) {
        context.external->faulted_read_call = 2;
      } else {
        context.external->unavailable_read_call = 2;
      }
      uint32_t faults = 0;
      context.cu->set_memory_violation_handler(
          [&](amdgpu::Wavefront &faulted, uint64_t, bool, uint64_t issue_pc) {
            EXPECT_EQ(&faulted, &wave);
            EXPECT_EQ(issue_pc, kCode);
            EXPECT_EQ(faulted.pc, next_pc);
            ++faults;
            faulted.pc = issue_pc;
            faulted.set_debug_suspended(true);
            // A claimant may change MODE before returning. Cancellation must
            // still remove the issuing instruction's replay position.
            if (path == RetainedFaultPath::DebuggerProbe) {
              faulted.set_mode_raw(faulted.mode_raw() & ~(1u << 25));
            }
            return true;
          });
      context.cu->step();
      ASSERT_EQ(issued_x_positions, (std::vector<uint64_t>{1}));
      if (path == RetainedFaultPath::Deferred || path == RetainedFaultPath::SnapshotRetry) {
        ASSERT_EQ(wave.state(), amdgpu::WfState::VM_RETRY);
        EXPECT_EQ(scoreboard.outstanding(counter), 2u);
        EXPECT_EQ(scoreboard.outstanding(amdgpu::WaitCounterKind::X), 1u);
        context.external->faulted_read_call = context.external->read_calls + 1;
        if (path == RetainedFaultPath::SnapshotRetry) {
          wave.set_runtime_suspended(true);
          context.cu->retry_paused_queue_memory(77, 1, false);
        } else {
          context.cu->step();
        }
      }
      ASSERT_EQ(faults, 1u);
      EXPECT_EQ(wave.state(), amdgpu::WfState::RUNNING);
      EXPECT_TRUE(wave.wait_counters().empty());
      EXPECT_EQ(scoreboard.events().size(), 1u);
      if (scoreboard.events().size() == 1) {
        EXPECT_EQ(scoreboard.events().front().pc, kCode - 4);
        EXPECT_EQ(scoreboard.events().front().sequence, older_sequence);
      }
      EXPECT_EQ(scoreboard.outstanding(counter), 1u);
      EXPECT_EQ(scoreboard.outstanding(amdgpu::WaitCounterKind::X), 0u);
      // Repair the backing and release both owners' gates without changing the
      // scheduler state. Replaying the load must not report a false overwrite.
      context.external->faulted_read_call = 0;
      context.cu->write_sgpr(wave.sgpr_alloc().base, kData);
      wave.set_mode_raw(issuing_mode);
      wave.set_debug_suspended(false);
      wave.set_runtime_suspended(false);
      context.cu->step();
      EXPECT_EQ(wave.pc, next_pc);
      EXPECT_EQ(scalar ? wave.debug_read_sgpr(kDestination)
                       : context.cu->read_vgpr_storage(wave.vgpr_alloc().base + kDestination, 0),
                kValue);
      EXPECT_EQ(scoreboard.outstanding(counter), 2u);
      EXPECT_EQ(scoreboard.outstanding(amdgpu::WaitCounterKind::X), 1u);
      EXPECT_EQ(issued_x_positions, (std::vector<uint64_t>{1, 1}));
      for (unsigned i = 0; i < 16 && !wave.is_halted(); ++i) {
        context.cu->step();
      }
      EXPECT_TRUE(wave.is_halted());
      EXPECT_EQ(faults, 1u);
      EXPECT_EQ(context.cu->memory_wait_diagnostic_count(), 0u);
      EXPECT_EQ(context.cu->xcnt_diagnostic_count(), 0u);
    }
  }
}

TEST(GpuVmPipeline, ReissuedLoadPreservesOlderRaceAndScoreboardDependencies) {
  for (bool scalar : {false, true}) {
    for (bool retained_fault : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "scalar=" << scalar << " retained_fault=" << retained_fault);
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize(false, true));
      ASSERT_NE(context.wf, nullptr);
      auto &wave = *context.wf;
      PluginSinkConfig sinks;
      auto &sink = sinks.emplace<StringSink>();
      auto group = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
      auto plugin = std::make_unique<plugins::race_detector::RaceDetectorPlugin>();
      const auto *observer = plugin.get();
      ASSERT_TRUE(group->add(std::move(plugin)));
      context.sim.soc->set_plugin_group(group);
      group->onInit();
      std::array waves{&wave};
      group->onAmdgpuWorkgroupDispatched(0, 0, 32, kGfx1250ScalarSlots, waves);
      const auto &race = *static_cast<plugins::race_detector::RaceWavefrontState *>(
                              wave.plugin_state(observer->slot_index()))
                              ->race_state;

      constexpr uint64_t code = 0x1000, data = 0x2000;
      uint64_t cursor = code;
      const auto emit = [&](const auto &words) {
        context.external->store(cursor, words);
        cursor += sizeof(words);
      };
      const auto load = [&](uint8_t dest) {
        if (scalar) {
          emit(
              cdna5::build_smem(cdna5::kSLoadB32Smem, {.sbase = 0, .sdata = dest, .soffset = 124}));
        } else {
          emit(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.saddr = 0, .vdst = dest}));
        }
      };
      load(4);
      const uint64_t retry_pc = cursor;
      load(5);
      const uint64_t wait_pc = cursor;
      emit(cdna5::build_sopp(scalar ? cdna5::kSWaitKmcntSopp : cdna5::kSWaitLoadcntSopp,
                             {.simm16 = 2}));
      emit(scalar ? cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 4, .sdst = 8})
                  : cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 260, .vdst = 8}));
      context.external->store(data, 42u);
      wave.pc = code;
      wave.set_exec(1);
      wave.set_queue_id(1);
      context.cu->write_sgpr(wave.sgpr_alloc().base, data);
      context.cu->write_sgpr(wave.sgpr_alloc().base + 1, 0);
      context.cu->write_vgpr(wave.vgpr_alloc().base, 0, 0);
      context.cu->step();
      ASSERT_EQ(wave.pc, retry_pc);
      ASSERT_EQ(race.getWaveMemoryEvents().size(), 1u);
      const auto older = race.getWaveMemoryEvents().front();
      context.external->unavailable_translation_address = data;
      context.cu->step();
      ASSERT_EQ(wave.state(), amdgpu::WfState::VM_RETRY);
      ASSERT_EQ(race.getWaveMemoryEvents().size(), 2u);
      wave.set_runtime_suspended(true);
      if (retained_fault) {
        context.cu->set_memory_violation_handler(
            [&](amdgpu::Wavefront &faulted, uint64_t, bool, uint64_t issue_pc) {
              EXPECT_EQ(issue_pc, retry_pc);
              faulted.pc = issue_pc;
              return true;
            });
        context.external->unavailable_translation_address.reset();
        context.external->faulted_read_call = context.external->read_calls + 1;
      }
      context.cu->retry_paused_queue_memory(77, 1, /*replay_loads=*/!retained_fault);
      ASSERT_EQ(wave.pc, retry_pc);
      ASSERT_EQ(wave.state(), amdgpu::WfState::RUNNING);
      ASSERT_EQ(race.getWaveMemoryEvents().size(), 1u);
      ASSERT_EQ(race.getWaveMemoryEvents().front(), older);
      const auto counter = scalar ? amdgpu::WaitCounterKind::Km : amdgpu::WaitCounterKind::Load;
      const auto &scoreboard = wave.ensure_memory_wait_scoreboard();
      ASSERT_EQ(scoreboard.outstanding(counter), 1u);
      context.external->unavailable_translation_address.reset();
      wave.set_runtime_suspended(false);
      context.cu->step();
      ASSERT_EQ(wave.pc, wait_pc);
      context.cu->step();
      ASSERT_EQ(wave.pc, wait_pc + 4);
      EXPECT_EQ(scoreboard.outstanding(counter), 2u);
      ASSERT_EQ(race.getWaveMemoryEvents().size(), 2u);
      EXPECT_EQ(race.getWaveMemoryEvents().front(), older);
      context.cu->step();
      EXPECT_NE(sink.str().find(scalar ? "Race on SGPR s4" : "Race on VGPR v4"), std::string::npos);
    }
  }
}

TEST(GpuVmPipeline, DeclinedDeferredFaultStillCancelsTheDispatch) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t kCode = 0x1000, kData = 0x2000;
  constexpr auto load = cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                             {.saddr = 0, .vdst = 4, .vaddr = 0, .ioffset = 0});
  context.external->store(kCode, std::array{load[0], load[1], load[2], S_ENDPGM_GFX12});
  context.wf->pc = kCode;
  context.wf->set_exec(1);
  context.cu->write_sgpr(context.wf->sgpr_alloc().base, kData);
  context.cu->write_sgpr(context.wf->sgpr_alloc().base + 1, 0);
  context.cu->write_vgpr(context.wf->vgpr_alloc().base, 0, 0);
  uint32_t faults = 0;
  context.cu->set_memory_violation_handler(
      [&](amdgpu::Wavefront &wave, uint64_t, bool, uint64_t issue_pc) {
        ++faults;
        EXPECT_EQ(&wave, context.wf);
        EXPECT_EQ(issue_pc, kCode);
        return false;
      });
  context.external->unavailable_read_call = 2;
  context.cu->step();
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  context.external->faulted_read_call = context.external->read_calls + 1;
  context.cu->step();
  EXPECT_EQ(faults, 1u);
  EXPECT_TRUE(context.wf->is_halted());
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_FALSE(context.wf->fatal_exception_pending());
  EXPECT_TRUE(context.sim.snapshot->snapshots().empty());
  for (unsigned i = 0; i < 16; ++i) {
    context.cu->step();
  }
  EXPECT_EQ(faults, 1u);
}

TEST(GpuVmPipeline, SnapshotRetryLeavesOtherQueuesAndProcessesPending) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  std::array<amdgpu::Wavefront *, 3> waves{context.wf, nullptr, nullptr};
  const auto other_space =
      context.sim.soc->gpu_vm().register_address_space(78, context.external, context.external);
  ASSERT_TRUE(other_space);
  for (uint32_t i = 0; i < waves.size(); ++i) {
    if (i != 0) {
      waves[i] = context.cu->dispatch_wf(i, 0, kGfx1250ScalarSlots, 32);
    }
    ASSERT_NE(waves[i], nullptr);
    waves[i]->set_process_id(i == 2 ? 78 : 77);
    waves[i]->set_queue_id(i == 1 ? 2 : 1);
    waves[i]->set_address_space(i == 2 ? other_space : context.address_space);
  }
  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  for (uint32_t i = 0; i < waves.size(); ++i) {
    const uint64_t address = 0x200 + 64 * i;
    context.external->store(address, 100u + i);
    context.external->unavailable_read_call = context.external->read_calls + 1;
    auto state = std::make_unique<amdgpu::ScalarMemState>();
    state->addr = address;
    state->num_dwords = 1;
    state->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 0, 1};
    ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *waves[i]),
              amdgpu::VmAccessOutcome::Complete);
    ASSERT_FALSE(waves[i]->wait_counters().empty());
  }
  pipeline.retry_for_queue(77, 1);
  EXPECT_TRUE(waves[0]->wait_counters().empty());
  EXPECT_EQ(waves[0]->debug_read_sgpr(0), 100u);
  for (uint32_t i : {1u, 2u}) {
    EXPECT_EQ(waves[i]->state(), amdgpu::WfState::VM_RETRY);
    EXPECT_FALSE(waves[i]->wait_counters().empty());
    EXPECT_EQ(waves[i]->debug_read_sgpr(0), 0u);
  }
  EXPECT_EQ(context.external->read_calls, 4u);
  pipeline.retry_for_queue(77, 2);
  EXPECT_EQ(waves[1]->debug_read_sgpr(0), 101u);
  EXPECT_FALSE(waves[2]->wait_counters().empty());
  pipeline.tick();
  EXPECT_EQ(waves[2]->debug_read_sgpr(0), 102u);
  EXPECT_TRUE(waves[2]->wait_counters().empty());
  EXPECT_TRUE(pipeline.empty());
}

TEST(GpuVmPipeline, SnapshotRetryContinuesAfterFaultAndToleratesDispatchCancellation) {
  for (const bool cancel_dispatch : {false, true}) {
    SCOPED_TRACE(cancel_dispatch);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    auto *second = context.cu->dispatch_wf(1, 0, kGfx1250ScalarSlots, 32);
    ASSERT_NE(second, nullptr);
    second->set_process_id(77);
    second->set_queue_id(1);
    second->set_address_space(context.address_space);
    context.wf->set_queue_id(1);
    std::array<amdgpu::Wavefront *, 2> waves{context.wf, second};
    amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
    for (uint32_t i = 0; i < waves.size(); ++i) {
      context.external->store(0x200 + i * 64, 100u + i);
      context.external->unavailable_read_call = context.external->read_calls + 1;
      auto load = std::make_unique<amdgpu::ScalarMemState>();
      load->addr = 0x200 + i * 64;
      load->num_dwords = 1;
      load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 0, 1};
      ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(load)), *waves[i]),
                amdgpu::VmAccessOutcome::Complete);
      waves[i]->set_runtime_suspended(true);
    }
    uint32_t faults = 0;
    pipeline.set_fault_handler([&](auto &wave, auto outcome, uint64_t) {
      EXPECT_EQ(&wave, waves[0]);
      EXPECT_EQ(outcome, amdgpu::VmAccessOutcome::Faulted);
      ++faults;
      wave.set_fatal_exception_pending(true);
      wave.set_debug_suspended(true);
      if (cancel_dispatch) {
        for (auto *cancelled : waves) {
          pipeline.cancel(*cancelled);
        }
      }
    });
    context.external->faulted_read_call = context.external->read_calls + 1;
    pipeline.retry_for_queue(77, 1);
    EXPECT_EQ(faults, 1u);
    EXPECT_TRUE(pipeline.empty());
    EXPECT_TRUE(waves[0]->wait_counters().empty());
    if (!cancel_dispatch) {
      EXPECT_EQ(second->debug_read_sgpr(0), 101u);
      EXPECT_TRUE(second->wait_counters().empty());
    }
  }
}

TEST(GpuVmPipeline, DebuggerRewindsAnUnavailableVectorLoadWithoutWriteback) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  constexpr uint64_t pc = 0x123456780040ULL, address = 0x240;
  constexpr uint32_t destination = 4, value = 0x12345678, sentinel = 0xA5A5;
  auto &wave = *context.wf;
  wave.pc = pc;
  context.external->store(address, value);
  context.external->unavailable_read_call = 1;
  context.cu->write_vgpr(wave.vgpr_alloc().base + destination, 0, sentinel);
  auto load = [&] {
    auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    state->elem_size = 4;
    state->num_elems = 1;
    state->is_load = true;
    state->wf_size = wave.wf_size();
    state->exec_mask = state->lane_mask = 1;
    state->dst_reg_base = wave.vgpr_alloc().base + destination;
    state->per_lane_addr[0] = address;
    return new TestMemoryInstruction(std::move(state));
  };
  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  ASSERT_EQ(pipeline.issue_deferred(load(), wave), amdgpu::VmAccessOutcome::Complete);
  ASSERT_FALSE(wave.wait_counters().empty());
  wave.pc += 8;
  ASSERT_TRUE(pipeline.rewind_unavailable_load(wave));
  EXPECT_EQ(wave.pc, pc);
  EXPECT_EQ(wave.state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(wave.wait_counters().empty());
  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(context.cu->read_vgpr(wave.vgpr_alloc().base + destination, 0), sentinel);
  ASSERT_EQ(pipeline.issue_deferred(load(), wave), amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.cu->read_vgpr(wave.vgpr_alloc().base + destination, 0), value);
  EXPECT_TRUE(wave.wait_counters().empty());
  EXPECT_EQ(context.external->write_calls, 0u);
}

TEST(GpuVmPipeline, RevokedDataRetryTerminatesInsteadOfSpinning) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  std::optional<amdgpu::GpuVmAccess> admitted =
      context.sim.soc->gpu_vm().snapshot_pinned(context.address_space);
  ASSERT_TRUE(admitted);
  context.wf->set_vm_access(
      util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(std::move(*admitted)));

  constexpr uint64_t kAddress = 0x2000;
  constexpr uint32_t kDestination = 1;
  context.external->store(kAddress, 0x12345678u);
  context.external->unavailable_read_call = 1;

  auto load = std::make_unique<amdgpu::ScalarMemState>();
  load->addr = kAddress;
  load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, kDestination, 1};
  load->num_dwords = 1;
  load->is_load = true;

  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  uint32_t fault_count = 0;
  amdgpu::VmAccessOutcome fault_outcome = amdgpu::VmAccessOutcome::Complete;
  pipeline.set_fault_handler([&](amdgpu::Wavefront &, amdgpu::VmAccessOutcome outcome, uint64_t) {
    ++fault_count;
    fault_outcome = outcome;
  });

  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(load)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  ASSERT_TRUE(context.sim.soc->gpu_vm().invalidate(context.address_space));

  pipeline.tick();

  EXPECT_TRUE(pipeline.empty());
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(fault_count, 1u);
  EXPECT_EQ(fault_outcome, amdgpu::VmAccessOutcome::Revoked);
}

TEST(GpuVmPipeline, TranslatedScalarReadAndWriteResumeWithoutReplayingCompletedChunks) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  context.external->translation_granule = sizeof(uint32_t);

  constexpr uint64_t kLoadAddress = 0x180;
  constexpr std::array<uint32_t, 2> kLoaded = {0x11223344u, 0x55667788u};
  constexpr uint32_t kDestination = 8;
  context.external->store(kLoadAddress, kLoaded[0]);
  context.external->store(kLoadAddress + sizeof(uint32_t), kLoaded[1]);
  context.external->unavailable_read_call = 2;

  auto load = std::make_unique<amdgpu::ScalarMemState>();
  load->addr = kLoadAddress;
  load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, kDestination, 2};
  load->num_dwords = 2;
  load->is_load = true;
  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(load)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(context.cu->read_sgpr_storage(context.wf->sgpr_alloc().base + kDestination), 0u);

  pipeline.tick();

  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.cu->read_sgpr_storage(context.wf->sgpr_alloc().base + kDestination),
            kLoaded[0]);
  EXPECT_EQ(context.cu->read_sgpr_storage(context.wf->sgpr_alloc().base + kDestination + 1),
            kLoaded[1]);
  ASSERT_EQ(context.external->read_history.size(), 3u);
  EXPECT_EQ(context.external->read_history[0].address, kLoadAddress);
  EXPECT_EQ(context.external->read_history[1].address, kLoadAddress + sizeof(uint32_t));
  EXPECT_EQ(context.external->read_history[2].address, kLoadAddress + sizeof(uint32_t));

  constexpr uint64_t kStoreAddress = 0x1c0;
  constexpr std::array<uint32_t, 2> kStored = {0xa1b2c3d4u, 0xe5f60718u};
  context.external->unavailable_write_call = 2;
  auto store = std::make_unique<amdgpu::ScalarMemState>();
  store->addr = kStoreAddress;
  store->num_dwords = 2;
  store->is_load = false;
  std::ranges::copy(kStored, store->store_data);
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);

  pipeline.tick();

  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.external->load<uint32_t>(kStoreAddress), kStored[0]);
  EXPECT_EQ(context.external->load<uint32_t>(kStoreAddress + sizeof(uint32_t)), kStored[1]);
  ASSERT_EQ(context.external->write_history.size(), 3u);
  EXPECT_EQ(context.external->write_history[0].address, kStoreAddress);
  EXPECT_EQ(context.external->write_history[1].address, kStoreAddress + sizeof(uint32_t));
  EXPECT_EQ(context.external->write_history[2].address, kStoreAddress + sizeof(uint32_t));
}

TEST(GpuVmPipeline, MaskedScalarStoreRetryPreservesCompletedWordsAndPartialWord) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  context.external->translation_granule = sizeof(uint16_t);

  constexpr uint64_t kAddress = 0x1c0;
  constexpr uint32_t kSentinel = 0x55555555;
  constexpr std::array<uint32_t, 4> kStored = {0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00};
  for (uint32_t index = 0; index < kStored.size(); ++index) {
    context.external->store(kAddress + index * sizeof(uint32_t), kSentinel);
  }
  // Complete the first DWORD and half the second before backing memory stalls.
  context.external->unavailable_write_call = 4;
  auto store = std::make_unique<amdgpu::ScalarMemState>();
  store->addr = kAddress;
  store->num_dwords = kStored.size();
  store->is_load = false;
  store->load_dword_mask = 0x7;
  std::ranges::copy(kStored, store->store_data);
  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_FALSE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.external->load<uint32_t>(kAddress), kStored[0]);
  EXPECT_EQ(context.external->load<uint32_t>(kAddress + 4), 0x55557788u);

  // A peer can change already-written bytes before retry. Replaying them would
  // overwrite its updates, so check both completed-word and within-word progress.
  context.external->store(kAddress, uint32_t{0x12345678});
  context.external->store(kAddress + 4, uint16_t{0xabcd});
  pipeline.tick();

  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.external->load<uint32_t>(kAddress), 0x12345678u);
  EXPECT_EQ(context.external->load<uint32_t>(kAddress + 4), 0x5566abcdu);
  EXPECT_EQ(context.external->load<uint32_t>(kAddress + 8), kStored[2]);
  EXPECT_EQ(context.external->load<uint32_t>(kAddress + 12), kSentinel);
  constexpr std::array<uint32_t, 7> kExpectedOffsets = {0, 2, 4, 6, 6, 8, 10};
  ASSERT_EQ(context.external->write_history.size(), kExpectedOffsets.size());
  for (uint32_t index = 0; index < kExpectedOffsets.size(); ++index) {
    SCOPED_TRACE(index);
    EXPECT_EQ(context.external->write_history[index].address, kAddress + kExpectedOffsets[index]);
    EXPECT_EQ(context.external->write_history[index].size, sizeof(uint16_t));
  }
}

TEST(GpuVmPipeline, FullyMaskedScalarStoreDoesNotAcquireRevokedAddressSpace) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  ASSERT_TRUE(context.sim.soc->gpu_vm().invalidate(context.address_space));

  auto store = std::make_unique<amdgpu::ScalarMemState>();
  store->addr = 0x1c0;
  store->num_dwords = 4;
  store->is_load = false;
  store->load_dword_mask = 0;
  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.external->write_calls, 0u);
}

TEST(GpuVmPipeline, DeferredImageMetadataResumesThroughTheFinalTexel) {
  constexpr uint64_t metadata = 0x10000;
  constexpr uint32_t texel_bytes = 8;
  constexpr std::array<uint32_t, 2> clear{0x11223344, 0x55667788};
  constexpr std::array<uint32_t, 2> original{0xaa55aa55, 0xff00ff00};
  constexpr std::array<uint32_t, 2> stored{0x87654321, 0x12345678};
  constexpr uint32_t peer_write = 0xfedcba98;
  const auto first = amdgpu::gfx11_image_address(0, 0, 0, 2, texel_bytes, 27);
  const auto second = amdgpu::gfx11_image_address(0, 1, 0, 2, texel_bytes, 27);
  ASSERT_TRUE(first && second);
  for (auto [expand, deferred] :
       {std::pair{false, true}, std::pair{true, true}, std::pair{true, false}}) {
    for (bool load : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "expand=" << expand << " load=" << load << " deferred=" << deferred);
      rocjitsu::test::AsyncVmHarness owner;
      Gfx1250Sim sim;
      ASSERT_NO_FATAL_FAILURE(sim.initialize());
      auto memory = std::make_shared<rocjitsu::test::AsyncVmMemory>(*owner.owner, metadata + 16, 0,
                                                                    deferred ? metadata + 16 : 0);
      const auto space = sim.soc->gpu_vm().register_translated(77, memory, memory);
      auto *cu = sim.cu();
      cu->set_gpu_vm(&sim.soc->gpu_vm());
      // A deferred owner can reenter the coherence domain while accepting a request.
      memory->backing->submit_probe = [&] {
        auto boundary = cu->l2()->coherence_domain()->acquire_atomic_boundary();
        EXPECT_EQ(boundary.outcome(), amdgpu::VmAccessOutcome::Complete);
      };
      auto *wave = sim.dispatch_scratch_wf();
      ASSERT_NE(wave, nullptr);
      wave->set_address_space(space);
      wave->set_process_id(77);
      wave->set_exec(1);
      const uint8_t key = expand ? 1 : 0xff;
      memory->store(metadata, std::as_bytes(std::span{&key, 1}));
      memory->store(*first, std::as_bytes(std::span{clear}));
      memory->store(*second, std::as_bytes(std::span{original}));
      auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
      state->is_load = load;
      state->wf_size = wave->wf_size();
      state->lane_mask = state->exec_mask = 1;
      state->num_elems = 1;
      state->elem_size = texel_bytes;
      state->per_lane_addr[0] = *second;
      state->dst_reg_base = wave->vgpr_alloc().base + 8;
      if (!load) {
        state->store_data.resize(state->wf_size * texel_bytes);
        std::memcpy(state->store_data.data(), stored.data(), texel_bytes);
      }
      state->image_metadata = std::make_unique<amdgpu::ImageMetadataAccess>();
      auto &image = *state->image_metadata;
      image.metadata = metadata;
      image.width = 2;
      image.height = 1;
      image.swizzle = 27;
      image.coordinates[0] = 1;
      amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), cu->l2());
      const auto epoch = cu->l2()->coherence_domain()->current_epoch();
      ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *wave),
                amdgpu::VmAccessOutcome::Complete);
      if (deferred) {
        ASSERT_EQ(wave->state(), amdgpu::WfState::VM_RETRY);
        ASSERT_EQ(memory->backing->posts, 1u);
        ASSERT_EQ(memory->backing->read_effects, 0u);
        // Both wave bindings are live. A retained instruction must finish on the original one.
        auto replacement = std::make_shared<rocjitsu::test::AsyncVmMemory>(
            *owner.owner, metadata + 16, 0, metadata + 16);
        wave->set_address_space(
            sim.soc->gpu_vm().register_translated(78, replacement, replacement));
        wave->set_process_id(78);
        bool changed_prefix = false;
        for (unsigned tick = 0; tick < 40 && !pipeline.empty(); ++tick) {
          pipeline.tick();
          if (memory->backing->posts >
              memory->backing->read_effects + memory->backing->write_effects) {
            ASSERT_TRUE(owner.engine.step());
          }
          if (expand && memory->backing->write_effects == 1 && !changed_prefix) {
            // The first DWORD completed. A retry of the clear must leave this peer update intact.
            memory->store(*first, std::as_bytes(std::span{&peer_write, 1}));
            changed_prefix = true;
          }
          if (expand && memory->backing->write_effects <= 4) {
            EXPECT_EQ(memory->load(metadata, 1).front(), std::byte{1});
          }
        }
        EXPECT_EQ(replacement->backing->posts, 0u);
        EXPECT_EQ(memory->backing->posts, expand ? 10u : 3u);
        EXPECT_EQ(memory->backing->read_effects, 1u + (expand ? 2u : 0u) + (load ? 2u : 0u));
        EXPECT_EQ(memory->backing->write_effects, (expand ? 5u : 0u) + (load ? 0u : 2u));
      } else {
        // Reading the clear value, expanding the block, publishing its key and accessing
        // the final texel share a single cache boundary on synchronous backing.
        EXPECT_EQ(cu->l2()->coherence_domain()->current_epoch(), epoch + 1);
        EXPECT_EQ(memory->backing->posts, 0u);
      }
      ASSERT_TRUE(pipeline.empty());
      EXPECT_TRUE(wave->wait_counters().empty());
      EXPECT_EQ(wave->state(), amdgpu::WfState::RUNNING);
      EXPECT_EQ(memory->load(metadata, 1).front(), std::byte{0xff});
      auto verify = [&](uint64_t address, const std::array<uint32_t, 2> &expected) {
        const auto bytes = std::as_bytes(std::span{expected});
        EXPECT_EQ(memory->load(address, bytes.size()),
                  (std::vector<std::byte>(bytes.begin(), bytes.end())));
      };
      verify(*first, {expand && deferred ? peer_write : clear[0], clear[1]});
      verify(*second, load ? (expand ? clear : original) : stored);
      if (load) {
        EXPECT_EQ(wave->debug_read_vgpr(8, 0), (expand ? clear : original)[0]);
        EXPECT_EQ(wave->debug_read_vgpr(9, 0), (expand ? clear : original)[1]);
      }
    }
  }
}

TEST(GpuVmPipeline, OwnedOwnerEventRetiresScalarLoadAndStoreOnce) {
  rocjitsu::test::AsyncVmHarness owner_sim;
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto memory =
      std::make_shared<rocjitsu::test::AsyncVmMemory>(*owner_sim.owner, 0x400, 0x104, 0x108);
  const auto address_space = sim.soc->gpu_vm().register_translated(77, memory, memory);
  auto *cu = sim.cu();
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(77);
  wf->set_address_space(address_space);
  wf->set_exec(0x3u);

  constexpr uint32_t kDestination = 8;
  const std::array<uint32_t, 2> loaded{0x11223344u, 0x55667788u};
  memory->store(0x100, std::as_bytes(std::span(loaded)));
  amdgpu::ScalarMemPipeline pipeline(&cu->l1_scalar());
  auto load = std::make_unique<amdgpu::ScalarMemState>();
  load->addr = 0x100;
  load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, kDestination, 2};
  load->num_dwords = 2;
  load->is_load = true;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->read_effects, 0u);
  pipeline.tick();
  EXPECT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(memory->backing->posts, 1u);
  (void)owner_sim.engine.step();
  pipeline.tick();
  EXPECT_EQ(wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(wf->wait_counters().empty());
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + kDestination), loaded[0]);
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + kDestination + 1), loaded[1]);
  EXPECT_EQ(memory->backing->read_effects, 1u);

  const std::array<uint32_t, 2> stored{0xa1b2c3d4u, 0xe5f60718u};
  auto store = std::make_unique<amdgpu::ScalarMemState>();
  store->addr = 0x100;
  store->num_dwords = 2;
  store->is_load = false;
  std::ranges::copy(stored, store->store_data);
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(memory->backing->posts, 2u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  (void)owner_sim.engine.step();
  pipeline.tick();
  EXPECT_EQ(wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(wf->wait_counters().empty());
  EXPECT_EQ(memory->load(0x100, sizeof(stored)),
            std::vector<std::byte>(std::as_bytes(std::span(stored)).begin(),
                                   std::as_bytes(std::span(stored)).end()));
  EXPECT_EQ(memory->backing->write_effects, 1u);
  EXPECT_EQ(memory->backing->posts, 2u);
}

TEST(GpuVmPipeline, MaskedScalarPeerStoreRetainsDeferredTransferToken) {
  rocjitsu::test::AsyncVmHarness owner_sim;
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto memory =
      std::make_shared<rocjitsu::test::AsyncVmMemory>(*owner_sim.owner, 0x400, 0x100, 0x104);
  const auto address_space = sim.soc->gpu_vm().register_address_space(77, memory, memory, {}, true);
  ASSERT_TRUE(address_space);
  auto *cu = sim.cu();
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(77);
  wf->set_address_space(address_space);

  constexpr uint32_t kValue = 0x11223344u;
  auto store = std::make_unique<amdgpu::ScalarMemState>();
  store->addr = 0x100;
  store->num_dwords = 4;
  store->is_load = false;
  store->load_dword_mask = 1;
  store->store_data[0] = kValue;
  amdgpu::ScalarMemPipeline pipeline(&cu->l1_scalar());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);

  ASSERT_TRUE(owner_sim.engine.step());
  pipeline.tick();
  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(wf->wait_counters().empty());
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 1u);
  EXPECT_EQ(memory->load(0x100, sizeof(kValue)),
            std::vector<std::byte>(std::as_bytes(std::span(&kValue, 1)).begin(),
                                   std::as_bytes(std::span(&kValue, 1)).end()));
  EXPECT_EQ(memory->load(0x104, sizeof(kValue)), std::vector<std::byte>(sizeof(kValue)));
}

TEST(GpuVmPipeline, ScalarIngressPreservesWholeAndMaskedLoadSpans) {
  class Pipeline : public amdgpu::ScalarMemPipeline {
  public:
    using ScalarMemPipeline::initiate_access;
    using ScalarMemPipeline::ScalarMemPipeline;
  };
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  constexpr uint64_t kAddress = 0x300;
  constexpr uint32_t kVmid = 77;
  KfdProcess process(kVmid);
  amdgpu::LegacyGpuVmAdapter adapter(sim.soc->gpu_vm(), sim.soc->memory());
  auto epoch = std::make_shared<std::atomic<uint64_t>>(1);
  const auto binding = adapter.register_address_space(
      kVmid, {.page_table = &process.page_table_,
              .page_table_mutex = &process.page_table_mutex_,
              .page_table_generation = process.page_table_generation(),
              .request_mutex = process.page_table_request_mutex(),
              .local_grant_epoch = epoch,
              .local_grant =
                  [epoch](uint64_t, size_t) {
                    const auto generation = epoch->load();
                    if (generation == 2) {
                      epoch->store(3);
                    }
                    return generation < 3
                               ? amdgpu::VmLocalGrant{kAddress, kAddress + 64, generation}
                               : amdgpu::VmLocalGrant{};
                  },
              .data_route =
                  [](uint64_t address, size_t, amdgpu::VmAccessKind) {
                    return amdgpu::LegacyDataRoute{.route = address == kAddress + 4
                                                                ? amdgpu::VmDataRoute::Faulted
                                                                : amdgpu::VmDataRoute::Local};
                  }});
  ASSERT_TRUE(binding);
  auto *cu = sim.cu();
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  auto *wave = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(kVmid);
  wave->set_address_space(binding);
  Pipeline pipeline(&cu->l1_scalar());
  std::vector<amdgpu::MemoryIngressSpan> observed;
  pipeline.set_ingress_handler(
      [&](uint32_t, const amdgpu::GpuVmAccess &, std::span<const amdgpu::MemoryIngressSpan> spans) {
        observed.assign(spans.begin(), spans.end());
        return amdgpu::MemoryIngressAdmission{.outcome = amdgpu::VmAccessOutcome::Unavailable,
                                              .permit = {}};
      });
  auto load = [&](uint16_t mask) {
    auto state = std::make_unique<amdgpu::ScalarMemState>();
    state->addr = kAddress;
    state->num_dwords = 16;
    state->load_dword_mask = mask;
    TestMemoryInstruction inst(std::move(state));
    observed.clear();
    const auto outcome = pipeline.initiate_access(inst, *wave);
    for (const auto &span : observed) {
      EXPECT_EQ(span.access, amdgpu::VmAccessKind::Read);
    }
    return outcome;
  };

  ASSERT_EQ(load(0xffff), amdgpu::VmAccessOutcome::Unavailable);
  ASSERT_EQ(observed.size(), 1u);
  EXPECT_EQ(observed[0].address, kAddress);
  EXPECT_EQ(observed[0].size, 64u);
  // Retire the next uniform grant during lookup. Word 1 now faults and
  // must stop the unmasked access before ingress. Masking it permits retry.
  epoch->store(2);
  EXPECT_EQ(load(0xffff), amdgpu::VmAccessOutcome::Faulted);
  ASSERT_EQ(epoch->load(), 3u);
  EXPECT_TRUE(observed.empty());
  ASSERT_EQ(load(0x8001), amdgpu::VmAccessOutcome::Unavailable);
  ASSERT_EQ(observed.size(), 2u);
  EXPECT_EQ(observed[0].address, kAddress);
  EXPECT_EQ(observed[1].address, kAddress + 60);
  EXPECT_EQ(observed[0].size, 4u);
  EXPECT_EQ(observed[1].size, 4u);
}

TEST(GpuVmPipeline, MixedScalarPeerDataKeepsLocalCachePath) {
  rocjitsu::test::AsyncVmHarness owner_sim;
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Put the local word and deferred peer word on separate cache lines. A
  // requester-local fill must remain inside its own complete cache line.
  constexpr uint64_t kMixedAddress = 0x1fc;
  auto memory =
      std::make_shared<rocjitsu::test::AsyncVmMemory>(*owner_sim.owner, 0x400, 0x200, 0x204);
  const auto address_space = sim.soc->gpu_vm().register_address_space(77, memory, memory, {}, true);
  ASSERT_TRUE(address_space);
  auto *cu = sim.cu();
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(77);
  wf->set_address_space(address_space);

  constexpr std::array<uint32_t, 2> kPeerWords{0x11223344u, 0x55667788u};
  memory->store(kMixedAddress, std::as_bytes(std::span(kPeerWords)));
  sim.memory->write32(kMixedAddress, 0xdeadbeefu);
  sim.memory->write32(kMixedAddress + 4, 0xdeadbeefu);

  amdgpu::ScalarMemPipeline pipeline(&cu->l1_scalar());
  auto peer_load = std::make_unique<amdgpu::ScalarMemState>();
  peer_load->addr = kMixedAddress;
  peer_load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 8, 2};
  peer_load->num_dwords = 2;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(peer_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(memory->backing->posts, 1u);
  (void)owner_sim.engine.step();
  pipeline.tick();
  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 8), kPeerWords[0]);
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 9), kPeerWords[1]);
  EXPECT_EQ(memory->backing->read_effects, 1u);

  constexpr uint32_t kLocalValue = 0xa1b2c3d4u;
  constexpr uint32_t kChangedBackingValue = 0x12345678u;
  constexpr uint64_t kLocalAddress = 0x180;
  ASSERT_EQ(cu->l1_scalar().store(kLocalAddress, 1, &kLocalValue, wf->process_id()),
            amdgpu::VmAccessOutcome::Complete);
  memory->store(kLocalAddress, std::as_bytes(std::span(&kLocalValue, 1)));
  auto local_load = std::make_unique<amdgpu::ScalarMemState>();
  local_load->addr = kLocalAddress;
  local_load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 10, 1};
  local_load->num_dwords = 1;
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(local_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 10), kLocalValue);
  memory->store(kLocalAddress, std::as_bytes(std::span(&kChangedBackingValue, 1)));
  auto cached_load = std::make_unique<amdgpu::ScalarMemState>();
  cached_load->addr = kLocalAddress;
  cached_load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 11, 1};
  cached_load->num_dwords = 1;
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(cached_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 11), kLocalValue);
  EXPECT_EQ(memory->backing->posts, 1u);
}

TEST(GpuVmPipeline, LegacyVectorPeerLaneUsesOneDeferredOwnerEffect) {
  rocjitsu::test::AsyncVmHarness owner_sim;
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto memory =
      std::make_shared<rocjitsu::test::AsyncVmMemory>(*owner_sim.owner, 0x400, 0x104, 0x108);
  const auto address_space = sim.soc->gpu_vm().register_address_space(77, memory, memory, {}, true);
  ASSERT_TRUE(address_space);
  auto *cu = sim.cu();
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(77);
  wf->set_address_space(address_space);
  wf->set_exec(0x7u);

  constexpr std::array<uint32_t, 3> kStored{0x10203040u, 0x50607080u, 0x90a0b0c0u};
  auto store = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  store->elem_size = sizeof(uint32_t);
  store->num_elems = 1;
  store->is_load = false;
  store->wf_size = wf->wf_size();
  store->exec_mask = 0x7u;
  store->lane_mask = 0x7u;
  store->per_lane_addr[0] = 0x204;
  store->per_lane_addr[1] = 0x200;
  store->per_lane_addr[2] = 0x104;
  store->store_data.resize(store->wf_size * sizeof(uint32_t));
  std::memcpy(store->store_data.data(), kStored.data(), sizeof(kStored));
  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), cu->l2());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  (void)owner_sim.engine.step();
  pipeline.tick();
  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(memory->backing->write_effects, 1u);
  EXPECT_EQ(memory->backing->posts, 1u);
  const std::array<uint32_t, 2> address_order{kStored[1], kStored[0]};
  EXPECT_EQ(memory->load(0x200, sizeof(address_order)),
            std::vector<std::byte>(std::as_bytes(std::span(address_order)).begin(),
                                   std::as_bytes(std::span(address_order)).end()));
  EXPECT_EQ(memory->load(0x104, sizeof(kStored[2])),
            std::vector<std::byte>(std::as_bytes(std::span(&kStored[2], 1)).begin(),
                                   std::as_bytes(std::span(&kStored[2], 1)).end()));

  constexpr uint32_t kLocalValue = 0xaabbccddu;
  constexpr uint32_t kChangedBackingValue = 0x12345678u;
  constexpr uint64_t kLocalAddress = 0x180;
  sim.memory->write32(kLocalAddress, kStored[0]);
  memory->store(kLocalAddress, std::as_bytes(std::span(&kLocalValue, 1)));
  auto local_load = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  local_load->elem_size = sizeof(uint32_t);
  local_load->num_elems = 1;
  local_load->is_load = true;
  local_load->wf_size = wf->wf_size();
  local_load->exec_mask = 1;
  local_load->lane_mask = 1;
  local_load->dst_reg_base = wf->vgpr_alloc().base + 8;
  local_load->per_lane_addr[0] = kLocalAddress;
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(local_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(cu->read_vgpr_storage(wf->vgpr_alloc().base + 8, 0), kLocalValue);
  memory->store(kLocalAddress, std::as_bytes(std::span(&kChangedBackingValue, 1)));
  auto cached_load = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  cached_load->elem_size = sizeof(uint32_t);
  cached_load->num_elems = 1;
  cached_load->is_load = true;
  cached_load->wf_size = wf->wf_size();
  cached_load->exec_mask = 1;
  cached_load->lane_mask = 1;
  cached_load->dst_reg_base = wf->vgpr_alloc().base + 9;
  cached_load->per_lane_addr[0] = kLocalAddress;
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(cached_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(cu->read_vgpr_storage(wf->vgpr_alloc().base + 9, 0), kLocalValue);
  EXPECT_EQ(memory->backing->posts, 1u);

  auto mixed_load = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  mixed_load->elem_size = sizeof(uint32_t);
  mixed_load->num_elems = 1;
  mixed_load->is_load = true;
  mixed_load->wf_size = wf->wf_size();
  mixed_load->exec_mask = 0x7u;
  mixed_load->lane_mask = 0x7u;
  mixed_load->dst_reg_base = wf->vgpr_alloc().base + 10;
  mixed_load->per_lane_addr[0] = 0x204;
  mixed_load->per_lane_addr[1] = 0x200;
  mixed_load->per_lane_addr[2] = 0x104;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(mixed_load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  (void)owner_sim.engine.step();
  pipeline.tick();
  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(cu->read_vgpr_storage(wf->vgpr_alloc().base + 10, 0), kStored[0]);
  EXPECT_EQ(cu->read_vgpr_storage(wf->vgpr_alloc().base + 10, 1), kStored[1]);
  EXPECT_EQ(cu->read_vgpr_storage(wf->vgpr_alloc().base + 10, 2), kStored[2]);
  EXPECT_EQ(memory->backing->posts, 2u);
}

TEST(GpuVmPipeline, EmptyVectorRequestsZeroFillWithoutIngress) {
  class Pipeline : public amdgpu::GlobalMemPipeline {
  public:
    using GlobalMemPipeline::GlobalMemPipeline;
    using GlobalMemPipeline::initiate_access;
  };
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize(true));
  Pipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  int calls = 0;
  pipeline.set_ingress_handler(
      [&](uint32_t, const amdgpu::GpuVmAccess &, std::span<const amdgpu::MemoryIngressSpan> spans) {
        ++calls;
        EXPECT_FALSE(spans.empty());
        return amdgpu::MemoryIngressAdmission{.outcome = amdgpu::VmAccessOutcome::Unavailable,
                                              .permit = {}};
      });
  for (uint64_t mask : {0, 1}) {
    auto load = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    load->is_load = true;
    load->elem_size = sizeof(uint32_t);
    load->num_elems = 4;
    load->wf_size = context.wf->wf_size();
    load->mtype = amdgpu::Mtype::UC;
    load->exec_mask = 1;
    load->lane_mask = mask;
    load->response_data.assign(load->wf_size * 16u, 0xff);
    load->per_lane_addr[0] = 0x300;
    auto &state = *load;
    TestMemoryInstruction inst(std::move(load));
    auto result = pipeline.initiate_access(inst, *context.wf);
    if (mask == 0) {
      EXPECT_EQ(calls, 0);
      EXPECT_EQ(result, amdgpu::VmAccessOutcome::Complete);
      EXPECT_EQ(state.response_data.size(), state.wf_size * 16u);
      for (size_t i = 0; i < state.response_data.size(); ++i) {
        EXPECT_EQ(state.response_data.data()[i], 0u);
      }
    } else {
      EXPECT_EQ(calls, 1);
      EXPECT_EQ(result, amdgpu::VmAccessOutcome::Unavailable);
    }
  }
}

TEST(GpuVmPipeline, GraphicsSampleRoutesOnlyContributingTapsBeforeLoading) {
  constexpr uint64_t first = 0x340, second = 0x680, inactive = 0x900;
  constexpr uint32_t first_value = 0x12345678, second_value = 0xabcdef01;
  class Pipeline : public amdgpu::GlobalMemPipeline {
  public:
    using GlobalMemPipeline::GlobalMemPipeline;
    using GlobalMemPipeline::initiate_access;
  };
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize(legacy));
    context.external->store(first, first_value);
    context.external->store(second, second_value);
    auto sample = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    sample->is_load = true;
    sample->elem_size = sizeof(uint32_t);
    sample->num_elems = 1;
    sample->mtype = amdgpu::Mtype::UC;
    sample->wf_size = context.wf->wf_size();
    sample->exec_mask = sample->lane_mask = 1;
    sample->graphics_sample = std::make_unique<amdgpu::GraphicsSampleAccess>();
    auto &graphics = *sample->graphics_sample;
    graphics.tap_count = 3;
    graphics.taps[0].addresses[0] = first;
    graphics.taps[0].lane_mask = 1;
    graphics.taps[1].addresses[0] = inactive;
    graphics.taps[2].addresses[0] = second;
    graphics.taps[2].lane_mask = 1;
    auto &state = *sample;
    TestMemoryInstruction instruction(std::move(sample));
    Pipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
    bool open = false;
    pipeline.set_local_range_handler(
        [](uint32_t, const amdgpu::GpuVmAccess &, amdgpu::MemoryIngressSpan) {
          ADD_FAILURE() << "A single contiguous grant cannot describe the contributing taps";
          return amdgpu::MemoryIngressAdmission{};
        });
    std::vector<uint64_t> routed, admitted;
    context.external->data_route = [&](uint64_t address, size_t bytes, amdgpu::VmAccessKind kind) {
      EXPECT_EQ(bytes, sizeof(uint32_t));
      EXPECT_EQ(kind, amdgpu::VmAccessKind::Read);
      routed.push_back(address);
      return amdgpu::VmDataRoute::Local;
    };
    pipeline.set_ingress_handler([&](uint32_t, const amdgpu::GpuVmAccess &,
                                     std::span<const amdgpu::MemoryIngressSpan> spans) {
      for (const auto &span : spans) {
        admitted.push_back(span.address);
      }
      return amdgpu::MemoryIngressAdmission{.outcome = open ? amdgpu::VmAccessOutcome::Complete
                                                            : amdgpu::VmAccessOutcome::Unavailable,
                                            .permit = {}};
    });
    if (legacy) {
      EXPECT_EQ(pipeline.initiate_access(instruction, *context.wf),
                amdgpu::VmAccessOutcome::Unavailable);
      EXPECT_TRUE(state.response_data.empty());
      EXPECT_EQ(routed, (std::vector<uint64_t>{first, second}));
      EXPECT_EQ(admitted, routed);
    } else {
      context.external->unavailable_translation_address = second;
      EXPECT_EQ(pipeline.initiate_access(instruction, *context.wf),
                amdgpu::VmAccessOutcome::Unavailable);
      EXPECT_EQ(state.translated.request_index, 1u);
      context.external->unavailable_translation_address.reset();
    }
    open = true;
    EXPECT_EQ(pipeline.initiate_access(instruction, *context.wf),
              amdgpu::VmAccessOutcome::Complete);
    ASSERT_EQ(state.response_data.size(), 3u * state.wf_size * sizeof(uint32_t));
    auto tap = [&](unsigned index) {
      uint32_t value;
      std::memcpy(&value, state.response_data.data() + index * state.wf_size * sizeof(value),
                  sizeof(value));
      return value;
    };
    EXPECT_EQ(tap(0), first_value);
    EXPECT_EQ(tap(1), 0u);
    EXPECT_EQ(tap(2), second_value);
  }
}

TEST(GpuVmPipeline, PairedBvhRequiresAdmissionForBothNodes) {
  class Pipeline : public amdgpu::GlobalMemPipeline {
  public:
    using GlobalMemPipeline::GlobalMemPipeline;
    using GlobalMemPipeline::initiate_access;
  };
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize(/*legacy_cache_compatible=*/true));
  Pipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  auto load = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  load->is_load = true;
  load->elem_size = 64;
  load->num_elems = 4;
  load->wf_size = context.wf->wf_size();
  load->exec_mask = load->lane_mask = 1;
  load->per_lane_addr[0] = 0x300;
  load->bvh = std::make_unique<amdgpu::BvhIntersectionAccess>();
  load->bvh->pair = std::make_unique<amdgpu::BvhPairAccess>();
  auto &pair = *load->bvh->pair;
  pair.inputs.fetch[0] = pair.inputs.fetch[1] = 1;
  pair.second_address[0] = 0x900;
  TestMemoryInstruction inst(std::move(load));
  // The first node's local grant cannot cover the second node.
  pipeline.set_local_range_handler(
      [](uint32_t, const amdgpu::GpuVmAccess &,
         amdgpu::MemoryIngressSpan span) -> std::optional<amdgpu::MemoryIngressAdmission> {
        if (span.address + span.size <= 0x800) {
          return amdgpu::MemoryIngressAdmission{};
        }
        return std::nullopt;
      });
  std::vector<uint64_t> admitted;
  pipeline.set_ingress_handler(
      [&](uint32_t, const amdgpu::GpuVmAccess &, std::span<const amdgpu::MemoryIngressSpan> spans) {
        for (const auto &span : spans) {
          EXPECT_EQ(span.size, 64u);
          admitted.push_back(span.address);
        }
        return amdgpu::MemoryIngressAdmission{.outcome = amdgpu::VmAccessOutcome::Unavailable,
                                              .permit = {}};
      });
  EXPECT_EQ(pipeline.initiate_access(inst, *context.wf), amdgpu::VmAccessOutcome::Unavailable);
  EXPECT_EQ(admitted, (std::vector<uint64_t>{0x300, 0x900}));
}

TEST(GpuVmPipeline, LocalRangePermitReleasedAfterStoreOrBeforeExactIngress) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize(/*legacy_cache_compatible=*/true));
  constexpr uint64_t address = 0x300;
  constexpr uint32_t original = 7, replacement = 11;
  for (bool accepted : {false, true}) {
    context.external->store(address, original);
    int releases = 0, exact_calls = 0;
    amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
    pipeline.set_local_range_handler([&](uint32_t, const amdgpu::GpuVmAccess &,
                                         amdgpu::MemoryIngressSpan span) {
      EXPECT_EQ(span.address, address);
      EXPECT_EQ(span.size, sizeof(uint32_t));
      EXPECT_EQ(span.access, amdgpu::VmAccessKind::Write);
      return amdgpu::MemoryIngressAdmission{
          .outcome =
              accepted ? amdgpu::VmAccessOutcome::Complete : amdgpu::VmAccessOutcome::Unavailable,
          .permit = amdgpu::MemoryIngressPermit([&] {
            ++releases;
            EXPECT_EQ(context.external->load<uint32_t>(address), accepted ? replacement : original);
          })};
    });
    pipeline.set_ingress_handler(
        [&](uint32_t, const amdgpu::GpuVmAccess &, std::span<const amdgpu::MemoryIngressSpan>) {
          ++exact_calls;
          EXPECT_EQ(releases, 1);
          return amdgpu::MemoryIngressAdmission{};
        });

    auto store = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    store->elem_size = sizeof(uint32_t);
    store->num_elems = 1;
    store->is_load = false;
    store->mtype = amdgpu::Mtype::UC;
    store->wf_size = context.wf->wf_size();
    store->exec_mask = store->lane_mask = 1;
    store->per_lane_addr[0] = address;
    store->store_data.resize(store->wf_size * sizeof(uint32_t));
    std::memcpy(store->store_data.data(), &replacement, sizeof(replacement));
    EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(store)), *context.wf),
              amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(releases, 1);
    EXPECT_EQ(exact_calls, accepted ? 0 : 1);
    EXPECT_EQ(context.external->load<uint32_t>(address), replacement);
  }
}

TEST(GpuVmPipeline, LegacyVectorAndAtomicIngressRetryBeforeAnyLocalEffect) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize(/*legacy_cache_compatible=*/true));
  ASSERT_NE(context.wf, nullptr);
  constexpr uint64_t kFirst = 0x300;
  constexpr uint64_t kSecond = 0x380;
  constexpr uint32_t kFirstInitial = 7, kSecondInitial = 9;
  constexpr uint32_t kFirstStore = 31, kSecondStore = 37;
  context.external->store(kFirst, kFirstInitial);
  context.external->store(kSecond, kSecondInitial);
  bool open = false;
  std::vector<amdgpu::MemoryIngressSpan> observed;
  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  pipeline.set_ingress_handler([&](uint32_t process_id, const amdgpu::GpuVmAccess &,
                                   std::span<const amdgpu::MemoryIngressSpan> spans) {
    EXPECT_EQ(process_id, 77u);
    observed.assign(spans.begin(), spans.end());
    return amdgpu::MemoryIngressAdmission{.outcome = open ? amdgpu::VmAccessOutcome::Complete
                                                          : amdgpu::VmAccessOutcome::Unavailable,
                                          .permit = {}};
  });

  auto store = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  store->elem_size = sizeof(uint32_t);
  store->num_elems = 1;
  store->is_load = false;
  store->mtype = amdgpu::Mtype::UC;
  store->wf_size = context.wf->wf_size();
  store->exec_mask = 3;
  store->lane_mask = 3;
  store->per_lane_addr[0] = kFirst;
  store->per_lane_addr[1] = kSecond;
  store->store_data.resize(store->wf_size * sizeof(uint32_t));
  std::memcpy(store->store_data.data(), &kFirstStore, sizeof(kFirstStore));
  std::memcpy(store->store_data.data() + sizeof(uint32_t), &kSecondStore, sizeof(kSecondStore));
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  ASSERT_EQ(observed.size(), 2u);
  EXPECT_EQ(observed[0].address, kFirst);
  EXPECT_EQ(observed[1].address, kSecond);
  EXPECT_EQ(observed[0].access, amdgpu::VmAccessKind::Write);
  EXPECT_EQ(context.external->load<uint32_t>(kFirst), kFirstInitial);
  EXPECT_EQ(context.external->load<uint32_t>(kSecond), kSecondInitial);
  open = true;
  pipeline.tick();
  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(context.external->load<uint32_t>(kFirst), kFirstStore);
  EXPECT_EQ(context.external->load<uint32_t>(kSecond), kSecondStore);

  auto atomic = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  atomic->elem_size = sizeof(uint32_t);
  atomic->num_elems = 1;
  atomic->is_load = true;
  atomic->atomic_op = amdgpu::AtomicOp::ADD;
  atomic->wf_size = context.wf->wf_size();
  atomic->exec_mask = 1;
  atomic->lane_mask = 1;
  atomic->per_lane_addr[0] = kFirst;
  atomic->dst_reg_base = context.wf->vgpr_alloc().base + 8;
  atomic->store_data.resize(atomic->wf_size * sizeof(uint32_t));
  constexpr uint32_t kIncrement = 5;
  std::memcpy(atomic->store_data.data(), &kIncrement, sizeof(kIncrement));
  open = false;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(atomic)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  ASSERT_EQ(observed.size(), 1u);
  EXPECT_EQ(observed[0].address, kFirst);
  EXPECT_EQ(observed[0].access, amdgpu::VmAccessKind::Atomic);
  EXPECT_EQ(context.external->load<uint32_t>(kFirst), kFirstStore);
  open = true;
  pipeline.tick();
  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(context.external->load<uint32_t>(kFirst), kFirstStore + kIncrement);

  // Legacy callers can identify their VM only by process ID. The installed
  // handler must still see the span before that wave reaches a local cache.
  context.wf->set_address_space({});
  auto vmid_only = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  vmid_only->elem_size = sizeof(uint32_t);
  vmid_only->num_elems = 1;
  vmid_only->is_load = false;
  vmid_only->mtype = amdgpu::Mtype::UC;
  vmid_only->wf_size = context.wf->wf_size();
  vmid_only->exec_mask = 1;
  vmid_only->lane_mask = 1;
  vmid_only->per_lane_addr[0] = kSecond;
  vmid_only->store_data.resize(vmid_only->wf_size * sizeof(uint32_t));
  constexpr uint32_t kVmidOnlyStore = 41;
  std::memcpy(vmid_only->store_data.data(), &kVmidOnlyStore, sizeof(kVmidOnlyStore));
  open = false;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(vmid_only)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  ASSERT_EQ(observed.size(), 1u);
  EXPECT_EQ(observed[0].address, kSecond);
  EXPECT_EQ(context.external->load<uint32_t>(kSecond), kSecondStore);
  open = true;
  pipeline.tick();
  EXPECT_EQ(context.external->load<uint32_t>(kSecond), kVmidOnlyStore);
}

TEST(GpuVmPipeline, LegacyPeerAtomicFailsBeforeTheCacheOrOwnerEffect) {
  rocjitsu::test::AsyncVmHarness owner_sim;
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto memory =
      std::make_shared<rocjitsu::test::AsyncVmMemory>(*owner_sim.owner, 0x400, 0x104, 0x108);
  const auto address_space = sim.soc->gpu_vm().register_address_space(77, memory, memory, {}, true);
  ASSERT_TRUE(address_space);
  auto *cu = sim.cu();
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(77);
  wf->set_address_space(address_space);
  wf->set_exec(1);
  constexpr uint32_t kInitial = 7;
  memory->store(0x104, std::as_bytes(std::span(&kInitial, 1)));
  sim.memory->write32(0x104, kInitial);

  auto atomic = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  atomic->elem_size = sizeof(uint32_t);
  atomic->num_elems = 1;
  atomic->is_load = true;
  atomic->atomic_op = amdgpu::AtomicOp::ADD;
  atomic->wf_size = wf->wf_size();
  atomic->exec_mask = 1;
  atomic->lane_mask = 1;
  atomic->per_lane_addr[0] = 0x104;
  atomic->store_data.resize(atomic->wf_size * sizeof(uint32_t));
  constexpr uint32_t kSource = 3;
  std::memcpy(atomic->store_data.data(), &kSource, sizeof(kSource));
  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), cu->l2());
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(atomic)), *wf),
            amdgpu::VmAccessOutcome::Faulted);
  EXPECT_EQ(memory->backing->posts, 0u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  EXPECT_EQ(sim.memory->read32(0x104), kInitial);
}

TEST(GpuVmPipeline, DeferredOperationCannotWriteBackIntoReusedWaveSlot) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kAddress = 0x1f0;
  constexpr uint32_t kExternalValue = 0x12345678u;
  constexpr uint32_t kDestination = 10;
  constexpr uint32_t kSentinel = 0xa5a55a5au;
  context.external->store(kAddress, kExternalValue);
  context.external->unavailable_read_call = 1;

  auto load = std::make_unique<amdgpu::ScalarMemState>();
  load->addr = kAddress;
  load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, kDestination, 1};
  load->num_dwords = 1;
  load->is_load = true;
  amdgpu::ScalarMemPipeline pipeline(&context.cu->l1_scalar());
  const uint64_t old_generation = context.wf->dispatch_generation();
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(load)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);

  context.cu->free_wavefront_resources(*context.wf);
  amdgpu::Wavefront *replacement = context.cu->dispatch_wf(1, 0, kGfx1250ScalarSlots, 32);
  ASSERT_EQ(replacement, context.wf);
  ASSERT_NE(replacement->dispatch_generation(), old_generation);
  replacement->set_process_id(77);
  replacement->set_address_space(context.address_space);
  context.cu->write_sgpr(replacement->sgpr_alloc().base + kDestination, kSentinel);

  pipeline.tick();

  EXPECT_TRUE(pipeline.empty());
  EXPECT_EQ(context.cu->read_sgpr_storage(replacement->sgpr_alloc().base + kDestination),
            kSentinel);
  EXPECT_TRUE(replacement->wait_counters().empty());
  EXPECT_EQ(replacement->state(), amdgpu::WfState::RUNNING);
}

TEST(GpuVmPipeline, UnreadyGartRemainsOnTranslatedPathUntilPublication) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto external = std::make_shared<TestExternalAddressSpace>();
  amdgpu::ComputeUnitCore *cu = sim.cu();
  const amdgpu::AddressSpaceHandle address_space =
      sim.soc->gpu_vm().initialize_gart_address_space();
  ASSERT_TRUE(address_space);
  const auto initial_info = sim.soc->gpu_vm().lookup(address_space);
  ASSERT_TRUE(initial_info);
  EXPECT_FALSE(initial_info->legacy_cache_compatible);
  EXPECT_FALSE(initial_info->ready);
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  amdgpu::Wavefront *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_address_space(address_space);

  constexpr uint64_t kPageTable = 0x1000;
  constexpr uint64_t kAperture = 0x10000;
  constexpr uint64_t kPhysicalPage = 0x9000;
  constexpr uint64_t kValidSystemPte =
      (uint64_t{1} << 0) | (uint64_t{1} << 1) | (uint64_t{1} << 5) | (uint64_t{1} << 63);
  constexpr uint32_t kExternalValue = 0x12345678u;
  constexpr uint32_t kLegacyValue = 0xdeadbeefu;
  constexpr uint32_t kSentinel = 0xa5a55a5au;
  constexpr uint32_t kDestination = 12;
  sim.memory->write32(kAperture, kLegacyValue);
  cu->write_sgpr(wf->sgpr_alloc().base + kDestination, kSentinel);

  auto load = std::make_unique<amdgpu::ScalarMemState>();
  load->addr = kAperture;
  load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, kDestination, 1};
  load->num_dwords = 1;
  load->is_load = true;
  amdgpu::ScalarMemPipeline pipeline(&cu->l1_scalar());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(load)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + kDestination), kSentinel);
  EXPECT_EQ(external->read_calls, 0u);

  external->store(kPageTable, kPhysicalPage | kValidSystemPte);
  external->store(kPhysicalPage, kExternalValue);
  ASSERT_TRUE(sim.soc->gpu_vm().publish_gart({.page_table_base = kPageTable,
                                              .aperture_start = kAperture,
                                              .aperture_end = kAperture + 0xfff},
                                             external));
  pipeline.tick();

  EXPECT_EQ(wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(wf->wait_counters().empty());
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + kDestination), kExternalValue);
  EXPECT_EQ(sim.memory->read32(kAperture), kLegacyValue);
}

TEST(GpuVmPipeline, TranslatedVectorLoadAndStoreCoalesceInExternalBacking) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kAddress = 0x200;
  constexpr uint32_t kDestination = 8;
  constexpr std::array<uint32_t, 4> kLoaded = {0x10111213u, 0x20212223u, 0x30313233u, 0x40414243u};
  constexpr std::array<uint32_t, 4> kStored = {0xa1a2a3a4u, 0xb1b2b3b4u, 0xc1c2c3c4u, 0xd1d2d3d4u};
  for (uint32_t index = 0; index < kLoaded.size(); ++index) {
    context.external->store(kAddress + index * sizeof(uint32_t), kLoaded[index]);
  }

  auto load = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  load->elem_size = sizeof(uint32_t);
  load->num_elems = 2;
  load->is_load = true;
  load->wf_size = context.wf->wf_size();
  load->exec_mask = 0x3;
  load->lane_mask = 0x3;
  load->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
  load->per_lane_addr[0] = kAddress;
  load->per_lane_addr[1] = kAddress + 2 * sizeof(uint32_t);
  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(load)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);

  for (uint32_t lane = 0; lane < 2; ++lane) {
    for (uint32_t element = 0; element < 2; ++element) {
      EXPECT_EQ(context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination + element, lane),
                kLoaded[lane * 2 + element]);
    }
  }
  EXPECT_EQ(context.external->read_calls, 1u);
  EXPECT_EQ(context.external->last_read.address, kAddress);
  EXPECT_EQ(context.external->last_read.size, sizeof(kLoaded));

  auto store = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  store->elem_size = sizeof(uint32_t);
  store->num_elems = 2;
  store->is_load = false;
  store->wf_size = context.wf->wf_size();
  store->exec_mask = 0x3;
  store->lane_mask = 0x3;
  store->per_lane_addr[0] = kAddress;
  store->per_lane_addr[1] = kAddress + 2 * sizeof(uint32_t);
  store->store_data.resize(context.wf->wf_size() * 2 * sizeof(uint32_t));
  std::memcpy(store->store_data.data(), kStored.data(), sizeof(kStored));
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);

  for (uint32_t index = 0; index < kStored.size(); ++index) {
    EXPECT_EQ(context.external->load<uint32_t>(kAddress + index * sizeof(uint32_t)),
              kStored[index]);
  }
  EXPECT_EQ(context.external->write_calls, 1u);
  EXPECT_EQ(context.external->last_write.address, kAddress);
  EXPECT_EQ(context.external->last_write.size, sizeof(kStored));
}

// Synthetic sampled requests use the translated-memory fixture to isolate retry
// semantics from ISA encoding. image_access_test.cpp covers decoded sampler setup.
TEST(GpuVmPipeline, FilteredImageRetryRetainsTexelsAndOneSampleCounter) {
  for (bool replace_root : {false, true}) {
    SCOPED_TRACE(replace_root);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    auto &wf = *context.wf;
    const auto destination = wf.vgpr_alloc().base + 8;
    constexpr uint32_t sentinel = 0xdeadbeef;
    for (uint32_t lane : {0u, 1u}) {
      context.cu->write_vgpr(destination, lane, sentinel);
    }
    auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    state->elem_size = 4;
    state->num_elems = 1;
    state->is_load = true;
    state->wf_size = wf.wf_size();
    state->exec_mask = state->lane_mask = 1;
    state->dst_reg_base = destination;
    state->wait_counter_type = amdgpu::WaitCounterType::SAMPLECNT;
    state->buffer_components = 1;
    state->decoded_buffer_format = {{32, 0, 0, 0}, amdgpu::BufferNumberFormat::Float};
    state->buffer_selectors = 4;
    state->image_sample = std::make_unique<amdgpu::ImageSampleAccess>();
    state->image_sample->taps.resize(4);
    for (uint32_t i = 0; i < 4; ++i) {
      const uint64_t address = 0x100 + i * 0x40;
      context.external->store(address, std::bit_cast<uint32_t>(float(2 + 2 * i)));
      auto &tap = state->image_sample->taps[i];
      tap.addresses[0] = address;
      tap.lane_mask = 1;
      tap.weights[0] = 0.25f;
    }
    context.external->unavailable_read_call = 3;
    amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
    ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), wf),
              amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(wf.state(), amdgpu::WfState::VM_RETRY);
    EXPECT_EQ(wf.wait_counters().samplecnt, 1);
    EXPECT_EQ(wf.wait_counters().vmcnt, 0);
    EXPECT_EQ(context.cu->read_vgpr(destination, 0), sentinel);
    // A completed texel must stay captured even if backing bytes change on retry.
    context.external->store(0x100, std::bit_cast<uint32_t>(1000.0f));
    auto replacement = std::make_shared<TestExternalAddressSpace>();
    for (uint32_t i = 0; i < 4; ++i) {
      replacement->store(0x100 + i * 0x40, std::bit_cast<uint32_t>(2000.0f));
    }
    if (replace_root) {
      ASSERT_TRUE(context.sim.soc->gpu_vm().replace_translated(context.address_space, replacement,
                                                               replacement));
    }
    unsigned faults = 0;
    pipeline.set_fault_handler([&](auto &, auto, auto) { ++faults; });
    pipeline.tick();
    EXPECT_EQ(replacement->read_calls, 0u);
    EXPECT_EQ(wf.state(), amdgpu::WfState::RUNNING);
    EXPECT_TRUE(wf.wait_counters().empty());
    if (replace_root) {
      // A revoked snapshot must fault without publishing a partial filtered value
      // or silently mixing texels from the replacement address-space generation.
      EXPECT_EQ(faults, 1u);
      EXPECT_EQ(context.cu->read_vgpr(destination, 0), sentinel);
      EXPECT_EQ(context.cu->read_vgpr(destination, 1), sentinel);
      EXPECT_EQ(context.external->read_history.size(), 3u);
      continue;
    }
    EXPECT_EQ(faults, 0u);
    EXPECT_EQ(context.cu->read_vgpr(destination, 0), std::bit_cast<uint32_t>(5.0f));
    EXPECT_EQ(context.cu->read_vgpr(destination, 1), sentinel);
    ASSERT_EQ(context.external->read_history.size(), 5u);
    EXPECT_EQ(context.external->read_history[0].address, 0x100u);
    EXPECT_EQ(context.external->read_history[1].address, 0x140u);
    EXPECT_EQ(context.external->read_history[2].address, 0x180u);
    EXPECT_EQ(context.external->read_history[3].address, 0x180u);
    EXPECT_EQ(context.external->read_history[4].address, 0x1c0u);
  }
}

TEST(GpuVmPipeline, TransactionPolicyPreservesBatchingAndSplitRetryProgress) {
  using Policy = amdgpu::MemoryTransactionPolicy;
  for (auto policy : {Policy{}, Policy::unqualified_64()}) {
    for (auto [elements, lanes, offset] :
         {std::array<uint32_t, 3>{4, 8, 16}, {4, 16, 16}, {3, 16, 0}, {4, 8, 4}}) {
      const uint32_t width = elements * sizeof(uint32_t);
      const uint32_t bytes = lanes * width;
      for (bool reverse : {false, true}) {
        for (bool is_load : {false, true}) {
          SCOPED_TRACE(std::format("granule={} bytes={} reverse={} load={}", policy.bytes(), bytes,
                                   reverse, is_load));
          TranslatedPipelineContext context;
          ASSERT_NO_FATAL_FAILURE(context.initialize());
          EXPECT_EQ(context.cu->l1_vector().transaction_policy().bytes(), 128u);
          EXPECT_EQ(context.sim.soc->memory()->transaction_policy().bytes(), 128u);
          // Offset the record to cover partial first/last transactions too.
          const uint64_t address = 0x200 + offset;
          constexpr uint32_t kDestination = 8;
          std::vector<uint32_t> values(bytes / sizeof(uint32_t));
          for (uint32_t i = 0; i < values.size(); ++i) {
            values[i] = 0x12340000 + i;
            context.external->store(address + i * sizeof(uint32_t), is_load ? values[i] : 0u);
          }
          auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
          state->elem_size = sizeof(uint32_t);
          state->num_elems = elements;
          state->is_load = is_load;
          state->wf_size = context.wf->wf_size();
          state->exec_mask = (uint64_t{1} << lanes) - 1;
          state->lane_mask = state->exec_mask;
          state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
          state->store_data.resize(state->wf_size * width);
          for (uint32_t lane = 0; lane < lanes; ++lane) {
            const uint32_t index = reverse ? lanes - 1 - lane : lane;
            state->per_lane_addr[lane] = address + index * width;
            if (!is_load) {
              std::memcpy(state->store_data.data() + lane * width, values.data() + index * elements,
                          width);
            }
          }
          if (is_load) {
            context.external->unavailable_read_call = 2;
          } else {
            context.external->unavailable_write_call = 2;
          }
          amdgpu::L1VectorCache l1(context.cu->l2(), policy);
          amdgpu::GlobalMemPipeline pipeline(&l1, context.cu->l2());
          ASSERT_EQ(
              pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
              amdgpu::VmAccessOutcome::Complete);
          const bool split_requests = reverse || policy.bytes() < Policy{}.bytes();
          EXPECT_EQ(context.wf->state(),
                    split_requests ? amdgpu::WfState::VM_RETRY : amdgpu::WfState::RUNNING);
          // Reordered runs visit the transaction containing the first active
          // lane first. Change a completed word to detect accidental replay.
          const uint64_t first_address =
              reverse
                  ? std::max(address, (address + bytes - width) / policy.bytes() * policy.bytes())
                  : address;
          if (split_requests) {
            context.external->store(first_address, uint32_t{0xabcdef01});
            pipeline.tick();
          }
          ASSERT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
          if (is_load) {
            for (uint32_t lane = 0; lane < lanes; ++lane) {
              const uint32_t index = reverse ? lanes - 1 - lane : lane;
              for (uint32_t word = 0; word < elements; ++word) {
                EXPECT_EQ(context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination + word,
                                                lane),
                          values[index * elements + word]);
              }
            }
          } else {
            for (uint32_t i = 0; i < values.size(); ++i) {
              EXPECT_EQ(context.external->load<uint32_t>(address + i * sizeof(uint32_t)),
                        split_requests && address + i * sizeof(uint32_t) == first_address
                            ? 0xabcdef01
                            : values[i]);
            }
          }
          const auto &history =
              is_load ? context.external->read_history : context.external->write_history;
          if (!split_requests) {
            ASSERT_EQ(history.size(), 1u);
            EXPECT_EQ(history.front().address, address);
            EXPECT_EQ(history.front().size, bytes);
            continue;
          }
          const uint32_t first = std::min<uint64_t>(
              address + bytes - first_address, policy.bytes() - first_address % policy.bytes());
          ASSERT_EQ(history.size(),
                    (address % policy.bytes() + bytes + policy.bytes() - 1) / policy.bytes() + 1);
          EXPECT_EQ(history.front().address, first_address);
          EXPECT_EQ(history.front().size, first);
          EXPECT_EQ(history[2].address, history[1].address);
          for (const auto &request : history) {
            EXPECT_LE(request.size, policy.bytes());
            EXPECT_EQ(request.address / policy.bytes(),
                      (request.address + request.size - 1) / policy.bytes());
          }
        }
      }
    }
  }
}

TEST(GpuVmPipeline, PermutedTranslatedVectorTransfersPreserveSnapshotsAndRetryProgress) {
  for (uint32_t num_lanes : {4u, 8u}) {
    for (bool is_load : {true, false}) {
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize());
      constexpr uint64_t kAddress = 0x200;
      constexpr uint32_t kDestination = 8;
      constexpr uint32_t kElements = 4;
      std::vector<uint32_t> values(num_lanes * kElements);
      for (uint32_t i = 0; i < values.size(); ++i) {
        values[i] = 0x12340000 + i;
        context.external->store(kAddress + i * sizeof(uint32_t), is_load ? values[i] : 0u);
      }
      auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
      state->elem_size = sizeof(uint32_t);
      state->num_elems = kElements;
      state->is_load = is_load;
      state->wf_size = context.wf->wf_size();
      state->exec_mask = (1u << num_lanes) - 1;
      state->lane_mask = state->exec_mask;
      state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
      state->store_data.resize(state->wf_size * kElements * sizeof(uint32_t));
      for (uint32_t lane = 0; lane < num_lanes; ++lane) {
        state->per_lane_addr[lane] =
            kAddress + (num_lanes - 1 - lane) * kElements * sizeof(uint32_t);
        if (!is_load) {
          std::memcpy(state->store_data.data() + lane * kElements * sizeof(uint32_t),
                      values.data() + (num_lanes - 1 - lane) * kElements,
                      kElements * sizeof(uint32_t));
        }
      }
      const uint32_t half_bytes = values.size() * sizeof(uint32_t) / 2;
      // Retry halfway through a reordered transaction. The first half must
      // not be reloaded or republished when the second translation span resumes.
      context.external->translation_granule = half_bytes;
      if (is_load) {
        context.external->unavailable_read_call = 2;
      } else {
        context.external->unavailable_write_call = 2;
      }
      amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
      ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
                amdgpu::VmAccessOutcome::Complete);
      ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
      // Change the completed span externally to detect replay on either path.
      context.external->store(kAddress, uint32_t{0xabcdef01});
      pipeline.tick();
      ASSERT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
      if (is_load) {
        for (uint32_t lane = 0; lane < num_lanes; ++lane) {
          for (uint32_t elem = 0; elem < kElements; ++elem) {
            EXPECT_EQ(
                context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination + elem, lane),
                values[(num_lanes - 1 - lane) * kElements + elem]);
          }
        }
      } else {
        for (uint32_t i = 0; i < values.size(); ++i) {
          EXPECT_EQ(context.external->load<uint32_t>(kAddress + i * sizeof(uint32_t)),
                    i == 0 ? 0xabcdef01 : values[i]);
        }
      }
      const auto &history =
          is_load ? context.external->read_history : context.external->write_history;
      ASSERT_EQ(history.size(), 3u);
      EXPECT_EQ(history[0].address, kAddress);
      EXPECT_EQ(history[1].address, kAddress + half_bytes);
      EXPECT_EQ(history[2].address, kAddress + half_bytes);
      for (const auto &request : history) {
        EXPECT_EQ(request.size, half_bytes);
      }
    }
  }
}

TEST(GpuVmPipeline, PermutedTranslatedLanesUseOnePhysicalRequest) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  constexpr uint64_t kAddress = 0x200;
  constexpr uint32_t kDestination = 8;
  for (uint32_t lane = 0; lane < 32; ++lane) {
    context.external->store(kAddress + lane * sizeof(uint32_t), 0x1000u + lane);
  }
  auto load = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  load->elem_size = sizeof(uint32_t);
  load->num_elems = 1;
  load->is_load = true;
  load->wf_size = context.wf->wf_size();
  load->exec_mask = 0xffffffff;
  load->lane_mask = 0xffffffff;
  load->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
  for (uint32_t lane = 0; lane < 32; ++lane) {
    load->per_lane_addr[lane] = kAddress + (lane ^ 1) * sizeof(uint32_t);
  }
  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  ASSERT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(load)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(context.external->read_calls, 1u);
  EXPECT_EQ(context.external->last_read.address, kAddress);
  EXPECT_EQ(context.external->last_read.size, 32 * sizeof(uint32_t));
  for (uint32_t lane = 0; lane < 32; ++lane) {
    EXPECT_EQ(context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination, lane),
              0x1000u + (lane ^ 1));
  }
}

TEST(GpuVmPipeline, ReorderedTranslatedTransactionsRespectBoundariesAndOverlaps) {
  constexpr uint32_t kDestination = 8;
  for (const auto &addresses : {std::array<uint64_t, 4>{0x284, 0x280, 0x27c, 0x278},
                                std::array<uint64_t, 4>{0x240, 0x240, 0x244, 0x248}}) {
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    std::array<uint32_t, 4> values{1, 2, 3, 4};
    amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
    for (bool is_load : {false, true}) {
      auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
      state->elem_size = sizeof(uint32_t);
      state->num_elems = 1;
      state->is_load = is_load;
      state->wf_size = context.wf->wf_size();
      state->exec_mask = 0xf;
      state->lane_mask = 0xf;
      state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
      state->store_data.resize(state->wf_size * sizeof(uint32_t));
      std::memcpy(state->store_data.data(), values.data(), sizeof(values));
      std::ranges::copy(addresses, state->per_lane_addr.begin());
      ASSERT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(state)), *context.wf),
                amdgpu::VmAccessOutcome::Complete);
    }
    for (uint32_t lane = 0; lane < addresses.size(); ++lane) {
      const uint32_t expected = addresses[0] == addresses[1] && lane == 0 ? 2 : values[lane];
      EXPECT_EQ(context.external->load<uint32_t>(addresses[lane]), expected);
      EXPECT_EQ(context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination, lane),
                expected);
    }
    EXPECT_EQ(context.external->write_calls, 2u);
    EXPECT_EQ(context.external->read_calls, 2u);
    if (addresses[0] != addresses[1]) {
      EXPECT_EQ(context.external->write_history[0].address, 0x280u);
      EXPECT_EQ(context.external->write_history[1].address, 0x278u);
      EXPECT_EQ(context.external->write_history[0].size, 2 * sizeof(uint32_t));
      EXPECT_EQ(context.external->write_history[1].size, 2 * sizeof(uint32_t));
    }
  }
}

TEST(GpuVmPipeline, OverlapBeforePermutedRecordPreservesRequestOrderAcrossRetry) {
  constexpr uint64_t kDuplicate = 0x240;
  constexpr uint64_t kRecord = 0x300;
  constexpr uint32_t kDestination = 8;
  constexpr uint32_t kChanged = 0xabcdef01;
  const std::array<uint64_t, 5> addresses{kDuplicate, kDuplicate, kRecord + 8, kRecord,
                                          kRecord + 4};
  const std::array<uint32_t, 5> stored{10, 20, 30, 40, 50};
  for (bool is_load : {false, true}) {
    SCOPED_TRACE(is_load);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    context.external->store(kDuplicate, uint32_t{101});
    for (uint32_t word = 0; word < 3; ++word) {
      context.external->store(kRecord + word * sizeof(uint32_t), 102u + word);
    }
    auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    state->elem_size = sizeof(uint32_t);
    state->num_elems = 1;
    state->is_load = is_load;
    state->wf_size = context.wf->wf_size();
    state->exec_mask = 0x1f;
    state->lane_mask = state->exec_mask;
    state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
    std::ranges::copy(addresses, state->per_lane_addr.begin());
    state->store_data.resize(state->wf_size * sizeof(uint32_t));
    std::memcpy(state->store_data.data(), stored.data(), sizeof(stored));
    if (is_load) {
      context.external->unavailable_read_call = 2;
    } else {
      context.external->unavailable_write_call = 2;
    }
    amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
    ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
              amdgpu::VmAccessOutcome::Complete);
    ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
    context.external->store(kDuplicate, kChanged);
    pipeline.tick();
    ASSERT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
    EXPECT_TRUE(context.wf->wait_counters().empty());
    if (is_load) {
      const std::array<uint32_t, 5> expected{101, kChanged, 104, 102, 103};
      for (uint32_t lane = 0; lane < expected.size(); ++lane) {
        EXPECT_EQ(context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination, lane),
                  expected[lane]);
      }
    } else {
      EXPECT_EQ(context.external->load<uint32_t>(kDuplicate), stored[1]);
      EXPECT_EQ(context.external->load<uint32_t>(kRecord), stored[3]);
      EXPECT_EQ(context.external->load<uint32_t>(kRecord + 4), stored[4]);
      EXPECT_EQ(context.external->load<uint32_t>(kRecord + 8), stored[2]);
    }
    // The duplicate operand selects original lane order for the instruction,
    // including the later independent record. Only the refused request repeats.
    const auto &history =
        is_load ? context.external->read_history : context.external->write_history;
    const std::array<uint64_t, 5> expected_addresses{kDuplicate, kDuplicate, kDuplicate,
                                                     kRecord + 8, kRecord};
    ASSERT_EQ(history.size(), expected_addresses.size());
    for (size_t request = 0; request < history.size(); ++request) {
      EXPECT_EQ(history[request].address, expected_addresses[request]);
      EXPECT_EQ(history[request].size, request == 4 ? 2 * sizeof(uint32_t) : sizeof(uint32_t));
    }
  }
}

TEST(GpuVmPipeline, ClippedReorderedRetryPreservesGapsAndCompletedBytes) {
  constexpr uint64_t kAddress = 0x200;
  constexpr uint32_t kDestination = 8;
  constexpr uint32_t kSentinel = 0xcccccccc;
  const std::array<uint32_t, 6> kSource{10, 11, 20, 21, 30, 31};
  const std::array<uint32_t, 8> kExpected{20, 21, 10, 11, kSentinel, kSentinel, 30, kSentinel};
  for (bool load : {false, true}) {
    for (uint32_t retry_call : {2u, 4u}) {
      SCOPED_TRACE(load);
      SCOPED_TRACE(retry_call);
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize());
      for (unsigned i = 0; i < kExpected.size(); ++i) {
        context.external->store(kAddress + i * sizeof(uint32_t), load ? kExpected[i] : kSentinel);
      }
      auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
      state->elem_size = sizeof(uint32_t);
      state->num_elems = 2;
      state->is_load = load;
      state->wf_size = context.wf->wf_size();
      state->exec_mask = 7;
      state->lane_mask = 7;
      state->element_lane_masks.assign(2, 7);
      state->element_lane_masks[1] = 3;
      state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
      state->per_lane_addr[0] = kAddress + 8;
      state->per_lane_addr[1] = kAddress;
      state->per_lane_addr[2] = kAddress + 24;
      state->store_data.resize(state->wf_size * 2 * sizeof(uint32_t));
      std::memcpy(state->store_data.data(), kSource.data(), sizeof(kSource));
      context.external->translation_granule = 6;
      if (load) {
        context.external->unavailable_read_call = retry_call;
      } else {
        context.external->unavailable_write_call = retry_call;
      }
      amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
      ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
                amdgpu::VmAccessOutcome::Complete);
      ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
      context.external->store(kAddress, uint32_t{0xabcdef01});
      pipeline.tick();
      ASSERT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
      ASSERT_TRUE(context.wf->wait_counters().empty());
      for (unsigned i = 0; i < kExpected.size(); ++i) {
        EXPECT_EQ(context.external->load<uint32_t>(kAddress + i * sizeof(uint32_t)),
                  i == 0 ? 0xabcdef01 : kExpected[i]);
      }
      if (load) {
        for (unsigned lane = 0; lane < 3; ++lane) {
          for (unsigned element = 0; element < 2; ++element) {
            EXPECT_EQ(
                context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination + element, lane),
                lane == 2 && element == 1 ? 0 : kSource[lane * 2 + element]);
          }
        }
      }
      const auto &history = load ? context.external->read_history : context.external->write_history;
      unsigned prefix_calls = 0;
      for (const auto &request : history) {
        prefix_calls += request.address == kAddress;
        EXPECT_TRUE(
            (request.address >= kAddress && request.address + request.size <= kAddress + 16) ||
            (request.address >= kAddress + 24 && request.address + request.size <= kAddress + 28));
      }
      EXPECT_EQ(prefix_calls, 1u);
    }
  }
}

TEST(GpuVmPipeline, TranslatedVectorStoreRetrySkipsCompletedRequests) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kFirstAddress = 0x240;
  constexpr uint64_t kSecondAddress = 0x340;
  constexpr std::array<uint32_t, 2> kStored = {0x10203040u, 0x50607080u};
  context.external->unavailable_write_call = 2;

  auto store = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  store->elem_size = sizeof(uint32_t);
  store->num_elems = 1;
  store->is_load = false;
  store->wf_size = context.wf->wf_size();
  store->exec_mask = 0x3;
  store->lane_mask = 0x3;
  store->per_lane_addr[0] = kFirstAddress;
  store->per_lane_addr[1] = kSecondAddress;
  store->store_data.resize(context.wf->wf_size() * sizeof(uint32_t));
  std::memcpy(store->store_data.data(), kStored.data(), sizeof(kStored));

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(store)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(context.external->load<uint32_t>(kFirstAddress), kStored[0]);
  EXPECT_EQ(context.external->load<uint32_t>(kSecondAddress), 0u);

  const auto saved_pc = context.wf->pc;
  EXPECT_FALSE(pipeline.rewind_unavailable_load(*context.wf));
  EXPECT_EQ(context.wf->pc, saved_pc);
  EXPECT_FALSE(context.wf->wait_counters().empty());
  pipeline.tick();

  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.external->load<uint32_t>(kFirstAddress), kStored[0]);
  EXPECT_EQ(context.external->load<uint32_t>(kSecondAddress), kStored[1]);
  ASSERT_EQ(context.external->write_history.size(), 3u);
  EXPECT_EQ(context.external->write_history[0].address, kFirstAddress);
  EXPECT_EQ(context.external->write_history[1].address, kSecondAddress);
  EXPECT_EQ(context.external->write_history[2].address, kSecondAddress);
}

TEST(GpuVmPipeline, TranslatedAtomicsUseStrongBackingOperationsForBothWidths) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  struct AtomicCase {
    amdgpu::AtomicOp operation;
    uint32_t width;
    uint64_t address;
    uint64_t initial;
    uint64_t source;
    uint64_t compare;
    uint64_t expected;
    bool source_nan_first = false;
  };
  constexpr std::array<AtomicCase, 8> kCases = {{
      {amdgpu::AtomicOp::ADD, 4, 0x300, 7, 5, 0, 12},
      {amdgpu::AtomicOp::ADD, 8, 0x308, 0x1'0000'0000ULL, 9, 0, 0x1'0000'0009ULL},
      {amdgpu::AtomicOp::CMPSWAP, 4, 0x310, 0x11223344, 0xaabbccdd, 0x11223344, 0xaabbccdd},
      {amdgpu::AtomicOp::CMPSWAP, 8, 0x318, 0x1122334455667788ULL, 0xaabbccddeeff0011ULL,
       0x1122334455667788ULL, 0xaabbccddeeff0011ULL},
      {amdgpu::AtomicOp::PK_ADD_F16, 4, 0x320, 0x3c004000, 0x42004400, 0, 0x44004600},
      {amdgpu::AtomicOp::PK_ADD_BF16, 4, 0x324, 0x3f804000, 0x40404080, 0, 0x408040c0},
      {amdgpu::AtomicOp::FADD, 4, 0x328, 0x7f800002, 0xff800004, 0, 0x7fc00002},
      {amdgpu::AtomicOp::FADD, 4, 0x32c, 0x7f800002, 0xff800004, 0, 0xffc00004, true},
  }};

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  for (uint32_t index = 0; index < kCases.size(); ++index) {
    const AtomicCase &test = kCases[index];
    if (test.width == sizeof(uint32_t)) {
      context.external->store(test.address, static_cast<uint32_t>(test.initial));
    } else {
      context.external->store(test.address, test.initial);
    }

    auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    state->elem_size = test.width;
    state->num_elems = 1;
    state->is_load = true;
    state->atomic_op = test.operation;
    state->atomic_source_nan_first = test.source_nan_first;
    state->wf_size = context.wf->wf_size();
    state->exec_mask = 1;
    state->lane_mask = 1;
    state->dst_reg_base = context.wf->vgpr_alloc().base + 12 + index * 2;
    state->per_lane_addr[0] = test.address;
    const uint32_t source_stride =
        test.operation == amdgpu::AtomicOp::CMPSWAP ? test.width * 2 : test.width;
    state->store_data.resize(context.wf->wf_size() * source_stride);
    std::memcpy(state->store_data.data(), &test.source, test.width);
    if (test.operation == amdgpu::AtomicOp::CMPSWAP) {
      std::memcpy(state->store_data.data() + test.width, &test.compare, test.width);
    }

    EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(state)), *context.wf),
              amdgpu::VmAccessOutcome::Complete);
    if (test.width == sizeof(uint32_t)) {
      EXPECT_EQ(context.external->load<uint32_t>(test.address),
                static_cast<uint32_t>(test.expected));
      EXPECT_EQ(context.cu->read_vgpr(context.wf->vgpr_alloc().base + 12 + index * 2, 0),
                static_cast<uint32_t>(test.initial));
    } else {
      EXPECT_EQ(context.external->load<uint64_t>(test.address), test.expected);
      const uint64_t returned =
          context.cu->read_vgpr(context.wf->vgpr_alloc().base + 12 + index * 2, 0) |
          (static_cast<uint64_t>(
               context.cu->read_vgpr(context.wf->vgpr_alloc().base + 13 + index * 2, 0))
           << 32);
      EXPECT_EQ(returned, test.initial);
    }
  }

  EXPECT_EQ(context.external->read_calls, 0u);
  EXPECT_EQ(context.external->write_calls, 0u);
  EXPECT_EQ(context.external->atomic_load_calls, kCases.size());
  EXPECT_EQ(context.external->compare_exchange_calls, kCases.size());
}

// Synthetic requests exercise both backends on a CDNA5 fixture, which has no decoded
// FCMPSWAP instruction. Expected bits come from gfx1100 global F32 and gfx1010/gfx1030/gfx1100
// LDS F32/F64 captures; this is pipeline coverage, not a hardware capture of cache F64 atomics.
template <typename Float, typename Bits>
void check_float_compare_swap(bool legacy_cache_compatible, bool flush_denormals) {
  SCOPED_TRACE(testing::Message() << "legacy_cache_compatible=" << legacy_cache_compatible
                                  << " width=" << sizeof(Bits) << " flush=" << flush_denormals);
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize(legacy_cache_compatible));
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  auto &wf = *context.wf;
  constexpr uint32_t lanes = 7;
  wf.set_exec((1u << lanes) - 1);
  const Bits nan = std::bit_cast<Bits>(std::numeric_limits<Float>::quiet_NaN());
  const Bits denorm = std::bit_cast<Bits>(std::numeric_limits<Float>::denorm_min());
  const auto bits = [](Float value) { return std::bit_cast<Bits>(value); };
  // Equal, unequal, signed zeros that compare equal, and NaNs that never do.
  // Flushing makes a denormal equal +0 but never changes the bits written or
  // kept: a mismatch leaves memory alone and a denormal source is stored as is.
  const std::array<Bits, lanes> initial = {bits(1.0), bits(1.0), bits(-0.0), nan,
                                           denorm,    denorm,    bits(1.0)};
  const std::array<Bits, lanes> source = {bits(2.0), bits(2.0), bits(4.0), bits(5.0),
                                          bits(6.0), bits(8.0), denorm};
  const std::array<Bits, lanes> compare = {bits(1.0), bits(3.0), bits(0.0), nan,
                                           bits(0.0), bits(3.0), bits(1.0)};
  const std::array<Bits, lanes> expected = {
      bits(2.0), bits(1.0), bits(4.0), nan, flush_denormals ? bits(6.0) : denorm, denorm, denorm};
  const auto address = [](uint32_t lane) { return uint64_t{0x100} + lane * 0x40; };
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    context.external->store(address(lane), initial[lane]);
  }

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = sizeof(Bits);
  state->num_elems = 1;
  state->is_load = true;
  state->atomic_op = amdgpu::AtomicOp::FCMPSWAP;
  state->atomic_denorm_mode = flush_denormals ? 0 : 3;
  state->wf_size = wf.wf_size();
  state->exec_mask = state->lane_mask = (1u << lanes) - 1;
  state->dst_reg_base = wf.vgpr_alloc().base + 4;
  state->store_data.resize(wf.wf_size() * 2 * sizeof(Bits));
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    state->per_lane_addr[lane] = address(lane);
    std::memcpy(&state->store_data[lane * 2 * sizeof(Bits)], &source[lane], sizeof(Bits));
    std::memcpy(&state->store_data[(lane * 2 + 1) * sizeof(Bits)], &compare[lane], sizeof(Bits));
  }

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(wf.state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(wf.wait_counters().empty());
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    SCOPED_TRACE(lane);
    EXPECT_EQ(context.external->load<Bits>(address(lane)), expected[lane]);
    uint64_t returned = context.cu->read_vgpr(wf.vgpr_alloc().base + 4, lane);
    if constexpr (sizeof(Bits) == 8) {
      returned |= uint64_t{context.cu->read_vgpr(wf.vgpr_alloc().base + 5, lane)} << 32;
    }
    EXPECT_EQ(returned, initial[lane]);
  }
}

TEST(GpuVmPipeline, FloatCompareSwapMatchesAcrossBackends) {
  for (bool legacy_cache_compatible : {false, true}) {
    for (bool flush : {false, true}) {
      check_float_compare_swap<float, uint32_t>(legacy_cache_compatible, flush);
      check_float_compare_swap<double, uint64_t>(legacy_cache_compatible, flush);
    }
  }
}

TEST(GpuVmPipeline, UnavailableAtomicDoesNotCompleteArchitecturalState) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kAddress = 0x400;
  constexpr uint32_t kInitial = 10;
  constexpr uint32_t kSource = 7;
  constexpr uint32_t kDestination = 24;
  constexpr uint32_t kSentinel = 0xfeedface;
  context.external->store(kAddress, kInitial);
  context.external->next_atomic_load_outcome = amdgpu::VmAccessOutcome::Unavailable;
  context.cu->write_vgpr(context.wf->vgpr_alloc().base + kDestination, 0, kSentinel);

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = sizeof(uint32_t);
  state->num_elems = 1;
  state->is_load = true;
  state->atomic_op = amdgpu::AtomicOp::ADD;
  state->wf_size = context.wf->wf_size();
  state->exec_mask = 1;
  state->lane_mask = 1;
  state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
  state->per_lane_addr[0] = kAddress;
  state->store_data.resize(context.wf->wf_size() * sizeof(uint32_t));
  std::memcpy(state->store_data.data(), &kSource, sizeof(kSource));

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(state)), *context.wf),
            amdgpu::VmAccessOutcome::Unavailable);
  EXPECT_EQ(context.external->load<uint32_t>(kAddress), kInitial);
  EXPECT_EQ(context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination, 0), kSentinel);
  EXPECT_EQ(context.external->compare_exchange_calls, 0u);
  EXPECT_TRUE(context.wf->wait_counters().empty());
}

TEST(GpuVmPipeline, LegacyAtomicBatchPreservesLaneResultsOnRetry) {
  for (uint64_t mask : {uint64_t{0}, uint64_t{0xb}}) {
    for (bool retry : {false, true}) {
      SCOPED_TRACE(mask);
      SCOPED_TRACE(retry);
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize(/*legacy_cache_compatible=*/true));
      ASSERT_NE(context.wf, nullptr);
      constexpr uint64_t kAddress = 0x420;
      constexpr uint32_t kInitial = 10, kDestination = 30, kSentinel = 0xdeadbeef;
      constexpr std::array<uint32_t, 4> kSource = {1, 2, 3, 4};
      context.external->store(kAddress, kInitial);
      context.external->unavailable_atomic_modify_call = retry ? 2 : 0;
      context.wf->set_exec(mask);
      auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
      state->elem_size = sizeof(uint32_t);
      state->num_elems = 1;
      state->is_load = true;
      state->atomic_op = amdgpu::AtomicOp::ADD;
      state->wf_size = context.wf->wf_size();
      state->exec_mask = mask;
      state->lane_mask = mask;
      state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
      state->store_data.resize(state->wf_size * sizeof(uint32_t));
      std::memcpy(state->store_data.data(), kSource.data(), sizeof(kSource));
      for (uint32_t lane = 0; lane < kSource.size(); ++lane) {
        state->per_lane_addr[lane] = kAddress;
        context.cu->write_vgpr(state->dst_reg_base, lane, kSentinel);
      }
      const auto &coherence = context.cu->l2()->coherence_domain();
      const auto epoch = coherence->current_epoch();
      const uint64_t reads = context.cu->l2()->backing_read_transactions();
      const uint64_t writes = context.cu->l2()->backing_write_transactions();
      amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
      EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
                amdgpu::VmAccessOutcome::Complete);
      if (mask && retry) {
        ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
        EXPECT_EQ(context.cu->l2()->backing_read_transactions() - reads, 2u);
        EXPECT_EQ(context.cu->l2()->backing_write_transactions() - writes, 2u);
        EXPECT_EQ(context.external->load<uint32_t>(kAddress), kInitial + kSource[0]);
        // Retire the first attempt's snapshot after lane 0 has committed. The
        // retry must acquire a new generation without repeating that lane.
        ASSERT_TRUE(context.sim.soc->gpu_vm().invalidate(context.address_space));
        pipeline.tick();
      }
      EXPECT_TRUE(context.wf->wait_counters().empty());
      EXPECT_EQ(coherence->current_epoch() - epoch, mask ? (retry ? 2u : 1u) : 0u);
      uint32_t expected = kInitial;
      for (uint32_t lane = 0; lane < kSource.size(); ++lane) {
        const bool active = (mask & (uint64_t{1} << lane)) != 0;
        EXPECT_EQ(context.cu->read_vgpr_storage(context.wf->vgpr_alloc().base + kDestination, lane),
                  active ? expected : kSentinel);
        if (active) {
          expected += kSource[lane];
        }
      }
      EXPECT_EQ(context.external->load<uint32_t>(kAddress), expected);
      const uint32_t attempts = mask ? (retry ? 4u : 3u) : 0u;
      EXPECT_EQ(context.external->atomic_modify_calls, attempts);
      EXPECT_EQ(context.cu->l2()->backing_read_transactions() - reads, attempts);
      EXPECT_EQ(context.cu->l2()->backing_write_transactions() - writes, attempts);
    }
  }
}

TEST(GpuVmPipeline, PhysicalVectorAtomicRefusesMisalignedLane) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  amdgpu::ComputeUnitCore *cu = sim.cu();
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->process_id(), 0u);
  wf->set_exec(0x3u);

  constexpr uint64_t kAlignedAddress = 0x10000;
  constexpr uint64_t kMisalignedWords = 0x10040;
  constexpr uint32_t kInitial = 10, kSource = 5, kDestination = 30, kSentinel = 0xdeadbeef;
  constexpr uint32_t kLowWord = 0x11111111, kHighWord = 0x22222222;
  sim.memory->write32(kAlignedAddress, kInitial);
  sim.memory->write32(kMisalignedWords, kLowWord);
  sim.memory->write32(kMisalignedWords + 4, kHighWord);

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = sizeof(uint32_t);
  state->num_elems = 1;
  state->is_load = true;
  state->atomic_op = amdgpu::AtomicOp::ADD;
  state->wf_size = wf->wf_size();
  state->exec_mask = 0x3u;
  state->lane_mask = 0x3u;
  state->dst_reg_base = wf->vgpr_alloc().base + kDestination;
  state->per_lane_addr[0] = kAlignedAddress;
  state->per_lane_addr[1] = kMisalignedWords + 2;
  state->store_data.resize(state->wf_size * sizeof(uint32_t));
  for (uint32_t lane = 0; lane < 2; ++lane) {
    std::memcpy(state->store_data.data() + lane * sizeof(uint32_t), &kSource, sizeof(kSource));
    cu->write_vgpr(state->dst_reg_base, lane, kSentinel);
  }

  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), cu->l2());
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(state)), *wf),
            amdgpu::VmAccessOutcome::Malformed);
  EXPECT_TRUE(wf->wait_counters().empty());
  // Lanes before the refused one apply, as at a nonzero VMID.
  EXPECT_EQ(sim.memory->read32(kAlignedAddress), kInitial + kSource);
  EXPECT_EQ(sim.memory->read32(kMisalignedWords), kLowWord);
  EXPECT_EQ(sim.memory->read32(kMisalignedWords + 4), kHighWord);
  for (uint32_t lane = 0; lane < 2; ++lane) {
    EXPECT_EQ(cu->read_vgpr_storage(wf->vgpr_alloc().base + kDestination, lane), kSentinel);
  }
}

TEST(GpuVmPipeline, TranslatedAtomicRetrySkipsCompletedLanes) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kFirstAddress = 0x420;
  constexpr uint64_t kSecondAddress = 0x428;
  constexpr std::array<uint32_t, 2> kInitial = {10, 20};
  constexpr std::array<uint32_t, 2> kSource = {1, 2};
  constexpr uint32_t kDestination = 30;
  context.external->store(kFirstAddress, kInitial[0]);
  context.external->store(kSecondAddress, kInitial[1]);
  context.external->unavailable_atomic_load_call = 2;

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = sizeof(uint32_t);
  state->num_elems = 1;
  state->is_load = true;
  state->atomic_op = amdgpu::AtomicOp::ADD;
  state->wf_size = context.wf->wf_size();
  state->exec_mask = 0x3;
  state->lane_mask = 0x3;
  state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
  state->per_lane_addr[0] = kFirstAddress;
  state->per_lane_addr[1] = kSecondAddress;
  state->store_data.resize(context.wf->wf_size() * sizeof(uint32_t));
  std::memcpy(state->store_data.data(), kSource.data(), sizeof(kSource));

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(context.external->load<uint32_t>(kFirstAddress), kInitial[0] + kSource[0]);
  EXPECT_EQ(context.external->load<uint32_t>(kSecondAddress), kInitial[1]);

  const auto saved_pc = context.wf->pc;
  EXPECT_FALSE(pipeline.rewind_unavailable_load(*context.wf));
  EXPECT_EQ(context.wf->pc, saved_pc);
  EXPECT_FALSE(context.wf->wait_counters().empty());
  pipeline.tick();

  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.external->load<uint32_t>(kFirstAddress), kInitial[0] + kSource[0]);
  EXPECT_EQ(context.external->load<uint32_t>(kSecondAddress), kInitial[1] + kSource[1]);
  EXPECT_EQ(context.external->atomic_load_calls, 3u);
  EXPECT_EQ(context.external->compare_exchange_calls, 2u);
}

TEST(GpuVmPipeline, MixedFlatAtomicRetryPreservesLdsAndCompletedGlobalLanes) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  auto &wf = *context.wf;
  wf.set_exec(0x7);
  wf.set_lds_base(context.cu->allocate_lds(256));
  wf.set_lds_size(256);
  constexpr uint32_t lds_offset = 64;
  constexpr std::array<uint32_t, 3> initial = {10, 20, 30};
  constexpr std::array<uint32_t, 3> source = {1, 2, 3};
  context.external->store(0x100, initial[0]);
  context.external->store(0x200, initial[2]);
  wf.lds().write32(wf.lds_base() + lds_offset, initial[1]);
  context.external->unavailable_atomic_load_call = 2;

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = sizeof(uint32_t);
  state->num_elems = 1;
  state->is_load = true;
  state->atomic_op = amdgpu::AtomicOp::ADD;
  state->wf_size = wf.wf_size();
  state->exec_mask = state->lane_mask = 0x7;
  state->flat_local_lane_mask = 0x2;
  state->dst_reg_base = wf.vgpr_alloc().base + 4;
  state->per_lane_addr[0] = 0x100;
  state->per_lane_addr[1] = wf.lds_base() + lds_offset;
  state->per_lane_addr[2] = 0x200;
  state->store_data.resize(wf.wf_size() * sizeof(uint32_t));
  std::memcpy(state->store_data.data(), source.data(), sizeof(source));

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(wf.state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(context.external->load<uint32_t>(0x100), initial[0] + source[0]);
  EXPECT_EQ(wf.lds().read32(wf.lds_base() + lds_offset), initial[1]);
  EXPECT_EQ(context.external->load<uint32_t>(0x200), initial[2]);

  pipeline.tick();
  EXPECT_EQ(wf.state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(wf.wait_counters().empty());
  EXPECT_EQ(context.external->load<uint32_t>(0x100), initial[0] + source[0]);
  EXPECT_EQ(wf.lds().read32(wf.lds_base() + lds_offset), initial[1] + source[1]);
  EXPECT_EQ(context.external->load<uint32_t>(0x200), initial[2] + source[2]);
  for (uint32_t lane = 0; lane < initial.size(); ++lane) {
    EXPECT_EQ(context.cu->read_vgpr(wf.vgpr_alloc().base + 4, lane), initial[lane]);
  }
  EXPECT_EQ(context.external->atomic_load_calls, 3u);
  EXPECT_EQ(context.external->compare_exchange_calls, 2u);
}

TEST(GpuVmPipeline, MixedFlatLegacyAtomicRetryRefreshesVmSnapshot) {
  for (uint32_t local_lane : {0u, 1u}) {
    SCOPED_TRACE(local_lane);
    const uint32_t first_global_lane = 1 - local_lane;
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize(/*legacy_cache_compatible=*/true));
    ASSERT_TRUE(context.address_space);
    ASSERT_NE(context.wf, nullptr);
    auto &wf = *context.wf;
    wf.set_exec(0x7);
    wf.set_lds_base(context.cu->allocate_lds(256));
    wf.set_lds_size(256);
    constexpr uint32_t lds_offset = 64;
    constexpr std::array<uint32_t, 3> initial = {10, 20, 30};
    constexpr std::array<uint32_t, 3> source = {1, 2, 3};
    context.external->store(0x100, initial[first_global_lane]);
    context.external->store(0x200, initial[2]);
    wf.lds().write32(wf.lds_base() + lds_offset, initial[local_lane]);
    context.external->unavailable_atomic_modify_call = 2;
    uint32_t routed_global_lanes = 0;
    context.external->data_route = [&](uint64_t address, std::size_t size,
                                       amdgpu::VmAccessKind access) {
      EXPECT_EQ(size, sizeof(uint32_t));
      EXPECT_EQ(access, amdgpu::VmAccessKind::Atomic);
      EXPECT_TRUE(address == 0x100 || address == 0x200);
      if (address == 0x100 || address == 0x200) {
        ++routed_global_lanes;
        return amdgpu::VmDataRoute::Local;
      }
      return amdgpu::VmDataRoute::Faulted;
    };

    auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    state->elem_size = sizeof(uint32_t);
    state->num_elems = 1;
    state->is_load = true;
    state->atomic_op = amdgpu::AtomicOp::ADD;
    state->wf_size = wf.wf_size();
    state->exec_mask = state->lane_mask = 0x7;
    state->flat_local_lane_mask = uint64_t{1} << local_lane;
    state->dst_reg_base = wf.vgpr_alloc().base + 4;
    state->per_lane_addr[first_global_lane] = 0x100;
    state->per_lane_addr[local_lane] = wf.lds_base() + lds_offset;
    state->per_lane_addr[2] = 0x200;
    state->store_data.resize(wf.wf_size() * sizeof(uint32_t));
    std::memcpy(state->store_data.data(), source.data(), sizeof(source));

    amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
    uint32_t admitted_global_lanes = 0;
    pipeline.set_ingress_handler([&](uint32_t process_id, const amdgpu::GpuVmAccess &,
                                     std::span<const amdgpu::MemoryIngressSpan> spans) {
      EXPECT_EQ(process_id, 77u);
      for (const auto &span : spans) {
        EXPECT_EQ(span.size, sizeof(uint32_t));
        EXPECT_EQ(span.access, amdgpu::VmAccessKind::Atomic);
        EXPECT_TRUE(span.address == 0x100 || span.address == 0x200);
        if (span.address != 0x100 && span.address != 0x200) {
          return amdgpu::MemoryIngressAdmission{.outcome = amdgpu::VmAccessOutcome::Faulted,
                                                .permit = {}};
        }
        ++admitted_global_lanes;
      }
      return amdgpu::MemoryIngressAdmission{};
    });
    ASSERT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), wf),
              amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(wf.state(), amdgpu::WfState::VM_RETRY);
    EXPECT_EQ(context.external->load<uint32_t>(0x100),
              initial[first_global_lane] + source[first_global_lane]);
    EXPECT_EQ(wf.lds().read32(wf.lds_base() + lds_offset), initial[local_lane]);
    EXPECT_EQ(context.external->load<uint32_t>(0x200), initial[2]);

    // The first global lane has committed. Refresh the VM snapshot on retry,
    // preserving that lane's result and deferring the LDS atomic until success.
    ASSERT_TRUE(context.sim.soc->gpu_vm().invalidate(context.address_space));
    pipeline.tick();
    EXPECT_EQ(wf.state(), amdgpu::WfState::RUNNING);
    EXPECT_TRUE(wf.wait_counters().empty());
    EXPECT_EQ(context.external->load<uint32_t>(0x100),
              initial[first_global_lane] + source[first_global_lane]);
    EXPECT_EQ(wf.lds().read32(wf.lds_base() + lds_offset),
              initial[local_lane] + source[local_lane]);
    EXPECT_EQ(context.external->load<uint32_t>(0x200), initial[2] + source[2]);
    for (uint32_t lane = 0; lane < initial.size(); ++lane) {
      EXPECT_EQ(context.cu->read_vgpr(wf.vgpr_alloc().base + 4, lane), initial[lane]);
    }
    EXPECT_EQ(context.external->atomic_modify_calls, 3u);
    EXPECT_GT(routed_global_lanes, 0u);
    EXPECT_GT(admitted_global_lanes, 0u);
  }
}

TEST(GpuVmPipeline, TranslatedTensorLoadRetriesBeforeCommittingLdsOrBarrier) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  context.wf->set_lds_base(context.cu->allocate_lds(256));

  constexpr uint64_t kGlobalAddress = 0x500;
  constexpr uint32_t kBarrierAddress = 64;
  constexpr std::array<uint32_t, 2> kExternal = {0x11223344u, 0x55667788u};
  constexpr std::array<uint32_t, 2> kLegacy = {0xdeadbeefu, 0xcafef00du};
  constexpr uint32_t kLdsSentinel = 0xa5a55a5au;
  for (uint32_t index = 0; index < kExternal.size(); ++index) {
    context.external->store(kGlobalAddress + index * sizeof(uint32_t), kExternal[index]);
    context.sim.memory->write32(kGlobalAddress + index * sizeof(uint32_t), kLegacy[index]);
    context.wf->lds().write32(context.wf->lds_base() + index * sizeof(uint32_t), kLdsSentinel);
  }
  context.wf->lds().write64(context.wf->lds_base() + kBarrierAddress, 0);
  context.external->unavailable_read_call = 2;

  amdgpu::tensor_dma_detail::TensorDmaDescriptor descriptor;
  descriptor.elem_size = sizeof(uint32_t);
  descriptor.atomic_barrier = true;
  descriptor.atomic_barrier_addr = kBarrierAddress;
  auto state = std::make_unique<amdgpu::tensor_dma_detail::TensorDmaState>(descriptor, false);
  state->access = context.wf->snapshot_vm_access();
  ASSERT_TRUE(state->access);
  state->payload.resize(kExternal.size() * sizeof(uint32_t));
  for (uint32_t index = 0; index < kExternal.size(); ++index) {
    state->elements.push_back(
        {.global_address = kGlobalAddress + index * sizeof(uint32_t),
         .lds_address = context.wf->lds_base() + index * static_cast<uint32_t>(sizeof(uint32_t)),
         .in_bounds = true});
  }

  amdgpu::TensorDmaPipeline pipeline;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(context.wf->lds().read32(context.wf->lds_base()), kLdsSentinel);
  EXPECT_EQ(context.wf->lds().read32(context.wf->lds_base() + sizeof(uint32_t)), kLdsSentinel);
  EXPECT_EQ(context.wf->lds().read64(context.wf->lds_base() + kBarrierAddress), 0u);

  pipeline.tick();

  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.wf->lds().read32(context.wf->lds_base()), kExternal[0]);
  EXPECT_EQ(context.wf->lds().read32(context.wf->lds_base() + sizeof(uint32_t)), kExternal[1]);
  EXPECT_EQ(context.sim.memory->read32(kGlobalAddress), kLegacy[0]);
  const uint64_t barrier = context.wf->lds().read64(context.wf->lds_base() + kBarrierAddress);
  EXPECT_EQ(barrier, amdgpu::kLdsBarrierCellPhaseMask << amdgpu::kLdsBarrierCellPhaseShift);
  EXPECT_TRUE(amdgpu::lds_barrier_cell_phase_parity(barrier));
  ASSERT_EQ(context.external->read_history.size(), 3u);
  EXPECT_EQ(context.external->read_history[0].address, kGlobalAddress);
  EXPECT_EQ(context.external->read_history[1].address, kGlobalAddress + sizeof(uint32_t));
  EXPECT_EQ(context.external->read_history[2].address, kGlobalAddress + sizeof(uint32_t));
}

void check_padded_tensor_load_retry(uint32_t tile_width, bool gather, uint8_t rank = 2) {
  using namespace amdgpu::tensor_dma_detail;
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  auto &wf = *context.wf;
  wf.set_lds_base(context.cu->allocate_lds(256));
  wf.set_lds_size(256);

  TensorDmaDescriptor desc;
  desc.count = 1;
  desc.tensor_rank = rank;
  desc.elem_size = 8;
  desc.tile_dims = {tile_width, 3, 1, 1};
  desc.tensor_dims = {1, 2, 1, 2};
  desc.global_base = 0x2fec;
  desc.global_strides[0] = 2;
  if (gather) {
    desc.gather = true;
    desc.valid_indices = 3;
    desc.tile_dims[1] = 0;
    desc.gather_indices = {0, 2, 1};
  }
  desc.pad = true;
  desc.pad_interval = 2;
  desc.pad_amount = 2;
  desc.atomic_barrier = true;
  desc.atomic_barrier_addr = 128;

  constexpr uint64_t kFirst = 0x123456789abcdef0ull;
  constexpr uint64_t kSecond = 0x23456789abcdef01ull;
  context.external->store(0x2fec, kFirst);
  context.external->store(0x2ffc, kSecond);
  // The second global row crosses a page. Only its second half needs to retry.
  context.external->translation_granule = 4096;
  context.external->unavailable_read_call = 3;
  const uint32_t base = wf.lds_base();
  const uint32_t elements = 3 * tile_width;
  for (uint32_t offset = 0; offset < 16 * elements; offset += 8) {
    wf.lds().write64(base + offset, UINT64_MAX);
  }
  const uint32_t barrier = base + desc.atomic_barrier_addr;
  const auto initial = amdgpu::lds_barrier_cell_init_state(2);
  wf.lds().write64(barrier, initial);

  TensorDmaState state(desc, false);
  ASSERT_TRUE(prepare_tensor(state, wf).succeeded());
  ASSERT_TRUE(state.dense_lds_base);
  ASSERT_EQ(resume_tensor_dma_state(state, wf), amdgpu::VmAccessOutcome::Unavailable);
  const uint32_t last_valid = gather ? 2 * tile_width : tile_width;
  EXPECT_EQ(state.next_element, last_valid);
  EXPECT_EQ(state.completed_bytes, 4u);
  for (uint32_t offset = 0; offset < 16 * elements; offset += 8) {
    EXPECT_EQ(wf.lds().read64(base + offset), UINT64_MAX);
  }
  EXPECT_EQ(wf.lds().read64(barrier), initial);

  context.external->store(0x2fec, uint64_t{0});
  context.external->store(0x2ffc, uint32_t{0});
  ASSERT_EQ(resume_tensor_dma_state(state, wf), amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(state.next_element, elements);
  for (uint32_t i = 0; i < elements; ++i) {
    const uint64_t expected = i == 0 ? kFirst : i == last_valid ? kSecond : 0;
    EXPECT_EQ(wf.lds().read64(base + 16 * i), expected);
    EXPECT_EQ(wf.lds().read64(base + 16 * i + 8), UINT64_MAX);
  }
  std::array<uint64_t, 2> addresses{};
  ASSERT_EQ(state.dense_in_bounds_count(), addresses.size());
  ASSERT_TRUE(materialize_observed_addresses(&state.desc, addresses));
  EXPECT_EQ(addresses, (std::array<uint64_t, 2>{0x2fec, 0x2ffc}));
  wf.lds().write64(base, 42u);
  ASSERT_EQ(resume_tensor_dma_state(state, wf), amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(wf.lds().read64(base), 42u);
  EXPECT_EQ(wf.lds().read64(barrier), amdgpu::lds_barrier_cell_update_arrive(initial));
  ASSERT_EQ(context.external->read_history.size(), 4u);
  EXPECT_EQ(context.external->read_history.back().address, 0x3000u);
  EXPECT_EQ(context.external->read_history.back().size, 4u);
}

TEST(GpuVmPipeline, PaddedTensorLoadResumesWithinTheLastUnmaskedElement) {
  // With a wider tile the second row follows a masked column in the retry cursor.
  for (uint32_t width : {1u, 2u}) {
    SCOPED_TRACE(width);
    for (uint8_t rank : {2, 4}) {
      SCOPED_TRACE(rank);
      ASSERT_NO_FATAL_FAILURE(check_padded_tensor_load_retry(width, /*gather=*/false, rank));
    }
  }
}

TEST(GpuVmPipeline, PaddedTensorGatherResumesWithinAnElementAfterAMaskedRow) {
  for (uint32_t width : {1u, 2u}) {
    SCOPED_TRACE(width);
    ASSERT_NO_FATAL_FAILURE(check_padded_tensor_load_retry(width, /*gather=*/true));
  }
}

// A tensor load deferred for memory arrives at its barrier cell when it
// resumes, not when it issues. Its wave is still stalled in VM_RETRY at that
// point, so the wave issues nothing between the transfer and its arrival.
TEST(GpuVmPipeline, DeferredTensorLoadReportsItsArrivalBeforeItsWaveResumes) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  context.wf->set_lds_base(context.cu->allocate_lds(256));
  auto &recorder = install_lds_barrier_arrival_recorder(context.sim);

  constexpr uint64_t kGlobalAddress = 0x500;
  constexpr uint32_t kBarrierAddress = 64;
  const uint64_t kUnarrived = amdgpu::lds_barrier_cell_init_state(2);
  for (uint32_t index = 0; index < 2; ++index) {
    context.external->store(kGlobalAddress + index * sizeof(uint32_t), 0x11223344u + index);
  }
  context.wf->lds().write64(context.wf->lds_base() + kBarrierAddress, kUnarrived);
  context.external->unavailable_read_call = 2;

  amdgpu::tensor_dma_detail::TensorDmaDescriptor descriptor;
  descriptor.elem_size = sizeof(uint32_t);
  descriptor.atomic_barrier = true;
  descriptor.atomic_barrier_addr = kBarrierAddress;
  auto state = std::make_unique<amdgpu::tensor_dma_detail::TensorDmaState>(descriptor, false);
  state->access = context.wf->snapshot_vm_access();
  ASSERT_TRUE(state->access);
  state->payload.resize(2 * sizeof(uint32_t));
  for (uint32_t index = 0; index < 2; ++index) {
    state->elements.push_back(
        {.global_address = kGlobalAddress + index * sizeof(uint32_t),
         .lds_address = context.wf->lds_base() + index * static_cast<uint32_t>(sizeof(uint32_t)),
         .in_bounds = true});
  }

  amdgpu::TensorDmaPipeline pipeline;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_TRUE(recorder.arrivals.empty());

  pipeline.tick();

  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(recorder.arrivals,
            (std::vector<LdsBarrierArrivalRecorder::Arrival>{
                {.observation = {.source = amdgpu::LdsBarrierArrivalObservation::Source::TensorDma,
                                 .cell_address = context.wf->lds_base() + kBarrierAddress,
                                 .old_state = kUnarrived,
                                 .new_state = amdgpu::lds_barrier_cell_update_arrive(kUnarrived),
                                 .phase_completed = false},
                 .wave = context.wf,
                 .wave_state = amdgpu::WfState::VM_RETRY}}));
}

TEST(GpuVmPipeline, DeferredTensorLoadCommitsLdsAfterPeerReadEffects) {
  rocjitsu::test::AsyncVmHarness owner_sim;
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  constexpr uint64_t kGlobalAddress = 0x100;
  constexpr uint32_t kBarrierAddress = 64;
  constexpr std::array<uint32_t, 2> kValues{0x11223344u, 0x55667788u};
  constexpr uint32_t kLdsSentinel = 0xa5a55a5au;
  auto memory = std::make_shared<rocjitsu::test::AsyncVmMemory>(
      *owner_sim.owner, 0x400, kGlobalAddress, kGlobalAddress + sizeof(kValues));
  memory->store(kGlobalAddress, std::as_bytes(std::span(kValues)));
  const auto address_space = sim.soc->gpu_vm().register_translated(77, memory, memory);
  ASSERT_TRUE(address_space);
  auto *cu = sim.cu();
  cu->set_gpu_vm(&sim.soc->gpu_vm());
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(77);
  wf->set_address_space(address_space);
  wf->set_lds_base(cu->allocate_lds(256));
  for (uint32_t index = 0; index < kValues.size(); ++index) {
    wf->lds().write32(wf->lds_base() + index * sizeof(uint32_t), kLdsSentinel);
  }
  wf->lds().write64(wf->lds_base() + kBarrierAddress, 0);

  amdgpu::tensor_dma_detail::TensorDmaDescriptor descriptor;
  descriptor.elem_size = sizeof(uint32_t);
  descriptor.atomic_barrier = true;
  descriptor.atomic_barrier_addr = kBarrierAddress;
  auto state = std::make_unique<amdgpu::tensor_dma_detail::TensorDmaState>(descriptor, false);
  state->access = wf->snapshot_vm_access();
  ASSERT_TRUE(state->access);
  state->payload.resize(kValues.size() * sizeof(uint32_t));
  for (uint32_t index = 0; index < kValues.size(); ++index) {
    state->elements.push_back(
        {.global_address = kGlobalAddress + index * sizeof(uint32_t),
         .lds_address = wf->lds_base() + index * static_cast<uint32_t>(sizeof(uint32_t)),
         .in_bounds = true});
  }

  amdgpu::TensorDmaPipeline pipeline;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->read_effects, 0u);
  pipeline.tick();
  EXPECT_EQ(memory->backing->posts, 1u);
  for (uint32_t index = 0; index < kValues.size(); ++index) {
    EXPECT_TRUE(owner_sim.engine.step());
    pipeline.tick();
    EXPECT_EQ(wf->lds().read32(wf->lds_base() + index * sizeof(uint32_t)),
              index + 1 == kValues.size() ? kValues[index] : kLdsSentinel);
  }
  EXPECT_EQ(wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(wf->wait_counters().empty());
  EXPECT_EQ(wf->lds().read32(wf->lds_base()), kValues[0]);
  EXPECT_EQ(wf->lds().read32(wf->lds_base() + sizeof(uint32_t)), kValues[1]);
  EXPECT_EQ(memory->backing->posts, kValues.size());
  EXPECT_EQ(memory->backing->read_effects, kValues.size());
  EXPECT_NE(wf->lds().read64(wf->lds_base() + kBarrierAddress), 0u);
}

TEST(GpuVmPipeline, DeferredTensorLoadReportsInstructionPcAtCompletion) {
  class TensorDmaPcObserver final : public ExecutionPlugin {
  public:
    TensorDmaPcObserver() : ExecutionPlugin("tensor-dma-pc") {}
    bool observes_tensor_dma_memory_access() const override { return true; }
    void
    onAmdgpuTensorDmaMemoryAccess(const amdgpu::TensorDmaMemoryAccessObservation &access) override {
      pcs.push_back(access.pc);
    }
    std::vector<uint64_t> pcs;
  };

  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);
  context.wf->set_lds_base(context.cu->allocate_lds(256));

  auto plugin_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<TensorDmaPcObserver>();
  TensorDmaPcObserver *observer = plugin.get();
  ASSERT_TRUE(plugin_group->add(std::move(plugin)));
  context.sim.soc->set_plugin_group(plugin_group);

  constexpr uint64_t kGlobalAddress = 0x500;
  constexpr uint64_t kIssuePc = 0x1000;
  for (uint32_t index = 0; index < 2; ++index) {
    context.external->store(kGlobalAddress + index * sizeof(uint32_t), 0x11223344u + index);
  }
  context.external->unavailable_read_call = 2;

  amdgpu::tensor_dma_detail::TensorDmaDescriptor descriptor;
  descriptor.elem_size = sizeof(uint32_t);
  auto state = std::make_unique<amdgpu::tensor_dma_detail::TensorDmaState>(descriptor, false);
  state->pc = kIssuePc;
  state->access = context.wf->snapshot_vm_access();
  ASSERT_TRUE(state->access);
  state->payload.resize(2 * sizeof(uint32_t));
  for (uint32_t index = 0; index < 2; ++index) {
    state->elements.push_back(
        {.global_address = kGlobalAddress + index * sizeof(uint32_t),
         .lds_address = context.wf->lds_base() + index * static_cast<uint32_t>(sizeof(uint32_t)),
         .in_bounds = true});
  }

  amdgpu::TensorDmaPipeline pipeline;
  EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(std::move(state)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_TRUE(observer->pcs.empty());

  // The issuing wave's PC has moved past the instruction by the time it completes.
  context.wf->pc = kIssuePc + 8;
  pipeline.tick();

  EXPECT_EQ(context.wf->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(observer->pcs, (std::vector<uint64_t>{kIssuePc}));
}

stats::ScopeHandle make_tensor_statistics(amdgpu::ComputeUnitCore &cu) {
  stats::Config config;
  config.enabled = true;
  config.include = {"memory.tensor.*"};
  auto scope = stats::ScopeHandle::make("cu", "cu", stats::ConfigHandle::make(config));
  cu.set_statistics(scope);
  return scope;
}

int64_t read_tensor_statistic(const stats::Scope &scope, std::string_view name) {
  std::ostringstream output;
  scope.write_samples(output);
  std::istringstream lines(output.str());
  std::string line;
  while (std::getline(lines, line)) {
    flexbuffers::Builder builder;
    if (!plugin_detail::flexbuffer_from_json(line, builder)) {
      ADD_FAILURE() << "invalid statistics JSON: " << line;
      continue;
    }
    const auto record = flexbuffers::GetRoot(builder.GetBuffer()).AsMap();
    if (record["metric_id"].AsString().str() != "cu:memory.tensor." + std::string(name)) {
      continue;
    }
    const std::string value = record["value"].AsString().str();
    int64_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    EXPECT_EQ(result.ec, std::errc{});
    EXPECT_EQ(result.ptr, value.data() + value.size());
    return parsed;
  }
  ADD_FAILURE() << "missing tensor statistic " << name;
  return 0;
}

// First attempts and retained retries each accept one instruction and settle one
// terminal outcome. An unavailable transfer issues once before any data moves;
// its eventual completion reports the original instruction PC.
TEST(GpuVmPipeline, TensorTransfersCountInitialAndRetriedOutcomesOnce) {
  class TensorDmaStepObserver final : public ExecutionPlugin,
                                      public AmdgpuLdsDestinationWriteObserver {
  public:
    TensorDmaStepObserver() : ExecutionPlugin("tensor-dma-step") {}
    bool observes_memory_routing() const override { return true; }
    bool observes_tensor_dma_issue() const override { return true; }
    bool observes_tensor_dma_memory_access() const override { return true; }
    void onAmdgpuTensorDmaIssued(const amdgpu::TensorDmaIssueObservation &issue,
                                 const amdgpu::Wavefront &) override {
      ++issues;
      issued = issue.instruction;
      lds_ranges.assign(issue.lds_ranges.begin(), issue.lds_ranges.end());
      if (on_issue) {
        on_issue();
      }
    }
    void
    onAmdgpuTensorDmaMemoryAccess(const amdgpu::TensorDmaMemoryAccessObservation &access) override {
      completion_pcs.push_back(access.pc);
    }
    void onAmdgpuLdsDestinationWritten(const Instruction &inst, amdgpu::Wavefront &wf) override {
      EXPECT_EQ(&inst, issued);
      lds_writes.push_back(wf.lds().read32(wf.lds_base()));
    }
    int issues = 0;
    const Instruction *issued = nullptr;
    std::vector<uint32_t> lds_writes;
    std::vector<amdgpu::TensorDmaLdsRange> lds_ranges;
    std::vector<uint64_t> completion_pcs;
    std::function<void()> on_issue;
  };

  for (bool store : {false, true}) {
    for (auto outcome : {amdgpu::VmAccessOutcome::Complete, amdgpu::VmAccessOutcome::Unavailable,
                         amdgpu::VmAccessOutcome::Faulted}) {
      SCOPED_TRACE(store);
      SCOPED_TRACE(static_cast<int>(outcome));
      TranslatedPipelineContext context;
      ASSERT_NO_FATAL_FAILURE(context.initialize());
      ASSERT_NE(context.wf, nullptr);
      const auto scope = make_tensor_statistics(*context.cu);
      const auto metric = [&](std::string_view name) {
        return read_tensor_statistic(scope->value, name);
      };
      context.wf->set_lds_base(context.cu->allocate_lds(256));
      context.wf->set_lds_size(256);
      auto plugin_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      auto plugin = std::make_unique<TensorDmaStepObserver>();
      TensorDmaStepObserver *observer = plugin.get();
      ASSERT_TRUE(plugin_group->add(std::move(plugin)));
      context.sim.soc->set_plugin_group(plugin_group);

      constexpr uint64_t kCodeAddress = 0x1000;
      constexpr uint64_t kDataAddress = 0x2000;
      constexpr uint32_t kValue = 0x12345678u;
      constexpr uint32_t kSentinel = 0xa5a55a5au;
      constexpr uint32_t kSNopGfx12 = 0xBF800000u;
      // Load or store one i32 element at LDS offset 0.
      const std::array<uint32_t, 4> code = {store ? 0xd0714001u : 0xd0710001u, 0x7c000000u,
                                            0x7c7c0c00u, kSNopGfx12};
      context.external->store(kCodeAddress, code);
      context.external->store(kDataAddress, store ? kSentinel : kValue);
      const uint32_t sgprs = context.wf->sgpr_alloc().base;
      const std::array<uint32_t, 4> group0{1, 0, static_cast<uint32_t>(kDataAddress),
                                           static_cast<uint32_t>(kDataAddress >> 32) | 0x80000000u};
      const std::array<uint32_t, 8> group1{2u << 16, 1u << 16, 0, 1u << 16, 0, 0, 0, 0};
      for (uint32_t reg = 0; reg < group0.size(); ++reg) {
        context.cu->write_sgpr(sgprs + reg, group0[reg]);
      }
      for (uint32_t reg = 0; reg < group1.size(); ++reg) {
        context.cu->write_sgpr(sgprs + 12 + reg, group1[reg]);
      }
      const uint32_t lds_address = context.wf->lds_base();
      context.wf->lds().write32(lds_address, store ? kValue : kSentinel);
      const auto destination_value = [&] {
        return store ? context.external->load<uint32_t>(kDataAddress)
                     : context.wf->lds().read32(lds_address);
      };
      bool untouched_at_issue = false;
      observer->on_issue = [&] { untouched_at_issue = destination_value() == kSentinel; };
      context.wf->pc = kCodeAddress;
      context.wf->set_exec(1);
      if (outcome == amdgpu::VmAccessOutcome::Unavailable) {
        if (store) {
          context.external->unavailable_write_call = 1;
        } else {
          context.external->unavailable_read_call = 2;
        }
      } else if (outcome == amdgpu::VmAccessOutcome::Faulted) {
        if (store) {
          context.external->faulted_write_call = 1;
        } else {
          context.external->faulted_read_call = 2;
        }
      }

      EXPECT_EQ(context.cu->step(), outcome != amdgpu::VmAccessOutcome::Faulted);
      EXPECT_EQ(observer->issues, 1);
      EXPECT_TRUE(untouched_at_issue);
      EXPECT_EQ(observer->lds_ranges,
                (std::vector<amdgpu::TensorDmaLdsRange>{{.address = lds_address, .bytes = 4}}));
      EXPECT_EQ(metric("accepted"), 1);
      if (outcome == amdgpu::VmAccessOutcome::Unavailable) {
        EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
        EXPECT_EQ(destination_value(), kSentinel);
        EXPECT_TRUE(observer->completion_pcs.empty());
        EXPECT_TRUE(observer->lds_writes.empty());
        EXPECT_EQ(metric("completed"), 0);
        EXPECT_EQ(metric("pending"), 1);
        EXPECT_EQ(metric("retry_depth"), 1);
        static_cast<void>(context.cu->step());
      }
      const bool failed = outcome == amdgpu::VmAccessOutcome::Faulted;
      EXPECT_EQ(observer->issues, 1);
      EXPECT_EQ(destination_value(), failed ? kSentinel : kValue);
      EXPECT_EQ(observer->lds_writes,
                failed || store ? std::vector<uint32_t>{} : std::vector<uint32_t>{kValue});
      EXPECT_EQ(observer->completion_pcs,
                failed ? std::vector<uint64_t>{} : std::vector<uint64_t>{kCodeAddress});
      EXPECT_EQ(context.wf->is_halted(), failed);
      EXPECT_TRUE(context.wf->wait_counters().empty());
      EXPECT_EQ(metric("accepted"), 1);
      EXPECT_EQ(metric("completed"), failed ? 0 : 1);
      EXPECT_EQ(metric("failed"), failed ? 1 : 0);
      EXPECT_EQ(metric("cancelled"), 0);
      EXPECT_EQ(metric("pending"), 0);
      EXPECT_EQ(metric("retry_depth"), 0);
      EXPECT_EQ(metric("unavailable_attempts"),
                outcome == amdgpu::VmAccessOutcome::Unavailable ? 1 : 0);
      EXPECT_EQ(metric("retry_attempts"), outcome == amdgpu::VmAccessOutcome::Unavailable ? 1 : 0);
    }
  }
}

TEST(GpuVmPipeline, TensorLoadCompletionFailureStopsResidentAndDeferredExecution) {
  class FailingCompletionObserver final : public ExecutionPlugin {
  public:
    explicit FailingCompletionObserver(amdgpu::Wavefront &wave)
        : ExecutionPlugin("failing-tensor-completion"), wave_(wave) {}
    bool observes_tensor_dma_memory_access() const override { return true; }
    void
    onAmdgpuTensorDmaMemoryAccess(const amdgpu::TensorDmaMemoryAccessObservation &access) override {
      ++completions;
      EXPECT_EQ(access.pc, 0x1000u);
      wave_.report_instruction_execution_error(amdgpu::InstructionExecutionError::PluginFailure,
                                               "tensor completion failed");
    }
    void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &,
                                          amdgpu::Wavefront &) override {
      if (pc == 0x100c) {
        ++successors;
      }
    }
    uint32_t completions = 0;
    uint32_t successors = 0;

  private:
    amdgpu::Wavefront &wave_;
  };

  for (bool deferred : {false, true}) {
    SCOPED_TRACE(deferred);
    TranslatedPipelineContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    ASSERT_NE(context.wf, nullptr);
    const auto scope = make_tensor_statistics(*context.cu);
    context.wf->set_lds_base(context.cu->allocate_lds(256));
    context.wf->set_lds_size(256);
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto plugin = std::make_unique<FailingCompletionObserver>(*context.wf);
    auto *observer = plugin.get();
    ASSERT_TRUE(group->add(std::move(plugin)));
    context.sim.soc->set_plugin_group(group);
    context.external->store(
        0x1000, std::array<uint32_t, 4>{0xd0710001u, 0x7c000000u, 0x7c7c0c00u, S_ENDPGM_GFX12});
    context.external->store(0x2000, uint32_t{0x12345678});
    const uint32_t sgprs = context.wf->sgpr_alloc().base;
    const std::array<uint32_t, 4> group0{1, 0, 0x2000, 0x80000000u};
    const std::array<uint32_t, 8> group1{2u << 16, 1u << 16, 0, 1u << 16, 0, 0, 0, 0};
    for (uint32_t reg = 0; reg < group0.size(); ++reg) {
      context.cu->write_sgpr(sgprs + reg, group0[reg]);
    }
    for (uint32_t reg = 0; reg < group1.size(); ++reg) {
      context.cu->write_sgpr(sgprs + 12 + reg, group1[reg]);
    }
    context.wf->pc = 0x1000;
    context.wf->set_exec(1);
    uint32_t failures = 0;
    context.cu->set_execution_failure_handler([&](amdgpu::Wavefront &wf) {
      ++failures;
      EXPECT_EQ(wf.instruction_execution_error(), amdgpu::InstructionExecutionError::PluginFailure);
      return true;
    });
    if (deferred) {
      context.external->unavailable_read_call = 2;
    }
    testing::internal::CaptureStderr();
    static_cast<void>(context.cu->step());
    if (deferred) {
      EXPECT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
      EXPECT_EQ(failures, 0u);
    }
    static_cast<void>(context.cu->step());
    const std::string diagnostic = testing::internal::GetCapturedStderr();
    EXPECT_NE(diagnostic.find("at pc=0x1000"), std::string::npos) << diagnostic;
    EXPECT_EQ(read_tensor_statistic(scope->value, "accepted"), 1);
    EXPECT_EQ(read_tensor_statistic(scope->value, "failed"), 1);
    EXPECT_EQ(read_tensor_statistic(scope->value, "completed"), 0);
    EXPECT_EQ(read_tensor_statistic(scope->value, "pending"), 0);
    EXPECT_EQ(failures, 1u);
    EXPECT_EQ(observer->completions, 1u);
    EXPECT_EQ(observer->successors, 0u);
    EXPECT_TRUE(context.wf->is_halted());
    EXPECT_EQ(context.wf->lds().read32(context.wf->lds_base()), 0x12345678u);
  }
}

TEST(GpuVmPipeline, TranslatedTensorStoreResumesWithinAnElementWithoutResamplingLds) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_NE(context.wf, nullptr);
  context.wf->set_lds_base(context.cu->allocate_lds(256));
  context.wf->set_lds_size(256);
  context.external->translation_granule = 4096;

  constexpr uint64_t kCodeAddress = 0x1000;
  constexpr uint64_t kDataAddress = 0x2ffc;
  constexpr uint32_t kBarrierAddress = 64;
  constexpr std::array<uint64_t, 2> kSource{0x5566778811223344ull, 0xddeeff0099aabbccull};
  // The first i64 crosses a translation boundary halfway through.
  context.external->store(
      kCodeAddress, std::array<uint32_t, 4>{0xd0714001u, 0x7c000000u, 0x7c7c0c00u, S_ENDPGM_GFX12});
  const uint32_t sgprs = context.wf->sgpr_alloc().base;
  const std::array<uint32_t, 4> group0{1, 0, kDataAddress, 0x80000000u};
  const std::array<uint32_t, 8> group1{
      (3u << 16) | (1u << 18), (2u << 16) | (kBarrierAddress >> 3), 0, 2u << 16, 0, 0, 0, 0};
  for (uint32_t reg = 0; reg < group0.size(); ++reg) {
    context.cu->write_sgpr(sgprs + reg, group0[reg]);
  }
  for (uint32_t reg = 0; reg < group1.size(); ++reg) {
    context.cu->write_sgpr(sgprs + 12 + reg, group1[reg]);
  }
  const uint32_t lds_address = context.wf->lds_base();
  context.wf->lds().write64(lds_address, kSource[0]);
  context.wf->lds().write64(lds_address + 8, kSource[1]);
  context.wf->lds().write64(lds_address + kBarrierAddress, 0);
  context.wf->pc = kCodeAddress;
  context.wf->set_exec(1);
  context.external->unavailable_write_call = 2;

  EXPECT_TRUE(context.cu->step());
  ASSERT_EQ(context.wf->state(), amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(context.external->load<uint64_t>(kDataAddress), 0x11223344ull);
  EXPECT_EQ(context.external->load<uint64_t>(kDataAddress + 8), 0ull);
  EXPECT_EQ(context.wf->lds().read64(lds_address + kBarrierAddress), 0ull);
  context.wf->lds().write64(lds_address, UINT64_MAX);
  context.wf->lds().write64(lds_address + 8, UINT64_MAX);

  context.cu->step();
  EXPECT_TRUE(context.wf->wait_counters().empty());
  EXPECT_EQ(context.external->load<uint64_t>(kDataAddress), kSource[0]);
  EXPECT_EQ(context.external->load<uint64_t>(kDataAddress + 8), kSource[1]);
  EXPECT_EQ(context.wf->lds().read64(lds_address + kBarrierAddress),
            amdgpu::kLdsBarrierCellPhaseMask << amdgpu::kLdsBarrierCellPhaseShift);
  // Only the unavailable second half may be retried.
  ASSERT_EQ(context.external->write_history.size(), 4u);
  EXPECT_EQ(context.external->write_history[0].address, 0x2ffc);
  EXPECT_EQ(context.external->write_history[1].address, 0x3000);
  EXPECT_EQ(context.external->write_history[2].address, 0x3000);
  EXPECT_EQ(context.external->write_history[3].address, 0x3004);
}

TEST(GpuVmPipeline, TranslatedAtomicRetriesCompareExchangeContention) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kAddress = 0x408;
  constexpr uint64_t kInitial = 10;
  constexpr uint64_t kSource = 5;
  constexpr uint32_t kDestination = 26;
  context.external->store(kAddress, kInitial);
  context.external->forced_compare_exchange_misses = 1;

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = sizeof(uint64_t);
  state->num_elems = 1;
  state->is_load = true;
  state->atomic_op = amdgpu::AtomicOp::ADD;
  state->wf_size = context.wf->wf_size();
  state->exec_mask = 1;
  state->lane_mask = 1;
  state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
  state->per_lane_addr[0] = kAddress;
  state->store_data.resize(context.wf->wf_size() * sizeof(uint64_t));
  std::memcpy(state->store_data.data(), &kSource, sizeof(kSource));

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(state)), *context.wf),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(context.external->load<uint64_t>(kAddress), kInitial + 1 + kSource);
  const uint64_t returned = context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination, 0) |
                            (static_cast<uint64_t>(context.cu->read_vgpr(
                                 context.wf->vgpr_alloc().base + kDestination + 1, 0))
                             << 32);
  EXPECT_EQ(returned, kInitial + 1);
  EXPECT_EQ(context.external->atomic_load_calls, 1u);
  EXPECT_EQ(context.external->compare_exchange_calls, 2u);
  EXPECT_EQ(context.external->read_calls, 0u);
  EXPECT_EQ(context.external->write_calls, 0u);
}

TEST(GpuVmPipeline, AtomicPermissionFaultDoesNotReachPhysicalBacking) {
  TranslatedPipelineContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  ASSERT_TRUE(context.address_space);
  ASSERT_NE(context.wf, nullptr);

  constexpr uint64_t kAddress = 0x418;
  constexpr uint32_t kInitial = 10;
  constexpr uint32_t kSource = 7;
  constexpr uint32_t kDestination = 28;
  constexpr uint32_t kSentinel = 0x1234abcd;
  context.external->store(kAddress, kInitial);
  context.external->atomic_allowed_ = false;
  context.cu->write_vgpr(context.wf->vgpr_alloc().base + kDestination, 0, kSentinel);

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = sizeof(uint32_t);
  state->num_elems = 1;
  state->is_load = true;
  state->atomic_op = amdgpu::AtomicOp::ADD;
  state->wf_size = context.wf->wf_size();
  state->exec_mask = 1;
  state->lane_mask = 1;
  state->dst_reg_base = context.wf->vgpr_alloc().base + kDestination;
  state->per_lane_addr[0] = kAddress;
  state->store_data.resize(context.wf->wf_size() * sizeof(uint32_t));
  std::memcpy(state->store_data.data(), &kSource, sizeof(kSource));

  amdgpu::GlobalMemPipeline pipeline(&context.cu->l1_vector(), context.cu->l2());
  EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(std::move(state)), *context.wf),
            amdgpu::VmAccessOutcome::Faulted);
  EXPECT_EQ(context.external->load<uint32_t>(kAddress), kInitial);
  EXPECT_EQ(context.cu->read_vgpr(context.wf->vgpr_alloc().base + kDestination, 0), kSentinel);
  EXPECT_EQ(context.external->atomic_load_calls, 0u);
  EXPECT_EQ(context.external->compare_exchange_calls, 0u);
  EXPECT_TRUE(context.wf->wait_counters().empty());
}

/// @brief One host page mapped into a legacy address space as the KMD maps a USERPTR,
/// and a wave whose atomics on it take the legacy (cache-compatible) path.
class LegacyHostAtomicContext {
public:
  struct alignas(4096) HostPage {
    std::array<std::byte, 4096> bytes;
  };

  static constexpr uint32_t kVmid = 78;
  static constexpr uint64_t kBase = 0x200000;
  static constexpr uint32_t kVectorDestination = 12;
  static constexpr uint32_t kScalarDestination = 20;

  Gfx1250Sim sim;
  KfdProcess process{kVmid};
  std::unique_ptr<HostPage> page = std::make_unique<HostPage>();
  std::unique_ptr<amdgpu::LegacyGpuVmAdapter> adapter;
  amdgpu::AddressSpaceHandle address_space;
  amdgpu::ComputeUnitCore *cu = nullptr;
  amdgpu::Wavefront *wf = nullptr;
  std::unique_ptr<amdgpu::GlobalMemPipeline> vector_pipeline;
  std::unique_ptr<amdgpu::ScalarMemPipeline> scalar_pipeline;

  void initialize() {
    ASSERT_NO_FATAL_FAILURE(sim.initialize());
    process.map_pages(kBase, page->bytes.data(), page->bytes.size());
    adapter = std::make_unique<amdgpu::LegacyGpuVmAdapter>(sim.soc->gpu_vm(), sim.soc->memory());
    address_space = adapter->register_address_space(
        kVmid, &process.page_table_, &process.page_table_mutex_, process.page_table_generation());
    ASSERT_TRUE(address_space);
    cu = sim.cu();
    cu->set_gpu_vm(&sim.soc->gpu_vm());
    wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(kVmid);
    wf->set_address_space(address_space);
    wf->set_exec(lane_mask());
    vector_pipeline = std::make_unique<amdgpu::GlobalMemPipeline>(&cu->l1_vector(), cu->l2());
    scalar_pipeline = std::make_unique<amdgpu::ScalarMemPipeline>(&cu->l1_scalar());
  }

  template <typename T> std::atomic_ref<T> word() {
    return std::atomic_ref<T>(*reinterpret_cast<T *>(page->bytes.data()));
  }

  uint64_t lane_mask() const {
    return wf->wf_size() == 64 ? ~uint64_t{0} : (uint64_t{1} << wf->wf_size()) - 1;
  }

  /// @brief Apply @p operation with @p source on every lane, all at the page's first word,
  /// and append each lane's returned value to @p returned.
  template <typename T>
  void issue_vector_atomic(amdgpu::AtomicOp operation, T source, std::vector<T> &returned) {
    auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    state->elem_size = sizeof(T);
    state->num_elems = 1;
    state->is_load = true;
    state->atomic_op = operation;
    state->wf_size = wf->wf_size();
    state->exec_mask = lane_mask();
    state->lane_mask = lane_mask();
    state->dst_reg_base = wf->vgpr_alloc().base + kVectorDestination;
    state->store_data.resize(state->wf_size * sizeof(T));
    for (uint32_t lane = 0; lane < state->wf_size; ++lane) {
      state->per_lane_addr[lane] = kBase;
      std::memcpy(state->store_data.data() + lane * sizeof(T), &source, sizeof(T));
    }
    const uint32_t lanes = state->wf_size;
    ASSERT_EQ(vector_pipeline->issue(new TestMemoryInstruction(std::move(state)), *wf),
              amdgpu::VmAccessOutcome::Complete);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      uint64_t value = cu->read_vgpr(wf->vgpr_alloc().base + kVectorDestination, lane);
      if constexpr (sizeof(T) == sizeof(uint64_t)) {
        value |= static_cast<uint64_t>(
                     cu->read_vgpr(wf->vgpr_alloc().base + kVectorDestination + 1, lane))
                 << 32;
      }
      T typed;
      std::memcpy(&typed, &value, sizeof(T));
      returned.push_back(typed);
    }
  }

  /// @brief Apply a 64-bit scalar ADD of @p source at the page's first word and append
  /// the returned value to @p returned.
  void issue_scalar_add64(uint64_t source, std::vector<uint64_t> &returned) {
    auto state = std::make_unique<amdgpu::ScalarMemState>();
    state->addr = kBase;
    state->elem_size = sizeof(uint64_t);
    state->num_dwords = 2;
    state->is_load = true;
    state->atomic_op = amdgpu::AtomicOp::ADD;
    state->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, kScalarDestination, 2};
    std::memcpy(state->store_data, &source, sizeof(source));
    ASSERT_EQ(scalar_pipeline->issue(new TestMemoryInstruction(std::move(state)), *wf),
              amdgpu::VmAccessOutcome::Complete);
    const uint32_t base = wf->sgpr_alloc().base + kScalarDestination;
    returned.push_back(cu->read_sgpr_storage(base) |
                       static_cast<uint64_t>(cu->read_sgpr_storage(base + 1)) << 32);
  }
};

constexpr uint32_t kHostRaceThreads = 2;
/// Bounds each host thread's results; epoch bases in the exchange test stay below 2^24.
constexpr size_t kMaxHostOperations = size_t{1} << 20;
template <typename HostResult>
using HostRaceResults = std::array<std::vector<HostResult>, kHostRaceThreads>;

/// @brief Call @p gpu_step @p gpu_steps times on this thread while kHostRaceThreads host
/// threads call @p host_step(thread, iteration) until the simulator side finishes.
/// @details Threads are not pinned, so a non-atomic update can go unseen when they land on
/// different caches. Correct code never fails. A host thread stops early after
/// kMaxHostOperations operations.
/// @returns Each host thread's results, in its own order.
template <typename HostResult, typename GpuStep, typename HostStep>
HostRaceResults<HostResult> race_host_threads(uint32_t gpu_steps, GpuStep &&gpu_step,
                                              HostStep &&host_step) {
  HostRaceResults<HostResult> results;
  std::atomic<bool> done{false};
  std::latch start(kHostRaceThreads + 1);
  {
    std::vector<std::jthread> threads;
    threads.reserve(kHostRaceThreads);
    for (uint32_t thread = 0; thread < kHostRaceThreads; ++thread) {
      threads.emplace_back([&, thread] {
        std::vector<HostResult> &own = results[thread];
        start.arrive_and_wait();
        while (!done.load(std::memory_order_acquire) && own.size() < kMaxHostOperations) {
          own.push_back(host_step(thread, own.size()));
        }
      });
    }
    start.arrive_and_wait();
    for (uint32_t step = 0; step < gpu_steps && !testing::Test::HasFatalFailure(); ++step) {
      gpu_step();
    }
    done.store(true, std::memory_order_release);
  }
  return results;
}

/// @brief Check that the returned values of every +1 update of a word that started at 0
/// are 0 .. final-1, each once: no update was lost or applied to a stale value.
template <typename T>
void expect_every_increment_returned_once(std::vector<T> returned, uint64_t final_value) {
  std::ranges::sort(returned);
  EXPECT_EQ(final_value, returned.size())
      << returned.size() - std::min<uint64_t>(final_value, returned.size()) << " updates lost";
  for (size_t index = 0; index < returned.size(); ++index) {
    if (static_cast<uint64_t>(returned[index]) != index) {
      ADD_FAILURE() << "sorted returned value " << index << " is "
                    << static_cast<uint64_t>(returned[index]);
      return;
    }
  }
}

constexpr uint32_t kLegacyRaceIssues = 2000;

TEST(GpuVmPipeline, LegacyVectorAtomicAdd32IsAtomicAgainstHostFetchAdd) {
  LegacyHostAtomicContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  std::vector<uint32_t> returned;
  const HostRaceResults<uint32_t> host_results = race_host_threads<uint32_t>(
      kLegacyRaceIssues,
      [&] { context.issue_vector_atomic<uint32_t>(amdgpu::AtomicOp::ADD, 1, returned); },
      [&](uint32_t, size_t) { return context.word<uint32_t>().fetch_add(1); });
  ASSERT_FALSE(testing::Test::HasFatalFailure());
  for (const std::vector<uint32_t> &results : host_results) {
    returned.insert(returned.end(), results.begin(), results.end());
  }
  expect_every_increment_returned_once(std::move(returned), context.word<uint32_t>().load());
}

TEST(GpuVmPipeline, LegacyVectorAtomicFaddF32IsAtomicAgainstHostFetchAdd) {
  LegacyHostAtomicContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  std::vector<float> returned;
  std::vector<uint32_t> bits;
  const HostRaceResults<float> host_results = race_host_threads<float>(
      kLegacyRaceIssues,
      [&] {
        bits.clear();
        context.issue_vector_atomic<uint32_t>(amdgpu::AtomicOp::FADD, std::bit_cast<uint32_t>(1.0f),
                                              bits);
        for (uint32_t value : bits) {
          returned.push_back(std::bit_cast<float>(value));
        }
      },
      [&](uint32_t, size_t) { return context.word<float>().fetch_add(1.0f); });
  ASSERT_FALSE(testing::Test::HasFatalFailure());
  for (const std::vector<float> &results : host_results) {
    returned.insert(returned.end(), results.begin(), results.end());
  }
  // Every partial sum is an integer below 2^24, so each addition is exact.
  ASSERT_LT(returned.size(), size_t{1} << 24);
  expect_every_increment_returned_once(std::move(returned),
                                       static_cast<uint64_t>(context.word<float>().load()));
}

TEST(GpuVmPipeline, LegacyScalarAtomicAdd64IsAtomicAgainstHostFetchAdd) {
  LegacyHostAtomicContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  std::vector<uint64_t> returned;
  const HostRaceResults<uint64_t> host_results = race_host_threads<uint64_t>(
      kLegacyRaceIssues * 8, [&] { context.issue_scalar_add64(1, returned); },
      [&](uint32_t, size_t) { return context.word<uint64_t>().fetch_add(1); });
  ASSERT_FALSE(testing::Test::HasFatalFailure());
  for (const std::vector<uint64_t> &results : host_results) {
    returned.insert(returned.end(), results.begin(), results.end());
  }
  expect_every_increment_returned_once(std::move(returned), context.word<uint64_t>().load());
}

TEST(GpuVmPipeline, LegacyPm4AtomicMemIsAtomicAgainstHostFetchAdd) {
  constexpr uint32_t kPacketsPerSubmission = 100;
  constexpr uint32_t kSubmissions = 200;
  constexpr uint64_t kCommandOffset = 0x100;
  for (uint32_t width : {4u, 8u}) {
    SCOPED_TRACE(width);
    LegacyHostAtomicContext context;
    ASSERT_NO_FATAL_FAILURE(context.initialize());
    // ATOMIC_MEM ADD (operation 15; bit 5 selects 64 bits) of 1 at the page's first word.
    const std::array<uint32_t, 9> packet = {0xc0071e00u,
                                            15u | (width == 8 ? 0x20u : 0u),
                                            static_cast<uint32_t>(LegacyHostAtomicContext::kBase),
                                            0u,
                                            1u,
                                            0u,
                                            0u,
                                            0u,
                                            0u};
    std::vector<uint32_t> commands;
    for (uint32_t index = 0; index < kPacketsPerSubmission; ++index) {
      commands.insert(commands.end(), packet.begin(), packet.end());
    }
    const size_t command_bytes = commands.size() * sizeof(uint32_t);
    ASSERT_LE(kCommandOffset + command_bytes, context.page->bytes.size());
    std::memcpy(context.page->bytes.data() + kCommandOffset, commands.data(), command_bytes);

    amdgpu::ComputeQueueRecord queue;
    queue.address_space = context.address_space;
    queue.process_id = LegacyHostAtomicContext::kVmid;
    queue.packet_format = amdgpu::QueuePacketFormat::Pm4;
    queue.submission_queue = true;
    amdgpu::Pm4ExecutionContext cp;
    cp.arch = rocjitsu::IsaFamily::Cdna5;
    cp.flush_caches = [] { return amdgpu::VmAccessOutcome::Complete; };
    cp.wake = [] {};
    cp.retry = [] { ADD_FAILURE() << "unexpected PM4 retry"; };
    cp.fault_queue = [&] {
      queue.faulted = true;
      ADD_FAILURE() << "PM4 queue faulted";
    };
    cp.dispatch = [](const std::array<uint32_t, 4> &, util::DiagnosticEmitter) {
      ADD_FAILURE() << "unexpected PM4 dispatch";
      return util::Result::failure();
    };
    cp.reset_gds_wave_id = [] {};

    uint32_t completed = 0;
    const HostRaceResults<uint64_t> host_results = race_host_threads<uint64_t>(
        kSubmissions,
        [&] {
          amdgpu::Pm4Submission submission;
          submission.buffers.push_back({.address = LegacyHostAtomicContext::kBase + kCommandOffset,
                                        .dwords = static_cast<uint32_t>(commands.size())});
          submission.complete = [&](bool success) {
            if (success) {
              ++completed;
            }
          };
          queue.commands.submissions.push_back(std::move(submission));
          amdgpu::process_pm4_packets(queue, &context.sim.soc->gpu_vm(), cp);
          ASSERT_TRUE(queue.commands.submissions.empty());
        },
        [&](uint32_t, size_t) -> uint64_t {
          return width == 8 ? context.word<uint64_t>().fetch_add(1)
                            : context.word<uint32_t>().fetch_add(1);
        });
    ASSERT_FALSE(testing::Test::HasFatalFailure());
    EXPECT_EQ(completed, kSubmissions);
    uint64_t expected = uint64_t{kSubmissions} * kPacketsPerSubmission;
    for (const std::vector<uint64_t> &results : host_results) {
      expected += results.size();
    }
    const uint64_t final_value =
        width == 8 ? context.word<uint64_t>().load() : context.word<uint32_t>().load();
    EXPECT_EQ(final_value, expected)
        << expected - std::min(final_value, expected) << " updates lost";
  }
}

TEST(GpuVmPipeline, LegacyVectorAtomicAdd64IsAtomicAgainstHostExchange) {
  // Host threads exchange the word for a fresh epoch base while every lane adds 1.
  // Epoch bases differ above bit 40; counts stay below it.
  constexpr uint32_t kEpochShift = 40;
  LegacyHostAtomicContext context;
  ASSERT_NO_FATAL_FAILURE(context.initialize());
  std::vector<uint64_t> gpu_returned;
  const HostRaceResults<uint64_t> host_results = race_host_threads<uint64_t>(
      kLegacyRaceIssues,
      [&] { context.issue_vector_atomic<uint64_t>(amdgpu::AtomicOp::ADD, 1, gpu_returned); },
      [&](uint32_t thread, size_t iteration) {
        const uint64_t base = (static_cast<uint64_t>(iteration) * kHostRaceThreads + thread + 1)
                              << kEpochShift;
        return context.word<uint64_t>().exchange(base);
      });
  ASSERT_FALSE(testing::Test::HasFatalFailure());

  // Each epoch, the initial one included, is closed exactly once: by the exchange that
  // replaced it or, for the last, by the final value. The closing value counts its adds.
  std::map<uint64_t, uint64_t> closing_counts;
  size_t epochs = 1;
  auto close = [&](uint64_t value) {
    const uint64_t base = value >> kEpochShift << kEpochShift;
    EXPECT_TRUE(closing_counts.emplace(base, value - base).second)
        << "epoch " << (base >> kEpochShift) << " closed twice";
  };
  for (const std::vector<uint64_t> &replaced : host_results) {
    epochs += replaced.size();
    for (uint64_t value : replaced) {
      close(value);
    }
  }
  close(context.word<uint64_t>().load());
  EXPECT_EQ(closing_counts.size(), epochs) << "an exchange was lost";

  std::vector<uint64_t> expected;
  for (const auto &[base, count] : closing_counts) {
    for (uint64_t offset = 0; offset < count; ++offset) {
      expected.push_back(base + offset);
    }
  }
  std::ranges::sort(gpu_returned);
  EXPECT_EQ(expected.size(), gpu_returned.size());
  EXPECT_TRUE(expected == gpu_returned) << "GPU returned values do not match the epoch counts";
}

} // namespace
