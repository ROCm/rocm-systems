// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file sdma_user_queue_block_model.h
/// @brief Direct SDMA user queues.

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"
#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"
#include "rocjitsu/vm/amdgpu/queue_registers.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace rocjitsu {

class AtHubBlockModel;
class SoC;

/// @brief The RLC register banks programmed by KFD without a firmware scheduler.
/// @details The SDMA scheduler owns packet execution and memory writeback.
/// This block owns the binding, read cursor shadow and IDLE handshake.
class SdmaUserQueueBlockModel final : public IpBlockModel {
public:
  SdmaUserQueueBlockModel(IpRegisterWindow registers, const SdmaUserQueueRegisterLayout &layout);
  [[nodiscard]] std::vector<RegisterClaim> claims() const override;
  bool reset() override;
  void attach(SoC *soc, AtHubBlockModel *hub, std::shared_ptr<amdgpu::QueueBindingFactory> factory);
  [[nodiscard]] bool teardown_queues();

  [[nodiscard]] std::function<void()> begin_register_write(uint64_t byte_offset, uint32_t value,
                                                           PciMemoryAccess &) override;
  /// An empty optional requests a GPU retry before the BAR store commits.
  [[nodiscard]] std::optional<amdgpu::QueueHandle>
  capture_doorbell(uint64_t offset, uint64_t value, std::size_t width, bool gpu_issuer);
  [[nodiscard]] DoorbellDisposition submit_doorbell(amdgpu::QueueHandle handle, uint64_t offset,
                                                    uint64_t value, std::size_t width);
  [[nodiscard]] std::optional<uint64_t> binding_generation(uint32_t queue_id) const;
  void update_progress(uint32_t queue_id, uint64_t generation, uint64_t cursor);
  [[nodiscard]] uint8_t ring_id(uint32_t queue_id) const;

private:
  const SdmaUserQueueRegisterLayout &layout_;

  enum class Phase { Idle, Binding, Active, Retiring };
  // KFD reserves an engine and RLC slot for a queue across eviction.
  struct QueueIdentity {
    amdgpu::AddressSpaceHandle address_space{};
    uint32_t doorbell = 0;
    uint64_t ring_base = 0;
    uint64_t read_pointer_address = 0;
    uint32_t ring_bytes = 0;
    bool operator==(const QueueIdentity &) const = default;
  };
  struct Slot {
    uint64_t generation = 0;
    Phase phase = Phase::Idle;
    amdgpu::QueueHandle handle{};
    std::optional<uint32_t> doorbell;
    uint64_t pending_producer = 0;
    QueueIdentity identity{};
    amdgpu::QueuePreemptionState preemption{};
  };
  struct Config {
    uint32_t vmid;
    amdgpu::SdmaRing ring;
    uint64_t producer;
  };

  void bind(uint32_t index, uint64_t generation, Config config);
  void retire(uint32_t index, uint64_t generation);
  void publish_cursor(uint32_t index, uint64_t cursor);

  SoC *soc_ = nullptr;
  AtHubBlockModel *hub_ = nullptr;
  std::shared_ptr<amdgpu::QueueBindingFactory> factory_;
  // BAR callbacks only need the short slot lock. VM and scheduler calls
  // happen in completions under binding_mutex_ with the slot lock released.
  std::mutex binding_mutex_;
  mutable std::mutex slots_mutex_;
  std::vector<Slot> slots_;
};

} // namespace rocjitsu
