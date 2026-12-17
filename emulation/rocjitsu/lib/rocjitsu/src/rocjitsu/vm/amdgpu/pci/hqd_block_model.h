// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file hqd_block_model.h
/// @brief Register-programmed hardware compute queues.

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"
#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4_packet_types.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu {

class AtHubBlockModel;
class MemoryHubBlockModel;
class SoC;

/// A PCI notification retains the binding captured at admission through delivery.
struct HqdDoorbellBinding {
  amdgpu::QueueHandle handle;
  bool user_queue;
};

/// @brief Decode the HQD selected by GRBM_GFX_CNTL on one compute complex.
/// @details This block owns register banks and the binding of doorbells to
/// hardware queues. CP owns execution and cursor writeback through the same
/// queue registry used for firmware-scheduled work.
class HqdBlockModel final : public IpBlockModel, private amdgpu::Pm4KernelInterface {
public:
  HqdBlockModel(IpRegisterWindow registers, const HqdRegisterLayout &layout);
  [[nodiscard]] std::vector<RegisterClaim> claims() const override;
  bool reset() override;
  void attach_soc(SoC *soc, PciMemoryAccess *memory, std::function<void()> wake = {}) {
    wake_owner_ = std::move(wake);
    soc_ = soc;
    memory_ = memory;
  }
  [[nodiscard]] uint8_t interrupt_node() const { return layout_.interrupt_node; }
  void attach_at_hub(AtHubBlockModel *hub) { at_hub_ = hub; }
  void attach_hub(const MemoryHubBlockModel &hub) { hubs_.push_back(&hub); }

  /// @brief Capture the register change under the PCI command lock. The
  /// returned completion must run outside both that lock and the VFIO lock.
  [[nodiscard]] std::function<void()> begin_register_write(uint64_t byte_offset, uint32_t,
                                                           PciMemoryAccess &memory) override;
  /// @brief Capture the generation-checked binding at doorbell admission.
  [[nodiscard]] std::shared_ptr<const HqdDoorbellBinding>
  doorbell_queue(uint64_t byte_offset) const;
  [[nodiscard]] DoorbellDisposition submit(amdgpu::QueueHandle queue, uint64_t producer,
                                           std::size_t width);
  /// @brief Called only after frontend admission and its completions drain.
  [[nodiscard]] bool teardown_queues();
  /// Retry drains that retained a live queue for outstanding CP publications.
  [[nodiscard]] bool retry_dequeues();

private:
  const HqdRegisterLayout &layout_;

  struct Configuration {
    amdgpu::ComputeHqd ring;
    uint64_t mqd_base;
    uint32_t vmid;
    uint32_t control;
    bool aql;
    uint32_t read_pointer;
    uint64_t cursor_revision;
    bool poll_producer;
  };

  struct Pm4QueueIdentity {
    uint16_t pasid;
    uint64_t mqd_base;
    amdgpu::QueueRingLayout ring;
    friend bool operator==(const Pm4QueueIdentity &, const Pm4QueueIdentity &) = default;
  };

  struct Slot {
    uint64_t revision = 0;
    uint64_t cursor_revision = 0;
    bool enabled = false;
    bool poll_producer = false;
    bool drain_pending = false;
    bool close_failed = false;
    std::shared_ptr<const HqdDoorbellBinding> binding;
    std::optional<uint32_t> doorbell;
    std::optional<Pm4QueueIdentity> pm4_identity;
    std::shared_ptr<amdgpu::Pm4RingCheckpoint> pm4_checkpoint;
  };

  void select(uint32_t selector);
  void write_slot(uint32_t index, uint32_t reg, uint32_t value);
  [[nodiscard]] bool update_binding(uint32_t slot, uint64_t revision, Configuration state,
                                    amdgpu::QueueCloseMode mode);
  [[nodiscard]] amdgpu::QueueHandle bind(uint32_t slot, const Configuration &state);
  [[nodiscard]] amdgpu::QueueCloseStatus close(amdgpu::QueueHandle handle,
                                               amdgpu::QueueCloseMode mode);
  std::function<void()> wake_owner_;

  bool invalidate_tlbs(uint16_t pasid) override;
  bool write_register(uint32_t dword, uint32_t value) override;
  bool read_register(uint32_t dword, uint32_t &value) override;

  AtHubBlockModel *at_hub_ = nullptr;
  SoC *soc_ = nullptr;
  PciMemoryAccess *memory_ = nullptr;
  std::vector<const MemoryHubBlockModel *> hubs_;
  // Serializes completion work without blocking register selection or a
  // doorbell lookup on a CP lock. Neither operation acquires binding_mutex_.
  std::mutex binding_mutex_;
  mutable std::mutex slots_mutex_;
  std::vector<Slot> slots_;
  // Contiguous register banks allocated once when the block is constructed.
  std::vector<uint32_t> values_;
  [[nodiscard]] std::span<uint32_t> bank(uint32_t slot);
  std::optional<uint32_t> selected_;
};

} // namespace rocjitsu
