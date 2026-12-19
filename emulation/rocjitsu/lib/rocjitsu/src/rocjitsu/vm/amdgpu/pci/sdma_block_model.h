// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file sdma_block_model.h
/// @brief Firmware-free SDMA startup registers.

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"
#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"
#include "rocjitsu/vm/amdgpu/queue_registers.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace rocjitsu {

class SoC;
class SdmaRegisterLayout;

/// @brief Publish an SDMA consumer cursor to the register pair relative to RB_CNTL.
void write_sdma_read_pointer(IpRegisterWindow &registers, uint32_t control, uint64_t cursor);

namespace amdgpu {
class SdmaQueueBindingFactory;
enum class QueueSubmissionStatus : uint8_t;
} // namespace amdgpu

/// @brief The SDMA status needed after the driver primes its synthetic ucode.
class SdmaBlockModel final : public IpBlockModel {
public:
  [[nodiscard]] static std::unique_ptr<SdmaBlockModel> create(const SdmaRegisterLayout &layout,
                                                              const IpBlock &block,
                                                              const IpDiscoverySpec &discovery,
                                                              IpRegisterWindow registers);

  [[nodiscard]] std::vector<RegisterClaim> claims() const override;
  bool reset() override;
  /// @brief Release all retained queue execution and VM-access state.
  void teardown_queues();
  void attach_soc(SoC *soc) { soc_ = soc; }
  void
  attach_queue_binding_factory(std::shared_ptr<amdgpu::SdmaQueueBindingFactory> binding_factory) {
    queue_binding_factory_ = std::move(binding_factory);
  }
  /// @brief Encode a TRAP for this version's interrupt client and ring.
  [[nodiscard]] std::optional<InterruptEntry> trap(uint32_t engine, uint8_t vmid, uint16_t pasid,
                                                   uint32_t context) const;
  /// @brief Track RB_ENABLE edges under the PCI register lock. Return the
  /// engine on a falling edge so its binding can be drained outside the lock.
  [[nodiscard]] std::optional<uint32_t> observe_ring_control(uint64_t byte_offset);
  [[nodiscard]] amdgpu::QueueHandle ring_handle(uint32_t engine) const;
  /// @brief Remove only the binding whose worker and callbacks have drained.
  void finish_disable(uint32_t engine, amdgpu::QueueHandle handle);
  /// @brief Identify the register queue being bound on the PCI owner thread.
  [[nodiscard]] std::optional<uint64_t> bound_ring_generation(uint32_t engine) const;
  /// @brief Publish asynchronous scheduler progress on the PCI owner thread.
  void update_queue_progress(uint32_t engine, uint64_t generation, uint64_t consumer_cursor,
                             bool terminal);
  /// @brief Record which ring configurations existed when the guest rang the doorbell.
  [[nodiscard]] std::array<uint64_t, 2> ring_generations() const {
    return {ring_generations_[0].load(), ring_generations_[1].load()};
  }
  /// @brief Submit a deferred notification only to a ring enabled before its admission.
  [[nodiscard]] DoorbellDisposition submit_doorbell(uint64_t byte_offset, uint64_t value,
                                                    std::size_t width,
                                                    const std::array<uint64_t, 2> &generations);

private:
  class Queue {
  public:
    uint64_t generation = 0;
    amdgpu::SdmaRing ring;
    uint32_t register_offset = 0;
    uint32_t process_id = 0;
    uint32_t engine = 0;
    bool faulted = false;
    amdgpu::AddressSpaceHandle address_space;
    amdgpu::QueueHandle queue_handle;
    std::optional<uint64_t> initial_read_pointer = std::nullopt;
  };

  SdmaBlockModel(IpRegisterWindow registers, const SdmaRegisterLayout &layout);

  [[nodiscard]] Queue configured_queue(uint32_t engine) const;
  [[nodiscard]] amdgpu::QueueSubmissionStatus process_queue(Queue &queue, uint64_t write_pointer);
  const SdmaRegisterLayout &layout_;
  std::array<std::optional<Queue>, 2> register_queues_;
  // The VFIO register callback can run on a different thread from the doorbell owner.
  std::array<std::atomic<uint64_t>, 2> ring_generations_{};

  SoC *soc_ = nullptr;
  std::shared_ptr<amdgpu::SdmaQueueBindingFactory> queue_binding_factory_;
};

} // namespace rocjitsu
