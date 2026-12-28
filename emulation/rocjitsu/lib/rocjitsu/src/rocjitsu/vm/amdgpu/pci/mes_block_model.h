// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file mes_block_model.h
/// @brief MMIO and doorbell adapter for the SoC-owned MES engine.

#pragma once

#include "rocjitsu/vm/amdgpu/interrupt_sink.h"
#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace rocjitsu::amdgpu {
class MesEngine;
struct ComputeHqd;
class SdmaQueueBindingFactory;
} // namespace rocjitsu::amdgpu

namespace rocjitsu {

/// @brief Kernel HQD, pointer registers and writable ranges for one GC revision.
struct MesRegisterLayout {
  uint32_t queue_segment;
  uint32_t queue_active;
  uint32_t read_pointer;
  uint32_t write_pointer_low;
  std::span<const RegisterClaim> writable;
  uint8_t compute_vmid;
  uint8_t fault_vmid;
  uint8_t interrupt_node;
};

/// @brief Adapts PCI register and doorbell accesses to the shared MES engine.
class MesBlockModel final : public IpBlockModel {
public:
  /// @brief Attach the register layout selected by the discovered GC revision.
  MesBlockModel(IpRegisterWindow registers, MesRegisterLayout layout);

  void set_interrupt_identity(InterruptEntry &entry, uint32_t pasid, bool fault) const {
    entry.pasid = static_cast<uint16_t>(pasid);
    entry.vmid = fault ? layout_.fault_vmid : layout_.compute_vmid;
    entry.node_id = layout_.interrupt_node;
  }

  /// @brief Return the register ranges owned by this adapter.
  [[nodiscard]] std::vector<RegisterClaim> claims() const override;
  /// @brief Restore the adapter's register-visible state to reset defaults.
  bool reset() override;

  /// @brief Connect this MMIO adapter to the SoC-owned MES engine and shared services.
  /// @returns false when the core engine is already attached to another frontend.
  [[nodiscard]] bool
  attach_engine(amdgpu::MesEngine &engine,
                std::shared_ptr<amdgpu::SdmaQueueBindingFactory> sdma_queue_binding_factory,
                amdgpu::InterruptSink interrupt_sink,
                std::function<amdgpu::InterruptSubscription()> make_vm_fault_subscription);
  /// @brief Disconnect the adapter after its queues and retry journals have drained.
  [[nodiscard]] bool detach_engine();
  /// @brief Request destruction of all queues created through this adapter.
  [[nodiscard]] bool teardown_queues();

  /// @brief Decode a trapped doorbell and delegate its semantics to the core engine.
  [[nodiscard]] DoorbellDisposition observe_doorbell_write(uint64_t byte_offset, uint64_t value,
                                                           std::size_t width,
                                                           PciMemoryAccess &memory) override;

private:
  [[nodiscard]] amdgpu::ComputeHqd kernel_queue() const;
  void update_kernel_queue_pointers(uint64_t read_pointer, uint64_t write_pointer);

  MesRegisterLayout layout_;
  amdgpu::MesEngine *engine_ = nullptr;
};

} // namespace rocjitsu
