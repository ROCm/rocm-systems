// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file at_hub_block_model.h
/// @brief Direct KFD mappings between hardware VMIDs and process address spaces.

#pragma once

#include "rocjitsu/vm/amdgpu/interrupt_sink.h"
#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"

#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

namespace rocjitsu {

/// @brief Direct ATHUB mappings between hardware VMIDs and process address spaces.
/// @details Both CP and SDMA retain the handle published for a VMID.
/// A PASID is an interrupt and invalidation selector, never a VMID.
class AtHubBlockModel final : public IpBlockModel {
public:
  struct Binding {
    uint16_t pasid = 0;
    amdgpu::AddressSpaceHandle address_space{};
  };

  AtHubBlockModel(IpRegisterWindow registers, const AtHubRegisterLayout &layout);
  [[nodiscard]] std::vector<RegisterClaim> claims() const override;
  bool reset() override;
  void attach(amdgpu::GpuVm *vm, PciMemoryAccess *memory, amdgpu::InterruptSink sink);
  [[nodiscard]] std::function<void()> begin_register_write(uint64_t byte_offset, uint32_t,
                                                           PciMemoryAccess &memory) override;

  /// @brief Stage the GFXHUB root for first use or a matching invalidation.
  void stage_root(uint32_t vmid, uint64_t root);
  struct Flush {
    uint32_t vmid;
    uint16_t pasid;
    uint64_t root;
    uint64_t mapping_revision;
    uint64_t sequence;
  };
  [[nodiscard]] std::vector<Flush> capture_flush(uint32_t vmids,
                                                 std::optional<uint16_t> pasid = std::nullopt);
  [[nodiscard]] bool invalidate(const Flush &flush);
  [[nodiscard]] bool invalidate_pasid(uint16_t pasid);
  /// @brief A first queue can activate before the first PASID flush. No
  /// translations are cached until then. Later root changes require a flush.
  [[nodiscard]] Binding binding(uint32_t vmid) const;
  [[nodiscard]] Binding bind_queue(uint32_t vmid);
  [[nodiscard]] amdgpu::InterruptSink interrupt_sink() const { return sink_; }
  /// @brief Called after all queues have drained, before reset or detach.
  [[nodiscard]] bool teardown();

private:
  const AtHubRegisterLayout &layout_;

  struct Context {
    Binding binding{};
    uint64_t applied_mapping = 0;
    uint64_t last_flush = 0;
    std::optional<uint64_t> last_flushed_root;
    uint64_t published_root = 0;
  };

  void map(uint32_t vmid, uint16_t pasid, uint64_t revision);
  [[nodiscard]] bool map_locked(uint32_t vmid, uint16_t pasid, uint64_t revision);
  [[nodiscard]] bool publish_locked(const Flush &flush);
  [[nodiscard]] bool publish_root_locked(uint32_t vmid, uint64_t root);

  amdgpu::GpuVm *vm_ = nullptr;
  PciMemoryAccess *memory_ = nullptr;
  amdgpu::InterruptSink sink_;
  mutable std::mutex mutex_;
  std::vector<Context> contexts_;
  // Never hold this short status lock across a VM operation. Register
  // callbacks can hold the VFIO lock needed by an in-flight translation.
  std::mutex status_mutex_;
  struct ProgrammedContext {
    uint64_t root = 0;
    uint64_t mapping_revision = 0;
    uint16_t pasid = 0;
  };
  std::vector<ProgrammedContext> programmed_;
  uint64_t flush_sequence_ = 0;
  uint32_t status_ = 0;
};

} // namespace rocjitsu
