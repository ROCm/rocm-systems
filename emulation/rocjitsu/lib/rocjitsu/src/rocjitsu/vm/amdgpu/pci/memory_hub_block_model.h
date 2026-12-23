// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file memory_hub_block_model.h
/// @brief A memory hub's VMID-0 configuration and invalidation engines.
///
/// @details A flush writes an engine's request register and polls its
/// acknowledge register for the bit of the VMID being flushed. Nothing else
/// reports the flush finishing, so an unanswered step is not a missing register
/// but a stall of the driver's whole timeout, once per flush -- about nine
/// seconds each, and eighty-eight seconds of one boot before it was answered.
/// VMID-0 requests publish the pending page-table root and aperture into the
/// shared GPU VM before the acknowledge bit becomes visible.
///
/// Each hub's discovery version selects its own register layout and
/// capabilities. The invalidation and VM publication paths are shared.

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace rocjitsu {

class AtHubBlockModel;
class SoC;

struct HubInvalidationLayout;

/// @brief The invalidation engines of one published hub record.
class MemoryHubBlockModel final : public IpBlockModel {
public:
  /// @brief Model @p block, when its version has a known register layout.
  ///
  /// @param[in] block The published GC or MMHUB record.
  /// @param[in] registers Window onto that record's registers.
  /// @returns The model, or nullptr for a version with no known layout, which
  ///          has been reported. A device whose flush handshakes cannot be
  ///          answered looks correct right up until the driver waits on one, so
  ///          the caller is expected to refuse rather than carry on.
  [[nodiscard]] static std::unique_ptr<MemoryHubBlockModel>
  create(const IpBlock &block, const HubInvalidationLayout &layout, IpRegisterWindow registers);

  [[nodiscard]] std::vector<RegisterClaim> claims() const override;
  bool reset() override;
  /// @brief Only the invalidation handshake is accessible to the KIQ.
  [[nodiscard]] bool is_invalidation_request(uint64_t byte_offset) const;
  [[nodiscard]] bool is_invalidation_acknowledgement(uint64_t byte_offset) const;
  void attach_at_hub(AtHubBlockModel *hub) { at_hub_ = hub; }
  void attach_soc(SoC *soc, uint32_t vram_megabytes) {
    soc_ = soc;
    vram_megabytes_ = vram_megabytes;
  }
  [[nodiscard]] std::function<void()> begin_register_write(uint64_t byte_offset, uint32_t,
                                                           PciMemoryAccess &memory) override;

private:
  MemoryHubBlockModel(std::string what, IpRegisterWindow registers,
                      const HubInvalidationLayout &layout);

  [[nodiscard]] amdgpu::GartConfig gart_config() const;
  [[nodiscard]] bool publish_gart(PciMemoryAccess &memory, const amdgpu::GartConfig &config);
  [[nodiscard]] bool apply_gart(PciMemoryAccess &memory, const amdgpu::GartConfig &config,
                                uint64_t sequence, uint64_t generation, bool enabled);
  // The BAR takes only ack_mutex_. Revocation runs under gart_mutex_ on the owner.
  std::mutex ack_mutex_;
  std::mutex gart_mutex_;
  uint64_t next_sequence_ = 0;
  uint64_t control_generation_ = 0;
  uint64_t last_gart_operation_ = 0;
  uint64_t disabled_generation_ = 0;
  std::optional<amdgpu::GartConfig> last_flushed_gart_;
  static constexpr uint32_t kInvalidationEngines = 18;
  std::array<std::array<uint64_t, 16>, kInvalidationEngines> ack_sequences_{};
  const HubInvalidationLayout *layout_;
  SoC *soc_ = nullptr;
  uint32_t vram_megabytes_ = 0;
  AtHubBlockModel *at_hub_ = nullptr;
};

} // namespace rocjitsu
