// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/memory_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"

#include "rocjitsu/vm/amdgpu/pci/at_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/physical_memory_access.h"
#include "rocjitsu/vm/soc.h"

#include "util/log.h"

#include <array>
#include <bit>
#include <format>
#include <utility>

namespace rocjitsu {
namespace {

/// @brief The segment every offset below is measured from, its `_BASE_IDX`.
constexpr uint32_t kHubSegment = 0;

/// @brief Registers between one invalidation engine and the next.
constexpr uint32_t kInvalidationEngineStride = 1;

/// @brief Value a semaphore reads as when the acquire has been granted.
///
/// @details The selected GC 12.1 driver writes the request and polls the
/// acknowledge without acquiring the semaphore. The model returns an
/// uncontended engine-ready value for register reads. If a driver or
/// packet path starts acquiring an engine, this must become a stateful
/// arbiter before that path is supported; merely echoing a release write would
/// make a later acquire stall.
constexpr uint32_t kInvalidationSemaphoreHeld = 0x1;

/// @brief VMID bits carried in an invalidation request and acknowledgement.
///
/// @details VMID-0 is completed only after its pending translator has been
/// published. The direct AT hub mapping also fences process translation updates
/// for the selected nonzero VMIDs before acknowledging them.
constexpr uint32_t kVmidRequestMask = 0xffff;

/// @brief One of the three register blocks an engine's handshake spans.
struct EngineBlock {
  uint32_t first_dword = 0; ///< Engine 0's register, from the block's first segment.
  uint32_t value = 0;       ///< What every engine's register starts at.
  bool read_only = false;   ///< Whether it answers reads and ignores writes.
};

/// @brief The three blocks of @p layout, in the order an engine uses them.
[[nodiscard]] std::array<EngineBlock, 3> engine_blocks(const HubInvalidationLayout &layout) {
  return {EngineBlock{layout.semaphore, kInvalidationSemaphoreHeld, true},
          EngineBlock{layout.request, 0, false}, EngineBlock{layout.acknowledge, 0, true}};
}

uint64_t join(uint32_t low, uint32_t high) {
  return static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
}

} // namespace

MemoryHubBlockModel::MemoryHubBlockModel(std::string what, IpRegisterWindow registers,
                                         const HubInvalidationLayout &layout)
    : IpBlockModel(std::move(what), std::move(registers)), layout_(&layout) {}

std::unique_ptr<MemoryHubBlockModel>
MemoryHubBlockModel::create(const IpBlock &block, const HubInvalidationLayout &layout,
                            IpRegisterWindow registers) {
  if (layout.version.matches(block)) {
    // Named by hardware id rather than by a friendly word, because the two
    // hubs are the same model and a diagnostic naming one of them has to say
    // which record it came from.
    return std::unique_ptr<MemoryHubBlockModel>(new MemoryHubBlockModel(
        std::format("the memory hub of hardware id {}", static_cast<uint16_t>(block.hardware_id)),
        std::move(registers), layout));
  }
  util::Logger::warn(std::format(
      "{}: no invalidation-register layout is known for hardware id {} version {}.{}.{}, and "
      "answering with another version's addresses would leave the driver polling registers "
      "this device never defined",
      registers.owner(), static_cast<uint16_t>(block.hardware_id), block.major, block.minor,
      block.revision));
  return nullptr;
}

std::vector<RegisterClaim> MemoryHubBlockModel::claims() const {
  std::vector<RegisterClaim> claimed;
  for (const EngineBlock &block : engine_blocks(*layout_)) {
    claimed.push_back({.segment_index = kHubSegment,
                       .first_dword = block.first_dword,
                       .count = kInvalidationEngines * kInvalidationEngineStride});
  }
  for (const uint32_t config : {layout_->page_table_base_low, layout_->page_table_base_high,
                                layout_->page_table_start_low, layout_->page_table_start_high,
                                layout_->page_table_end_low, layout_->page_table_end_high}) {
    claimed.push_back({.segment_index = kHubSegment, .first_dword = config, .count = 1});
  }
  if (layout_->contexts > 1) {
    claimed.push_back({kHubSegment, layout_->page_table_base_low + 2, (layout_->contexts - 1) * 2});
  }
  if (layout_->context_control != 0) {
    claimed.push_back({kHubSegment, layout_->context_control, 1});
  }
  if (layout_->framebuffer_top) {
    claimed.push_back({kHubSegment, layout_->framebuffer_top, 1});
  }
  return claimed;
}

bool MemoryHubBlockModel::reset() {
  // The blocks sit back to back, so a wrong engine count does not overrun the
  // aperture -- it silently writes one block's registers over the next one's,
  // and the flush the overwritten register served stalls again.
  const uint32_t span = kInvalidationEngines * kInvalidationEngineStride;
  if (layout_->semaphore + span > layout_->request ||
      layout_->request + span > layout_->acknowledge) {
    util::Logger::warn(
        std::format("{}: {} invalidation engines do not fit between the semaphore, request and "
                    "acknowledge blocks of this hub's registers",
                    registers_.owner(), kInvalidationEngines));
    return false;
  }

  const std::array<EngineBlock, 3> blocks = engine_blocks(*layout_);
  for (uint32_t engine = 0; engine < kInvalidationEngines; ++engine) {
    const uint32_t offset = engine * kInvalidationEngineStride;
    // A hub whose registers fall outside the aperture is reached through an
    // indirect window this device does not model, so there is nothing to define
    // and defining it would corrupt an unrelated register. Addresses rise with
    // the engine, so no later engine is in range once one is not.
    //
    // Every block is tested rather than the last one alone. Every layout known
    // today puts the acknowledge highest, but that is a property of those
    // layouts and not of the hardware, and a layout ordered otherwise would pass
    // a check on the acknowledge while its semaphore sat outside the aperture.
    for (const EngineBlock &block : blocks) {
      if (!registers_.resolve(kHubSegment, block.first_dword + offset).has_value()) {
        util::Logger::warn(std::format(
            "{}: invalidation engine {} of this hub is outside the register aperture, so its "
            "flushes cannot be answered",
            registers_.owner(), engine));
        return false;
      }
    }
    for (const EngineBlock &block : blocks) {
      const bool defined =
          block.read_only
              ? registers_.define_read_only(kHubSegment, block.first_dword + offset, block.value)
              : registers_.define(kHubSegment, block.first_dword + offset, block.value);
      if (!defined) {
        return false;
      }
    }
  }
  bool defined =
      layout_->context_control == 0 || registers_.define(kHubSegment, layout_->context_control, 0);
  for (const uint32_t config : {layout_->page_table_base_low, layout_->page_table_base_high,
                                layout_->page_table_start_low, layout_->page_table_start_high,
                                layout_->page_table_end_low, layout_->page_table_end_high}) {
    defined = registers_.define(kHubSegment, config, 0) && defined;
  }
  if (layout_->contexts > 1) {
    for (uint32_t index = 2; index < layout_->contexts * 2; ++index) {
      defined = registers_.define(kHubSegment, layout_->page_table_base_low + index, 0) && defined;
    }
  }
  if (layout_->framebuffer_top) {
    // MMHUB reports the inclusive last 16 MiB block of local VRAM.
    defined = vram_megabytes_ != 0 &&
              registers_.define_read_only(kHubSegment, layout_->framebuffer_top,
                                          (vram_megabytes_ - 1) >> 4) &&
              defined;
  }
  // Reset runs after all register completions drain and GpuVm clears the GART.
  disabled_generation_ = control_generation_;
  last_flushed_gart_.reset();
  return defined;
}

bool MemoryHubBlockModel::is_invalidation_request(uint64_t byte_offset) const {
  const auto first = registers_.resolve(kHubSegment, layout_->request);
  return first && byte_offset >= *first && byte_offset - *first < kInvalidationEngines * 4;
}

bool MemoryHubBlockModel::is_invalidation_acknowledgement(uint64_t byte_offset) const {
  const auto first = registers_.resolve(kHubSegment, layout_->acknowledge);
  return first && byte_offset >= *first && byte_offset - *first < kInvalidationEngines * 4;
}

amdgpu::GartConfig MemoryHubBlockModel::gart_config() const {
  return {
      .page_table_base = join(registers_.read(kHubSegment, layout_->page_table_base_low),
                              registers_.read(kHubSegment, layout_->page_table_base_high)),
      .aperture_start = join(registers_.read(kHubSegment, layout_->page_table_start_low),
                             registers_.read(kHubSegment, layout_->page_table_start_high))
                        << 12,
      .aperture_end = (join(registers_.read(kHubSegment, layout_->page_table_end_low),
                            registers_.read(kHubSegment, layout_->page_table_end_high))
                       << 12) |
                      0xfff,
  };
}

bool MemoryHubBlockModel::publish_gart(PciMemoryAccess &memory, const amdgpu::GartConfig &config) {
  if (!soc_) {
    return false;
  }
  auto physical = std::make_shared<PciPhysicalMemoryAccess>(memory);
  if (soc_->gpu_vm().publish_gart(config, std::move(physical))) {
    util::Logger::vm([&](auto &os) {
      os << std::format("{}: published VMID-0 root={:#x} aperture=[{:#x}, {:#x}]",
                        registers_.owner(), config.page_table_base, config.aperture_start,
                        config.aperture_end);
    });
    return true;
  }
  util::Logger::warn(std::format("{}: could not publish VMID-0 root={:#x} aperture=[{:#x}, {:#x}]",
                                 registers_.owner(), config.page_table_base, config.aperture_start,
                                 config.aperture_end));
  return false;
}

bool MemoryHubBlockModel::apply_gart(PciMemoryAccess &memory, const amdgpu::GartConfig &config,
                                     uint64_t sequence, uint64_t generation, bool enabled) {
  std::lock_guard publish_lock(gart_mutex_);
  {
    std::lock_guard admission_lock(ack_mutex_);
    if (generation != control_generation_) {
      return false;
    }
  }
  if (sequence < last_gart_operation_) {
    if (!enabled) {
      return disabled_generation_ == generation;
    }
    return last_flushed_gart_ && last_flushed_gart_->page_table_base == config.page_table_base &&
           last_flushed_gart_->aperture_start == config.aperture_start &&
           last_flushed_gart_->aperture_end == config.aperture_end;
  }
  last_gart_operation_ = sequence;
  if (enabled) {
    const bool completed = publish_gart(memory, config);
    last_flushed_gart_ = completed ? std::optional(config) : std::nullopt;
    return completed;
  }
  last_flushed_gart_.reset();
  // A flush completing ahead of the disabling register's own callback must
  // revoke the active translator before exposing ACK. At reset it is already off.
  if (disabled_generation_ != generation) {
    if (!soc_ || !soc_->gpu_vm().disable_gart_translation()) {
      return false;
    }
    disabled_generation_ = generation;
  }
  return true;
}

std::function<void()> MemoryHubBlockModel::begin_register_write(uint64_t byte_offset, uint32_t,
                                                                PciMemoryAccess &memory) {
  if (at_hub_ && layout_->version.id == IpHardwareId::Gc) {
    const auto base = registers_.resolve(kHubSegment, layout_->page_table_base_low);
    if (base && byte_offset >= *base + 8 && byte_offset - *base < layout_->contexts * 8) {
      const uint32_t vmid = static_cast<uint32_t>((byte_offset - *base) / 8);
      const uint64_t root =
          join(registers_.read(kHubSegment, layout_->page_table_base_low + 2 * vmid),
               registers_.read(kHubSegment, layout_->page_table_base_high + 2 * vmid));
      at_hub_->stage_root(vmid, root);
      return {};
    }
  }
  // gmc_v9_0 flushes an empty GFXHUB before programming VMID 0. An
  // invalidation then has no stale entries. The later ENABLE_CONTEXT
  // write is the point at which this generation starts walking the table.
  const bool enabled = layout_->context_control == 0 ||
                       (registers_.read(kHubSegment, layout_->context_control) & 1u) != 0;
  if (layout_->context_control != 0 &&
      registers_.resolve(kHubSegment, layout_->context_control) == byte_offset) {
    const std::lock_guard lock(ack_mutex_);
    return [this, &memory, enabled, config = gart_config(), sequence = ++next_sequence_,
            generation = ++control_generation_] {
      (void)apply_gart(memory, config, sequence, generation, enabled);
    };
  }

  for (uint32_t engine = 0; engine < kInvalidationEngines; ++engine) {
    const uint32_t request_dword = layout_->request + engine * kInvalidationEngineStride;
    const std::optional<uint64_t> request = registers_.resolve(kHubSegment, request_dword);
    if (!request || *request != byte_offset) {
      continue;
    }

    const uint32_t requested = registers_.read(kHubSegment, request_dword) & kVmidRequestMask;
    const uint32_t acknowledge_dword = layout_->acknowledge + engine * kInvalidationEngineStride;
    // Clear any prior completion before returning a deferred operation.
    // No register or transport lock can be held through VM revocation.
    uint64_t sequence;
    uint64_t generation;
    {
      std::lock_guard lock(ack_mutex_);
      sequence = ++next_sequence_;
      generation = control_generation_;
      for (uint32_t mask = requested; mask; mask &= mask - 1) {
        ack_sequences_[engine][std::countr_zero(mask)] = sequence;
      }
      const uint32_t prior = registers_.read(kHubSegment, acknowledge_dword);
      (void)registers_.write(kHubSegment, acknowledge_dword, prior & ~requested);
    }
    auto selected = at_hub_ && layout_->version.id == IpHardwareId::Gc && (requested & ~1u)
                        ? at_hub_->capture_flush(requested)
                        : std::vector<AtHubBlockModel::Flush>{};
    return [this, &memory, engine, requested, acknowledge_dword, enabled, sequence, generation,
            selected = std::move(selected), config = gart_config()] {
      uint32_t completed = requested;
      // VMID 0's GART registers belong to GFXHUB. MMHUB still participates in
      // the driver's flush protocol, but has no independent translator to
      // publish from its zero-valued configuration registers.
      if ((requested & 1u) != 0 && layout_->version.id == IpHardwareId::Gc) {
        if (!apply_gart(memory, config, sequence, generation, enabled)) {
          completed &= ~1u;
        }
      }

      for (const auto &flush : selected) {
        if (!at_hub_->invalidate(flush)) {
          completed &= ~(1u << flush.vmid);
        }
      }
      // Publication above is synchronous and protected by GpuVm's registry
      // lock. Only expose completion after the new immutable translator and its
      // epoch are visible to every MES/SDMA reader.
      std::lock_guard lock(ack_mutex_);
      for (uint32_t mask = completed; mask; mask &= mask - 1) {
        const unsigned vmid = std::countr_zero(mask);
        if (ack_sequences_[engine][vmid] != sequence) {
          completed &= ~(1u << vmid);
        }
      }
      const uint32_t prior = registers_.read(kHubSegment, acknowledge_dword);
      (void)registers_.write(kHubSegment, acknowledge_dword, prior | completed);
    };
  }
  return {};
}

} // namespace rocjitsu
