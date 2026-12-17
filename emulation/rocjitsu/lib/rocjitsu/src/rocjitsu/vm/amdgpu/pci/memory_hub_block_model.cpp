// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/memory_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"

#include "rocjitsu/vm/amdgpu/pci/physical_memory_access.h"
#include "rocjitsu/vm/soc.h"

#include "util/log.h"

#include <array>
#include <format>
#include <utility>

namespace rocjitsu {
namespace {

/// @brief The segment every offset below is measured from, its `_BASE_IDX`.
constexpr uint32_t kHubSegment = 0;

/// @brief Invalidation-engine register slots answered by this model.
///
/// @details The driver picks one by index and reaches it by stride, so the
/// device answers all of them rather than guessing which. Engine 17 is the one
/// the GART flush uses, but that is a driver convention rather than a property
/// of the hardware.
constexpr uint32_t kInvalidationEngines = 18;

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
  if (layout_->framebuffer_top) {
    // MMHUB reports the inclusive last 16 MiB block of local VRAM.
    defined = vram_megabytes_ != 0 &&
              registers_.define_read_only(kHubSegment, layout_->framebuffer_top,
                                          (vram_megabytes_ - 1) >> 4) &&
              defined;
  }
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

bool MemoryHubBlockModel::publish_gart(PciMemoryAccess &memory) {
  if (!soc_) {
    return false;
  }
  const amdgpu::GartConfig config{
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

void MemoryHubBlockModel::observe_register_write(uint64_t byte_offset, PciMemoryAccess &memory) {
  // gmc_v9_0 flushes an empty GFXHUB before programming VMID 0. An
  // invalidation then has no stale entries. The later ENABLE_CONTEXT
  // write is the point at which this generation starts walking the table.
  const bool enabled = layout_->context_control == 0 ||
                       (registers_.read(kHubSegment, layout_->context_control) & 1u) != 0;
  if (layout_->context_control != 0 &&
      registers_.resolve(kHubSegment, layout_->context_control) == byte_offset) {
    if (enabled) {
      (void)publish_gart(memory);
    } else if (soc_ && !soc_->gpu_vm().disable_gart_translation()) {
      util::Logger::warn(std::format("{}: VMID-0 GART is unavailable", registers_.owner()));
    }
    return;
  }

  for (uint32_t engine = 0; engine < kInvalidationEngines; ++engine) {
    const uint32_t request_dword = layout_->request + engine * kInvalidationEngineStride;
    const std::optional<uint64_t> request = registers_.resolve(kHubSegment, request_dword);
    if (!request || *request != byte_offset) {
      continue;
    }

    const uint32_t requested = registers_.read(kHubSegment, request_dword) & kVmidRequestMask;
    const uint32_t acknowledge_dword = layout_->acknowledge + engine * kInvalidationEngineStride;
    uint32_t completed = requested;
    // VMID 0's GART registers belong to GFXHUB. MMHUB still participates in
    // the driver's flush protocol, but has no independent translator to
    // publish from its zero-valued configuration registers.
    if ((requested & 1u) != 0 && layout_->version.id == IpHardwareId::Gc) {
      if (enabled && !publish_gart(memory)) {
        completed &= ~1u;
      }
    }

    // Publication above is synchronous and protected by GpuVm's registry
    // lock. Only expose completion after the new immutable translator and its
    // epoch are visible to every MES/SDMA reader.
    const uint32_t prior = registers_.read(kHubSegment, acknowledge_dword);
    const uint32_t acknowledge = (prior & ~requested) | completed;
    (void)registers_.write(kHubSegment, acknowledge_dword, acknowledge);
    return;
  }
}

} // namespace rocjitsu
