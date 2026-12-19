// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/graphics_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"

#include "rocjitsu/vm/amdgpu/hsa_clock.h"
#include "util/log.h"

#include <bit>
#include <format>
#include <optional>
#include <utility>

namespace rocjitsu {

namespace {

constexpr uint32_t kGcSegment = 0;
constexpr uint32_t kGcControlSegment = 1;
constexpr uint32_t kScratchRegister0 = 0x2040;
constexpr uint32_t kGrbmVmidShift = 4;
constexpr uint32_t kGrbmVmidMask = 0xf;
constexpr uint32_t kSharedBaseShift = 16;
constexpr uint64_t kSharedApertureBytes = uint64_t{1} << 32;

std::optional<uint32_t> gb_addr_config(const GraphicsDiscoveryInfo &graphics) {
  if (!std::has_single_bit(graphics.shader_engines) ||
      !std::has_single_bit(graphics.render_backends_per_engine)) {
    return std::nullopt;
  }
  const uint32_t shader_engine_encoding = std::countr_zero(graphics.shader_engines);
  const uint32_t render_backend_encoding = std::countr_zero(graphics.render_backends_per_engine);
  if (shader_engine_encoding > 0xf || render_backend_encoding > 0x3) {
    return std::nullopt;
  }

  // Unspecified fields encode one pipe, 256-byte interleave, one compressed
  // fragment and one packer. The two topology fields agree with the GC-info
  // table, which is the consistency the driver depends on during setup.
  return (shader_engine_encoding << 19) | (render_backend_encoding << 26);
}

} // namespace

bool write_gc_scratch_register(IpRegisterWindow &registers, uint64_t register_dword,
                               uint32_t value) {
  const std::optional<uint64_t> scratch = registers.resolve(kGcControlSegment, kScratchRegister0);
  return scratch && register_dword == *scratch / sizeof(uint32_t) &&
         registers.write(kGcControlSegment, kScratchRegister0, value);
}

GraphicsBlockModel::GraphicsBlockModel(IpRegisterWindow registers, uint32_t gb_addr_config,
                                       const GraphicsRegisterLayout &layout)
    : IpBlockModel("the graphics core", std::move(registers)), layout_(layout),
      gb_addr_config_(gb_addr_config) {}

std::unique_ptr<GraphicsBlockModel>
GraphicsBlockModel::create(const GraphicsRegisterLayout &layout,
                           const GraphicsDiscoveryInfo &graphics, IpRegisterWindow registers) {
  const std::optional<uint32_t> encoded = gb_addr_config(graphics);
  if (!encoded || graphics.shader_engines > layout.max_shader_engines) {
    util::Logger::warn(std::format(
        "{}: graphics topology has {} shader engines and {} render backends per engine, which "
        "cannot be encoded in GB_ADDR_CONFIG_READ",
        registers.owner(), graphics.shader_engines, graphics.render_backends_per_engine));
    return nullptr;
  }
  return std::unique_ptr<GraphicsBlockModel>(
      new GraphicsBlockModel(std::move(registers), *encoded, layout));
}

std::vector<RegisterClaim> GraphicsBlockModel::claims() const {
  std::vector<RegisterClaim> result{
      {kGcSegment, layout_.address_config, 1},
      {layout_.selector_segment, layout_.selector, 1},
      {layout_.selector_segment, layout_.sh_mem_bases, 1},
      {layout_.selector_segment, layout_.sh_mem_config, 1},
      {kGcControlSegment, kScratchRegister0, 1},
  };
  if (layout_.rlc_clock) {
    for (const uint32_t reg : {layout_.rlc_clock->count_low, layout_.rlc_clock->count_high,
                               layout_.rlc_clock->capture}) {
      result.push_back({kGcControlSegment, reg, 1});
    }
  }
  if (layout_.xcp_control) {
    result.push_back({kGcControlSegment, layout_.xcp_control, 1});
  }
  if (layout_.cache) {
    result.push_back({kGcControlSegment, layout_.cache->data_operation, 1});
    result.push_back({kGcControlSegment, layout_.cache->instruction_operation, 1});
  }
  return result;
}

bool GraphicsBlockModel::reset() {
  selected_vmid_ = 0;
  sh_mem_bases_.fill(0);
  sh_mem_config_.fill(0);
  bool defined = registers_.define_read_only(kGcSegment, layout_.address_config, gb_addr_config_);
  defined = registers_.define(layout_.selector_segment, layout_.selector, 0) && defined;
  defined = registers_.define(layout_.selector_segment, layout_.sh_mem_bases, 0) && defined;
  defined = registers_.define(layout_.selector_segment, layout_.sh_mem_config, 0) && defined;
  defined = registers_.define(kGcControlSegment, kScratchRegister0, 0) && defined;
  if (layout_.rlc_clock) {
    defined =
        registers_.define_read_only(kGcControlSegment, layout_.rlc_clock->count_low, 0) && defined;
    defined =
        registers_.define_read_only(kGcControlSegment, layout_.rlc_clock->count_high, 0) && defined;
    defined = registers_.define(kGcControlSegment, layout_.rlc_clock->capture, 0) && defined;
  }
  if (layout_.xcp_control) {
    defined =
        registers_.define_read_only(kGcControlSegment, layout_.xcp_control, layout_.xcp_reset) &&
        defined;
  }
  if (!layout_.cache) {
    return defined;
  }
  // No firmware processor or instruction/data cache executes in this device.
  // The driver's startup invalidations are therefore complete before it asks;
  // keeping these status registers read-only also preserves completion across
  // the trigger write in its read-modify-write sequence.
  defined = registers_.define_read_only(kGcControlSegment, layout_.cache->data_operation,
                                        layout_.cache->complete) &&
            defined;
  defined = registers_.define_read_only(kGcControlSegment, layout_.cache->instruction_operation,
                                        layout_.cache->complete) &&
            defined;
  return defined;
}

void GraphicsBlockModel::observe_register_write(uint64_t byte_offset, PciMemoryAccess &memory) {
  if (layout_.rlc_clock &&
      registers_.resolve(kGcControlSegment, layout_.rlc_clock->capture) == byte_offset) {
    if ((registers_.read(kGcControlSegment, layout_.rlc_clock->capture) & 1u) != 0) {
      // KFD reads the halves separately to calibrate GPU profiling timestamps.
      const uint64_t tick = amdgpu::gpu_timestamp(layout_.rlc_clock->timestamp_arch);
      (void)registers_.write(kGcControlSegment, layout_.rlc_clock->count_low,
                             static_cast<uint32_t>(tick));
      (void)registers_.write(kGcControlSegment, layout_.rlc_clock->count_high,
                             static_cast<uint32_t>(tick >> 32));
    }
    return;
  }
  if (registers_.resolve(layout_.selector_segment, layout_.selector) == byte_offset) {
    selected_vmid_ =
        (registers_.read(layout_.selector_segment, layout_.selector) >> kGrbmVmidShift) &
        kGrbmVmidMask;
    (void)registers_.write(layout_.selector_segment, layout_.sh_mem_bases,
                           sh_mem_bases_[selected_vmid_]);
    (void)registers_.write(layout_.selector_segment, layout_.sh_mem_config,
                           sh_mem_config_[selected_vmid_]);
    return;
  }
  if (registers_.resolve(layout_.selector_segment, layout_.sh_mem_config) == byte_offset) {
    sh_mem_config_[selected_vmid_] =
        registers_.read(layout_.selector_segment, layout_.sh_mem_config);
    publish_selected_apertures(memory);
    return;
  }
  if (registers_.resolve(layout_.selector_segment, layout_.sh_mem_bases) != byte_offset) {
    return;
  }

  sh_mem_bases_[selected_vmid_] = registers_.read(layout_.selector_segment, layout_.sh_mem_bases);
  publish_selected_apertures(memory);
}

void GraphicsBlockModel::publish_selected_apertures(PciMemoryAccess &memory) {
  if (selected_vmid_ == 0) {
    return;
  }
  if ((sh_mem_config_[selected_vmid_] & 1u) != 0) {
    (void)memory.program_shader_apertures(selected_vmid_, 0, 0, 0, 0);
    return;
  }
  // Both bases occupy 16 bits. GC 12.1 ignores the low ten private
  // base bits. gfx942 and gfx950 use the full 16-bit field.
  const uint32_t bases = sh_mem_bases_[selected_vmid_];
  const uint32_t shift = layout_.private_base_shift;
  const uint64_t private_base = uint64_t{(bases & 0xffff) >> shift} << (48 + shift);
  const uint64_t shared_base = uint64_t{bases >> kSharedBaseShift} << 48;
  if (!memory.program_shader_apertures(selected_vmid_, shared_base,
                                       shared_base + kSharedApertureBytes - 1, private_base,
                                       private_base + layout_.private_size - 1)) {
    util::Logger::warn("graphics core: shader aperture register write could not reach its SoC");
  }
}

} // namespace rocjitsu
