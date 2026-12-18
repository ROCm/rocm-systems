// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gfx12/sdma_ring.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/profile.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"

namespace rocjitsu {

constexpr bool has_nbif711_registers(const IpBlock &block) {
  return block.hardware_id == IpHardwareId::Nbif && block.major == 7 && block.minor == 11 &&
         block.revision <= 3;
}

inline constexpr GraphicsRegisterLayout kGc121 = {
    .max_shader_engines = 1u << 15,
    .address_config = 0x13e2,
    .selector_segment = 1,
    .selector = 0x0900,
    .sh_mem_bases = 0x09e3,
    .sh_mem_config = 0x09e4,
    .private_base_shift = 10,
    .private_size = uint64_t{1} << 57,
    .rlc_clock = std::nullopt,
    .cache = GraphicsCacheRegisters{.data_operation = 0x290c,
                                    .instruction_operation = 0x297a,
                                    .complete = 2},
};

// SDMA 7.1 registers in the GC segments.
inline constexpr SdmaRegisterLayout kSdma71 = {
    .engine_stride = 0x600,
    .status = 0x24,
    .control = 0x200,
    .ring = amdgpu::kSdmaV7Ring,
    .status_reset = 0x08000001, // MICROCODE_INIT_DONE | IDLE
    .cache = SdmaCacheRegisters{.operation = 0x589d, .engine_stride = 0x30, .primed = 0x20},
    .separate_engine_instances = false,
    .traps = {{{.client_id = 0x0a, .source_id = 49, .ring_id = 0, .node_id = 2},
               {.client_id = 0x0a, .source_id = 49, .ring_id = 0x10, .node_id = 2}}}};

inline constexpr InterruptRingLayout kOss710 = {.version = {IpHardwareId::OssSys, 7, 1, 0},
                                                .vmid_lut = std::nullopt,
                                                .bus_address_space = 2,
                                                .control = 0x0080,
                                                .read_pointer = 0x0081,
                                                .write_pointer = 0x0082,
                                                .base = 0x0083,
                                                .base_high = 0x0084,
                                                .write_pointer_address_high = 0x0085,
                                                .write_pointer_address_low = 0x0086,
                                                .doorbell = 0x0087};

inline constexpr HubInvalidationLayout kGc121Hub = {.version = kGc1210Ip,
                                                    .contexts = 1,
                                                    .semaphore = 0x1645,
                                                    .request = 0x1657,
                                                    .acknowledge = 0x1669,
                                                    .page_table_base_low = 0x169f,
                                                    .page_table_base_high = 0x16a0,
                                                    .page_table_start_low = 0x16bf,
                                                    .page_table_start_high = 0x16c0,
                                                    .page_table_end_low = 0x16df,
                                                    .page_table_end_high = 0x16e0};

inline constexpr HubInvalidationLayout kMmHub41 = {.version = {IpHardwareId::MmHub, 4, 1, 0},
                                                   .contexts = 1,
                                                   .semaphore = 0x0575,
                                                   .request = 0x0587,
                                                   .acknowledge = 0x0599,
                                                   .page_table_base_low = 0x05cf,
                                                   .page_table_base_high = 0x05d0,
                                                   .page_table_start_low = 0x05ef,
                                                   .page_table_start_high = 0x05f0,
                                                   .page_table_end_low = 0x060f,
                                                   .page_table_end_high = 0x0610};

// Physical-function BAR remap programmed by NBIO.
inline constexpr uint32_t kGfx1250HdpFlushDword = 0x44000 / sizeof(uint32_t);

} // namespace rocjitsu
