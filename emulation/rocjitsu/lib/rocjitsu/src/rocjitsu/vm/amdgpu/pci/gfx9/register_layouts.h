// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gfx9/kiq_packets.h"
#include "rocjitsu/vm/amdgpu/gfx9/sdma_ring.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"

namespace rocjitsu {

constexpr bool has_nbif79_registers(const IpBlock &block) {
  return block.is(IpHardwareId::Nbif, 7, 9, 0);
}

inline constexpr uint32_t kGfx9GrbmGfxCntl = 0x0022;

// ATHUB VMID mapping registers, shared by the single-AID gfx942 and gfx950 profiles.
inline constexpr AtHubRegisterLayout kGfx9AtHub = {
    .vmid_status_mask = 0xffff, .status = 0x3e, .mapping = 0x3f, .valid = 1u << 31};

// GC 9.4.3 GRBM_GFX_CNTL and the CP_MQD_BASE_ADDR..CP_HQD_AQL_DISPATCH_ID_HI bank.
constexpr std::optional<uint32_t> hqd_slot(uint32_t selector) {
  const uint32_t mec = (selector >> 2) & 3;
  const uint32_t pipe = selector & 3;
  const uint32_t queue = (selector >> 8) & 7;
  if (mec != 1 && mec != 2) {
    return std::nullopt;
  }
  return ((mec - 1) * 4 + pipe) * 8 + queue;
}

inline constexpr HqdRegisterLayout kGc9Hqd = {
    .selector = kGfx9GrbmGfxCntl,
    .first = 0x1245,
    .last = 0x127f,
    .active = 0x1247,
    .dequeue = 0x125d,
    .dequeue_mask = 7,
    .drain_request = 1,
    .reset_request = 2,
    .save_request = 3,
    .producer_poll = 0x1084,
    .kernel_packets = amdgpu::kGfx9KiqPackets,
    .kernel_queue_mask = (1u << 31) | (1u << 30),
    .privileged_queue_bit = 1u << 31,
    .slots = 2 * 4 * 8,
    .interrupt_node = 1, // XCD0 in AID0
    .select_slot = hqd_slot,
};

inline constexpr uint32_t kSdma44EngineStride = 0x600;

// SDMA 4.4 RLC0_RB_CNTL and its banked user queues.
inline constexpr SdmaUserQueueRegisterLayout kSdma44UserQueues = {
    .first = 0x130,
    .stride = 0x58,
    .engine_stride = kSdma44EngineStride,
    .status = 0x11,
    .idle = 1u << 2,
    .engines = 2,
    .queues_per_engine = 8,
    .vmid_shift = 24,
    .vmid_mask = 15,
    .first_ring_id = 2, // GFX and PAGE occupy ring IDs zero and one.
    .ring = amdgpu::kSdmaV44Ring,
};

constexpr GraphicsRegisterLayout gc9_layout(IsaFamily isa) {
  return {
      .max_shader_engines = 8,
      .address_config = 0x0642,
      .selector_segment = 0,
      .selector = kGfx9GrbmGfxCntl,
      .sh_mem_bases = 0x030a,
      .sh_mem_config = 0x030d,
      .private_base_shift = 0,
      .private_size = uint64_t{1} << 32,
      .rlc_clock =
          RlcClockRegisters{
              .timestamp_arch = isa, .count_low = 0x4c24, .count_high = 0x4c25, .capture = 0x4c26},
      .cache = std::nullopt,
      .xcp_control = 0x5828, // CP_HYP_XCP_CTL in GC segment 1.
      .xcp_reset = 1u << 3,  // NUM_XCC_IN_XCP = 1, VIRTUAL_XCC_ID = 0.
  };
}

// Separate SDMA 4.4 register banks for the two engines.
inline constexpr SdmaRegisterLayout kSdma44 = {
    .engine_stride = kSdma44EngineStride,
    .status = 0x25,
    .control = 0x80,
    .ring = amdgpu::kSdmaV44Ring,
    .status_reset = 1, // IDLE
    .cache = std::nullopt,
    .separate_engine_instances = true,
    .traps = {{{.client_id = 0x08, .source_id = 224, .ring_id = 0, .node_id = 0},
               {.client_id = 0x09, .source_id = 224, .ring_id = 0, .node_id = 0}}}};

constexpr InterruptRingLayout oss4_ring_layout(uint8_t revision) {
  return {.version = {IpHardwareId::OssSys, 4, 4, revision},
          .vmid_lut =
              VmidLookupRegisters{
                  .gc = 0, .mmhub = 0x10, .entries = 16, .index = 0xec, .valid = 1u << 31},
          .bus_address_space = 1,
          .control = 0x0080,
          .read_pointer = 0x0083,
          .write_pointer = 0x0084,
          .base = 0x0081,
          .base_high = 0x0082,
          .write_pointer_address_high = 0x0085,
          .write_pointer_address_low = 0x0086,
          .doorbell = 0x0087};
}

constexpr HubInvalidationLayout gc9_hub_layout(IpBlockVersion gc) {
  return {.version = gc,
          .contexts = 16,
          .context_control = 0x0860,
          .semaphore = 0x0871,
          .request = 0x0883,
          .acknowledge = 0x0895,
          .page_table_base_low = 0x08cb,
          .page_table_base_high = 0x08cc,
          .page_table_start_low = 0x08eb,
          .page_table_start_high = 0x08ec,
          .page_table_end_low = 0x090b,
          .page_table_end_high = 0x090c};
}

inline constexpr HubInvalidationLayout kMmHub18 = {.version = {IpHardwareId::MmHub, 1, 8, 0},
                                                   .contexts = 16,
                                                   .framebuffer_top = 0x0c9d,
                                                   .semaphore = 0x0bb1,
                                                   .request = 0x0bc3,
                                                   .acknowledge = 0x0bd5,
                                                   .page_table_base_low = 0x0c0b,
                                                   .page_table_base_high = 0x0c0c,
                                                   .page_table_start_low = 0x0c2b,
                                                   .page_table_start_high = 0x0c2c,
                                                   .page_table_end_low = 0x0c4b,
                                                   .page_table_end_high = 0x0c4c};

// Physical-function BAR remap programmed by NBIO.
inline constexpr uint32_t kGfx9HdpFlushDword = 0x1a000 / sizeof(uint32_t);

} // namespace rocjitsu
