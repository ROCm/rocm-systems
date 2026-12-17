// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/pci/interrupt_ring.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4_packet_types.h"
#include "rocjitsu/vm/amdgpu/queue_registers.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace rocjitsu {

struct AtHubRegisterLayout {
  uint32_t vmid_status_mask; ///< One update-status bit per VMID, starting at bit zero.
  uint32_t status;
  uint32_t mapping;
  uint32_t valid;
};

struct HqdRegisterLayout {
  uint32_t selector;
  uint32_t first;
  uint32_t last;
  uint32_t active;
  uint32_t dequeue;
  uint32_t dequeue_mask;
  uint32_t drain_request;
  uint32_t reset_request;
  uint32_t save_request;
  uint32_t producer_poll;
  const amdgpu::Pm4KernelPacketFormat &kernel_packets;
  uint32_t kernel_queue_mask;
  uint32_t privileged_queue_bit;
  uint32_t slots;
  uint8_t interrupt_node;
  std::optional<uint32_t> (*select_slot)(uint32_t selector);
};

class SdmaUserQueueRegisterLayout {
public:
  uint32_t first;
  uint32_t stride;
  uint32_t engine_stride;
  uint32_t status;
  uint32_t idle;
  uint32_t engines;
  uint32_t queues_per_engine;
  uint32_t vmid_shift;
  uint32_t vmid_mask;
  uint8_t first_ring_id;
  amdgpu::SdmaRingLayout ring;

  [[nodiscard]] constexpr uint32_t bank(uint32_t index) const {
    return first + index / queues_per_engine * engine_stride + index % queues_per_engine * stride;
  }
};

struct RlcClockRegisters {
  IsaFamily timestamp_arch;
  uint32_t count_low;
  uint32_t count_high;
  uint32_t capture;
};

struct GraphicsCacheRegisters {
  uint32_t data_operation;
  uint32_t instruction_operation;
  uint32_t complete;
};

struct GraphicsRegisterLayout {
  uint32_t max_shader_engines;
  uint32_t address_config;
  uint32_t selector_segment;
  uint32_t selector;
  uint32_t sh_mem_bases;
  uint32_t sh_mem_config;
  uint32_t private_base_shift;
  uint64_t private_size;
  std::optional<RlcClockRegisters> rlc_clock;
  std::optional<GraphicsCacheRegisters> cache;
  uint32_t xcp_control = 0;
  uint32_t xcp_reset = 0;
};

struct SdmaCacheRegisters {
  uint32_t operation;
  uint32_t engine_stride;
  uint32_t primed;
};

class SdmaRegisterLayout {
public:
  uint32_t engine_stride;
  uint32_t status;
  uint32_t control;
  amdgpu::SdmaRingLayout ring;
  uint32_t status_reset;
  std::optional<SdmaCacheRegisters> cache;
  bool separate_engine_instances;
  std::array<InterruptEntry, 2> traps;

  [[nodiscard]] constexpr std::array<uint32_t, 9> queue_registers() const {
    auto regs = ring.registers();
    for (uint32_t &reg : regs) {
      reg += control;
    }
    return regs;
  }
};

struct VmidLookupRegisters {
  uint32_t gc;
  uint32_t mmhub;
  uint32_t entries;
  uint32_t index;
  uint32_t valid;
};

/// @brief One interrupt block's ring registers, and the version they came from.
///
/// @details One row per layout read out of an offset header and checked.
/// The doorbell control belongs to this layout as well: a guest can
/// acknowledge interrupt entries through the doorbell instead of the RPTR.
struct InterruptRingLayout {
  IpBlockVersion version;
  std::optional<VmidLookupRegisters>
      vmid_lut;               ///< Direct hardware queues resolve PASIDs through the IH LUT.
  uint32_t bus_address_space; ///< MC_SPACE encoding for a bus address.
  uint32_t control = 0;       ///< Ring control, in dwords from segment 0.
  uint32_t read_pointer = 0;  ///< Ring read pointer, likewise.
  uint32_t write_pointer = 0; ///< Ring write pointer, likewise.
  uint32_t base = 0;          ///< Ring base, low half.
  uint32_t base_high = 0;     ///< Ring base, high half.
  uint32_t write_pointer_address_high = 0; ///< Where the write pointer is published, high half.
  uint32_t write_pointer_address_low = 0;  ///< The same, low half.
  uint32_t doorbell = 0;                   ///< Ring doorbell control.
};

/// @brief One hub's invalidation-register layout, and the version it describes.
///
/// @details The handshake and VMID-0 configuration are described together
/// because their offsets move with the hub version and invalidation is the
/// operation that publishes one coherent configuration snapshot.
struct HubInvalidationLayout {
  IpBlockVersion version;
  uint32_t contexts;            ///< VMID roots programmed directly on this hub.
  uint32_t context_control = 0; ///< Nonzero if the hub enables GART after its initial flush.
  uint32_t framebuffer_top = 0; ///< Optional MC_VM_FB_LOCATION_TOP.
  uint32_t semaphore = 0;       ///< Engine 0's semaphore, in dwords from the block's first segment.
  uint32_t request = 0;         ///< Engine 0's request, likewise.
  uint32_t acknowledge = 0;     ///< Engine 0's acknowledge, likewise.
  uint32_t page_table_base_low = 0;   ///< VMID-0 root low dword.
  uint32_t page_table_base_high = 0;  ///< VMID-0 root high dword.
  uint32_t page_table_start_low = 0;  ///< VMID-0 aperture start page low dword.
  uint32_t page_table_start_high = 0; ///< VMID-0 aperture start page high dword.
  uint32_t page_table_end_low = 0;    ///< VMID-0 aperture end page low dword.
  uint32_t page_table_end_high = 0;   ///< VMID-0 aperture end page high dword.
};

} // namespace rocjitsu
