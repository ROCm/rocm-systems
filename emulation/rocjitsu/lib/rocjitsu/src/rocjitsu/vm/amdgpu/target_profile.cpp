// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/target_profile.h"
#include "rocjitsu/vm/amdgpu/gfx11/sdma_packets.h"
#include "rocjitsu/vm/amdgpu/gfx12/mes_protocol.h"
#include "rocjitsu/vm/amdgpu/gfx12/page_table.h"
#include "rocjitsu/vm/amdgpu/gfx12/sdma_packets.h"
#include "rocjitsu/vm/amdgpu/gfx1250/sdma_packets.h"
#include "rocjitsu/vm/amdgpu/gfx9/page_table.h"
#include "rocjitsu/vm/amdgpu/gfx9/sdma_packets.h"

#include <cstdlib>

namespace rocjitsu::amdgpu {

const SdmaPacketFormat &sdma_packet_format(SdmaPacketDialect dialect) {
  switch (dialect) {
  case SdmaPacketDialect::Legacy:
    return kLegacyPackets;
  case SdmaPacketDialect::LegacyExtendedCount:
    return kExtendedCountPackets;
  case SdmaPacketDialect::Gfx11Plus:
    return kGfx11SdmaPackets;
  case SdmaPacketDialect::Rdna4:
    return kGfx12SdmaPackets;
  case SdmaPacketDialect::Gfx1250:
    return kGfx1250SdmaPackets;
  }
  std::abort();
}

GpuTargetProfile gpu_target_profile(IsaFamily arch) {
  switch (arch) {
  case IsaFamily::Cdna3: // gfx942
  case IsaFamily::Cdna4: // gfx950
    return {SdmaPacketDialect::LegacyExtendedCount, kGc9PageTable, nullptr};
  case IsaFamily::Cdna5: // gfx1250
    return {SdmaPacketDialect::Gfx1250, kGc121PageTable, &kMesV12};
  case IsaFamily::Rdna4:
    return {SdmaPacketDialect::Rdna4, kGc120PageTable, nullptr};
  case IsaFamily::Rdna3:
  case IsaFamily::Rdna3_5:
    return {SdmaPacketDialect::Gfx11Plus, std::nullopt, nullptr};
  case IsaFamily::Cdna2:
  case IsaFamily::Rdna2:
    return {SdmaPacketDialect::LegacyExtendedCount, std::nullopt, nullptr};
  case IsaFamily::Cdna1:
  case IsaFamily::Rdna1:
  case IsaFamily::Rv32i:
  case IsaFamily::Rv64i:
  case IsaFamily::Invalid:
    return {SdmaPacketDialect::Legacy, std::nullopt, nullptr};
  }
  std::abort();
}

} // namespace rocjitsu::amdgpu
