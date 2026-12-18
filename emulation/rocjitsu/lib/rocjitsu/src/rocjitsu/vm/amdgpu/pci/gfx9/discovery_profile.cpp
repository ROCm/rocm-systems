// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gfx9/discovery_profile.h"

namespace rocjitsu {

IpDiscoverySpec gfx9_discovery_spec(const GpuDiscoveryTopology &topology, IpBlockVersion gc,
                                    IpBlockVersion at_hub, IpBlockVersion sdma, uint8_t mp_revision,
                                    uint8_t io_revision) {
  IpDiscoverySpec spec;
  spec.graphics = topology.graphics_info();
  spec.graphics.tcp_size_per_cu_kb = topology.l1_size_kb;
  spec.graphics.tcc_size_kb = topology.l2_size_kb;
  // Linux SOC15 register headers define offsets within each segment. The
  // absolute dword bases below describe the synthetic PCI aperture.
  // gfx942 and gfx950 use the GC 9.4.3 register offsets. Each SDMA 4.4
  // engine publishes its own segment.
  // GC9 indexes a four-by-four bitmap by SE and SH. KFD builds its 32-bit
  // cache-sharing mask by shifting one by the number of CUs per array.
  if (topology.graphics_instances != 1 || topology.shader_engines > 4 ||
      topology.shader_arrays_per_engine > 4 || topology.compute_units_per_shader_array >= 32) {
    return spec;
  }
  spec.blocks = {
      gc.instance(0, {0x2000, 0xa000}),
      {IpHardwareId::Mp0, 0, 13, 0, mp_revision, {0x16000}},
      {IpHardwareId::Mp1, 0, 13, 0, mp_revision, {0x16000}},
      {IpHardwareId::OssSys, 0, 4, 4, io_revision, {0x10a0}},
      // Keep unused segments 6 and 7 so PCI configuration stays at index 8.
      {IpHardwareId::Nbif,
       0,
       7,
       9,
       0,
       {0, 0x14, 0xd20, 0x10400, 0x241b000, 0x500000, 0, 0, 0x4040000}},
      {IpHardwareId::Hdp, 0, 4, 4, io_revision, {0xf20}},
      {IpHardwareId::MmHub, 0, 1, 8, 0, {0x18000}},
      at_hub.instance(0, {0xc20}),
      sdma.instance(0, {0x1260}),
      sdma.instance(1, {0x1860}),
  };
  return spec;
}

} // namespace rocjitsu
