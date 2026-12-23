// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_KMD_LINUX_AMDGPU_PROPERTIES_H_
#define ROCJITSU_KMD_LINUX_AMDGPU_PROPERTIES_H_

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"

#include "util/bit.h"

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace rocjitsu::kmd {

inline constexpr uint32_t kAmdgpuVramTypeHbm = 6;
inline constexpr uint32_t kAmdgpuVramTypeGddr6 = 9;

struct GfxIpVersion {
  uint32_t major = 0;
  uint32_t minor = 0;
  uint32_t stepping = 0;
};

constexpr GfxIpVersion decode_gfx_target_version(uint32_t gfx_target_version) {
  return {
      gfx_target_version / 10000u,
      (gfx_target_version / 100u) % 100u,
      gfx_target_version % 100u,
  };
}

/// @brief Packs a GC (graphics core) hardware IP version exactly like the
/// amdgpu @c IP_VERSION() macro: @c (major<<24)|(minor<<16)|(rev<<8).
///
/// @details Producing the same packed representation the kernel uses lets the
/// synthetic topology mirror the amdkfd driver's @c KFD_GC_VERSION comparisons
/// (drivers/gpu/drm/amd/amdkfd/kfd_topology.c) bit-for-bit.
constexpr uint32_t make_gc_ip_version(uint32_t major, uint32_t minor, uint32_t rev) {
  return (major << 24) | (minor << 16) | (rev << 8);
}

/// @brief Maps a @c gfx_target_version (e.g. 90402 for gfx942) to the GC
/// hardware IP version the amdkfd driver keys its capability logic on.
///
/// @details The two identifiers are not interchangeable for CDNA parts. The KFD
/// device table (drivers/gpu/drm/amd/amdkfd/kfd_device.c) reports, for example,
/// gfx90a (90010) as GC 9.4.2 and gfx942 (90402) as GC 9.4.3, so a plain
/// major.minor.stepping decode would land on the wrong side of the driver's
/// version thresholds (missing precise-memory support on gfx90a, or the
/// gfx9.4.3 watch-address-mask values on gfx942). Only the parts whose encoding
/// diverges from a direct decode are listed here, including Navi10's
/// gfx1010 -> GC 10.1.10 mapping. The remaining gfx10/gfx11 and gfx12.0
/// targets decode directly, which is exact for the
/// thresholds the driver compares against.
///
/// \NPI add a case when a new GPU's gfx_target_version does not decode directly
/// to its GC hardware IP version (see the KFD device table in
/// drivers/gpu/drm/amd/amdkfd/kfd_device.c).
constexpr uint32_t gc_ip_version_for_gfx_target_version(uint32_t gfx_target_version) {
  switch (gfx_target_version) {
  case 90000: // Vega10 / gfx900
    return make_gc_ip_version(9, 0, 1);
  case 90002: // Raven: GC 9.1.0 or 9.2.2, equivalent for these capability checks.
    return make_gc_ip_version(9, 1, 0);
  case 90004: // Vega12 / gfx904
    return make_gc_ip_version(9, 2, 1);
  case 90006: // Vega20 / gfx906
    return make_gc_ip_version(9, 4, 0);
  case 90008: // Arcturus / gfx908
    return make_gc_ip_version(9, 4, 1);
  case 90012: // Renoir / gfx90c
    return make_gc_ip_version(9, 3, 0);
  case 90010: // Aldebaran / gfx90a  -> GC 9.4.2
    return make_gc_ip_version(9, 4, 2);
  case 90402: // MI300 / gfx942      -> GC 9.4.3
    return make_gc_ip_version(9, 4, 3);
  case 90500: // MI350 / gfx950      -> GC 9.5.0
    return make_gc_ip_version(9, 5, 0);
  case 100100: // Navi10 / gfx1010   -> GC 10.1.10
    return make_gc_ip_version(10, 1, 10);
  case 120500: // gfx1250            -> GC 12.1.0
    return make_gc_ip_version(12, 1, 0);
  default: {
    const GfxIpVersion ip = decode_gfx_target_version(gfx_target_version);
    return make_gc_ip_version(ip.major, ip.minor, ip.stepping);
  }
  }
}

/// End of the lower half of the GPU virtual address space. The KFD reports one less as the
/// GPUVM limit and AMDGPU_INFO_DEV_INFO reports it as virtual_address_max.
constexpr uint64_t gpuvm_low_half_end(bool va57) { return uint64_t{1} << (va57 ? 56 : 47); }

/// Whether a GPU translates 57-bit virtual addresses: GC 12.1 does, earlier GC versions
/// translate 48-bit ones.
constexpr bool gpu_translates_57_bit_va(uint32_t gfx_target_version) {
  return gc_ip_version_for_gfx_target_version(gfx_target_version) >= make_gc_ip_version(12, 1, 0);
}

inline std::string gfx_target_name(uint32_t gfx_target_version) {
  auto ip = decode_gfx_target_version(gfx_target_version);
  constexpr char kHexDigits[] = "0123456789abcdef";
  if (ip.minor < 16 && ip.stepping < 16) {
    return "gfx" + std::to_string(ip.major) + kHexDigits[ip.minor] + kHexDigits[ip.stepping];
  }
  return "gfx" + std::to_string(ip.major) + std::to_string(ip.minor) + std::to_string(ip.stepping);
}

inline std::optional<uint32_t> gfx_target_version_from_name(std::string_view name) {
  constexpr std::string_view prefix = "gfx";
  if (!name.starts_with(prefix) || name.size() < prefix.size() + 3) {
    return std::nullopt;
  }

  name.remove_prefix(prefix.size());
  auto hex_nibble = [](char digit) -> std::optional<uint32_t> {
    if (digit >= '0' && digit <= '9') {
      return static_cast<uint32_t>(digit - '0');
    }
    if (digit >= 'a' && digit <= 'f') {
      return static_cast<uint32_t>(digit - 'a' + 10);
    }
    if (digit >= 'A' && digit <= 'F') {
      return static_cast<uint32_t>(digit - 'A' + 10);
    }
    return std::nullopt;
  };

  const std::string_view major_text = name.substr(0, name.size() - 2);
  uint32_t major = 0;
  auto [ptr, err] =
      std::from_chars(major_text.data(), major_text.data() + major_text.size(), major);
  if (err != std::errc{} || ptr != major_text.data() + major_text.size()) {
    return std::nullopt;
  }

  std::optional<uint32_t> minor = hex_nibble(name[name.size() - 2]);
  std::optional<uint32_t> stepping = hex_nibble(name[name.size() - 1]);
  if (!minor || !stepping) {
    return std::nullopt;
  }
  return major * 10000 + *minor * 100 + *stepping;
}

constexpr uint32_t external_rev_id_for_gfx_target_version(uint32_t gfx_target_version,
                                                          uint32_t revision_id) {
  // Navi10/Navi21 offsets from the amdgpu driver's nv_common_early_init.
  if (gfx_target_version == 100100) {
    return revision_id + 0x1;
  }
  if (gfx_target_version == 100300) {
    return revision_id + 0x28;
  }
  auto ip = decode_gfx_target_version(gfx_target_version);
  if (ip.major == 12 && ip.minor == 0) {
    if (ip.stepping == 0) {
      return revision_id + 0x40;
    }
    if (ip.stepping == 1) {
      return revision_id + 0x50;
    }
  }

  if (ip.major == 11 && ip.minor == 0) {
    if (ip.stepping == 0 || ip.stepping == 1) {
      return revision_id + 0x1;
    }
    if (ip.stepping == 2) {
      return revision_id + 0x10;
    }
    if (ip.stepping == 3) {
      return revision_id + 0x20;
    }
    if (ip.stepping == 4) {
      return revision_id + 0x80;
    }
  }

  if (ip.major == 11 && ip.minor == 5) {
    if (ip.stepping == 0) {
      return revision_id == 0 ? 0x1 : revision_id + 0x10;
    }
    if (ip.stepping == 1) {
      return revision_id + 0xc1;
    }
    if (ip.stepping == 2) {
      return revision_id + 0x40;
    }
    if (ip.stepping == 3) {
      return revision_id + 0x50;
    }
    if (ip.stepping == 4) {
      return revision_id + 0x1;
    }
    if (ip.stepping == 6) {
      return revision_id + 0xd0;
    }
  }

  return revision_id;
}

constexpr uint32_t num_hw_gfx_contexts_for_gfx_target_version(uint32_t gfx_target_version) {
  auto ip = decode_gfx_target_version(gfx_target_version);
  return (ip.major >= 9 && ip.major <= 12) ? 8u : 1u;
}

// Representative GB_ADDR_CONFIG values for standalone architecture instances:
// RDNA1/2 use the Navi10/Navi21 defaults from gc_10_1_0/gc_10_3_0_default.h.
// RDNA3/4 use W7900/R9700 captures through AMDKFD_IOC_GET_TILE_CONFIG, whose
// gfx_v11_0/gfx_v12_0 kernel implementations read the hardware register.
constexpr uint32_t gb_addr_config_for_arch(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Rdna1:
    return 0x44;
  case rocjitsu::IsaFamily::Rdna2:
    return 0x444;
  case rocjitsu::IsaFamily::Rdna3:
    return 0x545;
  case rocjitsu::IsaFamily::Rdna4:
    return 0x8200545;
  default:
    return 0;
  }
}

constexpr uint32_t gb_addr_config_for_gfx_target_version(uint32_t gfx_target_version) {
  // Navi10/Navi21 GB_ADDR_CONFIG defaults in gc_10_1_0/gc_10_3_0_default.h.
  if (gfx_target_version == 100100) {
    return 0x44;
  }
  if (gfx_target_version == 100300) {
    return 0x444;
  }
  // Radeon 8060S (PCI 1002:1586), eight pipes and eight packers.
  if (gfx_target_version == 110501) {
    return 0x343;
  }
  auto ip = decode_gfx_target_version(gfx_target_version);
  if (ip.major == 12 && ip.minor == 0) {
    return gb_addr_config_for_arch(rocjitsu::IsaFamily::Rdna4);
  }
  if (ip.major == 11 && ip.minor == 0) {
    return gb_addr_config_for_arch(rocjitsu::IsaFamily::Rdna3);
  }
  return 0;
}

constexpr uint32_t drm_shader_engine_count(uint32_t kfd_array_count, uint32_t arrays_per_engine) {
  if (kfd_array_count == 0 || arrays_per_engine <= 1) {
    return kfd_array_count;
  }
  return util::ceil_div(kfd_array_count, arrays_per_engine);
}

constexpr uint32_t drm_quad_shader_pipe_count(uint32_t kfd_array_count) { return kfd_array_count; }

/// Total active CUs exposed through DRM, derived from the KFD SIMD topology.
constexpr uint32_t drm_cu_active_number(uint32_t simd_count, uint32_t simd_per_cu) {
  return simd_per_cu == 0 ? 0 : simd_count / simd_per_cu;
}

} // namespace rocjitsu::kmd

#endif // ROCJITSU_KMD_LINUX_AMDGPU_PROPERTIES_H_
