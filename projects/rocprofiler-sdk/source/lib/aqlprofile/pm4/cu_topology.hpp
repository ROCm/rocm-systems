// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "lib/aqlprofile/aqlprofile.hpp"
#include "lib/aqlprofile/core/aql_profile_exception.h"
#include "lib/aqlprofile/util/hsa_rsrc_factory.h"

namespace pm4_builder
{
constexpr uint32_t CU_BITS_PER_WGP = 2;
constexpr uint32_t CU_MASK_BITS    = std::numeric_limits<uint32_t>::digits;
constexpr uint32_t MAX_WGPS_PER_SA = CU_MASK_BITS / CU_BITS_PER_WGP;
constexpr uint32_t BITMAP_SE_COUNT = std::extent_v<decltype(aqlprofile_cu_bitmap_t::bits), 0>;
constexpr uint32_t BITMAP_SA_COUNT = std::extent_v<decltype(aqlprofile_cu_bitmap_t::bits), 1>;
// Linux gfx_v11_0_get_cu_info and gfx_v12_0_get_cu_info use bitmap[i % 4][j + (i / 4) * 2].
constexpr uint32_t BITMAP_COLUMNS_PER_GROUP = 2;
static_assert(BITMAP_SE_COUNT == 4, "CU bitmap folding requires the Linux four-row layout");

/// Return the folded kernel bitmap column for a shader engine and shader array.
[[nodiscard]] constexpr uint64_t
cu_bitmap_column(uint32_t se, uint32_t sa) noexcept
{
    return sa + static_cast<uint64_t>(se / BITMAP_SE_COUNT) * BITMAP_COLUMNS_PER_GROUP;
}

[[nodiscard]] constexpr bool
wgp_has_active_cu(uint32_t mask, uint32_t wgp) noexcept
{
    constexpr uint32_t wgp_mask = (1u << CU_BITS_PER_WGP) - 1u;
    return wgp < MAX_WGPS_PER_SA && (mask & (wgp_mask << (wgp * CU_BITS_PER_WGP))) != 0u;
}

/// Return one past the highest active physical WGP, or zero for an empty mask.
[[nodiscard]] constexpr uint32_t
physical_wgp_span(uint32_t mask) noexcept
{
    uint32_t span = 0;
    for(uint32_t wgp = 0; wgp < MAX_WGPS_PER_SA; ++wgp)
        if(wgp_has_active_cu(mask, wgp)) span = wgp + 1;
    return span;
}

/**
 * Validate shader counts before calculating shader engines per XCC.
 * @param info Topology to validate. Null is rejected. Requires nonzero XCC and SA counts
 * and at least one SE per XCC.
 * @return Shader engines per XCC. Pre-gfx11 retains integer truncation; gfx11+ requires
 * divisibility.
 * @throws aql_profile::aql_profile_exc_msg for missing or inconsistent SE/XCC/SA counts.
 */
template <uint32_t GfxLevel>
[[nodiscard]] uint32_t
checked_se_count_per_xcc(const AgentInfo* info)
{
    if(!info || info->xcc_num == 0 || info->se_num < info->xcc_num ||
       info->shader_arrays_per_se == 0 || (GfxLevel >= 11 && info->se_num % info->xcc_num != 0))
        throw aql_profile::aql_profile_exc_msg("Invalid shader topology (SE/XCC/SA counts)");
    return info->se_num / info->xcc_num;
}

[[nodiscard]] constexpr bool
bitmap_has_any_cu(const aqlprofile_cu_bitmap_t& bitmap) noexcept
{
    for(const auto& row : bitmap.bits)
        for(const auto mask : row)
            if(mask != 0u) return true;
    return false;
}

struct cu_topology
{
    // Indexed by shader engine within an XCC, then shader array.
    std::vector<std::vector<uint32_t>> masks;
    uint32_t                           wgp_span = 0;
};

enum class cu_mask_mode
{
    physical,
    gfx1250_compatibility
};

/**
 * Validate a gfx11+ physical WGP span and bitmap window.
 * @param se_count Positive shader-engine count per XCC.
 * @param sa_count Positive shader-array count per shader engine.
 * @param count_span Count-derived WGP slots per shader array.
 * @param has_bitmap Whether any bitmap CU bit is populated.
 * @throws aql_profile::aql_profile_exc_msg for an unsupported physical mask layout.
 */
template <uint32_t GfxLevel>
void
validate_cu_bitmap_dimensions(uint32_t se_count,
                              uint32_t sa_count,
                              uint32_t count_span,
                              bool     has_bitmap)
{
    static_assert(GfxLevel >= 11, "Physical WGP masks are used only on gfx11+");
    if(count_span > MAX_WGPS_PER_SA)
        throw aql_profile::aql_profile_exc_msg("PMC WGP span " + std::to_string(count_span) +
                                               " exceeds CU mask width");
    if constexpr(GfxLevel >= 12)
    {
        const uint64_t column_end = cu_bitmap_column(se_count - 1, sa_count);
        if(has_bitmap && (sa_count > BITMAP_COLUMNS_PER_GROUP || column_end > BITMAP_SA_COUNT))
            throw aql_profile::aql_profile_exc_msg(
                "PMC topology exceeds gfx12 CU bitmap dimensions (SE=" + std::to_string(se_count) +
                ", SA=" + std::to_string(sa_count) + ")");
    }
}

/// Set the low two CU bits per WGP; saturate at the 32-bit bitmap width.
[[nodiscard]] constexpr uint32_t
uniform_cu_mask(uint32_t wgp_span) noexcept
{
    return wgp_span >= MAX_WGPS_PER_SA ? ~0u : ((1u << (wgp_span * CU_BITS_PER_WGP)) - 1u);
}

/**
 * Build physical CU masks and the WGP span used by both read and sizing paths.
 * @param info Agent topology and kernel CU bitmap.
 * @param se_count Positive shader-engine count per XCC, already validated by the caller.
 * @param count_span WGP span derived from CU, SE and SA counts.
 * @param mode Select physical masks or GFX1250's bitmap-independent compatibility layout.
 * @return Masks and a span extended to include high active physical slots.
 * @throws aql_profile::aql_profile_exc_msg for unsupported mask or bitmap dimensions.
 */
template <uint32_t GfxLevel>
[[nodiscard]] cu_topology
make_cu_topology(const AgentInfo& info, uint32_t se_count, uint32_t count_span, cu_mask_mode mode)
{
    const uint32_t sa_count   = info.shader_arrays_per_se;
    const bool     asymmetric = mode == cu_mask_mode::gfx1250_compatibility;
    const bool     has_bitmap = bitmap_has_any_cu(info.cu_bitmap);
    if(!asymmetric)
        validate_cu_bitmap_dimensions<GfxLevel>(se_count, sa_count, count_span, has_bitmap);
    const uint32_t uniform_mask = uniform_cu_mask(count_span);
    auto           result       = cu_topology{
        std::vector<std::vector<uint32_t>>(se_count, std::vector<uint32_t>(sa_count, uniform_mask)),
        count_span};
    if(!has_bitmap || asymmetric) return result;

    uint32_t physical_span = 0;
    for(uint32_t se = 0; se < se_count; ++se)
        for(uint32_t sa = 0; sa < sa_count; ++sa)
        {
            const uint32_t raw_se = se % BITMAP_SE_COUNT;
            const uint64_t raw_sa = cu_bitmap_column(se, sa);
            const uint32_t mask =
                // Preserve the gfx11 fallback for legacy layouts outside the bitmap window.
                raw_sa < BITMAP_SA_COUNT ? info.cu_bitmap.bits[raw_se][raw_sa] : uniform_mask;
            result.masks[se][sa] = mask;
            physical_span        = std::max(physical_span, physical_wgp_span(mask));
        }
    result.wgp_span = std::max(count_span, physical_span);
    return result;
}
}  // namespace pm4_builder
