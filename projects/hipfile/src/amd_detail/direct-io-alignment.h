/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <linux/stat.h>
#include <span>

namespace hipFile {

/// @internal Direct I/O alignment fields in the order used by struct statx.
struct DioAlignments {
    uint32_t stx_dio_mem_align;
    uint32_t stx_dio_offset_align;
};

/// @internal Linux 6.1 added STATX_DIOALIGN and two consecutive uint32_t fields.
/// Use their ABI values so that we support getting the alignment when built on
/// headers predating Linux 6.1.
inline constexpr unsigned int statxDioAlign{0x2000};
inline constexpr size_t       dioAlignmentOffset{0x98};

#ifdef STATX_DIOALIGN
static_assert(statxDioAlign == STATX_DIOALIGN);
static_assert(dioAlignmentOffset == offsetof(struct statx, stx_dio_mem_align));
static_assert(dioAlignmentOffset + sizeof(uint32_t) == offsetof(struct statx, stx_dio_offset_align));
#endif

/// @internal Use 4 KiB only when statx omitted the alignment information.
/// Zero sized alignments mean the file does not support direct I/O.
[[nodiscard]] inline DioAlignments
directIoAlignment(const struct statx &stx) noexcept
{
    if ((stx.stx_mask & statxDioAlign) == 0) {
        constexpr uint32_t defaultAlignment{4096};
        return {.stx_dio_mem_align = defaultAlignment, .stx_dio_offset_align = defaultAlignment};
    }

    const auto    bytes = std::as_bytes(std::span<const struct statx, 1>{&stx, 1});
    DioAlignments alignments{};
    std::ranges::copy(bytes.subspan<dioAlignmentOffset, sizeof(alignments)>(),
                      std::as_writable_bytes(std::span<DioAlignments, 1>{&alignments, 1}).begin());
    return alignments;
}

}
