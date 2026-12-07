#pragma once

#include <cstdint>

namespace cpu_snap::sampling
{

/**
 * @brief Stack-walking strategy.
 *
 * @note dwarf          libdwfl (elfutils) unwinds the registers and stack copy
 *                      the signal handler captured. Works on any binary (no
 *                      frame pointers needed).
 * @note auto_best      resolves to dwarf.
 */
enum class unwind_mode : std::uint8_t
{
    auto_best,
    dwarf,
};

}  // namespace cpu_snap::sampling
