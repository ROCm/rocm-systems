#pragma once

#include <cstdint>

namespace cpu_snap::sampling
{

/**
 * @brief Capture-mechanism trigger selector.
 *
 * Chooses which triggers::i_trigger the sampler builds at construction. The
 * only one is signal: per-thread POSIX timers and a realtime signal.
 */
enum class backend_kind : std::uint8_t
{
    signal,
};

}  // namespace cpu_snap::sampling
