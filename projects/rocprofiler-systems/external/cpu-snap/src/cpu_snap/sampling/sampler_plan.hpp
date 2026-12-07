#pragma once

/**
 * @file sampler_plan.hpp
 * @brief Stateless resolution of a sampler::config into the effective
 *        configuration the sampler builds its objects from.
 */

#include <cstdint>

#include "cpu_snap/core/types.hpp"
#include "cpu_snap/sampling/clock_kind.hpp"
#include "cpu_snap/sampling/sampler.hpp"
#include "cpu_snap/sampling/triggers/signal/backend.hpp"
#include "cpu_snap/sampling/unwind/unwinder.hpp"
#include "cpu_snap/sampling/unwind_mode.hpp"

namespace cpu_snap::sampling::internal
{

/** @brief Effective configuration: unwind mode resolved. */
struct resolved_plan
{
    sampler::config cfg;
    bool            unwind_was_auto;
};

/**
 * @brief Validate @p cfg and resolve the unwind mode.
 *
 * @param trigger_injected The caller supplies its own trigger, so the signal
 *        options are not validated.
 * @throws cpu_snap::config_error On an invalid configuration.
 */
[[nodiscard]] resolved_plan
resolve_plan(sampler::config cfg, bool trigger_injected);

[[nodiscard]] triggers::signal::backend::config
make_signal_config(const sampler::config& cfg) noexcept;

}  // namespace cpu_snap::sampling::internal
