// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"

#include <string>
#include <vector>

namespace rocprofsys::services::papi_counter
{

/**
 * @brief Lists the CPU events a counting service supports on this machine, e.g. for an
 * avail tool or --help. Every listed name, alone, is accepted by that service's
 * configure(); which names can be combined is checked only there.
 *
 * The lists reflect the kernel's perf_event_paranoid level.
 */
class probe_interface
{
public:
    probe_interface()                                  = default;
    probe_interface(const probe_interface&)            = delete;
    probe_interface& operator=(const probe_interface&) = delete;
    virtual ~probe_interface()                         = default;

    /// @brief Every supported event that can be counted alone, in a stable order.
    /// Listing counts nothing.
    /// @throws std::runtime_error if the counter library cannot be used here.
    /// @throws std::logic_error after the service is abandoned.
    [[nodiscard]] virtual std::vector<backends::papi::event_info> probe() const = 0;

    /// @brief The @p events that can be counted alone, in the given order; the others
    /// are left out. Which of them can be combined is checked only by configure().
    /// @throws std::runtime_error if the counter library cannot be used here.
    /// @throws std::logic_error after the service is abandoned.
    [[nodiscard]] virtual std::vector<std::string> countable(
        const std::vector<std::string>& events) const = 0;

    /// @brief The components whose events probe() leaves out because they cannot be
    /// counted here, each with the reason (e.g. perf_event disabled by the kernel's
    /// paranoid level).
    /// @throws std::runtime_error if the counter library cannot be used here.
    /// @throws std::logic_error after the service is abandoned.
    [[nodiscard]] virtual std::vector<backends::papi::component_status>
    unavailable_components() const = 0;
};

}  // namespace rocprofsys::services::papi_counter
