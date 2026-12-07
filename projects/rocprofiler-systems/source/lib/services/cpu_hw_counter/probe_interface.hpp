// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/cpu_hw_counter/types.hpp"

#include <vector>

namespace rocprofsys::services::cpu_hw_counter
{

/**
 * @brief Lists the CPU events a counting service supports on this machine, e.g. for
 * rocprof-sys-avail. Every listed name, alone, is accepted by that service's
 * configure(); which names can be combined is checked only there.
 */
class probe_interface
{
public:
    probe_interface()                                  = default;
    probe_interface(const probe_interface&)            = delete;
    probe_interface& operator=(const probe_interface&) = delete;
    probe_interface(probe_interface&&)                 = delete;
    probe_interface& operator=(probe_interface&&)      = delete;
    virtual ~probe_interface()                         = default;

    /**
     * @brief Every supported event that can be counted alone, in a stable order, each
     * with the scope it is counted in. Counts nothing.
     * @throws std::runtime_error if the counter library fails.
     */
    [[nodiscard]] virtual std::vector<event_info> probe() const = 0;
};

}  // namespace rocprofsys::services::cpu_hw_counter
