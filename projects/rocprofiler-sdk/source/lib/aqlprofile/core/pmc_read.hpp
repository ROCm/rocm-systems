// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "lib/aqlprofile/core/aql_profile.hpp"
#include "lib/aqlprofile/pm4/cmd_builder.h"
#include "lib/aqlprofile/pm4/pmc_builder.h"

namespace aql_profile
{
/**
 * Size the read output before generating commands that can zero-fill host memory.
 * @param builder PMC packet builder.
 * @param commands Receives null-destination sizing commands or real read commands on success.
 *                 Contains sizing commands when an undersized buffer is rejected.
 * @param counters Counters to read.
 * @param output Receives the required size if its current capacity is too small.
 * @return INVALID_ARGUMENT for an undersized non-null output, without writing to it.
 *         ERROR if the builder's sizing and emission results differ. In that case,
 *         output may have been written and commands contains the emitted stream.
 */
[[nodiscard]] inline hsa_status_t
build_pmc_read_commands(pm4_builder::PmcBuilder&            builder,
                        pm4_builder::CmdBuffer&             commands,
                        const pm4_builder::counters_vector& counters,
                        descriptor_t&                       output)
{
    const auto required = builder.Read(&commands, counters, nullptr);
    if(output.size < required)
    {
        output.size = required;
        if(output.ptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
    if(output.ptr)
    {
        commands.Clear();
        if(builder.Read(&commands, counters, output.ptr) != required) return HSA_STATUS_ERROR;
    }
    return HSA_STATUS_SUCCESS;
}
}  // namespace aql_profile
