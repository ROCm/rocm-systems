// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// SPM packet-creation cases for existing architectures, shared by the golden and round-trip
// tests. Topologies are synthetic: they only need to be plausible and stable.

#pragma once

#include "spm_test_utils.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace spm_test
{
struct SpmCase
{
    std::string                         name;
    Topology                            topology;
    std::vector<aqlprofile_pmc_event_t> events;
    uint64_t                            interval = 0;
};

inline aqlprofile_pmc_event_t
make_event(uint32_t block_name, uint32_t event_id, uint32_t block_index = 0)
{
    aqlprofile_pmc_event_t event{};
    event.block_index = block_index;
    event.event_id    = event_id;
    event.block_name  = static_cast<hsa_ven_amd_aqlprofile_block_name_t>(block_name);
    return event;
}

inline const Topology gfx942_topology{"gfx942", 8, 32, 1, 304};
inline const Topology gfx1250_topology{"gfx1250", 2, 8, 2, 128};

// One per-SE 32-bit SQ counter, one per-SE 16-bit counter or WGP-expanded counter, and one
// global L2 counter per architecture.
inline std::vector<SpmCase>
existing_arch_cases()
{
    constexpr uint32_t sq  = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
    constexpr uint32_t ta  = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_TA;
    constexpr uint32_t tcc = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_TCC;
    constexpr uint32_t cha = AQLPROFILE_BLOCK_NAME_CHA;
    constexpr uint32_t sqg = AQLPROFILE_BLOCK_NAME_SQG;

    return {
        {"gfx942_sq_ta_tcc",
         gfx942_topology,
         {make_event(sq, 4), make_event(ta, 13), make_event(tcc, 17)},
         1216},
        {"gfx942_sq_default_interval", gfx942_topology, {make_event(sq, 4)}, 8192},
        {"gfx1250_sqg_sqc_cha",
         gfx1250_topology,
         {make_event(sqg, 4), make_event(sq, 4), make_event(cha, 0)},
         1216},
    };
}

inline std::string
case_name(const ::testing::TestParamInfo<SpmCase>& info)
{
    return info.param.name;
}

// Used by gtest when it prints the parameter of a failing test
inline void
PrintTo(const SpmCase& c, std::ostream* os)
{
    *os << c.name;
}
}  // namespace spm_test
