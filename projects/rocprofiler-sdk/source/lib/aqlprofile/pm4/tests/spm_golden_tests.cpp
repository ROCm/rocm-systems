// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Regression goldens for the SPM START/STOP command streams and sample layout of existing
// architectures. Any change to a golden must be explained in review. To regenerate:
//   AQLPROFILE_UPDATE_GOLDENS=1 aqlprofile-spm-host-tests --gtest_filter='*SpmGolden*'

#include <gtest/gtest.h>

#include "spm_test_cases.hpp"
#include "spm_test_utils.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#ifndef AQLPROFILE_SPM_TEST_GOLDEN_DIR
#    error "AQLPROFILE_SPM_TEST_GOLDEN_DIR must point to the golden file directory"
#endif

namespace spm_golden_tests
{
using namespace spm_test;

std::string
describe(const SpmCase& c, const SpmPacketSet& set)
{
    std::ostringstream os;
    os << "# SPM golden: " << c.name << " (" << c.topology.gfxip << ", interval " << c.interval
       << ")\n";

    auto dump = [&os](const char* label, const void* packet) {
        const auto dwords  = aql_pm4_ib_dwords(packet);
        const auto entries = parse_pm4(dwords.data(), dwords.size());
        os << label << " dwords=" << dwords.size() << " fnv1a=0x" << std::hex
           << fnv1a(dwords.data(), dwords.size()) << std::dec << "\n";
        for(const auto& e : entries)
            os << "  " << to_string(e) << "\n";
    };
    dump("start", &set.packets.start_packet);
    dump("stop", &set.packets.stop_packet);

    const auto layout = read_layout(set.desc);
    os << "layout global_lines=" << layout.global_lines << " se_lines=" << layout.se_lines
       << " num_se=" << layout.num_se << " num_sa=" << layout.num_sa
       << " num_wgp=" << layout.num_wgp << " num_xcc=" << layout.num_xcc
       << " num_events=" << layout.num_events << " segment_words=" << layout.segment_words << "\n";
    os << "counter_map";
    for(auto m : layout.counter_map)
        os << " 0x" << std::hex << std::setw(4) << std::setfill('0') << m;
    os << std::dec << "\n";
    return os.str();
}

std::string
first_difference(const std::string& actual, const std::string& expected)
{
    std::istringstream a{actual}, e{expected};
    std::string        la, le;
    for(size_t line = 1;; ++line)
    {
        const bool has_a = static_cast<bool>(std::getline(a, la));
        const bool has_e = static_cast<bool>(std::getline(e, le));
        if(!has_a && !has_e) return "no difference";
        if(!has_a || !has_e || la != le)
            return "first difference at line " + std::to_string(line) +
                   "\n  actual:   " + (has_a ? la : "<end>") +
                   "\n  expected: " + (has_e ? le : "<end>");
    }
}

std::string
golden_path(const std::string& name)
{
    return std::string{AQLPROFILE_SPM_TEST_GOLDEN_DIR} + "/spm_" + name + ".txt";
}

class SpmGoldenTest : public ::testing::TestWithParam<SpmCase>
{
protected:
    ScopedEnv agent_check_override_{"AQLPROFILE_SPM_OVERRIDE_AGENT_CHECK", "1"};
};

TEST_P(SpmGoldenTest, CommandStreamsMatchGolden)
{
    const auto& c   = GetParam();
    auto        set = create_spm_packets(register_agent(c.topology), c.events, c.interval);
    ASSERT_EQ(set->status, HSA_STATUS_SUCCESS) << c.name;

    const std::string actual = describe(c, *set);
    const std::string path   = golden_path(c.name);

    if(const char* update = std::getenv("AQLPROFILE_UPDATE_GOLDENS");
       update != nullptr && std::string{update} == "1")
    {
        std::ofstream{path} << actual;
        GTEST_SKIP() << "golden written: " << path;
    }

    std::ifstream in{path};
    ASSERT_TRUE(in.good()) << "missing golden " << path
                           << " (generate it with AQLPROFILE_UPDATE_GOLDENS=1)";
    std::stringstream expected;
    expected << in.rdbuf();

    EXPECT_TRUE(actual == expected.str())
        << "SPM command stream or layout changed for " << c.name << "\n"
        << first_difference(actual, expected.str()) << "\n"
        << "If intended, regenerate with AQLPROFILE_UPDATE_GOLDENS=1 and explain the diff.";
}

TEST_P(SpmGoldenTest, CommandStreamsAreDeterministic)
{
    const auto& c     = GetParam();
    auto        first = create_spm_packets(register_agent(c.topology), c.events, c.interval);
    auto        again = create_spm_packets(register_agent(c.topology), c.events, c.interval);
    ASSERT_EQ(first->status, HSA_STATUS_SUCCESS);
    ASSERT_EQ(again->status, HSA_STATUS_SUCCESS);
    EXPECT_EQ(describe(c, *first), describe(c, *again));
}

INSTANTIATE_TEST_SUITE_P(ExistingArchitectures,
                         SpmGoldenTest,
                         ::testing::ValuesIn(existing_arch_cases()),
                         case_name);

// AIGC counters (GL2A, GL2C) are not XCC SPM counters: SPM rejects them on gfx1250.
TEST(SpmGfx1250, Gl2IsNotAnSpmBlock)
{
    ScopedEnv agent_check_override{"AQLPROFILE_SPM_OVERRIDE_AGENT_CHECK", "1"};

    for(uint32_t block : {uint32_t{HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_GL2A},
                          uint32_t{HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_GL2C}})
    {
        const auto event = make_event(block, 1);
        EXPECT_FALSE(aqlprofile_spm_is_event_supported(
            register_agent(Topology{"gfx1250", 1, 2, 2, 2 * 2 * 9 * 2}), event))
            << "block " << block;
    }
}

// The SPM builder is cached per agent and shared by all its sessions. A START stream must not
// depend on the streams built before it (it used to skip the initial GRBM_GFX_INDEX broadcast
// write after the first session).
TEST(SpmStreams, StartStreamDoesNotDependOnPreviousSessions)
{
    ScopedEnv agent_check_override{"AQLPROFILE_SPM_OVERRIDE_AGENT_CHECK", "1"};

    // A CU count no other test uses: factories are cached by name and CU count, so the first
    // call below is the first SPM session of its builder.
    Topology fresh                                   = gfx942_topology;
    fresh.cu_num                                     = 296;
    const std::vector<aqlprofile_pmc_event_t> events = {
        make_event(HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ, 4)};

    auto first  = create_spm_packets(register_agent(fresh), events, 1216);
    auto second = create_spm_packets(register_agent(fresh), events, 1216);
    ASSERT_EQ(first->status, HSA_STATUS_SUCCESS);
    ASSERT_EQ(second->status, HSA_STATUS_SUCCESS);

    const auto a = aql_pm4_ib_dwords(&first->packets.start_packet);
    const auto b = aql_pm4_ib_dwords(&second->packets.start_packet);
    EXPECT_EQ(a.size(), b.size());
    EXPECT_EQ(fnv1a(a.data(), a.size()), fnv1a(b.data(), b.size()));
}
}  // namespace spm_golden_tests
