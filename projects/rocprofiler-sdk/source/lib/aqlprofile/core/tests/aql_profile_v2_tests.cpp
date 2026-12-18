// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "lib/aqlprofile/aqlprofile.hpp"
#include "lib/aqlprofile/core/logger.hpp"
#include "lib/aqlprofile/core/spm_common.hpp"
#include "lib/aqlprofile/core/pm4_factory.h"
#include "lib/common/environment.hpp"

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <memory>
#include <set>

extern "C" int
aql_profile_v2_c_compatibility_test(void);

struct spm_state_t;
uint64_t
decode_segment_timestamp(const SpmBufferDesc& desc, const void* spm_data, size_t size);
bool
has_drained_past_end_timestamps(uint32_t                       num_xcc,
                                const SpmControl*              controls,
                                const std::array<uint64_t, 8>& consumer_last_ts);
bool
has_new_visible_begin_timestamp(uint32_t                       num_xcc,
                                const std::array<uint64_t, 8>& current_begin_ts,
                                const std::array<uint64_t, 8>& last_begin_ts);
size_t
trim_spm_segments(const SpmBufferDesc& desc,
                  const void*          spm_data,
                  size_t               size,
                  uint64_t             begin_ts,
                  uint64_t             end_ts,
                  bool                 allow_post_end_segment,
                  size_t*              offset_out);

namespace aql_profile_v2_tests
{
class AqlProfileV2Test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Initialize test data structures
        memset(&test_agent_info_, 0, sizeof(test_agent_info_));
        memset(&test_agent_info_v1_, 0, sizeof(test_agent_info_v1_));
        memset(&test_handle_, 0, sizeof(test_handle_));
        memset(&test_agent_handle_, 0, sizeof(test_agent_handle_));

        // Set up default agent info
        test_agent_info_.agent_gfxip          = "gfx90a";
        test_agent_info_.xcc_num              = 1;
        test_agent_info_.se_num               = 8;
        test_agent_info_.cu_num               = 104;
        test_agent_info_.shader_arrays_per_se = 2;

        // Set up default agent info v1
        test_agent_info_v1_.agent_gfxip          = "gfx90a";
        test_agent_info_v1_.xcc_num              = 1;
        test_agent_info_v1_.se_num               = 8;
        test_agent_info_v1_.cu_num               = 104;
        test_agent_info_v1_.shader_arrays_per_se = 2;
        test_agent_info_v1_.domain               = 0;
        test_agent_info_v1_.location_id          = 0x12345678;

        test_handle_.handle       = 0x1234567890ABCDEF;
        test_agent_handle_.handle = 0xFEDCBA0987654321;
    }

    aqlprofile_agent_info_t    test_agent_info_;
    aqlprofile_agent_info_v1_t test_agent_info_v1_;
    aqlprofile_handle_t        test_handle_;
    aqlprofile_agent_handle_t  test_agent_handle_;
};

// Test enum values and ranges
TEST_F(AqlProfileV2Test, EnumValues)
{
    // Test memory hint enum
    EXPECT_EQ(AQLPROFILE_MEMORY_HINT_NONE, 0);
    EXPECT_EQ(AQLPROFILE_MEMORY_HINT_HOST, 1);
    EXPECT_EQ(AQLPROFILE_MEMORY_HINT_DEVICE_UNCACHED, 2);
    EXPECT_EQ(AQLPROFILE_MEMORY_HINT_DEVICE_COHERENT, 3);
    EXPECT_EQ(AQLPROFILE_MEMORY_HINT_DEVICE_NONCOHERENT, 4);
    EXPECT_GT(AQLPROFILE_MEMORY_HINT_LAST, AQLPROFILE_MEMORY_HINT_DEVICE_NONCOHERENT);

    // Test agent version enum
    EXPECT_EQ(AQLPROFILE_AGENT_VERSION_NONE, 0);
    EXPECT_EQ(AQLPROFILE_AGENT_VERSION_V0, 1);
    EXPECT_EQ(AQLPROFILE_AGENT_VERSION_V1, 2);
    EXPECT_GT(AQLPROFILE_AGENT_VERSION_LAST, AQLPROFILE_AGENT_VERSION_V1);

    // Test accumulation type enum
    EXPECT_EQ(AQLPROFILE_ACCUMULATION_NONE, 0);
    EXPECT_EQ(AQLPROFILE_ACCUMULATION_LO_RES, 1);
    EXPECT_EQ(AQLPROFILE_ACCUMULATION_HI_RES, 2);
    EXPECT_GT(AQLPROFILE_ACCUMULATION_LAST, AQLPROFILE_ACCUMULATION_HI_RES);
}

// Test block name enum coverage
TEST_F(AqlProfileV2Test, BlockNameEnum)
{
    // Test that reserved blocks are in the expected range
    EXPECT_EQ(AQLPROFILE_BLOCK_NAME_RESERVED_0, HSA_VEN_AMD_AQLPROFILE_BLOCKS_NUMBER);
    EXPECT_EQ(AQLPROFILE_BLOCK_NAME_RESERVED_1, HSA_VEN_AMD_AQLPROFILE_BLOCKS_NUMBER + 1);

    // Test that new block names are defined
    EXPECT_GT(AQLPROFILE_BLOCK_NAME_CHA, AQLPROFILE_BLOCK_NAME_RESERVED_5);
    EXPECT_GT(AQLPROFILE_BLOCK_NAME_CHC, AQLPROFILE_BLOCK_NAME_CHA);
    EXPECT_GT(AQLPROFILE_BLOCK_NAME_SQG, AQLPROFILE_BLOCK_NAME_GRBMH);

    // Test final block count
    EXPECT_GT(AQLPROFILE_BLOCKS_NUMBER, HSA_VEN_AMD_AQLPROFILE_BLOCKS_NUMBER);
}

// Test buffer descriptor flags structure
TEST_F(AqlProfileV2Test, BufferDescFlags)
{
    aqlprofile_buffer_desc_flags_t flags;

    // Test raw access
    flags.raw = 0;
    EXPECT_EQ(flags.device_access, 0);
    EXPECT_EQ(flags.host_access, 0);
    EXPECT_EQ(flags.memory_hint, 0);

    // Test individual field access
    flags.device_access = 1;
    flags.host_access   = 1;
    flags.memory_hint   = AQLPROFILE_MEMORY_HINT_HOST;

    EXPECT_EQ(flags.device_access, 1);
    EXPECT_EQ(flags.host_access, 1);
    EXPECT_EQ(flags.memory_hint, AQLPROFILE_MEMORY_HINT_HOST);

    // Test field width constraints
    flags.memory_hint = 0x3F;  // 6 bits max
    EXPECT_EQ(flags.memory_hint, 0x3F);

    // Test bit manipulation
    uint32_t expected = (1 << 0) | (1 << 1) | (0x3F << 2);
    EXPECT_EQ(flags.raw, expected);
}

// Test PMC event flags structure
TEST_F(AqlProfileV2Test, PmcEventFlags)
{
    aqlprofile_pmc_event_flags_t flags;

    // Test raw access
    flags.raw = 0;
    EXPECT_EQ(flags.sq_flags.accum, 0);

    // Test accumulation field
    flags.sq_flags.accum = AQLPROFILE_ACCUMULATION_LO_RES;
    EXPECT_EQ(flags.sq_flags.accum, AQLPROFILE_ACCUMULATION_LO_RES);

    flags.sq_flags.accum = AQLPROFILE_ACCUMULATION_HI_RES;
    EXPECT_EQ(flags.sq_flags.accum, AQLPROFILE_ACCUMULATION_HI_RES);

    // Test field width (3 bits for accumulation)
    flags.sq_flags.accum = 0x7;  // 3 bits max
    EXPECT_EQ(flags.sq_flags.accum, 0x7);
}

// Test PMC event structure
TEST_F(AqlProfileV2Test, PmcEvent)
{
    aqlprofile_pmc_event_t event;

    event.block_index          = 42;
    event.event_id             = 123;
    event.flags.raw            = 0;
    event.flags.sq_flags.accum = AQLPROFILE_ACCUMULATION_HI_RES;
    event.block_name           = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;

    EXPECT_EQ(event.block_index, 42);
    EXPECT_EQ(event.event_id, 123);
    EXPECT_EQ(event.flags.sq_flags.accum, AQLPROFILE_ACCUMULATION_HI_RES);
    EXPECT_EQ(event.block_name, HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ);
}

// Test agent info structure
TEST_F(AqlProfileV2Test, AgentInfo)
{
    EXPECT_STREQ(test_agent_info_.agent_gfxip, "gfx90a");
    EXPECT_EQ(test_agent_info_.xcc_num, 1);
    EXPECT_EQ(test_agent_info_.se_num, 8);
    EXPECT_EQ(test_agent_info_.cu_num, 104);
    EXPECT_EQ(test_agent_info_.shader_arrays_per_se, 2);

    // Test with different GPU configurations
    aqlprofile_agent_info_t gfx11_info;
    gfx11_info.agent_gfxip          = "gfx1100";
    gfx11_info.xcc_num              = 2;
    gfx11_info.se_num               = 6;
    gfx11_info.cu_num               = 96;
    gfx11_info.shader_arrays_per_se = 4;

    EXPECT_STREQ(gfx11_info.agent_gfxip, "gfx1100");
    EXPECT_EQ(gfx11_info.xcc_num, 2);
    EXPECT_EQ(gfx11_info.se_num, 6);
    EXPECT_EQ(gfx11_info.cu_num, 96);
    EXPECT_EQ(gfx11_info.shader_arrays_per_se, 4);
}

// Test agent info v1 structure (extended version)
TEST_F(AqlProfileV2Test, AgentInfoV1)
{
    EXPECT_STREQ(test_agent_info_v1_.agent_gfxip, "gfx90a");
    EXPECT_EQ(test_agent_info_v1_.xcc_num, 1);
    EXPECT_EQ(test_agent_info_v1_.se_num, 8);
    EXPECT_EQ(test_agent_info_v1_.cu_num, 104);
    EXPECT_EQ(test_agent_info_v1_.shader_arrays_per_se, 2);
    EXPECT_EQ(test_agent_info_v1_.domain, 0);
    EXPECT_EQ(test_agent_info_v1_.location_id, 0x12345678);

    // Test with different PCI information
    aqlprofile_agent_info_v1_t pci_info;
    pci_info.agent_gfxip = "gfx942";
    pci_info.domain      = 0x0001;
    pci_info.location_id = 0x00010203;  // Bus=1, Device=2, Function=3

    EXPECT_EQ(pci_info.domain, 0x0001);
    EXPECT_EQ(pci_info.location_id, 0x00010203);
}

// Test handle structures
TEST_F(AqlProfileV2Test, HandleStructures)
{
    EXPECT_EQ(test_handle_.handle, 0x1234567890ABCDEF);
    EXPECT_EQ(test_agent_handle_.handle, 0xFEDCBA0987654321);

    // Test handle comparison
    aqlprofile_handle_t handle1 = {0x123};
    aqlprofile_handle_t handle2 = {0x123};
    aqlprofile_handle_t handle3 = {0x456};

    EXPECT_EQ(handle1.handle, handle2.handle);
    EXPECT_NE(handle1.handle, handle3.handle);
}

// Test PMC profile structure
TEST_F(AqlProfileV2Test, PmcProfile)
{
    std::vector<aqlprofile_pmc_event_t> events(3);

    // Setup events
    events[0] = {0, 100, {0}, HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ};
    events[1] = {1, 200, {0}, HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_TA};
    events[2] = {2, 300, {0}, HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_TCA};

    aqlprofile_pmc_profile_t profile;
    profile.agent       = test_agent_handle_;
    profile.events      = events.data();
    profile.event_count = events.size();

    EXPECT_EQ(profile.agent.handle, test_agent_handle_.handle);
    EXPECT_EQ(profile.event_count, 3);
    EXPECT_EQ(profile.events[0].block_index, 0);
    EXPECT_EQ(profile.events[0].event_id, 100);
    EXPECT_EQ(profile.events[1].block_index, 1);
    EXPECT_EQ(profile.events[1].event_id, 200);
    EXPECT_EQ(profile.events[2].block_index, 2);
    EXPECT_EQ(profile.events[2].event_id, 300);
}

TEST_F(AqlProfileV2Test, SpmDecodeShaderEngineGlobal)
{
    int se_index  = 0;
    int sa_index  = 0;
    int wgp_index = 0;

    const hsa_status_t status =
        aqlprofile_spm_decode_shader_engine(-1, &se_index, &sa_index, &wgp_index);

    EXPECT_EQ(status, HSA_STATUS_SUCCESS);
    EXPECT_EQ(se_index, -1);
    EXPECT_EQ(sa_index, -1);
    EXPECT_EQ(wgp_index, -1);
}

TEST_F(AqlProfileV2Test, SpmDecodeShaderEngineBaseSe)
{
    int se_index  = -1;
    int sa_index  = -1;
    int wgp_index = -1;

    const hsa_status_t status =
        aqlprofile_spm_decode_shader_engine(3, &se_index, &sa_index, &wgp_index);

    EXPECT_EQ(status, HSA_STATUS_SUCCESS);
    EXPECT_EQ(se_index, 3);
    EXPECT_EQ(sa_index, 0);
    EXPECT_EQ(wgp_index, 0);
}

TEST_F(AqlProfileV2Test, SpmDecodeShaderEngineExpanded)
{
    int se_index  = -1;
    int sa_index  = -1;
    int wgp_index = -1;

    const int          packed = (7 << 24) | (5 << 16) | 11;
    const hsa_status_t status =
        aqlprofile_spm_decode_shader_engine(packed, &se_index, &sa_index, &wgp_index);

    EXPECT_EQ(status, HSA_STATUS_SUCCESS);
    EXPECT_EQ(se_index, 11);
    EXPECT_EQ(sa_index, 5);
    EXPECT_EQ(wgp_index, 7);
}

TEST_F(AqlProfileV2Test, SpmDecodeShaderEngineNullArgs)
{
    int se_index  = -1;
    int sa_index  = -1;
    int wgp_index = -1;

    EXPECT_EQ(aqlprofile_spm_decode_shader_engine(0, nullptr, &sa_index, &wgp_index),
              HSA_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(aqlprofile_spm_decode_shader_engine(0, &se_index, nullptr, &wgp_index),
              HSA_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(aqlprofile_spm_decode_shader_engine(0, &se_index, &sa_index, nullptr),
              HSA_STATUS_ERROR_INVALID_ARGUMENT);
}

// Test ATT parameter structure
TEST_F(AqlProfileV2Test, AttParameter)
{
    aqlprofile_att_parameter_t param;

    // Test basic parameter
    param.parameter_name = HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE;
    param.value          = 1;

    EXPECT_EQ(param.parameter_name, HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE);
    EXPECT_EQ(param.value, 1);

    // Test counter ID and SIMD mask fields
    param.parameter_name = HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK;
    param.counter_id     = 0x1234567;  // 28 bits max
    param.simd_mask      = 0xF;        // 4 bits max

    EXPECT_EQ(param.counter_id, 0x1234567);
    EXPECT_EQ(param.simd_mask, 0xF);
}

// Test ATT profile structure
TEST_F(AqlProfileV2Test, AttProfile)
{
    aqlprofile_agent_handle_t agent;
    agent.handle = 0xABCDEF1234567890;

    std::vector<aqlprofile_att_parameter_t> params(1);
    params[0].parameter_name = HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE;
    params[0].value          = 1;

    aqlprofile_att_profile_t profile;
    profile.agent           = agent;
    profile.parameters      = params.data();
    profile.parameter_count = params.size();

    EXPECT_EQ(profile.agent.handle, agent.handle);
    EXPECT_EQ(profile.parameter_count, 1);
    EXPECT_EQ(profile.parameters[0].parameter_name,
              HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE);
    EXPECT_EQ(profile.parameters[0].value, 1);
    // EXPECT_EQ(profile.parameters[1].parameter_name, AQLPROFILE_ATT_PARAMETER_NAME_RT_TIMESTAMP);
    // EXPECT_EQ(profile.parameters[1].value, AQLPROFILE_ATT_PARAMETER_RT_TIMESTAMP_ENABLE);
}

// Test PMC AQL packets structure
TEST_F(AqlProfileV2Test, PmcAqlPackets)
{
    aqlprofile_pmc_aql_packets_t packets;

    // Initialize packet headers
    packets.start_packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;
    packets.stop_packet.header  = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;
    packets.read_packet.header  = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;

    // Test packet initialization
    EXPECT_EQ(packets.start_packet.header & HSA_PACKET_HEADER_TYPE,
              HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE);
    EXPECT_EQ(packets.stop_packet.header & HSA_PACKET_HEADER_TYPE,
              HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE);
    EXPECT_EQ(packets.read_packet.header & HSA_PACKET_HEADER_TYPE,
              HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE);
}

// Test ATT control AQL packets structure
TEST_F(AqlProfileV2Test, AttControlAqlPackets)
{
    aqlprofile_att_control_aql_packets_t packets;

    // Initialize packet headers
    packets.start_packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;
    packets.stop_packet.header  = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;

    // Test packet initialization
    EXPECT_EQ(packets.start_packet.header & HSA_PACKET_HEADER_TYPE,
              HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE);
    EXPECT_EQ(packets.stop_packet.header & HSA_PACKET_HEADER_TYPE,
              HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE);
}

// Test ATT code object data structure
TEST_F(AqlProfileV2Test, AttCodeobjData)
{
    aqlprofile_att_codeobj_data_t data;

    data.id           = 0x123456789ABCDEF0;
    data.addr         = 0xDEADBEEFCAFEBABE;
    data.size         = 0x10000;
    data.agent.handle = 0x1122334455667788;
    data.isUnload     = 1;
    data.fromStart    = 0;

    EXPECT_EQ(data.id, 0x123456789ABCDEF0);
    EXPECT_EQ(data.addr, 0xDEADBEEFCAFEBABE);
    EXPECT_EQ(data.size, 0x10000);
    EXPECT_EQ(data.agent.handle, 0x1122334455667788);
    EXPECT_EQ(data.isUnload, 1);
    EXPECT_EQ(data.fromStart, 0);
}

// Test info type enum values
TEST_F(AqlProfileV2Test, InfoTypeEnum)
{
    EXPECT_EQ(AQLPROFILE_INFO_COMMAND_BUFFER_SIZE, 0);
    EXPECT_EQ(AQLPROFILE_INFO_PMC_DATA_SIZE, 1);
    EXPECT_EQ(AQLPROFILE_INFO_PMC_DATA, 2);
    EXPECT_EQ(AQLPROFILE_INFO_BLOCK_COUNTERS, 4);
    EXPECT_EQ(AQLPROFILE_INFO_BLOCK_ID, 5);
    EXPECT_EQ(AQLPROFILE_INFO_ENABLE_CMD, 6);
    EXPECT_EQ(AQLPROFILE_INFO_DISABLE_CMD, 7);
}

// Test RT timestamp parameter enum
TEST_F(AqlProfileV2Test, RtTimestampEnum)
{
    EXPECT_EQ(AQLPROFILE_ATT_PARAMETER_RT_TIMESTAMP_DEFAULT, 0);
    EXPECT_EQ(AQLPROFILE_ATT_PARAMETER_RT_TIMESTAMP_ENABLE, 1);
    EXPECT_EQ(AQLPROFILE_ATT_PARAMETER_RT_TIMESTAMP_DISABLE, 2);
}

// Test extended parameter names
TEST_F(AqlProfileV2Test, ExtendedParameterNames)
{
    EXPECT_EQ(AQLPROFILE_ATT_PARAMETER_NAME_BUFFER_SIZE_HIGH, 11);
    EXPECT_GT(AQLPROFILE_ATT_PARAMETER_NAME_RT_TIMESTAMP,
              AQLPROFILE_ATT_PARAMETER_NAME_BUFFER_SIZE_HIGH);
}

// Test structure sizes and alignment
TEST_F(AqlProfileV2Test, StructureSizes)
{
    // Verify key structure sizes are reasonable
    EXPECT_GT(sizeof(aqlprofile_handle_t), 0);
    EXPECT_GT(sizeof(aqlprofile_agent_handle_t), 0);
    EXPECT_GT(sizeof(aqlprofile_buffer_desc_flags_t), 0);
    EXPECT_GT(sizeof(aqlprofile_pmc_event_flags_t), 0);
    EXPECT_GT(sizeof(aqlprofile_pmc_event_t), 0);
    EXPECT_GT(sizeof(aqlprofile_agent_info_t), 0);
    EXPECT_GT(sizeof(aqlprofile_agent_info_v1_t), 0);
    EXPECT_GT(sizeof(aqlprofile_agent_info_v2_t), 0);
    EXPECT_GT(sizeof(aqlprofile_pmc_profile_t), 0);
    EXPECT_GT(sizeof(aqlprofile_att_parameter_t), 0);
    EXPECT_GT(sizeof(aqlprofile_att_profile_t), 0);
    EXPECT_GT(sizeof(aqlprofile_pmc_aql_packets_t), 0);
    EXPECT_GT(sizeof(aqlprofile_att_control_aql_packets_t), 0);
    EXPECT_GT(sizeof(aqlprofile_att_codeobj_data_t), 0);

    // Verify v1 structure is larger than base version
    EXPECT_GT(sizeof(aqlprofile_agent_info_v1_t), sizeof(aqlprofile_agent_info_t));

    // Verify v2 structure is larger than v1 (v2 appends the cu_bitmap description)
    EXPECT_GT(sizeof(aqlprofile_agent_info_v2_t), sizeof(aqlprofile_agent_info_v1_t));

    // Verify handle structures are 8 bytes (uint64_t)
    EXPECT_EQ(sizeof(aqlprofile_handle_t), 8);
    EXPECT_EQ(sizeof(aqlprofile_agent_handle_t), 8);
}

// Test union and bitfield functionality
TEST_F(AqlProfileV2Test, UnionBitfieldFunctionality)
{
    // Test buffer descriptor flags union
    aqlprofile_buffer_desc_flags_t flags;
    flags.raw = 0xFFFFFFFF;

    // Check that bitfields are properly masked
    EXPECT_EQ(flags.device_access, 1);   // 1 bit
    EXPECT_EQ(flags.host_access, 1);     // 1 bit
    EXPECT_EQ(flags.memory_hint, 0x3F);  // 6 bits

    // Test PMC event flags union
    aqlprofile_pmc_event_flags_t pmc_flags;
    pmc_flags.raw = 0xFFFFFFFF;

    EXPECT_EQ(pmc_flags.sq_flags.accum, 0x7);  // 3 bits

    // Test ATT parameter union
    aqlprofile_att_parameter_t param;
    param.value = 0xFFFFFFFF;

    EXPECT_EQ(param.counter_id, 0x0FFFFFFF);  // 28 bits
    EXPECT_EQ(param.simd_mask, 0xF);          // 4 bits
}

// Test default/invalid values handling
TEST_F(AqlProfileV2Test, DefaultInvalidValues)
{
    // Test zero-initialized structures
    aqlprofile_handle_t zero_handle = {0};
    EXPECT_EQ(zero_handle.handle, 0);

    aqlprofile_agent_info_t zero_info = {};
    EXPECT_EQ(zero_info.agent_gfxip, nullptr);
    EXPECT_EQ(zero_info.xcc_num, 0);
    EXPECT_EQ(zero_info.se_num, 0);
    EXPECT_EQ(zero_info.cu_num, 0);
    EXPECT_EQ(zero_info.shader_arrays_per_se, 0);

    // Test with maximum values
    aqlprofile_pmc_event_t max_event = {};
    max_event.block_index            = UINT32_MAX;
    max_event.event_id               = UINT32_MAX;
    max_event.flags.raw              = UINT32_MAX;

    EXPECT_EQ(max_event.block_index, UINT32_MAX);
    EXPECT_EQ(max_event.event_id, UINT32_MAX);
    EXPECT_EQ(max_event.flags.raw, UINT32_MAX);
}

TEST_F(AqlProfileV2Test, CCompatibilityTranslationUnit)
{
    EXPECT_EQ(aql_profile_v2_c_compatibility_test(), 0);
}

// Mock callback functions for testing
class CallbackMock
{
public:
    MOCK_METHOD(hsa_status_t,
                memory_alloc,
                (void** ptr, uint64_t size, aqlprofile_buffer_desc_flags_t flags, void* userdata),
                ());
    MOCK_METHOD(void, memory_dealloc, (void* ptr, void* userdata), ());
    MOCK_METHOD(hsa_status_t,
                memory_copy,
                (void* dst, const void* src, size_t size, void* userdata),
                ());
    MOCK_METHOD(
        hsa_status_t,
        pmc_data_callback,
        (aqlprofile_pmc_event_t event, uint64_t counter_id, uint64_t counter_value, void* userdata),
        ());
    MOCK_METHOD(hsa_status_t,
                att_data_callback,
                (uint32_t shader, void* buffer, uint64_t size, void* callback_data),
                ());
    MOCK_METHOD(hsa_status_t, eventname_callback, (int id, const char* name, void* data), ());
    MOCK_METHOD(
        hsa_status_t,
        coordinate_callback,
        (int position, int id, int extent, int coordinate, const char* name, void* userdata),
        ());
};

// Test callback function signatures
TEST_F(AqlProfileV2Test, CallbackSignatures)
{
    CallbackMock mock;

    // Test that callback function pointers can be assigned
    aqlprofile_memory_alloc_callback_t alloc_cb = [](void**                         ptr,
                                                     uint64_t                       size,
                                                     aqlprofile_buffer_desc_flags_t flags,
                                                     void* userdata) -> hsa_status_t {
        return HSA_STATUS_SUCCESS;
    };

    aqlprofile_memory_dealloc_callback_t dealloc_cb = [](void* ptr, void* userdata) -> void {};

    aqlprofile_memory_copy_t copy_cb =
        [](void* dst, const void* src, size_t size, void* userdata) -> hsa_status_t {
        return HSA_STATUS_SUCCESS;
    };

    aqlprofile_pmc_data_callback_t pmc_cb = [](aqlprofile_pmc_event_t event,
                                               uint64_t               counter_id,
                                               uint64_t               counter_value,
                                               void*                  userdata) -> hsa_status_t {
        return HSA_STATUS_SUCCESS;
    };

    aqlprofile_att_data_callback_t att_cb =
        [](uint32_t shader, void* buffer, uint64_t size, void* callback_data) -> hsa_status_t {
        return HSA_STATUS_SUCCESS;
    };

    aqlprofile_eventname_callback_t event_cb =
        [](int id, const char* name, void* data) -> hsa_status_t { return HSA_STATUS_SUCCESS; };

    aqlprofile_coordinate_callback_t coord_cb =
        [](int position, int id, int extent, int coordinate, const char* name, void* userdata)
        -> hsa_status_t { return HSA_STATUS_SUCCESS; };

    // Verify callbacks are assigned
    EXPECT_NE(alloc_cb, nullptr);
    EXPECT_NE(dealloc_cb, nullptr);
    EXPECT_NE(copy_cb, nullptr);
    EXPECT_NE(pmc_cb, nullptr);
    EXPECT_NE(att_cb, nullptr);
    EXPECT_NE(event_cb, nullptr);
    EXPECT_NE(coord_cb, nullptr);
}

// Test actual aqlprofile API functions
class AqlProfileV2ApiTest : public AqlProfileV2Test
{
protected:
    void SetUp() override
    {
        AqlProfileV2Test::SetUp();
        // Initialize callback counters for verification
        callback_call_count_ = 0;
        last_callback_id_    = -1;
        last_callback_name_  = "";
    }

    static int                                                   callback_call_count_;
    static int                                                   last_callback_id_;
    static std::string                                           last_callback_name_;
    static std::vector<aqlprofile_spm_available_configuration_t> captured_spm_configs_;

    // Mock callback functions for testing
    static hsa_status_t eventname_callback_mock(int id, const char* name, void* data)
    {
        callback_call_count_++;
        last_callback_id_ = id;
        if(name) last_callback_name_ = name;
        return HSA_STATUS_SUCCESS;
    }

    static hsa_status_t coordinate_callback_mock(int         position,
                                                 int         id,
                                                 int         extent,
                                                 int         coordinate,
                                                 const char* name,
                                                 void*       userdata)
    {
        callback_call_count_++;
        return HSA_STATUS_SUCCESS;
    }

    static hsa_status_t pmc_data_callback_mock(aqlprofile_pmc_event_t event,
                                               uint64_t               counter_id,
                                               uint64_t               counter_value,
                                               void*                  userdata)
    {
        callback_call_count_++;
        return HSA_STATUS_SUCCESS;
    }

    static hsa_status_t att_data_callback_mock(uint32_t shader,
                                               void*    buffer,
                                               uint64_t size,
                                               void*    callback_data)
    {
        callback_call_count_++;
        return HSA_STATUS_SUCCESS;
    }

    static hsa_status_t memory_alloc_mock(void**                         ptr,
                                          uint64_t                       size,
                                          aqlprofile_buffer_desc_flags_t flags,
                                          void*                          userdata)
    {
        if(ptr && size > 0)
        {
            *ptr = malloc(size);
            return *ptr ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    static void memory_dealloc_mock(void* ptr, void* userdata)
    {
        if(ptr) free(ptr);
    }

    static hsa_status_t memory_copy_mock(void* dst, const void* src, size_t size, void* userdata)
    {
        if(dst && src && size > 0)
        {
            memcpy(dst, src, size);
            return HSA_STATUS_SUCCESS;
        }
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    static hsa_status_t record_memory_copy(void* dst, const void* src, size_t size, void* userdata)
    {
        auto*       copies = static_cast<std::vector<std::vector<uint8_t>>*>(userdata);
        const auto* bytes  = static_cast<const uint8_t*>(src);
        copies->emplace_back(bytes, bytes + size);
        return memory_copy_mock(dst, src, size, nullptr);
    }

    struct tracked_memory
    {
        size_t          allocations = 0;
        size_t          copies      = 0;
        std::set<void*> live{};
    };

    static hsa_status_t tracked_alloc(void**                         ptr,
                                      uint64_t                       size,
                                      aqlprofile_buffer_desc_flags_t flags,
                                      void*                          userdata)
    {
        const auto status = memory_alloc_mock(ptr, size, flags, nullptr);
        if(status != HSA_STATUS_SUCCESS) return status;
        auto* memory = static_cast<tracked_memory*>(userdata);
        ++memory->allocations;
        memory->live.insert(*ptr);
        return status;
    }

    static void tracked_dealloc(void* ptr, void* userdata)
    {
        static_cast<tracked_memory*>(userdata)->live.erase(ptr);
        memory_dealloc_mock(ptr, nullptr);
    }

    static hsa_status_t failing_memory_copy(void*, const void*, size_t, void* userdata)
    {
        ++static_cast<tracked_memory*>(userdata)->copies;
        return HSA_STATUS_ERROR;
    }

    static hsa_status_t capture_spm_configurations(
        const aqlprofile_spm_available_configuration_t* cfg,
        size_t                                          count,
        void*)
    {
        captured_spm_configs_.assign(cfg, cfg + count);
        return HSA_STATUS_SUCCESS;
    }
};

// Initialize static members
int                                                   AqlProfileV2ApiTest::callback_call_count_ = 0;
int                                                   AqlProfileV2ApiTest::last_callback_id_   = -1;
std::string                                           AqlProfileV2ApiTest::last_callback_name_ = "";
std::vector<aqlprofile_spm_available_configuration_t> AqlProfileV2ApiTest::captured_spm_configs_{};

TEST_F(AqlProfileV2ApiTest, SpmQueryAgentConfigurations_NullCallback)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    EXPECT_EQ(aqlprofile_spm_query_agent_configurations(agent, nullptr, nullptr),
              HSA_STATUS_ERROR_INVALID_ARGUMENT);
}

TEST_F(AqlProfileV2ApiTest, SpmQueryAgentConfigurations_InvalidAgent)
{
    aqlprofile_agent_handle_t agent{};
    agent.handle = 99999;

    aqlprofile_spm_available_configurations_cb_t cb =
        [](const aqlprofile_spm_available_configuration_t*, size_t, void*) -> hsa_status_t {
        return HSA_STATUS_SUCCESS;
    };

    EXPECT_EQ(aqlprofile_spm_query_agent_configurations(agent, cb, nullptr),
              HSA_STATUS_ERROR_INVALID_AGENT);
}

TEST_F(AqlProfileV2ApiTest, SpmQueryAgentConfigurationsGfx9Interval)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    captured_spm_configs_.clear();

    ASSERT_EQ(aqlprofile_spm_query_agent_configurations(
                  agent, &AqlProfileV2ApiTest::capture_spm_configurations, nullptr),
              HSA_STATUS_SUCCESS);
    ASSERT_EQ(captured_spm_configs_.size(), 1u);
    EXPECT_EQ(captured_spm_configs_[0].interval.mode, AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_SCLK);
    EXPECT_EQ(captured_spm_configs_[0].interval.min_interval, 32u);
    EXPECT_EQ(captured_spm_configs_[0].interval.max_interval, static_cast<uint64_t>(0x10000 - 32));
}

TEST_F(AqlProfileV2ApiTest, SpmQueryAgentConfigurationsGfx11Interval)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx1100";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    captured_spm_configs_.clear();

    ASSERT_EQ(aqlprofile_spm_query_agent_configurations(
                  agent, &AqlProfileV2ApiTest::capture_spm_configurations, nullptr),
              HSA_STATUS_SUCCESS);
    ASSERT_EQ(captured_spm_configs_.size(), 2u);
    EXPECT_EQ(captured_spm_configs_[0].interval.mode, AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_SCLK);
    EXPECT_EQ(captured_spm_configs_[0].interval.min_interval, 1u);
    EXPECT_EQ(captured_spm_configs_[0].interval.max_interval, 0x10000u);
    EXPECT_EQ(captured_spm_configs_[1].interval.mode, AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_REFCLK);
    EXPECT_EQ(captured_spm_configs_[1].interval.min_interval, 1u);
    EXPECT_EQ(captured_spm_configs_[1].interval.max_interval, 0x10000u);
}

TEST_F(AqlProfileV2ApiTest, SpmIsEventSupportedGpuGateStillClosed)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx1100";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
    event.event_id   = 1;

    EXPECT_FALSE(aqlprofile_spm_is_event_supported(agent, event));
}

TEST_F(AqlProfileV2ApiTest, SpmIsEventSupportedGfx9SqDefaultDepth)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
    event.event_id   = 1;

    EXPECT_TRUE(aqlprofile_spm_is_event_supported(agent, event));
}

TEST_F(AqlProfileV2ApiTest, SpmIsEventSupportedGfx9SqRejectsWrongExplicitDepth)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name            = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
    event.event_id              = 1;
    event.flags.spm_flags.depth = AQLPROFILE_SPM_DEPTH_16_BITS;

    EXPECT_FALSE(aqlprofile_spm_is_event_supported(agent, event));
}

TEST_F(AqlProfileV2ApiTest, SpmIsEventSupportedGfx9SqAcceptsExplicit32Bit)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name            = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
    event.event_id              = 1;
    event.flags.spm_flags.depth = AQLPROFILE_SPM_DEPTH_32_BITS;

    EXPECT_TRUE(aqlprofile_spm_is_event_supported(agent, event));
}

TEST_F(AqlProfileV2ApiTest, SpmIsEventSupportedRejectsBlockWithoutSpmSupport)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx900";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_GRBM;
    event.event_id   = 1;

    EXPECT_FALSE(aqlprofile_spm_is_event_supported(agent, event));
}

TEST_F(AqlProfileV2ApiTest, SpmIsEventSupportedNonSqDepthOptions)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SPI;
    event.event_id   = 1;

    event.flags.spm_flags.depth = AQLPROFILE_SPM_DEPTH_NONE;
    EXPECT_TRUE(aqlprofile_spm_is_event_supported(agent, event));

    event.flags.spm_flags.depth = AQLPROFILE_SPM_DEPTH_16_BITS;
    EXPECT_TRUE(aqlprofile_spm_is_event_supported(agent, event));

    event.flags.spm_flags.depth = AQLPROFILE_SPM_DEPTH_32_BITS;
    EXPECT_TRUE(aqlprofile_spm_is_event_supported(agent, event));
}

TEST_F(AqlProfileV2ApiTest, SpmGetTimestampsInvalidHandle)
{
    uint64_t begin_ts[1] = {};
    uint64_t end_ts[1]   = {};

    EXPECT_EQ(aqlprofile_spm_get_timestamps(
                  aqlprofile_handle_t{.handle = 0xDEADBEEF}, 1, begin_ts, end_ts),
              HSA_STATUS_ERROR_NOT_INITIALIZED);
}

TEST_F(AqlProfileV2ApiTest, SpmGetTimestampsNullArgs)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SPI;
    event.event_id   = 1;

    aqlprofile_spm_profile_t profile{};
    profile.aql_agent   = agent;
    profile.events      = &event;
    profile.event_count = 1;
    profile.alloc_cb    = memory_alloc_mock;
    profile.dealloc_cb  = memory_dealloc_mock;
    profile.memcpy_cb   = memory_copy_mock;

    aqlprofile_handle_t          handle{};
    aqlprofile_spm_buffer_desc_t desc{};
    aqlprofile_spm_aql_packets_t packets{};
    ASSERT_EQ(aqlprofile_spm_create_packets(&handle, &desc, &packets, profile, 0),
              HSA_STATUS_SUCCESS);

    uint64_t begin_ts[2] = {};
    uint64_t end_ts[2]   = {};

    EXPECT_EQ(aqlprofile_spm_get_timestamps(handle, 2, nullptr, end_ts),
              HSA_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(aqlprofile_spm_get_timestamps(handle, 2, begin_ts, nullptr),
              HSA_STATUS_ERROR_INVALID_ARGUMENT);

    aqlprofile_spm_delete_packets(handle);
}

TEST_F(AqlProfileV2ApiTest, SpmGetTimestampsBeforeStartReturnsNotInitialized)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SPI;
    event.event_id   = 1;

    aqlprofile_spm_profile_t profile{};
    profile.aql_agent   = agent;
    profile.events      = &event;
    profile.event_count = 1;
    profile.alloc_cb    = memory_alloc_mock;
    profile.dealloc_cb  = memory_dealloc_mock;
    profile.memcpy_cb   = memory_copy_mock;

    aqlprofile_handle_t          handle{};
    aqlprofile_spm_buffer_desc_t desc{};
    aqlprofile_spm_aql_packets_t packets{};
    ASSERT_EQ(aqlprofile_spm_create_packets(&handle, &desc, &packets, profile, 0),
              HSA_STATUS_SUCCESS);

    uint64_t begin_ts[1] = {~0ull};
    uint64_t end_ts[1]   = {~0ull};

    ASSERT_EQ(aqlprofile_spm_get_timestamps(handle, 1, begin_ts, end_ts),
              HSA_STATUS_ERROR_NOT_INITIALIZED);
    EXPECT_EQ(begin_ts[0], ~0ull);
    EXPECT_EQ(end_ts[0], ~0ull);

    aqlprofile_spm_delete_packets(handle);
}

TEST_F(AqlProfileV2ApiTest, SpmTcaProgramsOneDelayPerInstance)
{
    using rocprofiler::common::env_config;
    using rocprofiler::common::env_store;

    struct tca_case_t
    {
        const char* gfxip;
        uint32_t    se_num;
        uint32_t    tca_count;
    };

    // SPM is disabled on gfx90a unless the agent check is overridden.
    auto spm_override = env_store{{env_config{"AQLPROFILE_SPM_OVERRIDE_AGENT_CHECK", "1", 1}}};
    ASSERT_TRUE(spm_override.push());

    // gfx908 goes last: Mi100Factory shares its static block table with the gfx942/gfx950
    // factories, which Pm4Factory can return from its cache without rebuilding that table.
    for(const auto& [gfxip, se_num, tca_count] : {tca_case_t{"gfx942", 4, 2},
                                                  tca_case_t{"gfx950", 4, 2},
                                                  tca_case_t{"gfx90a", 8, 4},
                                                  tca_case_t{"gfx908", 8, 4}})
    {
        aqlprofile_agent_info_v1_t info{};
        info.agent_gfxip          = gfxip;
        info.xcc_num              = 1;
        info.se_num               = se_num;
        info.cu_num               = 64;
        info.shader_arrays_per_se = 2;
        info.domain               = 0;
        info.location_id          = 0x1234;
        auto agent                = aql_profile::RegisterAgent(&info);

        aqlprofile_pmc_event_t event{};
        event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_TCA;
        event.event_id   = 1;

        const auto* factory    = aql_profile::Pm4Factory::Create(agent);
        const auto* block_info = factory->GetBlockInfo(&event);
        ASSERT_EQ(block_info->instance_count, tca_count) << gfxip;

        std::vector<std::vector<uint8_t>> copies{};
        aqlprofile_spm_profile_t          profile{};
        profile.aql_agent   = agent;
        profile.events      = &event;
        profile.event_count = 1;
        profile.alloc_cb    = memory_alloc_mock;
        profile.dealloc_cb  = memory_dealloc_mock;
        profile.memcpy_cb   = record_memory_copy;
        profile.userdata    = &copies;

        aqlprofile_handle_t          handle{};
        aqlprofile_spm_buffer_desc_t desc{};
        aqlprofile_spm_aql_packets_t packets{};
        ASSERT_EQ(aqlprofile_spm_create_packets(&handle, &desc, &packets, profile, 0),
                  HSA_STATUS_SUCCESS);
        aqlprofile_spm_delete_packets(handle);
        ASSERT_EQ(copies.size(), 2u);

        const auto* ip_offsets = acquire_ip_offset_table(aql_profile::GetAgentInfo(agent));
        pm4_builder::CmdBuffer delay_write{};
        factory->GetCmdBuilder()->BuildWriteUConfigRegPacket(
            &delay_write, (*ip_offsets)[block_info->delay_info.reg], 0);
        ASSERT_EQ(delay_write.DwSize(), 3u);
        const auto* delay_write_dwords = static_cast<const uint32_t*>(delay_write.Data());

        const auto&           start_bytes = copies.front();
        std::vector<uint32_t> start(start_bytes.size() / sizeof(uint32_t));
        std::memcpy(start.data(), start_bytes.data(), start.size() * sizeof(uint32_t));

        std::vector<uint32_t> written_delays{};
        for(size_t i = 0; i + 2 < start.size(); ++i)
        {
            if(start[i] == delay_write_dwords[0] && start[i + 1] == delay_write_dwords[1])
                written_delays.push_back(start[i + 2]);
        }

        const auto*                 delays = block_info->delay_info.val;
        const std::vector<uint32_t> expected_delays(delays, delays + block_info->instance_count);
        EXPECT_EQ(written_delays, expected_delays) << gfxip;
    }
}

TEST_F(AqlProfileV2ApiTest, PmcCreateCopyFailureReleasesAllocations)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_GRBM;
    event.event_id   = 2;

    tracked_memory                 memory{};
    aqlprofile_handle_t            handle{};
    aqlprofile_pmc_aql_packets_t   packets{};
    const aqlprofile_pmc_profile_t profile{agent, &event, 1};
    EXPECT_EQ(aqlprofile_pmc_create_packets(&handle,
                                            &packets,
                                            profile,
                                            tracked_alloc,
                                            tracked_dealloc,
                                            failing_memory_copy,
                                            &memory),
              HSA_STATUS_ERROR);
    EXPECT_EQ(memory.copies, 1u);
    EXPECT_EQ(handle.handle, 0u);
    EXPECT_GT(memory.allocations, 0u);
    EXPECT_TRUE(memory.live.empty());
}

TEST_F(AqlProfileV2ApiTest, PmcGfx12SqHasEightCounters)
{
    constexpr uint32_t sq_counters = 8;
    for(const auto* gfxip : {"gfx1200", "gfx1201"})
    {
        SCOPED_TRACE(gfxip);
        aqlprofile_agent_info_v1_t info{};
        info.agent_gfxip          = gfxip;
        info.xcc_num              = 1;
        info.se_num               = 4;
        info.cu_num               = 64;
        info.shader_arrays_per_se = 2;
        info.domain               = 0;
        info.location_id          = 0x1234;
        auto agent                = aql_profile::RegisterAgent(&info);

        std::vector<aqlprofile_pmc_event_t> events(sq_counters + 1);
        for(uint32_t i = 0; i < events.size(); ++i)
        {
            events[i].block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
            events[i].event_id   = i + 1;
        }

        uint32_t                       counters = 0;
        const aqlprofile_pmc_profile_t query{agent, events.data(), 1};
        ASSERT_EQ(aqlprofile_get_pmc_info(&query, AQLPROFILE_INFO_BLOCK_COUNTERS, &counters),
                  HSA_STATUS_SUCCESS);
        EXPECT_EQ(counters, sq_counters);

        const auto create = [&](uint32_t count) {
            aqlprofile_handle_t            handle{};
            aqlprofile_pmc_aql_packets_t   packets{};
            const aqlprofile_pmc_profile_t profile{agent, events.data(), count};

            const auto status = aqlprofile_pmc_create_packets(&handle,
                                                              &packets,
                                                              profile,
                                                              memory_alloc_mock,
                                                              memory_dealloc_mock,
                                                              memory_copy_mock,
                                                              nullptr);
            if(status == HSA_STATUS_SUCCESS) aqlprofile_pmc_delete_packets(handle);
            return status;
        };
        EXPECT_EQ(create(sq_counters), HSA_STATUS_SUCCESS);
        EXPECT_EQ(create(sq_counters + 1), HSA_STATUS_ERROR);
    }
}

TEST_F(AqlProfileV2ApiTest, PmcGfx125xSqSpEventsUseSpSlots)
{
    for(const auto* gfxip : {"gfx1250", "gfx1251"})
    {
        SCOPED_TRACE(gfxip);
        aqlprofile_agent_info_v1_t info{};
        info.agent_gfxip          = gfxip;
        info.xcc_num              = 1;
        info.se_num               = 4;
        info.cu_num               = 64;
        info.shader_arrays_per_se = 2;
        info.domain               = 0;
        info.location_id          = 0x1234;
        auto agent                = aql_profile::RegisterAgent(&info);

        const auto event = [](auto block, uint32_t id) {
            aqlprofile_pmc_event_t ev{};
            ev.block_name = static_cast<hsa_ven_amd_aqlprofile_block_name_t>(block);
            ev.event_id   = id;
            return ev;
        };
        const auto sq = [&](uint32_t id) {
            return event(HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ, id);
        };
        const auto sp = [&](uint32_t id) { return event(AQLPROFILE_BLOCK_NAME_SP, id); };

        const auto create = [&](std::vector<aqlprofile_pmc_event_t> events,
                                std::vector<std::vector<uint8_t>>*  copies) {
            aqlprofile_handle_t            handle{};
            aqlprofile_pmc_aql_packets_t   packets{};
            const aqlprofile_pmc_profile_t profile{
                agent, events.data(), static_cast<uint32_t>(events.size())};
            const auto status =
                aqlprofile_pmc_create_packets(&handle,
                                              &packets,
                                              profile,
                                              memory_alloc_mock,
                                              memory_dealloc_mock,
                                              copies ? record_memory_copy : memory_copy_mock,
                                              copies);
            if(status == HSA_STATUS_SUCCESS) aqlprofile_pmc_delete_packets(handle);
            return status;
        };

        // Nonzero values written to SQ_PERFCOUNTER{n}_SELECT, keyed by n.
        const auto sq_selects = [&](std::vector<aqlprofile_pmc_event_t> events) {
            std::vector<std::vector<uint8_t>> copies{};
            EXPECT_EQ(create(events, &copies), HSA_STATUS_SUCCESS);
            std::map<uint32_t, uint32_t> selects{};
            if(copies.size() != 3) return selects;

            const auto&           start_bytes = copies[1];
            std::vector<uint32_t> start(start_bytes.size() / sizeof(uint32_t));
            std::memcpy(start.data(), start_bytes.data(), start.size() * sizeof(uint32_t));

            const auto* factory    = aql_profile::Pm4Factory::Create(agent);
            const auto  sq_event   = sq(0);
            const auto* block_info = factory->GetBlockInfo(&sq_event);
            const auto* ip_offsets = acquire_ip_offset_table(aql_profile::GetAgentInfo(agent));
            for(uint32_t i = 0; i < block_info->counter_count; ++i)
            {
                const auto& reg_info = block_info->counter_reg_info[i];
                for(const auto& [n, reg] : {std::make_pair(2 * i, reg_info.select_addr),
                                            std::make_pair(2 * i + 1, reg_info.select1_addr)})
                {
                    pm4_builder::CmdBuffer write{};
                    factory->GetCmdBuilder()->BuildWriteConfigRegPacket(
                        &write, (*ip_offsets)[reg], 0);
                    const auto* dw = static_cast<const uint32_t*>(write.Data());
                    for(size_t j = 0; j + 2 < start.size(); ++j)
                    {
                        if(start[j] == dw[0] && start[j + 1] == dw[1] && start[j + 2] != 0)
                            selects[n] = start[j + 2];
                    }
                }
            }
            return selects;
        };

        using select_map_t = std::map<uint32_t, uint32_t>;

        // SP selects on the SQ block go to the SP-capable SQ_PERFCOUNTER0/4/8/12 and SQ events
        // fill the odd logical counters in between.
        EXPECT_EQ(sq_selects({sq(4), sq(128), sq(942), sq(943), sq(944)}),
                  (select_map_t{{0, 942}, {2, 4}, {4, 943}, {6, 128}, {8, 944}}));

        // SP-block events and SP selects on the SQ block share the same four SP slots.
        EXPECT_EQ(sq_selects({sq(4), sp(940), sq(942)}),
                  (select_map_t{{0, 940}, {2, 4}, {4, 942}}));

        // Selects outside the SP range keep the plain SQ placement.
        EXPECT_EQ(sq_selects({sq(4), sq(706), sq(1022)}),
                  (select_map_t{{0, 4}, {2, 706}, {4, 1022}}));

        EXPECT_EQ(create({sq(4), sq(5), sq(6), sq(7), sq(940), sq(941), sq(942), sp(943)}, nullptr),
                  HSA_STATUS_SUCCESS);
        EXPECT_EQ(create({sq(940), sq(941), sq(942), sq(943), sp(944)}, nullptr), HSA_STATUS_ERROR);
        EXPECT_EQ(create({sq(4), sq(5), sq(6), sq(7), sq(8), sq(940), sq(941), sq(942), sq(943)},
                         nullptr),
                  HSA_STATUS_ERROR);

        const auto counter_block = [&](aqlprofile_pmc_event_t ev) {
            uint32_t                       block = 0;
            const aqlprofile_pmc_profile_t query{agent, &ev, 1};
            EXPECT_EQ(aqlprofile_get_pmc_info(&query, AQLPROFILE_INFO_COUNTER_BLOCK, &block),
                      HSA_STATUS_SUCCESS);
            return block;
        };
        EXPECT_EQ(counter_block(sq(942)), uint32_t{AQLPROFILE_BLOCK_NAME_SP});
        EXPECT_EQ(counter_block(sp(940)), uint32_t{AQLPROFILE_BLOCK_NAME_SP});
        EXPECT_EQ(counter_block(sq(4)), uint32_t{HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ});
        EXPECT_EQ(counter_block(sq(1022)), uint32_t{HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ});

        uint32_t                       block = 0;
        const auto                     ev    = sq(942);
        const aqlprofile_pmc_profile_t no_events{agent, nullptr, 0};
        const aqlprofile_pmc_profile_t one_event{agent, &ev, 1};
        EXPECT_EQ(aqlprofile_get_pmc_info(&no_events, AQLPROFILE_INFO_COUNTER_BLOCK, &block),
                  HSA_STATUS_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(aqlprofile_get_pmc_info(&one_event, AQLPROFILE_INFO_COUNTER_BLOCK, nullptr),
                  HSA_STATUS_ERROR_INVALID_ARGUMENT);

        // ACCUM_PREV would read the SQ counter before the SP slot, not the SP event.
        auto accumulated                 = sq(941);
        accumulated.flags.sq_flags.accum = AQLPROFILE_ACCUMULATION_LO_RES;
        EXPECT_EQ(create({sq(940), accumulated}, nullptr), HSA_STATUS_ERROR);

        if(std::string_view{gfxip} == "gfx1250")
        {
            EXPECT_TRUE(aqlprofile_spm_is_event_supported(agent, sq(4)));
            EXPECT_FALSE(aqlprofile_spm_is_event_supported(agent, sq(942)));
        }
    }
}

TEST_F(AqlProfileV2ApiTest, PmcSqSpSelectsOnlyUseSpSlotsOnGfx125x)
{
    for(const auto* gfxip : {"gfx1200", "gfx1201", "gfx942"})
    {
        SCOPED_TRACE(gfxip);
        aqlprofile_agent_info_v1_t info{};
        info.agent_gfxip          = gfxip;
        info.xcc_num              = 1;
        info.se_num               = 4;
        info.cu_num               = 64;
        info.shader_arrays_per_se = 2;
        info.domain               = 0;
        info.location_id          = 0x1234;
        auto agent                = aql_profile::RegisterAgent(&info);

        std::vector<aqlprofile_pmc_event_t> events(5);
        for(uint32_t i = 0; i < events.size(); ++i)
        {
            events[i].block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
            events[i].event_id   = 940 + i;
        }

        uint32_t                       block = 0;
        const aqlprofile_pmc_profile_t query{agent, events.data(), 1};
        ASSERT_EQ(aqlprofile_get_pmc_info(&query, AQLPROFILE_INFO_COUNTER_BLOCK, &block),
                  HSA_STATUS_SUCCESS);
        EXPECT_EQ(block, uint32_t{HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ});

        // Five selects in the gfx125x SP range are only limited by the SQ counter count here.
        aqlprofile_handle_t            handle{};
        aqlprofile_pmc_aql_packets_t   packets{};
        const aqlprofile_pmc_profile_t profile{
            agent, events.data(), static_cast<uint32_t>(events.size())};
        ASSERT_EQ(aqlprofile_pmc_create_packets(&handle,
                                                &packets,
                                                profile,
                                                memory_alloc_mock,
                                                memory_dealloc_mock,
                                                memory_copy_mock,
                                                nullptr),
                  HSA_STATUS_SUCCESS);
        aqlprofile_pmc_delete_packets(handle);
    }
}

TEST_F(AqlProfileV2ApiTest, SpmCreateFailureReleasesAllocations)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = "gfx942";
    info.xcc_num              = 1;
    info.se_num               = 4;
    info.cu_num               = 64;
    info.shader_arrays_per_se = 2;
    info.domain               = 0;
    info.location_id          = 0x1234;
    auto agent                = aql_profile::RegisterAgent(&info);

    aqlprofile_pmc_event_t event{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SPI;
    event.event_id   = 1;

    // REFCLK sampling needs gfx12, and is rejected after the output buffer is allocated.
    aqlprofile_spm_parameter_t refclk{AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_MODE,
                                      AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_REFCLK};

    struct failure_case_t
    {
        const char*                 name;
        aqlprofile_spm_parameter_t* parameter;
        hsa_status_t                status;
        size_t                      copies;
    };

    for(const auto& [name, parameter, status, copies] :
        {failure_case_t{"copy fails", nullptr, HSA_STATUS_ERROR, 1},
         failure_case_t{"REFCLK before gfx12", &refclk, HSA_STATUS_ERROR_INVALID_ARGUMENT, 0}})
    {
        tracked_memory           memory{};
        aqlprofile_spm_profile_t profile{};
        profile.aql_agent       = agent;
        profile.events          = &event;
        profile.event_count     = 1;
        profile.parameters      = parameter;
        profile.parameter_count = parameter ? 1 : 0;
        profile.alloc_cb        = tracked_alloc;
        profile.dealloc_cb      = tracked_dealloc;
        profile.memcpy_cb       = failing_memory_copy;
        profile.userdata        = &memory;

        aqlprofile_handle_t          handle{};
        aqlprofile_spm_buffer_desc_t desc{};
        aqlprofile_spm_aql_packets_t packets{};
        EXPECT_EQ(aqlprofile_spm_create_packets(&handle, &desc, &packets, profile, 0), status)
            << name;
        EXPECT_EQ(memory.copies, copies) << name;
        EXPECT_EQ(handle.handle, 0u) << name;
        EXPECT_GT(memory.allocations, 0u) << name;
        EXPECT_TRUE(memory.live.empty()) << name;
    }
}

namespace
{
std::vector<uint8_t>
make_spm_segments(const std::vector<uint64_t>& timestamps)
{
    std::vector<uint8_t> data(timestamps.size() * 32, 0);
    for(size_t i = 0; i < timestamps.size(); ++i)
        std::memcpy(data.data() + i * 32, &timestamps[i], sizeof(uint64_t));
    return data;
}

SpmBufferDesc
make_test_spm_desc()
{
    SpmBufferDesc desc{};
    desc.global_num_line = 1;
    desc.se_num_line     = 0;
    desc.num_se          = 1;
    return desc;
}
}  // namespace

TEST_F(AqlProfileV2Test, SpmDecodeSegmentTimestampUsesLastSegment)
{
    auto desc = make_test_spm_desc();
    auto data = make_spm_segments({11, 22, 33});

    EXPECT_EQ(decode_segment_timestamp(desc, data.data(), data.size()), 33);
}

TEST_F(AqlProfileV2Test, SpmDecodeSegmentTimestampRejectsInvalidInput)
{
    auto desc = make_test_spm_desc();
    auto data = make_spm_segments({11});

    EXPECT_EQ(decode_segment_timestamp(desc, nullptr, data.size()), 0);
    EXPECT_EQ(decode_segment_timestamp(desc, data.data(), 0), 0);

    desc.global_num_line = 0;
    EXPECT_EQ(decode_segment_timestamp(desc, data.data(), data.size()), 0);
}

TEST_F(AqlProfileV2Test, SpmTrimSegmentsKeepsValidWindowAndFirstPostEnd)
{
    auto   desc   = make_test_spm_desc();
    auto   data   = make_spm_segments({10, 20, 30, 40, 50});
    size_t offset = 123;

    const auto trimmed = trim_spm_segments(desc, data.data(), data.size(), 20, 35, true, &offset);

    EXPECT_EQ(offset, 32u);
    EXPECT_EQ(trimmed, 3u * 32u);
    EXPECT_EQ(*reinterpret_cast<const uint64_t*>(data.data() + offset), 20u);
    EXPECT_EQ(*reinterpret_cast<const uint64_t*>(data.data() + offset + trimmed - 32), 40u);
}

TEST_F(AqlProfileV2Test, SpmTrimSegmentsDropsLaterPostEndBuffers)
{
    auto   desc   = make_test_spm_desc();
    auto   data   = make_spm_segments({40, 50});
    size_t offset = 123;

    const auto trimmed = trim_spm_segments(desc, data.data(), data.size(), 20, 35, false, &offset);

    EXPECT_EQ(offset, 0u);
    EXPECT_EQ(trimmed, 0u);
}

TEST_F(AqlProfileV2Test, SpmTrimSegmentsReturnsZeroWhenAllSegmentsPrecedeBegin)
{
    auto   desc   = make_test_spm_desc();
    auto   data   = make_spm_segments({10, 15});
    size_t offset = 123;

    const auto trimmed = trim_spm_segments(desc, data.data(), data.size(), 20, 35, true, &offset);

    EXPECT_EQ(offset, 0u);
    EXPECT_EQ(trimmed, 0u);
}

TEST_F(AqlProfileV2Test, SpmTrimSegmentsDropsPayloadWhenBeginTimestampUnavailable)
{
    auto   desc   = make_test_spm_desc();
    auto   data   = make_spm_segments({10, 15});
    size_t offset = 123;

    const auto trimmed = trim_spm_segments(desc, data.data(), data.size(), 0, 35, true, &offset);

    EXPECT_EQ(offset, 0u);
    EXPECT_EQ(trimmed, 0u);
}

TEST_F(AqlProfileV2Test, HasDrainedPastEndTimestampsSkipsMissingEndWindow)
{
    std::array<uint64_t, 8> consumer_last_ts{};
    SpmControl              controls[1] = {};

    EXPECT_TRUE(has_drained_past_end_timestamps(1, controls, consumer_last_ts));
}

TEST_F(AqlProfileV2Test, HasDrainedPastEndTimestampsRequiresClosedXccWindows)
{
    std::array<uint64_t, 8> consumer_last_ts{};
    SpmControl              controls[2] = {};

    controls[0].begin_ts = 10;
    controls[0].end_ts   = 20;
    controls[1].begin_ts = 0;
    controls[1].end_ts   = 0;

    consumer_last_ts[0] = 20;
    EXPECT_FALSE(has_drained_past_end_timestamps(2, controls, consumer_last_ts));

    consumer_last_ts[0] = 21;
    EXPECT_TRUE(has_drained_past_end_timestamps(2, controls, consumer_last_ts));
}

TEST_F(AqlProfileV2Test, HasNewVisibleBeginTimestampIgnoresZerosAndDetectsRearm)
{
    std::array<uint64_t, 8> last_begin_ts{};
    std::array<uint64_t, 8> current_begin_ts{};

    EXPECT_FALSE(has_new_visible_begin_timestamp(2, current_begin_ts, last_begin_ts));

    current_begin_ts[0] = 10;
    EXPECT_TRUE(has_new_visible_begin_timestamp(2, current_begin_ts, last_begin_ts));

    last_begin_ts = current_begin_ts;
    EXPECT_FALSE(has_new_visible_begin_timestamp(2, current_begin_ts, last_begin_ts));

    current_begin_ts[1] = 25;
    EXPECT_TRUE(has_new_visible_begin_timestamp(2, current_begin_ts, last_begin_ts));
}
}  // namespace aql_profile_v2_tests
