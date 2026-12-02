// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <bitset>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "lib/aqlprofile/core/pm4_factory.h"
#include "lib/aqlprofile/pm4/cu_topology.hpp"
#include "lib/aqlprofile/pm4/pmc_builder.h"
#include "lib/aqlprofile/pm4/tests/counter_copy.hpp"

namespace
{
constexpr uint32_t COUNTER_SENTINEL = 0xDEADBEEFu;
constexpr uint8_t  PACKET_FILL_BYTE = 0xab;
constexpr uint32_t PACKET_FILL_WORD = uint32_t{PACKET_FILL_BYTE} * 0x01010101u;

class owned_pmc_packets
{
public:
    owned_pmc_packets(const owned_pmc_packets&) = delete;
    owned_pmc_packets& operator=(const owned_pmc_packets&) = delete;
    explicit owned_pmc_packets(aqlprofile_handle_t value)
    : handle_(value)
    {}
    ~owned_pmc_packets() { reset(); }

    void reset()
    {
        if(handle_.handle != 0)
        {
            aqlprofile_pmc_delete_packets(handle_);
            handle_ = {};
        }
    }

private:
    aqlprofile_handle_t handle_;
};

struct packet_allocations
{
    uint32_t attempts                = 0;
    uint32_t released                = 0;
    bool     fail_command_allocation = false;
    void*    output                  = nullptr;
    uint64_t output_bytes            = 0;
};

hsa_status_t
allocate_packets(void** pointer, uint64_t size, aqlprofile_buffer_desc_flags_t, void* userdata)
{
    auto& allocations = *static_cast<packet_allocations*>(userdata);
    ++allocations.attempts;
    if(allocations.fail_command_allocation && allocations.attempts == 2)
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    constexpr uint64_t alignment = 4096;
    *pointer = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
    if(!*pointer) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    std::memset(*pointer, PACKET_FILL_BYTE, size);
    if(allocations.attempts == 1)
    {
        allocations.output       = *pointer;
        allocations.output_bytes = size;
    }
    return HSA_STATUS_SUCCESS;
}

void
deallocate_packets(void* pointer, void* userdata)
{
    ++static_cast<packet_allocations*>(userdata)->released;
    std::free(pointer);
}

hsa_status_t
copy_packets(void* destination, const void* source, size_t size, void*)
{
    std::memcpy(destination, source, size);
    return HSA_STATUS_SUCCESS;
}

aqlprofile_agent_handle_t
register_mask_agent(uint32_t location, uint32_t mask, uint32_t domain = 0xcafe)
{
    auto info        = aqlprofile_agent_info_v2_t{};
    info.agent_gfxip = "gfx1201";
    info.cu_num      = static_cast<uint32_t>(std::bitset<pm4_builder::CU_MASK_BITS>{mask}.count());
    info.se_num      = 1;
    info.xcc_num     = 1;
    info.shader_arrays_per_se = 1;
    info.domain               = domain;
    info.location_id          = location;
    info.cu_bitmap.bits[0][0] = mask;
    return aql_profile::RegisterAgent(&info);
}

aql_profile::Pm4Factory*
registered_mask_factory(uint32_t location, uint32_t mask, uint32_t domain = 0xcafe)
{
    return aql_profile::Pm4Factory::Create(register_mask_agent(location, mask, domain));
}
}  // namespace

TEST(pmc_registration, FactoryCacheDistinguishesDeviceIdentity)
{
    auto* first   = registered_mask_factory(0x8100, 0x3fu);
    auto* second  = registered_mask_factory(0x8200, 0xf3u);
    auto* changed = registered_mask_factory(0x8100, 0xf3u);
    ASSERT_NE(first, changed);
    ASSERT_NE(first, second);
    ASSERT_NE(second, changed);
    EXPECT_EQ(registered_mask_factory(0x8100, 0xf3u), changed);
    EXPECT_NE(registered_mask_factory(0x8100, 0xf3u, 0xcaff), changed);
    EXPECT_EQ(registered_mask_factory(0x8100, 0x3fu), first);
    EXPECT_EQ(registered_mask_factory(0x8200, 0xf3u), second);
}

TEST(pmc_registration, ReadLayoutFollowsEachAgentsMask)
{
    auto* first  = registered_mask_factory(0x8700, 0x3fu);
    auto* second = registered_mask_factory(0x8800, 0xf3u);
    EXPECT_EQ(first->GetNumWGPs(), 3);
    EXPECT_EQ(second->GetNumWGPs(), 4);
    for(auto* factory : {first, second})
    {
        const auto* block = factory->GetBlockInfo(HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ);
        ASSERT_NE(block, nullptr);
        ASSERT_NE(block->attr & CounterBlockWgpAttr, 0u);
        ASSERT_NE(block->attr & CounterBlockSaAttr, 0u);
        counter_des_t counter{};
        counter.block_info   = block;
        counter.block_des.id = block->id;
        pm4_builder::counters_vector counters;
        counters.push_back(counter);
        const auto             words = static_cast<size_t>(factory->GetNumWGPs()) * 2;
        std::vector<uint32_t>  output(words, COUNTER_SENTINEL);
        pm4_builder::CmdBuffer commands;
        auto*                  builder = factory->GetPmcBuilder();
        EXPECT_EQ(builder->Read(&commands, counters, output.data()),
                  factory->GetBytesNeeded(block->id));
        for(size_t slot = 0; slot < words / 2; ++slot)
        {
            const auto expected = factory != first && slot == 1 ? 0u : COUNTER_SENTINEL;
            EXPECT_EQ(output[slot * 2], expected);
            EXPECT_EQ(output[slot * 2 + 1], 0u);
        }
    }
}

TEST(pmc_registration, FailedConstructionRetainsTheOriginalErrorOnRetry)
{
    AgentInfo info{};
    std::strncpy(info.name, "gfx1201", sizeof(info.name) - 1);
    std::strncpy(info.gfxip, "gfx1201", sizeof(info.gfxip) - 1);
    info.domain               = 0xcafe;
    info.bdf_id               = 0x8300;
    info.cu_num               = 16;
    info.se_num               = 3;
    info.xcc_num              = 2;
    info.shader_arrays_per_se = 2;
    for(int attempt = 0; attempt < 2; ++attempt)
    {
        try
        {
            aql_profile::Pm4Factory::Create(&info, aql_profile::GFX12_GPU_ID, false);
            FAIL() << "Invalid shader topology was accepted";
        } catch(const aql_profile::aql_profile_exc_msg& error)
        {
            EXPECT_EQ(std::string(error.what()), "Invalid shader topology (SE/XCC/SA counts)");
        }
    }
}

TEST(pmc_registration, FactoryKeyIncludesEveryLayoutField)
{
    auto first = AgentInfo{};
    std::strcpy(first.name, "gfx1201");
    auto same = first;
    EXPECT_FALSE(factory_key_less(first, same));
    EXPECT_FALSE(factory_key_less(same, first));
    for(const auto field : {&AgentInfo::domain,
                            &AgentInfo::bdf_id,
                            &AgentInfo::cu_num,
                            &AgentInfo::se_num,
                            &AgentInfo::shader_arrays_per_se,
                            &AgentInfo::xcc_num,
                            &AgentInfo::xcc_per_aid})
    {
        auto different = first;
        ++(different.*field);
        EXPECT_TRUE(factory_key_less(first, different));
        EXPECT_FALSE(factory_key_less(different, first));
    }
    auto different                 = first;
    different.cu_bitmap.bits[3][3] = 1u;
    EXPECT_NE(factory_key_less(first, different), factory_key_less(different, first));
    different = first;
    std::strcpy(different.name, "gfx1200");
    EXPECT_TRUE(factory_key_less(different, first));
    EXPECT_FALSE(factory_key_less(first, different));
}

TEST(pmc_registration, Gfx1250RegistrationRetainsNineSlotsAndAsymmetricSkip)
{
    aqlprofile_agent_info_v2_t info{};
    info.agent_gfxip          = "gfx1250";
    info.domain               = 0xcafe;
    info.location_id          = 0x8400;
    info.cu_num               = 17;
    info.se_num               = 1;
    info.xcc_num              = 1;
    info.shader_arrays_per_se = 2;
    info.cu_bitmap.bits[0][0] = 0x1ffu;
    info.cu_bitmap.bits[0][1] = 0xffu;
    const auto handle         = aql_profile::RegisterAgent(&info);
    ASSERT_EQ(aql_profile::GetAgentInfo(handle)->cu_num, 36u);
    auto* factory = aql_profile::Pm4Factory::Create(handle);
    ASSERT_NE(factory, nullptr);
    ASSERT_TRUE(factory->IsGFX1250());
    auto* builder = factory->GetPmcBuilder();
    ASSERT_EQ(builder->GetNumWGPs(), GFX1250_WGP_SLOTS_PER_SA);

    const auto* block = factory->GetBlockInfo(HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ);
    ASSERT_NE(block, nullptr);
    ASSERT_NE(block->attr & CounterBlockWgpAttr, 0u);
    ASSERT_NE(block->attr & CounterBlockSaAttr, 0u);
    counter_des_t counter{};
    counter.block_info   = block;
    counter.block_des.id = block->id;
    pm4_builder::counters_vector counters;
    counters.push_back(counter);
    EXPECT_EQ(pm4_builder::test::read_active_wgp_masks(
                  *builder, counters, info.se_num, info.shader_arrays_per_se),
              (std::vector<uint32_t>{0x1ffu, 0xffu}));
}

TEST(pmc_registration, PacketCreationUsesPhysicalSpanAndReleasesBothBuffers)
{
    auto event       = aqlprofile_pmc_event_t{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
    event.event_id   = 4;
    auto profile     = aqlprofile_pmc_profile_t{register_mask_agent(0x8500, 0xfc0u), &event, 1};
    auto allocations = packet_allocations{};
    auto handle      = aqlprofile_handle_t{};
    auto packets     = aqlprofile_pmc_aql_packets_t{};
    ASSERT_EQ(aqlprofile_pmc_create_packets(&handle,
                                            &packets,
                                            profile,
                                            allocate_packets,
                                            deallocate_packets,
                                            copy_packets,
                                            &allocations),
              HSA_STATUS_SUCCESS);
    auto               owned_packets = owned_pmc_packets{handle};
    constexpr uint32_t physical_span = 6;
    ASSERT_EQ(allocations.output_bytes, sizeof(uint64_t) * (1u + physical_span));
    const auto* output = static_cast<const uint32_t*>(allocations.output);
    for(uint32_t slot = 0; slot < physical_span; ++slot)
    {
        EXPECT_EQ(output[slot * 2], slot < 3 ? 0u : PACKET_FILL_WORD) << "physical slot " << slot;
        EXPECT_EQ(output[slot * 2 + 1], 0u) << "physical slot " << slot;
    }
    owned_packets.reset();
    EXPECT_EQ(allocations.attempts, 2u);
    EXPECT_EQ(allocations.released, 2u);
}

TEST(pmc_registration, FailedPacketCreationReleasesOutputWithoutPublishingHandle)
{
    auto event       = aqlprofile_pmc_event_t{};
    event.block_name = HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ;
    event.event_id   = 4;
    auto profile     = aqlprofile_pmc_profile_t{register_mask_agent(0x8600, 0xfc0u), &event, 1};
    auto allocations = packet_allocations{};
    allocations.fail_command_allocation = true;
    auto handle                         = aqlprofile_handle_t{0xdeadbeef};
    auto packets                        = aqlprofile_pmc_aql_packets_t{};
    EXPECT_EQ(aqlprofile_pmc_create_packets(&handle,
                                            &packets,
                                            profile,
                                            allocate_packets,
                                            deallocate_packets,
                                            copy_packets,
                                            &allocations),
              HSA_STATUS_ERROR_OUT_OF_RESOURCES);
    EXPECT_EQ(handle.handle, 0xdeadbeefu);
    EXPECT_EQ(allocations.attempts, 2u);
    EXPECT_EQ(allocations.released, 1u);
}
