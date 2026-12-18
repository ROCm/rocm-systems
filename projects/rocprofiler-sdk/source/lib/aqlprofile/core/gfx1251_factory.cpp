// MIT License
//
// Copyright (c) 2017-2025 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#define GFX12_VARIANT GFX12_VARIANT_1251  // GFX12_VARIANT_1251 (gfx1251)
#include "lib/aqlprofile/core/pm4_factory.h"
#include "lib/aqlprofile/def/gfx12_def.h"
#include "lib/aqlprofile/pm4/gfx12_cmd_builder.h"
#include "lib/aqlprofile/pm4/pmc_builder.h"
#include "lib/aqlprofile/pm4/sqtt_builder.h"

namespace aql_profile
{
// gfx1251 factory class. Currently identical to MI450, but built with GFX12_VARIANT_1251 so it can
// diverge (registers, block tables, primitives) without affecting MI450.
class Gfx1251Factory : public Pm4Factory
{
public:
    explicit Gfx1251Factory(const AgentInfo* agent_info)
    : Pm4Factory(BlockInfoMap(block_table_, sizeof(block_table_)))
    {
        Init(agent_info);
    }
    Gfx1251Factory(const GpuBlockInfo** table, const uint32_t& size, const AgentInfo* agent_info)
    : Pm4Factory(BlockInfoMap(table, size))
    {
        Init(agent_info);
    }
    bool IsGFX12() const override { return true; }

    uint32_t EncodeSpmBlockIndex(uint32_t inst_index,
                                 uint32_t sa_index,
                                 uint32_t wgp_index) const override
    {
        return gfx12_cntx_prim::encode_spm_block_index(inst_index, sa_index, wgp_index);
    }
    uint32_t DecodeSpmInstanceIndex(const GpuBlockInfo* block_info,
                                    uint32_t            block_index) const override
    {
        return gfx12_cntx_prim::decode_spm_instance_index(block_info, block_index);
    }

    virtual int GetAccumLowID() const override { return 1; };
    virtual int GetAccumHiID() const override { return 1; };
    virtual int GetSQGAccumID() const override { return 13; };

    bool IsSqSpEvent(const aqlprofile_pmc_event_t& event) const override
    {
        return event.block_name == HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ && event.flags.raw == 0 &&
               event.event_id > SqcPerfSelDummyLast && event.event_id < SpPerfSelDummyLast;
    }

protected:
    void ConstructBuilders(const AgentInfo* agent_info);
    void ConstructTable(const AgentInfo* agent_info);
    void Init(const AgentInfo* agent_info)
    {
        agent_info_ = agent_info;
        ConstructBuilders(agent_info);
        ConstructTable(agent_info);
    }
    const GpuBlockInfo* block_table_[LastCounterBlockId + 1]{};
};

void
Gfx1251Factory::ConstructBuilders(const AgentInfo* agent_info)
{
    Pm4Factory::cmd_builder_ = new pm4_builder::Gfx12CmdBuilder(nullptr);
    if(Pm4Factory::cmd_builder_ == NULL) throw aql_profile_exc_msg("CmdBuilder allocation failed");

    // Mark and set the mode
    if(Pm4Factory::IsConcurrent())
    {
        Pm4Factory::pmc_builder_ =
            new pm4_builder::GpuPmcBuilder<pm4_builder::Gfx12CmdBuilder, gfx12_cntx_prim, true>(
                agent_info);
    }
    else
    {
        Pm4Factory::pmc_builder_ =
            new pm4_builder::GpuPmcBuilder<pm4_builder::Gfx12CmdBuilder, gfx12_cntx_prim, false>(
                agent_info);
    }
    if(Pm4Factory::pmc_builder_ == NULL) throw aql_profile_exc_msg("PmcBuilder allocation failed");

    Pm4Factory::spm_builder_ =
        new pm4_builder::GpuSpmBuilder<pm4_builder::Gfx12CmdBuilder, gfx12_cntx_prim>(agent_info);
    if(Pm4Factory::spm_builder_ == NULL) throw aql_profile_exc_msg("SpmBuilder allocation failed");

    Pm4Factory::sqtt_builder_ =
        new pm4_builder::GpuSqttBuilder<pm4_builder::Gfx12CmdBuilder, gfx12_cntx_prim>(agent_info);
    if(Pm4Factory::sqtt_builder_ == NULL)
        throw aql_profile_exc_msg("SqttBuilder allocation failed");
}

void
Gfx1251Factory::ConstructTable(const AgentInfo* agent_info)
{
    // AIGC blocks
    block_table_[__BLOCK_ID(GCEA_SE)]   = &GceaSeCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(GL2A)]  = &Gl2aCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(GL2C)]  = &Gl2cCounterBlockInfo;
    block_table_[__BLOCK_ID(GRBMA)]     = &GrbmaCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(ATCL2)] = &Atcl2CounterBlockInfo;
    block_table_[__BLOCK_ID(GC_UTCL2)]  = &GcUtcl2CounterBlockInfo;
    block_table_[__BLOCK_ID(GC_VML2)]   = &GcVml2CounterBlockInfo;
    block_table_[__BLOCK_ID(GC_FFBM)]   = &Gcutcl2FfbmCounterBlockInfo;
    block_table_[__BLOCK_ID(GC_NHTTLB)] = &Gcutcl2NhttlbCounterBlockInfo;
    block_table_[__BLOCK_ID(GC_L2TLB)]  = &GcL2tlbCounterBlockInfo;
    // Global blocks
    block_table_[__BLOCK_ID(CHA)]      = &ChaCounterBlockInfo;
    block_table_[__BLOCK_ID(CHC)]      = &ChcCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(CPC)]  = &CpcCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(CPF)]  = &CpfCounterBlockInfo;
    block_table_[__BLOCK_ID(CPG)]      = &CpgCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(GCR)]  = &GcrCounterBlockInfo;
    block_table_[__BLOCK_ID(GC_CANE)]  = &GcCaneCounterBlockInfo;
    block_table_[__BLOCK_ID(GLARBA)]   = &GlarbaCounterBlockInfo;
    block_table_[__BLOCK_ID(GLARBC)]   = &GlarbcCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(GRBM)] = &GrbmCounterBlockInfo;
    block_table_[__BLOCK_ID(RLC)]      = &RlcCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(SDMA)] = &SdmaCounterBlockInfo;
    // SE blocks
    block_table_[__BLOCK_ID_HSA(GL1A)] = &Gl1aCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(GL1C)] = &Gl1cCounterBlockInfo;
    block_table_[__BLOCK_ID(GRBMH)]    = &GrbmhCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(SPI)]  = &SpiCounterBlockInfo;
    block_table_[__BLOCK_ID(SP)]       = &SpCounterBlockInfo;
    block_table_[__BLOCK_ID(SQG)]      = &SqgCounterBlockInfo;
    block_table_[__BLOCK_ID(GC_UTCL1)] = &GcUtcl1CounterBlockInfo;
    // SA blocks
    // WGP blocks
    block_table_[__BLOCK_ID_HSA(SQ)]  = &SqcCounterBlockInfo;
    block_table_[__BLOCK_ID_HSA(TCP)] = &TcpCounterBlockInfo;
}

// Pm4Factory create methods
Pm4Factory*
Pm4Factory::Gfx1251Create(const AgentInfo* agent_info)
{
    auto p = new Gfx1251Factory(agent_info);
    if(p == NULL) throw aql_profile_exc_msg("Gfx1251Factory allocation failed");
    return p;
}

}  // namespace aql_profile
