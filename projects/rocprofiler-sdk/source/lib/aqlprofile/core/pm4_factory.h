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

#ifndef SRC_CORE_PM4_FACTORY_H_
#define SRC_CORE_PM4_FACTORY_H_

#include <assert.h>
#include "lib/aqlprofile/hsa_includes.h"
#include <stdint.h>
#include <string.h>

#include <climits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>

#include "lib/aqlprofile/aqlprofile.hpp"
#include "lib/aqlprofile/core/aql_profile.hpp"
#include "lib/aqlprofile/core/aql_profile_exception.h"
#include "lib/aqlprofile/def/gpu_block_info.h"
#include "lib/common/environment.hpp"
#include "lib/aqlprofile/pm4/cmd_builder.h"
#include "lib/aqlprofile/pm4/pmc_builder.h"
#include "lib/aqlprofile/pm4/spm_builder.h"
#include "lib/aqlprofile/pm4/sqtt_builder.h"
#include "lib/aqlprofile/util/hsa_rsrc_factory.h"

namespace aql_profile
{
struct pm4_agent_info
{
    std::string agent_gfxip;
    uint32_t    cu_num;
    uint32_t    se_num;
    uint32_t    shader_arrays_per_se;
    uint32_t    xcc_num;
};

const AgentInfo*
GetAgentInfo(aqlprofile_agent_handle_t agent_id);

/** Select exact PCI lookup for V1, or unique-topology recovery for V0 without PCI fields. */
enum class pci_identity
{
    known,
    unknown
};

/**
 * Register a legacy agent and recover its physical CU bitmap when available.
 * @param agent_info V1 topology and PCI identity.
 * @param identity Use unknown for V0 inputs, which have no PCI identity. Ambiguous render nodes
 *                 leave the bitmap unavailable instead of selecting the first matching board.
 * @return Registered agent handle. Topology is checked when a factory is first requested.
 * @note Bitmap lookup failures log a warning and retain count-derived WGP slots.
 * @throws std::exception on allocation failure.
 */
[[nodiscard]] aqlprofile_agent_handle_t
RegisterAgent(const aqlprofile_agent_info_v1_t* agent_info,
              pci_identity                      identity = pci_identity::known);

/**
 * Register an agent with its supplied kernel CU bitmap.
 * @param agent_info Topology, PCI identity and bitmap; gfx1250 retains its padded layout.
 * @return Registered agent handle. Topology is checked when a factory is first requested.
 * @throws std::exception on allocation failure.
 */
[[nodiscard]] aqlprofile_agent_handle_t
RegisterAgent(const aqlprofile_agent_info_v2_t* agent_info);

// GPU enumeration
enum gpu_id_t
{
    INVAL_GPU_ID,    // invalid GPU id
    GFX9_GPU_ID,     // generic Gfx9 id
    MI100_GPU_ID,    // Mi100 GPU id
    MI200_GPU_ID,    // Mi200 GPU id
    MI300_GPU_ID,    // Mi300 GPU id
    MI350_GPU_ID,    // Mi350 GPU id
    GFX10_GPU_ID,    // generic Gfx10 id
    GFX11_GPU_ID,    // generic Gfx11 id
    GFX115X_GPU_ID,  // Gfx11.5x id
    GFX117X_GPU_ID,  // Gfx11.7x id
    GFX12_GPU_ID,    // generic Gfx12 id
    MI450_GPU_ID,    // Mi450 GPU id
};

// Block info map class
class BlockInfoMap
{
public:
    BlockInfoMap(const GpuBlockInfo** table, const uint32_t& size)
    : block_table_(table)
    , block_count_(size / sizeof(uintptr_t))
    {}
    BlockInfoMap(const BlockInfoMap& map)
    : block_table_(map.block_table_)
    , block_count_(map.block_count_)
    {}

    // Get block info for a given block id
    const GpuBlockInfo* Get(const uint32_t& block_id) const
    {
        return (block_id < block_count_) ? block_table_[block_id] : nullptr;
    }

    // Find block by name
    // Return block id or UINT32_MAX if not found
    uint32_t Find(const char* name) const
    {
        uint32_t index = 0;
        while(index < block_count_)
        {
            const GpuBlockInfo* entry = block_table_[index];
            if(entry)
            {
                if(strcmp(name, entry->name) == 0) break;
            }
            ++index;
        }
        return (index == block_count_) ? UINT32_MAX : index;
    }

private:
    // Block info table
    const GpuBlockInfo** const block_table_;
    // Number of elements in the block info table
    const uint32_t block_count_;
};

// Factory of PM4 builders
class Pm4Factory
{
public:
    typedef std::mutex mutex_t;

    static Pm4Factory* Create(aqlprofile_agent_handle_t agent_info, bool concurrent = false);
    static Pm4Factory* Create(const AgentInfo* agent_info, gpu_id_t gpu_id, bool concurrent);
    // Create factory for a given agent
    static Pm4Factory* Create(const hsa_agent_t agent, const bool concurrent = false);
    // Create factory for a given profile
    static Pm4Factory* Create(const profile_t* profile)
    {
        // First check and save the mode
        return Create(profile->agent, CheckConcurrent(profile));
    }
    // Destroy factory
    static void Destroy();

    // Return gpu id
    gpu_id_t GetGpuId() const { return gpu_id_; }
    // Is pmc to be profiled concurrently?
    bool IsConcurrent() const { return concurrent_mode_; }
    // Is getting SPM data using driver public API?
    bool SpmKfdMode() const { return spm_kfd_mode_; }
    bool SpmSq32BitEnabled() const { return spm_sq_enable_32bit_; }
    bool SpmSqEvenLaneEnabled() const { return spm_sq_enable_even_lane_; }

    // Return PM4 command builder
    pm4_builder::CmdBuilder* GetCmdBuilder() const { return cmd_builder_; }
    // Return PMC PM4 packets builder
    pm4_builder::PmcBuilder* GetPmcBuilder() const { return pmc_builder_; }
    // Return SPM PM4 packets builder
    pm4_builder::SpmBuilder* GetSpmBuilder() const { return spm_builder_; }
    // Return SQTT PM4 packets builder
    pm4_builder::SqttBuilder* GetSqttBuilder() const { return sqtt_builder_; }

    // Return Shader Engines number
    uint32_t GetShaderEnginesNumber() const { return agent_info_->se_num; }
    uint32_t GetShaderArraysNumber() const { return agent_info_->shader_arrays_per_se; }
    uint32_t GetComputeUnitNumber() const { return agent_info_->cu_num; }
    // Return SQTT buffer alignment
    uint32_t     GetSQTTBufferAlignment() const { return 0x1000; }
    const char*  GetGFX() const { return agent_info_->name; }
    virtual bool IsGFX9() const { return false; }
    virtual bool IsGFX10() const { return false; }
    virtual bool IsGFX11() const { return false; }
    virtual bool IsGFX12() const { return false; }
    virtual bool IsGFX1250() const { return false; }

    virtual uint32_t EncodeSpmBlockIndex(uint32_t inst_index,
                                         uint32_t sa_index,
                                         uint32_t wgp_index) const
    {
        return inst_index;
    }
    virtual uint32_t DecodeSpmInstanceIndex(const GpuBlockInfo* block_info,
                                            uint32_t            block_index) const
    {
        return block_index;
    }

    // Return number of XCC on the GPU
    uint32_t GetXccNumber() const { return agent_info_->xcc_num; }
    // Return number of XCC per AID
    uint32_t GetXccPerAid() const { return agent_info_->xcc_per_aid; }

    // SPM specific
    virtual uint32_t GetSpmSampleDelayMax() { return 0; }

    const GpuBlockInfo* GetBlockInfo(const aqlprofile_pmc_event_t* event) const
    {
        const GpuBlockInfo* info = block_map_.Get(event->block_name);
        if(info == nullptr) throw std::runtime_error("Bad Block");
        // Checking that the block index is in proper range
        if(DecodeSpmInstanceIndex(info, event->block_index) >= info->instance_count)
            throw std::runtime_error("Bad Index");
            // Checking that the counter event index is in proper range
#if 0
    if (event->counter_id > info->event_id_max)
      throw event_exception(std::string("Bad event ID, "), *event);
#endif
        return info;
    }

    // Return block info for a given event
    const GpuBlockInfo* GetBlockInfo(const event_t* event) const
    {
        const GpuBlockInfo* info = block_map_.Get(event->block_name);
        if(info == nullptr) throw event_exception(std::string("Bad block, "), *event);
        // Checking that the block index is in proper range
        if(DecodeSpmInstanceIndex(info, event->block_index) >= info->instance_count)
            throw event_exception(std::string("Bad block index, "), *event);
            // Checking that the counter event index is in proper range
#if 0
    if (event->counter_id > info->event_id_max)
      throw event_exception(std::string("Bad event ID, "), *event);
#endif
        return info;
    }

    // Return block info for a given block id
    const GpuBlockInfo* GetBlockInfo(const uint32_t& block_id) const
    {
        return block_map_.Get(block_id);
    }

    virtual size_t GetNumEvents(uint32_t block_name) const
    {
        size_t se_number           = GetShaderEnginesNumber() / GetXccNumber();
        size_t sa_number           = GetShaderArraysNumber();
        size_t block_samples_count = 1;
        auto*  block_info          = GetBlockInfo(block_name);

        if(block_info->attr & CounterBlockSeAttr) block_samples_count *= se_number;
        if(block_info->attr & CounterBlockSaAttr) block_samples_count *= sa_number;
        if(block_info->attr & CounterBlockWgpAttr) block_samples_count *= GetNumWGPs();
        return block_samples_count;
    }

    virtual size_t GetBytesNeeded(uint32_t block_name) const
    {
        return GetNumEvents(block_name) * GetXccNumber() * sizeof(uint64_t);
    }

    // Return block id for a given block name string
    uint32_t FindBlock(const char* name) const { return block_map_.Find(name); }

    /// Per-SA output/read stride, including harvested gfx11/12 slots and gfx1250 padding.
    /// Pre-gfx11 returns one.
    virtual int GetNumWGPs() const
    {
        if(pmc_builder_) return pmc_builder_->GetNumWGPs();
        return 1;
    };

    virtual int GetAccumLowID() const { throw HSA_STATUS_ERROR_INVALID_ARGUMENT; };
    virtual int GetAccumHiID() const { throw HSA_STATUS_ERROR_INVALID_ARGUMENT; };
    virtual int GetSQGAccumID() const { throw HSA_STATUS_ERROR_INVALID_ARGUMENT; };

    // Pure gfxip -> gpu_id mapping.
    static gpu_id_t GetGpuId(std::string_view);

protected:
    explicit Pm4Factory(const BlockInfoMap& map)
    : concurrent_mode_(concurrent_create_mode_)
    , block_map_(map)
    {}

    virtual ~Pm4Factory()
    {
        delete cmd_builder_;
        delete pmc_builder_;
        delete spm_builder_;
        delete sqtt_builder_;
    }

    // PM4 command builder
    pm4_builder::CmdBuilder* cmd_builder_ = nullptr;
    // PMC PM4 packets builder
    pm4_builder::PmcBuilder* pmc_builder_ = nullptr;
    // SPM PM4 packets builder
    pm4_builder::SpmBuilder* spm_builder_ = nullptr;
    // SQTT PM4 packets builder
    pm4_builder::SqttBuilder* sqtt_builder_ = nullptr;
    // agent info
    const AgentInfo* agent_info_ = nullptr;
    gpu_id_t         gpu_id_     = INVAL_GPU_ID;
    // Concurrent mode
    static bool concurrent_create_mode_;
    static bool spm_kfd_mode_;
    bool        concurrent_mode_         = false;
    bool        spm_sq_enable_32bit_     = true;
    bool        spm_sq_enable_even_lane_ = true;

private:
    // PM4 factory instance map type
    struct instances_fncomp_t
    {
        bool operator()(const AgentInfo& a, const AgentInfo& b) const
        {
            return factory_key_less(a, b);
        }
    };
    typedef std::map<AgentInfo, Pm4Factory*, instances_fncomp_t> instances_t;

    // Create GFX9 generic factory
    static Pm4Factory* Gfx9Create(const AgentInfo* agent_info);
    // Create GFX10 generic factory
    static Pm4Factory* Gfx10Create(const AgentInfo* agent_info);
    // Create GFX11 generic factory
    static Pm4Factory* Gfx11Create(const AgentInfo* agent_info);
    // Create GFX11.5 factory
    static Pm4Factory* Gfx115xCreate(const AgentInfo* agent_info);
    // Create GFX11.7 factory
    static Pm4Factory* Gfx117xCreate(const AgentInfo* agent_info);
    // Create GFX12 generic factory
    static Pm4Factory* Gfx12Create(const AgentInfo* agent_info);
    // Create MI100 factory
    static Pm4Factory* Mi100Create(const AgentInfo* agent_info);
    // Create MI200 factory
    static Pm4Factory* Mi200Create(const AgentInfo* agent_info);
    // Create MI300 factory
    static Pm4Factory* Mi300Create(const AgentInfo* agent_info);
    // Create MI350 factory
    static Pm4Factory* Mi350Create(const AgentInfo* agent_info);
    // Create MI450 factory
    static Pm4Factory* Mi450Create(const AgentInfo* agent_info);

    void InitSpmSqPolicy()
    {
        const bool is_gfx12xx = gpu_id_ == GFX12_GPU_ID || gpu_id_ == MI450_GPU_ID;

        spm_sq_enable_32bit_     = !is_gfx12xx;
        spm_sq_enable_even_lane_ = !is_gfx12xx;

        auto spm_enable_sq_32bit =
            rocprofiler::common::get_env_optional("AQLPROFILE_SPM_ENABLE_SQ_32BIT");
        if(spm_enable_sq_32bit && !spm_enable_sq_32bit->empty())
            spm_sq_enable_32bit_ = spm_enable_sq_32bit->front() != '0';

        auto spm_enable_sq_even_lane =
            rocprofiler::common::get_env_optional("AQLPROFILE_SPM_ENABLE_SQ_EVEN_LANE");
        if(spm_enable_sq_even_lane && !spm_enable_sq_even_lane->empty())
            spm_sq_enable_even_lane_ = spm_enable_sq_even_lane->front() != '0';
    }

    static bool CheckConcurrent(const profile_t* profile);

    // Mutex for inter thread synchronization for the instances create/destroy
    static mutex_t mutex_;
    // Factory instances container
    static instances_t* instances_;
    // Block info container
    const BlockInfoMap block_map_;
};

inline Pm4Factory*
Pm4Factory::Create(const AgentInfo* agent_info, gpu_id_t gpu_id, bool concurrent)
{
    // Serialize all access to the shared instance map and static mode flags.
    std::lock_guard<mutex_t> lck(mutex_);

    // Check if we have the instance already created
    if(instances_ == nullptr) instances_ = new instances_t;
    const auto            ret = instances_->insert({*agent_info, nullptr});
    instances_t::iterator it  = ret.first;

    concurrent_create_mode_ = concurrent;
    // Check presence, not value (even empty string means "enabled")
    static bool spm_kfd = rocprofiler::common::get_env_optional("ROCP_SPM_KFD_MODE").has_value();
    spm_kfd_mode_       = spm_kfd;

    // Create a factory implementation for the GPU id
    if(ret.second)
    {
        try
        {
            switch(gpu_id)
            {
                // Create Gfx9 generic factory
                case GFX9_GPU_ID: it->second = Gfx9Create(agent_info); break;
                // Create Gfx10 generic factory
                case GFX10_GPU_ID: it->second = Gfx10Create(agent_info); break;
                // Create Gfx11 generic factory
                case GFX11_GPU_ID: it->second = Gfx11Create(agent_info); break;
                // Create Gfx11.5 factory
                case GFX115X_GPU_ID: it->second = Gfx115xCreate(agent_info); break;
                // Create Gfx11.7 factory
                case GFX117X_GPU_ID: it->second = Gfx117xCreate(agent_info); break;
                case GFX12_GPU_ID: it->second = Gfx12Create(agent_info); break;
                // Create MI100 generic factory
                case MI100_GPU_ID: it->second = Mi100Create(agent_info); break;
                case MI200_GPU_ID: it->second = Mi200Create(agent_info); break;
                case MI300_GPU_ID: it->second = Mi300Create(agent_info); break;
                case MI350_GPU_ID: it->second = Mi350Create(agent_info); break;
                case MI450_GPU_ID: it->second = Mi450Create(agent_info); break;
                default: throw aql_profile_exc_val<gpu_id_t>("GPU id error", gpu_id);
            }
            if(it->second == nullptr) throw aql_profile_exc_msg("PM4 factory Create() failed");
        } catch(...)
        {
            // A retry must not reuse a failed construction's null placeholder.
            instances_->erase(it);
            throw;
        }
    }

    it->second->gpu_id_ = gpu_id;
    it->second->InitSpmSqPolicy();

    return it->second;
}

// Create PM4 factory
inline Pm4Factory*
Pm4Factory::Create(const hsa_agent_t agent, bool concurrent)
{
    // Note: locking is handled by Create(const AgentInfo*, gpu_id_t, bool) above, which is
    // the single chokepoint that mutates the shared instance map.
    const AgentInfo* agent_info = HsaRsrcFactory::Instance().GetAgentInfo(agent);
    // Get GPU id for a given agent

    hsa_status_t      status = HSA_STATUS_ERROR;
    std::vector<char> agent_name{};
    agent_name.resize(64);
    uint32_t device_id = 0;

    // Getting GfxIP name
    status = rocprofiler::aqlprofile::get_core_table()->hsa_agent_get_info_fn(
        agent, HSA_AGENT_INFO_NAME, agent_name.data());
    if(status == HSA_STATUS_SUCCESS)
    {
        // Getting DeviceId
        hsa_agent_info_t attribute = static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_CHIP_ID);
        status = rocprofiler::aqlprofile::get_core_table()->hsa_agent_get_info_fn(
            agent, attribute, &device_id);
    }
    if(status != HSA_STATUS_SUCCESS)
    {
        throw aql_profile_exc_msg("Pm4Factory::Create() bad agent");
    }

    const gpu_id_t gpu_id = GetGpuId(agent_name.data());
    return Pm4Factory::Create(agent_info, gpu_id, concurrent);
}

inline Pm4Factory*
Pm4Factory::Create(aqlprofile_agent_handle_t agent_info, bool concurrent)
{
    const auto* info = GetAgentInfo(agent_info);
    if(info == nullptr) throw aql_profile_exc_val<uint64_t>("Bad agent handle", agent_info.handle);
    const gpu_id_t gpu_id = GetGpuId(info->gfxip);
    return Pm4Factory::Create(info, gpu_id, concurrent);
}

// Destroy PM4 factory
inline void
Pm4Factory::Destroy()
{
    std::lock_guard<mutex_t> lck(mutex_);

    if(instances_ != nullptr)
    {
        for(auto& item : *instances_)
            delete item.second;
        delete instances_;
        instances_ = nullptr;
    }
}

// Check the setting of pmc profiling mode
inline bool
Pm4Factory::CheckConcurrent(const profile_t* profile)
{
    for(const hsa_ven_amd_aqlprofile_parameter_t* p = profile->parameters;
        p < (profile->parameters + profile->parameter_count);
        ++p)
    {
        if(p->parameter_name == HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_K_CONCURRENT) return true;
    }

    return false;
}

// Return GPU id for a given agent
inline gpu_id_t
Pm4Factory::GetGpuId(std::string_view gfx_ip)
{
    // More specific GPU IDs must come before less specific IDs.
    std::vector<std::pair<std::string, gpu_id_t>> gfxip_map = {{"gfx908", MI100_GPU_ID},
                                                               {"gfx90a", MI200_GPU_ID},
                                                               {"gfx900", GFX9_GPU_ID},
                                                               {"gfx902", GFX9_GPU_ID},
                                                               {"gfx906", GFX9_GPU_ID},
                                                               {"gfx94", MI300_GPU_ID},
                                                               {"gfx95", MI350_GPU_ID},
                                                               {"gfx10", GFX10_GPU_ID},
                                                               {"gfx115", GFX115X_GPU_ID},
                                                               {"gfx117", GFX117X_GPU_ID},
                                                               {"gfx11", GFX11_GPU_ID},
                                                               {"gfx125", MI450_GPU_ID},
                                                               {"gfx12", GFX12_GPU_ID}};

    for(const auto& [name, id] : gfxip_map)
    {
        if(gfx_ip.rfind(name, 0) == 0)
        {
            return id;
        }
    }

    return INVAL_GPU_ID;
}

}  // namespace aql_profile

#endif  // SRC_CORE_PM4_FACTORY_H_
