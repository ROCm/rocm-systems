// MIT License
//
// Copyright (c) 2023-2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/common/defines.hpp"
#include "lib/common/environment.hpp"
#include "lib/common/filesystem.hpp"
#include "lib/common/utility.hpp"
#include "lib/rocprofiler-sdk/platform/agent.hpp"
#include "lib/rocprofiler-sdk/platform/gnulinux/agent.hpp"
#include "lib/rocprofiler-sdk/platform/wsl/agent.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/tests/details/agent.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/cxx/enum_string.hpp>
#include <rocprofiler-sdk/cxx/operators.hpp>
#include <rocprofiler-sdk/cxx/utility.hpp>

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <hsa/hsa.h>
#include <hsa/hsa_api_trace.h>

#include <pthread.h>
#include <unistd.h>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <type_traits>
#include <typeinfo>

namespace sdk = ::rocprofiler::sdk;

TEST(rocprofiler_lib, agent_abi)
{
    constexpr auto msg = "ABI break. NEW FIELDS MAY ONLY BE ADDED AT END OF STRUCT";

    EXPECT_EQ(offsetof(rocprofiler_agent_t, size), 0) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, id), 8) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, type), 16) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, cpu_cores_count), 20) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, simd_count), 24) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, mem_banks_count), 28) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, caches_count), 32) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, io_links_count), 36) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, cpu_core_id_base), 40) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, simd_id_base), 44) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, max_waves_per_simd), 48) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, lds_size_in_kb), 52) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, gds_size_in_kb), 56) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, num_gws), 60) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, wave_front_size), 64) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, num_xcc), 68) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, cu_count), 72) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, array_count), 76) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, num_shader_banks), 80) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, simd_arrays_per_engine), 84) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, cu_per_simd_array), 88) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, simd_per_cu), 92) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, max_slots_scratch_cu), 96) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, gfx_target_version), 100) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, vendor_id), 104) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, device_id), 106) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, location_id), 108) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, domain), 112) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, drm_render_minor), 116) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, num_sdma_engines), 120) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, num_sdma_xgmi_engines), 124) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, num_sdma_queues_per_engine), 128) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, num_cp_queues), 132) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, max_engine_clk_ccompute), 136) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, max_engine_clk_fcompute), 140) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, sdma_fw_version), 144) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, fw_version), 148) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, capability), 152) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, cu_per_engine), 156) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, max_waves_per_cu), 160) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, family_id), 164) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, workgroup_max_size), 168) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, grid_max_size), 172) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, local_mem_size), 176) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, hive_id), 184) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, gpu_id), 192) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, workgroup_max_dim), 200) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, grid_max_dim), 212) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, mem_banks), 224) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, caches), 232) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, io_links), 240) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, name), 248) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, vendor_name), 256) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, product_name), 264) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, model_name), 272) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, node_id), 280) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, logical_node_id), 284) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, logical_node_type_id), 288) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, runtime_visibility), 292) << msg;
    EXPECT_EQ(offsetof(rocprofiler_agent_t, uuid), 296) << msg;
    // Add test for offset of new field above this. Do NOT change any existing values!

    constexpr auto expected_rocp_agent_size = 312;
    // If a new field is added, increase this value by the size of the new field(s)
    EXPECT_EQ(sizeof(rocprofiler_agent_t), expected_rocp_agent_size)
        << "ABI break. If you added a new field, make sure that this is the only new check that "
           "failed. Please add a check for the new field at the offset and update this test to the "
           "new size";
    static_assert(sizeof(rocprofiler_agent_t) == expected_rocp_agent_size, "Update agent size!");
}

TEST(rocprofiler_lib, agent)
{
    rocprofiler::registration::init_logging();

    auto info_ret = std::system("/usr/bin/rocminfo");
    if(info_ret != 0) info_ret = std::system("rocminfo");
    if(info_ret != 0) info_ret = std::system("/opt/rocm/bin/rocminfo");

    std::cout << "# Data from '/sys/class/kfd/kfd/topology/nodes': \n" << std::flush;
    auto sys_ret_kfd = std::system(
        "/bin/bash -c 'for i in $(find /sys/class/kfd/kfd/topology/nodes -maxdepth 2 -type f | "
        "grep properties | sort); do echo -e \"\n##### ${i} #####\n\"; cat ${i}; echo \"\"; done'");
    EXPECT_EQ(sys_ret_kfd, 0);

    std::cout << "# Data from '/sys/devices/virtual/kfd/kfd/topology/nodes': \n" << std::flush;
    auto sys_ret_virt =
        std::system("/bin/bash -c 'for i in $(find /sys/devices/virtual/kfd/kfd/topology/nodes "
                    "-maxdepth 2 -type f | grep properties | sort); do echo -e \"\n##### ${i} "
                    "#####\n\"; cat ${i}; echo \"\"; done'");
    EXPECT_EQ(sys_ret_virt, 0);

    static_assert(std::is_same<rocprofiler_agent_t, rocprofiler_agent_v0_t>::value,
                  "update test to support new agent struct version");

    auto                                    agents     = std::vector<const rocprofiler_agent_t*>{};
    rocprofiler_query_available_agents_cb_t iterate_cb = [](rocprofiler_agent_version_t agents_ver,
                                                            const void**                agents_arr,
                                                            size_t                      num_agents,
                                                            void*                       user_data) {
        EXPECT_EQ(agents_ver, ROCPROFILER_AGENT_INFO_VERSION_0);
        if(agents_ver != ROCPROFILER_AGENT_INFO_VERSION_0) return ROCPROFILER_STATUS_ERROR;

        auto* agents_v = static_cast<std::vector<const rocprofiler_agent_t*>*>(user_data);
        for(size_t i = 0; i < num_agents; ++i)
        {
            const auto* agent = static_cast<const rocprofiler_agent_t*>(agents_arr[i]);
            agents_v->emplace_back(agent);
        }
        return ROCPROFILER_STATUS_SUCCESS;
    };

    hsa_init();
    {
        auto table         = ::HsaApiTable{};
        auto core_table    = ::CoreApiTable{};
        auto amd_ext_table = ::AmdExtTable{};

        memset(&table, 0, sizeof(table));
        memset(&core_table, 0, sizeof(core_table));
        memset(&amd_ext_table, 0, sizeof(amd_ext_table));

        core_table.hsa_iterate_agents_fn                    = &hsa_iterate_agents;
        core_table.hsa_status_string_fn                     = &hsa_status_string;
        core_table.hsa_agent_get_info_fn                    = &hsa_agent_get_info;
        amd_ext_table.hsa_amd_agent_iterate_memory_pools_fn = &hsa_amd_agent_iterate_memory_pools;
        amd_ext_table.hsa_amd_memory_pool_get_info_fn       = &hsa_amd_memory_pool_get_info;
        table.core_                                         = &core_table;
        table.amd_ext_                                      = &amd_ext_table;
        rocprofiler::agent::construct_agent_cache(&table);
    }

    std::cout << "# querying available agents...\n" << std::flush;
    auto status =
        rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
                                           iterate_cb,
                                           sizeof(rocprofiler_agent_t),
                                           const_cast<void*>(static_cast<const void*>(&agents)));

    EXPECT_EQ(status, ROCPROFILER_STATUS_SUCCESS);

    auto _rocm_info = rocprofiler::test::rocm_info{};
    EXPECT_EQ(rocprofiler::test::get_info(_rocm_info), 0);

    auto& hsa_agents_v = _rocm_info.agents;

    // rocprofiler and the HSA runtime enumerate the topology independently. On
    // bare metal both read the same KFD tree, so rocprofiler's list is a superset
    // of HSA's. On WSL rocprofiler drops every GPU the DXG topology thunk cannot
    // fully describe while HSA keeps reporting it, so there the list may
    // legitimately be a strict subset.
    //
    // select_platform() in agent.cpp has internal linkage, so its precedence has
    // to be restated here: an explicit ROCPROFILER_FORCE_PLATFORM decides, a
    // value it does not recognize is ignored in favour of autodetect, and
    // autodetect prefers gnulinux over wsl.
    const bool wsl_topology = []() {
        const auto forced =
            ::rocprofiler::common::get_env("ROCPROFILER_FORCE_PLATFORM", std::string{});
        if(forced == "wsl") return true;
        if(forced == "gnulinux") return false;
        return !::rocprofiler::platform::gnulinux::is_available() &&
               ::rocprofiler::platform::wsl::is_available();
    }();

    if(!wsl_topology)
    {
        EXPECT_GE(agents.size(), hsa_agents_v.size());
    }

    uint64_t skipped = 0;
    for(const auto* agent : agents)
    {
        ASSERT_NE(agent, nullptr);

        auto msg = fmt::format("name={}, model={}, gfx version={}, id={}, type={}",
                               agent->name,
                               agent->model_name,
                               agent->gfx_target_version,
                               agent->node_id,
                               sdk::get_enum_label(agent->type));

        rocprofiler::test::agent_info_t* hsa_agent = nullptr;
        {
            auto _hsa_agent = rocprofiler::agent::get_hsa_agent(agent);

            if(!_hsa_agent)
            {
                ++skipped;
                continue;
            }

            for(auto& hitr : hsa_agents_v)
            {
                if(_hsa_agent && _hsa_agent->handle == hitr.hsa_agent.handle)
                {
                    hsa_agent = &hitr;
                    break;
                }
            }
            ASSERT_NE(hsa_agent, nullptr) << msg;
        }

        if(agent->type == ROCPROFILER_AGENT_TYPE_CPU)
        {
            EXPECT_EQ(hsa_agent->device_type, HSA_DEVICE_CPU) << msg;
        }
        else if(agent->type == ROCPROFILER_AGENT_TYPE_GPU)
        {
            EXPECT_EQ(hsa_agent->device_type, HSA_DEVICE_GPU) << msg;
        }
        else
        {
            EXPECT_TRUE(false) << msg << " :: agent-type != CPU|GPU :: " << agent->type;
        }

        // HSA re-points A0 silicon on gfx12+ targets to a "-strict" ISA variant (see
        // amd_gpu_agent.cpp in the HSA runtime). That suffix only selects an alternate
        // ISA for code generation, it is not a distinct GPU architecture, so
        // rocprofiler's name (reconstructed independently from KFD's gfx_target_version)
        // intentionally omits it.
        constexpr auto strict_suffix  = std::string_view{"-strict"};
        auto           hsa_agent_name = std::string_view{hsa_agent->name};
        if(hsa_agent_name.size() > strict_suffix.size() &&
           hsa_agent_name.compare(hsa_agent_name.size() - strict_suffix.size(),
                                  strict_suffix.size(),
                                  strict_suffix) == 0)
        {
            hsa_agent_name.remove_suffix(strict_suffix.size());
        }
        EXPECT_EQ(std::string_view{agent->name}, hsa_agent_name) << msg;
        EXPECT_EQ(std::string_view{agent->vendor_name}, std::string_view{hsa_agent->vendor_name})
            << msg;
        EXPECT_EQ(std::string_view{agent->product_name},
                  std::string_view{hsa_agent->device_mkt_name})
            << msg;
        // TODO(aelwazir): To be changed back to use node id once ROCR fixes the hsa_agents to use
        // the real node id
        EXPECT_EQ(agent->logical_node_id, hsa_agent->internal_node_id) << msg;
        EXPECT_EQ(agent->location_id, hsa_agent->bdf_id) << msg;
        EXPECT_EQ(agent->device_id, hsa_agent->chip_id) << msg;
        EXPECT_EQ(agent->simd_count, hsa_agent->compute_unit * hsa_agent->simds_per_cu) << msg;
        EXPECT_EQ(agent->cu_count, hsa_agent->compute_unit) << msg;
        EXPECT_EQ(agent->simd_per_cu, hsa_agent->simds_per_cu) << msg;
        EXPECT_EQ(agent->wave_front_size, hsa_agent->wavefront_size) << msg;
        EXPECT_EQ(agent->simd_arrays_per_engine, hsa_agent->shader_arrs_per_sh_eng) << msg;
        EXPECT_EQ(agent->max_waves_per_cu, hsa_agent->max_waves_per_cu) << msg;
        EXPECT_EQ(agent->num_shader_banks, hsa_agent->shader_engs) << msg;
        EXPECT_EQ(agent->workgroup_max_size, hsa_agent->workgroup_max_size) << msg;
        EXPECT_EQ(agent->workgroup_max_dim.x, hsa_agent->workgroup_max_dim[0]) << msg;
        EXPECT_EQ(agent->workgroup_max_dim.y, hsa_agent->workgroup_max_dim[1]) << msg;
        EXPECT_EQ(agent->workgroup_max_dim.z, hsa_agent->workgroup_max_dim[2]) << msg;
        EXPECT_EQ(agent->grid_max_size, hsa_agent->grid_max_size) << msg;
        // Skip the checks for older grid x, y, z dimension values.
        if(hsa_agent->grid_max_dim.x != std::numeric_limits<uint32_t>::max())
        {
            EXPECT_EQ(agent->grid_max_dim.x, hsa_agent->grid_max_dim.x) << msg;
            EXPECT_EQ(agent->grid_max_dim.y, hsa_agent->grid_max_dim.y) << msg;
            EXPECT_EQ(agent->grid_max_dim.z, hsa_agent->grid_max_dim.z) << msg;
        }
        if(agent->type == ROCPROFILER_AGENT_TYPE_GPU)
        {
            // HSA lib doesn't set family ID for CPU-only but we do
            EXPECT_EQ(agent->family_id, hsa_agent->family_id) << msg;
        }
        // HSA reports the full 16-bit compute microcode version, fw_version keeps the low 10 bits.
        EXPECT_EQ(agent->fw_version.ui32.uCode, hsa_agent->ucode_version & 0x3ffu) << msg;
#if defined(HSAKMT_HAS_UCODE_COMPUTE)
        // The full compute version is next to uCodeSDMA.
        EXPECT_EQ(agent->sdma_fw_version.uCodeCompute, hsa_agent->ucode_version) << msg;
#endif
        EXPECT_EQ(agent->sdma_fw_version.uCodeSDMA, hsa_agent->sdma_ucode_version) << msg;

        if(hsa_agent->shader_engs > 0)
        {
            EXPECT_EQ(agent->cu_per_engine, hsa_agent->compute_unit / hsa_agent->shader_engs)
                << msg;
        }
    }

    // Every rocprofiler agent either paired with a distinct HSA agent or was
    // counted in 'skipped'. Phrased as a subtraction from agents.size() (never
    // less than 'skipped') rather than 'skipped == agents.size() -
    // hsa_agents_v.size()' so it cannot underflow when rocprofiler published
    // fewer agents than HSA reports.
    if(wsl_topology)
    {
        EXPECT_LE(agents.size() - skipped, hsa_agents_v.size());
    }
    else
    {
        EXPECT_EQ(agents.size() - skipped, hsa_agents_v.size());
    }

    // clean up memory leak
    for(auto& itr : _rocm_info.isas)
        delete[] itr.name_str;
}

namespace
{
// Expected agent values when using local topology data/topology/nodes (7 nodes).
// Used to verify that rocprofiler_query_available_agents returns agents matching the topology.
struct LocalTopologyExpectedAgent
{
    rocprofiler_agent_type_t type;
    uint32_t                 cpu_cores_count;
    uint32_t                 simd_count;
    uint32_t                 gfx_target_version;
    uint32_t                 max_waves_per_simd;
    uint32_t                 cu_per_simd_array;
    uint32_t                 cwsr_size;
    uint32_t                 ctl_stack_size;
    uint64_t                 debug_prop;
    // uint32_t                 mem_banks_count;
    // uint32_t                 io_links_count;
    // uint32_t                 wave_front_size;
    // uint32_t                 array_count;
    // uint32_t                 simd_arrays_per_engine;
    // uint32_t                 simd_per_cu;
    // uint32_t                 cu_count;
    // uint32_t                 num_shader_banks;
    // uint32_t                 num_sdma_engines;
};

// Specifying the expected number of agents/nodes when using local topology
const int ExpectedAgentsCount{7};

const std::array<LocalTopologyExpectedAgent, ExpectedAgentsCount> kLocalTopologyExpectedAgents = {{
    // Node 0: CPU (from data/topology/nodes/0/properties)
    {ROCPROFILER_AGENT_TYPE_CPU, 24, 0, 0, 0, 0, 0, 0, 0},
    // Node 1: GPU gfx906 (simd_count/simd_per_cu=60, array_count/simd_arrays_per_engine=4)
    {ROCPROFILER_AGENT_TYPE_GPU, 0, 240, 90006, 10, 16, 0, 0, 1494},
    // Node 2: GPU gfx1102
    {ROCPROFILER_AGENT_TYPE_GPU, 0, 56, 110002, 16, 8, 0, 0, 1495},
    // Node 3: GPU gfx1032
    {ROCPROFILER_AGENT_TYPE_GPU, 0, 64, 100302, 16, 8, 0, 0, 1495},
    // Node 4: GPU gfx942 (num_shader_banks = array_count/simd_arrays_per_engine = 32/1)
    {ROCPROFILER_AGENT_TYPE_GPU, 0, 1216, 90402, 8, 10, 23203840, 12288, 1511},
    // Node 5: GPU gfx950
    {ROCPROFILER_AGENT_TYPE_GPU, 0, 1024, 90500, 8, 9, 22687744, 12288, 1494},
    // Node 6: GPU gfx1201 (num_shader_banks = 8/2 = 4)
    {ROCPROFILER_AGENT_TYPE_GPU, 0, 128, 120001, 16, 8, 30699520, 28672, 1495},
}};

void
expect_agent_matches_local_topology(const rocprofiler_agent_t*        actual,
                                    const LocalTopologyExpectedAgent& expected,
                                    size_t                            node_index)
{
    ASSERT_NE(actual, nullptr);
    auto msg = [&](const char* field) {
        return fmt::format("node_index={} field={}", node_index, field);
    };
    EXPECT_EQ(actual->type, expected.type) << msg("type");
    EXPECT_EQ(actual->cpu_cores_count, expected.cpu_cores_count) << msg("cpu_cores_count");
    EXPECT_EQ(actual->simd_count, expected.simd_count) << msg("simd_count");
    EXPECT_EQ(actual->gfx_target_version, expected.gfx_target_version) << msg("gfx_target_version");
    EXPECT_EQ(actual->max_waves_per_simd, expected.max_waves_per_simd) << msg("max_waves_per_simd");
    EXPECT_EQ(actual->cu_per_simd_array, expected.cu_per_simd_array) << msg("cu_per_simd_array");
    const auto* internal = rocprofiler::agent::get_agent_info(actual->id);
    ASSERT_NE(internal, nullptr);
    EXPECT_EQ(internal->cwsr_size, expected.cwsr_size) << msg("cwsr_size");
    EXPECT_EQ(internal->ctl_stack_size, expected.ctl_stack_size) << msg("ctl_stack_size");
    EXPECT_EQ(internal->debug_prop, expected.debug_prop) << msg("debug_prop");
    // EXPECT_EQ(actual->mem_banks_count, expected.mem_banks_count) << msg("mem_banks_count");
    // EXPECT_EQ(actual->io_links_count, expected.io_links_count) << msg("io_links_count");
    // EXPECT_EQ(actual->wave_front_size, expected.wave_front_size) << msg("wave_front_size");
    // EXPECT_EQ(actual->array_count, expected.array_count) << msg("array_count");
    // EXPECT_EQ(actual->simd_arrays_per_engine, expected.simd_arrays_per_engine)
    //     << msg("simd_arrays_per_engine");
    // EXPECT_EQ(actual->simd_per_cu, expected.simd_per_cu) << msg("simd_per_cu");
    // EXPECT_EQ(actual->cu_count, expected.cu_count) << msg("cu_count");
    // EXPECT_EQ(actual->num_shader_banks, expected.num_shader_banks) << msg("num_shader_banks");
    // EXPECT_EQ(actual->num_sdma_engines, expected.num_sdma_engines) << msg("num_sdma_engines");
}
}  // namespace

TEST(rocprofiler_lib, agent_local_topology)
{
    namespace fs = rocprofiler::common::filesystem;

    rocprofiler::registration::init_logging();

    auto cmdline = rocprofiler::common::read_command_line(getpid());
    ASSERT_TRUE(!cmdline.empty());
    auto exe = fs::path{cmdline.at(0)};
    ASSERT_TRUE(fs::exists(exe));
    ASSERT_TRUE(fs::is_regular_file(exe));
    auto exec_path = fs::canonical(exe).parent_path();
    ASSERT_TRUE(fs::exists(exec_path));
    ASSERT_TRUE(fs::is_directory(exec_path));
    auto topology_path = exec_path / "data" / "topology" / "nodes";
    ASSERT_TRUE(fs::exists(topology_path));
    ASSERT_TRUE(fs::is_directory(topology_path));

    ROCP_WARNING << "Using local topology path: " << topology_path.string();

    for(std::string_view itr : {
            "ROCPROFILER_KFD_TOPOLOGY",
            "AMD_KFD_TOPOLOGY",
        })
    {
        rocprofiler::common::set_env(itr, topology_path.string(), 1);
    }

    static_assert(std::is_same<rocprofiler_agent_t, rocprofiler_agent_v0_t>::value,
                  "update test to support new agent struct version");

    auto                                    agents     = std::vector<const rocprofiler_agent_t*>{};
    rocprofiler_query_available_agents_cb_t iterate_cb = [](rocprofiler_agent_version_t agents_ver,
                                                            const void**                agents_arr,
                                                            size_t                      num_agents,
                                                            void*                       user_data) {
        EXPECT_EQ(agents_ver, ROCPROFILER_AGENT_INFO_VERSION_0);
        if(agents_ver != ROCPROFILER_AGENT_INFO_VERSION_0) return ROCPROFILER_STATUS_ERROR;

        auto* agents_v = static_cast<std::vector<const rocprofiler_agent_t*>*>(user_data);
        for(size_t i = 0; i < num_agents; ++i)
        {
            const auto* agent = static_cast<const rocprofiler_agent_t*>(agents_arr[i]);
            agents_v->emplace_back(agent);
        }
        return ROCPROFILER_STATUS_SUCCESS;
    };

    ROCP_INFO << "# querying available agents...";
    auto status =
        rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
                                           iterate_cb,
                                           sizeof(rocprofiler_agent_t),
                                           const_cast<void*>(static_cast<const void*>(&agents)));

    EXPECT_EQ(status, ROCPROFILER_STATUS_SUCCESS);

    EXPECT_EQ(agents.size(), ExpectedAgentsCount)
        << "Expected " << ExpectedAgentsCount << " agents when using local topology!";

    for(size_t i = 0; i < ExpectedAgentsCount; ++i)
    {
        expect_agent_matches_local_topology(agents.at(i), kLocalTopologyExpectedAgents.at(i), i);
    }
}

namespace
{
namespace common = ::rocprofiler::common;

auto
get_gpu_agents()
{
    namespace agent = ::rocprofiler::agent;

    auto get_env_str = [](std::string_view name) {
        return fmt::format("{:>22} = {}", name, common::get_env(name, ""));
    };

    ROCP_WARNING << "get_gpu_agents() :: refreshing internal topology..."
                 << fmt::format("\n\t{}\n\t{}\n\t{}\n\t{}",
                                get_env_str("ROCR_VISIBLE_DEVICES"),
                                get_env_str("HIP_VISIBLE_DEVICES"),
                                get_env_str("GPU_DEVICE_ORDINAL"),
                                get_env_str("CUDA_VISIBLE_DEVICES"));

    agent::internal_refresh_topology();
    auto _agents     = agent::get_agents();
    auto _gpu_agents = decltype(_agents){};
    auto _cpu_agents = decltype(_agents){};
    for(const auto* itr : _agents)
    {
        if(itr->type == ROCPROFILER_AGENT_TYPE_CPU)
        {
            EXPECT_EQ(itr->runtime_visibility.hsa, 1)
                << "expect cpu agent-" << itr->node_id << " to be visible";
            EXPECT_EQ(itr->runtime_visibility.hip, 1)
                << "expect cpu agent-" << itr->node_id << " to be visible";
            EXPECT_EQ(itr->runtime_visibility.rccl, 1)
                << "expect cpu agent-" << itr->node_id << " to be visible";
            EXPECT_EQ(itr->runtime_visibility.rocdecode, 1)
                << "expect cpu agent-" << itr->node_id << " to be visible";
            _cpu_agents.emplace_back(itr);
        }
        else if(itr->type == ROCPROFILER_AGENT_TYPE_GPU)
        {
            _gpu_agents.emplace_back(itr);
        }
    }

    EXPECT_EQ(_agents.size(), _cpu_agents.size() + _gpu_agents.size())
        << "cpu: " << _cpu_agents.size() << ", gpu: " << _gpu_agents.size();

    return _gpu_agents;
}
}  // namespace

TEST(rocprofiler_lib, agent_visibility)
{
    constexpr auto noval = std::string_view{};

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    auto num_gpu_agents = get_gpu_agents().size();
    auto strngpus       = std::to_string(num_gpu_agents);

    if(num_gpu_agents < 1)
    {
        GTEST_SKIP() << "no gpu agents";
    }

    for(const auto* itr : get_gpu_agents())
    {
        EXPECT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.hip, 1) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rccl, 1) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rocdecode, 1) << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", strngpus, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        EXPECT_EQ(itr->runtime_visibility.hsa, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", strngpus, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        EXPECT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", strngpus, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        EXPECT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", strngpus, 1);

    for(const auto* itr : get_gpu_agents())
    {
        EXPECT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
        EXPECT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
    }
}

TEST(rocprofiler_lib, agent_visibility_multigpu)
{
    constexpr auto noval = std::string_view{};

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    auto ordinals       = std::map<rocprofiler_agent_id_t, uint32_t>{};
    auto uuids          = std::map<rocprofiler_agent_id_t, std::string>{};
    auto in_half        = std::map<rocprofiler_agent_id_t, uint32_t>{};
    auto num_gpu_agents = size_t{0};
    auto all_ordinals   = std::string{};
    auto all_uuids      = std::string{};
    auto all_mixed      = std::string{};
    auto half_ordinals  = std::string{};
    auto half_uuids     = std::string{};
    auto half_mixed     = std::string{};
    {
        auto _agents   = get_gpu_agents();
        num_gpu_agents = _agents.size();
        size_t count   = 0;
        for(const auto* itr : _agents)
        {
            ordinals.emplace(itr->id, itr->logical_node_type_id);
            auto uuid_view  = rocprofiler::agent::uuid_view_t{itr->uuid};
            auto uuid_value = uuid_view.value64[0];
            uuids.emplace(itr->id, fmt::format("GPU-{:X}", uuid_value));
            ROCP_WARNING << ordinals.at(itr->id) << " :: " << uuids.at(itr->id);

            all_ordinals = fmt::format("{},{}", all_ordinals, ordinals.at(itr->id));
            all_uuids    = fmt::format("{},{}", all_uuids, uuids.at(itr->id));

            if((count % 2) == 0)
                all_mixed = fmt::format("{},{}", all_mixed, uuids.at(itr->id));
            else
                all_mixed = fmt::format("{},{}", all_mixed, ordinals.at(itr->id));

            if(count < (num_gpu_agents / 2))
            {
                half_ordinals = all_ordinals.substr(1);
                half_uuids    = all_uuids.substr(1);
                half_mixed    = all_mixed.substr(1);
                in_half.emplace(itr->id, 1);
            }
            else
            {
                in_half.emplace(itr->id, 0);
            }
            ++count;
        }
    }

    ASSERT_EQ(in_half.size(), num_gpu_agents);

    // Must precede the substr() calls below: the accumulators are only non-empty
    // once the loop above has appended at least one ",<device>" pair, so with no
    // gpu agents at all trimming the leading separator would throw.
    if(num_gpu_agents < 2)
    {
        GTEST_SKIP() << "requires multiple gpu agents";
    }

    auto strngpus = std::to_string(num_gpu_agents);
    all_ordinals  = all_ordinals.substr(1);
    all_uuids     = all_uuids.substr(1);
    all_mixed     = all_mixed.substr(1);

    common::set_env("ROCR_VISIBLE_DEVICES", all_ordinals, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, 1) << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", all_uuids, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, 1) << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", half_ordinals, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, in_half.at(itr->id))
            << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", half_ordinals, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, in_half.at(itr->id))
            << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", half_ordinals, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, in_half.at(itr->id))
            << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", all_ordinals, 1);
    common::set_env("HIP_VISIBLE_DEVICES", half_uuids, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, in_half.at(itr->id))
            << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", half_uuids, 1);
    common::set_env("HIP_VISIBLE_DEVICES", all_ordinals, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, in_half.at(itr->id))
            << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", half_uuids, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", all_ordinals, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, in_half.at(itr->id))
            << "agent-" << itr->node_id;
    }

    common::set_env("ROCR_VISIBLE_DEVICES", half_uuids, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", all_ordinals, 1);

    for(const auto* itr : get_gpu_agents())
    {
        ASSERT_EQ(itr->runtime_visibility.hsa, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.hip, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rccl, in_half.at(itr->id)) << "agent-" << itr->node_id;
        ASSERT_EQ(itr->runtime_visibility.rocdecode, in_half.at(itr->id))
            << "agent-" << itr->node_id;
    }
}

// AIPROFSDK-1169: HIP_VISIBLE_DEVICES indexes the ROCR-visible list, so ROCR-hidden agents
// must not trigger the "not visible to HSA" warning
TEST(rocprofiler_lib, agent_visibility_rocr_hip_stacked)
{
    constexpr auto noval = std::string_view{};

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    auto num_gpu_agents = get_gpu_agents().size();
    if(num_gpu_agents < 3)
    {
        GTEST_SKIP() << "requires 3 or more gpu agents";
    }

    // on an 8-GPU system this reproduces the ticket's table exactly (target = GPU 4)
    const uint32_t target = (num_gpu_agents >= 6) ? 4 : 1;

    struct visibility_case
    {
        std::string        rocr;
        std::string        hip;
        std::set<uint32_t> hsa_visible;
        std::set<uint32_t> hip_visible;
    };

    auto cases = std::vector<visibility_case>{
        {"", std::to_string(target), {}, {target}},
        {fmt::format("{},{}", target - 1, target), "1", {target - 1, target}, {target}},
        {fmt::format("{},{}", target, target + 1), "0", {target, target + 1}, {target}},
        {std::to_string(target), std::to_string(target), {target}, {}},
    };

    for(const auto& itr : cases)
    {
        common::set_env("ROCR_VISIBLE_DEVICES", itr.rocr, 1);
        common::set_env("HIP_VISIBLE_DEVICES", itr.hip, 1);

        testing::internal::CaptureStderr();
        auto agents = get_gpu_agents();
        auto err    = testing::internal::GetCapturedStderr();

        auto msg = fmt::format("ROCR_VISIBLE_DEVICES={} HIP_VISIBLE_DEVICES={}", itr.rocr, itr.hip);

        // get_gpu_agents() always warns; its absence means stderr was not captured
        ASSERT_NE(err.find("refreshing internal topology"), std::string::npos) << msg << "\n"
                                                                               << err;
        EXPECT_EQ(err.find("not visible to HSA"), std::string::npos) << msg << "\n" << err;

        ASSERT_EQ(agents.size(), num_gpu_agents) << msg;
        for(const auto* agent : agents)
        {
            auto id      = agent->logical_node_type_id;
            auto hsa_exp = static_cast<uint32_t>(itr.rocr.empty() || itr.hsa_visible.count(id) > 0);
            auto hip_exp = static_cast<uint32_t>(itr.hip_visible.count(id) > 0);

            EXPECT_EQ(agent->runtime_visibility.hsa, hsa_exp) << msg << " :: GPU " << id;
            EXPECT_EQ(agent->runtime_visibility.hip, hip_exp) << msg << " :: GPU " << id;
            EXPECT_EQ(agent->runtime_visibility.rccl, hip_exp) << msg << " :: GPU " << id;
            EXPECT_EQ(agent->runtime_visibility.rocdecode, hip_exp) << msg << " :: GPU " << id;
        }
    }

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
}

TEST(rocprofiler_lib, agent_visibility_inverted_multigpu)
{
    constexpr auto noval = std::string_view{};

    common::set_env("ROCR_VISIBLE_DEVICES", noval, 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    auto ordinals                             = std::map<rocprofiler_agent_id_t, uint32_t>{};
    auto num_gpu_agents                       = size_t{0};
    auto devices_reversed_with_ordinal_0_uuid = std::string{};
    auto ordinal_0_uuid                       = std::string{};
    {
        auto _agents   = get_gpu_agents();
        num_gpu_agents = _agents.size();

        if(num_gpu_agents < 2)
        {
            GTEST_SKIP() << "requires 2 or more gpu agents";
        }

        for(const auto* itr : _agents)
        {
            auto uuid_view  = rocprofiler::agent::uuid_view_t{itr->uuid};
            auto uuid_value = uuid_view.value64[0];
            auto _uuid      = fmt::format("GPU-{:X}", uuid_value);

            if(ordinals.empty())
            {
                devices_reversed_with_ordinal_0_uuid = fmt::format("1,{}", _uuid);
                ordinal_0_uuid                       = _uuid;
            }

            ordinals.emplace(itr->id, itr->logical_node_type_id);
        }

        // make sure there are 0 and 1 ordinal entries for later checks
        size_t count = 0;
        for(const auto* itr : _agents)
        {
            if(ordinals.at(itr->id) == 0) count += 1;
            if(ordinals.at(itr->id) == 1) count += 1;
        }
        ASSERT_EQ(count, 2) << "Did not have ordinals 0 and 1";
    }

    // flip the first two devices
    common::set_env("ROCR_VISIBLE_DEVICES", "1,0", 1);
    common::set_env("HIP_VISIBLE_DEVICES", "0", 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        if(ordinals.at(itr->id) == 0)
        {
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
        else if(ordinals.at(itr->id) == 1)
        {
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 1) << "agent-" << itr->node_id;
        }
        else
        {
            ASSERT_GT(ordinals.at(itr->id), 1);
            ASSERT_EQ(itr->runtime_visibility.hsa, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
    }

    // flip the first two devices
    common::set_env("ROCR_VISIBLE_DEVICES", "1,0", 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", "0", 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        if(ordinals.at(itr->id) == 0)
        {
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
        else if(ordinals.at(itr->id) == 1)
        {
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 1) << "agent-" << itr->node_id;
        }
        else
        {
            ASSERT_GT(ordinals.at(itr->id), 1);
            ASSERT_EQ(itr->runtime_visibility.hsa, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
    }

    // flip the first two devices
    common::set_env("ROCR_VISIBLE_DEVICES", "1,0", 1);
    common::set_env("HIP_VISIBLE_DEVICES", noval, 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", "0", 1);

    for(const auto* itr : get_gpu_agents())
    {
        if(ordinals.at(itr->id) == 0)
        {
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
        else if(ordinals.at(itr->id) == 1)
        {
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 1) << "agent-" << itr->node_id;
        }
        else
        {
            ASSERT_GT(ordinals.at(itr->id), 1);
            ASSERT_EQ(itr->runtime_visibility.hsa, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
    }

    // flip the first two devices
    common::set_env("ROCR_VISIBLE_DEVICES", devices_reversed_with_ordinal_0_uuid, 1);
    common::set_env("HIP_VISIBLE_DEVICES", "0", 1);
    common::set_env("GPU_DEVICE_ORDINAL", noval, 1);
    common::set_env("CUDA_VISIBLE_DEVICES", noval, 1);

    for(const auto* itr : get_gpu_agents())
    {
        auto       uuid_view  = rocprofiler::agent::uuid_view_t{itr->uuid};
        auto       uuid_value = uuid_view.value64[0];
        const auto curr_uuid  = fmt::format("GPU-{:X}", uuid_value);
        if(ordinals.at(itr->id) == 0)
        {
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
        else if(ordinals.at(itr->id) == 1)
        {
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 1) << "agent-" << itr->node_id;
        }
        else if(curr_uuid == ordinal_0_uuid)
        {
            // It's possible for multiple GPUs to have the same UUID but different ordinals in some
            // configurations so setting visibility by UUID may make other ordinals visible. This
            // statement handles the case where if the UUID is set for ROCR_VISIBLE_DEVICES but the
            // ordinal is not set for HIP_VISIBLE_DEVICES, the device should only be visible in HSA.
            ASSERT_EQ(itr->runtime_visibility.hsa, 1) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
        else
        {
            ASSERT_GT(ordinals.at(itr->id), 1);
            ASSERT_EQ(itr->runtime_visibility.hsa, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.hip, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rccl, 0) << "agent-" << itr->node_id;
            ASSERT_EQ(itr->runtime_visibility.rocdecode, 0) << "agent-" << itr->node_id;
        }
    }
}
