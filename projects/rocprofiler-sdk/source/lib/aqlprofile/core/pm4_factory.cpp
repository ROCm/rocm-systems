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

#include "lib/aqlprofile/core/pm4_factory.h"

#include <mutex>
#include <shared_mutex>

#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <cstring>
#include <filesystem>
#include <libdrm/amdgpu_drm.h>

#include "lib/aqlprofile/core/drm_cu_bitmap.hpp"
#include "lib/aqlprofile/core/logger.hpp"

namespace aql_profile
{
namespace
{
struct render_descriptor
{
    int fd;
    ~render_descriptor()
    {
        if(fd >= 0) close(fd);
    }
    render_descriptor(const render_descriptor&) = delete;
    render_descriptor& operator=(const render_descriptor&) = delete;
    render_descriptor(render_descriptor&&)                 = delete;
    render_descriptor& operator=(render_descriptor&&) = delete;
    explicit render_descriptor(int value)
    : fd(value)
    {}
};

render_query_result<drm_amdgpu_info_device>
query_render_device(const std::filesystem::path& path)
{
    auto descriptor = render_descriptor{open(path.c_str(), O_RDWR | O_CLOEXEC)};
    if(descriptor.fd < 0) return {};
    return query_render_device_info(
        descriptor.fd,
        [](int fd, unsigned long request, void* argument) { return ioctl(fd, request, argument); });
}

void
populate_cu_bitmap_from_drm(AgentInfo& agent_info, pci_identity identity)
{
    const auto family = Pm4Factory::GetGpuId(agent_info.name);
    if(populate_legacy_cu_bitmap(
           agent_info, family, identity, "/sys/bus/pci/devices", "/dev/dri", query_render_device))
        return;
    if(identity == pci_identity::unknown)
        AQL_WARNING << "CU bitmap unavailable or ambiguous without PCI identity; "
                       "using count-derived WGP slots";
    else
        AQL_WARNING << "CU bitmap unavailable for PCI "
                    << pci_address_string(agent_info.domain, agent_info.bdf_id)
                    << "; using count-derived WGP slots";
}

struct locked_agent_cache
{
    std::shared_mutex                       mutex;
    std::unordered_map<uint64_t, AgentInfo> cache;

    void add(uint64_t& agent_id, const AgentInfo& agent_info)
    {
        auto lock       = std::unique_lock{mutex};
        agent_id        = cache.size();
        cache[agent_id] = agent_info;
    }

    const AgentInfo* get(uint64_t agent_id)
    {
        auto lock = std::shared_lock{mutex};
        auto it   = cache.find(agent_id);
        if(it == cache.end()) return nullptr;
        return &it->second;
    }
};

locked_agent_cache&
get_cache()
{
    static auto* cache = new locked_agent_cache{};
    return *cache;
}
}  // namespace

// Helper: populate common AgentInfo fields from agent_gfxip string
static void
populate_agent_name(AgentInfo& info, const char* agent_gfxip)
{
    auto len = strlen(agent_gfxip);
    memset(info.name, 0, sizeof(info.name));
    memcpy(info.name, agent_gfxip, (len >= sizeof(info.name) ? sizeof(info.name) - 1 : len));
    memset(info.gfxip, 0, sizeof(info.gfxip));
    memcpy(info.gfxip, agent_gfxip, (len >= sizeof(info.gfxip) ? sizeof(info.gfxip) - 1 : len));
}

// Helper: populate arch-specific AgentInfo fields (xcc_per_aid, gfx1250 CU
// remap) by name. Must run after populate_agent_name() since it keys off
// info.name.
static void
populate_arch_specific_info(AgentInfo& info)
{
    // Pad gfx1250 to nine WGP slots per SA, using two CUs per slot for the profiler layout.
    if(!strncmp(info.name, "gfx1250", 7))
    {
        info.cu_num      = info.se_num * info.shader_arrays_per_se * GFX1250_WGP_SLOTS_PER_SA * 2;
        info.xcc_per_aid = 4;
    }
    else if(!strncmp(info.name, "gfx94", 5) || !strncmp(info.name, "gfx95", 5))
    {
        info.xcc_per_aid = 2;
    }
    else
    {
        info.xcc_per_aid = 1;
    }
}

aqlprofile_agent_handle_t
RegisterAgent(const aqlprofile_agent_info_v1_t* agent_info, pci_identity identity)
{
    aqlprofile_agent_handle_t agent_id;
    AgentInfo                 int_agent_info{};
    int_agent_info.cu_num               = agent_info->cu_num;
    int_agent_info.se_num               = agent_info->se_num;
    int_agent_info.xcc_num              = agent_info->xcc_num;
    int_agent_info.shader_arrays_per_se = agent_info->shader_arrays_per_se;
    int_agent_info.domain               = agent_info->domain;
    int_agent_info.bdf_id               = agent_info->location_id;
    populate_agent_name(int_agent_info, agent_info->agent_gfxip);
    populate_arch_specific_info(int_agent_info);

    populate_cu_bitmap_from_drm(int_agent_info, identity);
    get_cache().add(agent_id.handle, int_agent_info);
    return agent_id;
}

aqlprofile_agent_handle_t
RegisterAgent(const aqlprofile_agent_info_v2_t* agent_info)
{
    aqlprofile_agent_handle_t agent_id;
    AgentInfo                 int_agent_info{};
    int_agent_info.cu_num               = agent_info->cu_num;
    int_agent_info.se_num               = agent_info->se_num;
    int_agent_info.xcc_num              = agent_info->xcc_num;
    int_agent_info.shader_arrays_per_se = agent_info->shader_arrays_per_se;
    int_agent_info.domain               = agent_info->domain;
    int_agent_info.bdf_id               = agent_info->location_id;
    int_agent_info.cu_bitmap            = agent_info->cu_bitmap;
    populate_agent_name(int_agent_info, agent_info->agent_gfxip);
    populate_arch_specific_info(int_agent_info);

    get_cache().add(agent_id.handle, int_agent_info);
    return agent_id;
}

const AgentInfo*
GetAgentInfo(aqlprofile_agent_handle_t agent_id)
{
    return get_cache().get(agent_id.handle);
}

}  // namespace aql_profile
