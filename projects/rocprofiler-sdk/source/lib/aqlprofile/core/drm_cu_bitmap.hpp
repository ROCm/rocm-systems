// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdio>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <type_traits>
#include <libdrm/amdgpu_drm.h>

#include "lib/aqlprofile/core/pm4_factory.h"

namespace aql_profile
{
constexpr const char* RENDER_NODE_PREFIX = "renderD";

enum class render_query_status
{
    unavailable,
    foreign_driver,
    available
};

template <typename Device>
struct render_query_result
{
    render_query_status status = render_query_status::unavailable;
    Device              info{};
};

/**
 * Query driver and CU information through a borrowed render-node descriptor.
 * @param fd Open DRM render-node descriptor, owned by the caller.
 * @param call Ioctl-compatible callable that sets errno on failure; EINTR is retried.
 * @return Driver classification and device information, or unavailable on query failure.
 */
template <typename Ioctl>
[[nodiscard]] render_query_result<drm_amdgpu_info_device>
query_render_device_info(int fd, Ioctl&& call)
{
    const auto retry_ioctl = [&](unsigned long request, void* argument) {
        int status = -1;
        do
        {
            status = call(fd, request, argument);
        } while(status == -1 && errno == EINTR);
        return status;
    };
    char driver_name[32]{};
    auto version     = drm_version{};
    version.name     = driver_name;
    version.name_len = sizeof(driver_name) - 1;
    if(retry_ioctl(DRM_IOCTL_VERSION, &version) != 0) return {};
    if(std::strcmp(driver_name, "amdgpu") != 0) return {render_query_status::foreign_driver, {}};
    auto device            = drm_amdgpu_info_device{};
    auto request           = drm_amdgpu_info{};
    request.return_pointer = reinterpret_cast<uintptr_t>(&device);
    request.return_size    = sizeof(device);
    request.query          = AMDGPU_INFO_DEV_INFO;
    if(retry_ioctl(DRM_IOCTL_AMDGPU_INFO, &request) != 0) return {};
    return {render_query_status::available, device};
}

inline std::string
pci_address_string(uint32_t domain, uint32_t bdf)
{
    constexpr uint32_t bus_shift     = 8;
    constexpr uint32_t bus_mask      = 0xff;
    constexpr uint32_t device_shift  = 3;
    constexpr uint32_t device_mask   = 0x1f;
    constexpr uint32_t function_mask = 7;
    char               address[32]{};
    std::snprintf(address,
                  sizeof(address),
                  "%04x:%02x:%02x.%x",
                  domain,
                  (bdf >> bus_shift) & bus_mask,
                  (bdf >> device_shift) & device_mask,
                  bdf & function_mask);
    return address;
}

template <typename Device>
void
copy_cu_bitmap(AgentInfo& agent, const Device& device) noexcept
{
    static_assert(std::extent_v<decltype(agent.cu_bitmap.bits), 0> ==
                          std::extent_v<decltype(device.cu_bitmap), 0> &&
                      std::extent_v<decltype(agent.cu_bitmap.bits), 1> ==
                          std::extent_v<decltype(device.cu_bitmap), 1>,
                  "Internal and DRM CU bitmaps must have the same row and column counts");
    static_assert(sizeof(agent.cu_bitmap.bits) == sizeof(device.cu_bitmap),
                  "Internal and DRM CU bitmaps must have the same element size");
    std::memcpy(agent.cu_bitmap.bits, device.cu_bitmap, sizeof(device.cu_bitmap));
}

template <typename Device>
bool
device_matches_cu_topology(const AgentInfo& agent, const Device& device) noexcept
{
    return device.cu_active_number == agent.cu_num && device.num_shader_engines == agent.se_num &&
           device.num_shader_arrays_per_engine == agent.shader_arrays_per_se;
}

/**
 * Recover a V0 bitmap only when exactly one readable render node matches its topology.
 * @param agent Expected topology; receives the bitmap on success.
 * @param render_root Directory containing DRM render nodes.
 * @param query Callable distinguishing known foreign drivers from unavailable render nodes.
 * @return False without changing agent if no node matches, nodes are unreadable or matches
 * are ambiguous.
 */
template <typename Query>
[[nodiscard]] bool
populate_unique_topology_cu_bitmap(AgentInfo&                   agent,
                                   const std::filesystem::path& render_root,
                                   Query&&                      query)
{
    auto error = std::error_code{};
    auto nodes = std::filesystem::directory_iterator{render_root, error};
    if(error) return false;
    const auto end   = std::filesystem::directory_iterator{};
    auto       match = std::optional<decltype(query(render_root).info)>{};
    for(; nodes != end; nodes.increment(error))
    {
        if(error) return false;
        if(nodes->path().filename().string().rfind(RENDER_NODE_PREFIX, 0) != 0) continue;
        const auto device = query(nodes->path());
        if(device.status == render_query_status::foreign_driver) continue;
        if(device.status != render_query_status::available) return false;
        if(!device_matches_cu_topology(agent, device.info)) continue;
        if(match) return false;
        match = device.info;
    }
    if(error || !match) return false;
    copy_cu_bitmap(agent, *match);
    return true;
}

/**
 * Query the first render node belonging to the requested PCI device.
 * @param agent Device identity and expected topology; receives the bitmap on success.
 * @param pci_root Directory containing PCI device sysfs entries.
 * @param render_root Directory containing DRM render nodes.
 * @param query Callable returning a render-query status and DRM device information.
 * @return False on lookup, query or topology failure, leaving agent unchanged.
 */
template <typename Query>
[[nodiscard]] bool
populate_device_cu_bitmap(AgentInfo&                   agent,
                          const std::filesystem::path& pci_root,
                          const std::filesystem::path& render_root,
                          Query&&                      query)
{
    const auto pci_name = pci_address_string(agent.domain, agent.bdf_id);
    auto       error    = std::error_code{};
    auto       nodes    = std::filesystem::directory_iterator{pci_root / pci_name / "drm", error};
    if(error) return false;
    const auto end = std::filesystem::directory_iterator{};
    for(; nodes != end; nodes.increment(error))
    {
        if(error) return false;
        const auto name = nodes->path().filename().string();
        if(name.rfind(RENDER_NODE_PREFIX, 0) != 0) continue;
        const auto device = query(render_root / name);
        if(device.status != render_query_status::available) return false;
        if(!device_matches_cu_topology(agent, device.info)) return false;
        copy_cu_bitmap(agent, device.info);
        return true;
    }
    return false;
}

/**
 * Resolve legacy CU masks for families that consume the physical bitmap.
 * @param agent Expected identity and topology; receives the bitmap only on success.
 * @param family GPU family; pre-gfx11 and MI450 use their existing count-derived layout.
 * @param identity Select exact PCI lookup or unique-topology recovery.
 * @param pci_root PCI sysfs directory.
 * @param render_root DRM render-node directory.
 * @param query Callable returning driver status and device information.
 * @return True for skipped families or a successful bitmap lookup; false on lookup failure.
 */
template <typename Query>
[[nodiscard]] bool
populate_legacy_cu_bitmap(AgentInfo&                   agent,
                          gpu_id_t                     family,
                          pci_identity                 identity,
                          const std::filesystem::path& pci_root,
                          const std::filesystem::path& render_root,
                          Query&&                      query)
{
    // gpu_id_t places gfx11/gfx12 consumers above gfx9/gfx10; MI450 keeps its padded layout.
    if(family < GFX11_GPU_ID || family == MI450_GPU_ID) return true;
    if(identity == pci_identity::unknown)
        return populate_unique_topology_cu_bitmap(agent, render_root, query);
    return populate_device_cu_bitmap(agent, pci_root, render_root, query);
}
}  // namespace aql_profile
