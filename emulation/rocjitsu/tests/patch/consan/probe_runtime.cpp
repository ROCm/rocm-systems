// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Supply one CPU and one GPU to the real --probe-target path without hardware.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdlib>
#include <cstring>
#include <string_view>

namespace {

std::string_view scenario() {
  const char *value = std::getenv("RJ_PROBE_SCENARIO");
  return value ? value : "";
}

} // namespace

extern "C" {

hsa_status_t hsa_init() { return HSA_STATUS_SUCCESS; }

hsa_status_t hsa_shut_down() { return HSA_STATUS_SUCCESS; }

hsa_status_t hsa_iterate_agents(hsa_status_t (*visit)(hsa_agent_t, void *), void *data) {
  if (scenario() == "iterate")
    return HSA_STATUS_ERROR;
  for (uint64_t handle : {1u, 2u}) {
    const hsa_status_t status = visit(hsa_agent_t{.handle = handle}, data);
    if (status != HSA_STATUS_SUCCESS)
      return status;
  }
  return scenario() == "after_match" ? HSA_STATUS_ERROR : HSA_STATUS_SUCCESS;
}

hsa_status_t hsa_agent_get_info(hsa_agent_t agent, hsa_agent_info_t attribute, void *value) {
  if (attribute == HSA_AGENT_INFO_DEVICE) {
    if (agent.handle == 2 && scenario() == "device")
      return HSA_STATUS_ERROR;
    *static_cast<hsa_device_type_t *>(value) =
        agent.handle == 1 ? HSA_DEVICE_TYPE_CPU : HSA_DEVICE_TYPE_GPU;
  } else if (attribute == HSA_AGENT_INFO_ISA && scenario() != "isa") {
    *static_cast<hsa_isa_t *>(value) = {.handle = 3};
  } else if (attribute == static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_UUID)) {
    constexpr char uuid[] = "GPU-0123456789abcdef";
    std::memcpy(value, uuid, sizeof(uuid));
  } else {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t hsa_isa_get_info_alt(hsa_isa_t, hsa_isa_info_t attribute, void *value) {
  constexpr char name[] = "amdgcn-amd-amdhsa--gfx1250:xnack-";
  if (attribute == HSA_ISA_INFO_NAME_LENGTH && scenario() != "length") {
    *static_cast<uint32_t *>(value) = scenario() == "oversized" ? 257 : sizeof(name);
  } else if (attribute == HSA_ISA_INFO_NAME && scenario() != "name") {
    std::memcpy(value, name, sizeof(name));
    if (scenario() == "malformed")
      *static_cast<char *>(value) = '?';
  } else {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

} // extern "C"
