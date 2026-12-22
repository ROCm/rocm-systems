// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Exercise the tool-only slots through the table offered to a legacy tool.
#define AMD_INTERNAL_BUILD
#include <hsa/hsa_api_trace.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
const AmdExtTable *amd;
bool registered;
std::atomic<uint64_t> forwarded{0};

void unexpected_internal_queue(const hsa_queue_t *, hsa_agent_t, void *) {
  std::fputs("Runtime notifier received a public queue\n", stderr);
  std::abort();
}

void forward(const void *packets, uint64_t count, uint64_t index, void *data,
             hsa_amd_queue_intercept_packet_writer write) {
  if (data != &forwarded || !count || forwarded.fetch_add(count) != index) {
    std::fputs("Unexpected intercept callback data or packet order\n", stderr);
    std::abort();
  }
  write(packets, count);
}

hsa_status_t create(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                    void (*callback)(hsa_status_t, hsa_queue_t *, void *),
                    void *data, uint32_t priv, uint32_t group,
                    hsa_queue_t **queue) {
  auto notify = amd->hsa_amd_runtime_queue_create_register_fn;
  if (notify(unexpected_internal_queue, nullptr) != HSA_STATUS_SUCCESS ||
      notify(unexpected_internal_queue, nullptr) != HSA_STATUS_ERROR)
    return HSA_STATUS_ERROR;
  auto status = amd->hsa_amd_queue_intercept_create_fn(
      agent, size, type, callback, data, priv, group, queue);
  if (status != HSA_STATUS_SUCCESS)
    return status;
  status =
      amd->hsa_amd_queue_intercept_register_fn(*queue, forward, &forwarded);
  if (status != HSA_STATUS_SUCCESS) {
    std::fprintf(stderr, "Intercept registration failed with 0x%x\n",
                 static_cast<unsigned>(status));
    std::abort();
  }
  registered = true;
  return HSA_STATUS_SUCCESS;
}
} // namespace

extern "C" {
// The smoke executable links this library before initialization.
uint32_t HSA_AMD_TOOL_PRIORITY = 1;

bool OnLoad(HsaApiTable *tables, uint64_t, uint64_t, const char *const *) {
  amd = tables->amd_ext_;
  tables->core_->hsa_queue_create_fn = create;
  return true;
}

bool intercepted_packets(uint64_t expected) {
  return registered && forwarded.load() == expected;
}
}
