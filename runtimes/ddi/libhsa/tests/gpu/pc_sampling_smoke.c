// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_pc_sampling.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static hsa_agent_t gpu;
static hsa_ven_amd_pcs_configuration_t available;

static hsa_status_t visit_agent(hsa_agent_t agent, void *data) {
  (void)data;
  hsa_device_type_t type;
  hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status == HSA_STATUS_SUCCESS && type == HSA_DEVICE_TYPE_GPU &&
      gpu.handle == 0) {
    gpu = agent;
  }
  return status;
}

static hsa_status_t visit_configuration(
    const hsa_ven_amd_pcs_configuration_t *configuration, void *data) {
  if (data) {
    ++*(unsigned *)data;
    return HSA_STATUS_INFO_BREAK;
  }
  if (!configuration->min_interval ||
      configuration->min_interval > configuration->max_interval)
    return HSA_STATUS_ERROR;
  if (!available.min_interval) available = *configuration;
  return HSA_STATUS_SUCCESS;
}

static void ready(void *client_data, size_t data_size, size_t lost,
                  hsa_ven_amd_pcs_data_copy_callback_t copy, void *copy_data) {
  (void)client_data;
  (void)data_size;
  (void)lost;
  (void)copy;
  (void)copy_data;
}

static bool rejects_invalid_requests(void) {
  const hsa_status_t invalid = HSA_STATUS_ERROR_INVALID_ARGUMENT;
  const hsa_ven_amd_pcs_method_kind_t method = HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1;
  const hsa_ven_amd_pcs_units_t units = HSA_VEN_AMD_PCS_INTERVAL_UNITS_MICRO_SECONDS;
  hsa_ven_amd_pcs_t unknown = {.handle = UINT64_MAX};
  hsa_ven_amd_pcs_t empty = {0};
  return hsa_ven_amd_pcs_iterate_configuration(gpu, NULL, NULL) == invalid &&
         hsa_ven_amd_pcs_create(gpu, method, units, 0, 0, 4096, ready, NULL,
                                &unknown) == invalid &&
         hsa_ven_amd_pcs_create_from_id(0, gpu, method, units, 512, 0, 4096,
                                        ready, NULL, &unknown) == invalid &&
         unknown.handle == UINT64_MAX &&
         hsa_ven_amd_pcs_start(empty) == invalid &&
         hsa_ven_amd_pcs_stop(empty) == invalid &&
         hsa_ven_amd_pcs_flush(empty) == invalid &&
         hsa_ven_amd_pcs_destroy(empty) == invalid &&
         hsa_ven_amd_pcs_start(unknown) == invalid &&
         hsa_ven_amd_pcs_stop(unknown) == invalid &&
         hsa_ven_amd_pcs_flush(unknown) == invalid &&
         hsa_ven_amd_pcs_destroy(unknown) == invalid;
}

static hsa_status_t create(hsa_ven_amd_pcs_t *session) {
  return hsa_ven_amd_pcs_create(gpu, available.method, available.units,
                                available.min_interval, 0, 65536, ready, NULL,
                                session);
}

static bool check_stopped(hsa_ven_amd_pcs_t session) {
  unsigned visits = 0;
  hsa_ven_amd_pcs_t other = {.handle = UINT64_MAX};
  return session.handle &&
         hsa_ven_amd_pcs_iterate_configuration(gpu, visit_configuration,
                                               &visits) == HSA_STATUS_SUCCESS &&
         visits == 0 &&
         create(&other) == (hsa_status_t)HSA_STATUS_ERROR_RESOURCE_BUSY &&
         other.handle == UINT64_MAX &&
         hsa_ven_amd_pcs_stop(session) == HSA_STATUS_SUCCESS &&
         hsa_ven_amd_pcs_flush(session) == HSA_STATUS_SUCCESS;
}

static bool restart(hsa_ven_amd_pcs_t session) {
  return hsa_ven_amd_pcs_start(session) == HSA_STATUS_SUCCESS &&
         hsa_ven_amd_pcs_start(session) == HSA_STATUS_SUCCESS &&
         hsa_ven_amd_pcs_flush(session) == HSA_STATUS_SUCCESS &&
         hsa_ven_amd_pcs_stop(session) == HSA_STATUS_SUCCESS &&
         hsa_ven_amd_pcs_stop(session) == HSA_STATUS_SUCCESS &&
         hsa_ven_amd_pcs_start(session) == HSA_STATUS_SUCCESS;
}

int main(int argc, char **argv) {
  bool query_only = argc == 2 && !strcmp(argv[1], "--query-only");
  bool stopped = argc == 2 && !strcmp(argv[1], "--stopped");
  if (argc != 1 && !query_only && !stopped) return 1;
  if (hsa_init() != HSA_STATUS_SUCCESS) return 1;
  if (hsa_iterate_agents(visit_agent, NULL) != HSA_STATUS_SUCCESS ||
      gpu.handle == 0) {
    fprintf(stderr, "no GPU agent\n");
    hsa_shut_down();
    return 2;
  }

  uint16_t system_minor = 0, agent_minor = 0;
  bool system_supported = false, agent_supported = false;
  hsa_status_t system_status = hsa_system_major_extension_supported(
      HSA_EXTENSION_AMD_PC_SAMPLING, 1, &system_minor, &system_supported);
  hsa_status_t agent_status = hsa_agent_major_extension_supported(
      HSA_EXTENSION_AMD_PC_SAMPLING, gpu, 1, &agent_minor, &agent_supported);
  hsa_status_t iterate_status = hsa_ven_amd_pcs_iterate_configuration(
      gpu, visit_configuration, NULL);
  if (system_status != HSA_STATUS_SUCCESS ||
      agent_status != HSA_STATUS_SUCCESS ||
      (agent_supported && !system_supported) ||
      iterate_status != (agent_supported ? HSA_STATUS_SUCCESS
                                        : HSA_STATUS_ERROR_NOT_SUPPORTED)) {
    fprintf(stderr,
            "PC sampling capability mismatch: system=%d agent=%d "
            "iterate=0x%x\n",
            system_supported, agent_supported, iterate_status);
    hsa_shut_down();
    return 3;
  }
  if (!rejects_invalid_requests()) {
    fprintf(stderr, "PC sampling accepted an invalid request\n");
    hsa_shut_down();
    return 4;
  }
  if (agent_supported && available.min_interval) {
    unsigned visits = 0;
    if (hsa_ven_amd_pcs_iterate_configuration(
            gpu, visit_configuration, &visits) != HSA_STATUS_SUCCESS ||
        visits != 1) {
      fprintf(stderr, "PC sampling iteration did not stop after one visit\n");
      hsa_shut_down();
      return 4;
    }
  }
  if (query_only) {
    printf("PC sampling queries passed (supported=%d, available=%d)\n",
           agent_supported, available.min_interval != 0);
    return hsa_shut_down() == HSA_STATUS_SUCCESS ? 0 : 4;
  }
  if (agent_supported) {
    if (!available.min_interval) {
      fprintf(stderr, "No available PC sampling configuration\n");
      hsa_shut_down();
      return 4;
    }
    hsa_ven_amd_pcs_t session = {0};
    hsa_status_t status = create(&session);
    if (status != HSA_STATUS_SUCCESS) {
      fprintf(stderr, "PC sampling create failed: 0x%x\n", status);
      hsa_shut_down();
      return 4;
    }
    bool ran = check_stopped(session) && (stopped || restart(session));
    status = hsa_ven_amd_pcs_destroy(session);
    if (!ran || status != HSA_STATUS_SUCCESS) {
      fprintf(stderr, "PC sampling session failed: ran=%d destroy=0x%x\n",
              ran, status);
      hsa_shut_down();
      return 4;
    }
    // Reacquisition must restore the slot and leave the old handle invalid.
    hsa_ven_amd_pcs_t next = {0};
    if (create(&next) != HSA_STATUS_SUCCESS || next.handle == session.handle ||
        hsa_ven_amd_pcs_flush(session) != HSA_STATUS_ERROR_INVALID_ARGUMENT ||
        hsa_ven_amd_pcs_destroy(next) != HSA_STATUS_SUCCESS) {
      fprintf(stderr, "PC sampling reacquisition failed\n");
      hsa_shut_down();
      return 4;
    }
    if (hsa_shut_down() != HSA_STATUS_SUCCESS) return 4;
    puts(stopped ? "Stopped sampling sessions retired without starting"
                 : "PC sampling session restarted and retired successfully");
    return 0;
  }

  hsa_ven_amd_pcs_t session = {.handle = UINT64_C(0x12345678)};
  hsa_status_t create_status = hsa_ven_amd_pcs_create(
      gpu, HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1,
      HSA_VEN_AMD_PCS_INTERVAL_UNITS_MICRO_SECONDS, 512, 0, 4096,
      ready, NULL, &session);
  hsa_status_t shutdown_status = hsa_shut_down();

  if (create_status != (hsa_status_t)HSA_STATUS_ERROR_NOT_SUPPORTED ||
      session.handle != UINT64_C(0x12345678) ||
      shutdown_status != HSA_STATUS_SUCCESS) {
    fprintf(stderr,
            "PC sampling unavailable-path mismatch: create=0x%x "
            "session=0x%llx shutdown=0x%x\n",
            create_status,
            (unsigned long long)session.handle, shutdown_status);
    return 3;
  }
  puts("PC sampling is unavailable and session creation is unsupported");
  return 0;
}
