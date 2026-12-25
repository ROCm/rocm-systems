// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <fcntl.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef BUILD_CUID
#include "amd_cuid.h"
#endif

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_common.h"
#include "amd_smi/impl/amd_smi_cper.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_gpu_mutex.h"
#include "amd_smi/impl/amd_smi_kfd_process_list.h"
#include "amd_smi/impl/amd_smi_nic_stats.h"
#include "amd_smi/impl/amd_smi_processor.h"
#include "amd_smi/impl/amd_smi_rdma_port.h"
#include "amd_smi/impl/amd_smi_socket.h"
#include "amd_smi/impl/amd_smi_system.h"
#include "amd_smi/impl/amd_smi_test_internal.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "amd_smi/impl/amd_smi_ualoe.h"
#include "amd_smi/impl/amd_smi_utils.h"
#include "amd_smi/impl/amd_smi_uuid.h"
#include "amd_smi/impl/nic/amd_smi_ainic_device.h"
#include "amd_smi/impl/nic/amd_smi_nic_interface.h"
#include "amd_smi/impl/nic/amdsmi_unified/interface/smi_nic_interface.h"
#include "amd_smi/impl/scoped_fd.h"
#include "amd_smi/impl/xf86drm.h"
#ifdef ENABLE_WSL_BACKEND
#include "amd_smi/impl/amd_smi_wsl_device.h"
#endif
#include <cinttypes>

#include "fwupd_carveout.h"
#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_kfd.h"
#include "rocm_smi/rocm_smi_logger.h"
#include "rocm_smi/rocm_smi_npm.h"
#include "rocm_smi/rocm_smi_utils.h"
#include "smi_nic.h"
#include "smi_nic_hwmon.h"
#include "smi_nic_telemetry.h"

// a global instance of std::mutex to protect data passed during threads
std::mutex myMutex;

#define SIZE 10
char proc_id[SIZE] = "\0";

static const std::map<amdsmi_accelerator_partition_type_t, std::string> partition_types_map = {
    {AMDSMI_ACCELERATOR_PARTITION_SPX, "SPX"}, {AMDSMI_ACCELERATOR_PARTITION_DPX, "DPX"},
    {AMDSMI_ACCELERATOR_PARTITION_TPX, "TPX"}, {AMDSMI_ACCELERATOR_PARTITION_QPX, "QPX"},
    {AMDSMI_ACCELERATOR_PARTITION_CPX, "CPX"}, {AMDSMI_ACCELERATOR_PARTITION_MAX, "MAX"},
};
static const std::map<amdsmi_accelerator_partition_type_t, rsmi_compute_partition_type_t>
    accelerator_to_RSMI = {{AMDSMI_ACCELERATOR_PARTITION_SPX, RSMI_COMPUTE_PARTITION_SPX},
                           {AMDSMI_ACCELERATOR_PARTITION_DPX, RSMI_COMPUTE_PARTITION_DPX},
                           {AMDSMI_ACCELERATOR_PARTITION_TPX, RSMI_COMPUTE_PARTITION_TPX},
                           {AMDSMI_ACCELERATOR_PARTITION_QPX, RSMI_COMPUTE_PARTITION_QPX},
                           {AMDSMI_ACCELERATOR_PARTITION_CPX, RSMI_COMPUTE_PARTITION_CPX}};
static const std::map<amdsmi_accelerator_partition_resource_type_t, std::string>
    resource_types_map = {
        {AMDSMI_ACCELERATOR_XCC, "XCC"},         {AMDSMI_ACCELERATOR_ENCODER, "ENCODER"},
        {AMDSMI_ACCELERATOR_DECODER, "DECODER"}, {AMDSMI_ACCELERATOR_DMA, "DMA"},
        {AMDSMI_ACCELERATOR_JPEG, "JPEG"},       {AMDSMI_ACCELERATOR_MAX, "MAX"},
};

static const std::map<amdsmi_memory_partition_type_t, rsmi_memory_partition_type>
    nps_amdsmi_to_RSMI = {{AMDSMI_MEMORY_PARTITION_UNKNOWN, RSMI_MEMORY_PARTITION_UNKNOWN},
                          {AMDSMI_MEMORY_PARTITION_NPS1, RSMI_MEMORY_PARTITION_NPS1},
                          {AMDSMI_MEMORY_PARTITION_NPS2, RSMI_MEMORY_PARTITION_NPS2},
                          {AMDSMI_MEMORY_PARTITION_NPS4, RSMI_MEMORY_PARTITION_NPS4},
                          {AMDSMI_MEMORY_PARTITION_NPS8, RSMI_MEMORY_PARTITION_NPS8}};

// Switch (not a table) so a missing case warns at compile time when a new block is added.
#define AMDSMI_BLOCK_CASE(name) \
  case AMDSMI_GPU_BLOCK_##name: \
    return #name
static const char* get_gpu_block_name(amdsmi_gpu_block_t block) {
  switch (block) {
    AMDSMI_BLOCK_CASE(INVALID);
    AMDSMI_BLOCK_CASE(UMC);
    AMDSMI_BLOCK_CASE(SDMA);
    AMDSMI_BLOCK_CASE(GFX);
    AMDSMI_BLOCK_CASE(MMHUB);
    AMDSMI_BLOCK_CASE(ATHUB);
    AMDSMI_BLOCK_CASE(PCIE_BIF);
    AMDSMI_BLOCK_CASE(HDP);
    AMDSMI_BLOCK_CASE(XGMI_WAFL);
    AMDSMI_BLOCK_CASE(DF);
    AMDSMI_BLOCK_CASE(SMN);
    AMDSMI_BLOCK_CASE(SEM);
    AMDSMI_BLOCK_CASE(MP0);
    AMDSMI_BLOCK_CASE(MP1);
    AMDSMI_BLOCK_CASE(FUSE);
    AMDSMI_BLOCK_CASE(MCA);
    AMDSMI_BLOCK_CASE(VCN);
    AMDSMI_BLOCK_CASE(JPEG);
    AMDSMI_BLOCK_CASE(IH);
    AMDSMI_BLOCK_CASE(MPIO);
    AMDSMI_BLOCK_CASE(MMSCH);
    AMDSMI_BLOCK_CASE(MP5);
    AMDSMI_BLOCK_CASE(ATU);
    AMDSMI_BLOCK_CASE(DACC_BE);
    AMDSMI_BLOCK_CASE(ECLR);
    AMDSMI_BLOCK_CASE(KPX_SERDES);
    AMDSMI_BLOCK_CASE(LSDMA);
    AMDSMI_BLOCK_CASE(MPART);
    AMDSMI_BLOCK_CASE(MPIFOE);
    AMDSMI_BLOCK_CASE(MPRAS);
    AMDSMI_BLOCK_CASE(NBIF);
    AMDSMI_BLOCK_CASE(NBIO);
    AMDSMI_BLOCK_CASE(OXRP);
    AMDSMI_BLOCK_CASE(PCIE_PL);
    AMDSMI_BLOCK_CASE(PCS_XGMI);
    AMDSMI_BLOCK_CASE(PIE);
    AMDSMI_BLOCK_CASE(CS);
    AMDSMI_BLOCK_CASE(SHUB);
    AMDSMI_BLOCK_CASE(SSBDCI);
    AMDSMI_BLOCK_CASE(UCIE_PCS);  // == AMDSMI_GPU_BLOCK_LAST
    AMDSMI_BLOCK_CASE(RESERVED);
  }
  return "UNKNOWN";
}
#undef AMDSMI_BLOCK_CASE

template <typename F, typename... Args>
amdsmi_status_t rsmi_wrapper(F&& f, amdsmi_processor_handle processor_handle,
                             uint32_t increment_gpu_id, Args&&... args) {
  AMDSMI_CHECK_INIT();

  std::ostringstream ss;
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  ss << __PRETTY_FUNCTION__
     << " | get_gpu_device_from_handle status = " << smi_amdgpu_get_status_string(r, false);
  LOG_INFO(ss);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  uint32_t total_num_gpu_processors = 0;
  rsmi_num_monitor_devices(&total_num_gpu_processors);
  uint32_t gpu_index = gpu_device->get_gpu_id() + increment_gpu_id;
  ss << __PRETTY_FUNCTION__ << " | total_num_gpu_processors: " << total_num_gpu_processors
     << "; gpu_index: " << gpu_index;
  LOG_DEBUG(ss);
  if ((gpu_index + 1) > total_num_gpu_processors) {
    ss << __PRETTY_FUNCTION__ << " | returning status = AMDSMI_STATUS_NOT_FOUND";
    LOG_INFO(ss);
    return AMDSMI_STATUS_NOT_FOUND;
  }

  auto rstatus = std::forward<F>(f)(gpu_index, std::forward<Args>(args)...);
  r = amd::smi::rsmi_to_amdsmi_status(rstatus);
  std::string status_string = smi_amdgpu_get_status_string(r, false);
  ss << __PRETTY_FUNCTION__ << " | returning status = " << status_string;
  LOG_INFO(ss);
  return r;
}

static_assert(sizeof(rsmi_apu_metrics_t) == sizeof(amdsmi_apu_metrics_t),
              "APU metrics structs must remain layout-compatible");
static_assert(sizeof(rsmi_gpu_metrics_t) == sizeof(amdsmi_gpu_metrics_t),
              "GPU metrics structs must remain layout-compatible");

// Verify layout compatibility beyond size — catch field reordering between the two headers.
static_assert(offsetof(rsmi_apu_metrics_t, average_socket_power) ==
                  offsetof(amdsmi_apu_metrics_t, average_socket_power),
              "APU metrics: average_socket_power offset mismatch");
static_assert(offsetof(rsmi_apu_metrics_t, throttle_status) ==
                  offsetof(amdsmi_apu_metrics_t, throttle_status),
              "APU metrics: throttle_status offset mismatch");
static_assert(offsetof(rsmi_apu_metrics_t, time_filter_alphavalue) ==
                  offsetof(amdsmi_apu_metrics_t, time_filter_alphavalue),
              "APU metrics: time_filter_alphavalue (last field) offset mismatch");
static_assert(offsetof(rsmi_gpu_metrics_t, average_socket_power) ==
                  offsetof(amdsmi_gpu_metrics_t, average_socket_power),
              "GPU metrics: average_socket_power offset mismatch");
static_assert(offsetof(rsmi_gpu_metrics_t, throttle_status) ==
                  offsetof(amdsmi_gpu_metrics_t, throttle_status),
              "GPU metrics: throttle_status offset mismatch");
static_assert(offsetof(rsmi_gpu_metrics_t, apu_metrics) ==
                  offsetof(amdsmi_gpu_metrics_t, apu_metrics),
              "GPU metrics: apu_metrics (last field) offset mismatch");

static void copy_rsmi_gpu_metrics_to_amdsmi(const rsmi_gpu_metrics_t& rsmi_metrics,
                                            amdsmi_gpu_metrics_t* amdsmi_metrics) {
  if (amdsmi_metrics == nullptr) return;
  std::memcpy(amdsmi_metrics, &rsmi_metrics, sizeof(*amdsmi_metrics));

  if (rsmi_metrics.apu_metrics == nullptr) {
    amdsmi_metrics->apu_metrics = nullptr;
    return;
  }

  static thread_local amdsmi_apu_metrics_t amdsmi_apu_metrics{};
  std::memcpy(&amdsmi_apu_metrics, rsmi_metrics.apu_metrics, sizeof(amdsmi_apu_metrics));
  amdsmi_metrics->apu_metrics = &amdsmi_apu_metrics;
}

static amdsmi_status_t get_ainic_device_from_handle(amdsmi_processor_handle processor_handle,
                                                    amd::smi::AMDSmiAINICDevice** nicdevice) {
  AMDSMI_CHECK_INIT();
  if (processor_handle == nullptr || nicdevice == nullptr) return AMDSMI_STATUS_INVAL;

  amd::smi::AMDSmiProcessor* device = nullptr;
  amdsmi_status_t r =
      amd::smi::AMDSmiSystem::getInstance().handle_to_processor(processor_handle, &device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  if (device->get_processor_type() == AMDSMI_PROCESSOR_TYPE_AMD_NIC) {
    *nicdevice = static_cast<amd::smi::AMDSmiAINICDevice*>(device);
    return AMDSMI_STATUS_SUCCESS;
  }

  return AMDSMI_STATUS_NOT_SUPPORTED;
}

// Serializes init and shut_down so one thread at a time sets up or tears down the
// system, and the reference count matches the calls.
static std::mutex g_init_shut_down_mutex;

amdsmi_status_t amdsmi_init(uint64_t flags) {
  std::lock_guard<std::mutex> lock(g_init_shut_down_mutex);
  if (amd::smi::amdsmi_library_initialized()) {
    amd::smi::amdsmi_library_init_ref_acquire();
    return AMDSMI_STATUS_SUCCESS;
  }
  amdsmi_status_t status = amd::smi::AMDSmiSystem::getInstance().init(flags);
  if (status == AMDSMI_STATUS_SUCCESS) {
    amd::smi::amdsmi_library_init_ref_acquire();
  }
  return status;
}

amdsmi_status_t amdsmi_shut_down() {
  std::lock_guard<std::mutex> lock(g_init_shut_down_mutex);
  if (!amd::smi::amdsmi_library_init_ref_release()) {
    return AMDSMI_STATUS_SUCCESS;
  }
  return amd::smi::AMDSmiSystem::getInstance().cleanup();
}

#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch"
amdsmi_status_t amdsmi_status_code_to_string(amdsmi_status_t status, const char** status_string) {
  if (status_string == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  *status_string = nullptr;
  // Add a case for every new amdsmi_status_t; a missing case fails the build (-Wswitch).
  switch (status) {
    case AMDSMI_STATUS_SUCCESS:
      *status_string = "AMDSMI_STATUS_SUCCESS: Call succeeded.";
      break;
    case AMDSMI_STATUS_INVAL:
      *status_string = "AMDSMI_STATUS_INVAL: Invalid parameters.";
      break;
    case AMDSMI_STATUS_NOT_SUPPORTED:
      *status_string = "AMDSMI_STATUS_NOT_SUPPORTED: Command not supported.";
      break;
    case AMDSMI_STATUS_NOT_YET_IMPLEMENTED:
      *status_string = "AMDSMI_STATUS_NOT_YET_IMPLEMENTED:  Not implemented yet.";
      break;
    case AMDSMI_STATUS_FAIL_LOAD_MODULE:
      *status_string = "AMDSMI_STATUS_FAIL_LOAD_MODULE: Fail to load lib module.";
      break;
    case AMDSMI_STATUS_FAIL_LOAD_SYMBOL:
      *status_string = "AMDSMI_STATUS_FAIL_LOAD_SYMBOL: Fail to load symbol.";
      break;
    case AMDSMI_STATUS_DRM_ERROR:
      *status_string = "AMDSMI_STATUS_DRM_ERROR: Error when calling libdrm function.";
      break;
    case AMDSMI_STATUS_API_FAILED:
      *status_string = "AMDSMI_STATUS_API_FAILED: API call failed.";
      break;
    case AMDSMI_STATUS_TIMEOUT:
      *status_string = "AMDSMI_STATUS_TIMEOUT: Timeout in API call.";
      break;
    case AMDSMI_STATUS_RETRY:
      *status_string = "AMDSMI_STATUS_RETRY: Retry operation.";
      break;
    case AMDSMI_STATUS_NO_PERM:
      *status_string = "AMDSMI_STATUS_NO_PERM: Permission Denied.";
      break;
    case AMDSMI_STATUS_INTERRUPT:
      *status_string =
          "AMDSMI_STATUS_INTERRUPT: An interrupt occurred during"
          " execution of function.";
      break;
    case AMDSMI_STATUS_IO:
      *status_string = "AMDSMI_STATUS_IO: I/O Error.";
      break;
    case AMDSMI_STATUS_ADDRESS_FAULT:
      *status_string = "AMDSMI_STATUS_ADDRESS_FAULT: Bad address.";
      break;
    case AMDSMI_STATUS_FILE_ERROR:
      *status_string = "AMDSMI_STATUS_FILE_ERROR: Problem accessing a file.";
      break;
    case AMDSMI_STATUS_OUT_OF_RESOURCES:
      *status_string = "AMDSMI_STATUS_OUT_OF_RESOURCES: Not enough memory.";
      break;
    case AMDSMI_STATUS_INTERNAL_EXCEPTION:
      *status_string = "AMDSMI_STATUS_INTERNAL_EXCEPTION: An internal exception was caught.";
      break;
    case AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS:
      *status_string =
          "AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS: The provided"
          " input is out of allowable or safe range.";
      break;
    case AMDSMI_STATUS_INIT_ERROR:
      *status_string =
          "AMDSMI_STATUS_INIT_ERROR: An error occurred when"
          " initializing internal data structures.";
      break;
    case AMDSMI_STATUS_REFCOUNT_OVERFLOW:
      *status_string =
          "AMDSMI_STATUS_REFCOUNT_OVERFLOW: An internal reference"
          " counter exceeded INT32_MAX.";
      break;
    case AMDSMI_STATUS_DIRECTORY_NOT_FOUND:
      *status_string =
          "AMDSMI_STATUS_DIRECTORY_NOT_FOUND: Error when a"
          " directory is not found, maps to ENOTDIR.";
      break;
    case AMDSMI_STATUS_IPC_ERROR:
      *status_string = "AMDSMI_STATUS_IPC_ERROR: An IPC error occurred.";
      break;
    case AMDSMI_STATUS_BUSY:
      *status_string = "AMDSMI_STATUS_BUSY: Processor busy.";
      break;
    case AMDSMI_STATUS_NOT_FOUND:
      *status_string = "AMDSMI_STATUS_NOT_FOUND: Processor Not found.";
      break;
    case AMDSMI_STATUS_NOT_INIT:
      *status_string = "AMDSMI_STATUS_NOT_INIT: Processor not initialized.";
      break;
    case AMDSMI_STATUS_NO_SLOT:
      *status_string = "AMDSMI_STATUS_NO_SLOT: No more free slot.";
      break;
    case AMDSMI_STATUS_DRIVER_NOT_LOADED:
      *status_string = "AMDSMI_STATUS_DRIVER_NOT_LOADED: Processor driver not loaded.";
      break;
    case AMDSMI_STATUS_MORE_DATA:
      *status_string =
          "AMDSMI_STATUS_MORE_DATA: There is more data than the buffer"
          " size the user passed.";
      break;
    case AMDSMI_STATUS_NO_DATA:
      *status_string = "AMDSMI_STATUS_NO_DATA: No data was found for a given input.";
      break;
    case AMDSMI_STATUS_INSUFFICIENT_SIZE:
      *status_string =
          "AMDSMI_STATUS_INSUFFICIENT_SIZE: Not enough resources"
          " were available for the operation.";
      break;
    case AMDSMI_STATUS_UNEXPECTED_SIZE:
      *status_string =
          "AMDSMI_STATUS_UNEXPECTED_SIZE: An unexpected amount of data"
          " was read.";
      break;
    case AMDSMI_STATUS_UNEXPECTED_DATA:
      *status_string =
          "AMDSMI_STATUS_UNEXPECTED_DATA: The data read or provided to"
          " function is not what was expected.";
      break;
    case AMDSMI_STATUS_NON_AMD_CPU:
      *status_string = "AMDSMI_STATUS_NON_AMD_CPU: System has different cpu than AMD.";
      break;
    case AMDSMI_STATUS_NO_ENERGY_DRV:
      *status_string = "AMDSMI_STATUS_NO_ENERGY_DRV: Energy driver not found.";
      break;
    case AMDSMI_STATUS_NO_MSR_DRV:
      *status_string = "AMDSMI_STATUS_NO_MSR_DRV: MSR driver not found.";
      break;
    case AMDSMI_STATUS_NO_HSMP_DRV:
      *status_string = "AMDSMI_STATUS_NO_HSMP_DRV: HSMP driver not found.";
      break;
    case AMDSMI_STATUS_NO_HSMP_SUP:
      *status_string = "AMDSMI_STATUS_NO_HSMP_SUP: HSMP not supported.";
      break;
    case AMDSMI_STATUS_NO_HSMP_MSG_SUP:
      *status_string = "AMDSMI_STATUS_NO_HSMP_MSG_SUP: HSMP message/feature not supported.";
      break;
    case AMDSMI_STATUS_HSMP_TIMEOUT:
      *status_string = "AMDSMI_STATUS_HSMP_TIMEOUT: HSMP message timed out.";
      break;
    case AMDSMI_STATUS_NO_DRV:
      *status_string = "AMDSMI_STATUS_NO_DRV: No Energy and HSMP driver present.";
      break;
    case AMDSMI_STATUS_FILE_NOT_FOUND:
      *status_string = "AMDSMI_STATUS_FILE_NOT_FOUND: file or directory not found.";
      break;
    case AMDSMI_STATUS_ARG_PTR_NULL:
      *status_string = "AMDSMI_STATUS_ARG_PTR_NULL: Parsed argument is invalid.";
      break;
    case AMDSMI_STATUS_AMDGPU_RESTART_ERR:
      *status_string = "AMDSMI_STATUS_AMDGPU_RESTART_ERR: AMDGPU restart failed.";
      break;
    case AMDSMI_STATUS_SETTING_UNAVAILABLE:
      *status_string = "AMDSMI_STATUS_SETTING_UNAVAILABLE: Setting is not available.";
      break;
    case AMDSMI_STATUS_CORRUPTED_EEPROM:
      *status_string = "AMDSMI_STATUS_CORRUPTED_EEPROM: EEPROM is corrupted.";
      break;
    case AMDSMI_STATUS_MAP_ERROR:
      *status_string =
          "AMDSMI_STATUS_MAP_ERROR: The internal library error did"
          " not map to a status code.";
      break;
    case AMDSMI_STATUS_UNKNOWN_ERROR:
      *status_string = "AMDSMI_STATUS_UNKNOWN_ERROR: An unknown error occurred.";
      break;
  }
  // A value outside the enum matches no case.
  if (*status_string == nullptr) {
    *status_string = "An unknown error occurred";
    return AMDSMI_STATUS_UNKNOWN_ERROR;
  }
  return AMDSMI_STATUS_SUCCESS;
}
#pragma GCC diagnostic pop

amdsmi_status_t amdsmi_get_socket_handles(uint32_t* socket_count,
                                          amdsmi_socket_handle* socket_handles) {
  AMDSMI_CHECK_INIT();

  if (socket_count == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  std::vector<amd::smi::AMDSmiSocket*>& sockets =
      amd::smi::AMDSmiSystem::getInstance().get_sockets();
  uint32_t socket_size = static_cast<uint32_t>(sockets.size());
  // Get the socket size
  if (socket_handles == nullptr) {
    *socket_count = socket_size;
    return AMDSMI_STATUS_SUCCESS;
  }

  // If the socket_handles can hold all sockets, return all of them.
  *socket_count = *socket_count >= socket_size ? socket_size : *socket_count;

  // Copy the socket handles
  for (uint32_t i = 0; i < *socket_count; i++) {
    socket_handles[i] = reinterpret_cast<amdsmi_socket_handle>(sockets[i]);
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_socket_info(amdsmi_socket_handle socket_handle, size_t len, char* name) {
  AMDSMI_CHECK_INIT();

  if (socket_handle == nullptr || name == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiSocket* socket = nullptr;
  amdsmi_status_t r =
      amd::smi::AMDSmiSystem::getInstance().handle_to_socket(socket_handle, &socket);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  snprintf(name, len, "%s", socket->get_socket_id().c_str());

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_processor_info(amdsmi_processor_handle processor_handle, size_t len,
                                          char* name) {
  char proc_id[16] = {0};
  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || name == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiProcessor* processor = nullptr;
  amdsmi_status_t r =
      amd::smi::AMDSmiSystem::getInstance().handle_to_processor(processor_handle, &processor);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  snprintf(proc_id, sizeof(proc_id), "%" PRIu32, processor->get_processor_index());
  snprintf(name, len, "%s", proc_id);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_processor_handles(amdsmi_socket_handle socket_handle,
                                             uint32_t* processor_count,
                                             amdsmi_processor_handle* processor_handles) {
  AMDSMI_CHECK_INIT();

  if (processor_count == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Get the socket object via socket handle.
  amd::smi::AMDSmiSocket* socket = nullptr;
  amdsmi_status_t r =
      amd::smi::AMDSmiSystem::getInstance().handle_to_socket(socket_handle, &socket);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  std::vector<amd::smi::AMDSmiProcessor*>& processors = socket->get_processors();
  uint32_t processor_size = static_cast<uint32_t>(processors.size());
  // Get the processor count only
  if (processor_handles == nullptr) {
    *processor_count = processor_size;
    return AMDSMI_STATUS_SUCCESS;
  }

  // If the processor_handles can hold all processors, return all of them.
  *processor_count = *processor_count >= processor_size ? processor_size : *processor_count;

  // Copy the processor handles
  for (uint32_t i = 0; i < *processor_count; i++) {
    processor_handles[i] = reinterpret_cast<amdsmi_processor_handle>(processors[i]);
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_processor_handles(amdsmi_socket_handle socket_handle,
                                                 uint32_t* processor_count,
                                                 amdsmi_processor_handle* processor_handles) {
  AMDSMI_CHECK_INIT();

  if (processor_count == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Get the socket object via socket handle.
  amd::smi::AMDSmiSocket* socket = nullptr;
  amdsmi_status_t r =
      amd::smi::AMDSmiSystem::getInstance().handle_to_socket(socket_handle, &socket);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  std::vector<amd::smi::AMDSmiProcessor*>& processors =
      socket->get_processors(AMDSMI_PROCESSOR_TYPE_AMD_NIC);
  uint32_t processor_size = static_cast<uint32_t>(processors.size());
  // Get the processor count only
  if (processor_handles == nullptr) {
    *processor_count = processor_size;
    return AMDSMI_STATUS_SUCCESS;
  }

  // If the processor_handles can hold all processors, return all of them.
  *processor_count = *processor_count >= processor_size ? processor_size : *processor_count;

  // Copy the processor handles
  for (uint32_t i = 0; i < *processor_count; i++) {
    processor_handles[i] = reinterpret_cast<amdsmi_processor_handle>(processors[i]);
  }

  return AMDSMI_STATUS_SUCCESS;
}

// Registry of amdsmi_node_handle values that were actually handed out by
// amdsmi_get_node_handle() (or, in unit tests only, injected via
// amdsmi_test_register_node_handle() -- see amd_smi_test_internal.h). An
// amdsmi_node_handle is internally a std::string* to a board sysfs path, but
// callers only ever see it as an opaque void*; a caller can pass any
// garbage-but-nonzero value through the public API. is_registered_node_handle()
// lets consumers of a node_handle (amdsmi_get_npm_info(),
// amdsmi_set_npm_limit()) confirm the pointer is one this library actually
// vended *before* reinterpret_cast'ing and dereferencing it, so an
// unregistered/garbage handle is rejected as AMDSMI_STATUS_INVAL instead of
// being dereferenced as an arbitrary pointer.
//
// g_node_registered_pointers is checked by pointer identity only (no
// dereference of the candidate handle), which is what makes the check safe
// to run on a completely untrusted node_handle value. It is kept separate
// from (but updated alongside) g_node_registry: the latter owns the
// std::string storage for handles amdsmi_get_node_handle() itself allocated,
// while the pointer set also accommodates test-injected handles that this
// library does not own.
namespace {
std::mutex g_node_mu;
std::map<std::string, std::unique_ptr<std::string>> g_node_registry;
std::set<const void*> g_node_registered_pointers;

bool is_registered_node_handle(amdsmi_node_handle node_handle) {
  if (node_handle == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lk(g_node_mu);
  return g_node_registered_pointers.find(node_handle) != g_node_registered_pointers.end();
}

// amdgpu pm_dev_attr capability bit: this device is the node power manager
// (enum amdgpu_pm_dev_attr, AMDGPU_PM_DEV_ATTR_NODE_MANAGER). Keep the bit
// numbering in sync with PM_DEV_ATTR_SYS_METRICS_MANAGER in
// amdsmi_cli/amdsmi_helpers.py.
constexpr uint64_t kPmDevAttrNodeManager = 1ULL << 0;

// Outcome of reading a device's pm_dev_attr capability bitmask from sysfs.
// kAbsent means the file does not exist (older ASICs). kError means the file
// exists but could not be read or parsed -- a driver problem, not an older
// ASIC, so callers must not fall back to the legacy OAM-0 heuristic.
enum class PmDevAttrRead { kAbsent, kOk, kError };

PmDevAttrRead read_pm_dev_attr(const std::filesystem::path& device_dir, uint64_t* attr) {
  const std::filesystem::path attr_path = device_dir / "pm_dev_attr";
  std::error_code ec;
  if (!std::filesystem::exists(attr_path, ec)) {
    return PmDevAttrRead::kAbsent;
  }
  std::ifstream file(attr_path);
  std::string line;
  if (!file.is_open() || !std::getline(file, line)) {
    return PmDevAttrRead::kError;
  }
  try {
    *attr = std::stoull(line, nullptr, 0);
  } catch (...) {
    return PmDevAttrRead::kError;
  }
  return PmDevAttrRead::kOk;
}
}  // namespace

amdsmi_status_t amdsmi_get_node_handle(amdsmi_processor_handle processor_handle,
                                       amdsmi_node_handle* node_handle) {
  AMDSMI_CHECK_INIT();

  if (node_handle == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Get renderPath
  amdsmi_enumeration_info_t enumeration_info;
  amdsmi_status_t r = amdsmi_get_gpu_enumeration_info(processor_handle, &enumeration_info);
  if (r != AMDSMI_STATUS_SUCCESS) {
    return r;
  }

  namespace fs = std::filesystem;

  // Construct the path from /sys/class/drm/renderD* device
  fs::path drm_device_path = fs::path(amd::smi::test_hooks::SysfsDrmRoot()) /
                             ("renderD" + std::to_string(enumeration_info.drm_render)) / "device";

  // Newer ASICs mark the node power manager via pm_dev_attr; on older ASICs
  // the file is absent and the OAM-0 device is the node manager.
  uint64_t pm_dev_attr = 0;
  switch (read_pm_dev_attr(drm_device_path, &pm_dev_attr)) {
    case PmDevAttrRead::kOk:
      if (!(pm_dev_attr & kPmDevAttrNodeManager)) {
        return AMDSMI_STATUS_NOT_SUPPORTED;
      }
      break;
    case PmDevAttrRead::kError:
      return AMDSMI_STATUS_FILE_ERROR;
    case PmDevAttrRead::kAbsent: {
      amdsmi_asic_info_t asic_info;
      r = amdsmi_get_gpu_asic_info(processor_handle, &asic_info);
      if (r != AMDSMI_STATUS_SUCCESS) {
        return r;
      }

      if (asic_info.oam_id != 0) {
        return AMDSMI_STATUS_NOT_SUPPORTED;
      }
      break;
    }
  }

  fs::path found_board;

  try {
    // Navigate to the board directory from the DRM device path
    fs::path board_dir = drm_device_path / "board";
    fs::path npm_status = amd::smi::resolve_npm_dir(board_dir) / "npm_status";

    // Check if board directory and npm_status exist
    if (fs::exists(board_dir) && fs::is_directory(board_dir) && fs::exists(npm_status)) {
      found_board = board_dir;
    }
  } catch (...) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  if (found_board.empty()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  // Store board path so node handle remains valid for library lifetime.
  // g_node_mu/g_node_registry/g_node_registered_pointers are file-scope (see
  // the anonymous namespace above amdsmi_get_node_handle()) so that
  // is_registered_node_handle() can validate a node_handle from any caller,
  // not just from within this function.
  std::string board_path = found_board.string();
  {
    std::lock_guard<std::mutex> lk(g_node_mu);
    auto it = g_node_registry.find(board_path);
    if (it == g_node_registry.end()) {
      auto ptr = std::make_unique<std::string>(board_path);
      amdsmi_node_handle h = reinterpret_cast<amdsmi_node_handle>(ptr.get());
      g_node_registry.emplace(board_path, std::move(ptr));
      g_node_registered_pointers.insert(h);
      *node_handle = h;
    } else {
      *node_handle = reinterpret_cast<amdsmi_node_handle>(it->second.get());
    }
  }

  return AMDSMI_STATUS_SUCCESS;
}

// Test-only wrapper: registers a raw, test-fabricated amdsmi_node_handle as
// valid in the same registry amdsmi_get_node_handle() populates, so that
// is_registered_node_handle() (consulted by amdsmi_get_npm_info() and
// amdsmi_set_npm_limit()) accepts it. Not declared in amdsmi.h -- internal
// use via amd_smi_test_internal.h only. See that header for why this exists:
// unit tests fabricate node_handle values directly (bypassing
// amdsmi_get_node_handle()'s oam_id == 0 gate, which the test environment
// cannot satisfy) and need a way to make that fabricated pointer pass the
// production registered-handle check without weakening the check itself.
// Guarded by BUILD_TESTS so this handle-forging escape hatch never ships in
// a production build (see amd_smi_test_internal.h and src/CMakeLists.txt).
#ifdef BUILD_TESTS
amdsmi_status_t amdsmi_test_register_node_handle(amdsmi_node_handle node_handle) {
  if (node_handle == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  std::lock_guard<std::mutex> lk(g_node_mu);
  g_node_registered_pointers.insert(node_handle);
  return AMDSMI_STATUS_SUCCESS;
}
#endif  // BUILD_TESTS

amdsmi_status_t amdsmi_get_processor_count_from_handles(amdsmi_processor_handle* processor_handles,
                                                        uint32_t* processor_count,
                                                        uint32_t* nr_cpusockets,
                                                        uint32_t* nr_cpucores, uint32_t* nr_gpus) {
  AMDSMI_CHECK_INIT();

  uint32_t count_cpusockets = 0;
  uint32_t count_cpucores = 0;
  uint32_t count_gpus = 0;
  amdsmi_processor_type_t processor_type;

  if (processor_count == nullptr || processor_handles == nullptr || nr_cpusockets == nullptr ||
      nr_cpucores == nullptr || nr_gpus == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  for (uint32_t i = 0; i < *processor_count; i++) {
    amdsmi_status_t r = amdsmi_get_processor_type(processor_handles[i], &processor_type);
    if (r != AMDSMI_STATUS_SUCCESS) return r;

    if (processor_type == AMDSMI_PROCESSOR_TYPE_AMD_CPU) {
      count_cpusockets++;
    } else if (processor_type == AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE) {
      count_cpucores++;
    } else if (processor_type == AMDSMI_PROCESSOR_TYPE_AMD_GPU) {
      count_gpus++;
    }
  }
  *nr_cpusockets = count_cpusockets;
  *nr_cpucores = count_cpucores;
  *nr_gpus = count_gpus;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_processor_handles_by_type(amdsmi_socket_handle socket_handle,
                                                     amdsmi_processor_type_t processor_type,
                                                     amdsmi_processor_handle* processor_handles,
                                                     uint32_t* processor_count) {
  AMDSMI_CHECK_INIT();
  if (processor_count == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Get the socket object via socket handle.
  amd::smi::AMDSmiSocket* socket = nullptr;
  amdsmi_status_t r =
      amd::smi::AMDSmiSystem::getInstance().handle_to_socket(socket_handle, &socket);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  std::vector<amd::smi::AMDSmiProcessor*>& processors = socket->get_processors(processor_type);
  uint32_t processor_size = static_cast<uint32_t>(processors.size());
  // Get the processor count only
  if (processor_handles == nullptr) {
    *processor_count = processor_size;
    return AMDSMI_STATUS_SUCCESS;
  }
  // If the processor_handles can hold all processors, return all of them.
  *processor_count = *processor_count >= processor_size ? processor_size : *processor_count;
  // Copy the processor handles
  for (uint32_t i = 0; i < *processor_count; i++) {
    processor_handles[i] = reinterpret_cast<amdsmi_processor_handle>(processors[i]);
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_processor_type(amdsmi_processor_handle processor_handle,
                                          amdsmi_processor_type_t* processor_type) {
  AMDSMI_CHECK_INIT();

  if (processor_type == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiProcessor* processor = nullptr;
  amdsmi_status_t r =
      amd::smi::AMDSmiSystem::getInstance().handle_to_processor(processor_handle, &processor);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  *processor_type = processor->get_processor_type();

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_device_bdf(amdsmi_processor_handle processor_handle,
                                          amdsmi_bdf_t* bdf) {
  AMDSMI_CHECK_INIT();

  if (bdf == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  // get bdf from sysfs file
  *bdf = gpu_device->get_bdf();

  return AMDSMI_STATUS_SUCCESS;
}

// The NIC's BDF, read without copying the AINICInfo (over 600 KB) that amdsmi_get_ainic_info()
// fills.
static amdsmi_status_t get_nic_bdf(amdsmi_processor_handle processor_handle, uint64_t* bdf) {
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *bdf = nic_device->bdf();
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_ainic_info(amdsmi_processor_handle processor_handle,
                                      amd::smi::AMDSmiAINICDevice::AINICInfo* info) {
  AMDSMI_CHECK_INIT();

  if (!info) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t r = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (r != AMDSMI_STATUS_SUCCESS || !nic_device) return r;

  nic_device->amd_query_nic_info(*info);
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_asic_info(amdsmi_processor_handle processor_handle,
                                         amdsmi_nic_asic_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *info = nic_device->asic();
  return AMDSMI_STATUS_SUCCESS;
}

// The device's type byte is cast to amdsmi_nic_type_t, so the values must match.
static_assert(static_cast<int>(SMI_NIC_KIND_UNKNOWN) == static_cast<int>(AMDSMI_NIC_TYPE_UNKNOWN));
static_assert(static_cast<int>(SMI_NIC_KIND_AINIC) == static_cast<int>(AMDSMI_NIC_TYPE_AINIC));
static_assert(static_cast<int>(SMI_NIC_KIND_UALOE) == static_cast<int>(AMDSMI_NIC_TYPE_UALOE));
static_assert(static_cast<int>(SMI_NIC_KIND_OTHER) == static_cast<int>(AMDSMI_NIC_TYPE_OTHER));

// The capability bitmask is copied across as it is.
static_assert(static_cast<uint32_t>(SMI_NIC_CAP_FWCTL) ==
              static_cast<uint32_t>(AMDSMI_NIC_CAP_FWCTL));
static_assert(static_cast<uint32_t>(SMI_NIC_CAP_NETDEV) ==
              static_cast<uint32_t>(AMDSMI_NIC_CAP_NETDEV));

amdsmi_status_t amdsmi_get_nic_type(amdsmi_processor_handle processor_handle,
                                    amdsmi_nic_type_t* type) {
  AMDSMI_CHECK_INIT();

  if (type == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *type = static_cast<amdsmi_nic_type_t>(nic_device->nic_type());
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_capability(amdsmi_processor_handle processor_handle,
                                          uint32_t* capability) {
  AMDSMI_CHECK_INIT();

  if (capability == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *capability = nic_device->capability();
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_bus_info(amdsmi_processor_handle processor_handle,
                                        amdsmi_nic_bus_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *info = nic_device->bus();
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_driver_info(amdsmi_processor_handle processor_handle,
                                           amdsmi_nic_driver_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *info = nic_device->driver();
  return AMDSMI_STATUS_SUCCESS;
}
amdsmi_status_t amdsmi_get_nic_numa_info(amdsmi_processor_handle processor_handle,
                                         amdsmi_nic_numa_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *info = nic_device->numa();
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_port_info(amdsmi_processor_handle processor_handle,
                                         amdsmi_nic_port_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *info = nic_device->port();
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_port_ifindex(amdsmi_processor_handle processor_handle,
                                            uint32_t port_index, uint32_t* ifindex) {
  AMDSMI_CHECK_INIT();
  if (ifindex == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  smi_nic_ctx_t ctx = amd::smi::AMDSmiSystem::getInstance().get_ainic_ctx();
  return amd::smi::ainic_to_amdsmi_status(
      smi_get_nic_port_ifindex(ctx, nic_device->bdf(), port_index, ifindex));
}

amdsmi_status_t amdsmi_get_nic_rdma_dev_info(amdsmi_processor_handle processor_handle,
                                             amdsmi_nic_rdma_devices_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  nic_device->get_rdma_dev(*info);
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_fw_info(amdsmi_processor_handle processor_handle,
                                       amdsmi_nic_fw_info_t* info) {
  AMDSMI_CHECK_INIT();
  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  uint64_t bdf = 0;
  amdsmi_status_t status = get_nic_bdf(processor_handle, &bdf);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  smi_nic_fw_info_t shim_fw = {};
  const smi_nic_status_t nic_status =
      smi_get_nic_fw_info(amd::smi::AMDSmiSystem::getInstance().get_ainic_ctx(), bdf, &shim_fw);
  if (nic_status != SMI_NIC_STATUS_SUCCESS) {
    return amd::smi::ainic_to_amdsmi_status(nic_status);
  }

  if (shim_fw.count > AMDSMI_MAX_NIC_FW) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | NIC reported " << shim_fw.count
       << " firmware entries, returning the first " << AMDSMI_MAX_NIC_FW;
    LOG_INFO(ss);
  }

  amd::smi::copy_nic_fw_info(shim_fw, info);
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_telemetry(amdsmi_processor_handle processor_handle,
                                         amdsmi_nic_telemetry_t* info) {
  AMDSMI_CHECK_INIT();
  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  uint64_t bdf = 0;
  amdsmi_status_t status = get_nic_bdf(processor_handle, &bdf);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  smi_nic_telemetry_t telemetry = {};
  const smi_nic_status_t nic_status =
      smi_get_nic_telemetry(amd::smi::AMDSmiSystem::getInstance().get_ainic_ctx(), bdf, &telemetry);
  if (nic_status != SMI_NIC_STATUS_SUCCESS) {
    return amd::smi::ainic_to_amdsmi_status(nic_status);
  }

  // The shim struct already carries the public-matching reserved values (per-width max) for
  // unexposed metrics, so a straight copy is correct; *info = {} zero-fills reserved[].
  *info = {};
  info->health.state = telemetry.health.state;
  info->health.error_count = telemetry.health.error_count;
  std::snprintf(info->health.reporter, sizeof(info->health.reporter), "%s",
                telemetry.health.reporter);
  info->port_split.splittable = telemetry.port_split.splittable;
  info->port_split.split_count = telemetry.port_split.split_count;
  return AMDSMI_STATUS_SUCCESS;
}

namespace {
namespace hw = amd::smi::nic::hwmon;

// The internal records carry the public enumerators' numeric values; a drift breaks the build.
static_assert(static_cast<uint32_t>(hw::Category_t::Temperature) ==
              static_cast<uint32_t>(AMDSMI_METRIC_CATEGORY_TEMPERATURE));
static_assert(static_cast<uint32_t>(hw::Category_t::Power) ==
              static_cast<uint32_t>(AMDSMI_METRIC_CATEGORY_POWER));
static_assert(static_cast<uint32_t>(hw::Category_t::Voltage) ==
              static_cast<uint32_t>(AMDSMI_METRIC_CATEGORY_VOLTAGE));
static_assert(static_cast<uint32_t>(hw::Unit_t::Bool) ==
              static_cast<uint32_t>(AMDSMI_METRIC_UNIT_BOOL));
static_assert(static_cast<uint32_t>(hw::Unit_t::MilliVolt) ==
              static_cast<uint32_t>(AMDSMI_METRIC_UNIT_MILLIVOLT));
static_assert(static_cast<uint32_t>(hw::Unit_t::MilliDegreeCelsius) ==
              static_cast<uint32_t>(AMDSMI_METRIC_UNIT_MILLIDEGREE_CELSIUS));
static_assert(static_cast<uint32_t>(hw::Unit_t::MicroWatt) ==
              static_cast<uint32_t>(AMDSMI_METRIC_UNIT_MICROWATT));
static_assert(static_cast<uint32_t>(hw::Attribute_t::Input) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_INPUT));
static_assert(static_cast<uint32_t>(hw::Attribute_t::Min) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_MIN));
static_assert(static_cast<uint32_t>(hw::Attribute_t::Max) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_MAX));
static_assert(static_cast<uint32_t>(hw::Attribute_t::LCrit) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_LCRIT));
static_assert(static_cast<uint32_t>(hw::Attribute_t::Crit) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_CRIT));
static_assert(static_cast<uint32_t>(hw::Attribute_t::Emergency) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_EMERGENCY));
static_assert(static_cast<uint32_t>(hw::Attribute_t::Shutdown) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_SHUTDOWN));
static_assert(static_cast<uint32_t>(hw::Attribute_t::Cap) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_CAP));
static_assert(static_cast<uint32_t>(hw::Attribute_t::AlarmMin) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_ALARM_MIN));
static_assert(static_cast<uint32_t>(hw::Attribute_t::AlarmMax) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_ALARM_MAX));
static_assert(static_cast<uint32_t>(hw::Attribute_t::AlarmLCrit) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_ALARM_LCRIT));
static_assert(static_cast<uint32_t>(hw::Attribute_t::AlarmCrit) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_ALARM_CRIT));
static_assert(static_cast<uint32_t>(hw::Attribute_t::AlarmEmergency) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_ALARM_EMERGENCY));
static_assert(static_cast<uint32_t>(hw::Attribute_t::AlarmShutdown) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_ALARM_SHUTDOWN));
static_assert(static_cast<uint32_t>(hw::Attribute_t::AlarmCap) ==
              static_cast<uint32_t>(AMDSMI_NIC_SENSOR_NAME_ALARM_CAP));
}  // namespace

amdsmi_status_t amdsmi_get_nic_hwmon_sensors(amdsmi_processor_handle processor_handle,
                                             uint32_t* num_sensors, amdsmi_nic_sensor_t* sensors) {
  AMDSMI_CHECK_INIT();
  if (num_sensors == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  uint64_t bdf = 0;
  amdsmi_status_t status = get_nic_bdf(processor_handle, &bdf);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  const auto records = std::make_unique<smi_nic_sensor_info_t>();
  const smi_nic_status_t nic_status = smi_get_nic_hwmon_sensors(
      amd::smi::AMDSmiSystem::getInstance().get_ainic_ctx(), bdf, records.get());
  if (nic_status != SMI_NIC_STATUS_SUCCESS) {
    return amd::smi::ainic_to_amdsmi_status(nic_status);
  }

  return amd::smi::copy_nic_sensors(*records, num_sensors, sensors);
}

amdsmi_status_t amdsmi_get_nic_device_bdf(amdsmi_processor_handle processor_handle,
                                          amdsmi_bdf_t* bdf) {
  AMDSMI_CHECK_INIT();

  if (bdf == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  uint64_t bdf_int = 0;
  amdsmi_status_t status = get_nic_bdf(processor_handle, &bdf_int);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  bdf->as_uint = bdf_int;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_nic_port_statistics(amdsmi_processor_handle processor_handle,
                                               uint32_t port_index, uint32_t* num_stats,
                                               amdsmi_nic_stat_t* stats) {
  AMDSMI_CHECK_INIT();
  if (num_stats == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  uint64_t bdf = 0;
  amdsmi_status_t status = get_nic_bdf(processor_handle, &bdf);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  smi_nic_ctx_t ctx = amd::smi::AMDSmiSystem::getInstance().get_ainic_ctx();
  const uint64_t device = bdf;

  return amd::smi::get_nic_stats(
      [&](uint32_t* available) {
        return amd::smi::ainic_to_amdsmi_status(
            smi_get_nic_port_statistics_count(ctx, device, port_index, available));
      },
      [&](smi_nic_stat_info_t* info) {
        return amd::smi::ainic_to_amdsmi_status(
            smi_get_nic_port_statistics_list(ctx, device, port_index, info));
      },
      num_stats, stats);
}

static amdsmi_status_t get_nic_vendor_statistics(amdsmi_processor_handle processor_handle,
                                                 uint32_t port_index,
                                                 smi_nic_stat_scope_t nic_scope,
                                                 uint32_t* num_stats, amdsmi_nic_stat_t* stats) {
  AMDSMI_CHECK_INIT();
  if (num_stats == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  smi_nic_ctx_t ctx = amd::smi::AMDSmiSystem::getInstance().get_ainic_ctx();
  const uint64_t device = nic_device->bdf();

  return amd::smi::get_nic_stats(
      [&](uint32_t* available) {
        return amd::smi::ainic_to_amdsmi_status(smi_get_nic_vendor_statistics_count_with_scope(
            ctx, device, port_index, nic_scope, available));
      },
      [&](smi_nic_stat_info_t* info) {
        return amd::smi::ainic_to_amdsmi_status(smi_get_nic_vendor_statistics_list_with_scope(
            ctx, device, port_index, nic_scope, info));
      },
      num_stats, stats);
}

amdsmi_status_t amdsmi_get_nic_vendor_statistics(amdsmi_processor_handle processor_handle,
                                                 uint32_t port_index, uint32_t* num_stats,
                                                 amdsmi_nic_stat_t* stats) {
  return get_nic_vendor_statistics(processor_handle, port_index, SMI_NIC_STAT_SCOPE_DEFAULT,
                                   num_stats, stats);
}

amdsmi_status_t amdsmi_get_nic_vendor_statistics_with_scope(
    amdsmi_processor_handle processor_handle, uint32_t port_index, uint32_t* num_stats,
    amdsmi_nic_stat_t* stats, amdsmi_nic_stat_scope_t scope) {
  AMDSMI_CHECK_INIT();
  smi_nic_stat_scope_t nic_scope = SMI_NIC_STAT_SCOPE_DEFAULT;
  if (!amd::smi::was_nic_stat_scope_resolved(scope, &nic_scope)) {
    return AMDSMI_STATUS_INVAL;
  }
  return get_nic_vendor_statistics(processor_handle, port_index, nic_scope, num_stats, stats);
}

amdsmi_status_t amdsmi_get_nic_rdma_port_statistics(amdsmi_processor_handle processor_handle,
                                                    uint32_t rdma_port_index, uint32_t* num_stats,
                                                    amdsmi_nic_stat_t* stats) {
  AMDSMI_CHECK_INIT();
  if (num_stats == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiAINICDevice* nic_device = nullptr;
  amdsmi_status_t status = get_ainic_device_from_handle(processor_handle, &nic_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  // No RDMA device and an index past the last RDMA port both keep the status this
  // function has always returned.
  amd::smi::RdmaPortRef_t ref = {};
  if (!amd::smi::was_rdma_port_resolved(nic_device->rdma_dev_without_mtu(), nic_device->port(),
                                        rdma_port_index, &ref)) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | No RDMA port at index " << rdma_port_index;
    LOG_ERROR(ss);
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  smi_nic_ctx_t ctx = amd::smi::AMDSmiSystem::getInstance().get_ainic_ctx();
  const uint64_t device = nic_device->bdf();

  return amd::smi::get_nic_stats(
      [&](uint32_t* available) {
        return amd::smi::ainic_to_amdsmi_status(smi_get_nic_rdma_port_statistics_count(
            ctx, device, ref.port_index, ref.ib_index, ref.rdma_port_index, available));
      },
      [&](smi_nic_stat_info_t* info) {
        return amd::smi::ainic_to_amdsmi_status(smi_get_nic_rdma_port_statistics_list(
            ctx, device, ref.port_index, ref.ib_index, ref.rdma_port_index, info));
      },
      num_stats, stats);
}

amdsmi_status_t amdsmi_get_gpu_device_uuid(amdsmi_processor_handle processor_handle,
                                           unsigned int* uuid_length, char* uuid) {
  AMDSMI_CHECK_INIT();

  if (uuid_length == nullptr || uuid == nullptr || *uuid_length < AMDSMI_GPU_UUID_SIZE) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  if (auto* b = gpu_device->backend()) return b->GetUuid(uuid_length, uuid);
#endif

  uint64_t device_uuid = 0;
  uint16_t device_id = std::numeric_limits<uint16_t>::max();
  uint8_t partition_idx = 0xff;
  amdsmi_status_t status;
  std::ostringstream ss;

  status = rsmi_wrapper(rsmi_dev_id_get, processor_handle, 0, &device_id);
  if (status != AMDSMI_STATUS_SUCCESS) {
    ss << __PRETTY_FUNCTION__
       << " | rsmi_dev_id_get(): " << smi_amdgpu_get_status_string(status, false);
    LOG_INFO(ss);
    device_id = std::numeric_limits<uint16_t>::max();
  }
  ss << __PRETTY_FUNCTION__ << " | device_id (dec): " << device_id << "\n"
     << "; device_id (hex): 0x" << std::hex << device_id << std::dec << "\n"
     << "; rsmi_dev_id_get() status: " << smi_amdgpu_get_status_string(status, false) << "\n";

  // Get partition index from KFD info for unique UUID generation
  amdsmi_kfd_info_t kfd_info = {};
  amdsmi_status_t kfd_status = amdsmi_get_gpu_kfd_info(processor_handle, &kfd_info);
  if (kfd_status == AMDSMI_STATUS_SUCCESS && kfd_info.current_partition_id != 0xFFFFFFFF) {
    partition_idx = static_cast<uint8_t>(kfd_info.current_partition_id);
  }

  status = rsmi_wrapper(rsmi_dev_unique_id_get, processor_handle, 0, &device_uuid);
  if (status != AMDSMI_STATUS_SUCCESS) {
    LOG_INFO(ss);
    return status;
  }
  ss << "; device_uuid (dec): " << device_uuid << "\n"
     << "; device_uuid (hex): 0x" << std::hex << device_uuid << std::dec << "\n"
     << "; rsmi_dev_unique_id_get() status: " << smi_amdgpu_get_status_string(status, false)
     << "\n";

  /* generate UUID with partition index */
  status = amdsmi_uuid_gen(uuid, device_uuid, device_id, partition_idx);
  ss << "; uuid: " << uuid << "\n"
     << "; partition_idx: " << static_cast<int>(partition_idx) << "\n"
     << "; amdsmi_uuid_gen() status: " << smi_amdgpu_get_status_string(status, false) << "\n";
  LOG_INFO(ss);
  return status;
}

#ifdef BUILD_CUID
namespace {

// A CUID library failure in amd-smi's vocabulary. The distinction that has to
// survive the mapping is "this caller may not know" against "this node cannot
// answer": they ask different things of an operator.
constexpr amdsmi_status_t cuid_status_to_amdsmi(amdcuid_status_t status) {
  switch (status) {
    case AMDCUID_STATUS_SUCCESS:
      return AMDSMI_STATUS_SUCCESS;
    case AMDCUID_STATUS_FILE_NOT_FOUND:
      return AMDSMI_STATUS_FILE_NOT_FOUND;
    case AMDCUID_STATUS_DEVICE_NOT_FOUND:
      return AMDSMI_STATUS_NOT_FOUND;
    case AMDCUID_STATUS_PERMISSION_DENIED:
      return AMDSMI_STATUS_NO_PERM;
    case AMDCUID_STATUS_INVALID_ARGUMENT:
      return AMDSMI_STATUS_INVAL;
    case AMDCUID_STATUS_UNSUPPORTED:
    // No serial, or no machine-id to key a temporary CUID with: this component
    // has no CUID, which is what amdsmi_get_cuid_components() also concludes.
    case AMDCUID_STATUS_HW_FINGERPRINT_NOT_FOUND:
      return AMDSMI_STATUS_NOT_SUPPORTED;
    case AMDCUID_STATUS_INSUFFICIENT_SIZE:
      return AMDSMI_STATUS_INSUFFICIENT_SIZE;
    case AMDCUID_STATUS_FILE_ERROR:
      return AMDSMI_STATUS_FILE_ERROR;
    case AMDCUID_STATUS_INVALID_FORMAT:
      return AMDSMI_STATUS_UNEXPECTED_DATA;
    default:
      return AMDSMI_STATUS_API_FAILED;
  }
}
// Sysfs mount point for the driver-published CUID attributes.
//
// Relocating this root lets any unprivileged user forge AMDSMI_CUID_SOURCE_DRIVER,
// so the environment override exists only in a build configured with
// AMDSMI_CUID_TEST_SYSFS_OVERRIDE. A release build reads /sys.
// AMDSMI_TTM_SYSFS_NAME is not a precedent for relocating this one: it
// relocates a data read, not a provenance verdict.
std::string cuid_sysfs_root() {
#ifdef AMDSMI_CUID_TEST_SYSFS_OVERRIDE
  // getenv races only against setenv, which this library never calls.
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* override_env = std::getenv("AMDSMI_CUID_SYSFS_ROOT");
  if (override_env != nullptr && override_env[0] != '\0') {
    return override_env;
  }
#endif
  return "/sys";
}

// The handle's render node under /sys/class/drm, below `root`. Empty when the
// handle has none.
std::string cuid_render_node(amdsmi_processor_handle processor_handle, const std::string& root) {
  amdsmi_enumeration_info_t enumeration_info = {};
  if (amdsmi_get_gpu_enumeration_info(processor_handle, &enumeration_info) !=
      AMDSMI_STATUS_SUCCESS) {
    return "";
  }
  return root + "/class/drm/renderD" + std::to_string(enumeration_info.drm_render);
}

// The partition node amdgpu publishes for this handle, <render device>/xcp,
// which it does only in a mode with two or more partitions. Empty otherwise.
std::string cuid_partition_node(amdsmi_processor_handle processor_handle) {
  const std::string render = cuid_render_node(processor_handle, cuid_sysfs_root());
  if (render.empty()) {
    return "";
  }
  const std::string node = render + "/device/xcp";
  // cuid_unit_id is world-readable, so its presence is what says the kernel
  // publishes here.
  if (access((node + "/cuid_unit_id").c_str(), F_OK) != 0) {
    return "";
  }
  return node;
}

// A GPU amd-smi has a handle for but the library cannot name has no CUID: it
// is not a bad handle. Under WSL there is neither a render node nor a PCI
// function in sysfs for the library to find.
constexpr amdsmi_status_t cuid_lookup_status(amdcuid_status_t status) {
  return status == AMDCUID_STATUS_DEVICE_NOT_FOUND ? AMDSMI_STATUS_NOT_SUPPORTED
                                                   : cuid_status_to_amdsmi(status);
}

static_assert(cuid_lookup_status(AMDCUID_STATUS_DEVICE_NOT_FOUND) == AMDSMI_STATUS_NOT_SUPPORTED,
              "a valid processor absent from the CUID inventory is unsupported");

// Resolve a processor handle to its CUID handle, which is the component's
// derived CUID. A partition node amdgpu publishes names the partition, and
// its answer stands. Otherwise the library resolves the render node: to a
// partition where KFD shows the GPU split, else to the whole GPU. A handle
// without a render node is named by its BDF.
amdsmi_status_t cuid_handle_for(amdsmi_processor_handle processor_handle,
                                amdcuid_id_t& handle_out) {
  const std::string partition_node = cuid_partition_node(processor_handle);
  if (!partition_node.empty()) {
    return cuid_lookup_status(amdcuid_get_handle_by_dev_path(partition_node.c_str(),
                                                             AMDCUID_DEVICE_TYPE_GPU, &handle_out));
  }
  const std::string render = cuid_render_node(processor_handle, "/sys");
  if (!render.empty() && access(render.c_str(), F_OK) == 0) {
    return cuid_lookup_status(
        amdcuid_get_handle_by_dev_path(render.c_str(), AMDCUID_DEVICE_TYPE_GPU, &handle_out));
  }
  amdsmi_bdf_t bdf = {};
  const amdsmi_status_t smi_status = amdsmi_get_gpu_device_bdf(processor_handle, &bdf);
  if (smi_status != AMDSMI_STATUS_SUCCESS) {
    return smi_status;
  }
  const std::string bdf_str = stringify_bdf(bdf);
  return cuid_lookup_status(
      amdcuid_get_handle_by_bdf(bdf_str.c_str(), AMDCUID_DEVICE_TYPE_GPU, &handle_out));
}

// The BDF amd-smi gives each GPU component it has a handle for, keyed by the
// library's device path for that component. The library gives a partition no BDF, since
// its parent's names the whole GPU; amd-smi's own, as `amd-smi list` shows it,
// carries the partition index in the function number.
std::map<std::string, std::string> cuid_partition_bdfs() {
  std::map<std::string, std::string> bdfs;
  uint32_t socket_count = 0;
  if (amdsmi_get_socket_handles(&socket_count, nullptr) != AMDSMI_STATUS_SUCCESS) {
    return bdfs;
  }
  std::vector<amdsmi_socket_handle> sockets(socket_count);
  if (amdsmi_get_socket_handles(&socket_count, sockets.data()) != AMDSMI_STATUS_SUCCESS) {
    return bdfs;
  }
  for (auto socket : sockets) {
    uint32_t processor_count = 0;
    if (amdsmi_get_processor_handles(socket, &processor_count, nullptr) != AMDSMI_STATUS_SUCCESS) {
      continue;
    }
    std::vector<amdsmi_processor_handle> processors(processor_count);
    if (amdsmi_get_processor_handles(socket, &processor_count, processors.data()) !=
        AMDSMI_STATUS_SUCCESS) {
      continue;
    }
    for (auto processor : processors) {
      processor_type_t type = AMDSMI_PROCESSOR_TYPE_UNKNOWN;
      amdsmi_bdf_t bdf = {};
      if (amdsmi_get_processor_type(processor, &type) != AMDSMI_STATUS_SUCCESS ||
          type != AMDSMI_PROCESSOR_TYPE_AMD_GPU ||
          amdsmi_get_gpu_device_bdf(processor, &bdf) != AMDSMI_STATUS_SUCCESS) {
        continue;
      }
      amdcuid_id_t handle = {};
      char path[sizeof(amdsmi_cuid_component_t::device_path)] = {};
      uint32_t length = sizeof(path);
      if (cuid_handle_for(processor, handle) == AMDSMI_STATUS_SUCCESS &&
          amdcuid_query_device_property(handle, AMDCUID_QUERY_DEVICE_PATH, path, &length) ==
              AMDCUID_STATUS_SUCCESS) {
        path[sizeof(path) - 1] = '\0';
        bdfs[path] = stringify_bdf(bdf);
      }
    }
  }
  return bdfs;
}

// Which stage of the staged lookup produced the value just returned, as
// recorded by the library. amdcuid_source_t and amdsmi_cuid_source_t share
// values, so the mapping is a cast.
amdsmi_cuid_source_t cuid_source_for(const amdcuid_id_t& handle) {
  amdcuid_source_t source = AMDCUID_SOURCE_UNKNOWN;
  uint32_t length = sizeof(source);
  if (amdcuid_query_device_property(handle, AMDCUID_QUERY_SOURCE, &source, &length) !=
      AMDCUID_STATUS_SUCCESS) {
    return AMDSMI_CUID_SOURCE_UNKNOWN;
  }
  return static_cast<amdsmi_cuid_source_t>(source);
}

void copy_cuid_string(const amdcuid_id_t& id, char* out, size_t out_size) {
  const char* str = amdcuid_id_to_string(id);
  if (!str) {
    out[0] = '\0';
    return;
  }
  snprintf(out, out_size, "%s", str);
}

void clear_cuid_info(amdsmi_cuid_info_t* info) {
  memset(info, 0, sizeof(*info));
  info->component_type = AMDSMI_CUID_COMPONENT_UNKNOWN;
  info->source = AMDSMI_CUID_SOURCE_UNKNOWN;
}

// Everything but the source. On failure info is cleared.
amdsmi_status_t fill_cuid_info(const amdcuid_id_t& handle, amdsmi_cuid_info_t* info) {
  clear_cuid_info(info);

  // The handle is the derived CUID.
  copy_cuid_string(handle, info->derived, sizeof(info->derived));

  // A temporary CUID has no primary, for any caller; a permanent one is
  // root-only because its payload embeds the raw serial number. If a primary
  // is available, copy it; otherwise leave the primary field empty.
  amdcuid_id_t primary = {};
  uint32_t length = sizeof(primary);
  const amdcuid_status_t primary_status =
      amdcuid_query_device_property(handle, AMDCUID_QUERY_PRIMARY_CUID, &primary, &length);
  if (primary_status == AMDCUID_STATUS_SUCCESS) {
    copy_cuid_string(primary, info->primary, sizeof(info->primary));
  }

  // The type is answered by the handle's own device class rather than by any
  // privileged read, so a failure here means the handle died between calls.
  // UNKNOWN is already set, and that is what such a handle should report.
  amdcuid_device_type_t device_type = AMDCUID_DEVICE_TYPE_NONE;
  length = sizeof(device_type);
  if (amdcuid_query_device_property(handle, AMDCUID_QUERY_DEVICE_TYPE, &device_type, &length) ==
      AMDCUID_STATUS_SUCCESS) {
    info->component_type = static_cast<amdsmi_cuid_component_type_t>(device_type);
  }

  // The auxiliary flag has no "unknown" encoding, so keeping the zero on a
  // failed query would present an unestablished value as permanent. Fail with
  // the reason instead: an absent primary can say so with an empty string,
  // this cannot.
  bool temporary = false;
  length = sizeof(temporary);
  const amdcuid_status_t auxiliary_status =
      amdcuid_query_device_property(handle, AMDCUID_QUERY_TEMPORARY_CUID, &temporary, &length);
  if (auxiliary_status != AMDCUID_STATUS_SUCCESS) {
    clear_cuid_info(info);
    return cuid_status_to_amdsmi(auxiliary_status);
  }

  // A permanent CUID was keyed from its primary or published beside it, so a
  // caller allowed to read the primary and not getting it has hit a fault. A
  // temporary CUID may have no primary behind it at all.
  if (primary_status != AMDCUID_STATUS_SUCCESS &&
      primary_status != AMDCUID_STATUS_PERMISSION_DENIED && !temporary) {
    clear_cuid_info(info);
    return cuid_status_to_amdsmi(primary_status);
  }
  info->auxiliary = temporary ? 1 : 0;
  return AMDSMI_STATUS_SUCCESS;
}

void query_cuid_string(const amdcuid_id_t& handle, amdcuid_query_t query, char* out,
                       size_t out_size) {
  uint32_t length = static_cast<uint32_t>(out_size);
  if (amdcuid_query_device_property(handle, query, out, &length) != AMDCUID_STATUS_SUCCESS) {
    out[0] = '\0';
  }
  out[out_size - 1] = '\0';
}

amdsmi_status_t fill_cuid_component(const amdcuid_id_t& handle,
                                    const std::map<std::string, std::string>& partition_bdfs,
                                    amdsmi_cuid_component_t* component) {
  memset(component, 0, sizeof(*component));
  const amdsmi_status_t status = fill_cuid_info(handle, &component->info);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  component->info.source = cuid_source_for(handle);
  query_cuid_string(handle, AMDCUID_QUERY_BDF, component->bdf, sizeof(component->bdf));
  query_cuid_string(handle, AMDCUID_QUERY_DEVICE_PATH, component->device_path,
                    sizeof(component->device_path));
  const auto partition = partition_bdfs.find(component->device_path);
  if (component->bdf[0] == '\0' && partition != partition_bdfs.end()) {
    snprintf(component->bdf, sizeof(component->bdf), "%s", partition->second.c_str());
  }
  uint16_t vendor_id = 0;
  uint32_t length = sizeof(vendor_id);
  if (amdcuid_query_device_property(handle, AMDCUID_QUERY_VENDOR_ID, &vendor_id, &length) ==
      AMDCUID_STATUS_SUCCESS) {
    component->vendor_id = vendor_id;
  }
  return AMDSMI_STATUS_SUCCESS;
}

}  // namespace
#endif  // BUILD_CUID

// The CUID entry points below are defined unconditionally and gate only
// their bodies on BUILD_CUID: the exported symbol set must not depend on
// whether libamdcuid was found, or a build without it would drop symbols from
// the ABI and turn a consumer's unconditional call into a link error.
amdsmi_status_t amdsmi_get_gpu_cuid_info(amdsmi_processor_handle processor_handle,
                                         amdsmi_cuid_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  memset(info, 0, sizeof(*info));
  info->component_type = AMDSMI_CUID_COMPONENT_UNKNOWN;
  info->source = AMDSMI_CUID_SOURCE_UNKNOWN;

#ifdef BUILD_CUID
  amdcuid_id_t handle = {};
  const amdsmi_status_t lookup = cuid_handle_for(processor_handle, handle);
  if (lookup != AMDSMI_STATUS_SUCCESS) {
    return lookup;
  }

  const amdsmi_status_t status = fill_cuid_info(handle, info);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  info->source = cuid_source_for(handle);
  return AMDSMI_STATUS_SUCCESS;
#else
  (void)processor_handle;
  return AMDSMI_STATUS_NOT_SUPPORTED;
#endif
}

amdsmi_status_t amdsmi_get_cuid_components(uint32_t* count, amdsmi_cuid_component_t* components) {
  AMDSMI_CHECK_INIT();

  if (count == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef BUILD_CUID
  std::vector<amdcuid_id_t> handles;
  amdcuid_status_t cuid_status = AMDCUID_STATUS_INSUFFICIENT_SIZE;
  uint32_t total = 0;
  while (cuid_status == AMDCUID_STATUS_INSUFFICIENT_SIZE) {
    handles.resize(total);
    cuid_status = amdcuid_get_all_handles(handles.data(), &total);
  }
  // No component at all, or none with an identity (no GPU and no
  // machine-id): an empty inventory, not a failure.
  if (cuid_status == AMDCUID_STATUS_UNSUPPORTED || cuid_status == AMDCUID_STATUS_DEVICE_NOT_FOUND ||
      cuid_status == AMDCUID_STATUS_HW_FINGERPRINT_NOT_FOUND) {
    total = 0;
  } else if (cuid_status != AMDCUID_STATUS_SUCCESS) {
    return cuid_status_to_amdsmi(cuid_status);
  }
  handles.resize(total);

  const auto partition_bdfs = cuid_partition_bdfs();
  std::vector<amdsmi_cuid_component_t> found(total);
  for (uint32_t i = 0; i < total; ++i) {
    const amdsmi_status_t status = fill_cuid_component(handles[i], partition_bdfs, &found[i]);
    if (status != AMDSMI_STATUS_SUCCESS) {
      return status;
    }
  }
  std::sort(found.begin(), found.end(),
            [](const amdsmi_cuid_component_t& a, const amdsmi_cuid_component_t& b) {
              if (a.info.component_type != b.info.component_type) {
                return a.info.component_type < b.info.component_type;
              }
              const int bdf = strcmp(a.bdf, b.bdf);
              return bdf != 0 ? bdf < 0 : strcmp(a.device_path, b.device_path) < 0;
            });

  const uint32_t capacity = components == nullptr ? 0 : *count;
  const uint32_t written = std::min(capacity, total);
  if (written > 0) {
    memcpy(components, found.data(), written * sizeof(found[0]));
  }
  *count = total;
  return (components != nullptr && capacity < total) ? AMDSMI_STATUS_INSUFFICIENT_SIZE
                                                     : AMDSMI_STATUS_SUCCESS;
#else
  (void)components;
  *count = 0;
  return AMDSMI_STATUS_NOT_SUPPORTED;
#endif
}

amdsmi_status_t amdsmi_get_gpu_device_cuid(amdsmi_processor_handle processor_handle,
                                           unsigned int* cuid_length, char* cuid) {
  AMDSMI_CHECK_INIT();

  if (cuid_length == nullptr || cuid == nullptr || *cuid_length < AMDSMI_GPU_CUID_SIZE) {
    return AMDSMI_STATUS_INVAL;
  }

  // One lookup path: two paths to one value is how the two CUID producers came
  // to disagree.
  amdsmi_cuid_info_t info = {};
  const amdsmi_status_t status = amdsmi_get_gpu_cuid_info(processor_handle, &info);
  if (status != AMDSMI_STATUS_SUCCESS) {
    *cuid_length = 0;
    return status;
  }

  const size_t len = strlen(info.derived);
  if (len == 0) {
    *cuid_length = 0;
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
  if (len >= *cuid_length) {
    *cuid_length = static_cast<unsigned int>(len);
    return AMDSMI_STATUS_INSUFFICIENT_SIZE;
  }
  snprintf(cuid, *cuid_length, "%s", info.derived);
  *cuid_length = static_cast<unsigned int>(len);
  return AMDSMI_STATUS_SUCCESS;
}

// Add a static cache for KFD nodes with initialization flag
static std::once_flag kfd_nodes_initialized;
static std::map<uint64_t, std::shared_ptr<amd::smi::KFDNode>> cached_nodes;
static uint32_t cached_smallest_node_id = std::numeric_limits<uint32_t>::max();

amdsmi_status_t amdsmi_get_gpu_enumeration_info(amdsmi_processor_handle processor_handle,
                                                amdsmi_enumeration_info_t* info) {
  // Ensure library initialization
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_status_t status;
  std::ostringstream ss;

  // Retrieve GPU device from the processor handle
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  // Retrieve DRM Card ID
  info->drm_card = gpu_device->get_card_id();

  // Retrieve DRM Render ID
  info->drm_render = gpu_device->get_drm_render_minor();

  // Retrieve HIP ID (difference from the smallest node ID) and HSA ID
  // Initialize KFD nodes once
  std::call_once(kfd_nodes_initialized, []() {
    if (amd::smi::DiscoverKFDNodes(&cached_nodes) == 0) {
      for (const auto& node_pair : cached_nodes) {
        uint32_t node_id = 0;
        if (node_pair.second->get_node_id(&node_id) == 0) {
          cached_smallest_node_id = std::min(cached_smallest_node_id, node_id);
        }
      }
    }
  });

  // Default to 0xffffffff as not supported
  info->hsa_id = std::numeric_limits<uint32_t>::max();
  info->hip_id = std::numeric_limits<uint32_t>::max();
  amdsmi_kfd_info_t kfd_info;
  status = amdsmi_get_gpu_kfd_info(processor_handle, &kfd_info);
  if (status == AMDSMI_STATUS_SUCCESS) {
    info->hsa_id = kfd_info.node_id;
    info->hip_id = kfd_info.node_id - cached_smallest_node_id;
  }

  // Retrieve HIP UUID
  std::ostringstream ss_uuid;
  uint64_t device_uuid = 0;
  std::string hip_uuid_str;
  status = rsmi_wrapper(rsmi_dev_unique_id_get, processor_handle, 0, &device_uuid);
  ss_uuid << "GPU-" << std::hex << std::setw(16) << std::setfill('0') << device_uuid;
  hip_uuid_str = ss_uuid.str();
  smi_clear_char_and_reinitialize(info->hip_uuid, AMDSMI_MAX_STRING_LENGTH, hip_uuid_str);

  ss << "; device_uuid (dec): " << device_uuid << "\n"
     << "; device_uuid (hex): 0x" << std::hex << std::setw(16) << std::setfill('0') << device_uuid
     << std::dec << "\n"
     << "; rsmi_dev_unique_id_get() status: " << smi_amdgpu_get_status_string(status, false)
     << "\n";
  LOG_INFO(ss);

  // Initialize OAM ID to default/unknown value
  info->oam_id = std::numeric_limits<uint32_t>::max();

  // Retrieve OAM ID (XGMI Physical ID)
  auto tmp_oam_id = uint16_t(0);
  const amdsmi_status_t oam_status =
      rsmi_wrapper(rsmi_dev_xgmi_physical_id_get, processor_handle, 0, &(tmp_oam_id));

  std::ostringstream oam_ss;
  if (oam_status != AMDSMI_STATUS_SUCCESS) {
    oam_ss << "oam_id retrieval failed with status: "
           << smi_amdgpu_get_status_string(oam_status, false);
  } else if (tmp_oam_id == std::numeric_limits<uint16_t>::max()) {
    oam_ss << "oam_id not supported/N/A";
  } else {
    info->oam_id = tmp_oam_id;
    oam_ss << "oam_id retrieved successfully: " << info->oam_id;
  }
  LOG_DEBUG(oam_ss);

  // Retrieve Physical Accelerator ID (UALoE)
  info->physical_acc_id = std::numeric_limits<uint32_t>::max();
#ifdef ENABLE_WSL_BACKEND
  // get_mutex() indexes into the Linux RSMI device list, which WSL devices
  // are never registered in; skip rather than lock a null mutex.
  if (!gpu_device->backend())
#endif
  {
    SMIGPUDEVICE_MUTEX(gpu_device->get_mutex())
    get_physical_acc_id_from_ualoe(gpu_device, &(info->physical_acc_id));
  }

  apply_physical_acc_id_oam_fallback(gpu_device->device_has_ualink(), info->oam_id,
                                     &(info->physical_acc_id));

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_board_info(amdsmi_processor_handle processor_handle,
                                          amdsmi_board_info_t* board_info) {
  AMDSMI_CHECK_INIT();

  if (board_info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_status_t status;
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  if (auto* b = gpu_device->backend()) return b->GetBoardInfo(board_info);
#endif
  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex())

  status = smi_amdgpu_get_board_info(gpu_device, board_info);
  if (board_info->product_serial[0] == '\0') {
    status =
        rsmi_wrapper(rsmi_dev_serial_number_get, processor_handle, 0U, board_info->product_serial,
                     static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));
    if (status != AMDSMI_STATUS_SUCCESS) {
      memset(board_info->product_serial, 0,
             AMDSMI_MAX_STRING_LENGTH * sizeof(board_info->product_serial[0]));
    }
  }
  if (board_info->product_name[0] == '\0') {
    status = rsmi_wrapper(rsmi_dev_name_get, processor_handle, 0, board_info->product_name,
                          static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));
    // Check if the value is in hex format
    if (status == AMDSMI_STATUS_SUCCESS) {
      if (board_info->product_name[0] == '0' && board_info->product_name[1] == 'x') {
        memset(board_info->product_name, 0,
               AMDSMI_MAX_STRING_LENGTH * sizeof(board_info->product_name[0]));
      }
    }
    if (status != AMDSMI_STATUS_SUCCESS) {
      memset(board_info->product_name, 0,
             AMDSMI_MAX_STRING_LENGTH * sizeof(board_info->product_name[0]));
    }
  }

  std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << "[Before rocm smi correction] "
     << "Returning status = AMDSMI_STATUS_SUCCESS"
     << "\n; info->model_number: |" << board_info->model_number << "|"
     << "\n; info->product_serial: |" << board_info->product_serial << "|"
     << "\n; info->fru_id: |" << board_info->fru_id << "|"
     << "\n; info->manufacturer_name: |" << board_info->manufacturer_name << "|"
     << "\n; info->product_name: |" << board_info->product_name << "|";
  LOG_INFO(ss);

  if (board_info->product_serial[0] == '\0') {
    status =
        rsmi_wrapper(rsmi_dev_serial_number_get, processor_handle, 0U, board_info->product_serial,
                     static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));
    if (status != AMDSMI_STATUS_SUCCESS) {
      memset(board_info->product_serial, 0,
             AMDSMI_MAX_STRING_LENGTH * sizeof(board_info->product_serial[0]));
    }
    ss << __PRETTY_FUNCTION__ << " | [rsmi_correction] board_info->product_serial= |"
       << board_info->product_serial << "|";
    LOG_INFO(ss);
  }

  if (board_info->product_name[0] == '\0') {
    status = rsmi_wrapper(rsmi_dev_name_get, processor_handle, 0U, board_info->product_name,
                          static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));
    // Check if the value is in hex format
    if (status == AMDSMI_STATUS_SUCCESS) {
      if (board_info->product_name[0] == '0' && board_info->product_name[1] == 'x') {
        memset(board_info->product_name, 0,
               AMDSMI_MAX_STRING_LENGTH * sizeof(board_info->product_name[0]));
      }
    }
    if (status != AMDSMI_STATUS_SUCCESS) {
      memset(board_info->product_name, 0,
             AMDSMI_MAX_STRING_LENGTH * sizeof(board_info->product_name[0]));
    }
    ss << __PRETTY_FUNCTION__ << " | [rsmi_correction] board_info->product_name= |"
       << board_info->product_name << "|";
    LOG_INFO(ss);
  }

  if (board_info->manufacturer_name[0] == '\0') {
    status =
        rsmi_wrapper(rsmi_dev_vendor_name_get, processor_handle, 0U, board_info->manufacturer_name,
                     static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));
    if (status != AMDSMI_STATUS_SUCCESS) {
      memset(board_info->manufacturer_name, 0,
             AMDSMI_MAX_STRING_LENGTH * sizeof(board_info->manufacturer_name[0]));
    }
    ss << __PRETTY_FUNCTION__ << " | [rsmi_correction] board_info->manufacturer_name= |"
       << board_info->manufacturer_name << "|";
    LOG_INFO(ss);
  }

  ss << __PRETTY_FUNCTION__ << " | [After rocm smi correction] "
     << "Returning status = AMDSMI_STATUS_SUCCESS"
     << "\n; info->model_number: |" << board_info->model_number << "|"
     << "\n; info->product_serial: |" << board_info->product_serial << "|"
     << "\n; info->fru_id: |" << board_info->fru_id << "|"
     << "\n; info->manufacturer_name: |" << board_info->manufacturer_name << "|"
     << "\n; info->product_name: |" << board_info->product_name << "|";
  LOG_INFO(ss);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_cache_info(amdsmi_processor_handle processor_handle,
                                          amdsmi_gpu_cache_info_t* info) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetGpuCacheInfo(info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  rsmi_gpu_cache_info_t rsmi_info;
  status = rsmi_wrapper(rsmi_dev_cache_info_get, processor_handle, 0, &rsmi_info);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
// Sysfs cache type
#define HSA_CACHE_TYPE_DATA 0x00000001
#define HSA_CACHE_TYPE_INSTRUCTION 0x00000002
#define HSA_CACHE_TYPE_CPU 0x00000004
#define HSA_CACHE_TYPE_HSACU 0x00000008

  info->num_cache_types = rsmi_info.num_cache_types;
  for (unsigned int i = 0; i < rsmi_info.num_cache_types; i++) {
    // convert from sysfs type to CRAT type(HSA Cache Affinity type)
    info->cache[i].cache_properties = 0;
    if (rsmi_info.cache[i].flags & HSA_CACHE_TYPE_DATA)
      info->cache[i].cache_properties |= AMDSMI_CACHE_PROPERTY_DATA_CACHE;
    if (rsmi_info.cache[i].flags & HSA_CACHE_TYPE_INSTRUCTION)
      info->cache[i].cache_properties |= AMDSMI_CACHE_PROPERTY_INST_CACHE;
    if (rsmi_info.cache[i].flags & HSA_CACHE_TYPE_CPU)
      info->cache[i].cache_properties |= AMDSMI_CACHE_PROPERTY_CPU_CACHE;
    if (rsmi_info.cache[i].flags & HSA_CACHE_TYPE_HSACU)
      info->cache[i].cache_properties |= AMDSMI_CACHE_PROPERTY_SIMD_CACHE;

    info->cache[i].cache_size = rsmi_info.cache[i].cache_size_kb;
    info->cache[i].cache_level = rsmi_info.cache[i].cache_level;
    info->cache[i].max_num_cu_shared = rsmi_info.cache[i].max_num_cu_shared;
    info->cache[i].num_cache_instance = rsmi_info.cache[i].num_cache_instance;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_temp_metric(amdsmi_processor_handle processor_handle,
                                       amdsmi_temperature_type_t sensor_type,
                                       amdsmi_temperature_metric_t metric, int64_t* temperature) {
  AMDSMI_CHECK_INIT();

#ifdef ENABLE_WSL_BACKEND
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  if (auto* b = gpu_device->backend()) return b->GetTempMetric(sensor_type, metric, temperature);
#endif

  if (temperature == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // PLX comes from gpu_metrics. The unit tests cover the helper; this
  // delegation is covered by TempRead on an APU, where the sensor is absent.
  if (sensor_type == AMDSMI_TEMPERATURE_TYPE_PLX) {
    amdsmi_gpu_metrics_t metric_info;
    auto r_status = amdsmi_get_gpu_metrics_info(processor_handle, &metric_info);
    if (r_status != AMDSMI_STATUS_SUCCESS) return r_status;
    return smi_amdgpu_plx_temp_from_metrics(metric_info, temperature);
  }
  amdsmi_status_t amdsmi_status = rsmi_wrapper(
      rsmi_dev_temp_metric_get, processor_handle, 0, static_cast<uint32_t>(sensor_type),
      static_cast<rsmi_temperature_metric_t>(metric), temperature);
  *temperature /= 1000;
  return amdsmi_status;
}

// amdsmi_get_npm_info() memcpy's rsmi_npm_info_t directly into
// amdsmi_npm_info_t; keep their shared fields byte-compatible so that copy
// stays correct if either struct changes.
static_assert(sizeof(amdsmi_npm_info_t) == sizeof(rsmi_npm_info_t),
              "amdsmi_npm_info_t and rsmi_npm_info_t must stay the same size");
static_assert(offsetof(amdsmi_npm_info_t, status) == offsetof(rsmi_npm_info_t, status),
              "status offset mismatch between amdsmi_npm_info_t and rsmi_npm_info_t");
static_assert(offsetof(amdsmi_npm_info_t, limit) == offsetof(rsmi_npm_info_t, limit),
              "limit offset mismatch between amdsmi_npm_info_t and rsmi_npm_info_t");
static_assert(offsetof(amdsmi_npm_info_t, ubb_power_threshold) ==
                  offsetof(rsmi_npm_info_t, ubb_power_threshold),
              "ubb_power_threshold offset mismatch between amdsmi_npm_info_t and rsmi_npm_info_t");
static_assert(offsetof(amdsmi_npm_info_t, max_node_power_limit) ==
                  offsetof(rsmi_npm_info_t, max_node_power_limit),
              "max_node_power_limit offset mismatch between amdsmi_npm_info_t and rsmi_npm_info_t");
static_assert(offsetof(amdsmi_npm_info_t, current_node_power) ==
                  offsetof(rsmi_npm_info_t, current_node_power),
              "current_node_power offset mismatch between amdsmi_npm_info_t and rsmi_npm_info_t");

// amdsmi_npm_balancing_mode_t and rsmi_npm_balancing_mode_t are static_cast
// between each other; keep their enumerator values identical so that cast
// stays correct if either enum changes.
static_assert(
    static_cast<int>(AMDSMI_NPM_BALANCING_MODE_INVALID) ==
        static_cast<int>(RSMI_NPM_BALANCING_MODE_INVALID),
    "AMDSMI_NPM_BALANCING_MODE_INVALID value mismatch with RSMI_NPM_BALANCING_MODE_INVALID");
static_assert(static_cast<int>(AMDSMI_NPM_BALANCING_MODE_POWER_BALANCING) ==
                  static_cast<int>(RSMI_NPM_BALANCING_MODE_POWER_BALANCING),
              "AMDSMI_NPM_BALANCING_MODE_POWER_BALANCING value mismatch with "
              "RSMI_NPM_BALANCING_MODE_POWER_BALANCING");
static_assert(static_cast<int>(AMDSMI_NPM_BALANCING_MODE_FREQUENCY_BALANCING) ==
                  static_cast<int>(RSMI_NPM_BALANCING_MODE_FREQUENCY_BALANCING),
              "AMDSMI_NPM_BALANCING_MODE_FREQUENCY_BALANCING value mismatch with "
              "RSMI_NPM_BALANCING_MODE_FREQUENCY_BALANCING");
static_assert(static_cast<int>(AMDSMI_NPM_BALANCING_MODE_MAX) ==
                  static_cast<int>(RSMI_NPM_BALANCING_MODE_MAX),
              "AMDSMI_NPM_BALANCING_MODE_MAX value mismatch with RSMI_NPM_BALANCING_MODE_MAX");

amdsmi_status_t amdsmi_get_npm_info(amdsmi_node_handle node_handle, amdsmi_npm_info_t* npm_info) {
  AMDSMI_CHECK_INIT();

  if (node_handle == nullptr || npm_info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Reject any node_handle this library did not itself hand out (via
  // amdsmi_get_node_handle(), or a test-registered stand-in -- see
  // is_registered_node_handle()) *before* the cast/dereference below: an
  // unprivileged caller could otherwise pass an arbitrary non-null value and
  // have it dereferenced as a std::string* here, ahead of any privilege
  // check further down the call chain.
  // Behavior change: previously any non-null node_handle was dereferenced
  // here; a caller-supplied garbage handle now fails with
  // AMDSMI_STATUS_INVAL instead of crashing.
  if (!is_registered_node_handle(node_handle)) {
    return AMDSMI_STATUS_INVAL;
  }

  // Verify board path from node_handle
  auto board_path_str = reinterpret_cast<std::string*>(node_handle);
  if (board_path_str == nullptr || board_path_str->empty()) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  rsmi_npm_info_t rsmi_npm_info;
  rsmi_status_t rstatus =
      rsmi_dev_npm_info_get(0, reinterpret_cast<uintptr_t>(node_handle), &rsmi_npm_info);
  amdsmi_status_t amdsmi_status = amd::smi::rsmi_to_amdsmi_status(rstatus);
  if (amdsmi_status != AMDSMI_STATUS_SUCCESS) {
    return amdsmi_status;
  }

  if (sizeof(amdsmi_npm_info_t) != sizeof(rsmi_npm_info_t)) {
    return AMDSMI_STATUS_UNEXPECTED_SIZE;
  }
  std::memcpy(npm_info, &rsmi_npm_info, sizeof(amdsmi_npm_info_t));

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_npm_balancing_mode(amdsmi_node_handle node_handle,
                                              amdsmi_npm_balancing_mode_t* mode) {
  AMDSMI_CHECK_INIT();

  if (node_handle == nullptr || mode == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Reject any node_handle this library did not itself hand out (via
  // amdsmi_get_node_handle(), or a test-registered stand-in -- see
  // is_registered_node_handle()) *before* the cast/dereference below: an
  // unprivileged caller could otherwise pass an arbitrary non-null value and
  // have it dereferenced as a std::string* here.
  if (!is_registered_node_handle(node_handle)) {
    return AMDSMI_STATUS_INVAL;
  }

  auto board_path_str = reinterpret_cast<std::string*>(node_handle);
  if (board_path_str == nullptr || board_path_str->empty()) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  rsmi_npm_balancing_mode_t rsmi_mode;
  rsmi_status_t rstatus =
      rsmi_dev_npm_balancing_mode_get(0, reinterpret_cast<uintptr_t>(node_handle), &rsmi_mode);
  amdsmi_status_t amdsmi_status = amd::smi::rsmi_to_amdsmi_status(rstatus);
  if (amdsmi_status != AMDSMI_STATUS_SUCCESS) {
    return amdsmi_status;
  }

  *mode = static_cast<amdsmi_npm_balancing_mode_t>(rsmi_mode);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_npm_balancing_mode(amdsmi_node_handle node_handle,
                                              amdsmi_npm_balancing_mode_t mode) {
  AMDSMI_CHECK_INIT();

  if (node_handle == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Reject any node_handle this library did not itself hand out (via
  // amdsmi_get_node_handle(), or a test-registered stand-in -- see
  // is_registered_node_handle()) *before* the cast/dereference below: an
  // unprivileged caller could otherwise pass an arbitrary non-null value and
  // have it dereferenced as a std::string* here.
  if (!is_registered_node_handle(node_handle)) {
    return AMDSMI_STATUS_INVAL;
  }

  auto board_path_str = reinterpret_cast<std::string*>(node_handle);
  if (board_path_str == nullptr || board_path_str->empty()) {
    return AMDSMI_STATUS_INVAL;
  }

  if (mode != AMDSMI_NPM_BALANCING_MODE_POWER_BALANCING &&
      mode != AMDSMI_NPM_BALANCING_MODE_FREQUENCY_BALANCING) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  rsmi_status_t rstatus = rsmi_dev_npm_balancing_mode_set(
      0, reinterpret_cast<uintptr_t>(node_handle), static_cast<rsmi_npm_balancing_mode_t>(mode));
  return amd::smi::rsmi_to_amdsmi_status(rstatus);
}

amdsmi_status_t amdsmi_set_npm_limit(amdsmi_node_handle node_handle, uint64_t limit) {
  AMDSMI_CHECK_INIT();

  if (node_handle == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Reject any node_handle this library did not itself hand out (via
  // amdsmi_get_node_handle(), or a test-registered stand-in -- see
  // is_registered_node_handle()) *before* the cast/dereference below: an
  // unprivileged caller could otherwise pass an arbitrary non-null value and
  // have it dereferenced as a std::string* here, ahead of the
  // REQUIRE_ROOT_ACCESS privilege check that only exists one layer down in
  // rsmi_dev_npm_limit_set().
  if (!is_registered_node_handle(node_handle)) {
    return AMDSMI_STATUS_INVAL;
  }

  // Verify board path from node_handle
  auto board_path_str = reinterpret_cast<std::string*>(node_handle);
  if (board_path_str == nullptr || board_path_str->empty()) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  rsmi_status_t rstatus =
      rsmi_dev_npm_limit_set(0, reinterpret_cast<uintptr_t>(node_handle), limit);
  return amd::smi::rsmi_to_amdsmi_status(rstatus);
}

amdsmi_status_t amdsmi_get_npm_supported_balancing_modes(amdsmi_node_handle node_handle,
                                                         amdsmi_bit_field_t* supported_modes) {
  AMDSMI_CHECK_INIT();

  if (node_handle == nullptr || supported_modes == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Reject any node_handle this library did not itself hand out (via
  // amdsmi_get_node_handle(), or a test-registered stand-in -- see
  // is_registered_node_handle()) *before* the cast/dereference below: an
  // unprivileged caller could otherwise pass an arbitrary non-null value and
  // have it dereferenced as a std::string* here.
  if (!is_registered_node_handle(node_handle)) {
    return AMDSMI_STATUS_INVAL;
  }

  auto board_path_str = reinterpret_cast<std::string*>(node_handle);
  if (board_path_str == nullptr || board_path_str->empty()) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  uint64_t bitmask = 0;
  rsmi_status_t rstatus = rsmi_dev_npm_supported_balancing_modes_get(
      0, reinterpret_cast<uintptr_t>(node_handle), &bitmask);
  amdsmi_status_t amdsmi_status = amd::smi::rsmi_to_amdsmi_status(rstatus);
  if (amdsmi_status != AMDSMI_STATUS_SUCCESS) {
    return amdsmi_status;
  }

  *supported_modes = static_cast<amdsmi_bit_field_t>(bitmask);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_ampp_profiles(amdsmi_processor_handle processor_handle,
                                         char version[AMDSMI_MAX_STRING_LENGTH],
                                         uint32_t* num_profiles, amdsmi_ampp_profile_t* profiles) {
  AMDSMI_CHECK_INIT();

  if (num_profiles == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  static_assert(AMDSMI_MAX_STRING_LENGTH == RSMI_AMPP_MAX_STRING_LENGTH,
                "AMDSMI and RSMI AMPP string lengths must match");
  static_assert(sizeof(amdsmi_ampp_profile_t) == sizeof(rsmi_ampp_profile_t),
                "AMDSMI and RSMI AMPP profile structs must match");
  static_assert(offsetof(amdsmi_ampp_profile_t, name) == offsetof(rsmi_ampp_profile_t, name),
                "AMDSMI and RSMI AMPP profile name offsets must match");
  static_assert(offsetof(amdsmi_ampp_profile_t, index) == offsetof(rsmi_ampp_profile_t, index),
                "AMDSMI and RSMI AMPP profile index offsets must match");
  static_assert(
      offsetof(amdsmi_ampp_profile_t, is_active) == offsetof(rsmi_ampp_profile_t, is_active),
      "AMDSMI and RSMI AMPP profile active offsets must match");
  static_assert(
      offsetof(amdsmi_ampp_profile_t, is_writable) == offsetof(rsmi_ampp_profile_t, is_writable),
      "AMDSMI and RSMI AMPP profile writable offsets must match");
  static_assert(offsetof(amdsmi_ampp_profile_t, is_configured) ==
                    offsetof(rsmi_ampp_profile_t, is_configured),
                "AMDSMI and RSMI AMPP profile configured offsets must match");
  static_assert(
      offsetof(amdsmi_ampp_profile_t, reserved) == offsetof(rsmi_ampp_profile_t, reserved),
      "AMDSMI and RSMI AMPP profile reserved offsets must match");

  amdsmi_status_t amdsmi_status =
      rsmi_wrapper(rsmi_dev_ampp_profiles_get, processor_handle, 0, version, num_profiles,
                   reinterpret_cast<rsmi_ampp_profile_t*>(profiles));
  if (amdsmi_status != AMDSMI_STATUS_SUCCESS) {
    return amdsmi_status;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_ampp_fields(amdsmi_processor_handle processor_handle,
                                       const char* profile_name, uint32_t* num_fields,
                                       amdsmi_ampp_field_t* fields) {
  AMDSMI_CHECK_INIT();

  if (profile_name == nullptr || num_fields == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  static_assert(sizeof(amdsmi_ampp_field_t) == sizeof(rsmi_ampp_field_t),
                "AMDSMI and RSMI AMPP field structs must match");
  static_assert(offsetof(amdsmi_ampp_field_t, name) == offsetof(rsmi_ampp_field_t, name),
                "AMDSMI and RSMI AMPP field name offsets must match");
  static_assert(offsetof(amdsmi_ampp_field_t, unit) == offsetof(rsmi_ampp_field_t, unit),
                "AMDSMI and RSMI AMPP field unit offsets must match");
  static_assert(offsetof(amdsmi_ampp_field_t, value) == offsetof(rsmi_ampp_field_t, value),
                "AMDSMI and RSMI AMPP field value offsets must match");
  static_assert(offsetof(amdsmi_ampp_field_t, limit_min) == offsetof(rsmi_ampp_field_t, limit_min),
                "AMDSMI and RSMI AMPP field minimum offsets must match");
  static_assert(offsetof(amdsmi_ampp_field_t, limit_max) == offsetof(rsmi_ampp_field_t, limit_max),
                "AMDSMI and RSMI AMPP field maximum offsets must match");
  static_assert(
      offsetof(amdsmi_ampp_field_t, has_limits) == offsetof(rsmi_ampp_field_t, has_limits),
      "AMDSMI and RSMI AMPP field limit flag offsets must match");
  static_assert(offsetof(amdsmi_ampp_field_t, reserved) == offsetof(rsmi_ampp_field_t, reserved),
                "AMDSMI and RSMI AMPP field reserved offsets must match");

  amdsmi_status_t amdsmi_status =
      rsmi_wrapper(rsmi_dev_ampp_fields_get, processor_handle, 0, profile_name, num_fields,
                   reinterpret_cast<rsmi_ampp_field_t*>(fields));
  if (amdsmi_status != AMDSMI_STATUS_SUCCESS) {
    return amdsmi_status;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_activate_ampp_profile(amdsmi_processor_handle processor_handle,
                                             const char* profile_name) {
  AMDSMI_CHECK_INIT();

  if (profile_name == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  return rsmi_wrapper(rsmi_dev_ampp_profile_activate, processor_handle, 0, profile_name);
}

amdsmi_status_t amdsmi_configure_ampp_profile(amdsmi_processor_handle processor_handle,
                                              const char* profile_name,
                                              const amdsmi_ampp_field_t* fields,
                                              uint32_t num_fields) {
  AMDSMI_CHECK_INIT();

  if (profile_name == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  static_assert(sizeof(amdsmi_ampp_field_t) == sizeof(rsmi_ampp_field_t),
                "amdsmi_ampp_field_t and rsmi_ampp_field_t must remain layout-compatible");

  return rsmi_wrapper(rsmi_dev_ampp_profile_configure, processor_handle, 0, profile_name,
                      reinterpret_cast<const rsmi_ampp_field_t*>(fields), num_fields);
}

amdsmi_status_t amdsmi_get_gpu_vram_usage(amdsmi_processor_handle processor_handle,
                                          amdsmi_vram_usage_t* vram_info) {
  AMDSMI_CHECK_INIT();

  if (vram_info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiProcessor* device = nullptr;
  amdsmi_status_t ret =
      amd::smi::AMDSmiSystem::getInstance().handle_to_processor(processor_handle, &device);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    return ret;
  }

  if (device->get_processor_type() != AMDSMI_PROCESSOR_TYPE_AMD_GPU) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) {
    return r;
  }
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) {
    uint64_t used = 0, total = 0;
    r = gpu_device->backend()->GetMemoryUsage(AMDSMI_MEM_TYPE_VRAM, &used);
    if (r != AMDSMI_STATUS_SUCCESS) return r;
    r = gpu_device->backend()->GetMemoryTotal(AMDSMI_MEM_TYPE_VRAM, &total);
    if (r != AMDSMI_STATUS_SUCCESS) return r;
    vram_info->vram_used = static_cast<uint32_t>(used / (1024 * 1024));
    vram_info->vram_total = static_cast<uint32_t>(total / (1024 * 1024));
    return AMDSMI_STATUS_SUCCESS;
  }
#endif

  std::ostringstream ss;

  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex());
  std::string render_name = gpu_device->get_gpu_path();
  if (render_name.empty() || !gpu_device->has_libdrm()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  std::string path = "/dev/dri/" + render_name;
  ScopedFD drm_fd(path.c_str(), O_RDWR | O_CLOEXEC);
  if (!drm_fd.valid()) {
    ss << __PRETTY_FUNCTION__ << " | Failed to open " << path << ": " << strerror(errno)
       << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_FILE_ERROR, false);
    LOG_ERROR(ss);
    return AMDSMI_STATUS_FILE_ERROR;
  }

  amd::smi::AMDSmiLibraryLoader libdrm;
  amdsmi_status_t status = libdrm.load(amd::smi::libdrm_amdgpu_sonames());
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load libdrm_amdgpu"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  ss << __PRETTY_FUNCTION__ << " | about to load drmCommandWrite symbol";
  LOG_INFO(ss);

  // extern int drmCommandWrite(int fd, unsigned long drmCommandIndex,
  //                            void *data, unsigned long size);
  typedef int (*drmCommandWrite_t)(int fd, unsigned long drmCommandIndex, void* data,
                                   unsigned long size);
  drmCommandWrite_t drmCommandWrite = nullptr;

  // load symbol from libdrm
  status =
      libdrm.load_symbol(reinterpret_cast<drmCommandWrite_t*>(&drmCommandWrite), "drmCommandWrite");
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load drmCommandWrite symbol"
       << " | Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }
  ss << __PRETTY_FUNCTION__ << " | drmCommandWrite symbol loaded successfully";
  LOG_INFO(ss);

  uint64_t total = 0;
  r = rsmi_wrapper(rsmi_dev_memory_total_get, processor_handle, 0, RSMI_MEM_TYPE_VRAM, &total);
  if (r == AMDSMI_STATUS_SUCCESS) {
    vram_info->vram_total = static_cast<uint32_t>(total / (1024 * 1024));
  }

  uint64_t vram_used = 0;
  struct drm_amdgpu_info request = {};
  memset(&request, 0, sizeof(request));
  request.return_pointer = reinterpret_cast<unsigned long long>(&vram_used);
  request.return_size = sizeof(vram_used);
  request.query = AMDGPU_INFO_VRAM_USAGE;
  auto drm_write =
      drmCommandWrite(drm_fd, DRM_AMDGPU_INFO, &request, sizeof(struct drm_amdgpu_info));
  if (drm_write != 0) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__
       << " | Issue - drm_write failed, drm_write (AMDGPU_INFO_VRAM_USAGE): " << std::dec
       << drm_write << "\n"
       << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_DRM_ERROR, false);
    LOG_ERROR(ss);
    return AMDSMI_STATUS_DRM_ERROR;
  }

  vram_info->vram_used = static_cast<uint32_t>(vram_used / (1024 * 1024));
  libdrm.unload();
  ss << __PRETTY_FUNCTION__ << " | vram_info->vram_total (MB): " << std::dec
     << vram_info->vram_total << "\n"
     << " | vram_info->vram_used (MB): " << std::dec << vram_info->vram_used << "\n"
     << " | Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_SUCCESS, false);
  LOG_INFO(ss);
  return AMDSMI_STATUS_SUCCESS;
}

static void system_wait(int milli_seconds) {
  std::ostringstream ss;
  auto start = std::chrono::high_resolution_clock::now();
  // 1 ms = 1000 us
  int waitTime = milli_seconds * 1000;

  ss << __PRETTY_FUNCTION__ << " | "
     << "** Waiting for " << std::dec << waitTime << " us (" << waitTime / 1000 << " seconds) **";
  LOG_DEBUG(ss);
  usleep(static_cast<unsigned int>(waitTime));
  auto stop = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
  ss << __PRETTY_FUNCTION__ << " | "
     << "** Waiting took " << duration.count() / 1000 << " milli-seconds **";
  LOG_DEBUG(ss);
}

amdsmi_status_t amdsmi_get_violation_status(amdsmi_processor_handle processor_handle,
                                            amdsmi_violation_status_t* violation_status) {
  AMDSMI_CHECK_INIT();

  std::ostringstream ss;
  if (violation_status == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // 1 sec = 1000 ms = 1000000 us
  // 0.1 sec = 100 ms = 100000 us
  constexpr uint64_t kFASTEST_POLL_TIME_MS = 100;  // fastest SMU FW sample time is 100 ms

  violation_status->reference_timestamp = std::numeric_limits<uint64_t>::max();
  violation_status->violation_timestamp = std::numeric_limits<uint64_t>::max();

  violation_status->acc_counter = std::numeric_limits<uint64_t>::max();
  violation_status->acc_prochot_thrm = std::numeric_limits<uint64_t>::max();
  violation_status->acc_ppt_pwr = std::numeric_limits<uint64_t>::max();
  violation_status->acc_socket_thrm = std::numeric_limits<uint64_t>::max();
  violation_status->acc_vr_thrm = std::numeric_limits<uint64_t>::max();
  violation_status->acc_hbm_thrm = std::numeric_limits<uint64_t>::max();
  violation_status->acc_gfx_clk_below_host_limit = std::numeric_limits<uint64_t>::max();

  violation_status->per_prochot_thrm = std::numeric_limits<uint64_t>::max();
  violation_status->per_ppt_pwr = std::numeric_limits<uint64_t>::max();
  violation_status->per_socket_thrm = std::numeric_limits<uint64_t>::max();
  violation_status->per_vr_thrm = std::numeric_limits<uint64_t>::max();
  violation_status->per_hbm_thrm = std::numeric_limits<uint64_t>::max();
  violation_status->per_gfx_clk_below_host_limit = std::numeric_limits<uint64_t>::max();

  violation_status->active_prochot_thrm = std::numeric_limits<uint8_t>::max();
  violation_status->active_ppt_pwr = std::numeric_limits<uint8_t>::max();
  violation_status->active_socket_thrm = std::numeric_limits<uint8_t>::max();
  violation_status->active_vr_thrm = std::numeric_limits<uint8_t>::max();
  violation_status->active_hbm_thrm = std::numeric_limits<uint8_t>::max();
  violation_status->active_gfx_clk_below_host_limit = std::numeric_limits<uint8_t>::max();

  fill_2d_array(violation_status->acc_gfx_clk_below_host_limit_pwr,
                std::numeric_limits<uint64_t>::max());
  fill_2d_array(violation_status->acc_gfx_clk_below_host_limit_thm,
                std::numeric_limits<uint64_t>::max());
  fill_2d_array(violation_status->acc_low_utilization, std::numeric_limits<uint64_t>::max());
  fill_2d_array(violation_status->acc_gfx_clk_below_host_limit_total,
                std::numeric_limits<uint64_t>::max());

  fill_2d_array(violation_status->per_gfx_clk_below_host_limit_pwr,
                std::numeric_limits<uint64_t>::max());
  fill_2d_array(violation_status->per_gfx_clk_below_host_limit_thm,
                std::numeric_limits<uint64_t>::max());
  fill_2d_array(violation_status->per_low_utilization, std::numeric_limits<uint64_t>::max());
  fill_2d_array(violation_status->per_gfx_clk_below_host_limit_total,
                std::numeric_limits<uint64_t>::max());

  fill_2d_array(violation_status->active_gfx_clk_below_host_limit_pwr,
                std::numeric_limits<uint8_t>::max());
  fill_2d_array(violation_status->active_gfx_clk_below_host_limit_thm,
                std::numeric_limits<uint8_t>::max());
  fill_2d_array(violation_status->active_low_utilization, std::numeric_limits<uint8_t>::max());
  fill_2d_array(violation_status->active_gfx_clk_below_host_limit_total,
                std::numeric_limits<uint8_t>::max());

  const auto p1 = std::chrono::system_clock::now();
  auto current_time =
      std::chrono::duration_cast<std::chrono::microseconds>(p1.time_since_epoch()).count();
  violation_status->reference_timestamp = static_cast<uint64_t>(current_time);

  amd::smi::AMDSmiProcessor* device = nullptr;
  amdsmi_status_t ret =
      amd::smi::AMDSmiSystem::getInstance().handle_to_processor(processor_handle, &device);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    return ret;
  }

  if (device->get_processor_type() != AMDSMI_PROCESSOR_TYPE_AMD_GPU) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) {
    return r;
  }

  // default to 0xffffffff as not supported
  uint32_t partition_id = std::numeric_limits<uint32_t>::max();
  auto tmp_partition_id = uint32_t(0);
  amdsmi_status_t status =
      rsmi_wrapper(rsmi_dev_partition_id_get, processor_handle, 0, &(tmp_partition_id));
  // Do not return early if this value fails
  // continue to try getting all info
  if (status == AMDSMI_STATUS_SUCCESS) {
    partition_id = tmp_partition_id;
  }

  amdsmi_gpu_metrics_t metric_info_a = {};
  status = amdsmi_get_gpu_metrics_info(processor_handle, &metric_info_a);
  if (status != AMDSMI_STATUS_SUCCESS) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | amdsmi_get_gpu_metrics_info failed with status = "
       << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  // Note: Both XCP and partition_id will default to 0, if gpu_metrics file is not present.
  //       This is why we can check elements in kFIRST_ELEMENT == 0 for both XCP and partition_id.
  const uint32_t kFIRST_ELEMENT = 0;

  // Check if violation status is supported:
  // If all of these values are "undefined" then the feature is not supported on the ASIC
  if (metric_info_a.accumulation_counter == std::numeric_limits<uint64_t>::max() &&
      metric_info_a.prochot_residency_acc == std::numeric_limits<uint64_t>::max() &&
      metric_info_a.ppt_residency_acc == std::numeric_limits<uint64_t>::max() &&
      metric_info_a.socket_thm_residency_acc == std::numeric_limits<uint64_t>::max() &&
      metric_info_a.vr_thm_residency_acc == std::numeric_limits<uint64_t>::max() &&
      metric_info_a.hbm_thm_residency_acc == std::numeric_limits<uint64_t>::max() &&
      metric_info_a.xcp_stats[kFIRST_ELEMENT].gfx_below_host_limit_acc[kFIRST_ELEMENT] ==
          std::numeric_limits<uint64_t>::max() &&
      metric_info_a.xcp_stats[kFIRST_ELEMENT].gfx_below_host_limit_ppt_acc[kFIRST_ELEMENT] ==
          std::numeric_limits<uint64_t>::max() &&
      metric_info_a.xcp_stats[kFIRST_ELEMENT].gfx_below_host_limit_thm_acc[kFIRST_ELEMENT] ==
          std::numeric_limits<uint64_t>::max() &&
      metric_info_a.xcp_stats[kFIRST_ELEMENT].gfx_low_utilization_acc[kFIRST_ELEMENT] ==
          std::numeric_limits<uint64_t>::max() &&
      metric_info_a.xcp_stats[kFIRST_ELEMENT].gfx_below_host_limit_total_acc[kFIRST_ELEMENT] ==
          std::numeric_limits<uint64_t>::max()) {
    ss << __PRETTY_FUNCTION__ << " | ASIC does not support throttle violations!, "
       << "returning AMDSMI_STATUS_NOT_SUPPORTED";
    LOG_INFO(ss);
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  // wait 100ms before reading again
  system_wait(static_cast<int>(kFASTEST_POLL_TIME_MS));

  amdsmi_gpu_metrics_t metric_info_b = {};
  status = amdsmi_get_gpu_metrics_info(processor_handle, &metric_info_b);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  // Insert current accumulator counters into struct
  violation_status->violation_timestamp = metric_info_b.firmware_timestamp;
  violation_status->acc_counter = metric_info_b.accumulation_counter;
  violation_status->acc_prochot_thrm = metric_info_b.prochot_residency_acc;
  violation_status->acc_ppt_pwr = metric_info_b.ppt_residency_acc;
  violation_status->acc_socket_thrm = metric_info_b.socket_thm_residency_acc;
  violation_status->acc_vr_thrm = metric_info_b.vr_thm_residency_acc;
  violation_status->acc_hbm_thrm = metric_info_b.hbm_thm_residency_acc;
  violation_status->acc_gfx_clk_below_host_limit  // deprecated
      = metric_info_b.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT];

  // Copy XCP accumulators into 2D array
  auto copy_xcp_metric = [](const auto& src, auto& dst, auto member_ptr) {
    for (size_t i = 0; i < AMDSMI_MAX_NUM_XCP; ++i) {
      std::copy(std::begin(src[i].*member_ptr), std::end(src[i].*member_ptr), dst[i]);
    }
  };
  copy_xcp_metric(metric_info_b.xcp_stats, violation_status->acc_gfx_clk_below_host_limit_pwr,
                  &amdsmi_gpu_xcp_metrics_t::gfx_below_host_limit_ppt_acc);
  copy_xcp_metric(metric_info_b.xcp_stats, violation_status->acc_gfx_clk_below_host_limit_thm,
                  &amdsmi_gpu_xcp_metrics_t::gfx_below_host_limit_thm_acc);
  copy_xcp_metric(metric_info_b.xcp_stats, violation_status->acc_low_utilization,
                  &amdsmi_gpu_xcp_metrics_t::gfx_low_utilization_acc);
  copy_xcp_metric(metric_info_b.xcp_stats, violation_status->acc_gfx_clk_below_host_limit_total,
                  &amdsmi_gpu_xcp_metrics_t::gfx_below_host_limit_total_acc);

  ss << __PRETTY_FUNCTION__ << " | "
     << "[gpu_metrics A] metric_info_a.accumulation_counter: " << std::dec
     << metric_info_a.accumulation_counter << "\n"
     << "; metric_info_a.prochot_residency_acc: " << std::dec << metric_info_a.prochot_residency_acc
     << "\n"
     << "; metric_info_a.ppt_residency_acc (pviol): " << std::dec << metric_info_a.ppt_residency_acc
     << "\n"
     << "; metric_info_a.socket_thm_residency_acc (tviol): " << std::dec
     << metric_info_a.socket_thm_residency_acc << "\n"
     << "; metric_info_a.vr_thm_residency_acc: " << std::dec << metric_info_a.vr_thm_residency_acc
     << "\n"
     << "; metric_info_a.hbm_thm_residency_acc: " << std::dec << metric_info_a.hbm_thm_residency_acc
     << "\n"
     << "; metric_info_a.xcp_stats[" << partition_id << "].gfx_below_host_limit_acc["
     << kFIRST_ELEMENT << "]: " << std::dec  // deprecated
     << metric_info_a.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT] << "\n"
     << " [gpu_metrics B] metric_info_b.accumulation_counter: " << std::dec
     << metric_info_b.accumulation_counter << "\n"
     << "; metric_info_b.prochot_residency_acc: " << std::dec << metric_info_b.prochot_residency_acc
     << "\n"
     << "; metric_info_b.ppt_residency_acc (pviol): " << std::dec << metric_info_b.ppt_residency_acc
     << "\n"
     << "; metric_info_b.socket_thm_residency_acc (tviol): " << std::dec
     << metric_info_b.socket_thm_residency_acc << "\n"
     << "; metric_info_b.vr_thm_residency_acc: " << std::dec << metric_info_b.vr_thm_residency_acc
     << "\n"
     << "; metric_info_b.hbm_thm_residency_acc: " << std::dec << metric_info_b.hbm_thm_residency_acc
     << "\n"
     << "; metric_info_b.xcp_stats[" << partition_id << "].gfx_below_host_limit_acc["
     << kFIRST_ELEMENT << "]: " << std::dec  // deprecated
     << metric_info_b.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT] << "\n";
  LOG_DEBUG(ss);

  if ((metric_info_b.prochot_residency_acc != std::numeric_limits<uint64_t>::max() ||
       metric_info_a.prochot_residency_acc != std::numeric_limits<uint64_t>::max()) &&
      (metric_info_b.prochot_residency_acc >= metric_info_a.prochot_residency_acc) &&
      ((metric_info_b.accumulation_counter - metric_info_a.accumulation_counter) > 0)) {
    violation_status->per_prochot_thrm =
        (((metric_info_b.prochot_residency_acc - metric_info_a.prochot_residency_acc) * 100) /
         (metric_info_b.accumulation_counter - metric_info_a.accumulation_counter));

    if (violation_status->per_prochot_thrm > 0) {
      violation_status->active_prochot_thrm = 1;
    } else {
      violation_status->active_prochot_thrm = 0;
    }
    ss << __PRETTY_FUNCTION__ << " | "
       << "ENTERED prochot_residency_acc | per_prochot_thrm: " << std::dec
       << violation_status->per_prochot_thrm << "%; active_prochot_thrm = " << std::dec
       << violation_status->active_prochot_thrm << "\n";
    LOG_DEBUG(ss);
  }
  if ((metric_info_b.ppt_residency_acc != std::numeric_limits<uint64_t>::max() ||
       metric_info_a.ppt_residency_acc != std::numeric_limits<uint64_t>::max()) &&
      (metric_info_b.ppt_residency_acc >= metric_info_a.ppt_residency_acc) &&
      ((metric_info_b.accumulation_counter - metric_info_a.accumulation_counter) > 0)) {
    violation_status->per_ppt_pwr =
        (((metric_info_b.ppt_residency_acc - metric_info_a.ppt_residency_acc) * 100) /
         (metric_info_b.accumulation_counter - metric_info_a.accumulation_counter));

    if (violation_status->per_ppt_pwr > 0) {
      violation_status->active_ppt_pwr = 1;
    } else {
      violation_status->active_ppt_pwr = 0;
    }
    ss << __PRETTY_FUNCTION__ << " | "
       << "ENTERED ppt_residency_acc | per_ppt_pwr: " << std::dec << violation_status->per_ppt_pwr
       << "%; active_ppt_pwr = " << std::dec << violation_status->active_ppt_pwr << "\n";
    LOG_DEBUG(ss);
  }
  if ((metric_info_b.socket_thm_residency_acc != std::numeric_limits<uint64_t>::max() ||
       metric_info_a.socket_thm_residency_acc != std::numeric_limits<uint64_t>::max()) &&
      (metric_info_b.socket_thm_residency_acc >= metric_info_a.socket_thm_residency_acc) &&
      ((metric_info_b.accumulation_counter - metric_info_a.accumulation_counter) > 0)) {
    violation_status->per_socket_thrm =
        (((metric_info_b.socket_thm_residency_acc - metric_info_a.socket_thm_residency_acc) * 100) /
         (metric_info_b.accumulation_counter - metric_info_a.accumulation_counter));

    if (violation_status->per_socket_thrm > 0) {
      violation_status->active_socket_thrm = 1;
    } else {
      violation_status->active_socket_thrm = 0;
    }
    ss << __PRETTY_FUNCTION__ << " | "
       << "ENTERED socket_thm_residency_acc | per_socket_thrm: " << std::dec
       << violation_status->per_socket_thrm << "%; active_socket_thrm = " << std::dec
       << violation_status->active_socket_thrm << "\n";
    LOG_DEBUG(ss);
  }
  if ((metric_info_b.vr_thm_residency_acc != std::numeric_limits<uint64_t>::max() ||
       metric_info_a.vr_thm_residency_acc != std::numeric_limits<uint64_t>::max()) &&
      (metric_info_b.vr_thm_residency_acc >= metric_info_a.vr_thm_residency_acc) &&
      ((metric_info_b.accumulation_counter - metric_info_a.accumulation_counter) > 0)) {
    violation_status->per_vr_thrm =
        (((metric_info_b.vr_thm_residency_acc - metric_info_a.vr_thm_residency_acc) * 100) /
         (metric_info_b.accumulation_counter - metric_info_a.accumulation_counter));

    if (violation_status->per_vr_thrm > 0) {
      violation_status->active_vr_thrm = 1;
    } else {
      violation_status->active_vr_thrm = 0;
    }
    ss << __PRETTY_FUNCTION__ << " | "
       << "ENTERED vr_thm_residency_acc | per_vr_thrm: " << std::dec
       << violation_status->per_vr_thrm << "%; active_ppt_pwr = " << std::dec
       << violation_status->active_vr_thrm << "\n";
    LOG_DEBUG(ss);
  }
  if ((metric_info_b.hbm_thm_residency_acc != std::numeric_limits<uint64_t>::max() ||
       metric_info_a.hbm_thm_residency_acc != std::numeric_limits<uint64_t>::max()) &&
      (metric_info_b.hbm_thm_residency_acc >= metric_info_a.hbm_thm_residency_acc) &&
      ((metric_info_b.accumulation_counter - metric_info_a.accumulation_counter) > 0)) {
    violation_status->per_hbm_thrm =
        (((metric_info_b.hbm_thm_residency_acc - metric_info_a.hbm_thm_residency_acc) * 100) /
         (metric_info_b.accumulation_counter - metric_info_a.accumulation_counter));

    if (violation_status->per_hbm_thrm > 0) {
      violation_status->active_hbm_thrm = 1;
    } else {
      violation_status->active_hbm_thrm = 0;
    }
    ss << __PRETTY_FUNCTION__ << " | "
       << "ENTERED hbm_thm_residency_acc | per_hbm_thrm: " << std::dec
       << violation_status->per_hbm_thrm << "%; active_ppt_pwr = " << std::dec
       << violation_status->active_hbm_thrm << "\n";
    LOG_DEBUG(ss);
  }
  // deprecated - design likely needs to include both [XCP][XCC], like the new metrics
  if ((metric_info_b.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT] !=
           std::numeric_limits<uint64_t>::max() ||
       metric_info_a.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT] !=
           std::numeric_limits<uint64_t>::max()) &&
      (metric_info_b.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT] >=
       metric_info_a.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT]) &&
      ((metric_info_b.accumulation_counter - metric_info_a.accumulation_counter) > 0)) {
    violation_status->per_gfx_clk_below_host_limit =
        (((metric_info_b.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT] -
           metric_info_a.xcp_stats[partition_id].gfx_below_host_limit_acc[kFIRST_ELEMENT]) *
          100) /
         (metric_info_b.accumulation_counter - metric_info_a.accumulation_counter));

    if (violation_status->per_gfx_clk_below_host_limit > 0) {
      violation_status->active_gfx_clk_below_host_limit = 1;
    } else {
      violation_status->active_gfx_clk_below_host_limit = 0;
    }
    ss << __PRETTY_FUNCTION__ << " | "
       << "ENTERED gfx_below_host_limit_acc | per_gfx_clk_below_host_limit: " << std::dec
       << violation_status->per_gfx_clk_below_host_limit << "%; active_ppt_pwr = " << std::boolalpha
       << violation_status->active_gfx_clk_below_host_limit << "\n";
    LOG_DEBUG(ss);
  }

  // one-shot processing of all XCP violation metrics
  // using a lambda function to avoid code duplication
  using MetricArrayType = uint64_t[AMDSMI_MAX_NUM_XCC];
  using MetricMemberPtr = MetricArrayType amdsmi_gpu_xcp_metrics_t::*;

  auto process_all_XCP_violation_metrics =
      [&](const std::vector<std::pair<std::string, MetricMemberPtr>>& metric_members,
          std::vector<std::reference_wrapper<uint64_t[AMDSMI_MAX_NUM_XCP][AMDSMI_MAX_NUM_XCC]>>
              per_arrays,
          std::vector<std::reference_wrapper<uint8_t[AMDSMI_MAX_NUM_XCP][AMDSMI_MAX_NUM_XCC]>>
              active_arrays) {
        uint64_t counter_delta = static_cast<uint64_t>(metric_info_b.accumulation_counter) -
                                 static_cast<uint64_t>(metric_info_a.accumulation_counter);

        ss << __PRETTY_FUNCTION__
           << " | Processing all XCP metrics with counter_delta: " << std::dec << counter_delta
           << "\n";
        LOG_DEBUG(ss);

        for (size_t metric_idx = 0; metric_idx < metric_members.size(); ++metric_idx) {
          const auto& member_pair = metric_members[metric_idx];
          const std::string& member_name = member_pair.first;
          MetricMemberPtr member_ptr = member_pair.second;

          auto& per_arr = per_arrays[metric_idx].get();
          auto& active_arr = active_arrays[metric_idx].get();

          ss << "  [Metric] " << member_name << "\n";
          for (uint32_t xcp = 0; xcp < AMDSMI_MAX_NUM_XCP; ++xcp) {
            const MetricArrayType& arr_a = metric_info_a.xcp_stats[xcp].*member_ptr;
            const MetricArrayType& arr_b = metric_info_b.xcp_stats[xcp].*member_ptr;
            ss << "    xcp: " << xcp << " (";
            for (uint32_t xcc = 0; xcc < AMDSMI_MAX_NUM_XCC; ++xcc) {
              uint64_t val_a = arr_a[xcc];
              uint64_t val_b = arr_b[xcc];

              if (val_b == std::numeric_limits<uint64_t>::max() ||
                  val_a == std::numeric_limits<uint64_t>::max() || counter_delta <= 0 ||
                  val_b < val_a) {
                per_arr[xcp][xcc] = std::numeric_limits<uint64_t>::max();
                active_arr[xcp][xcc] = std::numeric_limits<uint8_t>::max();
                ss << "[Invalid] (" << std::dec << per_arr[xcp][xcc] << ", "
                   << static_cast<int>(active_arr[xcp][xcc]) << ") ";
                continue;
              }

              uint64_t percent = ((val_b - val_a) * 100) / counter_delta;
              per_arr[xcp][xcc] = percent;
              active_arr[xcp][xcc] = (percent > 0) ? 1 : 0;
              ss << "[Valid] (" << std::dec << percent << "%, " << std::boolalpha
                 << static_cast<bool>(active_arr[xcp][xcc]) << ") | val_b: " << std::dec << val_b
                 << ", val_a: " << std::dec << val_a << ", counter_delta: " << std::dec
                 << counter_delta << " ";
            }
            ss << ")\n";
          }
        }
        LOG_DEBUG(ss);
      };

  // Prepare metric members and arrays for processing
  const std::vector<std::pair<std::string, MetricMemberPtr>> metric_members = {
      {"gfx_below_host_limit_ppt_acc", &amdsmi_gpu_xcp_metrics_t::gfx_below_host_limit_ppt_acc},
      {"gfx_below_host_limit_thm_acc", &amdsmi_gpu_xcp_metrics_t::gfx_below_host_limit_thm_acc},
      {"gfx_low_utilization_acc", &amdsmi_gpu_xcp_metrics_t::gfx_low_utilization_acc},
      {"gfx_below_host_limit_total_acc",
       &amdsmi_gpu_xcp_metrics_t::gfx_below_host_limit_total_acc}};

  process_all_XCP_violation_metrics(
      metric_members,
      {std::ref(violation_status->per_gfx_clk_below_host_limit_pwr),
       std::ref(violation_status->per_gfx_clk_below_host_limit_thm),
       std::ref(violation_status->per_low_utilization),
       std::ref(violation_status->per_gfx_clk_below_host_limit_total)},
      {std::ref(violation_status->active_gfx_clk_below_host_limit_pwr),
       std::ref(violation_status->active_gfx_clk_below_host_limit_thm),
       std::ref(violation_status->active_low_utilization),
       std::ref(violation_status->active_gfx_clk_below_host_limit_total)});

  ss << __PRETTY_FUNCTION__ << " | "
     << "RETURNING AMDSMI_STATUS_SUCCESS | "
     << "violation_status->reference_timestamp (time since epoch): " << std::dec
     << violation_status->reference_timestamp
     << "; violation_status->violation_timestamp (ms): " << std::dec
     << violation_status->violation_timestamp
     << "; violation_status->per_prochot_thrm (%): " << std::dec
     << violation_status->per_prochot_thrm << "; violation_status->per_ppt_pwr (%): " << std::dec
     << violation_status->per_ppt_pwr << "; violation_status->per_socket_thrm (%): " << std::dec
     << violation_status->per_socket_thrm << "; violation_status->per_vr_thrm (%): " << std::dec
     << violation_status->per_vr_thrm << "; violation_status->per_hbm_thrm (%): " << std::dec
     << violation_status->per_hbm_thrm
     << "; violation_status->per_gfx_clk_below_host_limit (%): " << std::dec  // deprecated
     << violation_status->per_gfx_clk_below_host_limit
     << "; violation_status->active_prochot_thrm (bool): " << std::boolalpha
     << static_cast<int>(violation_status->active_prochot_thrm)
     << "; violation_status->active_ppt_pwr (bool): " << std::boolalpha
     << static_cast<int>(violation_status->active_ppt_pwr)
     << "; violation_status->active_socket_thrm (bool): " << std::boolalpha
     << static_cast<int>(violation_status->active_socket_thrm)
     << "; violation_status->active_vr_thrm (bool): " << std::boolalpha
     << static_cast<int>(violation_status->active_vr_thrm)
     << "; violation_status->active_hbm_thrm (bool): " << std::boolalpha
     << static_cast<int>(violation_status->active_hbm_thrm)
     << "; violation_status->active_gfx_clk_below_host_limit (bool): "  // deprecated
     << std::boolalpha << static_cast<int>(violation_status->active_gfx_clk_below_host_limit)
     << "\n";
  LOG_INFO(ss);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_fan_rpms(amdsmi_processor_handle processor_handle,
                                        uint32_t sensor_ind, int64_t* speed) {
#ifdef ENABLE_WSL_BACKEND
  AMDSMI_CHECK_INIT();
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) {
    return r;
  }
  if (auto* b = gpu_device->backend()) {
    return b->GetFanRpms(sensor_ind, speed);
  }
#endif
  return rsmi_wrapper(rsmi_dev_fan_rpms_get, processor_handle, 0, sensor_ind, speed);
}

amdsmi_status_t amdsmi_get_gpu_fan_speed(amdsmi_processor_handle processor_handle,
                                         uint32_t sensor_ind, int64_t* speed) {
#ifdef ENABLE_WSL_BACKEND
  AMDSMI_CHECK_INIT();
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  if (auto* b = gpu_device->backend()) return b->GetFanSpeed(sensor_ind, speed);
#endif
  return rsmi_wrapper(rsmi_dev_fan_speed_get, processor_handle, 0, sensor_ind, speed);
}

amdsmi_status_t amdsmi_get_gpu_fan_speed_max(amdsmi_processor_handle processor_handle,
                                             uint32_t sensor_ind, uint64_t* max_speed) {
#ifdef ENABLE_WSL_BACKEND
  AMDSMI_CHECK_INIT();
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  if (auto* b = gpu_device->backend()) return b->GetFanSpeedMax(sensor_ind, max_speed);
#endif
  return rsmi_wrapper(rsmi_dev_fan_speed_max_get, processor_handle, 0, sensor_ind, max_speed);
}

amdsmi_status_t amdsmi_reset_gpu_fan(amdsmi_processor_handle processor_handle,
                                     uint32_t sensor_ind) {
  return rsmi_wrapper(rsmi_dev_fan_reset, processor_handle, 0, sensor_ind);
}

amdsmi_status_t amdsmi_set_gpu_fan_speed(amdsmi_processor_handle processor_handle,
                                         uint32_t sensor_ind, uint64_t speed) {
  // Bare Metal and passthrough only feature
  amdsmi_virtualization_mode_t virt_mode;
  if (amdsmi_get_gpu_virtualization_mode(processor_handle, &virt_mode) == AMDSMI_STATUS_SUCCESS) {
    if (virt_mode == AMDSMI_VIRTUALIZATION_MODE_GUEST) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
  }

  return rsmi_wrapper(rsmi_dev_fan_speed_set, processor_handle, 0, sensor_ind, speed);
}

amdsmi_status_t amdsmi_get_gpu_id(amdsmi_processor_handle processor_handle, uint16_t* id) {
  return rsmi_wrapper(rsmi_dev_id_get, processor_handle, 0, id);
}

amdsmi_status_t amdsmi_get_gpu_revision(amdsmi_processor_handle processor_handle,
                                        uint16_t* revision) {
  return rsmi_wrapper(rsmi_dev_revision_get, processor_handle, 0, revision);
}

// TODO(bliu) : add fw info from libdrm
amdsmi_status_t amdsmi_get_fw_info(amdsmi_processor_handle processor_handle,
                                   amdsmi_fw_info_t* info) {
#ifdef ENABLE_WSL_BACKEND
  {
    amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
    if (get_gpu_device_from_handle(processor_handle, &gpu_device) == AMDSMI_STATUS_SUCCESS) {
      if (auto* b = gpu_device->backend()) return b->GetFwInfo(info);
    }
  }
#endif
  const std::map<amdsmi_fw_block_t, rsmi_fw_block_t> fw_in_rsmi = {
      {AMDSMI_FW_ID_ASD, RSMI_FW_BLOCK_ASD},
      {AMDSMI_FW_ID_CP_CE, RSMI_FW_BLOCK_CE},
      {AMDSMI_FW_ID_DMCU, RSMI_FW_BLOCK_DMCU},
      {AMDSMI_FW_ID_MC, RSMI_FW_BLOCK_MC},
      {AMDSMI_FW_ID_CP_ME, RSMI_FW_BLOCK_ME},
      {AMDSMI_FW_ID_CP_MEC1, RSMI_FW_BLOCK_MEC},
      {AMDSMI_FW_ID_CP_MEC2, RSMI_FW_BLOCK_MEC2},
      {AMDSMI_FW_ID_CP_PFP, RSMI_FW_BLOCK_PFP},
      {AMDSMI_FW_ID_RLC, RSMI_FW_BLOCK_RLC},
      {AMDSMI_FW_ID_RLC_RESTORE_LIST_CNTL, RSMI_FW_BLOCK_RLC_SRLC},
      {AMDSMI_FW_ID_RLC_RESTORE_LIST_GPM_MEM, RSMI_FW_BLOCK_RLC_SRLG},
      {AMDSMI_FW_ID_RLC_RESTORE_LIST_SRM_MEM, RSMI_FW_BLOCK_RLC_SRLS},
      {AMDSMI_FW_ID_SDMA0, RSMI_FW_BLOCK_SDMA},
      {AMDSMI_FW_ID_SDMA1, RSMI_FW_BLOCK_SDMA2},
      {AMDSMI_FW_ID_PM, RSMI_FW_BLOCK_SMC},
      {AMDSMI_FW_ID_PSP_SOSDRV, RSMI_FW_BLOCK_SOS},
      {AMDSMI_FW_ID_TA_RAS, RSMI_FW_BLOCK_TA_RAS},
      {AMDSMI_FW_ID_TA_XGMI, RSMI_FW_BLOCK_TA_XGMI},
      {AMDSMI_FW_ID_UVD, RSMI_FW_BLOCK_UVD},
      {AMDSMI_FW_ID_VCE, RSMI_FW_BLOCK_VCE},
      {AMDSMI_FW_ID_VCN, RSMI_FW_BLOCK_VCN},
      {AMDSMI_FW_ID_PLDM_BUNDLE, RSMI_FW_BLOCK_PLDM_BUNDLE},
  };

  AMDSMI_CHECK_INIT();

  // Fail-fast: validate handle before work; rsmi_wrapper also validates internally
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  (void)gpu_device;  // Only used for handle validation

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  memset(info, 0, sizeof(amdsmi_fw_info_t));

  // collect all rsmi supported fw block
  for (auto ite = fw_in_rsmi.begin(); ite != fw_in_rsmi.end(); ite++) {
    auto r = rsmi_wrapper(rsmi_dev_firmware_version_get, processor_handle, 0, (*ite).second,
                          &(info->fw_info_list[info->num_fw_info].fw_version));
    if (r == AMDSMI_STATUS_SUCCESS) {
      info->fw_info_list[info->num_fw_info].fw_id = (*ite).first;
      info->num_fw_info++;
    }
  }
  return AMDSMI_STATUS_SUCCESS;
}

// If similar caches are implemented in the future, make this generic and move it
namespace {
struct AsicInfoCache {
  amdsmi_asic_info_t info{};
  std::chrono::steady_clock::time_point last_read;
  bool valid = false;
  std::mutex mtx;
};

std::unordered_map<std::string, AsicInfoCache> g_asic_info_cache_map;
std::mutex g_asic_info_cache_map_mu;
static const std::chrono::milliseconds kAsicInfoCacheDuration(
    read_env_ms("AMDSMI_ASIC_INFO_CACHE_MS", 10000));
}  // namespace

amdsmi_status_t amdsmi_get_gpu_asic_info(amdsmi_processor_handle processor_handle,
                                         amdsmi_asic_info_t* info) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) {
    return r;
  }
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetAsicInfo(info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  struct drm_amdgpu_info_device dev_info = {};
  uint16_t vendor_id = 0;
  uint16_t subvendor_id = 0;
  uint16_t device_id = 0;
  uint16_t subsystem_id = 0;
  char temp_market_name[AMDSMI_MAX_STRING_LENGTH] = {0};

  std::ostringstream ss;
  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex())

  // ---- ASIC info cache ----
  const std::string key = gpu_device->get_gpu_path();

  AsicInfoCache* cache_ptr = nullptr;
  {
    std::lock_guard<std::mutex> map_lk(g_asic_info_cache_map_mu);
    cache_ptr = &g_asic_info_cache_map[key];
  }
  {
    std::lock_guard<std::mutex> lk(cache_ptr->mtx);
    auto now = std::chrono::steady_clock::now();
    auto last_read_delta =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - cache_ptr->last_read);

    if (cache_ptr->valid && kAsicInfoCacheDuration > std::chrono::milliseconds::zero() &&
        last_read_delta < kAsicInfoCacheDuration) {
      *info = cache_ptr->info;

      ss << "Returned cached ASIC info for key=" << key << " (age=" << last_read_delta.count()
         << "ms)";
      LOG_INFO(ss);

      return AMDSMI_STATUS_SUCCESS;
    }
  }

  init_asic_info_defaults(info);

  /**
   * For other sysfs related information, get from rocm-smi
   */

  uint64_t asic_serial_id = 0;
  amdsmi_status_t status =
      rsmi_wrapper(rsmi_dev_asic_serial_get, processor_handle, 0, &asic_serial_id);
  // Currently asic serial may not be available for APUs
  if (status == AMDSMI_STATUS_SUCCESS && asic_serial_id != 0) {
    ss.clear();
    ss << std::hex << std::setw(16) << std::setfill('0') << asic_serial_id;
    std::string asic_serial_str = ss.str();
    ss.clear();
    smi_clear_char_and_reinitialize(info->asic_serial, AMDSMI_MAX_STRING_LENGTH, asic_serial_str);
    ss << __PRETTY_FUNCTION__ << " | Retrieved asic serial from rsmi: " << processor_handle << "\n"
       << " ; info->asic_serial (hex): " << info->asic_serial << "\n"
       << " ; info->asic_serial (dec): " << std::dec
       << static_cast<uint64_t>(std::stoull(asic_serial_str, nullptr, 16));
    LOG_INFO(ss);
  }

  status = rsmi_wrapper(rsmi_dev_subsystem_vendor_id_get, processor_handle, 0, &subvendor_id);
  if (status == AMDSMI_STATUS_SUCCESS) info->subvendor_id = subvendor_id;

  status = rsmi_wrapper(rsmi_dev_subsystem_id_get, processor_handle, 0, &subsystem_id);
  if (status == AMDSMI_STATUS_SUCCESS) info->subsystem_id = subsystem_id;

  char temp_vendor_name[AMDSMI_MAX_STRING_LENGTH] = {0};
  status = rsmi_wrapper(rsmi_dev_pcie_vendor_name_get, processor_handle, 0U, temp_vendor_name,
                        static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));
  if (status == AMDSMI_STATUS_SUCCESS) {
    smi_clear_char_and_reinitialize(info->vendor_name, AMDSMI_MAX_STRING_LENGTH, temp_vendor_name);
  }

  uint16_t tmp_oam_id = 0;
  status = rsmi_wrapper(rsmi_dev_xgmi_physical_id_get, processor_handle, 0, &(tmp_oam_id));
  if (status == AMDSMI_STATUS_SUCCESS && tmp_oam_id != std::numeric_limits<uint16_t>::max()) {
    info->oam_id = static_cast<uint32_t>(tmp_oam_id);
  }

  get_physical_acc_id_from_ualoe(gpu_device, &(info->physical_acc_id));

  apply_physical_acc_id_oam_fallback(gpu_device->device_has_ualink(), info->oam_id,
                                     &(info->physical_acc_id));

  auto tmp_num_of_compute_units = uint32_t(0);
  status = rsmi_wrapper(amd::smi::rsmi_dev_number_of_computes_get, processor_handle, 0,
                        &(tmp_num_of_compute_units));
  if (status == AMDSMI_STATUS_SUCCESS) {
    info->num_of_compute_units = tmp_num_of_compute_units;
  }

  auto tmp_target_gfx_version = uint64_t(0);
  status = rsmi_wrapper(rsmi_dev_target_graphics_version_get, processor_handle, 0,
                        &(tmp_target_gfx_version));
  if (status == AMDSMI_STATUS_SUCCESS) {
    info->target_graphics_version = tmp_target_gfx_version;
  }

  status = rsmi_wrapper(rsmi_dev_id_get, processor_handle, 0, &device_id);
  ss << __PRETTY_FUNCTION__
     << " | rsmi_dev_id_get() returned: " << smi_amdgpu_get_status_string(status, true) << "\n"
     << " ; device_id (dec): " << std::dec << device_id << "\n"
     << " ; device_id (hex): 0x" << std::hex << std::setw(4) << std::setfill('0') << device_id
     << std::dec;
  LOG_INFO(ss);
  if (status == AMDSMI_STATUS_SUCCESS) {
    info->device_id = static_cast<uint64_t>(device_id);
  }
  status = rsmi_wrapper(rsmi_dev_vendor_id_get, processor_handle, 0, &vendor_id);
  if (status == AMDSMI_STATUS_SUCCESS) {
    info->vendor_id = vendor_id;
  }

  // If vendor name is empty and the vendor id is 0x1002, set vendor name to AMD vendor string
  if ((info->vendor_name[0] == '\0') && info->vendor_id == 0x1002) {
    std::string amd_name = "Advanced Micro Devices, Inc. [AMD/ATI]";
    smi_clear_char_and_reinitialize(info->vendor_name, AMDSMI_MAX_STRING_LENGTH, amd_name);
  }

  status = smi_amdgpu_get_market_name_from_dev_id(gpu_device, info->market_name);
  if (status != AMDSMI_STATUS_SUCCESS) {
    status = rsmi_wrapper(rsmi_dev_brand_get, processor_handle, 0U, temp_market_name,
                          static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));
    if (status == AMDSMI_STATUS_SUCCESS) {
      ss << __PRETTY_FUNCTION__
         << " | rsmi_dev_brand_get() returned: " << smi_amdgpu_get_status_string(status, false)
         << "\n"
         << " ; temp_market_name: " << temp_market_name << "\n";
      LOG_INFO(ss);
      smi_clear_char_and_reinitialize(info->market_name, AMDSMI_MAX_STRING_LENGTH,
                                      temp_market_name);
    } else {
      ss << __PRETTY_FUNCTION__
         << " | rsmi_dev_brand_get() failed: " << smi_amdgpu_get_status_string(status, false)
         << "\n";
      LOG_INFO(ss);
    }
  }

  std::string render_name = gpu_device->get_gpu_path();
  if (render_name.empty() || !gpu_device->has_libdrm()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
  std::string path = "/dev/dri/" + render_name;
  ScopedFD drm_fd(path.c_str(), O_RDWR | O_CLOEXEC);
  if (!drm_fd.valid()) {
    ss << __PRETTY_FUNCTION__ << " | Failed to open " << path << ": " << strerror(errno)
       << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_FILE_ERROR, false);
    LOG_ERROR(ss);
    return AMDSMI_STATUS_FILE_ERROR;
  }

  amd::smi::AMDSmiLibraryLoader libdrm;
  status = libdrm.load(amd::smi::libdrm_amdgpu_sonames());
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load libdrm_amdgpu"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  // extern int drmCommandWrite(int fd, unsigned long drmCommandIndex,
  //                            void *data, unsigned long size);
  typedef int (*drmCommandWrite_t)(int fd, unsigned long drmCommandIndex, void* data,
                                   unsigned long size);
  drmCommandWrite_t drmCommandWrite = nullptr;

  // load symbol from libdrm
  status =
      libdrm.load_symbol(reinterpret_cast<drmCommandWrite_t*>(&drmCommandWrite), "drmCommandWrite");
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load drmCommandWrite symbol"
       << " | Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  // Get the device info
  memset(&dev_info, 0, sizeof(struct drm_amdgpu_info_device));
  struct drm_amdgpu_info request = {};
  memset(&request, 0, sizeof(request));
  request.return_pointer = reinterpret_cast<unsigned long long>(&dev_info);
  request.return_size = sizeof(struct drm_amdgpu_info_device);
  request.query = AMDGPU_INFO_DEV_INFO;
  auto drm_write =
      drmCommandWrite(drm_fd, DRM_AMDGPU_INFO, &request, sizeof(struct drm_amdgpu_info));
  if (drm_write != 0) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Issue - drm_write failed, drm_write: " << std::dec << drm_write
       << "\n"
       << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_DRM_ERROR, false);
    LOG_ERROR(ss);
    return AMDSMI_STATUS_DRM_ERROR;
  }
  // TODO(cpoag): check if this is correct, might be able to go through KGD/KFD
  info->rev_id = static_cast<uint32_t>(dev_info.pci_rev);
  info->flags = static_cast<uint64_t>(dev_info.ids_flags);
  info->chip_rev_id = static_cast<uint32_t>(dev_info.chip_rev);
  info->external_rev_id = static_cast<uint32_t>(dev_info.external_rev);
  libdrm.unload();

  ss << __PRETTY_FUNCTION__ << " | info->market_name: " << info->market_name << "\n"
     << " | info->vendor_id (dec): " << std::dec << info->vendor_id << "\n"
     << " | info->vendor_id (hex): 0x" << std::hex << std::setw(4) << std::setfill('0')
     << info->vendor_id << "\n"
     << " | info->vendor_name: " << info->vendor_name << "\n"
     << " | info->subvendor_id (dec): " << std::dec << info->subvendor_id << "\n"
     << " | info->subvendor_id (hex): 0x" << std::hex << std::setw(4) << std::setfill('0')
     << info->subvendor_id << "\n"
     << " | info->device_id (dec): " << std::dec << info->device_id << "\n"
     << " | info->device_id (hex): 0x" << std::hex << std::setw(4) << std::setfill('0')
     << info->device_id << "\n"
     << " | info->rev_id (dec): " << std::dec << info->rev_id << "\n"
     << " | info->rev_id (hex): 0x" << std::hex << std::setw(4) << std::setfill('0') << info->rev_id
     << "\n"
     << " | info->chip_rev_id (dec): " << std::dec << info->chip_rev_id << "\n"
     << " | info->chip_rev_id (hex): 0x" << std::hex << std::setw(4) << std::setfill('0')
     << info->chip_rev_id << "\n"
     << " | info->external_rev_id (dec): " << std::dec << info->external_rev_id << "\n"
     << " | info->external_rev_id (hex): 0x" << std::hex << std::setw(4) << std::setfill('0')
     << info->external_rev_id << "\n"
     << " | info->asic_serial: 0x" << info->asic_serial << "\n"
     << " | info->oam_id (dec): " << std::dec << info->oam_id << "\n"
     << " | info->oam_id (hex): 0x" << std::hex << std::setw(4) << std::setfill('0') << info->oam_id
     << "\n"
     << " | info->num_of_compute_units (dec): " << std::dec << info->num_of_compute_units << "\n"
     << " | info->target_graphics_version: gfx" << std::hex << info->target_graphics_version << "\n"
     << " | Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_SUCCESS, true);
  LOG_INFO(ss);

  // ---- Store cache success ----
  if (status == AMDSMI_STATUS_SUCCESS &&
      kAsicInfoCacheDuration > std::chrono::milliseconds::zero()) {
    auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(cache_ptr->mtx);
    cache_ptr->info = *info;
    cache_ptr->last_read = now;
    cache_ptr->valid = true;

    ss << "Successfully Cached ASIC info for key=" << key;
    LOG_INFO(ss);
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_xgmi_link_status(amdsmi_processor_handle processor_handle,
                                                amdsmi_xgmi_link_status_t* link_status) {
  AMDSMI_CHECK_INIT();

  if (link_status == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_gpu_metrics_t metric_info = {};
  amdsmi_status_t status = amdsmi_get_gpu_metrics_info(processor_handle, &metric_info);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  uint32_t socket_count = 0;
  status = amdsmi_get_socket_handles(&socket_count, nullptr);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  // Total number of XGMI links cannot exceed AMDSMI_MAX_NUM_XGMI_LINKS
  link_status->total_links =
      socket_count <= AMDSMI_MAX_NUM_XGMI_LINKS ? socket_count : AMDSMI_MAX_NUM_XGMI_LINKS;
  // get the status values from the metric info
  // if all links are disabled, return AMDSMI_STATUS_NOT_SUPPORTED
  uint32_t disabled_link_count = 0;
  for (unsigned int i = 0; i < link_status->total_links; i++) {
    if (metric_info.xgmi_link_status[i] == std::numeric_limits<uint16_t>::max()) {
      link_status->status[i] = AMDSMI_XGMI_LINK_DISABLE;
      disabled_link_count++;
    } else if (metric_info.xgmi_link_status[i] == 0) {
      link_status->status[i] = AMDSMI_XGMI_LINK_DOWN;
    } else if (metric_info.xgmi_link_status[i] == 1) {
      link_status->status[i] = AMDSMI_XGMI_LINK_UP;
    } else {
      return AMDSMI_STATUS_UNEXPECTED_DATA;
    }
  }
  if (disabled_link_count == link_status->total_links) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_kfd_info(amdsmi_processor_handle processor_handle,
                                        amdsmi_kfd_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // default to 0xffffffffffffffff as not supported
  // Fail-fast: validate handle before work; rsmi_wrapper also validates internally
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
#ifdef ENABLE_WSL_BACKEND
  if (auto* b = gpu_device->backend()) return b->GetKfdInfo(info);
#endif
  (void)gpu_device;  // Only used for handle validation
  info->kfd_id = std::numeric_limits<uint64_t>::max();
  auto tmp_kfd_id = uint64_t(0);
  status = rsmi_wrapper(rsmi_dev_guid_get, processor_handle, 0, &(tmp_kfd_id));
  // Do not return early if this value fails
  // continue to try getting all info
  if (status == AMDSMI_STATUS_SUCCESS) {
    info->kfd_id = tmp_kfd_id;
  }

  // default to 0xffffffff as not supported
  info->node_id = std::numeric_limits<uint32_t>::max();
  auto tmp_node_id = uint32_t(0);
  status = rsmi_wrapper(rsmi_dev_node_id_get, processor_handle, 0, &(tmp_node_id));
  // Do not return early if this value fails
  // continue to try getting all info
  if (status == AMDSMI_STATUS_SUCCESS) {
    info->node_id = tmp_node_id;
  }

  // default to 0xffffffff as not supported
  info->current_partition_id = std::numeric_limits<uint32_t>::max();
  auto tmp_current_partition_id = uint32_t(0);
  status =
      rsmi_wrapper(rsmi_dev_partition_id_get, processor_handle, 0, &(tmp_current_partition_id));
  // Do not return early if this value fails
  // continue to try getting all info
  if (status == AMDSMI_STATUS_SUCCESS) {
    info->current_partition_id = tmp_current_partition_id;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_subsystem_id(amdsmi_processor_handle processor_handle,
                                            uint16_t* id) {
  return rsmi_wrapper(rsmi_dev_subsystem_id_get, processor_handle, 0, id);
}

amdsmi_status_t amdsmi_get_gpu_subsystem_name(amdsmi_processor_handle processor_handle, char* name,
                                              size_t len) {
  return rsmi_wrapper(rsmi_dev_subsystem_name_get, processor_handle, 0, name, len);
}

amdsmi_status_t amdsmi_get_gpu_vendor_name(amdsmi_processor_handle processor_handle, char* name,
                                           size_t len) {
  return rsmi_wrapper(rsmi_dev_vendor_name_get, processor_handle, 0, name, len);
}

amdsmi_status_t amdsmi_get_gpu_vram_vendor(amdsmi_processor_handle processor_handle, char* brand,
                                           uint32_t len) {
  // Deprecated: delegates to amdsmi_get_gpu_vram_info(); slated for removal in a
  // future ROCm release.
  if (brand == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  amdsmi_vram_info_t info = {};
  amdsmi_status_t r = amdsmi_get_gpu_vram_info(processor_handle, &info);
  if (r != AMDSMI_STATUS_SUCCESS) {
    return r;
  }
  snprintf(brand, len, "%s", info.vram_vendor);
  return r;
}

amdsmi_status_t amdsmi_get_gpu_vram_info(amdsmi_processor_handle processor_handle,
                                         amdsmi_vram_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) {
    return r;
  }
#ifdef ENABLE_WSL_BACKEND
  if (auto* b = gpu_device->backend()) return b->GetVramInfo(info);
#endif

  std::ostringstream ss;
  // init the info structure with default value
  info->vram_type = AMDSMI_VRAM_TYPE_UNKNOWN;
  info->vram_size = 0;
  snprintf(info->vram_vendor, AMDSMI_MAX_STRING_LENGTH, "UNKNOWN");
  info->vram_bit_width = std::numeric_limits<decltype(info->vram_bit_width)>::max();
  info->vram_max_bandwidth = std::numeric_limits<decltype(info->vram_max_bandwidth)>::max();

  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex());

  // --- sysfs first: vendor + total size (no DRM dependency) ---
  // The vendor string is only exposed via sysfs (mem_info_vram_vendor); the DRM
  // ioctl carries no vendor field. Read it before attempting the ioctl so callers
  // (e.g. amdsmi_get_gpu_vram_info) still get the vendor when DRM is unavailable.
  char brand[256] = {'\0'};
  amdsmi_status_t vendor_status =
      rsmi_wrapper(rsmi_dev_vram_vendor_get, processor_handle, 0U, brand, 255U);
  if (vendor_status == AMDSMI_STATUS_SUCCESS) {
    for (auto& x : brand) x = static_cast<char>(toupper(x));
    snprintf(info->vram_vendor, AMDSMI_MAX_STRING_LENGTH, "%s", brand);
  }

  uint64_t total = 0;
  amdsmi_status_t size_status =
      rsmi_wrapper(rsmi_dev_memory_total_get, processor_handle, 0, RSMI_MEM_TYPE_VRAM, &total);
  if (size_status == AMDSMI_STATUS_SUCCESS) {
    info->vram_size = total / (1024 * 1024);
  }

  // --- DRM ioctl fallback: vram_type + bit_width + max_bandwidth (best effort) ---
  // Failures here are non-fatal: the function still succeeds as long as the sysfs
  // vendor or size read above succeeded.
  amdsmi_status_t drm_status = [&]() -> amdsmi_status_t {
    std::string render_name = gpu_device->get_gpu_path();
    std::string path = "/dev/dri/" + render_name;
    if (render_name.empty() || !gpu_device->has_libdrm()) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }

    ScopedFD drm_fd(path.c_str(), O_RDWR | O_CLOEXEC);
    if (!drm_fd.valid()) {
      ss << __PRETTY_FUNCTION__ << " | Failed to open " << path << ": " << strerror(errno)
         << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_FILE_ERROR, false);
      LOG_ERROR(ss);
      return AMDSMI_STATUS_FILE_ERROR;
    }

    amd::smi::AMDSmiLibraryLoader libdrm;
    amdsmi_status_t status = libdrm.load(amd::smi::libdrm_amdgpu_sonames());
    if (status != AMDSMI_STATUS_SUCCESS) {
      libdrm.unload();
      ss << __PRETTY_FUNCTION__ << " | Failed to load libdrm_amdgpu"
         << "; Returning: " << smi_amdgpu_get_status_string(status, false);
      LOG_ERROR(ss);
      return status;
    }

    ss << __PRETTY_FUNCTION__ << " | about to load drmCommandWrite symbol";
    LOG_INFO(ss);

    // extern int drmCommandWrite(int fd, unsigned long drmCommandIndex,
    //                            void *data, unsigned long size);
    typedef int (*drmCommandWrite_t)(int fd, unsigned long drmCommandIndex, void* data,
                                     unsigned long size);
    drmCommandWrite_t drmCommandWrite = nullptr;

    // load symbol from libdrm
    status = libdrm.load_symbol(reinterpret_cast<drmCommandWrite_t*>(&drmCommandWrite),
                                "drmCommandWrite");
    if (status != AMDSMI_STATUS_SUCCESS) {
      libdrm.unload();
      ss << __PRETTY_FUNCTION__ << " | Failed to load drmCommandWrite symbol"
         << " | Returning: " << smi_amdgpu_get_status_string(status, false);
      LOG_ERROR(ss);
      return status;
    }
    ss << __PRETTY_FUNCTION__ << " | drmCommandWrite symbol loaded successfully";
    LOG_INFO(ss);

    struct drm_amdgpu_info_device dev_info = {};
    memset(&dev_info, 0, sizeof(struct drm_amdgpu_info_device));
    struct drm_amdgpu_info request = {};
    memset(&request, 0, sizeof(request));
    request.return_pointer = reinterpret_cast<unsigned long long>(&dev_info);
    request.return_size = sizeof(struct drm_amdgpu_info_device);
    request.query = AMDGPU_INFO_DEV_INFO;
    auto drm_write =
        drmCommandWrite(drm_fd, DRM_AMDGPU_INFO, &request, sizeof(struct drm_amdgpu_info));
    if (drm_write != 0) {
      libdrm.unload();
      ss << __PRETTY_FUNCTION__ << " | Issue - drm_write failed, drm_write: " << std::dec
         << drm_write << "\n"
         << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_DRM_ERROR, false);
      LOG_ERROR(ss);
      return AMDSMI_STATUS_DRM_ERROR;
    }

    info->vram_type = amd::smi::vram_type_value(dev_info.vram_type);
    info->vram_bit_width = dev_info.vram_bit_width;
    libdrm.unload();
    // if vram type is greater than the max enum set it to unknown
    if (info->vram_type > AMDSMI_VRAM_TYPE__MAX) info->vram_type = AMDSMI_VRAM_TYPE_UNKNOWN;

    // set info->vram_max_bandwidth to gpu_metrics vram_max_bandwidth if it is not set
    amdsmi_gpu_metrics_t metric_info = {};
    if (amdsmi_get_gpu_metrics_info(processor_handle, &metric_info) == AMDSMI_STATUS_SUCCESS) {
      info->vram_max_bandwidth = metric_info.vram_max_bandwidth;
    }
    return AMDSMI_STATUS_SUCCESS;
  }();

  // Succeed if at least one source provided data; otherwise surface the DRM error.
  if (vendor_status != AMDSMI_STATUS_SUCCESS && size_status != AMDSMI_STATUS_SUCCESS &&
      drm_status != AMDSMI_STATUS_SUCCESS) {
    return drm_status;
  }

  ss << __PRETTY_FUNCTION__ << " | info->vram_type: " << std::dec << info->vram_type << "\n"
     << "; info->vram_size (MB): " << std::dec << info->vram_size << "\n"
     << "; info->vram_vendor: " << std::dec << info->vram_vendor << "\n"
     << "; info->vram_bit_width: " << std::dec
     << (info->vram_bit_width == std::numeric_limits<uint32_t>::max()
             ? "N/A"
             : std::to_string(info->vram_bit_width))
     << "\n"
     << "; info->vram_max_bandwidth (GB/s): " << std::dec << info->vram_max_bandwidth << "\n"
     << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_SUCCESS, false);
  LOG_INFO(ss);
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_init_gpu_event_notification(amdsmi_processor_handle processor_handle) {
  return rsmi_wrapper(rsmi_event_notification_init, processor_handle, 0);
}

amdsmi_status_t amdsmi_set_gpu_event_notification_mask(amdsmi_processor_handle processor_handle,
                                                       uint64_t mask) {
  return rsmi_wrapper(rsmi_event_notification_mask_set, processor_handle, 0, mask);
}

amdsmi_status_t amdsmi_get_gpu_event_notification(int timeout_ms, uint32_t* num_elem,
                                                  amdsmi_evt_notification_data_t* data) {
  AMDSMI_CHECK_INIT();

  if (num_elem == nullptr || data == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Get the rsmi data
  std::vector<rsmi_evt_notification_data_t> r_data(*num_elem);
  rsmi_status_t r = rsmi_event_notification_get(timeout_ms, num_elem, r_data.data());
  if (r != RSMI_STATUS_SUCCESS) {
    return amd::smi::rsmi_to_amdsmi_status(r);
  }
  // convert output
  for (uint32_t i = 0; i < *num_elem; i++) {
    rsmi_evt_notification_data_t rsmi_data = r_data[i];
    data[i].event = static_cast<amdsmi_evt_notification_type_t>(rsmi_data.event);
    // Size is tied max event notification size
    snprintf(data[i].message, AMDSMI_MAX_STRING_LENGTH, "%s", rsmi_data.message);
    amdsmi_status_t r = amd::smi::AMDSmiSystem::getInstance().gpu_index_to_handle(
        rsmi_data.dv_ind, &(data[i].processor_handle));
    if (r != AMDSMI_STATUS_SUCCESS) return r;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_stop_gpu_event_notification(amdsmi_processor_handle processor_handle) {
  return rsmi_wrapper(rsmi_event_notification_stop, processor_handle, 0);
}

amdsmi_status_t amdsmi_gpu_counter_group_supported(amdsmi_processor_handle processor_handle,
                                                   amdsmi_event_group_t group) {
  return rsmi_wrapper(rsmi_dev_counter_group_supported, processor_handle, 0,
                      static_cast<rsmi_event_group_t>(group));
}

amdsmi_status_t amdsmi_gpu_create_counter(amdsmi_processor_handle processor_handle,
                                          amdsmi_event_type_t type,
                                          amdsmi_event_handle_t* evnt_handle) {
  return rsmi_wrapper(rsmi_dev_counter_create, processor_handle, 0,
                      static_cast<rsmi_event_type_t>(type),
                      static_cast<rsmi_event_handle_t*>(evnt_handle));
}

amdsmi_status_t amdsmi_gpu_destroy_counter(amdsmi_event_handle_t evnt_handle) {
  rsmi_status_t r = rsmi_dev_counter_destroy(static_cast<rsmi_event_handle_t>(evnt_handle));
  return amd::smi::rsmi_to_amdsmi_status(r);
}

amdsmi_status_t amdsmi_gpu_control_counter(amdsmi_event_handle_t evt_handle,
                                           amdsmi_counter_command_t cmd, void* cmd_args) {
  rsmi_status_t r = rsmi_counter_control(static_cast<rsmi_event_handle_t>(evt_handle),
                                         static_cast<rsmi_counter_command_t>(cmd), cmd_args);
  return amd::smi::rsmi_to_amdsmi_status(r);
}

amdsmi_status_t amdsmi_gpu_read_counter(amdsmi_event_handle_t evt_handle,
                                        amdsmi_counter_value_t* value) {
  rsmi_status_t r = rsmi_counter_read(static_cast<rsmi_event_handle_t>(evt_handle),
                                      reinterpret_cast<rsmi_counter_value_t*>(value));
  return amd::smi::rsmi_to_amdsmi_status(r);
}

amdsmi_status_t amdsmi_get_gpu_available_counters(amdsmi_processor_handle processor_handle,
                                                  amdsmi_event_group_t grp, uint32_t* available) {
  return rsmi_wrapper(rsmi_counter_available_counters_get, processor_handle, 0,
                      static_cast<rsmi_event_group_t>(grp), available);
}

amdsmi_status_t amdsmi_topo_get_numa_node_number(amdsmi_processor_handle processor_handle,
                                                 uint32_t* numa_node) {
#ifdef ENABLE_WSL_BACKEND
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  if (get_gpu_device_from_handle(processor_handle, &gpu_device) == AMDSMI_STATUS_SUCCESS &&
      gpu_device->backend()) {
    if (numa_node == nullptr) return AMDSMI_STATUS_INVAL;
    *numa_node = 0;
    return AMDSMI_STATUS_SUCCESS;
  }
#endif
  return rsmi_wrapper(rsmi_topo_get_numa_node_number, processor_handle, 0, numa_node);
}

amdsmi_status_t amdsmi_topo_get_link_weight(amdsmi_processor_handle processor_handle_src,
                                            amdsmi_processor_handle processor_handle_dst,
                                            uint64_t* weight) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* src_device = nullptr;
  amd::smi::AMDSmiGPUDevice* dst_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle_src, &src_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  r = get_gpu_device_from_handle(processor_handle_dst, &dst_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  if (weight == nullptr) return AMDSMI_STATUS_INVAL;
  // A device to itself has no link cost; rocm_smi would report it as a PCIe peer.
  if (src_device->get_gpu_id() == dst_device->get_gpu_id()) {
    *weight = 0;
    return AMDSMI_STATUS_SUCCESS;
  }
  auto rstatus =
      rsmi_topo_get_link_weight(src_device->get_gpu_id(), dst_device->get_gpu_id(), weight);
  return amd::smi::rsmi_to_amdsmi_status(rstatus);
}

amdsmi_status_t amdsmi_get_minmax_bandwidth_between_processors(
    amdsmi_processor_handle processor_handle_src, amdsmi_processor_handle processor_handle_dst,
    uint64_t* min_bandwidth, uint64_t* max_bandwidth) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* src_device = nullptr;
  amd::smi::AMDSmiGPUDevice* dst_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle_src, &src_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  r = get_gpu_device_from_handle(processor_handle_dst, &dst_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  auto rstatus = rsmi_minmax_bandwidth_get(src_device->get_gpu_id(), dst_device->get_gpu_id(),
                                           min_bandwidth, max_bandwidth);
  return amd::smi::rsmi_to_amdsmi_status(rstatus);
}

amdsmi_status_t amdsmi_get_link_metrics(amdsmi_processor_handle processor_handle,
                                        amdsmi_link_metrics_t* link_metrics) {
  AMDSMI_CHECK_INIT();
  if (link_metrics == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_gpu_metrics_t metric_info = {};
  for (unsigned int i = 0; i < AMDSMI_MAX_NUM_XGMI_LINKS; ++i) {
    link_metrics->links[i].max_bandwidth = std::numeric_limits<uint32_t>::max();
    link_metrics->links[i].bit_rate = std::numeric_limits<uint32_t>::max();
    link_metrics->links[i].bdf = amdsmi_bdf_t{};
  }

  amdsmi_status_t status = amdsmi_get_gpu_metrics_info(processor_handle, &metric_info);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
  link_metrics->num_links = AMDSMI_MAX_NUM_XGMI_LINKS;

  uint16_t link_to_dst_node[AMDSMI_MAX_NUM_XGMI_LINKS];
  std::fill_n(link_to_dst_node, AMDSMI_MAX_NUM_XGMI_LINKS, std::numeric_limits<uint16_t>::max());
  status = rsmi_wrapper(rsmi_dev_xgmi_port_num_get, processor_handle, 0, &link_metrics->num_links,
                        link_to_dst_node);

  for (unsigned int i = 0; i < AMDSMI_MAX_NUM_XGMI_LINKS; i++) {
    memset(&link_metrics->links[i].bdf, 0xFF, sizeof(amdsmi_bdf_t));
    if (link_to_dst_node[i] != std::numeric_limits<uint16_t>::max()) {
      uint32_t node_id = link_to_dst_node[i];
      std::string node_symlink = "node" + std::to_string(node_id);
      std::string sysfs_base = "/sys/bus/pci/devices/";
      DIR* dir = opendir(sysfs_base.c_str());
      if (dir) {
        struct dirent* entry;
        while ((entry = readdir(dir)) != nullptr) {
          if (entry->d_type != DT_DIR && entry->d_type != DT_LNK) continue;
          std::string bdf = entry->d_name;
          if (bdf == "." || bdf == "..") continue;
          std::string symlink_path = sysfs_base + bdf + "/xgmi_hive_info/" + node_symlink;
          char buf[PATH_MAX] = {0};
          ssize_t len = readlink(symlink_path.c_str(), buf, sizeof(buf) - 1);
          if (len > 0) {
            buf[len] = '\0';
            std::string target(buf);
            size_t last_slash = target.find_last_of('/');
            std::string bdf_str =
                (last_slash != std::string::npos) ? target.substr(last_slash + 1) : target;
            // Parse BDF string: "dddd:bb:dd.f"
            uint64_t domain = 0;
            uint32_t bus = 0, device = 0, function = 0;
            if (sscanf(bdf_str.c_str(), "%4lx:%2x:%2x.%1x", &domain, &bus, &device, &function) ==
                4) {
              amdsmi_bdf_t dst_bdf = {};
              dst_bdf.domain_number = domain & 0xffffffffffff;
              dst_bdf.bus_number = static_cast<uint8_t>(bus) & 0xff;
              dst_bdf.device_number = static_cast<uint8_t>(device) & 0x1f;
              dst_bdf.function_number = static_cast<uint8_t>(function) & 0x07;
              link_metrics->links[i].bdf = dst_bdf;
            }
            break;  // Found, stop searching
          }
        }
        closedir(dir);
      }
    }
    link_metrics->links[i].read = metric_info.xgmi_read_data_acc[i];
    link_metrics->links[i].write = metric_info.xgmi_write_data_acc[i];
    link_metrics->links[i].link_type = AMDSMI_LINK_TYPE_XGMI;
    if (metric_info.xgmi_link_speed != std::numeric_limits<uint16_t>::max()) {
      link_metrics->links[i].bit_rate = metric_info.xgmi_link_speed;
    }
    if ((metric_info.xgmi_link_speed != std::numeric_limits<uint16_t>::max()) &&
        (metric_info.xgmi_link_width != std::numeric_limits<uint16_t>::max()))
      link_metrics->links[i].max_bandwidth =
          metric_info.xgmi_link_speed * metric_info.xgmi_link_width;
  }
  return AMDSMI_STATUS_SUCCESS;
}

// The link between a NIC and a GPU or another NIC. It is a property of the PCI topology, so the hop
// count has no meaning here and is set to UINT64_MAX when the caller asks for it. Returns nullopt
// when neither handle is a NIC, so the caller falls back to the GPU pair.
static std::optional<amdsmi_status_t> get_nic_link_type(
    amdsmi_processor_handle processor_handle_src, amdsmi_processor_handle processor_handle_dst,
    uint64_t* hops, amdsmi_link_type_t* type) {
  amd::smi::AMDSmiAINICDevice* src_nic = nullptr;
  amd::smi::AMDSmiAINICDevice* dst_nic = nullptr;
  const bool is_src_nic =
      (get_ainic_device_from_handle(processor_handle_src, &src_nic) == AMDSMI_STATUS_SUCCESS);
  const bool is_dst_nic =
      (get_ainic_device_from_handle(processor_handle_dst, &dst_nic) == AMDSMI_STATUS_SUCCESS);
  if (!is_src_nic && !is_dst_nic) {
    return std::nullopt;
  }

  // The relation is symmetric: ask from the NIC, whichever side it is.
  const auto nic = is_src_nic ? src_nic : dst_nic;
  const auto other_handle = is_src_nic ? processor_handle_dst : processor_handle_src;
  const auto other_nic = is_src_nic ? dst_nic : src_nic;

  uint64_t other_bdf = 0;
  if (other_nic != nullptr) {
    other_bdf = other_nic->bdf();
  } else {
    amdsmi_bdf_t gpu_bdf = {};
    const amdsmi_status_t status = amdsmi_get_gpu_device_bdf(other_handle, &gpu_bdf);
    if (status != AMDSMI_STATUS_SUCCESS) {
      return status;
    }
    other_bdf = gpu_bdf.as_uint;
  }

  smi_nic_link_type_t link = SMI_NIC_LINK_TYPE_UNKNOWN;
  const smi_nic_status_t nic_status = smi_topo_get_nic_link_type(
      amd::smi::AMDSmiSystem::getInstance().get_ainic_ctx(), nic->bdf(), other_bdf, &link);
  if (nic_status != SMI_NIC_STATUS_SUCCESS) {
    return amd::smi::ainic_to_amdsmi_status(nic_status);
  }

  *type = amd::smi::to_amdsmi_link_type(link);
  if (hops != nullptr) {
    *hops = std::numeric_limits<uint64_t>::max();
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_topo_get_link_type(amdsmi_processor_handle processor_handle_src,
                                          amdsmi_processor_handle processor_handle_dst,
                                          uint64_t* hops, amdsmi_link_type_t* type) {
  AMDSMI_CHECK_INIT();
  if (type == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  const auto nic_pair_status =
      get_nic_link_type(processor_handle_src, processor_handle_dst, hops, type);
  if (nic_pair_status.has_value()) {
    return nic_pair_status.value();
  }

  // Neither side is a NIC: a GPU pair. The hop count is optional for the caller.
  uint64_t gpu_hops = 0;
  uint64_t* hops_out = (hops != nullptr) ? hops : &gpu_hops;

  amd::smi::AMDSmiGPUDevice* src_device = nullptr;
  amd::smi::AMDSmiGPUDevice* dst_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle_src, &src_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  r = get_gpu_device_from_handle(processor_handle_dst, &dst_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  if (src_device->backend() || dst_device->backend()) {
    if (src_device == dst_device) {
      *hops_out = 0;
      *type = AMDSMI_LINK_TYPE_INTERNAL;
    } else {
      *hops_out = 1;
      *type = AMDSMI_LINK_TYPE_PCIE;
    }
    return AMDSMI_STATUS_SUCCESS;
  }
#endif
  // A device to itself is internal; rocm_smi would report it as a 2-hop PCIe peer.
  if (src_device->get_gpu_id() == dst_device->get_gpu_id()) {
    *hops_out = 0;
    *type = AMDSMI_LINK_TYPE_INTERNAL;
    return AMDSMI_STATUS_SUCCESS;
  }
  auto rstatus = rsmi_topo_get_link_type(src_device->get_gpu_id(), dst_device->get_gpu_id(),
                                         hops_out, reinterpret_cast<RSMI_IO_LINK_TYPE*>(type));
  return amd::smi::rsmi_to_amdsmi_status(rstatus);
}

amdsmi_status_t amdsmi_get_gpu_cpu_links(amdsmi_processor_handle processor_handle,
                                         uint32_t* num_cpu_links, amdsmi_cpu_link_t* cpu_links) {
  AMDSMI_CHECK_INIT();
  if (num_cpu_links == nullptr) return AMDSMI_STATUS_INVAL;

  amd::smi::AMDSmiGPUDevice* device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  if (device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  // Discover the raw KFD-level links with our own query-then-fetch, separate
  // from the caller's buffer: some raw entries get dropped below if their
  // NUMA node can't be resolved to a physical package, so the count the
  // caller sees (post-resolution) isn't known until every entry is checked.
  uint32_t raw_count = 0;
  auto rstatus = rsmi_topo_get_cpu_links(device->get_gpu_id(), &raw_count, nullptr);
  if (rstatus != RSMI_STATUS_SUCCESS) return amd::smi::rsmi_to_amdsmi_status(rstatus);

  std::vector<rsmi_cpu_link_t> rsmi_links(raw_count);
  if (raw_count > 0) {
    rstatus = rsmi_topo_get_cpu_links(device->get_gpu_id(), &raw_count, rsmi_links.data());
    if (rstatus != RSMI_STATUS_SUCCESS) return amd::smi::rsmi_to_amdsmi_status(rstatus);
    // raw_count may have changed since the first call (live topology, not a
    // snapshot); re-clamp so a shrunk count doesn't iterate the now-stale,
    // zeroed-out tail of rsmi_links below.
    rsmi_links.resize(std::min<size_t>(rsmi_links.size(), raw_count));
  }

  std::vector<amdsmi_cpu_link_t> resolved;
  resolved.reserve(rsmi_links.size());
  for (const auto& link : rsmi_links) {
    auto packages = amd::smi::AMDSmiSystem::getInstance().get_cpu_sockets_from_numa_node(
        static_cast<int32_t>(link.numa_node_id));
    if (packages.empty()) {
      std::ostringstream ss;
      ss << __PRETTY_FUNCTION__ << " | NUMA node " << link.numa_node_id
         << " did not resolve to a physical CPU package; dropping this CPU link";
      LOG_DEBUG(ss);
      continue;  // can't resolve this NUMA node to a physical package; drop it
    }
    amdsmi_cpu_link_t resolved_link{};
    resolved_link.package_id = packages[0];
    switch (link.type) {
      case RSMI_IOLINK_TYPE_XGMI:
        resolved_link.link_type = AMDSMI_LINK_TYPE_XGMI;
        break;
      case RSMI_IOLINK_TYPE_PCIEXPRESS:
        resolved_link.link_type = AMDSMI_LINK_TYPE_PCIE;
        break;
      default:
        resolved_link.link_type = AMDSMI_LINK_TYPE_UNKNOWN;
        break;
    }
    resolved.push_back(resolved_link);
  }

  uint32_t copy_count = std::min(static_cast<uint32_t>(resolved.size()), *num_cpu_links);
  for (uint32_t i = 0; i < copy_count && cpu_links != nullptr; i++) {
    cpu_links[i] = resolved[i];
  }
  *num_cpu_links = static_cast<uint32_t>(resolved.size());
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_is_P2P_accessible(amdsmi_processor_handle processor_handle_src,
                                         amdsmi_processor_handle processor_handle_dst,
                                         bool* accessible) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* src_device = nullptr;
  amd::smi::AMDSmiGPUDevice* dst_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle_src, &src_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  r = get_gpu_device_from_handle(processor_handle_dst, &dst_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  auto rstatus =
      rsmi_is_P2P_accessible(src_device->get_gpu_id(), dst_device->get_gpu_id(), accessible);
  return amd::smi::rsmi_to_amdsmi_status(rstatus);
}

amdsmi_status_t amdsmi_topo_get_p2p_status(amdsmi_processor_handle processor_handle_src,
                                           amdsmi_processor_handle processor_handle_dst,
                                           amdsmi_link_type_t* type, amdsmi_p2p_capability_t* cap) {
  AMDSMI_CHECK_INIT();
  if (type == nullptr || cap == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiGPUDevice* src_device = nullptr;
  amd::smi::AMDSmiGPUDevice* dst_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle_src, &src_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  r = get_gpu_device_from_handle(processor_handle_dst, &dst_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  auto rstatus = rsmi_topo_get_p2p_status(src_device->get_gpu_id(), dst_device->get_gpu_id(),
                                          reinterpret_cast<RSMI_IO_LINK_TYPE*>(type),
                                          reinterpret_cast<rsmi_p2p_capability_t*>(cap));
  return amd::smi::rsmi_to_amdsmi_status(rstatus);
}

amdsmi_status_t amdsmi_get_link_topology(amdsmi_processor_handle processor_handle_src,
                                         amdsmi_processor_handle processor_handle_dst,
                                         amdsmi_link_topology_t* topology_info) {
  AMDSMI_CHECK_INIT();

  if (topology_info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Keep defaults intact if a later query fails.
  *topology_info = {};
  topology_info->link_type = AMDSMI_LINK_TYPE_UNKNOWN;
  topology_info->link_status = AMDSMI_LINK_STATUS_DISABLED;

  amd::smi::AMDSmiGPUDevice* src_device = nullptr;
  amd::smi::AMDSmiGPUDevice* dst_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle_src, &src_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  r = get_gpu_device_from_handle(processor_handle_dst, &dst_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  uint32_t src_id = src_device->get_gpu_id();
  uint32_t dst_id = dst_device->get_gpu_id();

#ifdef ENABLE_WSL_BACKEND
  // WSL has no native sysfs topology; match amdsmi_topo_get_link_type.
  if (src_device->backend() || dst_device->backend()) {
    if (src_device == dst_device) {
      topology_info->link_type = AMDSMI_LINK_TYPE_INTERNAL;
      topology_info->fb_sharing = 1;
    } else {
      topology_info->link_type = AMDSMI_LINK_TYPE_PCIE;
      topology_info->num_hops = 1;
    }
    topology_info->link_status = AMDSMI_LINK_STATUS_ENABLED;
    return AMDSMI_STATUS_SUCCESS;
  }
#endif

  // Self pairs need no inter-device queries.
  if (src_id == dst_id) {
    topology_info->link_type = AMDSMI_LINK_TYPE_INTERNAL;
    topology_info->link_status = AMDSMI_LINK_STATUS_ENABLED;
    topology_info->fb_sharing = 1;
    return AMDSMI_STATUS_SUCCESS;
  }

  uint64_t hops = 0;
  RSMI_IO_LINK_TYPE rsmi_type = RSMI_IOLINK_TYPE_UNDEFINED;
  amdsmi_status_t status =
      amd::smi::rsmi_to_amdsmi_status(rsmi_topo_get_link_type(src_id, dst_id, &hops, &rsmi_type));
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  // Only PCIe and xGMI share enum values across the two APIs.
  amdsmi_link_type_t link_type;
  switch (rsmi_type) {
    case RSMI_IOLINK_TYPE_PCIEXPRESS:
      link_type = AMDSMI_LINK_TYPE_PCIE;
      break;
    case RSMI_IOLINK_TYPE_XGMI:
      link_type = AMDSMI_LINK_TYPE_XGMI;
      break;
    default:
      link_type = AMDSMI_LINK_TYPE_UNKNOWN;
      break;
  }

  uint64_t weight = 0;
  status = amd::smi::rsmi_to_amdsmi_status(rsmi_topo_get_link_weight(src_id, dst_id, &weight));
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  // A failed P2P query leaves fb_sharing at 0.
  uint8_t fb_sharing = 0;
  bool accessible = false;
  if (amd::smi::rsmi_to_amdsmi_status(rsmi_is_P2P_accessible(src_id, dst_id, &accessible)) ==
      AMDSMI_STATUS_SUCCESS) {
    fb_sharing = accessible ? 1 : 0;
  }

  topology_info->link_type = link_type;
  topology_info->num_hops = hops > 255 ? 255 : static_cast<uint8_t>(hops);  // clamp to uint8_t
  topology_info->weight = weight;
  // Host API parity, not link health or P2P access.
  topology_info->link_status = (link_type == AMDSMI_LINK_TYPE_UNKNOWN) ? AMDSMI_LINK_STATUS_DISABLED
                                                                       : AMDSMI_LINK_STATUS_ENABLED;
  topology_info->fb_sharing = fb_sharing;

  return AMDSMI_STATUS_SUCCESS;
}

// Compute Partition functions
// This API is deprecated, use amdsmi_get_gpu_accelerator_partition_profile() instead
amdsmi_status_t amdsmi_get_gpu_compute_partition(amdsmi_processor_handle processor_handle,
                                                 char* compute_partition, uint32_t len) {
  AMDSMI_CHECK_INIT();
  std::ostringstream ss;

  auto status =
      rsmi_wrapper(rsmi_dev_compute_partition_get, processor_handle, 0, compute_partition, len);
  ss << __PRETTY_FUNCTION__ << " |  rsmi_dev_compute_partition_get() returned: "
     << smi_amdgpu_get_status_string(status, false);
  LOG_INFO(ss);
  return status;
}

// This API is deprecated, use amdsmi_set_gpu_accelerator_partition_profile() instead
amdsmi_status_t amdsmi_set_gpu_compute_partition(
    amdsmi_processor_handle processor_handle, amdsmi_compute_partition_type_t compute_partition) {
  AMDSMI_CHECK_INIT();
  auto ret_resp = rsmi_wrapper(rsmi_dev_compute_partition_set, processor_handle, 0,
                               static_cast<rsmi_compute_partition_type_t>(compute_partition));
  return ret_resp;
}

// This API is deprecated, use amdsmi_get_gpu_accelerator_partition_mem_alloc_mode() instead
amdsmi_status_t amdsmi_get_gpu_compute_partition_mem_alloc_mode(
    amdsmi_processor_handle processor_handle, amdsmi_compute_partition_mem_alloc_mode_t* mode) {
  amdsmi_accelerator_partition_mem_alloc_mode_t* acc_mode;
  acc_mode = reinterpret_cast<amdsmi_accelerator_partition_mem_alloc_mode_t*>(mode);
  amdsmi_status_t status =
      amdsmi_get_gpu_accelerator_partition_mem_alloc_mode(processor_handle, acc_mode);
  return status;
}

amdsmi_status_t amdsmi_get_gpu_accelerator_partition_mem_alloc_mode(
    amdsmi_processor_handle processor_handle, amdsmi_accelerator_partition_mem_alloc_mode_t* mode) {
  AMDSMI_CHECK_INIT();
  if (mode == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  std::ostringstream ss;
  auto status = rsmi_wrapper(rsmi_dev_compute_partition_mem_alloc_mode_get, processor_handle, 0,
                             reinterpret_cast<rsmi_compute_partition_mem_alloc_mode_t*>(mode));
  ss << __PRETTY_FUNCTION__ << " | rsmi_dev_compute_partition_mem_alloc_mode_get() returned: "
     << smi_amdgpu_get_status_string(status, false);
  LOG_INFO(ss);
  return status;
}

// This API is deprecated, use amdsmi_set_gpu_accelerator_partition_mem_alloc_mode() instead
amdsmi_status_t amdsmi_set_gpu_compute_partition_mem_alloc_mode(
    amdsmi_processor_handle processor_handle, amdsmi_compute_partition_mem_alloc_mode_t mode) {
  amdsmi_accelerator_partition_mem_alloc_mode_t acc_mode;
  acc_mode = static_cast<amdsmi_accelerator_partition_mem_alloc_mode_t>(mode);
  amdsmi_status_t status =
      amdsmi_set_gpu_accelerator_partition_mem_alloc_mode(processor_handle, acc_mode);
  return status;
}

amdsmi_status_t amdsmi_set_gpu_accelerator_partition_mem_alloc_mode(
    amdsmi_processor_handle processor_handle, amdsmi_accelerator_partition_mem_alloc_mode_t mode) {
  AMDSMI_CHECK_INIT();
  if (mode != AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_CAPPING &&
      mode != AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_ALL) {
    return AMDSMI_STATUS_INVAL;
  }
  return rsmi_wrapper(rsmi_dev_compute_partition_mem_alloc_mode_set, processor_handle, 0,
                      static_cast<rsmi_compute_partition_mem_alloc_mode_t>(mode));
}

// Memory Partition functions
amdsmi_status_t amdsmi_get_gpu_memory_partition(amdsmi_processor_handle processor_handle,
                                                char* memory_partition, uint32_t len) {
  AMDSMI_CHECK_INIT();
  amdsmi_status_t ret =
      rsmi_wrapper(rsmi_dev_memory_partition_get, processor_handle, 0, memory_partition, len);
  return ret;
}

// This API is deprecated, use amdsmi_set_gpu_memory_partition_mode() instead
amdsmi_status_t amdsmi_set_gpu_memory_partition(amdsmi_processor_handle processor_handle,
                                                amdsmi_memory_partition_type_t mode) {
  AMDSMI_CHECK_INIT();
  return amdsmi_set_gpu_memory_partition_mode(processor_handle, mode);
}

amdsmi_status_t amdsmi_get_gpu_memory_partition_config(amdsmi_processor_handle processor_handle,
                                                       amdsmi_memory_partition_config_t* config) {
  AMDSMI_CHECK_INIT();
  std::ostringstream ss;
  if (config == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  *config = {};

  // initialization for devices which do not support partitions
  amdsmi_nps_caps_t flags = {};
  config->mp_mode = AMDSMI_MEMORY_PARTITION_UNKNOWN;

  // current memory partition
  constexpr uint32_t kCurrentPartitionSize = 5;
  char current_mem_partition[kCurrentPartitionSize] = {};
  std::string current_mem_partition_str = "N/A";
  amdsmi_status_t status = amdsmi_get_gpu_memory_partition(processor_handle, current_mem_partition,
                                                           kCurrentPartitionSize);
  ss << __PRETTY_FUNCTION__ << " | amdsmi_get_gpu_memory_partition() current_partition = |"
     << current_mem_partition << "|";
  LOG_DEBUG(ss);
  current_mem_partition_str = current_mem_partition;
  if (status == AMDSMI_STATUS_SUCCESS) {
    if (current_mem_partition_str == "NPS1") {
      config->mp_mode = AMDSMI_MEMORY_PARTITION_NPS1;
    } else if (current_mem_partition_str == "NPS2") {
      config->mp_mode = AMDSMI_MEMORY_PARTITION_NPS2;
    } else if (current_mem_partition_str == "NPS4") {
      config->mp_mode = AMDSMI_MEMORY_PARTITION_NPS4;
    } else if (current_mem_partition_str == "NPS8") {
      config->mp_mode = AMDSMI_MEMORY_PARTITION_NPS8;
    }
  }

  // Add memory partition capabilities here
  constexpr uint32_t kLenCapsSize = 30;
  char memory_caps[kLenCapsSize] = {};
  auto status_mem_caps = rsmi_wrapper(rsmi_dev_memory_partition_capabilities_get, processor_handle,
                                      0, memory_caps, kLenCapsSize);
  ss << __PRETTY_FUNCTION__ << " | rsmi_dev_memory_partition_capabilities_get Returning: "
     << smi_amdgpu_get_status_string(status_mem_caps, false)
     << " | Type: memory_partition_capabilities"
     << " | Data: " << memory_caps;
  LOG_DEBUG(ss);
  std::string memory_caps_str = "N/A";
  if (status_mem_caps == AMDSMI_STATUS_SUCCESS) {  // older kernels may not support this
    memory_caps_str = std::string(memory_caps);
    if (memory_caps_str.find("NPS1") != std::string::npos) {
      flags.nps_flags.nps1_cap = 1;
    }
    if (memory_caps_str.find("NPS2") != std::string::npos) {
      flags.nps_flags.nps2_cap = 1;
    }
    if (memory_caps_str.find("NPS4") != std::string::npos) {
      flags.nps_flags.nps4_cap = 1;
    }
    if (memory_caps_str.find("NPS8") != std::string::npos) {
      flags.nps_flags.nps8_cap = 1;
    }
  }
  config->partition_caps = flags;
  return status;
}
amdsmi_status_t amdsmi_set_gpu_memory_partition_mode(
    amdsmi_processor_handle processor_handle, amdsmi_memory_partition_type_t memory_partition) {
  AMDSMI_CHECK_INIT();
  if (memory_partition != AMDSMI_MEMORY_PARTITION_UNKNOWN &&
      memory_partition != AMDSMI_MEMORY_PARTITION_NPS1 &&
      memory_partition != AMDSMI_MEMORY_PARTITION_NPS2 &&
      memory_partition != AMDSMI_MEMORY_PARTITION_NPS4 &&
      memory_partition != AMDSMI_MEMORY_PARTITION_NPS8) {
    return AMDSMI_STATUS_INVAL;
  }
  std::ostringstream ss;
  std::lock_guard<std::mutex> g(myMutex);

  const uint32_t k256 = 256;
  char current_partition[k256];
  std::string current_partition_str = "UNKNOWN";
  std::string req_user_partition = "UNKNOWN";

  req_user_partition.clear();
  switch (memory_partition) {
    case AMDSMI_MEMORY_PARTITION_NPS1:
      req_user_partition = "NPS1";
      break;
    case AMDSMI_MEMORY_PARTITION_NPS2:
      req_user_partition = "NPS2";
      break;
    case AMDSMI_MEMORY_PARTITION_NPS4:
      req_user_partition = "NPS4";
      break;
    case AMDSMI_MEMORY_PARTITION_NPS8:
      req_user_partition = "NPS8";
      break;
    default:
      req_user_partition = "UNKNOWN";
      break;
  }
  rsmi_memory_partition_type_t rsmi_type;
  auto it = nps_amdsmi_to_RSMI.find(memory_partition);
  if (it != nps_amdsmi_to_RSMI.end()) {
    rsmi_type = it->second;
  } else if (it == nps_amdsmi_to_RSMI.end()) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_status_t ret = rsmi_wrapper(rsmi_dev_memory_partition_set, processor_handle, 0, rsmi_type);

  amdsmi_status_t ret_get =
      rsmi_wrapper(rsmi_dev_memory_partition_get, processor_handle, 0, current_partition, k256);

  if (ret_get == AMDSMI_STATUS_SUCCESS) {
    current_partition_str.clear();
    current_partition_str = current_partition;
  }

  ss << __PRETTY_FUNCTION__ << " | After attempting to set memory partition to "
     << req_user_partition << "\n"
     << " | Current memory partition is " << current_partition_str << "\n"
     << " | Returning: " << smi_amdgpu_get_status_string(ret, false)
     << " | User will need to reload driver in order to see a NPS mode change";
  LOG_INFO(ss);
  return ret;
}

// Accelerator Partition functions
amdsmi_status_t amdsmi_get_gpu_accelerator_partition_profile_config(
    amdsmi_processor_handle processor_handle,
    amdsmi_accelerator_partition_profile_config_t* profile_config) {
  AMDSMI_CHECK_INIT();
  if (!amd::smi::is_sudo_user()) {
    return AMDSMI_STATUS_NO_PERM;
  }
  std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << " | START ";
  // std::cout << ss.str() << std::endl;
  LOG_DEBUG(ss);

  if (profile_config == nullptr) {
    ss << __PRETTY_FUNCTION__ << " | profile_config is nullptr" << std::endl;
    LOG_ERROR(ss);
    return AMDSMI_STATUS_INVAL;
  }

  *profile_config = {};

  // Initialize values
  amdsmi_status_t return_status = AMDSMI_STATUS_NOT_SUPPORTED;
  amdsmi_status_t status = AMDSMI_STATUS_NOT_SUPPORTED;
  profile_config->default_profile_index = 0;
  profile_config->num_profiles = 0;
  profile_config->num_resource_profiles = 0;
  profile_config->resource_profiles->profile_index = 0;
  profile_config->resource_profiles->resource_type = AMDSMI_ACCELERATOR_MAX;
  profile_config->resource_profiles->partition_resource = 0;
  profile_config->resource_profiles->num_partitions_share_resource = 0;
  amdsmi_nps_caps_t flags = {};

  ss << __PRETTY_FUNCTION__ << " | 1";
  // std::cout << ss.str() << std::endl;
  LOG_DEBUG(ss);

  // get supported xcp_configs (this will tell use # of profiles/index's)
  // /sys/class/drm/../device/compute_partition_config/supported_xcp_configs
  // otherwise fall back to use /sys/class/drm/../device/available_compute_partition
  // ex. SPX, DPX, QPX, CPX
  std::string accelerator_caps_str = "N/A";
  constexpr uint32_t kLenXCPConfigSize = 30;
  char supported_xcp_configs[kLenXCPConfigSize] = {};
  bool use_xcp_config = false;
  return_status = rsmi_wrapper(rsmi_dev_compute_partition_supported_xcp_configs_get,
                               processor_handle, 0, supported_xcp_configs, kLenXCPConfigSize);
  if (return_status == AMDSMI_STATUS_SUCCESS) {
    accelerator_caps_str.clear();
    accelerator_caps_str = std::string(supported_xcp_configs);
    accelerator_caps_str = amd::smi::trimAllWhiteSpace(accelerator_caps_str);
    use_xcp_config = true;
  } else {  // initialize what we can
    ss << __PRETTY_FUNCTION__ << "\n | rsmi_dev_compute_partition_supported_xcp_configs_get()"
       << " returned: " << smi_amdgpu_get_status_string(return_status, false)
       << "\n | Defaulting to use rsmi_dev_compute_partition_capabilities_get";
    // std::cout << ss.str() << std::endl;
    LOG_DEBUG(ss);
    return_status = rsmi_wrapper(rsmi_dev_compute_partition_capabilities_get, processor_handle, 0,
                                 supported_xcp_configs, kLenXCPConfigSize);
    if (return_status == AMDSMI_STATUS_SUCCESS) {
      accelerator_caps_str.clear();
      accelerator_caps_str = std::string(supported_xcp_configs);
      accelerator_caps_str = amd::smi::trimAllWhiteSpace(accelerator_caps_str);
    } else {
      ss << __PRETTY_FUNCTION__ << "\n | rsmi_dev_compute_partition_capabilities_get() failed, "
         << "likely due to feature not supported"
         << "\n | Returning: " << smi_amdgpu_get_status_string(return_status, false);
      // std::cout << ss.str() << std::endl;
      LOG_DEBUG(ss);
      return return_status;
    }
  }

  ss << __PRETTY_FUNCTION__
     << (use_xcp_config ? "\n | Used rsmi_dev_compute_partition_supported_xcp_configs_get()"
                        : "\n | Used rsmi_dev_compute_partition_capabilities_get()")
     << "\n | Returning: " << smi_amdgpu_get_status_string(return_status, false) << "\n | Type: "
     << (use_xcp_config
             ? amd::smi::Device::get_type_string(amd::smi::kDevSupportedXcpConfigs)
             : amd::smi::Device::get_type_string(amd::smi::kDevAvailableComputePartition))
     << "\n | Data: " << accelerator_caps_str;
  // std::cout << ss.str() << std::endl;
  LOG_DEBUG(ss);
  if (accelerator_caps_str.find("SPX") != std::string::npos) {
    profile_config->profiles[profile_config->num_profiles].profile_type =
        AMDSMI_ACCELERATOR_PARTITION_SPX;
    profile_config->profiles[profile_config->num_profiles].num_partitions = 1;
    profile_config->profiles[profile_config->num_profiles].profile_index =
        profile_config->num_profiles;
    // default all memory partition caps to 0
    profile_config->profiles[profile_config->num_profiles].memory_caps = flags;
    profile_config->num_profiles++;
  }
  if (accelerator_caps_str.find("DPX") != std::string::npos) {
    profile_config->profiles[profile_config->num_profiles].profile_type =
        AMDSMI_ACCELERATOR_PARTITION_DPX;
    profile_config->profiles[profile_config->num_profiles].num_partitions = 2;
    profile_config->profiles[profile_config->num_profiles].profile_index =
        profile_config->num_profiles;
    // default all memory partition caps to 0
    profile_config->profiles[profile_config->num_profiles].memory_caps = flags;
    profile_config->num_profiles++;
  }
  if (accelerator_caps_str.find("TPX") != std::string::npos) {
    profile_config->profiles[profile_config->num_profiles].profile_type =
        AMDSMI_ACCELERATOR_PARTITION_TPX;
    profile_config->profiles[profile_config->num_profiles].num_partitions = 3;
    profile_config->profiles[profile_config->num_profiles].profile_index =
        profile_config->num_profiles;
    // default all memory partition caps to 0
    profile_config->profiles[profile_config->num_profiles].memory_caps = flags;
    profile_config->num_profiles++;
  }
  if (accelerator_caps_str.find("QPX") != std::string::npos) {
    profile_config->profiles[profile_config->num_profiles].profile_type =
        AMDSMI_ACCELERATOR_PARTITION_QPX;
    profile_config->profiles[profile_config->num_profiles].num_partitions = 4;
    profile_config->profiles[profile_config->num_profiles].profile_index =
        profile_config->num_profiles;
    // default all memory partition caps to 0
    profile_config->profiles[profile_config->num_profiles].memory_caps = flags;
    profile_config->num_profiles++;
  }
  if (accelerator_caps_str.find("CPX") != std::string::npos) {
    profile_config->profiles[profile_config->num_profiles].profile_type =
        AMDSMI_ACCELERATOR_PARTITION_CPX;
    // Note: # of XCDs is max # of partitions CPX supports
    uint16_t tmp_xcd_count = 0;
    status = rsmi_wrapper(rsmi_dev_metrics_xcd_counter_get, processor_handle, 0, &tmp_xcd_count);
    profile_config->profiles[profile_config->num_profiles].num_partitions = 0;  // default to 0
    if (status == AMDSMI_STATUS_SUCCESS) {
      profile_config->profiles[profile_config->num_profiles].num_partitions = tmp_xcd_count;
    }
    profile_config->profiles[profile_config->num_profiles].profile_index =
        profile_config->num_profiles;
    // default all memory partition caps to 0
    profile_config->profiles[profile_config->num_profiles].memory_caps = flags;
    profile_config->num_profiles++;
  }

  ss << __PRETTY_FUNCTION__ << " | 2";
  // std::cout << ss.str() << std::endl;
  LOG_DEBUG(ss);
  auto resource_index = 0;
  // get resource info for each profile
  for (auto i = 0U; i < profile_config->num_profiles; i++) {
    profile_config->profiles[i].num_resources = 0;  // start at 0 resources and increment
    auto it = partition_types_map.find(profile_config->profiles[i].profile_type);
    std::string partition_type_str = "UNKNOWN";
    if (it != partition_types_map.end()) {
      partition_type_str.clear();
      partition_type_str = it->second;
    }
    auto it3 = accelerator_to_RSMI.find(profile_config->profiles[i].profile_type);
    rsmi_compute_partition_type_t rsmi_partition_type = RSMI_COMPUTE_PARTITION_INVALID;
    if (it3 == accelerator_to_RSMI.end()) {
      ss << __PRETTY_FUNCTION__ << " | reached end of map\n";
      LOG_DEBUG(ss);
      continue;
    } else {
      rsmi_partition_type = it3->second;
    }
    status = rsmi_wrapper(rsmi_dev_compute_partition_xcp_config_set, processor_handle, 0,
                          rsmi_partition_type);
    ss << __PRETTY_FUNCTION__ << "\n | profile_num:  " << i
       << "\n | profile_type: " << partition_type_str
       << "\n | rsmi_dev_compute_partition_xcp_config_set(" << partition_type_str
       << ") Returning: " << smi_amdgpu_get_status_string(status, false)
       << "\n | Type: " << amd::smi::Device::get_type_string(amd::smi::kDevSupportedXcpConfigs)
       << "\n | Data: " << "N/A";
    // std::cout << ss.str() << std::endl;
    LOG_DEBUG(ss);

    // 1) get memory caps for each profile
    /**
     * rsmi_status_t rsmi_dev_compute_partition_supported_nps_configs_get(uint32_t dv_ind, char
     * *supported_configs, uint32_t len);
     */
    constexpr uint32_t kLenNPSConfigSize = 30;
    char supported_nps_configs[kLenNPSConfigSize] = {};
    std::string supported_nps_caps_str = "N/A";
    status = rsmi_wrapper(rsmi_dev_compute_partition_supported_nps_configs_get, processor_handle, 0,
                          supported_nps_configs, kLenNPSConfigSize);
    if (status == AMDSMI_STATUS_SUCCESS) {
      supported_nps_caps_str.clear();
      supported_nps_caps_str = std::string(supported_nps_configs);
    }
    if (supported_nps_caps_str.find("NPS1") != std::string::npos) {
      profile_config->profiles[i].memory_caps.nps_flags.nps1_cap = 1;
    }
    if (supported_nps_caps_str.find("NPS2") != std::string::npos) {
      profile_config->profiles[i].memory_caps.nps_flags.nps2_cap = 1;
    }
    if (supported_nps_caps_str.find("NPS4") != std::string::npos) {
      profile_config->profiles[i].memory_caps.nps_flags.nps4_cap = 1;
    }
    if (supported_nps_caps_str.find("NPS8") != std::string::npos) {
      profile_config->profiles[i].memory_caps.nps_flags.nps8_cap = 1;
    }
    // 2) get resource profiles
    for (auto r = static_cast<int>(RSMI_ACCELERATOR_XCC);
         r < static_cast<int>(RSMI_ACCELERATOR_MAX); r++) {
      rsmi_accelerator_partition_resource_type_t type =
          static_cast<rsmi_accelerator_partition_resource_type_t>(r);
      rsmi_accelerator_partition_resource_profile_t profile = {};
      if (resource_index >= AMDSMI_MAX_CP_PROFILE_RESOURCES) {
        break;
      }
      profile_config->resource_profiles[resource_index].resource_type = AMDSMI_ACCELERATOR_MAX;
      status = rsmi_wrapper(rsmi_dev_compute_partition_resource_profile_get, processor_handle, 0,
                            &type, &profile);
      if (status == AMDSMI_STATUS_SUCCESS) {
        uint32_t inc_res_profile = profile_config->num_resource_profiles + 1;
        if (inc_res_profile < static_cast<uint32_t>(RSMI_ACCELERATOR_MAX)) {
          profile_config->num_resource_profiles = inc_res_profile;
        }
        profile_config->resource_profiles[resource_index].profile_index = i;
        profile_config->resource_profiles[resource_index].resource_type =
            static_cast<amdsmi_accelerator_partition_resource_type_t>(type);
        profile_config->resource_profiles[resource_index].partition_resource =
            profile.partition_resource;
        profile_config->resource_profiles[resource_index].num_partitions_share_resource =
            profile.num_partitions_share_resource;
        auto it3 = resource_types_map.find(
            profile_config->resource_profiles[resource_index].resource_type);
        std::string resource_type_str = "UNKNOWN";
        if (it3 != resource_types_map.end()) {
          resource_type_str.clear();
          resource_type_str = it3->second;
        }
        ss << __PRETTY_FUNCTION__ << " | profile_debug 1 "
           << "\n profile type: " << partition_type_str << "\n resource_index: " << resource_index
           << "\n profile_index: " << i << "\n resource_type: " << resource_type_str
           << "\n partition_resource: " << profile.partition_resource
           << "\n num_partitions_share_resource: " << profile.num_partitions_share_resource
           << std::endl;
        LOG_DEBUG(ss);
        resource_index += 1;

        uint32_t inc_resources = profile_config->profiles[i].num_resources + 1;
        if (inc_resources < static_cast<uint32_t>(RSMI_ACCELERATOR_MAX)) {
          profile_config->profiles[i].num_resources = inc_resources;
        }
        ss << __PRETTY_FUNCTION__ << " | profile_debug 2 "
           << "\n profile_config->profiles[i].num_resources: "
           << profile_config->profiles[i].num_resources << std::endl;
        // std::cout << ss.str() << std::endl;
        LOG_DEBUG(ss);
      }

      it = partition_types_map.find(profile_config->profiles[i].profile_type);
      partition_type_str = "UNKNOWN";
      if (it != partition_types_map.end()) {
        partition_type_str.clear();
        partition_type_str = it->second;
      }
      auto it2 =
          resource_types_map.find(static_cast<amdsmi_accelerator_partition_resource_type_t>(type));
      std::string resource_type_str = "UNKNOWN";
      if (it2 != resource_types_map.end()) {
        resource_type_str.clear();
        resource_type_str = it2->second;
      }
      auto current_resource_idx = (resource_index >= 1) ? resource_index - 1 : 0;
      std::string nps_caps = "N/A";
      if (profile_config->profiles[i].memory_caps.nps_flags.nps1_cap == 1) {
        if (nps_caps == "N/A") {
          nps_caps.clear();
          nps_caps = "NPS1";
        } else {
          nps_caps += ", NPS1";
        }
      }
      if (profile_config->profiles[i].memory_caps.nps_flags.nps2_cap == 1) {
        if (nps_caps == "N/A") {
          nps_caps.clear();
          nps_caps = "NPS2";
        } else {
          nps_caps += ", NPS2";
        }
      }
      if (profile_config->profiles[i].memory_caps.nps_flags.nps4_cap == 1) {
        if (nps_caps == "N/A") {
          nps_caps.clear();
          nps_caps = "NPS4";
        } else {
          nps_caps += ", NPS4";
        }
      }
      if (profile_config->profiles[i].memory_caps.nps_flags.nps8_cap == 1) {
        if (nps_caps == "N/A") {
          nps_caps.clear();
          nps_caps = "NPS8";
        } else {
          nps_caps += ", NPS8";
        }
      }
      ss << __PRETTY_FUNCTION__ << " | Detailed output"
         << "\n | profile_config->num_profiles: " << profile_config->num_profiles
         << "\n | profile_num (i):  " << i << "\n | resource_num (r): " << r
         << "\n | current_resource_idx: " << current_resource_idx
         << "\n | profile_config->resource_profiles[current_resource_idx].profile_index: "
         << profile_config->resource_profiles[current_resource_idx].profile_index
         << "\n | profile_config->profiles[i].memory_caps: " << nps_caps
         << "\n***********************************************"
         << "\n | profile_config->profiles[i].num_resources: "
         << profile_config->profiles[i].num_resources
         << "\n***********************************************"
         << "\n | profile_type: " << partition_type_str
         << "\n | resource_type: " << resource_type_str
         << "\n | partition_resource: " << profile.partition_resource
         << "\n | num_partitions_share_resource: " << profile.num_partitions_share_resource
         << "\n | profile_config->num_resource_profiles: " << profile_config->num_resource_profiles
         << "\n | rsmi_dev_compute_partition_resource_profile_get(" << resource_type_str
         << ") Returning: " << smi_amdgpu_get_status_string(status, false)
         << "\n | Type: " << amd::smi::Device::get_type_string(amd::smi::kDevSupportedXcpConfigs)
         << "\n";
      // std::cout << ss.str() << std::endl;
      LOG_DEBUG(ss);
    }  // END resources loop
  }  // END profile loop

  int res_ind = 0;
  for (uint32_t i = 0; i < profile_config->num_profiles; i++) {
    auto current_profile = profile_config->profiles[i];
    std::string profile_type_str = "N/A";
    if (current_profile.profile_type == AMDSMI_ACCELERATOR_PARTITION_SPX) {
      profile_type_str = "SPX";
    } else if (current_profile.profile_type == AMDSMI_ACCELERATOR_PARTITION_DPX) {
      profile_type_str = "DPX";
    } else if (current_profile.profile_type == AMDSMI_ACCELERATOR_PARTITION_TPX) {
      profile_type_str = "TPX";
    } else if (current_profile.profile_type == AMDSMI_ACCELERATOR_PARTITION_QPX) {
      profile_type_str = "QPX";
    } else if (current_profile.profile_type == AMDSMI_ACCELERATOR_PARTITION_CPX) {
      profile_type_str = "CPX";
    }

    std::string nps_caps_str = "";
    if ((current_profile.memory_caps.nps_flags.nps1_cap == 0 &&
         current_profile.memory_caps.nps_flags.nps2_cap == 0 &&
         current_profile.memory_caps.nps_flags.nps4_cap == 0 &&
         current_profile.memory_caps.nps_flags.nps8_cap == 0)) {
      nps_caps_str = "N/A";
    } else {
      nps_caps_str.clear();
      if (current_profile.memory_caps.nps_flags.nps1_cap) {
        (nps_caps_str.empty()) ? nps_caps_str += "NPS1" : nps_caps_str += ", NPS1";
      }
      if (current_profile.memory_caps.nps_flags.nps2_cap) {
        (nps_caps_str.empty()) ? nps_caps_str += "NPS2" : nps_caps_str += ", NPS2";
      }
      if (current_profile.memory_caps.nps_flags.nps4_cap) {
        (nps_caps_str.empty()) ? nps_caps_str += "NPS4" : nps_caps_str += ", NPS4";
      }
      if (current_profile.memory_caps.nps_flags.nps8_cap) {
        (nps_caps_str.empty()) ? nps_caps_str += "NPS8" : nps_caps_str += ", NPS8";
      }
    }

    ss << __PRETTY_FUNCTION__ << " | profile_debug; after compiling info p1 "
       << "\n\t**profile_config.profiles[" << i << "]:\n"
       << "\t\tprofile_type: " << profile_type_str
       << "\n\t\tnum_partitions: " << current_profile.num_partitions
       << "\n\t\tmemory_caps: " << nps_caps_str
       << "\n\t\tcurrent_profile.num_resources: " << current_profile.num_resources << std::endl;
    // std::cout << ss.str() << std::endl;
    LOG_DEBUG(ss);

    for (uint32_t j = 0; j < current_profile.num_resources; j++) {
      auto rp = profile_config->resource_profiles[res_ind];

      auto it2 = resource_types_map.find(rp.resource_type);
      std::string resource_type_str = "UNKNOWN";
      if (it2 != resource_types_map.end()) {
        resource_type_str.clear();
        resource_type_str = it2->second;
      }
      ss << __PRETTY_FUNCTION__ << " | profile_debug; after compiling info p2 "
         << "\n\t\t\tprofile_index: " << current_profile.profile_index
         << "\n\t\t\tres_ind: " << res_ind << "\n\t\t\tprofile_config.resource_profiles[" << res_ind
         << "].resource_type: " << resource_type_str << "\n\t\t\tprofile_config.resource_profiles["
         << res_ind << "].partition_resource: " << rp.partition_resource
         << "\n\t\t\tprofile_config.resource_profiles[" << res_ind
         << "].num_partitions_share_resource: " << rp.num_partitions_share_resource << std::endl;
      LOG_DEBUG(ss);
      res_ind++;
    }
  }
  ss << __PRETTY_FUNCTION__ << " | END returning "
     << smi_amdgpu_get_status_string(return_status, false);
  // std::cout << ss.str() << std::endl;
  LOG_INFO(ss);

  return return_status;
}

amdsmi_status_t amdsmi_get_gpu_accelerator_partition_profile(
    amdsmi_processor_handle processor_handle, amdsmi_accelerator_partition_profile_t* profile,
    uint32_t* partition_id) {
  std::ostringstream ss;
  AMDSMI_CHECK_INIT();
  if (profile == nullptr || partition_id == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // initialization for devices which do not support partitions
  profile->num_partitions = std::numeric_limits<uint32_t>::max();
  profile->profile_type = AMDSMI_ACCELERATOR_PARTITION_INVALID;
  *partition_id = {0};
  profile->profile_index = std::numeric_limits<uint32_t>::max();
  profile->num_resources = 0;

  amdsmi_nps_caps_t flags = {};
  profile->memory_caps = flags;

  // TODO(amdsmi_team): add resources here ^
  auto tmp_partition_id = uint32_t(0);
  amdsmi_status_t status = AMDSMI_STATUS_NOT_SUPPORTED;

  // TODO(amdsmi_team): should we do fallback?
  // Info doesn't populate properly if missing other files - CLI FIX?
  // Reason: older kernels do not support xcp_configs

  // get supported xcp_configs (this will tell use # of profiles/index's)
  // /sys/class/drm/../device/compute_partition_config/supported_xcp_configs
  // otherwise fall back to use /sys/class/drm/../device/available_compute_partition
  // ex. SPX, DPX, QPX, CPX
  // Depending on what is available, we can determine the profile index
  // ex. SPX = 0, DPX = 1, QPX = 2, CPX = 3; other devices may have different values
  std::string accelerator_capabilities = "N/A";
  constexpr uint32_t kLenXCPConfigSize = 30;
  char supported_xcp_configs[kLenXCPConfigSize] = {};
  bool use_xcp_config = false;
  status = rsmi_wrapper(rsmi_dev_compute_partition_supported_xcp_configs_get, processor_handle, 0,
                        supported_xcp_configs, kLenXCPConfigSize);
  if (status == AMDSMI_STATUS_SUCCESS) {
    accelerator_capabilities.clear();
    accelerator_capabilities = std::string(supported_xcp_configs);
    accelerator_capabilities = amd::smi::trimAllWhiteSpace(accelerator_capabilities);
    use_xcp_config = true;
  }

  ss << __PRETTY_FUNCTION__
     << (use_xcp_config ? "\n | Used rsmi_dev_compute_partition_supported_xcp_configs_get()"
                        : "\n | Used rsmi_dev_compute_partition_capabilities_get()")
     << "\n | Returned: " << smi_amdgpu_get_status_string(status, false) << "\n | Type: "
     << (use_xcp_config
             ? amd::smi::Device::get_type_string(amd::smi::kDevSupportedXcpConfigs)
             : amd::smi::Device::get_type_string(amd::smi::kDevAvailableComputePartition))
     << "\n | Data: " << accelerator_capabilities;

  // std::cout << ss.str() << std::endl;
  LOG_DEBUG(ss);

  // get index by comma and place into a string vector
  char delimiter = ',';
  std::stringstream ss_obj(accelerator_capabilities);
  std::string temp;
  std::vector<std::string> tokens;
  while (getline(ss_obj, temp, delimiter)) {
    temp = amd::smi::trimAllWhiteSpace(temp);
    tokens.push_back(temp);
  }

  // hold all current available compute partition values within tokens vector
  std::ostringstream ss_1;
  std::copy(std::begin(tokens), std::end(tokens), amd::smi::make_ostream_joiner(&ss_1, ", "));

  constexpr uint32_t kCurrentPartitionSize = 16;
  char current_partition[kCurrentPartitionSize] = {0};
  std::string current_partition_str = "N/A";
  amdsmi_status_t compute_status =
      amdsmi_get_gpu_compute_partition(processor_handle, current_partition, kCurrentPartitionSize);
  ss << __PRETTY_FUNCTION__ << " | amdsmi_get_gpu_compute_partition() current_partition = |"
     << current_partition << "|";
  LOG_DEBUG(ss);
  current_partition_str = current_partition;
  if (compute_status == AMDSMI_STATUS_SUCCESS) {
    // 1) get profile index from
    // /sys/class/drm/../device/compute_partition_config/supported_xcp_configs
    if (current_partition_str == "SPX" || current_partition_str == "DPX" ||
        current_partition_str == "TPX" || current_partition_str == "QPX" ||
        current_partition_str == "CPX") {
      // get index according to supported_xcp_configs, separated by commas
      if (accelerator_capabilities.find(current_partition_str) != std::string::npos) {
        auto it = std::find(tokens.begin(), tokens.end(), current_partition_str);
        if (it != tokens.end()) {
          profile->profile_index = static_cast<uint32_t>(std::distance(tokens.begin(), it));
        }
      }
    }

    // 2) get profile type from /sys/class/drm/../device/current_compute_partition
    if (current_partition_str == "SPX") {
      profile->profile_type = AMDSMI_ACCELERATOR_PARTITION_SPX;
    } else if (current_partition_str == "DPX") {
      profile->profile_type = AMDSMI_ACCELERATOR_PARTITION_DPX;
    } else if (current_partition_str == "TPX") {
      profile->profile_type = AMDSMI_ACCELERATOR_PARTITION_TPX;
    } else if (current_partition_str == "QPX") {
      profile->profile_type = AMDSMI_ACCELERATOR_PARTITION_QPX;
    } else if (current_partition_str == "CPX") {
      profile->profile_type = AMDSMI_ACCELERATOR_PARTITION_CPX;
    } else {
      profile->profile_type = AMDSMI_ACCELERATOR_PARTITION_INVALID;
    }
  } else {
    profile->profile_type = AMDSMI_ACCELERATOR_PARTITION_INVALID;
    current_partition_str.clear();
    current_partition_str = "N/A";
  }

  amdsmi_gpu_metrics_t metric_info = {};
  status = amdsmi_get_gpu_metrics_info(processor_handle, &metric_info);
  if (status == AMDSMI_STATUS_SUCCESS &&
      metric_info.num_partition != std::numeric_limits<uint16_t>::max()) {
    profile->num_partitions = metric_info.num_partition;
  } else {
    // calculate current partition's number of partitions another way
    if (profile->profile_type == AMDSMI_ACCELERATOR_PARTITION_SPX) {
      profile->num_partitions = 1;
    } else if (profile->profile_type == AMDSMI_ACCELERATOR_PARTITION_DPX) {
      profile->num_partitions = 2;
    } else if (profile->profile_type == AMDSMI_ACCELERATOR_PARTITION_TPX) {
      profile->num_partitions = 3;
    } else if (profile->profile_type == AMDSMI_ACCELERATOR_PARTITION_QPX) {
      profile->num_partitions = 4;
    } else if (profile->profile_type == AMDSMI_ACCELERATOR_PARTITION_CPX) {
      // Note: # of XCDs is max # of partitions CPX supports
      uint16_t tmp_xcd_count = 0;
      amdsmi_status_t xcd_status = amdsmi_get_gpu_xcd_counter(processor_handle, &tmp_xcd_count);
      if (xcd_status == AMDSMI_STATUS_SUCCESS) {
        profile->num_partitions = tmp_xcd_count;
      }
    }
  }

  status = rsmi_wrapper(rsmi_dev_partition_id_get, processor_handle, 0, &tmp_partition_id);
  const uint32_t partition_num = 0;  // Each partition should show the their respective
                                     // partition_id at position 0 of the array.
                                     // We are no longer populating only the primary partition
                                     // for BM/Guest.

  if (status == AMDSMI_STATUS_SUCCESS) {
    partition_id[partition_num] = tmp_partition_id;
  }

  std::ostringstream ss_2;
  ss_2 << partition_id[0];

  auto it_profile_type = partition_types_map.find(profile->profile_type);
  std::string partition_type_str = "N/A";
  if (it_profile_type != partition_types_map.end()) {
    partition_type_str.clear();
    partition_type_str = it_profile_type->second;
  }
  ss << __PRETTY_FUNCTION__ << " | Num_partitions: " << profile->num_partitions
     << "; profile->profile_type: " << profile->profile_type << " (" << partition_type_str << ")"
     << "; partition_id: " << ss_2.str() << "\n";
  LOG_DEBUG(ss);

  // Add memory partition capabilities here
  constexpr uint32_t kLenCapsSize = 30;
  char memory_caps[kLenCapsSize] = {};
  status = rsmi_wrapper(rsmi_dev_memory_partition_capabilities_get, processor_handle, 0,
                        memory_caps, kLenCapsSize);
  ss << __PRETTY_FUNCTION__ << " | rsmi_dev_memory_partition_capabilities_get Returning: "
     << smi_amdgpu_get_status_string(status, false) << " | Type: memory_partition_capabilities"
     << " | Data: " << memory_caps;
  LOG_DEBUG(ss);
  std::string memory_caps_str = "N/A";
  if (status == AMDSMI_STATUS_SUCCESS) {
    memory_caps_str = std::string(memory_caps);
    if (memory_caps_str.find("NPS1") != std::string::npos) {
      flags.nps_flags.nps1_cap = 1;
    }
    if (memory_caps_str.find("NPS2") != std::string::npos) {
      flags.nps_flags.nps2_cap = 1;
    }
    if (memory_caps_str.find("NPS4") != std::string::npos) {
      flags.nps_flags.nps4_cap = 1;
    }
    if (memory_caps_str.find("NPS8") != std::string::npos) {
      flags.nps_flags.nps8_cap = 1;
    }
  }
  profile->memory_caps = flags;

  ss << __PRETTY_FUNCTION__ << " | END returning "
     << smi_amdgpu_get_status_string(compute_status, false) << "\n"
     << " | accelerator_capabilities: " << accelerator_capabilities << "\n"
     << " | current_partition_str: " << current_partition_str << "\n"
     << " | std::vector<std::string> tokens: " << ss_1.str() << "\n"
     << " | profile->num_partitions: " << profile->num_partitions << "\n"
     << " | profile->profile_type: " << partition_type_str << "\n"
     << " | profile->profile_index: " << profile->profile_index << "\n"
     << " | profile->num_resources: " << profile->num_resources << "\n"
     << " | profile->memory_caps: "
     << "\n"
     << " | nps1_cap: " << profile->memory_caps.nps_flags.nps1_cap << "\n"
     << " | nps2_cap: " << profile->memory_caps.nps_flags.nps2_cap << "\n"
     << " | nps4_cap: " << profile->memory_caps.nps_flags.nps4_cap << "\n"
     << " | nps8_cap: " << profile->memory_caps.nps_flags.nps8_cap << "\n"
     << " | partition_id: " << ss_2.str();
  LOG_INFO(ss);

  return compute_status;  // only return status from amdsmi_get_gpu_compute_partition
                          // as this is the only function that can fail
                          // if the device does not support partitions
}

amdsmi_status_t amdsmi_set_gpu_accelerator_partition_profile(
    amdsmi_processor_handle processor_handle, uint32_t profile_index) {
  AMDSMI_CHECK_INIT();
  std::ostringstream ss;
  amdsmi_accelerator_partition_profile_config_t config;
  amdsmi_status_t status =
      amdsmi_get_gpu_accelerator_partition_profile_config(processor_handle, &config);

  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  std::map<uint32_t, amdsmi_accelerator_partition_type_t> mp_prof_indx_to_accel_type;

  ss << __PRETTY_FUNCTION__ << " | Invalid profile_index: " << profile_index
     << "\n| Max profile_index: " << config.num_profiles - 1
     << "\n| config.num_profiles: " << config.num_profiles << "\n| profile_index: " << profile_index
     << "\n| Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_INVAL, false);
  // std::cout << ss.str() << std::endl;
  LOG_DEBUG(ss);
  if (profile_index >= config.num_profiles) {
    ss << __PRETTY_FUNCTION__ << " | Invalid profile_index: " << profile_index
       << "\n| Max profile_index: " << config.num_profiles - 1
       << "\n| Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_INVAL, false);
    // std::cout << ss.str() << std::endl;
    LOG_DEBUG(ss);
    return AMDSMI_STATUS_INVAL;
  }

  for (uint32_t i = 0; i < config.num_profiles; i++) {
    auto it = partition_types_map.find(config.profiles[i].profile_type);
    std::string partition_type_str = "N/A";
    if (it != partition_types_map.end()) {
      partition_type_str.clear();
      partition_type_str = it->second;
    }

    ss << __PRETTY_FUNCTION__ << " | "
       << "config.profiles[" << i
       << "].profile_type: " << static_cast<int>(config.profiles[i].profile_type) << "\n"
       << "| config.profiles[" << i << "].profile_type (str): " << partition_type_str << "\n"
       << "| config.profiles[" << i
       << "].profile_index: " << static_cast<int>(config.profiles[i].profile_index) << "\n";
    // std::cout << ss.str() << std::endl;
    LOG_DEBUG(ss);
    mp_prof_indx_to_accel_type[config.profiles[i].profile_index] = config.profiles[i].profile_type;
  }
  auto return_status = amdsmi_set_gpu_compute_partition(
      processor_handle,
      static_cast<amdsmi_compute_partition_type_t>(mp_prof_indx_to_accel_type[profile_index]));
  ss << __PRETTY_FUNCTION__ << " | User requested profile_index: " << profile_index
     << "\n| Accelerator Type: "
     << partition_types_map.at(mp_prof_indx_to_accel_type[profile_index])
     << "\n| Returning: " << smi_amdgpu_get_status_string(return_status, false);
  // std::cout << ss.str() << std::endl;
  LOG_INFO(ss);
  return return_status;
}

// TODO(bliu) : other xgmi related information
amdsmi_status_t amdsmi_get_xgmi_info(amdsmi_processor_handle processor_handle,
                                     amdsmi_xgmi_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) return AMDSMI_STATUS_INVAL;
  // Only xgmi_hive_id is populated; zero every byte so no field returns the caller's buffer.
  std::memset(info, 0, sizeof(*info));
  return rsmi_wrapper(rsmi_dev_xgmi_hive_id_get, processor_handle, 0, &(info->xgmi_hive_id));
}

amdsmi_status_t amdsmi_gpu_xgmi_error_status(amdsmi_processor_handle processor_handle,
                                             amdsmi_xgmi_status_t* status) {
  return rsmi_wrapper(rsmi_dev_xgmi_error_status, processor_handle, 0,
                      reinterpret_cast<rsmi_xgmi_status_t*>(status));
}

amdsmi_status_t amdsmi_reset_gpu_xgmi_error(amdsmi_processor_handle processor_handle) {
  return rsmi_wrapper(rsmi_dev_xgmi_error_reset, processor_handle, 0);
}

amdsmi_status_t amdsmi_get_gpu_compute_process_info(amdsmi_process_info_t* procs,
                                                    uint32_t* num_items) {
  AMDSMI_CHECK_INIT();

  if (num_items == nullptr) return AMDSMI_STATUS_INVAL;
#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif
  auto r = rsmi_compute_process_info_get(reinterpret_cast<rsmi_process_info_t*>(procs), num_items);
  return amd::smi::rsmi_to_amdsmi_status(r);
}

amdsmi_status_t amdsmi_get_gpu_compute_process_info_by_pid(uint32_t pid,
                                                           amdsmi_process_info_t* proc) {
  AMDSMI_CHECK_INIT();

  if (proc == nullptr) return AMDSMI_STATUS_INVAL;
#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif
  auto r = rsmi_compute_process_info_by_pid_get(pid, reinterpret_cast<rsmi_process_info_t*>(proc));
  return amd::smi::rsmi_to_amdsmi_status(r);
}

amdsmi_status_t amdsmi_get_gpu_compute_process_gpus(uint32_t pid, uint32_t* dv_indices,
                                                    uint32_t* num_devices) {
  AMDSMI_CHECK_INIT();

  if (num_devices == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif
  auto r = rsmi_compute_process_gpus_get(pid, dv_indices, num_devices);
  return amd::smi::rsmi_to_amdsmi_status(r);
}

amdsmi_status_t amdsmi_get_gpu_ecc_count(amdsmi_processor_handle processor_handle,
                                         amdsmi_gpu_block_t block, amdsmi_error_count_t* ec) {
  AMDSMI_CHECK_INIT();
  // nullptr api supported

  return rsmi_wrapper(rsmi_dev_ecc_count_get, processor_handle, 0,
                      static_cast<rsmi_gpu_block_t>(block),
                      reinterpret_cast<rsmi_error_count_t*>(ec));
}

amdsmi_status_t amdsmi_get_gpu_ecc_enabled(amdsmi_processor_handle processor_handle,
                                           uint64_t* enabled_blocks) {
  AMDSMI_CHECK_INIT();
  // nullptr api supported

  return rsmi_wrapper(rsmi_dev_ecc_enabled_get, processor_handle, 0, enabled_blocks);
}

amdsmi_status_t amdsmi_get_gpu_ecc_status(amdsmi_processor_handle processor_handle,
                                          amdsmi_gpu_block_t block, amdsmi_ras_err_state_t* state) {
  AMDSMI_CHECK_INIT();
  // nullptr api supported

  return rsmi_wrapper(rsmi_dev_ecc_status_get, processor_handle, 0,
                      static_cast<rsmi_gpu_block_t>(block),
                      reinterpret_cast<rsmi_ras_err_state_t*>(state));
}

amdsmi_status_t amdsmi_get_gpu_metrics_header_info(amdsmi_processor_handle processor_handle,
                                                   amd_metrics_table_header_t* header_value) {
  AMDSMI_CHECK_INIT();
  // nullptr api supported
  if (header_value != nullptr) {
    *header_value = amd_metrics_table_header_t{};  // Use a default initializer for the struct
  }

  return rsmi_wrapper(rsmi_dev_metrics_header_info_get, processor_handle, 0,
                      reinterpret_cast<metrics_table_header_t*>(header_value));
}

amdsmi_status_t amdsmi_get_gpu_partition_metrics_info(amdsmi_processor_handle processor_handle,
                                                      amdsmi_gpu_metrics_t* pgpu_metrics) {
  AMDSMI_CHECK_INIT();
  if (pgpu_metrics == nullptr) {
    return AMDSMI_STATUS_INVAL;  // Return error if pgpu_metrics is null
  }

  *pgpu_metrics = amdsmi_gpu_metrics_t{};
  rsmi_gpu_metrics_t rsmi_metrics{};
  auto status =
      rsmi_wrapper(rsmi_dev_gpu_partition_metrics_info_get, processor_handle, 0, &rsmi_metrics);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  copy_rsmi_gpu_metrics_to_amdsmi(rsmi_metrics, pgpu_metrics);
  return status;
}

amdsmi_status_t amdsmi_get_gpu_metrics_info(amdsmi_processor_handle processor_handle,
                                            amdsmi_gpu_metrics_t* pgpu_metrics) {
  AMDSMI_CHECK_INIT();

#ifdef ENABLE_WSL_BACKEND
  {
    amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
    amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
    if (r != AMDSMI_STATUS_SUCCESS) return r;
    // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
    if (auto* b = gpu_device->backend()) return b->GetGpuMetricsInfo(pgpu_metrics);
  }
#endif

  if (pgpu_metrics == nullptr) {
    return AMDSMI_STATUS_INVAL;  // Return error if pgpu_metrics is null
  }

  *pgpu_metrics = amdsmi_gpu_metrics_t{};
  rsmi_gpu_metrics_t rsmi_metrics{};
  auto status = rsmi_wrapper(rsmi_dev_gpu_metrics_info_get, processor_handle, 0, &rsmi_metrics);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  copy_rsmi_gpu_metrics_to_amdsmi(rsmi_metrics, pgpu_metrics);
  return status;
}

amdsmi_status_t amdsmi_get_gpu_pm_metrics_info(amdsmi_processor_handle processor_handle,
                                               amdsmi_name_value_t** pm_metrics,
                                               uint32_t* num_of_metrics) {
  AMDSMI_CHECK_INIT();

  return rsmi_wrapper(rsmi_dev_pm_metrics_info_get, processor_handle, 0,
                      reinterpret_cast<rsmi_name_value_t**>(pm_metrics), num_of_metrics);
}

amdsmi_status_t amdsmi_get_gpu_reg_table_info(amdsmi_processor_handle processor_handle,
                                              amdsmi_reg_type_t reg_type,
                                              amdsmi_name_value_t** reg_metrics,
                                              uint32_t* num_of_metrics) {
  AMDSMI_CHECK_INIT();

  return rsmi_wrapper(rsmi_dev_reg_table_info_get, processor_handle, 0,
                      static_cast<rsmi_reg_type_t>(reg_type),
                      reinterpret_cast<rsmi_name_value_t**>(reg_metrics), num_of_metrics);
}

void amdsmi_free_name_value_pairs(void* p) {
  if (p) free(p);
  return;
}

amdsmi_status_t amdsmi_get_power_cap_info(amdsmi_processor_handle processor_handle,
                                          uint32_t sensor_ind, amdsmi_power_cap_info_t* info) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* gpudevice = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpudevice);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  amdsmi_status_t status;

  status = get_gpu_device_from_handle(processor_handle, &gpudevice);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpudevice->backend()) return b->GetPowerCapInfo(info);
#endif

  if (info == nullptr) return AMDSMI_STATUS_INVAL;
  // Ignore errors to get as much as possible info.
  memset(info, 0, sizeof(amdsmi_power_cap_info_t));

  int dpm = 0;
  auto smi_power_cap_status =
      rsmi_wrapper(rsmi_dev_power_cap_get, processor_handle, 0, sensor_ind, &(info->power_cap));

  status = smi_amdgpu_get_ranges(gpudevice, AMDSMI_CLK_TYPE_GFX, NULL, NULL, &dpm, NULL);
  info->dpm_cap = static_cast<uint64_t>(dpm);

  // Get other information from rocm-smi
  status = rsmi_wrapper(rsmi_dev_power_cap_default_get, processor_handle, 0, sensor_ind,
                        &(info->default_power_cap));

  status = rsmi_wrapper(rsmi_dev_power_cap_range_get, processor_handle, 0, sensor_ind,
                        &(info->max_power_cap), &(info->min_power_cap));

  return smi_power_cap_status;
}

amdsmi_status_t amdsmi_set_power_cap(amdsmi_processor_handle processor_handle, uint32_t sensor_ind,
                                     uint64_t cap) {
  return rsmi_wrapper(rsmi_dev_power_cap_set, processor_handle, 0, sensor_ind, cap);
}

amdsmi_status_t amdsmi_get_supported_power_cap(amdsmi_processor_handle processor_handle,
                                               uint32_t* sensor_count, uint32_t* sensor_inds,
                                               amdsmi_power_cap_type_t* sensor_types) {
  AMDSMI_CHECK_INIT();
  if (!sensor_count || !sensor_inds || !sensor_types) {
    return AMDSMI_STATUS_INVAL;
  }

  return rsmi_wrapper(rsmi_dev_supported_power_cap_get, processor_handle, 0, sensor_count,
                      sensor_inds, reinterpret_cast<rsmi_power_cap_type_t*>(sensor_types));
}

amdsmi_status_t amdsmi_get_gpu_power_profile_presets(amdsmi_processor_handle processor_handle,
                                                     uint32_t sensor_ind,
                                                     amdsmi_power_profile_status_t* status) {
  AMDSMI_CHECK_INIT();
  // nullptr api supported

  // Bare Metal and passthrough only feature
  amdsmi_virtualization_mode_t virt_mode;
  if (amdsmi_get_gpu_virtualization_mode(processor_handle, &virt_mode) == AMDSMI_STATUS_SUCCESS) {
    if (virt_mode == AMDSMI_VIRTUALIZATION_MODE_GUEST) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
  }

  return rsmi_wrapper(rsmi_dev_power_profile_presets_get, processor_handle, 0, sensor_ind,
                      reinterpret_cast<rsmi_power_profile_status_t*>(status));
}

amdsmi_status_t amdsmi_set_gpu_perf_determinism_mode(amdsmi_processor_handle processor_handle,
                                                     uint64_t clkvalue) {
  return rsmi_wrapper(rsmi_perf_determinism_mode_set, processor_handle, 0, clkvalue);
}

amdsmi_status_t amdsmi_set_gpu_power_profile(amdsmi_processor_handle processor_handle,
                                             uint32_t reserved,
                                             amdsmi_power_profile_preset_masks_t profile) {
  // Bare Metal and passthrough only feature
  amdsmi_virtualization_mode_t virt_mode;
  if (amdsmi_get_gpu_virtualization_mode(processor_handle, &virt_mode) == AMDSMI_STATUS_SUCCESS) {
    if (virt_mode == AMDSMI_VIRTUALIZATION_MODE_GUEST) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
  }

  return rsmi_wrapper(rsmi_dev_power_profile_set, processor_handle, 0, reserved,
                      static_cast<rsmi_power_profile_preset_masks_t>(profile));
}

amdsmi_status_t amdsmi_get_gpu_perf_level(amdsmi_processor_handle processor_handle,
                                          amdsmi_dev_perf_level_t* perf) {
  AMDSMI_CHECK_INIT();
  if (!perf) {
    return AMDSMI_STATUS_INVAL;
  }

  return rsmi_wrapper(rsmi_dev_perf_level_get, processor_handle, 0,
                      reinterpret_cast<rsmi_dev_perf_level_t*>(perf));
}

amdsmi_status_t amdsmi_set_gpu_perf_level(amdsmi_processor_handle processor_handle,
                                          amdsmi_dev_perf_level_t perf_lvl) {
  return rsmi_wrapper(rsmi_dev_perf_level_set_v1, processor_handle, 0,
                      static_cast<rsmi_dev_perf_level_t>(perf_lvl));
}

amdsmi_status_t amdsmi_set_gpu_pci_bandwidth(amdsmi_processor_handle processor_handle,
                                             uint64_t bw_bitmask) {
  // Bare Metal and passthrough only feature
  amdsmi_virtualization_mode_t virt_mode;
  if (amdsmi_get_gpu_virtualization_mode(processor_handle, &virt_mode) == AMDSMI_STATUS_SUCCESS) {
    if (virt_mode == AMDSMI_VIRTUALIZATION_MODE_GUEST) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
  }

  return rsmi_wrapper(rsmi_dev_pci_bandwidth_set, processor_handle, 0, bw_bitmask);
}

amdsmi_status_t amdsmi_get_gpu_pci_bandwidth(amdsmi_processor_handle processor_handle,
                                             amdsmi_pcie_bandwidth_t* bandwidth) {
  if (bandwidth == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  return rsmi_wrapper(rsmi_dev_pci_bandwidth_get, processor_handle, 0,
                      reinterpret_cast<rsmi_pcie_bandwidth_t*>(bandwidth));
}

amdsmi_status_t amdsmi_get_clk_freq(amdsmi_processor_handle processor_handle,
                                    amdsmi_clk_type_t clk_type, amdsmi_frequencies_t* f) {
  AMDSMI_CHECK_INIT();
  // nullptr api supported

#ifdef ENABLE_WSL_BACKEND
  {
    amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
    amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
    if (r != AMDSMI_STATUS_SUCCESS) return r;
    if (auto* b = gpu_device->backend()) {
      // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
      amdsmi_clk_info_t clk_info = {};
      amdsmi_status_t ret = b->GetClockInfo(clk_type, &clk_info);
      if (ret != AMDSMI_STATUS_SUCCESS) return ret;
      // amdsmi_frequencies_t has no N/A translation downstream (unlike
      // amdsmi_get_clock_info()'s clk field), so an unavailable sensor must
      // surface as NOT_SUPPORTED rather than a bogus ~4.29e9 MHz reading.
      if (clk_info.clk == std::numeric_limits<uint32_t>::max()) return AMDSMI_STATUS_NOT_SUPPORTED;
      if (f == nullptr) return AMDSMI_STATUS_INVAL;
      std::memset(f, 0, sizeof(*f));
      f->num_supported = 1;
      f->current = 0;
      f->frequency[0] = static_cast<uint64_t>(clk_info.clk) * 1000000ULL;
      return AMDSMI_STATUS_SUCCESS;
    }
  }
#endif

  // VCLK/DCLK have no rsmi/gpu_metrics path; read directly from pp_dpm_* sysfs.
  if (clk_type == AMDSMI_CLK_TYPE_VCLK0 || clk_type == AMDSMI_CLK_TYPE_VCLK1 ||
      clk_type == AMDSMI_CLK_TYPE_DCLK0 || clk_type == AMDSMI_CLK_TYPE_DCLK1) {
    amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
    amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpu_device);
    if (status != AMDSMI_STATUS_SUCCESS) {
      return status;
    }
    return smi_amdgpu_read_clk_freq_from_pp_dpm(
        gpu_device, smi_amdgpu_pp_dpm_filename_for_clk_type(clk_type), f);
  }

  return rsmi_wrapper(rsmi_dev_gpu_clk_freq_get, processor_handle, 0,
                      static_cast<rsmi_clk_type_t>(clk_type),
                      reinterpret_cast<rsmi_frequencies_t*>(f));
}

amdsmi_status_t amdsmi_set_clk_freq(amdsmi_processor_handle processor_handle,
                                    amdsmi_clk_type_t clk_type, uint64_t freq_bitmask) {
  AMDSMI_CHECK_INIT();

  // Not support the clock type write into gpu_metrics
  if (clk_type == AMDSMI_CLK_TYPE_VCLK0 || clk_type == AMDSMI_CLK_TYPE_VCLK1 ||
      clk_type == AMDSMI_CLK_TYPE_DCLK0 || clk_type == AMDSMI_CLK_TYPE_DCLK1) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  // Bare Metal and passthrough only feature
  amdsmi_virtualization_mode_t virt_mode;
  if (amdsmi_get_gpu_virtualization_mode(processor_handle, &virt_mode) == AMDSMI_STATUS_SUCCESS) {
    if (virt_mode == AMDSMI_VIRTUALIZATION_MODE_GUEST) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
  }

  return rsmi_wrapper(rsmi_dev_gpu_clk_freq_set, processor_handle, 0,
                      static_cast<rsmi_clk_type_t>(clk_type), freq_bitmask);
}

amdsmi_status_t amdsmi_set_soc_pstate(amdsmi_processor_handle processor_handle, uint32_t policy) {
  AMDSMI_CHECK_INIT();

  return rsmi_wrapper(rsmi_dev_soc_pstate_set, processor_handle, 0, policy);
}

amdsmi_status_t amdsmi_get_soc_pstate(amdsmi_processor_handle processor_handle,
                                      amdsmi_dpm_policy_t* policy) {
  AMDSMI_CHECK_INIT();

  if (policy == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Initialize output structure to zero
  memset(policy, 0, sizeof(*policy));

  // Use rsmi structure with correct size (32-byte description fields)
  rsmi_dpm_policy_t rsmi_policy = {};
  amdsmi_status_t ret = rsmi_wrapper(rsmi_dev_soc_pstate_get, processor_handle, 0, &rsmi_policy);

  if (ret != AMDSMI_STATUS_SUCCESS) {
    return ret;
  }

  // Copy data from rsmi structure to amdsmi structure field-by-field
  // to handle the different structure sizes properly
  policy->num_supported = rsmi_policy.num_supported;
  policy->current = rsmi_policy.current;

  for (uint32_t i = 0; i < rsmi_policy.num_supported && i < AMDSMI_MAX_NUM_PM_POLICIES; i++) {
    policy->policies[i].policy_id = rsmi_policy.policies[i].policy_id;
    snprintf(policy->policies[i].policy_description, AMDSMI_MAX_STRING_LENGTH - 1, "%s",
             rsmi_policy.policies[i].policy_description);
    policy->policies[i].policy_description[AMDSMI_MAX_STRING_LENGTH - 1] = '\0';
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_xgmi_plpd(amdsmi_processor_handle processor_handle, uint32_t policy) {
  AMDSMI_CHECK_INIT();

  return rsmi_wrapper(rsmi_dev_xgmi_plpd_set, processor_handle, 0, policy);
}

amdsmi_status_t amdsmi_get_xgmi_plpd(amdsmi_processor_handle processor_handle,
                                     amdsmi_dpm_policy_t* policy) {
  AMDSMI_CHECK_INIT();

  if (policy == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Initialize output structure to zero
  memset(policy, 0, sizeof(*policy));

  // Use rsmi structure with correct size (32-byte description fields)
  rsmi_dpm_policy_t rsmi_policy = {};
  amdsmi_status_t ret = rsmi_wrapper(rsmi_dev_xgmi_plpd_get, processor_handle, 0, &rsmi_policy);

  if (ret != AMDSMI_STATUS_SUCCESS) {
    return ret;
  }

  // Copy data from rsmi structure to amdsmi structure field-by-field
  // to handle the different structure sizes properly
  policy->num_supported = rsmi_policy.num_supported;
  policy->current = rsmi_policy.current;

  for (uint32_t i = 0; i < rsmi_policy.num_supported && i < AMDSMI_MAX_NUM_PM_POLICIES; i++) {
    policy->policies[i].policy_id = rsmi_policy.policies[i].policy_id;
    snprintf(policy->policies[i].policy_description, AMDSMI_MAX_STRING_LENGTH - 1, "%s",
             rsmi_policy.policies[i].policy_description);
    policy->policies[i].policy_description[AMDSMI_MAX_STRING_LENGTH - 1] = '\0';
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_process_isolation(amdsmi_processor_handle processor_handle,
                                                 uint32_t* pisolate) {
  AMDSMI_CHECK_INIT();

  return rsmi_wrapper(rsmi_dev_process_isolation_get, processor_handle, 0, pisolate);
}

amdsmi_status_t amdsmi_set_gpu_process_isolation(amdsmi_processor_handle processor_handle,
                                                 uint32_t pisolate) {
  AMDSMI_CHECK_INIT();

  return rsmi_wrapper(rsmi_dev_process_isolation_set, processor_handle, 0, pisolate);
}

amdsmi_status_t amdsmi_clean_gpu_local_data(amdsmi_processor_handle processor_handle) {
  AMDSMI_CHECK_INIT();

  return rsmi_wrapper(rsmi_dev_gpu_run_cleaner_shader, processor_handle, 0);
}

amdsmi_status_t amdsmi_get_gpu_memory_reserved_pages(amdsmi_processor_handle processor_handle,
                                                     uint32_t* num_pages,
                                                     amdsmi_retired_page_record_t* records) {
  return rsmi_wrapper(rsmi_dev_memory_reserved_pages_get, processor_handle, 0, num_pages,
                      reinterpret_cast<rsmi_retired_page_record_t*>(records));
}
amdsmi_status_t amdsmi_get_gpu_memory_total(amdsmi_processor_handle processor_handle,
                                            amdsmi_memory_type_t mem_type, uint64_t* total) {
#ifdef ENABLE_WSL_BACKEND
  AMDSMI_CHECK_INIT();
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  if (auto* b = gpu_device->backend()) return b->GetMemoryTotal(mem_type, total);
#endif
  return rsmi_wrapper(rsmi_dev_memory_total_get, processor_handle, 0,
                      static_cast<rsmi_memory_type_t>(mem_type), total);
}
amdsmi_status_t amdsmi_get_gpu_memory_usage(amdsmi_processor_handle processor_handle,
                                            amdsmi_memory_type_t mem_type, uint64_t* used) {
#ifdef ENABLE_WSL_BACKEND
  AMDSMI_CHECK_INIT();
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  if (auto* b = gpu_device->backend()) return b->GetMemoryUsage(mem_type, used);
#endif
  return rsmi_wrapper(rsmi_dev_memory_usage_get, processor_handle, 0,
                      static_cast<rsmi_memory_type_t>(mem_type), used);
}

amdsmi_status_t amdsmi_get_gpu_overdrive_level(amdsmi_processor_handle processor_handle,
                                               uint32_t* od) {
  // Bare Metal and passthrough only feature
  amdsmi_virtualization_mode_t virt_mode;
  if (amdsmi_get_gpu_virtualization_mode(processor_handle, &virt_mode) == AMDSMI_STATUS_SUCCESS) {
    if (virt_mode == AMDSMI_VIRTUALIZATION_MODE_GUEST) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
  }

  return rsmi_wrapper(rsmi_dev_overdrive_level_get, processor_handle, 0, od);
}

amdsmi_status_t amdsmi_get_gpu_mem_overdrive_level(amdsmi_processor_handle processor_handle,
                                                   uint32_t* od) {
  return rsmi_wrapper(rsmi_dev_mem_overdrive_level_get, processor_handle, 0, od);
}

amdsmi_status_t amdsmi_set_gpu_overdrive_level(amdsmi_processor_handle processor_handle,
                                               uint32_t od) {
  // Bare Metal and passthrough only feature
  amdsmi_virtualization_mode_t virt_mode;
  if (amdsmi_get_gpu_virtualization_mode(processor_handle, &virt_mode) == AMDSMI_STATUS_SUCCESS) {
    if (virt_mode == AMDSMI_VIRTUALIZATION_MODE_GUEST) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
  }

  return rsmi_wrapper(rsmi_dev_overdrive_level_set_v1, processor_handle, 0, od);
}
amdsmi_status_t amdsmi_get_gpu_pci_replay_counter(amdsmi_processor_handle processor_handle,
                                                  uint64_t* counter) {
  return rsmi_wrapper(rsmi_dev_pci_replay_counter_get, processor_handle, 0, counter);
}
amdsmi_status_t amdsmi_get_gpu_pci_throughput(amdsmi_processor_handle processor_handle,
                                              uint64_t* sent, uint64_t* received,
                                              uint64_t* max_pkt_sz) {
  return rsmi_wrapper(rsmi_dev_pci_throughput_get, processor_handle, 0, sent, received, max_pkt_sz);
}

// rocm_smi's ranges have no reserved words, so its overdrive structs are smaller than the
// public ones and are copied a field at a time.
static_assert(AMDSMI_NUM_VOLTAGE_CURVE_POINTS == RSMI_NUM_VOLTAGE_CURVE_POINTS,
              "the voltage curves must have the same number of points");

static amdsmi_range_t to_amdsmi_range(const rsmi_range_t& range) {
  amdsmi_range_t out{};
  out.lower_bound = range.lower_bound;
  out.upper_bound = range.upper_bound;
  return out;
}

amdsmi_status_t amdsmi_get_gpu_od_volt_info(amdsmi_processor_handle processor_handle,
                                            amdsmi_od_volt_freq_data_t* odv) {
  if (odv == nullptr) {
    // A null pointer still reaches rocm_smi, so the caller gets AMDSMI_STATUS_NOT_SUPPORTED or
    // AMDSMI_STATUS_INVAL, depending on the GPU.
    return rsmi_wrapper(rsmi_dev_od_volt_info_get, processor_handle, 0,
                        static_cast<rsmi_od_volt_freq_data_t*>(nullptr));
  }
  rsmi_od_volt_freq_data_t rsmi_odv{};
  amdsmi_status_t status = rsmi_wrapper(rsmi_dev_od_volt_info_get, processor_handle, 0, &rsmi_odv);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  odv->curr_sclk_range = to_amdsmi_range(rsmi_odv.curr_sclk_range);
  odv->curr_mclk_range = to_amdsmi_range(rsmi_odv.curr_mclk_range);
  odv->curr_fclk_range = to_amdsmi_range(rsmi_odv.curr_fclk_range);
  odv->sclk_freq_limits = to_amdsmi_range(rsmi_odv.sclk_freq_limits);
  odv->mclk_freq_limits = to_amdsmi_range(rsmi_odv.mclk_freq_limits);
  odv->fclk_freq_limits = to_amdsmi_range(rsmi_odv.fclk_freq_limits);
  for (uint32_t i = 0; i < AMDSMI_NUM_VOLTAGE_CURVE_POINTS; ++i) {
    odv->curve.vc_points[i].frequency = rsmi_odv.curve.vc_points[i].frequency;
    odv->curve.vc_points[i].voltage = rsmi_odv.curve.vc_points[i].voltage;
  }
  odv->num_regions = rsmi_odv.num_regions;
  return status;
}

amdsmi_status_t amdsmi_get_gpu_od_volt_curve_regions(amdsmi_processor_handle processor_handle,
                                                     uint32_t* num_regions,
                                                     amdsmi_freq_volt_region_t* buffer) {
  if (num_regions == nullptr || buffer == nullptr) {
    // Null pointers still reach rocm_smi, so the caller gets AMDSMI_STATUS_NOT_SUPPORTED or
    // AMDSMI_STATUS_INVAL for them.
    return rsmi_wrapper(rsmi_dev_od_volt_curve_regions_get, processor_handle, 0, num_regions,
                        static_cast<rsmi_freq_volt_region_t*>(nullptr));
  }
  // A region is the range of one voltage curve point, so there are never more than the points.
  rsmi_freq_volt_region_t regions[RSMI_NUM_VOLTAGE_CURVE_POINTS]{};
  const uint32_t capacity = std::min<uint32_t>(*num_regions, RSMI_NUM_VOLTAGE_CURVE_POINTS);
  uint32_t count = capacity;
  amdsmi_status_t status =
      rsmi_wrapper(rsmi_dev_od_volt_curve_regions_get, processor_handle, 0, &count, regions);
  // Pass the count back on success or if rocm_smi changed it, never more than the buffer holds.
  if (status == AMDSMI_STATUS_SUCCESS || count != capacity) {
    *num_regions = std::min(count, capacity);
  }
  if (status == AMDSMI_STATUS_SUCCESS) {
    for (uint32_t i = 0; i < *num_regions; ++i) {
      buffer[i].freq_range = to_amdsmi_range(regions[i].freq_range);
      buffer[i].volt_range = to_amdsmi_range(regions[i].volt_range);
    }
  }
  return status;
}

amdsmi_status_t amdsmi_get_gpu_volt_metric(amdsmi_processor_handle processor_handle,
                                           amdsmi_voltage_type_t sensor_type,
                                           amdsmi_voltage_metric_t metric, int64_t* voltage) {
#ifdef ENABLE_WSL_BACKEND
  AMDSMI_CHECK_INIT();
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
  if (auto* b = gpu_device->backend()) return b->GetVoltMetric(sensor_type, metric, voltage);
#endif
  return rsmi_wrapper(rsmi_dev_volt_metric_get, processor_handle, 0,
                      static_cast<rsmi_voltage_type_t>(sensor_type),
                      static_cast<rsmi_voltage_metric_t>(metric), voltage);
}

amdsmi_status_t amdsmi_set_gpu_od_clk_info(amdsmi_processor_handle processor_handle,
                                           amdsmi_freq_ind_t level, uint64_t clkvalue,
                                           amdsmi_clk_type_t clkType) {
  return rsmi_wrapper(rsmi_dev_od_clk_info_set, processor_handle, 0,
                      static_cast<rsmi_freq_ind_t>(level), clkvalue,
                      static_cast<rsmi_clk_type_t>(clkType));
}

amdsmi_status_t amdsmi_set_gpu_od_volt_info(amdsmi_processor_handle processor_handle,
                                            uint32_t vpoint, uint64_t clkvalue,
                                            uint64_t voltvalue) {
  return rsmi_wrapper(rsmi_dev_od_volt_info_set, processor_handle, 0, vpoint, clkvalue, voltvalue);
}

amdsmi_status_t amdsmi_set_gpu_clk_limit(amdsmi_processor_handle processor_handle,
                                         amdsmi_clk_type_t clk_type,
                                         amdsmi_clk_limit_type_t limit_type, uint64_t clk_value) {
  return rsmi_wrapper(rsmi_dev_clk_extremum_set, processor_handle, 0,
                      static_cast<rsmi_freq_ind_t>(limit_type), clk_value,
                      static_cast<rsmi_clk_type_t>(clk_type));
}

amdsmi_status_t amdsmi_reset_gpu(amdsmi_processor_handle processor_handle) {
  std::ostringstream ss;
  amdsmi_status_t ret = rsmi_wrapper(rsmi_dev_gpu_reset, processor_handle, 0);
  ss << __PRETTY_FUNCTION__ << " | Returning: " << smi_amdgpu_get_status_string(ret, false);
  LOG_INFO(ss);
  return ret;
}

amdsmi_status_t amdsmi_get_gpu_busy_percent(amdsmi_processor_handle processor_handle,
                                            uint32_t* gpu_busy_percent) {
#ifdef ENABLE_WSL_BACKEND
  {
    amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
    amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
    if (r != AMDSMI_STATUS_SUCCESS) return r;
    if (auto* b = gpu_device->backend()) return b->GetBusyPercent(gpu_busy_percent);
  }
#endif
  return rsmi_wrapper(rsmi_dev_busy_percent_get, processor_handle, 0, gpu_busy_percent);
}

amdsmi_status_t amdsmi_get_vcn_busy_percent(amdsmi_processor_handle processor_handle,
                                            uint32_t* vcn_busy_percent) {
  if (!vcn_busy_percent) {
    return AMDSMI_STATUS_INVAL;
  }
  amd::smi::AMDSmiGPUDevice* gpudevice = nullptr;
  amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpudevice);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
#ifdef ENABLE_WSL_BACKEND
  if (auto* backend = gpudevice->backend()) {
    return backend->GetVcnBusyPercent(vcn_busy_percent);
  }
#endif
  return smi_amdgpu_get_vcn_busy_percent(gpudevice, vcn_busy_percent);
}

amdsmi_status_t amdsmi_get_utilization_count(amdsmi_processor_handle processor_handle,
                                             amdsmi_utilization_counter_t utilization_counters[],
                                             uint32_t count, uint64_t* timestamp) {
  return rsmi_wrapper(rsmi_utilization_count_get, processor_handle, 0,
                      reinterpret_cast<rsmi_utilization_counter_t*>(utilization_counters), count,
                      timestamp);
}

amdsmi_status_t amdsmi_get_energy_count(amdsmi_processor_handle processor_handle,
                                        uint64_t* energy_accumulator, float* counter_resolution,
                                        uint64_t* timestamp) {
  return rsmi_wrapper(rsmi_dev_energy_count_get, processor_handle, 0, energy_accumulator,
                      counter_resolution, timestamp);
}

amdsmi_status_t amdsmi_get_gpu_bdf_id(amdsmi_processor_handle processor_handle, uint64_t* bdfid) {
  return rsmi_wrapper(rsmi_dev_pci_id_get, processor_handle, 0, bdfid);
}

amdsmi_status_t amdsmi_get_gpu_topo_numa_affinity(amdsmi_processor_handle processor_handle,
                                                  int32_t* numa_node) {
  if (!numa_node) {
    return AMDSMI_STATUS_INVAL;
  }
  return rsmi_wrapper(rsmi_topo_numa_affinity_get, processor_handle, 0, numa_node);
}

amdsmi_status_t amdsmi_get_gpu_topo_cpu_affinity(amdsmi_processor_handle processor_handle,
                                                 unsigned int* cpu_aff_length, char* cpu_aff_data) {
  AMDSMI_CHECK_INIT();

  if (cpu_aff_length == nullptr || cpu_aff_data == nullptr ||
      *cpu_aff_length < AMDSMI_MAX_STRING_LENGTH) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_status_t status = AMDSMI_STATUS_SUCCESS;
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  std::string cpu_affinity;
  status = gpu_device->amdgpu_query_cpu_affinity(cpu_affinity);
  if (status != AMDSMI_STATUS_SUCCESS) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | Getting cpu_affinity info failed. Return code:: " << status;
    LOG_INFO(ss);
    return status;
  }
  snprintf(cpu_aff_data, *cpu_aff_length - 1, "%s", cpu_affinity.c_str());
  return status;
}

amdsmi_status_t amdsmi_get_lib_version(amdsmi_version_t* version) {
  if (version == nullptr) return AMDSMI_STATUS_INVAL;

  version->major = AMDSMI_LIB_VERSION_MAJOR;
  version->minor = AMDSMI_LIB_VERSION_MINOR;
  version->release = AMDSMI_LIB_VERSION_RELEASE;
  version->build = AMDSMI_LIB_VERSION_STRING;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_vbios_info(amdsmi_processor_handle processor_handle,
                                          amdsmi_vbios_info_t* info) {
  AMDSMI_CHECK_INIT();

  struct drm_amdgpu_info_vbios vbios = {};
  amdsmi_status_t status;
  std::ostringstream ss;
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetVbiosInfo(info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex());
  std::string render_name = gpu_device->get_gpu_path();
  std::string path = "/dev/dri/" + render_name;
  if (render_name.empty() || !gpu_device->has_libdrm()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  ScopedFD drm_fd(path.c_str(), O_RDWR | O_CLOEXEC);
  if (!drm_fd.valid()) {
    ss << __PRETTY_FUNCTION__ << " | Failed to open " << path << ": " << strerror(errno)
       << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_FILE_ERROR, false);
    LOG_ERROR(ss);
    return AMDSMI_STATUS_FILE_ERROR;
  }

  amd::smi::AMDSmiLibraryLoader libdrm;
  status = libdrm.load(amd::smi::libdrm_amdgpu_sonames());
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load libdrm_amdgpu"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  ss << __PRETTY_FUNCTION__ << " | about to load drmCommandWrite symbol";
  LOG_INFO(ss);

  // extern int drmCommandWrite(int fd, unsigned long drmCommandIndex,
  //                            void *data, unsigned long size);
  typedef int (*drmCommandWrite_t)(int fd, unsigned long drmCommandIndex, void* data,
                                   unsigned long size);
  drmCommandWrite_t drmCommandWrite = nullptr;

  // load symbol from libdrm
  status =
      libdrm.load_symbol(reinterpret_cast<drmCommandWrite_t*>(&drmCommandWrite), "drmCommandWrite");
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load drmCommandWrite symbol"
       << " | Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }
  ss << __PRETTY_FUNCTION__ << " | drmCommandWrite symbol loaded successfully";
  LOG_INFO(ss);

  memset(&vbios, 0, sizeof(struct drm_amdgpu_info_vbios));
  struct drm_amdgpu_info request = {};
  memset(&request, 0, sizeof(request));
  request.return_pointer = reinterpret_cast<uint64_t>(&vbios);
  request.return_size = sizeof(drm_amdgpu_info_vbios);
  request.query = AMDGPU_INFO_VBIOS;
  request.vbios_info.type = AMDGPU_INFO_VBIOS_INFO;
  auto drm_write =
      drmCommandWrite(drm_fd, DRM_AMDGPU_INFO, &request, sizeof(struct drm_amdgpu_info));

  if (drm_write == 0) {
    snprintf(info->name, AMDSMI_MAX_STRING_LENGTH, "%s", reinterpret_cast<char*>(vbios.name));
    snprintf(info->build_date, AMDSMI_MAX_STRING_LENGTH - 1, "%s",
             reinterpret_cast<char*>(vbios.date));
    info->build_date[AMDSMI_MAX_STRING_LENGTH - 1] = '\0';
    snprintf(info->part_number, AMDSMI_MAX_STRING_LENGTH, "%s",
             reinterpret_cast<char*>(vbios.vbios_pn));
    // Navi devices still interpret vbios version from drm vbios_ver_str
    snprintf(info->version, AMDSMI_MAX_STRING_LENGTH, "%s",
             reinterpret_cast<char*>(vbios.vbios_ver_str));
  } else {
    // get sysfs vbios_version string which is known as the part number
    char vbios_version[AMDSMI_MAX_STRING_LENGTH];
    status = rsmi_wrapper(rsmi_dev_vbios_version_get, processor_handle, 0U, vbios_version,
                          static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));

    // fail if cannot get vbios version from sysfs
    if (status == AMDSMI_STATUS_SUCCESS) {
      snprintf(info->part_number, AMDSMI_MAX_STRING_LENGTH, "%s", vbios_version);
    }
  }
  libdrm.unload();

  // get vbios build string from rocm_smi which translates to ifwi version
  char vbios_build_number[AMDSMI_MAX_STRING_LENGTH];
  amdsmi_status_t build_status;
  build_status = rsmi_wrapper(rsmi_dev_vbios_build_number_get, processor_handle, 0U,
                              vbios_build_number, static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));

  // Continue if sysfs doesn't exist
  if (build_status == AMDSMI_STATUS_SUCCESS) {
    // This device has an ifwi version so swap the version and boot_firmware
    snprintf(info->boot_firmware, AMDSMI_MAX_STRING_LENGTH, "%s", info->version);
    snprintf(info->version, AMDSMI_MAX_STRING_LENGTH, "%s", vbios_build_number);
  }

  ss << __PRETTY_FUNCTION__ << " | drmCommandWrite returned: " << strerror(errno) << "\n"
     << " | vbios name: " << info->name << "\n"
     << " | vbios build date: " << info->build_date << "\n"
     << " | vbios part number: " << info->part_number << "\n"
     << " | vbios version: " << info->version << "\n"
     << " | vbios boot_firmware: " << info->boot_firmware << "\n"
     << " | Returning: " << smi_amdgpu_get_status_string(status, false);
  LOG_INFO(ss);
  return status;
}

// The GFX activity of one compute partition of a GPU in a mode other than SPX: the rounded
// mean busy percentage of the partition's own XCCs. gpu_metrics' average_gfx_activity is the
// whole GPU's, and a partition other than the first has no gpu_metrics. Not supported when
// the GPU is not split, has no partition metrics, or they hold no XCC reading; any other
// status is a read that failed.
static amdsmi_status_t get_partition_gfx_activity(amdsmi_processor_handle processor_handle,
                                                  uint32_t* gfx_activity) {
  // Only the first partition has a mode to read; the others have a nonzero partition ID.
  char mode[AMDSMI_MAX_STRING_LENGTH] = {};
  const amdsmi_status_t mode_status = rsmi_wrapper(rsmi_dev_compute_partition_get, processor_handle,
                                                   0, mode, static_cast<uint32_t>(sizeof(mode)));
  if (mode_status == AMDSMI_STATUS_SUCCESS) {
    if (std::string(mode) == "SPX") return AMDSMI_STATUS_NOT_SUPPORTED;
  } else if (mode_status == AMDSMI_STATUS_NOT_SUPPORTED) {
    uint32_t partition_id = 0;
    if (rsmi_wrapper(rsmi_dev_partition_id_get, processor_handle, 0, &partition_id) !=
            AMDSMI_STATUS_SUCCESS ||
        partition_id == 0) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
  } else {
    // A mode that is there but cannot be read: whether the GPU is split is not known.
    return mode_status;
  }

  amdsmi_gpu_metrics_t partition_metrics = {};
  const amdsmi_status_t status =
      amdsmi_get_gpu_partition_metrics_info(processor_handle, &partition_metrics);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
  // Only 0-100 is a reading. Anything above it, such as the all-ones of an XCC the partition
  // does not have, is N/A, as the Python partition metrics report it.
  constexpr uint32_t kMaxBusyPercent = 100;
  uint64_t sum = 0;
  uint32_t count = 0;
  for (const uint32_t busy : partition_metrics.xcp_stats[0].gfx_busy_inst) {
    if (busy <= kMaxBusyPercent) {
      sum += busy;
      count++;
    }
  }
  if (count == 0) return AMDSMI_STATUS_NOT_SUPPORTED;
  *gfx_activity = static_cast<uint32_t>((sum + count / 2) / count);
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_activity(amdsmi_processor_handle processor_handle,
                                        amdsmi_engine_usage_t* info) {
  AMDSMI_CHECK_INIT();

  amdsmi_gpu_metrics_t metrics = {};
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetGpuActivity(info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // A partition other than the first has no gpu_metrics; any other failure is the call's.
  const amdsmi_status_t status = amdsmi_get_gpu_metrics_info(processor_handle, &metrics);
  if (status != AMDSMI_STATUS_SUCCESS && status != AMDSMI_STATUS_NOT_SUPPORTED) {
    return status;
  }
  uint32_t partition_gfx_activity = 0;
  const amdsmi_status_t partition_status =
      get_partition_gfx_activity(processor_handle, &partition_gfx_activity);
  if (partition_status != AMDSMI_STATUS_NOT_SUPPORTED) {
    // A failed partition read leaves the GFX activity N/A instead of the whole GPU's, so that
    // it never changes scope. The memory and multimedia activity stay the whole GPU's, which
    // only the first partition's gpu_metrics report.
    const bool whole_gpu = status == AMDSMI_STATUS_SUCCESS;
    if (partition_status != AMDSMI_STATUS_SUCCESS && !whole_gpu) return partition_status;
    const uint32_t not_available = std::numeric_limits<uint16_t>::max();
    info->gfx_activity =
        partition_status == AMDSMI_STATUS_SUCCESS ? partition_gfx_activity : not_available;
    info->umc_activity = whole_gpu ? metrics.average_umc_activity : not_available;
    info->mm_activity = whole_gpu ? metrics.average_mm_activity : not_available;
    return AMDSMI_STATUS_SUCCESS;
  }
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  info->gfx_activity = metrics.average_gfx_activity;
  info->mm_activity = metrics.average_mm_activity;
  info->umc_activity = metrics.average_umc_activity;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_is_gpu_power_management_enabled(amdsmi_processor_handle processor_handle,
                                                       bool* enabled) {
  if (enabled == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  *enabled = false;

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t status;

  status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  status = smi_amdgpu_is_gpu_power_management_enabled(gpu_device, enabled);

  return status;
}

amdsmi_status_t amdsmi_get_clock_info(amdsmi_processor_handle processor_handle,
                                      amdsmi_clk_type_t clk_type, amdsmi_clk_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (clk_type > AMDSMI_CLK_TYPE__MAX) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_gpu_metrics_t metrics = {};
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetClockInfo(clk_type, info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_status_t status;

  status = amdsmi_get_gpu_metrics_info(processor_handle, &metrics);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  int max_freq;
  int min_freq;
  int sleep_state_freq;
  status =
      smi_amdgpu_get_ranges(gpu_device, clk_type, &max_freq, &min_freq, NULL, &sleep_state_freq);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  info->max_clk = static_cast<uint32_t>(max_freq);
  info->min_clk = static_cast<uint32_t>(min_freq);
  info->clk_deep_sleep = static_cast<uint8_t>(sleep_state_freq);

  // gpu_metrics marks an unavailable clock with UINT16_MAX. Widen it to the uint32
  // marker the DF case returns, so every clk_type reports unavailable the same way.
  auto widen_unavailable = [](uint16_t clk) -> uint32_t {
    return clk == UINT16_MAX ? UINT32_MAX : static_cast<uint32_t>(clk);
  };

  switch (clk_type) {
    case AMDSMI_CLK_TYPE_GFX:
      info->clk = widen_unavailable(metrics.current_gfxclk);
      break;
    case AMDSMI_CLK_TYPE_MEM:
      info->clk = widen_unavailable(metrics.current_uclk);
      break;
    case AMDSMI_CLK_TYPE_VCLK0:
      info->clk = widen_unavailable(metrics.current_vclk0);
      break;
    case AMDSMI_CLK_TYPE_VCLK1:
      info->clk = widen_unavailable(metrics.current_vclk1);
      break;
    case AMDSMI_CLK_TYPE_DCLK0:
      info->clk = widen_unavailable(metrics.current_dclk0);
      break;
    case AMDSMI_CLK_TYPE_DCLK1:
      info->clk = widen_unavailable(metrics.current_dclk1);
      break;
    case AMDSMI_CLK_TYPE_SOC:
      info->clk = widen_unavailable(metrics.current_socclk);
      break;
    // fclk/df not supported by gpu metrics so providing default value which cannot be contrued to
    // be valid
    case AMDSMI_CLK_TYPE_DF:
      info->clk = UINT32_MAX;
      break;
    default:
      return AMDSMI_STATUS_INVAL;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_ras_block_features_enabled(amdsmi_processor_handle processor_handle,
                                                          amdsmi_gpu_block_t block,
                                                          amdsmi_ras_err_state_t* state) {
  AMDSMI_CHECK_INIT();

  if (state == nullptr || block > AMDSMI_GPU_BLOCK_LAST) {
    return AMDSMI_STATUS_INVAL;
  }

  uint64_t features_mask = 0;
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  amdsmi_status_t status;
  status = smi_amdgpu_get_enabled_blocks(gpu_device, &features_mask);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  *state = (features_mask & block) ? AMDSMI_RAS_ERR_STATE_ENABLED : AMDSMI_RAS_ERR_STATE_DISABLED;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_bad_page_info(amdsmi_processor_handle processor_handle,
                                             uint32_t* num_pages,
                                             amdsmi_retired_page_record_t* info) {
  AMDSMI_CHECK_INIT();

  if (num_pages == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  amdsmi_status_t status;
  status = smi_amdgpu_get_bad_page_info(gpu_device, num_pages, info);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_bad_page_threshold(amdsmi_processor_handle processor_handle,
                                                  uint32_t* threshold) {
  AMDSMI_CHECK_INIT();

  if (threshold == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  amdsmi_status_t status;
  status = smi_amdgpu_get_bad_page_threshold(gpu_device, threshold);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_gpu_validate_ras_eeprom(amdsmi_processor_handle processor_handle) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  return smi_amdgpu_validate_ras_eeprom(gpu_device);
}

amdsmi_status_t amdsmi_get_gpu_ras_feature_info(amdsmi_processor_handle processor_handle,
                                                amdsmi_ras_feature_t* ras_feature) {
  AMDSMI_CHECK_INIT();

  if (ras_feature == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  rsmi_ras_feature_info_t rsmi_ras_feature;
  r = rsmi_wrapper(rsmi_ras_feature_info_get, processor_handle, 0, &rsmi_ras_feature);

  if (r != AMDSMI_STATUS_SUCCESS) return r;

  ras_feature->ecc_correction_schema_flag = rsmi_ras_feature.ecc_correction_schema_flag;
  ras_feature->ras_eeprom_version = rsmi_ras_feature.ras_eeprom_version;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_total_ecc_count(amdsmi_processor_handle processor_handle,
                                               amdsmi_error_count_t* ec) {
  AMDSMI_CHECK_INIT();

  if (ec == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  // Read the enabled-blocks mask once and reuse it for every block below; calling
  // amdsmi_get_gpu_ras_block_features_enabled() per block re-reads ras/features from
  // sysfs on each call, which can trip host-side RAS read throttling on SR-IOV guests.
  //
  // The mask is read once for the entire call; only each enabled block's error-count
  // fetch happens per block.
  uint64_t features_mask = 0;
  amdsmi_status_t mask_status = smi_amdgpu_get_enabled_blocks(gpu_device, &features_mask);
  if (mask_status != AMDSMI_STATUS_SUCCESS) {
    // Propagate the failure so callers can distinguish "couldn't read RAS state"
    // from a genuine zero-error total.
    return mask_status;
  }
  // The loop below only adds to *ec; without this it returns garbage for any
  // caller whose struct wasn't already zeroed (or is being reused).
  *ec = {};
  amdsmi_status_t first_failure = AMDSMI_STATUS_SUCCESS;
  // Iterate through the ecc blocks
  for (auto block = AMDSMI_GPU_BLOCK_FIRST; block <= AMDSMI_GPU_BLOCK_LAST;
       block = (amdsmi_gpu_block_t)(block * 2)) {
    if (!(features_mask & block)) {
      continue;
    }
    // Clear the previous ecc block counts
    amdsmi_error_count_t block_ec = {};
    status = amdsmi_get_gpu_ecc_count(processor_handle, block, &block_ec);
    if (status == AMDSMI_STATUS_SUCCESS) {
      // Increase the total ecc counts
      ec->correctable_count += block_ec.correctable_count;
      ec->uncorrectable_count += block_ec.uncorrectable_count;
      ec->deferred_count += block_ec.deferred_count;
    } else {
      // AMDSMI_STATUS_NOT_SUPPORTED is skipped: it covers both "block genuinely
      // unsupported" and "GPU mid-reset," both benign. Any other status means
      // *ec is an undercount, so the first such status is returned.
      std::ostringstream ss;
      ss << __PRETTY_FUNCTION__ << " | block 0x" << std::hex << block << std::dec << " ("
         << get_gpu_block_name(block) << ")"
         << " enabled per mask but amdsmi_get_gpu_ecc_count() returned "
         << smi_amdgpu_get_status_string(status, false)
         << "; total ecc count below may be incomplete";
      if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
        LOG_DEBUG(ss);
      } else {
        LOG_ERROR(ss);
        if (first_failure == AMDSMI_STATUS_SUCCESS) {
          first_failure = status;
        }
      }
    }
  }
  return first_failure;
}

amdsmi_status_t amdsmi_get_gpu_cper_entries(amdsmi_processor_handle processor_handle,
                                            uint32_t severity_mask, char* cper_data,
                                            uint64_t* buf_size, amdsmi_cper_hdr_t** cper_hdrs,
                                            uint64_t* entry_count, uint64_t* cursor) {
  std::string path;
  if (amd::smi::FileExists(static_cast<char const*>(processor_handle))) {
    path = std::string(static_cast<char const*>(processor_handle));
  } else {
    AMDSMI_CHECK_INIT();
    if (!amd::smi::is_sudo_user()) {
      return AMDSMI_STATUS_NO_PERM;
    }

    amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
    amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpu_device);
    if (status != AMDSMI_STATUS_SUCCESS) {
      return status;
    }
    path = std::string("/sys/kernel/debug/dri/") + std::to_string(gpu_device->get_card_id()) +
           "/amdgpu_ring_cper";
  }

  return amdsmi_get_gpu_cper_entries_by_path(path.c_str(), severity_mask, cper_data, buf_size,
                                             cper_hdrs, entry_count, cursor,
                                             get_product_serial_number(processor_handle));
}

amdsmi_status_t amdsmi_get_afids_from_cper(char* cper_buffer, uint32_t buf_size, uint64_t* afids,
                                           uint32_t* num_afids) {
  AMDSMI_CHECK_INIT();

  std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__ << "[AFIDS] begin\n";
  LOG_DEBUG(ss);

  if (!cper_buffer) {
    ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__
       << "[AFIDS] cper_buffer should be a valid memory address\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_INVAL;
  } else if (!buf_size) {
    ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__ << "[AFIDS] buf_size should be greater than 0\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_INVAL;
  } else if (!afids) {
    ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__
       << "[AFIDS] afids should be a valid memory address\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_INVAL;
  } else if (!num_afids) {
    ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__
       << "[AFIDS] num_afids should be a valid memory address\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_INVAL;
  } else if (!*num_afids) {
    ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__
       << "[AFIDS] num_afids should be greater than 0\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_INVAL;
  }

  // Validate the buffer holds a full header before dereferencing any header field
  if (buf_size < sizeof(amdsmi_cper_hdr_t)) {
    ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__ << "[AFIDS] cper buffer size: " << std::dec
       << buf_size << " is smaller than the cper header: (" << sizeof(amdsmi_cper_hdr_t) << ")\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_UNEXPECTED_SIZE;
  }
  const amdsmi_cper_hdr_t* cper = reinterpret_cast<const amdsmi_cper_hdr_t*>(cper_buffer);
  if ((cper->record_length < sizeof(amdsmi_cper_hdr_t)) || (cper->record_length > buf_size)) {
    ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__ << "[AFIDS] cper record length: " << std::dec
       << cper->record_length << " does not fit the buffer size: " << buf_size << "\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_UNEXPECTED_SIZE;
  } else if (strncmp(cper->signature, "CPER", 4) != 0) {
    ss << __PRETTY_FUNCTION__ << "\n:" << __LINE__
       << "[AFIDS] cper buffer does not have the correct signature\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_UNEXPECTED_DATA;
  }
  uint32_t i = 0;
  for (int afid : cper_decode(cper, buf_size)) {
    if (i < *num_afids) {
      afids[i] = static_cast<uint64_t>(afid);
    }
    ++i;
  }
  *num_afids = i;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_process_list(amdsmi_processor_handle processor_handle,
                                            uint32_t* max_processes, amdsmi_proc_info_t* list) {
  AMDSMI_CHECK_INIT();

  // Validate the max_processes pointer
  if (!max_processes) {
    return AMDSMI_STATUS_INVAL;
  }

  // Retrieve the GPU device associated with the processor handle
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t status_code = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status_code != AMDSMI_STATUS_SUCCESS) {
    return status_code;
  }

#ifdef ENABLE_WSL_BACKEND
  // rocdxg_smi_enum_processes()'s PIDs come from a WSL-only dxgkrnl ioctl
  // (WSL-guest/Linux PIDs), but query_process_vram() passes that same value
  // as D3DKMT_QUERYVIDEOMEMORYINFO.hProcess, which Windows documents as
  // requiring a real process handle (from OpenProcess), not a bare PID of
  // either OS. Unverified against hardware, so left unsupported rather than
  // risk reporting silently wrong per-process VRAM usage.
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  // Get the list of compute processes running on the GPU
  amd::smi::GPUComputeProcessList_t compute_process_list;
  status_code = gpu_device->amdgpu_get_compute_process_list(compute_process_list);
  if (status_code != AMDSMI_STATUS_SUCCESS) {
    return status_code;
  }

  // If max_processes is 0, return the number of processes currently running
  // If compute_process_list is empty, return success with max_processes set to 0
  if ((*max_processes == 0) || compute_process_list.empty()) {
    *max_processes = static_cast<uint32_t>(compute_process_list.size());
    return AMDSMI_STATUS_SUCCESS;
  }

  // Validate the list pointer
  if (!list) {
    return AMDSMI_STATUS_INVAL;
  }

  // Store the original size of max_processes
  const auto max_processes_original_size(*max_processes);
  auto idx = uint32_t(0);

  // Populate the list with process information
  for (auto& process : compute_process_list) {
    if (idx < *max_processes) {
      // Iterate over the map of processes and store the amdsmi_proc_info_t in the list
      list[idx++] = static_cast<amdsmi_proc_info_t>(process.second);
    } else {
      break;
    }
  }

  // Update max_processes to reflect the actual number of running processes
  *max_processes = static_cast<uint32_t>(compute_process_list.size());

  // Check if the caller-provided size for processes is sufficient to store all running processes
  return (max_processes_original_size >= static_cast<uint32_t>(compute_process_list.size()))
             ? AMDSMI_STATUS_SUCCESS
             : AMDSMI_STATUS_OUT_OF_RESOURCES;
}

static void merge_proc_into_pid_map(std::map<uint32_t, amdsmi_proc_info_by_pid_t>& pid_map,
                                    uint32_t gpu_index, const amdsmi_proc_info_t& proc_info) {
  auto& entry = pid_map[proc_info.pid];
  entry.pid = proc_info.pid;
  // A GPU whose KFD files and fdinfo do not show the process lists it without
  // a name, so the names come from the first GPU that has them, in any order.
  if (entry.name[0] == '\0') {
    std::strncpy(entry.name, proc_info.name, AMDSMI_MAX_STRING_LENGTH - 1);
    entry.name[AMDSMI_MAX_STRING_LENGTH - 1] = '\0';
  }
  if (entry.container_name[0] == '\0') {
    std::strncpy(entry.container_name, proc_info.container_name, AMDSMI_MAX_STRING_LENGTH - 1);
    entry.container_name[AMDSMI_MAX_STRING_LENGTH - 1] = '\0';
  }
  if (entry.num_gpus >= AMDSMI_MAX_DEVICES) return;
  auto& gpu_entry = entry.gpus[entry.num_gpus++];
  gpu_entry.gpu_index = gpu_index;
  gpu_entry.mem = proc_info.mem;
  gpu_entry.engine_usage.gfx = proc_info.engine_usage.gfx;
  gpu_entry.engine_usage.enc = proc_info.engine_usage.enc;
  gpu_entry.memory_usage.gtt_mem = proc_info.memory_usage.gtt_mem;
  gpu_entry.memory_usage.cpu_mem = proc_info.memory_usage.cpu_mem;
  gpu_entry.memory_usage.vram_mem = proc_info.memory_usage.vram_mem;
  gpu_entry.cu_occupancy = proc_info.cu_occupancy;
  gpu_entry.evicted_time = proc_info.evicted_time;
  gpu_entry.sdma_usage = proc_info.sdma_usage;
}

amdsmi_status_t amdsmi_get_gpu_process_list_by_pid(amdsmi_processor_handle* processor_handles,
                                                   uint32_t num_processors,
                                                   amdsmi_proc_info_by_pid_t* procs,
                                                   uint32_t* max_processes) {
  AMDSMI_CHECK_INIT();

  if (!processor_handles || num_processors == 0 || !max_processes) {
    return AMDSMI_STATUS_INVAL;
  }

  // The GPUs' lists share one listing of the KFD processes.
  SmiKfdListingScope listing_scope;

  // Collect processes from all GPUs, grouped by PID. Handles that are not GPUs
  // are skipped. A GPU whose list cannot be read, such as one that processes kept
  // starting on (AMDSMI_STATUS_RETRY), is left out rather than hiding the other
  // GPUs' processes. The first such error is returned only if no GPU's list is
  // read.
  std::map<uint32_t, amdsmi_proc_info_by_pid_t> pid_map;
  auto first_error = AMDSMI_STATUS_SUCCESS;
  bool was_any_read = false;
  for (uint32_t i = 0; i < num_processors; i++) {
    amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
    if (get_gpu_device_from_handle(processor_handles[i], &gpu_device) != AMDSMI_STATUS_SUCCESS) {
      continue;
    }
    amd::smi::GPUComputeProcessList_t compute_process_list;
    const amdsmi_status_t r = gpu_device->amdgpu_get_compute_process_list(compute_process_list);
    if (r != AMDSMI_STATUS_SUCCESS) {
      std::ostringstream ss;
      ss << __PRETTY_FUNCTION__ << " | Leaving out GPU " << gpu_device->get_gpu_id() << ": "
         << smi_amdgpu_get_status_string(r, false);
      LOG_WARN(ss);
      if (first_error == AMDSMI_STATUS_SUCCESS) {
        first_error = r;
      }
      continue;
    }
    was_any_read = true;
    for (const auto& [pid, proc_info] : compute_process_list) {
      merge_proc_into_pid_map(pid_map, gpu_device->get_gpu_id(), proc_info);
    }
  }
  if (!was_any_read && first_error != AMDSMI_STATUS_SUCCESS) {
    return first_error;
  }

  uint32_t num_pids = static_cast<uint32_t>(pid_map.size());

  // Size query: procs is NULL, return required count
  if (!procs) {
    *max_processes = num_pids;
    return AMDSMI_STATUS_SUCCESS;
  }

  const uint32_t capacity = *max_processes;
  *max_processes = num_pids;

  if (capacity == 0) {
    return AMDSMI_STATUS_SUCCESS;
  }

  // Copy results sorted by PID (std::map is already sorted)
  uint32_t idx = 0;
  for (auto& [pid, entry] : pid_map) {
    if (idx >= capacity) break;
    procs[idx++] = entry;
  }

  return (capacity >= num_pids) ? AMDSMI_STATUS_SUCCESS : AMDSMI_STATUS_OUT_OF_RESOURCES;
}

amdsmi_status_t amdsmi_get_power_info(amdsmi_processor_handle processor_handle,
                                      amdsmi_power_info_t* info) {
  AMDSMI_CHECK_INIT();

  amdsmi_status_t status;

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetPowerInfo(info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  info->socket_power = get_std_num_limit<decltype(info->socket_power)>();
  info->current_socket_power = get_std_num_limit<decltype(info->current_socket_power)>();
  info->average_socket_power = get_std_num_limit<decltype(info->average_socket_power)>();
  info->gfx_voltage = get_std_num_limit<decltype(info->gfx_voltage)>();
  info->soc_voltage = get_std_num_limit<decltype(info->soc_voltage)>();
  info->mem_voltage = get_std_num_limit<decltype(info->mem_voltage)>();
  info->power_limit = get_std_num_limit<decltype(info->power_limit)>();
  info->ubb_power = get_std_num_limit<decltype(info->ubb_power)>();

  amdsmi_gpu_metrics_t metrics = {};
  status = amdsmi_get_gpu_metrics_info(processor_handle, &metrics);
  if (status == AMDSMI_STATUS_SUCCESS) {
    if (metrics.current_socket_power != get_std_num_limit<decltype(metrics.current_socket_power)>())
      info->current_socket_power = metrics.current_socket_power;
    if (metrics.average_socket_power != get_std_num_limit<decltype(metrics.average_socket_power)>())
      info->average_socket_power = metrics.average_socket_power;
    if (metrics.voltage_gfx != get_std_num_limit<decltype(metrics.voltage_gfx)>())
      info->gfx_voltage = metrics.voltage_gfx;
    if (metrics.voltage_soc != get_std_num_limit<decltype(metrics.voltage_soc)>())
      info->soc_voltage = metrics.voltage_soc;
    if (metrics.voltage_mem != get_std_num_limit<decltype(metrics.voltage_mem)>())
      info->mem_voltage = metrics.voltage_mem;

    /* store something in socket power */
    if (info->current_socket_power != get_std_num_limit<decltype(info->current_socket_power)>())
      info->socket_power = info->current_socket_power;
    else if (info->average_socket_power !=
             get_std_num_limit<decltype(info->average_socket_power)>())
      info->socket_power = info->average_socket_power;
  }

  int power_limit = 0;
  // default the sensor_ind here to 0
  amdsmi_status_t status2 = smi_amdgpu_get_power_cap(gpu_device, 0, &power_limit);
  if (status2 == AMDSMI_STATUS_SUCCESS) {
    info->power_limit = static_cast<uint32_t>(power_limit);
  } else if (status2 == AMDSMI_STATUS_NOT_SUPPORTED) {
    status = AMDSMI_STATUS_SUCCESS;
  }

  // Read UBB (baseboard) power through the Device object's kDevBaseBoardPower
  // sysfs attribute.  XCP platform devices have no board/ directory so the
  // read silently fails and the sentinel value is kept.
  {
    uint64_t ubb_power_raw = 0;
    if (rsmi_wrapper(rsmi_dev_baseboard_power_get, processor_handle, 0, &ubb_power_raw) ==
        AMDSMI_STATUS_SUCCESS) {
      constexpr auto kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
      info->ubb_power = (ubb_power_raw <= kU32Max) ? static_cast<uint32_t>(ubb_power_raw)
                                                   : std::numeric_limits<uint32_t>::max();
    }
  }

  // Returning status from amdsmi_get_gpu_metrics_info() which should return SUCCESS
  // Getting power cap values may not be supported on all virtualized systems and should
  // not return a failure when the metrics values are ascertainable.
  return status;
}

amdsmi_status_t amdsmi_get_gpu_driver_info(amdsmi_processor_handle processor_handle,
                                           amdsmi_driver_info_t* info) {
  AMDSMI_CHECK_INIT();

  std::ostringstream ss;
  amdsmi_status_t status = AMDSMI_STATUS_SUCCESS;
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetDriverInfo(info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  std::memset(info, 0, sizeof(*info));
  int length = AMDSMI_MAX_STRING_LENGTH;

  // Get the driver version
  status = smi_amdgpu_get_driver_version(gpu_device, &length, info->driver_version);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex())
  std::string render_name = gpu_device->get_gpu_path();
  std::string path = "/dev/dri/" + render_name;
  if (render_name.empty() || !gpu_device->has_libdrm()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  ScopedFD drm_fd(path.c_str(), O_RDWR | O_CLOEXEC);
  if (!drm_fd.valid()) {
    ss << __PRETTY_FUNCTION__ << " | Failed to open " << path << ": " << strerror(errno)
       << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_FILE_ERROR, false);
    LOG_ERROR(ss);
    return AMDSMI_STATUS_FILE_ERROR;
  }
  amd::smi::AMDSmiLibraryLoader libdrm;
  status = libdrm.load(amd::smi::libdrm_amdgpu_sonames());
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load libdrm_amdgpu"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  // Define a function pointer for drmGetVersion
  typedef struct _drmVersion* (*drmGetVersion_t)(int fd);  // drmGetVersion
  drmGetVersion_t drm_get_version = nullptr;
  typedef void (*drmFreeVersion_t)(drmVersionPtr version);  // drmFreeVersion
  drmFreeVersion_t drm_free_version = nullptr;

  status =
      libdrm.load_symbol(reinterpret_cast<drmGetVersion_t*>(&drm_get_version), "drmGetVersion");
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load drmGetVersion symbol"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }
  status =
      libdrm.load_symbol(reinterpret_cast<drmGetVersion_t*>(&drm_free_version), "drmFreeVersion");
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load drmFreeVersion symbol"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  // Get the driver date
  auto version = drm_get_version(drm_fd);
  if (version == nullptr) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to get driver version"
       << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_DRM_ERROR, false);
    LOG_ERROR(ss);
    return AMDSMI_STATUS_DRM_ERROR;
  }

  const auto driver_date = smi_amdgpu_format_driver_date(version->date);
  snprintf(info->driver_date, AMDSMI_MAX_STRING_LENGTH, "%s", driver_date.c_str());

  // Get the driver name
  std::string driver_name = version->name;
  snprintf(info->driver_name, AMDSMI_MAX_STRING_LENGTH, "%s", driver_name.c_str());
  drm_free_version(version);
  libdrm.unload();
  ss << __PRETTY_FUNCTION__ << " | Driver version: " << info->driver_version << "\n"
     << " | Driver date: " << info->driver_date << "\n"
     << " | Driver name: " << info->driver_name << "\n"
     << " | Returning: " << smi_amdgpu_get_status_string(status, false);
  LOG_INFO(ss);
  return status;
}

// rpm is slow to start, so the amdgpu-kmod versions of the running kernel are kept. A failed
// lookup is asked again after kKmodRetryInterval.
static KmodVersionCache g_kmod_version_cache{kRpmPath};

static std::vector<std::string> amdgpu_kmod_versions(std::string_view release) {
  return g_kmod_version_cache.versions(release);
}

amdsmi_status_t amdsmi_get_gpu_driver_info_v2(amdsmi_processor_handle processor_handle,
                                              amdsmi_driver_info_v2_t* info) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetDriverInfoV2(info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  std::memset(info, 0, sizeof(*info));

  amdsmi_driver_info_t base{};
  status = amdsmi_get_gpu_driver_info(processor_handle, &base);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  std::memcpy(info->driver_version, base.driver_version, sizeof(info->driver_version));
  std::memcpy(info->driver_date, base.driver_date, sizeof(info->driver_date));
  std::memcpy(info->driver_name, base.driver_name, sizeof(info->driver_name));

  // The package lookup is best effort: when it fails, the package fields stay empty.
  utsname uts{};
  if (uname(&uts) != 0) {
    uts = utsname{};
  }
  status = smi_amdgpu_get_driver_versions(base.driver_version, kAmdgpuDkmsRoot, uts,
                                          amdgpu_kmod_versions, info);

  const char* package_name = "none";
  if (info->driver_package == AMDSMI_DRIVER_PACKAGE_DKMS) {
    package_name = "amdgpu-dkms";
  } else if (info->driver_package == AMDSMI_DRIVER_PACKAGE_KMOD) {
    package_name = "amdgpu-kmod";
  }
  std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << " | Driver version: " << info->driver_version << "\n"
     << " | Driver kernel version: " << info->driver_kernel_version << "\n"
     << " | amdgpu driver version: " << info->amdgpu_driver_version << "\n"
     << " | Driver build version: " << info->driver_build_version << "\n"
     << " | Driver full version: " << info->driver_full_version << "\n"
     << " | Driver package: " << package_name << "\n"
     << " | Returning: " << smi_amdgpu_get_status_string(status, false);
  LOG_INFO(ss);
  return status;
}

amdsmi_status_t amdsmi_get_pcie_info(amdsmi_processor_handle processor_handle,
                                     amdsmi_pcie_info_t* info) {
  AMDSMI_CHECK_INIT();
  std::ostringstream ss;

  amdsmi_status_t status = AMDSMI_STATUS_SUCCESS;
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) return r;
#ifdef ENABLE_WSL_BACKEND
  // Check feature support before nullptr so NOT_SUPPORTED takes priority over INVAL.
  if (auto* b = gpu_device->backend()) return b->GetPcieInfo(info);
#endif

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex())

  FILE* fp;
  double pcie_speed = 0;
  unsigned pcie_width = 0;

  memset((void*)info, 0, sizeof(*info));

  std::string path_max_link_width = amd::smi::test_hooks::SysfsDrmRoot() + "/" +
                                    gpu_device->get_gpu_path() + "/device/max_link_width";
  fp = fopen(path_max_link_width.c_str(), "r");
  if (fp) {
    if (fscanf(fp, "%d", &pcie_width) != 1) {
      fclose(fp);
      ss << __PRETTY_FUNCTION__ << " | Failed to parse: " << path_max_link_width;
      LOG_ERROR(ss);
      return AMDSMI_STATUS_API_FAILED;
    }
    fclose(fp);
  } else {
    ss << __PRETTY_FUNCTION__ << " | Failed to open file: " << path_max_link_width
       << " | returning AMDSMI_STATUS_NOT_SUPPORTED";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
  info->pcie_static.max_pcie_width = (uint16_t)pcie_width;

  std::string path_max_link_speed = amd::smi::test_hooks::SysfsDrmRoot() + "/" +
                                    gpu_device->get_gpu_path() + "/device/max_link_speed";
  fp = fopen(path_max_link_speed.c_str(), "r");
  if (fp) {
    if (fscanf(fp, "%lf %*s", &pcie_speed) != 1) {
      fclose(fp);
      std::ostringstream ss;
      ss << __PRETTY_FUNCTION__ << " | Failed to parse: " << path_max_link_speed;
      LOG_ERROR(ss);
      return AMDSMI_STATUS_API_FAILED;
    }
    fclose(fp);
  } else {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | Failed to open file: " << path_max_link_speed;
    LOG_ERROR(ss);
    return AMDSMI_STATUS_API_FAILED;
  }

  // pcie speed in sysfs returns in GT/s
  info->pcie_static.max_pcie_speed = static_cast<uint32_t>(pcie_speed * 1000);

  switch (info->pcie_static.max_pcie_speed) {
    case 2500:
      info->pcie_static.pcie_interface_version = 1;
      break;
    case 5000:
      info->pcie_static.pcie_interface_version = 2;
      break;
    case 8000:
      info->pcie_static.pcie_interface_version = 3;
      break;
    case 16000:
      info->pcie_static.pcie_interface_version = 4;
      break;
    case 32000:
      info->pcie_static.pcie_interface_version = 5;
      break;
    case 64000:
      info->pcie_static.pcie_interface_version = 6;
      break;
    default:
      info->pcie_static.pcie_interface_version = 0;
  }

  if (smi_amdgpu_has_xgmi_host_link(gpu_device)) {
    info->pcie_static.max_pcie_width = std::numeric_limits<uint16_t>::max();
    info->pcie_static.max_pcie_speed = std::numeric_limits<uint32_t>::max();
    info->pcie_static.pcie_interface_version = std::numeric_limits<uint32_t>::max();
  }

  // default to PCIe
  info->pcie_static.slot_type = AMDSMI_CARD_FORM_FACTOR_PCIE;
  rsmi_pcie_slot_type_t slot_type;
  status = rsmi_wrapper(rsmi_dev_pcie_slot_type_get, processor_handle, 0, &slot_type);
  if (status == AMDSMI_STATUS_SUCCESS) {
    switch (slot_type) {
      case RSMI_PCIE_SLOT_PCIE:
        info->pcie_static.slot_type = AMDSMI_CARD_FORM_FACTOR_PCIE;
        break;
      case RSMI_PCIE_SLOT_OAM:
        info->pcie_static.slot_type = AMDSMI_CARD_FORM_FACTOR_OAM;
        break;
      case RSMI_PCIE_SLOT_CEM:
        info->pcie_static.slot_type = AMDSMI_CARD_FORM_FACTOR_CEM;
        break;
      case RSMI_PCIE_SLOT_EAM:
        info->pcie_static.slot_type = AMDSMI_CARD_FORM_FACTOR_EAM;
        break;
      default:
        info->pcie_static.slot_type = AMDSMI_CARD_FORM_FACTOR_UNKNOWN;
    }
  }

  // metrics
  amdsmi_gpu_metrics_t metric_info = {};
  status = amdsmi_get_gpu_metrics_info(processor_handle, &metric_info);
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  info->pcie_metric.pcie_width = metric_info.pcie_link_width;
  // gpu metrics is inconsistent with pcie_speed values, if 0-6 then it needs to be translated
  if (metric_info.pcie_link_speed <= 6) {
    status = smi_amdgpu_get_pcie_speed_from_pcie_type(
        metric_info.pcie_link_speed, &info->pcie_metric.pcie_speed);  // mapping to MT/s
  } else {
    // gpu metrics returns pcie link speed in .1 GT/s ex. 160 vs 16
    info->pcie_metric.pcie_speed =
        translate_umax_or_assign_value<decltype(info->pcie_metric.pcie_speed)>(
            metric_info.pcie_link_speed, (metric_info.pcie_link_speed * 100));
  }

  // additional pcie related metrics
  /**
   * pcie_metric.pcie_bandwidth:      MB/s  (uint32_t)
   * metric_info.pcie_bandwidth_inst: GB/s  (uint64_t)
   */
  info->pcie_metric.pcie_bandwidth =
      translate_umax_or_assign_value<decltype(info->pcie_metric.pcie_bandwidth)>(
          metric_info.pcie_bandwidth_inst, metric_info.pcie_bandwidth_inst);
  info->pcie_metric.pcie_replay_count = metric_info.pcie_replay_count_acc;
  info->pcie_metric.pcie_l0_to_recovery_count = metric_info.pcie_l0_to_recov_count_acc;
  info->pcie_metric.pcie_replay_roll_over_count = metric_info.pcie_replay_rover_count_acc;
  info->pcie_metric.pcie_nak_received_count = metric_info.pcie_nak_rcvd_count_acc;
  info->pcie_metric.pcie_nak_sent_count = metric_info.pcie_nak_sent_count_acc;
  info->pcie_metric.pcie_lc_perf_other_end_recovery_count = translate_umax_or_assign_value<
      decltype(info->pcie_metric.pcie_lc_perf_other_end_recovery_count)>(
      metric_info.pcie_lc_perf_other_end_recovery, (metric_info.pcie_lc_perf_other_end_recovery));

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_xcd_counter(amdsmi_processor_handle processor_handle,
                                           uint16_t* xcd_count) {
  return rsmi_wrapper(rsmi_dev_metrics_xcd_counter_get, processor_handle, 0, xcd_count);
}

amdsmi_status_t amdsmi_get_processor_handle_from_bdf(amdsmi_bdf_t bdf,
                                                     amdsmi_processor_handle* processor_handle) {
  amdsmi_status_t status;
  uint32_t socket_count = 0;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  status = amdsmi_get_socket_handles(&socket_count, nullptr);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  std::vector<amdsmi_socket_handle> sockets(socket_count);

  status = amdsmi_get_socket_handles(&socket_count, sockets.data());
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }
  std::ostringstream bdf_sstream;
  bdf_sstream << __PRETTY_FUNCTION__
              << " | [bdf] domain_number:" << "bus_number:" << "device_number."
              << "function_number = ";
  bdf_sstream << std::hex << std::setfill('0') << std::setw(4) << bdf.domain_number << ":";
  bdf_sstream << std::hex << std::setfill('0') << std::setw(2) << bdf.bus_number << ":";
  bdf_sstream << std::hex << std::setfill('0') << std::setw(2) << bdf.device_number << ".";
  bdf_sstream << std::hex << std::setfill('0') << +bdf.function_number;
  // std::cout << __PRETTY_FUNCTION__ << " BDF: " << bdf_sstream.str() << std::endl;
  LOG_DEBUG(bdf_sstream);

  for (unsigned int i = 0; i < socket_count; i++) {
    // Get the processor count available for the socket.
    uint32_t processor_count = 0;
    status = amdsmi_get_processor_handles(sockets[i], &processor_count, nullptr);

    // Allocate the memory for the device handlers on the socket
    std::vector<amdsmi_processor_handle> processor_handles(processor_count);
    // Get all processors of the socket
    status = amdsmi_get_processor_handles(sockets[i], &processor_count, processor_handles.data());
    if (status != AMDSMI_STATUS_SUCCESS) {
      return status;
    }
    for (uint32_t idx = 0; idx < processor_count; idx++) {
      amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
      status = get_gpu_device_from_handle(processor_handles[idx], &gpu_device);
      if (status != AMDSMI_STATUS_SUCCESS) {
        return status;
      }
      amdsmi_bdf_t found_bdf = gpu_device->get_bdf();
      bdf_sstream << __PRETTY_FUNCTION__
                  << " | [found_bdf] domain_number:" << "bus_number:" << "device_number."
                  << "function_number = ";
      bdf_sstream << std::hex << std::setfill('0') << std::setw(4) << found_bdf.domain_number
                  << ":";
      bdf_sstream << std::hex << std::setfill('0') << std::setw(2) << found_bdf.bus_number << ":";
      bdf_sstream << std::hex << std::setfill('0') << std::setw(2) << found_bdf.device_number
                  << ".";
      bdf_sstream << std::hex << std::setfill('0') << +found_bdf.function_number;
      // std::cout << __PRETTY_FUNCTION__ << " BDF: " << bdf_sstream.str() << std::endl;
      LOG_DEBUG(bdf_sstream);

      if ((bdf.bus_number == found_bdf.bus_number) &&
          (bdf.device_number == found_bdf.device_number) &&
          (bdf.domain_number == found_bdf.domain_number) &&
          (bdf.function_number == found_bdf.function_number)) {
        *processor_handle = processor_handles[idx];
        return AMDSMI_STATUS_SUCCESS;
      }
    }
  }

  return AMDSMI_STATUS_API_FAILED;
}

amdsmi_status_t amdsmi_get_link_topology_nearest(amdsmi_processor_handle processor_handle,
                                                 amdsmi_link_type_t link_type,
                                                 amdsmi_topology_nearest_t* topology_nearest_info) {
  if (topology_nearest_info == nullptr) {
    return amdsmi_status_t::AMDSMI_STATUS_INVAL;
  }

  if (link_type < amdsmi_link_type_t::AMDSMI_LINK_TYPE_INTERNAL ||
      link_type > amdsmi_link_type_t::AMDSMI_LINK_TYPE_UNKNOWN) {
    return amdsmi_status_t::AMDSMI_STATUS_INVAL;
  }

  auto status(amdsmi_status_t::AMDSMI_STATUS_SUCCESS);

  struct LinkTopolyInfo_t {
    amdsmi_processor_handle target_processor_handle;
    amdsmi_link_type_t link_type;
    bool is_accessible;
    uint64_t num_hops;
    uint64_t link_weight;
  };

  /*
   *  Note: The link topology table is sorted by the number of hops and link weight.
   */
  struct LinkTopogyOrderCmp_t {
    constexpr bool operator()(const LinkTopolyInfo_t& left,
                              const LinkTopolyInfo_t& right) const noexcept {
      if (left.num_hops == right.num_hops) {
        return (left.num_hops >= right.num_hops);
      } else {
        return (left.link_weight > right.link_weight);
      }
    }
  };
  std::priority_queue<LinkTopolyInfo_t, std::vector<LinkTopolyInfo_t>, LinkTopogyOrderCmp_t>
      link_topology_order{};
  //

  AMDSMI_CHECK_INIT();
  // The loop below skips every device it cannot query, so a bad handle would look like "no
  // nearest GPU" unless it is rejected here.
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  if (auto api_status = get_gpu_device_from_handle(processor_handle, &gpu_device);
      (api_status != amdsmi_status_t::AMDSMI_STATUS_SUCCESS)) {
    return api_status;
  }

  auto socket_counter = uint32_t(0);
  if (auto api_status = amdsmi_get_socket_handles(&socket_counter, nullptr);
      (api_status != amdsmi_status_t::AMDSMI_STATUS_SUCCESS)) {
    return api_status;
  }

  std::vector<amdsmi_socket_handle> socket_list(socket_counter);
  if (auto api_status = amdsmi_get_socket_handles(&socket_counter, socket_list.data());
      (api_status != amdsmi_status_t::AMDSMI_STATUS_SUCCESS)) {
    return api_status;
  }

  uint32_t device_counter(AMDSMI_MAX_DEVICES * AMDSMI_MAX_NUM_XCP);
  amdsmi_processor_handle device_list[AMDSMI_MAX_DEVICES * AMDSMI_MAX_NUM_XCP];
  for (auto socket_idx = uint32_t(0); socket_idx < socket_counter; ++socket_idx) {
    if (auto api_status =
            amdsmi_get_processor_handles(socket_list[socket_idx], &device_counter, device_list);
        (api_status != amdsmi_status_t::AMDSMI_STATUS_SUCCESS)) {
      return api_status;
    }

    for (auto device_idx = uint32_t(0); device_idx < device_counter; ++device_idx) {
      /*  Note: Skip the processor handle that is being queried. */
      if (processor_handle != device_list[device_idx]) {
        // Accessibility?
        auto is_accessible(false);
        if (auto api_status =
                amdsmi_is_P2P_accessible(processor_handle, device_list[device_idx], &is_accessible);
            (api_status != amdsmi_status_t::AMDSMI_STATUS_SUCCESS) || !is_accessible) {
          continue;
        }

        // Link type matches what we are searching for?
        auto link_type_new = link_type;
        auto num_hops = uint64_t(0);
        if (auto api_status = amdsmi_topo_get_link_type(processor_handle, device_list[device_idx],
                                                        &num_hops, &link_type_new);
            (api_status != amdsmi_status_t::AMDSMI_STATUS_SUCCESS) ||
            (link_type_new != link_type)) {
          continue;
        }

        // Link weights
        auto link_weight = uint64_t(0);
        if (auto api_status = amdsmi_topo_get_link_weight(processor_handle, device_list[device_idx],
                                                          &link_weight);
            (api_status != amdsmi_status_t::AMDSMI_STATUS_SUCCESS)) {
          continue;
        }

        // Topology nearest info
        LinkTopolyInfo_t link_info = {.target_processor_handle = device_list[device_idx],
                                      .link_type = link_type,
                                      .is_accessible = is_accessible,
                                      .num_hops = num_hops,
                                      .link_weight = link_weight};
        link_topology_order.push(link_info);
      }
    }
  }

  /*
   *  Note: The link topology table is sorted by the number of hops and link weight.
   */
  std::fill(std::begin(topology_nearest_info->processor_list),
            std::end(topology_nearest_info->processor_list), nullptr);
  topology_nearest_info->count = static_cast<uint32_t>(link_topology_order.size());
  auto topology_nearest_counter = uint32_t(0);
  while (!link_topology_order.empty()) {
    auto link_info = link_topology_order.top();
    link_topology_order.pop();

    if (topology_nearest_counter < (AMDSMI_MAX_DEVICES * AMDSMI_MAX_NUM_XCP)) {
      topology_nearest_info->processor_list[topology_nearest_counter++] =
          link_info.target_processor_handle;
    }
  }

  return status;
}

static const std::map<amdsmi_virtualization_mode_t, std::string> virtualization_mode_map = {
    {AMDSMI_VIRTUALIZATION_MODE_UNKNOWN, "UNKNOWN"},
    {AMDSMI_VIRTUALIZATION_MODE_BAREMETAL, "BAREMETAL"},
    {AMDSMI_VIRTUALIZATION_MODE_HOST, "HOST"},
    {AMDSMI_VIRTUALIZATION_MODE_GUEST, "GUEST"},
    {AMDSMI_VIRTUALIZATION_MODE_PASSTHROUGH, "PASSTHROUGH"}};

amdsmi_status_t amdsmi_get_gpu_virtualization_mode(amdsmi_processor_handle processor_handle,
                                                   amdsmi_virtualization_mode_t* mode) {
  AMDSMI_CHECK_INIT();
  std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << " | start";
  LOG_INFO(ss);
  if (mode == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  struct drm_amdgpu_info_device dev_info = {};
  *mode = AMDSMI_VIRTUALIZATION_MODE_UNKNOWN;

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t r = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (r != AMDSMI_STATUS_SUCCESS) {
    return r;
  }
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  amdsmi_status_t status;
  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex())

  std::string render_name = gpu_device->get_gpu_path();
  std::string path = "/dev/dri/" + render_name;
  if (render_name.empty() || !gpu_device->has_libdrm()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  ScopedFD drm_fd(path.c_str(), O_RDWR | O_CLOEXEC);
  if (!drm_fd.valid()) {
    ss << __PRETTY_FUNCTION__ << " | Failed to open " << path << ": " << strerror(errno)
       << "; Returning: " << smi_amdgpu_get_status_string(AMDSMI_STATUS_FILE_ERROR, false);
    LOG_ERROR(ss);
    return AMDSMI_STATUS_FILE_ERROR;
  }

  amd::smi::AMDSmiLibraryLoader libdrm;
  status = libdrm.load(amd::smi::libdrm_amdgpu_sonames());
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load libdrm_amdgpu"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  typedef drmVersionPtr (*drmGetVersion_t)(int fd);
  typedef void (*drmFreeVersion_t)(drmVersionPtr version);

  drmGetVersion_t drm_get_version = nullptr;
  drmFreeVersion_t drm_free_version = nullptr;
  // Load the drmGetVersion symbol
  status =
      libdrm.load_symbol(reinterpret_cast<drmGetVersion_t*>(&drm_get_version), "drmGetVersion");
  if (status != AMDSMI_STATUS_SUCCESS) {
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load drmGetVersion symbol"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  // Load the drmFreeVersion symbol
  status =
      libdrm.load_symbol(reinterpret_cast<drmFreeVersion_t*>(&drm_free_version), "drmFreeVersion");
  if (status != AMDSMI_STATUS_SUCCESS) {
    drm_free_version = nullptr;
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load drmFreeVersion symbol"
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  // get drm version. If it's older than 3.62.0, then say not supported and exit.
  auto drm_version = drm_get_version(drm_fd);
  // minimum version that supports getting of virtualization mode
  int major_version = 3;
  int minor_version = 62;
  int patch_version = 0;
  bool isDRMVersionSupported = false;
  ((drm_version->version_major >= major_version) && (drm_version->version_minor >= minor_version) &&
           (drm_version->version_patchlevel >= patch_version)
       ? isDRMVersionSupported = true
       : isDRMVersionSupported = false);
  ss << __PRETTY_FUNCTION__ << " | drm_version: " << std::dec << drm_version->version_major << "."
     << drm_version->version_minor << "." << drm_version->version_patchlevel << "\n"
     << " | isDRMVersionSupported: " << (isDRMVersionSupported ? "TRUE" : "FALSE") << "\n"
     << " | Expecting version >= " << major_version << "." << minor_version << "." << patch_version
     << "\n"
     << "; Returning: "
     << (isDRMVersionSupported ? smi_amdgpu_get_status_string(AMDSMI_STATUS_SUCCESS, false)
                               : smi_amdgpu_get_status_string(AMDSMI_STATUS_NOT_SUPPORTED, false));
  LOG_INFO(ss);

  // Check if the version is supported
  // If not, then return not supported
  if (isDRMVersionSupported == false) {
    drm_free_version(drm_version);
    libdrm.unload();
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  // Get the device info
  typedef int (*drmCommandWrite_t)(int fd, unsigned long drmCommandIndex, void* data,
                                   unsigned long size);
  drmCommandWrite_t drmCommandWrite = nullptr;

  // load symbol from libdrm
  status =
      libdrm.load_symbol(reinterpret_cast<drmCommandWrite_t*>(&drmCommandWrite), "drmCommandWrite");
  if (status != AMDSMI_STATUS_SUCCESS) {
    drm_free_version(drm_version);
    libdrm.unload();
    ss << __PRETTY_FUNCTION__ << " | Failed to load drmCommandWrite symbol: " << strerror(errno)
       << "; Returning: " << smi_amdgpu_get_status_string(status, false);
    LOG_ERROR(ss);
    return status;
  }

  // Get the device info
  memset(&dev_info, 0, sizeof(struct drm_amdgpu_info_device));
  struct drm_amdgpu_info request = {};
  memset(&request, 0, sizeof(request));
  request.return_pointer = reinterpret_cast<unsigned long long>(&dev_info);
  request.return_size = sizeof(struct drm_amdgpu_info_device);
  request.query = AMDGPU_INFO_DEV_INFO;
  auto drm_write =
      drmCommandWrite(drm_fd, DRM_AMDGPU_INFO, &request, sizeof(struct drm_amdgpu_info));
  ss << __PRETTY_FUNCTION__ << " | drm_fd: " << std::dec << drm_fd << "\n"
     << " | path: " << path << "\n"
     << " | drmCommandWrite: " << drm_write << "\n"
     << " | drmCommandWrite returned: " << strerror(errno) << "\n"
     << " | dev_info.ids_flags: " << dev_info.ids_flags << "\n"
     << " | dev_info.ids_flags size: " << sizeof(dev_info.ids_flags) << "\n"
     << " | dev_info.pci_rev: 0x" << std::setw(4) << std::setfill('0') << std::hex
     << dev_info.pci_rev << "\n"
     << " | dev_info.device_id: 0x" << std::setw(4) << std::setfill('0') << std::hex
     << dev_info.device_id;
  LOG_INFO(ss);

  if (drm_write == 0) {
    uint32_t ids_flag =
        ((dev_info.ids_flags & AMDGPU_IDS_FLAGS_MODE_MASK) >> AMDGPU_IDS_FLAGS_MODE_SHIFT);
    switch (ids_flag) {
      case 0:
        *mode = AMDSMI_VIRTUALIZATION_MODE_BAREMETAL;
        break;
      case 1:
        *mode = AMDSMI_VIRTUALIZATION_MODE_GUEST;
        break;
      case 2:
        *mode = AMDSMI_VIRTUALIZATION_MODE_PASSTHROUGH;
        break;
      default:
        *mode = AMDSMI_VIRTUALIZATION_MODE_UNKNOWN;
        break;
    }
    std::string mode_str = "UNKNOWN";
    if (virtualization_mode_map.find(*mode) != virtualization_mode_map.end()) {
      mode_str.clear();
      mode_str = virtualization_mode_map.at(*mode);
    }
    ss << __PRETTY_FUNCTION__ << " | ids_flag: " << std::dec << ids_flag << "\n"
       << " | dev_info.ids_flags: 0x" << std::hex << std::setw(8) << std::setfill('0')
       << dev_info.ids_flags << "\n"
       << " | *mode: " << mode_str << "\n"
       << " | Returning: " << smi_amdgpu_get_status_string(status, false) << std::endl;
    LOG_INFO(ss);
  } else {
    ss << __PRETTY_FUNCTION__ << " | Failed to get device info: " << strerror(errno)
       << " | returning AMDSMI_STATUS_DRM_ERROR";
    LOG_ERROR(ss);
    *mode = AMDSMI_VIRTUALIZATION_MODE_UNKNOWN;
    status = AMDSMI_STATUS_DRM_ERROR;
  }
  drm_free_version(drm_version);
  libdrm.unload();
  return status;
}

// PTL

bool amdsmi_is_supported_format(const std::vector<amdsmi_ptl_data_format_t>& supported,
                                amdsmi_ptl_data_format_t fmt) {
  return std::find(supported.begin(), supported.end(), fmt) != supported.end();
}

amdsmi_status_t amdsmi_get_gpu_ptl_state(amdsmi_processor_handle processor_handle, bool* enabled) {
  return rsmi_wrapper(rsmi_get_gpu_ptl_state, processor_handle, 0, enabled);
}

amdsmi_status_t amdsmi_set_gpu_ptl_state(amdsmi_processor_handle processor_handle, bool enable) {
  return rsmi_wrapper(rsmi_set_gpu_ptl_state, processor_handle, 0, enable);
}

// Mapping for PTL string <-> enum
struct PtlFormatMapEntry {
  const char* token;
  amdsmi_ptl_data_format_t fmt;
};

PtlFormatMapEntry kPtlFormatMap[] = {
    {"I8", AMDSMI_PTL_DATA_FORMAT_I8},         {"F16", AMDSMI_PTL_DATA_FORMAT_F16},
    {"BF16", AMDSMI_PTL_DATA_FORMAT_BF16},     {"F32", AMDSMI_PTL_DATA_FORMAT_F32},
    {"F64", AMDSMI_PTL_DATA_FORMAT_F64},       {"F8", AMDSMI_PTL_DATA_FORMAT_F8},
    {"VECTOR", AMDSMI_PTL_DATA_FORMAT_VECTOR},
};
static constexpr size_t kPtlFormatMapSize = sizeof(kPtlFormatMap) / sizeof(kPtlFormatMap[0]);

// Given string, return ptl data format enum
amdsmi_ptl_data_format_t token_to_amdsmi_fmt(std::string token) {
  token = amd::smi::trim(token);
  if (token.empty()) {
    return AMDSMI_PTL_DATA_FORMAT_INVALID;
  }

  // Ensure upper case for comparison
  for (auto& c : token) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }

  for (size_t i = 0; i < kPtlFormatMapSize; ++i) {
    if (token == kPtlFormatMap[i].token) {
      return kPtlFormatMap[i].fmt;
    }
  }
  return AMDSMI_PTL_DATA_FORMAT_INVALID;
}

// Given ptl format, return string representation
const char* amdsmi_fmt_to_token(amdsmi_ptl_data_format_t fmt) {
  for (size_t i = 0; i < kPtlFormatMapSize; ++i) {
    if (kPtlFormatMap[i].fmt == fmt) {
      return kPtlFormatMap[i].token;
    }
  }
  return "N/A";
}

// Internal only helper to create supported ptl formats
amdsmi_status_t amdsmi_read_supported_ptl_formats(amdsmi_processor_handle processor_handle,
                                                  std::vector<amdsmi_ptl_data_format_t>& out) {
  out.clear();

  std::string line;
  {
    char buf[AMDSMI_MAX_STRING_LENGTH] = {0};
    amdsmi_status_t st = rsmi_wrapper(rsmi_read_supported_ptl_formats, processor_handle, 0U, buf,
                                      static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));

    if (st != AMDSMI_STATUS_SUCCESS) {
      return st;
    }
    line.assign(buf);
  }

  line = amd::smi::trim(line);
  auto tokens = split_string(line, ',');
  if (tokens.empty()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  for (const auto& t : tokens) {
    amdsmi_ptl_data_format_t f = token_to_amdsmi_fmt(t);
    if (f == AMDSMI_PTL_DATA_FORMAT_INVALID) {
      return AMDSMI_STATUS_UNEXPECTED_DATA;
    }
    out.push_back(f);
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_ptl_formats(amdsmi_processor_handle processor_handle,
                                           amdsmi_ptl_data_format_t* data_format1,
                                           amdsmi_ptl_data_format_t* data_format2) {
  if (data_format1 == nullptr || data_format2 == nullptr) {
    return AMDSMI_STATUS_ARG_PTR_NULL;
  }
  *data_format1 = AMDSMI_PTL_DATA_FORMAT_INVALID;
  *data_format2 = AMDSMI_PTL_DATA_FORMAT_INVALID;

  // Ensure PTL enabled
  bool enabled = false;
  amdsmi_status_t st = amdsmi_get_gpu_ptl_state(processor_handle, &enabled);
  if (st != AMDSMI_STATUS_SUCCESS) {
    return st;
  }
  if (!enabled) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  // Read ptl sysfs
  std::string line;
  {
    char buf[AMDSMI_MAX_STRING_LENGTH] = {0};
    st = rsmi_wrapper(rsmi_get_gpu_ptl_formats, processor_handle, 0U, buf,
                      static_cast<uint32_t>(AMDSMI_MAX_STRING_LENGTH));
    if (st != AMDSMI_STATUS_SUCCESS) {
      return st;
    }
    line.assign(buf);
  }

  line = amd::smi::trim(line);
  auto tokens = split_string(line, ',');
  if (tokens.empty() || tokens.size() != 2) {
    return AMDSMI_STATUS_UNEXPECTED_SIZE;  // malformed sysfs content
  }

  // Parse tokens
  amdsmi_ptl_data_format_t f1 = token_to_amdsmi_fmt(tokens[0]);
  if (f1 == AMDSMI_PTL_DATA_FORMAT_INVALID) {
    return AMDSMI_STATUS_UNEXPECTED_DATA;
  }

  amdsmi_ptl_data_format_t f2 = token_to_amdsmi_fmt(tokens[1]);
  if (f2 == AMDSMI_PTL_DATA_FORMAT_INVALID) {
    return AMDSMI_STATUS_UNEXPECTED_DATA;
  }

  *data_format1 = f1;
  *data_format2 = f2;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_gpu_ptl_formats(amdsmi_processor_handle processor_handle,
                                           amdsmi_ptl_data_format_t data_format1,
                                           amdsmi_ptl_data_format_t data_format2) {
  if (data_format1 == AMDSMI_PTL_DATA_FORMAT_INVALID ||
      data_format2 == AMDSMI_PTL_DATA_FORMAT_INVALID || data_format1 == data_format2) {
    return AMDSMI_STATUS_UNEXPECTED_DATA;
  }

  // Ensure PTL enabled
  bool enabled = false;
  amdsmi_status_t st = amdsmi_get_gpu_ptl_state(processor_handle, &enabled);
  if (st != AMDSMI_STATUS_SUCCESS) {
    return st;
  }
  if (!enabled) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  // Read supported formats and check both are allowed
  std::vector<amdsmi_ptl_data_format_t> supported;
  st = amdsmi_read_supported_ptl_formats(processor_handle, supported);
  if (st != AMDSMI_STATUS_SUCCESS) {
    return st;
  }

  if (!amdsmi_is_supported_format(supported, data_format1) ||
      !amdsmi_is_supported_format(supported, data_format2)) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  // Convert enums to string
  std::string format =
      std::string(amdsmi_fmt_to_token(data_format1)) + "," + amdsmi_fmt_to_token(data_format2);

  return rsmi_wrapper(rsmi_set_gpu_ptl_formats, processor_handle, 0, format.c_str());
}

amdsmi_status_t amdsmi_get_cpu_affinity_with_scope(amdsmi_processor_handle processor_handle,
                                                   uint32_t cpu_set_size, uint64_t* cpu_set,
                                                   amdsmi_affinity_scope_t scope) {
  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || cpu_set == nullptr || cpu_set_size == 0) {
    return AMDSMI_STATUS_INVAL;
  }

  // Retrieve GPU device from the processor handle
  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t status = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  uint32_t numa_node;
  status = amdsmi_topo_get_numa_node_number(processor_handle, &numa_node);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  int32_t node_id = static_cast<int32_t>(numa_node);

  status = amdsmi_get_gpu_topo_numa_affinity(processor_handle, &node_id);
  if (status != AMDSMI_STATUS_SUCCESS) {
    return status;
  }

  std::memset(cpu_set, 0, cpu_set_size * sizeof(uint64_t));
  switch (scope) {
    case AMDSMI_AFFINITY_SCOPE_NODE: {
      if (node_id < 0) {
        return AMDSMI_STATUS_NOT_FOUND;
      }
      std::vector<uint64_t> bitmask = gpu_device->get_bitmask_from_numa_node(node_id, cpu_set_size);
      if (bitmask[0] == std::numeric_limits<int32_t>::max()) {
        return AMDSMI_STATUS_REFCOUNT_OVERFLOW;
      } else {
        std::memcpy(cpu_set, bitmask.data(), cpu_set_size * sizeof(uint64_t));
      }
      break;
    }

    case AMDSMI_AFFINITY_SCOPE_SOCKET: {
      uint32_t drm_card = gpu_device->get_card_id();
      std::vector<uint64_t> bitmask =
          gpu_device->get_bitmask_from_local_cpulist(drm_card, cpu_set_size);
      if (bitmask[0] == std::numeric_limits<int32_t>::max()) {
        return AMDSMI_STATUS_REFCOUNT_OVERFLOW;
      } else {
        std::memcpy(cpu_set, bitmask.data(), cpu_set_size * sizeof(uint64_t));
      }
      break;
    }

    default:
      return AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS;
  }

  return AMDSMI_STATUS_SUCCESS;
}

#ifdef ENABLE_ESMI_LIB
static amdsmi_status_t validate_cpu_processor_handle(amdsmi_processor_handle processor_handle,
                                                     amdsmi_processor_type_t expected_type) {
  AMDSMI_CHECK_INIT();
  amd::smi::AMDSmiProcessor* processor = nullptr;
  amdsmi_status_t status =
      amd::smi::AMDSmiSystem::getInstance().handle_to_processor(processor_handle, &processor);
  if (status != AMDSMI_STATUS_SUCCESS) return status;
  return processor->get_processor_type() == expected_type ? AMDSMI_STATUS_SUCCESS
                                                          : AMDSMI_STATUS_NOT_SUPPORTED;
}

static amdsmi_status_t amdsmi_errno_to_esmi_status(amdsmi_status_t status) {
  for (auto& iter : amd::smi::esmi_status_map) {
    if (iter.first == static_cast<esmi_status_t>(status)) return iter.second;
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_threads_per_core(uint32_t* threads_per_core) {
  amdsmi_status_t status;
  uint32_t esmi_threads_per_core;

  AMDSMI_CHECK_INIT();

  status = static_cast<amdsmi_status_t>(esmi_threads_per_core_get(&esmi_threads_per_core));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *threads_per_core = esmi_threads_per_core;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_hsmp_proto_ver(amdsmi_processor_handle processor_handle,
                                              uint32_t* proto_ver) {
  amdsmi_status_t status;
  uint32_t hsmp_proto_ver;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  status = static_cast<amdsmi_status_t>(esmi_hsmp_proto_ver_get(&hsmp_proto_ver));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *proto_ver = hsmp_proto_ver;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_hsmp_driver_version(
    amdsmi_processor_handle processor_handle,
    amdsmi_hsmp_driver_version_t* amdsmi_hsmp_driver_ver) {
  amdsmi_status_t status;
  struct hsmp_driver_version hsmp_driver_ver;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  status = static_cast<amdsmi_status_t>(esmi_hsmp_driver_version_get(&hsmp_driver_ver));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  amdsmi_hsmp_driver_ver->major = hsmp_driver_ver.major;
  amdsmi_hsmp_driver_ver->minor = hsmp_driver_ver.minor;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_smu_fw_version(amdsmi_processor_handle processor_handle,
                                              amdsmi_smu_fw_version_t* amdsmi_smu_fw) {
  amdsmi_status_t status;
  struct smu_fw_version smu_fw;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  status = static_cast<amdsmi_status_t>(esmi_smu_fw_version_get(&smu_fw));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  amdsmi_smu_fw->major = smu_fw.major;
  amdsmi_smu_fw->minor = smu_fw.minor;
  amdsmi_smu_fw->debug = smu_fw.debug;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_core_energy(amdsmi_processor_handle processor_handle,
                                           uint64_t* penergy) {
  amdsmi_status_t status;
  uint64_t core_input;
  uint32_t core_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_core_energy_get(core_ind, &core_input));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *penergy = core_input;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_energy(amdsmi_processor_handle processor_handle,
                                             uint64_t* penergy) {
  amdsmi_status_t status;
  uint64_t pkg_input;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_energy_get(sock_ind, &pkg_input));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *penergy = pkg_input;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_prochot_status(amdsmi_processor_handle processor_handle,
                                              uint32_t* prochot) {
  amdsmi_status_t status;
  uint32_t phot;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_prochot_status_get(sock_ind, &phot));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *prochot = phot;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_fclk_mclk(amdsmi_processor_handle processor_handle, uint32_t* fclk,
                                         uint32_t* mclk) {
  amdsmi_status_t status;
  uint32_t f_clk, m_clk;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_fclk_mclk_get(sock_ind, &f_clk, &m_clk));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *fclk = f_clk;
  *mclk = m_clk;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_cclk_limit(amdsmi_processor_handle processor_handle,
                                          uint32_t* cclk) {
  amdsmi_status_t status;
  uint32_t c_clk;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_cclk_limit_get(sock_ind, &c_clk));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *cclk = c_clk;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_current_active_freq_limit(
    amdsmi_processor_handle processor_handle, uint16_t* freq, char** src_type) {
  amdsmi_status_t status;
  uint16_t limit;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(
      esmi_socket_current_active_freq_limit_get(sock_ind, &limit, src_type));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *freq = limit;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_freq_range(amdsmi_processor_handle processor_handle,
                                                 uint16_t* fmax, uint16_t* fmin) {
  amdsmi_status_t status;
  uint16_t f_max;
  uint16_t f_min;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_freq_range_get(sock_ind, &f_max, &f_min));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *fmax = f_max;
  *fmin = f_min;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_core_current_freq_limit(amdsmi_processor_handle processor_handle,
                                                       uint32_t* freq) {
  amdsmi_status_t status;
  uint32_t c_clk;
  uint32_t core_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_current_freq_limit_core_get(core_ind, &c_clk));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *freq = c_clk;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_power(amdsmi_processor_handle processor_handle,
                                            uint32_t* ppower) {
  amdsmi_status_t status;
  uint32_t avg_power;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || ppower == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_power_get(sock_ind, &avg_power));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *ppower = avg_power;  // in mW

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_power_cap(amdsmi_processor_handle processor_handle,
                                                uint32_t* pcap) {
  amdsmi_status_t status;
  uint32_t p_cap;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || pcap == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_power_cap_get(sock_ind, &p_cap));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *pcap = p_cap;  // in mW

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_power_cap_max(amdsmi_processor_handle processor_handle,
                                                    uint32_t* pmax) {
  amdsmi_status_t status;
  uint32_t p_max;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || pmax == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_power_cap_max_get(sock_ind, &p_max));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *pmax = p_max;  // in mW

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_pwr_svi_telemetry_all_rails(amdsmi_processor_handle processor_handle,
                                                           uint32_t* power) {
  amdsmi_status_t status;
  uint32_t pow;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_pwr_svi_telemetry_all_rails_get(sock_ind, &pow));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *power = pow;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_socket_power_cap(amdsmi_processor_handle processor_handle,
                                                uint32_t pcap) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_power_cap_set(sock_ind, pcap));

  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_pwr_efficiency_mode(amdsmi_processor_handle processor_handle,
                                                   uint8_t power_efficiency_mode,
                                                   uint32_t* utilization, uint32_t* ppt_limit) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  uint32_t pwreffmode_util = 0;
  uint32_t pwreffmode_pptlimit = 0;
  amdsmi_status_t ret;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || utilization == nullptr || ppt_limit == nullptr)
    return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  pwreffmode_util = *utilization;
  pwreffmode_pptlimit = *ppt_limit;

  if ((power_efficiency_mode == AMDSMI_POWER_EFFICIENCY_MODE_4) ||
      (power_efficiency_mode == AMDSMI_POWER_EFFICIENCY_MODE_5)) {
    uint32_t cpu_family;
    uint32_t cpu_model;
    // cpu_family and cpu_model are only needed for mode 4/5 validation
    ret = amdsmi_get_cpu_family(&cpu_family);
    if (ret != AMDSMI_STATUS_SUCCESS) return ret;

    ret = amdsmi_get_cpu_model(&cpu_model);
    if (ret != AMDSMI_STATUS_SUCCESS) return ret;

    // Check if utilization and ppt_limit are valid for this family/model/mode combination
    if ((0x1A == cpu_family) && ((cpu_model >= 0x50) && (cpu_model <= 0x5F))) {
      // User has to provide utilization and ppt limit when power_efficiency_mode is 4 or 5 , for
      // family 0x1A and model 0x50 onwards
      if ((pwreffmode_util > AMDSMI_MAX_POWER_EFFICIENCY_UTIL) ||
          (pwreffmode_pptlimit > AMDSMI_MAX_POWER_EFFICIENCY_PPTLIMIT)) {
        return AMDSMI_STATUS_INVAL;
      }
    } else {
      pwreffmode_util = 0;
      pwreffmode_pptlimit = 0;
    }
  }
  // utilization and ppt_limit is only considered if the power_efficiency_mode is 4 or 5
  else {
    pwreffmode_util = 0;
    pwreffmode_pptlimit = 0;
  }

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_pwr_efficiency_mode_set(
      sock_ind, power_efficiency_mode, &pwreffmode_util, &pwreffmode_pptlimit));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *utilization = pwreffmode_util;
  *ppt_limit = pwreffmode_pptlimit;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_pwr_efficiency_mode(amdsmi_processor_handle processor_handle,
                                                   uint32_t* power_efficiency_mode,
                                                   uint32_t* utilization, uint32_t* ppt_limit) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  uint8_t mode_uint8;
  uint32_t pptlimit_uint32;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;
  if (power_efficiency_mode == nullptr || utilization == nullptr || ppt_limit == nullptr)
    return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(
      esmi_pwr_efficiency_mode_get(sock_ind, &mode_uint8, utilization, &pptlimit_uint32));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *power_efficiency_mode = static_cast<uint32_t>(mode_uint8);
  *ppt_limit = pptlimit_uint32;  // in mW

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_core_boostlimit(amdsmi_processor_handle processor_handle,
                                               uint32_t* pboostlimit) {
  amdsmi_status_t status;
  uint32_t boostlimit;
  uint32_t core_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_core_boostlimit_get(core_ind, &boostlimit));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *pboostlimit = boostlimit;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_c0_residency(amdsmi_processor_handle processor_handle,
                                                   uint32_t* pc0_residency) {
  amdsmi_status_t status;
  uint32_t res;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_c0_residency_get(sock_ind, &res));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *pc0_residency = res;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_core_boostlimit(amdsmi_processor_handle processor_handle,
                                               uint32_t boostlimit) {
  amdsmi_status_t status;
  uint32_t core_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_core_boostlimit_set(core_ind, boostlimit));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_socket_boostlimit(amdsmi_processor_handle processor_handle,
                                                 uint32_t boostlimit) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_boostlimit_set(sock_ind, boostlimit));

  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_ddr_bw(amdsmi_processor_handle processor_handle,
                                      amdsmi_ddr_bw_metrics_t* ddr_bw) {
  amdsmi_status_t status;
  struct ddr_bw_metrics ddr;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_ddr_bw_get(sock_ind, &ddr));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  ddr_bw->max_bw = ddr.max_bw;
  ddr_bw->utilized_bw = ddr.utilized_bw;
  ddr_bw->utilized_pct = ddr.utilized_pct;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_temperature(amdsmi_processor_handle processor_handle,
                                                  uint32_t* ptmon) {
  amdsmi_status_t status;
  uint32_t tmon;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_temperature_get(sock_ind, &tmon));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *ptmon = tmon;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_dimm_temp_range_and_refresh_rate(
    amdsmi_processor_handle processor_handle, uint8_t dimm_addr,
    amdsmi_temp_range_refresh_rate_t* rate) {
  amdsmi_status_t status;
  struct temp_range_refresh_rate dimm_rate;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);
  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(
      esmi_dimm_temp_range_and_refresh_rate_get(sock_ind, dimm_addr, &dimm_rate));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  rate->range = dimm_rate.range;
  rate->ref_rate = dimm_rate.ref_rate;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_dimm_power_consumption(amdsmi_processor_handle processor_handle,
                                                      uint8_t dimm_addr,
                                                      amdsmi_dimm_power_t* dimm_pow) {
  amdsmi_status_t status;
  struct dimm_power d_power;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status =
      static_cast<amdsmi_status_t>(esmi_dimm_power_consumption_get(sock_ind, dimm_addr, &d_power));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  dimm_pow->power = d_power.power;
  dimm_pow->update_rate = d_power.update_rate;
  dimm_pow->dimm_addr = d_power.dimm_addr;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_dimm_thermal_sensor(amdsmi_processor_handle processor_handle,
                                                   uint8_t dimm_addr,
                                                   amdsmi_dimm_thermal_t* dimm_temp) {
  amdsmi_status_t status;
  struct dimm_thermal d_sensor;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status =
      static_cast<amdsmi_status_t>(esmi_dimm_thermal_sensor_get(sock_ind, dimm_addr, &d_sensor));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  dimm_temp->temp = d_sensor.temp;
  dimm_temp->update_rate = d_sensor.update_rate;
  dimm_temp->dimm_addr = d_sensor.dimm_addr;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_xgmi_width(amdsmi_processor_handle processor_handle, uint8_t min,
                                          uint8_t max) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_xgmi_width_set(sock_ind, min, max));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_gmi3_link_width_range(amdsmi_processor_handle processor_handle,
                                                     uint8_t min_link_width,
                                                     uint8_t max_link_width) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(
      esmi_gmi3_link_width_range_set(sock_ind, min_link_width, max_link_width));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_cpu_apb_enable(amdsmi_processor_handle processor_handle) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_apb_enable(sock_ind));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_cpu_apb_disable(amdsmi_processor_handle processor_handle, uint8_t pstate) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_apb_disable(sock_ind, pstate));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_socket_lclk_dpm_level(amdsmi_processor_handle processor_handle,
                                                     uint8_t nbio_id, uint8_t min, uint8_t max) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status =
      static_cast<amdsmi_status_t>(esmi_socket_lclk_dpm_level_set(sock_ind, nbio_id, min, max));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_lclk_dpm_level(amdsmi_processor_handle processor_handle,
                                                     uint8_t nbio_id, amdsmi_dpm_level_t* nbio) {
  amdsmi_status_t status;
  struct dpm_level nb;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_socket_lclk_dpm_level_get(sock_ind, nbio_id, &nb));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  nbio->min_dpm_level = nb.min_dpm_level;
  nbio->max_dpm_level = nb.max_dpm_level;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_pcie_link_rate(amdsmi_processor_handle processor_handle,
                                              uint8_t rate_ctrl, uint8_t* prev_mode) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  uint8_t p_mode;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_pcie_link_rate_set(sock_ind, rate_ctrl, &p_mode));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *prev_mode = p_mode;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_df_pstate_range(amdsmi_processor_handle processor_handle,
                                               uint8_t min_pstate, uint8_t max_pstate) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_df_pstate_range_set(sock_ind, min_pstate, max_pstate));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_current_io_bandwidth(amdsmi_processor_handle processor_handle,
                                                    amdsmi_link_id_bw_type_t link,
                                                    uint32_t* io_bw) {
  amdsmi_status_t status;
  uint32_t bw;
  struct link_id_bw_type io_link;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  io_link.link_name = link.link_name;
  io_link.bw_type = static_cast<io_bw_encoding>(link.bw_type);

  status = static_cast<amdsmi_status_t>(esmi_current_io_bandwidth_get(sock_ind, io_link, &bw));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *io_bw = bw;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_current_xgmi_bw(amdsmi_processor_handle processor_handle,
                                               amdsmi_link_id_bw_type_t link, uint32_t* xgmi_bw) {
  amdsmi_status_t status;
  uint32_t bw;
  struct link_id_bw_type io_link;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  io_link.link_name = link.link_name;
  io_link.bw_type = static_cast<io_bw_encoding>(link.bw_type);

  status = static_cast<amdsmi_status_t>(esmi_current_xgmi_bw_get(sock_ind, io_link, &bw));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *xgmi_bw = bw;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_hsmp_metrics_table_version(amdsmi_processor_handle processor_handle,
                                                      uint32_t* metrics_version) {
  amdsmi_status_t status;
  uint32_t metrics_tbl_ver;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  status = static_cast<amdsmi_status_t>(esmi_metrics_table_version_get(&metrics_tbl_ver));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *metrics_version = metrics_tbl_ver;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_hsmp_metrics_table(amdsmi_processor_handle processor_handle,
                                              amdsmi_hsmp_metrics_table_t* metrics_table) {
  amdsmi_status_t status;
  struct hsmp_metric_table metrics_tbl;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  if (sizeof(amdsmi_hsmp_metrics_table_t) != sizeof(struct hsmp_metric_table))
    return AMDSMI_STATUS_UNEXPECTED_SIZE;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_metrics_table_get(sock_ind, &metrics_tbl));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  std::memcpy(metrics_table, &metrics_tbl, sizeof(amdsmi_hsmp_metrics_table_t));

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_first_online_core_on_cpu_socket(amdsmi_processor_handle processor_handle,
                                                       uint32_t* pcore_ind) {
  amdsmi_status_t status;
  uint32_t online_core;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = static_cast<amdsmi_status_t>(esmi_first_online_core_on_socket(sock_ind, &online_core));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *pcore_ind = online_core;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_family(uint32_t* cpu_family) {
  amdsmi_status_t status;
  uint32_t family;

  AMDSMI_CHECK_INIT();

  status = amd::smi::AMDSmiSystem::getInstance().get_cpu_family(&family);
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *cpu_family = family;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_model(uint32_t* cpu_model) {
  amdsmi_status_t status;
  uint32_t model;

  AMDSMI_CHECK_INIT();

  status = amd::smi::AMDSmiSystem::getInstance().get_cpu_model(&model);
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *cpu_model = model;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_model_name(amdsmi_processor_handle processor_handle,
                                          amdsmi_cpu_info_t* cpu_info) {
  amdsmi_status_t status;
  uint32_t sock_ind;
  std::string model_name;

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;
  if (cpu_info == nullptr) return AMDSMI_STATUS_INVAL;

  *cpu_info = {};

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = (uint8_t)std::stoi(proc_id, NULL, 0);

  status = amd::smi::AMDSmiSystem::getInstance().get_cpu_model_name(sock_ind, &model_name);
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  snprintf(cpu_info->model_name, AMDSMI_MAX_STRING_LENGTH, "%s", model_name.c_str());

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_cores_per_socket(uint32_t sock_count,
                                                amdsmi_sock_info_t* sock_info) {
  (void)(sock_count);
  amdsmi_status_t status;
  uint32_t core_num;
  if (sock_info == nullptr) return AMDSMI_STATUS_INVAL;

  *sock_info = {};

  status = amd::smi::AMDSmiSystem::getInstance().get_sys_cpu_cores_per_socket(&core_num);
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  sock_info->cores_per_socket = core_num;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_socket_count(uint32_t* sock_count) {
  amdsmi_status_t status;
  uint32_t sock_num;
  if (sock_count == nullptr) return AMDSMI_STATUS_INVAL;
  status = amd::smi::AMDSmiSystem::getInstance().get_sys_num_of_cpu_sockets(&sock_num);
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  *sock_count = sock_num;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_handles(uint32_t* cpu_count,
                                       amdsmi_processor_handle* processor_handles) {
  uint32_t soc_count = 0, index = 0, cpu_per_soc = 0;
  amdsmi_processor_type_t processor_type = AMDSMI_PROCESSOR_TYPE_AMD_CPU;
  std::vector<amdsmi_processor_handle> cpu_handles;
  amdsmi_status_t status;

  AMDSMI_CHECK_INIT();
  if (cpu_count == nullptr) return AMDSMI_STATUS_INVAL;

  status = amdsmi_get_socket_handles(&soc_count, nullptr);
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  // Allocate the memory for the sockets
  std::vector<amdsmi_socket_handle> sockets(soc_count);
  // Get the sockets of the system
  status = amdsmi_get_socket_handles(&soc_count, sockets.data());
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  for (index = 0; index < soc_count; index++) {
    cpu_per_soc = 0;
    status =
        amdsmi_get_processor_handles_by_type(sockets[index], processor_type, nullptr, &cpu_per_soc);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    if (cpu_per_soc == 0) continue;

    // Allocate the memory for the cpus
    std::vector<amdsmi_processor_handle> plist(cpu_per_soc);
    // Get the cpus for each socket
    status = amdsmi_get_processor_handles_by_type(sockets[index], processor_type, plist.data(),
                                                  &cpu_per_soc);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    cpu_handles.insert(cpu_handles.end(), plist.begin(), plist.end());
  }

  // Get the cpu count
  *cpu_count = static_cast<uint32_t>(cpu_handles.size());
  if (processor_handles == nullptr) {
    return AMDSMI_STATUS_SUCCESS;
  }

  // Copy the cpu socket handles
  for (uint32_t i = 0; i < *cpu_count; i++) {
    processor_handles[i] = reinterpret_cast<amdsmi_processor_handle>(cpu_handles[i]);
  }

  return status;
}

amdsmi_status_t amdsmi_get_cpucore_handles(uint32_t* cores_count,
                                           amdsmi_processor_handle* processor_handles) {
  uint32_t soc_count = 0, index = 0, cores_per_soc = 0;
  amdsmi_processor_type_t processor_type = AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE;
  std::vector<amdsmi_processor_handle> core_handles;
  amdsmi_status_t status;

  AMDSMI_CHECK_INIT();
  if (cores_count == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Get sockets count
  status = amdsmi_get_socket_handles(&soc_count, nullptr);
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  // Allocate the memory for the sockets
  std::vector<amdsmi_socket_handle> sockets(soc_count);
  // Get the sockets of the system
  status = amdsmi_get_socket_handles(&soc_count, sockets.data());
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  for (index = 0; index < soc_count; index++) {
    cores_per_soc = 0;
    status = amdsmi_get_processor_handles_by_type(sockets[index], processor_type, nullptr,
                                                  &cores_per_soc);
    if (status != AMDSMI_STATUS_SUCCESS) return status;

    // Allocate the memory for the cores
    std::vector<amdsmi_processor_handle> plist(cores_per_soc);
    // Get the coress for each socket
    status = amdsmi_get_processor_handles_by_type(sockets[index], processor_type, plist.data(),
                                                  &cores_per_soc);
    if (status != AMDSMI_STATUS_SUCCESS) {
      return status;
    }

    core_handles.insert(core_handles.end(), plist.begin(), plist.end());
  }

  // Get the cores count
  *cores_count = static_cast<uint32_t>(core_handles.size());
  if (processor_handles == nullptr) {
    return AMDSMI_STATUS_SUCCESS;
  }

  // Copy the core handles
  for (uint32_t i = 0; i < *cores_count; i++) {
    processor_handles[i] = reinterpret_cast<amdsmi_processor_handle>(core_handles[i]);
  }

  return status;
}

amdsmi_status_t amdsmi_get_esmi_err_msg(amdsmi_status_t status, const char** status_string) {
  if (status_string == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  for (const auto& iter : amd::smi::esmi_status_map) {
    const amdsmi_status_t _status = status;
    if (static_cast<int>(iter.first) == static_cast<int>(_status)) {
      *status_string = esmi_get_err_msg(static_cast<esmi_status_t>(iter.first));
      return iter.second;
    }
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_xgmi_pstate_range(amdsmi_processor_handle processor_handle,
                                                 uint8_t min_pstate, uint8_t max_pstate) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status =
      static_cast<amdsmi_status_t>(esmi_xgmi_pstate_range_set(sock_ind, min_pstate, max_pstate));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_xgmi_pstate_range(amdsmi_processor_handle processor_handle,
                                                 uint8_t* min_pstate, uint8_t* max_pstate) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || min_pstate == nullptr || max_pstate == nullptr)
    return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status =
      static_cast<amdsmi_status_t>(esmi_xgmi_pstate_range_get(sock_ind, min_pstate, max_pstate));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_rail_isofreq_policy(amdsmi_processor_handle processor_handle,
                                                   bool* rail_isofreq_policy) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  bool val;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || rail_isofreq_policy == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));
  val = *rail_isofreq_policy;

  status = static_cast<amdsmi_status_t>(esmi_cpurail_isofreq_policy_set(sock_ind, &val));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *rail_isofreq_policy = val;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_rail_isofreq_policy(amdsmi_processor_handle processor_handle,
                                                   uint8_t* rail_isofreq_policy) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  bool val;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || rail_isofreq_policy == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_cpurail_isofreq_policy_get(sock_ind, &val));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *rail_isofreq_policy = static_cast<uint8_t>(val);
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_dfc_ctrl(amdsmi_processor_handle processor_handle,
                                        uint8_t* dfc_ctrl) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  bool val;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || dfc_ctrl == nullptr) return AMDSMI_STATUS_INVAL;

  // dfc_ctrl must be 0 or 1
  if ((*dfc_ctrl) > 1) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));
  val = static_cast<bool>(*dfc_ctrl);

  status = static_cast<amdsmi_status_t>(esmi_dfc_enable_set(sock_ind, &val));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *dfc_ctrl = static_cast<uint8_t>(val);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_dfc_ctrl(amdsmi_processor_handle processor_handle,
                                        uint8_t* dfc_ctrl) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  bool dfc_ctrl_status;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || dfc_ctrl == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_dfc_ctrl_setting_get(sock_ind, &dfc_ctrl_status));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *dfc_ctrl = static_cast<uint8_t>(dfc_ctrl_status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_pc6_enable(amdsmi_processor_handle processor_handle,
                                          uint8_t enable) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if ((processor_handle == nullptr) || (enable > 1)) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_pc6_enable_set(sock_ind, enable));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_pc6_enable(amdsmi_processor_handle processor_handle,
                                          uint8_t* enabled) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  uint8_t pc6_enable;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || enabled == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_pc6_enable_get(sock_ind, &pc6_enable));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *enabled = pc6_enable;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_cc6_enable(amdsmi_processor_handle processor_handle,
                                          uint8_t enable) {
  amdsmi_status_t status;
  uint8_t sock_ind;

  AMDSMI_CHECK_INIT();

  if ((processor_handle == nullptr) || (enable > 1)) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_cc6_enable_set(sock_ind, enable));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_cc6_enable(amdsmi_processor_handle processor_handle,
                                          uint8_t* enabled) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  uint8_t cc6_enable;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || enabled == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_cc6_enable_get(sock_ind, &cc6_enable));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *enabled = cc6_enable;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_dimm_sb_reg(amdsmi_processor_handle processor_handle,
                                           uint32_t dimm_addr, uint32_t lid, uint32_t reg_offset,
                                           uint32_t reg_space, uint32_t* data) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  struct dimm_sb_info dimm_sb_info_;
  dimm_sb_info_.m_dimm_sb_info_inarg.reg_value = 0;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || data == nullptr) return AMDSMI_STATUS_INVAL;

  // Validate input ranges based on dimm_sb_info structure
  if ((dimm_addr > AMDSMI_MAX_SPD_DIMM_ADDRESS) || (lid > AMDSMI_MAX_SPD_LID) ||
      (reg_offset > AMDSMI_MAX_SPD_REG_OFFSET) || (reg_space > AMDSMI_MAX_SPD_REG_SPACE)) {
    return AMDSMI_STATUS_INVAL;
  }

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  dimm_sb_info_.m_dimm_sb_info_inarg.info.dimm_addr = (dimm_addr & AMDSMI_MAX_SPD_DIMM_ADDRESS);
  dimm_sb_info_.m_dimm_sb_info_inarg.info.lid = (lid & AMDSMI_MAX_SPD_LID);
  dimm_sb_info_.m_dimm_sb_info_inarg.info.reg_offset = (reg_offset & AMDSMI_MAX_SPD_REG_OFFSET);
  dimm_sb_info_.m_dimm_sb_info_inarg.info.reg_space = (reg_space & AMDSMI_MAX_SPD_REG_SPACE);
  dimm_sb_info_.m_dimm_sb_info_inarg.info.write_data = 0;  // Not Used for Read, so initialize to 0

  status = static_cast<amdsmi_status_t>(esmi_dimm_sb_reg_read(sock_ind, &dimm_sb_info_));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *data = dimm_sb_info_.read_data;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_dimm_sb_reg(amdsmi_processor_handle processor_handle,
                                           uint32_t dimm_addr, uint32_t lid, uint32_t reg_offset,
                                           uint32_t reg_space, uint32_t write_data) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  struct dimm_sb_info dimm_sb_info_;
  dimm_sb_info_.m_dimm_sb_info_inarg.reg_value = 0;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  // Validate input ranges based on dimm_sb_info structure
  if ((dimm_addr > AMDSMI_MAX_SPD_DIMM_ADDRESS) || (lid > AMDSMI_MAX_SPD_LID) ||
      (reg_offset > AMDSMI_MAX_SPD_REG_OFFSET) || (reg_space > AMDSMI_MAX_SPD_REG_SPACE)) {
    return AMDSMI_STATUS_INVAL;
  }

  if (write_data > AMDSMI_MAX_SPD_WRITE_DATA)  // 8 bit
    return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  dimm_sb_info_.m_dimm_sb_info_inarg.info.dimm_addr = (dimm_addr & AMDSMI_MAX_SPD_DIMM_ADDRESS);
  dimm_sb_info_.m_dimm_sb_info_inarg.info.lid = (lid & AMDSMI_MAX_SPD_LID);
  dimm_sb_info_.m_dimm_sb_info_inarg.info.reg_offset = (reg_offset & AMDSMI_MAX_SPD_REG_OFFSET);
  dimm_sb_info_.m_dimm_sb_info_inarg.info.reg_space = (reg_space & AMDSMI_MAX_SPD_REG_SPACE);
  dimm_sb_info_.m_dimm_sb_info_inarg.info.write_data = (write_data & AMDSMI_MAX_SPD_WRITE_DATA);

  status = static_cast<amdsmi_status_t>(esmi_dimm_sb_reg_write(sock_ind, &dimm_sb_info_));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_core_ccd_power(amdsmi_processor_handle processor_handle,
                                              uint32_t* power) {
  amdsmi_status_t status;
  uint8_t core_ind;
  char proc_id[SIZE];
  uint32_t power_u32 = 0;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || power == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_read_ccd_power(core_ind, &power_u32));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *power = power_u32;  // in mW
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_tdelta(amdsmi_processor_handle processor_handle, uint8_t* tdelta) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || tdelta == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_read_tdelta(sock_ind, tdelta));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_svi3_vr_controller_temp(amdsmi_processor_handle processor_handle,
                                                       uint32_t* rail_selection,
                                                       uint32_t* rail_index, uint32_t* temp) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  char proc_id[SIZE];
  struct svi3_info svi3_info_;
  svi3_info_.m_svi3_info_inarg.reg_value = 0;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || rail_selection == nullptr || rail_index == nullptr ||
      temp == nullptr)
    return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  // Validate input parameters
  if ((*rail_selection) > AMDSMI_MAX_SVI3_RAIL_SELECTION) {
    return AMDSMI_STATUS_INVAL;
  }

  // Prepare ESMI SVI3 structure with input parameters
  svi3_info_.m_svi3_info_inarg.info.svi3_rail_selection = ((*rail_selection) & 0x1);
  if ((*rail_selection) == AMDSMI_MAX_SVI3_RAIL_SELECTION) {
    if ((*rail_index) > AMDSMI_MAX_SVI3_RAIL_INDEX) {
      return AMDSMI_STATUS_INVAL;
    }
    svi3_info_.m_svi3_info_inarg.info.svi3_rail_index = ((*rail_index) & 0x7);
  }

  svi3_info_.m_svi3_info_inarg.info.svi3_temperature = 0;  // Initialize to 0

  // Call ESMI function to get SVI3 VR controller temperature
  status = static_cast<amdsmi_status_t>(esmi_get_svi3_vr_controller_temp(sock_ind, &svi3_info_));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  // Extract temperature from ESMI response
  *temp = svi3_info_.m_svi3_info_inarg.info.svi3_temperature;
  *rail_selection = svi3_info_.m_svi3_info_inarg.info.svi3_rail_selection;
  *rail_index = svi3_info_.m_svi3_info_inarg.info.svi3_rail_index;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_enabled_commands(amdsmi_processor_handle processor_handle,
                                                bool* r_mask, uint32_t* mask0, uint32_t* mask1,
                                                uint32_t* mask2) {
  amdsmi_status_t status;
  struct hsmp_enabled_commands_info enabled_cmds_info;
  uint8_t sock_ind;
  char proc_id[SIZE] = {0};

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || r_mask == nullptr || mask0 == nullptr || mask1 == nullptr ||
      mask2 == nullptr)
    return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  // Use the read_mask from input to determine what to get
  enabled_cmds_info.read_mask = *r_mask;
  status = static_cast<amdsmi_status_t>(esmi_get_enabled_commands(sock_ind, &enabled_cmds_info));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  // Store commands in the output structure (keep the same read_mask)
  *mask0 = static_cast<uint32_t>(enabled_cmds_info.arg0);
  *mask1 = static_cast<uint32_t>(enabled_cmds_info.arg1);
  *mask2 = static_cast<uint32_t>(enabled_cmds_info.arg2);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_core_floor_freq_limit(amdsmi_processor_handle processor_handle,
                                                     uint32_t* floor_freq)

{
  amdsmi_status_t status;
  uint32_t floorlimit;
  uint32_t core_ind;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || floor_freq == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(
      esmi_floorlimit_set_get(core_ind, &floorlimit, GET_FLOOR_FREQUENCY_CORE));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *floor_freq = floorlimit;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_floor_freq_limit(amdsmi_processor_handle processor_handle,
                                                uint32_t* floor_freq) {
  amdsmi_status_t status;
  uint32_t floorlimit;
  uint8_t sock_ind;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || floor_freq == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(
      esmi_floorlimit_set_get(sock_ind, &floorlimit, GET_FLOOR_FREQUENCY_SOCKET));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *floor_freq = floorlimit;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_core_eff_floor_freq_limit(amdsmi_processor_handle processor_handle,
                                                         uint32_t* eff_floor_freq) {
  amdsmi_status_t status;
  uint32_t efffloorlimit;
  uint32_t core_ind;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || eff_floor_freq == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(
      esmi_floorlimit_set_get(core_ind, &efffloorlimit, GET_EFF_FLOOR_FREQUENCY_CORE));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *eff_floor_freq = efffloorlimit;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_eff_floor_freq_limit(amdsmi_processor_handle processor_handle,
                                                    uint32_t* eff_floor_freq) {
  amdsmi_status_t status;
  uint32_t efffloorlimit;
  uint8_t sock_ind;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || eff_floor_freq == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(
      esmi_floorlimit_set_get(sock_ind, &efffloorlimit, GET_EFF_FLOOR_FREQUENCY_SOCKET));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *eff_floor_freq = efffloorlimit;

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_core_floor_freq_limit(amdsmi_processor_handle processor_handle,
                                                     uint32_t floor_freq) {
  amdsmi_status_t status;
  uint32_t core_ind;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(
      esmi_floorlimit_set_get(core_ind, &floor_freq, SET_FLOOR_FREQUENCY_CORE));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_floor_freq_limit(amdsmi_processor_handle processor_handle,
                                                uint32_t floor_freq) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  char proc_id[SIZE];

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(
      esmi_floorlimit_set_get(sock_ind, &floor_freq, SET_FLOOR_FREQUENCY_SOCKET));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_core_msr_floor_freq_limit(amdsmi_processor_handle processor_handle,
                                                         uint32_t msr_floor_freq) {
  amdsmi_status_t status;
  uint32_t core_ind;
  char proc_id[SIZE];
  uint16_t fmax, fmin;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  // Get socket frequency range to obtain fmax and fmin as per reference implementation
  status = static_cast<amdsmi_status_t>(esmi_socket_freq_range_get(SOCKET_0, &fmax, &fmin));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  if ((status == AMDSMI_STATUS_SUCCESS) && fmax) {
    status = static_cast<amdsmi_status_t>(
        esmi_msr_floorlimit_set(core_ind, msr_floor_freq, SET_FLOOR_FREQUENCY_CORE, fmax));
    if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);
  }

  // wait 1000ms before reading again
  system_wait(static_cast<int>(1000));
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_msr_floor_freq_limit(amdsmi_processor_handle processor_handle,
                                                    uint32_t msr_floor_freq) {
  amdsmi_status_t status;
  uint32_t core_ind;
  char proc_id[SIZE];
  uint16_t fmax, fmin;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  core_ind = static_cast<uint32_t>(std::stoi(proc_id, NULL, 0));

  status = static_cast<amdsmi_status_t>(esmi_socket_freq_range_get(SOCKET_0, &fmax, &fmin));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  if ((status == AMDSMI_STATUS_SUCCESS) && fmax) {
    status = static_cast<amdsmi_status_t>(
        esmi_msr_floorlimit_set(core_ind, msr_floor_freq, SET_FLOOR_FREQUENCY_CORE, fmax));
    if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);
  }

  // wait 1000ms before reading again
  system_wait(static_cast<int>(1000));
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_freq_range(uint32_t* fmax, uint32_t* fmin) {
  amdsmi_status_t status;
  uint16_t maxfreq;
  uint16_t minfreq;

  AMDSMI_CHECK_INIT();

  if ((fmax == nullptr) || (fmin == nullptr)) return AMDSMI_STATUS_INVAL;

  status = static_cast<amdsmi_status_t>(esmi_socket_freq_range_get(SOCKET_0, &maxfreq, &minfreq));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *fmax = static_cast<uint32_t>(maxfreq);
  *fmin = static_cast<uint32_t>(minfreq);
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_set_cpu_sdps_limit(amdsmi_processor_handle processor_handle,
                                          uint32_t sdps_limit) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  char proc_id[SIZE];
  uint32_t sdps_limit_value = sdps_limit;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  // Call ESMI function to set SDPS limit
  status = static_cast<amdsmi_status_t>(esmi_sdps_limit_set(sock_ind, &sdps_limit_value));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_cpu_sdps_limit(amdsmi_processor_handle processor_handle,
                                          uint32_t* sdps_limit) {
  amdsmi_status_t status;
  uint8_t sock_ind;
  char proc_id[SIZE];
  uint32_t sdpslimit_u32;

  AMDSMI_CHECK_INIT();

  if (processor_handle == nullptr || sdps_limit == nullptr) return AMDSMI_STATUS_INVAL;

  amdsmi_status_t type_status =
      validate_cpu_processor_handle(processor_handle, AMDSMI_PROCESSOR_TYPE_AMD_CPU);
  if (type_status != AMDSMI_STATUS_SUCCESS) return type_status;

  amdsmi_status_t r = amdsmi_get_processor_info(processor_handle, SIZE, proc_id);
  if (r != AMDSMI_STATUS_SUCCESS) return r;

  sock_ind = static_cast<uint8_t>(std::stoi(proc_id, NULL, 0));

  // Call ESMI function to get SDPS limit
  status = static_cast<amdsmi_status_t>(esmi_sdps_limit_get(sock_ind, &sdpslimit_u32));
  if (status != AMDSMI_STATUS_SUCCESS) return amdsmi_errno_to_esmi_status(status);

  *sdps_limit = sdpslimit_u32;  // in mW

  return AMDSMI_STATUS_SUCCESS;
}

#endif

// Helper to check if AMDSMI_DRY_RUN mode is enabled via environment variable.
static bool is_dry_run() {
  const char* dry_run = std::getenv("AMDSMI_DRY_RUN");
  return (dry_run != nullptr && std::string(dry_run) == "1");
}

// The fwupd UMA carveout is a platform-wide APU BIOS setting, so it must only be
// consulted for the integrated (FUSION) GPU -- never a discrete GPU that merely
// lacks the amdgpu sysfs node. Uses the ASIC AMDGPU_IDS_FLAGS_FUSION flag.
static bool gpu_handle_is_apu(amdsmi_processor_handle processor_handle) {
  amdsmi_asic_info_t asic_info = {};
  if (amdsmi_get_gpu_asic_info(processor_handle, &asic_info) != AMDSMI_STATUS_SUCCESS) {
    return false;
  }
  return (asic_info.flags & AMDGPU_IDS_FLAGS_FUSION) != 0;
}

static amdsmi_status_t get_gpu_uma_carveout_info_internal(amd::smi::AMDSmiGPUDevice* gpu_device,
                                                          amdsmi_uma_carveout_info_t* info) {
  if (gpu_device == nullptr || info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  // Get GPU path for sysfs
  std::string gpu_path = gpu_device->get_gpu_path();

  // Construct sysfs paths for UMA carveout
  std::string carveout_path =
      amd::smi::test_hooks::SysfsDrmRoot() + "/" + gpu_path + "/device/uma/carveout";
  std::string options_path =
      amd::smi::test_hooks::SysfsDrmRoot() + "/" + gpu_path + "/device/uma/carveout_options";

  // Check if UMA carveout is available
  std::ifstream carveout_file(carveout_path);
  if (!carveout_file.good()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  // Read current carveout index
  carveout_file >> info->current_index;
  if (!carveout_file.good()) {
    carveout_file.close();
    return AMDSMI_STATUS_FILE_ERROR;
  }
  carveout_file.close();

  // Read available options
  std::ifstream options_file(options_path);
  if (!options_file.good()) {
    return AMDSMI_STATUS_FILE_ERROR;
  }

  // Initialize options to invalid state
  for (uint32_t i = 0; i < AMDSMI_MAX_CARVEOUT_OPTIONS; ++i) {
    info->options[i].index = i;
    info->options[i].description[0] = '\0';
  }
  info->num_options = 0;

  std::string line;
  while (std::getline(options_file, line)) {
    // Parse format: "0: Minimum (512 MB)" or "1:  (1 GB)"
    size_t colon_pos = line.find(':');
    if (colon_pos == std::string::npos) continue;

    std::string index_str = line.substr(0, colon_pos);
    std::string description = line.substr(colon_pos + 1);

    // Trim leading whitespace from description
    size_t first_non_space = description.find_first_not_of(" \t");
    if (first_non_space != std::string::npos) {
      description = description.substr(first_non_space);
    }

    uint32_t index = 0;
    try {
      size_t pos = 0;
      unsigned long tmp = std::stoul(index_str, &pos, 10);
      // Ensure the entire string was parsed and value fits in uint32_t
      if (pos != index_str.length() || tmp > std::numeric_limits<uint32_t>::max()) {
        continue;
      }
      index = static_cast<uint32_t>(tmp);
    } catch (const std::invalid_argument&) {
      // Malformed index; skip this line
      continue;
    } catch (const std::out_of_range&) {
      // Index out of range; skip this line
      continue;
    }

    if (index < AMDSMI_MAX_CARVEOUT_OPTIONS) {
      // Check for potential truncation before copying description
      size_t description_len = description.length();
      if (description_len >= AMDSMI_MAX_STRING_LENGTH) {
        fprintf(stderr,
                "Warning: UMA carveout description for index %u is too long "
                "(%zu characters, max %d). It will be truncated.\n",
                index, description_len, AMDSMI_MAX_STRING_LENGTH - 1);
      }

      strncpy(info->options[index].description, description.c_str(), AMDSMI_MAX_STRING_LENGTH - 1);
      info->options[index].description[AMDSMI_MAX_STRING_LENGTH - 1] = '\0';

      if (index >= info->num_options) {
        info->num_options = index + 1;
      }
    }
  }

  options_file.close();

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_uma_carveout_info(amdsmi_processor_handle processor_handle,
                                                 amdsmi_uma_carveout_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t ret = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    return ret;
  }
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  // Prefer the fwupd path; the amdgpu sysfs node is the fallback when fwupd is
  // unavailable or when fwupd redacts it for an unprivileged caller (below).
  if (gpu_handle_is_apu(processor_handle)) {
    amdsmi_status_t fwupd_ret = amd::smi::fwupd_get_carveout_info(info);
    if (fwupd_ret == AMDSMI_STATUS_SUCCESS) {
      // fill current_index from it so an unprivileged `static`
      // still shows the active carveout without a PolicyKit prompt.
      if (info->current_index == info->num_options) {
        SMIGPUDEVICE_MUTEX(gpu_device->get_mutex());
        amdsmi_uma_carveout_info_t sysfs_info{};
        if (get_gpu_uma_carveout_info_internal(gpu_device, &sysfs_info) == AMDSMI_STATUS_SUCCESS &&
            sysfs_info.current_index < info->num_options) {
          info->current_index = sysfs_info.current_index;
        }
      }
      return AMDSMI_STATUS_SUCCESS;
    }
  }

  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex());
  return get_gpu_uma_carveout_info_internal(gpu_device, info);
}

amdsmi_status_t amdsmi_set_gpu_uma_carveout(amdsmi_processor_handle processor_handle,
                                            uint32_t option_index) {
  AMDSMI_CHECK_INIT();

  amd::smi::AMDSmiGPUDevice* gpu_device = nullptr;
  amdsmi_status_t ret = get_gpu_device_from_handle(processor_handle, &gpu_device);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    return ret;
  }
#ifdef ENABLE_WSL_BACKEND
  if (gpu_device->backend()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  // fwupd brokers PolicyKit auth (no root needed) instead of the root-only
  // sysfs node; falls back to sysfs on NOT_SUPPORTED. Runs before the mutex
  // since it never touches gpu_device.
  if (gpu_handle_is_apu(processor_handle)) {
    amdsmi_status_t fwupd_ret = amd::smi::fwupd_set_carveout(option_index);
    if (fwupd_ret != AMDSMI_STATUS_NOT_SUPPORTED) {
      return fwupd_ret;
    }
  }

  SMIGPUDEVICE_MUTEX(gpu_device->get_mutex());

  // Get GPU path for sysfs
  std::string gpu_path = gpu_device->get_gpu_path();

  // Construct sysfs path for UMA carveout
  std::string carveout_path =
      amd::smi::test_hooks::SysfsDrmRoot() + "/" + gpu_path + "/device/uma/carveout";

  // Check if UMA carveout is available
  std::ifstream check_file(carveout_path);
  if (!check_file.good()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
  check_file.close();

  // Validate option_index is within range (regardless of DRY_RUN mode)
  amdsmi_uma_carveout_info_t info;
  ret = get_gpu_uma_carveout_info_internal(gpu_device, &info);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    return ret;
  }

  if (option_index >= info.num_options || info.options[option_index].description[0] == '\0') {
    return AMDSMI_STATUS_INVAL;
  }

  if (is_dry_run()) {
    std::ostringstream ss;
    ss << "[DRY_RUN] Would write UMA carveout index " << option_index << " to " << carveout_path;
    LOG_INFO(ss);
    return AMDSMI_STATUS_SUCCESS;
  }

  // Write the new carveout index
  std::ofstream carveout_file(carveout_path);
  if (!carveout_file.good()) {
    return AMDSMI_STATUS_NO_PERM;
  }

  carveout_file << option_index;
  carveout_file.flush();
  if (!carveout_file) {
    carveout_file.close();
    return AMDSMI_STATUS_FILE_ERROR;
  }

  carveout_file.close();

  return AMDSMI_STATUS_SUCCESS;
}

/**
 * @brief Detect the loaded TTM kernel module name (sysfs form).
 *
 * AMD driver packages ship the TTM module under several names depending
 * on the driver flavour:
 *   * Ryzen/Radeon in-kernel amdgpu -> "ttm"
 *   * amdgpu-dkms (Instinct, e.g. MI300A) -> "amdttm" or "amd-ttm"
 *
 * The kernel exposes modules under /sys/module/ using the C identifier
 * form of the module name (hyphens are normalised to underscores), so
 * the modprobe name "amd-ttm" appears as /sys/module/amd_ttm.
 *
 * @return The sysfs module directory name (no hyphens). The probe order
 * is amdttm -> amd_ttm -> ttm.
 */
static std::string ttm_module_name() {
  // Diagnostic override. Set AMDSMI_TTM_SYSFS_NAME to one of
  // {ttm, amdttm, amd_ttm} to force the detected name without
  // requiring the corresponding module to be loaded. Useful for
  // testing the amd-ttm modprobe path on hosts shipping amdttm.
  const char* override_env = std::getenv("AMDSMI_TTM_SYSFS_NAME");
  if (override_env != nullptr && override_env[0] != '\0') {
    std::string v(override_env);
    if (v == "ttm" || v == "amdttm" || v == "amd_ttm") {
      return v;
    }
  }
  if (access("/sys/module/amdttm", F_OK) == 0) {
    return "amdttm";
  }
  if (access("/sys/module/amd_ttm", F_OK) == 0) {
    return "amd_ttm";
  }
  return "ttm";
}

/**
 * @brief Return the modprobe-facing name for the detected TTM module.
 *
 * modprobe/modprobe.d files must reference the original module name as
 * produced by modinfo, which preserves hyphens. Sysfs normalises those
 * hyphens to underscores, so we translate only when needed.
 *
 * @return "amd-ttm" when the sysfs name is "amd_ttm", otherwise the
 * sysfs name unchanged.
 */
static std::string ttm_modprobe_name(const std::string& sysfs_name) {
  if (sysfs_name == "amd_ttm") {
    return "amd-ttm";
  }
  return sysfs_name;
}

amdsmi_status_t amdsmi_get_ttm_info(amdsmi_ttm_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  // Read current TTM pages limit from sysfs
  // Check both AMD-specific (amdttm) and upstream (ttm) kernel module paths
  std::string mod = ttm_module_name();
  std::string ttm_path = "/sys/module/" + mod + "/parameters/pages_limit";
  std::ifstream ttm_file(ttm_path);

  if (!ttm_file.good()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }

  ttm_file >> info->current_pages;
  if (ttm_file.fail()) {
    ttm_file.close();
    return AMDSMI_STATUS_FILE_ERROR;
  }
  ttm_file.close();

  return AMDSMI_STATUS_SUCCESS;
}

// Rebuild the initramfs so that newly written /etc/modprobe.d/*.conf options
// are seen by modules loaded from initramfs (e.g. amdgpu / amdttm at early
// boot). The right rebuild tool varies by distro:
//   * dracut             - RHEL / Fedora / openSUSE / Alma / Rocky
//   * update-initramfs   - Debian / Ubuntu
//   * mkinitcpio         - Arch
// The first available tool wins; if none is found we warn the user that a
// manual rebuild is required and still return SUCCESS so that the modprobe.d
// write is not rolled back.
static amdsmi_status_t run_dracut_f() {
  struct InitramfsTool {
    const char* path;
    const char* arg1;
    const char* arg2;  // nullable
  };
  // Order: prefer dracut (when both dracut and update-initramfs are present
  // the system is almost certainly a dracut-managed distro).
  static const InitramfsTool kTools[] = {
      {"/usr/bin/dracut", "-f", nullptr},        {"/bin/dracut", "-f", nullptr},
      {"/sbin/dracut", "-f", nullptr},           {"/usr/sbin/update-initramfs", "-u", nullptr},
      {"/sbin/update-initramfs", "-u", nullptr}, {"/usr/bin/mkinitcpio", "-P", nullptr},
  };

  const InitramfsTool* selected = nullptr;
  for (const auto& t : kTools) {
    if (access(t.path, X_OK) == 0) {
      selected = &t;
      break;
    }
  }

  if (selected == nullptr) {
    std::cerr << "Warning: no initramfs rebuilder found (tried dracut, "
                 "update-initramfs, mkinitcpio). The modprobe.d config has "
                 "been written but will not take effect at boot until the "
                 "initramfs is rebuilt manually (e.g. `sudo update-initramfs "
                 "-u` on Debian/Ubuntu, `sudo dracut -f` on RHEL/Fedora, "
                 "`sudo mkinitcpio -P` on Arch)."
              << std::endl;
    return AMDSMI_STATUS_SUCCESS;
  }

  if (is_dry_run()) {
    std::ostringstream ss;
    ss << "[DRY_RUN] Would rebuild initramfs with: " << selected->path << " " << selected->arg1;
    if (selected->arg2 != nullptr) ss << " " << selected->arg2;
    LOG_INFO(ss);
    return AMDSMI_STATUS_SUCCESS;
  }

  pid_t pid = fork();
  if (pid == 0) {  // Child
    for (int fd = 3; fd < 1024; ++fd) {
      close(fd);
    }
    int dev_null = open("/dev/null", O_WRONLY);
    if (dev_null != -1) {
      dup2(dev_null, STDOUT_FILENO);
      dup2(dev_null, STDERR_FILENO);
      close(dev_null);
    }
    char tool_path_mutable[256];
    strncpy(tool_path_mutable, selected->path, sizeof(tool_path_mutable) - 1);
    tool_path_mutable[sizeof(tool_path_mutable) - 1] = '\0';
    char arg1_mutable[16];
    strncpy(arg1_mutable, selected->arg1, sizeof(arg1_mutable) - 1);
    arg1_mutable[sizeof(arg1_mutable) - 1] = '\0';
    char arg2_mutable[16];
    if (selected->arg2 != nullptr) {
      strncpy(arg2_mutable, selected->arg2, sizeof(arg2_mutable) - 1);
      arg2_mutable[sizeof(arg2_mutable) - 1] = '\0';
      char* const args[] = {tool_path_mutable, arg1_mutable, arg2_mutable, nullptr};
      execv(selected->path, args);
    } else {
      char* const args[] = {tool_path_mutable, arg1_mutable, nullptr};
      execv(selected->path, args);
    }
    _exit(1);
  } else if (pid > 0) {  // Parent
    int status;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
      return AMDSMI_STATUS_SUCCESS;
    }
    if (WIFEXITED(status)) {
      std::cerr << "Warning: " << selected->path << " " << selected->arg1 << " exited with code "
                << WEXITSTATUS(status) << std::endl;
    } else if (WIFSIGNALED(status)) {
      std::cerr << "Warning: " << selected->path << " " << selected->arg1 << " killed by signal "
                << WTERMSIG(status) << std::endl;
    }
    return AMDSMI_STATUS_API_FAILED;
  }

  return AMDSMI_STATUS_API_FAILED;
}

amdsmi_status_t amdsmi_set_ttm_pages_limit(uint64_t pages) {
  AMDSMI_CHECK_INIT();

  if (pages == 0) {
    return AMDSMI_STATUS_INVAL;
  }
#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  if (is_dry_run()) {
    std::string mod = ttm_module_name();
    std::string conf_name = ttm_modprobe_name(mod);
    std::string modprobe_path = "/etc/modprobe.d/" + conf_name + ".conf";
    std::ostringstream ss;
    ss << "[DRY_RUN] Would write to " << modprobe_path << ":" << std::endl;
    ss << "[DRY_RUN]   options " << conf_name << " pages_limit=" << pages;
    LOG_INFO(ss);

    return run_dracut_f();
  }

  // Create/update modprobe configuration
  std::string mod = ttm_module_name();
  std::string conf_name = ttm_modprobe_name(mod);
  std::string modprobe_path = "/etc/modprobe.d/" + conf_name + ".conf";
  std::ofstream modprobe_file(modprobe_path);

  if (!modprobe_file.good()) {
    return AMDSMI_STATUS_NO_PERM;
  }

  modprobe_file << "options " << conf_name << " pages_limit=" << pages << std::endl;
  modprobe_file.flush();
  if (!modprobe_file) {
    modprobe_file.close();
    return AMDSMI_STATUS_FILE_ERROR;
  }

  modprobe_file.close();

  // Rebuild initramfs
  if (run_dracut_f() != AMDSMI_STATUS_SUCCESS) {
    // Log warning but don't fail - the modprobe.d file is written successfully
    // The system will still work after reboot, just without initramfs update
    std::cerr << "Warning: Failed to rebuild initramfs" << std::endl;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_reset_ttm_pages_limit(void) {
  AMDSMI_CHECK_INIT();
#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) return AMDSMI_STATUS_NOT_SUPPORTED;
#endif

  // Remove modprobe configuration to reset to default. The active module
  // may be ttm / amdttm / amd-ttm (sysfs: amd_ttm). Search all three.
  std::string mod = ttm_module_name();
  std::string primary_conf = ttm_modprobe_name(mod);
  std::string modprobe_path = "/etc/modprobe.d/" + primary_conf + ".conf";

  // Check if file exists
  if (access(modprobe_path.c_str(), F_OK) != 0) {
    // Search all known config names (handles cross-upgrade scenarios).
    static const char* kKnownConfNames[] = {"ttm", "amdttm", "amd-ttm"};
    bool found = false;
    for (const char* alt : kKnownConfNames) {
      if (alt == primary_conf) continue;
      std::string alt_path = std::string("/etc/modprobe.d/") + alt + ".conf";
      if (access(alt_path.c_str(), F_OK) == 0) {
        modprobe_path = alt_path;
        found = true;
        break;
      }
    }
    if (!found) {
      return AMDSMI_STATUS_SUCCESS;
    }
  }

  if (is_dry_run()) {
    std::ostringstream ss;
    ss << "[DRY_RUN] Would remove file: " << modprobe_path;
    LOG_INFO(ss);

    return run_dracut_f();
  }

  // Try to remove the file
  if (unlink(modprobe_path.c_str()) != 0) {
    if (errno == EACCES || errno == EPERM) {
      return AMDSMI_STATUS_NO_PERM;
    }
    return AMDSMI_STATUS_FILE_ERROR;
  }

  // Rebuild initramfs
  if (run_dracut_f() != AMDSMI_STATUS_SUCCESS) {
    // Log warning but don't fail - the modprobe.d file is removed successfully
    // The system will still work after reboot, just without initramfs update
    std::cerr << "Warning: Failed to rebuild initramfs" << std::endl;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_power_stabilization_info(amdsmi_processor_handle processor_handle,
                                                    amdsmi_power_stabilization_info_t* info) {
  AMDSMI_CHECK_INIT();

  if (info == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  static_assert(
      sizeof(amdsmi_power_stabilization_info_t) == sizeof(rsmi_power_stabilization_info_t),
      "AMDSMI and RSMI Power Stabilization info structs must match");
  static_assert(offsetof(amdsmi_power_stabilization_info_t, host_control_enabled) ==
                    offsetof(rsmi_power_stabilization_info_t, host_control_enabled),
                "AMDSMI and RSMI Power Stabilization info host_control_enabled offsets must match");
  static_assert(offsetof(amdsmi_power_stabilization_info_t, enabled) ==
                    offsetof(rsmi_power_stabilization_info_t, enabled),
                "AMDSMI and RSMI Power Stabilization info enabled offsets must match");
  static_assert(offsetof(amdsmi_power_stabilization_info_t, power_floor) ==
                    offsetof(rsmi_power_stabilization_info_t, power_floor),
                "AMDSMI and RSMI Power Stabilization info power_floor offsets must match");
  static_assert(offsetof(amdsmi_power_stabilization_info_t, delay) ==
                    offsetof(rsmi_power_stabilization_info_t, delay),
                "AMDSMI and RSMI Power Stabilization info delay offsets must match");
  static_assert(offsetof(amdsmi_power_stabilization_info_t, insertion_priority) ==
                    offsetof(rsmi_power_stabilization_info_t, insertion_priority),
                "AMDSMI and RSMI Power Stabilization info insertion_priority offsets must match");
  // The reinterpret_cast below carries insertion_priority across as-is, so
  // the two enums must also agree on their underlying values.
  static_assert(static_cast<int>(AMDSMI_HAWK_INSERTION_PRIORITY_OPPORTUNISTIC) ==
                        static_cast<int>(RSMI_HAWK_INSERTION_PRIORITY_OPPORTUNISTIC) &&
                    static_cast<int>(AMDSMI_HAWK_INSERTION_PRIORITY_GUARANTEED) ==
                        static_cast<int>(RSMI_HAWK_INSERTION_PRIORITY_GUARANTEED) &&
                    static_cast<int>(AMDSMI_HAWK_INSERTION_PRIORITY_DYNAMIC) ==
                        static_cast<int>(RSMI_HAWK_INSERTION_PRIORITY_DYNAMIC),
                "amdsmi_hawk_insertion_priority_t and rsmi_hawk_insertion_priority_t "
                "enumerators must match");
  static_assert(offsetof(amdsmi_power_stabilization_info_t, ramp_enabled) ==
                    offsetof(rsmi_power_stabilization_info_t, ramp_enabled),
                "AMDSMI and RSMI Power Stabilization info ramp_enabled offsets must match");
  static_assert(
      offsetof(amdsmi_power_stabilization_info_t, ramp_max_ramp_up_rate) ==
          offsetof(rsmi_power_stabilization_info_t, ramp_max_ramp_up_rate),
      "AMDSMI and RSMI Power Stabilization info ramp_max_ramp_up_rate offsets must match");
  static_assert(
      offsetof(amdsmi_power_stabilization_info_t, ramp_max_ramp_down_rate) ==
          offsetof(rsmi_power_stabilization_info_t, ramp_max_ramp_down_rate),
      "AMDSMI and RSMI Power Stabilization info ramp_max_ramp_down_rate offsets must match");
  static_assert(
      offsetof(amdsmi_power_stabilization_info_t, ramp_min_time_at_power_floor) ==
          offsetof(rsmi_power_stabilization_info_t, ramp_min_time_at_power_floor),
      "AMDSMI and RSMI Power Stabilization info ramp_min_time_at_power_floor offsets must match");
  static_assert(offsetof(amdsmi_power_stabilization_info_t, ramp_stop_delay) ==
                    offsetof(rsmi_power_stabilization_info_t, ramp_stop_delay),
                "AMDSMI and RSMI Power Stabilization info ramp_stop_delay offsets must match");
  static_assert(offsetof(amdsmi_power_stabilization_info_t, reserved) ==
                    offsetof(rsmi_power_stabilization_info_t, reserved),
                "AMDSMI and RSMI Power Stabilization info reserved offsets must match");

  return rsmi_wrapper(rsmi_dev_power_stabilization_info_get, processor_handle, 0,
                      reinterpret_cast<rsmi_power_stabilization_info_t*>(info));
}

amdsmi_status_t amdsmi_set_power_stabilization_param(amdsmi_processor_handle processor_handle,
                                                     amdsmi_power_stabilization_param_id_t param_id,
                                                     int64_t value) {
  AMDSMI_CHECK_INIT();

  if (param_id > AMDSMI_POWER_STABILIZATION_PARAM_LAST) {
    return AMDSMI_STATUS_INVAL;
  }

#ifdef ENABLE_WSL_BACKEND
  if (amd::smi::WSLGPUBackend::IsActive()) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
#endif

  // AMDSMI_DRY_RUN is an amdsmi-level operational mode (not part of the
  // sysfs mechanics), so it is honored here rather than in rsmi_dev_
  // power_stabilization_param_set. Probe the handle and sysfs support first
  // (matching amdsmi_set_gpu_uma_carveout()'s pattern) so a dry run against
  // an invalid handle or an unsupported device still reports failure
  // instead of SUCCESS. Uses the narrow check_support probe, not
  // amdsmi_get_power_stabilization_info(): the real write only ever touches
  // param_id's own sysfs node, so the dry run's validation scope shouldn't
  // be wider and fail on an unrelated field's malformed sysfs content.
  if (is_dry_run()) {
    amdsmi_status_t probe_ret =
        rsmi_wrapper(rsmi_dev_power_stabilization_check_support, processor_handle, 0);
    if (probe_ret != AMDSMI_STATUS_SUCCESS) {
      return probe_ret;
    }

    std::ostringstream ss;
    ss << "[DRY_RUN] Would write " << value << " for power_stabilization param_id "
       << static_cast<int>(param_id);
    LOG_INFO(ss);
    return AMDSMI_STATUS_SUCCESS;
  }

  return rsmi_wrapper(rsmi_dev_power_stabilization_param_set, processor_handle, 0,
                      static_cast<rsmi_power_stabilization_param_id_t>(param_id), value);
}

// Test-only wrapper: acquires the device mutex for |seconds| seconds.
// Not declared in amdsmi.h — internal use via amd_smi_test_internal.h only.
// rsmi_test_sleep is undocumented and not in rocm_smi.h, so forward-declare it.
extern rsmi_status_t rsmi_test_sleep(uint32_t dv_ind, uint32_t seconds);
amdsmi_status_t amdsmi_test_sleep(amdsmi_processor_handle processor_handle, uint32_t seconds) {
  return rsmi_wrapper(rsmi_test_sleep, processor_handle, 0, seconds);
}
