// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.

#include "amdsmi_wrap.h"
#include "alt_rsmi.h"
#include "core.h"
#include "nvmlwrap.h"
#include "utils.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <mutex>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <thread>

static int is_wsl2 = -1;

#define AMDSMICHECK(cmd) \
  do { \
    amdsmi_status_t ret = cmd; \
    if (ret != AMDSMI_STATUS_SUCCESS) { \
      const char* err; \
      pfn_amdsmi_status_code_to_string(ret, &err); \
      ERROR("AMD SMI failure: %s at line: %d in file: %s", err, __LINE__, __FILE__); \
      return ncclInternalError; \
    } \
  } while (false)

#define ARSMICHECK(cmd) \
  do { \
    int ret = cmd; \
    if (ret != 0) { \
      ERROR("ARSMI failure: %d", ret); \
      return ncclInternalError; \
    } \
  } while (false)

#define AMDSMITRY(name, ...) \
  do { \
    if (!AMDSMI_DIRECT && pfn_##name == nullptr) return ncclInternalError; /* missing symbol is not a warned error */ \
    amdsmi_status_t ret = pfn_##name(__VA_ARGS__); \
    if (ret != AMDSMI_STATUS_SUCCESS) { \
      const char* err; \
      pfn_amdsmi_status_code_to_string(ret, &err); \
      ERROR("AMD SMI failure: %s at line: %d in file: %s", err, __LINE__, __FILE__); \
      return ncclInternalError; \
    } \
  } while (0)

// Use for calls that can silently fail to avoid spamming logs with errors for unsupported features (e.g. fabric on older hardware)
#define RET_ON_FAIL(call) \
  do { \
    ncclResult_t RES = call; \
    if (RES != ncclSuccess) { \
      return RES; \
    } \
  } while (0)

RCCL_PARAM(UseAmdSmiLib, "USE_AMD_SMI_LIB",
           0); // Opt-in environment variable for enabling using amd_smi_lib instead of internal code

RCCL_PARAM(FabricTelemetryEnable, "FABRIC_TELEMETRY_ENABLE", 0); // Opt-in: sample and log fabric telemetry
RCCL_PARAM(FabricTelemetryIntervalMs, "FABRIC_TELEMETRY_INTERVAL_MS", 1000); // Sampling period in milliseconds
RCCL_PARAM(FabricCheckOnError, "FABRIC_CHECK_ON_ERROR", 1); // Re-read fabric state on the first HIP failure

#include <dlfcn.h>
#define RCCL_AMDSMI_FN(name, rettype, arglist) rettype(*pfn_##name) arglist = nullptr;

// dlopen the versioned SONAME (in every runtime tree), not the unversioned dev
// symlink (devel packages and /opt/rocm installs only). The major comes from
// the amdsmi header, which feeds its SOVERSION, so it tracks bumps. No header
// (AMDSMI_DIRECT==0): fall back to the unversioned name.
#if AMDSMI_DIRECT && defined(AMDSMI_LIB_VERSION_MAJOR)
#define RCCL_AMDSMI_STR2(v) #v
#define RCCL_AMDSMI_STR(v) RCCL_AMDSMI_STR2(v)
#define RCCL_AMDSMI_LIBNAME "libamd_smi.so." RCCL_AMDSMI_STR(AMDSMI_LIB_VERSION_MAJOR)
#else
#define RCCL_AMDSMI_LIBNAME "libamd_smi.so"
#endif

namespace {
// Core AMD SMI functions
RCCL_AMDSMI_FN(amdsmi_init, amdsmi_status_t, (uint64_t init_flags))
RCCL_AMDSMI_FN(amdsmi_shut_down, amdsmi_status_t, ())
RCCL_AMDSMI_FN(amdsmi_status_code_to_string, amdsmi_status_t, (amdsmi_status_t status, const char** status_string))
RCCL_AMDSMI_FN(amdsmi_get_lib_version, amdsmi_status_t, (amdsmi_version_t * version))
// Socket and processor handle functions
RCCL_AMDSMI_FN(amdsmi_get_socket_handles, amdsmi_status_t,
               (uint32_t* socket_count, amdsmi_socket_handle* socket_handles))
RCCL_AMDSMI_FN(amdsmi_get_processor_handles, amdsmi_status_t,
               (amdsmi_socket_handle socket_handle, uint32_t* processor_count,
                amdsmi_processor_handle* processor_handles))
RCCL_AMDSMI_FN(amdsmi_get_processor_type, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle, processor_type_t* processor_type))
RCCL_AMDSMI_FN(amdsmi_get_processor_handle_from_bdf, amdsmi_status_t,
               (amdsmi_bdf_t bdf, amdsmi_processor_handle* processor_handle))
// GPU enumeration and BDF functions
RCCL_AMDSMI_FN(amdsmi_get_gpu_enumeration_info, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle, amdsmi_enumeration_info_t* info))
RCCL_AMDSMI_FN(amdsmi_get_gpu_bdf_id, amdsmi_status_t, (amdsmi_processor_handle processor_handle, uint64_t* bdfid))
// Topology functions
RCCL_AMDSMI_FN(amdsmi_topo_get_link_type, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle_src, amdsmi_processor_handle processor_handle_dst,
                uint64_t* hops, amdsmi_link_type_t* type))
RCCL_AMDSMI_FN(amdsmi_topo_get_link_weight, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle_src, amdsmi_processor_handle processor_handle_dst,
                uint64_t* weight))
RCCL_AMDSMI_FN(amdsmi_get_minmax_bandwidth_between_processors, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle_src, amdsmi_processor_handle processor_handle_dst,
                uint64_t* min_bandwidth, uint64_t* max_bandwidth))
// UALoE Fabric support
RCCL_AMDSMI_FN(amdsmi_get_gpu_fabric_info, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle, amdsmi_fabric_info_t* info))
// UALoE Fabric Telemetry support
RCCL_AMDSMI_FN(amdsmi_alloc_fabric_telemetry, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle, uint32_t category_mask,
                amdsmi_fabric_telemetry_t** telemetry))
RCCL_AMDSMI_FN(amdsmi_get_fabric_telemetry_data, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle, amdsmi_fabric_telemetry_t* telemetry))
RCCL_AMDSMI_FN(amdsmi_free_fabric_telemetry, amdsmi_status_t,
               (amdsmi_processor_handle processor_handle, amdsmi_fabric_telemetry_t* telemetry))
RCCL_AMDSMI_FN(amdsmi_fabric_telem_id_to_string, amdsmi_status_t, (uint64_t telem_id, const char** telem_name))
// Firmware info
RCCL_AMDSMI_FN(amdsmi_get_fw_info, amdsmi_status_t, (amdsmi_processor_handle processor_handle, amdsmi_fw_info_t* info))
} // namespace

/*************************************************************************
 * UALoE Fabric Support - Global State
 * We cache fabric info
 * for all devices during initialization.
 ************************************************************************/

int amdsmiFabricDeviceCount = 0;
struct amdsmiFabricDeviceInfo amdsmiFabricDevices[amdsmiFabricMaxDevices];

namespace {
std::mutex fabricLock; // Thread safety for fabric operations
bool fabricInitialized = false;
thread_local bool threadFabricInitialized = false;
ncclResult_t fabricInitResult = ncclSuccess;
// Whether fabric discovery ended up on sysfs rather than the library's typed path.
// Written once under fabricLock during initialization, read afterwards.
bool fabricUsedSysfs = false;
// Set once amdsmiFabricDevices is fully populated; fabricInitialized is set before the table is.
std::atomic<bool> fabricCacheReady{false};
// Set by the first rcclFabricErrorNote() that gets past its checks; later HIP failures add no note.
std::atomic<bool> fabricErrorNoteTaken{false};
std::mutex amdSmiInitLock;
ncclResult_t amdSmiInitResult = ncclSuccess;
bool amdSmiInitCalled = false;
// amdsmi_init ran, from either the RCCL_USE_AMD_SMI_LIB path or the RAS diagnostics.
bool amdSmiLibInitialized = false;
amdsmi_status_t (*amdSmiLibShutDown)() = nullptr;
bool amdSmiDiagLoadCalled = false;

// Major version of the loaded amd_smi, as it reports itself. Selects the telemetry
// name call convention; see amdSmiTelemIdUsesOutParam().
std::atomic<uint32_t> amdSmiLibMajor{kAmdSmiLibVersionUnknown};

// Signature amdsmi_fabric_telem_id_to_string had before amd_smi 27.0
using AmdSmiTelemIdToStringLegacyFn = const char* (*)(uint64_t);
} // namespace

/*************************************************************************
 * Helper: Get processor handle for a device index
 ************************************************************************/
static ncclResult_t getProcessorHandle(uint32_t deviceIndex, amdsmi_processor_handle* procHandle) {
  if (!rcclParamUseAmdSmiLib()) {
    return ncclSystemError; // processor handles are amd_smi_lib-only
  }

  uint32_t socket_count = 0;
  AMDSMITRY(amdsmi_get_socket_handles, &socket_count, nullptr);
  std::vector<amdsmi_socket_handle> sockets(socket_count);
  AMDSMITRY(amdsmi_get_socket_handles, &socket_count, sockets.data());

  for (auto& socket : sockets) {
    uint32_t processor_handle_count = 0;
    AMDSMITRY(amdsmi_get_processor_handles, socket, &processor_handle_count, nullptr);
    std::vector<amdsmi_processor_handle> processor_handles(processor_handle_count);
    AMDSMITRY(amdsmi_get_processor_handles, socket, &processor_handle_count, processor_handles.data());

    for (auto& proc : processor_handles) {
      processor_type_t type;
      AMDSMITRY(amdsmi_get_processor_type, proc, &type);
      if (type == AMDSMI_PROCESSOR_TYPE_AMD_GPU) {
        amdsmi_enumeration_info_t info;
        AMDSMITRY(amdsmi_get_gpu_enumeration_info, proc, &info);
        if (info.hip_id == deviceIndex) {
          *procHandle = proc;
          return ncclSuccess;
        }
      }
    }
  }
  return ncclInternalError;
}

static bool amd_smi_FabricFunctionsLoaded() {
  return (pfn_amdsmi_get_gpu_fabric_info != nullptr);
}

/*************************************************************************
 * Existing AMD SMI Wrapper Functions
 ************************************************************************/

static ncclResult_t amd_smi_init_impl() {
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE) == -1)
    __atomic_store_n(&is_wsl2, (access("/dev/dxg", F_OK) == -1) ? 0 : 1, __ATOMIC_RELEASE);
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    INFO(NCCL_INIT, "Not using amdsmi_lib due to WSL2 environment detected.");
    return ncclSuccess;
  }

  if (rcclParamUseAmdSmiLib()) {
    if (pfn_amdsmi_init == nullptr) {
      // RCCL_AMDSMI_LIBNAME resolves to the versioned SONAME when built against
      // the amdsmi headers, otherwise the unversioned name (see above).
      static void* libhandle = dlopen(RCCL_AMDSMI_LIBNAME, RTLD_NOW);
      if (libhandle == nullptr) {
        WARN("Failed to open %s: %s", RCCL_AMDSMI_LIBNAME, dlerror());
        return ncclInternalError;
      }

      struct Symbol {
        void** ppfn;
        char const* name;
      };
      std::initializer_list<Symbol> symbols = {
        {(void**)&pfn_amdsmi_init, "amdsmi_init"},
        {(void**)&pfn_amdsmi_shut_down, "amdsmi_shut_down"},
        {(void**)&pfn_amdsmi_status_code_to_string, "amdsmi_status_code_to_string"},
        {(void**)&pfn_amdsmi_get_lib_version, "amdsmi_get_lib_version"},
        {(void**)&pfn_amdsmi_get_socket_handles, "amdsmi_get_socket_handles"},
        {(void**)&pfn_amdsmi_get_processor_handles, "amdsmi_get_processor_handles"},
        {(void**)&pfn_amdsmi_get_processor_type, "amdsmi_get_processor_type"},
        {(void**)&pfn_amdsmi_get_processor_handle_from_bdf, "amdsmi_get_processor_handle_from_bdf"},
        {(void**)&pfn_amdsmi_get_gpu_enumeration_info, "amdsmi_get_gpu_enumeration_info"},
        {(void**)&pfn_amdsmi_get_gpu_bdf_id, "amdsmi_get_gpu_bdf_id"},
        {(void**)&pfn_amdsmi_topo_get_link_type, "amdsmi_topo_get_link_type"},
        {(void**)&pfn_amdsmi_topo_get_link_weight, "amdsmi_topo_get_link_weight"},
        {(void**)&pfn_amdsmi_get_minmax_bandwidth_between_processors, "amdsmi_get_minmax_bandwidth_between_processors"},
        // UALoE support
        {(void**)&pfn_amdsmi_get_gpu_fabric_info, "amdsmi_get_gpu_fabric_info"},
        {(void**)&pfn_amdsmi_fabric_telem_id_to_string, "amdsmi_fabric_telem_id_to_string"},
        // UALoE Telemetry support
        {(void**)&pfn_amdsmi_alloc_fabric_telemetry, "amdsmi_alloc_fabric_telemetry"},
        {(void**)&pfn_amdsmi_get_fabric_telemetry_data, "amdsmi_get_fabric_telemetry_data"},
        {(void**)&pfn_amdsmi_free_fabric_telemetry, "amdsmi_free_fabric_telemetry"},
        {(void**)&pfn_amdsmi_get_fw_info, "amdsmi_get_fw_info"},
      };
      for (Symbol sym : symbols) {
        *sym.ppfn = dlsym(libhandle, sym.name);
      }
    }

    // initialize amd-smi for AMD GPUs
    if (!amdSmiLibInitialized) {
      AMDSMITRY(amdsmi_init, AMDSMI_INIT_AMD_GPUS);
      amdSmiLibInitialized = true;
      amdSmiLibShutDown = pfn_amdsmi_shut_down;
    }

    // get amd-smi version
    amdsmi_version_t version;
    AMDSMITRY(amdsmi_get_lib_version, &version);
    INFO(NCCL_INIT, "amdsmi_lib: version %u.%u.%u (build %s)", version.major, version.minor, version.release,
         version.build);
    // Retained because the telemetry name call convention depends on it
    amdSmiLibMajor.store(version.major, std::memory_order_release);
  } else {
    // initialize alternate rsmi
    ARSMICHECK(ARSMI_init());
    // RCCL_USE_AMD_SMI_LIB only selects who performs fabric *discovery*: amd_smi_lib, or the
    // ualink sysfs nodes via ARSMI_get_fabric_info(). Both populate amdsmiFabricDevices
    // identically, so UALoE/UALLink works on this path.
    INFO(NCCL_INIT, "initialized internal alternative rsmi functionality; UALoE/UALLink fabric discovery uses sysfs "
                    "(set RCCL_USE_AMD_SMI_LIB=1 to use amd_smi_lib instead)");
  }
  return ncclSuccess;
}

ncclResult_t amd_smi_init() {
  std::lock_guard<std::mutex> lock(amdSmiInitLock);
  if (amdSmiInitCalled) return amdSmiInitResult;

  // Cache failures too; shutdown explicitly resets this state for a retry.
  amdSmiInitResult = amd_smi_init_impl();
  amdSmiInitCalled = true;
  return amdSmiInitResult;
}

ncclResult_t amd_smi_shutdown() {
  std::lock_guard<std::mutex> lock(amdSmiInitLock);

  if (!amdSmiInitCalled && !amdSmiLibInitialized) return ncclSuccess;

  // The backend may be initialized even if a later version query failed.
  if (amdSmiLibInitialized) {
    if (amdSmiLibShutDown == nullptr) return ncclInternalError;
    amdsmi_status_t ret = amdSmiLibShutDown();
    if (ret != AMDSMI_STATUS_SUCCESS) {
      ERROR("AMD SMI failure: amdsmi_shut_down returned %d", (int)ret);
      return ncclInternalError;
    }
    amdSmiLibInitialized = false;
    amdSmiLibShutDown = nullptr;
    amdSmiDiagLoadCalled = false;
  }

  amdSmiLibMajor.store(kAmdSmiLibVersionUnknown, std::memory_order_release);
  amdSmiInitResult = ncclSuccess;
  amdSmiInitCalled = false;
  return ncclSuccess;
}

ncclResult_t amd_smi_getNumDevice(uint32_t* num_devs) {
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) CUDACHECK(cudaGetDeviceCount((int*)num_devs));
  else {
    if (rcclParamUseAmdSmiLib()) {
      // rsmi_num_monitor_devices is deprecated

      // with amd-smi, first get list of socket handles,
      // then get number of processor handles in said sockets,
      // and then query no. of gpus in said processor handles
      uint32_t socket_count = 0;
      AMDSMITRY(amdsmi_get_socket_handles, &socket_count, nullptr);
      std::vector<amdsmi_socket_handle> sockets(socket_count);
      AMDSMITRY(amdsmi_get_socket_handles, &socket_count, sockets.data());

      uint32_t total_gpus = 0;
      for (auto& socket : sockets) {
        uint32_t num_gpus_per_socket = 0;
        AMDSMITRY(amdsmi_get_processor_handles, socket, &num_gpus_per_socket, nullptr);
        std::vector<amdsmi_processor_handle> processor_handles(num_gpus_per_socket);
        AMDSMITRY(amdsmi_get_processor_handles, socket, &num_gpus_per_socket, processor_handles.data());
        total_gpus += num_gpus_per_socket;
      }
      *num_devs = total_gpus;
    } else {
      ARSMICHECK(ARSMI_get_num_devices(num_devs));
    }
  }
  return ncclSuccess;
}

ncclResult_t amd_smi_getDevicePciBusIdString(uint32_t deviceIndex, char* busId, size_t len) {
  uint64_t id = 0;
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    CUDACHECK(cudaDeviceGetPCIBusId(busId, len, deviceIndex));
  } else {
    /** amd-smi's bus ID format
     *  | Name        | Field   |
     *  ------------- | ------- |
     *  | Domain      | [63:16] |
     *  | Bus         | [15: 8] |
     *  | Device      | [ 7: 3] |
     *  | Function    | [ 2: 0] |
     **/
    if (rcclParamUseAmdSmiLib()) {
      // rsmi_dev_pci_id_get is deprecated

      /// with amd-smi, first get list of socket handles,
      // then get number of processor handles in said sockets,
      // and then query the BDF for GPU matching deviceIndex in said processor handles
      uint32_t socket_count = 0;
      AMDSMITRY(amdsmi_get_socket_handles, &socket_count, nullptr);
      std::vector<amdsmi_socket_handle> sockets(socket_count);
      AMDSMITRY(amdsmi_get_socket_handles, &socket_count, sockets.data());
      bool found = false;
      id = 0;
      for (auto& socket : sockets) {
        uint32_t processor_handle_count = 0;
        AMDSMITRY(amdsmi_get_processor_handles, socket, &processor_handle_count, nullptr);
        std::vector<amdsmi_processor_handle> processor_handles(processor_handle_count);
        AMDSMITRY(amdsmi_get_processor_handles, socket, &processor_handle_count, processor_handles.data());

        // this does not work?
        // AMDSMICHECK(amdsmi_get_processor_handles_by_type(socket, AMDSMI_PROCESSOR_TYPE_AMD_GPU, nullptr, &num_gpus_per_socket));
        // workaround
        for (auto& proc : processor_handles) {
          processor_type_t type;

          AMDSMITRY(amdsmi_get_processor_type, proc, &type);
          if (type == AMDSMI_PROCESSOR_TYPE_AMD_GPU) {
            amdsmi_enumeration_info_t info;
            AMDSMITRY(amdsmi_get_gpu_enumeration_info, proc, &info);
            if (info.hip_id == deviceIndex) {
              AMDSMITRY(amdsmi_get_gpu_bdf_id, proc, &id);
              found = true;
              break;
            }
          }
        }
        if (found) break;
      }
      if (!found) {
        ERROR("amdsmi_lib: device index %u not found", deviceIndex);
        return ncclInternalError;
      }
    } else {
      ARSMICHECK(ARSMI_dev_pci_id_get(deviceIndex, &id));
    }
    // borrowing NCCL's format from utils.cc:int64ToBusId
    // !! To be reconciled after discussion with amdsmi team !!
    snprintf(busId, len, "%04lx:%02lx:%02lx.%01lx", (id) >> 32, (id & 0xff00) >> 8, (id & 0xf8) >> 3, (id & 0x7));
  }
  return ncclSuccess;
}

ncclResult_t amd_smi_getDeviceIndexByPciBusId(const char* pciBusId, uint32_t* deviceIndex) {
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    CUDACHECK(hipDeviceGetByPCIBusId((int*)deviceIndex, pciBusId));
    return ncclSuccess;
  } else {
    int64_t busid;

    busIdToInt64(pciBusId, &busid);
    /** convert to amd-smi's bus ID format
     *  | Name        | Field   |
     *  ------------- | ------- |
     *  | Domain      | [63:16] |
     *  | Bus         | [15: 8] |
     *  | Device      | [ 7: 3] |
     *  | Function    | [ 2: 0] |
     **/

    // instead of getting device count and then comparing the busid to each GPUs BDF

    // with amd-smi, we can use amdsmi_get_processor_handle_from_bdf,
    // and then query the enumeration info for that processor_handle
    if (rcclParamUseAmdSmiLib()) {
      amdsmi_processor_handle processor_handle = 0;

      amdsmi_bdf_t bdf = {};
      // busIdToInt64 encoding: domain[35:20] bus[19:12] device[11:4] function[3:0].
      bdf.function_number = (busid & 0xf);
      bdf.device_number = (busid & 0xff0) >> 4;
      bdf.bus_number = (busid & 0xff000) >> 12;
      bdf.domain_number = busid >> 20;

      AMDSMITRY(amdsmi_get_processor_handle_from_bdf, bdf, &processor_handle);

      processor_type_t type;
      AMDSMITRY(amdsmi_get_processor_type, processor_handle, &type);
      if (type == AMDSMI_PROCESSOR_TYPE_AMD_GPU) {
        amdsmi_enumeration_info_t info;
        AMDSMITRY(amdsmi_get_gpu_enumeration_info, processor_handle, &info);
        *deviceIndex = info.hip_id;
        return ncclSuccess;
      }

      ERROR("amdsmi_lib: %s device index not found", pciBusId);
    } else {
      uint32_t i, num_devs = 0;
      busid = ((busid & 0xffff00000L) << 12) + ((busid & 0xff000L) >> 4) + ((busid & 0xff0L) >> 1) + (busid & 0x7L);

      ARSMICHECK(ARSMI_get_num_devices(&num_devs));
      for (i = 0; i < num_devs; i++) {
        uint64_t bdfid;
        ARSMICHECK(ARSMI_dev_pci_id_get(i, &bdfid));
        if ((int64_t)bdfid == busid) break;
      }
      if (i < num_devs) {
        *deviceIndex = i;
        return ncclSuccess;
      } else {
        WARN("ARSMI_lib: %s device index not found", pciBusId);
      }
    }
    return ncclInternalError;
  }
}

ncclResult_t amd_smi_getLinkInfo(int srcIndex, int dstIndex, amdsmi_link_type_t* type, int* hops, int* count) {
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    *type = AMDSMI_LINK_TYPE_PCIE;
    *hops = 1;
    *count = 1;
  } else {
    amdsmi_link_type_t amdsmi_type;
    uint64_t amdsmi_hops, amdsmi_weight;
    *count = 1;
    *hops = 2;
    // rsmi_minmax_bandwidth_get is replaced by amdsmi_get_minmax_bandwidth_between_processors
    // where the arguments for src and dst change from index to processor_handles

    // with amd-smi, first get list of socket handles,
    // then get number of processor handles in said sockets,
    // then get the prcoessor handle matching the src and dst index,
    // and then use these processor handles for amdsmi hardware topology functions
    if (rcclParamUseAmdSmiLib()) {
      uint32_t socket_count = 0;
      amdsmi_processor_handle src_processor_handle = 0;
      amdsmi_processor_handle dst_processor_handle = 0;
      bool found_src = false, found_dst = false;

      AMDSMITRY(amdsmi_get_socket_handles, &socket_count, nullptr);
      std::vector<amdsmi_socket_handle> sockets(socket_count);
      AMDSMITRY(amdsmi_get_socket_handles, &socket_count, sockets.data());

      for (auto& socket : sockets) {
        uint32_t processor_handle_count = 0;
        AMDSMITRY(amdsmi_get_processor_handles, socket, &processor_handle_count, nullptr);
        std::vector<amdsmi_processor_handle> processor_handles(processor_handle_count);
        AMDSMITRY(amdsmi_get_processor_handles, socket, &processor_handle_count, processor_handles.data());

        // this does not work?
        // AMDSMICHECK(amdsmi_get_processor_handles_by_type(socket, AMDSMI_PROCESSOR_TYPE_AMD_GPU, nullptr, &num_gpus_per_socket));
        // workaround
        for (auto& proc : processor_handles) {
          processor_type_t proc_type;
          AMDSMITRY(amdsmi_get_processor_type, proc, &proc_type);
          if (proc_type == AMDSMI_PROCESSOR_TYPE_AMD_GPU) {
            amdsmi_enumeration_info_t info;
            AMDSMITRY(amdsmi_get_gpu_enumeration_info, proc, &info);
            if ((int)info.hip_id == srcIndex) {
              src_processor_handle = proc;
              found_src = true;
            }
            if ((int)info.hip_id == dstIndex) {
              dst_processor_handle = proc;
              found_dst = true;
            }
          }
        }
        if (found_src && found_dst) break;
      }
      if (!found_src) ERROR("amd-smi could not find processor handle for srcIndex: %d", srcIndex);
      if (!found_dst) ERROR("amd-smi could not find processor handle for dstIndex: %d", dstIndex);
      AMDSMITRY(amdsmi_topo_get_link_type, src_processor_handle, dst_processor_handle, &amdsmi_hops, &amdsmi_type);
      AMDSMITRY(amdsmi_topo_get_link_weight, src_processor_handle, dst_processor_handle, &amdsmi_weight);

      // amd-smi reports weight=0 for XGMI ??
      // TODO: add UALoE fabric support which should have proper weight and bandwidth reporting
      if (amdsmi_type == AMDSMI_LINK_TYPE_XGMI) {
        uint64_t min_bw = 0, max_bw = 0;
        AMDSMITRY(amdsmi_get_minmax_bandwidth_between_processors, src_processor_handle, dst_processor_handle, &min_bw,
                  &max_bw);
        if (max_bw && min_bw) *count = max_bw / min_bw;
      }

      *type = amdsmi_type;
      *hops = amdsmi_hops;
    } else {
      ARSMI_linkInfo tinfo;
      ARSMICHECK(ARSMI_topo_get_link_info(srcIndex, dstIndex, &tinfo));

      // ARSMI_IO_LINK_TYPE and amdsmi_link_type_t are NOT value-compatible:
      //   ARSMI: UNDEFINED=0, PCIEXPRESS=1, XGMI=2
      //   amdsmi: INTERNAL=0, XGMI=1, PCIE=2, NOT_APPLICABLE=3, UNKNOWN=4
      switch (tinfo.type) {
      case ARSMI_IOLINK_TYPE_PCIEXPRESS:
        *type = AMDSMI_LINK_TYPE_PCIE;
        break;
      case ARSMI_IOLINK_TYPE_XGMI:
        *type = AMDSMI_LINK_TYPE_XGMI;
        break;
      default:
        *type = AMDSMI_LINK_TYPE_UNKNOWN;
        break;
      }
      if (*type == AMDSMI_LINK_TYPE_XGMI && (tinfo.weight == 15 || tinfo.weight == 41 || tinfo.weight == 13)) {
        *hops = 1;
        if (tinfo.max_bandwidth && tinfo.min_bandwidth) *count = tinfo.max_bandwidth / tinfo.min_bandwidth;
      }
    }
  }

  return ncclSuccess;
}

ncclResult_t amd_smi_getFirmwareVersion(uint32_t deviceIndex, uint64_t* fwVersion) {
  NCCLCHECK(amd_smi_init());
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    *fwVersion = 0;
    return ncclSuccess; // Firmware query not supported on WSL2
  }

  if (rcclParamUseAmdSmiLib()) {
    // Use AMD SMI library
    amdsmi_processor_handle procHandle;
    NCCLCHECK(getProcessorHandle(deviceIndex, &procHandle));

    if (pfn_amdsmi_get_fw_info == nullptr) {
      ERROR("amdsmi_get_fw_info symbol not loaded");
      return ncclInternalError;
    }

    amdsmi_fw_info_t info;
    memset(&info, 0, sizeof(info));
    AMDSMITRY(amdsmi_get_fw_info, procHandle, &info);
    if (info.num_fw_info == 0) {
      *fwVersion = 0;
      return ncclSuccess;
    }
    *fwVersion = info.fw_info_list[0].fw_version;
  } else {
    ARSMICHECK(ARSMI_get_fw_version(deviceIndex, fwVersion));
  }
  return ncclSuccess;
}

/*************************************************************************
 * UALoE Fabric Wrapper Functions Implementation
 *
 * These functions provide access to AMD's UALoE fabric for scale-up
 * networking, similar to how nvmlwrap.cc provides MNNVL support for NVIDIA.
 ************************************************************************/

// Reads one device's fabric info. On failure devInfo is zeroed (fabricSupported false) and false is returned.
static bool readFabricDeviceInfo(uint32_t d, bool useSysfs, struct amdsmiFabricDeviceInfo* devInfo) {
  memset(devInfo, 0, sizeof(*devInfo));

  if (useSysfs) {
    ARSMI_fabricInfo arsmiInfo;
    if (ARSMI_get_fabric_info(d, &arsmiInfo) != 0) return false;
    devInfo->fabricSupported = (bool)arsmiInfo.supported;
    devInfo->fabricType = (amdsmi_fabric_type_t)arsmiInfo.fabric_type;
    devInfo->state = (amdsmi_fabric_accelerator_vpod_state_t)arsmiInfo.accel_state;
    devInfo->acceleratorId = arsmiInfo.accel_id;
    devInfo->bandwidth = arsmiInfo.bandwidth;
    devInfo->latency = arsmiInfo.latency;
    memcpy(devInfo->clusterUuid, arsmiInfo.ppod_id, sizeof(devInfo->clusterUuid));
    devInfo->ppodSize = arsmiInfo.ppod_size;
    devInfo->cliqueId = arsmiInfo.vpod_id;
    devInfo->vpodSize = arsmiInfo.vpod_size;
    return true;
  }

  amdsmi_processor_handle procHandle;
  if (getProcessorHandle(d, &procHandle) != ncclSuccess || !amd_smi_FabricFunctionsLoaded()) {
    WARN("AMD SMI fabric: unable to get processor handle or fabric functions not loaded for device %u, skipping "
         "fabric detection",
         d);
    return false;
  }
  amdsmi_fabric_info_t fabricInfo;
  memset(&fabricInfo, 0, sizeof(fabricInfo));
  amdsmi_status_t status = pfn_amdsmi_get_gpu_fabric_info(procHandle, &fabricInfo);
  if (status != AMDSMI_STATUS_SUCCESS) return false;
  const uint32_t fabricVersion = amdSmiFabricInfoVersion(fabricInfo);
  if (!amdSmiFabricVersionUsable(fabricVersion)) {
    WARN("AMD SMI fabric: unexpected fabric info version %u for device %u, expected %u", fabricVersion, d,
         AMDSMI_FABRIC_INFO_CURRENT_VERSION);
    return false;
  }
  const amdsmi_fabric_info_v1_t* v1 = amdSmiFabricInfoV1(fabricInfo);
  devInfo->fabricSupported = amdSmiFabricStateUsable(v1->fabric_type, v1->accel_state);
  devInfo->fabricType = v1->fabric_type;
  devInfo->state = v1->accel_state;
  devInfo->acceleratorId = v1->accelerator_id;
  // amd-smi leaves a field it could not read at UINT32_MAX; 0 is how an unreported bandwidth is carried on.
  devInfo->bandwidth = v1->bandwidth == UINT32_MAX ? 0 : v1->bandwidth;
  devInfo->latency = v1->latency;
  memcpy(devInfo->clusterUuid, v1->ppod_id, sizeof(v1->ppod_id));
  devInfo->ppodSize = v1->ppod_size;
  devInfo->cliqueId = v1->vpod_id;
  devInfo->vpodSize = v1->vpod_size;
  return true;
}

ncclResult_t amd_smi_ensureFabricInitialized() {
  // Optimization to avoid repeatedly grabbing the lock when we only want to
  // read from the global tables (same pattern as ncclNvmlEnsureInitialized)
  if (threadFabricInitialized) return fabricInitResult;
  threadFabricInitialized = true;

  std::lock_guard<std::mutex> locked(fabricLock);

  ncclResult_t initRes = amd_smi_init();
  if (initRes != ncclSuccess) {
    fabricInitResult = initRes;
    return fabricInitResult;
  }

  if (fabricInitialized) return fabricInitResult;
  fabricInitialized = true;

  // WSL2 has no GPU fabric support on either path
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    INFO(NCCL_INIT, "UALoE fabric detection skipped: WSL2 environment");
    fabricInitResult = ncclSuccess;
    return fabricInitResult;
  }

  bool useSysfs = !rcclParamUseAmdSmiLib();

  // Get and validate device count (common to both paths)
  uint32_t numDevs = 0;
  if (amd_smi_getNumDevice(&numDevs) != ncclSuccess || numDevs == 0) {
    fabricInitResult = ncclSuccess;
    return fabricInitResult;
  }
  if (numDevs > (uint32_t)amdsmiFabricMaxDevices) {
    WARN("%s fabric: device count %u exceeds internal maximum (amdsmiFabricMaxDevices=%d)",
         useSysfs ? "ARSMI" : "AMD SMI", numDevs, amdsmiFabricMaxDevices);
    fabricInitResult = ncclInternalError;
    return fabricInitResult;
  }

  // Three struct layouts ship under one SONAME, so probe the loaded library before trusting the
  // typed path; anything that leaves the layout unconfirmed uses sysfs instead.
  if (!useSysfs && amd_smi_FabricFunctionsLoaded()) {
    amdsmi_processor_handle probeHandle;
    if (getProcessorHandle(0, &probeHandle) != ncclSuccess) {
      WARN("AMD SMI fabric: no processor handle to probe the library's fabric ABI with; falling back to sysfs");
      useSysfs = true;
    } else {
      amdSmiFabricInfoBuffer probeBuffer;
      amdSmiPrepareFabricInfoBuffer(probeBuffer);
      const amdsmi_status_t probeStatus =
        pfn_amdsmi_get_gpu_fabric_info(probeHandle, amdSmiFabricInfoBufferAsInfo(probeBuffer));
      const amdSmiFabricRuntimeLayout runtimeLayout = probeStatus == AMDSMI_STATUS_SUCCESS ?
        amdSmiDetectFabricRuntimeLayout(probeBuffer) : amdSmiFabricRuntimeLayout::Unknown;
      const bool runtimeLayoutIs8Gpu = runtimeLayout == amdSmiFabricRuntimeLayout::EightGpu;
      const bool runtimeLayoutIs16Gpu = runtimeLayout == amdSmiFabricRuntimeLayout::SixteenGpu;
      const bool runtimeLayoutIsExtended = runtimeLayout == amdSmiFabricRuntimeLayout::ExtendedUnion;
      const bool layoutsAgree = runtimeLayoutIs8Gpu == amdSmiFabricLayoutIs8Gpu &&
                                runtimeLayoutIs16Gpu == amdSmiFabricLayoutIs16Gpu &&
                                runtimeLayoutIsExtended == amdSmiFabricLayoutIsExtendedUnion;
      if (probeStatus != AMDSMI_STATUS_SUCCESS) {
        // Separate from an unrecognized extent: NOT_SUPPORTED here only means device 0 has no
        // fabric, which the per-device loop handles, though it leaves the ABI unverified either way.
        const char* probeErr = nullptr;
        if (pfn_amdsmi_status_code_to_string != nullptr) {
          pfn_amdsmi_status_code_to_string(probeStatus, &probeErr);
        }
        WARN("AMD SMI fabric: the probe call returned %s, so the library's fabric ABI is unverified; "
             "falling back to sysfs",
             probeErr != nullptr ? probeErr : "an error");
        useSysfs = true;
      } else if (runtimeLayout == amdSmiFabricRuntimeLayout::Unknown) {
        WARN("AMD SMI fabric: the loaded library's write extent matches no layout RCCL knows; "
             "falling back to sysfs");
        useSysfs = true;
      } else if (runtimeLayout == amdSmiFabricRuntimeLayout::ExtendedUnion) {
        // A 256-byte extent is what amd_smi 27.x produces, but the probe measures the extent, not
        // the library, so the warning reports what was seen rather than asserting an identity.
        WARN("AMD SMI fabric: the loaded library wrote only the v1 payload and left reserved untouched; "
             "RCCL does not read that layout directly, falling back to sysfs");
        useSysfs = true;
      } else if (!layoutsAgree) {
        // The branches above already narrow the runtime side to the two named here.
        WARN("AMD SMI fabric: ABI mismatch, RCCL was built for the %s layout, but the loaded library uses the %s "
             "layout; falling back to sysfs",
             amdSmiFabricLayoutIs8Gpu ? "8-GPU" : (amdSmiFabricLayoutIs16Gpu ? "16-GPU" : "extended-union"),
             runtimeLayoutIs8Gpu ? "8-GPU" : "16-GPU");
        useSysfs = true;
      }
    }
  }
  // Published for callers that read other library-allocated fabric structs, which the
  // probe above does not cover and which have no probe of their own.
  fabricUsedSysfs = useSysfs;
  amdsmiFabricDeviceCount = (int)numDevs;

  for (uint32_t d = 0; d < numDevs; d++) {
    struct amdsmiFabricDeviceInfo* devInfo = &amdsmiFabricDevices[d];
    (void)readFabricDeviceInfo(d, useSysfs, devInfo);

    if (devInfo->fabricSupported) {
      uint64_t uuidHigh, uuidLow;
      memcpy(&uuidHigh, devInfo->clusterUuid, sizeof(uint64_t));
      memcpy(&uuidLow, devInfo->clusterUuid + sizeof(uint64_t), sizeof(uint64_t));
      const char* typeStr = (devInfo->fabricType == AMDSMI_FABRIC_TYPE_UALLINK) ? "UALLink" : "UALoE";
      INFO(NCCL_INIT,
           "GPU %d: %s fabric detected%s - accelId=%u bw=%.1fGB/s lat=%uns vpod=%u/%u uuid=%lx.%lx ppod_size=%u", d,
           typeStr, useSysfs ? " (sysfs)" : "", devInfo->acceleratorId, devInfo->bandwidth / kAmdSmiFabricMBpsPerGBps,
           devInfo->latency, devInfo->cliqueId, devInfo->vpodSize, uuidHigh, uuidLow, devInfo->ppodSize);
    }
  }

  fabricCacheReady.store(true, std::memory_order_release);
  fabricInitResult = ncclSuccess;
  return fabricInitResult;
}

ncclResult_t amd_smi_isFabricSupported(uint32_t deviceIndex, bool* supported) {
  RET_ON_FAIL(amd_smi_ensureFabricInitialized());

  if (deviceIndex >= (uint32_t)amdsmiFabricDeviceCount) {
    *supported = false;
    return ncclSuccess;
  }

  *supported = amdsmiFabricDevices[deviceIndex].fabricSupported;
  return ncclSuccess;
}

ncclResult_t amd_smi_getFabricDeviceInfo(uint32_t deviceIndex, struct amdsmiFabricDeviceInfo* info) {
  RET_ON_FAIL(amd_smi_ensureFabricInitialized());

  if (deviceIndex >= (uint32_t)amdsmiFabricDeviceCount) {
    return ncclInvalidArgument;
  }

  *info = amdsmiFabricDevices[deviceIndex];
  return ncclSuccess;
}

void rcclFabricErrorNote(char* note, size_t len) {
  if (len == 0) return;
  note[0] = '\0';
  if (rcclParamFabricCheckOnError() == 0) return;
  // A failure under NOWARN is expected or recovered, so it must not use up the once-per-process note.
  if (ncclDebugNoWarn != 0) return;
  // Never initialize anything from an error path; only compare against a finished cache.
  if (!fabricCacheReady.load(std::memory_order_acquire) || amdsmiFabricDeviceCount == 0) return;
  if (std::none_of(amdsmiFabricDevices, amdsmiFabricDevices + amdsmiFabricDeviceCount,
                   [](const amdsmiFabricDeviceInfo& info) { return info.fabricSupported; })) {
    return;
  }
  // Before the lock: a HIP failure in the calls below re-enters here on the thread that holds it.
  if (fabricErrorNoteTaken.load(std::memory_order_acquire)) return;
  // amdSmiInitLock keeps amd_smi_init and amd_smi_shutdown from running under the reads below. They make no
  // HIP calls while holding it, so a busy lock belongs to another thread and the note is skipped.
  std::unique_lock<std::mutex> lock(amdSmiInitLock, std::try_to_lock);
  if (!lock.owns_lock() || !amdSmiInitCalled) return;
  // Once per process: later failures are usually fallout of the first.
  if (fabricErrorNoteTaken.exchange(true)) return;

  int dev = -1;
  char busId[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(busId, sizeof(busId), dev) != cudaSuccess) return;
  // The note reports a failed lookup or read, so their WARNs go to INFO; amd-smi ERROR lines still print.
  uint32_t d = UINT32_MAX;
  ncclResult_t lookup = ncclInternalError;
  NOWARN(lookup = amd_smi_getDeviceIndexByPciBusId(busId, &d), NCCL_INIT);
  if (lookup != ncclSuccess || d >= (uint32_t)amdsmiFabricDeviceCount) return;
  if (!amdsmiFabricDevices[d].fabricSupported) return;

  struct amdsmiFabricDeviceInfo now;
  bool readOk = false;
  NOWARN(readOk = readFabricDeviceInfo(d, fabricUsedSysfs, &now), NCCL_INIT);
  amdSmiFabricFormatErrorNote(amdsmiFabricDevices[d], readOk ? &now : nullptr, busId, note, len);
}

ncclResult_t amd_smi_getFabricBandwidth(uint32_t deviceIndex, uint32_t* bandwidthMBps) {
  RET_ON_FAIL(amd_smi_ensureFabricInitialized());

  if (deviceIndex >= (uint32_t)amdsmiFabricDeviceCount) {
    *bandwidthMBps = 0;
    return ncclSuccess;
  }

  const struct amdsmiFabricDeviceInfo* devInfo = &amdsmiFabricDevices[deviceIndex];
  if (devInfo->fabricSupported) {
    *bandwidthMBps = devInfo->bandwidth;
  } else {
    *bandwidthMBps = 0; // Indicate fallback to arch-based defaults
  }

  return ncclSuccess;
}

ncclResult_t amd_smi_allocFabricTelemetry(uint32_t deviceIndex, uint32_t categoryMask,
                                          amdsmi_fabric_telemetry_t** telemetry) {
  if (!rcclParamUseAmdSmiLib()) {
    return ncclSystemError;
  }

  amdsmi_processor_handle procHandle;
  NCCLCHECK(getProcessorHandle(deviceIndex, &procHandle));

  std::lock_guard<std::mutex> locked(fabricLock);
  AMDSMITRY(amdsmi_alloc_fabric_telemetry, procHandle, categoryMask, telemetry);
  return ncclSuccess;
}

ncclResult_t amd_smi_getFabricTelemetryData(uint32_t deviceIndex, amdsmi_fabric_telemetry_t* telemetry) {
  if (!rcclParamUseAmdSmiLib() || telemetry == nullptr) {
    return ncclSystemError;
  }
  amdsmi_processor_handle procHandle;
  NCCLCHECK(getProcessorHandle(deviceIndex, &procHandle));

  std::lock_guard<std::mutex> locked(fabricLock);
  AMDSMITRY(amdsmi_get_fabric_telemetry_data, procHandle, telemetry);
  return ncclSuccess;
}

ncclResult_t amd_smi_freeFabricTelemetry(uint32_t deviceIndex, amdsmi_fabric_telemetry_t* telemetry) {
  if (!rcclParamUseAmdSmiLib() || telemetry == nullptr) {
    return ncclSystemError;
  }

  amdsmi_processor_handle procHandle;
  NCCLCHECK(getProcessorHandle(deviceIndex, &procHandle));

  std::lock_guard<std::mutex> locked(fabricLock);
  AMDSMITRY(amdsmi_free_fabric_telemetry, procHandle, telemetry);
  return ncclSuccess;
}

const char* amd_smi_fabricTelemIdToString(uint64_t telemId) {
  if (pfn_amdsmi_fabric_telem_id_to_string == nullptr) {
    return ARSMI_fabric_telem_id_to_string(telemId);
  }
  if (!amdSmiTelemIdUsesOutParam(amdSmiLibMajor.load(std::memory_order_acquire))) {
    // dlsym gave us an address, not a prototype: on a pre-27 runtime the symbol has
    // to be called through its own signature or the extra argument is read as one.
    auto legacyFn = reinterpret_cast<AmdSmiTelemIdToStringLegacyFn>(pfn_amdsmi_fabric_telem_id_to_string);
    const char* legacyName = legacyFn(telemId);
    return legacyName == nullptr ? "UNKNOWN" : legacyName;
  }
  const char* telemName = nullptr;
  amdsmi_status_t ret = pfn_amdsmi_fabric_telem_id_to_string(telemId, &telemName);
  if (ret != AMDSMI_STATUS_SUCCESS || telemName == nullptr) {
    return "UNKNOWN";
  }
  return telemName;
}

/*************************************************************************
 * Fabric Telemetry Session
 *
 * RCCL_FABRIC_TELEMETRY_ENABLE opts into periodic sampling of every amd_smi
 * fabric telemetry category; RCCL_FABRIC_TELEMETRY_INTERVAL_MS sets the period.
 *
 * The session is process-global and reference counted by the communicators that
 * joined it. Telemetry storage is keyed by device, which communicators sharing a
 * GPU -- including every split -- have in common, so no single communicator can
 * own it; the last reference to drop frees it.
 ************************************************************************/

namespace {

const char* fabricTelemetryStatusString(amdsmi_status_t status) {
  const char* text = nullptr;
  if (pfn_amdsmi_status_code_to_string != nullptr) {
    pfn_amdsmi_status_code_to_string(status, &text);
  }
  return text != nullptr ? text : "an unknown error";
}

struct FabricTelemetryDevice {
  uint32_t index;
  // Identity of the communicator that opened telemetry on this device, tagged onto
  // its report lines. Counters are per device, so when several communicators share
  // one the reports cover all of them but keep the first one's identity.
  uint64_t commHash;
  int rank;
  int refCount; // communicators on this device; the last one out frees the telemetry
  amdsmi_processor_handle handle;
  amdsmi_fabric_telemetry_t* telemetry;
  amdsmiFabricTelemetryBaseline baseline;        // previous tick, for the periodic report
  amdsmiFabricTelemetryBaseline sessionBaseline; // first sample, for the report at destroy
  bool warnedSampleFailure; // a device that starts failing fails every tick; warn once per run of them
};

// Serializes acquire against release so a session cannot be started while the
// previous one is still stopping. Held across the sampler join, which telemetryLock
// cannot be: the sampler holds telemetryLock whenever it is awake.
// Lock order is telemetryLifecycleLock -> telemetryLock -> fabricLock.
std::mutex telemetryLifecycleLock;

std::mutex telemetryLock; // guards everything below; always taken before fabricLock
std::condition_variable telemetryStopCv;
std::vector<FabricTelemetryDevice> telemetryDevices;
std::vector<uint32_t> telemetryFailedDevices; // probed once and found unusable; see the add path
std::thread telemetrySamplerThread;
int64_t telemetryIntervalMs = 0;
bool telemetryStopFlag = false;
bool telemetryAtexitRegistered = false;
// The process-wide preconditions are checked once. Nothing they test can start
// working later, so re-checking per communicator would only repeat the warnings.
bool telemetryPreflightDone = false;
bool telemetryUnsupported = false;

// Caller holds telemetryLock. Reduces one device's latest sample against the given
// baseline and logs the categories that moved. Pass dev->baseline to measure since
// the previous tick, or dev->sessionBaseline to measure since the device joined;
// scope names which, and is empty for the periodic report.
void fabricTelemetryReportLocked(FabricTelemetryDevice* dev, amdsmiFabricTelemetryBaseline* baseline,
                                 const char* scope) {
  amdsmiFabricTelemetryCategoryReport reports[AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX];
  const int reportCount =
    amdSmiFabricTelemetryDiff(dev->telemetry, baseline, amd_smi_fabricTelemIdToString, reports);

  for (int r = 0; r < reportCount; r++) {
    const amdsmiFabricTelemetryCategoryReport* report = &reports[r];
    if (report->changedCount == 0) continue;

    // A reported category always has at least one mover, but terminate up front so
    // the %s below cannot read uninitialized stack if that ever stops holding.
    char movers[512] = {};
    int off = 0;
    for (int m = 0; m < report->moverCount; m++) {
      const int written = snprintf(movers + off, sizeof(movers) - off, "%s%s[%s] +%lu", off > 0 ? ", " : "",
                                   report->movers[m].name, report->movers[m].instance, report->movers[m].delta);
      if (written < 0 || written >= (int)(sizeof(movers) - off)) break;
      off += written;
    }
    INFO(NCCL_INIT, "fabric telemetry GPU %u comm 0x%lx rank %d %s%s: gen=%lu changed=%d/%d top: %s", dev->index,
         dev->commHash, dev->rank, amdSmiFabricTelemetryCategoryName(report->category), scope, report->generation,
         report->changedCount, report->itemCount, movers);
  }
}

// Caller holds telemetryLock. The one place the session reads a sample, so the rule
// that fabricLock is held across an amd_smi call -- and only across the call, never
// across the reduction that follows -- is stated once. The alloc and free in this
// section take fabricLock the same way.
//
// Deliberately not amd_smi_getFabricTelemetryData(), the public wrapper: that one
// resolves the processor handle on every call, and getProcessorHandle walks every
// socket and every processor to do it. The session resolves the handle once when the
// device is probed and keeps it in dev->handle, which is what makes a per-tick read
// cheap enough to run on a timer.
amdsmi_status_t fabricTelemetryReadLocked(FabricTelemetryDevice* dev) {
  std::lock_guard<std::mutex> locked(fabricLock);
  return pfn_amdsmi_get_fabric_telemetry_data(dev->handle, dev->telemetry);
}

// Caller holds telemetryLock. Reports what this device's counters did over the whole
// time it was sampled, so a run too short for the firmware to publish more than one
// generation still produces output. Takes a fresh sample first: the periodic ticks
// only see what the firmware had published by the time they ran.
void fabricTelemetryFinalReportLocked(FabricTelemetryDevice* dev) {
  if (dev->telemetry == nullptr) return;

  const amdsmi_status_t status = fabricTelemetryReadLocked(dev);
  if (status != AMDSMI_STATUS_SUCCESS) {
    INFO(NCCL_INIT, "fabric telemetry: GPU %u final read returned %s, no closing report", dev->index,
         fabricTelemetryStatusString(status));
    return;
  }
  fabricTelemetryReportLocked(dev, &dev->sessionBaseline, " since start");
}

// Caller holds telemetryLock. Returns telemetryDevices.end() if the device is not
// being sampled. An iterator rather than a pointer so the caller can erase it.
std::vector<FabricTelemetryDevice>::iterator fabricTelemetryFindLocked(uint32_t index) {
  return std::find_if(telemetryDevices.begin(), telemetryDevices.end(),
                      [index](const FabricTelemetryDevice& dev) { return dev.index == index; });
}

// Caller holds telemetryLock. Safe while the sampler is running: the sampler only
// touches telemetryDevices while holding the same lock.
void fabricTelemetryFreeDeviceLocked(FabricTelemetryDevice* dev) {
  if (dev->telemetry == nullptr) return;
  amdsmi_status_t status;
  {
    std::lock_guard<std::mutex> locked(fabricLock);
    status = pfn_amdsmi_free_fabric_telemetry(dev->handle, dev->telemetry);
  }
  if (status != AMDSMI_STATUS_SUCCESS) {
    WARN("fabric telemetry: freeing GPU %u telemetry returned %s", dev->index, fabricTelemetryStatusString(status));
  }
  dev->telemetry = nullptr;
}

void fabricTelemetrySamplerMain() {
  std::unique_lock<std::mutex> lock(telemetryLock);
  while (true) {
    // Waiting first makes the baseline taken at start the reference for the first
    // reported sample, and lets teardown interrupt a long period immediately.
    telemetryStopCv.wait_for(lock, std::chrono::milliseconds(telemetryIntervalMs), [] { return telemetryStopFlag; });
    if (telemetryStopFlag) return;

    for (FabricTelemetryDevice& dev : telemetryDevices) {
      const amdsmi_status_t status = fabricTelemetryReadLocked(&dev);
      if (status != AMDSMI_STATUS_SUCCESS) {
        if (!dev.warnedSampleFailure) {
          dev.warnedSampleFailure = true;
          WARN("fabric telemetry: sampling GPU %u returned %s, not warning again until it succeeds", dev.index,
               fabricTelemetryStatusString(status));
        }
        continue;
      }
      dev.warnedSampleFailure = false;
      fabricTelemetryReportLocked(&dev, &dev.baseline, "");
    }
  }
}

// Caller holds telemetryLock. Checks the preconditions that apply to the whole
// process and resolves the sampling period. Runs once; the result is sticky,
// since nothing it tests can start working later.
bool fabricTelemetryPreflightLocked() {
  if (telemetryPreflightDone) return !telemetryUnsupported;
  telemetryPreflightDone = true;
  telemetryUnsupported = true;

  if (!rcclParamUseAmdSmiLib()) {
    WARN("fabric telemetry: RCCL_FABRIC_TELEMETRY_ENABLE requires RCCL_USE_AMD_SMI_LIB=1, the sysfs fabric "
         "discovery path exposes no telemetry; telemetry disabled");
    return false;
  }
  if (pfn_amdsmi_alloc_fabric_telemetry == nullptr || pfn_amdsmi_get_fabric_telemetry_data == nullptr ||
      pfn_amdsmi_free_fabric_telemetry == nullptr) {
    WARN("fabric telemetry: the loaded amd_smi exports no fabric telemetry entry points; telemetry disabled");
    return false;
  }
  if (amd_smi_ensureFabricInitialized() != ncclSuccess) {
    WARN("fabric telemetry: fabric discovery failed; telemetry disabled");
    return false;
  }
  // Discovery fell back to sysfs because it could not confirm the loaded library's
  // fabric ABI. Telemetry has no equivalent probe and reads further than discovery
  // does, following instance and item pointers out of a library-allocated struct, so
  // it cannot be the one path that trusts a library the rest of this file does not.
  // Devices keep fabricSupported on the sysfs path, so this gate is what stops them.
  if (fabricUsedSysfs) {
    WARN("fabric telemetry: fabric discovery could not confirm the loaded amd_smi's ABI and fell back to sysfs, "
         "which leaves the telemetry struct layout unverified; telemetry disabled");
    return false;
  }

  const int64_t requestedMs = rcclParamFabricTelemetryIntervalMs();
  const int64_t intervalMs = amdSmiFabricTelemetryResolveIntervalMs(requestedMs);
  if (intervalMs == 0) {
    WARN("fabric telemetry: RCCL_FABRIC_TELEMETRY_INTERVAL_MS=%ld is not a usable period; telemetry disabled",
         requestedMs);
    return false;
  }
  if (intervalMs > requestedMs) {
    WARN("fabric telemetry: RCCL_FABRIC_TELEMETRY_INTERVAL_MS=%ld is below the %ld ms floor, using the floor",
         requestedMs, kAmdSmiFabricTelemetryMinIntervalMs);
  } else if (intervalMs < requestedMs) {
    WARN("fabric telemetry: RCCL_FABRIC_TELEMETRY_INTERVAL_MS=%ld is above the %ld ms ceiling, using the ceiling",
         requestedMs, kAmdSmiFabricTelemetryMaxIntervalMs);
  }

  telemetryIntervalMs = intervalMs;
  telemetryUnsupported = false;
  return true;
}

// Caller holds telemetryLock, and the device is not already in telemetryDevices.
// Returns false with nothing added if this device cannot supply telemetry, which
// leaves the rest of the session alone.
bool fabricTelemetryProbeDeviceLocked(uint32_t index, uint64_t commHash, int rank) {
  if (index >= (uint32_t)amdsmiFabricDeviceCount || !amdsmiFabricDevices[index].fabricSupported) return false;

  FabricTelemetryDevice dev = {};
  dev.index = index;
  dev.commHash = commHash;
  dev.rank = rank;
  if (getProcessorHandle(dev.index, &dev.handle) != ncclSuccess) return false;

  amdsmi_status_t status;
  {
    std::lock_guard<std::mutex> locked(fabricLock);
    status = pfn_amdsmi_alloc_fabric_telemetry(dev.handle, kAmdSmiFabricTelemetryAllCategories, &dev.telemetry);
  }
  if (status != AMDSMI_STATUS_SUCCESS || dev.telemetry == nullptr) {
    INFO(NCCL_INIT, "fabric telemetry: GPU %u allocation returned %s, skipping this device", dev.index,
         fabricTelemetryStatusString(status));
    return false;
  }

  // A reported-active fabric does not imply reachable telemetry: amd_smi sources
  // fabric info from sysfs but telemetry from the IFoE config character device,
  // which is root-only by default, so fabricSupported is not a sufficient gate.
  // Read once here so an unusable device is dropped at init rather than warning
  // on every tick.
  status = fabricTelemetryReadLocked(&dev);
  if (status != AMDSMI_STATUS_SUCCESS) {
    INFO(NCCL_INIT,
         "fabric telemetry: GPU %u reports an active fabric but its first read returned %s, skipping this device "
         "(telemetry needs access to the IFoE config device, which is root-only unless a udev rule widens it)",
         dev.index, fabricTelemetryStatusString(status));
    fabricTelemetryFreeDeviceLocked(&dev);
    return false;
  }

  dev.refCount = 1;
  telemetryDevices.push_back(std::move(dev));
  // Establishes both reference points from this first sample. Neither reports
  // anything yet; the periodic one is measured against the previous tick and the
  // session one against this sample.
  FabricTelemetryDevice* added = &telemetryDevices.back();
  fabricTelemetryReportLocked(added, &added->baseline, "");
  fabricTelemetryReportLocked(added, &added->sessionBaseline, " since start");
  return true;
}

// Caller holds telemetryLock. Probes a device once per process and remembers a
// failure, because the probe is not cheap -- finding the handle walks every socket
// and processor, then telemetry is allocated, read and freed -- and nothing it tests
// can start working later. Without this, every later communicator on an unusable GPU
// pays for it again and repeats the explanation in the log.
bool fabricTelemetryAddDeviceLocked(uint32_t index, uint64_t commHash, int rank) {
  if (std::find(telemetryFailedDevices.begin(), telemetryFailedDevices.end(), index) !=
      telemetryFailedDevices.end()) {
    return false;
  }
  if (!fabricTelemetryProbeDeviceLocked(index, commHash, rank)) {
    telemetryFailedDevices.push_back(index);
    return false;
  }
  return true;
}

// Caller holds telemetryLifecycleLock and must not hold telemetryLock: the sampler
// holds telemetryLock whenever it is awake, so joining under it would deadlock.
// telemetryLifecycleLock is what stops an acquire from starting a second session
// while this one is between the move and the join.
//
// Returns false if there was no sampler running, which both callers reach: the last
// release of a session that never started one, and atexit after that release.
bool fabricTelemetryStopSampler() {
  std::thread sampler;
  {
    std::lock_guard<std::mutex> lock(telemetryLock);
    if (!telemetrySamplerThread.joinable()) return false;
    telemetryStopFlag = true;
    sampler = std::move(telemetrySamplerThread);
  }

  telemetryStopCv.notify_all();
  sampler.join();
  return true;
}

// Stops the session from atexit(). An application may exit with communicators still
// alive, which leaves telemetrySamplerThread joinable; destroying a joinable
// std::thread calls std::terminate, so without this the process aborts at exit
// whenever telemetry is on. RAS joins rasThread the same way.
//
// Registered only once the sampler exists, so it runs ahead of the atexit handlers
// and static destructors registered earlier, including amd_smi's own teardown. That
// ordering is what makes the frees below safe.
//
// Only the exiting process is handled. A fork() leaves the child with a joinable
// telemetrySamplerThread that no longer exists and, if the sampler held either lock
// at the fork, with that lock held forever; a child that exits normally then hangs
// here. RCCL does not support using a communicator across a fork, and rasTerminate
// has the same shape, so this is left as a known limitation rather than papered over
// with a pthread_atfork handler that could not report anything useful either.
void fabricTelemetryTerminate() {
  std::lock_guard<std::mutex> lifecycle(telemetryLifecycleLock);
  if (!fabricTelemetryStopSampler()) return;

  // No closing reports here. Exit-time logging is unreliable, and the point of this
  // path is only to leave no joinable thread behind.
  std::lock_guard<std::mutex> lock(telemetryLock);
  for (FabricTelemetryDevice& dev : telemetryDevices) fabricTelemetryFreeDeviceLocked(&dev);
  telemetryDevices.clear();
}

} // namespace

ncclResult_t amd_smi_fabricTelemetryAcquire(uint32_t deviceIndex, uint64_t commHash, int rank, bool* acquired) {
  *acquired = false;
  if (rcclParamFabricTelemetryEnable() == 0) return ncclSuccess;

  std::lock_guard<std::mutex> lifecycle(telemetryLifecycleLock);
  std::lock_guard<std::mutex> lock(telemetryLock);
  if (!fabricTelemetryPreflightLocked()) return ncclSuccess;

  auto dev = fabricTelemetryFindLocked(deviceIndex);
  if (dev != telemetryDevices.end()) {
    dev->refCount++;
    *acquired = true;
    INFO(NCCL_INIT,
         "fabric telemetry: GPU %u already sampled for comm 0x%lx rank %d, comm 0x%lx rank %d shares its reports",
         deviceIndex, dev->commHash, dev->rank, commHash, rank);
    return ncclSuccess;
  }
  if (!fabricTelemetryAddDeviceLocked(deviceIndex, commHash, rank)) return ncclSuccess;
  *acquired = true;

  // The sampler picks up devices added while it is running, so it is only started
  // for the first one.
  if (!telemetrySamplerThread.joinable()) {
    telemetryStopFlag = false;
    // std::thread throws when the system will not give us one, and this runs under
    // commAlloc inside the C API, where an escaping exception terminates the process.
    // A diagnostic aid must not be what kills a job, so the device added just above
    // is rolled back and telemetry gives up for the run: at a thread limit, retrying
    // on every later communicator would re-probe each GPU for nothing. Written out
    // because STDTHREADCREATE wants an argument to pass the thread and this takes none.
    try {
      telemetrySamplerThread = std::thread(fabricTelemetrySamplerMain);
    } catch (const std::exception& e) {
      WARN("fabric telemetry: could not start the sampler thread (%s); telemetry disabled", e.what());
      auto added = fabricTelemetryFindLocked(deviceIndex);
      if (added != telemetryDevices.end()) {
        fabricTelemetryFreeDeviceLocked(&*added);
        telemetryDevices.erase(added);
      }
      telemetryUnsupported = true;
      *acquired = false;
      return ncclSuccess;
    }
    ncclSetThreadName(telemetrySamplerThread, "RCCL FabricTelem");
    // Once per process: atexit registrations cannot be undone, and the handler is a
    // no-op when the session has already been stopped by the last release.
    if (!telemetryAtexitRegistered) {
      telemetryAtexitRegistered = true;
      if (atexit(fabricTelemetryTerminate) != 0) {
        WARN("fabric telemetry: could not register the exit handler; a process that exits without "
             "destroying its communicators will abort");
      }
    }
    INFO(NCCL_INIT, "fabric telemetry: sampling all %u categories every %ldms",
         (unsigned)AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX, telemetryIntervalMs);
  }
  INFO(NCCL_INIT, "fabric telemetry: sampling GPU %u for comm 0x%lx rank %d", deviceIndex, commHash, rank);
  return ncclSuccess;
}

ncclResult_t amd_smi_fabricTelemetryRelease(uint32_t deviceIndex) {
  std::lock_guard<std::mutex> lifecycle(telemetryLifecycleLock);

  uint64_t stoppedCommHash = 0;
  int stoppedRank = -1;
  {
    std::lock_guard<std::mutex> lock(telemetryLock);
    auto dev = fabricTelemetryFindLocked(deviceIndex);
    if (dev == telemetryDevices.end() || --dev->refCount > 0) return ncclSuccess;

    stoppedCommHash = dev->commHash;
    stoppedRank = dev->rank;
    fabricTelemetryFinalReportLocked(&*dev);
    fabricTelemetryFreeDeviceLocked(&*dev);
    telemetryDevices.erase(dev);
    if (!telemetryDevices.empty()) return ncclSuccess;
  }

  if (fabricTelemetryStopSampler()) {
    INFO(NCCL_INIT, "fabric telemetry: stopped, last device was GPU %u for comm 0x%lx rank %d", deviceIndex,
         stoppedCommHash, stoppedRank);
  }
  return ncclSuccess;
}

/*************************************************************************
 * RAS Diagnostics Queries
 ************************************************************************/

#if AMDSMI_DIRECT
namespace {
// Separate from pfn_ above, which only the RCCL_USE_AMD_SMI_LIB path loads.
struct AmdSmiDiagFns {
  amdsmi_status_t (*init)(uint64_t initFlags);
  amdsmi_status_t (*shutDown)();
  amdsmi_status_t (*getSocketHandles)(uint32_t* socketCount, amdsmi_socket_handle* socketHandles);
  amdsmi_status_t (*getProcessorHandles)(amdsmi_socket_handle socketHandle, uint32_t* processorCount,
                                         amdsmi_processor_handle* processorHandles);
  amdsmi_status_t (*getProcessorType)(amdsmi_processor_handle processorHandle, processor_type_t* processorType);
  amdsmi_status_t (*getProcessorHandleFromBdf)(amdsmi_bdf_t bdf, amdsmi_processor_handle* processorHandle);
  amdsmi_status_t (*getGpuAsicInfo)(amdsmi_processor_handle processorHandle, amdsmi_asic_info_t* info);
  amdsmi_status_t (*getGpuDriverInfo)(amdsmi_processor_handle processorHandle, amdsmi_driver_info_t* info);
  amdsmi_status_t (*getGpuTotalEccCount)(amdsmi_processor_handle processorHandle, amdsmi_error_count_t* ec);
  amdsmi_status_t (*getGpuXgmiLinkStatus)(amdsmi_processor_handle processorHandle,
                                          amdsmi_xgmi_link_status_t* linkStatus);
};
AmdSmiDiagFns amdSmiDiag = {};
ncclResult_t amdSmiDiagLoadResult = ncclSystemError;
} // namespace

// A missing symbol or a failed query only makes the value unavailable.
#define AMDSMIDIAG(fn, ...) \
  do { \
    if (amdSmiDiag.fn == nullptr) return ncclSystemError; \
    amdsmi_status_t ret = amdSmiDiag.fn(__VA_ARGS__); \
    if (ret != AMDSMI_STATUS_SUCCESS) { \
      INFO(NCCL_RAS, "RAS diagnostics: amd_smi %s returned %d", #fn, (int)ret); \
      return ncclSystemError; \
    } \
  } while (0)

static ncclResult_t amd_smi_diagLoadImpl() {
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE) == -1)
    __atomic_store_n(&is_wsl2, (access("/dev/dxg", F_OK) == -1) ? 0 : 1, __ATOMIC_RELEASE);
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    INFO(NCCL_RAS, "RAS diagnostics: not using %s, WSL2 environment detected", RCCL_AMDSMI_LIBNAME);
    return ncclSystemError;
  }

  void* libhandle = dlopen(RCCL_AMDSMI_LIBNAME, RTLD_NOW);
  if (libhandle == nullptr) {
    INFO(NCCL_RAS, "RAS diagnostics: cannot open %s: %s", RCCL_AMDSMI_LIBNAME, dlerror());
    return ncclSystemError;
  }
  struct Symbol {
    void** ppfn;
    char const* name;
  };
  std::initializer_list<Symbol> symbols = {
    {(void**)&amdSmiDiag.init, "amdsmi_init"},
    {(void**)&amdSmiDiag.shutDown, "amdsmi_shut_down"},
    {(void**)&amdSmiDiag.getSocketHandles, "amdsmi_get_socket_handles"},
    {(void**)&amdSmiDiag.getProcessorHandles, "amdsmi_get_processor_handles"},
    {(void**)&amdSmiDiag.getProcessorType, "amdsmi_get_processor_type"},
    {(void**)&amdSmiDiag.getProcessorHandleFromBdf, "amdsmi_get_processor_handle_from_bdf"},
    {(void**)&amdSmiDiag.getGpuAsicInfo, "amdsmi_get_gpu_asic_info"},
    {(void**)&amdSmiDiag.getGpuDriverInfo, "amdsmi_get_gpu_driver_info"},
    {(void**)&amdSmiDiag.getGpuTotalEccCount, "amdsmi_get_gpu_total_ecc_count"},
    {(void**)&amdSmiDiag.getGpuXgmiLinkStatus, "amdsmi_get_gpu_xgmi_link_status"},
  };
  for (Symbol sym : symbols) {
    *sym.ppfn = dlsym(libhandle, sym.name);
    if (*sym.ppfn == nullptr) INFO(NCCL_RAS, "RAS diagnostics: %s not found in %s", sym.name, RCCL_AMDSMI_LIBNAME);
  }

  // The RCCL_USE_AMD_SMI_LIB path may have called amdsmi_init already.
  if (!amdSmiLibInitialized) {
    AMDSMIDIAG(init, AMDSMI_INIT_AMD_GPUS);
    amdSmiLibInitialized = true;
    amdSmiLibShutDown = amdSmiDiag.shutDown;
  }
  return ncclSuccess;
}

static ncclResult_t amd_smi_diagLoad() {
  std::lock_guard<std::mutex> lock(amdSmiInitLock);
  if (!amdSmiDiagLoadCalled) {
    amdSmiDiagLoadResult = amd_smi_diagLoadImpl();
    amdSmiDiagLoadCalled = true;
  }
  return amdSmiDiagLoadResult;
}

ncclResult_t amd_smi_diagInit() {
  return amd_smi_diagLoad();
}

static ncclResult_t amd_smi_diagHandle(int64_t busId, amdsmi_processor_handle* handle) {
  if (amd_smi_diagLoad() != ncclSuccess) return ncclSystemError;
  // busIdToInt64 encoding: domain[35:20] bus[19:12] device[11:4] function[3:0].
  amdsmi_bdf_t bdf = {};
  bdf.function_number = busId & 0xf;
  bdf.device_number = (busId >> 4) & 0xff;
  bdf.bus_number = (busId >> 12) & 0xff;
  bdf.domain_number = busId >> 20;
  AMDSMIDIAG(getProcessorHandleFromBdf, bdf, handle);
  return ncclSuccess;
}

ncclResult_t amd_smi_diagGpuCount(uint32_t* count) {
  if (amd_smi_diagLoad() != ncclSuccess) return ncclSystemError;
  uint32_t nSockets = 0;
  AMDSMIDIAG(getSocketHandles, &nSockets, nullptr);
  std::vector<amdsmi_socket_handle> sockets(nSockets);
  AMDSMIDIAG(getSocketHandles, &nSockets, sockets.data());
  // The count may change between the two calls.
  sockets.resize(std::min<size_t>(nSockets, sockets.size()));

  uint32_t nGpus = 0;
  for (amdsmi_socket_handle socket : sockets) {
    uint32_t nProcs = 0;
    AMDSMIDIAG(getProcessorHandles, socket, &nProcs, nullptr);
    std::vector<amdsmi_processor_handle> procs(nProcs);
    AMDSMIDIAG(getProcessorHandles, socket, &nProcs, procs.data());
    procs.resize(std::min<size_t>(nProcs, procs.size()));
    for (amdsmi_processor_handle proc : procs) {
      processor_type_t type;
      AMDSMIDIAG(getProcessorType, proc, &type);
      if (type == AMDSMI_PROCESSOR_TYPE_AMD_GPU) nGpus++;
    }
  }
  *count = nGpus;
  return ncclSuccess;
}

ncclResult_t amd_smi_diagGpuModel(int64_t busId, char* model, size_t len) {
  amdsmi_processor_handle handle;
  amdsmi_asic_info_t info = {};
  if (amd_smi_diagHandle(busId, &handle) != ncclSuccess) return ncclSystemError;
  AMDSMIDIAG(getGpuAsicInfo, handle, &info);
  info.market_name[sizeof(info.market_name) - 1] = '\0';
  if (info.market_name[0] == '\0') return ncclSystemError;
  snprintf(model, len, "%s", info.market_name);
  return ncclSuccess;
}

ncclResult_t amd_smi_diagDriverVersion(int64_t busId, char* version, size_t len) {
  amdsmi_processor_handle handle;
  // amdsmi_driver_info_t grew across AMD SMI releases; leave room for a library newer than our header.
  struct {
    amdsmi_driver_info_t info;
    char spare[16 * AMDSMI_MAX_STRING_LENGTH];
  } buf = {};
  if (amd_smi_diagHandle(busId, &handle) != ncclSuccess) return ncclSystemError;
  AMDSMIDIAG(getGpuDriverInfo, handle, &buf.info);
  char* driverVersion = buf.info.driver_version;
  driverVersion[sizeof(buf.info.driver_version) - 1] = '\0';
  // AMD SMI reports "N/A" without /sys/module/amdgpu/version (in-tree amdgpu).
  if (driverVersion[0] == '\0' || strcmp(driverVersion, "N/A") == 0) return ncclSystemError;
  snprintf(version, len, "%s", driverVersion);
  return ncclSuccess;
}

ncclResult_t amd_smi_diagEccCounts(int64_t busId, struct amdsmiDiagEccCounts* counts) {
  amdsmi_processor_handle handle;
  amdsmi_error_count_t ec = {};
  if (amd_smi_diagHandle(busId, &handle) != ncclSuccess) return ncclSystemError;
  AMDSMIDIAG(getGpuTotalEccCount, handle, &ec);
  counts->correctable = ec.correctable_count;
  counts->uncorrectable = ec.uncorrectable_count;
  counts->deferred = ec.deferred_count;
  return ncclSuccess;
}

ncclResult_t amd_smi_diagXgmiLinks(int64_t busId, struct amdsmiDiagXgmiLinks* links) {
  amdsmi_processor_handle handle;
  amdsmi_xgmi_link_status_t status = {};
  if (amd_smi_diagHandle(busId, &handle) != ncclSuccess) return ncclSystemError;
  AMDSMIDIAG(getGpuXgmiLinkStatus, handle, &status);
  uint32_t nStatus = std::min<uint32_t>(status.total_links, AMDSMI_MAX_NUM_XGMI_LINKS);
  links->nLinks = 0;
  links->nDown = 0;
  for (uint32_t i = 0; i < nStatus; i++) {
    if (status.status[i] == AMDSMI_XGMI_LINK_DISABLE) continue;
    links->nLinks++;
    if (status.status[i] == AMDSMI_XGMI_LINK_DOWN) links->nDown++;
  }
  return ncclSuccess;
}
#else
ncclResult_t amd_smi_diagInit() {
  return ncclSystemError;
}
ncclResult_t amd_smi_diagGpuCount(uint32_t*) {
  return ncclSystemError;
}
ncclResult_t amd_smi_diagGpuModel(int64_t, char*, size_t) {
  return ncclSystemError;
}
ncclResult_t amd_smi_diagDriverVersion(int64_t, char*, size_t) {
  return ncclSystemError;
}
ncclResult_t amd_smi_diagEccCounts(int64_t, struct amdsmiDiagEccCounts*) {
  return ncclSystemError;
}
ncclResult_t amd_smi_diagXgmiLinks(int64_t, struct amdsmiDiagXgmiLinks*) {
  return ncclSystemError;
}
#endif // AMDSMI_DIRECT
