// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amd_smi/impl/amd_smi_system.h"

#include <dirent.h>

#include <cassert>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include "amd_smi/impl/amd_smi_gpu_device.h"
#ifdef ENABLE_WSL_BACKEND
#include "amd_smi/impl/amd_smi_wsl_device.h"
#endif
#include <algorithm>
#include <map>
#include <regex>

#include "amd_smi/impl/amd_smi_common.h"
#include "amd_smi/impl/amd_smi_nic_testing.h"
#include "amd_smi/impl/amd_smi_test_flags.h"
#include "amd_smi/impl/amd_smi_utils.h"
#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_logger.h"
#include "smi_nic_log.h"

namespace amd::smi {

AMDSmiSystem& AMDSmiSystem::getInstance() {
  // Never destroyed, so the sockets and processors it owns stay reachable and valid when a
  // process exits without amdsmi_shut_down() or with a thread still inside the library.
  static AMDSmiSystem& instance = *new AMDSmiSystem();
  return instance;
}

const std::map<int, std::string> smi_nic_status_str = {
    {SMI_NIC_STATUS_SUCCESS, "API completed successfully"},
    {SMI_NIC_STATUS_ERROR, "Generic error"},
    {SMI_NIC_STATUS_WRONG_PARAM, "Wrong parameter provided"},
    {SMI_NIC_STATUS_NOT_FOUND, "NIC not found"},
    {SMI_NIC_STATUS_NO_RESOURCE, "Memory allocation failed"},
    {SMI_NIC_STATUS_NOT_SUPPORTED, "API not supported"},
    {SMI_NIC_STATUS_NOT_INIT, "Not initialized"},
    {SMI_NIC_STATUS_NO_DATA, "Requested data not found"},
    {SMI_NIC_STATUS_DRIVER_NOT_LOADED, "Required driver not loaded"},
};

// .find() rather than .at(): a status added to smi_nic_interface.h but not to the
// map above would otherwise throw out of amdsmi_init(), which has no handler on
// either side of the extern "C" boundary.
static const char* nic_status_str(smi_nic_status_t status) {
  const auto it = smi_nic_status_str.find(status);
  return it == smi_nic_status_str.end() ? "Unrecognized status" : it->second.c_str();
}

#define CHK_AMDNIC_RET(status)                                                                \
  do {                                                                                        \
    if ((status) != SMI_NIC_STATUS_SUCCESS) {                                                 \
      std::ostringstream ss;                                                                  \
      ss << __PRETTY_FUNCTION__ << "[" << __FILE__ << ":" << __LINE__                         \
         << "] smi_nic_status_t: " << (status) << ":" << nic_status_str(status) << std::endl; \
      LOG_INFO(ss);                                                                           \
      return amd::smi::ainic_to_amdsmi_status(status);                                        \
    }                                                                                         \
  } while (0)

#ifdef ENABLE_ESMI_LIB
amdsmi_status_t AMDSmiSystem::get_cpu_family(uint32_t* cpu_family) {
  amdsmi_status_t ret;
  ret = static_cast<amdsmi_status_t>(esmi_cpu_family_get(cpu_family));

  if (ret != AMDSMI_STATUS_SUCCESS) {
    std::cout << "Failed to get cpu family, Err[" << ret << "]" << std::endl;
    return ret;
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t AMDSmiSystem::get_cpu_model(uint32_t* cpu_model) {
  amdsmi_status_t ret;
  ret = static_cast<amdsmi_status_t>(esmi_cpu_model_get(cpu_model));

  if (ret != AMDSMI_STATUS_SUCCESS) {
    std::cout << "Failed to get cpu model, Err[" << ret << "]" << std::endl;
    return ret;
  }
  return AMDSMI_STATUS_SUCCESS;
}

static amdsmi_status_t get_nr_cpu_cores(uint32_t* num_cpus) {
  amdsmi_status_t ret;
  ret = static_cast<amdsmi_status_t>(esmi_number_of_cpus_get(num_cpus));

  if (ret != AMDSMI_STATUS_SUCCESS) {
    std::cout << "Failed to get number of cpus, Err[" << ret << "]" << std::endl;
    return ret;
  }
  return AMDSMI_STATUS_SUCCESS;
}

static amdsmi_status_t get_nr_threads_per_core(uint32_t* threads_per_core) {
  amdsmi_status_t ret;
  ret = static_cast<amdsmi_status_t>(esmi_threads_per_core_get(threads_per_core));

  if (ret != AMDSMI_STATUS_SUCCESS) {
    std::cout << "Failed to get threads per core, Err[" << ret << "]" << std::endl;
    return ret;
  }
  return AMDSMI_STATUS_SUCCESS;
}

static amdsmi_status_t get_nr_cpu_sockets(uint32_t* num_socks) {
  amdsmi_status_t ret;
  ret = static_cast<amdsmi_status_t>(esmi_number_of_sockets_get(num_socks));

  if (ret != AMDSMI_STATUS_SUCCESS) {
    std::cout << "Failed to get number of sockets, Err[" << ret << "]" << std::endl;
    return ret;
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t AMDSmiSystem::get_cpu_model_name(uint32_t socket_id, std::string* model_name) {
  std::ifstream cpu_info("/proc/cpuinfo");
  std::string info;
  std::map<uint32_t, std::string> socket_model_map;

  if (!cpu_info.is_open()) {
    std::cerr << "Failed to open /proc/cpuinfo:" << strerror(errno) << std::endl;
    return AMDSMI_STATUS_FILE_ERROR;
  } else {
    int current_socket_id = -1;
    while (std::getline(cpu_info, info)) {
      if (info.find("processor") != std::string::npos) {
        current_socket_id = std::stoi(info.substr(info.find(':') + 1));
      }
      if (info.find("model name") != std::string::npos) {
        *model_name = info.substr(info.find(':') + 2);
        if (current_socket_id != -1) {
          socket_model_map[static_cast<uint32_t>(current_socket_id)] = *model_name;
        }
      }
    }
    cpu_info.close();
  }

  if (socket_model_map.find(socket_id) != socket_model_map.end()) {
    *model_name = socket_model_map[socket_id];
  } else {
    return AMDSMI_STATUS_NO_DATA;
  }
  return AMDSMI_STATUS_SUCCESS;
}

#endif

amdsmi_status_t AMDSmiSystem::get_sys_cpu_cores_per_socket(uint32_t* core_num) {
  std::map<uint32_t, uint32_t> socket_core_count;
  std::string base_path = "/sys/devices/system/cpu/";

  DIR* dir = opendir(base_path.c_str());
  if (dir == nullptr) {
    return AMDSMI_STATUS_FILE_ERROR;
  }

  uint32_t physical_id, core_id;
  struct dirent* entry;
  while ((entry = readdir(dir)) != nullptr) {
    std::string file_name = entry->d_name;
    if (file_name.find("cpu") == 0) {
      std::string cpu_path = base_path + file_name;
      std::ifstream package_id_file(cpu_path + "/topology/physical_package_id");
      std::ifstream core_id_file(cpu_path + "/topology/core_id");

      if (package_id_file.is_open() && core_id_file.is_open()) {
        package_id_file >> physical_id;
        core_id_file >> core_id;

        socket_core_count[physical_id]++;
      }
    }
  }

  closedir(dir);

  if (socket_core_count.find(physical_id) != socket_core_count.end()) {
    *core_num = socket_core_count[physical_id];
  } else {
    return AMDSMI_STATUS_NO_DATA;
  }

  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t AMDSmiSystem::get_sys_num_of_cpu_sockets(uint32_t* sock_num) {
  std::map<uint32_t, uint32_t> socket_count_map;
  std::string base_path = "/sys/devices/system/cpu/";

  DIR* dir = opendir(base_path.c_str());
  if (dir == nullptr) {
    return AMDSMI_STATUS_API_FAILED;
  }

  struct dirent* entry;
  while ((entry = readdir(dir)) != nullptr) {
    std::string file_name = entry->d_name;
    if (file_name.find("cpu") == 0) {
      std::string path = base_path + file_name;
      std::ifstream package_id_file(path + "/topology/physical_package_id");

      if (package_id_file.is_open()) {
        uint32_t physical_id;
        package_id_file >> physical_id;

        socket_count_map[physical_id]++;
      }
    }
  }

  closedir(dir);

  *sock_num = static_cast<uint32_t>(socket_count_map.size());

  return AMDSMI_STATUS_SUCCESS;
}

namespace {
const char* g_sys_devices_system_root_override = nullptr;

// A real cpulist/physical_package_id value never exceeds a few thousand; this
// bounds both the parsed range size (rejecting e.g. "0-4294967295") and lone
// out-of-range values, so a single malformed sysfs entry can't turn into a
// multi-billion-iteration loop.
constexpr uint32_t kMaxPlausibleTopologyValue = 1u << 16;

// Parses `token` as a base-10 uint32_t, requiring every character to be a
// digit (so "-1", " ", and empty strings are rejected instead of silently
// wrapping or defaulting to 0) and rejecting values that overflow uint32_t
// or exceed kMaxPlausibleTopologyValue.
bool ParsePlausibleUint32(const std::string& token, uint32_t* out) {
  if (token.empty()) {
    return false;
  }
  for (char c : token) {
    if (!std::isdigit(static_cast<unsigned char>(c))) {
      return false;
    }
  }
  errno = 0;
  char* end = nullptr;
  unsigned long value = std::strtoul(token.c_str(), &end, 10);  // NOLINT(runtime/int)
  if (errno == ERANGE || end != token.c_str() + token.size() ||
      value > kMaxPlausibleTopologyValue) {
    return false;
  }
  *out = static_cast<uint32_t>(value);
  return true;
}
}  // namespace

const char* SysDevicesSystemRoot() {
  return g_sys_devices_system_root_override ? g_sys_devices_system_root_override
                                            : "/sys/devices/system";
}

void SetSysDevicesSystemRootForTesting(const char* path) {
  g_sys_devices_system_root_override = path;
}

std::vector<uint32_t> AMDSmiSystem::get_cpu_sockets_from_numa_node(int32_t numa_node) {
  std::vector<uint32_t> sockets;
  if (numa_node < 0) {
    sockets.push_back(std::numeric_limits<int32_t>::max());
    return sockets;
  }
  std::string root = SysDevicesSystemRoot();
  std::ifstream node_info(root + "/node/node" + std::to_string(numa_node) + "/cpulist");
  std::string info;

  if (node_info.is_open()) {
    std::getline(node_info, info);
    // cpulist is a comma-separated list of indices and/or "first-last" ranges
    // (e.g. "0-31,64-95"), not a flat whitespace-separated list of indices.
    std::istringstream list(info);
    std::string range;
    while (std::getline(list, range, ',')) {
      size_t dash = range.find('-');
      std::string first_token = dash == std::string::npos ? range : range.substr(0, dash);
      std::string last_token = dash == std::string::npos ? range : range.substr(dash + 1);
      uint32_t first = 0;
      uint32_t last = 0;
      if (!ParsePlausibleUint32(first_token, &first) || !ParsePlausibleUint32(last_token, &last) ||
          last < first) {
        continue;  // malformed or out-of-range token; skip rather than mis-resolve or hang
      }
      for (uint32_t index = first; index <= last; ++index) {
        std::ifstream cpu_info(root + "/cpu/cpu" + std::to_string(index) +
                               "/topology/physical_package_id");
        if (cpu_info.is_open()) {
          std::string socket_str;
          std::getline(cpu_info, socket_str);
          uint32_t socket = 0;
          if (ParsePlausibleUint32(socket_str, &socket)) {
            sockets.push_back(socket);
          }
        }
      }
    }
  }

  // Discarding duplicate socket entries
  std::sort(sockets.begin(), sockets.end());
  sockets.erase(std::unique(sockets.begin(), sockets.end()), sockets.end());

  return sockets;
}

// flags == 0 skips all discovery below and returns SUCCESS -- GpuUnit tests
// (ras_features_test.cc) rely on this fall-through to init with no hardware.
amdsmi_status_t AMDSmiSystem::init(uint64_t flags) {
  init_flag_ = flags;
  auto amd_smi_status = AMDSMI_STATUS_SUCCESS;

  // populate GPU sockets and processors
  if (flags & AMDSMI_INIT_AMD_GPUS) {
    amd_smi_status = populate_amd_gpu_devices();
  }
#ifdef ENABLE_ESMI_LIB
  // populate CPU sockets and processors
  if ((amd_smi_status == AMDSMI_STATUS_SUCCESS) && (flags & AMDSMI_INIT_AMD_CPUS)) {
    amd_smi_status = populate_amd_cpus();
  }
#endif
  if ((amd_smi_status == AMDSMI_STATUS_SUCCESS) && (flags & AMDSMI_INIT_AMD_NICS)) {
    amd_smi_status = populate_amd_ainic_devices();
    // GPUs and CPUs stay usable without NICs; a NIC-only init has nothing else to offer.
    const auto has_other_processors =
        ((flags & (AMDSMI_INIT_AMD_GPUS | AMDSMI_INIT_AMD_CPUS)) != 0);
    if ((amd_smi_status != AMDSMI_STATUS_SUCCESS) && has_other_processors) {
      std::ostringstream ss;
      ss << __func__ << ": NIC discovery failed with amdsmi_status=" << amd_smi_status
         << "; continuing without NICs";
      LOG_WARN(ss);
      amd_smi_status = AMDSMI_STATUS_SUCCESS;
    }
  }
  if (amd_smi_status != AMDSMI_STATUS_SUCCESS) {
    // A failed init is never shut down, so release what the steps before the failure built. A
    // retry then starts from nothing.
    cleanup();
  }
  return amd_smi_status;
}

#ifdef ENABLE_ESMI_LIB
amdsmi_status_t AMDSmiSystem::populate_amd_cpus() {
  uint32_t sockets, cpus, threads;
  amdsmi_status_t amd_smi_status;

  /* esmi is for AMD cpus, if its not AMD CPU, we are not going to initialise esmi */
  esmi_status_t esmi_status = esmi_init();
  if (esmi_status != ESMI_SUCCESS) {
    // CPU monitoring via ESMI is unavailable: non-AMD CPU, missing/unsupported
    // energy or HSMP driver, or the CPU/SMU is in a bad state (busy, timeout,
    // prerequisite not satisfied, etc.). This must NOT be fatal to amdsmi_init()
    // - GPU and NIC functionality must remain usable. Skip CPU population and
    // continue, mirroring the non-fatal BRCM/AI NIC discovery paths.
    std::cerr << "\tESMI not initialized; skipping CPU discovery "
              << "(load amd_hsmp with HSMP enabled in BIOS for AMD CPU support)." << std::endl;
    return AMDSMI_STATUS_SUCCESS;
  }

  amd_smi_status = get_nr_cpu_sockets(&sockets);
  if (amd_smi_status != AMDSMI_STATUS_SUCCESS) return AMDSMI_STATUS_SUCCESS;
  amd_smi_status = get_nr_cpu_cores(&cpus);
  if (amd_smi_status != AMDSMI_STATUS_SUCCESS) return AMDSMI_STATUS_SUCCESS;
  amd_smi_status = get_nr_threads_per_core(&threads);
  if (amd_smi_status != AMDSMI_STATUS_SUCCESS) return AMDSMI_STATUS_SUCCESS;

  // Guard against a misbehaving driver reporting zero topology counts, which
  // would otherwise cause a divide-by-zero below. CPU monitoring is simply
  // skipped (non-fatal) rather than crashing amdsmi_init().
  if (sockets == 0 || threads == 0) {
    return AMDSMI_STATUS_SUCCESS;
  }

  for (uint32_t i = 0; i < sockets; i++) {
    std::string cpu_socket_id = std::to_string(i);
    // Multiple cores may share the same socket
    AMDSmiSocket* socket = nullptr;
    for (uint32_t j = 0; j < sockets_.size(); j++) {
      if (sockets_[j]->get_socket_id() == cpu_socket_id) {
        socket = sockets_[j];
        break;
      }
    }
    if (socket == nullptr) {
      socket = new AMDSmiSocket(cpu_socket_id);
      sockets_.push_back(socket);
    }
    AMDSmiProcessor* cpusocket = new AMDSmiProcessor(AMDSMI_PROCESSOR_TYPE_AMD_CPU, i);
    socket->add_processor(cpusocket);
    processors_.insert(cpusocket);

    for (uint32_t k = 0; k < (cpus / threads) / sockets; k++) {
      AMDSmiProcessor* core = new AMDSmiProcessor(AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE, k);
      socket->add_processor(core);
      processors_.insert(core);
    }
  }

  return AMDSMI_STATUS_SUCCESS;
}
#endif

amdsmi_status_t AMDSmiSystem::populate_amd_gpu_devices() {
#ifdef ENABLE_WSL_BACKEND
  // WSL path: TryPopulate handles /dev/dxg detection, librocdxg loading, and
  // device enumeration. Returns NOT_SUPPORTED when not on WSL.
  amdsmi_status_t wsl_status = WSLGPUBackend::TryPopulate(sockets_, processors_);
  if (wsl_status == AMDSMI_STATUS_DRIVER_NOT_LOADED) {
    std::ostringstream ss;
    ss << __func__ << ": WSL detected (/dev/dxg) but librocdxg.so.1 failed to load";
    LOG_INFO(ss);
  }
  if (wsl_status != AMDSMI_STATUS_NOT_SUPPORTED) return wsl_status;
  // Fall through to native Linux path if not on WSL.
#endif
  // Native Linux path: use rsmi + libdrm.
  AMDSmiSystem::cleanup();
  rsmi_driver_state_t state;
  uint64_t rsmi_flags = (init_flag_ & AMD_SMI_INIT_FLAG_RESRV_TEST1)
                            ? static_cast<uint64_t>(RSMI_INIT_FLAG_RESRV_TEST1)
                            : 0ULL;
  rsmi_status_t ret = rsmi_init(rsmi_flags);
  if (ret != RSMI_STATUS_SUCCESS) {
    if (rsmi_driver_status(&state) == RSMI_STATUS_SUCCESS &&
        state != RSMI_DRIVER_MODULE_STATE_LIVE) {
      return AMDSMI_STATUS_DRIVER_NOT_LOADED;
    }
    return amd::smi::rsmi_to_amdsmi_status(ret);
  }

  // The init of libdrm depends on rsmi_init
  // libdrm is optional, ignore the error even if init fail.
  amdsmi_status_t amd_smi_status = drm_.init();

  uint32_t device_count = 0;
  ret = rsmi_num_monitor_devices(&device_count);
  if (ret != RSMI_STATUS_SUCCESS) {
    return amd::smi::rsmi_to_amdsmi_status(ret);
  }

  for (uint32_t i = 0; i < device_count; i++) {
    std::string socket_id;
    amd_smi_status = get_gpu_socket_id(i, socket_id);
    if (amd_smi_status != AMDSMI_STATUS_SUCCESS) {
      return amd_smi_status;
    }

    AMDSmiSocket* socket = nullptr;
    for (unsigned int j = 0; j < sockets_.size(); j++) {
      if (sockets_[j]->get_socket_id() == socket_id) {
        socket = sockets_[j];
        break;
      }
    }
    if (socket == nullptr) {
      socket = new AMDSmiSocket(socket_id);
      sockets_.push_back(socket);
    }

    AMDSmiProcessor* device = new AMDSmiGPUDevice(i, drm_);
    socket->add_processor(device);
    processors_.insert(device);
  }
  return AMDSMI_STATUS_SUCCESS;
}

static const nic_info_getters_t kRealNicInfoGetters = {
    smi_get_nic_bus_info,
    smi_get_nic_driver_info,
    smi_get_nic_asic_info,
    smi_get_nic_numa_info,
    smi_get_nic_port_info,
    smi_get_nic_rdma_dev_info_without_mtu,
    smi_get_nic_kind,
    smi_get_nic_capability,
    smi_get_nic_rdma_mtu,
    smi_nic_create_context,
    smi_get_nic_rdma_port_statistics_count_by_index,
    smi_get_nic_rdma_port_statistics_list_by_index,
};

// Rebound only by nic_set_info_getters_for_testing(); production never writes it.
static const nic_info_getters_t* g_nic_info_getters = &kRealNicInfoGetters;

// See amd_smi/impl/amd_smi_nic_testing.h for the contract.
void nic_set_info_getters_for_testing(const nic_info_getters_t* getters) {
  g_nic_info_getters = getters ? getters : &kRealNicInfoGetters;
}

const nic_info_getters_t& nic_production_info_getters_for_testing() { return kRealNicInfoGetters; }

smi_nic_status_t fill_ainic_rdma_mtu(smi_nic_ctx_t ctx, uint64_t bdf_int,
                                     amdsmi_nic_rdma_devices_info_t& rdma_dev) {
  static_assert(sizeof(smi_nic_rdma_devices_info_t) == sizeof(rdma_dev));
  return g_nic_info_getters->rdma_mtu(ctx, bdf_int,
                                      reinterpret_cast<smi_nic_rdma_devices_info_t*>(&rdma_dev));
}

// RDMA device info is optional for an AI-NIC; a missing RDMA/ionic driver or an
// empty result must not abort discovery of the rest of the NIC. Only meaningful
// for a status the caller has already found to be non-SUCCESS.
// The NIC getters write an smi_nic_* struct through a pointer to its amdsmi_nic_* mirror, so every
// member keeps its offset and size in both. A reorder or a resized member fails the build here
// instead of leaving a port that reports another member's bytes.
#define AMDSMI_NIC_MIRRORED_MEMBER(smi_type, amdsmi_type, member)                \
  static_assert((offsetof(smi_type, member) == offsetof(amdsmi_type, member)) && \
                    (sizeof(smi_type::member) == sizeof(amdsmi_type::member)),   \
                #smi_type "::" #member " does not mirror " #amdsmi_type "::" #member)

AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_bus_info_t, amdsmi_nic_bus_info_t, bdf);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_bus_info_t, amdsmi_nic_bus_info_t, max_pcie_width);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_bus_info_t, amdsmi_nic_bus_info_t, max_pcie_speed);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_bus_info_t, amdsmi_nic_bus_info_t, pcie_interface_version);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_bus_info_t, amdsmi_nic_bus_info_t, slot_type);

AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_driver_info_t, amdsmi_nic_driver_info_t, name);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_driver_info_t, amdsmi_nic_driver_info_t, version);

AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, vendor_id);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, subvendor_id);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, device_id);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, subsystem_id);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, revision);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, permanent_address);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, product_name);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, part_number);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, serial_number);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_asic_info_t, amdsmi_nic_asic_info_t, vendor_name);

AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_numa_info_t, amdsmi_nic_numa_info_t, node);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_numa_info_t, amdsmi_nic_numa_info_t, affinity);

AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, bdf);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, port_num);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, type);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, flavour);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, netdev);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, ifindex);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, mac_address);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, carrier);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, mtu);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, link_state);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, link_speed);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, active_fec);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, autoneg);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, pause_autoneg);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, pause_rx);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_t, amdsmi_nic_port_t, pause_tx);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_info_t, amdsmi_nic_port_info_t, num_ports);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_port_info_t, amdsmi_nic_port_info_t, ports);

AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_port_info_t, amdsmi_nic_rdma_port_info_t, netdev);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_port_info_t, amdsmi_nic_rdma_port_info_t, state);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_port_info_t, amdsmi_nic_rdma_port_info_t, rdma_port);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_port_info_t, amdsmi_nic_rdma_port_info_t, max_mtu);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_port_info_t, amdsmi_nic_rdma_port_info_t, active_mtu);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_dev_info_t, amdsmi_nic_rdma_dev_info_t, rdma_dev);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_dev_info_t, amdsmi_nic_rdma_dev_info_t, node_guid);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_dev_info_t, amdsmi_nic_rdma_dev_info_t, node_type);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_dev_info_t, amdsmi_nic_rdma_dev_info_t, sys_image_guid);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_dev_info_t, amdsmi_nic_rdma_dev_info_t, fw_ver);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_dev_info_t, amdsmi_nic_rdma_dev_info_t, num_rdma_ports);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_dev_info_t, amdsmi_nic_rdma_dev_info_t, rdma_port_info);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_devices_info_t, amdsmi_nic_rdma_devices_info_t,
                           num_rdma_dev);
AMDSMI_NIC_MIRRORED_MEMBER(smi_nic_rdma_devices_info_t, amdsmi_nic_rdma_devices_info_t,
                           rdma_dev_info);

#undef AMDSMI_NIC_MIRRORED_MEMBER

static bool is_nic_rdma_failure_fatal(smi_nic_status_t status) {
  return (status != SMI_NIC_STATUS_NO_DATA) && (status != SMI_NIC_STATUS_DRIVER_NOT_LOADED);
}

amdsmi_status_t populate_amd_ainic_device(const smi_nic_ctx_t& ctx, uint64_t bdf_int,
                                          AMDSmiAINICDevice::AINICInfo& ai_nic_info) {
  // Each getter writes an smi_nic_* struct through a pointer to its amdsmi_nic_* mirror; the
  // member-by-member layout checks are above, and the sizes are checked here.
  static_assert(sizeof(smi_nic_bus_info_t) == sizeof(ai_nic_info.bus));
  smi_nic_status_t status = g_nic_info_getters->bus(
      ctx, bdf_int, reinterpret_cast<smi_nic_bus_info_t*>(&ai_nic_info.bus));
  CHK_AMDNIC_RET(status);

  static_assert(sizeof(smi_nic_driver_info_t) == sizeof(ai_nic_info.driver));
  status = g_nic_info_getters->driver(
      ctx, bdf_int, reinterpret_cast<smi_nic_driver_info_t*>(&ai_nic_info.driver));
  // A fwctl-only NIC has no host netdev to query for driver name/version; that is
  // not a failure. Keep the device with empty driver info.
  if (status != SMI_NIC_STATUS_NO_DATA) {
    CHK_AMDNIC_RET(status);
  }

  static_assert(sizeof(smi_nic_asic_info_t) == sizeof(ai_nic_info.asic));
  status = g_nic_info_getters->asic(ctx, bdf_int,
                                    reinterpret_cast<smi_nic_asic_info_t*>(&ai_nic_info.asic));
  CHK_AMDNIC_RET(status);

  // Type and capability are cosmetic next to the identity read above: a failure leaves them at
  // UNKNOWN and no capability instead of dropping a NIC every other getter could read.
  ai_nic_info.type = 0;
  ai_nic_info.capability = 0;
  const auto kind_status = g_nic_info_getters->kind(ctx, bdf_int, &ai_nic_info.type);
  const auto capability_status =
      g_nic_info_getters->capability(ctx, bdf_int, &ai_nic_info.capability);
  if ((kind_status != SMI_NIC_STATUS_SUCCESS) || (capability_status != SMI_NIC_STATUS_SUCCESS)) {
    std::ostringstream ss;
    ss << __func__ << ": NIC kind/capability unavailable for BDF=0x" << std::hex << bdf_int
       << std::dec << " kind status " << kind_status << " capability status " << capability_status;
    LOG_DEBUG(ss);
  }

  static_assert(sizeof(smi_nic_numa_info_t) == sizeof(ai_nic_info.numa));
  status = g_nic_info_getters->numa(ctx, bdf_int,
                                    reinterpret_cast<smi_nic_numa_info_t*>(&ai_nic_info.numa));
  CHK_AMDNIC_RET(status);

  static_assert(sizeof(smi_nic_port_info_t) == sizeof(ai_nic_info.port));
  status = g_nic_info_getters->port(ctx, bdf_int,
                                    reinterpret_cast<smi_nic_port_info_t*>(&ai_nic_info.port));
  // A fwctl-only NIC has no host netdev/port to report link state for; that is
  // not a failure. Keep the device with empty port info.
  if (status != SMI_NIC_STATUS_NO_DATA) {
    CHK_AMDNIC_RET(status);
  }

  static_assert(sizeof(smi_nic_rdma_devices_info_t) == sizeof(ai_nic_info.rdma_dev));
  status = g_nic_info_getters->rdma(
      ctx, bdf_int, reinterpret_cast<smi_nic_rdma_devices_info_t*>(&ai_nic_info.rdma_dev));
  if (status != SMI_NIC_STATUS_SUCCESS) {
    if (is_nic_rdma_failure_fatal(status)) {
      CHK_AMDNIC_RET(status);
    }
    // The zeroed-struct contract published by amdsmi_get_nic_rdma_dev_info() is
    // guaranteed here, not borrowed from the getter.
    ai_nic_info.rdma_dev = {};
    std::ostringstream ss;
    ss << __func__ << ": RDMA info unavailable for BDF=0x" << std::hex << bdf_int << std::dec
       << " smi_nic_status_t: " << status << ":" << nic_status_str(status)
       << " - keeping the NIC with an empty rdma_dev";
    // LOG_INFO, not LOG_DEBUG: the logger only reaches debug level once
    // RocmSMI::Initialize() runs, which an NIC-only amdsmi_init never does.
    LOG_INFO(ss);
  }

  return AMDSMI_STATUS_SUCCESS;
}

// Call only from a catch handler: it rethrows the exception being handled to name it in the log.
static amdsmi_status_t report_ainic_read_exception(const char* func, uint64_t bdf) {
  std::ostringstream ss;
  ss << func << ": BDF=0x" << std::hex << bdf << std::dec << " threw: ";
  try {
    throw;
  } catch (const std::exception& e) {
    ss << e.what();
  } catch (...) {
    ss << "unknown exception";
  }
  LOG_ERROR(ss);
  return AMDSMI_STATUS_INTERNAL_EXCEPTION;
}

// A read made on every call must not let an exception from the NIC library escape through the
// C API. Both reads cast to the mirrored structs checked by AMDSMI_NIC_MIRRORED_MEMBER above.
amdsmi_status_t AMDSmiSystem::read_ainic_port_info(uint64_t bdf,
                                                   amdsmi_nic_port_info_t* info) const {
  try {
    const smi_nic_status_t status =
        g_nic_info_getters->port(ainic_ctx_, bdf, reinterpret_cast<smi_nic_port_info_t*>(info));
    if (status == SMI_NIC_STATUS_NO_DATA) {
      // A fwctl-only NIC has no port; discovery keeps it with an empty port info.
      *info = {};
      return AMDSMI_STATUS_SUCCESS;
    }
    if (status == SMI_NIC_STATUS_DRIVER_NOT_LOADED) {
      // Every port lost its driver since discovery. The library still filled each port, keeping
      // its identity and reading its state as N/A, as for one unbound port among bound ones.
      return AMDSMI_STATUS_SUCCESS;
    }
    return ainic_to_amdsmi_status(status);
  } catch (...) {
    return report_ainic_read_exception(__func__, bdf);
  }
}

amdsmi_status_t AMDSmiSystem::read_ainic_rdma_dev_info(uint64_t bdf,
                                                       amdsmi_nic_rdma_devices_info_t* info) const {
  try {
    const smi_nic_status_t status = g_nic_info_getters->rdma(
        ainic_ctx_, bdf, reinterpret_cast<smi_nic_rdma_devices_info_t*>(info));
    if (status != SMI_NIC_STATUS_SUCCESS && !is_nic_rdma_failure_fatal(status)) {
      // As at discovery and per amdsmi.h, no RDMA device or driver is AMDSMI_STATUS_SUCCESS
      // with a zeroed struct. memset, not `*info = {}`: unoptimized Clang builds would put a
      // 558 KiB temporary of the struct on the stack.
      std::memset(info, 0, sizeof(*info));
      return AMDSMI_STATUS_SUCCESS;
    }
    return ainic_to_amdsmi_status(status);
  } catch (...) {
    return report_ainic_read_exception(__func__, bdf);
  }
}

amdsmi_status_t AMDSmiSystem::read_ainic_rdma_port_stats_count(uint64_t bdf,
                                                               uint32_t rdma_port_index,
                                                               uint32_t* count) const {
  try {
    return ainic_to_amdsmi_status(
        g_nic_info_getters->rdma_port_stats_count(ainic_ctx_, bdf, rdma_port_index, count));
  } catch (...) {
    return report_ainic_read_exception(__func__, bdf);
  }
}

amdsmi_status_t AMDSmiSystem::read_ainic_rdma_port_stats_list(uint64_t bdf,
                                                              uint32_t rdma_port_index,
                                                              smi_nic_stat_info_t* stats) const {
  try {
    return ainic_to_amdsmi_status(
        g_nic_info_getters->rdma_port_stats_list(ainic_ctx_, bdf, rdma_port_index, stats));
  } catch (...) {
    return report_ainic_read_exception(__func__, bdf);
  }
}

std::tuple<uint64_t, amdsmi_bdf_t> bdf_to_int(const std::string& bdf) {
  std::regex pattern(
      "([0-9a-fA-F]{1,12}):([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})\\.([0-9a-fA-F]{1,2})");
  std::smatch matches;
  amdsmi_bdf_t bdf_info = {};
  if (std::regex_search(bdf, matches, pattern)) {
    bdf_info.domain_number = std::stoul(matches[1], nullptr, 16) & 0xffffffffffff;
    bdf_info.bus_number = std::stoul(matches[2], nullptr, 16) & 0xff;
    bdf_info.device_number = std::stoul(matches[3], nullptr, 16) & 0x1f;
    bdf_info.function_number = std::stoul(matches[4], nullptr, 16) & 0x7;
    return {(static_cast<uint64_t>(bdf_info.domain_number) << 16) |
                (static_cast<uint64_t>(bdf_info.bus_number) << 8) |
                (static_cast<uint64_t>(bdf_info.device_number) << 3) |
                (static_cast<uint64_t>(bdf_info.function_number) << 0),
            bdf_info};
  }
  return {0, bdf_info};
}

/**
 * Routes the NIC library's debug lines into the RSMI_LOGGING log. A NIC-only
 * init never runs RocmSMI::Initialize(), which is what lifts the logger to debug
 * level, so do that here when logging is on.
 */
static void install_nic_debug_log() {
  auto* logger = ROCmLogging::Logger::getInstance();
  if (!logger->isLoggerEnabled()) {
    return;
  }
  logger->enableAllLogLevels();
  amd::smi::nic::log::set_sink([](const std::string& msg) {
    std::ostringstream ss;
    ss << msg;
    LOG_DEBUG(ss);
  });
}

amdsmi_status_t AMDSmiSystem::populate_amd_ainic_devices() {
  install_nic_debug_log();
  smi_nic_status_t status = SMI_NIC_STATUS_SUCCESS;
  {
    // amdsmi_init must not fork per RDMA port; the MTU is probed when something first reads it.
    const auto deferral = ScopedRdmaMtuDeferral_t{};
    status = g_nic_info_getters->create_context(&ainic_ctx_);
  }
  CHK_AMDNIC_RET(status);

  smi_nic_discovery_t discovery = {};
  status = smi_discover_nics(ainic_ctx_, &discovery);
  if (status == SMI_NIC_STATUS_NO_DATA) {
    // No AMD NIC devices present (e.g. CI without NIC hardware) - not fatal
    return AMDSMI_STATUS_SUCCESS;
  }
  CHK_AMDNIC_RET(status);

  for (uint32_t nic_idx = 0; nic_idx < discovery.count; ++nic_idx) {
    const char* bdf_str = discovery.devices[nic_idx].bdf;
    [[maybe_unused]] auto [bdfid, bdf_info] = bdf_to_int(bdf_str);
    AMDSmiAINICDevice::AINICInfo ai_nic_info = {};
    amdsmi_status_t status = AMDSMI_STATUS_SUCCESS;
    // Discovery runs inside amdsmi_init(), so an exception from the NIC library must not escape
    // through the C API here either; the NIC is skipped like one whose getter fails.
    try {
      status = populate_amd_ainic_device(ainic_ctx_, bdfid, ai_nic_info);
    } catch (...) {
      status = report_ainic_read_exception(__func__, bdfid);
    }
    if (status != AMDSMI_STATUS_SUCCESS) {
      // Skip a NIC that fails to populate so one bad device can't abort
      // discovery for the rest. populate_amd_ainic_device() logs via CHK_AMDNIC_RET,
      // and report_ainic_read_exception() logs an exception.
      std::ostringstream ss;
      ss << __func__ << ": Skipping AI-NIC discovery entry " << nic_idx
         << " BDF=" << (bdf_str ? bdf_str : "(null)") << " amdsmi_status=" << status;
      LOG_INFO(ss);
      continue;
    }

    auto [domain, bus, device_id, function] = parse_bdfid(bdfid);

    // The BD part of the BDF is used as the socket id as it
    // represents a physical device.
    std::stringstream ss;
    ss << std::setfill('0') << std::uppercase << std::hex << std::setw(4) << domain << ":"
       << std::setw(2) << bus << ":" << std::setw(2) << device_id;
    std::string socket_id = ss.str();

    // Multiple devices may share the same socket
    AMDSmiSocket* socket = nullptr;
    for (unsigned int j = 0; j < sockets_.size(); j++) {
      if (sockets_[j]->get_socket_id() == socket_id) {
        socket = sockets_[j];
        break;
      }
    }
    if (socket == nullptr) {
      socket = new AMDSmiSocket(socket_id);
      sockets_.push_back(socket);
    }

    auto device = std::make_unique<AMDSmiAINICDevice>(ai_nic_info);
    socket->add_processor(device.get());
    ainic_processors_.insert(device.get());
    device.release();
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t AMDSmiSystem::get_gpu_socket_id(uint32_t index, std::string& socket_id) {
  uint64_t bdfid = 0;
  rsmi_status_t ret = rsmi_dev_pci_id_get(index, &bdfid);
  if (ret != RSMI_STATUS_SUCCESS) {
    return amd::smi::rsmi_to_amdsmi_status(ret);
  }

  /**
   *  | Name         | Field   | KFD property       KFD -> PCIe ID (uint64_t)
   *  -------------- | ------- | ---------------- | ---------------------------- |
   *  | Domain       | [63:32] | "domain"         | (DOMAIN & 0xFFFFFFFF) << 32  |
   *  | Partition id | [31:28] | "location id"    | (LOCATION & 0xF0000000)      |
   *  | Reserved     | [27:16] | "location id"    | N/A                          |
   *  | Bus          | [15: 8] | "location id"    | (LOCATION & 0xFF00)          |
   *  | Device       | [ 7: 3] | "location id"    | (LOCATION & 0xF8)            |
   *  | Function     | [ 2: 0] | "location id"    | (LOCATION & 0x7)             |
   */

  auto [domain, bus, device_id, function] = parse_bdfid(bdfid);

  // The BD part of the BDF is used as the socket id as it
  // represents a physical device.
  std::stringstream ss;
  ss << std::setfill('0') << std::uppercase << std::hex << std::setw(4) << domain << ":"
     << std::setw(2) << bus << ":" << std::setw(2) << device_id;
  socket_id = ss.str();
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t AMDSmiSystem::cleanup() {
  // A GPU shutdown failure is reported after the NIC branch has run, so it cannot leave the NIC
  // context and the debug-log sink behind.
  amdsmi_status_t status = AMDSMI_STATUS_SUCCESS;
#ifdef ENABLE_ESMI_LIB
  if (init_flag_ & AMDSMI_INIT_AMD_CPUS) {
    for (uint32_t i = 0; i < sockets_.size(); i++) {
      delete sockets_[i];
    }
    processors_.clear();
    sockets_.clear();
    esmi_exit();
  }
#endif
  if (init_flag_ & AMDSMI_INIT_AMD_GPUS) {
    // we do not need to delete the processors, deleting sockets takes care of this
    if (!processors_.empty()) {
      processors_.clear();
    }
    for (uint32_t i = 0; i < sockets_.size(); i++) {
      delete sockets_[i];
    }
    if (!sockets_.empty()) {
      sockets_.clear();
    }
    drm_.cleanup();
#ifdef ENABLE_WSL_BACKEND
    bool used_wsl = WSLGPUBackend::IsActive();
    amdsmi_status_t wsl_ret = WSLGPUBackend::Shutdown();
    if (wsl_ret != AMDSMI_STATUS_SUCCESS) {
      status = wsl_ret;
    }
    if (!used_wsl) {
#endif
      rsmi_status_t ret = rsmi_shut_down();
      if ((ret != RSMI_STATUS_SUCCESS) && (status == AMDSMI_STATUS_SUCCESS)) {
        status = amd::smi::rsmi_to_amdsmi_status(ret);
      }
#ifdef ENABLE_WSL_BACKEND
    }
#endif
  }
  if (init_flag_ & AMDSMI_INIT_AMD_NICS) {
    smi_nic_destroy_context(ainic_ctx_);
    ainic_ctx_ = nullptr;
    amd::smi::nic::log::set_sink(nullptr);
    // The sockets own the devices. The GPU and CPU branches above already emptied sockets_, so
    // this frees them only for a NIC-only init; either way the set's pointers are now dangling.
    ainic_processors_.clear();
    for (uint32_t i = 0; i < sockets_.size(); i++) {
      delete sockets_[i];
    }
    sockets_.clear();
  }
  return status;
}

amdsmi_status_t AMDSmiSystem::handle_to_socket(amdsmi_socket_handle socket_handle,
                                               AMDSmiSocket** socket) {
  if (socket_handle == nullptr || socket == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  *socket = static_cast<AMDSmiSocket*>(socket_handle);

  // double check handlers is here
  if (std::find(sockets_.begin(), sockets_.end(), *socket) != sockets_.end()) {
    return AMDSMI_STATUS_SUCCESS;
  }
  return AMDSMI_STATUS_INVAL;
}

amdsmi_status_t AMDSmiSystem::handle_to_processor(amdsmi_processor_handle processor_handle,
                                                  AMDSmiProcessor** processor) {
  if (processor_handle == nullptr || processor == nullptr) {
    return AMDSMI_STATUS_INVAL;
  }
  *processor = static_cast<AMDSmiProcessor*>(processor_handle);

  // double check handlers is here
  if (std::find(processors_.begin(), processors_.end(), *processor) != processors_.end()) {
    return AMDSMI_STATUS_SUCCESS;
  }
  if (std::find(ainic_processors_.begin(), ainic_processors_.end(), *processor) !=
      ainic_processors_.end()) {
    return AMDSMI_STATUS_SUCCESS;
  }
  return AMDSMI_STATUS_NOT_FOUND;
}

// See amd_smi_system.h; only testing::ScopedProcessorRegistration may call
// register/unregister_processor_for_testing.
std::set<AMDSmiProcessor*>& AMDSmiSystem::set_for_type_for_testing(amdsmi_processor_type_t type) {
  switch (type) {
    case AMDSMI_PROCESSOR_TYPE_BRCM_NIC:
    case AMDSMI_PROCESSOR_TYPE_BRCM_SWITCH:
    case AMDSMI_PROCESSOR_TYPE_AMD_NIC:
      return ainic_processors_;
    case AMDSMI_PROCESSOR_TYPE_AMD_GPU:
    case AMDSMI_PROCESSOR_TYPE_AMD_CPU:
    case AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE:
    default:
      return processors_;
  }
}

void AMDSmiSystem::register_processor_for_testing(AMDSmiProcessor* processor) {
  set_for_type_for_testing(processor->get_processor_type()).insert(processor);
}

void AMDSmiSystem::unregister_processor_for_testing(AMDSmiProcessor* processor) {
  set_for_type_for_testing(processor->get_processor_type()).erase(processor);
}

amdsmi_status_t AMDSmiSystem::gpu_index_to_handle(uint32_t gpu_index,
                                                  amdsmi_processor_handle* processor_handle) {
  if (processor_handle == nullptr) return AMDSMI_STATUS_INVAL;

  auto iter = processors_.begin();
  for (; iter != processors_.end(); iter++) {
    auto cur_device = (*iter);
    if (cur_device->get_processor_type() != AMDSMI_PROCESSOR_TYPE_AMD_GPU) continue;
    amd::smi::AMDSmiGPUDevice* gpu_device = static_cast<amd::smi::AMDSmiGPUDevice*>(cur_device);
    uint32_t cur_gpu_index = gpu_device->get_gpu_id();
    if (gpu_index == cur_gpu_index) {
      *processor_handle = cur_device;
      return AMDSMI_STATUS_SUCCESS;
    }
  }
  return AMDSMI_STATUS_INVAL;
}

}  // namespace amd::smi
