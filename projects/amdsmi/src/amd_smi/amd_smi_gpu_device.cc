// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amd_smi/impl/amd_smi_gpu_device.h"

extern "C" {
#include "ualoe_lib/ualoe_lib.h"
}

#include <sys/types.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "amd_smi/impl/amd_smi_common.h"
#include "amd_smi/impl/amd_smi_fdinfo.h"
#include "amd_smi/impl/amd_smi_kfd_process_list.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "amd_smi/impl/amd_smi_utils.h"
#include "amd_smi/impl/fdinfo.h"
#include "rocm_smi/rocm_smi_kfd.h"
#include "rocm_smi/rocm_smi_logger.h"
#include "rocm_smi/rocm_smi_utils.h"

namespace amd::smi {

AMDSmiGPUDevice::AMDSmiGPUDevice(uint32_t gpu_id, std::string path, amdsmi_bdf_t bdf,
                                 AMDSmiDrm& drm)
    : AMDSmiProcessor(AMDSMI_PROCESSOR_TYPE_AMD_GPU),
      gpu_id_(gpu_id),
      path_(path),
      bdf_(bdf),
      drm_(drm) {
  populate_ifoe_fabric_bdf_list();
}

AMDSmiGPUDevice::AMDSmiGPUDevice(uint32_t gpu_id, AMDSmiDrm& drm)
    : AMDSmiProcessor(AMDSMI_PROCESSOR_TYPE_AMD_GPU), gpu_id_(gpu_id), drm_(drm) {
  if (check_if_drm_is_supported()) this->get_drm_data();

  populate_ifoe_fabric_bdf_list();
}

// Opens the IFoE/UALoE genl session; deferred (see get_ualoe_handle).
void AMDSmiGPUDevice::open_ualoe_session() {
  if (has_ifoe_related_bdf() && device_has_ualink()) {
    auto ifoe_bdf_str = get_ifoe_bdf_string();
    if (auto open_errno = ualoe_open(ifoe_bdf_str.c_str(), &ualoe_handle_); open_errno != 0) {
      ualoe_handle_ = (-1);
      ualoe_status_ = ualoe_open_error_to_status(open_errno);
      std::ostringstream outstream;
      outstream << __PRETTY_FUNCTION__ << " | ualoe_open(" << ifoe_bdf_str
                << ") failed: " << std::strerror(open_errno) << " (errno " << open_errno
                << ") | UALoE fabric telemetry unavailable | returning "
                << smi_amdgpu_get_status_string(ualoe_status_, false);
      LOG_INFO(outstream);
    } else {
      ualoe_status_ = AMDSMI_STATUS_SUCCESS;
    }
  }
}

ualoe_handle_t AMDSmiGPUDevice::get_ualoe_handle() {
  std::call_once(ualoe_open_once_, [this]() { open_ualoe_session(); });
  return ualoe_handle_;
}

amdsmi_status_t AMDSmiGPUDevice::get_ualoe_status() {
  static_cast<void>(get_ualoe_handle());
  return ualoe_status_;
}

// Only a permission denial is reported as such; any other failure (no IFoE
// device node, no generic-netlink family, ...) means the fabric is unavailable.
amdsmi_status_t AMDSmiGPUDevice::ualoe_open_error_to_status(int open_errno) {
  return (open_errno == EACCES || open_errno == EPERM) ? AMDSMI_STATUS_NO_PERM
                                                       : AMDSMI_STATUS_NOT_SUPPORTED;
}

AMDSmiGPUDevice::~AMDSmiGPUDevice() {
  delete backend_;
  backend_ = nullptr;
  if (ualoe_handle_ != -1) {
    ualoe_close(ualoe_handle_);
    ualoe_handle_ = -1;
  }
}

uint32_t AMDSmiGPUDevice::get_gpu_id() const { return gpu_id_; }

uint32_t AMDSmiGPUDevice::get_card_id() {
  // Should never return not_supported, but just in case
  rsmi_status_t ret = rsmi_status_t::RSMI_STATUS_NOT_SUPPORTED;
  uint32_t gpu_index = this->get_gpu_id();
  rsmi_device_identifiers_t identifiers = rsmi_device_identifiers_t{};
  ret = rsmi_dev_device_identifiers_get(gpu_index, &identifiers);
  if (ret != rsmi_status_t::RSMI_STATUS_SUCCESS) {
    this->card_index_ = std::numeric_limits<uint32_t>::max();
  } else {
    this->card_index_ = identifiers.card_index;
  }

  return this->card_index_;
}

uint32_t AMDSmiGPUDevice::get_drm_render_minor() {
  // Should never return not_supported, but just in case
  rsmi_status_t ret = rsmi_status_t::RSMI_STATUS_NOT_SUPPORTED;
  uint32_t gpu_index = this->get_gpu_id();
  rsmi_device_identifiers_t identifiers = rsmi_device_identifiers_t{};
  ret = rsmi_dev_device_identifiers_get(gpu_index, &identifiers);
  if (ret != rsmi_status_t::RSMI_STATUS_SUCCESS) {
    this->drm_render_minor_ = std::numeric_limits<uint32_t>::max();
  } else {
    this->drm_render_minor_ = identifiers.drm_render_minor;
  }

  return this->drm_render_minor_;
}

uint64_t AMDSmiGPUDevice::get_kfd_gpu_id() {
  // Should never return not_supported, but just in case
  rsmi_status_t ret = rsmi_status_t::RSMI_STATUS_NOT_SUPPORTED;
  uint32_t gpu_index = this->get_gpu_id();
  rsmi_device_identifiers_t identifiers = rsmi_device_identifiers_t{};
  ret = rsmi_dev_device_identifiers_get(gpu_index, &identifiers);
  if (ret != rsmi_status_t::RSMI_STATUS_SUCCESS) {
    this->kfd_gpu_id_ = std::numeric_limits<uint64_t>::max();
  } else {
    this->kfd_gpu_id_ = identifiers.kfd_gpu_id;
  }

  return this->kfd_gpu_id_;
}

std::string& AMDSmiGPUDevice::get_gpu_path() { return path_; }
const std::string& AMDSmiGPUDevice::get_gpu_path() const { return path_; }

amdsmi_bdf_t AMDSmiGPUDevice::get_bdf() { return this->bdf_; }

uint32_t AMDSmiGPUDevice::get_vendor_id() { return vendor_id_; }

amdsmi_status_t AMDSmiGPUDevice::get_drm_data() {
  amdsmi_status_t ret;
  std::string path;
  amdsmi_bdf_t bdf;
  ret = drm_.get_drm_path_by_index(gpu_id_, &path);
  if (ret != AMDSMI_STATUS_SUCCESS) return AMDSMI_STATUS_NOT_SUPPORTED;
  ret = drm_.get_bdf_by_index(gpu_id_, &bdf);
  if (ret != AMDSMI_STATUS_SUCCESS) return AMDSMI_STATUS_NOT_SUPPORTED;

  bdf_ = bdf, path_ = path;
  vendor_id_ = drm_.get_vendor_id();
  populate_ifoe_fabric_bdf_list();

  return AMDSMI_STATUS_SUCCESS;
}

pthread_mutex_t* AMDSmiGPUDevice::get_mutex() { return amd::smi::GetMutex(gpu_id_); }

amdsmi_status_t AMDSmiGPUDevice::amdgpu_query_cpu_affinity(std::string& cpu_affinity) const {
  char bdf_str[20];
  snprintf(bdf_str, sizeof(bdf_str) - 1, "%04lx:%02x", bdf_.domain_number, bdf_.bus_number);
  std::stringstream domain_bus_sstream;
  domain_bus_sstream << "/sys/class/pci_bus/" << std::string(bdf_str);

  return drm_.amdgpu_query_cpu_affinity(domain_bus_sstream.str(), cpu_affinity);
}

namespace {
// This GPU's finished process list, reused for ComputeProcessCacheDuration().
struct ComputeProcessCache {
  std::mutex mtx;
  // All guarded by mtx.
  bool is_valid = false;
  std::chrono::steady_clock::time_point updated;
  uint32_t num_kfd_processes = 0;  // Sizes the next listing of KFD processes.
  GPUComputeProcessList_t list;
  bool was_vram_in_gtt_error_logged = false;  // So that it is logged once.
};

// Never destroyed: a thread can still be inside get_compute_process_list_impl()
// while the library's static destructors run at exit.
auto& compute_process_cache_map =
    *new std::unordered_map<uint32_t, std::unique_ptr<ComputeProcessCache>>();
std::mutex compute_process_list_mutex;
static const std::chrono::milliseconds kComputeProcessCacheDuration =
    std::chrono::milliseconds(read_env_ms("AMDSMI_PROCESS_INFO_CACHE_MS", 1));

// Set only by smi_amdgpu_set_process_list_cache_ms_for_testing(); negative when unset.
std::atomic<int64_t> g_process_list_cache_ms_override{-1};

std::chrono::milliseconds ComputeProcessCacheDuration() {
  const int64_t ms = g_process_list_cache_ms_override.load();
  return ms >= 0 ? std::chrono::milliseconds(ms) : kComputeProcessCacheDuration;
}

// The innermost SmiKfdListingScope of this thread, or nullptr.
thread_local SmiKfdListingScope* t_listing_scope = nullptr;

// Set only by smi_amdgpu_set_kfd_process_lister_for_testing().
std::atomic<SmiKfdProcessListerFn> g_kfd_process_lister_override{nullptr};

SmiKfdProcessListerFn KfdProcessLister() {
  const SmiKfdProcessListerFn lister = g_kfd_process_lister_override.load();
  return lister != nullptr ? lister : GetProcessInfo;
}

}  // namespace

amdsmi_status_t AMDSmiGPUDevice::get_compute_process_list_impl(
    GPUComputeProcessList_t& compute_process_list, ComputeProcessListType_t list_type) {
  compute_process_list.clear();
  if (list_type != ComputeProcessListType_t::kAllProcesses &&
      list_type != ComputeProcessListType_t::kAllProcessesOnDevice) {
    return AMDSMI_STATUS_SUCCESS;
  }
  ComputeProcessCache* cache_ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(compute_process_list_mutex);
    if (compute_process_cache_map.find(gpu_id_) == compute_process_cache_map.end()) {
      compute_process_cache_map[gpu_id_] = std::make_unique<ComputeProcessCache>();
    }
    cache_ptr = compute_process_cache_map[gpu_id_].get();
  }
  // Held through the refresh, so a call that waits here while another call
  // refreshes this GPU's list may get that list, if the refresh succeeds and
  // keeps it and it is still within the cache period, instead of reading it again.
  std::lock_guard<std::mutex> lock(cache_ptr->mtx);
  if (cache_ptr->is_valid &&
      std::chrono::steady_clock::now() - cache_ptr->updated <= ComputeProcessCacheDuration()) {
    compute_process_list = cache_ptr->list;
    return AMDSMI_STATUS_SUCCESS;
  }

  // List the KFD processes by PID only; each one's stats are read below, for
  // this GPU. A call over several GPUs shares one listing (SmiKfdListingScope).
  SmiKfdListingScope* const scope = SmiKfdListingScope::Current();
  // False where the list is built from the listing that another GPU of the
  // call made: as old as that read, it is not kept for the cache period.
  const bool is_listed_here = scope == nullptr || !scope->listing.has_value();
  std::vector<rsmi_process_info_t> listed;
  if (is_listed_here) {
    const amdsmi_status_t list_status =
        smi_amdgpu_list_kfd_processes(KfdProcessLister(), cache_ptr->num_kfd_processes, &listed);
    if (list_status != AMDSMI_STATUS_SUCCESS) {
      return list_status;
    }
    if (scope != nullptr) {
      scope->listing = std::move(listed);
    }
  }
  const std::vector<rsmi_process_info_t>& procs = (scope != nullptr) ? *scope->listing : listed;
  cache_ptr->num_kfd_processes = static_cast<uint32_t>(procs.size());
  // Without a KFD process there is nothing to place on this GPU, so an idle
  // poll reads no more than the listing.
  if (procs.empty()) {
    if (is_listed_here) {
      cache_ptr->list.clear();
      cache_ptr->updated = std::chrono::steady_clock::now();
      cache_ptr->is_valid = true;
    }
    return AMDSMI_STATUS_SUCCESS;
  }

  /**
   *  Check that you have devices that are able to be monitored, ie excluding CPUs
   */
  auto num_running_devices = uint32_t(0);
  auto list_device_allocation_size = uint32_t(0);
  const rsmi_status_t status_code = rsmi_num_monitor_devices(&num_running_devices);
  if ((status_code != rsmi_status_t::RSMI_STATUS_SUCCESS) || (num_running_devices <= 0)) {
    return rsmi_to_amdsmi_status(status_code);
  }

  /**
   * Populate process information for the given AMDSmiGPUDevice reference.
   * This function retrieves the process information given in rsmi_proc_info_t
   * and populates the amdsmi_proc_info_t structure.
   */
  // This device's KFD gpu id is stable for the whole process sweep, so resolve
  // it once and reuse it for every process instead of recomputing it per
  // process. It is forwarded to gpuvsmi_get_pid_info() so the per-process KFD
  // lookup can skip rebuilding the entire KFD topology just to translate the
  // BDF into this id.
  const uint64_t kfd_gpu_id = get_kfd_gpu_id();
  if (kfd_gpu_id == 0 || kfd_gpu_id == UINT64_MAX) {
    // Without a cached id every per-process lookup falls back to a full KFD
    // topology discovery (an expensive sysfs walk). Surface it once per device
    // per sweep so the slow path is observable rather than silently degrading.
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__
       << " | KFD gpu id unavailable for this device; per-process lookups will "
          "fall back to full KFD topology discovery.";
    LOG_WARN(ss);
  }
  bool is_kfd_vram_in_gtt = false;
  if (const int err = KfdVramIsInGtt(gpu_id_, &is_kfd_vram_in_gtt);
      err != 0 && !cache_ptr->was_vram_in_gtt_error_logged) {
    // Logged once per GPU, as lists are refreshed as often as callers ask.
    cache_ptr->was_vram_in_gtt_error_logged = true;
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | GPU " << gpu_id_
       << ": cannot tell whether KFD's VRAM is in GTT, so it counts as VRAM: "
       << std::strerror(err);
    LOG_ERROR(ss);
  }

  auto get_process_info = [&](const rsmi_process_info_t& rsmi_proc_info,
                              amdsmi_proc_info_t& amdsmi_proc_info) {
    // Pass this device's cached KFD gpu id (resolved once above) so the
    // per-process lookup need not rebuild the KFD topology to derive it.
    auto status_code =
        gpuvsmi_get_pid_info(get_bdf(), rsmi_proc_info.process_id, amdsmi_proc_info, kfd_gpu_id);
    // If we cannot get the info from sysfs, save the minimum info
    if (status_code != amdsmi_status_t::AMDSMI_STATUS_SUCCESS) {
      amdsmi_proc_info.pid = rsmi_proc_info.process_id;
    }
    // KFD counts the VRAM a process allocated, mapped or not; fdinfo the buffers
    // its DRM clients map (graphics too), by where they are now. Each can miss
    // some, so the size is the larger of the two: GTT's where amdgpu places
    // KFD's VRAM in GTT, VRAM's elsewhere. An unknown KFD size (all-ones) is
    // skipped.
    if (rsmi_proc_info.vram_usage != UINT64_MAX) {
      uint64_t& size = is_kfd_vram_in_gtt ? amdsmi_proc_info.memory_usage.gtt_mem
                                          : amdsmi_proc_info.memory_usage.vram_mem;
      size = std::max(size, rsmi_proc_info.vram_usage);
    }

    // Copy the kfd stats from rsmi_process_info_t to amdsmi_proc_info_t
    amdsmi_proc_info.cu_occupancy = rsmi_proc_info.cu_occupancy;
    amdsmi_proc_info.evicted_time = rsmi_proc_info.evicted_time;
    amdsmi_proc_info.sdma_usage = rsmi_proc_info.sdma_usage;

    // mem is the sum of memory_usage on every path, so its meaning does not
    // change with the sources the sizes came from. A sum that does not fit stops
    // one below all-ones, as rocm_smi caps KFD's sizes, rather than wrap.
    constexpr uint64_t kLargestSize = std::numeric_limits<uint64_t>::max() - 1;
    const auto& usage = amdsmi_proc_info.memory_usage;
    uint64_t mem = 0;
    for (const uint64_t size : {usage.vram_mem, usage.gtt_mem, usage.cpu_mem}) {
      mem = size > kLargestSize - mem ? kLargestSize : mem + size;
    }
    amdsmi_proc_info.mem = mem;

    return status_code;
  };

  // A process's fdinfo that cannot be read, other than because it exited or the
  // caller may not read it, would leave sizes and engine usage silently low, so it
  // fails the list.
  auto fdinfo_read_failed = [](amdsmi_status_t status) {
    return status != AMDSMI_STATUS_SUCCESS && status != AMDSMI_STATUS_NOT_FOUND &&
           status != AMDSMI_STATUS_NO_PERM;
  };

  // For a process whose GPUs KFD could not report: KFD makes its files for every
  // GPU, so only its DRM fdinfo places it. If that cannot be read either, the list
  // fails rather than drop a running process, unless the caller may not read its
  // GPUs, as a PID namespace's listing leaves such processes out.
  const std::string fdinfo_bdf = bdf_to_string();
  auto place_by_fdinfo = [&](uint32_t pid, rsmi_status_t gpus_status) {
    // Only a missing KFD directory means that it exited.
    if (!KfdProcessExists(pid)) {
      return AMDSMI_STATUS_SUCCESS;
    }
    const amdsmi_status_t shown = smi_amdgpu_fdinfo_shows_gpu(pid, fdinfo_bdf);
    if (shown == AMDSMI_STATUS_SUCCESS) {
      amdsmi_proc_info_t amdsmi_proc_info{};
      const amdsmi_status_t info_status =
          get_process_info(MakeUnavailableProcessInfo(pid), amdsmi_proc_info);
      if (fdinfo_read_failed(info_status)) {
        return info_status;
      }
      if (info_status == AMDSMI_STATUS_SUCCESS || KfdProcessExists(pid)) {
        compute_process_list.emplace(pid, amdsmi_proc_info);
      }
    }
    if (shown == AMDSMI_STATUS_SUCCESS || shown == AMDSMI_STATUS_NOT_FOUND) {
      return AMDSMI_STATUS_SUCCESS;
    }
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | pid " << pid << ": its GPUs could not be read from KFD ("
       << getRSMIStatusString(gpus_status, false) << ") nor its DRM fdinfo ("
       << smi_amdgpu_get_status_string(shown, false) << ")";
    if (gpus_status == rsmi_status_t::RSMI_STATUS_PERMISSION) {
      ss << "; left out";
      LOG_INFO(ss);
      return AMDSMI_STATUS_SUCCESS;
    }
    LOG_ERROR(ss);
    return rsmi_to_amdsmi_status(gpus_status);
  };

  /**
   *  Devices used by a process.
   */
  auto update_list_by_running_device = [&](rsmi_process_info_t rsmi_proc_info) {
    // Get all devices running this process into list_device_ptr
    std::unique_ptr<uint32_t[]> list_device_ptr = std::make_unique<uint32_t[]>(num_running_devices);
    list_device_allocation_size = num_running_devices;
    const auto gpus_status = rsmi_compute_process_gpus_get(
        rsmi_proc_info.process_id, list_device_ptr.get(), &list_device_allocation_size);
    if (gpus_status != rsmi_status_t::RSMI_STATUS_SUCCESS) {
      return place_by_fdinfo(rsmi_proc_info.process_id, gpus_status);
    }

    for (auto device_idx = uint32_t(0); device_idx < list_device_allocation_size; ++device_idx) {
      // Is this device running this process?
      if (list_device_ptr[device_idx] == get_gpu_id()) {
        // Read the process's KFD stats for this GPU only.
        std::unordered_set<uint64_t> gpu_set{kfd_gpu_id};
        const auto pid = rsmi_proc_info.process_id;
        const int err = GetProcessInfoForPID(pid, &rsmi_proc_info, &gpu_set);
        if (err != 0) {
          if (KfdProcessExitedDuringRead(pid, err)) {
            break;
          }
          // Still running but unreadable: list it with each KFD stat unknown.
          rsmi_proc_info = MakeUnavailableProcessInfo(pid);
        }
        amdsmi_proc_info_t amdsmi_proc_info{};
        const amdsmi_status_t info_status = get_process_info(rsmi_proc_info, amdsmi_proc_info);
        if (fdinfo_read_failed(info_status)) {
          return info_status;
        }
        compute_process_list.emplace(rsmi_proc_info.process_id, amdsmi_proc_info);
      }
    }
    return AMDSMI_STATUS_SUCCESS;
  };

  /**
   *  Transfer/Save the ones linked to this device.
   */
  for (const auto& rsmi_proc_info : procs) {
    const amdsmi_status_t status = update_list_by_running_device(rsmi_proc_info);
    if (status != AMDSMI_STATUS_SUCCESS) {
      return status;
    }
  }
  if (is_listed_here) {
    cache_ptr->list = compute_process_list;
    cache_ptr->updated = std::chrono::steady_clock::now();
    cache_ptr->is_valid = true;
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t AMDSmiGPUDevice::amdgpu_get_compute_process_list(
    GPUComputeProcessList_t& compute_process_list, ComputeProcessListType_t list_type) {
  const amdsmi_status_t status = get_compute_process_list_impl(compute_process_list, list_type);
  if (status != AMDSMI_STATUS_SUCCESS) {
    compute_process_list.clear();
  }
  return status;
}

// Convert `amdsmi_bdf_t` to a PCI BDF string
std::string AMDSmiGPUDevice::bdf_to_string() const {
  std::ostringstream oss;
  oss << std::setfill('0') << std::hex                                // Use hexadecimal formatting
      << std::setw(4) << bdf_.domain_number << ":"                    // Domain (4 digits)
      << std::setw(2) << static_cast<int>(bdf_.bus_number) << ":"     // Bus (2 digits)
      << std::setw(2) << static_cast<int>(bdf_.device_number) << "."  // Device (2 digits)
      << static_cast<int>(bdf_.function_number);                      // Function (1 digit)
  return oss.str();
}

void AMDSmiGPUDevice::parse_cpulist(const std::string& cpulist, std::vector<uint64_t>& bitmask) {
  if (bitmask.empty()) return;
  const size_t highest = bitmask.size() * 64 - 1;

  std::istringstream sstr(cpulist);
  std::string range;
  while (std::getline(sstr, range, ',')) {
    size_t first = 0;
    size_t last = 0;
    try {
      const size_t hyphen = range.find('-');
      const long lo = std::stol(range.substr(0, hyphen));
      const long hi = (hyphen == std::string::npos) ? lo : std::stol(range.substr(hyphen + 1));
      if (lo < 0 || hi < 0) continue;
      first = static_cast<size_t>(lo);
      last = static_cast<size_t>(hi);
    } catch (const std::exception&) {
      continue;
    }
    // Clamp rather than skip, so an over-large range keeps the CPUs that fit.
    for (size_t i = first; i <= std::min(last, highest); ++i) {
      bitmask[i / 64] |= (1ULL << (i % 64));
    }
  }
}

std::vector<uint64_t> AMDSmiGPUDevice::get_bitmask_from_numa_node(int32_t node_id,
                                                                  uint32_t size) const {
  std::vector<uint64_t> bitmask(size, 0);

  if (node_id < 0) {
    bitmask[0] = std::numeric_limits<int32_t>::max();
    return bitmask;
  }

  std::string path = "/sys/devices/system/node/node" + std::to_string(node_id) + "/cpulist";
  std::ifstream file(path);

  if (file.is_open()) {
    std::string info;
    while (std::getline(file, info)) {
      parse_cpulist(info, bitmask);
    }
  }
  return bitmask;
}

std::vector<uint64_t> AMDSmiGPUDevice::get_bitmask_from_local_cpulist(uint32_t drm_card,
                                                                      uint32_t size) const {
  std::vector<uint64_t> bitmask(size, 0);

  if (drm_card == std::numeric_limits<uint32_t>::max()) {
    bitmask[0] = std::numeric_limits<int32_t>::max();
    return bitmask;
  }

  std::string path = amd::smi::test_hooks::SysfsDrmRoot() + "/card" + std::to_string(drm_card) +
                     "/device/local_cpulist";
  std::ifstream file(path);

  if (file.is_open()) {
    std::string info;
    while (std::getline(file, info)) {
      parse_cpulist(info, bitmask);
    }
  }
  return bitmask;
}

namespace gpu_device::details {

using UALoeLinkTypeMap_t = std::map<std::string_view, amdsmi_fabric_type_t>;
inline const auto UALoeLinkTypeMap =
    UALoeLinkTypeMap_t{{"ualoe", amdsmi_fabric_type_t::AMDSMI_FABRIC_TYPE_UALOE},
                       {"ualink", amdsmi_fabric_type_t::AMDSMI_FABRIC_TYPE_UALINK}};

using UALoeAddressModeTypeMap_t = std::map<std::string_view, amdsmi_fabric_npa_address_mode_t>;
inline const auto UALoeAddressModeTypeMap = UALoeAddressModeTypeMap_t{
    {"aliasing", amdsmi_fabric_npa_address_mode_t::AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_ALIASING},
    {"identification",
     amdsmi_fabric_npa_address_mode_t::AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_IDENTIFICATION}};

using UALoeAcceleratorStateTypeMap_t =
    std::map<std::string_view, amdsmi_fabric_accelerator_vpod_state_t>;
inline const auto UALoeAcceleratorStateTypeMap = UALoeAcceleratorStateTypeMap_t{
    {"unconfigured",
     amdsmi_fabric_accelerator_vpod_state_t::AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNCONFIGURED},
    {"configured",
     amdsmi_fabric_accelerator_vpod_state_t::AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_CONFIGURED},
    {"ready", amdsmi_fabric_accelerator_vpod_state_t::AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_READY},
    {"active", amdsmi_fabric_accelerator_vpod_state_t::AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ACTIVE},
    {"error", amdsmi_fabric_accelerator_vpod_state_t::AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ERROR}};

// Default populated values for all link info types, with max values for each field
using EnumDefaultType_t = std::int32_t;
using AcceleratorArrayType_t = std::uint32_t;
using PPodIDType_t = std::uint8_t;

auto log_ualoe_file_info(std::ostringstream&& log_stream_info) -> void {
  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " Log stream: |";
  outstream << log_stream_info.str();
  LOG_DEBUG(outstream);
}

// Set values based on link info type
auto get_fabric_type(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info)
    -> void {
  // Convert the string to lowercase
  auto fabric_type_str = link_value;
  std::transform(fabric_type_str.begin(), fabric_type_str.end(), fabric_type_str.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });

  const std::string_view fabric_type_sv{fabric_type_str};
  if (auto fabric_type_itr = UALoeLinkTypeMap.find(fabric_type_sv);
      fabric_type_itr != UALoeLinkTypeMap.end()) {
    local_fabric_info.fabric_info.v1.fabric_type = fabric_type_itr->second;
  } else {
    local_fabric_info.fabric_info.v1.fabric_type = amdsmi_fabric_type_t::AMDSMI_FABRIC_TYPE_UNKNOWN;
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value << " -> " << fabric_type_str
            << " | fabric_type: " << local_fabric_info.fabric_info.v1.fabric_type << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto get_accelerator_id(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info)
    -> void {
  auto result = parse_number_from_string<decltype(local_fabric_info.fabric_info.v1.accelerator_id)>(
      link_value);
  if (result.has_value()) {
    local_fabric_info.fabric_info.v1.accelerator_id =
        static_cast<decltype(local_fabric_info.fabric_info.v1.accelerator_id)>(result.value());
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value
            << " | accelerator_id: " << local_fabric_info.fabric_info.v1.accelerator_id << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto get_bandwidth(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info) -> void {
  auto result =
      parse_number_from_string<decltype(local_fabric_info.fabric_info.v1.bandwidth)>(link_value);
  if (result.has_value()) {
    local_fabric_info.fabric_info.v1.bandwidth =
        static_cast<decltype(local_fabric_info.fabric_info.v1.bandwidth)>(result.value());
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value
            << " | bandwidth: " << local_fabric_info.fabric_info.v1.bandwidth << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto get_latency(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info) -> void {
  auto result =
      parse_number_from_string<decltype(local_fabric_info.fabric_info.v1.latency)>(link_value);
  if (result.has_value()) {
    local_fabric_info.fabric_info.v1.latency =
        static_cast<decltype(local_fabric_info.fabric_info.v1.latency)>(result.value());
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value
            << " | latency: " << local_fabric_info.fabric_info.v1.latency << " |";
  log_ualoe_file_info(std::move(outstream));
}

template <std::size_t MaxElems>
auto get_ppod_id(const std::string& link_value, std::array<PPodIDType_t, MaxElems>& local_ppod_id)
    -> void {
  std::fill(std::begin(local_ppod_id), std::end(local_ppod_id), 0);
  if (link_value.empty()) {
    return;
  }

  /*
   *  -  2 hex characters per byte (0x1234567890abcdef)
   *  - 16 bytes per 128-bit UUID (MaxElems)
   */
  constexpr auto kHEX_CHARS_PER_BYTE = std::size_t(2);
  auto value_view = std::string_view(link_value);
  if ((value_view.size() >= kHEX_CHARS_PER_BYTE) && (value_view[0] == '0') &&
      ((value_view[1] == 'x') || (value_view[1] == 'X'))) {
    value_view.remove_prefix(kHEX_CHARS_PER_BYTE);
  }

  auto byte_idx = std::size_t(0);
  auto char_idx = std::size_t(0);
  while ((byte_idx < MaxElems) && ((char_idx + kHEX_CHARS_PER_BYTE) <= value_view.size())) {
    /*
     *  Convert two hex characters to a single byte
     */
    auto higher_nibble = std::uint8_t(0);
    auto lower_nibble = std::uint8_t(0);
    if (std::isxdigit(static_cast<unsigned char>(value_view[char_idx])) &&
        std::isxdigit(static_cast<unsigned char>(value_view[char_idx + 1]))) {
      auto hex_digit = [](char ch) -> std::uint8_t {
        /*
         *  Convert a hex character to its numeric value
         *  - '0' to '9' -> 0 to 9
         *  - 'a' to 'f' -> 10 to 15
         *  - 'A' to 'F' -> 10 to 15
         */
        if ((ch >= '0') && (ch <= '9')) {
          return static_cast<std::uint8_t>(ch - '0');
        }
        if ((ch >= 'a') && (ch <= 'f')) {
          return static_cast<std::uint8_t>(10 + (ch - 'a'));
        }

        return static_cast<std::uint8_t>(10 + (ch - 'A'));
      };

      higher_nibble = hex_digit(value_view[char_idx]);
      lower_nibble = hex_digit(value_view[char_idx + 1]);
      local_ppod_id[byte_idx++] = static_cast<PPodIDType_t>((higher_nibble << 4) | lower_nibble);
    }

    char_idx += kHEX_CHARS_PER_BYTE;

    /*
     *  Skip single separators (e.g. '-' in UUID) between its bytes
     */
    while ((char_idx < value_view.size()) &&
           ((value_view[char_idx] == '-') ||
            (std::isspace(static_cast<unsigned char>(value_view[char_idx]))))) {
      ++char_idx;
    }
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value << " | local_ppod_id (hex): ";
  for (auto idx = std::size_t(0); idx < byte_idx; ++idx) {
    outstream << std::hex << std::setfill('0') << std::setw(2)
              << static_cast<unsigned int>(local_ppod_id[idx]);
  }
  outstream << std::dec;
  outstream << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto get_ppod_size(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info) -> void {
  auto result =
      parse_number_from_string<decltype(local_fabric_info.fabric_info.v1.ppod_size)>(link_value);
  if (result.has_value()) {
    local_fabric_info.fabric_info.v1.ppod_size =
        static_cast<decltype(local_fabric_info.fabric_info.v1.ppod_size)>(result.value());
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value
            << " | ppod_size: " << local_fabric_info.fabric_info.v1.ppod_size << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto get_vpod_id(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info) -> void {
  auto result =
      parse_number_from_string<decltype(local_fabric_info.fabric_info.v1.vpod_id)>(link_value);
  if (result.has_value()) {
    local_fabric_info.fabric_info.v1.vpod_id =
        static_cast<decltype(local_fabric_info.fabric_info.v1.vpod_id)>(result.value());
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value
            << " | vpod_id: " << local_fabric_info.fabric_info.v1.vpod_id << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto get_vpod_size(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info) -> void {
  auto result =
      parse_number_from_string<decltype(local_fabric_info.fabric_info.v1.vpod_size)>(link_value);
  if (result.has_value()) {
    local_fabric_info.fabric_info.v1.vpod_size =
        static_cast<decltype(local_fabric_info.fabric_info.v1.vpod_size)>(result.value());
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value
            << " | vpod_size: " << local_fabric_info.fabric_info.v1.vpod_size << " |";
  log_ualoe_file_info(std::move(outstream));
}

/*
 *  Note:   For get_vpod_active_accelerators(), and get_local_accelerators(),
 *          we handle all lines from the file at once, and then fill the array.
 */
template <std::size_t MaxElems>
auto get_vpod_active_accelerators(
    const UALoeLinkInfoLines_t& file_lines,
    std::array<AcceleratorArrayType_t, MaxElems>& local_active_accelerators) -> void {
  std::fill(std::begin(local_active_accelerators), std::end(local_active_accelerators),
            std::numeric_limits<AcceleratorArrayType_t>::max());

  auto idx = std::size_t(0);
  auto accel_count = std::size_t(0);
  for (const auto& line : file_lines) {
    if (idx >= MaxElems) {
      break;
    }

    // We are supposed to only have 1 line per file, and separated by spaces
    auto accel_vector = split_string(line, ' ');

    if (!accel_vector.empty()) {
      accel_count = accel_vector.size();
      for (const auto& accel_value_str : accel_vector) {
        if (idx < MaxElems) {
          auto result = parse_number_from_string<AcceleratorArrayType_t>(accel_value_str);
          if (result.has_value()) {
            local_active_accelerators[idx++] = static_cast<AcceleratorArrayType_t>(result.value());
          }
        }
      }
    }
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | File lines: " << file_lines.size()
            << " | local_active_accelerators_count: " << accel_count
            << "local_active_accelerators: ";
  std::copy(std::begin(local_active_accelerators), std::end(local_active_accelerators),
            amd::smi::make_ostream_joiner(&outstream, ", "));
  outstream << " |";
  log_ualoe_file_info(std::move(outstream));
}

template <std::size_t MaxElems>
auto get_local_accelerators(const UALoeLinkInfoLines_t& file_lines,
                            std::array<AcceleratorArrayType_t, MaxElems>& local_accelerators)
    -> void {
  std::fill(std::begin(local_accelerators), std::end(local_accelerators),
            std::numeric_limits<AcceleratorArrayType_t>::max());

  auto idx = std::size_t(0);
  auto accel_count = std::size_t(0);
  for (const auto& line : file_lines) {
    if (idx >= MaxElems) {
      break;
    }

    // We are supposed to only have 1 line per file, and separated by spaces
    auto accel_vector = split_string(line, ' ');
    if (!accel_vector.empty()) {
      accel_count = accel_vector.size();
      for (const auto& accel_value_str : accel_vector) {
        if (idx < MaxElems) {
          auto result = parse_number_from_string<AcceleratorArrayType_t>(accel_value_str);
          if (result.has_value()) {
            local_accelerators[idx++] = static_cast<AcceleratorArrayType_t>(result.value());
          }
        }
      }
    }
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | File lines: " << file_lines.size()
            << " | local_accelerators_count: " << accel_count << " | local_accelerators: ";
  std::copy(std::begin(local_accelerators), std::end(local_accelerators),
            amd::smi::make_ostream_joiner(&outstream, ", "));
  outstream << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto get_addr_mode(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info) -> void {
  // Convert the string to lowercase
  auto addr_mode_str = link_value;
  std::transform(addr_mode_str.begin(), addr_mode_str.end(), addr_mode_str.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });

  const std::string_view addr_mode_sv{addr_mode_str};
  if (auto addr_mode_itr = UALoeAddressModeTypeMap.find(addr_mode_sv);
      addr_mode_itr != UALoeAddressModeTypeMap.end()) {
    local_fabric_info.fabric_info.v1.addr_mode = addr_mode_itr->second;
  } else {
    local_fabric_info.fabric_info.v1.addr_mode =
        amdsmi_fabric_npa_address_mode_t::AMDSMI_FABRIC_NPA_ADDRESS_MODE_UNKNOWN;
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value << " -> " << addr_mode_str
            << " | addr_mode: " << local_fabric_info.fabric_info.v1.addr_mode << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto get_accel_state(const std::string& link_value, amdsmi_fabric_info_t& local_fabric_info)
    -> void {
  // Convert the string to lowercase
  auto accel_state_str = link_value;
  std::transform(accel_state_str.begin(), accel_state_str.end(), accel_state_str.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });

  const std::string_view accel_state_sv{accel_state_str};
  if (auto accel_state_itr = UALoeAcceleratorStateTypeMap.find(accel_state_sv);
      accel_state_itr != UALoeAcceleratorStateTypeMap.end()) {
    local_fabric_info.fabric_info.v1.accel_state = accel_state_itr->second;
  } else {
    local_fabric_info.fabric_info.v1.accel_state =
        amdsmi_fabric_accelerator_vpod_state_t::AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNKNOWN;
  }

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | Link value: " << link_value << " -> " << accel_state_str
            << " | accel_state: " << local_fabric_info.fabric_info.v1.accel_state << " |";
  log_ualoe_file_info(std::move(outstream));
}

auto read_fabric_info_file(const std::string& sysfs_file_path,
                           UALoeLinkInfoLines_t& sysfs_file_lines) -> amdsmi_status_t {
  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | ======= start =======";
  LOG_TRACE(outstream);

  auto status_code(amdsmi_status_t::AMDSMI_STATUS_SUCCESS);
  std::ifstream ualoe_file(sysfs_file_path);
  if (!ualoe_file.is_open()) {
    auto rsmi_status = amd::smi::ErrnoToRsmiStatus(errno);
    errno = 0;
    outstream << __PRETTY_FUNCTION__ << " | Failed to read SYSFS file: " << sysfs_file_path
              << " | Error: " << rsmi_status << " (" << amd::smi::getRSMIStatusString(rsmi_status)
              << ")";
    LOG_DEBUG(outstream);
    status_code = amd::smi::rsmi_to_amdsmi_status(rsmi_status);
    return status_code;
  }

  /*
   *  Read all lines from the ualoe file into a vector
   *  For most files we only have a single line, but we have exceptions (e.g. vpod_active_accels)
   */
  auto ualoe_file_line = UALoeLinkInfoLine_t();
  while (std::getline(ualoe_file, ualoe_file_line)) {
    ualoe_file_line = amd::smi::trim(ualoe_file_line);
    if (!ualoe_file_line.empty()) {
      sysfs_file_lines.push_back(ualoe_file_line);
    }
  }

  outstream << __PRETTY_FUNCTION__ << " | Read SYSFS file: " << sysfs_file_path
            << " | Lines: " << sysfs_file_lines.size() << " |";
  LOG_TRACE(outstream);

  if (sysfs_file_lines.empty()) {
    status_code = amdsmi_status_t::AMDSMI_STATUS_NO_DATA;
  }

  return status_code;
}

/*
 *  Scan "/sys/bus/pci/drivers/ifoe/" for PCI device symlink names (BDF form)
 *  For entries where the domain, bus, and device match gpu_bdf (same physical PCIe device / slot;
 * any function), are inserted into fabric_bdf_list with the full BDF including function from sysfs
 */
auto populate_ifoe_fabric_bdf_list(const amdsmi_bdf_t& gpu_bdf, FabricBDFList_t& fabric_bdf_list)
    -> amdsmi_status_t {
  auto status_code = amdsmi_status_t::AMDSMI_STATUS_SUCCESS;

  const auto ifoe_driver_directory = std::filesystem::path{kIFOE_DRIVER_BASE_PATH};
  std::error_code err_code;
  if (!std::filesystem::exists(ifoe_driver_directory, err_code) ||
      !std::filesystem::is_directory(ifoe_driver_directory, err_code)) {
    status_code = amdsmi_status_t::AMDSMI_STATUS_DIRECTORY_NOT_FOUND;
    return status_code;
  }

  fabric_bdf_list.clear();
  const auto dir_itr = std::filesystem::directory_iterator{
      ifoe_driver_directory, std::filesystem::directory_options::skip_permission_denied, err_code};
  if (err_code) {
    status_code = amdsmi_status_t::AMDSMI_STATUS_FILE_ERROR;
    return status_code;
  }

  for (const auto& entry : dir_itr) {
    const auto entry_name = entry.path().filename().string();
    const auto parsed_bdf = from_cstring_to_bdf(entry_name.c_str());
    if (!parsed_bdf.has_value()) {
      continue;
    }

    const auto& parsed_bdf_value = parsed_bdf.value();
    if ((parsed_bdf_value.domain_number == gpu_bdf.domain_number) &&
        (parsed_bdf_value.bus_number == gpu_bdf.bus_number) &&
        (parsed_bdf_value.device_number == gpu_bdf.device_number)) {
      fabric_bdf_list.insert(parsed_bdf_value);
    }
  }

  return status_code;
}

}  // namespace gpu_device::details

auto AMDSmiGPUDevice::populate_ifoe_fabric_bdf_list() -> void {
  static_cast<void>(gpu_device::details::populate_ifoe_fabric_bdf_list(bdf_, fabric_bdf_list_));

  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | ======= start =======";
  LOG_DEBUG(outstream);

  if (fabric_bdf_list_.empty()) {
    // No IFoE driver loaded or no matching BDF: UALoE open will be skipped
    // and fabric queries will report NOT_SUPPORTED. Surface the reason at
    // INFO so the contract is visible without enabling debug logging.
    outstream << __PRETTY_FUNCTION__ << " | No IFoE BDF found under " << kIFOE_DRIVER_BASE_PATH
              << " matching GPU BDF " << stringify_bdf(bdf_)
              << " | UALoE access disabled for this device";
    LOG_INFO(outstream);
    return;
  }

  outstream << __PRETTY_FUNCTION__ << " | fabric_bdf_list_size: " << fabric_bdf_list_.size()
            << " |";
  auto first_bdf = true;
  for (const auto& fabric_bdf : fabric_bdf_list_) {
    if (!first_bdf) {
      outstream << ", ";
    }
    first_bdf = false;
    outstream << stringify_bdf(fabric_bdf);
  }

  outstream << " |";
  LOG_DEBUG(outstream);
}

auto AMDSmiGPUDevice::has_ifoe_related_bdf() const -> bool { return (!fabric_bdf_list_.empty()); }

auto AMDSmiGPUDevice::get_ifoe_bdf_string() const -> std::string {
  if (has_ifoe_related_bdf()) {
    auto ifoe_bdf = *fabric_bdf_list_.begin();
    return stringify_bdf(ifoe_bdf);
  }

  return {};
}

// Gated on the sysfs directory, not fabric_bdf_list_/has_ifoe_related_bdf(), which is populated
// once at construction and can stay empty if the ifoe driver loads later.
bool AMDSmiGPUDevice::device_has_ualink() const {
  const auto ualink_directory = (amd::smi::test_hooks::SysfsDrmRoot() + "/" + get_gpu_path() +
                                 std::string(kUALOE_UALINK_DIRECTORY));
  const auto ualink_directory_path = std::filesystem::path(ualink_directory);

  std::error_code err_code;
  return std::filesystem::is_directory(ualink_directory_path, err_code);
}

auto AMDSmiGPUDevice::get_fabric_info_from_ualoe(amdsmi_fabric_info_t& fabric_info,
                                                 UALoeLinkInfo_t link_info_type) const
    -> amdsmi_status_t {
  std::ostringstream outstream;
  outstream << __PRETTY_FUNCTION__ << " | ======= start =======";
  LOG_TRACE(outstream);

  auto local_fabric_info = amdsmi_fabric_info_t{};
  auto local_ppod_id = std::array<std::uint8_t, AMDSMI_FABRIC_PPOD_ID_SIZE>{};
  auto local_active_accelerators = std::array<gpu_device::details::AcceleratorArrayType_t,
                                              AMDSMI_FABRIC_ACTIVE_ACCELERATORS_BITMAP_SIZE>{};
  auto local_accelerators =
      std::array<gpu_device::details::AcceleratorArrayType_t, AMDSMI_FABRIC_MAX_LOCAL_GPUS>{};

  if (has_ifoe_related_bdf()) {
    local_fabric_info.bdf = *fabric_bdf_list_.begin();
  } else {
    local_fabric_info.bdf = bdf_;
  }

  /*
   *  TODO: We need to define a which offset (kUALOE_BDF_OFFSET) will be used for the function
   * number (in BDF).
   *
   *  - PCIe BDF format:
   *      - Bits 31-24: Bus number (8 bits)
   *      - Bits 23-16: Device number (5 bits, but stored in 8 bits)
   *      - Bits  15-8: Function number (3 bits, but stored in 8 bits)
   *      - Bits   7-0: Other info
   *
   *  - 0x07 is the mask for the function number (extracts only the lower 3 bits)
   *      - 00000111 (last 3 bits are 1, all others 0)
   */
  // local_fabric_info.bdf.function_number = ((bdf_.function_number + kUALOE_BDF_OFFSET) & 0x07);
  local_fabric_info.fabric_version =
      std::numeric_limits<decltype(local_fabric_info.fabric_version)>::max();

  local_fabric_info.fabric_info.v1.fabric_type = static_cast<amdsmi_fabric_type_t>(
      std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.fabric_type)>::max());

  local_fabric_info.fabric_info.v1.accelerator_id =
      std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.accelerator_id)>::max();

  local_fabric_info.fabric_info.v1.bandwidth =
      std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.bandwidth)>::max();

  local_fabric_info.fabric_info.v1.latency =
      std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.latency)>::max();

  // Sentinel when sysfs provides no ppod_id: UUID 99999999-9999-9999-9999-999999999999 (16 × 0x99)
  std::fill(std::begin(local_fabric_info.fabric_info.v1.ppod_id),
            std::end(local_fabric_info.fabric_info.v1.ppod_id), static_cast<std::uint8_t>(0x99));

  local_fabric_info.fabric_info.v1.ppod_size =
      std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.ppod_size)>::max();

  local_fabric_info.fabric_info.v1.vpod_id =
      std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.vpod_id)>::max();

  local_fabric_info.fabric_info.v1.vpod_size =
      std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.vpod_size)>::max();

  local_fabric_info.fabric_info.v1.addr_mode = static_cast<amdsmi_fabric_npa_address_mode_t>(
      std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.addr_mode)>::max());

  local_fabric_info.fabric_info.v1.accel_state =
      static_cast<amdsmi_fabric_accelerator_vpod_state_t>(
          std::numeric_limits<decltype(local_fabric_info.fabric_info.v1.accel_state)>::max());

  std::fill(std::begin(local_active_accelerators), std::end(local_active_accelerators),
            std::numeric_limits<gpu_device::details::AcceleratorArrayType_t>::max());
  std::fill(std::begin(local_accelerators), std::end(local_accelerators),
            std::numeric_limits<gpu_device::details::AcceleratorArrayType_t>::max());
  std::fill(std::begin(local_ppod_id), std::end(local_ppod_id), static_cast<std::uint8_t>(0));

  /**
   * Check if the 'ualink' directory exists in the sysfs path, if not, return
   * AMDSMI_STATUS_NOT_SUPPORTED. Use get_gpu_path() (the DRM card directory name resolved via
   * libdrm), matching the convention used elsewhere in the codebase (see amd_smi_utils.cc). gpu_id_
   * is the AMDSMI processor index and is not guaranteed to equal the DRM card index when devices
   * are gapped or filtered.
   */
  const auto ualink_directory = (amd::smi::test_hooks::SysfsDrmRoot() + "/" + get_gpu_path() +
                                 std::string(kUALOE_UALINK_DIRECTORY));
  const auto ualink_directory_path = std::filesystem::path(ualink_directory);

  outstream << __PRETTY_FUNCTION__ << " | gpu_path: " << get_gpu_path()
            << " | ualink_directory_path: " << ualink_directory_path
            << " | ualink_directory: " << ualink_directory << " |";
  LOG_DEBUG(outstream);

  if (!std::filesystem::is_directory(ualink_directory_path)) {
    outstream << __PRETTY_FUNCTION__
              << " | UALOE sysfs not present: " << ualink_directory_path.string()
              << " | returning AMDSMI_STATUS_NOT_SUPPORTED";
    LOG_DEBUG(outstream);
    fabric_info = local_fabric_info;
    return amdsmi_status_t::AMDSMI_STATUS_NOT_SUPPORTED;
  }

  auto link_info_files_in_scope = std::size_t(0);
  auto link_info_files_with_usable_content = std::size_t(0);
  for (const auto& [link_info_type_key, link_info_file_value] : UALoeLinkInfoMap) {
    // If not all, apply filter based on the link info type
    if ((link_info_type != UALoeLinkInfo_t::ALL_LINK_INFO) &&
        (link_info_type_key != link_info_type)) {
      continue;
    }

    ++link_info_files_in_scope;
    const auto sysfs_file_path = (ualink_directory + "/" + std::string(link_info_file_value));
    outstream << __PRETTY_FUNCTION__ << " | sysfs_file_path: " << sysfs_file_path << " |";
    LOG_DEBUG(outstream);

    auto ualoe_file_lines = UALoeLinkInfoLines_t{};
    const auto read_status =
        gpu_device::details::read_fabric_info_file(sysfs_file_path, ualoe_file_lines);
    if (ualoe_file_lines.empty()) {
      outstream << __PRETTY_FUNCTION__
                << " | Skipping sysfs file (no usable content): " << sysfs_file_path
                << " | read_status: " << read_status << " |";
      LOG_DEBUG(outstream);
      continue;
    }

    ++link_info_files_with_usable_content;
    outstream << __PRETTY_FUNCTION__ << " | UALOE File: " << sysfs_file_path
              << " | Lines: " << ualoe_file_lines.size()
              << " | Link Info Type: " << static_cast<UALoeLinkInfoType_t>(link_info_type_key)
              << " |";
    LOG_DEBUG(outstream);

    /*
     *  List-based fields: one value per line; pass all lines at once
     *      - VPOD_ACTIVE_ACCELS
     *      - LOCAL_ACCELS
     */
    if (link_info_type_key == UALoeLinkInfo_t::VPOD_ACTIVE_ACCELS) {
      gpu_device::details::get_vpod_active_accelerators(ualoe_file_lines,
                                                        local_active_accelerators);
      std::copy(local_active_accelerators.data(),
                (local_active_accelerators.data() + local_active_accelerators.size()),
                local_fabric_info.fabric_info.v1.vpod_active_accelerators);
      continue;
    }
    if (link_info_type_key == UALoeLinkInfo_t::LOCAL_ACCELS) {
      gpu_device::details::get_local_accelerators(ualoe_file_lines, local_accelerators);
      std::copy(local_accelerators.data(), (local_accelerators.data() + local_accelerators.size()),
                local_fabric_info.fabric_info.v1.local_accelerators);
      continue;
    }

    for (const auto& link_value : ualoe_file_lines) {
      switch (link_info_type_key) {
        case UALoeLinkInfo_t::LINK_TYPE:
          gpu_device::details::get_fabric_type(link_value, local_fabric_info);
          break;

        case UALoeLinkInfo_t::ACCEL_ID:
          gpu_device::details::get_accelerator_id(link_value, local_fabric_info);
          break;

        case UALoeLinkInfo_t::BANDWIDTH:
          gpu_device::details::get_bandwidth(link_value, local_fabric_info);
          break;

        case UALoeLinkInfo_t::LATENCY:
          gpu_device::details::get_latency(link_value, local_fabric_info);
          break;

        case UALoeLinkInfo_t::PPOD_ID:
          gpu_device::details::get_ppod_id(link_value, local_ppod_id);
          std::copy(local_ppod_id.data(), (local_ppod_id.data() + local_ppod_id.size()),
                    local_fabric_info.fabric_info.v1.ppod_id);
          break;

        case UALoeLinkInfo_t::PPOD_SIZE:
          gpu_device::details::get_ppod_size(link_value, local_fabric_info);
          break;

        case UALoeLinkInfo_t::VPOD_ID:
          gpu_device::details::get_vpod_id(link_value, local_fabric_info);
          break;

        case UALoeLinkInfo_t::VPOD_SIZE:
          gpu_device::details::get_vpod_size(link_value, local_fabric_info);
          break;

        case UALoeLinkInfo_t::ADDR_MODE:
          gpu_device::details::get_addr_mode(link_value, local_fabric_info);
          break;

        case UALoeLinkInfo_t::ACCEL_STATE:
          gpu_device::details::get_accel_state(link_value, local_fabric_info);
          break;

        default:
          break;
      }
    }
  }

  /**
   * For cases where the 'ualink' directory exists in the sysfs path, but we cannot read any usable
   * content, return AMDSMI_STATUS_NO_DATA.
   */
  fabric_info = local_fabric_info;
  if (link_info_files_in_scope == 0) {
    return amdsmi_status_t::AMDSMI_STATUS_NO_DATA;
  }

  /**
   * Return SUCCESS if at least one sysfs file yielded usable content, matching the API spec.
   * If we reach here, link_info_files_in_scope > 0 (NO_DATA case already handled above).
   */
  return (link_info_files_with_usable_content > 0) ? amdsmi_status_t::AMDSMI_STATUS_SUCCESS
                                                   : amdsmi_status_t::AMDSMI_STATUS_NO_DATA;
}

}  // namespace amd::smi

SmiKfdListingScope::SmiKfdListingScope() : outer_(amd::smi::t_listing_scope) {
  amd::smi::t_listing_scope = this;
}

SmiKfdListingScope::~SmiKfdListingScope() { amd::smi::t_listing_scope = outer_; }

SmiKfdListingScope* SmiKfdListingScope::Current() { return amd::smi::t_listing_scope; }

void smi_amdgpu_set_kfd_process_lister_for_testing(SmiKfdProcessListerFn lister) {
  amd::smi::g_kfd_process_lister_override.store(lister);
}

void smi_amdgpu_set_process_list_cache_ms_for_testing(int64_t ms) {
  // The period first, so that no list refreshed meanwhile is kept for the old one.
  amd::smi::g_process_list_cache_ms_override.store(ms);
  std::lock_guard<std::mutex> lock(amd::smi::compute_process_list_mutex);
  for (auto& entry : amd::smi::compute_process_cache_map) {
    std::lock_guard<std::mutex> cache_lock(entry.second->mtx);
    entry.second->is_valid = false;
  }
}
