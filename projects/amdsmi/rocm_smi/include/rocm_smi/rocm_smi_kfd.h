// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_ROCM_SMI_ROCM_SMI_KFD_H_
#define INCLUDE_ROCM_SMI_ROCM_SMI_KFD_H_

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_io_link.h"

namespace amd::smi {

// Sentinel for KFDNode::numa_node_* when no CPU io_link was found.
constexpr auto kInvalidNumaNode = std::numeric_limits<uint32_t>::max();
constexpr auto kInvalidNumaNodeWeight = std::numeric_limits<uint64_t>::max();

class KFDNode {
 public:
  explicit KFDNode(uint32_t node_ind) : node_indx_(node_ind) {}
  ~KFDNode();

  int Initialize();
  int ReadProperties(void);
  int get_property_value(std::string property, uint64_t* value);
  uint64_t gpu_id(void) const { return gpu_id_; }
  std::string name(void) const { return name_; }
  uint32_t node_index(void) const { return node_indx_; }
  uint32_t numa_node_number(void) const { return numa_node_number_; }
  uint64_t numa_node_weight(void) const { return numa_node_weight_; }
  uint64_t xgmi_hive_id(void) const { return xgmi_hive_id_; }
  uint32_t cu_count(void) const { return cu_count_; }
  IO_LINK_TYPE numa_node_type(void) const { return numa_node_type_; }
  int get_io_link_type(uint32_t node_to, IO_LINK_TYPE* type);
  int get_io_link_weight(uint32_t node_to, uint64_t* weight);
  int get_io_link_bandwidth(uint32_t node_to, uint64_t* max_bandwidth, uint64_t* min_bandwidth);
  std::shared_ptr<Device> amdgpu_device(void) const { return amdgpu_device_; }
  uint32_t amdgpu_dev_index(void) const { return amdgpu_dev_index_; }
  void set_amdgpu_dev_index(uint32_t val) { amdgpu_dev_index_ = val; }

  // Get memory from kfd
  int get_total_memory(uint64_t* total);
  int get_used_memory(uint64_t* used);
  int get_used_memory_orig(uint64_t* used);

  // Get cache info from kfd
  int get_cache_info(rsmi_gpu_cache_info_t* info);

  // Get gfx target version from kfd
  int get_gfx_target_version(uint64_t* gfx_target_version);

  // Get simd_per_cu from kfd
  int32_t get_simd_per_cu(uint64_t* simd_per_cu) const;
  int32_t get_simd_count(uint64_t* simd_count) const;

  // Get gpu_id (AKA GUID) version from kfd
  int get_gpu_id(uint64_t* gpu_id);
  // Get node id from kfd
  int get_node_id(uint32_t* node_id);

 private:
  uint32_t node_indx_;
  uint32_t amdgpu_dev_index_;
  uint64_t gpu_id_;
  std::string name_;
  uint32_t numa_node_number_ = kInvalidNumaNode;
  uint64_t numa_node_weight_ = kInvalidNumaNodeWeight;
  IO_LINK_TYPE numa_node_type_ = IOLINK_TYPE_UNDEFINED;
  uint64_t xgmi_hive_id_;
  uint32_t cu_count_;
  std::map<uint32_t, IO_LINK_TYPE> io_link_type_;
  std::map<uint32_t, uint64_t> io_link_weight_;
  std::map<uint32_t, uint64_t> io_link_max_bandwidth_;
  std::map<uint32_t, uint64_t> io_link_min_bandwidth_;
  std::map<uint32_t, std::shared_ptr<IOLink>> io_link_map_;
  std::map<std::string, uint64_t> properties_;
  std::shared_ptr<Device> amdgpu_device_;
};

int DiscoverKFDNodes(std::map<uint64_t, std::shared_ptr<KFDNode>>* nodes);

int GetProcessInfo(rsmi_process_info_t* procs, uint32_t num_allocated, uint32_t* num_procs_found);
int GetProcessInfoForPID(uint32_t pid, rsmi_process_info_t* proc,
                         std::unordered_set<uint64_t>* gpu_set);

// Whether process pid still runs as a KFD process: KFD has a directory named
// pid, which it removes when the process exits. In a PID namespace other than
// the initial one, where KFD does not name processes by this namespace's PIDs,
// whether this namespace's process pid runs with /dev/kfd open.
bool KfdProcessExists(uint32_t pid);

// Whether a GetProcessInfoForPID() error means that the process exited during
// the read: KFD removes its files (ENODEV), then its directory (ESRCH, or any
// error once the directory is gone). In a PID namespace other than the initial
// one, ESRCH means that no process pid of that namespace has /dev/kfd open.
bool KfdProcessExitedDuringRead(uint32_t pid, int err);

// pid with every KFD statistic not available: all-ones in each field.
rsmi_process_info_t MakeUnavailableProcessInfo(uint32_t pid);

// Sets `is_in_gtt` to whether amdgpu places the memory that KFD allocates as VRAM
// on rocm_smi device `dv_ind` in GTT, as it does on an APU with less VRAM than
// GTT: KFD then offers more local memory than the GPU has VRAM. The VRAM total
// is the device's mem_info_vram_total; for a partition whose node has none, that
// of the first partition of its GPU that has one; and 0 where no partition has
// one, as amdgpu then manages no VRAM (an MI300A in native mode). Returns 0, or
// errno when KFD's size or a VRAM total cannot be read, leaving `is_in_gtt` false.
int KfdVramIsInGtt(uint32_t dv_ind, bool* is_in_gtt);

// The directory of KFD's per-process directories, /sys/class/kfd/kfd/proc.
const char* KFDProcPathRoot();

// Test-only hook to point KFDProcPathRoot() at a mock tree; nullptr restores
// the real one. Its directories are read as named by this process's PIDs where
// SetProcPathRootForTesting()'s tree names the initial PID namespace. `path` is
// not copied: it and the tree must outlive the hook. Hidden, as amd_smi's
// AMDSMI_TEST_HOOK hides its hooks, so that no shared library exports it.
__attribute__((visibility("hidden"))) void SetKFDProcPathRootForTesting(const char* path);

// Test-only hook to read processes from a mock /proc tree (its devices file,
// self/ns/pid and each <pid>/fd, <pid>/maps and <pid>/stat); nullptr restores
// /proc. Without a self/ns/pid that names the initial PID namespace, the tree
// is read as from another one. amd_smi reads /proc through a hook of its own,
// test_hooks::SetProcRoot(), which a mock sets to the same tree. `path` is not
// copied: it and the tree must outlive the hook. Hidden, like
// SetKFDProcPathRootForTesting().
__attribute__((visibility("hidden"))) void SetProcPathRootForTesting(const char* path);

// Test-only hook to set for how many milliseconds a read made for a process of
// another PID namespace is reused: its GPUs, by GetProcessGPUs(), and the
// majors of /proc/devices, by a lookup of one such process; one period for
// both, so a test cannot set them apart. 500 by default, which a negative
// `ms` restores. Hidden, like SetKFDProcPathRootForTesting().
__attribute__((visibility("hidden"))) void SetLocalReadsReuseMsForTesting(int64_t ms);

// Whether this process runs in a PID namespace other than the initial one, by
// whose PIDs KFD names its process directories, as <proc root>/self/ns/pid says;
// read once per process. In another, as in a container that does not share the
// host's, such a directory can be another process's, so processes are read from
// this namespace's /proc instead. A self/ns/pid that cannot be read counts as
// another namespace.
bool IsKfdPidNamespaced();

int GetProcessGPUs(uint32_t pid, std::unordered_set<uint64_t>* gpu_count);
int ReadKFDDeviceProperties(uint32_t dev_id, std::vector<std::string>* retVec);

int read_node_properties(uint32_t node, std::string property_name, uint64_t* val);
int get_gpu_id(uint32_t node, uint64_t* gpu_id);

// Reads a single KFD node's gpu_id directly (0 for a CPU node), without the
// full KFDNode::Initialize() get_gpu_id() runs. Returns errno-style values;
// ENOENT means the node has no gpu_id file at all.
int ReadKFDGpuId(uint32_t kfd_node_id, uint64_t* gpu_id);

// Replaces the contents of *out with the KFD GPU ids for pid (clears first).
int GetKfdGpuIdsForPid(long pid, std::unordered_set<uint64_t>* out);

// A /proc/<pid>/maps line: the file offset it maps, and the device and inode
// number of the file.
struct MapsLine {
  uint64_t offset = 0;
  uint32_t dev_major = 0;
  uint32_t dev_minor = 0;
  uint64_t inode = 0;
};

// Parses a /proc/<pid>/maps line; nullopt if it is not one.
std::optional<MapsLine> ParseMapsLine(std::string_view line);

// The KFD id of the GPU whose queue doorbells KFD maps at mmap offset `offset`,
// or 0 if the offset maps something else.
uint64_t KfdDoorbellGpuId(uint64_t offset);

}  // namespace amd::smi

#endif  // INCLUDE_ROCM_SMI_ROCM_SMI_KFD_H_
