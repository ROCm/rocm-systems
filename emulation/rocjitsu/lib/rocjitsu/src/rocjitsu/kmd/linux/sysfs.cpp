// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/sysfs.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/kmd/linux/amdgpu_properties.h"
#include "rocjitsu/kmd/linux/cwsr.h"
#include "rocjitsu/kmd/linux/kfd_topology.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/private_kfd_fd.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/vm/amdgpu/hsa_clock.h"
#include "util/log.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "uapi/linux/kfd_sysfs.h"
RJ_DIAGNOSTIC_POP

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu {

namespace {

// Keep traversal relative to live directories. Track the stream until
// closedir has released its slot, without locking across the walk.
template <typename Visit> bool visit_directory(int parent, const char *name, Visit visit) {
  auto &real = libc_passthrough();
  DeferCancellation guard;
  PrivateKfdFd owner(PrivateKfdFd::Mode::Busy);
  const int fd = owner.ensure([&] {
    return host_call(real.openat, ::openat, parent, name,
                     O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  });
  if (fd < 0) {
    return false;
  }
  DIR *stream = fdopendir(fd);
  if (!stream) {
    return false;
  }
  while (const dirent *entry = host_call(real.readdir, ::readdir, stream)) {
    if (std::strcmp(entry->d_name, ".") && std::strcmp(entry->d_name, "..")) {
      visit(fd, entry->d_name);
    }
  }
  owner.close_with([&] { return host_call(real.closedir, ::closedir, stream); });
  return true;
}

bool remove_generated_directory(int parent, const char *name) {
  if (visit_directory(parent, name, [](int fd, const char *child) {
        if (unlinkat(fd, child, 0) < 0 && (errno == EISDIR || errno == EPERM)) {
          remove_generated_directory(fd, child);
        }
      })) {
    return unlinkat(parent, name, AT_REMOVEDIR) == 0 || errno == ENOENT;
  }
  return errno == ENOENT;
}

// Final close can run while a pending redirect prevents all private
// opens. Retire the path without waiting for the other thread's flush.
// Transfer a whole batch before walking so no lock spans filesystem I/O.
struct RetiredTree {
  std::string path;
  pid_t process;
  RetiredTree *next = nullptr;
};
constinit std::atomic<RetiredTree *> retired_trees{nullptr};

void retire(RetiredTree *tree) {
  tree->next = retired_trees.load();
  while (!retired_trees.compare_exchange_weak(tree->next, tree)) {
  }
}

} // namespace

void retry_generated_tree_cleanup() {
  if (!retired_trees.load()) {
    return;
  }
  DeferCancellation guard;
  for (auto *tree = retired_trees.exchange(nullptr); tree;) {
    auto *next = tree->next;
    if (tree->process == getpid() && !remove_generated_directory(AT_FDCWD, tree->path.c_str())) {
      retire(tree);
    } else {
      delete tree;
    }
    tree = next;
  }
}

void remove_generated_tree(const std::string &path) {
  DeferCancellation guard;
  if (!remove_generated_directory(AT_FDCWD, path.c_str())) {
    retire(new RetiredTree{path, getpid()});
    // Also cover a redirect that finished just before retirement.
    retry_generated_tree_cleanup();
  }
}

uint32_t Sysfs::GpuInfo::clock_frequency_mhz() const {
  switch (gfx_target_version) {
  case 90008:
    return amdgpu::gpu_clock_mhz(rocjitsu::IsaFamily::Cdna1);
  case 90010:
    return amdgpu::gpu_clock_mhz(rocjitsu::IsaFamily::Cdna2);
  case 90400:
  case 90401:
  case 90402:
    return amdgpu::gpu_clock_mhz(rocjitsu::IsaFamily::Cdna3);
  case 90500:
    return amdgpu::gpu_clock_mhz(rocjitsu::IsaFamily::Cdna4);
  default:
    return amdgpu::gpu_clock_mhz(rocjitsu::IsaFamily::Invalid);
  }
}

namespace fs = std::filesystem;

namespace {

// HSA_HEAPTYPE_FRAME_BUFFER_{PUBLIC,PRIVATE} in libhsakmt's public types.
constexpr uint32_t kFramebufferPublicHeap = 1;
constexpr uint32_t kFramebufferPrivateHeap = 2;

/// @brief Create a process-tagged scratch directory under the XDG runtime root.
/// @details Replaces raw mkdtemp("/tmp/...") so synthetic sysfs trees live under
/// rpc_default_runtime_dir() (tmpfs, reaped at logout) and carry the owning PID
/// in their name (rocjitsu_<kind>_<pid>_XXXXXX) so reap_stale_sysfs_dirs() can
/// remove the trees an earlier SIGKILL/crash orphaned. Returns empty on failure.
/// @note The PID tag makes reaping best-effort, not exact: PID reuse means a
/// recycled-but-live PID can keep a genuinely-orphaned tree from being reaped (a
/// bounded leak until logout clears the tmpfs), and the mkdtemp XXXXXX suffix keeps
/// two same-PID generations from colliding. This matches the launcher reaper
/// (main.cpp reap_stale_runtime_dirs); the tmpfs backstop bounds any leak.
std::string make_tagged_dir(const char *kind) {
  std::error_code ec;
  std::string root = rpc_default_runtime_dir();
  // Fail closed on an empty root: an empty base would make tmpl "/rocjitsu_..._XXXXXX"
  // and try to mkdtemp scratch dirs in the filesystem root. rpc_default_runtime_dir()
  // already treats a set-but-empty $ROCJITSU_RUNTIME_DIR as unset; guard defensively.
  if (root.empty()) {
    return {};
  }
  // A client may change its working directory before the files are removed.
  root = fs::absolute(root, ec).string();
  if (ec) {
    return {};
  }
  // Errors from create_directories are intentionally not checked here: if the root
  // could not be created, mkdtemp below fails and returns empty, which both callers
  // already treat as "no synthetic tree" via an empty-string early return.
  fs::create_directories(root, ec);
  std::string tmpl = root + "/rocjitsu_" + kind + "_" + std::to_string(getpid()) + "_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char *dir = mkdtemp(buf.data());
  return dir ? std::string(dir) : std::string{};
}

/// @brief Remove orphaned rocjitsu_{drm,topology}_<pid>_* dirs of dead processes.
/// @details RAII cleanup (Sysfs::cleanup) only fires on graceful teardown; a
/// SIGKILL/OOM/crash leaks the scratch tree forever. This sweeps the runtime
/// root once per process, deleting any tagged dir whose embedded PID is no
/// longer alive (kill(pid, 0) == ESRCH). The live process's own dirs are kept.
void reap_stale_sysfs_dirs() {
  const std::string root = rpc_default_runtime_dir();
  if (root.empty()) {
    return;
  }
  visit_directory(AT_FDCWD, root.c_str(), [](int fd, const char *child) {
    const std::string name(child);
    if (name.rfind("rocjitsu_drm_", 0) != 0 && name.rfind("rocjitsu_topology_", 0) != 0 &&
        name.rfind("rocjitsu_guest_topology_", 0) != 0) {
      return;
    }
    // Extract the PID between the last two underscores: <prefix>_<pid>_<suffix>.
    auto suffix_us = name.rfind('_');
    if (suffix_us == std::string::npos || suffix_us == 0) {
      return;
    }
    auto pid_us = name.rfind('_', suffix_us - 1);
    if (pid_us == std::string::npos) {
      return;
    }
    std::string pid_str = name.substr(pid_us + 1, suffix_us - pid_us - 1);
    pid_t pid = 0;
    auto [ptr, perr] = std::from_chars(pid_str.data(), pid_str.data() + pid_str.size(), pid);
    if (perr != std::errc{} || ptr != pid_str.data() + pid_str.size() || pid <= 0) {
      return;
    }
    if (kill(pid, 0) == -1 && errno == ESRCH) {
      remove_generated_directory(fd, child);
    }
  });
}

// The debug-topology derivation (trap-debug capability/capability2/debug_prop
// per GFXIP) lives in kfd_topology.h so the DBG_TRAP GET_DEVICE_SNAPSHOT path
// and this sysfs topology generator share one source of truth.
using kmd::DebugTopology;

} // namespace

std::string make_guest_topology_dir() { return make_tagged_dir("guest_topology"); }

Sysfs::~Sysfs() { cleanup(); }

Sysfs::Sysfs(Sysfs &&other) noexcept
    : topology_dir_(std::move(other.topology_dir_)), drm_dir_(std::move(other.drm_dir_)),
      pending_files_(std::move(other.pending_files_)) {
  // Leave the moved-from object with no tree to remove in cleanup().
  other.topology_dir_.clear();
  other.drm_dir_.clear();
  other.pending_files_.clear();
}

Sysfs &Sysfs::operator=(Sysfs &&other) noexcept {
  if (this != &other) {
    cleanup();
    topology_dir_ = std::move(other.topology_dir_);
    drm_dir_ = std::move(other.drm_dir_);
    pending_files_ = std::move(other.pending_files_);
    other.topology_dir_.clear();
    other.drm_dir_.clear();
    other.pending_files_.clear();
  }
  return *this;
}

void Sysfs::queue_file(const std::string &path, const std::string &content) {
  pending_files_.push_back({path, content});
}

void Sysfs::make_dir(const std::string &path) {
  std::error_code error;
  fs::create_directories(path, error);
  if (error) {
    util::Logger::warn("Cannot generate topology directory '", path, "': ", error.message());
    generation_failed_ = true;
  }
}

void Sysfs::cleanup() {
  pending_files_.clear();
  remove_generated_files();
  topology_dir_.clear();
  drm_dir_.clear();
}

void Sysfs::remove_generated_files() const {
  retry_generated_tree_cleanup();
  if (!topology_dir_.empty()) {
    remove_generated_tree(topology_dir_);
  }
  if (!drm_dir_.empty()) {
    remove_generated_tree(drm_dir_);
  }
}

void Sysfs::setup_environment() {}

void Sysfs::write_generation_id() { queue_file(topology_dir_ + "/generation_id", "1\n"); }

void Sysfs::write_system_properties(uint32_t num_devices) {
  std::ostringstream ss;
  ss << "platform_oem 0\n"
        "platform_id 0\n"
        "platform_rev 0\n"
     << "num_devices " << num_devices << "\n";
  queue_file(topology_dir_ + "/system_properties", ss.str());
}

void Sysfs::write_cpu_node(const std::string &nodes_dir, uint32_t num_gpu_links) {
  std::string node_dir = nodes_dir + "/0";
  make_dir(node_dir);
  make_dir(node_dir + "/mem_banks/0");

  for (uint32_t i = 0; i < num_gpu_links; ++i) {
    make_dir(node_dir + "/io_links/" + std::to_string(i));
  }

  queue_file(node_dir + "/gpu_id", "0\n");
  // KFD publishes a name file for every topology node.
  queue_file(node_dir + "/name", "\n");

  long nproc = sysconf(_SC_NPROCESSORS_ONLN);
  if (nproc < 1) {
    nproc = 1;
  }

  long pages = sysconf(_SC_PHYS_PAGES);
  long page_size = sysconf(_SC_PAGE_SIZE);
  uint64_t total_ram = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);

  std::ostringstream props;
  props << "cpu_cores_count " << nproc << "\n"
        << "simd_count 0\n"
        << "mem_banks_count 1\n"
        << "caches_count 0\n"
        << "io_links_count " << num_gpu_links << "\n"
        << "cpu_core_id_base 0\n"
        << "simd_id_base 0\n"
        << "max_waves_per_simd 0\n"
        << "lds_size_in_kb 0\n"
        << "gds_size_in_kb 0\n"
        << "num_gws 0\n"
        << "wave_front_size 0\n"
        << "array_count 0\n"
        << "simd_arrays_per_engine 0\n"
        << "cu_per_simd_array 0\n"
        << "simd_per_cu 0\n"
        << "max_slots_scratch_cu 0\n"
        << "gfx_target_version 0\n"
        << "vendor_id 2\n"
        << "device_id 0\n"
        << "location_id 0\n"
        << "domain 0\n"
        << "drm_render_minor 0\n"
        << "hive_id 0\n"
        << "num_sdma_engines 0\n"
        << "num_sdma_xgmi_engines 0\n"
        << "num_sdma_queues_per_engine 0\n"
        << "num_cp_queues 0\n"
        << "max_engine_clk_fcompute 0\n"
        << "max_engine_clk_ccompute 3000\n"
        << "local_mem_size 0\n"
        << "fw_version 0\n"
        << "capability 0\n"
        << "sdma_fw_version 0\n"
        << "vram_public 0\n"
        << "vram_size 0\n";
  queue_file(node_dir + "/properties", props.str());

  std::ostringstream mem;
  mem << "heap_type 0\n"
      << "size_in_bytes " << total_ram << "\n"
      << "flags 0\n"
      << "width 0\n"
      << "mem_clk_max 0\n";
  queue_file(node_dir + "/mem_banks/0/properties", mem.str());

  for (uint32_t i = 0; i < num_gpu_links; ++i) {
    std::ostringstream link;
    link << "type 2\n"
         << "version_major 0\n"
         << "version_minor 0\n"
         << "node_from 0\n"
         << "node_to " << (i + 1) << "\n"
         << "weight 20\n"
         << "min_latency 0\n"
         << "max_latency 0\n"
         << "min_bandwidth 0\n"
         << "max_bandwidth 0\n"
         << "recommended_transfer_size 0\n"
         << "num_hops 1\n"
         << "flags 1\n";
    queue_file(node_dir + "/io_links/" + std::to_string(i) + "/properties", link.str());
  }
}

void Sysfs::write_gpu_node(const std::string &nodes_dir, uint32_t node_idx, const GpuInfo &gpu,
                           uint32_t total_gpus, PeerLinks peers) {
  std::string node_dir = nodes_dir + "/" + std::to_string(node_idx);
  make_dir(node_dir);
  make_dir(node_dir + "/mem_banks/0");
  const uint64_t visible_vram = std::min(gpu.visible_vram_size, gpu.local_mem_size);
  const bool fully_visible = visible_vram == gpu.local_mem_size && visible_vram != 0;
  make_dir(node_dir + "/caches/0");
  make_dir(node_dir + "/caches/1");

  // IO link 0 reaches the CPU. Peer links require an executable route.
  const bool xgmi = peers == PeerLinks::LegacyXgmi;
  const uint32_t num_io_links = xgmi ? total_gpus : 1;
  for (uint32_t i = 0; i < num_io_links; ++i) {
    make_dir(node_dir + "/io_links/" + std::to_string(i));
  }

  std::ostringstream gpu_id;
  gpu_id << gpu.gpu_id << "\n";
  queue_file(node_dir + "/gpu_id", gpu_id.str());
  queue_file(node_dir + "/name", gpu.marketing_name + "\n");

  const DebugTopology topology =
      kmd::effective_topology_for(gpu.gfx_target_version, gpu.capability, gpu.capability2,
                                  gpu.debug_prop, gpu.revision_id, gpu.backend_debugging);

  const uint32_t p2p_links = peers == PeerLinks::None ? 0 : total_gpus - 1;

  // array_count is the one geometry property KFD reports per node rather than
  // per XCC: node_show() emits node_props.array_count * NUM_XCC, while
  // simd_arrays_per_engine and cu_per_simd_array stay per-XCC. The DBG_TRAP
  // device snapshot passes the unscaled value through instead (kfd_debug.c),
  // which is why the two paths report different numbers for the same property.
  // Normalize once (GpuInfo::effective_num_xcc) so array_count and the num_xcc
  // property cannot disagree.
  const uint32_t num_xcc = gpu.effective_num_xcc();
  const uint32_t node_array_count = gpu.array_count_per_xcc() * num_xcc;

  std::ostringstream props;
  props << "cpu_cores_count 0\n"
        << "simd_count " << gpu.simd_count << "\n"
        << "mem_banks_count 1\n"
        << "caches_count 2\n"
        << "io_links_count " << num_io_links << "\n"
        << "p2p_links_count " << p2p_links << "\n"
        << "cpu_core_id_base 0\n"
        << "simd_id_base 2147487744\n"
        << "max_waves_per_simd " << gpu.max_waves_per_simd << "\n"
        << "lds_size_in_kb " << gpu.lds_size_kb << "\n"
        << "gds_size_in_kb 0\n"
        << "num_gws 64\n"
        << "wave_front_size " << gpu.wave_front_size << "\n"
        << "array_count " << node_array_count << "\n"
        << "simd_arrays_per_engine " << gpu.effective_arrays_per_engine() << "\n"
        << "cu_per_simd_array " << gpu.num_cu_per_sh << "\n"
        << "simd_per_cu " << gpu.simd_per_cu << "\n"
        << "max_slots_scratch_cu " << gpu.max_slots_scratch_cu << "\n"
        << "gfx_target_version " << gpu.gfx_target_version << "\n"
        << "vendor_id " << gpu.vendor_id << "\n"
        << "device_id " << gpu.device_id << "\n"
        << "location_id " << gpu.location_id << "\n"
        << "domain " << gpu.domain << "\n"
        << "drm_render_minor " << gpu.drm_render_minor << "\n"
        << "hive_id " << gpu.hive_id << "\n"
        << "num_sdma_engines " << gpu.num_sdma_engines << "\n"
        << "num_sdma_xgmi_engines " << gpu.num_sdma_xgmi_engines << "\n"
        << "num_sdma_queues_per_engine " << gpu.num_sdma_queues_per_engine << "\n"
        << "num_cp_queues " << gpu.num_cp_queues << "\n"
        << "cwsr_size " << gpu.context_save_size << "\n"
        << "ctl_stack_size " << gpu.control_stack_size << "\n"
        << "max_engine_clk_fcompute " << gpu.max_engine_clk_fcompute << "\n"
        << "max_engine_clk_ccompute 0\n"
        << "local_mem_size " << gpu.local_mem_size << "\n"
        << "fw_version " << gpu.fw_version << "\n"
        << "capability " << topology.capability << "\n"
        << "capability2 " << topology.capability2 << "\n"
        << "debug_prop " << topology.debug_prop << "\n"
        << "sdma_fw_version " << gpu.sdma_fw_version << "\n"
        << "unique_id " << gpu.unique_id << "\n"
        << "num_xcc " << num_xcc << "\n"
        << "vram_public " << fully_visible << "\n"
        << "vram_size " << gpu.local_mem_size << "\n";

  if (gpu.family_id > 0) {
    props << "family_id " << gpu.family_id << "\n";
  }

  queue_file(node_dir + "/properties", props.str());

  const auto write_bank = [&](uint32_t index, uint32_t heap_type, uint64_t size) {
    const std::string bank_dir = node_dir + "/mem_banks/" + std::to_string(index);
    std::ostringstream mem;
    mem << "heap_type " << heap_type << "\n"
        << "size_in_bytes " << size << "\n"
        << "flags 0\n"
        << "width " << gpu.mem_width << "\n"
        << "mem_clk_max " << gpu.mem_clk_max << "\n";
    queue_file(bank_dir + "/properties", mem.str());
    queue_file(bank_dir + "/used_memory", "0\n");
  };
  // KFD publishes one framebuffer bank for the entire allocation pool.
  // The separate DRM attribute reports the CPU-visible byte count.
  write_bank(0, fully_visible ? kFramebufferPublicHeap : kFramebufferPrivateHeap,
             gpu.local_mem_size);

  std::ostringstream l1;
  l1 << "processor_id_low 0\n"
     << "level 1\n"
     << "size " << gpu.l1_size_kb << "\n"
     << "cache_line_size " << gpu.l1_line_size << "\n"
     << "cache_lines_per_tag 1\n"
     << "association " << gpu.l1_assoc << "\n"
     << "latency 0\n"
     << "type 9\n"
     << "sibling_map 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n";
  queue_file(node_dir + "/caches/0/properties", l1.str());

  std::ostringstream l2;
  l2 << "processor_id_low 0\n"
     << "level 2\n"
     << "size " << gpu.l2_size_kb << "\n"
     << "cache_line_size " << gpu.l2_line_size << "\n"
     << "cache_lines_per_tag 1\n"
     << "association " << gpu.l2_assoc << "\n"
     << "latency 0\n"
     << "type 9\n"
     << "sibling_map 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n";
  queue_file(node_dir + "/caches/1/properties", l2.str());

  // IO link 0: GPU → CPU (PCIe, type 2)
  {
    std::ostringstream link;
    link << "type 2\n"
         << "version_major 0\n"
         << "version_minor 0\n"
         << "node_from " << node_idx << "\n"
         << "node_to 0\n"
         << "weight 20\n"
         << "min_latency 0\n"
         << "max_latency 0\n"
         << "min_bandwidth 0\n"
         << "max_bandwidth 0\n"
         << "recommended_transfer_size 0\n"
         << "num_hops 1\n"
         << "flags 1\n";
    queue_file(node_dir + "/io_links/0/properties", link.str());
  }

  // libhsakmt appends p2p_links to the CPU IO link. Only legacy XGMI
  // discovery also lists GPU peers under io_links.
  for (uint32_t index = 0; index < p2p_links; ++index) {
    const uint32_t peer = index + 1 < node_idx ? index + 1 : index + 2;
    // libhsakmt exposes the recommendation to explicit queue users. ROCr
    // must skip this link when deciding whether arbitrary BOs support P2P.
    constexpr uint32_t pcie_flags = HSA_IOLINK_FLAGS_ENABLED | HSA_IOLINK_FLAGS_NON_COHERENT |
                                    HSA_IOLINK_FLAGS_NO_PEER_TO_PEER_DMA |
                                    HSA_IOLINK_FLAGS_NO_ATOMICS_32_BIT |
                                    HSA_IOLINK_FLAGS_NO_ATOMICS_64_BIT;
    std::ostringstream link;
    link << "type " << (xgmi ? HSA_IOLINK_TYPE_XGMI : HSA_IOLINK_TYPE_PCIEXPRESS) << "\n"
         << "version_major 0\n"
         << "version_minor 0\n"
         << "node_from " << node_idx << "\n"
         << "node_to " << peer << "\n"
         << "weight " << (xgmi ? 15 : 20) << "\n"
         << "min_latency 0\n"
         << "max_latency 0\n"
         << "min_bandwidth " << (xgmi ? 50000 : 0) << "\n"
         << "max_bandwidth " << (xgmi ? 50000 : 0) << "\n"
         << "recommended_transfer_size 0\n"
         << "num_hops 1\n"
         << "flags " << (xgmi ? HSA_IOLINK_FLAGS_ENABLED : pcie_flags) << "\n";
    if (xgmi) {
      queue_file(node_dir + "/io_links/" + std::to_string(index + 1) + "/properties", link.str());
    } else {
      // Prefer engine 1 for peers so that self-copies on engine 0 stay independent.
      link << "recommended_sdma_engine_id_mask " << (gpu.num_sdma_engines > 1 ? 2 : 1) << "\n";
    }
    const std::string path = node_dir + "/p2p_links/" + std::to_string(index);
    make_dir(path);
    queue_file(path + "/properties", link.str());
  }
}

void Sysfs::write_drm_tree(const std::vector<GpuInfo> &gpus) {
  drm_dir_ = make_tagged_dir("drm");
  if (drm_dir_.empty()) {
    generation_failed_ = true;
    return;
  }

  for (size_t i = 0; i < gpus.size(); ++i) {
    auto &gpu = gpus[i];
    uint32_t render_minor = gpu.drm_render_minor;
    std::string render_name = "renderD" + std::to_string(render_minor);
    std::string card_name = "card" + std::to_string(i);

    std::ostringstream vendor_hex, device_hex, revision_hex;
    vendor_hex << "0x" << std::hex << gpu.vendor_id << "\n";
    device_hex << "0x" << std::hex << gpu.device_id << "\n";
    revision_hex << "0x" << std::hex << std::setw(2) << std::setfill('0') << gpu.pci_revision_id
                 << "\n";

    uint32_t bus = (gpu.location_id >> 8) & 0xFF;
    uint32_t dev = (gpu.location_id >> 3) & 0x1F;
    uint32_t func = gpu.location_id & 0x7;
    std::ostringstream uevent;
    uevent << "DRIVER=amdgpu\n"
           << std::hex << std::uppercase << "PCI_ID=" << std::setw(4) << std::setfill('0')
           << gpu.vendor_id << ":" << std::setw(4) << std::setfill('0') << gpu.device_id << "\n"
           << std::dec << "PCI_SLOT_NAME=" << std::setw(4) << std::setfill('0') << std::hex
           << gpu.domain << ":" << std::setw(2) << std::setfill('0') << bus << ":" << std::setw(2)
           << std::setfill('0') << dev << "." << func << "\n";

    // Both DRM nodes belong to the same PCI device. Share its attributes while
    // keeping the card and render node directories and dev_dri files distinct.
    const std::string device_dir = drm_dir_ + "/" + render_name + "/device";
    make_dir(device_dir + "/drm/" + card_name);
    make_dir(device_dir + "/drm/" + render_name);
    queue_file(device_dir + "/vendor", vendor_hex.str());
    queue_file(device_dir + "/device", device_hex.str());
    queue_file(device_dir + "/uevent", uevent.str());
    // drmParseSubsystemType does readlink("subsystem") then strncmp for "/pci"
    std::error_code error;
    fs::create_symlink("../../../bus/pci", device_dir + "/subsystem", error);
    if (error) {
      util::Logger::warn("Cannot generate topology symlink: ", error.message());
      generation_failed_ = true;
    }
    // drmParsePciDeviceInfo reads all five files; missing any causes -ENODEV
    queue_file(device_dir + "/revision", revision_hex.str());
    queue_file(device_dir + "/subsystem_vendor", vendor_hex.str());
    queue_file(device_dir + "/subsystem_device", device_hex.str());
    // Match DRM's memory-size attributes so runtime topology readers can
    // discover local and CPU-visible VRAM through the sysfs overlay.
    queue_file(device_dir + "/mem_info_vram_total", std::to_string(gpu.local_mem_size) + "\n");
    queue_file(device_dir + "/mem_info_vis_vram_total",
               std::to_string(gpu.visible_vram_size) + "\n");
    for (const auto &block : gpu.ip_versions) {
      std::string instance_dir =
          device_dir + "/ip_discovery/die/0/" + std::to_string(block.hardware_id) + "/0";
      make_dir(instance_dir);
      queue_file(instance_dir + "/major", std::to_string(block.major) + "\n");
      queue_file(instance_dir + "/minor", std::to_string(block.minor) + "\n");
      queue_file(instance_dir + "/revision", std::to_string(block.revision) + "\n");
    }

    const std::string card_dir = drm_dir_ + "/" + card_name;
    make_dir(card_dir);
    fs::create_directory_symlink("../" + render_name + "/device", card_dir + "/device", error);
    if (error) {
      util::Logger::warn("Cannot generate card device link: ", error.message());
      generation_failed_ = true;
    }
  }

  // Queue version before the empty dev_dri nodes so all nonempty files share one keeper connection.
  queue_file(drm_dir_ + "/version", "drm 1.1.0\n");

  make_dir(drm_dir_ + "/dev_dri");
  for (size_t i = 0; i < gpus.size(); ++i) {
    auto &gpu = gpus[i];
    queue_file(drm_dir_ + "/dev_dri/card" + std::to_string(i), "");
    queue_file(drm_dir_ + "/dev_dri/renderD" + std::to_string(gpu.drm_render_minor), "");
  }
}

std::string Sysfs::generate(const GpuInfo &gpu) { return generate(std::vector<GpuInfo>{gpu}); }

std::string Sysfs::generate(const std::vector<GpuInfo> &gpus, PeerLinks peers) {
  cleanup();
  generation_failed_ = false;
  metadata_limited_ = false;

  static std::once_flag reap_once;
  std::call_once(reap_once, reap_stale_sysfs_dirs);

  topology_dir_ = make_tagged_dir("topology");
  if (topology_dir_.empty()) {
    return {};
  }

  if (!gpus.empty()) {
    gpu_info_ = gpus[0];
  }

  auto num_gpus = static_cast<uint32_t>(gpus.size());

  write_generation_id();
  write_system_properties(1 + num_gpus);

  std::string nodes_dir = topology_dir_ + "/nodes";
  make_dir(nodes_dir);

  write_cpu_node(nodes_dir, num_gpus);
  for (uint32_t i = 0; i < num_gpus; ++i) {
    write_gpu_node(nodes_dir, i + 1, gpus[i], num_gpus, peers);
  }

  write_drm_tree(gpus);
  if (generation_failed_) {
    cleanup();
    return {};
  }

  // Publish only after all files have been populated. Reuse a temporary helper
  // connection for the tree without retaining application file descriptors.
  create_backing_files(pending_files_);
  generation_failed_ = std::ranges::any_of(pending_files_, &BackingFile::error);
  if (generation_failed_) {
    rlimit limit{};
    metadata_limited_ = getrlimit(RLIMIT_FSIZE, &limit) == 0 && limit.rlim_max != RLIM_INFINITY &&
                        std::ranges::all_of(pending_files_, [](const BackingFile &file) {
                          return !file.error || file.error == EFBIG;
                        });
    // Even writing the diagnostic to a redirected stderr can raise
    // SIGXFSZ. Let consumers that require discovery report the failure.
    if (!metadata_limited_) {
      for (const BackingFile &file : pending_files_) {
        if (file.error) {
          util::Logger::warn("Cannot generate topology file '", file.path,
                             "': ", std::strerror(file.error));
        }
      }
    }
    cleanup();
  }
  pending_files_.clear();
  return topology_dir_;
}

Sysfs::GpuInfo gpu_info_from_config(const config::KfdDeviceConfig &dev, uint32_t num_xcc,
                                    const config::PciDeviceConfig &pci, bool publish_peer_links) {
  Sysfs::GpuInfo gpu{};
  gpu.gpu_id = dev.gpu_id;
  gpu.gfx_target_version = dev.gfx_target_version;
  gpu.vendor_id = dev.vendor_id;
  gpu.device_id = dev.device_id;
  gpu.family_id = dev.family_id;
  gpu.unique_id = dev.unique_id;
  gpu.location_id = dev.location_id;
  gpu.domain = dev.domain;
  gpu.hive_id = dev.hive_id;
  gpu.capability = dev.capability;
  gpu.capability2 = dev.capability2;
  gpu.debug_prop = dev.debug_prop;
  gpu.drm_render_minor = dev.drm_render_minor;
  gpu.marketing_name = dev.marketing_name;
  gpu.ip_versions = dev.ip_versions;
  gpu.revision_id = dev.revision_id;
  gpu.pci_revision_id = dev.pci_revision_id;
  gpu.simd_count = dev.simd_count;
  gpu.max_waves_per_simd = dev.max_waves_per_simd;
  gpu.num_shader_engines = dev.num_shader_engines;
  gpu.num_shader_arrays_per_engine = dev.num_shader_arrays_per_engine;
  gpu.num_cu_per_sh = dev.num_cu_per_sh;
  gpu.simd_per_cu = dev.simd_per_cu;
  gpu.wave_front_size = dev.wave_front_size;
  gpu.max_slots_scratch_cu = dev.max_slots_scratch_cu;
  gpu.local_mem_size = dev.local_mem_size;
  // The KFD, DRM, RPC, and C API views share one clamped visible extent.
  // The PCI front end still resolves its own default BAR independently.
  gpu.visible_vram_size = std::min(
      pci.vram_aperture_bytes ? pci.vram_aperture_bytes : dev.local_mem_size, dev.local_mem_size);
  const auto context = kmd::cwsr_capacity_for_device(dev, num_xcc);
  gpu.control_stack_size = context.control_stack_size;
  gpu.context_save_size = context.context_save_size;
  gpu.vram_type = dev.vram_type;
  gpu.lds_size_kb = dev.lds_size_kb;
  gpu.mem_width = dev.mem_width;
  gpu.mem_clk_max = dev.mem_clk_max;
  gpu.l1_size_kb = dev.l1_size_kb;
  gpu.l1_line_size = dev.l1_line_size;
  gpu.l1_assoc = dev.l1_assoc;
  gpu.l2_size_kb = dev.l2_size_kb;
  gpu.l2_line_size = dev.l2_line_size;
  gpu.l2_assoc = dev.l2_assoc;
  gpu.num_sdma_engines = dev.num_sdma_engines;
  gpu.num_sdma_xgmi_engines = dev.num_sdma_xgmi_engines;
  gpu.num_sdma_queues_per_engine = dev.num_sdma_queues_per_engine;
  gpu.num_cp_queues = dev.num_cp_queues;
  gpu.max_engine_clk_fcompute = dev.max_engine_clk_fcompute;
  gpu.num_xcc = num_xcc;
  if (!publish_peer_links) {
    // Executable manifest routes model local effects, but they do not
    // establish native XGMI discovery through the stock driver. Keep the
    // KFD metadata that ROCr uses to infer that path conservative.
    gpu.hive_id = 0;
    gpu.num_sdma_xgmi_engines = 0;
  }
  return gpu;
}

} // namespace rocjitsu
