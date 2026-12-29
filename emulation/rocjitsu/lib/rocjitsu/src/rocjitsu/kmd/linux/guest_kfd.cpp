// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/guest_kfd.h"

#include "rocjitsu/kmd/linux/amdgpu_properties.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/rpc.h"

#include "util/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kRealTopologyPaths[] = {
    "/sys/devices/virtual/kfd/kfd/topology",
    "/sys/class/kfd/kfd/topology",
};
constexpr uint64_t kGuestSyntheticMmapType = 0x1ULL << KFD_MMAP_TYPE_SHIFT;
constexpr uint64_t kGuestSyntheticMmapPayloadMask = (1ULL << KFD_MMAP_TYPE_SHIFT) - 1;

std::optional<std::string> read_text_file(const fs::path &path) {
  const std::string path_str = path.string();
  auto &real = libc_passthrough();
  PrivateKfdFd fd_owner(PrivateKfdFd::Mode::Busy);
  const int fd = fd_owner.ensure(
      [&] { return real.openat(AT_FDCWD, path_str.c_str(), O_RDONLY | O_CLOEXEC); });
  if (fd < 0) {
    return {};
  }

  std::string out;
  std::array<char, 4096> buffer{};
  for (;;) {
    ssize_t n = real.read(fd, buffer.data(), buffer.size());
    if (n == 0) {
      break;
    }
    if (n < 0) {
      return {};
    }
    out.append(buffer.data(), static_cast<size_t>(n));
  }
  return out;
}

bool write_text_file(const fs::path &path, const std::string &text) {
  const std::string path_str = path.string();
  auto &real = libc_passthrough();
  PrivateKfdFd fd_owner(PrivateKfdFd::Mode::Busy);
  const int fd = fd_owner.ensure([&] {
    return real.openat(AT_FDCWD, path_str.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  });
  if (fd < 0) {
    return false;
  }

  const char *cursor = text.data();
  size_t remaining = text.size();
  while (remaining > 0) {
    ssize_t written = real.write(fd, cursor, remaining);
    if (written <= 0) {
      return false;
    }
    cursor += written;
    remaining -= static_cast<size_t>(written);
  }
  return fd_owner.close_with([&] { return real.close(fd); }) == 0;
}

uint32_t read_u32_property(const fs::path &path, std::string_view key, uint32_t fallback) {
  std::istringstream input(read_text_file(path).value_or(""));
  std::string name;
  uint64_t value = 0;
  while (input >> name >> value) {
    if (name == key) {
      return static_cast<uint32_t>(value);
    }
  }
  return fallback;
}

std::string set_property(std::string text, std::string_view key, uint64_t value) {
  std::istringstream input(text);
  std::ostringstream output;
  std::string line;
  bool replaced = false;
  while (std::getline(input, line)) {
    if (line.starts_with(key) && line.size() > key.size() && line[key.size()] == ' ') {
      output << key << " " << value << "\n";
      replaced = true;
    } else {
      output << line << "\n";
    }
  }
  if (!replaced) {
    output << key << " " << value << "\n";
  }
  return output.str();
}

std::optional<uint32_t> read_u32_file(const fs::path &path) {
  std::istringstream in(read_text_file(path).value_or(""));
  uint32_t value = 0;
  if (!(in >> value)) {
    return std::nullopt;
  }
  return value;
}

struct NumericDirs {
  uint32_t count = 0;
  uint32_t max_id = 0;
};

std::optional<NumericDirs> numeric_dirs(const fs::path &dir) {
  NumericDirs result;
  const std::string dir_str = dir.string();
  auto &real = libc_passthrough();
  // Host validation can run with GuestKfd::mutex_ held. Going through the
  // interposed directory functions for real sysfs would re-enter
  // redirect_sysfs_path(), which takes the same mutex.
  PrivateKfdFd owner(PrivateKfdFd::Mode::Busy);
  const int fd = owner.ensure([&] {
    return real.openat(AT_FDCWD, dir_str.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0);
  });
  DIR *stream = fd >= 0 ? fdopendir(fd) : nullptr;
  if (!stream) {
    return std::nullopt;
  }

  bool ok = true;
  for (;;) {
    errno = 0;
    const auto *entry = real.readdir(stream);
    if (!entry) {
      ok = errno == 0;
      break;
    }
    std::string_view name(entry->d_name);
    uint32_t id = 0;
    auto [ptr, err] = std::from_chars(name.data(), name.data() + name.size(), id);
    if (err != std::errc{} || ptr != name.data() + name.size()) {
      continue;
    }
    struct stat st {};
    if (real.stat((dir / name).c_str(), &st) != 0 || id == UINT32_MAX) {
      ok = false;
      break;
    }
    if (S_ISDIR(st.st_mode)) {
      ++result.count;
      result.max_id = std::max(result.max_id, id);
    }
  }
  if (owner.close_with([&] { return real.closedir(stream); }) != 0 || !ok) {
    return std::nullopt;
  }
  return result;
}

bool gpu_id_matches_isa_in_topology(const fs::path &topology_root, uint32_t gpu_id,
                                    std::string_view host_isa) {
  std::optional<uint32_t> target_version = kmd::gfx_target_version_from_name(host_isa);
  if (!target_version) {
    return false;
  }

  fs::path nodes_dir = topology_root / "nodes";
  const uint32_t max_node = numeric_dirs(nodes_dir).value_or(NumericDirs{}).max_id;
  for (uint32_t node_id = 1; node_id <= max_node; ++node_id) {
    fs::path node_dir = nodes_dir / std::to_string(node_id);
    if (read_u32_file(node_dir / "gpu_id") != gpu_id) {
      continue;
    }
    return read_u32_property(node_dir / "properties", "gfx_target_version", 0) == *target_version;
  }
  return false;
}

bool real_gpu_id_matches_isa(uint32_t gpu_id, std::string_view host_isa) {
  for (std::string_view topology_path : kRealTopologyPaths) {
    if (gpu_id_matches_isa_in_topology(fs::path(topology_path), gpu_id, host_isa)) {
      return true;
    }
  }
  return false;
}

std::string io_link_to_cpu(uint32_t node_from) {
  std::ostringstream link;
  link << "type 2\n"
       << "version_major 0\n"
       << "version_minor 0\n"
       << "node_from " << node_from << "\n"
       << "node_to 0\n"
       << "weight 20\n"
       << "min_latency 0\n"
       << "max_latency 0\n"
       << "min_bandwidth 0\n"
       << "max_bandwidth 0\n"
       << "recommended_transfer_size 0\n"
       << "num_hops 1\n"
       << "flags 1\n";
  return link.str();
}

std::string io_link_from_cpu(uint32_t node_to) {
  std::ostringstream link;
  link << "type 2\n"
       << "version_major 0\n"
       << "version_minor 0\n"
       << "node_from 0\n"
       << "node_to " << node_to << "\n"
       << "weight 20\n"
       << "min_latency 0\n"
       << "max_latency 0\n"
       << "min_bandwidth 0\n"
       << "max_bandwidth 0\n"
       << "recommended_transfer_size 0\n"
       << "num_hops 1\n"
       << "flags 1\n";
  return link.str();
}

uint32_t choose_render_minor(uint32_t requested) {
  constexpr uint32_t kRenderMinorBegin = 128;
  constexpr uint32_t kRenderMinorEnd = 192;
  auto available = [](uint32_t minor) {
    return !fs::exists("/sys/class/drm/renderD" + std::to_string(minor)) &&
           !fs::exists("/dev/dri/renderD" + std::to_string(minor));
  };

  if (requested >= kRenderMinorBegin && requested < kRenderMinorEnd && available(requested)) {
    return requested;
  }
  for (uint32_t minor = kRenderMinorBegin; minor < kRenderMinorEnd; ++minor) {
    if (available(minor)) {
      return minor;
    }
  }
  return (requested >= kRenderMinorBegin && requested < kRenderMinorEnd) ? requested
                                                                         : kRenderMinorEnd - 1;
}

uint64_t synthetic_mmap_offset_for_handle(uint64_t handle, uint64_t handle_base) {
  // KFD allocation mmap offsets normally use type 0. Use the otherwise unused
  // type-1 top-bit pattern for guest-only allocations, and keep a private set
  // of emitted offsets so GuestKfd::mmap() can reject only offsets it created.
  const uint64_t ordinal = handle - handle_base + 1;
  return kGuestSyntheticMmapType | ((ordinal << 12) & kGuestSyntheticMmapPayloadMask);
}

bool passthrough_lstat(const std::string &path, struct stat *st) {
  return libc_passthrough().lstat(path.c_str(), st) == 0;
}

bool passthrough_copy_file(const std::string &src, const std::string &dst) {
  auto &real = libc_passthrough();
  PrivateKfdFd in_owner(PrivateKfdFd::Mode::Busy);
  const int in =
      in_owner.ensure([&] { return real.openat(AT_FDCWD, src.c_str(), O_RDONLY | O_CLOEXEC); });
  if (in < 0) {
    return false;
  }

  std::error_code ec;
  fs::create_directories(fs::path(dst).parent_path(), ec);
  if (ec) {
    return false;
  }

  PrivateKfdFd out_owner(PrivateKfdFd::Mode::Busy);
  const int out = out_owner.ensure([&] {
    return real.openat(AT_FDCWD, dst.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  });
  if (out < 0) {
    return false;
  }

  std::array<char, 4096> buffer{};
  for (;;) {
    ssize_t n = real.read(in, buffer.data(), buffer.size());
    if (n == 0) {
      break;
    }
    if (n < 0) {
      return false;
    }
    char *p = buffer.data();
    ssize_t remaining = n;
    while (remaining > 0) {
      ssize_t written = real.write(out, p, static_cast<size_t>(remaining));
      if (written <= 0) {
        return false;
      }
      p += written;
      remaining -= written;
    }
  }

  return out_owner.close_with([&] { return real.close(out); }) == 0;
}

} // namespace

/// @brief Generated topology overlay containing host KFD nodes plus one guest node.
///
/// @details The overlay is private to GuestKfd because it is an implementation
/// detail of guest discovery. It copies the real host topology from sysfs, then
/// appends a guest GPU node generated from the configured KFD identity. Only KFD
/// topology paths and the guest DRM render node are redirected to this overlay;
/// host DRM paths remain real so ROCR can still create a host agent and execute
/// on it.
class GuestKfd::TopologyOverlay {
public:
  /// @brief Construct an empty overlay.
  TopologyOverlay() = default;

  /// @brief Remove any generated overlay directories owned by this instance.
  ~TopologyOverlay();

  /// @brief Overlays own temporary filesystem state and cannot be copied.
  TopologyOverlay(const TopologyOverlay &) = delete;

  /// @brief Overlays own temporary filesystem state and cannot be copied.
  TopologyOverlay &operator=(const TopologyOverlay &) = delete;

  /// @brief Build the overlay from the current host sysfs topology.
  /// @param guest Synthetic guest GPU properties to append.
  /// @param host_topology_path Optional path to a generated simulated-host topology root.
  /// @returns true when topology and guest DRM paths are ready.
  bool generate(const Sysfs::GpuInfo &guest, const std::string &host_topology_path = {});

  /// @brief Remove generated overlay directories.
  void cleanup();

  /// @brief Generated KFD topology root.
  [[nodiscard]] const std::string &topology_path() const { return topology_dir_; }

  /// @brief Generated DRM root containing the guest render node.
  [[nodiscard]] const std::string &guest_drm_path() const { return guest_drm_dir_; }

  /// @brief Synthetic topology node ID assigned to the guest GPU.
  [[nodiscard]] uint32_t guest_node_id() const { return guest_node_id_; }

private:
  /// @brief Copy a host sysfs subtree into the generated overlay.
  bool copy_tree(const std::string &src, const std::string &dst);

  /// @brief Copy a simulated topology path or the first available real KFD topology.
  bool copy_host_topology(const std::string &host_topology_path);

  /// @brief Generate the appended guest KFD node and guest DRM metadata.
  bool copy_guest_node(const Sysfs::GpuInfo &guest);

  /// @brief Patch aggregate topology files after appending the guest node.
  bool patch_topology_files();

  std::string topology_dir_;
  std::string guest_drm_dir_;
  Sysfs guest_sysfs_;
  uint32_t guest_node_id_ = 0;
};

GuestKfd::TopologyOverlay::~TopologyOverlay() { cleanup(); }

bool GuestKfd::TopologyOverlay::copy_tree(const std::string &src, const std::string &dst) {
  std::error_code ec;
  fs::create_directories(dst, ec);
  if (ec) {
    return false;
  }

  auto &real = libc_passthrough();
  PrivateKfdFd owner(PrivateKfdFd::Mode::Busy);
  const int fd = owner.ensure(
      [&] { return real.openat(AT_FDCWD, src.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0); });
  DIR *dir = fd >= 0 ? fdopendir(fd) : nullptr;
  if (!dir) {
    return false;
  }

  bool ok = true;
  for (;;) {
    errno = 0;
    struct dirent *entry = real.readdir(dir);
    if (!entry) {
      ok = errno == 0;
      break;
    }

    std::string name = entry->d_name;
    if (name == "." || name == "..") {
      continue;
    }

    std::string child_src = src + "/" + name;
    std::string child_dst = dst + "/" + name;
    struct stat st {};
    if (!passthrough_lstat(child_src, &st)) {
      ok = false;
      break;
    }

    if (S_ISDIR(st.st_mode)) {
      if (!copy_tree(child_src, child_dst)) {
        ok = false;
        break;
      }
      continue;
    }
    if (S_ISLNK(st.st_mode)) {
      std::array<char, 4096> link_target{};
      ssize_t n = real.readlink_fn(child_src.c_str(), link_target.data(), link_target.size() - 1);
      if (n <= 0 || static_cast<size_t>(n) >= link_target.size() - 1) {
        ok = false;
        break;
      }
      fs::create_symlink(link_target.data(), child_dst, ec);
      if (ec) {
        ok = false;
        break;
      }
      continue;
    }

    if (!passthrough_copy_file(child_src, child_dst)) {
      ok = false;
      break;
    }
  }
  if (owner.close_with([&] { return real.closedir(dir); }) != 0) {
    ok = false;
  }
  return ok;
}

bool GuestKfd::TopologyOverlay::copy_host_topology(const std::string &host_topology_path) {
  if (!host_topology_path.empty()) {
    return copy_tree(host_topology_path, topology_dir_);
  }

  for (std::string_view topology_path : kRealTopologyPaths) {
    if (copy_tree(std::string(topology_path), topology_dir_)) {
      return true;
    }

    // If the first topology root is absent or only partially copyable, reset
    // the destination before trying the alternate root. This mirrors the
    // launcher/HSA-hook discovery policy without mixing trees from two roots.
    remove_generated_tree(topology_dir_);
    topology_dir_ = make_guest_topology_dir();
    if (topology_dir_.empty()) {
      return false;
    }
  }
  return false;
}

bool GuestKfd::TopologyOverlay::copy_guest_node(const Sysfs::GpuInfo &guest) {
  if (guest_sysfs_.generate(guest).empty()) {
    return false;
  }
  guest_drm_dir_ = guest_sysfs_.drm_path();

  fs::path nodes_dir = fs::path(topology_dir_) / "nodes";
  const auto host = numeric_dirs(nodes_dir);
  if (!host || !host->count) {
    return false;
  }
  guest_node_id_ = host->max_id + 1;
  return copy_tree(fs::path(guest_sysfs_.path()) / "nodes" / "1",
                   nodes_dir / std::to_string(guest_node_id_));
}

bool GuestKfd::TopologyOverlay::patch_topology_files() {
  fs::path root = topology_dir_;
  fs::path nodes_dir = root / "nodes";
  fs::path cpu_props = nodes_dir / "0" / "properties";
  fs::path system_props = root / "system_properties";
  fs::path guest_props = nodes_dir / std::to_string(guest_node_id_) / "properties";
  fs::path guest_link =
      nodes_dir / std::to_string(guest_node_id_) / "io_links" / "0" / "properties";

  const auto nodes = numeric_dirs(nodes_dir);
  std::error_code ec;
  const auto links_dir = nodes_dir / "0" / "io_links";
  fs::create_directories(links_dir, ec);
  if (ec) {
    return false;
  }
  const auto links = numeric_dirs(links_dir);
  const auto cpu = read_text_file(cpu_props);
  const auto system = read_text_file(system_props);
  const auto guest = read_text_file(guest_props);
  if (!nodes || !links || !cpu || !system || !guest) {
    return false;
  }
  const auto new_cpu_link = links_dir / std::to_string(links->count);
  if (!fs::create_directory(new_cpu_link, ec)) {
    return false;
  }
  return write_text_file(system_props, set_property(*system, "num_devices", nodes->count)) &&
         write_text_file(nodes_dir / "0" / "gpu_id", "0\n") &&
         write_text_file(cpu_props, set_property(*cpu, "io_links_count", links->count + 1)) &&
         write_text_file(new_cpu_link / "properties", io_link_from_cpu(guest_node_id_)) &&
         write_text_file(guest_props, set_property(*guest, "io_links_count", 1)) &&
         write_text_file(guest_link, io_link_to_cpu(guest_node_id_));
}

bool GuestKfd::TopologyOverlay::generate(const Sysfs::GpuInfo &guest,
                                         const std::string &host_topology_path) {
  cleanup();
  topology_dir_ = make_guest_topology_dir();
  if (topology_dir_.empty()) {
    return false;
  }
  if (!copy_host_topology(host_topology_path)) {
    cleanup();
    return false;
  }
  if (!copy_guest_node(guest) || !patch_topology_files()) {
    cleanup();
    return false;
  }
  return true;
}

void GuestKfd::TopologyOverlay::cleanup() {
  if (!topology_dir_.empty()) {
    remove_generated_tree(topology_dir_);
    topology_dir_.clear();
  }
  guest_drm_dir_.clear();
  guest_node_id_ = 0;
  guest_sysfs_.cleanup();
}

GuestKfd::GuestKfd(config::DbtGuestConfig config, LinuxKfd *execution_driver)
    : config_(std::move(config)), execution_driver_(execution_driver),
      overlay_(std::make_unique<TopologyOverlay>()),
      owns_execution_driver_open_(execution_driver &&
                                  execution_driver->local_open_ref_count() > 0) {
  libc_passthrough().resolve();
  // The guest overlay describes a single synthetic node with no XCD topology
  // behind it, so its XCC count is 1. (The argument is the XCC count, not a
  // geometry field: passing num_shader_engines here made sysfs publish
  // array_count * num_shader_engines and num_xcc == num_shader_engines.)
  guest_ = gpu_info_from_config(config_.guest_device, 1u);
  guest_.drm_render_minor = choose_render_minor(guest_.drm_render_minor);
  host_gpu_id_ = config_.host.gpu_id;
}

GuestKfd::~GuestKfd() {
  if (execution_driver_ && owns_execution_driver_open_) {
    execution_driver_->close();
  }
}

bool GuestKfd::ensure_real_kfd_locked() {
  if (host_fd() >= 0) {
    return true;
  }
  if (execution_driver_) {
    // Replacing the private descriptor does not drop the guest's process
    // reference. Restore just the descriptor while that reference is live.
    const int fd = owns_execution_driver_open_ ? execution_driver_->ensure_app_backing()
                                               : execution_driver_->open();
    if (fd < 0) {
      return false;
    }
    owns_execution_driver_open_ = true;
    execution_connected_.store(true, std::memory_order_release);
    return true;
  }
  int fd = real_kfd_fd_.ensure(
      [] { return libc_passthrough().openat(AT_FDCWD, "/dev/kfd", O_RDWR | O_CLOEXEC); });
  if (fd < 0) {
    return false;
  }
  // Remember which device this is. The fd number alone is not identity: it can be
  // closed and recycled onto an unrelated file, so anything that holds the
  // descriptor across a window re-checks against this before using it.
  record_kfd_identity(fd);
  return true;
}

bool GuestKfd::discovery_ready() const {
  return host_fd() >= 0 && ready_.load(std::memory_order_acquire);
}

bool GuestKfd::ensure_ready() {
  if (discovery_ready()) {
    return true;
  }

  // Discovery reads and writes the overlay through native cancellation
  // points. Release the mutex and all temporary owners before unmasking.
  DeferCancellation guard;
  std::lock_guard lock(mutex_);
  return ensure_ready_locked();
}

bool GuestKfd::ensure_ready_locked() {
  if (discovery_ready()) {
    return true;
  }
  // Recovery publishes a host fd before it can validate and rebuild discovery.
  // Keep the fast path closed until the entire overlay is usable again.
  ready_.store(false, std::memory_order_release);
  if (!config_.enabled || !config_.guest_device.present) {
    errno = EINVAL;
    return false;
  }
  if (!ensure_real_kfd_locked()) {
    return false;
  }
  if (host_gpu_id_ == 0) {
    // The launcher resolves the host GPU once and publishes it in the runtime handoff, and
    // load_dbt_guest_config_from_handoff() refuses an enabled DBT config that arrives here
    // unresolved. Re-deriving it by first-ISA-match would reintroduce the per-layer
    // divergence that lets this driver and the hook layer pick different GPUs on a
    // multi-GPU host, so refuse rather than guess.
    util::Logger::warn("rocjitsu: DBT config carries no resolved host KFD gpu_id; refusing to "
                       "guess a host GPU");
    errno = ENODEV;
    return false;
  }
  const bool host_matches = execution_driver_
                                ? gpu_id_matches_isa_in_topology(execution_driver_->topology_path(),
                                                                 host_gpu_id_, config_.host.isa)
                                : real_gpu_id_matches_isa(host_gpu_id_, config_.host.isa);
  if (!host_matches) {
    util::Logger::warn("rocjitsu: host KFD gpu_id=", host_gpu_id_,
                       " does not match the configured host ISA '", config_.host.isa,
                       "' in the KFD topology");
    errno = ENODEV;
    return false;
  }
  const std::string host_topology = execution_driver_ ? execution_driver_->topology_path() : "";
  if (!overlay_->generate(guest_, host_topology)) {
    errno = ENODEV;
    return false;
  }
  ready_.store(true, std::memory_order_release);
  return true;
}

bool GuestKfd::prepare_for_discovery() { return ensure_ready(); }

int GuestKfd::ensure_app_backing() {
  return app_fd_.ensure([] { return memfd_create("rocjitsu_guest_kfd", MFD_CLOEXEC); });
}

bool GuestKfd::open_local_process() {
  DeferCancellation guard;
  std::lock_guard lock(mutex_);
  if (!ensure_ready_locked()) {
    return false;
  }
  ++open_refs_;
  return true;
}

int GuestKfd::open() {
  if (!open_local_process()) {
    return -1;
  }
  // Each caller gets a distinct inert descriptor. Even a child that bypasses
  // interposition must never inherit hardware access through an application fd.
  const int backing = ensure_app_backing();
  const int fd = backing >= 0 ? libc_passthrough().fcntl(backing, F_DUPFD_CLOEXEC, 0) : -1;
  if (fd < 0) {
    const int error = errno;
    undo_local_open();
    errno = error;
  }
  return fd;
}

bool GuestKfd::retain_local_open() {
  std::lock_guard lock(mutex_);
  // A live application fd still pins the guest if a private fd was
  // overwritten. The next ioctl or open lazily restores readiness.
  if (open_refs_ != 0 || discovery_ready()) {
    ++open_refs_;
    return true;
  }
  return false;
}

uint32_t GuestKfd::local_open_ref_count() const {
  std::lock_guard lock(mutex_);
  return open_refs_;
}

void GuestKfd::begin_local_shutdown() {
  // Release any parked WAIT_EVENTS so it returns and drops the driver snapshot that
  // would otherwise keep this object alive. Snapshot execution_driver_ under
  // mutex_, then call with the lock released (its begin_local_shutdown() takes the
  // simulator's own process mutex; holding GuestKfd::mutex_ across it is
  // unnecessary). A simulator-backed guest forwards to that driver. A hardware-
  // backed guest has no execution_driver_ and forwards WAIT_EVENTS to the real
  // kernel as bounded polls (forward_wait_events_bounded), so set hw_closing_ to
  // cancel an in-flight poll loop instead.
  LinuxKfd *execution_driver = nullptr;
  {
    std::lock_guard lock(mutex_);
    execution_driver = execution_driver_;
  }
  if (execution_driver) {
    execution_driver->begin_local_shutdown();
  } else {
    hw_closing_.store(true, std::memory_order_release);
  }
}

GuestKfd::FinalCloseWork
GuestKfd::begin_final_close_locked(std::unique_ptr<TopologyOverlay> fresh_overlay) {
  FinalCloseWork work;
  close_deferred_ = false;
  // Keep replacement tracking attached to the hardware fd even after
  // detaching it for overlay teardown and native close outside mutex_.
  work.kfd_fd = std::move(real_kfd_fd_);
  execution_connected_.store(false, std::memory_order_release);
  if (execution_driver_ && owns_execution_driver_open_) {
    work.execution_driver = execution_driver_;
    owns_execution_driver_open_ = false;
  }
  ready_.store(false, std::memory_order_release);
  synthetic_handles_.clear();
  synthetic_mmap_offsets_.clear();
  next_synthetic_handle_ = kSyntheticHandleBase;
  // Removing copied sysfs trees can block on filesystem work. Swap the overlay object
  // while serialized, then perform the tree removal after releasing mutex_ so
  // concurrent ioctl/redirect callers are not stalled.
  work.overlay = std::move(overlay_);
  overlay_ = std::move(fresh_overlay);
  return work;
}

void GuestKfd::finish_final_close(FinalCloseWork work) {
  work.overlay.reset();
  if (work.execution_driver) {
    work.execution_driver->close();
  }
}

int GuestKfd::close() { return release_open(false); }

void GuestKfd::undo_local_open() { release_open(true); }

int GuestKfd::release_open(bool unpublished) {
  FinalCloseWork work;
  auto fresh_overlay = std::make_unique<TopologyOverlay>();
  {
    std::lock_guard lock(mutex_);
    if (open_refs_ == 0) {
      return 0;
    }
    --open_refs_;
    // Discovery owns the overlay even at zero application references. A
    // failed allocation must preserve it, but still honor a deferred close.
    if (open_refs_ != 0 || (unpublished && !close_deferred_)) {
      return 0;
    }

    // The app sees only the synthetic descriptor; the interposer owns close
    // ordering so app-facing references keep the host KFD connection alive. Only
    // the final open reference closes the private real fd and tears down discovery
    // state; the close hook separately closes the app fd that triggered this.
    //
    // The synthetic BACKING memfd is deliberately retained across close/reopen
    // epochs and released only in the destructor. Clearing it here without closing
    // leaked one descriptor per epoch; closing it here instead would need the close
    // to happen outside mutex_, and there is nothing to gain -- the backing is
    // inert, private, and reused by the next open().
    //
    // Unless a caller-visible WAIT_EVENTS is being served right now. That one call is
    // many bounded ioctls, so clearing the connection here would fail it ENODEV on its
    // next slice -- an operation the kernel had already started, revoked partway, which
    // a native blocking ioctl is never subject to. Hand the close to whichever lease
    // drains last instead. close() itself must not wait for that: an indefinite wait
    // would then block close() for as long as it runs. The deferred branch drops
    // readiness like any other close, but the DRAIN is what runs the transition for
    // real, because readiness can be republished while the close is pending.
    if (wait_leases_ > 0) {
      close_deferred_ = true;
      // Prepare the replacement overlay here so draining the last wait lease
      // does not allocate a replacement on every wait.
      deferred_overlay_ = std::move(fresh_overlay);
      ready_.store(false, std::memory_order_release);
    } else {
      deferred_overlay_.reset();
      work = begin_final_close_locked(std::move(fresh_overlay));
    }
  }
  finish_final_close(std::move(work));
  return 0;
}

bool GuestKfd::acquire_wait_lease() {
  std::lock_guard lock(mutex_);
  // Validating the reference, establishing readiness and taking the lease is ONE critical
  // section on purpose. Split across two, a final close lands in the gap: arriving after
  // readiness it revokes a wait that was already cleared to run, and arriving before it
  // lets a wait with no application reference behind it republish a connection that then
  // outlives every open. Requiring a live reference here is what closes the second: a
  // wait is always issued on an application descriptor, so no reference means the wait
  // has already lost its claim on the connection.
  if (open_refs_ == 0) {
    errno = ENODEV;
    return false;
  }
  if (!ensure_ready_locked()) {
    if (errno == 0) {
      errno = ENODEV;
    }
    return false;
  }
  if (host_fd() < 0) {
    errno = ENODEV;
    return false;
  }
  // The original must survive the whole wait even without a spare
  // descriptor. Between slices it can move. Never unprotect a number
  // currently borrowed by a concurrent ioctl or mapping.
  if (!execution_driver_ && !native_borrows_ &&
      real_kfd_fd_.set_mode(PrivateKfdFd::Mode::Relocate) < 0) {
    real_kfd_fd_.set_mode(PrivateKfdFd::Mode::Disarm);
    errno = ENODEV;
    return false;
  }
  ++wait_leases_;
  return true;
}

int GuestKfd::wait_events(unsigned long request, void *arg) {
  // The lease covers the whole caller-visible wait, for BOTH backends: a final close
  // releases the simulator's backend open exactly as it retires a host connection, and
  // the simulated wait that was already running would then return EBADF.
  DeferCancellation guard;
  WaitLease lease(*this);
  if (!lease.held()) {
    return -(errno != 0 ? errno : ENODEV);
  }

  // Forward null unchanged: the kernel supplies EFAULT/EINVAL. Simulator waits
  // can be woken directly; only hardware waits need cancellable bounded slices.
  const int rc = guard.allow(
      [&] {
        return (!arg || execution_driver_) ? forward_ioctl(request, arg)
                                           : forward_wait_events_bounded(request, arg);
      },
      [&] { lease.release(); });

  // Drop the lease after forwarding has released its locks. The last lease can
  // complete a deferred final close without disturbing the captured result.
  lease.release();
  return rc;
}

int GuestKfd::borrow_host_fd() {
  std::lock_guard lock(mutex_);
  const int fd = real_kfd_fd_.set_mode(PrivateKfdFd::Mode::Busy);
  if (fd < 0) {
    real_kfd_fd_.set_mode(PrivateKfdFd::Mode::Disarm);
    return -1;
  }
  ++native_borrows_;
  ++wait_leases_;
  return fd;
}

void GuestKfd::release_wait_lease(bool borrowed) {
  FinalCloseWork work;
  {
    std::lock_guard lock(mutex_);
    assert(wait_leases_ > 0);
    if (borrowed) {
      --native_borrows_;
    }
    --wait_leases_;
    if (!execution_driver_ && !native_borrows_) {
      real_kfd_fd_.set_mode(wait_leases_ ? PrivateKfdFd::Mode::Relocate
                                         : PrivateKfdFd::Mode::Disarm);
    }
    // Only the LAST lease to drain executes a deferred close, and only while there is
    // still no open reference: a reopen in the meantime ADOPTS the connection this was
    // holding open (KFD binds one process context per mm, so it is the same connection
    // a reopen would have produced), and closing it then would turn the deferral into
    // the very revocation it exists to prevent.
    //
    // This runs the WHOLE final-close transition, not just the fd close. Anything that
    // calls ensure_ready() during the deferral -- an ioctl arriving at zero references,
    // or an open that publishes readiness and then fails to hand out its descriptor --
    // republishes readiness against the connection being held open. Closing the fd and
    // leaving readiness set would wedge a hardware guest permanently: ensure_ready()
    // short-circuits on the stale flag, so it would never reopen, and every later call
    // would find no host fd and fail ENODEV. The simulator backend hides this because
    // its own open() re-mints a connection; hardware has no such second path.
    //
    // The detached descriptor remains registered until its native close.
    if (wait_leases_ == 0 && close_deferred_ && open_refs_ == 0) {
      work = begin_final_close_locked(std::move(deferred_overlay_));
    }
  }
  finish_final_close(std::move(work));
}

int GuestKfd::host_ioctl(int pinned, unsigned long request, void *arg) {
  // A waiter may hold the last spare descriptor. In that case the
  // notifier must still reach the kernel. Each borrower takes a lease.
  DeferCancellation guard;
  const int fd = pinned >= 0 ? pinned : borrow_host_fd();
  if (fd < 0) {
    return -ENODEV;
  }
  auto release = [&] {
    if (pinned < 0) {
      release_wait_lease(true);
    }
  };
  const int result = guard.allow(
      [&] {
        if (!fd_is_expected_kfd(fd)) {
          return -ENODEV;
        }
        const int rc = libc_passthrough().ioctl(fd, request, arg);
        // Translate libc's -1 to the driver convention before cleanup.
        return rc < 0 ? -(errno ? errno : EIO) : rc;
      },
      release);
  release();
  return result;
}

int GuestKfd::forward_ioctl(unsigned long request, void *arg) {
  if (execution_driver_) {
    return execution_driver_->ioctl(request, arg);
  }

  // Leave room for descriptors which the kernel installs on success.
  const auto cmd = canonical_ioctl_request(request);
  if (cmd == AMDKFD_IOC_EXPORT_DMABUF || cmd == AMDKFD_IOC_SMI_EVENTS) {
    return host_ioctl(-1, request, arg);
  }
  DeferCancellation guard;
  PrivateKfdFd pin(PrivateKfdFd::Mode::Busy);
  const int fd = pin.pin(real_kfd_fd_);
  return guard.allow([&] { return host_ioctl(fd, request, arg); }, [&] { pin = {}; });
}

int GuestKfd::forward_wait_events_bounded(unsigned long request, void *arg) {
  auto *wait_args = static_cast<kfd_ioctl_wait_events_args *>(arg);
  DeferCancellation guard;
  PrivateKfdFd pin;
  // An indefinite wait must leave room for a concurrent SMI_EVENTS or
  // EXPORT_DMABUF and for inherited channels. Prefer a high alias
  // but keep concurrent waits off the same number even at a low limit.
  // With one vacancy, borrow the original for each bounded poll.
  {
    PrivateKfdFd capacity(PrivateKfdFd::Mode::Busy);
    if (capacity.pin(real_kfd_fd_, STDERR_FILENO + 1) >= 0 && pin.pin(real_kfd_fd_, 256) < 0 &&
        (errno == EINVAL || errno == EMFILE)) {
      (void)pin.pin(real_kfd_fd_, STDERR_FILENO + 1);
    }
  }
  auto poll = [&] {
    pthread_testcancel();
    // An idle alias may be discarded by a redirect even with a full
    // table. The whole-call lease keeps the original available.
    const int pinned = pin.set_mode(PrivateKfdFd::Mode::Busy);
    const int rc = host_ioctl(pinned, request, arg);
    pin.set_mode(PrivateKfdFd::Mode::Disarm);
    return rc;
  };
  return guard.allow([&] { return wait_events_poll_loop(*wait_args, hw_closing_, poll); },
                     [&] { pin = {}; });
}

void GuestKfd::record_kfd_identity(int kfd_fd) {
  auto &real = libc_passthrough();
  struct stat st {};
  if (real.fstat_fn && real.fstat_fn(kfd_fd, &st) == 0 && S_ISCHR(st.st_mode)) {
    real_kfd_rdev_.store(st.st_rdev, std::memory_order_release);
  } else {
    real_kfd_rdev_.store(0, std::memory_order_release);
  }
}

bool GuestKfd::fd_is_expected_kfd(int fd) const {
  const dev_t expected = real_kfd_rdev_.load(std::memory_order_acquire);
  if (expected == 0) {
    return false; // identity was never established: fail closed rather than guess.
  }
  auto &real = libc_passthrough();
  if (!real.fstat_fn) {
    return false;
  }
  struct stat st {};
  if (real.fstat_fn(fd, &st) != 0) {
    return false;
  }
  return S_ISCHR(st.st_mode) && st.st_rdev == expected;
}

int GuestKfd::wait_events_poll_loop(kfd_ioctl_wait_events_args &args,
                                    const std::atomic<bool> &cancelled,
                                    const std::function<int()> &poll) {
  const uint32_t original_timeout = args.timeout;

  // A zero-timeout poll already returns promptly; forward it unchanged.
  if (original_timeout == 0) {
    return poll();
  }

  // Break a long/indefinite wait into short kernel polls, re-checking the
  // cancellation flag between iterations so begin_local_shutdown() can cancel it
  // and the caller's driver snapshot drops. The per-poll timeout bounds how long a
  // single blocking syscall can hold it. Mirrors RemoteDriver's client-side
  // WAIT_EVENTS loop.
  //
  // Deliberately NOT how the real stack waits: the thunk issues one blocking
  // WAIT_EVENTS and re-enters only for EINTR/EAGAIN, because a kernel wait is
  // interruptible by a signal and needs no cancellation flag. Nothing here can
  // interrupt a poll already inside the driver, so the wait is sliced instead.
  // Collapsing this back to a single blocking call would match the thunk and
  // reintroduce the teardown stall it exists to avoid.
  constexpr uint32_t kPollMs = 5;
  const bool indefinite = original_timeout == kWaitEventsInfiniteMs;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(original_timeout);

  for (;;) {
    if (cancelled.load(std::memory_order_acquire)) {
      // Report a benign timeout so the caller re-polls (and observes the driver
      // going away) rather than treating the cancellation as an event completion.
      args.timeout = original_timeout;
      args.wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
      return 0;
    }
    // Clamp the slice to what the caller actually has left, so a short wait is not
    // rounded UP to kPollMs (WAIT_EVENTS(timeout=1) must not block 5 ms). The
    // deadline is only re-tested after a poll returns, so without this the first
    // poll alone can overshoot the whole budget.
    args.timeout = kPollMs;
    if (!indefinite) {
      // Round the remainder UP, and never to zero. A zero timeout is
      // KFD_EVENT_TIMEOUT_IMMEDIATE, which is a poll that returns at once, so a
      // sub-millisecond remainder truncated to zero would busy-spin issuing
      // immediate polls until the deadline passed. Rounding up is also what the
      // driver does with the millisecond timeout it is handed -- it ceilings the
      // conversion to jiffies and then adds one -- so a nonzero request never
      // becomes a zero-length sleep there either. Overshoot stays under a
      // millisecond because the loop still stops at the deadline below.
      const auto remaining_ms =
          std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now())
              .count();
      args.timeout = static_cast<uint32_t>(std::clamp<int64_t>(remaining_ms, 1, kPollMs));
    }
    int rc = poll();
    if (rc != 0) {
      // Report what is LEFT of the caller's budget, not what they asked for. This is
      // the ioctl-restart path: the driver reduces the timeout in place so a caller
      // that re-issues on EINTR continues the same wait instead of starting a fresh
      // one. Restoring the original here would let a stream of signals extend a
      // finite wait without bound, since each retry recomputes the deadline. Zero is
      // a legal remainder -- it means poll once -- and an indefinite wait has no
      // remainder to report.
      if (!indefinite) {
        const auto left_ms = std::chrono::ceil<std::chrono::milliseconds>(
                                 deadline - std::chrono::steady_clock::now())
                                 .count();
        args.timeout = static_cast<uint32_t>(std::clamp<int64_t>(left_ms, 0, original_timeout));
      } else {
        args.timeout = original_timeout;
      }
      return rc;
    }
    args.timeout = original_timeout;
    if (args.wait_result != KFD_IOC_WAIT_RESULT_TIMEOUT) {
      return 0;
    }
    if (!indefinite && std::chrono::steady_clock::now() >= deadline) {
      return 0; // real timeout: leave wait_result == TIMEOUT
    }
  }
}

int GuestKfd::get_process_apertures_ioctl(void *arg) {
  auto *args = static_cast<kfd_ioctl_get_process_apertures_new_args *>(arg);
  if (!args) {
    errno = EINVAL;
    return -1;
  }

  kfd_ioctl_get_process_apertures_new_args count_args{};
  int ret = forward_ioctl(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &count_args);
  if (ret != 0) {
    return ret;
  }
  const uint32_t host_count = count_args.num_of_nodes;

  if (args->num_of_nodes == 0 || args->kfd_process_device_apertures_ptr == 0) {
    args->num_of_nodes = count_args.num_of_nodes + 1;
    return 0;
  }

  auto *out = reinterpret_cast<kfd_process_device_apertures *>(
      static_cast<uintptr_t>(args->kfd_process_device_apertures_ptr));
  const uint32_t requested = args->num_of_nodes;
  // The caller controls requested capacity, so allocate only enough temporary
  // space for the host nodes KFD reported. The guest aperture is appended
  // directly into the caller buffer only when the caller supplied a spare slot.
  const uint32_t host_capacity = std::min(requested, host_count);
  std::vector<kfd_process_device_apertures> host(host_capacity);
  if (!host.empty()) {
    kfd_ioctl_get_process_apertures_new_args host_args{};
    host_args.kfd_process_device_apertures_ptr =
        reinterpret_cast<uint64_t>(reinterpret_cast<uintptr_t>(host.data()));
    host_args.num_of_nodes = host_capacity;
    ret = forward_ioctl(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &host_args);
    if (ret != 0) {
      return ret;
    }
    const uint32_t host_to_copy = std::min(host_capacity, host_args.num_of_nodes);
    for (uint32_t i = 0; i < host_to_copy; ++i) {
      out[i] = host[i];
    }
    if (requested > host_to_copy) {
      out[host_to_copy] = guest_apertures();
      args->num_of_nodes = host_to_copy + 1;
    } else {
      args->num_of_nodes = host_to_copy;
    }
    return 0;
  }
  if (requested > 0) {
    out[0] = guest_apertures();
    args->num_of_nodes = 1;
  }
  return 0;
}

int GuestKfd::get_clock_counters_ioctl(void *arg) {
  auto *args = static_cast<kfd_ioctl_get_clock_counters_args *>(arg);
  if (!args) {
    errno = EINVAL;
    return -1;
  }
  if (args->gpu_id != guest_.gpu_id) {
    return forward_ioctl(AMDKFD_IOC_GET_CLOCK_COUNTERS, arg);
  }

  return fill_get_clock_counters_ioctl(arg, guest_.clock_frequency_mhz());
}

int GuestKfd::acquire_vm_ioctl(void *arg) {
  auto *args = static_cast<kfd_ioctl_acquire_vm_args *>(arg);
  if (!args) {
    errno = EINVAL;
    return -1;
  }
  if (args->gpu_id == guest_.gpu_id) {
    return 0;
  }
  return forward_ioctl(AMDKFD_IOC_ACQUIRE_VM, arg);
}

int GuestKfd::get_available_memory_ioctl(void *arg) {
  auto *args = static_cast<kfd_ioctl_get_available_memory_args *>(arg);
  if (!args) {
    errno = EINVAL;
    return -1;
  }
  if (args->gpu_id == guest_.gpu_id) {
    args->available = guest_.local_mem_size;
    return 0;
  }
  return forward_ioctl(AMDKFD_IOC_AVAILABLE_MEMORY, arg);
}

int GuestKfd::set_memory_policy_ioctl(void *arg) {
  auto *args = static_cast<kfd_ioctl_set_memory_policy_args *>(arg);
  if (!args) {
    errno = EINVAL;
    return -1;
  }
  if (args->gpu_id == guest_.gpu_id) {
    return 0;
  }
  return forward_ioctl(AMDKFD_IOC_SET_MEMORY_POLICY, arg);
}

int GuestKfd::alloc_memory_ioctl(void *arg) {
  auto *args = static_cast<kfd_ioctl_alloc_memory_of_gpu_args *>(arg);
  if (!args) {
    errno = EINVAL;
    return -1;
  }
  if (args->gpu_id != guest_.gpu_id) {
    int ret = forward_ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, arg);
    if (ret == 0) {
      assert(args->handle < kSyntheticHandleBase);
    }
    return ret;
  }

  std::lock_guard lock(mutex_);
  args->handle = next_synthetic_handle_++;
  args->mmap_offset = synthetic_mmap_offset_for_handle(args->handle, kSyntheticHandleBase);
  synthetic_handles_.insert(args->handle);
  synthetic_mmap_offsets_.insert(args->mmap_offset);
  return 0;
}

int GuestKfd::free_memory_ioctl(void *arg) {
  auto *args = static_cast<kfd_ioctl_free_memory_of_gpu_args *>(arg);
  if (!args) {
    errno = EINVAL;
    return -1;
  }
  {
    std::lock_guard lock(mutex_);
    if (synthetic_handles_.erase(args->handle) != 0) {
      synthetic_mmap_offsets_.erase(
          synthetic_mmap_offset_for_handle(args->handle, kSyntheticHandleBase));
      return 0;
    }
  }
  assert(args->handle < kSyntheticHandleBase);
  return forward_ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, arg);
}

template <typename Args>
int GuestKfd::map_or_unmap_memory_ioctl(Args *args, unsigned long request) {
  if (!args) {
    errno = EINVAL;
    return -1;
  }
  if (args->n_success > args->n_devices) {
    return -EINVAL;
  }

  uint32_t host_gpu_id = 0;
  {
    std::lock_guard lock(mutex_);
    host_gpu_id = host_gpu_id_;
    if (synthetic_handles_.count(args->handle) != 0) {
      args->n_success = args->n_devices;
      return 0;
    }
  }
  if (args->n_devices == 0) {
    assert(args->handle < kSyntheticHandleBase);
    return forward_ioctl(request, args);
  }

  if (args->n_devices > kMaxPayloadBytes / sizeof(uint32_t)) {
    return -E2BIG;
  }
  std::vector<uint32_t> translated_ids(args->n_devices);
  if (copy_ioctl_user_buffer(translated_ids.data(), args->device_ids_array_ptr,
                             translated_ids.size() * sizeof(uint32_t)) != 0) {
    return -EFAULT;
  }
  bool has_guest = false;
  for (uint32_t &id : translated_ids) {
    if (id == guest_.gpu_id) {
      has_guest = true;
      id = host_gpu_id;
    }
  }
  if (!has_guest) {
    assert(args->handle < kSyntheticHandleBase);
    return forward_ioctl(request, args);
  }
  // The guest and host IDs can name the same physical GPU. Keep the full
  // translated list across retries: the kernel revisits all IDs to flush TLBs
  // even when n_success has reached n_devices.
  std::vector<uint32_t> host_ids;
  host_ids.reserve(translated_ids.size());
  std::unordered_map<uint32_t, uint32_t> host_positions;
  std::vector<uint32_t> required_host_position;
  required_host_position.reserve(translated_ids.size());
  for (uint32_t id : translated_ids) {
    const auto [position, inserted] =
        host_positions.try_emplace(id, static_cast<uint32_t>(host_ids.size()));
    if (inserted) {
      host_ids.push_back(id);
    }
    required_host_position.push_back(position->second);
  }
  const uint32_t completed = args->n_success;
  uint32_t host_completed = 0;
  for (uint32_t i = 0; i < completed; ++i) {
    if (required_host_position[i] == host_completed) {
      ++host_completed;
    }
  }
  std::vector<uint32_t> original_progress(host_ids.size() + 1);
  uint32_t consumed = 0;
  for (size_t host_success = 0; host_success <= host_ids.size(); ++host_success) {
    while (consumed < translated_ids.size() && required_host_position[consumed] < host_success) {
      ++consumed;
    }
    original_progress[host_success] = consumed;
  }

  assert(args->handle < kSyntheticHandleBase);
  auto host_args = *args;
  host_args.device_ids_array_ptr =
      reinterpret_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_ids.data()));
  host_args.n_devices = static_cast<uint32_t>(host_ids.size());
  host_args.n_success = host_completed;
  const int ret = forward_ioctl(request, &host_args);
  if (host_args.n_success < host_completed || host_args.n_success > host_ids.size()) {
    return -EIO;
  }
  args->n_success = original_progress[host_args.n_success];
  return ret;
}

int GuestKfd::map_memory_ioctl(void *arg) {
  return map_or_unmap_memory_ioctl(static_cast<kfd_ioctl_map_memory_to_gpu_args *>(arg),
                                   AMDKFD_IOC_MAP_MEMORY_TO_GPU);
}

int GuestKfd::unmap_memory_ioctl(void *arg) {
  return map_or_unmap_memory_ioctl(static_cast<kfd_ioctl_unmap_memory_from_gpu_args *>(arg),
                                   AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU);
}

int GuestKfd::ioctl(unsigned long request, void *arg) {
  // WAIT_EVENTS establishes readiness and takes its operation lease as one locked step,
  // so it must not come through the generic ensure_ready() first -- that would reopen
  // the very gap the single step exists to close.
  if (canonical_ioctl_request(request) == AMDKFD_IOC_WAIT_EVENTS) {
    return wait_events(request, arg);
  }
  if (!ensure_ready()) {
    return -(errno != 0 ? errno : ENODEV);
  }

  switch (canonical_ioctl_request(request)) {
  case AMDKFD_IOC_GET_PROCESS_APERTURES_NEW:
    return get_process_apertures_ioctl(arg);
  case AMDKFD_IOC_GET_CLOCK_COUNTERS:
    return get_clock_counters_ioctl(arg);
  case AMDKFD_IOC_ACQUIRE_VM:
    return acquire_vm_ioctl(arg);
  case AMDKFD_IOC_AVAILABLE_MEMORY:
    return get_available_memory_ioctl(arg);
  case AMDKFD_IOC_SET_MEMORY_POLICY:
    return set_memory_policy_ioctl(arg);
  case AMDKFD_IOC_ALLOC_MEMORY_OF_GPU:
    return alloc_memory_ioctl(arg);
  case AMDKFD_IOC_FREE_MEMORY_OF_GPU:
    return free_memory_ioctl(arg);
  case AMDKFD_IOC_MAP_MEMORY_TO_GPU:
    return map_memory_ioctl(arg);
  case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU:
    return unmap_memory_ioctl(arg);
  case AMDKFD_IOC_GET_VERSION:
    return get_version_ioctl(arg);
  case AMDKFD_IOC_SET_XNACK_MODE:
  case AMDKFD_IOC_RUNTIME_ENABLE:
    return forward_ioctl(request, arg);
  default:
    if (request_targets_guest(request, arg)) {
      return reject_guest_execution_ioctl(request, arg);
    }
    return forward_ioctl(request, arg);
  }
}

void *GuestKfd::mmap(void *addr, size_t length, int prot, int flags, off_t offset) {
  if (!ensure_ready()) {
    return MAP_FAILED;
  }
  int kfd_fd = host_fd();
  if (kfd_fd < 0) {
    errno = ENODEV;
    return MAP_FAILED;
  }
  uint64_t encoded_gpu =
      (static_cast<uint64_t>(offset) & ~KFD_MMAP_TYPE_MASK) >> KFD_MMAP_GPU_ID_SHIFT;
  {
    std::lock_guard lock(mutex_);
    if (synthetic_mmap_offsets_.count(static_cast<uint64_t>(offset)) != 0) {
      errno = ENODEV;
      return MAP_FAILED;
    }
  }
  if ((static_cast<uint64_t>(offset) & KFD_MMAP_TYPE_MASK) == KFD_MMAP_TYPE_DOORBELL &&
      encoded_gpu == guest_.gpu_id) {
    errno = ENODEV;
    return MAP_FAILED;
  }
  if (execution_driver_) {
    return execution_driver_->mmap(addr, length, prot, flags, offset);
  }
  DeferCancellation guard;
  PrivateKfdFd pin(PrivateKfdFd::Mode::Busy);
  const int pinned = pin.pin(real_kfd_fd_);
  const int fd = pinned >= 0 ? pinned : borrow_host_fd();
  void *result = MAP_FAILED;
  int error = ENODEV;
  if (fd >= 0 && fd_is_expected_kfd(fd)) {
    result = libc_passthrough().mmap(addr, length, prot, flags, fd, offset);
    error = errno;
  }
  if (fd >= 0 && pinned < 0) {
    release_wait_lease(true);
  }
  if (result == MAP_FAILED) {
    errno = error;
  }
  return result;
}

int GuestKfd::munmap(void *addr, size_t length) {
  return execution_driver_ ? execution_driver_->munmap(addr, length) : -ENOENT;
}

bool GuestKfd::owns_fd(int fd) const {
  if (fd < 0) {
    return false;
  }
  if (fd == app_fd_.get()) {
    return true;
  }
  if (fd == host_fd()) {
    return true;
  }
  return execution_driver_ && (fd == execution_driver_->fd() || execution_driver_->owns_fd(fd));
}

int GuestKfd::fd() const { return host_fd(); }

int GuestKfd::host_fd() const {
  // Borrow the simulator's current primary. Caching its number here would
  // keep a stale alias after replacement or a concurrent recovery.
  if (execution_driver_) {
    return execution_connected_.load(std::memory_order_acquire) ? execution_driver_->fd() : -1;
  }
  return real_kfd_fd_.get();
}

std::string GuestKfd::redirect_sysfs_path(const char *path) const {
  if (!path) {
    return {};
  }

  std::string topology_path;
  std::string guest_drm_path;
  {
    std::lock_guard lock(mutex_);
    if (!discovery_ready()) {
      return {};
    }
    // Snapshot mutable overlay strings while serialized with close() teardown.
    // The returned path must not reference buffers that cleanup() may clear.
    topology_path = overlay_->topology_path();
    guest_drm_path = overlay_->guest_drm_path();
  }

  auto redirected = redirect_sysfs_root_path(path, topology_path, {});
  if (!redirected.empty()) {
    return redirected;
  }
  if (guest_drm_path.empty()) {
    return {};
  }

  std::string_view sv(path);
  uint32_t minor = 0;
  std::string_view suffix;
  if (parse_drm_render_path(sv, &minor, &suffix) && minor == guest_.drm_render_minor) {
    return guest_drm_path + "/renderD" + std::to_string(minor) + std::string(suffix);
  }
  if (parse_sys_dev_drm_render_path(sv, &minor, &suffix) && minor == guest_.drm_render_minor) {
    return guest_drm_path + "/renderD" + std::to_string(minor) + std::string(suffix);
  }

  constexpr std::string_view kDevDriRenderPrefix = "/dev/dri/renderD";
  if (sv.starts_with(kDevDriRenderPrefix)) {
    auto rest = sv.substr(kDevDriRenderPrefix.size());
    auto slash = rest.find('/');
    auto number = slash == std::string_view::npos ? rest : rest.substr(0, slash);
    uint32_t parsed = 0;
    auto [ptr, err] = std::from_chars(number.data(), number.data() + number.size(), parsed);
    if (err == std::errc{} && ptr == number.data() + number.size() &&
        parsed == guest_.drm_render_minor) {
      auto dev_suffix = slash == std::string_view::npos ? std::string_view{} : rest.substr(slash);
      return guest_drm_path + "/dev_dri/renderD" + std::to_string(parsed) + std::string(dev_suffix);
    }
  }

  return execution_driver_ ? execution_driver_->redirect_sysfs_path(path) : std::string{};
}

bool GuestKfd::is_doorbell_range(const void *addr, size_t length) const {
  return execution_driver_ && execution_driver_->is_doorbell_range(addr, length);
}

void *GuestKfd::replace_client_views(void *addr, const FixedMappingExtent &extent,
                                     const std::function<void *()> &map) {
  return execution_driver_ ? execution_driver_->replace_client_views(addr, extent, map) : map();
}

void GuestKfd::run_host_vma_replacement(std::span<const std::pair<uint64_t, uint64_t>> ranges,
                                        const std::function<bool()> &bare_mapping_change) {
  if (execution_driver_) {
    execution_driver_->run_host_vma_replacement(ranges, bare_mapping_change);
  } else {
    (void)bare_mapping_change();
  }
}

void *GuestKfd::mmap_observing_host_vma_change(void *addr, size_t length, int prot, int flags,
                                               off_t offset,
                                               const std::function<void()> &on_change) {
  if (execution_driver_) {
    return execution_driver_->mmap_observing_host_vma_change(addr, length, prot, flags, offset,
                                                             on_change);
  }
  void *mapped = mmap(addr, length, prot, flags, offset);
  if (mapped != MAP_FAILED && (flags & MAP_FIXED)) {
    on_change();
  }
  return mapped;
}

int GuestKfd::munmap_observing_host_vma_change(void *addr, size_t length,
                                               const std::function<void()> &on_change) {
  return execution_driver_
             ? execution_driver_->munmap_observing_host_vma_change(addr, length, on_change)
             : -ENOENT;
}

bool GuestKfd::handles_drm_render_minor(uint32_t minor) const {
  // A single-GPU simulator can accept any minor. Never delegate the
  // guest's own node to that fallback when its backing is unavailable.
  if (minor == guest_.drm_render_minor) {
    return discovery_ready();
  }
  return execution_driver_ && execution_driver_->handles_drm_render_minor(minor);
}

const Sysfs::GpuInfo *GuestKfd::gpu_info_for_render_minor(uint32_t minor) const {
  if (minor == guest_.drm_render_minor) {
    return discovery_ready() ? &guest_ : nullptr;
  }
  return execution_driver_ ? execution_driver_->gpu_info_for_render_minor(minor) : nullptr;
}

std::string GuestKfd::topology_path() const {
  std::lock_guard lock(mutex_);
  return discovery_ready() ? overlay_->topology_path() : std::string{};
}

std::string GuestKfd::drm_path() const {
  return execution_driver_ ? execution_driver_->drm_path() : std::string{};
}

int GuestKfd::reject_guest_execution_ioctl(unsigned long request, void *) const {
  util::Logger::driver("rocjitsu guest gpu: rejecting ", LinuxKfd::ioctl_name(request),
                       " for guest gpu_id=", guest_.gpu_id);
  errno = ENODEV;
  return -1;
}

bool GuestKfd::request_targets_guest(unsigned long request, void *arg) const {
  if (!arg) {
    return false;
  }
  switch (canonical_ioctl_request(request)) {
  case AMDKFD_IOC_CREATE_QUEUE:
    return static_cast<kfd_ioctl_create_queue_args *>(arg)->gpu_id == guest_.gpu_id;
  case AMDKFD_IOC_IMPORT_DMABUF:
    return static_cast<kfd_ioctl_import_dmabuf_args *>(arg)->gpu_id == guest_.gpu_id;
  case AMDKFD_IOC_SMI_EVENTS:
    return static_cast<kfd_ioctl_smi_events_args *>(arg)->gpuid == guest_.gpu_id;
  case AMDKFD_IOC_SET_SCRATCH_BACKING_VA:
    return static_cast<kfd_ioctl_set_scratch_backing_va_args *>(arg)->gpu_id == guest_.gpu_id;
  case AMDKFD_IOC_GET_TILE_CONFIG:
    return static_cast<kfd_ioctl_get_tile_config_args *>(arg)->gpu_id == guest_.gpu_id;
  case AMDKFD_IOC_SET_TRAP_HANDLER:
    return static_cast<kfd_ioctl_set_trap_handler_args *>(arg)->gpu_id == guest_.gpu_id;
  case AMDKFD_IOC_SVM: {
    auto *a = static_cast<kfd_ioctl_svm_args *>(arg);
    for (uint32_t i = 0; i < a->nattr; ++i) {
      auto &attr = a->attrs[i];
      if ((attr.type == KFD_IOCTL_SVM_ATTR_PREFERRED_LOC ||
           attr.type == KFD_IOCTL_SVM_ATTR_PREFETCH_LOC || attr.type == KFD_IOCTL_SVM_ATTR_ACCESS ||
           attr.type == KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE ||
           attr.type == KFD_IOCTL_SVM_ATTR_NO_ACCESS) &&
          attr.value == guest_.gpu_id) {
        return true;
      }
    }
    return false;
  }
  default:
    return false;
  }
}

kfd_process_device_apertures GuestKfd::guest_apertures() const {
  uint32_t guest_node_id = 0;
  {
    std::lock_guard lock(mutex_);
    guest_node_id = overlay_->guest_node_id();
  }
  const uint64_t ordinal = std::max<uint32_t>(1, guest_node_id);
  const auto ip = kmd::decode_gfx_target_version(guest_.gfx_target_version);
  const uint64_t aperture_stride =
      ip.major == 10 && (ip.minor == 1 || ip.minor == 3) ? 0 : 0x10000000000ULL;
  kfd_process_device_apertures apertures{};
  apertures.lds_base = 0x1000000000000ULL + ordinal * aperture_stride;
  apertures.lds_limit = apertures.lds_base + 0xFFFFFFFFULL;
  apertures.scratch_base = 0x2000000000000ULL + ordinal * aperture_stride;
  apertures.scratch_limit = apertures.scratch_base + 0xFFFFFFFFULL;
  apertures.gpuvm_base = 0x1000000000ULL;
  apertures.gpuvm_limit = 0x3FFFFFFFFFFFULL;
  apertures.gpu_id = guest_.gpu_id;
  return apertures;
}

} // namespace rocjitsu
