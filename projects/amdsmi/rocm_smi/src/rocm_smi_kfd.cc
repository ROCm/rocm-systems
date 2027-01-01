// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocm_smi/rocm_smi_kfd.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_exception.h"
#include "rocm_smi/rocm_smi_io_link.h"
#include "rocm_smi/rocm_smi_kfd_data_manager.h"
#include "rocm_smi/rocm_smi_logger.h"
#include "rocm_smi/rocm_smi_main.h"
#include "rocm_smi/rocm_smi_utils.h"

namespace amd::smi {

static bool is_number(const std::string& s);
static const char kDefaultKFDProcPathRoot[] = "/sys/class/kfd/kfd/proc";
static const char kDefaultProcPathRoot[] = "/proc";
// Set only by SetKFDProcPathRootForTesting() and SetProcPathRootForTesting();
// production never writes them.
static std::atomic<const char*> g_kfd_proc_path_root_override{nullptr};
static std::atomic<const char*> g_proc_path_root_override{nullptr};

const char* KFDProcPathRoot() {
  const char* path = g_kfd_proc_path_root_override.load();
  return path != nullptr ? path : kDefaultKFDProcPathRoot;
}

// The /proc that the processes of a PID namespace other than the initial one
// are read from.
static const char* ProcPathRoot() {
  const char* path = g_proc_path_root_override.load();
  return path != nullptr ? path : kDefaultProcPathRoot;
}
static const char* kKFDVramPrefix = "vram_";

// The PID namespace read last, kept per PID: a child forked after
// unshare(CLONE_NEWPID) is in a new one. (pid << 1) | is_namespaced; 0 when unset.
static std::atomic<uint64_t> g_pid_namespace_cache{0};

bool IsKfdPidNamespaced() {
  // The initial PID namespace has a fixed inode number (PROC_PID_INIT_INO).
  constexpr char kInitPidNamespace[] = "pid:[4026531836]";
  constexpr size_t kInitLen = sizeof(kInitPidNamespace) - 1;
  const auto self = static_cast<uint64_t>(getpid());
  const uint64_t entry = g_pid_namespace_cache.load(std::memory_order_relaxed);
  if ((entry >> 1) == self) {
    return (entry & 1) != 0;
  }

  // One byte more than the initial namespace's name, to tell a longer name apart.
  char pid_ns[kInitLen + 1] = {};
  const std::string link = std::string(ProcPathRoot()) + "/self/ns/pid";
  const ssize_t len = readlink(link.c_str(), pid_ns, sizeof(pid_ns));
  const int link_err = len < 0 ? errno : 0;
  const bool is_namespaced =
      len != static_cast<ssize_t>(kInitLen) || memcmp(pid_ns, kInitPidNamespace, kInitLen) != 0;
  if (is_namespaced) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | ";
    if (link_err != 0) {
      ss << "Cannot read " << link << " (" << std::strerror(link_err)
         << "), so taken as another PID namespace";
    } else {
      ss << "Not in the initial PID namespace";
    }
    ss << ": GPU processes are read from /proc, without their KFD statistics";
    LOG_INFO(ss);
  }
  g_pid_namespace_cache.store((self << 1) | (is_namespaced ? 1 : 0), std::memory_order_relaxed);
  return is_namespaced;
}

// The character device majors of /dev/kfd and of DRM nodes, as /proc/devices
// lists them; 0 if it does not.
struct GpuCharMajors {
  uint32_t kfd = 0;
  uint32_t drm = 0;
};

// The path of /proc/devices, under ProcPathRoot().
static std::string ProcDevicesPath() { return std::string(ProcPathRoot()) + "/devices"; }

// Logs the error `err` of a failed open or read of /proc/devices, once for
// each run of the same error: every call reads the file again, so a lasting
// error is logged once, and a passing one, such as EMFILE, hides no other.
// 0, for a read that succeeds, ends the run.
static void LogProcDevicesError(int err) {
  static std::atomic<int> logged_err{0};
  if (logged_err.exchange(err) != err && err != 0) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | cannot read /proc/devices: " << std::strerror(err);
    LOG_ERROR(ss);
  }
}

// Reads the majors of /dev/kfd and of the DRM nodes from /proc/devices into
// `majors`. Returns 0, ENOENT if KFD is not loaded (no kfd line), ENOTSUP if
// there is no /proc/devices, as where /proc is mounted with subset=pid, or the
// errno of opening or reading it; an ENOENT from the read gives ENOTSUP too.
static int ReadGpuCharMajors(GpuCharMajors* majors) {
  const std::string path = ProcDevicesPath();
  const UniqueFile devices = OpenFileAt(AT_FDCWD, path.c_str());
  if (!devices) {
    const int err = errno;
    LogProcDevicesError(err);
    // ENOENT would tell callers that KFD is not loaded.
    return err == ENOENT ? ENOTSUP : err;
  }
  GpuCharMajors found;
  LineReader lines(devices.get());
  while (const std::optional<std::string_view> line = lines.Next()) {
    // Character devices come first; block devices reuse their numbers.
    if (line->rfind("Block devices:", 0) == 0) {
      break;
    }
    // "<major> <name>", the major right-aligned in three columns.
    std::string_view fields = *line;
    fields.remove_prefix(std::min(fields.find_first_not_of(' '), fields.size()));
    const size_t space = fields.find(' ');
    const char* const major_end = fields.data() + std::min(space, fields.size());
    uint32_t major_num = 0;
    const auto [parsed_end, parse_err] = std::from_chars(fields.data(), major_end, major_num);
    if (space == std::string_view::npos || parse_err != std::errc() || parsed_end != major_end) {
      continue;
    }
    const std::string_view name = fields.substr(space + 1);
    if (name == "kfd") {
      found.kfd = major_num;
    }
    if (name == "drm") {
      found.drm = major_num;
    }
  }
  if (const int err = lines.Error(); err != 0) {
    LogProcDevicesError(err);
    return err == ENOENT ? ENOTSUP : err;
  }
  LogProcDevicesError(0);
  *majors = found;
  return found.kfd != 0 ? 0 : ENOENT;
}

// How long reads are reused by default where the library runs in a PID
// namespace other than the initial one: a process's GPUs and the GPUs whose
// render node it holds open, and the majors of /proc/devices for a lookup of
// one process. SetLocalReadsReuseMsForTesting() changes it, in milliseconds (a
// negative value restores it).
constexpr std::chrono::milliseconds kLocalReadsReuse{500};
static std::atomic<int64_t> g_local_reads_reuse_ms{kLocalReadsReuse.count()};

void SetLocalReadsReuseMsForTesting(int64_t ms) {
  g_local_reads_reuse_ms.store(ms < 0 ? kLocalReadsReuse.count() : ms, std::memory_order_relaxed);
}

static std::chrono::milliseconds LocalReadsReusePeriod() {
  return std::chrono::milliseconds{g_local_reads_reuse_ms.load(std::memory_order_relaxed)};
}

// Whether a read made at `read_at` may still be reused at `now`, for `period`.
static bool IsFresh(std::chrono::steady_clock::time_point read_at,
                    std::chrono::steady_clock::time_point now, std::chrono::milliseconds period) {
  return now - read_at < period;
}

// Whether the caller can open /proc/devices now. A read that used it, for its
// majors or for a process's GPUs, is reused only then, so that a caller who
// may not open it, or whose /proc is gone, reads again and gets the error of
// that read. A file that opens but fails to read shows only when it is read.
static bool CanOpenProcDevices() {
  const UniqueFd devices(open(ProcDevicesPath().c_str(), O_RDONLY | O_CLOEXEC));
  return static_cast<bool>(devices);
}

// The majors of the last read of /proc/devices that listed kfd, and when it
// was made. Each listing reads /proc/devices again, and a lookup of one process
// does once the last read is LocalReadsReusePeriod() old or the file can no
// longer be opened: a listing of one GPU's processes looks up each process on
// it up to three times. A read that fails or lists no kfd keeps no majors, so
// the next call reads again, as amdgpu can load later.
// SetProcPathRootForTesting() clears them.
struct GpuCharMajorsCache {
  std::mutex mtx;
  GpuCharMajors majors;                           // Guarded by mtx.
  std::chrono::steady_clock::time_point read_at;  // Guarded by mtx.
};

// Never destroyed: a thread can still be reading processes while static
// destructors run at exit.
static GpuCharMajorsCache& CharMajors() {
  static auto& cache = *new GpuCharMajorsCache();
  return cache;
}

// The reuse period of a listing's read of /proc/devices: none, as each
// listing reads it again.
constexpr std::chrono::milliseconds kNoReuse{0};

// Sets `majors` and returns 0, or returns ReadGpuCharMajors()'s error. Reads
// /proc/devices again unless kfd's major was read less than `reuse` ago and the
// file can still be opened, so a listing, which passes kNoReuse, always does.
static int GetGpuCharMajors(std::chrono::milliseconds reuse, GpuCharMajors* majors) {
  GpuCharMajorsCache& cache = CharMajors();
  std::lock_guard<std::mutex> lock(cache.mtx);
  const auto now = std::chrono::steady_clock::now();
  if (cache.majors.kfd == 0 || !IsFresh(cache.read_at, now, reuse) || !CanOpenProcDevices()) {
    if (const int err = ReadGpuCharMajors(&cache.majors); err != 0) {
      // So that no later call uses what an earlier read found.
      cache.majors = GpuCharMajors{};
      return err;
    }
    cache.read_at = now;
  }
  *majors = cache.majors;
  return 0;
}

std::optional<MapsLine> ParseMapsLine(std::string_view line) {
  // "<start>-<end> <perms> <offset> <major>:<minor> <inode>[ <path>]": skip
  // two fields, then read the numbers, all hexadecimal but the inode.
  size_t pos = 0;
  for (int field = 0; field < 2; ++field) {
    pos = line.find(' ', pos);
    if (pos == std::string_view::npos) {
      return std::nullopt;
    }
    ++pos;
  }
  // Reads the number at pos up to `stop`, or up to the end of the line if
  // `stop` is a space, and moves pos past `stop`.
  auto read_number = [&line, &pos](char stop, int base, auto* value) {
    if (pos > line.size()) {
      return false;
    }
    size_t end = line.find(stop, pos);
    if (end == std::string_view::npos) {
      if (stop != ' ') {
        return false;
      }
      end = line.size();
    }
    const char* last = line.data() + end;
    const auto [ptr, ec] = std::from_chars(line.data() + pos, last, *value, base);
    pos = end + 1;
    return ec == std::errc() && ptr == last;
  };
  MapsLine out;
  if (!read_number(' ', 16, &out.offset) || !read_number(':', 16, &out.dev_major) ||
      !read_number(' ', 16, &out.dev_minor) || !read_number(' ', 10, &out.inode)) {
    return std::nullopt;
  }
  return out;
}

uint64_t KfdDoorbellGpuId(uint64_t offset) {
  // KFD maps a queue's doorbells at an mmap offset (KFD_MMAP_TYPE_DOORBELL with
  // KFD_MMAP_GPU_ID() in the kernel's kfd_priv.h): type 3 in bits 62-63, the
  // GPU's KFD id in bits 46-61.
  constexpr int kTypeShift = 62;
  constexpr uint64_t kTypeDoorbell = 3;
  constexpr int kGpuIdShift = 46;
  constexpr uint64_t kGpuIdMask = 0xffff;
  if ((offset >> kTypeShift) != kTypeDoorbell) {
    return 0;
  }
  return (offset >> kGpuIdShift) & kGpuIdMask;
}

// A file by the device of its file system and its inode number, which statx()
// and /proc/<pid>/maps both report, whatever the file's path.
struct FileId {
  uint32_t dev_major = 0;
  uint32_t dev_minor = 0;
  uint64_t inode = 0;
  bool operator==(const FileId& other) const {
    return dev_major == other.dev_major && dev_minor == other.dev_minor && inode == other.inode;
  }
};

// The KFD ids of the GPUs whose queue doorbells a process maps from its open
// /dev/kfd files `kfd_files`, read from its maps through `proc_fd`, an open
// /proc/<pid>. The path that maps shows is not used: it depends on the mount
// namespace. Returns 0 or errno.
static int ReadLocalQueueGpus(int proc_fd, const std::vector<FileId>& kfd_files,
                              std::unordered_set<uint64_t>* gpus) {
  const UniqueFile maps = OpenFileAt(proc_fd, "maps");
  if (!maps) {
    return errno;
  }
  // KFD's offset layout is internal to the kernel: an id that names no GPU here
  // means it changed, and never places a process. 0 names no GPU.
  std::unordered_set<uint64_t> known;
  for (const auto& dev : RocmSMI::getInstance().devices()) {
    if (dev->kfd_gpu_id() != 0) {
      known.insert(dev->kfd_gpu_id());
    }
  }
  static std::atomic<bool> is_unknown_logged{false};
  LineReader lines(maps.get());
  while (const std::optional<std::string_view> maps_line = lines.Next()) {
    const std::optional<MapsLine> mapping = ParseMapsLine(*maps_line);
    if (!mapping || std::find(kfd_files.begin(), kfd_files.end(),
                              FileId{mapping->dev_major, mapping->dev_minor, mapping->inode}) ==
                        kfd_files.end()) {
      continue;
    }
    const uint64_t gpu_id = KfdDoorbellGpuId(mapping->offset);
    if (gpu_id == 0) {
      continue;
    }
    if (known.count(gpu_id) != 0) {
      gpus->insert(gpu_id);
    } else if (!is_unknown_logged.exchange(true)) {
      std::ostringstream ss;
      ss << __PRETTY_FUNCTION__ << " | KFD GPU id " << gpu_id << " of a queue doorbell mapping "
         << "names no GPU here: KFD's mmap offset layout may have changed";
      LOG_DEBUG(ss);
    }
  }
  // A read that fails gives its errno, such as ESRCH for a process reaped
  // meanwhile.
  return lines.Error();
}

// What process `pid` of this PID namespace shows of its GPU use in its own
// /proc files, since KFD does not name it by `pid`.
struct LocalGpuUse {
  std::vector<FileId> kfd_files;        // The /dev/kfd files it holds open
  std::unordered_set<uint64_t> held;    // KFD ids of the GPUs whose render node it holds open
  std::unordered_set<uint64_t> queues;  // KFD ids of the GPUs it created queues on
  bool has_kfd() const { return !kfd_files.empty(); }
};

// How much of a process's GPU use to read: whether it holds /dev/kfd open;
// also the GPUs whose render node it holds open; also its queues' GPUs.
enum class LocalGpuRead { kKfd, kHeld, kQueues };

// The file that an entry of a /proc/<pid>/fd directory points to.
struct FdTarget {
  bool is_char_device = false;
  uint32_t rdev_major = 0;
  uint32_t rdev_minor = 0;
  FileId file;
};

// Whether statx() was refused rather than failed for the file: by a seccomp
// profile (EPERM or ENOSYS), or by glibc's fallback for a kernel without it,
// which rejects AT_STATX_DONT_SYNC (EINVAL).
static bool StatxRefused(int err) { return err == EPERM || err == ENOSYS || err == EINVAL; }

// ENOENT if the link of the fd entry `name` names a path outside /dev/ or the fd is closed, EACCES
// if the caller may not read it, else 0: on another readlinkat() error, fstatat() decides.
static int DevLinkErrno(int fd_dir_fd, const char* name) {
  constexpr char kDevPrefix[] = "/dev/";
  constexpr size_t kDevPrefixLen = sizeof(kDevPrefix) - 1;
  char head[kDevPrefixLen];
  const ssize_t len = readlinkat(fd_dir_fd, name, head, sizeof(head));
  if (len < 0) {
    return (errno == ENOENT || errno == EACCES) ? errno : 0;
  }
  const bool is_under_dev =
      len == static_cast<ssize_t>(kDevPrefixLen) && memcmp(head, kDevPrefix, kDevPrefixLen) == 0;
  return is_under_dev ? 0 : ENOENT;
}

// Reads which file the fd entry `name` of the open fd directory `fd_dir_fd`
// points to, by device number. Returns 0 or errno. statx() with
// AT_STATX_DONT_SYNC does not wait on a network or FUSE file system; where it is
// refused, fstatat() can, so it stats only a file whose link names a path under
// /dev/, pinned (O_PATH) in this thread's fd directory `own_fds`, so that the
// file whose link is checked is the one stat'ed. That file can still be on a file
// system mounted under /dev in the process's mount namespace, such as a tmpfs.
static int StatFdTarget(int fd_dir_fd, const char* name, std::optional<UniqueFd>* own_fds,
                        FdTarget* target) {
  struct statx stx{};
  if (statx(fd_dir_fd, name, AT_STATX_DONT_SYNC, STATX_TYPE | STATX_INO, &stx) == 0) {
    *target = {S_ISCHR(stx.stx_mode), stx.stx_rdev_major, stx.stx_rdev_minor,
               FileId{stx.stx_dev_major, stx.stx_dev_minor, stx.stx_ino}};
    return 0;
  }
  if (!StatxRefused(errno)) {
    return errno;
  }
  if (const int err = DevLinkErrno(fd_dir_fd, name); err != 0) {
    return err;
  }
  if (!own_fds->has_value()) {
    // This thread's fd directory, as its fd table can differ from the process's,
    // in the real /proc rather than ProcPathRoot(), as the pin is this process's
    // fd; opened only as the base of the calls below (O_PATH).
    const int fd = open("/proc/thread-self/fd", O_PATH | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
      // Without it, which files the fds are cannot be told (ENOTSUP), unless this
      // process lacks the fds or the memory to open it.
      return (errno == EMFILE || errno == ENFILE || errno == ENOMEM) ? errno : ENOTSUP;
    }
    own_fds->emplace(fd);
  }
  const UniqueFd pinned(openat(fd_dir_fd, name, O_PATH | O_CLOEXEC));
  if (!pinned) {
    // Refused (as by a seccomp profile), the pin cannot tell which file it is.
    return StatxRefused(errno) ? ENOTSUP : errno;
  }
  const int own_dir_fd = (*own_fds)->get();
  const std::string pinned_name = std::to_string(pinned.get());
  if (const int err = DevLinkErrno(own_dir_fd, pinned_name.c_str()); err != 0) {
    return err;
  }
  struct stat st{};
  if (fstatat(own_dir_fd, pinned_name.c_str(), &st, 0) != 0) {
    return errno;
  }
  *target = {S_ISCHR(st.st_mode), major(st.st_rdev), minor(st.st_rdev),
             FileId{major(st.st_dev), minor(st.st_dev), st.st_ino}};
  return 0;
}

// Whether the caller may read where the fd entry `name` of the open fd
// directory `fd_dir_fd` points. /proc checks that for the process, with the
// ptrace access check, before the file is stat'ed, so where it fails the
// caller may not read any of the process's fds.
static bool MayReadFdLink(int fd_dir_fd, const char* name) {
  char target[1];  // Only whether readlinkat() fails matters, not the link.
  return readlinkat(fd_dir_fd, name, target, sizeof(target)) >= 0 || errno != EACCES;
}

// Whether both statx() and fstatat() of `path` are refused (StatxRefused()),
// rather than failed for the file.
static bool AreStatCallsRefused(const char* path) {
  struct statx stx{};
  if (statx(AT_FDCWD, path, AT_STATX_DONT_SYNC, STATX_TYPE, &stx) == 0 || !StatxRefused(errno)) {
    return false;
  }
  struct stat st{};
  return fstatat(AT_FDCWD, path, &st, 0) != 0 && StatxRefused(errno);
}

// Opens the directory `path` to read files through; negative, with errno
// set, where it cannot be opened.
static UniqueFd OpenDirFd(const std::string& path) {
  return UniqueFd(open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
}

// Reads as much of `use` for process `pid` as `what` asks, through one open
// /proc/<pid>, so that a PID reused meanwhile fails rather than reads another
// process, and tells /dev/kfd and the DRM nodes apart by `majors`. Returns 0,
// or the errno of the reads:
// - ENOENT or ESRCH once the process has exited;
// - EACCES when the caller may not read its open files;
// - ENOTSUP when the read of its fd directory, or both statx() and fstatat() of
//   its fds that link under /dev/, are refused to the caller (EPERM or ENOSYS,
//   as from a seccomp profile), or where statx() is refused, when the pin of
//   such an fd's file is refused or this thread's fd directory cannot be opened;
// - EMFILE, ENFILE or ENOMEM when this process lacks the fds or the memory to
//   read an fd's file;
// - otherwise the errno of the read that failed (of its fd directory or maps).
static int ReadLocalGpuUseWithMajors(uint32_t pid, LocalGpuRead what, const GpuCharMajors& majors,
                                     LocalGpuUse* use) {
  // A /proc mounted with hidepid=noaccess denies another user's process with
  // EPERM, where the ptrace access check gives EACCES.
  const auto access_errno = [](int err) { return err == EPERM ? EACCES : err; };
  const std::string proc_path = std::string(ProcPathRoot()) + "/" + std::to_string(pid);
  const UniqueFd proc_fd = OpenDirFd(proc_path);
  if (!proc_fd) {
    return access_errno(errno);
  }
  UniqueDir fd_dir = OpenDirAt(proc_fd.get(), "fd");
  if (!fd_dir) {
    return access_errno(errno);
  }
  std::unordered_set<uint32_t> drm_minors;
  int stat_err = 0;
  // An fd that both statx() and fstatat() refused, and whether any was read.
  int refused_err = 0;
  bool was_any_fd_read = false;
  // The fds whose stat failed other than because they were closed meanwhile.
  uint32_t unstatable = 0;
  int unstatable_err = 0;
  // The errno of a read of the fd directory that failed: the fds after it, which
  // may hold /dev/kfd, are not read. glibc's readdir() ends the directory where
  // the read fails with ENOENT, as once the process has exited.
  int list_err = 0;
  // This thread's fd directory, opened at the first file that StatFdTarget() pins.
  std::optional<UniqueFd> own_fds;
  for (;;) {
    errno = 0;
    const dirent* entry = readdir(fd_dir.get());
    if (!entry) {
      list_err = errno;
      break;
    }
    if (entry->d_name[0] == '.') {
      continue;
    }
    FdTarget target;
    const int err = StatFdTarget(dirfd(fd_dir.get()), entry->d_name, &own_fds, &target);
    if (err != 0) {
      // Where the caller may not read which file an fd is either, it may read
      // none of the process's fds (/proc's ptrace access check), so the read
      // fails rather than find no /dev/kfd. Otherwise the fd was closed
      // meanwhile, or links outside /dev/ where statx() is refused (ENOENT), or
      // the stat of its file failed, such as with EACCES on a FUSE file system
      // the caller may not use: a device node's does not.
      if (err == EACCES && !MayReadFdLink(dirfd(fd_dir.get()), entry->d_name)) {
        stat_err = EACCES;
        break;
      }
      // Lacking the fds or the memory to pin the file, or this thread's fd
      // directory (ENOTSUP), says nothing of the file, so the read fails rather
      // than find no /dev/kfd.
      if (err == EMFILE || err == ENFILE || err == ENOMEM || err == ENOTSUP) {
        stat_err = err;
        break;
      }
      if (StatxRefused(err)) {
        refused_err = err;
      }
      if (err != ENOENT) {
        ++unstatable;
        unstatable_err = err;
      }
      continue;
    }
    was_any_fd_read = true;
    if (!target.is_char_device) {
      continue;
    }
    if (majors.kfd != 0 && target.rdev_major == majors.kfd) {
      // More fds for the same file add nothing to match maps against.
      if (std::find(use->kfd_files.begin(), use->kfd_files.end(), target.file) ==
          use->kfd_files.end()) {
        use->kfd_files.push_back(target.file);
      }
      if (what == LocalGpuRead::kKfd) {
        break;
      }
    } else if (majors.drm != 0 && target.rdev_major == majors.drm) {
      drm_minors.insert(target.rdev_minor);
    }
  }
  fd_dir.reset();
  if (stat_err == 0) {
    stat_err = DirReadErrno(list_err);
  }
  // Where both calls refused an fd that links under /dev/ and no fd could be
  // read, they may be refused to this caller, as by a container's seccomp
  // profile that predates statx() and also denies fstatat(), or by the files'
  // own file system. A stat of /proc tells the two apart. If it is refused too,
  // no such fd of any process can be told apart, so the read fails rather than
  // find no /dev/kfd; logged once, since every process is read the same way.
  // Otherwise the process has no /dev/kfd open: a device node's file system
  // does not refuse its stat. A process none of whose fds links under /dev/
  // does not get here: as far as its links tell, it has no /dev/kfd open.
  if (stat_err == 0 && !was_any_fd_read && refused_err != 0) {
    if (AreStatCallsRefused(ProcPathRoot())) {
      static std::atomic<bool> is_logged{false};
      if (!is_logged.exchange(true)) {
        std::ostringstream ss;
        ss << __PRETTY_FUNCTION__ << " | pid " << pid
           << ": cannot read which files its fds are: " << std::strerror(refused_err);
        LOG_ERROR(ss);
      }
      stat_err = ENOTSUP;
    }
  }
  if (stat_err != 0) {
    return stat_err;
  }
  if (unstatable != 0) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | pid " << pid << ": " << unstatable
       << " fds whose file cannot be stat'ed (" << std::strerror(unstatable_err)
       << "), taken as not /dev/kfd";
    LOG_DEBUG(ss);
  }
  const int err =
      use->has_kfd() && what == LocalGpuRead::kQueues
          ? access_errno(ReadLocalQueueGpus(proc_fd.get(), use->kfd_files, &use->queues))
          : 0;
  if (what != LocalGpuRead::kKfd) {
    for (const auto& dev : RocmSMI::getInstance().devices()) {
      // A device whose render node is unknown has minor 0, which is card0's.
      const uint32_t render_minor = dev->drm_render_minor();
      if (render_minor != 0 && dev->kfd_gpu_id() != 0 && drm_minors.count(render_minor) != 0) {
        use->held.insert(dev->kfd_gpu_id());
      }
    }
  }
  return err;
}

// ReadLocalGpuUseWithMajors() for a lookup of one process, with
// GetGpuCharMajors()'s majors, read from /proc/devices again once the last read
// is LocalReadsReusePeriod() old or the file can no longer be opened, as a reload
// of amdgpu can give kfd another one. Also returns its error: ENOENT if KFD is
// not loaded, or that of reading /proc/devices.
static int ReadLocalGpuUse(uint32_t pid, LocalGpuRead what, LocalGpuUse* use) {
  GpuCharMajors majors;
  if (const int err = GetGpuCharMajors(LocalReadsReusePeriod(), &majors); err != 0) {
    return err;
  }
  return ReadLocalGpuUseWithMajors(pid, what, majors, use);
}

// The processes of this PID namespace that have /dev/kfd open, read from /proc,
// for a PID namespace other than the initial one (see IsKfdPidNamespaced()).
// Unlike KFD's list, it holds a child that inherited /dev/kfd through fork()
// without opening it, which KFD does not count as a process of its own. A
// process whose open files the caller may not read is left out. Where /proc is
// unmounted during the listing, each process left reads as one that exited.
static int ScanProcForKfdPids(rsmi_process_info_t* procs, uint32_t num_allocated,
                              uint32_t* num_found) {
  *num_found = 0;

  // Read for each listing, as a reload of amdgpu can give kfd another major,
  // and once for all its processes, which the lookups that follow reuse: where
  // /proc/devices lists no kfd, KFD is not loaded and no process has /dev/kfd
  // open; where it cannot be read, which device is /dev/kfd is not known.
  GpuCharMajors majors;
  if (const int err = GetGpuCharMajors(kNoReuse, &majors); err != 0) {
    return err == ENOENT ? 0 : err;
  }

  // ENOENT, where the /proc directory itself is gone since /proc/devices was
  // read, would tell callers that KFD is not loaded.
  const auto list_errno = [](int err) { return err == ENOENT ? ENOTSUP : DirReadErrno(err); };
  const UniqueDir proc_dir(opendir(ProcPathRoot()));
  if (!proc_dir) {
    return list_errno(errno);
  }

  uint32_t unreadable = 0;
  for (;;) {
    errno = 0;
    const dirent* dentry = readdir(proc_dir.get());
    if (!dentry) {
      // Rather than leave out the processes after a read of /proc that failed.
      if (errno != 0) {
        return list_errno(errno);
      }
      break;
    }
    const std::string pid_str(dentry->d_name);
    if (!is_number(pid_str)) continue;

    const auto pid = static_cast<uint32_t>(strtoul(pid_str.c_str(), nullptr, 10));
    LocalGpuUse use;
    const int err = ReadLocalGpuUseWithMajors(pid, LocalGpuRead::kKfd, majors, &use);
    if (err == EACCES) {
      ++unreadable;
    } else if (err != 0 && err != ENOENT && err != ESRCH) {
      return err;
    }
    if (!use.has_kfd()) {
      continue;
    }
    if (procs && *num_found < num_allocated) {
      procs[*num_found] = {};
      procs[*num_found].process_id = pid;
    }
    ++(*num_found);
  }

  if (unreadable != 0) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | Left out " << unreadable
       << " processes whose open files cannot be read";
    LOG_DEBUG(ss);
  }
  return 0;
}

// A process's GPUs as GetLocalProcessGPUs() last read them, and the GPUs whose
// render node it held open then, with its start time, which tells a process
// from a later one that reuses its PID.
struct LocalGpusEntry {
  uint64_t start_time = 0;
  std::chrono::steady_clock::time_point read_at;
  std::unordered_set<uint64_t> gpus;
  std::unordered_set<uint64_t> held;
};

// The reads of this PID namespace's processes by PID (their GPUs, and the GPUs
// whose render node they hold open), and pruned_at, when the reads too old to
// reuse were last dropped (the clock's epoch at first). Keeping a read first
// drops those reads if a reuse period has passed since pruned_at, so after the
// last call that keeps a read, the remaining reads stay until exit.
// SetProcPathRootForTesting() clears both. Never destroyed, like
// AltContextIndex().
struct LocalGpusMemo {
  std::mutex mtx;  // Guards the rest. No other lock is taken while it is held.
  std::unordered_map<uint32_t, LocalGpusEntry> entries;
  std::chrono::steady_clock::time_point pruned_at;
};

static LocalGpusMemo& LocalGpus() {
  static auto& memo = *new LocalGpusMemo();
  return memo;
}

// The start time of process `pid` (field 22 of /proc/<pid>/stat, in clock
// ticks since boot), or nullopt where it cannot be read.
static std::optional<uint64_t> ReadProcessStartTime(uint32_t pid) {
  const std::string path = std::string(ProcPathRoot()) + "/" + std::to_string(pid) + "/stat";
  std::ifstream file(path);
  std::string line;
  if (!std::getline(file, line)) {
    return std::nullopt;
  }
  // The command name, field 2, is in parentheses and may hold any character,
  // so the fields are counted from the last ')'. The start time is the 20th
  // after it.
  constexpr int kFieldsBeforeStartTime = 19;
  size_t pos = line.rfind(')');
  for (int field = 0; pos != std::string::npos && field <= kFieldsBeforeStartTime; ++field) {
    pos = line.find(' ', pos + 1);
  }
  if (pos == std::string::npos) {
    return std::nullopt;
  }
  const char* first = line.data() + pos + 1;
  const char* last = line.data() + line.size();
  uint64_t start_time = 0;
  const auto [ptr, ec] = std::from_chars(first, last, start_time);
  if (ec != std::errc() || ptr == first || (ptr != last && *ptr != ' ')) {
    return std::nullopt;
  }
  return start_time;
}

// Whether the caller may open process `pid`'s fd directory and its maps, as
// ReadLocalGpuUse() must to read which GPUs it uses. Its fds are read under
// the same ptrace access check as its maps.
static bool MayReadLocalGpuUse(uint32_t pid) {
  const std::string proc_path = std::string(ProcPathRoot()) + "/" + std::to_string(pid);
  const UniqueFd proc_fd = OpenDirFd(proc_path);
  return proc_fd && OpenDirAt(proc_fd.get(), "fd") != nullptr &&
         OpenFileAt(proc_fd.get(), "maps") != nullptr;
}

// The GPUs (or, if `held`, the GPUs whose render node it held open) that a
// read of process `pid` kept less than `period` ago, if that read was of the
// process that has `start_time`, and the caller may still open what it opened:
// the process's fd directory and maps, and /proc/devices. A caller whose
// credentials changed since the read, such as a forked child that dropped root,
// may not. nullopt otherwise. A seccomp filter set since the read is not
// checked.
static std::optional<std::unordered_set<uint64_t>> ReusedLocalGpus(uint32_t pid,
                                                                   uint64_t start_time,
                                                                   std::chrono::milliseconds period,
                                                                   bool held) {
  std::optional<std::unordered_set<uint64_t>> reused;
  {
    LocalGpusMemo& memo = LocalGpus();
    std::lock_guard<std::mutex> lock(memo.mtx);
    const auto it = memo.entries.find(pid);
    if (it != memo.entries.end() && it->second.start_time == start_time &&
        IsFresh(it->second.read_at, std::chrono::steady_clock::now(), period)) {
      reused = held ? it->second.held : it->second.gpus;
    }
  }
  if (reused.has_value() && MayReadLocalGpuUse(pid) && CanOpenProcDevices()) {
    return reused;
  }
  return std::nullopt;
}

// The GPUs, by KFD id, that process `pid` of this PID namespace uses: those it
// created queues on or, if none is found, those whose render node it holds
// open. A process without /dev/kfd open, or that exits during the read, uses
// none. A read is reused for LocalReadsReusePeriod() from the read that kept
// it (ReusedLocalGpus()), so that a sweep over several GPUs within that time
// parses each process's maps once.
static int GetLocalProcessGPUs(uint32_t pid, std::unordered_set<uint64_t>* gpus) {
  const std::chrono::milliseconds reuse_period = LocalReadsReusePeriod();
  const std::optional<uint64_t> start_time = ReadProcessStartTime(pid);
  if (start_time.has_value()) {
    const auto reused = ReusedLocalGpus(pid, *start_time, reuse_period, /*held=*/false);
    if (reused.has_value()) {
      gpus->insert(reused->begin(), reused->end());
      return 0;
    }
  }
  LocalGpuUse use;
  const int err = ReadLocalGpuUse(pid, LocalGpuRead::kQueues, &use);
  if (err == ENOENT || err == ESRCH) {
    return 0;
  }
  if (err != 0) {
    return err;
  }
  std::unordered_set<uint64_t> used;
  if (use.has_kfd()) {
    used = use.queues.empty() ? use.held : use.queues;
  }
  gpus->insert(used.begin(), used.end());
  // A process without /dev/kfd open is read again next time, as it may open it.
  if (start_time.has_value() && use.has_kfd()) {
    const auto now = std::chrono::steady_clock::now();
    LocalGpusMemo& memo = LocalGpus();
    std::lock_guard<std::mutex> lock(memo.mtx);
    // Drop the reads that are too old to reuse, such as those of exited
    // processes, at most once per period rather than each time a read is kept.
    if (!IsFresh(memo.pruned_at, now, reuse_period)) {
      for (auto it = memo.entries.begin(); it != memo.entries.end();) {
        it =
            IsFresh(it->second.read_at, now, reuse_period) ? std::next(it) : memo.entries.erase(it);
      }
      memo.pruned_at = now;
    }
    memo.entries[pid] = LocalGpusEntry{*start_time, now, std::move(used), std::move(use.held)};
  }
  return 0;
}

static const char* kKFDContextPrefix = "context_";  // Prefix for secondary KFD contexts

// KFD Node Property strings
// static const char *kKFDNodePropCPU_CORES_COUNTStr =    "cpu_cores_count";
// static const char *kKFDNodePropSIMD_COUNTStr =         "simd_count";
// static const char *kKFDNodePropMEM_BANKS_COUNTStr =    "mem_banks_count";
// static const char *kKFDNodePropCACHES_COUNTStr =       "caches_count";
// static const char *kKFDNodePropIO_LINKS_COUNTStr =     "io_links_count";
// static const char *kKFDNodePropCPU_CORE_ID_BASEStr =   "cpu_core_id_base";
// static const char *kKFDNodePropSIMD_ID_BASEStr =       "simd_id_base";
// static const char *kKFDNodePropMAX_WAVES_PER_SIMDStr = "max_waves_per_simd";
// static const char *kKFDNodePropLDS_SIZE_IN_KBStr =     "lds_size_in_kb";
// static const char *kKFDNodePropGDS_SIZE_IN_KBStr =     "gds_size_in_kb";
// static const char *kKFDNodePropNUM_GWSStr =            "num_gws";
// static const char *kKFDNodePropWAVE_FRONT_SIZEStr =    "wave_front_size";

static const char* kKFDNodePropARRAY_COUNTStr = "array_count";
static const char* kKFDNodePropSIMD_ARRAYS_PER_ENGINEStr = "simd_arrays_per_engine";
static const char* kKFDNodePropCU_PER_SIMD_ARRAYStr = "cu_per_simd_array";
// static const char *kKFDNodePropSIMD_PER_CUStr = "simd_per_cu";
// static const char *kKFDNodePropMAX_SLOTS_SCRATCH_CUStr =
//                                                     "max_slots_scratch_cu";

// static const char *kKFDNodePropVENDOR_IDStr =          "vendor_id";
// static const char *kKFDNodePropDEVICE_IDStr =          "device_id";
static const char* kKFDNodePropLOCATION_IDStr = "location_id";
static const char* kKFDNodePropDOMAINStr = "domain";
// static const char *kKFDNodePropDRM_RENDER_MINORStr =   "drm_render_minor";
static const char* kKFDNodePropHIVE_IDStr = "hive_id";
// static const char *kKFDNodePropNUM_SDMA_ENGINESStr =   "num_sdma_engines";
// static const char *kKFDNodePropNUM_SDMA_XGMI_ENGINESStr =
//                                                   "num_sdma_xgmi_engines";
// static const char *kKFDNodePropNUM_SDMA_QUEUES_PER_ENGINEStr =
//                                              "num_sdma_queues_per_engine";
// static const char *kKFDNodePropNUM_CP_QUEUESStr =      "num_cp_queues";
// static const char *kKFDNodePropMAX_ENGINE_CLK_FCOMPUTEStr =
//                                                 "max_engine_clk_fcompute";
// static const char *kKFDNodePropLOCAL_MEM_SIZEStr =     "local_mem_size";
// static const char *kKFDNodePropFW_VERSIONStr =         "fw_version";
// static const char *kKFDNodePropCAPABILITYStr =         "capability";
// static const char *kKFDNodePropDEBUG_PROPStr =         "debug_prop";
// static const char *kKFDNodePropSDMA_FW_VERSIOStr =     "sdma_fw_versio";
// static const char *kKFDNodePropMAX_ENGINE_CLK_CCOMPUTEStr =
//                                                "max_engine_clk_ccompute";

// KFD process file prefixes for extracting GPU IDs
static const char* kKFDStatsPrefix = "stats_";
static const char* kKFDCountersPrefix = "counters_";
static const char* kKFDSdmaPrefix = "sdma_";

static bool is_number(const std::string& s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), ::isdigit);
}

// Parses a sysfs value that is_number() accepts. Returns false for anything
// else, including a value too large for 64 bits.
static bool ParseU64(const std::string& s, uint64_t* val) {
  if (!is_number(s)) {
    return false;
  }
  const char* last = s.data() + s.size();
  const auto [ptr, ec] = std::from_chars(s.data(), last, *val);
  return ec == std::errc() && ptr == last;
}

// Parses a PID that is_number() accepts. Returns false for anything else,
// including a value too large for a PID, where std::stoul() would throw or a
// cast would wrap.
static bool ParsePid(const std::string& s, uint32_t* pid) {
  uint64_t val = 0;
  if (!ParseU64(s, &val) || val > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  *pid = static_cast<uint32_t>(val);
  return true;
}

// a + b, capped one below UINT64_MAX, which callers read as "unknown".
static uint64_t AddCapped(uint64_t a, uint64_t b) {
  constexpr uint64_t kMaxKnown = std::numeric_limits<uint64_t>::max() - 1;
  return (b > kMaxKnown || a > kMaxKnown - b) ? kMaxKnown : a + b;
}

// Whether a sysfs error means the entry went away with its exiting process:
// it is missing, or was removed after the lookup (ENODEV from open or read).
static bool SysfsEntryGone(int err) { return err == ENOENT || err == ENODEV; }

// Opens `path` to read, again while open() is interrupted by a signal. Where
// it fails, the fd is not valid and errno says why.
static UniqueFd OpenToRead(const std::string& path) {
  int fd = -1;
  do {
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  } while (fd < 0 && errno == EINTR);
  return UniqueFd(fd);
}

// Reads a KFD process file, which holds one number. Unlike ReadSysfsStr(), it
// returns the errno of a failed open() or read(), so a file removed with its
// exiting process (ENOENT, ENODEV) can be told from a running process's read
// error. An empty value, or one too long for any number, is ENXIO.
static int ReadKfdProcessFile(const std::string& path, std::string* value) {
  value->clear();
  const UniqueFd fd = OpenToRead(path);
  int err = fd ? 0 : errno;
  const char* cause = nullptr;
  if (fd) {
    // sysfs returns the whole value in the first read; a 64-bit number and its
    // newline take 21 bytes.
    char buf[64];
    ssize_t n = 0;
    do {
      n = read(fd.get(), buf, sizeof(buf));
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
      err = errno;
    } else if (n == 0 || static_cast<size_t>(n) == sizeof(buf)) {
      err = ENXIO;
      cause = n == 0 ? "empty value" : "value too long";
    } else {
      value->assign(buf, static_cast<size_t>(n));
      if (value->back() == '\n') {
        value->pop_back();
      }
    }
  }
  if (err != 0 && !SysfsEntryGone(err)) {
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | Fail | " << path << " | "
       << (cause != nullptr ? cause : std::strerror(err));
    LOG_ERROR(ss);
  }
  return err;
}

// Collect the "context_<id>" secondary-context directories under proc_path as
// full paths (e.g. /sys/class/kfd/kfd/proc/1685/context_0).
//
// Returns 0 where the whole listing was read, ENOENT or ENODEV where proc_path
// is gone (a process can exit during a sweep, as a context can be destroyed
// mid-scan), and DirReadErrno() of the failed read's errno where reading the
// directory's entries fails partway, which would otherwise read as the end of
// the directory and silently drop the contexts after it. The paths read before
// a failed read are still filled in; the caller decides what a non-zero return
// means.
static int GetSecondaryContextPaths(const std::string& proc_path,
                                    std::vector<std::string>* context_paths) {
  context_paths->clear();
  const UniqueDir dir(opendir(proc_path.c_str()));
  if (!dir) {
    return errno;
  }
  for (;;) {
    errno = 0;
    const dirent* entry = readdir(dir.get());
    if (entry == nullptr) {
      const int read_err = errno;
      if (read_err != 0) {
        return DirReadErrno(read_err);
      }
      break;
    }
    // Skip . and ..
    if (entry->d_name[0] == '.') {
      continue;
    }
    // Check if the entry starts with "context_"
    if (strncmp(entry->d_name, kKFDContextPrefix, strlen(kKFDContextPrefix)) == 0) {
      const std::string context_path = proc_path + "/" + entry->d_name;
      // Verify it's a directory
      struct stat st;
      if (stat(context_path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        context_paths->push_back(context_path);
      }
    }
  }
  return 0;
}

static std::string KFDDevicePath(uint32_t dev_id) {
  std::string node_path = KFDNodesPathRoot();
  node_path += '/';
  node_path += std::to_string(dev_id);
  return node_path;
}

// A generic function to extract out a property from file.
// return empty string if file or property not found
// Assume the property_name is at the beginning of the line.
static std::string get_properties_from_file(const std::string& file_name,
                                            const std::string& property_name) {
  std::ifstream infile(file_name);
  if (!infile) return "";
  std::string line;
  while (std::getline(infile, line)) {
    std::istringstream iss(line);
    // the property name is at the beginning of the line
    if (line.rfind(property_name.c_str(), 0) == 0) {
      return line.substr(property_name.length());
    }
  }
  return "";
}

static int OpenKFDNodeFile(uint32_t dev_id, std::string node_file, std::ifstream* fs) {
  std::string line;
  int ret;
  std::string f_path;
  bool reg_file;

  assert(fs != nullptr);

  f_path = KFDDevicePath(dev_id);
  f_path += "/";
  f_path += node_file;

  ret = isRegularFile(f_path, &reg_file);

  if (ret != 0) {
    return ret;
  }
  if (!reg_file) {
    return ENOENT;
  }

  fs->open(f_path);

  if (!fs->is_open()) {
    return errno;
  }

  return 0;
}

bool KFDNodeSupported(uint32_t node_indx) {
  std::ifstream fs;
  bool ret = true;
  int err;
  err = OpenKFDNodeFile(node_indx, "properties", &fs);

  if (err == ENOENT) {
    return false;
  }
  if (fs.peek() == std::ifstream::traits_type::eof()) {
    ret = false;
  }
  fs.close();
  return ret;
}

int ReadKFDDeviceProperties(uint32_t kfd_node_id, std::vector<std::string>* retVec) {
  std::string line;
  int ret;
  std::ifstream fs;
  std::string properties_path;
  std::ostringstream ss;

  assert(retVec != nullptr);

  ret = OpenKFDNodeFile(kfd_node_id, "properties", &fs);

  if (ret) {
    return ret;
  }

  ss << __PRETTY_FUNCTION__ << " | properties file contains = {";
  while (std::getline(fs, line)) {
    retVec->push_back(line);
    ss << line << ",\n";
  }
  ss << "}";
  // Leaving below to debug any future properties file changes
  // LOG_DEBUG(ss);

  if (retVec->empty()) {
    fs.close();
    return ENOENT;
  }
  // Remove any *trailing* empty (whitespace) lines
  while (!retVec->empty() && retVec->back().find_first_not_of(" \t\n\v\f\r") == std::string::npos) {
    retVec->pop_back();
  }

  fs.close();

  // Return error if vector became empty after removing whitespace-only lines
  if (retVec->empty()) {
    return ENOENT;
  }

  return 0;
}

int ReadKFDGpuId(uint32_t kfd_node_id, uint64_t* gpu_id) {
  std::string line;
  int ret;
  std::ifstream fs;
  std::string gpu_id_str;

  assert(gpu_id != nullptr);

  ret = OpenKFDNodeFile(kfd_node_id, "gpu_id", &fs);

  if (ret) {
    fs.close();
    return ret;
  }

  std::stringstream ss;
  ss << fs.rdbuf();
  fs.close();

  gpu_id_str = ss.str();

  gpu_id_str.erase(std::remove(gpu_id_str.begin(), gpu_id_str.end(), '\n'), gpu_id_str.end());

  if (!is_number(gpu_id_str)) {
    return ENXIO;
  }

  *gpu_id = std::stoull(gpu_id_str);
  return 0;
}

static int ReadKFDGpuName(uint32_t kfd_node_id, std::string* gpu_name) {
  std::string line;
  int ret;
  std::ifstream fs;

  assert(gpu_name != nullptr);

  ret = OpenKFDNodeFile(kfd_node_id, "name", &fs);

  if (ret) {
    fs.close();
    return ret;
  }

  std::stringstream ss;
  ss << fs.rdbuf();
  fs.close();

  *gpu_name = ss.str();

  gpu_name->erase(std::remove(gpu_name->begin(), gpu_name->end(), '\n'), gpu_name->end());

  return 0;
}

// readdir() of a sysfs directory can skip an entry that exists the whole time
// when another entry is removed during the scan. A process is missed only if
// every one of these scans of the KFD process root skips it.
constexpr int kKfdProcRootScans = 2;

// The names in the KFD process root that any of kKfdProcRootScans scans saw, in
// the order first seen. Returns 0; where the first scan cannot open the root,
// the open's errno, and where it cannot read the root's entries, DirReadErrno()
// of the read's. A later scan that cannot keeps the names already seen.
static int ListKfdProcRoot(std::vector<std::string>* names) {
  names->clear();
  std::unordered_set<std::string> seen;
  for (int scan = 0; scan < kKfdProcRootScans; ++scan) {
    const UniqueDir proc_dir(opendir(KFDProcPathRoot()));
    if (!proc_dir) {
      return scan == 0 ? errno : 0;
    }
    for (;;) {
      errno = 0;
      const dirent* dentry = readdir(proc_dir.get());
      if (dentry == nullptr) {
        const int err = errno;
        if (err != 0 && scan == 0) {
          return DirReadErrno(err);
        }
        break;
      }
      if (dentry->d_name[0] != '.' && seen.insert(dentry->d_name).second) {
        names->emplace_back(dentry->d_name);
      }
    }
  }
  return 0;
}

// The alternate-context dirs ("pid:<owner>-id:<n>", a rarely-used layout for
// multi-context processes) in one listing of the KFD process root, as full
// paths by owner PID.
struct KfdAltContextIndex {
  std::mutex mtx;  // Guards the rest. No other lock is taken while it is held.
  std::unordered_map<long, std::vector<std::string>> dirs;
  std::chrono::steady_clock::time_point listed_at{};
  bool is_valid = false;
};

// Never destroyed: a thread can still be reading processes while static
// destructors run at exit.
static KfdAltContextIndex& AltContextIndex() {
  static auto& index = *new KfdAltContextIndex();
  return index;
}

void SetKFDProcPathRootForTesting(const char* path) {
  KfdAltContextIndex& index = AltContextIndex();
  std::lock_guard<std::mutex> lock(index.mtx);
  g_kfd_proc_path_root_override = path;
  // The index lists the previous root's directories.
  index.dirs.clear();
  index.is_valid = false;
}

void SetProcPathRootForTesting(const char* path) {
  g_proc_path_root_override.store(path);
  // The namespace, the majors and the processes' GPUs were read from the
  // previous /proc.
  g_pid_namespace_cache.store(0, std::memory_order_relaxed);
  {
    GpuCharMajorsCache& majors = CharMajors();
    std::lock_guard<std::mutex> majors_lock(majors.mtx);
    majors.majors = GpuCharMajors{};
  }
  LocalGpusMemo& memo = LocalGpus();
  std::lock_guard<std::mutex> lock(memo.mtx);
  memo.entries.clear();
  memo.pruned_at = {};
}

// Rebuilds the index from the root `names` listed at `listed_at`, unless it
// already holds a later listing. The caller holds index->mtx.
static void UpdateAltContextIndexLocked(const std::vector<std::string>& names,
                                        std::chrono::steady_clock::time_point listed_at,
                                        KfdAltContextIndex* index) {
  if (index->is_valid && listed_at <= index->listed_at) {
    return;
  }
  index->dirs.clear();
  for (const std::string& name : names) {
    // Match exactly "pid:<owner>-id:<n>" and bucket the full path by <owner>.
    if (strncmp(name.c_str(), "pid:", 4) != 0) {
      continue;
    }
    char* end = nullptr;
    long owner = strtol(name.c_str() + 4, &end, 10);
    if (end == name.c_str() + 4) {  // no digits after "pid:"
      continue;
    }
    if (strncmp(end, "-id:", 4) != 0) {  // require "pid:<owner>-id:"
      continue;
    }
    index->dirs[owner].push_back(std::string(KFDProcPathRoot()) + "/" + name);
  }
  index->listed_at = listed_at;
  index->is_valid = true;
}

static void UpdateAltContextIndex(const std::vector<std::string>& names,
                                  std::chrono::steady_clock::time_point listed_at) {
  KfdAltContextIndex& index = AltContextIndex();
  std::lock_guard<std::mutex> lock(index.mtx);
  UpdateAltContextIndexLocked(names, listed_at, &index);
}

int GetProcessInfo(rsmi_process_info_t* procs, uint32_t num_allocated, uint32_t* num_procs_found) {
  assert(num_procs_found != nullptr);

  *num_procs_found = 0;

  // In a PID namespace, KFD's directories are not named by this namespace's
  // PIDs (see IsKfdPidNamespaced()): list its processes that have /dev/kfd open.
  if (IsKfdPidNamespaced()) {
    return ScanProcForKfdPids(procs, num_allocated, num_procs_found);
  }

  const auto listed_at = std::chrono::steady_clock::now();
  std::vector<std::string> names;
  const int err = ListKfdProcRoot(&names);
  if (err != 0) {
    return err;
  }
  // The per-process reads that follow this listing see the alternate contexts
  // it found, not an older listing's.
  UpdateAltContextIndex(names, listed_at);

  // Keep track of PIDs we've already seen to avoid duplicates
  // (e.g., if both "1234" and "pid:1234-id:1" exist)
  std::unordered_set<uint32_t> seen_pids;

  for (const std::string& proc_id_str : names) {
    // Check if the entry is a plain number (traditional format)
    uint32_t pid = 0;
    if (is_number(proc_id_str)) {
      if (!ParsePid(proc_id_str, &pid)) {
        continue;
      }
      if (seen_pids.find(pid) == seen_pids.end()) {
        seen_pids.insert(pid);
        if (procs && *num_procs_found < num_allocated) {
          procs[*num_procs_found].process_id = pid;
        }
        ++(*num_procs_found);
      }
    }
    // Check for "pid:XXXX-id:X" format (alternative format for multi-context processes)
    else if (proc_id_str.find("pid:") == 0) {
      // Extract PID from "pid:XXXX-id:X" format
      size_t dash_pos = proc_id_str.find('-');
      if (dash_pos != std::string::npos) {
        std::string pid_part =
            proc_id_str.substr(4, dash_pos - 4);  // Extract XXXX from "pid:XXXX-id:X"
        if (ParsePid(pid_part, &pid)) {
          if (seen_pids.find(pid) == seen_pids.end()) {
            seen_pids.insert(pid);
            if (procs && *num_procs_found < num_allocated) {
              procs[*num_procs_found].process_id = pid;
            }
            ++(*num_procs_found);
          }
        }
      }
    }
    // Skip unexpected entries that don't match known formats
    // (e.g., non-numeric, non-pid: format files/directories)
  }
  return 0;
}

// Return the KFD proc-root "pid:<pid>-id:<n>" alternate-context dirs for `pid`
// (a rarely-used layout for multi-context processes), as full paths.
//
// Scanning the proc root per PID makes a sweep over P processes O(P^2), so the
// index is shared: GetProcessInfo() rebuilds it from each listing, and a lookup
// rebuilds it when it is older than kTtl. A caller that reads a PID without
// listing processes first can therefore miss a context created up to kTtl ago,
// which is fine for a monitoring read. kTtl is a fixed internal constant on
// purpose: raising it hides contexts for longer, lowering it restores the
// O(P^2) scan for those callers.
static std::vector<std::string> KfdAltContextRootDirsForPid(long pid) {
  constexpr std::chrono::milliseconds kTtl{500};
  KfdAltContextIndex& index = AltContextIndex();
  std::lock_guard<std::mutex> lock(index.mtx);
  const auto now = std::chrono::steady_clock::now();
  if (!index.is_valid || (now - index.listed_at) > kTtl) {
    // A root that cannot be listed has no alternate-context dirs to report.
    // The failed listing is not stored, where it would turn away a successful
    // one that started earlier.
    std::vector<std::string> names;
    if (ListKfdProcRoot(&names) != 0) {
      return {};
    }
    UpdateAltContextIndexLocked(names, now, &index);
  }
  auto it = index.dirs.find(pid);
  if (it == index.dirs.end()) {
    return {};
  }
  return it->second;
}

int GetKfdGpuIdsForPid(long pid, std::unordered_set<uint64_t>* out) {
  if (!out) return EINVAL;
  out->clear();

  // In a PID namespace, KFD's directory named pid is not this process's (see
  // IsKfdPidNamespaced()). KFD's files name each GPU a process binds, which the
  // ROCm runtime does for every GPU it can see, opening its render node: report
  // each GPU whose render node the process holds open. A read of the process
  // that GetLocalProcessGPUs() kept, as a listing has just made, is reused.
  if (IsKfdPidNamespaced()) {
    const auto local_pid = static_cast<uint32_t>(pid);
    if (const std::optional<uint64_t> start_time = ReadProcessStartTime(local_pid)) {
      auto held = ReusedLocalGpus(local_pid, *start_time, LocalReadsReusePeriod(), /*held=*/true);
      if (held.has_value()) {
        *out = std::move(*held);
        return 0;
      }
    }
    LocalGpuUse use;
    const int err = ReadLocalGpuUse(local_pid, LocalGpuRead::kHeld, &use);
    if (err == ENOENT || err == ESRCH || (err == 0 && !use.has_kfd())) {
      return ESRCH;
    }
    if (err != 0) {
      return err;
    }
    *out = std::move(use.held);
    return 0;
  }

  std::string pdir = std::string(KFDProcPathRoot()) + "/" + std::to_string(pid);

  // Extract GPU IDs from the per-GPU files in a directory. Returns 0, ENOENT or
  // ENODEV where the directory is gone (a process can exit mid-sweep), and
  // DirReadErrno() of the failed read's errno where reading its entries fails
  // partway, which would otherwise read as the end of the directory and
  // silently drop the GPUs after it. The IDs read before a failed read are
  // still kept; the caller decides what a non-zero return means.
  auto extract_gpu_ids_from_dir = [&out](const std::string& dir_path) -> int {
    const UniqueDir d(opendir(dir_path.c_str()));
    if (!d) {
      return errno;
    }

    for (;;) {
      errno = 0;
      const dirent* e = readdir(d.get());
      if (e == nullptr) {
        const int read_err = errno;
        if (read_err != 0) {
          return DirReadErrno(read_err);
        }
        break;
      }
      if (e->d_name[0] == '.') continue;  // skip "."/".." and hidden entries

      // Grab KFD GPU id from one of these fields
      if (!strncmp(e->d_name, kKFDStatsPrefix, strlen(kKFDStatsPrefix))) {
        out->insert(strtoull(e->d_name + strlen(kKFDStatsPrefix), nullptr, 10));
      } else if (!strncmp(e->d_name, kKFDVramPrefix, strlen(kKFDVramPrefix))) {
        out->insert(strtoull(e->d_name + strlen(kKFDVramPrefix), nullptr, 10));
      } else if (!strncmp(e->d_name, kKFDCountersPrefix, strlen(kKFDCountersPrefix))) {
        out->insert(strtoull(e->d_name + strlen(kKFDCountersPrefix), nullptr, 10));
      } else if (!strncmp(e->d_name, kKFDSdmaPrefix, strlen(kKFDSdmaPrefix))) {
        out->insert(strtoull(e->d_name + strlen(kKFDSdmaPrefix), nullptr, 10));
      }
    }
    return 0;
  };

  const UniqueDir d(opendir(pdir.c_str()));
  if (!d) {
    // A process can exit between the check for its directory and this open.
    return SysfsEntryGone(errno) ? ESRCH : errno;
  }

  // Use the lambda for the primary process directory (instead of duplicating code)
  int extract_err = extract_gpu_ids_from_dir(pdir);
  if (extract_err != 0 && !SysfsEntryGone(extract_err)) {
    return extract_err;
  }

  // Also check secondary contexts (context_xxxx directories)
  // These are created by the KFD multiple contexts feature
  std::vector<std::string> context_paths;
  int ctx_err = GetSecondaryContextPaths(pdir, &context_paths);
  if (ctx_err != 0 && !SysfsEntryGone(ctx_err)) {
    return ctx_err;
  }
  for (const auto& context_path : context_paths) {
    extract_err = extract_gpu_ids_from_dir(context_path);
    if (extract_err != 0 && !SysfsEntryGone(extract_err)) {
      return extract_err;
    }
  }

  // Also check for "pid:PID-id:X" format directories at the parent level
  // (another format used for multi-context processes). Resolved from a cached
  // single scan of the KFD proc root so a sweep over many PIDs does not re-scan
  // the whole root once per PID.
  for (const auto& alternate_path : KfdAltContextRootDirsForPid(pid)) {
    extract_err = extract_gpu_ids_from_dir(alternate_path);
    if (extract_err != 0 && !SysfsEntryGone(extract_err)) {
      return extract_err;
    }

    // Also check for context_xxxx in this alternate path
    std::vector<std::string> alt_context_paths;
    ctx_err = GetSecondaryContextPaths(alternate_path, &alt_context_paths);
    if (ctx_err != 0 && !SysfsEntryGone(ctx_err)) {
      return ctx_err;
    }
    for (const auto& alt_context_path : alt_context_paths) {
      extract_err = extract_gpu_ids_from_dir(alt_context_path);
      if (extract_err != 0 && !SysfsEntryGone(extract_err)) {
        return extract_err;
      }
    }
  }

  return 0;
}

// Read the gpuid files found in all the <queue id> dirs and put them in
// gpus_found.
// Directory structure:
//     /sys/class/kfd/kfd/proc/<pid>/queues/<queue id>/gpuid
//     /sys/class/kfd/kfd/proc/<pid>/context_<id>/queues/<queue id>/gpuid (for secondary contexts)

int GetProcessGPUs(uint32_t pid, std::unordered_set<uint64_t>* gpu_set) {
  int err;

  assert(gpu_set != nullptr);
  if (gpu_set == nullptr) {
    return RSMI_STATUS_INVALID_ARGS;
  }

  // In a PID namespace, KFD's directory named pid is not this process's (see
  // IsKfdPidNamespaced()): read its GPUs from its own files.
  if (IsKfdPidNamespaced()) {
    return GetLocalProcessGPUs(pid, gpu_set);
  }

  std::string proc_path = std::string(KFDProcPathRoot()) + "/" + std::to_string(pid);

  // Helper lambda to read GPU IDs from queues in a given base path
  auto read_gpus_from_queues = [&](const std::string& base_path) -> int {
    std::string queues_dir = base_path + "/queues";
    const UniqueDir queues_dir_hd(opendir(queues_dir.c_str()));

    if (!queues_dir_hd) {
      // A context without queues has no queues directory, nor has a process
      // that exited.
      const int open_err = errno;
      return SysfsEntryGone(open_err) ? 0 : open_err;
    }

    std::string tmp;

    // A read that fails partway would otherwise read as the end of the
    // directory, returning the GPUs read so far with success.
    for (;;) {
      errno = 0;
      const dirent* q_dentry = readdir(queues_dir_hd.get());
      if (q_dentry == nullptr) {
        const int read_err = errno;
        if (read_err != 0) {
          return DirReadErrno(read_err);
        }
        break;
      }

      if (q_dentry->d_name[0] == '.') {
        continue;
      }

      if (!is_number(q_dentry->d_name)) {
        continue;
      }

      std::string q_gpu_id_str = queues_dir + '/' + q_dentry->d_name + "/gpuid";

      // A queue destroyed during the scan is missing, or fails with ENODEV.
      int read_err = ReadKfdProcessFile(q_gpu_id_str, &tmp);
      if (SysfsEntryGone(read_err)) {
        continue;
      }
      if (read_err != 0) {
        return read_err;
      }

      uint64_t val = 0;
      if (!ParseU64(tmp, &val)) {
        std::cerr << "Error; read invalid data: " << tmp << " from " << q_gpu_id_str << std::endl;
        return ENXIO;  // Return "no such device" if we read an invalid gpu id
      }
      gpu_set->insert(val);
    }

    return 0;
  };

  // Read from primary process queues
  err = read_gpus_from_queues(proc_path);
  if (err != 0 && err != ESRCH) {
    return err;
  }

  // Read from secondary context queues
  std::vector<std::string> context_paths;
  int ctx_err = GetSecondaryContextPaths(proc_path, &context_paths);
  if (ctx_err != 0 && !SysfsEntryGone(ctx_err)) {
    return ctx_err;
  }
  for (const auto& context_path : context_paths) {
    err = read_gpus_from_queues(context_path);
    if (err != 0 && err != ESRCH) {
      return err;
    }
  }

  // Also check for "pid:PID-id:X" format directories at the parent level
  // (another format used for multi-context processes). Resolved from a cached
  // single scan of the KFD proc root so a sweep over many PIDs does not re-scan
  // the whole root once per PID.
  for (const auto& alternate_path : KfdAltContextRootDirsForPid(pid)) {
    err = read_gpus_from_queues(alternate_path);
    if (err != 0 && err != ESRCH) {
      return err;
    }

    // Also check for context_xxxx in this alternate path
    std::vector<std::string> alt_context_paths;
    ctx_err = GetSecondaryContextPaths(alternate_path, &alt_context_paths);
    if (ctx_err != 0 && !SysfsEntryGone(ctx_err)) {
      return ctx_err;
    }
    for (const auto& alt_context_path : alt_context_paths) {
      err = read_gpus_from_queues(alt_context_path);
      if (err != 0 && err != ESRCH) {
        return err;
      }
    }
  }

  // Active queues are the authoritative signal for GPUs a process is actively
  // running work on. A process can also hold a VRAM allocation on a GPU without
  // a live queue (e.g. memory staged before/after a kernel), so also attribute
  // it to any GPU whose per-node vram_<gpuid> file reports a non-zero size.
  // The stats/counters/sdma per-node files are deliberately not used: opening
  // /dev/kfd creates them for the whole topology, so they exist (as zero) for
  // every GPU and would attribute an idle process to all of them.
  {
    const UniqueDir pd(opendir(proc_path.c_str()));
    if (!pd && !SysfsEntryGone(errno)) {
      return errno;
    }
    if (pd) {
      // A read that fails partway would otherwise read as the end of the
      // directory, missing the GPUs whose vram files come after it.
      for (;;) {
        errno = 0;
        const dirent* de = readdir(pd.get());
        if (de == nullptr) {
          const int read_err = errno;
          if (read_err != 0) {
            return DirReadErrno(read_err);
          }
          break;
        }
        if (strncmp(de->d_name, kKFDVramPrefix, strlen(kKFDVramPrefix)) != 0) continue;
        std::string gpu_id_str = de->d_name + strlen(kKFDVramPrefix);
        if (gpu_id_str.empty() || !is_number(gpu_id_str)) continue;

        std::string vram_bytes;
        const int read_err =
            ReadKfdProcessFile(std::string(proc_path) + "/" + de->d_name, &vram_bytes);
        if (SysfsEntryGone(read_err)) {
          continue;
        }
        if (read_err != 0) {
          return read_err;
        }
        uint64_t bytes = 0;
        if (!ParseU64(vram_bytes, &bytes)) {
          return ENXIO;
        }
        if (bytes > 0) {
          gpu_set->insert(strtoull(gpu_id_str.c_str(), nullptr, 10));
        }
      }
    }
  }

  return 0;
}

static int CheckValidProcessInfoData(const std::string& s, int sysfs_ret) {
  // A KFD process file always holds a number.
  if (sysfs_ret == 0 && !is_number(s)) {
    return ENXIO;
  }
  return sysfs_ret;
}

// Reads a KFD statistic of a process into `val`. A missing file, as some GFX
// revisions do not provide one, sets it to KFD_STATS_INVALID and returns
// ENOENT, so the caller can tell whether the process exited meanwhile.
static int GetProcessKFDStats(const std::string& path, uint32_t& val) {
  std::string tmp;
  int err = ReadKfdProcessFile(path, &tmp);
  auto sysfs_data_errcode = CheckValidProcessInfoData(tmp, err);

  if (sysfs_data_errcode == ENOENT) {
    val = KFD_STATS_INVALID;
    return ENOENT;
  }
  if (sysfs_data_errcode != 0) {
    return sysfs_data_errcode;
  }
  uint64_t stat = 0;
  if (!ParseU64(tmp, &stat)) {
    return ENXIO;
  }
  // evicted_ms is 64-bit. KFD_STATS_INVALID means "not available", so a
  // larger value saturates one below it.
  val = static_cast<uint32_t>(std::min<uint64_t>(stat, KFD_STATS_INVALID - 1));
  return 0;
}

bool KfdProcessExists(uint32_t pid) {
  if (IsKfdPidNamespaced()) {
    LocalGpuUse use;
    const int err = ReadLocalGpuUse(pid, LocalGpuRead::kKfd, &use);
    // A process whose open files cannot be read still runs.
    return err == 0 ? use.has_kfd() : !(err == ENOENT || err == ESRCH);
  }
  const std::string path = std::string(KFDProcPathRoot()) + "/" + std::to_string(pid);
  return FileExists(path.c_str());
}

bool KfdProcessExitedDuringRead(uint32_t pid, int err) {
  return err == ESRCH || err == ENODEV || (err != 0 && !KfdProcessExists(pid));
}

rsmi_process_info_t MakeUnavailableProcessInfo(uint32_t pid) {
  return rsmi_process_info_t{pid, std::numeric_limits<uint64_t>::max(),
                             std::numeric_limits<uint64_t>::max(), KFD_STATS_INVALID,
                             KFD_STATS_INVALID};
}

int KfdVramIsInGtt(uint32_t dv_ind, bool* is_in_gtt) {
  *is_in_gtt = false;
  RocmSMI& smi = RocmSMI::getInstance();
  const auto& devices = smi.devices();
  if (dv_ind >= devices.size()) {
    return EINVAL;
  }
  const auto node = smi.kfd_node_map().find(devices[dv_ind]->kfd_gpu_id());
  if (node == smi.kfd_node_map().end()) {
    return ENOENT;
  }
  uint64_t kfd_memory = 0;
  if (const int err = node->second->get_total_memory(&kfd_memory); err != 0) {
    return err;
  }

  uint64_t vram = 0;
  try {
    const int err = devices[dv_ind]->readDevInfo(kDevMemTotVRAM, &vram);
    if (err != 0) {
      // A device of an unknown BDF id cannot be matched to its GPU's partitions.
      constexpr uint64_t kUnknownBdfid = std::numeric_limits<uint64_t>::max();
      const uint64_t bdfid = devices[dv_ind]->bdfid();
      if (bdfid == kUnknownBdfid) {
        return err;
      }
      const uint64_t gpu = bdfid_without_partition_id(bdfid);
      // The total of the first device of the same GPU that has one.
      bool is_total_found = false;
      for (const auto& device : devices) {
        uint64_t total = 0;
        if (device->bdfid() != kUnknownBdfid &&
            bdfid_without_partition_id(device->bdfid()) == gpu &&
            device->readDevInfo(kDevMemTotVRAM, &total) == 0) {
          vram = total;
          is_total_found = true;
          break;
        }
      }
      if (!is_total_found) {
        if (err != ENOENT) {
          return err;
        }
        vram = 0;
      }
    }
  } catch (const std::exception& e) {
    // readDevInfo() throws on a total that is not a number. Logged at DEBUG,
    // as lists are refreshed often: the caller logs the failure once per GPU,
    // but without its cause.
    std::ostringstream ss;
    ss << __PRETTY_FUNCTION__ << " | GPU " << dv_ind
       << ": cannot read a VRAM total (mem_info_vram_total): " << e.what();
    LOG_DEBUG(ss);
    return ENXIO;
  }
  *is_in_gtt = kfd_memory > vram;
  return 0;
}

int GetProcessInfoForPID(uint32_t pid, rsmi_process_info_t* proc,
                         std::unordered_set<uint64_t>* gpu_set) {
  assert(proc != nullptr);
  assert(gpu_set != nullptr);
  int err;
  std::string tmp;
  std::unordered_set<uint64_t>::iterator itr;
  uint32_t kfd_stat;

  std::string proc_str_path = std::string(KFDProcPathRoot()) + "/" + std::to_string(pid);

  // In a PID namespace, KFD's directory named pid is not this process's (see
  // IsKfdPidNamespaced()), so a KFD process of this namespace has its KFD
  // statistics all ones, which callers read as "not available".
  if (IsKfdPidNamespaced()) {
    LocalGpuUse use;
    const int use_err = ReadLocalGpuUse(pid, LocalGpuRead::kKfd, &use);
    if (use_err == ENOENT || use_err == ESRCH || (use_err == 0 && !use.has_kfd())) {
      return ESRCH;
    }
    if (use_err != 0) {
      return use_err;
    }
    *proc = MakeUnavailableProcessInfo(pid);
    return 0;
  }
  if (!FileExists(proc_str_path.c_str())) {
    return ESRCH;
  }
  proc->process_id = pid;

  proc->vram_usage = 0;
  proc->sdma_usage = 0;
  // Default to invalid to display N/A if cu_occupancy file is unavailable
  proc->cu_occupancy = KFD_STATS_INVALID;
  proc->evicted_time = 0;
  bool was_primary_file_missing = false;

  // Collect all paths to read metrics from: primary process + secondary contexts
  std::vector<std::string> metric_paths;
  metric_paths.push_back(proc_str_path);

  // Add secondary context paths (context_xxxx directories)
  // These are created by the KFD multiple contexts feature
  std::vector<std::string> context_paths;
  int ctx_err = GetSecondaryContextPaths(proc_str_path, &context_paths);
  if (ctx_err != 0 && !SysfsEntryGone(ctx_err)) {
    return ctx_err;
  }
  for (const auto& context_path : context_paths) {
    metric_paths.push_back(context_path);
  }

  // Also check for "pid:PID-id:X" format directories at the parent level
  // (another format used for multi-context processes). Resolved from a cached
  // single scan of the KFD proc root so a sweep over many PIDs does not re-scan
  // the whole root once per PID.
  for (const auto& alternate_path : KfdAltContextRootDirsForPid(pid)) {
    metric_paths.push_back(alternate_path);

    // Also check for context_xxxx in this alternate path
    std::vector<std::string> alt_context_paths;
    ctx_err = GetSecondaryContextPaths(alternate_path, &alt_context_paths);
    if (ctx_err != 0 && !SysfsEntryGone(ctx_err)) {
      return ctx_err;
    }
    for (const auto& alt_context_path : alt_context_paths) {
      metric_paths.push_back(alt_context_path);
    }
  }

  for (const auto& gpu_id : *gpu_set) {
    // Aggregate metrics from primary process and all secondary contexts
    for (const auto& metric_base_path : metric_paths) {
      // A secondary context can be destroyed while its process keeps running:
      // its files then fail with ENODEV. Skip it.
      const bool is_primary = (metric_base_path == proc_str_path);
      std::string vram_str_path = metric_base_path + "/vram_" + std::to_string(gpu_id);

      err = ReadKfdProcessFile(vram_str_path, &tmp);
      auto sysfs_data_errcode = CheckValidProcessInfoData(tmp, err);
      if (!is_primary && sysfs_data_errcode == ENODEV) {
        continue;
      }
      was_primary_file_missing |= is_primary && sysfs_data_errcode == ENOENT;

      // Report all errors, except ENOENT (2), which should be ignored
      // and the proc->vram_usage should be unmodified
      if (!(sysfs_data_errcode == 0 || sysfs_data_errcode == ENOENT)) {
        return sysfs_data_errcode;
      }
      // Do not store any invalid values
      else if (sysfs_data_errcode == 0) {
        uint64_t bytes = 0;
        if (!ParseU64(tmp, &bytes)) {
          return ENXIO;
        }
        proc->vram_usage = AddCapped(proc->vram_usage, bytes);
      }

      std::string sdma_str_path = metric_base_path + "/sdma_" + std::to_string(gpu_id);

      err = ReadKfdProcessFile(sdma_str_path, &tmp);
      sysfs_data_errcode = CheckValidProcessInfoData(tmp, err);
      if (!is_primary && sysfs_data_errcode == ENODEV) {
        continue;
      }
      was_primary_file_missing |= is_primary && sysfs_data_errcode == ENOENT;

      if (!(sysfs_data_errcode == 0 || sysfs_data_errcode == ENOENT)) {
        return sysfs_data_errcode;
      } else if (sysfs_data_errcode == 0) {
        uint64_t usage = 0;
        if (!ParseU64(tmp, &usage)) {
          return ENXIO;
        }
        proc->sdma_usage = AddCapped(proc->sdma_usage, usage);
      }

      // Build the path and read from Sysfs file, info that
      // encodes Compute Unit usage by a process of interest
      std::string cu_occupancy_path =
          metric_base_path + "/stats_" + std::to_string(gpu_id) + "/cu_occupancy";

      err = GetProcessKFDStats(cu_occupancy_path, kfd_stat);
      was_primary_file_missing |= is_primary && err == ENOENT;
      if (err != 0 && err != ENOENT) {
        if (!is_primary && err == ENODEV) {
          continue;
        }
        return err;
      } else {
        // Aggregate cu_occupancy (use max value as it represents peak usage)
        if (kfd_stat != KFD_STATS_INVALID &&
            (proc->cu_occupancy == KFD_STATS_INVALID || kfd_stat > proc->cu_occupancy)) {
          proc->cu_occupancy = kfd_stat;
        }
      }

      std::string evicted_time_path =
          metric_base_path + "/stats_" + std::to_string(gpu_id) + "/evicted_ms";

      err = GetProcessKFDStats(evicted_time_path, kfd_stat);
      was_primary_file_missing |= is_primary && err == ENOENT;
      if (err != 0 && err != ENOENT) {
        if (!is_primary && err == ENODEV) {
          continue;
        }
        return err;
      } else {
        // Aggregate evicted_time (sum all evicted times)
        if (kfd_stat != KFD_STATS_INVALID) {
          // Saturate one below KFD_STATS_INVALID, which means "not available".
          constexpr uint32_t kMaxEvicted = KFD_STATS_INVALID - 1;
          proc->evicted_time = (proc->evicted_time > kMaxEvicted - kfd_stat)
                                   ? kMaxEvicted
                                   : proc->evicted_time + kfd_stat;
        }
      }
    }  // End of metric_paths loop
  }

  // A file of the process's own directory can be missing because its GPU's KFD
  // has no such statistic, or because the process exited during the read, when
  // KFD removes the whole directory. Only the second leaves no directory.
  if (was_primary_file_missing && !FileExists(proc_str_path.c_str())) {
    return ESRCH;
  }
  return 0;
}

int DiscoverKFDNodes(std::map<uint64_t, std::shared_ptr<KFDNode>>* nodes) {
  assert(nodes != nullptr);

  if (nodes == nullptr) {
    return EINVAL;
  }
  assert(nodes->empty());

  nodes->clear();

  std::shared_ptr<KFDNode> node;
  uint32_t node_indx;

  auto kfd_node_dir = opendir(KFDNodesPathRoot());
  if (kfd_node_dir == nullptr) {
    return errno;
  }

  auto dentry = readdir(kfd_node_dir);
  while (dentry != nullptr) {
    if (dentry->d_name[0] == '.') {
      dentry = readdir(kfd_node_dir);
      continue;
    }

    if (!is_number(dentry->d_name)) {
      dentry = readdir(kfd_node_dir);
      continue;
    }

    node_indx = static_cast<uint32_t>(std::stoi(dentry->d_name));

    if (!KFDNodeSupported(node_indx)) {
      dentry = readdir(kfd_node_dir);
      continue;
    }

    int ret;

    node = std::make_shared<KFDNode>(node_indx);

    ret = node->Initialize();
    if (ret != 0) {
      std::cerr << "Failed to initialize kfd node " << node->node_index() << "." << std::endl;
      closedir(kfd_node_dir);
      return ret;
    }

    if (node->gpu_id() == 0) {
      // Don't add; this is a cpu node.
      dentry = readdir(kfd_node_dir);
      continue;
    }

    uint64_t kfd_gpu_node_bus_fn;
    uint64_t kfd_gpu_node_domain;
    ret = node->get_property_value(kKFDNodePropLOCATION_IDStr, &kfd_gpu_node_bus_fn);
    if (ret != 0) {
      std::cerr << "Failed to open properties file for kfd node " << node->node_index() << "."
                << std::endl;
      closedir(kfd_node_dir);
      return ret;
    }
    ret = node->get_property_value(kKFDNodePropDOMAINStr, &kfd_gpu_node_domain);
    if (ret != 0) {
      std::cerr << "Failed to get \"domain\" property from properties "
                   "files for kfd node "
                << node->node_index() << "." << std::endl;
      closedir(kfd_node_dir);
      return ret;
    }

    uint64_t kfd_bdfid = (kfd_gpu_node_domain << 32) | (kfd_gpu_node_bus_fn);
    (*nodes)[kfd_bdfid] = node;

    dentry = readdir(kfd_node_dir);
  }

  if (closedir(kfd_node_dir)) {
    std::string err_str = "Failed to close KFD node directory ";
    err_str += KFDNodesPathRoot();
    err_str += ".";
    perror(err_str.c_str());
    return 1;
  }
  return 0;
}

KFDNode::~KFDNode() = default;

int KFDNode::ReadProperties(void) {
  int ret;

  std::vector<std::string> propVec;

  assert(properties_.empty());
  if (!properties_.empty()) {
    return 0;
  }

  ret = ReadKFDDeviceProperties(node_indx_, &propVec);

  if (ret) {
    return ret;
  }

  std::string key_str;
  std::string val_str;
  uint64_t val_int;  // Assume all properties are unsigned integers for now
  std::istringstream fs;
  std::ostringstream ss;

  for (const auto& i : propVec) {
    fs.str(i);
    fs >> key_str;
    fs >> val_str;
    // Leaving below to debug any new properties file changes
    // ss << __PRETTY_FUNCTION__ << " | key = " << key_str
    //    << "; val = " << val_str;
    // LOG_TRACE(ss);
    val_int = std::stoull(val_str);
    properties_[key_str] = val_int;

    fs.str("");
    fs.clear();
  }

  return 0;
}

int KFDNode::Initialize(void) {
  int ret = 0;
  ret = ReadProperties();
  if (ret) {
    return ret;
  }

  ret = ReadKFDGpuId(node_indx_, &gpu_id_);
  if (ret || (gpu_id_ == 0)) {
    return ret;
  }

  ret = ReadKFDGpuName(node_indx_, &name_);

  ret = get_property_value(kKFDNodePropHIVE_IDStr, &xgmi_hive_id_);
  if (ret != 0) {
    throw amd::smi::rsmi_exception(RSMI_INITIALIZATION_ERROR,
                                   "Failed to initialize rocm_smi library (get xgmi hive id).");
  }

  std::map<uint32_t, std::shared_ptr<IOLink>> io_link_map_tmp;
  ret = DiscoverIOLinksPerNode(node_indx_, &io_link_map_tmp);
  if (ret != 0) {
    throw amd::smi::rsmi_exception(
        RSMI_INITIALIZATION_ERROR,
        "Failed to initialize rocm_smi library (IO Links discovery per node).");
  }

  std::map<uint32_t, std::shared_ptr<IOLink>>::iterator it;
  uint32_t node_to;
  uint64_t node_to_gpu_id;
  std::shared_ptr<IOLink> link;
  bool numa_node_found = false;
  // Reset in case Initialize() is ever invoked again on this node (construction
  // already sets the sentinel for the first call).
  numa_node_number_ = kInvalidNumaNode;
  numa_node_weight_ = kInvalidNumaNodeWeight;
  numa_node_type_ = IOLINK_TYPE_UNDEFINED;

  for (it = io_link_map_tmp.begin(); it != io_link_map_tmp.end(); it++) {
    io_link_map_[it->first] = it->second;
    node_to = it->first;
    link = it->second;
    ret = ReadKFDGpuId(node_to, &node_to_gpu_id);
    if (ret) {
      continue;
    }
    if (node_to_gpu_id == 0) {  //  CPU node
      if (numa_node_found) {
        if (numa_node_weight_ > link->weight()) {
          numa_node_number_ = node_to;
          numa_node_weight_ = link->weight();
          numa_node_type_ = link->type();
        }
      } else {
        numa_node_number_ = node_to;
        numa_node_weight_ = link->weight();
        numa_node_type_ = link->type();
        numa_node_found = true;
      }
    } else {
      io_link_type_[node_to] = link->type();
      io_link_weight_[node_to] = link->weight();
      io_link_max_bandwidth_[node_to] = link->max_bandwidth();
      io_link_min_bandwidth_[node_to] = link->min_bandwidth();
    }
  }

  // Pre-compute the total number of compute units a device has
  uint64_t tmp_val;
  ret = get_property_value(kKFDNodePropSIMD_ARRAYS_PER_ENGINEStr, &tmp_val);
  if (ret != 0) {
    throw amd::smi::rsmi_exception(RSMI_INITIALIZATION_ERROR,
                                   "Failed to initialize rocm_smi library "
                                   "(get number of shader arrays per engine).");
  }
  cu_count_ = uint32_t(tmp_val);
  ret = get_property_value(kKFDNodePropARRAY_COUNTStr, &tmp_val);
  if (ret != 0) {
    throw amd::smi::rsmi_exception(
        RSMI_INITIALIZATION_ERROR,
        "Failed to initialize rocm_smi library (get number of shader arrays).");
  }
  cu_count_ = cu_count_ * uint32_t(tmp_val);
  ret = get_property_value(kKFDNodePropCU_PER_SIMD_ARRAYStr, &tmp_val);
  if (ret != 0) {
    throw amd::smi::rsmi_exception(
        RSMI_INITIALIZATION_ERROR,
        "Failed to initialize rocm_smi library (get number of CU's per array).");
  }
  cu_count_ = cu_count_ * uint32_t(tmp_val);

  return ret;
}

int KFDNode::get_property_value(std::string property, uint64_t* value) {
  assert(value != nullptr);
  if (value == nullptr) {
    return EINVAL;
  }
  if (properties_.find(property) == properties_.end()) {
    return EINVAL;
  }
  *value = properties_[property];
  return 0;
}

int KFDNode::get_io_link_type(uint32_t node_to, IO_LINK_TYPE* type) {
  assert(type != nullptr);
  if (type == nullptr) {
    return EINVAL;
  }
  if (io_link_type_.find(node_to) == io_link_type_.end()) {
    return EINVAL;
  }
  *type = io_link_type_[node_to];
  return 0;
}

int KFDNode::get_io_link_weight(uint32_t node_to, uint64_t* weight) {
  assert(weight != nullptr);
  if (weight == nullptr) {
    return EINVAL;
  }
  if (io_link_weight_.find(node_to) == io_link_weight_.end()) {
    return EINVAL;
  }
  *weight = io_link_weight_[node_to];
  return 0;
}

int KFDNode::get_io_link_bandwidth(uint32_t node_to, uint64_t* max_bandwidth,
                                   uint64_t* min_bandwidth) {
  assert(max_bandwidth != nullptr && min_bandwidth != nullptr);
  if (max_bandwidth == nullptr || min_bandwidth == nullptr) {
    return EINVAL;
  }

  if (io_link_max_bandwidth_.find(node_to) == io_link_max_bandwidth_.end() ||
      io_link_min_bandwidth_.find(node_to) == io_link_min_bandwidth_.end()) {
    return EINVAL;
  }

  *max_bandwidth = io_link_max_bandwidth_[node_to];
  *min_bandwidth = io_link_min_bandwidth_[node_to];

  return 0;
}
// /sys/class/kfd/kfd/topology/nodes/*/mem_banks/*/properties
// size_in_bytes 68702699520
int KFDNode::get_total_memory(uint64_t* total) {
  std::ostringstream ss;
  if (total == nullptr) {
    return EINVAL;
  }
  *total = 0;

  std::string f_path = KFDNodesPathRoot();
  f_path += "/";
  f_path += std::to_string(node_indx_);
  f_path += "/mem_banks";
  int subDirCount = subDirectoryCountInPath(f_path);
  ss << __PRETTY_FUNCTION__ << " | [before loop] Within " << f_path
     << " has subdirectory count = " << std::to_string(subDirCount);
  LOG_DEBUG(ss);

  auto kfd_node_dir = opendir(f_path.c_str());
  if (kfd_node_dir == nullptr) {
    return errno;
  }
  auto dentry = readdir(kfd_node_dir);
  while (dentry != nullptr && subDirCount > 0) {
    ss << __PRETTY_FUNCTION__ << " | [inside loop] Within " << f_path
       << " has subdirectory count = " << std::to_string(subDirCount);
    LOG_DEBUG(ss);
    if (dentry->d_name[0] == '.') {
      dentry = readdir(kfd_node_dir);
      continue;
    }

    if (!is_number(dentry->d_name)) {
      dentry = readdir(kfd_node_dir);
      continue;
    }

    // read "size_in_bytes 68702699520" line
    const std::string size_in_bytes_property = "size_in_bytes ";
    std::string memory_bank_file = f_path + "/" + dentry->d_name + "/properties";
    std::ifstream fs(memory_bank_file);
    if (!fs) {
      dentry = readdir(kfd_node_dir);
      continue;
    }
    std::string line;
    while (std::getline(fs, line)) {
      if (line.substr(0, size_in_bytes_property.length()) == size_in_bytes_property) {
        auto bytes = line.substr(size_in_bytes_property.length());
        // stoull() wraps a negative string to a huge value instead of throwing.
        if (bytes.find('-') != std::string::npos) break;
        try {
          *total += std::stoull(bytes);
          break;
        } catch (...) {
          dentry = readdir(kfd_node_dir);
          continue;
        }
      }
    }  // end loop for lines in property file
    subDirCount--;
  }  // end loop for mem_bank directory

  if (closedir(kfd_node_dir)) {
    std::string err_str = "Failed to close KFD node directory ";
    err_str += f_path;
    err_str += ".";
    perror(err_str.c_str());
    return 1;
  }
  return 0;
}

// ioctl on kfd node device
int KFDNode::get_used_memory_orig(uint64_t* used) {
  if (used == nullptr) return EINVAL;
  static const char* kPathKFDIoctl = "/dev/kfd";

  int kfd_fd = open(kPathKFDIoctl, O_RDWR | O_CLOEXEC);
  if (kfd_fd <= 0) {
    return 1;
  }
  struct kfd_ioctl_get_available_memory_args mem = {0, 0, 0};
  mem.gpu_id = static_cast<uint32_t>(gpu_id_);
  if (ioctl(kfd_fd, AMDKFD_IOC_AVAILABLE_MEMORY, &mem) != 0) {
    close(kfd_fd);
    return 1;
  }
  close(kfd_fd);

  // used = total - available
  uint64_t total = 0;
  int ret = get_total_memory(&total);
  if (ret != 0) {
    return ret;
  }

  if (total > 0 && mem.available < total) {
    *used = total - mem.available;
    return 0;
  } else {
    return ENXIO;  // case ENXIO:   return RSMI_STATUS_UNEXPECTED_DATA;
  }
}

// Order of logic:
// If AMDSMI_KFD_USE_ORIG_VRAM is set, use original ioctl method
// else if AMDSMI_KFD_CACHE_TTL_MS > 0, use batched KFD fork with caching
//           |-- this one gives best performance when monitoring multiple devices
// else use 1 KFD fork per device
//    (see AMDSMI_KFD_DISABLE_INOTIFY_POLLING, AMDSMI_KFD_INOTIFY_POLL_MS,
//     & AMDSMI_KFD_CLEANUP_POLL_US -> rocm_smi_kfd_data_manager.h)
int KFDNode::get_used_memory(uint64_t* used) {
  if (used == nullptr) return EINVAL;

  *used = 0;
  int ret = 0;
  uint64_t available = 0;
  std::ostringstream ss;
  amd::smi::kfd::KFDManagerConfig kfd_cfg = amd::smi::kfd::GetCurrentConfig();
  // measure time
  auto start_time = std::chrono::steady_clock::now();
  if (kfd_cfg.use_original_vram_fcn) {
    int orig_ret = get_used_memory_orig(used);
    ss << __PRETTY_FUNCTION__ << " | [original] gpu_id: " << gpu_id_ << "; val: " << *used
       << "; ret: " << orig_ret << "; Time took: "
       << std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                                start_time)
              .count()
       << " microseconds";
    LOG_DEBUG(ss);
    return orig_ret;
  }

  if (kfd_cfg.cache_ttl_ms > 0) {
    amd::smi::RocmSMI& smi = amd::smi::RocmSMI::getInstance();
    std::vector<uint32_t> gpu_ids;
    auto devices = smi.devices();
    for (auto& dev : devices) {
      gpu_ids.push_back(static_cast<uint32_t>(dev->kfd_gpu_id()));
    }
    ret =
        amd::smi::kfd::QueryAvailableVramBatch(gpu_ids, static_cast<uint32_t>(gpu_id_), &available);
    ss << __PRETTY_FUNCTION__
       << " | [Batch & cached - 1 batched kfd fork for all devices] gpu_id: " << gpu_id_
       << "; val: " << available << "; ret: " << ret << "; Time took: "
       << std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                                start_time)
              .count()
       << " microseconds";
    LOG_DEBUG(ss);
  } else {
    ret = amd::smi::kfd::QueryAvailableVram(static_cast<uint32_t>(gpu_id_), &available);

    ss << __PRETTY_FUNCTION__ << " | [1 kfd fork per device] gpu_id: " << gpu_id_
       << "; val: " << available << "; ret: " << ret << "; Time took: "
       << std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                                start_time)
              .count()
       << " microseconds";
    LOG_DEBUG(ss);
  }

  if (ret != 0) {
    return ret;
  }

  // used = total - available
  uint64_t total = 0;
  ret = get_total_memory(&total);
  if (ret != 0) {
    return ret;
  }
  if (total > 0 && available < total) {
    *used = total - available;
    return 0;
  } else {
    return ENXIO;  // case ENXIO:   return RSMI_STATUS_UNEXPECTED_DATA;
  }
}

int KFDNode::get_cache_info(rsmi_gpu_cache_info_t* info) {
  if (info == nullptr) return EINVAL;
  uint64_t caches_count = 0;
  int ret = get_property_value("caches_count", &caches_count);
  if (ret != 0) return ret;

  // /sys/class/kfd/kfd/topology/nodes/1/caches/0/properties
  std::string f_path = KFDNodesPathRoot();
  f_path += "/";
  f_path += std::to_string(node_indx_);
  f_path += "/";
  f_path += "caches/";

  info->num_cache_types = 0;
  for (unsigned int cache_id = 0; cache_id < caches_count; cache_id++) {
    const auto prop_file = f_path + std::to_string(cache_id) + "/properties";
    try {
      std::string level = get_properties_from_file(prop_file, "level ");
      int cache_level = std::stoi(level);
      if (cache_level < 0) continue;

      std::string type = get_properties_from_file(prop_file, "type ");
      int cache_type = std::stoi(type);
      if (cache_type <= 0) continue;

      std::string size = get_properties_from_file(prop_file, "size ");
      int cache_size = std::stoi(size);
      if (cache_size <= 0) continue;

      std::string sibling_map = get_properties_from_file(prop_file, "sibling_map ");
      uint32_t num_cu_shared =
          static_cast<uint32_t>(std::count(sibling_map.begin(), sibling_map.end(), '1'));

      bool is_count_already = false;
      for (unsigned int i = 0; i < info->num_cache_types; i++) {
        if (info->cache[i].cache_level == static_cast<uint32_t>(cache_level) &&
            info->cache[i].flags == static_cast<uint32_t>(cache_type) &&
            info->cache[i].cache_size_kb == static_cast<uint32_t>(cache_size) &&
            info->cache[i].max_num_cu_shared == num_cu_shared) {
          is_count_already = true;
          info->cache[i].num_cache_instance++;
          break;
        }
      }
      if (is_count_already) continue;

      if (info->num_cache_types >= RSMI_MAX_CACHE_TYPES) return 1;

      info->cache[info->num_cache_types].cache_level = static_cast<uint32_t>(cache_level);
      info->cache[info->num_cache_types].cache_size_kb = static_cast<uint32_t>(cache_size);
      info->cache[info->num_cache_types].max_num_cu_shared = static_cast<uint32_t>(num_cu_shared);
      info->cache[info->num_cache_types].num_cache_instance = 1;
      info->cache[info->num_cache_types].flags = static_cast<uint32_t>(cache_type);
      info->num_cache_types++;
    } catch (...) {
      continue;
    }
  }
  return 0;
}

// /sys/class/kfd/kfd/topology/nodes/*/properties
int read_node_properties(uint32_t node, std::string property_name, uint64_t* val) {
  std::ostringstream ss;
  std::string propertiesFullPath =
      std::string(KFDNodesPathRoot()) + "/" + std::to_string(node) + "/properties";
  int retVal = EINVAL;
  if (property_name.empty() || val == nullptr) {
    ss << __PRETTY_FUNCTION__ << " | File: " << propertiesFullPath
       << " | Issue: Could not read node #" << std::to_string(node)
       << ", property_name is empty or *val is nullptr "
       << " | return = " << std::to_string(retVal) << " | ";
    LOG_DEBUG(ss);
    return retVal;
  }
  std::shared_ptr<KFDNode> myNode = std::shared_ptr<KFDNode>(new KFDNode(node));
  myNode->Initialize();
  if (KFDNodeSupported(node)) {
    retVal = myNode->get_property_value(property_name, val);
    ss << __PRETTY_FUNCTION__ << " | File: " << propertiesFullPath << " | Successfully read node #"
       << std::to_string(node) << " for property_name = " << property_name << " | Data ("
       << property_name << ") * val = " << std::to_string(*val)
       << " | return = " << std::to_string(retVal) << " | ";
    LOG_DEBUG(ss);
  } else {
    retVal = 1;
    ss << __PRETTY_FUNCTION__ << " | File: " << propertiesFullPath
       << " | Issue: Could not read node #" << std::to_string(node)
       << ", KFD node was an unsupported node."
       << " | return = " << std::to_string(retVal) << " | ";
    LOG_ERROR(ss);
  }
  return retVal;
}

// /sys/class/kfd/kfd/topology/nodes/*/gpu_id
int get_gpu_id(uint32_t node, uint64_t* gpu_id) {
  std::ostringstream ss;
  std::string gpu_id_FullPath =
      std::string(KFDNodesPathRoot()) + "/" + std::to_string(node) + "/gpu_id";
  int retVal = EINVAL;
  if (gpu_id == nullptr) {
    ss << __PRETTY_FUNCTION__ << " | File: " << gpu_id_FullPath << " | Issue: Could not read node #"
       << std::to_string(node) << ", gpu_id is a nullptr "
       << " | return = " << std::to_string(retVal) << " | ";
    LOG_DEBUG(ss);
    return retVal;
  }
  std::shared_ptr<KFDNode> myNode = std::shared_ptr<KFDNode>(new KFDNode(node));
  myNode->Initialize();
  if (KFDNodeSupported(node)) {
    retVal = ReadKFDGpuId(node, gpu_id);
    ss << __PRETTY_FUNCTION__ << " | File: " << gpu_id_FullPath << " | Successfully read node #"
       << std::to_string(node) << " for gpu_id"
       << " | Data (gpu_id) *gpu_id = " << std::to_string(*gpu_id)
       << " | return = " << std::to_string(retVal) << " | ";
    LOG_DEBUG(ss);
  } else {
    retVal = 1;
    ss << __PRETTY_FUNCTION__ << " | File: " << gpu_id_FullPath << " | Issue: Could not read node #"
       << std::to_string(node) << ", KFD node was an unsupported node."
       << " | return = " << std::to_string(retVal) << " | ";
    LOG_ERROR(ss);
  }
  return retVal;
}

// /sys/class/kfd/kfd/topology/nodes/*/properties | grep gfx_target_version
int KFDNode::get_gfx_target_version(uint64_t* gfx_target_version) {
  std::ostringstream ss;
  std::string properties_path =
      std::string(KFDNodesPathRoot()) + "/" + std::to_string(this->node_indx_) + "/properties";
  uint64_t gfx_version = 0;
  int ret = read_node_properties(this->node_indx_, "gfx_target_version", &gfx_version);
  *gfx_target_version = gfx_version;
  ss << __PRETTY_FUNCTION__ << " | File: " << properties_path
     << " | Read node: " << std::to_string(this->node_indx_) << " for gfx_target_version"
     << " | Data (*gfx_target_version): " << std::to_string(*gfx_target_version)
     << " | Return: " << getRSMIStatusString(amd::smi::ErrnoToRsmiStatus(ret), false) << " | ";
  LOG_DEBUG(ss);
  return ret;
}

int32_t KFDNode::get_simd_per_cu(uint64_t* simd_per_cu) const {
  const std::string properties_path(std::string(KFDNodesPathRoot()) + "/" +
                                    std::to_string(this->node_indx_) + "/properties");

  auto tmp_simd_per_cu = uint64_t(0);
  auto ret = read_node_properties(this->node_indx_, "simd_per_cu", &tmp_simd_per_cu);
  *simd_per_cu = tmp_simd_per_cu;
  return ret;
}

int32_t KFDNode::get_simd_count(uint64_t* simd_count) const {
  const std::string properties_path(std::string(KFDNodesPathRoot()) + "/" +
                                    std::to_string(this->node_indx_) + "/properties");

  auto tmp_simd_count = uint64_t(0);
  auto ret = read_node_properties(this->node_indx_, "simd_count", &tmp_simd_count);
  *simd_count = tmp_simd_count;
  return ret;
}

// Public interface for device
// /sys/class/kfd/kfd/topology/nodes/*/gpu_id
int KFDNode::get_gpu_id(uint64_t* gpu_id) {
  std::ostringstream ss;
  std::string gpuid_path =
      std::string(KFDNodesPathRoot()) + "/" + std::to_string(this->node_indx_) + "/gpu_id";
  const uint64_t undefined_gpu_id = std::numeric_limits<uint64_t>::max();
  std::string gpu_id_string = "";
  *gpu_id = undefined_gpu_id;
  int ret = ReadSysfsStr(gpuid_path, &gpu_id_string);
  if (ret != 0 || gpu_id_string.empty()) {
    ss << __PRETTY_FUNCTION__ << " | File: " << gpuid_path << " | Data (*gpu_id): empty or nullptr"
       << " | Issue: Could not read node #" << std::to_string(this->node_indx_)
       << ". KFD node was an unsupported node or value read was empty."
       << " | Return: " << getRSMIStatusString(amd::smi::ErrnoToRsmiStatus(ret), false) << " | ";
    LOG_ERROR(ss);
    return ret;
  }
  *gpu_id = std::stoull(gpu_id_string);
  if (*gpu_id == 0) {  // CPU node - return not supported
    *gpu_id = undefined_gpu_id;
    ret = ENOENT;  // map to RSMI_STATUS_NOT_SUPPORTED
  }
  ss << __PRETTY_FUNCTION__ << " | File: " << gpuid_path
     << " | Read node #: " << std::to_string(this->node_indx_)
     << " | Data (*gpu_id): " << std::to_string(*gpu_id)
     << " | Return: " << getRSMIStatusString(amd::smi::ErrnoToRsmiStatus(ret), false) << " | ";
  LOG_DEBUG(ss);
  return ret;
}

// Public interface for device
// /sys/class/kfd/kfd/topology/nodes/<node_id>
int KFDNode::get_node_id(uint32_t* node_id) {
  std::ostringstream ss;
  int ret = 0;
  std::string nodeid_path =
      std::string(KFDNodesPathRoot()) + "/" + std::to_string(this->node_indx_);
  *node_id = this->node_indx_;
  ss << __PRETTY_FUNCTION__ << " | File: " << nodeid_path
     << " | Read node #: " << std::to_string(this->node_indx_)
     << " | Data (*node_id): " << std::to_string(*node_id)
     << " | Return: " << getRSMIStatusString(amd::smi::ErrnoToRsmiStatus(ret), false) << " | ";
  LOG_DEBUG(ss);
  return ret;
}

}  // namespace amd::smi
