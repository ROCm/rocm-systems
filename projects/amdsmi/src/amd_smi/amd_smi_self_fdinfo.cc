// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amd_smi/impl/amd_smi_self_fdinfo.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <limits>
#include <map>
#include <string>

#include "amd_smi/impl/amd_smi_container_id_parser.h"
#include "amd_smi/impl/amd_smi_drm_fdinfo_parser.h"

namespace amd::smi {

namespace {

SelfFdinfoReader g_self_fdinfo_reader = nullptr;

bool IsNumericFdName(const char* name) {
  if (name == nullptr || name[0] == '\0') return false;
  for (const char* p = name; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') return false;
  }
  return true;
}

amdsmi_status_t ReadProcSelfFdinfo(int fd, std::string* text) {
  const std::string path = "/proc/self/fdinfo/" + std::to_string(fd);
  const int fdinfo_fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fdinfo_fd < 0) return FdinfoErrnoStatus(errno);
  const amdsmi_status_t status = ReadFdinfoFile(fdinfo_fd, text);
  close(fdinfo_fd);
  return status;
}

// Most of a process's descriptors are not DRM clients; this rules them out
// without the full parse.
bool MayBeAmdgpuClient(const std::string& text) {
  constexpr char kKey[] = "drm-driver:";
  auto pos = text.find(kKey);
  if (pos == std::string::npos) return false;
  pos = text.find_first_not_of(" \t", pos + sizeof(kKey) - 1);
  return pos != std::string::npos && text.compare(pos, 6, "amdgpu") == 0;
}

// Adds descriptor `fd` to `clients` if it is an amdgpu client of `render_dev`.
// The descriptor is not duplicated: closing a duplicate would release every
// POSIX record lock the process holds on that file. Instead fdinfo is read
// before and after the fstat, and both reads must name the same client and, on
// kernels that print it, the fstat'ed inode. A descriptor number closed and
// reused in between is skipped rather than paired with another file's device.
// Only amdgpu clients are fstat'ed, so an unrelated descriptor on a stale
// network mount cannot fail the query.
amdsmi_status_t CollectSelfFd(int fd, dev_t render_dev, SelfFdinfoReader read_fdinfo,
                              std::map<std::string, DrmClientUsage>* clients) {
  std::string text;
  amdsmi_status_t status = read_fdinfo(fd, &text);
  if (status == AMDSMI_STATUS_NOT_FOUND) return AMDSMI_STATUS_SUCCESS;
  if (status != AMDSMI_STATUS_SUCCESS) return status;
  if (!MayBeAmdgpuClient(text)) return AMDSMI_STATUS_SUCCESS;
  const auto before = ParseDrmFdinfo(text);
  if (before.driver != "amdgpu") return AMDSMI_STATUS_SUCCESS;

  struct stat st{};
  const bool stat_ok = fstat(fd, &st) == 0;
  if (stat_ok && (!S_ISCHR(st.st_mode) || st.st_rdev != render_dev)) return AMDSMI_STATUS_SUCCESS;

  status = read_fdinfo(fd, &text);
  if (status == AMDSMI_STATUS_NOT_FOUND) return AMDSMI_STATUS_SUCCESS;
  if (status != AMDSMI_STATUS_SUCCESS) return status;
  auto usage = ParseDrmFdinfo(text);
  if (usage.driver != "amdgpu" || usage.client != before.client || usage.ino != before.ino) {
    return AMDSMI_STATUS_SUCCESS;
  }
  if (!stat_ok) return AMDSMI_STATUS_FILE_ERROR;
  if (!usage.ino.empty() && usage.ino != std::to_string(st.st_ino)) return AMDSMI_STATUS_SUCCESS;

  if (!usage.valid) return AMDSMI_STATUS_UNEXPECTED_DATA;
  // A client without a key cannot be told apart from its duplicates, so each
  // of its descriptors is counted.
  const std::string key = usage.client.empty() ? "fd:" + std::to_string(fd) : usage.client;
  (*clients)[key] = usage;
  return AMDSMI_STATUS_SUCCESS;
}

}  // namespace

// procfs fails both the open and later reads with ENOENT once the descriptor
// is closed, and with EACCES or EPERM under hidepid or an LSM policy.
amdsmi_status_t FdinfoErrnoStatus(int err) {
  if (err == ENOENT) return AMDSMI_STATUS_NOT_FOUND;
  if (err == EACCES || err == EPERM) return AMDSMI_STATUS_NO_PERM;
  return AMDSMI_STATUS_FILE_ERROR;
}

amdsmi_status_t ReadFdinfoFile(int fdinfo_fd, std::string* text) {
  text->clear();
  char buf[4096];
  for (;;) {
    const ssize_t n = read(fdinfo_fd, buf, sizeof(buf));
    if (n > 0) {
      text->append(buf, static_cast<size_t>(n));
    } else if (n == 0) {
      return AMDSMI_STATUS_SUCCESS;
    } else if (errno != EINTR) {
      return FdinfoErrnoStatus(errno);
    }
  }
}

amdsmi_status_t GetSelfProcessInfo(dev_t render_dev, amdsmi_proc_info_t& info,
                                   SelfFdinfoReader read_fdinfo) {
  if (read_fdinfo == nullptr) read_fdinfo = ReadProcSelfFdinfo;

  DIR* d = opendir("/proc/self/fd");
  if (!d) {
    return (errno == EACCES || errno == EPERM) ? AMDSMI_STATUS_NO_PERM : AMDSMI_STATUS_FILE_ERROR;
  }

  std::map<std::string, DrmClientUsage> clients;
  amdsmi_status_t status = AMDSMI_STATUS_SUCCESS;
  for (struct dirent* dir; (dir = readdir(d)) != NULL;) {
    if (!IsNumericFdName(dir->d_name)) continue;
    const int fd = atoi(dir->d_name);
    if (fd == dirfd(d)) continue;
    status = CollectSelfFd(fd, render_dev, read_fdinfo, &clients);
    if (status != AMDSMI_STATUS_SUCCESS) break;
  }
  closedir(d);
  if (status != AMDSMI_STATUS_SUCCESS) return status;

  if (clients.empty()) return AMDSMI_STATUS_NOT_FOUND;

  memset(&info, 0, sizeof(info));
  for (const auto& [key, usage] : clients) {
    info.memory_usage.vram_mem += usage.vram;
    info.memory_usage.gtt_mem += usage.gtt;
    info.memory_usage.cpu_mem += usage.cpu;
    info.engine_usage.gfx += usage.gfx_ns;
    info.engine_usage.enc += usage.enc_ns;
  }
  info.mem = info.memory_usage.vram_mem + info.memory_usage.gtt_mem + info.memory_usage.cpu_mem;
  info.pid = static_cast<uint32_t>(getpid());

  char exe_realpath[PATH_MAX] = {0};
  ssize_t len = readlink("/proc/self/exe", exe_realpath, sizeof(exe_realpath) - 1);
  CopyBounded(info.name, sizeof(info.name),
              len > 0 ? std::string(exe_realpath, static_cast<size_t>(len)) : "N/A");

  info.cu_occupancy = std::numeric_limits<uint32_t>::max();
  info.evicted_time = std::numeric_limits<uint32_t>::max();
  info.sdma_usage = std::numeric_limits<uint64_t>::max();
  return AMDSMI_STATUS_SUCCESS;
}

namespace test_hooks {

const SelfFdinfoReader& SelfFdinfoReaderHook() { return g_self_fdinfo_reader; }

AMDSMI_TEST_HOOK void SetSelfFdinfoReaderHook(const SelfFdinfoReader& reader) {
  g_self_fdinfo_reader = reader;
}

}  // namespace test_hooks

}  // namespace amd::smi
