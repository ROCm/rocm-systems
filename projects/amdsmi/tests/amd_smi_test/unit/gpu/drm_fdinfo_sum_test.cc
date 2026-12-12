// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_fdinfo.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "rocm_smi/rocm_smi_utils.h"
#include "test_fixture_utils.h"
#include "test_seccomp_utils.h"

namespace {

using amd::smi::testing::RefuseDirectoryReads;
using amd::smi::testing::RunWithCallsRefused;
using amd::smi::testing::ScopedOverride;

constexpr char kBdf[] = "0000:03:00.0";

// A stand-in for /proc/<pid>/fdinfo, removed with its files at the end.
class FdinfoDir {
 public:
  FdinfoDir() {
    std::string path = (std::filesystem::temp_directory_path() / "amdsmi_fdinfo_XXXXXX").string();
    if (mkdtemp(path.data()) != nullptr) {
      path_ = path;
    }
  }
  ~FdinfoDir() {
    std::error_code ec;
    if (!path_.empty()) {
      std::filesystem::remove_all(path_, ec);
    }
  }
  FdinfoDir(const FdinfoDir&) = delete;
  FdinfoDir& operator=(const FdinfoDir&) = delete;

  const std::string& path() const { return path_; }
  void Add(const std::string& fd, const std::string& text) const {
    std::ofstream(path_ + "/" + fd) << text;
  }

 private:
  std::string path_;
};

// The fdinfo of an fd for an amdgpu DRM client, without a drm-client-id line
// when client is negative, and with the pasid line of amdgpu DKMS when pasid is
// not.
std::string AmdgpuFdinfo(const std::string& pdev, int64_t client, const std::string& vram,
                         const std::string& gtt, const std::string& cpu, uint64_t gfx_ns,
                         uint64_t enc_ns, int64_t pasid = -1) {
  std::string text =
      "pos:\t0\nflags:\t02100002\nmnt_id:\t26\nino:\t1094\n"
      "drm-driver:\tamdgpu\n";
  if (client >= 0) {
    text += "drm-client-id:\t" + std::to_string(client) + "\n";
  }
  text += "drm-pdev:\t" + pdev + "\n";
  if (pasid >= 0) {
    text += "pasid:\t" + std::to_string(pasid) + "\n";
  }
  text += "drm-memory-vram:\t" + vram + "\ndrm-memory-gtt: \t" + gtt + "\ndrm-memory-cpu: \t" +
          cpu + "\ndrm-engine-gfx:\t" + std::to_string(gfx_ns) + " ns\ndrm-engine-enc:\t" +
          std::to_string(enc_ns) + " ns\n";
  return text;
}

amdsmi_proc_info_t Sum(const FdinfoDir& dir) {
  amdsmi_proc_info_t info{};
  EXPECT_EQ(AMDSMI_STATUS_SUCCESS, smi_amdgpu_sum_drm_fdinfo(dir.path(), kBdf, &info));
  return info;
}

// A failed read of a directory's entries, and the status a call reports for it:
// EIO's, and NOT_SUPPORTED for EPERM and ENOSYS, as a seccomp profile that
// refuses the read gives them, not NO_PERM or UNKNOWN_ERROR. ESRCH counts as
// the process gone, as for the reads of its files: the call reports what it
// reports for an empty directory. (The read of a directory of a process that
// exited fails with ENOENT, which glibc's readdir() takes for its end.)
struct DirReadFailure {
  int err;
  std::optional<amdsmi_status_t> status;  // None: the status for an empty directory
};
constexpr DirReadFailure kDirReadFailures[] = {{EIO, AMDSMI_STATUS_UNEXPECTED_SIZE},
                                               {EPERM, AMDSMI_STATUS_NOT_SUPPORTED},
                                               {ENOSYS, AMDSMI_STATUS_NOT_SUPPORTED},
                                               {ESRCH, std::nullopt}};

// Expects `call` to return each failure's status in a forked child whose reads
// of directory entries fail with its errno; `empty_dir_status` is the status
// `call` reports for an empty directory. False where a seccomp filter cannot be
// set.
bool ExpectStatusWhereDirectoryReadsFail(const std::function<amdsmi_status_t()>& call,
                                         amdsmi_status_t empty_dir_status) {
  for (const DirReadFailure& failure : kDirReadFailures) {
    const amdsmi_status_t expected = failure.status.value_or(empty_dir_status);
    const amdsmi_status_t status =
        RunWithCallsRefused([&] { return RefuseDirectoryReads(failure.err); },
                            [&] {
                              EXPECT_EQ(call(), expected) << std::strerror(failure.err);
                              return AMDSMI_STATUS_SUCCESS;
                            });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      return false;
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << std::strerror(failure.err);
  }
  return true;
}

}  // namespace

// Each fd of a DRM client (dup, fork, fd passing) lists all of the client's
// usage.
TEST(GpuUnit, DrmFdinfoSumCountsEachClientOnce) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  for (const char* fd : {"3", "4", "7", "12"}) {
    dir.Add(fd, AmdgpuFdinfo(kBdf, 7, "1234 KiB", "567 KiB", "89 KiB", 111222333, 44455));
  }
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(uint64_t{1234} * 1024, info.memory_usage.vram_mem);
  EXPECT_EQ(uint64_t{567} * 1024, info.memory_usage.gtt_mem);
  EXPECT_EQ(uint64_t{89} * 1024, info.memory_usage.cpu_mem);
  EXPECT_EQ(uint64_t{111222333}, info.engine_usage.gfx);
  EXPECT_EQ(uint64_t{44455}, info.engine_usage.enc);
}

TEST(GpuUnit, DrmFdinfoSumAddsClients) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, 7, "1234 KiB", "567 KiB", "89 KiB", 111222333, 44455));
  dir.Add("4", AmdgpuFdinfo(kBdf, 7, "1234 KiB", "567 KiB", "89 KiB", 111222333, 44455));
  dir.Add("5", AmdgpuFdinfo(kBdf, 8, "2001 KiB", "13 KiB", "5 KiB", 7000000, 101));
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(uint64_t{1234 + 2001} * 1024, info.memory_usage.vram_mem);
  EXPECT_EQ(uint64_t{567 + 13} * 1024, info.memory_usage.gtt_mem);
  EXPECT_EQ(uint64_t{89 + 5} * 1024, info.memory_usage.cpu_mem);
  EXPECT_EQ(uint64_t{111222333 + 7000000}, info.engine_usage.gfx);
  EXPECT_EQ(uint64_t{44455 + 101}, info.engine_usage.enc);
}

// Without a client id, amdgpu DKMS names the client by its VM's pasid.
TEST(GpuUnit, DrmFdinfoSumCountsEachPasidOnceWithoutClientId) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  for (const char* fd : {"3", "4", "7", "12"}) {
    dir.Add(fd, AmdgpuFdinfo(kBdf, -1, "1234 KiB", "567 KiB", "89 KiB", 500, 7, 2406));
  }
  dir.Add("5", AmdgpuFdinfo(kBdf, -1, "29 KiB", "2 KiB", "6 KiB", 900, 13, 2407));
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(uint64_t{1234 + 29} * 1024, info.memory_usage.vram_mem);
  EXPECT_EQ(uint64_t{567 + 2} * 1024, info.memory_usage.gtt_mem);
  EXPECT_EQ(uint64_t{89 + 6} * 1024, info.memory_usage.cpu_mem);
  EXPECT_EQ(uint64_t{500 + 900}, info.engine_usage.gfx);
  EXPECT_EQ(uint64_t{7 + 13}, info.engine_usage.enc);
}

// Without a client id or pasid, fds cannot be matched to clients, so each one counts.
TEST(GpuUnit, DrmFdinfoSumCountsEachFdWithoutClientId) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, -1, "17 KiB", "3 KiB", "1 KiB", 500, 7));
  dir.Add("4", AmdgpuFdinfo(kBdf, -1, "29 KiB", "2 KiB", "6 KiB", 900, 13));
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(uint64_t{17 + 29} * 1024, info.memory_usage.vram_mem);
  EXPECT_EQ(uint64_t{3 + 2} * 1024, info.memory_usage.gtt_mem);
  EXPECT_EQ(uint64_t{1 + 6} * 1024, info.memory_usage.cpu_mem);
  EXPECT_EQ(uint64_t{500 + 900}, info.engine_usage.gfx);
  EXPECT_EQ(uint64_t{7 + 13}, info.engine_usage.enc);
}

// Only DRM clients on the GPU asked about count.
TEST(GpuUnit, DrmFdinfoSumSkipsOtherFiles) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, 7, "1 MiB", "4096", "0 KiB", 100, 10));
  dir.Add("4", AmdgpuFdinfo("0000:c3:00.0", 9, "999 KiB", "999 KiB", "999 KiB", 999, 999));
  dir.Add("5", "pos:\t0\nflags:\t02\nmnt_id:\t15\nino:\t42\n");
  dir.Add("6", "drm-client-id:\t11\ndrm-memory-vram:\t999 KiB\ndrm-engine-gfx:\t999 ns\n");
  dir.Add(".7", AmdgpuFdinfo(kBdf, 12, "999 KiB", "999 KiB", "999 KiB", 999, 999));
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(uint64_t{1} << 20, info.memory_usage.vram_mem);
  EXPECT_EQ(uint64_t{4096}, info.memory_usage.gtt_mem);
  EXPECT_EQ(uint64_t{0}, info.memory_usage.cpu_mem);
  EXPECT_EQ(uint64_t{100}, info.engine_usage.gfx);
  EXPECT_EQ(uint64_t{10}, info.engine_usage.enc);
}

// A drm-pdev counts only if it is the GPU's whole address, as for
// smi_amdgpu_fdinfo_shows_gpu(): one that only starts with it does not.
TEST(GpuUnit, DrmFdinfoSumComparesTheWholeDrmPdev) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, 7, "1 MiB", "0 KiB", "0 KiB", 100, 10));
  dir.Add("4", AmdgpuFdinfo(std::string(kBdf) + "1", 9, "999 KiB", "999 KiB", "999 KiB", 999, 999));
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(uint64_t{1} << 20, info.memory_usage.vram_mem);
  EXPECT_EQ(uint64_t{0}, info.memory_usage.gtt_mem);
  EXPECT_EQ(uint64_t{100}, info.engine_usage.gfx);
}

// amdgpu lists a drm-engine-<ip> line only for an engine that the client has
// used, so each fd's values start from zero.
TEST(GpuUnit, DrmFdinfoSumStartsEachFdAtZero) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  const std::string head = std::string("drm-driver:\tamdgpu\ndrm-pdev:\t") + kBdf + "\n";
  dir.Add("3", head + "drm-client-id:\t7\ndrm-memory-vram:\t4 KiB\ndrm-engine-gfx:\t1000 ns\n");
  dir.Add("4", head + "drm-client-id:\t8\ndrm-memory-gtt:\t8 KiB\ndrm-engine-enc:\t30 ns\n");
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(uint64_t{4} * 1024, info.memory_usage.vram_mem);
  EXPECT_EQ(uint64_t{8} * 1024, info.memory_usage.gtt_mem);
  EXPECT_EQ(uint64_t{0}, info.memory_usage.cpu_mem);
  EXPECT_EQ(uint64_t{1000}, info.engine_usage.gfx);
  EXPECT_EQ(uint64_t{30}, info.engine_usage.enc);
}

TEST(GpuUnit, DrmFdinfoSumFailsWhenAFileFailsToRead) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, 7, "4 KiB", "8 KiB", "0 KiB", 1000, 30));
  // Opens, then fails to read: a directory.
  std::filesystem::create_directory(dir.path() + "/4");
  amdsmi_proc_info_t info{};
  EXPECT_EQ(AMDSMI_STATUS_FILE_ERROR, smi_amdgpu_sum_drm_fdinfo(dir.path(), kBdf, &info));
}

TEST(GpuUnit, DrmFdinfoSumFailsWhenAFileCannotBeOpened) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, 7, "4 KiB", "8 KiB", "0 KiB", 1000, 30));
  // A symlink loop: opening it fails with ELOOP.
  std::filesystem::create_symlink("4", dir.path() + "/4");
  amdsmi_proc_info_t info{};
  EXPECT_EQ(AMDSMI_STATUS_UNKNOWN_ERROR, smi_amdgpu_sum_drm_fdinfo(dir.path(), kBdf, &info));
}

TEST(GpuUnit, DrmFdinfoSumSkipsAFileOfAClosedFd) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, 7, "4 KiB", "8 KiB", "0 KiB", 1000, 30));
  // An fd closed after the directory was listed: its file is gone (ENOENT).
  std::filesystem::create_symlink("gone", dir.path() + "/4");
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(uint64_t{4} * 1024, info.memory_usage.vram_mem);
  EXPECT_EQ(uint64_t{8} * 1024, info.memory_usage.gtt_mem);
}

TEST(GpuUnit, DrmFdinfoSumWithoutDirectory) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  // The process exited.
  amdsmi_proc_info_t info{};
  EXPECT_EQ(AMDSMI_STATUS_NOT_FOUND,
            smi_amdgpu_sum_drm_fdinfo(dir.path() + "/missing", kBdf, &info));
  EXPECT_EQ(uint64_t{0}, info.memory_usage.vram_mem);
}

TEST(GpuUnit, DrmFdinfoSumFailsWhenTheDirectoryCannotBeOpened) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  // A file where the directory should be: opendir() fails with ENOTDIR, as it
  // would with EMFILE when no fd is left.
  dir.Add("fdinfo", "not a directory\n");
  amdsmi_proc_info_t info{};
  EXPECT_EQ(AMDSMI_STATUS_DIRECTORY_NOT_FOUND,
            smi_amdgpu_sum_drm_fdinfo(dir.path() + "/fdinfo", kBdf, &info));
}

TEST(GpuUnit, DrmFdinfoSumReportsAFileTheCallerMayNotRead) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, 7, "4 KiB", "8 KiB", "0 KiB", 1000, 30));
  dir.Add("4", AmdgpuFdinfo(kBdf, 8, "4 KiB", "8 KiB", "0 KiB", 1000, 30));
  // Another user may list the directory but not read file 4.
  std::filesystem::permissions(
      dir.path(), std::filesystem::perms::owner_all | std::filesystem::perms::group_read |
                      std::filesystem::perms::group_exec | std::filesystem::perms::others_read |
                      std::filesystem::perms::others_exec);
  std::filesystem::permissions(dir.path() + "/4", std::filesystem::perms::none);
  // Root reads files whatever their mode, so the sum is read as another user.
  const amdsmi_status_t status = amd::smi::testing::RunAsUnprivilegedUser([&] {
    // So that NO_PERM comes from file 4, not from a directory out of reach.
    EXPECT_EQ(0, access((dir.path() + "/3").c_str(), R_OK));
    amdsmi_proc_info_t info{};
    EXPECT_EQ(AMDSMI_STATUS_NO_PERM, smi_amdgpu_sum_drm_fdinfo(dir.path(), kBdf, &info));
    return AMDSMI_STATUS_SUCCESS;
  });
  std::filesystem::permissions(dir.path() + "/4", std::filesystem::perms::owner_all);
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
}

// A read of the directory's entries that fails would leave the files after it
// out of the sums, so it fails them.
TEST(GpuUnit, DrmFdinfoSumFailsWhereTheDirectoryCannotBeRead) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  dir.Add("3", AmdgpuFdinfo(kBdf, 7, "1 MiB", "0 KiB", "0 KiB", 100, 10));
  dir.Add("4", AmdgpuFdinfo(kBdf, 8, "2 MiB", "0 KiB", "0 KiB", 200, 20));
  EXPECT_EQ(uint64_t{3} << 20, Sum(dir).memory_usage.vram_mem);
  const bool is_filtered = ExpectStatusWhereDirectoryReadsFail(
      [&] {
        amdsmi_proc_info_t info{};
        return smi_amdgpu_sum_drm_fdinfo(dir.path(), kBdf, &info);
      },
      AMDSMI_STATUS_SUCCESS);
  if (!is_filtered) {
    GTEST_SKIP() << "A seccomp filter cannot be set";
  }
}

// Such a read may have hidden a file that shows the GPU, so the lookup fails
// rather than find none.
TEST(GpuUnit, DrmFdinfoShowsGpuFailsWhereTheDirectoryCannotBeRead) {
  FdinfoDir root;
  ASSERT_FALSE(root.path().empty());
  std::filesystem::create_directories(root.path() + "/4242/fdinfo");
  root.Add("4242/fdinfo/3", AmdgpuFdinfo(kBdf, 7, "1 MiB", "0 KiB", "0 KiB", 100, 10));
  ScopedOverride<std::string> proc_root(amd::smi::test_hooks::ProcRoot,
                                        amd::smi::test_hooks::SetProcRoot, root.path());
  EXPECT_EQ(smi_amdgpu_fdinfo_shows_gpu(4242, kBdf), AMDSMI_STATUS_SUCCESS);
  if (!ExpectStatusWhereDirectoryReadsFail([] { return smi_amdgpu_fdinfo_shows_gpu(4242, kBdf); },
                                           AMDSMI_STATUS_NOT_FOUND)) {
    GTEST_SKIP() << "A seccomp filter cannot be set";
  }
}

// A line that a failed read cuts short is not returned, and the read's errno
// is: getline() returns the part it read and sets the error indicator.
TEST(GpuUnit, DrmFdinfoLineCutShortByAFailedReadIsNotRead) {
  struct Source {
    std::string text;
    size_t pos = 0;
  };
  Source source{"pasid:\t32769\ndrm-memory-vram:\t1"};
  cookie_io_functions_t io{};
  io.read = [](void* cookie, char* buf, size_t size) -> ssize_t {
    auto* src = static_cast<Source*>(cookie);
    if (src->pos == src->text.size()) {
      errno = EIO;
      return -1;
    }
    const size_t n = std::min(size, src->text.size() - src->pos);
    memcpy(buf, src->text.data() + src->pos, n);
    src->pos += n;
    return static_cast<ssize_t>(n);
  };
  FILE* file = fopencookie(&source, "r", io);
  ASSERT_NE(file, nullptr);
  {
    amd::smi::LineReader lines(file);
    const std::optional<std::string_view> first = lines.Next();
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(*first, "pasid:\t32769");
    EXPECT_FALSE(lines.Next().has_value()) << "the line the failed read cut short";
    EXPECT_EQ(lines.Error(), EIO);
  }
  fclose(file);
}

// readdir() leaves errno as it was at the end of the directory, so an errno set
// before the call is not taken for a failed read: a directory without an fd's
// file sums to nothing and shows no GPU.
TEST(GpuUnit, DrmFdinfoReadsIgnoreAnEarlierErrno) {
  FdinfoDir root;
  ASSERT_FALSE(root.path().empty());
  std::filesystem::create_directories(root.path() + "/4242/fdinfo");
  ScopedOverride<std::string> proc_root(amd::smi::test_hooks::ProcRoot,
                                        amd::smi::test_hooks::SetProcRoot, root.path());
  amdsmi_proc_info_t info{};
  errno = EIO;
  EXPECT_EQ(smi_amdgpu_sum_drm_fdinfo(root.path() + "/4242/fdinfo", kBdf, &info),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(info.memory_usage.vram_mem, 0U);
  errno = EIO;
  EXPECT_EQ(smi_amdgpu_fdinfo_shows_gpu(4242, kBdf), AMDSMI_STATUS_NOT_FOUND);
}

// drm-client-id, pasid and drm-engine-<ip> values are read as the drm-memory
// sizes are: "-1", or a value too large for 64 bits, is not a number (sscanf()
// with SCNu64 would read both as all-ones). The value is the first word after
// the key, whatever blanks come before or after it.
TEST(GpuUnit, DrmFdinfoSumReadsOnlyNumbersThatFit) {
  FdinfoDir dir;
  ASSERT_FALSE(dir.path().empty());
  const std::string head = std::string("drm-driver:\tamdgpu\ndrm-pdev:\t") + kBdf + "\n";
  // Without a drm-client-id that is a number, each fd's client is named by its
  // pasid; read as all-ones, the two would be one client.
  dir.Add("3", head + "drm-client-id:\t-1\npasid:\t32769\ndrm-memory-vram:\t1 KiB\n");
  dir.Add("4", head + "drm-client-id:\t-1\npasid:\t32770\ndrm-memory-vram:\t2 KiB\n");
  dir.Add("5", head + "drm-client-id:\t9\ndrm-engine-gfx:\t-1 ns\n" +
                   "drm-engine-enc:\t99999999999999999999 ns\n");
  dir.Add("6", head + "drm-client-id: 10 \ndrm-engine-gfx: 7 ns \ndrm-engine-enc:  3   ns\n");
  // Without a pasid that is a number either, each fd counts on its own; read as
  // all-ones, the two would be one client.
  dir.Add("7", head + "pasid:\t-1\ndrm-memory-vram:\t4 KiB\n");
  dir.Add("8", head + "pasid:\t-1\ndrm-memory-vram:\t8 KiB\n");
  // A drm-client-id too large for 64 bits is not a number either.
  dir.Add("9", head + "drm-client-id:\t99999999999999999999\npasid:\t32771\n" +
                   "drm-memory-vram:\t16 KiB\n");
  dir.Add("10", head + "drm-client-id:\t99999999999999999999\npasid:\t32772\n" +
                    "drm-memory-vram:\t32 KiB\n");
  dir.Add("11", head + "drm-client-id:\t11\ndrm-engine-gfx:\t99999999999999999999 ns\n" +
                    "drm-engine-enc:\t-1 ns\n");
  const amdsmi_proc_info_t info = Sum(dir);
  EXPECT_EQ(info.memory_usage.vram_mem, uint64_t{1 + 2 + 4 + 8 + 16 + 32} * 1024);
  EXPECT_EQ(info.engine_usage.gfx, 7U);
  EXPECT_EQ(info.engine_usage.enc, 3U);
}
