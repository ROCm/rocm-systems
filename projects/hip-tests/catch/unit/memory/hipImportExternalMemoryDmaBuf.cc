/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @addtogroup hipImportExternalMemory hipImportExternalMemory
 * @{
 * @ingroup MemoryTest
 * `hipError_t hipImportExternalMemory(hipExternalMemory_t* extMem_out,
 *                                     const hipExternalMemoryHandleDesc* memHandleDesc)` -
 * Imports a dma-buf that amdgpu did not export (a udmabuf over a memfd).
 */

#include <hip_test_common.hh>

#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <linux/udmabuf.h>
#include <numa.h>
#include <numaif.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kExporterPattern = 0xa5a5a5a5;
constexpr size_t kSmallSize = size_t(2) << 20;
constexpr size_t kFourGiB = size_t(4) << 30;

__global__ void AddToEach(uint32_t* p, size_t n, uint32_t v) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    p[i] += v;
  }
}

void LaunchAddToEach(uint32_t* p, size_t words, uint32_t v) {
  hipLaunchKernelGGL(AddToEach, dim3(1024), dim3(256), 0, 0, p, words, v);
  HIP_CHECK(hipGetLastError());
}

// Foreign dma-buf import landed together with KFD ioctl version 1.12.
void SkipWithoutForeignImport() {
  kfd_ioctl_get_version_args version{};
  const int kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  const bool supported = kfd >= 0 && ioctl(kfd, AMDKFD_IOC_GET_VERSION, &version) == 0 &&
                         (version.major_version > 1 || version.minor_version >= 12);
  if (kfd >= 0) close(kfd);
  if (!supported) HIP_SKIP_TEST("foreign dma-buf import needs KFD ioctl version 1.12 or later.");
}

// Samples large buffers so the check stays fast.
bool AllEqual(const uint32_t* p, size_t words, uint32_t v) {
  const size_t stride = words > (size_t(1) << 24) ? 1021 : 1;
  for (size_t i = 0; i < words; i += stride) {
    if (p[i] != v) return false;
  }
  return p[words - 1] == v;
}

size_t UdmabufSizeLimit() {
  std::ifstream f("/sys/module/udmabuf/parameters/size_limit_mb");
  size_t mb = 0;
  f >> mb;
  return mb << 20;
}

// fd() is -errno when udmabuf is unavailable or refuses the size. No HIP
// calls, so a forked child can use it.
class Udmabuf {
 public:
  Udmabuf(size_t size, uint32_t fill) : size_(size) {
    int dev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (dev < 0) {
      fd_ = -errno;
      return;
    }
    memfd_ = memfd_create("hip-tests-udmabuf", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    // Required by udmabuf.
    if (memfd_ < 0 || ftruncate(memfd_, size_) != 0 ||
        fcntl(memfd_, F_ADD_SEALS, F_SEAL_SHRINK) != 0) {
      fd_ = -errno;
      close(dev);
      return;
    }
    void* cpu = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, memfd_, 0);
    if (cpu == MAP_FAILED) {
      fd_ = -errno;
      close(dev);
      return;
    }
    cpu_ = static_cast<uint32_t*>(cpu);
    std::fill_n(cpu_, words(), fill);

    udmabuf_create create{};
    create.memfd = memfd_;
    create.flags = UDMABUF_FLAGS_CLOEXEC;
    create.size = size_;
    fd_ = ioctl(dev, UDMABUF_CREATE, &create);
    if (fd_ < 0) fd_ = -errno;
    close(dev);
  }
  ~Udmabuf() {
    if (fd_ >= 0) close(fd_);
    if (cpu_) munmap(cpu_, size_);
    if (memfd_ >= 0) close(memfd_);
  }
  Udmabuf(const Udmabuf&) = delete;
  Udmabuf& operator=(const Udmabuf&) = delete;

  int fd() const { return fd_; }
  uint32_t* cpu() const { return cpu_; }
  size_t size() const { return size_; }
  size_t words() const { return size_ / sizeof(uint32_t); }

 private:
  size_t size_;
  int memfd_ = -1;
  int fd_ = -1;
  uint32_t* cpu_ = nullptr;
};

void SkipNoUdmabuf(int fd) {
  HIP_SKIP_TEST(std::string("udmabuf unavailable or refused the size: ") + std::strerror(-fd));
}

class Import {
 public:
  Import(int fd, size_t size) : size_(size) {
    hipExternalMemoryHandleDesc desc{};
    desc.type = hipExternalMemoryHandleTypeOpaqueFd;
    desc.handle.fd = fd;
    desc.size = size;
    HIP_CHECK(hipImportExternalMemory(&mem_, &desc));
    hipExternalMemoryBufferDesc bufferDesc{};
    bufferDesc.size = size;
    void* p = nullptr;
    HIP_CHECK(hipExternalMemoryGetMappedBuffer(&p, mem_, &bufferDesc));
    ptr_ = static_cast<uint32_t*>(p);
  }
  // No HIP_CHECK: this can run while a failed REQUIRE unwinds.
  ~Import() {
    (void)hipFree(ptr_);
    (void)hipDestroyExternalMemory(mem_);
  }
  Import(const Import&) = delete;
  Import& operator=(const Import&) = delete;

  uint32_t* ptr() const { return ptr_; }
  size_t words() const { return size_ / sizeof(uint32_t); }

  std::vector<uint32_t> ReadThroughGpu() const {
    std::vector<uint32_t> h(words());
    HIP_CHECK(hipMemcpy(h.data(), ptr_, size_, hipMemcpyDeviceToHost));
    return h;
  }

 private:
  size_t size_;
  hipExternalMemory_t mem_{};
  uint32_t* ptr_ = nullptr;
};

bool SendFd(int sock, int fd) {
  char byte = 0;
  iovec iov{&byte, 1};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = control;
  msg.msg_controllen = sizeof(control);
  cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(int));
  return sendmsg(sock, &msg, 0) == 1;
}

int RecvFd(int sock) {
  char byte = 0;
  iovec iov{&byte, 1};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = control;
  msg.msg_controllen = sizeof(control);
  if (recvmsg(sock, &msg, MSG_CMSG_CLOEXEC) != 1) return -1;
  cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  if (!cmsg || cmsg->cmsg_type != SCM_RIGHTS) return -1;
  int fd = -1;
  std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
  return fd;
}

// Stands in for a server with no GPU runtime. It runs in a forked child, so
// it makes no HIP calls or Catch assertions.
[[noreturn]] void RunExporter(int sock) {
  Udmabuf buf(kSmallSize, kExporterPattern);
  _exit(SendFd(sock, buf.fd()) ? 0 : 2);
}

int WaitForExit(pid_t pid) {
  int status = 0;
  if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) return -1;
  return WEXITSTATUS(status);
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *    - The CPU and the GPU see each other's writes through one import.
 * Test source
 * ------------------------
 *    - unit/memory/hipImportExternalMemoryDmaBuf.cc
 * Test requirements
 * ------------------------
 *    - Host specific (LINUX)
 *    - /dev/udmabuf
 */
HIP_TEST_CASE(Unit_hipImportExternalMemory_ForeignDmaBuf_CpuGpuVisibility) {
  SkipWithoutForeignImport();
  Udmabuf buf(kSmallSize, kExporterPattern);
  if (buf.fd() < 0) SkipNoUdmabuf(buf.fd());
  HIP_CHECK(hipSetDevice(0));
  Import imported(buf.fd(), buf.size());

  const auto gpuRead = imported.ReadThroughGpu();
  REQUIRE(AllEqual(gpuRead.data(), gpuRead.size(), kExporterPattern));

  LaunchAddToEach(imported.ptr(), imported.words(), 1);
  HIP_CHECK(hipDeviceSynchronize());
  REQUIRE(AllEqual(buf.cpu(), buf.words(), kExporterPattern + 1));

  std::fill_n(buf.cpu(), buf.words(), 7u);
  LaunchAddToEach(imported.ptr(), imported.words(), 1);
  HIP_CHECK(hipDeviceSynchronize());
  const auto afterCpuWrite = imported.ReadThroughGpu();
  REQUIRE(AllEqual(afterCpuWrite.data(), afterCpuWrite.size(), 8u));
}

/**
 * Test Description
 * ------------------------
 *    - Every GPU imports one udmabuf and writes its own slice. In CPX mode
 *      this also covers partitions.
 * Test source
 * ------------------------
 *    - unit/memory/hipImportExternalMemoryDmaBuf.cc
 * Test requirements
 * ------------------------
 *    - Host specific (LINUX)
 *    - /dev/udmabuf
 *    - Multi-device
 */
HIP_TEST_CASE(Unit_hipImportExternalMemory_ForeignDmaBuf_MultiGpu) {
  SkipWithoutForeignImport();
  int deviceCount = 0;
  HIP_CHECK(hipGetDeviceCount(&deviceCount));
  if (deviceCount < 2) HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  // Small enough that 64 CPX partitions fit the default size_limit_mb.
  constexpr size_t kSliceSize = size_t(64) << 10;
  Udmabuf buf(kSliceSize * deviceCount, 0);
  if (buf.fd() < 0) SkipNoUdmabuf(buf.fd());

  const size_t sliceWords = kSliceSize / sizeof(uint32_t);
  std::vector<std::unique_ptr<Import>> imports;
  for (int dev = 0; dev < deviceCount; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    imports.push_back(std::make_unique<Import>(buf.fd(), buf.size()));
    LaunchAddToEach(imports.back()->ptr() + dev * sliceWords, sliceWords, dev + 1);
  }
  for (int dev = 0; dev < deviceCount; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipDeviceSynchronize());
  }

  for (int dev = 0; dev < deviceCount; ++dev) {
    INFO("slice written by device " << dev);
    REQUIRE(AllEqual(buf.cpu() + dev * sliceWords, sliceWords, dev + 1));
  }
  for (int dev = 0; dev < deviceCount; ++dev) {
    INFO("read through device " << dev);
    HIP_CHECK(hipSetDevice(dev));
    REQUIRE(imports[dev]->ReadThroughGpu() ==
            std::vector<uint32_t>(buf.cpu(), buf.cpu() + buf.words()));
  }
}

/**
 * Test Description
 * ------------------------
 *    - An exporter process with no GPU runtime sends a udmabuf and exits. This
 *      process imports it, and a CPU mapping of the dma-buf sees the GPU write.
 * Test source
 * ------------------------
 *    - unit/memory/hipImportExternalMemoryDmaBuf.cc
 * Test requirements
 * ------------------------
 *    - Host specific (LINUX)
 *    - /dev/udmabuf
 */
HIP_TEST_CASE(Unit_hipImportExternalMemory_ForeignDmaBuf_TwoProcesses) {
  SkipWithoutForeignImport();
  if (const int fd = Udmabuf(kSmallSize, 0).fd(); fd < 0) SkipNoUdmabuf(fd);
  int socks[2];
  REQUIRE(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, socks) == 0);
  const pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {
    close(socks[0]);
    RunExporter(socks[1]);
  }
  close(socks[1]);
  const int fd = RecvFd(socks[0]);
  close(socks[0]);
  REQUIRE(WaitForExit(pid) == 0);
  REQUIRE(fd >= 0);

  HIP_CHECK(hipSetDevice(0));
  {
    Import imported(fd, kSmallSize);
    const auto gpuRead = imported.ReadThroughGpu();
    REQUIRE(AllEqual(gpuRead.data(), gpuRead.size(), kExporterPattern));
    LaunchAddToEach(imported.ptr(), imported.words(), 1);
    HIP_CHECK(hipDeviceSynchronize());

    void* cpu = mmap(nullptr, kSmallSize, PROT_READ, MAP_SHARED, fd, 0);
    REQUIRE(cpu != MAP_FAILED);
    REQUIRE(AllEqual(static_cast<const uint32_t*>(cpu), kSmallSize / sizeof(uint32_t),
                     kExporterPattern + 1));
    munmap(cpu, kSmallSize);
  }
  close(fd);
}

/**
 * Test Description
 * ------------------------
 *    - No GPU update is lost while move_pages, and compaction when run as
 *      root, try to move the imported pages.
 * Test source
 * ------------------------
 *    - unit/memory/hipImportExternalMemoryDmaBuf.cc
 * Test requirements
 * ------------------------
 *    - Host specific (LINUX)
 *    - /dev/udmabuf
 *    - Two NUMA nodes, or root for /proc/sys/vm/compact_memory
 */
HIP_TEST_CASE(Unit_hipImportExternalMemory_ForeignDmaBuf_CompactionDuringAccess) {
  SkipWithoutForeignImport();
  const bool canCompact = access("/proc/sys/vm/compact_memory", W_OK) == 0;
  const bool canMigrate = numa_available() >= 0 && numa_max_node() >= 1;
  if (!canCompact && !canMigrate) {
    HIP_SKIP_TEST("needs two NUMA nodes, or root to trigger compaction.");
  }
  constexpr size_t kSize = size_t(64) << 20;
  Udmabuf buf(kSize, 0);
  if (buf.fd() < 0) SkipNoUdmabuf(buf.fd());
  HIP_CHECK(hipSetDevice(0));
  Import imported(buf.fd(), buf.size());

  constexpr int kPages = 256;
  std::vector<void*> pages(kPages);
  for (int i = 0; i < kPages; ++i) {
    pages[i] = reinterpret_cast<char*>(buf.cpu()) + (kSize / kPages) * i;
  }
  std::atomic<bool> stop{false};
  std::atomic<int> pressureRounds{0};
  std::thread trigger([&] {
    std::vector<int> nodes(kPages), status(kPages);
    for (int round = 0; round < 10; ++round) {
      bool applied = false;
      if (canCompact) {
        applied |= (std::ofstream("/proc/sys/vm/compact_memory") << 1 << std::flush).good();
      }
      if (canMigrate) {
        // A moved page shows up as a lost GPU update, so the move count isn't checked.
        std::fill(nodes.begin(), nodes.end(), round & 1);
        applied |=
            move_pages(0, kPages, pages.data(), nodes.data(), status.data(), MPOL_MF_MOVE) >= 0;
      }
      pressureRounds += applied;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    stop = true;
  });

  uint32_t launches = 0;
  {
    // Joins even when a HIP_CHECK throws; a joinable std::thread would terminate.
    struct Joiner {
      std::thread& thread;
      ~Joiner() { thread.join(); }
    } joiner{trigger};
    while (!stop) {
      LaunchAddToEach(imported.ptr(), imported.words(), 1);
      HIP_CHECK(hipDeviceSynchronize());
      ++launches;
    }
  }
  if (pressureRounds == 0) HIP_SKIP_TEST("neither move_pages nor compaction could run.");

  INFO("kernel launches: " << launches);
  REQUIRE(AllEqual(buf.cpu(), buf.words(), launches));
}

/**
 * Test Description
 * ------------------------
 *    - Several imports that total more than 4 GiB.
 * Test source
 * ------------------------
 *    - unit/memory/hipImportExternalMemoryDmaBuf.cc
 * Test requirements
 * ------------------------
 *    - Host specific (LINUX)
 *    - /dev/udmabuf
 */
HIP_TEST_CASE(Unit_hipImportExternalMemory_ForeignDmaBuf_Over4GiBTotal) {
  SkipWithoutForeignImport();
  const size_t chunk = std::min(UdmabufSizeLimit(), size_t(2) << 30);
  if (chunk < kSmallSize) HIP_SKIP_TEST("udmabuf size_limit_mb is below 2 MiB.");
  const size_t count = kFourGiB / chunk + 1;

  HIP_CHECK(hipSetDevice(0));
  std::vector<std::unique_ptr<Udmabuf>> bufs;
  std::vector<std::unique_ptr<Import>> imports;
  for (size_t i = 0; i < count; ++i) {
    bufs.push_back(std::make_unique<Udmabuf>(chunk, kExporterPattern));
    if (i == 0 && bufs.back()->fd() < 0) SkipNoUdmabuf(bufs.back()->fd());
    REQUIRE(bufs.back()->fd() >= 0);
    imports.push_back(std::make_unique<Import>(bufs.back()->fd(), chunk));
    LaunchAddToEach(imports.back()->ptr(), imports.back()->words(), 1);
  }
  HIP_CHECK(hipDeviceSynchronize());
  for (size_t i = 0; i < count; ++i) {
    INFO("dma-buf " << i << " of " << count);
    REQUIRE(AllEqual(bufs[i]->cpu(), bufs[i]->words(), kExporterPattern + 1));
  }
}

/**
 * End doxygen group hipImportExternalMemory.
 * @}
 */
