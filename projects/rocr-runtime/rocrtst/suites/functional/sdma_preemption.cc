/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/sdma_preemption.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <linux/capability.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "kfd_ioctl.h"

namespace {

// Large enough that a copy is still running when the forced eviction lands.
constexpr size_t kCopyBytes = 64 * 1024 * 1024;
constexpr size_t kCopyWords = kCopyBytes / sizeof(uint32_t);

// Copies kept in flight at once, spread over the free SDMA engines.
constexpr uint32_t kStreams = 4;

// Each cycle forces one eviction during host to device copies and one during
// device to host copies.
constexpr uint32_t kCycles = 32;

// A lost completion must fail the test, not hang it. Set well above the KFD
// queue preemption timeout so a slow eviction and restore is not mistaken for
// a hang.
constexpr uint64_t kCopyWaitSeconds = 30;

// The eviction event is queued before the invalidating call returns and the
// restore follows within milliseconds; these bounds only catch a missing event.
constexpr int kEventWaitMs = 5000;

// KFD SMI queue eviction and restore events, from the kernel uapi kfd_ioctl.h
// (KFD ioctl interface 1.10 and later). The kfd_ioctl.h copy bundled with
// libhsakmt predates them, so the values are spelled out here.
constexpr uint32_t kKfdMinorWithQueueEvents = 10;
constexpr unsigned int kSmiEventQueueEviction = 9;
constexpr unsigned int kSmiEventQueueRestore = 10;
constexpr int kEvictionTriggerSvm = 0;
constexpr int kEvictionTriggerUserptr = 1;

uint64_t SmiEventMask(unsigned int event) { return 1ULL << (event - 1); }

void FillPattern(uint32_t* buf, size_t words, uint32_t seed) {
  for (size_t i = 0; i < words; ++i) buf[i] = static_cast<uint32_t>(i) * 7u + seed;
}

bool CheckPattern(const uint32_t* buf, size_t words, uint32_t seed) {
  for (size_t i = 0; i < words; ++i) {
    if (buf[i] != static_cast<uint32_t>(i) * 7u + seed) return false;
  }
  return true;
}

bool WaitForZero(hsa_signal_t signal) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) != HSA_STATUS_SUCCESS)
    return false;
  const hsa_signal_value_t value = hsa_signal_wait_scacquire(
      signal, HSA_SIGNAL_CONDITION_EQ, 0, freq * kCopyWaitSeconds, HSA_WAIT_STATE_BLOCKED);
  return value == 0;
}

// A buffer that every listed agent can access.
class SharedBuffer {
 public:
  SharedBuffer() = default;
  SharedBuffer(const SharedBuffer&) = delete;
  SharedBuffer& operator=(const SharedBuffer&) = delete;
  ~SharedBuffer() {
    if (ptr_ != nullptr) hsa_amd_memory_pool_free(ptr_);
  }

  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes,
                        const std::vector<hsa_agent_t>& agents) {
    hsa_status_t err = hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr_);
    if (err != HSA_STATUS_SUCCESS) {
      ptr_ = nullptr;
      return err;
    }
    return hsa_amd_agents_allow_access(static_cast<uint32_t>(agents.size()), agents.data(),
                                       nullptr, ptr_);
  }

  // Forgets the allocation without freeing it. Used when a copy that timed out
  // may still write this buffer later.
  void Release() { ptr_ = nullptr; }

  void* get() const { return ptr_; }
  uint32_t* words() const { return static_cast<uint32_t*>(ptr_); }

 private:
  void* ptr_ = nullptr;
};

class Signal {
 public:
  Signal() { created_ = hsa_signal_create(1, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS; }
  Signal(const Signal&) = delete;
  Signal& operator=(const Signal&) = delete;
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }
  bool Pending() const { return hsa_signal_load_scacquire(signal_) != 0; }

  // Forgets the signal without destroying it, for the same reason as
  // SharedBuffer::Release().
  void Release() { created_ = false; }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

// One host page registered with the GPU. Discarding its contents with
// MADV_DONTNEED runs the MMU notifier of the registration, and KFD evicts all
// user mode queues of the process before the call returns (userptr or SVM range
// eviction). The queues are restored from a KFD worker shortly afterwards.
class PageInvalidator {
 public:
  ~PageInvalidator() {
    if (locked_) hsa_amd_memory_unlock(host_);
    if (host_ != nullptr) munmap(host_, bytes_);
  }

  bool Init(hsa_agent_t gpu) {
    bytes_ = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    host_ = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (host_ == MAP_FAILED) {
      host_ = nullptr;
      return false;
    }
    Touch();
    void* agent_ptr = nullptr;
    locked_ = hsa_amd_memory_lock(host_, bytes_, &gpu, 1, &agent_ptr) == HSA_STATUS_SUCCESS;
    return locked_;
  }

  bool Invalidate() {
    if (madvise(host_, bytes_, MADV_DONTNEED) != 0) return false;
    Touch();
    return true;
  }

 private:
  void Touch() { std::memset(host_, 0x5A, bytes_); }

  void* host_ = nullptr;
  size_t bytes_ = 0;
  bool locked_ = false;
};

// The pids this process has in each pid namespace it belongs to (NSpid in
// /proc/self/status), so an SMI event is recognised whichever namespace the
// kernel reports its pid in.
std::set<int> OwnPids() {
  std::set<int> pids = {static_cast<int>(getpid())};
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("NSpid:", 0) != 0) continue;
    std::istringstream fields(line.substr(6));
    int pid = 0;
    while (fields >> pid) pids.insert(pid);
  }
  return pids;
}

// KFD delivers every process's SMI events to a client that has CAP_SYS_ADMIN
// when it subscribes (capable() in kfd_smi_event_open), and only the client's
// own events otherwise. This drops CAP_SYS_ADMIN from the calling thread's
// effective set for its lifetime, so the subscription made inside its scope is
// an unprivileged one. ok() is false when the capability is held and could not
// be dropped; the caller then filters events by pid instead.
class UnprivilegedScope {
 public:
  UnprivilegedScope() {
    header_.version = _LINUX_CAPABILITY_VERSION_3;
    header_.pid = 0;
    if (syscall(SYS_capget, &header_, saved_) != 0) return;
    const uint32_t bit = 1u << CAP_SYS_ADMIN;
    if (!(saved_[0].effective & bit)) {
      ok_ = true;
      return;
    }
    __user_cap_data_struct reduced[2] = {saved_[0], saved_[1]};
    reduced[0].effective &= ~bit;
    if (syscall(SYS_capset, &header_, reduced) != 0) return;
    dropped_ = true;
    ok_ = true;
  }
  ~UnprivilegedScope() {
    if (dropped_) syscall(SYS_capset, &header_, saved_);
  }
  UnprivilegedScope(const UnprivilegedScope&) = delete;
  UnprivilegedScope& operator=(const UnprivilegedScope&) = delete;
  bool ok() const { return ok_; }

 private:
  __user_cap_header_struct header_ = {};
  __user_cap_data_struct saved_[2] = {};
  bool dropped_ = false;
  bool ok_ = false;
};

// Counts this process's SDMA user mode queues on one GPU from KFD's procfs
// (proc/<pid>/queues/<id>/{type,gpuid}). KFD names the directory by the pid in
// the initial pid namespace, so this returns -1 when that pid is not known
// here. A user mode queue's type is 0 for a compute queue and one of the SDMA
// queue types otherwise; their numeric values differ between kernel versions,
// so every non-zero type counts as SDMA.
int CountSdmaQueues(uint32_t gpu_id) {
  char link[64] = {};
  const ssize_t n = readlink("/proc/self/ns/pid", link, sizeof(link) - 1);
  if (n <= 0 || std::string(link, static_cast<size_t>(n)) != "pid:[4026531836]") return -1;

  const std::string dir =
      "/sys/class/kfd/kfd/proc/" + std::to_string(getpid()) + "/queues/";
  int sdma_queues = 0;
  for (int id = 0; id < 1024; ++id) {
    std::ifstream type_file(dir + std::to_string(id) + "/type");
    std::ifstream gpuid_file(dir + std::to_string(id) + "/gpuid");
    int type = -1;
    uint32_t queue_gpu = 0;
    if (!(type_file >> type) || !(gpuid_file >> queue_gpu)) continue;
    if (queue_gpu == gpu_id && type > 0) ++sdma_queues;
  }
  return sdma_queues;
}

// Reads KFD SMI queue eviction and restore events for this process on one GPU.
// KFD queues the eviction event for each device of the process just before it
// unmaps that device's queues (or before a no-op when the process is already
// evicted), and the restore event just before it maps them again. The
// subscription is made without CAP_SYS_ADMIN, so KFD itself delivers only this
// process's events; the kernel matches the pid, which on kernels that compare
// namespace-local pids can in principle also match a process in another
// container sharing the GPU.
class KfdQueueEventReader {
 public:
  ~KfdQueueEventReader() {
    if (smi_fd_ >= 0) close(smi_fd_);
    if (kfd_fd_ >= 0) close(kfd_fd_);
  }

  // Opens /dev/kfd and reads the KFD ioctl version. Returns false only when
  // the version could be read and predates the SMI queue events; *why says so.
  // A failure to open or query KFD is reported through *error instead.
  bool SupportsQueueEvents(std::string* why, std::string* error) {
    kfd_fd_ = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd_fd_ < 0) {
      *error = std::string("cannot open /dev/kfd: ") + strerror(errno);
      return true;
    }
    kfd_ioctl_get_version_args version = {};
    if (ioctl(kfd_fd_, AMDKFD_IOC_GET_VERSION, &version) != 0) {
      *error = std::string("AMDKFD_IOC_GET_VERSION failed: ") + strerror(errno);
      return true;
    }
    if (version.major_version != 1 || version.minor_version < kKfdMinorWithQueueEvents) {
      *why = "KFD ioctl interface " + std::to_string(version.major_version) + "." +
             std::to_string(version.minor_version) +
             " predates SMI queue eviction and restore events (1.10)";
      return false;
    }
    return true;
  }

  // Subscribes to queue eviction and restore events on one GPU. Returns an
  // empty string on success, otherwise the failure.
  std::string Open(uint32_t gpu_id) {
    kfd_ioctl_smi_events_args args = {};
    args.gpuid = gpu_id;
    {
      UnprivilegedScope unprivileged;
      filter_by_pid_ = !unprivileged.ok();
      if (ioctl(kfd_fd_, AMDKFD_IOC_SMI_EVENTS, &args) != 0)
        return std::string("AMDKFD_IOC_SMI_EVENTS failed: ") + strerror(errno);
    }
    smi_fd_ = static_cast<int>(args.anon_fd);

    const uint64_t mask =
        SmiEventMask(kSmiEventQueueEviction) | SmiEventMask(kSmiEventQueueRestore);
    if (write(smi_fd_, &mask, sizeof(mask)) != static_cast<ssize_t>(sizeof(mask)))
      return std::string("cannot enable SMI queue events: ") + strerror(errno);

    own_pids_ = OwnPids();
    gpu_id_ = gpu_id;
    return std::string();
  }

  // Every queue eviction event for this process and GPU, whatever the trigger.
  const uint64_t& evictions() const { return evictions_; }
  // Queue eviction events triggered by a userptr or SVM page invalidation.
  const uint64_t& page_evictions() const { return page_evictions_; }
  // Queue restore events, excluding restores KFD had to reschedule.
  const uint64_t& restores() const { return restores_; }
  uint64_t rescheduled_restores() const { return rescheduled_restores_; }
  uint64_t unparsed() const { return unparsed_; }

  // Consumes whatever events are queued, waiting at most timeout_ms for the
  // first one. Returns false on a read error.
  bool Pump(int timeout_ms) {
    pollfd pfd = {smi_fd_, POLLIN, 0};
    const int ready = poll(&pfd, 1, timeout_ms);
    if (ready < 0) return errno == EINTR;
    if (ready == 0) return true;

    char buf[8192];
    const ssize_t n = read(smi_fd_, buf, sizeof(buf));
    if (n < 0) return errno == EAGAIN || errno == EINTR;
    partial_.append(buf, static_cast<size_t>(n));

    size_t end = 0;
    while ((end = partial_.find('\n')) != std::string::npos) {
      Parse(partial_.substr(0, end));
      partial_.erase(0, end + 1);
    }
    return true;
  }

  // Pumps events until *counter reaches target or timeout_ms passes.
  bool WaitFor(const uint64_t* counter, uint64_t target, int timeout_ms) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (*counter < target) {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                            deadline - std::chrono::steady_clock::now())
                            .count();
      if (left <= 0) return false;
      if (!Pump(static_cast<int>(left))) return false;
    }
    return true;
  }

 private:
  // One event per line: "<event id, hex> <ns> -<pid> <gpu id, hex> <detail>".
  // The detail is the trigger for an eviction, and 'R' for a restore KFD had to
  // reschedule. Older kernels write a NUL byte as the detail of a normal
  // restore, which ends the C string early; that still reads as "not 'R'".
  void Parse(const std::string& line) {
    unsigned int event = 0;
    long long ns = 0;
    int pid = 0;
    unsigned int node = 0;
    int consumed = 0;
    if (sscanf(line.c_str(), "%x %lld -%d %x %n", &event, &ns, &pid, &node, &consumed) < 4) {
      ++unparsed_;
      return;
    }
    if (node != gpu_id_) return;
    if (filter_by_pid_ && own_pids_.count(pid) == 0) return;

    const char* detail = line.c_str() + consumed;
    if (event == kSmiEventQueueEviction) {
      ++evictions_;
      int trigger = -1;
      if (sscanf(detail, "%d", &trigger) == 1 &&
          (trigger == kEvictionTriggerSvm || trigger == kEvictionTriggerUserptr)) {
        ++page_evictions_;
      }
    } else if (event == kSmiEventQueueRestore) {
      if (*detail == 'R')
        ++rescheduled_restores_;
      else
        ++restores_;
    }
  }

  int kfd_fd_ = -1;
  int smi_fd_ = -1;
  std::set<int> own_pids_;
  bool filter_by_pid_ = true;
  uint32_t gpu_id_ = 0;
  std::string partial_;
  uint64_t evictions_ = 0;
  uint64_t page_evictions_ = 0;
  uint64_t restores_ = 0;
  uint64_t rescheduled_restores_ = 0;
  uint64_t unparsed_ = 0;
};

std::vector<hsa_amd_sdma_engine_id_t> EnginesInMask(uint32_t mask) {
  std::vector<hsa_amd_sdma_engine_id_t> engines;
  for (uint32_t bit = 0; bit < 32; ++bit) {
    if (mask & (1u << bit)) engines.push_back(static_cast<hsa_amd_sdma_engine_id_t>(1u << bit));
  }
  return engines;
}

struct CopyStream {
  SharedBuffer host_src;
  SharedBuffer host_dst;
  SharedBuffer dev;
  hsa_amd_sdma_engine_id_t h2d_engine = HSA_AMD_SDMA_ENGINE_0;
  hsa_amd_sdma_engine_id_t d2h_engine = HSA_AMD_SDMA_ENGINE_0;
};

}  // namespace

SdmaPreemptionTest::SdmaPreemptionTest() : TestBase() {
  set_title("RocR SDMA Preemption Stress Test");
  set_description(
      "Keeps large host to device and device to host SDMA copies in flight on "
      "several engines and, while they run, invalidates a host page registered "
      "with the GPU so that KFD evicts and restores every queue of the process. "
      "Each eviction and restore is confirmed through KFD SMI queue events, at "
      "least one eviction must land while a copy is still outstanding, and every copy must "
      "complete with correct data.");
}

SdmaPreemptionTest::~SdmaPreemptionTest() {}

void SdmaPreemptionTest::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));
}

void SdmaPreemptionTest::Run() { TestBase::Run(); }

void SdmaPreemptionTest::Close() { TestBase::Close(); }

void SdmaPreemptionTest::DisplayResults() const {
  printf(
      "  SdmaPreemptionTest: streams %u, KFD SDMA queues %d (-1 = not readable), "
      "forced evictions %lu, observed evictions %lu, "
      "observed restores %lu (rescheduled %lu), evictions with a copy outstanding %lu "
      "(copies outstanding %lu), verified copies %lu, evictions without forcing %lu\n",
      streams_, sdma_queues_, static_cast<unsigned long>(forced_evictions_),
      static_cast<unsigned long>(observed_evictions_),
      static_cast<unsigned long>(observed_restores_),
      static_cast<unsigned long>(rescheduled_restores_),
      static_cast<unsigned long>(evictions_with_copy_in_flight_),
      static_cast<unsigned long>(copies_in_flight_at_eviction_),
      static_cast<unsigned long>(verified_copies_),
      static_cast<unsigned long>(baseline_evictions_));
  TestBase::DisplayResults();
}

void SdmaPreemptionTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void SdmaPreemptionTest::PreemptionStressTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  if (rocrtst::isWslEnvironment()) {
    rocrtst::SkipCurrentTest("KFD SMI queue events are a native KFD interface");
    return;
  }

  // Configurations where the runtime does not put these copies on SDMA
  // (mirrors GpuAgent::PrefersSdmaBlit and the HSA_ENABLE_SDMA override).
  hsa_profile_t profile = HSA_PROFILE_BASE;
  ASSERT_SUCCESS(hsa_agent_get_info(gpu, HSA_AGENT_INFO_PROFILE, &profile));
  if (profile != HSA_PROFILE_BASE) {
    rocrtst::SkipCurrentTest("agent profile is not base; the runtime does not use SDMA");
    return;
  }
  char agent_name[64] = {};
  ASSERT_SUCCESS(hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, agent_name));
  const char* sdma_override = std::getenv("HSA_ENABLE_SDMA");
  const bool sdma_forced_on = sdma_override != nullptr && std::string(sdma_override) == "1";
  if (std::string(agent_name) == "gfx1013" && !sdma_forced_on) {
    rocrtst::SkipCurrentTest("user mode SDMA queues are not used on gfx1013");
    return;
  }
  if (sdma_override != nullptr && std::string(sdma_override) == "0") {
    rocrtst::SkipCurrentTest("HSA_ENABLE_SDMA=0 disables SDMA for this run");
    return;
  }
  uint32_t num_sdma_eng = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(
      gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SDMA_ENG), &num_sdma_eng));
  if (num_sdma_eng == 0) {
    rocrtst::SkipCurrentTest("agent reports no SDMA engines");
    return;
  }

  // With XNACK on, invalidating an SVM registered page only unmaps its GPU page
  // table entries and KFD does not evict queues for it.
  bool svm_supported = false;
  bool xnack_enabled = false;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm_supported));
  ASSERT_SUCCESS(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_XNACK_ENABLED, &xnack_enabled));
  if (svm_supported && xnack_enabled) {
    rocrtst::SkipCurrentTest("XNACK on with SVM: a page invalidation does not evict queues");
    return;
  }

  uint32_t h2d_mask = 0;
  uint32_t d2h_mask = 0;
  hsa_status_t err = hsa_amd_memory_copy_engine_status(gpu, cpu, &h2d_mask);
  if (err == HSA_STATUS_SUCCESS) err = hsa_amd_memory_copy_engine_status(cpu, gpu, &d2h_mask);
  if (err == HSA_STATUS_ERROR_OUT_OF_RESOURCES) {
    rocrtst::SkipCurrentTest("no free SDMA engine for host copies");
    return;
  }
  ASSERT_SUCCESS(err);
  const std::vector<hsa_amd_sdma_engine_id_t> h2d_engines = EnginesInMask(h2d_mask);
  const std::vector<hsa_amd_sdma_engine_id_t> d2h_engines = EnginesInMask(d2h_mask);
  ASSERT_FALSE(h2d_engines.empty());
  ASSERT_FALSE(d2h_engines.empty());

  uint32_t gpu_id = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(
      gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DRIVER_UID), &gpu_id));

  KfdQueueEventReader events;
  std::string unsupported;
  std::string kfd_error;
  if (!events.SupportsQueueEvents(&unsupported, &kfd_error)) {
    rocrtst::SkipCurrentTest(unsupported.c_str());
    return;
  }
  ASSERT_TRUE(kfd_error.empty()) << kfd_error;
  const std::string open_error = events.Open(gpu_id);
  ASSERT_TRUE(open_error.empty()) << open_error;

  PageInvalidator invalidator;
  ASSERT_TRUE(invalidator.Init(gpu)) << "cannot register a host page with the GPU";

  streams_ = kStreams;
  std::vector<CopyStream> streams(kStreams);
  for (uint32_t i = 0; i < kStreams; ++i) {
    ASSERT_SUCCESS(streams[i].host_src.Allocate(cpu_pool(), kCopyBytes, agents));
    ASSERT_SUCCESS(streams[i].host_dst.Allocate(cpu_pool(), kCopyBytes, agents));
    ASSERT_SUCCESS(streams[i].dev.Allocate(device_pool(), kCopyBytes, agents));
    streams[i].h2d_engine = h2d_engines[i % h2d_engines.size()];
    streams[i].d2h_engine = d2h_engines[i % d2h_engines.size()];
  }
  if (verbosity() > 0) {
    printf("  gpu_id 0x%x, host to device engine mask 0x%x, device to host engine mask 0x%x\n",
           gpu_id, h2d_mask, d2h_mask);
  }

  // Runs one host to device or device to host phase on every stream. When
  // force_eviction is set, the page is invalidated while the copies run, the
  // eviction and its restore must both be reported by KFD, and the copies still
  // pending once the eviction has completed are counted. Returns false after
  // reporting a failure; a timed out copy leaks its buffers and signals rather
  // than freeing memory the device may still write.
  auto run_phase = [&](bool to_device, uint32_t seed, bool force_eviction) -> bool {
    std::vector<Signal> done(kStreams);
    for (uint32_t i = 0; i < kStreams; ++i) {
      if (!done[i].ok()) {
        ADD_FAILURE() << "cannot create a completion signal";
        return false;
      }
      if (to_device)
        FillPattern(streams[i].host_src.words(), kCopyWords, seed + i);
      else
        std::memset(streams[i].host_dst.get(), 0, kCopyBytes);
    }

    for (uint32_t i = 0; i < kStreams; ++i) {
      CopyStream& s = streams[i];
      const hsa_status_t copy_err =
          to_device ? hsa_amd_memory_async_copy_on_engine(s.dev.get(), gpu, s.host_src.get(), cpu,
                                                          kCopyBytes, 0, nullptr, done[i].get(),
                                                          s.h2d_engine, true)
                    : hsa_amd_memory_async_copy_on_engine(s.host_dst.get(), cpu, s.dev.get(), gpu,
                                                          kCopyBytes, 0, nullptr, done[i].get(),
                                                          s.d2h_engine, true);
      if (copy_err != HSA_STATUS_SUCCESS) {
        ADD_FAILURE() << (to_device ? "host to device" : "device to host")
                      << " copy on engine 0x" << std::hex
                      << (to_device ? s.h2d_engine : s.d2h_engine) << " returned " << copy_err;
        // Copies already submitted may still run; do not free what they touch.
        for (uint32_t j = 0; j < kStreams; ++j) {
          done[j].Release();
          streams[j].host_src.Release();
          streams[j].host_dst.Release();
          streams[j].dev.Release();
        }
        return false;
      }
    }

    // Consume anything already queued so that only an event raised by this
    // invalidation can satisfy the wait below.
    if (!events.Pump(0)) {
      ADD_FAILURE() << "reading KFD SMI events failed: " << strerror(errno);
    }
    const uint64_t page_evictions_before = events.page_evictions();
    const uint64_t restores_before = events.restores();
    if (force_eviction) {
      if (!invalidator.Invalidate()) {
        const int saved_errno = errno;
        ADD_FAILURE() << "madvise on the registered page failed: " << strerror(saved_errno);
      } else {
        ++forced_evictions_;
        // The previous eviction has been restored, so this one is not nested
        // and KFD has unmapped the queues by the time the call returns. A copy
        // still pending here was submitted and not yet retired, so its SDMA
        // queue still had work when it was unmapped.
        uint32_t in_flight = 0;
        for (uint32_t i = 0; i < kStreams; ++i) in_flight += done[i].Pending() ? 1 : 0;
        copies_in_flight_at_eviction_ += in_flight;
        if (in_flight > 0) ++evictions_with_copy_in_flight_;
        EXPECT_TRUE(events.WaitFor(&events.page_evictions(), page_evictions_before + 1,
                                   kEventWaitMs))
            << "no KFD queue eviction event after invalidating the registered page";
      }
    }

    bool all_done = true;
    for (uint32_t i = 0; i < kStreams; ++i) {
      if (!WaitForZero(done[i].get())) {
        ADD_FAILURE() << (to_device ? "host to device" : "device to host") << " copy on stream "
                      << i << " did not complete within " << kCopyWaitSeconds << " s";
        all_done = false;
      }
    }
    if (!all_done) {
      for (uint32_t j = 0; j < kStreams; ++j) {
        done[j].Release();
        streams[j].host_src.Release();
        streams[j].host_dst.Release();
        streams[j].dev.Release();
      }
      return false;
    }

    // The next forced eviction only produces a new event once this one has
    // been restored, so wait for the restore before going on.
    if (force_eviction) {
      EXPECT_TRUE(events.WaitFor(&events.restores(), restores_before + 1, kEventWaitMs))
          << "no KFD queue restore event after the forced eviction";
    }

    if (!to_device) {
      for (uint32_t i = 0; i < kStreams; ++i) {
        if (!CheckPattern(streams[i].host_dst.words(), kCopyWords, seed + i)) {
          ADD_FAILURE() << "data mismatch on stream " << i << " after a round trip";
          return false;
        }
        ++verified_copies_;
      }
    }
    return true;
  };

  // Control: one round trip without forcing an eviction. Evictions seen here
  // were not caused by the test.
  const uint64_t evictions_at_start = events.evictions();
  ASSERT_TRUE(run_phase(true, 0x1000u, false));
  ASSERT_TRUE(run_phase(false, 0x1000u, false));
  ASSERT_TRUE(events.Pump(0));
  baseline_evictions_ = events.evictions() - evictions_at_start;

  // The copies above created the runtime's SDMA queues. Confirm through KFD
  // that this process owns SDMA queues on the GPU, so the evictions below
  // preempt SDMA queues and not only blit kernel queues.
  sdma_queues_ = CountSdmaQueues(gpu_id);
  if (sdma_queues_ >= 0) {
    ASSERT_GT(sdma_queues_, 0) << "KFD lists no SDMA queue for this process on gpu_id 0x"
                               << std::hex << gpu_id;
  }

  const uint64_t evictions_before_stress = events.evictions();
  const uint64_t restores_before_stress = events.restores();
  const uint64_t rescheduled_before_stress = events.rescheduled_restores();
  for (uint32_t cycle = 0; cycle < kCycles; ++cycle) {
    const uint32_t seed = 0x2000u + cycle * kStreams;
    ASSERT_TRUE(run_phase(true, seed, true)) << "cycle " << cycle << " host to device";
    ASSERT_TRUE(run_phase(false, seed, true)) << "cycle " << cycle << " device to host";
    if (::testing::Test::HasFailure()) break;
  }
  ASSERT_TRUE(events.Pump(0));

  observed_evictions_ = events.evictions() - evictions_before_stress;
  observed_restores_ = events.restores() - restores_before_stress;
  rescheduled_restores_ = events.rescheduled_restores() - rescheduled_before_stress;

  EXPECT_EQ(0u, events.unparsed()) << "unrecognised KFD SMI event lines";
  EXPECT_GE(observed_evictions_, forced_evictions_)
      << "KFD reported fewer queue evictions than the test forced";
  EXPECT_GE(observed_restores_, forced_evictions_)
      << "KFD reported fewer queue restores than the test forced";
  EXPECT_GT(evictions_with_copy_in_flight_, 0u)
      << "no forced eviction landed while an SDMA copy was outstanding, so no preemption of a busy "
         "SDMA queue was exercised";
  // The control round trip verifies one copy per stream as well.
  EXPECT_EQ(static_cast<uint64_t>(kCycles + 1) * kStreams, verified_copies_);
}
