// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <sys/stat.h>
#include <sys/types.h>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>

#include "amd_smi/amdsmi.h"
#include "rocm_smi/rocm_smi_kfd.h"

namespace amd::smi {
class AMDSmiProcessor;
}  // namespace amd::smi

// Setters for the hooks in amd_smi_test_overrides.h, declared here and not there so product code
// cannot call them. Change a hook only through ScopedOverride<T>, never bare from a test body.
namespace amd::smi::test_hooks {
void SetSysfsDrmRoot(const std::string& root);
void SetKfdNodesPathRoot(const std::string& root);
void SetAppTmpDir(const std::string& dir);
}  // namespace amd::smi::test_hooks

// Generic (not RAS-specific) fake-sysfs fixture tree, reusable by any unit
// test that needs a real, temporary, hardware-inert file tree -- e.g. for
// pointing a ScopedOverride<std::string> sysfs-root seam at real files instead
// of in-memory strings. mkdtemp()'s a unique /tmp directory (e.g.
// "/tmp/amdsmi_fake_sysfs_Ab3xYz") on construction (collision-free even
// across parallel CI shards). Deleted automatically -- along with every file
// written into it -- as soon as this object goes out of scope, i.e. at the
// end of the TEST() body that declared it; nothing needs to be cleaned up by
// hand, and nothing from one test can leak into the next.
class FakeSysfsTree {
 public:
  FakeSysfsTree();
  ~FakeSysfsTree();

  FakeSysfsTree(const FakeSysfsTree&) = delete;
  FakeSysfsTree& operator=(const FakeSysfsTree&) = delete;

  // The temp directory path, e.g. "/tmp/amdsmi_fake_sysfs_Ab3xYz" -- for
  // pointing a sysfs-root override guard at it.
  const std::string& root() const { return root_; }

  // Writes relative_path (creating parent directories as needed) with the
  // given content. This is how a test defines fixture content -- e.g.
  // WriteFile("card0/device/ras/features", "feature mask: 0x1abf877\n")
  // creates the real file at root() + "/card0/device/ras/features"
  // (e.g. "/tmp/amdsmi_fake_sysfs_Ab3xYz/card0/device/ras/features").
  void WriteFile(const std::string& relative_path, const std::string& content);

  // First line of a previously written file, or "" if it does not exist: reads back what
  // production code wrote.
  std::string ReadFile(const std::string& relative_path) const;

  // Deletes a previously-written file, for simulating one that existed and
  // then disappeared mid-scenario. Distinct from "never existed," which is
  // just never calling WriteFile() for that path.
  void RemoveFile(const std::string& relative_path);

  // chmod()'s a previously-written file, e.g. 0000, to simulate a
  // permission-denied read (EACCES). Has no effect when the test binary runs
  // as root, since root bypasses file-mode read checks entirely -- callers
  // must guard a permission-denied test case with a geteuid() == 0 skip.
  void SetPermissions(const std::string& relative_path, mode_t mode);

 private:
  std::string root_;
};

namespace amd::smi::testing {

// Generic, header-only RAII guard: saves the current value (via getter),
// installs a new one (via setter), and restores the saved value on
// destruction -- even if a gtest ASSERT_* returns early, since destructors of
// stack objects still run. This is the only intended way to change any
// test-only override in this binary; there is no bare "set and forget"
// setter. Being fully inline/templated, this guard itself never crosses the
// shared-library ABI boundary, so it carries no export/visibility concerns
// and is reusable for future fake interfaces (ioctl, libdrm loader, an ESMI
// seam for CPU, ...) without duplicating guard boilerplate.
template <typename T>
class ScopedOverride {
 public:
  ScopedOverride(std::function<T()> getter, std::function<void(const T&)> setter, T new_value)
      : setter_(std::move(setter)), old_value_(getter()) {
    setter_(new_value);
  }
  ~ScopedOverride() { setter_(old_value_); }

  ScopedOverride(const ScopedOverride&) = delete;
  ScopedOverride& operator=(const ScopedOverride&) = delete;

 private:
  std::function<void(const T&)> setter_;
  T old_value_;
};

// RAII: sets an environment variable for the life of one test body and restores the previous
// state on exit -- the old value, or unset if there was none -- so the change cannot reach other
// tests. Not thread-safe; use it only in single-threaded tests.
class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value);
  ~ScopedEnvVar();

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  std::string name_;
  std::optional<std::string> old_value_;
};

// RAII: registers/unregisters a synthetic processor with AMDSmiSystem so
// amd-smi's real public API dispatch (handle_to_processor()) can find it
// without real hardware discovery. Reusable for any processor type --
// AMDSmiSystem picks the right internal set from the processor's own
// get_processor_type().
class ScopedProcessorRegistration {
 public:
  explicit ScopedProcessorRegistration(amd::smi::AMDSmiProcessor* processor);
  ~ScopedProcessorRegistration();

  ScopedProcessorRegistration(const ScopedProcessorRegistration&) = delete;
  ScopedProcessorRegistration& operator=(const ScopedProcessorRegistration&) = delete;

  amdsmi_processor_handle handle() const;

 private:
  amd::smi::AMDSmiProcessor* processor_;
};

// Runs `fn` as an unprivileged user and returns its status, so a test sees real file-permission
// failures whoever runs the suite. Not root: calls `fn` directly. Root bypasses file modes, so
// `fn` runs in a forked child that drops to "nobody"; the child only reports the status back.
amdsmi_status_t RunAsUnprivilegedUser(const std::function<amdsmi_status_t()>& fn);

// What TraceOpens() saw.
struct OpenTraceResult {
  // False when `fn` did not run under the tracer (ptrace or seccomp refused, an unsupported
  // architecture, or the tracer failed). Everything else means nothing then.
  bool available = false;
  uint32_t attempted = 0;  // open()/openat()/creat() calls on the path, failed or not
  uint32_t succeeded = 0;  // those that returned a file descriptor
  // What `fn` returned, exactly as it returned it, so any status (including
  // AMDSMI_STATUS_UNKNOWN_ERROR) can be checked for. Empty only if `fn` never returned one, e.g.
  // it crashed or could not drop privileges; the test has been failed for that already.
  std::optional<amdsmi_status_t> status;
};

// Counts how often `fn` opens `path`, counting only `fn`'s own process (and any threads or children
// it starts). Other processes opening the same file do not count, which an inotify watch cannot
// promise: endpoint-security agents such as CrowdStrike Falcon open every freshly written /tmp
// file and add to its count.
//
// `fn` runs in a forked child, like RunAsUnprivilegedUser(): what it changes in memory is lost.
// A gtest failure recorded inside it is not seen by gtest either, so it is recorded again in the
// calling test, as is a child that never reported. Build the fixture before calling this, and
// make every call to be counted inside `fn`. When `as_unprivileged` is set and the suite runs as
// root, `fn` runs as "nobody" (see RunAsUnprivilegedUser()); otherwise it runs as the current
// user.
//
// It needs no capability, and only the open family of syscalls is slowed down. It has the same
// limits as any ptrace use: it is unavailable when the forked child cannot be traced (the suite
// is run under `strace -f`, or gdb following children) and on architectures other than x86_64,
// and an open made without one of those syscalls (io_uring, open_by_handle_at) is not seen.
// `path` is made absolute (a relative one is taken relative to the test's cwd at the call) and
// compared after resolving the tracee's relative names against its cwd or directory fd, so give a
// path without symlinks in it.
//
// When it is unavailable the test should GTEST_SKIP(). A test that also checks the call's status
// should run the call itself first, so that check is not lost.
OpenTraceResult TraceOpens(const std::string& path, const std::function<amdsmi_status_t()>& fn,
                           bool as_unprivileged = false);

}  // namespace amd::smi::testing

// RAII: pushes a real, hardware-inert rocm_smi::Device onto RocmSMI's device
// vector (already public/mutable; no test seam needed for this part -- see
// docs/design/faking-external-interfaces.md). Restores the vector to its
// prior size on destruction so index assignment stays predictable across
// tests run in the same process. Reusable by any GPU unit test, not just RAS.
//
// Also gives the device a render node, as real GPUs have: renderD<128 + index> is a symlink next
// to `path` pointing at it, so files written under the card directory resolve through either name.
class ScopedRocmSmiDevice {
 public:
  explicit ScopedRocmSmiDevice(const std::string& path);
  ~ScopedRocmSmiDevice();

  ScopedRocmSmiDevice(const ScopedRocmSmiDevice&) = delete;
  ScopedRocmSmiDevice& operator=(const ScopedRocmSmiDevice&) = delete;

  uint32_t index() const { return index_; }
  uint32_t render_minor() const;

 private:
  std::string RenderLink(const std::string& dir) const {
    return dir + "/renderD" + std::to_string(render_minor());
  }

  uint32_t index_;
  std::string link_dir_;  // Directory holding the renderD link; empty if none was created.
};

// RAII: calls the real amdsmi_init()/amdsmi_shut_down() around a test case.
// kNoHardwareDiscoveryInitFlags is not a public amdsmi_init_flags_t value --
// amdsmi_init_flags_t has no defined "none" flag. Zero happens to make every
// `if (flags & AMDSMI_INIT_AMD_*)` gate in AMDSmiSystem::init()
// (amd_smi_system.cc) false, skipping all hardware discovery and returning
// AMDSMI_STATUS_SUCCESS -- an internal implementation detail, not a
// documented contract, so this is pinned as a named constant with this
// comment rather than a bare 0. See docs/design/faking-external-interfaces.md's
// "How to reuse this" section. Reusable by any unit test needing amdsmi_init(),
// not just RAS.
class ScopedAmdsmiInit {
 public:
  static constexpr uint64_t kNoHardwareDiscoveryInitFlags = 0;

  ScopedAmdsmiInit();
  ~ScopedAmdsmiInit();

  ScopedAmdsmiInit(const ScopedAmdsmiInit&) = delete;
  ScopedAmdsmiInit& operator=(const ScopedAmdsmiInit&) = delete;
};

// KFD topology nodes for real GPU discovery, written into a FakeSysfsTree. A GPU's KFD node index
// and DRM card index are unrelated numbers; its DRM entries are card<C> and renderD<128 + C>.
//
// WriteGpuNode() writes what discovery needs: the properties Initialize() reads, a distinct
// nonzero location_id per node (a bdfid of 0 counts as unset), its render node, and an io_links
// directory, which discovery requires even when the node has no links. As in sysfs, card<C> links
// to the render node's directory, so a file written under either name is one file, and amd-smi
// reads it through renderD<128 + C>. Call it before writing files under card<C>.
void WriteGpuNode(FakeSysfsTree& tree, uint32_t node_idx, uint32_t card_idx, uint64_t gpu_id);

// A CPU node: discovery reads its links like any other node's, so it needs an io_links directory.
void WriteCpuNode(FakeSysfsTree& tree, uint32_t node_idx);

// /sys/class/kfd/kfd/topology/nodes/<node_idx>/io_links/<link_idx>/properties
void WriteIoLink(FakeSysfsTree& tree, uint32_t node_idx, uint32_t link_idx, uint32_t node_to,
                 amd::smi::IO_LINK_TYPE type, uint64_t weight);

// Runs the real amdsmi_init() GPU discovery over `tree`, which holds both the KFD topology and the
// DRM entries, and hands out the handles it found by KFD node index. ROCm SMI's boot-state files
// go into the tree too, so nothing is left in /tmp. amdsmi_shut_down() cleans up. Write every
// node and the files under it before constructing this. Throws if init fails.
class FakeKfdTopology {
 public:
  explicit FakeKfdTopology(FakeSysfsTree& tree);
  ~FakeKfdTopology();

  FakeKfdTopology(const FakeKfdTopology&) = delete;
  FakeKfdTopology& operator=(const FakeKfdTopology&) = delete;

  amdsmi_processor_handle handle(uint32_t node_index) const { return handles_.at(node_index); }

 private:
  amd::smi::testing::ScopedOverride<std::string> kfd_root_guard_;
  amd::smi::testing::ScopedOverride<std::string> drm_root_guard_;
  amd::smi::testing::ScopedOverride<std::string> tmp_dir_guard_;
  std::map<uint32_t, amdsmi_processor_handle> handles_;
};
