// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>

// Test hooks: product code reads these instead of hardcoded paths or the caller's privileges, so a
// unit test can point it at a fake. Product code only gets the getters here, plus
// RecordRasFeaturesOpen() below. The setters are declared in the tests' own test_fixture_utils.h,
// so product code cannot call them, and every hook is hidden so no shared library exports one.
// Only what tests have needed so far is hooked; add one here when a new test needs another.
#define AMDSMI_TEST_HOOK __attribute__((visibility("hidden")))

namespace amd::smi::test_hooks {

// Root of the DRM sysfs tree that product code reads device files from, with no trailing "/".
// Defaults to "/sys/class/drm", so production reads "/sys/class/drm/card0/device/ras/features". A
// test sets it to a FakeSysfsTree root such as "/tmp/amdsmi_fake_sysfs_XXXXXX" to read
// "/tmp/amdsmi_fake_sysfs_XXXXXX/card0/device/ras/features" instead.
AMDSMI_TEST_HOOK const std::string& SysfsDrmRoot();

// Root of the KFD topology tree that KFDNode and IOLink discovery read. Defaults to
// "/sys/class/kfd/kfd/topology/nodes"; a test sets it to a FakeSysfsTree root.
AMDSMI_TEST_HOOK const std::string& KfdNodesPathRoot();

// Root of the PCI device tree that a secondary compute partition's device-wide attributes are read
// from. Defaults to "/sys/bus/pci/devices"; a test sets it to a FakeSysfsTree directory.
AMDSMI_TEST_HOOK const std::string& SysfsPciDevicesRoot();

// Whether is_sudo_user() and REQUIRE_ROOT_ACCESS treat the caller as root whatever its user IDs.
// Defaults to false; a test sets it to reach a root-only path on a fake device as any user.
AMDSMI_TEST_HOOK bool AssumeRoot();

// Directory where ROCm SMI keeps its persistent boot-state files (rocmsmi_boot_*). Defaults to
// "/tmp", with no trailing "/". Real discovery writes them, so a test redirects them to keep from
// leaving files that a later real run on the same host would read.
AMDSMI_TEST_HOOK const std::string& AppTmpDir();

// Root of /proc, under which product code reads a process's fdinfo, exe link and cgroup, with no
// trailing "/". Defaults to "/proc"; a test sets it to a FakeSysfsTree root. rocm_smi reads a PID
// namespace's /proc through a hook of its own, amd::smi::SetProcPathRootForTesting().
AMDSMI_TEST_HOOK const std::string& ProcRoot();

// Counts opens of "ras/features" in this process, by smi_amdgpu_get_enabled_blocks() and by ROCm
// SMI (rocm_smi::Device::openSysfsFileStream()). A refused open counts as attempted only. A test
// compares the counts before and after a call; unlike an inotify watch, other processes do not
// change them.
struct RasFeaturesOpens {
  uint32_t attempted;
  uint32_t succeeded;
};
AMDSMI_TEST_HOOK void RecordRasFeaturesOpen(bool opened);
AMDSMI_TEST_HOOK RasFeaturesOpens RasFeaturesOpenCounts();

}  // namespace amd::smi::test_hooks
