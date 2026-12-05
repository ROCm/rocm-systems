// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstdint>
#include <string>

// Test hooks: product code reads these instead of hardcoded paths, so a unit test can point it at a
// fake. Product code only gets the getters here (RasFeaturesOpenCount() below is the one counter
// product code also writes). The setters are declared in the tests' own test_fixture_utils.h, so
// product code cannot call them, and every hook is hidden so no shared library exports one. Only
// the paths tests have needed so far are hooked; add one here when a new test needs another.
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

// Directory where ROCm SMI keeps its persistent boot-state files (rocmsmi_boot_*). Defaults to
// "/tmp", with no trailing "/". Real discovery writes them, so a test redirects them to keep from
// leaving files that a later real run on the same host would read.
AMDSMI_TEST_HOOK const std::string& AppTmpDir();

// Root of /proc, under which product code reads a process's fdinfo, exe link and cgroup, with no
// trailing "/". Defaults to "/proc"; a test sets it to a FakeSysfsTree root. rocm_smi reads a PID
// namespace's /proc through a hook of its own, amd::smi::SetProcPathRootForTesting().
AMDSMI_TEST_HOOK const std::string& ProcRoot();

// Successful opens of "ras/features" by this process. A test compares values before and after a
// call to prove the mask is read once. Unlike an inotify watch, it ignores other processes (such as
// an endpoint security scanner) that open the file.
AMDSMI_TEST_HOOK std::atomic<uint32_t>& RasFeaturesOpenCount();

}  // namespace amd::smi::test_hooks
