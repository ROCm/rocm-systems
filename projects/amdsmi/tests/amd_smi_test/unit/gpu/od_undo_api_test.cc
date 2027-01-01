// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A rejected clock limit is staged back through the public setters. The fake pp_od_clk_voltage is a
// plain file, which accepts every write, so in a forked child a seccomp filter traps writev() (what
// std::ofstream writes with) and the SIGSYS handler stands in for the driver: it rejects the 1-byte
// "c" that commits and passes every other write through.

#include <gtest/gtest.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <ucontext.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstddef>
#include <functional>
#include <iterator>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "test_fixture_utils.h"
#include "test_seccomp_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::testing::RunWithCallsRefused;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;
namespace test_hooks = amd::smi::test_hooks;

constexpr char kOd[] =
    "OD_SCLK:\n0: 500Mhz\n1: 2100Mhz\nOD_MCLK:\n0: 900Mhz\n1: 1300Mhz\n"
    "OD_RANGE:\nSCLK:     500Mhz        2100Mhz\nMCLK:     900Mhz        1300Mhz\n";

#if defined(__x86_64__)
void OnWritev(int, siginfo_t*, void* context) {
  greg_t* regs = static_cast<ucontext_t*>(context)->uc_mcontext.gregs;
  const int fd = static_cast<int>(regs[REG_RDI]);
  const iovec* iov = reinterpret_cast<const iovec*>(regs[REG_RSI]);
  const int count = static_cast<int>(regs[REG_RDX]);
  size_t length = 0;
  for (int i = 0; i < count; ++i) length += iov[i].iov_len;
  greg_t result = length == 1 ? -EINVAL : 0;
  for (int i = 0; result >= 0 && i < count; ++i) {
    if (iov[i].iov_len == 0) continue;
    const ssize_t written = write(fd, iov[i].iov_base, iov[i].iov_len);
    result = written < 0 ? -errno : result + written;
  }
  regs[REG_RAX] = result;
}

bool RejectCommitWrite() {
  struct sigaction action = {};
  action.sa_sigaction = OnWritev;
  action.sa_flags = SA_SIGINFO;
  if (sigaction(SIGSYS, &action, nullptr) != 0) return false;
  sock_filter filter[] = {
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_writev, 0, 1),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
  };
  return amd::smi::testing::SetSeccompFilter(filter, std::size(filter));
}
#else
bool RejectCommitWrite() { return false; }
#endif

void ExpectRejectedCommitRestoresLevel(
    const std::function<amdsmi_status_t(amdsmi_processor_handle)>& set) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/pp_od_clk_voltage", kOd);
  tree.WriteFile("card0/device/power_dpm_force_performance_level", "auto\n");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());
  ScopedRocmSmiDevice rocm_device(tree.root() + "/card0");
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), "card0", amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  const amdsmi_status_t status =
      RunWithCallsRefused(RejectCommitWrite, [&] { return set(registration.handle()); });
  if (status == AMDSMI_STATUS_NOT_SUPPORTED &&
      tree.ReadFile("card0/device/pp_od_clk_voltage").rfind("OD_SCLK", 0) == 0) {
    GTEST_SKIP() << "needs x86_64 and seccomp filters";
  }

  EXPECT_NE(status, AMDSMI_STATUS_SUCCESS);
  // Each write replaces the fake file, so it holds the last one: the undo.
  EXPECT_EQ(tree.ReadFile("card0/device/pp_od_clk_voltage"), "s 1 2100");
}

TEST(GpuUnit, OdUndoThroughSetGpuClkLimit) {
  ExpectRejectedCommitRestoresLevel([](amdsmi_processor_handle handle) {
    return amdsmi_set_gpu_clk_limit(handle, AMDSMI_CLK_TYPE_SYS, CLK_LIMIT_MAX, 1);
  });
}

TEST(GpuUnit, OdUndoThroughSetGpuOdClkInfo) {
  ExpectRejectedCommitRestoresLevel([](amdsmi_processor_handle handle) {
    return amdsmi_set_gpu_od_clk_info(handle, AMDSMI_FREQ_IND_MAX, 1, AMDSMI_CLK_TYPE_SYS);
  });
}

}  // namespace
