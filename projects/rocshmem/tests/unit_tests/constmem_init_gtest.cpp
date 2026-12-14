/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

// Validates that constmem is populated by rocshmem_init() and carried intact
// into a user module by rocshmem_hipmodule_init(). Values only: no
// communication. Run with >= 2 ranks (a zero-initialized constmem would pass
// my_pe checks on PE 0) and ROCSHMEM_DEBUG_LEVEL=trace (full logd flag set).

#include <hip/hip_runtime.h>
#include <mpi.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "gtest/gtest.h"

#include "rocshmem/rocshmem.hpp"
#include "../src/backend_bc.hpp"
#include "../src/constmem.hpp"
#include "../src/envvar.hpp"
#include "../src/util.hpp"

namespace rocshmem {

extern Backend *backend;

namespace {

constexpr uint32_t kAllLogBits =
    logd_constants::SHOW_ERROR | logd_constants::SHOW_WARN |
    logd_constants::SHOW_INFO | logd_constants::SHOW_API |
    logd_constants::SHOW_TRACE | logd_constants::SHOW_COLOR;

constexpr unsigned char kPoison = 0xA5;

uint32_t expected_log_flags() {
  uint32_t flags = 0;
  if (envvar::log_flags.show_error) flags |= logd_constants::SHOW_ERROR;
  if (envvar::log_flags.show_warn) flags |= logd_constants::SHOW_WARN;
  if (envvar::log_flags.show_info) flags |= logd_constants::SHOW_INFO;
  if (envvar::log_flags.show_api) flags |= logd_constants::SHOW_API;
  if (envvar::log_flags.show_trace) flags |= logd_constants::SHOW_TRACE;
  if (envvar::log_flags.show_color) flags |= logd_constants::SHOW_COLOR;
  return flags;
}

std::string mock_hsaco_path() {
  int device = 0;
  CHECK_HIP(hipGetDevice(&device));
  hipDeviceProp_t props;
  CHECK_HIP(hipGetDeviceProperties(&props, device));
  std::string arch(props.gcnArchName);
  const size_t colon = arch.find(':');
  if (colon != std::string::npos) arch.resize(colon);
  const std::string name = "constmem_mock_kernel_" + arch + ".hsaco";

  char exe[4096];
  ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (n <= 0) return "";
  exe[n] = '\0';
  std::string dir(exe);
  dir.resize(dir.rfind('/'));

  for (const std::string &candidate :
       {dir + "/" + name, dir + "/../share/rocshmem/" + name}) {
    if (std::ifstream(candidate).good()) return candidate;
  }
  return "";
}

void expect_same_constmem(const constmem_t &actual, const constmem_t &expected) {
  EXPECT_EQ(actual.my_pe, expected.my_pe);
  EXPECT_EQ(actual.num_pes, expected.num_pes);
  EXPECT_EQ(actual.backend_type, expected.backend_type);
  EXPECT_EQ(actual.backend_proxy, expected.backend_proxy);
  EXPECT_EQ(actual.heap_base, expected.heap_base);
  EXPECT_EQ(actual.heap_size, expected.heap_size);
  EXPECT_EQ(actual.logd.pe_number, expected.logd.pe_number);
  EXPECT_EQ(actual.logd.flags, expected.logd.flags);
  EXPECT_EQ(0, std::memcmp(&actual, &expected, sizeof(constmem_t)));
}

}  // namespace

class ConstmemInit : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    rocshmem_init();
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size_);
  }

  static void TearDownTestSuite() { rocshmem_finalize(); }

  static constmem_t read_library_constmem() {
    constmem_t cm;
    CHECK_HIP(hipMemcpyFromSymbol(&cm, HIP_SYMBOL(constmem), sizeof(cm)));
    return cm;
  }

  static int mpi_rank_;
  static int mpi_size_;
};

int ConstmemInit::mpi_rank_ = -1;
int ConstmemInit::mpi_size_ = 0;

TEST_F(ConstmemInit, LibraryValues) {
  ASSERT_GE(mpi_size_, 2) << "needs >= 2 ranks to tell my_pe from zero-init";
  ASSERT_NE(backend, nullptr);
  const constmem_t cm = read_library_constmem();

  EXPECT_EQ(cm.my_pe, mpi_rank_);
  EXPECT_EQ(cm.num_pes, mpi_size_);
  EXPECT_EQ(cm.backend_type, backend->get_type());
  EXPECT_EQ(cm.backend_proxy, backend);
  EXPECT_EQ(cm.heap_base,
            reinterpret_cast<uintptr_t>(backend->heap.get_local_heap_base()));
  EXPECT_EQ(cm.heap_size, backend->heap.get_size());
  EXPECT_EQ(cm.logd.pe_number, mpi_rank_);
  EXPECT_EQ(cm.logd.flags, expected_log_flags());

  // At the trace level every flag must be set.
  const char *level = std::getenv("ROCSHMEM_DEBUG_LEVEL");
  if (level != nullptr && strcasecmp(level, "trace") == 0) {
    EXPECT_EQ(cm.logd.flags, kAllLogBits);
  }
}

TEST_F(ConstmemInit, HipModuleInitCopiesConstmem) {
  ASSERT_GE(mpi_size_, 2);
  const std::string hsaco = mock_hsaco_path();
  if (hsaco.empty()) GTEST_SKIP() << "constmem mock HSACO not found";

  std::ifstream ifs(hsaco, std::ios::binary);
  std::vector<char> image((std::istreambuf_iterator<char>(ifs)),
                          std::istreambuf_iterator<char>());
  hipModule_t module = nullptr;
  ASSERT_EQ(hipSuccess, hipModuleLoadData(&module, image.data()));

  void *module_constmem = nullptr;
  size_t module_size = 0;
  ASSERT_EQ(hipSuccess,
            hipModuleGetGlobal(&module_constmem, &module_size, module,
                               "_ZN8rocshmem8constmemE"));
  ASSERT_EQ(sizeof(constmem_t), module_size);

  // Poison the module's copy so an uninitialized field cannot look valid
  // (PE 0 and zero-init would otherwise agree).
  std::vector<unsigned char> poison(sizeof(constmem_t), kPoison);
  ASSERT_EQ(hipSuccess,
            hipMemcpyHtoD(module_constmem, poison.data(), poison.size()));
  constmem_t before;
  ASSERT_EQ(hipSuccess,
            hipMemcpyDtoH(&before, module_constmem, sizeof(before)));
  ASSERT_EQ(0, std::memcmp(&before, poison.data(), sizeof(before)));

  ASSERT_EQ(0, rocshmem_hipmodule_init(module, nullptr));
  CHECK_HIP(hipDeviceSynchronize());

  const constmem_t library = read_library_constmem();

  constmem_t host_view;
  ASSERT_EQ(hipSuccess,
            hipMemcpyDtoH(&host_view, module_constmem, sizeof(host_view)));
  expect_same_constmem(host_view, library);
  EXPECT_EQ(host_view.my_pe, mpi_rank_);

  // Same check through a device-side read of the module's constmem.
  hipFunction_t read_fn = nullptr;
  ASSERT_EQ(hipSuccess, hipModuleGetFunction(&read_fn, module, "read_constmem"));
  constmem_t *d_out = nullptr;
  ASSERT_EQ(hipSuccess, hipMalloc(&d_out, sizeof(constmem_t)));
  void *args[] = {&d_out};
  ASSERT_EQ(hipSuccess,
            hipModuleLaunchKernel(read_fn, 1, 1, 1, 1, 1, 1, 0, nullptr, args,
                                  nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  constmem_t device_view;
  ASSERT_EQ(hipSuccess,
            hipMemcpy(&device_view, d_out, sizeof(device_view),
                      hipMemcpyDeviceToHost));
  expect_same_constmem(device_view, library);

  CHECK_HIP(hipFree(d_out));
  CHECK_HIP(hipModuleUnload(module));
}

}  // namespace rocshmem
