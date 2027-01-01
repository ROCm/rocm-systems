/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

// Standalone entry point for rocshmem_bitcode_tests.
// Provides an isolated correctness gate for the JIT bitcode workflow
// (hipModuleLoadData + rocshmem_hipmodule_init) separate from the main
// rocshmem_functional_tests executable.
//
// Supports two MPI-free init modes:
//   ROCSHMEM_SLR_NP=N:    rocshmem_init_attr() via SLR (Simple Local Runtime)
//   ROCSHMEM_TEST_UUID=1: rocshmem_init_attr() via PMIx + TcpBootstrap
// Falls back to rocshmem_init() (MPI) when neither is set.

#include "device_bitcode_tester.hpp"
#include "slr.hpp"
#include "tester_arguments.hpp"
#include <rocshmem/rocshmem.hpp>

#include <cstdlib>
#include <cstring>
#include <iostream>

#ifdef HAVE_PMIX
#include <pmix.h>
static pmix_proc_t pmix_myproc;
static pmix_proc_t pmix_proc;

static void init_pmix(int* rank, int* nranks) {
  pmix_status_t rc;
  pmix_value_t* val;
  if (PMIX_SUCCESS != (rc = PMIx_Init(&pmix_myproc, NULL, 0))) {
    std::cerr << "PMIx_Init failed: " << rc << std::endl;
    abort();
  }
  PMIX_PROC_CONSTRUCT(&pmix_proc);
  PMIX_LOAD_PROCID(&pmix_proc, pmix_myproc.nspace, PMIX_RANK_WILDCARD);
  if (PMIX_SUCCESS != (rc = PMIx_Get(&pmix_proc, PMIX_JOB_SIZE, NULL, 0, &val))) {
    std::cerr << "PMIx_Get job size failed: " << rc << std::endl;
    abort();
  }
  *nranks = val->data.uint32;
  *rank   = pmix_myproc.rank;
  PMIX_VALUE_RELEASE(val);
}

static void pmix_bcast(void* buf, size_t nbytes, char* key, int root) {
  pmix_status_t rc;
  pmix_value_t value;
  pmix_value_t* val;
  pmix_info_t* info;
  bool flag;
  if (static_cast<int>(pmix_myproc.rank) == root) {
    value.type          = PMIX_BYTE_OBJECT;
    value.data.bo.bytes = static_cast<char*>(buf);
    value.data.bo.size  = nbytes;
    if (PMIX_SUCCESS != (rc = PMIx_Put(PMIX_GLOBAL, key, &value))) {
      std::cerr << "PMIx_Put failed: " << rc << std::endl;
      abort();
    }
    if (PMIX_SUCCESS != (rc = PMIx_Commit())) {
      std::cerr << "PMIx_Commit failed: " << rc << std::endl;
      abort();
    }
  }
  PMIX_INFO_CREATE(info, 1);
  flag = true;
  PMIX_INFO_LOAD(info, PMIX_COLLECT_DATA, &flag, PMIX_BOOL);
  if (PMIX_SUCCESS != (rc = PMIx_Fence(&pmix_proc, 1, info, 1))) {
    std::cerr << "PMIx_Fence failed: " << rc << std::endl;
    abort();
  }
  PMIX_INFO_FREE(info, 1);
  pmix_proc.rank = 0;
  if (PMIX_SUCCESS != (rc = PMIx_Get(&pmix_proc, key, NULL, 0, &val))) {
    std::cerr << "PMIx_Get bcast failed: " << rc << std::endl;
    abort();
  }
  if (static_cast<int>(pmix_myproc.rank) != root) {
    memcpy(buf, val->data.bo.bytes, val->data.bo.size);
  }
  PMIX_VALUE_RELEASE(val);
}
#endif  // HAVE_PMIX

using namespace rocshmem;

static void rocshmem_init_with_uuid() {
#ifdef HAVE_PMIX
  int rank, nranks;
  rocshmem_uniqueid_t uid;
  rocshmem_init_attr_t attr;

  init_pmix(&rank, &nranks);
  if (rank == 0) {
    if (rocshmem_get_uniqueid(&uid) != ROCSHMEM_SUCCESS) {
      std::cerr << rank << ": rocshmem_get_uniqueid failed\n";
      abort();
    }
  }
  char key[] = "rocshmem-bitcode-uuid";
  pmix_bcast(&uid, sizeof(rocshmem_uniqueid_t), key, 0);
  PMIx_Finalize(NULL, 0);

  if (rocshmem_set_attr_uniqueid_args(rank, nranks, &uid, &attr) != ROCSHMEM_SUCCESS) {
    std::cerr << rank << ": rocshmem_set_attr_uniqueid_args failed\n";
    abort();
  }
  if (rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, &attr) != ROCSHMEM_SUCCESS) {
    std::cerr << rank << ": rocshmem_init_attr failed\n";
    abort();
  }
#else
  std::cerr << "ROCSHMEM_TEST_UUID=1 requires PMIx support (not compiled in)\n";
  std::exit(1);
#endif
}

int main(int argc, char* argv[]) {
  TesterArguments args(argc, argv);

  char* slr_np          = getenv("ROCSHMEM_SLR_NP");
  char* ompi_local_rank = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
  bool using_slr        = (slr_np != nullptr);

  if (using_slr) {
    // SLR forks before HIP is initialized; HIP contexts are not fork-safe.
    int ret = SLR::SLR_Init();
    if (ret != SLR::SLR_SUCCESS) {
      std::cerr << "SLR_Init failed: " << ret << "\n";
      abort();
    }
    int rank = 0;
    SLR::SLR_Myrank(&rank);
    int num_devices = 0;
    CHECK_HIP(hipGetDeviceCount(&num_devices));
    if (rank >= num_devices) {
      std::cerr << "Error: rank " << rank << " exceeds available GPUs (" << num_devices << ")\n";
      abort();
    }
    CHECK_HIP(hipSetDevice(rank));
  } else if (ompi_local_rank != nullptr) {
    int num_devices = 0;
    CHECK_HIP(hipGetDeviceCount(&num_devices));
    int device_id = atoi(ompi_local_rank);
    if (device_id >= num_devices) {
      std::cerr << "Error: OMPI_COMM_WORLD_LOCAL_RANK=" << device_id << " exceeds available GPUs ("
                << num_devices << ")\n";
      return 1;
    }
    CHECK_HIP(hipSetDevice(device_id));
  }

  if (using_slr) {
    int rank = 0, nranks = 1;
    SLR::SLR_Myrank(&rank);
    SLR::SLR_Numprocs(&nranks);

    rocshmem_uniqueid_t uid{};
    if (rank == 0) {
      if (rocshmem_get_uniqueid(&uid) != ROCSHMEM_SUCCESS) {
        std::cerr << rank << ": rocshmem_get_uniqueid failed\n";
        abort();
      }
    }
    if (SLR::SLR_Broadcast(&uid, sizeof(uid)) != SLR::SLR_SUCCESS) {
      std::cerr << rank << ": SLR_Broadcast failed\n";
      abort();
    }

    rocshmem_init_attr_t attr{};
    if (rocshmem_set_attr_uniqueid_args(rank, nranks, &uid, &attr) != ROCSHMEM_SUCCESS) {
      std::cerr << rank << ": rocshmem_set_attr_uniqueid_args failed\n";
      abort();
    }
    if (rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, &attr) != ROCSHMEM_SUCCESS) {
      std::cerr << rank << ": rocshmem_init_attr failed\n";
      abort();
    }
  } else {
    char* test_uuid = getenv("ROCSHMEM_TEST_UUID");
    if (test_uuid != nullptr && atoi(test_uuid)) {
      rocshmem_init_with_uuid();
    } else {
      rocshmem_init();
    }
  }

  args.get_arguments();

  if (args.algorithm_set && args.algorithm != DeviceBitcodeTestType) {
    std::cerr << "rocshmem_bitcode_tests only runs the device_bitcode test "
                 "(-a device_bitcode or -a 93); use rocshmem_functional_tests "
                 "for other test types\n";
    rocshmem_finalize();
    return 1;
  }

  DeviceBitcodeTester tester(args);
  tester.execute();

  rocshmem_finalize();
  if (using_slr)
    SLR::SLR_Finalize();
  return 0;
}
