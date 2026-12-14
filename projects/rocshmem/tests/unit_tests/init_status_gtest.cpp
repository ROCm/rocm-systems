/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 *****************************************************************************/

/*
 * Lifecycle test for rocshmem_init_status().
 *
 * This test initializes and finalizes the whole library, so it must run in a
 * process of its own: re-initialization after rocshmem_finalize() is not
 * supported. It is excluded from the shared unit_tests run and registered as
 * init_status_tests (see CTestUnitTests.cmake and driver.sh).
 */

#include <hip/hip_runtime.h>
#include <mpi.h>

#include "gtest/gtest.h"
#include "rocshmem/rocshmem.hpp"

using namespace rocshmem;

// The status values are part of the public API (see rocshmem_common.hpp).
static_assert(ROCSHMEM_STATUS_NOT_INITIALIZED == 0, "public status value");
static_assert(ROCSHMEM_STATUS_IS_BOOTSTRAPPED == 1, "public status value");
static_assert(ROCSHMEM_STATUS_IS_INITIALIZED == 2, "public status value");
static_assert(ROCSHMEM_STATUS_LIMITED_MPG == 3, "public status value");
static_assert(ROCSHMEM_STATUS_FULL_MPG == 4, "public status value");

TEST(InitStatus, lifecycle_mpi_comm) {
  // Before any initialization the query is safe and reports not initialized.
  EXPECT_EQ(rocshmem_init_status(), ROCSHMEM_STATUS_NOT_INITIALIZED);

  // One GPU per node-local rank, selected before initialization.
  MPI_Comm node_comm;
  int local_rank = 0;
  int device_count = 0;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                      &node_comm);
  MPI_Comm_rank(node_comm, &local_rank);
  MPI_Comm_free(&node_comm);
  ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
  ASSERT_GT(device_count, 0);
  ASSERT_EQ(hipSetDevice(local_rank % device_count), hipSuccess);

  MPI_Comm comm;
  MPI_Comm_dup(MPI_COMM_WORLD, &comm);
  rocshmem_init_attr_t attr{};
  attr.mpi_comm = &comm;
  ASSERT_EQ(rocshmem_init_attr(ROCSHMEM_INIT_WITH_MPI_COMM, &attr), 0);

  // After init the library is bootstrapped or initialized: device
  // initialization may be deferred to the first collective.
  int status = rocshmem_init_status();
  EXPECT_TRUE(status == ROCSHMEM_STATUS_IS_BOOTSTRAPPED ||
              status == ROCSHMEM_STATUS_IS_INITIALIZED)
      << "status after init: " << status;

  // After a collective (rocshmem_malloc) it is initialized.
  void *buf = rocshmem_malloc(4096);
  EXPECT_NE(buf, nullptr);
  EXPECT_EQ(rocshmem_init_status(), ROCSHMEM_STATUS_IS_INITIALIZED);
  rocshmem_free(buf);

  rocshmem_finalize();

  // After finalize the state returns to not initialized (not bootstrapped:
  // rocshmem_finalize() also tears down the bootstrap).
  EXPECT_EQ(rocshmem_init_status(), ROCSHMEM_STATUS_NOT_INITIALIZED);

  MPI_Comm_free(&comm);
}
