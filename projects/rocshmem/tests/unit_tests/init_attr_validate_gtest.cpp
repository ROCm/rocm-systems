/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 *****************************************************************************/

/*
 * Argument-validation tests for rocshmem_init_attr and
 * rocshmem_set_attr_uniqueid_args (ROCM-37623).
 *
 * These tests only exercise the validation layer; they do not initialize
 * rocSHMEM and do not require MPI to be active.
 */

#include <mpi.h>

#include "gtest/gtest.h"
#include "rocshmem/rocshmem.hpp"

using namespace rocshmem;

// rocshmem_init_attr: null attr pointer must return ROCSHMEM_ERROR.
TEST(InitAttrValidate, null_attr_returns_error) {
  EXPECT_NE(rocshmem_init_attr(ROCSHMEM_INIT_WITH_MPI_COMM, nullptr), ROCSHMEM_SUCCESS);
}

// rocshmem_init_attr: unrecognized flags must return ROCSHMEM_ERROR.
TEST(InitAttrValidate, invalid_flags_returns_error) {
  rocshmem_init_attr_t attr{};
  EXPECT_NE(rocshmem_init_attr(0xDEAD, &attr), ROCSHMEM_SUCCESS);
}

// rocshmem_init_attr: null mpi_comm void* must return ROCSHMEM_ERROR, not crash.
// Covers OpenMPI-style usage where MPI_Comm is a pointer and nullptr is natural
// for "no communicator" (ROCM-37623 bug 1 — SIGSEGV on null dereference).
TEST(InitAttrValidate, mpi_comm_null_ptr_returns_error) {
  rocshmem_init_attr_t attr{};
  attr.mpi_comm = nullptr;
  EXPECT_NE(rocshmem_init_attr(ROCSHMEM_INIT_WITH_MPI_COMM, &attr), ROCSHMEM_SUCCESS);
}

// rocshmem_init_attr: MPI_COMM_NULL communicator value must return ROCSHMEM_ERROR.
// Covers MPICH-style usage where MPI_Comm is an integer: the void* is non-null
// but points to MPI_COMM_NULL (ROCM-37623 bug 1 — portability).
TEST(InitAttrValidate, mpi_comm_null_value_returns_error) {
  MPI_Comm null_comm    = MPI_COMM_NULL;
  rocshmem_init_attr_t attr{};
  attr.mpi_comm = &null_comm;
  EXPECT_NE(rocshmem_init_attr(ROCSHMEM_INIT_WITH_MPI_COMM, &attr), ROCSHMEM_SUCCESS);
}

// rocshmem_set_attr_uniqueid_args: null uid pointer must return ROCSHMEM_ERROR.
TEST(InitAttrValidate, set_attr_null_uid_returns_error) {
  rocshmem_init_attr_t attr{};
  EXPECT_NE(rocshmem_set_attr_uniqueid_args(0, 1, nullptr, &attr), ROCSHMEM_SUCCESS);
}

// rocshmem_set_attr_uniqueid_args: null attr pointer must return ROCSHMEM_ERROR.
TEST(InitAttrValidate, set_attr_null_attr_returns_error) {
  rocshmem_uniqueid_t uid{};
  EXPECT_NE(rocshmem_set_attr_uniqueid_args(0, 1, &uid, nullptr), ROCSHMEM_SUCCESS);
}

// rocshmem_set_attr_uniqueid_args: negative rank must return ROCSHMEM_ERROR
// (ROCM-37623 bug 2 — was silently stored, causing SIGABRT in init_attr).
TEST(InitAttrValidate, set_attr_negative_rank_returns_error) {
  rocshmem_uniqueid_t uid{};
  rocshmem_get_uniqueid(&uid);
  rocshmem_init_attr_t attr{};
  EXPECT_NE(rocshmem_set_attr_uniqueid_args(-1, 2, &uid, &attr), ROCSHMEM_SUCCESS);
}

// rocshmem_set_attr_uniqueid_args: nranks <= 0 must return ROCSHMEM_ERROR.
TEST(InitAttrValidate, set_attr_zero_nranks_returns_error) {
  rocshmem_uniqueid_t uid{};
  rocshmem_get_uniqueid(&uid);
  rocshmem_init_attr_t attr{};
  EXPECT_NE(rocshmem_set_attr_uniqueid_args(0, 0, &uid, &attr), ROCSHMEM_SUCCESS);
}

// rocshmem_set_attr_uniqueid_args: rank >= nranks must return ROCSHMEM_ERROR.
TEST(InitAttrValidate, set_attr_rank_ge_nranks_returns_error) {
  rocshmem_uniqueid_t uid{};
  rocshmem_get_uniqueid(&uid);
  rocshmem_init_attr_t attr{};
  EXPECT_NE(rocshmem_set_attr_uniqueid_args(2, 2, &uid, &attr), ROCSHMEM_SUCCESS);
}

// rocshmem_set_attr_uniqueid_args: valid args must return ROCSHMEM_SUCCESS.
TEST(InitAttrValidate, set_attr_valid_args_succeeds) {
  rocshmem_uniqueid_t uid{};
  rocshmem_get_uniqueid(&uid);
  rocshmem_init_attr_t attr{};
  EXPECT_EQ(rocshmem_set_attr_uniqueid_args(0, 1, &uid, &attr), ROCSHMEM_SUCCESS);
}

// Direct-initializer tests: call rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID)
// with a manually populated attr (bypassing the setter) to verify that
// rocshmem_init_attr's own validation catches invalid rank/nranks in Release
// builds where the original asserts were compiled out (ROCM-37623 bug 3).

TEST(InitAttrValidate, init_attr_uniqueid_zero_nranks_returns_error) {
  rocshmem_init_attr_t attr{};
  attr.nranks = 0;
  attr.rank   = 0;
  EXPECT_NE(rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, &attr), ROCSHMEM_SUCCESS);
}

TEST(InitAttrValidate, init_attr_uniqueid_negative_rank_returns_error) {
  rocshmem_init_attr_t attr{};
  attr.nranks = 2;
  attr.rank   = -1;
  EXPECT_NE(rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, &attr), ROCSHMEM_SUCCESS);
}

TEST(InitAttrValidate, init_attr_uniqueid_rank_ge_nranks_returns_error) {
  rocshmem_init_attr_t attr{};
  attr.nranks = 2;
  attr.rank   = 2;
  EXPECT_NE(rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, &attr), ROCSHMEM_SUCCESS);
}
