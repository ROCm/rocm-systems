/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

// Validates that rocshmem_team_split_2d() frees the xaxis_team slot and
// resets both handles to ROCSHMEM_TEAM_INVALID when yaxis_team creation
// fails (OpenSHMEM 1.5 partial-failure semantics).
//
// Run with ROCSHMEM_MAX_NUM_TEAMS=1 and 2 MPI ranks.

#include "gtest/gtest.h"
#include <mpi.h>

#include "rocshmem/rocshmem.hpp"

namespace rocshmem {

TEST(TeamSplit2dTest, XaxisTeamIsInvalidAndSlotFreedOnYaxisFailure) {
  int mpi_size = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
  if (mpi_size < 2) {
    GTEST_SKIP() << "needs >= 2 MPI ranks";
  }

  rocshmem_init();

  // With ROCSHMEM_MAX_NUM_TEAMS=1, xaxis_team takes the slot and
  // yaxis_team creation fails. Per OpenSHMEM 1.5, both handles must
  // be ROCSHMEM_TEAM_INVALID and no slot may be leaked.
  rocshmem_team_t tx = ROCSHMEM_TEAM_INVALID;
  rocshmem_team_t ty = ROCSHMEM_TEAM_INVALID;
  int r = rocshmem_team_split_2d(ROCSHMEM_TEAM_WORLD, 2, nullptr, 0, &tx,
                                  nullptr, 0, &ty);

  if (r == 0) {
    // Enough team slots available — test does not apply; clean up and skip.
    if (tx != ROCSHMEM_TEAM_INVALID) rocshmem_team_destroy(tx);
    if (ty != ROCSHMEM_TEAM_INVALID) rocshmem_team_destroy(ty);
    rocshmem_finalize();
    GTEST_SKIP() << "split_2d succeeded (need ROCSHMEM_MAX_NUM_TEAMS=1 to exercise the failure path)";
  }

  // split_2d failed: both handles must be ROCSHMEM_TEAM_INVALID.
  EXPECT_EQ(tx, ROCSHMEM_TEAM_INVALID) << "xaxis_team must be INVALID on failure";
  EXPECT_EQ(ty, ROCSHMEM_TEAM_INVALID) << "yaxis_team must be INVALID on failure";

  // The team slot must have been freed: a fresh split_strided must succeed.
  rocshmem_team_t t = ROCSHMEM_TEAM_INVALID;
  int r2 = rocshmem_team_split_strided(ROCSHMEM_TEAM_WORLD, 0, 1, mpi_size,
                                        nullptr, 0, &t);
  EXPECT_EQ(r2, 0) << "slot was leaked: split_strided failed with " << r2;
  if (t != ROCSHMEM_TEAM_INVALID) rocshmem_team_destroy(t);

  rocshmem_finalize();
}

}  // namespace rocshmem
