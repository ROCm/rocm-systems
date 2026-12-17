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

#include "team.hpp"

#include "rocshmem/rocshmem.hpp"
#include "backend_bc.hpp"
#include "util.hpp"
#include "mpi_instance.hpp"

namespace rocshmem {

namespace host {
rocshmem_team_t ROCSHMEM_TEAM_WORLD  = nullptr;
rocshmem_team_t ROCSHMEM_TEAM_SHARED = nullptr;
}  // namespace host

ROTeam* get_internal_ro_team(rocshmem_team_t team) {
  return reinterpret_cast<ROTeam*>(team);
}

IPCTeam* get_internal_ipc_team(rocshmem_team_t team) {
  return reinterpret_cast<IPCTeam*>(team);
}

GDATeam* get_internal_gda_team(rocshmem_team_t team) {
  return reinterpret_cast<GDATeam*>(team);
}

__host__ Team::Team(Backend* handle, const TeamInfo& team_info_wrt_parent,
                    const TeamInfo& team_info_wrt_world, int _num_pes, int _my_pe,
                    MPI_Comm _mpi_comm)
    : world_size(handle->getNumPEs()),
      my_pe_in_world(handle->getMyPE()),
      num_pes(_num_pes),
      my_pe(_my_pe) {
  TeamInfo* block = nullptr;
  CHECK_HIP(hipMalloc(&block, 2 * sizeof(TeamInfo)));
  team_info_block_ = block;
  tinfo_wrt_parent = &team_info_block_[0];
  tinfo_wrt_world  = &team_info_block_[1];
  new (tinfo_wrt_parent) TeamInfo(team_info_wrt_parent);
  new (tinfo_wrt_world) TeamInfo(team_info_wrt_world);

  if (_mpi_comm != MPI_COMM_NULL) {
    mpilib_ftable_.Comm_dup(_mpi_comm, &mpi_comm);
  }
}

__host__ Team::~Team() {
  if (team_info_block_) {
    CHECK_HIP(hipFree(team_info_block_));
    team_info_block_ = nullptr;
    tinfo_wrt_parent = nullptr;
    tinfo_wrt_world  = nullptr;
  }
  if (mpi_comm != MPI_COMM_NULL) {
    mpilib_ftable_.Comm_free(&mpi_comm);
    mpi_comm = MPI_COMM_NULL;
  }
}

}  // namespace rocshmem
