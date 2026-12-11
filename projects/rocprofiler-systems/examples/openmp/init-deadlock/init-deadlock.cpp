// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Regression test for the OpenMP init-lock self-deadlock.
//
// A DT_INIT_ARRAY constructor calls omp_get_num_places() (an OpenMP runtime
// function) before main().  When LD_PRELOAD=librocprof-sys-dl.so this triggers
// the OpenMP runtime to initialize and call ompt_start_tool() with the OpenMP
// init lock held.  The fix ensures that the LD_PRELOAD shim and
// the rocprofiler-sdk integration do not call back into the OpenMP runtime
// (e.g. via omp_get_max_threads() in timemory settings init) while that lock
// is held, preventing a single-thread self-deadlock.
//
// This program should complete in well under the ctest timeout (30 s) when
// run via "rocprof-sys-run" or "rocprof-sys-sample" (LD_PRELOAD mode).

#include <cstdio>
#include <omp.h>  // NOLINT(clang-diagnostic-error)

// ----- DT_INIT_ARRAY constructor -------------------------------------------
// Called before main() while the C/C++ runtime is still setting up.
// If the OpenMP runtime has not yet been initialized by this point, calling
// omp_get_num_places() triggers its initialization, which invokes
// ompt_start_tool() with the OpenMP init lock held on this thread.
namespace
{
int g_num_places = omp_get_num_places();
}  // namespace
// ---------------------------------------------------------------------------

int
main()
{
    std::printf("[openmp-init-deadlock] omp_get_num_places()=%d (DT_INIT result)\n",
                g_num_places);

    int max_threads = 0;
#pragma omp parallel
    {
#pragma omp single
        max_threads = omp_get_num_threads();
    }
    std::printf("[openmp-init-deadlock] omp_get_num_threads()=%d\n", max_threads);
    return 0;
}
