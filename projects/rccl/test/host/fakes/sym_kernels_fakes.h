/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Fakes for src/sym_kernels.cc.

#ifndef RCCL_TEST_HOST_SYM_KERNELS_FAKES_H_
#define RCCL_TEST_HOST_SYM_KERNELS_FAKES_H_

#include <cstddef>
#include <cstdint>
#include <functional>

#include "nccl.h"
#include "sym_kernels.h"  // ncclSymRegType_t

// Symmetric-registration query (sym_kernels.cc:762). Defaults to "neither side
// registered", but that is a CHOICE that steers production down one arm, so it
// is an explicit, counted, overridable seam rather than a fixed stub result.
extern ncclSymRegType_t g_symRegType;
extern ncclResult_t g_getSymRegTypeResult;
extern int g_getSymRegTypeCalls;  // no test currently reads this counter
extern std::function<ncclResult_t(struct ncclDevrWindow*, struct ncclDevrWindow*, ncclSymRegType_t*)>
    g_getSymRegType;

extern std::function<ncclResult_t(struct ncclComm*)> g_symkInitOnce;
extern std::function<bool(struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t)> g_symkAvailable;
extern std::function<bool(int)> g_symkKernelIdIsLL;
extern std::function<bool(int)> g_symkKernelIdIsTma;
extern std::function<ncclResult_t(struct ncclComm*)> g_symkFinalize;
// Whether the hierarchical kernels can run; defaults to false, so init skips its cross-rank sizing check.
extern std::function<bool(struct ncclComm*)> g_symkHierAvailable;
// Packages of the hierarchical kernels; defaults to 0, so the hierarchical symk window is off.
extern std::function<int(struct ncclComm*)> g_symkHierGroups;
// Whether those packages are hosts; defaults to false, so the partition-mode windows apply.
extern std::function<bool(struct ncclComm*)> g_symkHierByHost;
extern std::function<bool(struct ncclComm*, enum ncclSymkKernelId, size_t, int, struct ncclSymkHierTuning*)>
    g_symkHierLaunchTuning;
extern std::function<bool(struct ncclComm*)> g_symkAlltoAllLLForced;
// NCCL_SYM_HIER_CTAS as ncclSymkHierCtas() reads it; defaults to 0 (unset).
extern int g_symkHierCtas;

// The ncclSymk* index seams (kernel masks, ncclSymkGetKernelIndex, ncclSymkKernelIdToString,
// ncclSymkMakeDevWork) live in sym_kernels_index_fakes.h, not here. rccl-UnitTestsMicroSymKernelsIndex cannot link
// that file: the generated sym_kernels_host.cc already defines ncclSymkGetKernelIndex and the
// kernel-list tables. The rest are not generated, so a TU needing one defines it itself.

void ResetSymKernelsFakes();

#endif  // RCCL_TEST_HOST_SYM_KERNELS_FAKES_H_
