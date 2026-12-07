/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Controllable stand-in for ncclDdaNranksRelaxEnabled() (RCCL_DDA_NRANKS_RELAX),
// whose real body lives in ipc_init.cu. The participant-count rule itself,
// ncclDdaIpcNranksSupported(), is inline in ipc_init.h, so these binaries run the
// real rule and fake only the knob.

#include "dda_ipc_nranks_fakes.h"

#include "algorithms/dda/ipc/ipc_init.h"

bool g_ddaIpcNranksRelaxed = false;

bool ncclDdaNranksRelaxEnabled() { return g_ddaIpcNranksRelaxed; }
