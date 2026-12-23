/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Seams shared by the DDA collective launcher tests. Include before the launcher: it renames
// hipExtLaunchKernelGGL so each launch is recorded, with its typed arguments, instead of started.

#ifndef RCCL_TEST_HOST_ALGORITHMS_DDA_DDACOLLSEAMS_H_
#define RCCL_TEST_HOST_ALGORITHMS_DDA_DDACOLLSEAMS_H_

#include <any>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <vector>

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include "comm.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"  // g_loadParam, used by param_redirect.h
#include "rccl_arch_thresholds.h"

struct DdaLaunch {
  const void* kernel;
  dim3 grid;
  dim3 block;
  uint32_t sharedMemBytes;
  hipStream_t stream;
  hipEvent_t startEvent;
  hipEvent_t stopEvent;
  uint32_t flags;
  std::vector<std::any> args;
  // Throws std::bad_any_cast when the launcher passed a different type.
  template <typename T>
  T Arg(size_t i) const {
    return std::any_cast<T>(args.at(i));
  }
};

extern std::vector<DdaLaunch> g_ddaLaunches;

template <typename F, typename... Args>
void RecordDdaLaunch(F kernel, const dim3& grid, const dim3& block, uint32_t sharedMemBytes, hipStream_t stream,
                     hipEvent_t startEvent, hipEvent_t stopEvent, uint32_t flags, Args... args) {
  g_ddaLaunches.push_back({reinterpret_cast<const void*>(kernel), grid, block, sharedMemBytes, stream, startEvent,
                           stopEvent, flags, {std::any(args)...}});
}

#define hipExtLaunchKernelGGL RecordDdaLaunch

// One hipMemcpyAsync, with how many launches had been recorded before it.
struct DdaCopy {
  void* dst;
  const void* src;
  size_t bytes;
  hipMemcpyKind kind;
  hipStream_t stream;
  size_t launchesBefore;
};

inline void RecordDdaCopies(std::vector<DdaCopy>* copies) {
  g_hipMemcpyAsync = [copies](void* dst, const void* src, size_t bytes, hipMemcpyKind kind, hipStream_t stream) {
    copies->push_back({dst, src, bytes, kind, stream, g_ddaLaunches.size()});
    return hipSuccess;
  };
}

template <typename K>
const void* KernelPtr(K kernel) {
  return reinterpret_cast<const void*>(kernel);
}

// One per State type, never destroyed: the destructor would pull in barrier resource teardown this binary does
// not link. The barrier bytes are filled so a launch can be checked to carry this exact barrier.
template <typename State>
State* SharedBarrierState(unsigned char fill) {
  static State* const state = new State();
  std::memset(static_cast<void*>(&state->barrierHost), fill, sizeof(state->barrierHost));
  return state;
}

// A never-destroyed banked IPC barrier state, filled like SharedBarrierState. The bank table pointer is only compared.
template <typename State>
State* BankedBarrierState(size_t stagingBankBytes, void* stagingBankPeerPtrsDev) {
  static State* const state = new State();
  std::memset(static_cast<void*>(&state->barrierHost), 0x5b, sizeof(state->barrierHost));
  state->stagingBankBytes = stagingBankBytes;
  state->stagingBankPeerPtrsDev = stagingBankPeerPtrsDev;
  return state;
}

template <typename Barrier>
bool SameBarrier(const Barrier& a, const Barrier& b) {
  return std::memcmp(&a, &b, sizeof(Barrier)) == 0;
}

// rccl_wrap.cc DDA thresholds and datatype gate; defaults match rccl_wrap.cc with no arch table and no env.
extern std::function<size_t(const ncclComm*, ncclFunc_t)> g_rcclDdaLLThreshold;
extern std::function<size_t(const ncclComm*, ncclFunc_t)> g_rcclDdaLL128Threshold;
extern std::function<size_t(const ncclComm*)> g_rcclDdaLLTwoShotThreshold;
extern std::function<size_t(const ncclComm*)> g_rcclDdaLLOneShotThreshold;
extern std::function<size_t(const ncclComm*)> g_rcclDdaLL128TwoShotThreshold;
extern std::function<size_t(const ncclComm*)> g_rcclDdaLL128OneShotThreshold;
extern std::function<int(const ncclComm*)> g_rcclDdaFabricVmmBlocks;
extern std::function<int(const ncclComm*, size_t)> g_rcclDdaFabricAgLL128Threads;
extern std::function<int(const ncclComm*, size_t)> g_rcclDdaFabricAgLL128Blocks;
extern std::function<int(const ncclComm*)> g_rcclDdaFabricNarrowThreads;
extern std::function<int(const ncclComm*, size_t)> g_rcclDdaFabricA2aLL128Threads;
extern std::function<int(const ncclComm*, size_t)> g_rcclDdaFabricA2aLL128Blocks;
extern std::function<int(const ncclComm*)> g_rcclDdaFabricBcLL128Threads;
extern std::function<int(const ncclComm*)> g_rcclDdaFabricRsLL128Threads;
extern std::function<size_t(const ncclComm*)> g_rcclDdaFabricRsLL128PeerMaxBytes;
extern std::function<const struct rcclArchThresholds*(const ncclComm*)> g_rcclDdaFabricRsLL128ShapeTable;
extern std::function<size_t(const ncclComm*)> g_rcclDdaIpcArTreeKernelCopyMaxBytes;
extern std::function<size_t(const ncclComm*)> g_rcclDdaIpcArPushMinBytes;
// The DDA IPC Simple launch rules; the default, null, keeps every IPC kernel on its default grid.
extern std::function<const struct rcclArchThresholds*(const ncclComm*)> g_rcclDdaIpcGeomTable;
extern std::function<bool(const ncclComm*, ncclDataType_t)> g_rcclDdaDatatypeSupported;

void ResetDdaCollSeams();

// A table holding only func's ddaIpcGeom rules, for g_rcclDdaIpcGeomTable; every other entry is zero.
inline rcclArchThresholds IpcGeomTable(ncclFunc_t func, std::initializer_list<rcclDdaIpcGeomRule> rules) {
  rcclArchThresholds table{};
  size_t i = 0;
  for (const rcclDdaIpcGeomRule& rule : rules) {
    table.ddaIpcGeom[func][i++] = rule;
  }
  return table;
}

#endif  // RCCL_TEST_HOST_ALGORITHMS_DDA_DDACOLLSEAMS_H_
