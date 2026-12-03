/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Test profiler plugin; two file copies keep independent masks, contexts and event handles.

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "err.h"
#include "profiler.h"

namespace {

std::atomic<int> gMask{0};
std::atomic<int> gInitCount{0};
std::atomic<uint64_t> gSeenTypes{0};
std::atomic<int> gWrongHandles{0};
std::mutex gMutex;
std::unordered_set<int*> gContexts;
std::unordered_map<uint64_t*, uint64_t> gEvents;

ncclResult_t multiInit(void** context, uint64_t, int* eActivationMask, const char*, int, int, int rank,
                       ncclDebugLogger_t) {
  std::lock_guard<std::mutex> lock(gMutex);
  auto* rankContext = new int(rank);
  gContexts.insert(rankContext);
  *context = rankContext;
  *eActivationMask = gMask.load();
  ++gInitCount;
  return ncclSuccess;
}

ncclResult_t multiStartEvent(void* context, void** eHandle, ncclProfilerEventDescr_v7_t* eDescr) {
  std::lock_guard<std::mutex> lock(gMutex);
  auto* rankContext = static_cast<int*>(context);
  if (gContexts.count(rankContext) == 0 || *rankContext != eDescr->rank) ++gWrongHandles;
  if (eDescr->type == ncclProfileCollApi) {
    const auto parent = gEvents.find(static_cast<uint64_t*>(eDescr->parentObj));
    if (parent == gEvents.end() || parent->second != ncclProfileGroupApi) ++gWrongHandles;
  }
  gSeenTypes |= eDescr->type;
  auto* event = new uint64_t(eDescr->type);
  gEvents.emplace(event, eDescr->type);
  *eHandle = event;
  return ncclSuccess;
}

ncclResult_t multiStopEvent(void* eHandle) {
  std::lock_guard<std::mutex> lock(gMutex);
  auto* event = static_cast<uint64_t*>(eHandle);
  if (gEvents.erase(event) == 0) ++gWrongHandles;
  else delete event;
  return ncclSuccess;
}

ncclResult_t multiRecordEventState(void* eHandle, ncclProfilerEventState_v7_t, ncclProfilerEventStateArgs_v7_t*) {
  std::lock_guard<std::mutex> lock(gMutex);
  if (gEvents.count(static_cast<uint64_t*>(eHandle)) == 0) ++gWrongHandles;
  return ncclSuccess;
}

ncclResult_t multiFinalize(void* context) {
  std::lock_guard<std::mutex> lock(gMutex);
  auto* rankContext = static_cast<int*>(context);
  if (gContexts.erase(rankContext) == 0) ++gWrongHandles;
  else delete rankContext;
  return ncclSuccess;
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) ncclProfiler_v7_t ncclProfiler_v7 = {
  "MultiPluginRecorder", multiInit, multiStartEvent, multiStopEvent, multiRecordEventState, multiFinalize,
};

__attribute__((visibility("default"))) void rcclMultiProfSetMask(int mask) { gMask = mask; }
__attribute__((visibility("default"))) int rcclMultiProfInitCount(void) { return gInitCount.load(); }
__attribute__((visibility("default"))) uint64_t rcclMultiProfSeenTypes(void) { return gSeenTypes.load(); }
__attribute__((visibility("default"))) int rcclMultiProfWrongHandles(void) { return gWrongHandles.load(); }

}  // extern "C"
