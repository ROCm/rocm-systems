/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Fail-loud stub floor for src/misc/strongstream.cc (CUDA-graph capture and
// strong-stream ordering), shared by the host-only microtest binaries.
//
// ncclStrongStreamAcquire / ncclStrongStreamRelease stay in nccl_fakes.cc: they
// are controllable seams carrying ASSERT_HOOK_MATCHES_PROD drift assertions, and
// moving those is a larger change than this one. Everything else this TU owns is
// here, so the subsystem now lives in two files rather than four.

#include "strongstream_stubs.h"

#include "fail_loud.h"
#include "nccl.h"
#include "signature-drift.h"
#include "strongstream.h"

ASSERT_HOOK_MATCHES_PROD(g_cudaGetCapturingGraph, ncclCudaGetCapturingGraph);
ASSERT_HOOK_MATCHES_PROD(g_ncclStreamAdvanceToEvent, ncclStreamAdvanceToEvent);
ASSERT_HOOK_MATCHES_PROD(g_ncclStreamAdvanceToStream, ncclStreamAdvanceToStream);
ASSERT_HOOK_MATCHES_PROD(g_ncclStrongStreamAcquiredWorkStream, ncclStrongStreamAcquiredWorkStream);
ASSERT_HOOK_MATCHES_PROD(g_ncclCudaGraphRecordEvent, ncclCudaGraphRecordEvent);
ASSERT_HOOK_MATCHES_PROD(g_ncclCudaGraphWaitEvent, ncclCudaGraphWaitEvent);
ASSERT_HOOK_MATCHES_PROD(g_cudaGraphAddDestructor, ncclCudaGraphAddDestructor);
#undef ASSERT_HOOK_MATCHES_PROD

struct ncclCudaContext;

static ncclResult_t DefaultCudaGetCapturingGraph(struct ncclCudaGraph* graph, hipStream_t, int graphUsageMode) {
  if (graph) *graph = ncclCudaGraphNone(graphUsageMode);
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclCudaGraph*, hipStream_t, int)> g_cudaGetCapturingGraph =
    DefaultCudaGetCapturingGraph;
ncclResult_t ncclCudaGetCapturingGraph(struct ncclCudaGraph* graph, hipStream_t stream, int graphUsageMode) {
  return g_cudaGetCapturingGraph(graph, stream, graphUsageMode);
}
static ncclResult_t DefaultCudaGraphAddDestructor(struct ncclCudaGraph, hipHostFn_t, void*) {
  FailLoudUnfaked("strongstream_stubs", "ncclCudaGraphAddDestructor");
}
std::function<ncclResult_t(struct ncclCudaGraph, hipHostFn_t, void*)> g_cudaGraphAddDestructor =
    DefaultCudaGraphAddDestructor;
ncclResult_t ncclCudaGraphAddDestructor(struct ncclCudaGraph graph, hipHostFn_t fn, void* arg) {
  return g_cudaGraphAddDestructor(graph, fn, arg);
}
static ncclResult_t DefaultStreamAdvanceToEvent(struct ncclCudaGraph, hipStream_t, hipEvent_t) {
  FailLoudUnfaked("strongstream_stubs", "ncclStreamAdvanceToEvent");
}
std::function<ncclResult_t(struct ncclCudaGraph, hipStream_t, hipEvent_t)> g_ncclStreamAdvanceToEvent =
    DefaultStreamAdvanceToEvent;
ncclResult_t ncclStreamAdvanceToEvent(struct ncclCudaGraph graph, hipStream_t stream, hipEvent_t event) {
  return g_ncclStreamAdvanceToEvent(graph, stream, event);
}
static ncclResult_t DefaultCudaGraphRecordEvent(struct ncclCudaGraph, hipEvent_t, hipStream_t) {
  FailLoudUnfaked("strongstream_stubs", "ncclCudaGraphRecordEvent");
}
std::function<ncclResult_t(struct ncclCudaGraph, hipEvent_t, hipStream_t)> g_ncclCudaGraphRecordEvent =
    DefaultCudaGraphRecordEvent;
ncclResult_t ncclCudaGraphRecordEvent(struct ncclCudaGraph graph, hipEvent_t event, hipStream_t stream) {
  return g_ncclCudaGraphRecordEvent(graph, event, stream);
}
static ncclResult_t DefaultCudaGraphWaitEvent(struct ncclCudaGraph, hipEvent_t, hipStream_t) {
  FailLoudUnfaked("strongstream_stubs", "ncclCudaGraphWaitEvent");
}
std::function<ncclResult_t(struct ncclCudaGraph, hipEvent_t, hipStream_t)> g_ncclCudaGraphWaitEvent =
    DefaultCudaGraphWaitEvent;
ncclResult_t ncclCudaGraphWaitEvent(struct ncclCudaGraph graph, hipEvent_t event, hipStream_t stream) {
  return g_ncclCudaGraphWaitEvent(graph, event, stream);
}
static ncclResult_t DefaultStrongStreamAcquiredWorkStream(struct ncclCudaGraph, struct ncclStrongStream*, bool,
                                                          hipStream_t*) {
  FailLoudUnfaked("strongstream_stubs", "ncclStrongStreamAcquiredWorkStream");
}
std::function<ncclResult_t(struct ncclCudaGraph, struct ncclStrongStream*, bool, hipStream_t*)>
    g_ncclStrongStreamAcquiredWorkStream = DefaultStrongStreamAcquiredWorkStream;
ncclResult_t ncclStrongStreamAcquiredWorkStream(struct ncclCudaGraph graph, struct ncclStrongStream* ss,
                                                bool concurrent, hipStream_t* workStream) {
  return g_ncclStrongStreamAcquiredWorkStream(graph, ss, concurrent, workStream);
}
static ncclResult_t DefaultStreamAdvanceToStream(hipStream_t, hipStream_t) {
  FailLoudUnfaked("strongstream_stubs", "ncclStreamAdvanceToStream");
}
std::function<ncclResult_t(hipStream_t, hipStream_t)> g_ncclStreamAdvanceToStream = DefaultStreamAdvanceToStream;
ncclResult_t ncclStreamAdvanceToStream(hipStream_t s, hipStream_t source) {
  return g_ncclStreamAdvanceToStream(s, source);
}
// Benign teardown: commFree reaches this on a happy-path destroy.
ncclResult_t ncclStrongStreamDestruct(struct ncclStrongStream*) { return ncclSuccess; }

ncclResult_t g_ncclStrongStreamResult = ncclSuccess;
ncclResult_t ncclStrongStreamConstruct(struct ncclStrongStream*) { return g_ncclStrongStreamResult; }
ncclResult_t ncclStrongStreamSynchronize(struct ncclStrongStream*) { return g_ncclStrongStreamResult; }

// Controllable (was fail-loud in nccl_stubs.cc).
ncclResult_t g_ncclCudaContextTrackResult = ncclSuccess;
int g_ncclCudaContextTrackCalls = 0;
ncclResult_t ncclCudaContextTrack(struct ncclCudaContext** out, int, uint64_t) {
  g_ncclCudaContextTrackCalls++;
  if (out) *out = nullptr;
  return g_ncclCudaContextTrackResult;
}

void ResetStrongStreamStubs() {
  g_cudaGetCapturingGraph = DefaultCudaGetCapturingGraph;
  g_ncclStreamAdvanceToEvent = DefaultStreamAdvanceToEvent;
  g_ncclStreamAdvanceToStream = DefaultStreamAdvanceToStream;
  g_ncclStrongStreamAcquiredWorkStream = DefaultStrongStreamAcquiredWorkStream;
  g_ncclCudaGraphRecordEvent = DefaultCudaGraphRecordEvent;
  g_ncclCudaGraphWaitEvent = DefaultCudaGraphWaitEvent;
  g_cudaGraphAddDestructor = DefaultCudaGraphAddDestructor;
  g_ncclStrongStreamResult = ncclSuccess;
  g_ncclCudaContextTrackResult = ncclSuccess;
  g_ncclCudaContextTrackCalls = 0;
}
