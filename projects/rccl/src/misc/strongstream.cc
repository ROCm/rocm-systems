/*************************************************************************
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "strongstream.h"
#include "rocmwrap.h"
#include "checks.h"
#include "param.h"
#include <mutex>
#include <memory>

#if CUDART_VERSION >= 13000
#define cudaStreamGetCaptureInfo_v3 cudaStreamGetCaptureInfo
#define cudaGraphAddDependencies_v2 cudaGraphAddDependencies
#define cudaStreamUpdateCaptureDependencies_v2 cudaStreamUpdateCaptureDependencies
#endif

// Tracks the captured work a given graph captured identified by its graph id.
struct ncclStrongStreamCapture {
  struct ncclStrongStreamCapture* next;
  cudaGraph_t graph;
  unsigned long long graphId;
  cudaStream_t captureStream;
  void* acquiredBy;
};

////////////////////////////////////////////////////////////////////////////////

static ncclCudaContext* cxtListHead = nullptr;
static std::mutex cxtListMutex;

static int launchOrderImplicitEffective(int launchOrderImplicit) {
  return launchOrderImplicit == 1 ? 1 : 0;
}

ncclResult_t ncclCudaContextTrack(struct ncclCudaContext** out, int launchOrderImplicit, uint64_t commHash) {
  ncclResult_t result = ncclSuccess;
  int hcontext;
  CUCHECK(hipGetDevice(&hcontext));
  int launchOrderImplicitEnabled = launchOrderImplicitEffective(launchOrderImplicit);

  std::lock_guard<std::mutex> lock(cxtListMutex);
  struct ncclCudaContext* p = cxtListHead;
  while (1) {
    if (p == nullptr) {
      p = new ncclCudaContext{};
      p->refCount = 1;
      p->hcontext = hcontext;
      p->launchOrderImplicitEverEnabled = launchOrderImplicitEnabled;
      p->launchOrderImplicitEverDisabled = !launchOrderImplicitEnabled;
      p->next = cxtListHead;
      cxtListHead = p;
      NCCLCHECKGOTO(ncclStrongStreamConstruct(&p->launchOrder), result, leave);
      break;
    }
    if (p->hcontext == hcontext) {
      if (launchOrderImplicitEnabled ? p->launchOrderImplicitEverDisabled : p->launchOrderImplicitEverEnabled) {
        INFO(NCCL_INIT,
             "commHash 0x%lx uses config launchOrderImplicit=%d after this CUDA context used the opposite value. "
             "Only overlap communication with communicators that share the same launchOrderImplicit settings.",
             (unsigned long)commHash, launchOrderImplicitEnabled ? 1 : 0);
      }
      p->launchOrderImplicitEverEnabled |= launchOrderImplicitEnabled;
      p->launchOrderImplicitEverDisabled |= !launchOrderImplicitEnabled;
      p->refCount += 1;
      break;
    }
    p = p->next;
  }
leave:
  *out = p;
  return ncclSuccess;
}

void ncclCudaContextDrop(struct ncclCudaContext* cxt) {
  std::lock_guard<std::mutex> lock(cxtListMutex);
  if (0 == --cxt->refCount) {
    struct ncclCudaContext** pp = &cxtListHead;
    while (*pp != cxt) pp = &(*pp)->next;
    *pp = cxt->next; // remove from list
    // Destroy resources held in cxt
    ncclStrongStreamDestruct(&cxt->launchOrder);
    delete cxt;
  }
}

////////////////////////////////////////////////////////////////////////////////

ncclResult_t ncclCudaGetCapturingGraph(struct ncclCudaGraph* graph, cudaStream_t stream, int graphUsageMode) {
#if ROCM_VERSION >= 60100
  hipStreamCaptureStatus status;
  CUDACHECK(hipStreamGetCaptureInfo_v2(stream, &status, &graph->graphId, &graph->graph, nullptr, nullptr));
  if (status != hipStreamCaptureStatusActive) {
    graph->origin = nullptr;
    graph->graph = nullptr;
    graph->graphId = ULLONG_MAX;
    graph->graphUsageMode = graphUsageMode;
  } else {
    graph->origin = stream;
    graph->graphUsageMode = graphUsageMode;
  }
#endif
  return ncclSuccess;
}

ncclResult_t ncclCudaGraphAddDestructor(struct ncclCudaGraph graph, cudaHostFn_t fn, void* arg) {
#if ROCM_VERSION >= 60100
  cudaUserObject_t object;
  CUDACHECK(cudaUserObjectCreate(&object, arg, fn, /*initialRefcount=*/1, cudaUserObjectNoDestructorSync));
    // Hand over ownership to CUDA Graph
  CUDACHECK(cudaGraphRetainUserObject(graph.graph, object, 1, cudaGraphUserObjectMove));
  return ncclSuccess;
#else
  return ncclInvalidUsage;
#endif
}

////////////////////////////////////////////////////////////////////////////////

ncclResult_t ncclStrongStreamConstruct(struct ncclStrongStream* ss) {
  CUDACHECK(cudaStreamCreateWithFlags(&ss->liveStream, cudaStreamNonBlocking));
#if ROCM_VERSION >= 60100
  ss->everCaptured = false;
  ss->graphOriginCaptured = false;
  ss->captureHead = nullptr;
  CUDACHECK(cudaEventCreateWithFlags(&ss->serialEvent, cudaEventDisableTiming));
#endif
  return ncclSuccess;
}

// Tolerates a zeroed or partially constructed ss so init error paths can tear it down.
ncclResult_t ncclStrongStreamDestruct(struct ncclStrongStream* ss) {
  if (ss->liveStream != nullptr) CUDACHECK(cudaStreamDestroy(ss->liveStream));
  ss->liveStream = nullptr;
#if ROCM_VERSION >= 60100
  struct ncclStrongStreamCapture* cap = ss->captureHead;
  while (cap) {
    struct ncclStrongStreamCapture* next = cap->next;
    CUDACHECK(cudaStreamDestroy(cap->captureStream));
    free(cap);
    cap = next;
  }
  ss->captureHead = nullptr;
  if (ss->serialEvent != nullptr) CUDACHECK(cudaEventDestroy(ss->serialEvent));
  ss->serialEvent = nullptr;
#endif
  return ncclSuccess;
}

NCCL_PARAM(LaunchRaceFatal, "LAUNCH_RACE_FATAL", 1);
constexpr char const* launchRaceFatalMsg = "Fatal: host threads racing to launch NCCL on same device.";

static thread_local char threadIdMarker;
static void* localThreadId() {
  return &threadIdMarker;
}

ncclResult_t ncclStrongStreamAcquire(struct ncclCudaGraph graph, struct ncclStrongStream* ss, bool concurrent,
                                     cudaStream_t* workStream) {
#if ROCM_VERSION >= 60100
  bool mixing = graph.graphUsageMode == 2;
  if (graph.graphId == ULLONG_MAX) {
    *workStream = ss->liveStream;
    ss->liveAcquiredBy = localThreadId();
    if (mixing && COMPILER_ATOMIC_LOAD(&ss->everCaptured, std::memory_order_relaxed)) {
      CUDACHECK(cudaStreamWaitEvent(ss->liveStream, ss->serialEvent, 0));
    }
  } else {
    bool firstCapture = !ss->everCaptured;
    COMPILER_ATOMIC_STORE(&ss->everCaptured, true, std::memory_order_relaxed);

    ncclResult_t ret = ncclSuccess;
    std::unique_lock<std::mutex> lock(ss->mutex, std::defer_lock);
    if (concurrent) lock.lock();

      // Look for capture in our list of active captures.
    struct ncclStrongStreamCapture** pcap = &ss->captureHead;
    struct ncclStrongStreamCapture* cap;
    struct ncclStrongStreamCapture* spare = nullptr;
    struct ncclStrongStreamCapture* fresh = nullptr;  // calloc'd below and not yet linked
    while (*pcap != nullptr) {
      cap = *pcap;
      if (cap->graphId == graph.graphId) { // Capture node already exists.
        *workStream = cap->captureStream;
        cap->acquiredBy = localThreadId();
        if (spare) { // Unlinked above and not reused.
          CUDACHECKIGNORE(cudaStreamDestroy(spare->captureStream));
          free(spare);
        }
        return ncclSuccess;
      } else {
        cudaStreamCaptureStatus status;
        CUDACHECKGOTO(cudaStreamIsCapturing(cap->captureStream, &status), ret, do_unlock);
        if (status == cudaStreamCaptureStatusActive) {
          pcap = &cap->next; // Active capture doesn't match, on to next.
        } else { // Capture no longer active
          *pcap = cap->next; // Remove from current list
          if (spare == nullptr) { // Keep one spare to reuse below.
            spare = cap;
          } else {
            CUDACHECKIGNORE(cudaStreamDestroy(cap->captureStream));
            free(cap);
          }
        }
      }
    }
      // No matching capture, need a new entry.
    cap = spare;
    if (cap == nullptr) {
      cap = (struct ncclStrongStreamCapture*)calloc(1, sizeof(struct ncclStrongStreamCapture));
      if (cap == nullptr) {
        ret = ncclSystemError;
        goto do_unlock;
      }
      fresh = cap;
      CUDACHECKGOTO(cudaStreamCreateWithFlags(&cap->captureStream, cudaStreamNonBlocking), ret, do_unlock);
    }
    cap->graphId = graph.graphId;
    cap->acquiredBy = localThreadId();
      // Push to capturing list.
    cap->next = ss->captureHead;
    ss->captureHead = cap;

  do_unlock:
    if (concurrent) lock.unlock();
    if (ret != ncclSuccess) {
      // Neither entry is on the list any more, so nothing else can release it.
      if (fresh) free(fresh);
      if (spare) {
        CUDACHECKIGNORE(cudaStreamDestroy(spare->captureStream));
        free(spare);
      }
      return ret;
    }

    *workStream = cap->captureStream;

      // Bring captureStream into the graph but without any dependencies.
    cudaEvent_t scratch;
    CUDACHECK(cudaEventCreateWithFlags(&scratch, cudaEventDisableTiming));
    CUDACHECKGOTO(cudaEventRecord(scratch, graph.origin), ret, drop_scratch);
    CUDACHECKGOTO(cudaStreamWaitEvent(cap->captureStream, scratch, 0), ret, drop_scratch);
  drop_scratch:
    if (ret != ncclSuccess) {
      CUDACHECKIGNORE(cudaEventDestroy(scratch));
      return ret;
    }
    CUDACHECK(cudaEventDestroy(scratch));
#if CUDART_VERSION >= 13000
    CUDACHECK(cudaStreamUpdateCaptureDependencies_v2(cap->captureStream, nullptr, nullptr, 0,
                                                     cudaStreamSetCaptureDependencies));
#else
    CUDACHECK(cudaStreamUpdateCaptureDependencies(cap->captureStream, nullptr, 0, cudaStreamSetCaptureDependencies));
#endif

    if (mixing && firstCapture) {
      CUDACHECK(cudaEventRecord(ss->serialEvent, ss->liveStream));
    }
    if (mixing) {
        // First dependency is to wait on serialEvent
      CUDACHECK(cudaStreamWaitEvent(cap->captureStream, ss->serialEvent, 0));
    }
  }
#endif
  return ncclSuccess;
}

ncclResult_t ncclStrongStreamAcquiredWorkStream(struct ncclCudaGraph graph, struct ncclStrongStream* ss,
                                                bool concurrent, cudaStream_t* workStream) {
#if ROCM_VERSION >= 60100
  if (graph.graphId == ULLONG_MAX) {
    *workStream = ss->liveStream;
  } else {
    std::unique_lock<std::mutex> lock(ss->mutex, std::defer_lock);
    if (concurrent) lock.lock();
    struct ncclStrongStreamCapture* cap = ss->captureHead;
    while (cap->graphId != graph.graphId) cap = cap->next;
    *workStream = cap->captureStream;
  }
#else
  *workStream = ss->liveStream
#endif
  return ncclSuccess;
}

// Give `node` stream's current capture frontier as explicit dependencies. If updateFrontier is true,
// advance stream's capture pointer to that node (needed for captureStream so subsequent NCCL work on the
// same stream depends on it). For the graph origin stream pass false when the node must not join the
// origin's chain — its frontier must not be modified or nodes captured on it after NCCL will get
// unexpected topology that breaks cudaGraphExecUpdate.
#if ROCM_VERSION >= 60100
static ncclResult_t attachNodeToFrontier(struct ncclCudaGraph graph, cudaGraphNode_t node, cudaStream_t stream,
                                         bool updateFrontier) {
  cudaStreamCaptureStatus status;
  cudaGraphNode_t const* nodes;
  size_t count = 0;
#if CUDART_VERSION >= 13000
  cudaError_t res = hipStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &nodes, nullptr, &count);
#else
  cudaError_t res = hipStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &nodes, &count);
#endif

#if CUDART_VERSION >= 12030
  if (res == cudaErrorLossyQuery) {
    cudaGraphEdgeData const* edges;
    CUDACHECK(hipStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &nodes, &edges, &count));
    for (int i = 0; i < (int)count; i++) {
      CUDACHECK(cudaGraphAddDependencies_v2(graph.graph, &nodes[i], &node, &edges[i], 1));
    }
  }
#else
  if (false) {
  }
#endif
  else {
    CUDACHECK(res);
    for (int i = 0; i < (int)count; i++) {
#if CUDART_VERSION >= 13000
      CUDACHECK(cudaGraphAddDependencies_v2(graph.graph, &nodes[i], &node, nullptr, 1));
#else
      CUDACHECK(cudaGraphAddDependencies(graph.graph, &nodes[i], &node, 1));
#endif
    }
  }

  if (updateFrontier) {
#if CUDART_VERSION >= 13000
    CUDACHECK(cudaStreamUpdateCaptureDependencies_v2(stream, &node, nullptr, 1,
                                                     cudaStreamSetCaptureDependencies));
#else
    CUDACHECK(cudaStreamUpdateCaptureDependencies(stream, &node, 1, cudaStreamSetCaptureDependencies));
#endif
  }
  return ncclSuccess;
}

// Add `event` as a record node on `stream`, as described for attachNodeToFrontier.
static ncclResult_t recordEventOnStream(struct ncclCudaGraph graph, cudaEvent_t event, cudaStream_t stream,
                                        bool updateFrontier) {
  cudaGraphNode_t recordNode;
  CUDACHECK(cudaGraphAddEventRecordNode(&recordNode, graph.graph, nullptr, 0, event));
  return attachNodeToFrontier(graph, recordNode, stream, updateFrontier);
}
#endif

ncclResult_t ncclStrongStreamRelease(struct ncclCudaGraph graph, struct ncclStrongStream* ss, bool concurrent) {
#if ROCM_VERSION >= 60100
  bool mixing = graph.graphUsageMode == 2;
  if (mixing) {
    if (graph.graphId == ULLONG_MAX) {
      if (COMPILER_ATOMIC_LOAD(&ss->everCaptured, std::memory_order_relaxed)) {
        CUDACHECK(cudaEventRecord(ss->serialEvent, ss->liveStream));
      }
      if (ss->liveAcquiredBy != localThreadId() && ncclParamLaunchRaceFatal()) {
        ERROR("%s", launchRaceFatalMsg);
        return ncclInvalidUsage;
      }
    } else {
      std::unique_lock<std::mutex> lock(ss->mutex, std::defer_lock);
      if (concurrent) lock.lock();
      struct ncclStrongStreamCapture* cap = ss->captureHead;
      while (cap->graphId != graph.graphId) cap = cap->next;
      if (concurrent) lock.unlock();

      NCCLCHECK(recordEventOnStream(graph, ss->serialEvent, cap->captureStream, /*updateFrontier=*/true));

      if (cap->acquiredBy != localThreadId() && ncclParamLaunchRaceFatal()) {
        ERROR("%s", launchRaceFatalMsg);
        return ncclInvalidUsage;
      }
    }
  }
#endif
  return ncclSuccess;
}

// Record `event` on `stream` as a graph node with the stream's current capture
// frontier as dependencies. Used when GRAPH_STREAM_ORDERING=0 to serialize
// collectives across graph launches without an ss-owned captureStream.
ncclResult_t ncclCudaGraphRecordEvent(struct ncclCudaGraph graph, cudaEvent_t event, cudaStream_t stream) {
#if ROCM_VERSION >= 60100
  if (graph.graphId != ULLONG_MAX) {
    NCCLCHECK(recordEventOnStream(graph, event, stream, /*updateFrontier=*/false));
  }
#endif
  return ncclSuccess;
}

// Wait on `event` as a graph node with `stream`'s current capture frontier as dependencies, then advance the
// frontier to that node so the work after it waits. The counterpart of ncclCudaGraphRecordEvent, and the way
// GRAPH_STREAM_ORDERING=0 makes a capture wait for the previous launch of the same communicator. The event is
// recorded outside this graph (or by a node that follows this one), so the wait is on that external record.
// Capture's own cudaStreamWaitEvent(..., cudaEventWaitExternal) expresses the same thing, but on ROCm it
// corrupts the capture unless the stream's frontier is still empty: with any node already captured the
// process segfaults, or the capture ends with "unjoined work", or a later wait fails as out of memory.
ncclResult_t ncclCudaGraphWaitEvent(struct ncclCudaGraph graph, cudaEvent_t event, cudaStream_t stream) {
#if ROCM_VERSION >= 60100
  if (graph.graphId == ULLONG_MAX) {
    CUDACHECK(cudaStreamWaitEvent(stream, event, 0));
    return ncclSuccess;
  }
  cudaGraphNode_t waitNode;
  CUDACHECK(cudaGraphAddEventWaitNode(&waitNode, graph.graph, nullptr, 0, event));
  NCCLCHECK(attachNodeToFrontier(graph, waitNode, stream, /*updateFrontier=*/true));
#else
  CUDACHECK(cudaStreamWaitEvent(stream, event, 0));
#endif
  return ncclSuccess;
}

ncclResult_t ncclStreamWaitStream(cudaStream_t a, cudaStream_t b, cudaEvent_t scratchEvent) {
  CUDACHECK(cudaEventRecord(scratchEvent, b));
  CUDACHECK(cudaStreamWaitEvent(a, scratchEvent, 0));
  return ncclSuccess;
}

ncclResult_t ncclStreamAdvanceToStream(cudaStream_t s, cudaStream_t source) {
  cudaStreamCaptureStatus status;
  cudaGraphNode_t const* nodes = nullptr;
  size_t count = 0;
#if CUDART_VERSION >= 13000
  cudaError_t res = hipStreamGetCaptureInfo_v3(source, &status, nullptr, nullptr, &nodes, nullptr, &count);
#else
  cudaError_t res = hipStreamGetCaptureInfo_v2(source, &status, nullptr, nullptr, &nodes, &count);
#endif

#if CUDART_VERSION >= 12030
  if (res == cudaErrorLossyQuery) { // CUDA is telling us the dependencies have edge annotations.
    cudaGraphEdgeData const* edges;
    CUDACHECK(cudaStreamGetCaptureInfo_v3(source, &status, nullptr, nullptr, &nodes, &edges, &count));
    CUDACHECK(cudaStreamUpdateCaptureDependencies_v2(s, (cudaGraphNode_t*)nodes, edges, count,
                                                     cudaStreamSetCaptureDependencies));
  }
#else
  if (false) {
  }
#endif
  else {
    CUDACHECK(res /* = cudaStreamGetCaptureInfo_v2(...)*/);
#if CUDART_VERSION >= 13000
    CUDACHECK(cudaStreamUpdateCaptureDependencies_v2(s, (cudaGraphNode_t*)nodes, nullptr, count,
                                                     cudaStreamSetCaptureDependencies));
#else
    CUDACHECK(cudaStreamUpdateCaptureDependencies(s, (cudaGraphNode_t*)nodes, count,
                                                  cudaStreamSetCaptureDependencies));
#endif
  }
  return ncclSuccess;
}

ncclResult_t ncclStreamAdvanceToEvent(struct ncclCudaGraph g, cudaStream_t s, cudaEvent_t e) {
  ncclResult_t ret = ncclSuccess;
  cudaStream_t tmp = nullptr;
  if (g.graphId == ULLONG_MAX) {
    CUDACHECK(cudaStreamWaitEvent(s, e, 0));
  } else {
    CUDACHECK(cudaStreamCreateWithFlags(&tmp, cudaStreamNonBlocking));
    // From here on, every failure must destroy the temporary stream.
    CUDACHECKGOTO(cudaStreamWaitEvent(tmp, e, 0), ret, fail);
    NCCLCHECKGOTO(ncclStreamAdvanceToStream(s, tmp), ret, fail);
  }
  if (tmp) CUDACHECK(cudaStreamDestroy(tmp));
exit:
  return ret;
fail:
  if (tmp) (void)cudaStreamDestroy(tmp);
  goto exit;
}

ncclResult_t ncclStrongStreamSynchronize(struct ncclStrongStream* ss) {
#if ROCM_VERSION >= 60100
  CUDACHECK(cudaStreamWaitEvent(ss->liveStream, ss->serialEvent, 0));
#endif
  CUDACHECK(cudaStreamSynchronize(ss->liveStream));
  return ncclSuccess;
}
