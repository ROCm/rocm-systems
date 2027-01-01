/*
 * ACCL Profiler Plugin — Combined GPU kernel + proxy/network decomposition.
 *
 * Subscribes to: Coll, KernelCh, ProxyOp, ProxyStep, and CollApi, P2pApi and P2p
 * for the collectives RCCL runs as per-peer Send/Recv tasks.
 * Output: JSONL with per-collective timing decomposition.
 *
 * Build: see README.md or CMakeLists.txt
 */

#include "accl_profiler.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <sys/stat.h>
#include <unistd.h>

#include "accl_shim.h"

#define __hidden __attribute__((visibility("hidden")))

static ncclDebugLogger_t gLogFn;

// INFO stays on NCCL_PROFILE (0x4000): routine chatter, opt-in. WARN uses
// NCCL_ALL, as RCCL's own WARN does -- the default subsys mask is
// INIT|BOOTSTRAP|ENV, so a NCCL_PROFILE warning is dropped unless the user set
// NCCL_DEBUG_SUBSYS, and every warning here reports lost profiling data.
#define ACCL_INFO(...)  do { if (gLogFn) gLogFn(4, 0x4000, __func__, __LINE__, __VA_ARGS__); } while(0)
#define ACCL_WARN(...)  do { if (gLogFn) gLogFn(3, ~0UL, __func__, __LINE__, __VA_ARGS__); } while(0)

static inline const char* safeStr(const char* s) { return s ? s : ""; }

// Parse ACCL_PROFILER_MIN_SIZE_BYTES. Returns the threshold, or 0 with *bad set
// for anything that is not a plain non-negative decimal integer fitting size_t.
// atol() failed silently in both directions: "-1" became SIZE_MAX, which filters
// out every collective and leaves an empty file that reads as a clean run, while
// "abc" became 0, indistinguishable from a deliberate 0.
static size_t acclParseMinSize(const char* env, int* bad) {
  *bad = 0;
  const char* p = env;
  // isspace, not just ' ' and '\t': strtoull skips the whole whitespace class,
  // so a leading '\n' or '\v' would otherwise walk past the sign check below
  // and let "-1" through as ULLONG_MAX without setting ERANGE.
  while (isspace((unsigned char)*p)) {
    p++;
  }
  // An all-blank value is the usual shell idiom for "off", not a typo, so it
  // takes the default without complaint.
  if (*p == '\0') {
    return 0;
  }
  // strtoull accepts a leading '-' and wraps it to a huge positive, which is the
  // silent filter-everything case above, so reject the sign before parsing.
  if (*p == '-') {
    *bad = 1;
    return 0;
  }
  errno = 0;
  char* end = NULL;
  unsigned long long v = strtoull(p, &end, 10);
  if (end == p || errno == ERANGE) {
    *bad = 1;
    return 0;
  }
  while (isspace((unsigned char)*end)) {
    end++;
  }
  if (*end != '\0') {
    *bad = 1;
    return 0;
  }
#if SIZE_MAX < ULLONG_MAX
  if (v > (unsigned long long)SIZE_MAX) {
    *bad = 1;
    return 0;
  }
#endif
  return (size_t)v;
}

// mkdir -p for the output directory. Returns 0 on success, -1 with errno set.
// A bare mkdir() only ever creates the last component, so the multi-level path
// the README documents fails ENOENT whenever two or more levels are missing.
static int acclMkdirRecursive(const char* path) {
  if (!path || !path[0]) { errno = EINVAL; return -1; }
  char buf[1024];
  size_t len = strlen(path);
  if (len >= sizeof(buf)) { errno = ENAMETOOLONG; return -1; }
  memcpy(buf, path, len + 1);
  // Trailing slashes would make the loop try to create the same level twice.
  while (len > 1 && buf[len - 1] == '/') buf[--len] = '\0';
  // Start at buf+1 so a leading '/' is never mkdir'd as the empty string.
  for (char* p = buf + 1; *p; p++) {
    if (*p != '/') continue;
    *p = '\0';
    if (mkdir(buf, 0755) != 0 && errno != EEXIST) return -1;
    *p = '/';
  }
  if (mkdir(buf, 0755) != 0 && errno != EEXIST) return -1;
  return 0;
}

// ============================================================================
// Per-communicator pool allocators
// ============================================================================

// Under the pool's mutex: one more slot in use, and the peak so far.
static inline void acclPoolTake(int* inUse, int* highWater) {
  if (++*inUse > *highWater) *highWater = *inUse;
}

// Release one context reference. The last holder tears the context down, so a
// callback that outlives acclPluginFinalize still finds live mutexes and file.
static void acclCtxUnref(struct acclCommContext* ctx) {
  if (__atomic_sub_fetch(&ctx->refCount, 1, __ATOMIC_SEQ_CST) != 0) {
    return;
  }
  pthread_mutex_lock(&ctx->outputMutex);
  if (ctx->outputFile) {
    fclose(ctx->outputFile);
    ctx->outputFile = NULL;
  }
  pthread_mutex_unlock(&ctx->outputMutex);
  for (int i = 0; i < ACCL_COLL_POOL_SIZE; i++) {
    pthread_mutex_destroy(&ctx->collPool[i].mutex);
  }
  for (int i = 0; i < ACCL_PROXY_OP_POOL_SIZE; i++) {
    pthread_mutex_destroy(&ctx->proxyOpPool[i].mutex);
  }
  pthread_mutex_destroy(&ctx->outputMutex);
  pthread_mutex_destroy(&ctx->collPoolMutex);
  pthread_mutex_destroy(&ctx->proxyOpPoolMutex);
  pthread_mutex_destroy(&ctx->proxyStepPoolMutex);
  // Including graph-captured calls, which are never released on their own: a
  // replay after the communicator is gone is already a use-after-free in RCCL.
  for (struct acclFanoutCall* call = ctx->fanoutAll; call;) {
    struct acclFanoutCall* next = call->nextAll;
    free(call);
    call = next;
  }
  pthread_mutex_destroy(&ctx->apiMutex);
  free(ctx);
}

static struct acclCollInfo* acclAllocColl(struct acclCommContext* ctx) {
  pthread_mutex_lock(&ctx->collPoolMutex);
  for (int i = 0; i < ACCL_COLL_POOL_SIZE; i++) {
    if (!ctx->collPoolUsed[i]) {
      ctx->collPoolUsed[i] = 1;
      // Clear around the mutex, never through it, and hold it while clearing: a
      // stale KernelCh stop writes nKernelChCompleted under this lock, and that
      // path does not take collPoolMutex. POSIX does not define copying a
      // pthread_mutex_t.
      struct acclCollInfo* slot = &ctx->collPool[i];
      const size_t muOff = offsetof(struct acclCollInfo, mutex);
      const size_t muEnd = muOff + sizeof(slot->mutex);
      pthread_mutex_lock(&slot->mutex);
      memset(slot, 0, muOff);
      memset((char*)slot + muEnd, 0, sizeof(*slot) - muEnd);
      pthread_mutex_unlock(&slot->mutex);
      __atomic_add_fetch(&ctx->refCount, 1, __ATOMIC_SEQ_CST);
      acclPoolTake(&ctx->collPoolInUse, &ctx->collPoolHighWater);
      pthread_mutex_unlock(&ctx->collPoolMutex);
      return &ctx->collPool[i];
    }
  }
  // Pool is full. Warn once: a per-drop WARN emits one line per collective for
  // the rest of the run, which buries the very message it is trying to deliver.
  // The end-of-run summary carries the totals.
  ctx->droppedCollectives++;
  int firstExhaustion = !ctx->poolExhaustedWarned;
  ctx->poolExhaustedWarned = 1;
  pthread_mutex_unlock(&ctx->collPoolMutex);
  if (firstExhaustion) {
    ACCL_WARN("ACCL Profiler: coll pool exhausted (%d slots). Profiling output for this "
              "communicator is now INCOMPLETE and must not be compared against a full "
              "run. Further drops are counted in the end-of-run summary only.",
              ACCL_COLL_POOL_SIZE);
  }
  return NULL;
}

static void acclFreeColl(struct acclCommContext* ctx, struct acclCollInfo* coll) {
  if (!coll) return;
  pthread_mutex_lock(&ctx->collPoolMutex);
  int idx = (int)(coll - ctx->collPool);
  if (idx >= 0 && idx < ACCL_COLL_POOL_SIZE) {
    ctx->collPoolUsed[idx] = 0;
    ctx->collPoolInUse--;
  }
  pthread_mutex_unlock(&ctx->collPoolMutex);
  acclCtxUnref(ctx);
}

// Shared tail of both proxy allocators: count the drop, warn once per pool.
static void acclProxyPoolExhausted(uint64_t* dropped, int* warned,
                                   const char* noun, int poolSize) {
  __atomic_add_fetch(dropped, 1, __ATOMIC_SEQ_CST);
  if (__atomic_exchange_n(warned, 1, __ATOMIC_SEQ_CST) == 0) {
    ACCL_WARN("ACCL Profiler: proxy %s pool exhausted (%d slots). Proxy timing for this "
              "communicator is now INCOMPLETE. Further drops are counted in the "
              "end-of-run summary only.", noun, poolSize);
  }
}

static struct acclProxyOpInfo* acclAllocProxyOp(struct acclCommContext* ctx) {
  pthread_mutex_lock(&ctx->proxyOpPoolMutex);
  for (int i = 0; i < ACCL_PROXY_OP_POOL_SIZE; i++) {
    if (!ctx->proxyOpPoolUsed[i]) {
      ctx->proxyOpPoolUsed[i] = 1;
      __atomic_add_fetch(&ctx->refCount, 1, __ATOMIC_SEQ_CST);
      // Clear around the mutex, never through it, and hold it while clearing: a
      // stale ProxyStep stop reads generation under this lock, so the clear
      // must not run beside it. POSIX does not define copying a pthread_mutex_t.
      struct acclProxyOpInfo* slot = &ctx->proxyOpPool[i];
      const size_t muOff = offsetof(struct acclProxyOpInfo, mutex);
      const size_t muEnd = muOff + sizeof(slot->mutex);
      pthread_mutex_lock(&slot->mutex);
      uint64_t gen = slot->generation;
      memset(slot, 0, muOff);
      memset((char*)slot + muEnd, 0, sizeof(*slot) - muEnd);
      // One tenancy per alloc. A step that outlived the previous tenant is
      // rejected at stop rather than charged to this one.
      slot->generation = gen + 1;
      pthread_mutex_unlock(&slot->mutex);
      acclPoolTake(&ctx->proxyOpPoolInUse, &ctx->proxyOpPoolHighWater);
      pthread_mutex_unlock(&ctx->proxyOpPoolMutex);
      return slot;
    }
  }
  pthread_mutex_unlock(&ctx->proxyOpPoolMutex);
  acclProxyPoolExhausted(&ctx->droppedProxyOps, &ctx->proxyOpPoolWarned,
                         "op", ACCL_PROXY_OP_POOL_SIZE);
  return NULL;
}

static void acclFreeProxyOp(struct acclCommContext* ctx, struct acclProxyOpInfo* op) {
  if (!op) return;
  // Not destroyed here: a ProxyStep stop still locks it after the slot is
  // released. Destroyed once in acclCtxUnref, with the last context reference.
  pthread_mutex_lock(&ctx->proxyOpPoolMutex);
  int idx = (int)(op - ctx->proxyOpPool);
  if (idx >= 0 && idx < ACCL_PROXY_OP_POOL_SIZE) {
    ctx->proxyOpPoolUsed[idx] = 0;
    ctx->proxyOpPoolInUse--;
  }
  pthread_mutex_unlock(&ctx->proxyOpPoolMutex);
  acclCtxUnref(ctx);
}

static struct acclProxyStepInfo* acclAllocProxyStep(struct acclCommContext* ctx) {
  pthread_mutex_lock(&ctx->proxyStepPoolMutex);
  for (int i = 0; i < ACCL_PROXY_STEP_POOL_SIZE; i++) {
    if (!ctx->proxyStepPoolUsed[i]) {
      ctx->proxyStepPoolUsed[i] = 1;
      __atomic_add_fetch(&ctx->refCount, 1, __ATOMIC_SEQ_CST);
      memset(&ctx->proxyStepPool[i], 0, sizeof(ctx->proxyStepPool[i]));
      acclPoolTake(&ctx->proxyStepPoolInUse, &ctx->proxyStepPoolHighWater);
      pthread_mutex_unlock(&ctx->proxyStepPoolMutex);
      return &ctx->proxyStepPool[i];
    }
  }
  pthread_mutex_unlock(&ctx->proxyStepPoolMutex);
  acclProxyPoolExhausted(&ctx->droppedProxySteps, &ctx->proxyStepPoolWarned,
                         "step", ACCL_PROXY_STEP_POOL_SIZE);
  return NULL;
}

static void acclFreeProxyStep(struct acclCommContext* ctx, struct acclProxyStepInfo* step) {
  if (!step) return;
  pthread_mutex_lock(&ctx->proxyStepPoolMutex);
  int idx = (int)(step - ctx->proxyStepPool);
  if (idx >= 0 && idx < ACCL_PROXY_STEP_POOL_SIZE) {
    ctx->proxyStepPoolUsed[idx] = 0;
    ctx->proxyStepPoolInUse--;
  }
  pthread_mutex_unlock(&ctx->proxyStepPoolMutex);
  acclCtxUnref(ctx);
}

// Charge `elapsed` to the state the step was IN over that interval. RCCL
// announces a state on ENTRY (src/transport/net.cc:1783,1849,1877,2059,2092,
// 2187), so the interval that just closed belongs to the previously announced
// state, not to the one being entered.
static void acclProxyStepChargeState(struct acclProxyStepInfo* step, int state, uint64_t elapsed) {
  switch (state) {
  case ncclProfilerProxyStepSendGPUWait:
    step->gpuWaitUs += elapsed;
    break;
  case ncclProfilerProxyStepSendPeerWait_v4:
    step->peerWaitUs += elapsed;
    break;
  case ncclProfilerProxyStepSendWait:
    step->sendWaitUs += elapsed;
    break;
  case ncclProfilerProxyStepRecvWait:
    step->recvWaitUs += elapsed;
    break;
  case ncclProfilerProxyStepRecvFlushWait:
    step->flushWaitUs += elapsed;
    break;
  case ncclProfilerProxyStepRecvGPUWait:
    step->gpuRecvWaitUs += elapsed;
    break;
  default:
    // -1 before the first transition: the buffer-post/irecv-post interval that
    // precedes it belongs to no named state, so it is deliberately dropped.
    break;
  }
}

// ============================================================================
// Datatype size helper
// ============================================================================
static int acclDatatypeSize(const char* dt) {
  if (!dt) return 4;
  // Must match ncclDatatypeToString() in src/collectives.cc.
  // ncclUint8 falls through to "Unknown" there (same enum value as
  // ncclChar in NCCL, but distinct in RCCL).
  static const struct { const char* name; int size; } table[] = {
    {"ncclInt8",        1},
    {"ncclFloat8e4m3",  1}, {"ncclFloat8e5m2",  1},
    {"ncclFloat16",     2}, {"ncclBfloat16",    2},
    {"ncclInt32",       4}, {"ncclUint32",      4}, {"ncclFloat32", 4},
    {"ncclInt64",       8}, {"ncclUint64",      8}, {"ncclFloat64", 8},
    {"Unknown",         1},
  };
  for (size_t i = 0; i < sizeof(table)/sizeof(table[0]); i++) {
    if (strcmp(dt, table[i].name) == 0) return table[i].size;
  }
  return 4;
}

// ============================================================================
// BusBW factor (from NCCL conventions)
// ============================================================================
static double acclBusBwFactor(const char* func, int nRanks) {
  if (!func || nRanks <= 1) return 1.0;
  double n = (double)nRanks;
  // Strings must match ncclFuncToString() in src/collectives.cc
  if (strcmp(func, "AllReduce") == 0)       return 2.0 * (n - 1.0) / n;
  if (strcmp(func, "ReduceScatter") == 0)   return (n - 1.0) / n;
  if (strcmp(func, "AllGather") == 0)       return (n - 1.0) / n;
  if (strcmp(func, "Broadcast") == 0)       return 1.0;
  if (strcmp(func, "Reduce") == 0)          return 1.0;
  if (strcmp(func, "AlltoAll") == 0)        return (n - 1.0) / n;
  if (strcmp(func, "AlltoAllv") == 0)       return (n - 1.0) / n;
  if (strcmp(func, "Gather") == 0)          return 1.0;
  if (strcmp(func, "Scatter") == 0)         return 1.0;
  return 1.0;
}

// Expansions of ACCL_DECOMP_FIELDS (accl_profiler.h) used by acclWriteRecord().
#define ACCL_DECOMP_KEY(ctype, key, fmt, member)      "\"" #key "\":" fmt ","
#define ACCL_DECOMP_KEY_LAST(ctype, key, fmt, member) "\"" #key "\":" fmt
#define ACCL_DECOMP_ARG(ctype, key, fmt, member)      , rec->member

// ============================================================================
// JSON output for a completed collective
// ============================================================================
static void acclWriteRecord(struct acclCommContext* ctx,
                            struct acclCompletedRecord* rec) {
  pthread_mutex_lock(&ctx->outputMutex);
  if (!ctx->outputFile) {
    pthread_mutex_unlock(&ctx->outputMutex);
    return;
  }

  double algoBw = (rec->totalExecUs > 0)
    ? ((double)rec->msgSizeBytes / 1e9) / (rec->totalExecUs / 1e6) : 0;
  double busBw = algoBw * acclBusBwFactor(rec->func, rec->nRanks);

  fprintf(ctx->outputFile,
    "{\"header\":{\"rank\":%d,\"n_ranks\":%d},"
    "\"coll_perf\":{"
    "\"coll\":\"%s\",\"coll_sn\":%lu,\"coll_msg_size_bytes\":%zu,"
    "\"coll_algo\":\"%s\",\"coll_proto\":\"%s\","
    "\"coll_n_channels\":%d,\"coll_n_channels_reported\":%d,"
    "\"coll_exec_time_us\":%.2f,"
    "\"coll_algobw_gbs\":%.6f,\"coll_busbw_gbs\":%.6f,"
    "\"coll_timing_source\":\"%s\","
    "\"decomposition\":{"
      ACCL_DECOMP_FIELDS(ACCL_DECOMP_KEY, ACCL_DECOMP_KEY_LAST)
    "},",
    rec->rank, rec->nRanks,
    safeStr(rec->func), (unsigned long)rec->seqNumber, rec->msgSizeBytes,
    safeStr(rec->algo), safeStr(rec->proto),
    rec->nChannels, rec->nChannelsRaw,
    rec->totalExecUs,
    algoBw, busBw,
    rec->hasGpuTiming ? "gpu_globaltimer" : "cpu_wallclock"
    ACCL_DECOMP_FIELDS(ACCL_DECOMP_ARG, ACCL_DECOMP_ARG)
  );

  // Kernel events array
  fprintf(ctx->outputFile, "\"event_trace_ts\":{\"kernel_events\":[");
  for (int i = 0; i < rec->nKernelEvents; i++) {
    if (i > 0) fprintf(ctx->outputFile, ",");
    fprintf(ctx->outputFile,
      "{\"channel_id\":%d,\"kernel_start_ts\":%lu,\"kernel_stop_ts\":%lu,\"duration_us\":%lu}",
      rec->kernelEvents[i].channelId,
      (unsigned long)rec->kernelEvents[i].startGpuClk,
      (unsigned long)rec->kernelEvents[i].stopGpuClk,
      (unsigned long)rec->kernelEvents[i].durationUs);
  }
  fprintf(ctx->outputFile, "]}}}\n");
  fflush(ctx->outputFile);
  pthread_mutex_unlock(&ctx->outputMutex);
}

// ============================================================================
// Finalize a collective: compute decomposition, emit record
// ============================================================================
static void acclFinalizeCollective(struct acclCollInfo* coll) {
  struct acclCommContext* ctx = (struct acclCommContext*)coll->commCtx;
  if (!ctx) return;

  struct acclCompletedRecord rec;
  memset(&rec, 0, sizeof(rec));

  rec.func = coll->func;
  rec.algo = coll->algo;
  rec.proto = coll->proto;
  rec.seqNumber = coll->seqNumber;
  rec.msgSizeBytes = coll->msgSizeBytes;
  rec.nChannels = coll->nChannels;
  rec.nChannelsRaw = coll->nChannelsRaw;
  rec.rank = ctx->rank;
  rec.nRanks = ctx->nRanks;

  // Kernel timing
  uint64_t firstKernelCpuStartUs = UINT64_MAX;
  uint64_t lastCpuStop = 0;
  uint64_t firstGpuClk = UINT64_MAX;
  uint64_t lastGpuClk = 0;
  double kernelDurSum = 0;
  double kernelDurMin = 1e18;
  double kernelDurMax = 0;
  int nKernelEvents = 0;
  int hasGpuTiming = 0;

  for (uint32_t ch = 0; ch < ACCL_MAX_CHANNELS; ch++) {
    struct acclKernelChInfo* kch = &coll->kernelCh[ch];
    if (kch->tsStartUs == 0) continue;
    if (kch->tsStopUs == 0) continue;

    double dur;
    if (kch->startGpuClk != 0 && kch->stopGpuClk != 0 && kch->stopGpuClk > kch->startGpuClk) {
      // AMD wall_clock64() runs at 100 MHz (10 ns/tick)
      dur = (double)(kch->stopGpuClk - kch->startGpuClk) / 100.0;
      hasGpuTiming = 1;
      if (kch->startGpuClk < firstGpuClk) firstGpuClk = kch->startGpuClk;
      if (kch->stopGpuClk > lastGpuClk) lastGpuClk = kch->stopGpuClk;
    } else {
      dur = (double)(kch->tsStopUs - kch->tsStartUs);
    }

    if (kch->tsStartUs < firstKernelCpuStartUs) firstKernelCpuStartUs = kch->tsStartUs;
    if (kch->tsStopUs > lastCpuStop) lastCpuStop = kch->tsStopUs;

    kernelDurSum += dur;
    if (dur < kernelDurMin) kernelDurMin = dur;
    if (dur > kernelDurMax) kernelDurMax = dur;

    if (nKernelEvents < ACCL_MAX_CHANNELS) {
      rec.kernelEvents[nKernelEvents].channelId = kch->channelId;
      rec.kernelEvents[nKernelEvents].startGpuClk = kch->startGpuClk;
      rec.kernelEvents[nKernelEvents].stopGpuClk = kch->stopGpuClk;
      rec.kernelEvents[nKernelEvents].durationUs = (uint64_t)dur;
      nKernelEvents++;
    }
  }

  rec.nKernelEvents = nKernelEvents;
  rec.hasGpuTiming = hasGpuTiming;

  if (nKernelEvents > 0) {
    rec.gpuKernelUs = kernelDurSum / nKernelEvents;
    rec.gpuKernelMinUs = kernelDurMin;
    rec.gpuKernelMaxUs = kernelDurMax;
    if (hasGpuTiming && lastGpuClk > firstGpuClk) {
      rec.totalExecUs = (double)(lastGpuClk - firstGpuClk) / 100.0;
    } else {
      rec.totalExecUs = (double)(lastCpuStop - firstKernelCpuStartUs);
    }
    rec.enqueueToKernelUs = (firstKernelCpuStartUs > coll->tsCollStartUs)
      ? (double)(firstKernelCpuStartUs - coll->tsCollStartUs) : 0;
  } else {
    rec.totalExecUs = (coll->tsCollStopUs > coll->tsCollStartUs)
      ? (double)(coll->tsCollStopUs - coll->tsCollStartUs) : 0;
  }

  // A fan-out launch's descriptor carries no channel count of its own; report
  // the distinct channels its tasks ran on.
  if (coll->isFanout) rec.nChannels = (uint16_t)nKernelEvents;

  // Each component is averaged over the op class that can produce it, not over
  // every proxy op: send ops only pass through SendGPUWait/SendPeerWait/SendWait
  // and recv ops only through RecvWait/RecvFlushWait/RecvGPUWait, so dividing a
  // one-sided total by nProxyOps scales it by that class's share of the mix. On
  // a ring (one send + one recv op per channel) these are per-channel costs --
  // the same scale as gpu_kernel_avg_us. No lock: the caller won the finalize
  // claim, after which no op stop folds into this coll.
  int nSend = coll->nSendOps, nRecv = coll->nRecvOps;

  // A zero denominator only happens when the class has no ops at all, in which
  // case its numerator is zero too, so reporting 0 states the truth rather than
  // papering over a division; the guard exists only to avoid 0/0.
  double meanSendNet = nSend > 0 ? (double)coll->sendNetworkUs / nSend : 0;
  double meanRecvNet = nRecv > 0 ? (double)coll->recvNetworkUs / nRecv : 0;

  rec.proxyGpuWaitUs = nSend > 0 ? (double)coll->sendGpuWaitUs / nSend : 0;
  rec.proxyNetworkUs = meanSendNet + meanRecvNet;
  rec.proxyPeerWaitUs = nSend > 0 ? (double)coll->sendPeerWaitUs / nSend : 0;
  rec.proxyFlushUs = nRecv > 0 ? (double)coll->recvFlushUs / nRecv : 0;
  rec.proxyGpuRecvWaitUs = nRecv > 0 ? (double)coll->recvGpuWaitUs / nRecv : 0;
  rec.nProxyOps = nSend + nRecv;
  rec.nSendOps = nSend;
  rec.nRecvOps = nRecv;

  acclWriteRecord(ctx, &rec);
}

// Returns 1 (under coll->mutex) if this coll should be finalized now.
// Sets the finalized flag to prevent double finalization.
static inline int acclShouldFinalize(struct acclCollInfo* coll) {
  if (coll->finalized) return 0;
  if (!coll->collStopped) return 0;
  if (coll->nKernelChCompleted < coll->nKernelChExpected) return 0;
  if (coll->nProxyOpsCompleted < coll->nProxyOpsStarted) return 0;
  coll->finalized = 1;
  return 1;
}

static void acclFinalizeAndFree(struct acclCommContext* ctx,
                                struct acclCollInfo* coll) {
  acclFinalizeCollective(coll);
  acclFreeColl(ctx, coll);
}

// ============================================================================
// Fan-out calls (collectives RCCL lowers to per-peer Send/Recv tasks)
// ============================================================================

static __thread struct acclCollApiStub tlsCollApi;
static uint64_t gCtxSerial;  // last acclCommContext::serial handed out; 0 is never one

// Under ctx->apiMutex.
static struct acclFanoutCall* acclAllocFanoutCall(struct acclCommContext* ctx) {
  struct acclFanoutCall* call = ctx->fanoutFree;
  if (call) {
    ctx->fanoutFree = call->nextFree;
  } else {
    call = (struct acclFanoutCall*)calloc(1, sizeof(*call));
    if (!call) return NULL;
    call->nextAll = ctx->fanoutAll;
    ctx->fanoutAll = call;
  }
  struct acclFanoutCall* all = call->nextAll;
  memset(call, 0, sizeof(*call));
  call->nextAll = all;
  call->type = ncclProfileP2pApi;
  return call;
}

// Under ctx->apiMutex.
static void acclFanoutCallUnref(struct acclCommContext* ctx, struct acclFanoutCall* call) {
  if (--call->refCount > 0) return;
  call->nextFree = ctx->fanoutFree;
  ctx->fanoutFree = call;
}

// Join the launch this call's tasks are being started into, or open a new one.
// A launch starts every task of the call once, whichever kernel plans RCCL split
// them across, and a captured call's replay starts them all again, so counting
// the tasks marks where one launch ends and the next begins. No task of the open
// launch can stop it before the last one has started, so its slot is still its.
static struct acclCollInfo* acclJoinFanoutLaunch(struct acclCommContext* ctx,
                                                 struct acclFanoutCall* call,
                                                 uint8_t nChannels) {
  pthread_mutex_lock(&ctx->apiMutex);
  struct acclCollInfo* coll = call->openLaunch;
  if (call->launchTasks == 0) {
    // With the pool full, acclAllocColl counts the drop. The rest of this
    // launch's tasks then get no handle either: no partial record.
    coll = acclAllocColl(ctx);
    if (coll) {
      coll->type = ncclProfileColl;
      coll->isFanout = 1;
      coll->func = call->func;
      coll->algo = "P2P";
      coll->proto = "";
      // Per launch, in launch order: a replayed graph restarts the same call,
      // and accl_report.py orders samples by coll_sn to drop warmups.
      coll->seqNumber = ctx->fanoutSeq++;
      coll->msgSizeBytes = (size_t)acclDatatypeSize(call->datatype) * call->count;
      coll->nTasksExpected = call->nTasks;
      coll->nKernelChExpected = nChannels;
      coll->tsCollStartUs = acclGetTimeUs();
      coll->commCtx = ctx;
    }
    call->openLaunch = coll;
  } else if (coll) {
    pthread_mutex_lock(&coll->mutex);
    coll->nKernelChExpected += nChannels;
    pthread_mutex_unlock(&coll->mutex);
  }
  if (++call->launchTasks == call->nTasks) call->launchTasks = 0;
  if (!call->graphCaptured) acclFanoutCallUnref(ctx, call);
  pthread_mutex_unlock(&ctx->apiMutex);
  return coll;
}

// ============================================================================
// Plugin callbacks
// ============================================================================

__hidden ncclResult_t acclPluginInit(void** context, uint64_t commHash,
                                     int* eActivationMask, const char* commName,
                                     int nNodes, int nRanks, int rank,
                                     ncclDebugLogger_t logfn) {
  gLogFn = logfn;

  struct acclCommContext* ctx = (struct acclCommContext*)calloc(1, sizeof(*ctx));
  if (!ctx) return ncclSuccess;

  // Read into the context, not a file static: with several communicators in one
  // process a static is last-init-wins, and because the assignment is
  // conditional it is also never reset once set.
  const char* env;
  if ((env = getenv("ACCL_PROFILER_MIN_SIZE_BYTES")) != NULL) {
    int badMinSize = 0;
    ctx->minMsgSize = acclParseMinSize(env, &badMinSize);
    if (badMinSize) {
      // Fail open, to 0 rather than a guess: too large a threshold profiles
      // nothing and no summary field marks that file as wrong, while 0 shows up
      // as more data than asked for.
      ACCL_WARN("ACCL Profiler: ACCL_PROFILER_MIN_SIZE_BYTES=\"%s\" is not a "
                "non-negative byte count; ignoring it and profiling every "
                "collective. A negative or out-of-range value would otherwise "
                "filter out every collective and leave an empty output file.",
                env);
    }
  }

  ctx->refCount = 1;
  ctx->serial = __atomic_add_fetch(&gCtxSerial, 1, __ATOMIC_RELAXED);
  for (int i = 0; i < ACCL_COLL_POOL_SIZE; i++) {
    pthread_mutex_init(&ctx->collPool[i].mutex, NULL);
  }
  for (int i = 0; i < ACCL_PROXY_OP_POOL_SIZE; i++) {
    pthread_mutex_init(&ctx->proxyOpPool[i].mutex, NULL);
  }
  ctx->commHash = commHash;
  ctx->rank = rank;
  ctx->nRanks = nRanks;
  ctx->nNodes = nNodes;
  if (commName) strncpy(ctx->commName, commName, sizeof(ctx->commName) - 1);

  pthread_mutex_init(&ctx->outputMutex, NULL);
  pthread_mutex_init(&ctx->collPoolMutex, NULL);
  pthread_mutex_init(&ctx->proxyOpPoolMutex, NULL);
  pthread_mutex_init(&ctx->proxyStepPoolMutex, NULL);
  pthread_mutex_init(&ctx->apiMutex, NULL);

  // Open output file (write mode — fresh file per init to avoid stale data)
  const char* outDir = getenv("ACCL_PROFILER_OUTPUT_DIR");
  // Empty as well as unset: "" would assemble a path at the filesystem root.
  if (!outDir || !outDir[0]) outDir = "/tmp";

  char hostname[256] = {0};
  gethostname(hostname, sizeof(hostname) - 1);

  // fopen() below reports only ENOENT on the assembled filename, which does not
  // say the directory is the problem, so keep this errno to name the real cause.
  int dirErrno = (acclMkdirRecursive(outDir) == 0) ? 0 : errno;

  int pathLen = snprintf(ctx->outputPath, sizeof(ctx->outputPath),
    "%s/accl_profiler_rank%d_%s_pid%d_0x%lx.jsonl",
    outDir, rank, hostname, (int)getpid(), (unsigned long)commHash);
  if (pathLen < 0 || (size_t)pathLen >= sizeof(ctx->outputPath)) {
    // Truncation cuts the rank/pid/hash suffix, so every rank in the job would
    // open one shared name and interleave records. Refuse the path instead.
    ACCL_WARN("ACCL Profiler: ACCL_PROFILER_OUTPUT_DIR is too long: output path "
              "needs %d bytes but only %zu are available. No profiling output "
              "will be written.", pathLen, sizeof(ctx->outputPath));
    ctx->outputPath[0] = '\0';
    ctx->outputFile = NULL;
  } else {
    ctx->outputFile = fopen(ctx->outputPath, "w");
    if (!ctx->outputFile) {
      int openErrno = errno;
      if (dirErrno != 0) {
        ACCL_WARN("ACCL Profiler: cannot create output directory %s (from "
                  "ACCL_PROFILER_OUTPUT_DIR): %s. No profiling output will be "
                  "written.", outDir, strerror(dirErrno));
      } else {
        ACCL_WARN("ACCL Profiler: Failed to open %s: %s", ctx->outputPath,
                  strerror(openErrno));
      }
    }
  }

  *context = ctx;
  // CollApi, P2pApi and P2p tie the Send/Recv tasks of a collective RCCL lowered
  // to P2P (AlltoAll, Gather, Scatter, Direct AllGather) back to that call.
  *eActivationMask = ncclProfileColl | ncclProfileKernelCh
                   | ncclProfileProxyOp | ncclProfileProxyStep
                   | ncclProfileCollApi | ncclProfileP2pApi | ncclProfileP2p;

  ACCL_INFO("ACCL Profiler: init rank=%d nRanks=%d nNodes=%d "
            "output=%s minSize=%zu",
            rank, nRanks, nNodes, ctx->outputPath, ctx->minMsgSize);
  return ncclSuccess;
}

__hidden ncclResult_t acclPluginFinalize(void* context) {
  struct acclCommContext* ctx = (struct acclCommContext*)context;
  if (!ctx) return ncclSuccess;

  ACCL_INFO("ACCL Profiler: finalize rank=%d output=%s", ctx->rank, ctx->outputPath);

  // Drain any coll slots still in use (orphaned by teardown).
  pthread_mutex_lock(&ctx->collPoolMutex);
  for (int i = 0; i < ACCL_COLL_POOL_SIZE; i++) {
    if (ctx->collPoolUsed[i]) {
      struct acclCollInfo* coll = &ctx->collPool[i];
      // Take the claim under the lock every writer uses, not collPoolMutex. An
      // already-claimed slot belongs to a thread between acclShouldFinalize and
      // acclFreeColl, which releases the slot and its reference itself; touching
      // it here double-releases both. Read and set in one critical section so no
      // writer can claim a slot this drain has decided to release.
      pthread_mutex_lock(&coll->mutex);
      int claimed = coll->finalized;
      coll->finalized = 1;
      pthread_mutex_unlock(&coll->mutex);
      if (claimed) {
        // Its owner is between acclShouldFinalize and acclWriteRecord, and the
        // file closes below -- after which acclWriteRecord drops every write.
        // That record may never reach disk, so count it rather than let a run
        // that lost one still read as clean.
        ctx->inflightCollectives++;
        continue;
      }
      // Never reached its completion predicate — teardown skipped one or more of
      // its kernel-channel events. Count it so the loss is visible; no record is
      // emitted for it.
      ctx->leakedCollectives++;
      ctx->collPoolUsed[i] = 0;
      ctx->collPoolInUse--;
      __atomic_sub_fetch(&ctx->refCount, 1, __ATOMIC_SEQ_CST);
    }
  }
  pthread_mutex_unlock(&ctx->collPoolMutex);

  // Count, but deliberately do NOT release, proxy ops and steps still held at
  // finalize: an op or step whose stop never arrived. Every other op and step
  // is released at its own stop, so nothing here belongs to a coll the drain
  // above already handled.
  //
  // Draining them would be a use-after-free. Unlike the profiler thread's work
  // queue, which ncclProfilerThreadDestroy quiesces and purges by context
  // before we are called, proxy op and step callbacks are issued straight from
  // the proxy progress thread (src/plugin/profiler.cc:748,783,794,812,845), and
  // that thread is shared through comm->sharedRes: ncclProxyDestroy only tears
  // it down for the last comm using it, so a split-comm teardown finalizes this
  // context with events for it still in flight. Releasing their references here
  // could take refCount to zero and free the context under a live caller.
  //
  // So the reference stays, and whichever stop arrives last frees the context.
  // If a stop never arrives -- an aborted proxy thread -- this context is
  // retained for the life of the process. The cost is bounded: one
  // acclCommContext per affected communicator, and the output file is closed
  // below regardless, so no descriptor is held.
  pthread_mutex_lock(&ctx->collPoolMutex);
  int collHighWater = ctx->collPoolHighWater;
  pthread_mutex_unlock(&ctx->collPoolMutex);

  pthread_mutex_lock(&ctx->proxyOpPoolMutex);
  for (int i = 0; i < ACCL_PROXY_OP_POOL_SIZE; i++) {
    if (ctx->proxyOpPoolUsed[i]) ctx->outstandingProxyOps++;
  }
  int opHighWater = ctx->proxyOpPoolHighWater;
  pthread_mutex_unlock(&ctx->proxyOpPoolMutex);

  pthread_mutex_lock(&ctx->proxyStepPoolMutex);
  for (int i = 0; i < ACCL_PROXY_STEP_POOL_SIZE; i++) {
    if (ctx->proxyStepPoolUsed[i]) ctx->outstandingProxySteps++;
  }
  int stepHighWater = ctx->proxyStepPoolHighWater;
  pthread_mutex_unlock(&ctx->proxyStepPoolMutex);

  // Write the drop summary while the output file is still open, under the lock
  // acclWriteRecord uses, so the summary cannot land inside a record. The file
  // is closed by acclCtxUnref once the last reference goes away.
  pthread_mutex_lock(&ctx->outputMutex);
  if (ctx->outputFile) {
    // Emit the summary unconditionally, including on a clean run: a consumer
    // that finds no summary line cannot distinguish "nothing was lost" from
    // "the process died before finalize".
    uint64_t dOps   = __atomic_load_n(&ctx->droppedProxyOps, __ATOMIC_SEQ_CST);
    uint64_t dSteps = __atomic_load_n(&ctx->droppedProxySteps, __ATOMIC_SEQ_CST);
    uint64_t sSteps = __atomic_load_n(&ctx->staleProxySteps, __ATOMIC_SEQ_CST);
    // Complete only if nothing was lost anywhere. Proxy loss understates the
    // decomposition with no marker on the affected records, and ferror() is the
    // one place a discarded fprintf failure (ENOSPC, EIO) is still visible, so
    // both clear the flag.
    int writeError = ferror(ctx->outputFile) != 0;
    int complete = (ctx->droppedCollectives == 0 && ctx->leakedCollectives == 0 &&
                    ctx->inflightCollectives == 0 &&
                    dOps == 0 && dSteps == 0 && sSteps == 0 &&
                    ctx->outstandingProxyOps == 0 &&
                    ctx->outstandingProxySteps == 0 &&
                    !writeError);
    fprintf(ctx->outputFile,
      "{\"summary\":{\"dropped_collectives\":%lu,\"leaked_collectives\":%lu,"
      "\"inflight_collectives\":%lu,"
      "\"dropped_proxy_ops\":%lu,\"dropped_proxy_steps\":%lu,\"stale_proxy_steps\":%lu,"
      "\"outstanding_proxy_ops\":%lu,\"outstanding_proxy_steps\":%lu,"
      "\"write_error\":%s,"
      "\"coll_pool_size\":%d,\"proxy_op_pool_size\":%d,\"proxy_step_pool_size\":%d,"
      "\"coll_pool_high_water\":%d,\"proxy_op_pool_high_water\":%d,"
      "\"proxy_step_pool_high_water\":%d,\"complete\":%s}}\n",
      (unsigned long)ctx->droppedCollectives,
      (unsigned long)ctx->leakedCollectives,
      (unsigned long)ctx->inflightCollectives,
      (unsigned long)dOps, (unsigned long)dSteps, (unsigned long)sSteps,
      (unsigned long)ctx->outstandingProxyOps,
      (unsigned long)ctx->outstandingProxySteps,
      writeError ? "true" : "false",
      ACCL_COLL_POOL_SIZE, ACCL_PROXY_OP_POOL_SIZE, ACCL_PROXY_STEP_POOL_SIZE,
      collHighWater, opHighWater, stepHighWater,
      complete ? "true" : "false");
    fflush(ctx->outputFile);
    if (!complete) {
      ACCL_WARN("ACCL Profiler: rank=%d output INCOMPLETE: %lu collectives dropped "
                "(coll pool exhausted), %lu slots leaked (teardown-skipped kernel "
                "events), %lu collectives in flight at finalize (record may be "
                "missing), %lu proxy ops dropped, %lu proxy steps dropped, %lu proxy "
                "steps stale (parent slot reissued), %lu proxy ops and %lu proxy steps "
                "still outstanding, write_error=%d",
                ctx->rank, (unsigned long)ctx->droppedCollectives,
                (unsigned long)ctx->leakedCollectives,
                (unsigned long)ctx->inflightCollectives,
                (unsigned long)dOps, (unsigned long)dSteps, (unsigned long)sSteps,
                (unsigned long)ctx->outstandingProxyOps,
                (unsigned long)ctx->outstandingProxySteps, writeError);
    }
    if (writeError) {
      // Say it separately: when writes are failing the summary above may not
      // reach disk at all, so the log is the only channel left.
      ACCL_WARN("ACCL Profiler: rank=%d hit a write error on %s; the records on "
                "disk are truncated", ctx->rank, ctx->outputPath);
    }
    // Close here rather than leaving it to acclCtxUnref. A context held by an
    // outstanding proxy op or step is not freed at finalize and may never be,
    // so deferring would hold a descriptor for the life of the process -- and
    // descriptors, unlike the fixed-size context, are a shared process limit.
    // Nothing legitimate is lost: the summary above is the documented last line
    // of the file, so a record written after it would violate that contract,
    // and acclWriteRecord already drops writes once outputFile is NULL.
    fclose(ctx->outputFile);
    ctx->outputFile = NULL;
  }
  pthread_mutex_unlock(&ctx->outputMutex);

  // Drop the init reference. Outstanding proxy ops and steps hold their own, so
  // the context survives here exactly when one of them may still be delivered.
  acclCtxUnref(ctx);
  return ncclSuccess;
}

__hidden ncclResult_t acclPluginStartEvent(void* context, void** eHandle,
                                            ncclProfilerEventDescr_v5_t* eDescr) {
  if (!context || !eDescr) {
    *eHandle = NULL;
    return ncclSuccess;
  }

  struct acclCommContext* ctx = (struct acclCommContext*)context;

  if (eDescr->type == ncclProfileColl) {
    // Check message size filter
    size_t msgSize = (size_t)acclDatatypeSize(eDescr->coll.datatype) * eDescr->coll.count;
    if (msgSize < ctx->minMsgSize) {
      *eHandle = NULL;
      return ncclSuccess;
    }

    struct acclCollInfo* coll = acclAllocColl(ctx);
    if (!coll) {
      *eHandle = NULL;
      return ncclSuccess;
    }
    coll->type = ncclProfileColl;
    coll->func = eDescr->coll.func;
    coll->algo = eDescr->coll.algo;
    coll->proto = eDescr->coll.proto;
    coll->seqNumber = eDescr->coll.seqNumber;
    // eDescr->coll.nChannels is uint8_t (profiler_v5.h), but RCCL's
    // ncclTaskColl::nChannels is uint16_t (enqueue.cc) and MAXCHANNELS is 256 —
    // deliberately raised so NCCL_MAX_NCHANNELS=256 is a supported setting. A
    // 256-channel collective therefore cannot be expressed in the field, so RCCL
    // reports 0 for any count that does not fit, as a core from before that
    // mapping did by wrapping.
    //
    // 0 is not a child count, so wait for ACCL_MAX_CHANNELS instead. Erring high
    // only delays finalization: the slot stays allocated and is reclaimed by the
    // drain in acclPluginFinalize(). Erring low would satisfy
    // acclShouldFinalize() while the proxy thread is still delivering KernelCh
    // events into the slot, which this then frees and recycles — RCCL fires
    // coll-stop immediately after ncclProxyStart(), not after the collective
    // completes. Every count the field can hold, 255 included, is exact and is
    // taken literally.
    //
    // FIXME: Remove when Addon collectives gain KernelCh event support.
    // RCCL Addon collectives (DDA, GIN-SDMA) do not support KernelCh events and report nChannels=0, nWarps=0.
    // So if both nChannels=0 and nWarps=0, this is an Addon collective and the reported 0 is real:
    // it has no KernelCh children to wait for. Only the pair separates the two.
    bool isAddonCollective = (eDescr->coll.nChannels == 0 && eDescr->coll.nWarps == 0);
    bool countIsUnknown = (eDescr->coll.nChannels == 0 && !isAddonCollective);
    coll->nChannelsRaw = eDescr->coll.nChannels;
    coll->nChannels = countIsUnknown ? ACCL_MAX_CHANNELS : eDescr->coll.nChannels;
    coll->nKernelChExpected = coll->nChannels;
    coll->msgSizeBytes = msgSize;
    coll->tsCollStartUs = acclGetTimeUs();
    coll->commCtx = ctx;

    *eHandle = coll;
    return ncclSuccess;
  }

  if (eDescr->type == ncclProfileKernelCh) {
    if (!eDescr->parentObj) {
      *eHandle = NULL;
      return ncclSuccess;
    }
    uint64_t parentType = *(uint64_t*)eDescr->parentObj;
    if (parentType != ncclProfileColl) {
      *eHandle = NULL;
      return ncclSuccess;
    }

    struct acclCollInfo* coll = (struct acclCollInfo*)eDescr->parentObj;
    uint8_t chId = eDescr->kernelCh.channelId;
    if (chId >= ACCL_MAX_CHANNELS) {
      *eHandle = NULL;
      return ncclSuccess;
    }

    pthread_mutex_lock(&coll->mutex);
    struct acclKernelChInfo* kch = &coll->kernelCh[chId];
    uint64_t pTimer = eDescr->kernelCh.pTimer;
    if (kch->tsStartUs == 0) {
      kch->type = ncclProfileKernelCh;
      kch->parentObj = coll;
      kch->channelId = chId;
      kch->startGpuClk = pTimer;
      kch->tsStartUs = acclGetTimeUs();
    } else if (pTimer != 0 && (kch->startGpuClk == 0 || pTimer < kch->startGpuClk)) {
      // Another task of a fan-out launch on this channel: widen the span.
      kch->startGpuClk = pTimer;
    }
    coll->nKernelChStarted++;
    pthread_mutex_unlock(&coll->mutex);

    *eHandle = kch;
    return ncclSuccess;
  }

  if (eDescr->type == ncclProfileProxyOp) {
    // parentObj points to our acclCollInfo handle (or NULL for non-coll ops)
    struct acclCollInfo* parentColl = NULL;
    if (eDescr->parentObj) {
      uint64_t parentType = *(uint64_t*)eDescr->parentObj;
      if (parentType == ncclProfileColl) {
        parentColl = (struct acclCollInfo*)eDescr->parentObj;
      }
    }

    struct acclProxyOpInfo* op = acclAllocProxyOp(ctx);
    if (!op) {
      *eHandle = NULL;
      return ncclSuccess;
    }
    op->type = ncclProfileProxyOp;
    op->parentObj = parentColl;
    op->commCtx = ctx;
    if (parentColl) {
      pthread_mutex_lock(&parentColl->mutex);
      parentColl->nProxyOpsStarted++;
      pthread_mutex_unlock(&parentColl->mutex);
    }
    op->channelId = eDescr->proxyOp.channelId;
    op->peer = eDescr->proxyOp.peer;
    op->nSteps = eDescr->proxyOp.nSteps;
    op->chunkSize = eDescr->proxyOp.chunkSize;
    op->isSend = eDescr->proxyOp.isSend;
    op->tsStartUs = acclGetTimeUs();

    *eHandle = op;
    return ncclSuccess;
  }

  if (eDescr->type == ncclProfileProxyStep) {
    // parentObj points to our acclProxyOpInfo handle
    struct acclProxyStepInfo* step = acclAllocProxyStep(ctx);
    if (!step) {
      *eHandle = NULL;
      return ncclSuccess;
    }
    step->type = ncclProfileProxyStep;
    step->parentObj = eDescr->parentObj;
    step->commCtx = ctx;
    // Pin the parent's current tenancy: its slot can be freed and reissued
    // before this step stops, and only the generation separates the two.
    struct acclProxyOpInfo* parentOp = (struct acclProxyOpInfo*)eDescr->parentObj;
    if (parentOp) {
      pthread_mutex_lock(&parentOp->mutex);
      step->parentGen = parentOp->generation;
      pthread_mutex_unlock(&parentOp->mutex);
    }
    step->step = eDescr->proxyStep.step;
    step->tsStartUs = acclGetTimeUs();
    step->lastStateTs = step->tsStartUs;
    step->prevState = -1;

    *eHandle = step;
    return ncclSuccess;
  }

  if (eDescr->type == ncclProfileCollApi) {
    // Collective calls report one. The stub records it so a P2pApi event
    // starting inside can attach to it; nothing is allocated unless one does.
    struct acclCollApiStub* stub = &tlsCollApi;
    // A bracket still open here never got its stop. Abandon it without
    // touching its call: its communicator may be gone. The call is freed with
    // its context.
    stub->type = ncclProfileCollApi;
    stub->ctx = ctx;
    stub->ctxSerial = ctx->serial;
    stub->open = 1;
    stub->func = eDescr->collApi.func;
    stub->datatype = eDescr->collApi.datatype;
    stub->count = eDescr->collApi.count;
    stub->graphCaptured = eDescr->collApi.graphCaptured;
    stub->call = NULL;
    *eHandle = stub;
    return ncclSuccess;
  }

  if (eDescr->type == ncclProfileP2pApi) {
    // Only a Send/Recv posted inside an open CollApi bracket is part of a
    // fanned-out collective; a user's own Send/Recv stays unprofiled. The
    // serial tells this context from a freed one at the same address.
    struct acclCollApiStub* stub = &tlsCollApi;
    if (!stub->open || stub->ctx != ctx || stub->ctxSerial != ctx->serial ||
        (size_t)acclDatatypeSize(stub->datatype) * stub->count < ctx->minMsgSize) {
      *eHandle = NULL;
      return ncclSuccess;
    }
    pthread_mutex_lock(&ctx->apiMutex);
    struct acclFanoutCall* call = stub->call;
    if (!call) {
      call = acclAllocFanoutCall(ctx);
      if (call) {
        call->func = stub->func;
        call->datatype = stub->datatype;
        call->count = stub->count;
        call->graphCaptured = stub->graphCaptured;
        call->refCount = 1;  // the bracket's; released at CollApi stop
        stub->call = call;
      } else {
        // Its tasks will arrive with no parent and no record will be written.
        pthread_mutex_lock(&ctx->collPoolMutex);
        ctx->droppedCollectives++;
        pthread_mutex_unlock(&ctx->collPoolMutex);
        stub->open = 0;
      }
    }
    if (call) {
      // If the call's enqueue fails partway, RCCL discards the whole group before launch, so
      // none of its tasks starts a P2p event. These references then stay, and the call is
      // freed with its context; it writes no record and takes no pool slot.
      call->nTasks++;
      call->refCount++;  // this task's; released when its P2p event starts
    }
    pthread_mutex_unlock(&ctx->apiMutex);
    *eHandle = call;
    return ncclSuccess;
  }

  if (eDescr->type == ncclProfileP2p) {
    void* parent = eDescr->parentObj;
    if (!parent || *(uint64_t*)parent != ncclProfileP2pApi) {
      *eHandle = NULL;
      return ncclSuccess;
    }
    // With KernelCh enabled RCCL reports p2p.nChannels as the number of KernelCh
    // events this task will post, which is what completion has to count.
    *eHandle = acclJoinFanoutLaunch(ctx, (struct acclFanoutCall*)parent, eDescr->p2p.nChannels);
    return ncclSuccess;
  }

  *eHandle = NULL;
  return ncclSuccess;
}

__hidden ncclResult_t acclPluginStopEvent(void* eHandle) {
  if (!eHandle) return ncclSuccess;

  uint64_t type = *(uint64_t*)eHandle;

  if (type == ncclProfileCollApi) {
    // Close the bracket. Its reference on the fan-out call was what kept the
    // call alive while its tasks were still being posted.
    struct acclCollApiStub* stub = (struct acclCollApiStub*)eHandle;
    if (stub->open && stub->call) {
      struct acclCommContext* ctx = (struct acclCommContext*)stub->ctx;
      pthread_mutex_lock(&ctx->apiMutex);
      acclFanoutCallUnref(ctx, stub->call);
      pthread_mutex_unlock(&ctx->apiMutex);
    }
    stub->open = 0;
    stub->call = NULL;
    return ncclSuccess;
  }

  if (type == ncclProfileP2pApi) {
    // The task's reference lives until its P2p event starts, not until here.
    return ncclSuccess;
  }

  if (type == ncclProfileColl) {
    // Also the P2p stop of every task of a fan-out launch, which shares the slot.
    struct acclCollInfo* coll = (struct acclCollInfo*)eHandle;
    struct acclCommContext* ctx = (struct acclCommContext*)coll->commCtx;
    uint64_t now = acclGetTimeUs();

    pthread_mutex_lock(&coll->mutex);
    if (coll->finalized) {
      pthread_mutex_unlock(&coll->mutex);
      return ncclSuccess;
    }
    if (coll->isFanout && ++coll->nTasksStopped < coll->nTasksExpected) {
      pthread_mutex_unlock(&coll->mutex);
      return ncclSuccess;
    }
    coll->tsCollStopUs = now;
    coll->collStopped = 1;
    int shouldFinalize = acclShouldFinalize(coll);
    pthread_mutex_unlock(&coll->mutex);

    if (shouldFinalize) {
      acclFinalizeAndFree(ctx, coll);
    }
    return ncclSuccess;
  }

  if (type == ncclProfileKernelCh) {
    struct acclKernelChInfo* kch = (struct acclKernelChInfo*)eHandle;
    kch->tsStopUs = acclGetTimeUs();

    // Cleared when the slot is reissued, so a stop that arrives after its
    // parent completed is dropped here rather than charged to the collective
    // now holding the slot. See plugins/profiler/README.md for the one window
    // this does not cover.
    struct acclCollInfo* coll = (struct acclCollInfo*)kch->parentObj;
    if (!coll) return ncclSuccess;

    pthread_mutex_lock(&coll->mutex);
    coll->nKernelChCompleted++;
    int shouldFinalize = acclShouldFinalize(coll);
    pthread_mutex_unlock(&coll->mutex);

    if (shouldFinalize) {
      struct acclCommContext* ctx = (struct acclCommContext*)coll->commCtx;
      acclFinalizeAndFree(ctx, coll);
    }
    return ncclSuccess;
  }

  if (type == ncclProfileProxyOp) {
    struct acclProxyOpInfo* op = (struct acclProxyOpInfo*)eHandle;
    op->tsStopUs = acclGetTimeUs();

    struct acclCollInfo* coll = (struct acclCollInfo*)op->parentObj;
    struct acclCommContext* ctx = (struct acclCommContext*)op->commCtx;

    if (coll) {
      pthread_mutex_lock(&coll->mutex);
      if (coll->finalized) {
        pthread_mutex_unlock(&coll->mutex);
        acclFreeProxyOp(ctx, op);
        return ncclSuccess;
      }
      // Fold into the coll and free the slot now, not at finalize, which waits
      // on late KernelCh stops; RCCL stops all of an op's steps first (net.cc).
      pthread_mutex_lock(&op->mutex);
      if (op->isSend) {
        coll->nSendOps++;
        coll->sendGpuWaitUs += op->totalGpuWaitUs;
        coll->sendPeerWaitUs += op->totalPeerWaitUs;
        coll->sendNetworkUs += op->totalNetworkUs;
      } else {
        coll->nRecvOps++;
        coll->recvFlushUs += op->totalFlushUs;
        coll->recvGpuWaitUs += op->totalGpuRecvWaitUs;
        coll->recvNetworkUs += op->totalNetworkUs;
      }
      pthread_mutex_unlock(&op->mutex);
      coll->nProxyOpsCompleted++;
      int shouldFinalize = acclShouldFinalize(coll);
      pthread_mutex_unlock(&coll->mutex);
      acclFreeProxyOp(ctx, op);
      if (shouldFinalize) {
        acclFinalizeAndFree(ctx, coll);
      }
    } else {
      acclFreeProxyOp(ctx, op);
    }
    return ncclSuccess;
  }

  if (type == ncclProfileProxyStep) {
    struct acclProxyStepInfo* step = (struct acclProxyStepInfo*)eHandle;
    step->tsStopUs = acclGetTimeUs();
    // Close the last state: no further transition is announced, so the interval
    // from the last transition to the stop belongs to the state still in effect
    // (SendWait on the send side, RecvGPUWait on the recv side).
    acclProxyStepChargeState(step, step->prevState, step->tsStopUs - step->lastStateTs);
    step->prevState = -1;

    // Accumulate step timing into parent proxy op under lock, but only while
    // the op is still the tenant this step started under. The slot is freed
    // from three paths a step knows nothing about, so it can be reissued
    // first; charging a stale step to the new tenant is silent corruption of
    // an unrelated collective's decomposition, so drop it and count it.
    struct acclProxyOpInfo* op = (struct acclProxyOpInfo*)step->parentObj;
    int stale = 0;
    if (op) {
      pthread_mutex_lock(&op->mutex);
      if (op->generation == step->parentGen) {
        op->totalGpuWaitUs += step->gpuWaitUs;
        op->totalPeerWaitUs += step->peerWaitUs;
        op->totalNetworkUs += step->sendWaitUs + step->recvWaitUs;
        op->totalFlushUs += step->flushWaitUs;
        op->totalGpuRecvWaitUs += step->gpuRecvWaitUs;
        op->stepsCompleted++;
      } else {
        stale = 1;
      }
      pthread_mutex_unlock(&op->mutex);
    }

    struct acclCommContext* ctx = (struct acclCommContext*)step->commCtx;
    if (stale) __atomic_add_fetch(&ctx->staleProxySteps, 1, __ATOMIC_SEQ_CST);
    acclFreeProxyStep(ctx, step);
    return ncclSuccess;
  }

  return ncclSuccess;
}

__hidden ncclResult_t acclPluginRecordEventState(void* eHandle,
                                                  ncclProfilerEventState_v5_t eState,
                                                  ncclProfilerEventStateArgs_v5_t* eStateArgs) {
  if (!eHandle) return ncclSuccess;

  uint64_t type = *(uint64_t*)eHandle;

  if (type == ncclProfileKernelCh && (int)eState == (int)ncclProfilerKernelChStop) {
    struct acclKernelChInfo* kch = (struct acclKernelChInfo*)eHandle;
    struct acclCollInfo* coll = (struct acclCollInfo*)kch->parentObj;
    if (eStateArgs && coll) {
      // Latest wins: on a fan-out launch several events share this channel slot.
      uint64_t pTimer = eStateArgs->kernelCh.pTimer;
      pthread_mutex_lock(&coll->mutex);
      if (pTimer > kch->stopGpuClk) kch->stopGpuClk = pTimer;
      pthread_mutex_unlock(&coll->mutex);
    }
    return ncclSuccess;
  }

  // ProxyStep state transitions — accumulate time per state
  if (type == ncclProfileProxyStep) {
    struct acclProxyStepInfo* step = (struct acclProxyStepInfo*)eHandle;
    // RCCL signals a state on ENTRY, so the interval that just closed was spent
    // in step->prevState, not eState. Confirmed against the emission sites in
    // src/transport/net.cc and against plugins/profiler/example, whose spans run
    // ts(state) -> ts(next state). The final interval is charged at step stop.
    uint64_t now = acclGetTimeUs();
    acclProxyStepChargeState(step, step->prevState, now - step->lastStateTs);
    step->lastStateTs = now;
    step->prevState = (int)eState;
    return ncclSuccess;
  }

  return ncclSuccess;
}

// ============================================================================
// Plugin export — v5 interface (compatible with RCCL on ROCm)
// ============================================================================
ncclProfiler_v5_t ncclProfiler_v5 = {
  "ACCL-Profiler",
  acclPluginInit,
  acclPluginStartEvent,
  acclPluginStopEvent,
  acclPluginRecordEventState,
  acclPluginFinalize,
};
