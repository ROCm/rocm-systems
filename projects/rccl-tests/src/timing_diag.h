/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
// Opt-in timing diagnostics, enabled by RCCL_TESTS_TIMING_DIAG=<dir>. Timed regions only take
// clock reads; records are buffered and written per rank at exit.
#ifndef RCCL_TESTS_TIMING_DIAG_H_
#define RCCL_TESTS_TIMING_DIAG_H_

#include <fcntl.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#ifdef MPI_SUPPORT
#include "mpi.h"
#endif

namespace timing_diag {

inline int64_t nowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

struct Record {
  int call;            // BenchTime call index on this thread
  int thread;
  int gpu;
  int inPlace;
  size_t bytes;
  int iters;           // measured ops = iters*aggIters
  int timerMode;
  int64_t barEnter, barExit, injectEnd, timerStart, enqueued, complete;
  int64_t injectNs;    // actual injected delay (0 if none)
  double hostPerOpUs;  // local host-timer duration per op, before rank aggregation
  double gpuPerOpUs;   // local GPU-event duration per op (timer 1/2), else -1
  double leadinUs;     // lead-in: GPU events (timer 2), host span incl. sync (timer 3), else -1
  double reportedUs;   // value after the rank statistic, as printed
};

struct ClockSample {
  int rank;
  int64_t offsetNs;
  int64_t rttNs;
};

struct State {
  const char* dir = nullptr;
  int rank = 0;
  int nranks = 1;
  int localRank = 0;
  int injectRank = -1;
  int64_t injectNs = 0;
  std::mutex lock;  // guards recs: every -t thread records
  std::vector<Record> recs;
  std::vector<ClockSample> clkBegin, clkEnd;
  int64_t clkBeginT = 0, clkEndT = 0;
};

inline State& st() {
  static State s;
  return s;
}
inline bool enabled() { return st().dir != nullptr; }
inline void stamp(int64_t& t) {
  if (enabled()) t = nowNs();
}

// One ping-pong sample: peer clock offset vs ours; |error| <= rtt/2.
inline ClockSample offsetSample(int rank, int64_t t0, int64_t tPeer, int64_t t1) {
  return {rank, tPeer - (t0 + t1) / 2, t1 - t0};
}

// "0-3,8" style list of the CPUs in set.
inline std::string cpuList(const cpu_set_t& set) {
  std::string out;
  for (int c = 0; c < CPU_SETSIZE; c++) {
    if (!CPU_ISSET(c, &set)) continue;
    int e = c;
    while (e + 1 < CPU_SETSIZE && CPU_ISSET(e + 1, &set)) e++;
    if (!out.empty()) out += ",";
    out += (e == c) ? std::to_string(c) : std::to_string(c) + "-" + std::to_string(e);
    c = e;
  }
  return out;
}

// Collective under MPI: all ranks must call it, and diagnostics are on only if every rank set the env.
// allowed=false (graph mode: the replay has its own barrier and timer reset) turns them off.
// commRanks bounds RCCL_TESTS_INJECT_RANK, which names a communicator rank (one per thread's first GPU).
inline void init(int rank, int nranks, int localRank, bool allowed = true, int commRanks = 0) {
  if (commRanks <= 0) commRanks = nranks;
  State& s = st();
  s.dir = getenv("RCCL_TESTS_TIMING_DIAG");
  if (s.dir && !*s.dir) s.dir = nullptr;
  const bool requested = s.dir != nullptr;
  if (!allowed) s.dir = nullptr;
#ifdef MPI_SUPPORT
  int anyMissing = s.dir ? 0 : 1;
  int firstSet = s.dir ? rank : nranks;
  MPI_Allreduce(MPI_IN_PLACE, &anyMissing, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &firstSet, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (anyMissing && s.dir) {
    if (rank == firstSet) fprintf(stderr, "timing_diag: RCCL_TESTS_TIMING_DIAG not set on all ranks, disabled\n");
    s.dir = nullptr;
  }
#endif
  if (requested && !allowed) fprintf(stderr, "timing_diag: rank %d: not supported with -G, disabled\n", rank);
  s.rank = rank;
  s.nranks = nranks;
  s.localRank = localRank;
  // Delay injection is recorded, so it only applies with diagnostics on.
  const char* r = getenv("RCCL_TESTS_INJECT_RANK");
  const char* d = getenv("RCCL_TESTS_INJECT_DELAY_US");
  if (!s.dir || !r || !d) return;
  char* end = nullptr;
  long ir = strtol(r, &end, 10);
  double us = atof(d);
  if (end == r || *end || ir < 0 || ir >= commRanks || !std::isfinite(us) || us < 0 || us > 1e7) {
    fprintf(stderr, "timing_diag: rank %d: need RCCL_TESTS_INJECT_RANK in [0, %d) and RCCL_TESTS_INJECT_DELAY_US in "
                    "[0, 1e7], injection disabled\n", rank, commRanks);
    return;
  }
  s.injectRank = (int)ir;
  s.injectNs = (int64_t)(us * 1000.0);
}

// Busy-wait if commRank (the calling thread's communicator rank) is the selected one; returns the actual delay.
inline int64_t inject(int commRank) {
  State& s = st();
  if (commRank != s.injectRank || s.injectNs <= 0) return 0;
  int64_t t0 = nowNs(), t;
  do {
    t = nowNs();
  } while (t - t0 < s.injectNs);
  return t - t0;
}

inline void push(const Record& r) {
  State& s = st();
  std::lock_guard<std::mutex> g(s.lock);
  s.recs.push_back(r);
}

#ifdef MPI_SUPPORT
// Offset of each rank's clock vs rank 0, keeping the min-RTT of K ping-pongs.
inline void clockSync(std::vector<ClockSample>& out, int64_t& when) {
  constexpr int kPings = 200;
  constexpr int kPingTag = 77;
  constexpr int kPongTag = 78;
  State& s = st();
  out.clear();
  MPI_Barrier(MPI_COMM_WORLD);
  when = nowNs();
  for (int r = 1; r < s.nranks; r++) {
    if (s.rank == 0) {
      ClockSample best = {r, 0, INT64_MAX};
      for (int k = 0; k < kPings; k++) {
        int64_t t0 = nowNs(), tr;
        MPI_Send(&t0, 1, MPI_INT64_T, r, kPingTag, MPI_COMM_WORLD);
        MPI_Recv(&tr, 1, MPI_INT64_T, r, kPongTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        ClockSample c = offsetSample(r, t0, tr, nowNs());
        if (c.rttNs < best.rttNs) best = c;
      }
      out.push_back(best);
    } else if (s.rank == r) {
      for (int k = 0; k < kPings; k++) {
        int64_t t0;
        MPI_Recv(&t0, 1, MPI_INT64_T, 0, kPingTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        int64_t tr = nowNs();
        MPI_Send(&tr, 1, MPI_INT64_T, 0, kPongTag, MPI_COMM_WORLD);
      }
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
}
#endif

inline void begin() {
#ifdef MPI_SUPPORT
  if (enabled()) clockSync(st().clkBegin, st().clkBeginT);
#endif
}

// Opens <dir>/<name>; nullptr (with a warning) if the path does not fit or cannot be opened.
inline FILE* openOut(const char* name) {
  char path[1024];
  int n = snprintf(path, sizeof(path), "%s/%s", st().dir, name);
  // O_NOFOLLOW: never write through a symlink planted in a shared directory.
  int fd = (n > 0 && n < (int)sizeof(path)) ? open(path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0644) : -1;
  FILE* f = fd >= 0 ? fdopen(fd, "w") : nullptr;
  if (!f && fd >= 0) close(fd);
  if (!f) fprintf(stderr, "timing_diag: cannot write %s/%s\n", st().dir, name);
  return f;
}

inline void finish() {
  State& s = st();
  if (!enabled()) return;
#ifdef MPI_SUPPORT
  clockSync(s.clkEnd, s.clkEndT);
#endif
  char host[256] = {0};
  gethostname(host, sizeof(host) - 1);
  cpu_set_t set;
  CPU_ZERO(&set);
  sched_getaffinity(0, sizeof(set), &set);
  char name[32];
  snprintf(name, sizeof(name), "rank%04d.csv", s.rank);
  if (FILE* f = openOut(name)) {
    int gpu = s.recs.empty() ? -1 : s.recs[0].gpu;
    fprintf(f, "#meta,rank=%d,nranks=%d,host=%s,localRank=%d,gpu=%d,pid=%d,cpus=%s,injectRank=%d,injectNs=%lld\n",
            s.rank, s.nranks, host, s.localRank, gpu, (int)getpid(), cpuList(set).c_str(), s.injectRank,
            (long long)s.injectNs);
    fprintf(f, "call,thread,gpu,inPlace,bytes,iters,timer,barEnter,barExit,injectEnd,timerStart,enqueued,complete,"
               "injectNs,hostPerOpUs,gpuPerOpUs,leadinUs,reportedUs\n");
    for (auto& r : s.recs) {
      fprintf(f, "%d,%d,%d,%d,%zu,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%.4f,%.4f,%.4f,%.4f\n",
              r.call, r.thread, r.gpu, r.inPlace, r.bytes, r.iters, r.timerMode, (long long)r.barEnter,
              (long long)r.barExit, (long long)r.injectEnd, (long long)r.timerStart, (long long)r.enqueued,
              (long long)r.complete, (long long)r.injectNs, r.hostPerOpUs, r.gpuPerOpUs, r.leadinUs,
              r.reportedUs);
    }
    fclose(f);
  }
  if (s.rank != 0) return;
  if (FILE* f = openOut("clock.csv")) {
    fprintf(f, "phase,t0Ns,rank,offsetNs,rttNs\n");
    for (auto& c : s.clkBegin) {
      fprintf(f, "begin,%lld,%d,%lld,%lld\n", (long long)s.clkBeginT, c.rank, (long long)c.offsetNs,
              (long long)c.rttNs);
    }
    for (auto& c : s.clkEnd) {
      fprintf(f, "end,%lld,%d,%lld,%lld\n", (long long)s.clkEndT, c.rank, (long long)c.offsetNs,
              (long long)c.rttNs);
    }
    fclose(f);
  }
}

}  // namespace timing_diag

#endif  // RCCL_TESTS_TIMING_DIAG_H_
