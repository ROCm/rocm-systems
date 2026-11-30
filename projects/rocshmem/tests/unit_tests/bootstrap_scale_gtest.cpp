/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *****************************************************************************/

/*
 * Bootstrap scale measurement (manual; disabled by default).
 *
 * TcpBootstrap is CPU-only, so N ranks can be simulated as N threads in one
 * process, without GPUs. Each "rank" runs the real init path
 * (TcpBootstrap::initialize: root check-in, ring setup, address allGather),
 * then a barrier and one point-to-point ring exchange, with and without a
 * PSK. Reports the slowest rank's initialize() time, which is what the
 * ROCSHMEM_BOOTSTRAP_TIMEOUT (default 5 s) bounds.
 *
 *   rocshmem_unit_tests --gtest_also_run_disabled_tests \
 *       --gtest_filter='*BootstrapScale*'
 *   BOOTSTRAP_SCALE_RANKS=8,64,256,512   (default)
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "bootstrap/bootstrap.hpp"
#include "bootstrap/socket.hpp"
#include "bootstrap/tls.hpp"

using namespace rocshmem;

namespace {

std::vector<int> rankCounts() {
  const char* env = std::getenv("BOOTSTRAP_SCALE_RANKS");
  std::stringstream ss(env ? env : "8,64,256,512");
  std::vector<int> out;
  for (std::string tok; std::getline(ss, tok, ',');) out.push_back(std::stoi(tok));
  return out;
}

struct Result {
  double maxInitSec = 0;
  double totalSec = 0;
};

Result runJob(int nRanks) {
  rocshmem_uniqueid_t uid = TcpBootstrap::createUniqueId();
  std::vector<double> initSec(nRanks, 0);
  std::atomic<int> finished{0};
  auto t0 = std::chrono::steady_clock::now();

  std::vector<std::thread> ranks;
  ranks.reserve(nRanks);
  for (int r = 0; r < nRanks; r++) {
    ranks.emplace_back([&, r]() {
      TcpBootstrap boot(r, nRanks);
      auto start = std::chrono::steady_clock::now();
      boot.initialize(uid, /*timeoutSec=*/300);  // measure, don't fail, at large N
      initSec[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      boot.barrier();
      // One p2p ring step: exercises on-demand peer connections.
      int token = r, got = -1;
      boot.send(&token, sizeof(token), (r + 1) % nRanks, 0);
      boot.recv(&got, sizeof(got), (r + nRanks - 1) % nRanks, 0);
      EXPECT_EQ(got, (r + nRanks - 1) % nRanks);
      boot.barrier();
      // Keep every rank alive until all are done, so no socket closes under a
      // peer that is still reading.
      finished.fetch_add(1);
      while (finished.load() < nRanks) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    });
  }
  for (auto& t : ranks) t.join();

  Result res;
  res.maxInitSec = *std::max_element(initSec.begin(), initSec.end());
  res.totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

}  // namespace

TEST(BootstrapScale, DISABLED_InitTimeWithAndWithoutPsk) {
  const bool tlsAvailable = tls::available();
  std::printf("\n%8s %14s %14s %14s %14s\n", "ranks", "plain init(s)", "psk init(s)", "plain total(s)",
              "psk total(s)");
  for (int n : rankCounts()) {
    tls::setPsk(nullptr);
    Result plain = runJob(n);
    Result psk;
    if (tlsAvailable) {
      ASSERT_EQ(tls::setPsk("bootstrap-scale-test-psk-at-least-32-bytes"), tls::Status::Ok);
      psk = runJob(n);
      tls::setPsk(nullptr);
    }
    if (tlsAvailable) {
      std::printf("%8d %14.3f %14.3f %14.3f %14.3f\n", n, plain.maxInitSec, psk.maxInitSec, plain.totalSec,
                  psk.totalSec);
    } else {  // no TLS backend in this build
      std::printf("%8d %14.3f %14s %14.3f %14s\n", n, plain.maxInitSec, "n/a", plain.totalSec, "n/a");
    }
    std::fflush(stdout);
  }
}

/*
 * Live listeners for a manual security audit (disabled by default).
 *
 * Brings up a 2-rank TLS bootstrap (ranks as threads), prints the root
 * listener address, signals AUDIT_READY, and holds the bootstrap open for
 * BOOTSTRAP_AUDIT_SECONDS (default 30) so external tools can probe the
 * process's listeners. Afterwards the ranks must still complete a p2p
 * exchange and barrier, proving the probes did not disturb the job.
 *
 *   BOOTSTRAP_AUDIT_PSK=<secret, >= 32 bytes> rocshmem_unit_tests \
 *       --gtest_also_run_disabled_tests --gtest_filter='*LiveListenersForAudit*'
 * See ~/peer-auth/test-scripts/probe_live.sh for the probes.
 */
TEST(BootstrapScale, DISABLED_LiveListenersForAudit) {
  const char* psk = std::getenv("BOOTSTRAP_AUDIT_PSK");
  ASSERT_NE(psk, nullptr) << "set BOOTSTRAP_AUDIT_PSK";
  const char* secs = std::getenv("BOOTSTRAP_AUDIT_SECONDS");
  const int holdSeconds = secs ? std::atoi(secs) : 30;
  ASSERT_TRUE(tls::available());
  ASSERT_EQ(tls::setPsk(psk), tls::Status::Ok);

  constexpr int nRanks = 2;
  rocshmem_uniqueid_t uid = TcpBootstrap::createUniqueId();
  {
    // UniqueIdInternal layout: uint64_t magic, then SocketAddress (root listener).
    SocketAddress root;
    std::memcpy(&root, uid.data() + sizeof(uint64_t), sizeof(root));
    char line[SOCKET_NAME_MAXLEN + 1];
    std::printf("AUDIT_ROOT_LISTENER %s\n", SocketToString(&root, line, sizeof(line)));
  }
  std::atomic<int> ready{0}, healthy{0};
  std::vector<std::thread> ranks;
  for (int r = 0; r < nRanks; r++) {
    ranks.emplace_back([&, r]() {
      TcpBootstrap boot(r, nRanks);
      boot.initialize(uid, /*timeoutSec=*/60);
      boot.barrier();
      if (ready.fetch_add(1) + 1 == nRanks) {
        std::printf("AUDIT_READY %d %d\n", static_cast<int>(getpid()), holdSeconds);
        std::fflush(stdout);
      }
      std::this_thread::sleep_for(std::chrono::seconds(holdSeconds));
      int token = r, got = -1;
      boot.send(&token, sizeof(token), (r + 1) % nRanks, 7);
      boot.recv(&got, sizeof(got), (r + nRanks - 1) % nRanks, 7);
      boot.barrier();
      if (got == (r + nRanks - 1) % nRanks) healthy.fetch_add(1);
      boot.barrier();
    });
  }
  for (auto& t : ranks) t.join();
  tls::setPsk(nullptr);
  EXPECT_EQ(healthy.load(), nRanks) << "bootstrap unhealthy after probes";
  std::printf("AUDIT_DONE healthy=%d/%d\n", healthy.load(), nRanks);
}
