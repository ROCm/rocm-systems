/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/ras/ras.cc. The suite executes every source line
// and function; branch-heavy network state machines retain intentionally
// unexercised combinations that require integration coverage. External network,
// peer, collective, client, socket-pair, and event-loop operations are TU-local
// seams because this is their sole test consumer.

#include <poll.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "comm.h"
#include "fakes/ras_net_fakes.h"
#include "fakes/ras_client_support_fakes.h"
#include "fakes/ras_message_fakes.h"
#include "fakes/ras_message_test_support.h"
#include "fakes/ras_registry_test_support.h"
#include "fakes/nccl_fakes.h"
#include "fakes/os_fakes.h"
#include "fakes/param_redirect.h"
#include "fakes/ras_fakes.h"
#include "fakes/ras_param_fakes.h"
#include "fakes/signature-drift.h"
#include "fakes/socket_fakes.h"
#include "os_socket_pair.h"
#include "ras/ras_internal.h"
#include "socket.h"

int RasTestPoll(struct pollfd*, nfds_t, int);
int RasTestClose(int);
int RasTestAtexit(void (*)(void));
uint64_t RasTestClockNano();
void RasTestDiagnosticsGpuInit();

// Redirect the process-wide APIs used by ras.cc before including that file,
// then restore their real names immediately afterward. Every header that uses
// the symbols below must stay above this guard-less macro block.
#define poll RasTestPoll
#define close RasTestClose
#define atexit RasTestAtexit
#define clockNano RasTestClockNano
#define rasDiagnosticsContextInit RasTestDiagnosticsContextInit
#define rasDiagnosticsGpuInit RasTestDiagnosticsGpuInit

namespace {

std::atomic<bool> g_initComplete{false};

}  // namespace

#include RAS_CC_PATH

#undef atexit
#undef close
#undef clockNano
#undef poll
#undef rasDiagnosticsContextInit
#undef rasDiagnosticsGpuInit

namespace {

ncclResult_t g_socketInitResult = ncclSuccess;
ncclResult_t g_socketListenResult = ncclSuccess;
ncclResult_t g_socketPairCreateResult = ncclSuccess;
ncclResult_t g_pairWriteResult = ncclSuccess;
ncclResult_t g_pairReadResult = ncclSuccess;
size_t g_pairChunk = SIZE_MAX;
std::vector<char> g_pairBytes;
size_t g_pairReadPos = 0;
int g_socketPairCloseCalls = 0;
int g_socketCloseCalls = 0;
int g_closeCalls = 0;
int g_atexitCalls = 0;
int g_pollCalls = 0;
std::function<int(struct pollfd*, nfds_t, int)> g_poll = [](struct pollfd*, nfds_t, int) { return 0; };
ASSERT_HOOK_MATCHES_PROD(g_poll, ::poll);
#undef ASSERT_HOOK_MATCHES_PROD
int g_localAddRanksCalls = 0;
rasRankInit* g_localAddRanksLast = nullptr;
int g_localAddRanksLastCount = 0;
ncclResult_t g_localAddRanksResult = ncclSuccess;
int g_cleanupCalls[4] = {};
int g_diagnosticsLoadCalls = 0;
ncclResult_t g_localRunDiagResult = ncclSuccess;
int g_localRunDiagCalls = 0;
int g_profilerMask = -1;
ncclSocketPairDescriptor g_lastPairWriteDescriptor = NCCL_SOCKET_PAIR_INVALID;
ncclSocketPairDescriptor g_lastPairReadDescriptor = NCCL_SOCKET_PAIR_INVALID;
rasDiagnosticsContext g_lastRunDiagContext{};
void ResetWholeFileSeams();

void SetPairNotification(const rasNotification& msg) {
  const char* bytes = reinterpret_cast<const char*>(&msg);
  g_pairBytes.assign(bytes, bytes + sizeof(msg));
  g_pairReadPos = 0;
}

void SetPairNotification(rasNotificationType type) {
  rasNotification msg{};
  msg.type = type;
  SetPairNotification(msg);
}

void InitPollFds(int count) {
  rasPfds = static_cast<pollfd*>(std::calloc(count, sizeof(*rasPfds)));
  ASSERT_NE(nullptr, rasPfds);
  nRasPfds = count;
  for (int i = 0; i < count; ++i) rasPfds[i].fd = NCCL_INVALID_SOCKET;
}

void ExpectCommInitCleanupRan() {
  EXPECT_EQ(1, g_socketPairCloseCalls);
  EXPECT_EQ(1, g_closeCalls);
  EXPECT_EQ(1, g_socketCloseCalls);
  EXPECT_EQ(0, g_atexitCalls);
  EXPECT_FALSE(rasInitialized);
}

class RasMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    ResetNcclFakes();
    ResetWholeFileSeams();
    g_initComplete.store(false, std::memory_order_relaxed);
    rasInitialized = false;
    rasInitRefCount = 0;
    rasNotificationPipe[0] = rasNotificationPipe[1] = NCCL_SOCKET_PAIR_INVALID;
    ras_test::ResetNcclComms();
    std::free(rasPfds);
    rasPfds = nullptr;
    nRasPfds = 0;
    std::memset(&rasNetListeningSocket, 0, sizeof(rasNetListeningSocket));
  }

  void TearDown() override {
    if (rasThread.joinable()) rasThread.join();
    std::free(rasPfds);
    rasPfds = nullptr;
    nRasPfds = 0;
    ras_test::ResetNcclComms();
    rasInitialized = false;
    rasInitRefCount = 0;
    ResetWholeFileSeams();
    ResetSocketFakes();
    ResetOsFakes();
  }
};

}  // namespace

TEST_F(RasMicrotest, CommInitAlreadyInitializedRegistersCommAndCopiesListeningAddress) {
  rasInitialized = true;
  rasNetListeningSocket.addr.sin.sin_family = AF_INET;
  rasNetListeningSocket.addr.sin.sin_port = htons(4321);
  auto comm = std::make_unique<ncclComm>();
  rasRankInit rank{};
  ASSERT_EQ(ncclSuccess, ncclRasCommInit(comm.get(), &rank));
  EXPECT_EQ(1, rasInitRefCount);
  EXPECT_EQ(RAS_INCREMENT * 8, nNcclComms);
  EXPECT_EQ(comm.get(), ncclComms[0]);
  EXPECT_FALSE(ncclCommsSorted);
  EXPECT_EQ(htons(4321), rank.addr.sin.sin_port);
}

TEST_F(RasMicrotest, CommInitAlreadyInitializedAcceptsNullRank) {
  rasInitialized = true;
  auto comm = std::make_unique<ncclComm>();
  ASSERT_EQ(ncclSuccess, ncclRasCommInit(comm.get(), nullptr));
  EXPECT_EQ(1, rasInitRefCount);
  EXPECT_EQ(comm.get(), ncclComms[0]);
}

TEST_F(RasMicrotest, CommInitReusesVacantCommSlot) {
  rasInitialized = true;
  auto incumbent = std::make_unique<ncclComm>();
  auto newcomer = std::make_unique<ncclComm>();
  ras_test::InstallNcclComms({incumbent.get(), nullptr});
  rasRankInit rank{};
  ASSERT_EQ(ncclSuccess, ncclRasCommInit(newcomer.get(), &rank));
  EXPECT_EQ(newcomer.get(), ncclComms[1]);
  EXPECT_EQ(2, nNcclComms);
}

TEST_F(RasMicrotest, CommInitGrowthPreservesRegisteredComms) {
  rasInitialized = true;
  auto first = std::make_unique<ncclComm>();
  auto second = std::make_unique<ncclComm>();
  auto newcomer = std::make_unique<ncclComm>();
  ras_test::InstallNcclComms({first.get(), second.get()});
  rasRankInit rank{};
  ASSERT_EQ(ncclSuccess, ncclRasCommInit(newcomer.get(), &rank));
  EXPECT_EQ(first.get(), ncclComms[0]);
  EXPECT_EQ(second.get(), ncclComms[1]);
  EXPECT_EQ(newcomer.get(), ncclComms[2]);
  EXPECT_GT(nNcclComms, 2);
}

TEST_F(RasMicrotest, CommInitSocketInitFailureRunsCleanup) {
  g_socketInitResult = ncclSystemError;
  auto comm = std::make_unique<ncclComm>();
  rasRankInit rank{};
  rank.addr.sin.sin_family = AF_INET;
  EXPECT_EQ(ncclSystemError, ncclRasCommInit(comm.get(), &rank));
  ExpectCommInitCleanupRan();
}

TEST_F(RasMicrotest, CommInitListenFailureRunsCleanup) {
  g_socketListenResult = ncclSystemError;
  auto comm = std::make_unique<ncclComm>();
  rasRankInit rank{};
  rank.addr.sin.sin_family = AF_INET6;
  EXPECT_EQ(ncclSystemError, ncclRasCommInit(comm.get(), &rank));
  ExpectCommInitCleanupRan();
}

TEST_F(RasMicrotest, CommInitSocketPairFailureRunsCleanup) {
  g_socketPairCreateResult = ncclSystemError;
  auto comm = std::make_unique<ncclComm>();
  rasRankInit rank{};
  rank.addr.sin.sin_family = AF_INET;
  EXPECT_EQ(ncclSystemError, ncclRasCommInit(comm.get(), &rank));
  ExpectCommInitCleanupRan();
}

TEST_F(RasMicrotest, CommInitColdSuccessStartsThreadAndPublishesAddress) {
  SetPairNotification(RAS_TERMINATE);
  g_poll = [](pollfd* fds, nfds_t, int) {
    while (!g_initComplete.load(std::memory_order_acquire)) std::this_thread::yield();
    fds[0].revents = POLLIN;
    return 1;
  };

  auto comm = std::make_unique<ncclComm>();
  rasRankInit rank{};
  rank.addr.sin.sin_family = AF_INET6;
  ncclResult_t result = ncclRasCommInit(comm.get(), &rank);
  g_initComplete.store(true, std::memory_order_release);
  ASSERT_EQ(ncclSuccess, result);
  ASSERT_TRUE(rasThread.joinable());
  rasThread.join();
  EXPECT_EQ(1, g_atexitCalls);
  EXPECT_EQ(1, g_pollCalls);
  EXPECT_EQ(0, rasInitRefCount);
  EXPECT_FALSE(rasInitialized);
  EXPECT_EQ(0, g_diagnosticsLoadCalls);
}

TEST_F(RasMicrotest, CommInitColdSuccessLoadsDiagnosticsWhenEnabled) {
  g_loadParam = [](const char* name, int64_t defaultValue) {
    return std::strcmp(name, "RUN_RAS_DIAGNOSTICS") == 0 ? int64_t{1} : defaultValue;
  };
  SetPairNotification(RAS_TERMINATE);
  g_poll = [](pollfd* fds, nfds_t, int) {
    while (!g_initComplete.load(std::memory_order_acquire)) std::this_thread::yield();
    fds[0].revents = POLLIN;
    return 1;
  };

  auto comm = std::make_unique<ncclComm>();
  rasRankInit rank{};
  rank.addr.sin.sin_family = AF_INET;
  ncclResult_t result = ncclRasCommInit(comm.get(), &rank);
  g_initComplete.store(true, std::memory_order_release);
  ASSERT_EQ(ncclSuccess, result);
  ASSERT_TRUE(rasThread.joinable());
  rasThread.join();
  EXPECT_EQ(1, g_diagnosticsLoadCalls);
}

TEST_F(RasMicrotest, CommInitAlreadyInitializedDoesNotReloadDiagnostics) {
  g_loadParam = [](const char* name, int64_t defaultValue) {
    return std::strcmp(name, "RUN_RAS_DIAGNOSTICS") == 0 ? int64_t{1} : defaultValue;
  };
  rasInitialized = true;
  auto comm = std::make_unique<ncclComm>();
  ASSERT_EQ(ncclSuccess, ncclRasCommInit(comm.get(), nullptr));
  EXPECT_EQ(0, g_diagnosticsLoadCalls);
}

TEST_F(RasMicrotest, CommFiniUninitializedIsNoOp) {
  auto comm = std::make_unique<ncclComm>();
  EXPECT_EQ(ncclSuccess, ncclRasCommFini(comm.get()));
  EXPECT_EQ(0, rasInitRefCount);
}

TEST_F(RasMicrotest, CommFiniRemovesMatchingCommAndDropsReference) {
  rasInitialized = true;
  rasInitRefCount = 1;
  auto first = std::make_unique<ncclComm>();
  auto second = std::make_unique<ncclComm>();
  ras_test::InstallNcclComms({first.get(), second.get()});
  ncclCommsSorted = true;
  EXPECT_EQ(ncclSuccess, ncclRasCommFini(second.get()));
  EXPECT_EQ(first.get(), ncclComms[0]);
  EXPECT_EQ(nullptr, ncclComms[1]);
  EXPECT_FALSE(ncclCommsSorted);
  EXPECT_EQ(0, rasInitRefCount);
}

struct DiagInitComm {
  std::unique_ptr<ncclComm> owner = std::make_unique<ncclComm>();
  ncclComm& comm = *owner;
  ncclPeerInfo peer{};
  uint32_t abortFlag = 0;
  rasDiagnosticsContext ctx{};

  explicit DiagInitComm(uint32_t generation = 1) {
    comm.commHash = 0x99;
    comm.abortFlag = &abortFlag;
    comm.peerInfo = &peer;
    comm.peerInfoValid = true;
    peer.rasDiagGeneration = generation;
    ctx.hasCommFilter = true;
    ctx.commFilter.commHash = comm.commHash;
    ctx.generation = generation;
  }
};

TEST_F(RasMicrotest, DiagInitWaitWithoutExpectReturnsImmediately) {
  g_rasTimeoutFactorNs = [](int64_t) -> int64_t { return 60 * CLOCK_UNITS_PER_SEC; };
  DiagInitComm c;
  const auto start = std::chrono::steady_clock::now();
  ncclRasCommWaitDiagnostics(&c.comm);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(1));
}

TEST_F(RasMicrotest, DiagInitMissingDeliveryDoesNotWaitForCollectionTimeout) {
  DiagInitComm c, unrelated(2);
  ras_test::InstallNcclComms({&c.comm});
  g_rasTimeoutFactorNs = [](int64_t) -> int64_t { return 5 * CLOCK_UNITS_PER_SEC; };
  ncclRasCommExpectDiagnostics(&c.comm);
  rasDiagInitReceived(unrelated.ctx.commFilter, unrelated.ctx.generation);
  const auto start = std::chrono::steady_clock::now();
  ncclRasCommWaitDiagnostics(&c.comm);
  const auto elapsed = std::chrono::steady_clock::now() - start;
  EXPECT_LT(elapsed, std::chrono::seconds(1));
  EXPECT_FALSE(c.comm.rasInitDiagReceived);
}

TEST_F(RasMicrotest, DiagInitCompletionReleasesAWaitingTeardown) {
  DiagInitComm c;
  ras_test::InstallNcclComms({&c.comm});
  g_rasTimeoutFactorNs = [](int64_t) -> int64_t { return 60 * CLOCK_UNITS_PER_SEC; };
  // Receipt may precede the bootstrap announcement. Slow local work still gets the collection window.
  rasDiagInitReceived(c.ctx.commFilter, c.ctx.generation);
  ASSERT_TRUE(c.comm.rasInitDiagReceived);
  ncclRasCommExpectDiagnostics(&c.comm);
  const auto start = std::chrono::steady_clock::now();
  std::thread collector([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    rasDiagInitFinished(c.ctx.commFilter, c.ctx.generation);
  });
  ncclRasCommWaitDiagnostics(&c.comm);
  const auto elapsed = std::chrono::steady_clock::now() - start;
  collector.join();
  EXPECT_GE(elapsed, std::chrono::milliseconds(300));
  EXPECT_TRUE(c.comm.rasInitDiagFinished);
  EXPECT_LT(elapsed, std::chrono::seconds(2));
}

TEST_F(RasMicrotest, DiagInitDeliveryWhileWaitingAllowsSlowCollection) {
  DiagInitComm c;
  ras_test::InstallNcclComms({&c.comm});
  g_rasTimeoutFactorNs = [](int64_t) -> int64_t { return 5 * CLOCK_UNITS_PER_SEC; };
  ncclRasCommExpectDiagnostics(&c.comm);
  const auto start = std::chrono::steady_clock::now();
  std::thread collector([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    rasDiagInitReceived(c.ctx.commFilter, c.ctx.generation);
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    rasDiagInitFinished(c.ctx.commFilter, c.ctx.generation);
  });
  ncclRasCommWaitDiagnostics(&c.comm);
  EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(250));
  collector.join();
}

TEST_F(RasMicrotest, DiagInitAbortReleasesAWaitingTeardown) {
  DiagInitComm c;
  g_rasTimeoutFactorNs = [](int64_t) -> int64_t { return 60 * CLOCK_UNITS_PER_SEC; };
  ncclRasCommExpectDiagnostics(&c.comm);
  ras_test::InstallNcclComms({&c.comm});
  rasDiagInitReceived(c.ctx.commFilter, c.ctx.generation);
  std::thread aborter([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    COMPILER_ATOMIC_STORE(&c.abortFlag, 1u, std::memory_order_release);
  });
  const auto start = std::chrono::steady_clock::now();
  ncclRasCommWaitDiagnostics(&c.comm);
  const auto elapsed = std::chrono::steady_clock::now() - start;
  aborter.join();
  EXPECT_LT(elapsed, std::chrono::seconds(2));
}

TEST_F(RasMicrotest, DiagInitOnlyReleasesLocalRanksOfTheRequestedGeneration) {
  DiagInitComm first(1), sibling(1), second(2), initializing(1);
  initializing.comm.peerInfoValid = false;
  initializing.comm.peerInfo = nullptr;
  ras_test::InstallNcclComms({&first.comm, &sibling.comm, &second.comm, &initializing.comm});
  rasDiagInitReceived(first.ctx.commFilter, first.ctx.generation);
  rasDiagInitFinished(first.ctx.commFilter, first.ctx.generation);
  EXPECT_FALSE(initializing.comm.rasInitDiagReceived);
  EXPECT_FALSE(initializing.comm.rasInitDiagFinished);
  ncclRasCommExpectDiagnostics(&sibling.comm); // Local registration can follow collection.
  ncclRasCommExpectDiagnostics(&second.comm);
  EXPECT_TRUE(first.comm.rasInitDiagFinished);
  EXPECT_EQ(0, sibling.comm.rasInitDiagDeadline);
  EXPECT_FALSE(second.comm.rasInitDiagFinished);
  EXPECT_NE(0, second.comm.rasInitDiagDeadline);
  rasDiagInitFinished(second.ctx.commFilter, second.ctx.generation);
  EXPECT_TRUE(second.comm.rasInitDiagFinished);
}

TEST_F(RasMicrotest, DiagInitLateRegistrationSurvivesOtherRequests) {
  DiagInitComm late;
  ras_test::InstallNcclComms({&late.comm});
  rasDiagInitFinished(late.ctx.commFilter, late.ctx.generation);
  for (uint32_t i = 2; i < 68; ++i) {
    DiagInitComm unrelated(i);
    rasDiagInitFinished(unrelated.ctx.commFilter, unrelated.ctx.generation);
  }
  ncclRasCommExpectDiagnostics(&late.comm);
  EXPECT_EQ(0, late.comm.rasInitDiagDeadline);
}

TEST_F(RasMicrotest, DiagInitTeardownDoesNotRestartAnExpiredWindow) {
  DiagInitComm c;
  g_rasTimeoutFactorNs = [](int64_t) -> int64_t { return CLOCK_UNITS_PER_SEC / 50; };
  ncclRasCommExpectDiagnostics(&c.comm);
  std::this_thread::sleep_for(std::chrono::milliseconds(25));
  g_rasTimeoutFactorNs = [](int64_t) -> int64_t { return 60 * CLOCK_UNITS_PER_SEC; };
  const auto start = std::chrono::steady_clock::now();
  ncclRasCommWaitDiagnostics(&c.comm);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(1));
}

TEST_F(RasMicrotest, AddRanksBeforeInitializationIsIgnored) {
  rasRankInit ranks[2]{};
  EXPECT_EQ(ncclSuccess, ncclRasAddRanks(ranks, 2));
  EXPECT_TRUE(g_pairBytes.empty());
}

TEST_F(RasMicrotest, AddRanksWritesCompleteNotificationAcrossPartialWrites) {
  rasInitialized = true;
  rasNotificationPipe[1] = 52;
  g_pairChunk = 3;
  rasRankInit ranks[2]{};
  ASSERT_EQ(ncclSuccess, ncclRasAddRanks(ranks, 2));
  EXPECT_EQ(52, g_lastPairWriteDescriptor);
  ASSERT_EQ(sizeof(rasNotification), g_pairBytes.size());
  const auto* msg = reinterpret_cast<const rasNotification*>(g_pairBytes.data());
  EXPECT_EQ(RAS_ADD_RANKS, msg->type);
  EXPECT_EQ(ranks, msg->addRanks.ranks);
  EXPECT_EQ(2, msg->addRanks.nranks);
}

TEST_F(RasMicrotest, AddRanksPropagatesSocketPairWriteFailure) {
  rasInitialized = true;
  g_pairWriteResult = ncclSystemError;
  rasRankInit rank{};
  EXPECT_EQ(ncclSystemError, ncclRasAddRanks(&rank, 1));
}

TEST_F(RasMicrotest, LocalHandleDispatchesAddRanksAndIgnoresHandlerFailure) {
  rasNotification msg{};
  rasRankInit ranks[2]{};
  msg.type = RAS_ADD_RANKS;
  msg.addRanks.ranks = ranks;
  msg.addRanks.nranks = 2;
  SetPairNotification(msg);
  g_pairChunk = 2;
  g_localAddRanksResult = ncclSystemError;
  bool terminate = false;
  EXPECT_EQ(ncclSuccess, rasLocalHandle(&terminate));
  EXPECT_EQ(1, g_localAddRanksCalls);
  EXPECT_EQ(ranks, g_localAddRanksLast);
  EXPECT_EQ(2, g_localAddRanksLastCount);
  EXPECT_FALSE(terminate);
}

TEST_F(RasMicrotest, LocalHandleTerminateSetsFlag) {
  rasNotification msg{};
  msg.type = RAS_TERMINATE;
  SetPairNotification(msg);
  bool terminate = false;
  EXPECT_EQ(ncclSuccess, rasLocalHandle(&terminate));
  EXPECT_TRUE(terminate);
}

TEST_F(RasMicrotest, LocalHandleEofAndUnknownTypeReturnErrors) {
  bool terminate = false;
  EXPECT_EQ(ncclSystemError, rasLocalHandle(&terminate));

  rasNotification msg{};
  msg.type = static_cast<rasNotificationType>(99);
  SetPairNotification(msg);
  g_pairReadPos = 0;
  EXPECT_EQ(ncclInternalError, rasLocalHandle(&terminate));
}

TEST_F(RasMicrotest, LocalHandlePropagatesSocketPairReadFailure) {
  g_pairReadResult = ncclSystemError;
  bool terminate = false;
  EXPECT_EQ(ncclSystemError, rasLocalHandle(&terminate));
  EXPECT_FALSE(terminate);
}

TEST_F(RasMicrotest, LocalHandleRunsDiagnosticsAndIgnoresHandlerFailure) {
  rasNotificationPipe[0] = 51;
  rasNotification msg{};
  msg.type = RAS_RUN_DIAG;
  msg.runDiag.ctx.hasCommFilter = true;
  SetPairNotification(msg);
  g_localRunDiagResult = ncclSystemError;
  bool terminate = false;
  EXPECT_EQ(ncclSuccess, rasLocalHandle(&terminate));
  EXPECT_EQ(1, g_localRunDiagCalls);
  EXPECT_TRUE(g_lastRunDiagContext.hasCommFilter);
  EXPECT_EQ(rasNotificationPipe[0], g_lastPairReadDescriptor);
  EXPECT_FALSE(terminate);
}

TEST_F(RasMicrotest, ThreadCleanupResetsAllGlobalState) {
  rasInitialized = true;
  rasInitRefCount = 3;
  ras_test::InstallNcclComms({nullptr});
  InitPollFds(1);
  rasThreadCleanup();
  for (int calls : g_cleanupCalls) EXPECT_EQ(1, calls);
  EXPECT_EQ(1, g_socketPairCloseCalls);
  EXPECT_EQ(1, g_socketCloseCalls);
  EXPECT_FALSE(rasInitialized);
  EXPECT_EQ(0, rasInitRefCount);
  EXPECT_EQ(nullptr, ncclComms);
  EXPECT_EQ(0, nNcclComms);
  EXPECT_EQ(nullptr, rasPfds);
  EXPECT_EQ(0, nRasPfds);
}

namespace {

ncclResult_t g_socketGetFdResult = ncclSuccess;
int g_socketGetFdValue = 41;

int g_keepAliveCalls = 0;
int g_peersUpdateCalls = 0;
int g_collReqCalls = 0;
int g_collRespCalls = 0;
ncclResult_t g_dispatchResult = ncclSuccess;
const rasMsg* g_lastDispatchMsg = nullptr;
rasSocket* g_lastDispatchSocket = nullptr;

rasConnection* g_connFindResult = nullptr;
rasConnection g_newConn{};
ncclResult_t g_newConnResult = ncclSuccess;
int g_socketTerminateCalls = 0;
rasSocket* g_lastTerminatedSocket = nullptr;
int g_socketCompareResult = 0;
const void* g_socketCompareLeft = nullptr;
const void* g_socketCompareRight = nullptr;
int g_clientsNotifyCalls = 0;
rasEventGroup g_lastEventGroup = RAS_EVENT_TRACE;
const union ncclSocketAddress* g_lastEventPeerAddr = nullptr;
int g_peerFindResult = -1;
int g_linkUpdateCalls = 0;
std::vector<rasLink*> g_updatedLinks;
std::vector<rasConnection*> g_updatedConnections;
std::vector<int> g_updatedPeerIndices;
int g_sendPeersUpdateCalls = 0;
rasConnection* g_sentPeersUpdateConn = nullptr;
const rasPeerInfo* g_sentPeers = nullptr;
int g_sentPeerCount = -1;
bool g_peerDead = false;
int g_connDisconnectCalls = 0;
int g_peerDeclareDeadCalls = 0;
union ncclSocketAddress g_disconnectedAddr{};
union ncclSocketAddress g_declaredDeadAddr{};
int g_netAcceptCalls = 0;
int g_clientAcceptCalls = 0;
int g_sockEventCalls = 0;
int g_clientEventCalls = 0;
int g_timeoutCalls[4] = {};
int g_lastSockPollIdx = -1;
int g_lastClientPollIdx = -1;
rasSocket* g_lastSockEventSocket = nullptr;
rasClient* g_lastClientEventClient = nullptr;
int64_t g_nextWakeupOverride = 0;
uint64_t g_clockNano = 100 * CLOCK_UNITS_PER_SEC;

void ResetWholeFileSeams() {
  ResetRasFakes();
  ResetRasParamFakes();
  ResetRasNetFakes();
  ResetRasClientSupportFakes();
  ResetRasMessageFakes();
  g_rasConnFind = [](const union ncclSocketAddress*) { return g_connFindResult; };
  g_rasConnDisconnect = [](const union ncclSocketAddress* addr) {
    ++g_connDisconnectCalls;
    if (addr) g_disconnectedAddr = *addr;
  };
  g_rasClientsNotifyEvent = [](rasEventGroup group, const struct rasEventNotification* event) {
    ++g_clientsNotifyCalls;
    g_lastEventGroup = group;
    g_lastEventPeerAddr = event ? event->peerAddr : nullptr;
  };

  g_socketInitResult = ncclSuccess;
  g_socketListenResult = ncclSuccess;
  g_socketPairCreateResult = ncclSuccess;
  g_socketGetFdResult = ncclSuccess;
  g_socketGetFdValue = 41;
  g_socketCloseCalls = g_socketPairCloseCalls = g_closeCalls = g_atexitCalls = g_pollCalls = 0;
  InstallSucceedingSocketFakes();
  g_ncclSocketInit = [](struct ncclSocket* sock, const union ncclSocketAddress* addr, uint64_t, enum ncclSocketType,
                        volatile uint32_t*, int, int) {
    if (g_socketInitResult == ncclSuccess && sock && addr) std::memcpy(&sock->addr, addr, sizeof(*addr));
    return g_socketInitResult;
  };
  g_ncclSocketListen = [](struct ncclSocket*) { return g_socketListenResult; };
  g_ncclSocketGetFd = [](struct ncclSocket*, ncclSocketDescriptor* fd) {
    if (g_socketGetFdResult == ncclSuccess && fd) *fd = g_socketGetFdValue;
    return g_socketGetFdResult;
  };
  g_ncclSocketClose = [](struct ncclSocket*, bool) {
    ++g_socketCloseCalls;
    return ncclSuccess;
  };
  g_poll = [](struct pollfd*, nfds_t, int) { return 0; };
  g_pairBytes.clear();
  g_pairReadPos = 0;
  g_pairChunk = SIZE_MAX;
  g_pairWriteResult = g_pairReadResult = ncclSuccess;
  g_localAddRanksCalls = 0;
  g_localAddRanksLast = nullptr;
  g_localAddRanksLastCount = 0;
  g_localAddRanksResult = ncclSuccess;
  std::memset(g_cleanupCalls, 0, sizeof(g_cleanupCalls));
  g_diagnosticsLoadCalls = 0;
  g_localRunDiagResult = ncclSuccess;
  g_localRunDiagCalls = 0;
  g_profilerMask = -1;
  g_keepAliveCalls = g_peersUpdateCalls = g_collReqCalls = g_collRespCalls = 0;
  g_dispatchResult = ncclSuccess;
  g_lastDispatchMsg = nullptr;
  g_lastDispatchSocket = nullptr;
  g_connFindResult = nullptr;
  std::memset(&g_newConn, 0, sizeof(g_newConn));
  g_newConnResult = ncclSuccess;
  g_socketTerminateCalls = 0;
  g_lastTerminatedSocket = nullptr;
  g_socketCompareResult = 0;
  g_socketCompareLeft = g_socketCompareRight = nullptr;
  g_clientsNotifyCalls = 0;
  g_lastEventGroup = RAS_EVENT_TRACE;
  g_lastEventPeerAddr = nullptr;
  g_peerFindResult = -1;
  g_linkUpdateCalls = g_sendPeersUpdateCalls = 0;
  g_sentPeersUpdateConn = nullptr;
  g_sentPeers = nullptr;
  g_sentPeerCount = -1;
  g_updatedLinks.clear();
  g_updatedConnections.clear();
  g_updatedPeerIndices.clear();
  g_peerDead = false;
  g_connDisconnectCalls = g_peerDeclareDeadCalls = 0;
  std::memset(&g_disconnectedAddr, 0, sizeof(g_disconnectedAddr));
  std::memset(&g_declaredDeadAddr, 0, sizeof(g_declaredDeadAddr));
  g_netAcceptCalls = g_clientAcceptCalls = 0;
  g_sockEventCalls = g_clientEventCalls = 0;
  std::memset(g_timeoutCalls, 0, sizeof(g_timeoutCalls));
  g_lastSockPollIdx = g_lastClientPollIdx = -1;
  g_lastSockEventSocket = nullptr;
  g_lastClientEventClient = nullptr;
  g_nextWakeupOverride = 0;
  g_clockNano = 100 * CLOCK_UNITS_PER_SEC;
  g_lastPairWriteDescriptor = g_lastPairReadDescriptor = NCCL_SOCKET_PAIR_INVALID;
  std::memset(&g_lastRunDiagContext, 0, sizeof(g_lastRunDiagContext));
  rasSocketsHead = nullptr;
  rasClientsHead = nullptr;
  rasPeersHash = 0;
  rasDeadPeersHash = 0;
  rasPeers = nullptr;
  nRasPeers = 0;
  rasDeadPeers = nullptr;
  nRasDeadPeers = 0;
  rasClientListeningSocket = 43;
}

}  // namespace

int rasClientListeningSocket = 43;
rasSocket* rasSocketsHead = nullptr;
rasClient* rasClientsHead = nullptr;
rasLink rasNextLink{};
rasLink rasPrevLink{};
rasPeerInfo* rasPeers = nullptr;
int nRasPeers = 0;
uint64_t rasPeersHash = 0;
union ncclSocketAddress* rasDeadPeers = nullptr;
int nRasDeadPeers = 0;
uint64_t rasDeadPeersHash = 0;

int RasTestPoll(struct pollfd* fds, nfds_t n, int timeout) {
  ++g_pollCalls;
  return g_poll(fds, n, timeout);
}
int RasTestClose(int) {
  ++g_closeCalls;
  return 0;
}
int RasTestAtexit(void (*)(void)) {
  ++g_atexitCalls;
  return 0;
}
uint64_t RasTestClockNano() { return g_clockNano; }

ncclResult_t ncclOsSocketPairCreate(ncclSocketPairDescriptor pair[2]) {
  if (g_socketPairCreateResult == ncclSuccess) {
    pair[0] = 51;
    pair[1] = 52;
  }
  return g_socketPairCreateResult;
}
ncclResult_t ncclOsSocketPairClose(ncclSocketPairDescriptor pair[2]) {
  ++g_socketPairCloseCalls;
  pair[0] = pair[1] = NCCL_SOCKET_PAIR_INVALID;
  return ncclSuccess;
}
ncclResult_t ncclOsSocketPairWrite(ncclSocketPairDescriptor descriptor, const void* buf, size_t len, size_t* written) {
  g_lastPairWriteDescriptor = descriptor;
  if (g_pairWriteResult != ncclSuccess) return g_pairWriteResult;
  size_t n = std::min(len, g_pairChunk);
  const char* bytes = static_cast<const char*>(buf);
  g_pairBytes.insert(g_pairBytes.end(), bytes, bytes + n);
  *written = n;
  return ncclSuccess;
}
ncclResult_t ncclOsSocketPairRead(ncclSocketPairDescriptor descriptor, void* buf, size_t len, size_t* nread) {
  g_lastPairReadDescriptor = descriptor;
  if (g_pairReadResult != ncclSuccess) return g_pairReadResult;
  size_t available = g_pairBytes.size() - g_pairReadPos;
  size_t n = std::min(std::min(len, available), g_pairChunk);
  if (n) std::memcpy(buf, g_pairBytes.data() + g_pairReadPos, n);
  g_pairReadPos += n;
  *nread = n;
  return ncclSuccess;
}

ncclResult_t rasClientInitSocket() { return ncclSuccess; }
ncclResult_t rasClientAcceptNewSocket() {
  ++g_clientAcceptCalls;
  return ncclSuccess;
}
void rasClientEventLoop(struct rasClient* client, int pollIdx) {
  ++g_clientEventCalls;
  g_lastClientPollIdx = pollIdx;
  g_lastClientEventClient = client;
}
void rasClientSupportTerminate() { ++g_cleanupCalls[0]; }
void rasNetTerminate() { ++g_cleanupCalls[1]; }
void rasCollectivesTerminate() { ++g_cleanupCalls[2]; }
void rasPeersTerminate() { ++g_cleanupCalls[3]; }
void RasTestDiagnosticsGpuInit() { ++g_diagnosticsLoadCalls; }
ncclResult_t rasLocalHandleRunDiag(const struct rasDiagnosticsContext* ctx) {
  ++g_localRunDiagCalls;
  if (ctx) g_lastRunDiagContext = *ctx;
  return g_localRunDiagResult;
}
// src/ras/diagnostics_xid.cc (NCCL 2.32): XID-baseline capture on RAS start; nothing to observe here.
void rasDiagnosticsInit() {}
void ncclProfilerSetRasOverride(int mask) { g_profilerMask = mask; }
void rasSocksHandleTimeouts(int64_t, int64_t* nextWakeup) {
  ++g_timeoutCalls[0];
  if (g_nextWakeupOverride) *nextWakeup = g_nextWakeupOverride;
}
void rasConnsHandleTimeouts(int64_t, int64_t*) { ++g_timeoutCalls[1]; }
void rasNetHandleTimeouts(int64_t, int64_t*) { ++g_timeoutCalls[2]; }
void rasCollsHandleTimeouts(int64_t, int64_t*) { ++g_timeoutCalls[3]; }
ncclResult_t rasNetAcceptNewSocket() {
  ++g_netAcceptCalls;
  return ncclSuccess;
}
void rasSockEventLoop(struct rasSocket* sock, int pollIdx) {
  ++g_sockEventCalls;
  g_lastSockPollIdx = pollIdx;
  g_lastSockEventSocket = sock;
}

ncclResult_t rasLocalHandleAddRanks(struct rasRankInit* ranks, int nranks) {
  ++g_localAddRanksCalls;
  g_localAddRanksLast = ranks;
  g_localAddRanksLastCount = nranks;
  return g_localAddRanksResult;
}
ncclResult_t rasMsgHandleKeepAlive(const struct rasMsg* msg, struct rasSocket* sock) {
  ++g_keepAliveCalls;
  g_lastDispatchMsg = msg;
  g_lastDispatchSocket = sock;
  return g_dispatchResult;
}
ncclResult_t rasMsgHandlePeersUpdate(struct rasMsg* msg, struct rasSocket* sock) {
  ++g_peersUpdateCalls;
  g_lastDispatchMsg = msg;
  g_lastDispatchSocket = sock;
  return g_dispatchResult;
}
ncclResult_t rasMsgHandleCollReq(struct rasMsg* msg, struct rasSocket* sock) {
  ++g_collReqCalls;
  g_lastDispatchMsg = msg;
  g_lastDispatchSocket = sock;
  return g_dispatchResult;
}
ncclResult_t rasMsgHandleCollResp(struct rasMsg* msg, struct rasSocket* sock) {
  ++g_collRespCalls;
  g_lastDispatchMsg = msg;
  g_lastDispatchSocket = sock;
  return g_dispatchResult;
}

ncclResult_t getNewConnEntry(struct rasConnection** conn) {
  if (g_newConnResult == ncclSuccess) *conn = &g_newConn;
  return g_newConnResult;
}
void rasSocketTerminate(struct rasSocket* sock, bool, uint64_t, bool) {
  ++g_socketTerminateCalls;
  g_lastTerminatedSocket = sock;
}
int ncclSocketsCompare(const void* left, const void* right) {
  g_socketCompareLeft = left;
  g_socketCompareRight = right;
  return g_socketCompareResult;
}

int rasPeerFind(const union ncclSocketAddress*) { return g_peerFindResult; }
ncclResult_t rasLinkConnUpdate(struct rasLink* link, struct rasConnection* conn, int peerIdx) {
  ++g_linkUpdateCalls;
  g_updatedLinks.push_back(link);
  g_updatedConnections.push_back(conn);
  g_updatedPeerIndices.push_back(peerIdx);
  return ncclSuccess;
}
ncclResult_t rasConnSendPeersUpdate(struct rasConnection* conn, const struct rasPeerInfo* peers, int nPeers) {
  ++g_sendPeersUpdateCalls;
  g_sentPeersUpdateConn = conn;
  g_sentPeers = peers;
  g_sentPeerCount = nPeers;
  return ncclSuccess;
}
bool rasPeerIsDead(const union ncclSocketAddress*) { return g_peerDead; }

ncclResult_t rasPeerDeclareDead(const union ncclSocketAddress* addr) {
  ++g_peerDeclareDeadCalls;
  if (addr) g_declaredDeadAddr = *addr;
  return ncclSuccess;
}

namespace {

using ras_test::OwnedMsg;

void EnqueueMessage(rasConnection* conn, rasSocket* sock, rasSocketStatus status, rasMsgType type, int pfd = -1) {
  sock->status = status;
  if (pfd >= 0) sock->pfd = pfd;
  conn->sock = sock;
  OwnedMsg owned(rasMsgLength(type), rasMsgAlloc, rasMsgFree);
  ASSERT_NE(nullptr, owned.get());
  owned.get()->type = type;
  rasConnEnqueueMsg(conn, owned.release(), rasMsgLength(type));
}

void FreeSendQueue(rasConnection* conn) {
  while (!ncclIntruQueueEmpty(&conn->sendQ)) rasMsgFree(&ncclIntruQueueDequeue(&conn->sendQ)->msg);
}

rasMsg MakeConnInitMsg() {
  rasMsg msg{};
  msg.type = RAS_MSG_CONNINIT;
  msg.connInit.ncclVersion = NCCL_VERSION_CODE;
  msg.connInit.listeningAddr.sin.sin_family = AF_INET;
  msg.connInit.listeningAddr.sin.sin_port = htons(4242);
  return msg;
}

rasMsg PrepareConnInit(rasSocket* sock, uint64_t peersHash, uint64_t deadPeersHash) {
  InitPollFds(1);
  sock->pfd = 0;
  rasMsg msg = MakeConnInitMsg();
  msg.connInit.peersHash = peersHash;
  msg.connInit.deadPeersHash = deadPeersHash;
  return msg;
}

}  // namespace

TEST_F(RasMicrotest, MessageLengthsCoverEveryFixedAndCollectiveType) {
  EXPECT_EQ(56u, rasMsgLength(RAS_MSG_CONNINIT));
  EXPECT_EQ(12u, rasMsgLength(RAS_MSG_CONNINITACK));
  EXPECT_EQ(56u, rasMsgLength(RAS_MSG_KEEPALIVE));
  EXPECT_EQ(32u, rasMsgLength(RAS_MSG_PEERSUPDATE));
  EXPECT_EQ(64u, rasMsgLength(RAS_MSG_COLLRESP));
  // These are wire-format sizes on the Linux host ABI, not formulas copied
  // from rasCollDataLength/rasMsgLength. A layout change must be deliberate.
  EXPECT_EQ(84u, rasCollDataLength(RAS_BC_DEADPEER));
  EXPECT_EQ(60u, rasCollDataLength(RAS_BC_PROFILER_MASK));
  EXPECT_EQ(57u, rasCollDataLength(RAS_COLL_CONNS));
  EXPECT_EQ(64u, rasCollDataLength(RAS_COLL_COMMS));
  EXPECT_EQ(88u, rasCollDataLength(RAS_COLL_DIAG));
  EXPECT_EQ(92u, rasMsgLength(RAS_MSG_COLLREQ, RAS_BC_DEADPEER));
  EXPECT_EQ(68u, rasMsgLength(RAS_MSG_COLLREQ, RAS_BC_PROFILER_MASK));
  EXPECT_EQ(65u, rasMsgLength(RAS_MSG_COLLREQ, RAS_COLL_CONNS));
  EXPECT_EQ(72u, rasMsgLength(RAS_MSG_COLLREQ, RAS_COLL_COMMS));
  EXPECT_EQ(96u, rasMsgLength(RAS_MSG_COLLREQ, RAS_COLL_DIAG));
  EXPECT_EQ(0u, rasCollDataLength(static_cast<rasCollectiveType>(0)));
  EXPECT_EQ(0u, rasCollDataLength(static_cast<rasCollectiveType>(-1)));
  EXPECT_EQ(0u, rasMsgLength(static_cast<rasMsgType>(0)));
  EXPECT_EQ(0u, rasMsgLength(static_cast<rasMsgType>(-1)));
}

TEST_F(RasMicrotest, DiagnosticsParameterUsesDefaultAndOverride) {
  EXPECT_EQ(0, ncclParamRasDiagnostics());
  g_loadParam = [](const char* name, int64_t defaultValue) {
    return std::strcmp(name, "RUN_RAS_DIAGNOSTICS") == 0 ? int64_t{1} : defaultValue;
  };
  EXPECT_EQ(1, ncclParamRasDiagnostics());
}

TEST_F(RasMicrotest, RunRasDiagnosticsPropagatesInitFailureAndNotifiesOnSuccess) {
  auto comm = std::make_unique<ncclComm>();
  g_diagContextInitResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ncclRunRasDiagnostics(comm.get()));
  EXPECT_EQ(1, g_diagContextInitCalls);
  EXPECT_EQ(comm.get(), g_diagnosticsInitComm);
  EXPECT_TRUE(g_pairBytes.empty());

  g_diagContextInitResult = ncclSuccess;
  rasInitialized = true;
  rasNotificationPipe[1] = 52;
  EXPECT_EQ(ncclSuccess, ncclRunRasDiagnostics(comm.get()));
  EXPECT_EQ(2, g_diagContextInitCalls);
  ASSERT_EQ(sizeof(rasNotification), g_pairBytes.size());
  EXPECT_EQ(RAS_RUN_DIAG, reinterpret_cast<const rasNotification*>(g_pairBytes.data())->type);
}

TEST_F(RasMicrotest, RunRasDiagnosticsReportsUnscopedInitFailure) {
  g_diagContextInitResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ncclRunRasDiagnostics(nullptr));
  EXPECT_EQ(nullptr, g_diagnosticsInitComm);
}

TEST_F(RasMicrotest, TerminateUninitializedIsNoOp) {
  rasTerminate();
  EXPECT_TRUE(g_pairBytes.empty());
}

TEST_F(RasMicrotest, TerminateNotifiesAndJoinsThread) {
  rasInitialized = true;
  rasNotificationPipe[1] = 52;
  rasThread = std::thread([] {});
  rasTerminate();
  EXPECT_FALSE(rasThread.joinable());
  ASSERT_EQ(sizeof(rasNotification), g_pairBytes.size());
  EXPECT_EQ(RAS_TERMINATE, reinterpret_cast<const rasNotification*>(g_pairBytes.data())->type);
}

TEST_F(RasMicrotest, TerminateWriteFailureLeavesThreadForCallerToJoin) {
  rasInitialized = true;
  rasNotificationPipe[1] = 52;
  g_pairWriteResult = ncclSystemError;
  rasThread = std::thread([] {});
  rasTerminate();
  EXPECT_TRUE(rasThread.joinable());
  rasThread.join();
}

TEST_F(RasMicrotest, MessageDispatchRoutesExternalTypesAndPropagatesErrors) {
  rasSocket sock{};
  rasMsg msg{};
  for (auto entry : {std::pair{RAS_MSG_KEEPALIVE, &g_keepAliveCalls},
                     std::pair{RAS_MSG_PEERSUPDATE, &g_peersUpdateCalls},
                     std::pair{RAS_MSG_COLLREQ, &g_collReqCalls},
                     std::pair{RAS_MSG_COLLRESP, &g_collRespCalls}}) {
    msg.type = entry.first;
    EXPECT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
    EXPECT_EQ(1, *entry.second);
    EXPECT_EQ(&msg, g_lastDispatchMsg);
    EXPECT_EQ(&sock, g_lastDispatchSocket);
  }
  g_dispatchResult = ncclSystemError;
  for (rasMsgType type : {RAS_MSG_KEEPALIVE, RAS_MSG_PEERSUPDATE, RAS_MSG_COLLREQ, RAS_MSG_COLLRESP}) {
    msg.type = type;
    EXPECT_EQ(ncclSystemError, rasMsgHandle(&msg, &sock));
    EXPECT_EQ(&msg, g_lastDispatchMsg);
    EXPECT_EQ(&sock, g_lastDispatchSocket);
  }
  msg.type = static_cast<rasMsgType>(99);
  EXPECT_EQ(ncclInternalError, rasMsgHandle(&msg, &sock));
}

TEST_F(RasMicrotest, ConnInitVersionMismatchSendsNackAndTerminatesSocket) {
  rasSocket sock{};
  rasMsg msg = MakeConnInitMsg();
  msg.connInit.ncclVersion = NCCL_VERSION_CODE - 1;
  int progressCalls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    ++progressCalls;
    if (progressCalls == 2) {
      const auto* nack = static_cast<const rasMsg*>(ptr);
      EXPECT_EQ(RAS_MSG_CONNINITACK, nack->type);
      EXPECT_EQ(1, nack->connInitAck.nack);
    }
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  EXPECT_EQ(ncclInvalidUsage, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(2, progressCalls);
  EXPECT_EQ(1, g_socketTerminateCalls);
  EXPECT_EQ(&sock, g_lastTerminatedSocket);
}

TEST_F(RasMicrotest, ConnInitKnownDeadPeerNacksWithoutCreatingConnection) {
  g_peerDead = true;
  rasSocket sock{};
  rasMsg msg = MakeConnInitMsg();
  int progressCalls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int size, int* offset, bool* closed) {
    ++progressCalls;
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  EXPECT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(2, progressCalls);
  EXPECT_EQ(1, g_socketTerminateCalls);
  EXPECT_EQ(nullptr, sock.conn);
}

TEST_F(RasMicrotest, ConnInitPropagatesNewConnectionAllocationFailure) {
  g_newConnResult = ncclSystemError;
  rasSocket sock{};
  rasMsg msg = MakeConnInitMsg();
  EXPECT_EQ(ncclSystemError, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(nullptr, sock.conn);
  EXPECT_EQ(0, g_clientsNotifyCalls);
}

TEST_F(RasMicrotest, ConnInitCreatesReadyConnectionAndQueuesAck) {
  InitPollFds(1);
  rasSocket sock{};
  sock.pfd = 0;
  rasMsg msg = MakeConnInitMsg();
  msg.connInit.peersHash = rasPeersHash;
  msg.connInit.deadPeersHash = rasDeadPeersHash;
  ASSERT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(RAS_SOCK_READY, sock.status);
  EXPECT_EQ(&g_newConn, sock.conn);
  EXPECT_EQ(&sock, g_newConn.sock);
  EXPECT_EQ(AF_INET, g_newConn.addr.sa.sa_family);
  EXPECT_EQ(htons(4242), g_newConn.addr.sin.sin_port);
  EXPECT_EQ(AF_INET, sock.sock.addr.sa.sa_family);
  EXPECT_EQ(htons(4242), sock.sock.addr.sin.sin_port);
  EXPECT_EQ(1, g_clientsNotifyCalls);
  EXPECT_EQ(RAS_EVENT_TRACE, g_lastEventGroup);
  EXPECT_EQ(&msg.connInit.listeningAddr, g_lastEventPeerAddr);
  EXPECT_EQ(0, g_linkUpdateCalls);
  EXPECT_EQ(0, g_sendPeersUpdateCalls);
  rasMsgMeta* meta = ncclIntruQueueHead(&g_newConn.sendQ);
  ASSERT_NE(nullptr, meta);
  EXPECT_EQ(RAS_MSG_CONNINITACK, meta->msg.type);
  EXPECT_EQ(0, meta->msg.connInitAck.nack);
  FreeSendQueue(&g_newConn);
}

TEST_F(RasMicrotest, ConnInitHashMismatchSendsPeersUpdateAndUpdatesBothLinks) {
  g_peerFindResult = 3;
  rasPeerInfo peer{};
  rasPeers = &peer;
  nRasPeers = 1;
  rasPeersHash = 10;
  rasDeadPeersHash = 20;
  rasSocket sock{};
  rasMsg msg = PrepareConnInit(&sock, 11, 21);
  ASSERT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(2, g_linkUpdateCalls);
  ASSERT_EQ(2u, g_updatedLinks.size());
  EXPECT_EQ(&rasNextLink, g_updatedLinks[0]);
  EXPECT_EQ(&rasPrevLink, g_updatedLinks[1]);
  ASSERT_EQ(2u, g_updatedConnections.size());
  EXPECT_EQ(&g_newConn, g_updatedConnections[0]);
  EXPECT_EQ(&g_newConn, g_updatedConnections[1]);
  ASSERT_EQ(2u, g_updatedPeerIndices.size());
  EXPECT_EQ(3, g_updatedPeerIndices[0]);
  EXPECT_EQ(3, g_updatedPeerIndices[1]);
  EXPECT_EQ(1, g_sendPeersUpdateCalls);
  EXPECT_EQ(&g_newConn, g_sentPeersUpdateConn);
  EXPECT_EQ(&peer, g_sentPeers);
  EXPECT_EQ(1, g_sentPeerCount);
  EXPECT_EQ(11u, g_newConn.lastRecvPeersHash);
  EXPECT_EQ(21u, g_newConn.lastRecvDeadPeersHash);
  ASSERT_FALSE(ncclIntruQueueEmpty(&g_newConn.sendQ));
  FreeSendQueue(&g_newConn);
}

TEST_F(RasMicrotest, ConnInitDeadPeersHashMismatchAloneSendsPeersUpdate) {
  rasPeersHash = 10;
  rasDeadPeersHash = 20;
  rasSocket sock{};
  rasMsg msg = PrepareConnInit(&sock, rasPeersHash, rasDeadPeersHash + 1);
  ASSERT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(1, g_sendPeersUpdateCalls);
  FreeSendQueue(&g_newConn);
}

TEST_F(RasMicrotest, ConnInitPeersHashMismatchAloneSendsPeersUpdate) {
  rasPeersHash = 10;
  rasDeadPeersHash = 20;
  rasSocket sock{};
  rasMsg msg = PrepareConnInit(&sock, rasPeersHash + 1, rasDeadPeersHash);
  ASSERT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(1, g_sendPeersUpdateCalls);
  FreeSendQueue(&g_newConn);
}

TEST_F(RasMicrotest, ConnInitMatchingHashesUpdatesLinksForKnownPeer) {
  g_peerFindResult = 3;
  rasPeersHash = 10;
  rasDeadPeersHash = 20;
  rasSocket sock{};
  rasMsg msg = PrepareConnInit(&sock, rasPeersHash, rasDeadPeersHash);
  ASSERT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(2, g_linkUpdateCalls);
  EXPECT_EQ(0, g_sendPeersUpdateCalls);
  ASSERT_EQ(2u, g_updatedPeerIndices.size());
  EXPECT_EQ(3, g_updatedPeerIndices[0]);
  EXPECT_EQ(3, g_updatedPeerIndices[1]);
  FreeSendQueue(&g_newConn);
}

TEST_F(RasMicrotest, ConnInitExistingLowerAddressRejectsNewSocket) {
  rasConnection existing{};
  rasSocket existingSock{};
  existing.sock = &existingSock;
  g_connFindResult = &existing;
  g_socketCompareResult = -1;
  rasSocket incoming{};
  rasMsg msg = MakeConnInitMsg();
  EXPECT_EQ(ncclSuccess, rasMsgHandle(&msg, &incoming));
  EXPECT_EQ(1, g_socketTerminateCalls);
  EXPECT_EQ(&incoming, g_lastTerminatedSocket);
  EXPECT_EQ(nullptr, incoming.conn);
  EXPECT_EQ(&rasNetListeningSocket.addr, g_socketCompareLeft);
  EXPECT_EQ(&existing.addr, g_socketCompareRight);
}

TEST_F(RasMicrotest, ConnInitExistingConnectionWithoutSocketUsesIncomingSocket) {
  InitPollFds(1);
  rasConnection existing{};
  g_connFindResult = &existing;
  rasSocket incoming{};
  incoming.pfd = 0;
  rasMsg msg = MakeConnInitMsg();
  OwnedMsg queued(rasMsgLength(RAS_MSG_KEEPALIVE), rasMsgAlloc, rasMsgFree);
  ASSERT_NE(nullptr, queued.get());
  queued.get()->type = RAS_MSG_KEEPALIVE;
  rasConnEnqueueMsg(&existing, queued.release(), rasMsgLength(RAS_MSG_KEEPALIVE));
  ASSERT_EQ(ncclSuccess, rasMsgHandle(&msg, &incoming));
  EXPECT_EQ(&incoming, existing.sock);
  EXPECT_EQ(&existing, incoming.conn);
  rasMsgMeta* head = ncclIntruQueueHead(&existing.sendQ);
  ASSERT_NE(nullptr, head);
  EXPECT_EQ(RAS_MSG_CONNINITACK, head->msg.type);
  FreeSendQueue(&existing);
}

TEST_F(RasMicrotest, ConnInitExistingHigherAddressReplacesOldSocket) {
  InitPollFds(1);
  rasConnection existing{};
  rasSocket oldSock{};
  existing.sock = &oldSock;
  g_connFindResult = &existing;
  g_socketCompareResult = 1;
  rasSocket incoming{};
  incoming.pfd = 0;
  rasMsg msg = MakeConnInitMsg();
  ASSERT_EQ(ncclSuccess, rasMsgHandle(&msg, &incoming));
  EXPECT_EQ(1, g_socketTerminateCalls);
  EXPECT_EQ(&oldSock, g_lastTerminatedSocket);
  EXPECT_EQ(&incoming, existing.sock);
  EXPECT_EQ(&existing, incoming.conn);
  ASSERT_FALSE(ncclIntruQueueEmpty(&existing.sendQ));
  FreeSendQueue(&existing);
}

TEST_F(RasMicrotest, ConnInitEqualAddressKeepsIncomingSocket) {
  InitPollFds(1);
  rasConnection existing{};
  rasSocket oldSock{};
  existing.sock = &oldSock;
  g_connFindResult = &existing;
  g_socketCompareResult = 0;
  rasSocket incoming{};
  incoming.pfd = 0;
  rasMsg msg = MakeConnInitMsg();
  ASSERT_EQ(ncclSuccess, rasMsgHandle(&msg, &incoming));
  EXPECT_EQ(1, g_socketTerminateCalls);
  EXPECT_EQ(&oldSock, g_lastTerminatedSocket);
  EXPECT_EQ(&incoming, existing.sock);
  EXPECT_EQ(&existing, incoming.conn);
  FreeSendQueue(&existing);
}

TEST_F(RasMicrotest, ConnInitAckNackDeclaresPeerDead) {
  rasSocket sock{};
  sock.sock.addr.sin.sin_family = AF_INET;
  sock.sock.addr.sin.sin_port = htons(7331);
  sock.status = RAS_SOCK_HANDSHAKE;
  rasMsg msg{};
  msg.type = RAS_MSG_CONNINITACK;
  msg.connInitAck.nack = 1;
  EXPECT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(1, g_connDisconnectCalls);
  EXPECT_EQ(1, g_peerDeclareDeadCalls);
  EXPECT_EQ(AF_INET, g_disconnectedAddr.sa.sa_family);
  EXPECT_EQ(htons(7331), g_disconnectedAddr.sin.sin_port);
  EXPECT_EQ(0, std::memcmp(&g_disconnectedAddr, &g_declaredDeadAddr, sizeof(g_disconnectedAddr)));
  EXPECT_EQ(RAS_SOCK_HANDSHAKE, sock.status);
}

TEST_F(RasMicrotest, ConnInitAckSuccessMarksSocketReady) {
  rasSocket sock{};
  sock.status = RAS_SOCK_HANDSHAKE;
  rasMsg msg{};
  msg.type = RAS_MSG_CONNINITACK;
  msg.connInitAck.nack = 0;
  EXPECT_EQ(ncclSuccess, rasMsgHandle(&msg, &sock));
  EXPECT_EQ(RAS_SOCK_READY, sock.status);
}

TEST_F(RasMicrotest, DeadPeerBroadcastHandlesNewAndKnownPeers) {
  rasCollRequest req{};
  rasCollRequest* reqPtr = &req;
  size_t reqLen = 0;
  bool done = true;
  rasMsgHandleBCDeadPeer(&reqPtr, &reqLen, &done);
  EXPECT_EQ(84u, reqLen);
  EXPECT_FALSE(done);
  EXPECT_EQ(1, g_connDisconnectCalls);
  EXPECT_EQ(1, g_peerDeclareDeadCalls);

  g_peerDead = true;
  done = false;
  rasMsgHandleBCDeadPeer(&reqPtr, &reqLen, &done);
  EXPECT_TRUE(done);
  EXPECT_EQ(1, g_connDisconnectCalls);
  EXPECT_EQ(1, g_peerDeclareDeadCalls);
}

TEST_F(RasMicrotest, ProfilerMaskBroadcastSetsOverrideAndKeepsPropagating) {
  rasCollRequest req{};
  req.profilerMask.eventMask = 0x5a;
  rasCollRequest* reqPtr = &req;
  size_t reqLen = 0;
  bool done = true;
  rasMsgHandleBCProfilerMask(&reqPtr, &reqLen, &done);
  EXPECT_EQ(60u, reqLen);
  EXPECT_EQ(0x5a, g_profilerMask);
  EXPECT_FALSE(done);
}

TEST_F(RasMicrotest, NetSendNackStopsAfterPartialLengthAndPropagatesError) {
  rasSocket sock{};
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int, int* offset, bool* closed) {
    ++calls;
    *offset = 1;
    *closed = false;
    return ncclSuccess;
  };
  EXPECT_EQ(ncclSuccess, rasNetSendNack(&sock));
  EXPECT_EQ(1, calls);

  calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int, int*, bool*) {
    ++calls;
    return ncclSystemError;
  };
  EXPECT_EQ(ncclSystemError, rasNetSendNack(&sock));
  EXPECT_EQ(1, calls);
}

TEST_F(RasMicrotest, ThreadMainSocketFdFailureRunsCleanup) {
  rasNotificationPipe[0] = 51;
  g_socketGetFdResult = ncclSystemError;
  EXPECT_EQ(nullptr, rasThreadMain(nullptr));
  for (int calls : g_cleanupCalls) EXPECT_EQ(1, calls);
  EXPECT_EQ(nullptr, rasPfds);
}

TEST_F(RasMicrotest, ThreadMainDispatchesEveryFdClassAndTerminatesCleanly) {
  rasNotificationPipe[0] = 51;
  rasClientListeningSocket = 43;
  InitPollFds(8);
  rasPfds[3].fd = 61;
  rasPfds[4].fd = 62;
  rasPfds[5].fd = 64;

  rasSocket rasSock{};
  rasSock.sock.socketDescriptor = 61;
  rasSocketsHead = &rasSock;
  rasClient skippedClient{};
  skippedClient.sock = 63;
  rasClient client{};
  client.sock = 62;
  skippedClient.next = &client;
  rasClientsHead = &skippedClient;

  SetPairNotification(RAS_TERMINATE);

  std::vector<int> timeouts;
  g_nextWakeupOverride = g_clockNano + CLOCK_UNITS_PER_SEC / 4;
  g_poll = [&](pollfd* fds, nfds_t n, int timeout) {
    timeouts.push_back(timeout);
    EXPECT_EQ(8u, n);
    for (nfds_t i = 0; i < n; ++i) fds[i].revents = 0;
    if (g_pollCalls == 1) {
      EXPECT_EQ(POLLIN, fds[0].events);
      EXPECT_EQ(POLLIN, fds[1].events);
      EXPECT_EQ(POLLIN, fds[2].events);
      fds[1].revents = POLLIN;
      fds[2].revents = POLLIN;
      fds[3].revents = POLLIN;
      fds[4].revents = POLLIN;
      fds[5].revents = POLLIN;
      return 5;
    }
    fds[0].revents = POLLIN;
    return 1;
  };

  EXPECT_EQ(nullptr, rasThreadMain(nullptr));
  EXPECT_EQ(2, g_pollCalls);
  ASSERT_EQ(2u, timeouts.size());
  EXPECT_EQ(1000, timeouts[0]);
  EXPECT_EQ(251, timeouts[1]);
  EXPECT_EQ(1, g_netAcceptCalls);
  EXPECT_EQ(1, g_clientAcceptCalls);
  EXPECT_EQ(1, g_sockEventCalls);
  EXPECT_EQ(1, g_clientEventCalls);
  EXPECT_EQ(3, g_lastSockPollIdx);
  EXPECT_EQ(4, g_lastClientPollIdx);
  EXPECT_EQ(&rasSock, g_lastSockEventSocket);
  EXPECT_EQ(&client, g_lastClientEventClient);
  for (int calls : g_timeoutCalls) EXPECT_EQ(1, calls);
  for (int calls : g_cleanupCalls) EXPECT_EQ(1, calls);
}

TEST_F(RasMicrotest, ThreadMainToleratesPollErrorAndInvalidFdBeforeTerminating) {
  rasNotificationPipe[0] = 51;
  InitPollFds(4);
  rasPfds[3].fd = 77;

  SetPairNotification(RAS_TERMINATE);
  g_nextWakeupOverride = 1;

  std::vector<int> timeouts;
  g_poll = [&](pollfd* fds, nfds_t n, int timeout) {
    timeouts.push_back(timeout);
    for (nfds_t i = 0; i < n; ++i) fds[i].revents = 0;
    if (g_pollCalls == 1) {
      errno = EBADF;
      return -1;
    }
    if (g_pollCalls == 2) {
      fds[3].revents = POLLNVAL;
      return 1;
    }
    EXPECT_EQ(POLL_FD_IGNORE, fds[3].fd);
    fds[0].revents = POLLIN;
    return 1;
  };

  EXPECT_EQ(nullptr, rasThreadMain(nullptr));
  EXPECT_EQ(3, g_pollCalls);
  ASSERT_EQ(3u, timeouts.size());
  EXPECT_EQ(1000, timeouts[0]);
  EXPECT_EQ(1, timeouts[1]);
  EXPECT_EQ(1, timeouts[2]);
  for (int calls : g_timeoutCalls) EXPECT_EQ(2, calls);
}

TEST_F(RasMicrotest, ThreadMainTreatsInterruptedPollAsAnEmptyIteration) {
  rasNotificationPipe[0] = 51;
  SetPairNotification(RAS_TERMINATE);
  g_poll = [](pollfd* fds, nfds_t n, int) {
    for (nfds_t i = 0; i < n; ++i) fds[i].revents = 0;
    if (g_pollCalls == 1) {
      errno = EINTR;
      return -1;
    }
    fds[0].revents = POLLIN;
    return 1;
  };

  EXPECT_EQ(nullptr, rasThreadMain(nullptr));
  EXPECT_EQ(2, g_pollCalls);
  for (int calls : g_timeoutCalls) EXPECT_EQ(1, calls);
}

TEST_F(RasMicrotest, MsgAllocReturnsZeroedPayloadAndFreeAcceptsNull) {
  rasMsg* msg = nullptr;
  ASSERT_EQ(ncclSuccess, rasMsgAlloc(&msg, rasMsgLength(RAS_MSG_KEEPALIVE)));
  ASSERT_NE(nullptr, msg);
  EXPECT_EQ(RAS_MSG_NONE, msg->type);
  rasMsgFree(msg);
  rasMsgFree(nullptr);
}

TEST_F(RasMicrotest, ConnEnqueueBackInitializesMetadataAndArmsReadySocket) {
  InitPollFds(1);
  rasSocket sock{};
  rasConnection conn{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_READY, RAS_MSG_KEEPALIVE, 0);

  rasMsgMeta* meta = ncclIntruQueueHead(&conn.sendQ);
  ASSERT_NE(nullptr, meta);
  EXPECT_EQ(0, meta->offset);
  EXPECT_EQ((int)rasMsgLength(RAS_MSG_KEEPALIVE), meta->length);
  EXPECT_NE(0, rasPfds[0].events & POLLOUT);
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnEnqueueFrontPrecedesExistingMessage) {
  rasConnection conn{};
  OwnedMsg first(rasMsgLength(RAS_MSG_KEEPALIVE), rasMsgAlloc, rasMsgFree);
  OwnedMsg second(rasMsgLength(RAS_MSG_CONNINIT), rasMsgAlloc, rasMsgFree);
  ASSERT_NE(nullptr, first.get());
  ASSERT_NE(nullptr, second.get());
  first.get()->type = RAS_MSG_KEEPALIVE;
  second.get()->type = RAS_MSG_CONNINIT;
  rasMsg* firstRaw = first.release();
  rasMsg* secondRaw = second.release();
  rasConnEnqueueMsg(&conn, firstRaw, rasMsgLength(RAS_MSG_KEEPALIVE), false);
  rasConnEnqueueMsg(&conn, secondRaw, rasMsgLength(RAS_MSG_CONNINIT), true);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  EXPECT_EQ(secondRaw, &ncclIntruQueueHead(&conn.sendQ)->msg);
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnEnqueueHandshakeArmsOnlyConnInitMessage) {
  InitPollFds(1);
  rasSocket sock{};
  rasConnection conn{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_HANDSHAKE, RAS_MSG_CONNINIT, 0);
  EXPECT_NE(0, rasPfds[0].events & POLLOUT);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  FreeSendQueue(&conn);

  rasPfds[0].events = 0;
  EnqueueMessage(&conn, &sock, RAS_SOCK_HANDSHAKE, RAS_MSG_KEEPALIVE, 0);
  EXPECT_EQ(0, rasPfds[0].events & POLLOUT);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnSendEmptyQueueReportsAllSent) {
  rasConnection conn{};
  rasSocket sock{};
  conn.sock = &sock;
  bool closed = true;  // sentinel: rasConnSendMsg must clear it
  bool allSent = false;
  EXPECT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_FALSE(closed);
  EXPECT_TRUE(allSent);
}

TEST_F(RasMicrotest, ConnSendHandshakeBlocksNonInitMessageWithoutCallingSocket) {
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_HANDSHAKE, RAS_MSG_KEEPALIVE);
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int, int*, bool*) {
    ++calls;
    return ncclSuccess;
  };
  bool closed;
  bool allSent = false;
  EXPECT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_EQ(0, calls);
  EXPECT_TRUE(allSent);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnSendHandshakeAllowsConnInitMessage) {
  InitPollFds(1);
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_HANDSHAKE, RAS_MSG_CONNINIT, 0);
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int size, int* offset, bool* closed) {
    ++calls;
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  bool closed;
  bool allSent = false;
  EXPECT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_EQ(2, calls);
  EXPECT_TRUE(allSent);
  EXPECT_TRUE(ncclIntruQueueEmpty(&conn.sendQ));
}

TEST_F(RasMicrotest, ConnSendCompleteMessageDequeuesIt) {
  rasConnection conn{};
  rasSocket sock{};
  // Closed avoids arming rasPfds; rasConnSendMsg itself accepts this state.
  EnqueueMessage(&conn, &sock, RAS_SOCK_CLOSED, RAS_MSG_KEEPALIVE);
  int calls = 0;
  g_ncclSocketProgress = [&](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    EXPECT_EQ(NCCL_SOCKET_SEND, op);
    ++calls;
    EXPECT_EQ(RAS_MSG_KEEPALIVE,
              reinterpret_cast<const rasMsg*>(static_cast<char*>(ptr) + sizeof(int))->type);
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  bool closed;
  bool allSent = false;
  EXPECT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_EQ(2, calls);
  EXPECT_TRUE(allSent);
  EXPECT_TRUE(ncclIntruQueueEmpty(&conn.sendQ));
}

TEST_F(RasMicrotest, InitDiagnosticsReplyReleasesOnlyItsGenerationAfterTheLastByte) {
  DiagInitComm rank(1), other(2);
  ras_test::InstallNcclComms({&rank.comm, &other.comm});
  InitPollFds(1);
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_READY, RAS_MSG_COLLRESP, 0);
  auto* meta = ncclIntruQueueHead(&conn.sendQ);
  ASSERT_NE(nullptr, meta);
  meta->initDiag.hasCommFilter = true;
  meta->initDiag.commFilter = rank.ctx.commFilter;
  meta->initDiag.generation = rank.ctx.generation;

  bool finish = false;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int size, int* offset, bool* closed) {
    *offset = (size == sizeof(int) || finish) ? size : size - 1;
    *closed = false;
    return ncclSuccess;
  };
  bool closed, allSent;
  ASSERT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_FALSE(allSent);
  EXPECT_FALSE(rank.comm.rasInitDiagFinished);
  finish = true;
  ASSERT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_TRUE(allSent);
  EXPECT_TRUE(rank.comm.rasInitDiagFinished);
  EXPECT_FALSE(other.comm.rasInitDiagFinished);
}

TEST_F(RasMicrotest, ConnSendPartialLengthKeepsMessageQueued) {
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_CLOSED, RAS_MSG_KEEPALIVE);
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int* offset, bool* closed) {
    *offset = 2;
    *closed = false;
    return ncclSuccess;
  };
  bool closed;
  bool allSent = true;
  EXPECT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_FALSE(allSent);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  EXPECT_EQ(2, ncclIntruQueueHead(&conn.sendQ)->offset);
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnSendClosedSocketReturnsWithoutDequeuing) {
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_CLOSED, RAS_MSG_KEEPALIVE);
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int*, bool* closed) {
    *closed = true;
    return ncclSuccess;
  };
  bool closed = false;
  bool allSent = false;
  EXPECT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_TRUE(closed);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnSendPartialBodyKeepsMessageQueued) {
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_CLOSED, RAS_MSG_KEEPALIVE);
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int size, int* offset, bool* closed) {
    ++calls;
    *offset = calls == 1 ? size : size - 1;
    *closed = false;
    return ncclSuccess;
  };
  bool closed;
  bool allSent = true;
  EXPECT_EQ(ncclSuccess, rasConnSendMsg(&conn, &closed, &allSent));
  EXPECT_EQ(2, calls);
  EXPECT_FALSE(allSent);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnSendSocketErrorPropagates) {
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_CLOSED, RAS_MSG_KEEPALIVE);
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int*, bool*) { return ncclSystemError; };
  bool closed;
  bool allSent;
  EXPECT_EQ(ncclSystemError, rasConnSendMsg(&conn, &closed, &allSent));
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnFlushSendsQueueAndDisarmsPollout) {
  InitPollFds(1);
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_READY, RAS_MSG_KEEPALIVE, 0);
  ASSERT_NE(0, rasPfds[0].events & POLLOUT);
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int size, int* offset, bool* closed) {
    ++calls;
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  g_clockNano = 123 * CLOCK_UNITS_PER_SEC;
  rasConnFlushMsgs(&conn);
  EXPECT_EQ(2, calls);
  EXPECT_TRUE(ncclIntruQueueEmpty(&conn.sendQ));
  EXPECT_EQ(0, rasPfds[0].events & POLLOUT);
  EXPECT_EQ(123 * CLOCK_UNITS_PER_SEC, (uint64_t)sock.lastSendTime);
}

TEST_F(RasMicrotest, ConnFlushPartialSendKeepsPolloutArmed) {
  InitPollFds(1);
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_READY, RAS_MSG_KEEPALIVE, 0);
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int* offset, bool* closed) {
    *offset = 2;
    *closed = false;
    return ncclSuccess;
  };
  rasConnFlushMsgs(&conn);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  EXPECT_EQ(2, ncclIntruQueueHead(&conn.sendQ)->offset);
  EXPECT_NE(0, rasPfds[0].events & POLLOUT);
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnFlushWithoutProgressKeepsTheLastSendTime) {
  InitPollFds(1);
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_READY, RAS_MSG_KEEPALIVE, 0);
  sock.lastSendTime = 17;
  g_clockNano = 99;
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int*, bool* closed) {
    *closed = false;
    return ncclSuccess;
  };
  rasConnFlushMsgs(&conn);
  EXPECT_EQ(17, sock.lastSendTime);
  EXPECT_NE(0, rasPfds[0].events & POLLOUT);
  FreeSendQueue(&conn);
  rasConnFlushMsgs(&conn);
  EXPECT_EQ(17, sock.lastSendTime);
  EXPECT_EQ(0, rasPfds[0].events & POLLOUT);
}

TEST_F(RasMicrotest, ConnFlushLeavesErrorsAndClosedSocketsToEventLoop) {
  InitPollFds(1);
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_READY, RAS_MSG_KEEPALIVE, 0);
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int*, bool* closed) {
    *closed = true;
    return ncclSuccess;
  };
  rasConnFlushMsgs(&conn);
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int*, bool*) { return ncclSystemError; };
  rasConnFlushMsgs(&conn);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  EXPECT_NE(0, rasPfds[0].events & POLLOUT);
  EXPECT_EQ(0, sock.lastSendTime);
  EXPECT_EQ(0, g_socketTerminateCalls);
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, ConnFlushSkipsSocketsThatAreNotReady) {
  InitPollFds(1);
  rasConnection conn{};
  rasSocket sock{};
  EnqueueMessage(&conn, &sock, RAS_SOCK_HANDSHAKE, RAS_MSG_CONNINIT, 0);
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void*, int, int*, bool*) {
    ++calls;
    return ncclSuccess;
  };
  rasConnFlushMsgs(&conn);
  conn.sock = nullptr;
  rasConnFlushMsgs(&conn);
  EXPECT_EQ(0, calls);
  ASSERT_FALSE(ncclIntruQueueEmpty(&conn.sendQ));
  FreeSendQueue(&conn);
}

TEST_F(RasMicrotest, MsgRecvCompletesLengthThenBodyAndResetsSocketState) {
  rasSocket sock{};
  const int msgLen = rasMsgLength(RAS_MSG_KEEPALIVE);
  int calls = 0;
  g_ncclSocketProgress = [&](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    EXPECT_EQ(NCCL_SOCKET_RECV, op);
    ++calls;
    if (calls == 1) {
      *static_cast<int*>(ptr) = msgLen;
    } else {
      auto* msg = reinterpret_cast<rasMsg*>(static_cast<char*>(ptr) + sizeof(int));
      msg->type = RAS_MSG_KEEPALIVE;
    }
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed;
  ASSERT_EQ(ncclSuccess, rasMsgRecv(&sock, &msg, &closed));
  ASSERT_NE(nullptr, msg);
  EXPECT_EQ(RAS_MSG_KEEPALIVE, msg->type);
  EXPECT_EQ(2, calls);
  EXPECT_EQ(0, sock.recvOffset);
  EXPECT_EQ(0, sock.recvLength);
  EXPECT_EQ(nullptr, sock.recvMsg);
  std::free(msg);
}

// Feeds rasMsgRecv a peer length prefix and expects rejection before the body is allocated.
void ExpectMsgRecvRejectsPeerLength(int peerLength) {
  rasSocket sock{};
  int calls = 0;
  g_ncclSocketProgress = [&](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    EXPECT_EQ(NCCL_SOCKET_RECV, op);
    ++calls;
    EXPECT_EQ(1, calls) << "rasMsgRecv proceeded to the body with length " << peerLength;
    // Writing on the body call would segfault: a zero-length allocation makes `ptr` `nullptr - sizeof(int)`.
    if (calls == 1) {
      *static_cast<int*>(ptr) = peerLength;
      *offset = size;
    }
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  EXPECT_EQ(ncclRemoteError, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(nullptr, msg);
  EXPECT_EQ(nullptr, sock.recvMsg) << "allocated a body for length " << peerLength;
  EXPECT_FALSE(closed);
  if (sock.recvMsg) {
    std::free(sock.recvMsg);
    sock.recvMsg = nullptr;
  }
}

TEST_F(RasMicrotest, MsgRecvRejectsNegativeLengthWithoutAllocating) {
  // Sign-extends to a huge size_t in ncclCallocQuiet, and overflows the body-receive arithmetic.
  ExpectMsgRecvRejectsPeerLength(-1);
}

TEST_F(RasMicrotest, MsgRecvRejectsMostNegativeLengthWithoutAllocating) {
  ExpectMsgRecvRejectsPeerLength(INT_MIN);
}

TEST_F(RasMicrotest, MsgRecvRejectsZeroLengthWithoutAllocating) {
  // A zero-byte body still yields a message that rasMsgHandle dereferences.
  ExpectMsgRecvRejectsPeerLength(0);
}

TEST_F(RasMicrotest, MsgRecvRejectsLengthTooShortToHoldMessageTypeWithoutAllocating) {
  // rasMsgHandle reads msg->type, so a body too short to hold it is refused from the prefix alone.
  ExpectMsgRecvRejectsPeerLength(1);
  ExpectMsgRecvRejectsPeerLength(RAS_MSG_MINLEN - 1);
}

// The type is only knowable once the body arrives, so lengths between RAS_MSG_MINLEN and the type's own
// length must be rejected at the body stage rather than handed to rasMsgHandle.
void ExpectMsgRecvRejectsBodyTooShortForType(rasMsgType type, int shortLength) {
  ASSERT_GE(shortLength, RAS_MSG_MINLEN);
  ASSERT_LT(shortLength, static_cast<int>(rasMsgLength(type)));
  rasSocket sock{};
  int calls = 0;
  g_ncclSocketProgress = [&](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    EXPECT_EQ(NCCL_SOCKET_RECV, op);
    ++calls;
    if (calls == 1) {
      *static_cast<int*>(ptr) = shortLength;
    } else {
      reinterpret_cast<rasMsg*>(static_cast<char*>(ptr) + sizeof(int))->type = type;
    }
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  EXPECT_EQ(ncclRemoteError, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(nullptr, msg) << "returned a message of type " << type << " truncated to " << shortLength;
  EXPECT_EQ(2, calls);
  EXPECT_FALSE(closed);
  // The socket state must be reset so the teardown that follows the error does not double-free the body.
  EXPECT_EQ(nullptr, sock.recvMsg);
  EXPECT_EQ(0, sock.recvOffset);
  EXPECT_EQ(0, sock.recvLength);
}

// Every message type the body-length check must cover. rasMsgType has no count or sentinel to iterate, so the
// list is written out here and AssertRasMsgTypesCoverTheEnum turns a missing entry into a build failure.
#define RAS_TEST_MSG_TYPES(X)                                                           \
  X(RAS_MSG_CONNINIT) X(RAS_MSG_CONNINITACK) X(RAS_MSG_KEEPALIVE)                       \
  X(RAS_MSG_PEERSUPDATE) X(RAS_MSG_COLLREQ) X(RAS_MSG_COLLRESP)
#define RAS_TEST_MSG_TYPE_ENTRY(type) type,
#define RAS_TEST_MSG_TYPE_CASE(type) case type:

constexpr rasMsgType kRasMsgTypes[] = {RAS_TEST_MSG_TYPES(RAS_TEST_MSG_TYPE_ENTRY)};

#pragma clang diagnostic push
#pragma clang diagnostic error "-Wswitch"
inline void AssertRasMsgTypesCoverTheEnum(rasMsgType type) {
  switch (type) { RAS_TEST_MSG_TYPES(RAS_TEST_MSG_TYPE_CASE) break; }
}
#pragma clang diagnostic pop

TEST_F(RasMicrotest, MsgRecvRejectsBodyTooShortForItsMessageType) {
  for (rasMsgType type : kRasMsgTypes) {
    AssertRasMsgTypesCoverTheEnum(type);
    // The two ends of the window: one byte short, and the shortest length the prefix check lets through.
    ExpectMsgRecvRejectsBodyTooShortForType(type, static_cast<int>(rasMsgLength(type)) - 1);
    ExpectMsgRecvRejectsBodyTooShortForType(type, RAS_MSG_MINLEN);
  }
}

TEST_F(RasMicrotest, MsgRecvRejectsCollReqTooShortToHoldItsCollectiveType) {
  // The collective type must be read before the required length is known, so reading it is itself an over-read
  // unless the body is long enough to contain it.
  const int shortLength =
    static_cast<int>(offsetof(rasMsg, collReq) + offsetof(rasCollRequest, type) + sizeof(rasCollectiveType)) - 1;
  rasSocket sock{};
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    if (++calls == 1)
      *static_cast<int*>(ptr) = shortLength;
    else
      reinterpret_cast<rasMsg*>(static_cast<char*>(ptr) + sizeof(int))->type = RAS_MSG_COLLREQ;
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  EXPECT_EQ(ncclRemoteError, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(nullptr, msg);
  EXPECT_EQ(nullptr, sock.recvMsg);
}

TEST_F(RasMicrotest, MsgRecvRejectsCollReqBodyTooShortForItsCollectiveType) {
  // RAS_MSG_COLLREQ's required length depends on the collective type nested inside the body.
  const auto collType = RAS_COLL_COMMS;
  const int shortLength = static_cast<int>(rasMsgLength(RAS_MSG_COLLREQ, collType)) - 1;
  rasSocket sock{};
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    if (++calls == 1) {
      *static_cast<int*>(ptr) = shortLength;
    } else {
      auto* body = reinterpret_cast<rasMsg*>(static_cast<char*>(ptr) + sizeof(int));
      body->type = RAS_MSG_COLLREQ;
      body->collReq.type = collType;
    }
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  EXPECT_EQ(ncclRemoteError, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(nullptr, msg);
  EXPECT_EQ(nullptr, sock.recvMsg);
}

// The element counts in the fixed part are peer-supplied too, so a complete fixed part can still claim a
// million peers in forty bytes and send the handlers indexing past the end of the allocation.
//
// Drives rasMsgRecv with a peer length prefix and a body written by `fill`, releasing anything allocated.
ncclResult_t MsgRecvWithBody(int peerLength, const std::function<void(rasMsg*)>& fill) {
  rasSocket sock{};
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    if (++calls == 1)
      *static_cast<int*>(ptr) = peerLength;
    else
      fill(reinterpret_cast<rasMsg*>(static_cast<char*>(ptr) + sizeof(int)));
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  ncclResult_t result = rasMsgRecv(&sock, &msg, &closed);
  std::free(msg);
  std::free(sock.recvMsg);
  return result;
}

TEST_F(RasMicrotest, MsgRecvRejectsPeersUpdateClaimingMorePeersThanItCarries) {
  const int msgLen = static_cast<int>(rasMsgLength(RAS_MSG_PEERSUPDATE));
  // One peer announced, none transmitted: rasMsgHandlePeersUpdate reads a rasPeerInfo past the body.
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_PEERSUPDATE;
    msg->peersUpdate.nPeers = 1;
  }));
  // The count the message would have to be gigabytes long to justify.
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_PEERSUPDATE;
    msg->peersUpdate.nPeers = 1000000;
  }));
  // A count large enough that the tail size itself overflows the arithmetic.
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_PEERSUPDATE;
    msg->peersUpdate.nPeers = INT_MAX;
  }));
  // A negative count never describes a tail at all.
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_PEERSUPDATE;
    msg->peersUpdate.nPeers = -1;
  }));
}

TEST_F(RasMicrotest, MsgRecvRejectsPeersUpdateClaimingMoreDeadPeersThanItCarries) {
  // Both tails count: a message long enough for its one peer is still short by one dead-peer address.
  const int msgLen = static_cast<int>(rasMsgLength(RAS_MSG_PEERSUPDATE) + sizeof(rasPeerInfo));
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_PEERSUPDATE;
    msg->peersUpdate.nPeers = 1;
    msg->peersUpdate.nDeadPeers = 1;
  }));
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_PEERSUPDATE;
    msg->peersUpdate.nPeers = 0;
    msg->peersUpdate.nDeadPeers = -1;
  }));
}

TEST_F(RasMicrotest, MsgRecvAcceptsPeersUpdateThatCarriesTheTailsItClaims) {
  const int msgLen = static_cast<int>(rasMsgLength(RAS_MSG_PEERSUPDATE) + 2 * sizeof(rasPeerInfo) +
                                      3 * sizeof(ncclSocketAddress));
  EXPECT_EQ(ncclSuccess, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_PEERSUPDATE;
    msg->peersUpdate.nPeers = 2;
    msg->peersUpdate.nDeadPeers = 3;
  }));
}

TEST_F(RasMicrotest, MsgRecvRejectsCollReqClaimingMoreSkippedCommsThanItCarries) {
  const int msgLen = static_cast<int>(rasMsgLength(RAS_MSG_COLLREQ, RAS_COLL_COMMS));
  // rasCollCommsIsSkipMissingRanks bsearches this array in place.
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_COLLREQ;
    msg->collReq.type = RAS_COLL_COMMS;
    msg->collReq.comms.nSkipMissingRanksComms = 1000000;
  }));
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_COLLREQ;
    msg->collReq.type = RAS_COLL_COMMS;
    msg->collReq.comms.nSkipMissingRanksComms = -1;
  }));
}

TEST_F(RasMicrotest, MsgRecvAcceptsCollReqThatCarriesTheSkippedCommsItClaims) {
  const int msgLen = static_cast<int>(rasMsgLength(RAS_MSG_COLLREQ, RAS_COLL_COMMS) + 2 * sizeof(rasCommId));
  EXPECT_EQ(ncclSuccess, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_COLLREQ;
    msg->collReq.type = RAS_COLL_COMMS;
    msg->collReq.comms.nSkipMissingRanksComms = 2;
  }));
}

TEST_F(RasMicrotest, MsgRecvRejectsCollRespClaimingMoreThanItCarries) {
  const int msgLen = static_cast<int>(rasMsgLength(RAS_MSG_COLLRESP));
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_COLLRESP;
    msg->collResp.nPeers = 1000000;
  }));
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_COLLRESP;
    msg->collResp.nPeers = -1;
  }));
  // rasCollDiagMerge memcpy()s nData bytes out of the body.
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_COLLRESP;
    msg->collResp.nData = 1;
  }));
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(msgLen, [](rasMsg* msg) {
    msg->type = RAS_MSG_COLLRESP;
    msg->collResp.nData = -1;
  }));
}

TEST_F(RasMicrotest, MsgRecvAcceptsCollRespThatCarriesTheTailsItClaims) {
  // One peer, so that the peers array ends unaligned and the sender has to pad before the data: with a
  // peer count that happens to land aligned the padding is zero and the rejecting case below becomes the
  // accepting one, leaving the alignment itself unpinned.  The assertion keeps that from going unnoticed.
  size_t msgLen = rasMsgLength(RAS_MSG_COLLRESP) + sizeof(ncclSocketAddress);
  const int unpaddedLen = static_cast<int>(msgLen) + 16;
  ALIGN_SIZE(msgLen, alignof(int64_t));
  msgLen += 16;
  ASSERT_NE(static_cast<int>(msgLen), unpaddedLen);

  auto fill = [](rasMsg* msg) {
    msg->type = RAS_MSG_COLLRESP;
    msg->collResp.nPeers = 1;
    msg->collResp.nData = 16;
  };
  // The sender aligns the data to int64_t, so a check that ignored the padding would reject this.
  EXPECT_EQ(ncclSuccess, MsgRecvWithBody(static_cast<int>(msgLen), fill));
  // And a message short by exactly that padding is not one the sender could have produced.
  EXPECT_EQ(ncclRemoteError, MsgRecvWithBody(unpaddedLen, fill));
}

TEST_F(RasMicrotest, MsgRecvAcceptsExactMinimumLengthForItsMessageType) {
  // The bound must not be so eager that it rejects legitimate traffic: a
  // message exactly as long as its type requires still has to get through.
  rasSocket sock{};
  const int msgLen = static_cast<int>(rasMsgLength(RAS_MSG_CONNINITACK));
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    if (++calls == 1) {
      *static_cast<int*>(ptr) = msgLen;
    } else {
      reinterpret_cast<rasMsg*>(static_cast<char*>(ptr) + sizeof(int))->type = RAS_MSG_CONNINITACK;
    }
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  ASSERT_EQ(ncclSuccess, rasMsgRecv(&sock, &msg, &closed));
  ASSERT_NE(nullptr, msg);
  EXPECT_EQ(RAS_MSG_CONNINITACK, msg->type);
  std::free(msg);
}

TEST_F(RasMicrotest, MsgRecvAcceptsLargestPermittedLength) {
  // RAS_MSG_MAXLEN itself is in range; only lengths beyond it are refused.
  rasSocket sock{};
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    ++calls;
    if (calls == 1) {
      *static_cast<int*>(ptr) = RAS_MSG_MAXLEN;
      *offset = size;
    }
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  EXPECT_EQ(ncclSuccess, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(2, calls) << "RAS_MSG_MAXLEN was rejected as out of range";
  ASSERT_NE(nullptr, sock.recvMsg);
  std::free(sock.recvMsg);
  sock.recvMsg = nullptr;
}

TEST_F(RasMicrotest, MsgRecvRejectsImplausiblyLargeLengthWithoutAllocating) {
  // Memory exhaustion: one ~1 GiB allocation per attacker socket.
  ExpectMsgRecvRejectsPeerLength(RAS_MSG_MAXLEN + 1);
  ExpectMsgRecvRejectsPeerLength(1 << 30);
  ExpectMsgRecvRejectsPeerLength(INT_MAX);
}

TEST_F(RasMicrotest, MsgRecvPartialLengthReturnsWithoutAllocatingBody) {
  rasSocket sock{};
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int* offset, bool* closed) {
    *offset = 2;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed;
  EXPECT_EQ(ncclSuccess, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(nullptr, msg);
  EXPECT_EQ(nullptr, sock.recvMsg);
  EXPECT_EQ(2, sock.recvOffset);
}

TEST_F(RasMicrotest, MsgRecvClosedDuringLengthReturnsImmediately) {
  rasSocket sock{};
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int*, bool* closed) {
    *closed = true;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  EXPECT_EQ(ncclSuccess, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_TRUE(closed);
  EXPECT_EQ(nullptr, msg);
  EXPECT_EQ(nullptr, sock.recvMsg);
}

TEST_F(RasMicrotest, MsgRecvSocketErrorPropagates) {
  rasSocket sock{};
  g_ncclSocketProgress = [](int, ncclSocket*, void*, int, int*, bool*) { return ncclSystemError; };
  rasMsg* msg = nullptr;
  bool closed;
  EXPECT_EQ(ncclSystemError, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(nullptr, msg);
  EXPECT_EQ(nullptr, sock.recvMsg);
}

TEST_F(RasMicrotest, MsgRecvBodySocketErrorPropagatesAndPreservesState) {
  rasSocket sock{};
  sock.recvLength = rasMsgLength(RAS_MSG_KEEPALIVE);
  sock.recvOffset = sizeof(sock.recvLength);
  sock.recvMsg = static_cast<rasMsg*>(std::calloc(1, sock.recvLength));
  ASSERT_NE(nullptr, sock.recvMsg);
  g_ncclSocketProgress = [](int op, ncclSocket*, void*, int, int*, bool*) {
    EXPECT_EQ(NCCL_SOCKET_RECV, op);
    return ncclSystemError;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  EXPECT_EQ(ncclSystemError, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(nullptr, msg);
  EXPECT_EQ(sizeof(sock.recvLength), sock.recvOffset);
  ASSERT_NE(nullptr, sock.recvMsg);
  std::free(sock.recvMsg);
  sock.recvMsg = nullptr;
}

TEST_F(RasMicrotest, MsgRecvClosedDuringBodyPreservesAllocatedMessage) {
  rasSocket sock{};
  const int msgLen = rasMsgLength(RAS_MSG_KEEPALIVE);
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    ++calls;
    if (calls == 1) {
      *static_cast<int*>(ptr) = msgLen;
      *offset = size;
      *closed = false;
    } else {
      *closed = true;
    }
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed = false;
  EXPECT_EQ(ncclSuccess, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_TRUE(closed);
  EXPECT_EQ(nullptr, msg);
  ASSERT_NE(nullptr, sock.recvMsg);
  std::free(sock.recvMsg);
  sock.recvMsg = nullptr;
}

TEST_F(RasMicrotest, MsgRecvPartialBodyPreservesProgressForNextCall) {
  rasSocket sock{};
  const int msgLen = rasMsgLength(RAS_MSG_KEEPALIVE);
  int calls = 0;
  g_ncclSocketProgress = [&](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    ++calls;
    if (calls == 1) *static_cast<int*>(ptr) = msgLen;
    *offset = calls == 1 ? size : size - 1;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed;
  EXPECT_EQ(ncclSuccess, rasMsgRecv(&sock, &msg, &closed));
  EXPECT_EQ(nullptr, msg);
  ASSERT_NE(nullptr, sock.recvMsg);
  EXPECT_EQ(msgLen + (int)sizeof(int) - 1, sock.recvOffset);
  std::free(sock.recvMsg);
  sock.recvMsg = nullptr;
}

TEST_F(RasMicrotest, MsgRecvResumesPartialBodyWithoutRereadingLength) {
  rasSocket sock{};
  sock.recvLength = rasMsgLength(RAS_MSG_KEEPALIVE);
  sock.recvOffset = sizeof(sock.recvLength) + 3;
  sock.recvMsg = static_cast<rasMsg*>(std::calloc(1, sock.recvLength));
  int calls = 0;
  g_ncclSocketProgress = [&](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    EXPECT_EQ(NCCL_SOCKET_RECV, op);
    EXPECT_EQ(sock.recvLength + (int)sizeof(sock.recvLength), size);
    ++calls;
    auto* msg = reinterpret_cast<rasMsg*>(static_cast<char*>(ptr) + sizeof(sock.recvLength));
    msg->type = RAS_MSG_KEEPALIVE;
    *offset = size;
    *closed = false;
    return ncclSuccess;
  };
  rasMsg* msg = nullptr;
  bool closed;
  ASSERT_EQ(ncclSuccess, rasMsgRecv(&sock, &msg, &closed));
  ASSERT_NE(nullptr, msg);
  EXPECT_EQ(RAS_MSG_KEEPALIVE, msg->type);
  EXPECT_EQ(1, calls);
  EXPECT_EQ(0, sock.recvOffset);
  EXPECT_EQ(0, sock.recvLength);
  EXPECT_EQ(nullptr, sock.recvMsg);
  std::free(msg);
}

TEST_F(RasMicrotest, GetNewPollEntryGrowsInChunksAndReusesVacancies) {
  int first = -1;
  ASSERT_EQ(ncclSuccess, rasGetNewPollEntry(&first));
  EXPECT_EQ(0, first);
  EXPECT_EQ(RAS_INCREMENT, nRasPfds);
  EXPECT_EQ(NCCL_INVALID_SOCKET, rasPfds[first].fd);

  rasPfds[0].fd = 7;
  int second = -1;
  ASSERT_EQ(ncclSuccess, rasGetNewPollEntry(&second));
  EXPECT_EQ(1, second);
  rasPfds[0].fd = NCCL_INVALID_SOCKET;
  rasPfds[0].events = POLLIN;
  rasPfds[0].revents = POLLOUT;
  int reused = -1;
  ASSERT_EQ(ncclSuccess, rasGetNewPollEntry(&reused));
  EXPECT_EQ(0, reused);
  EXPECT_EQ(0, rasPfds[0].events);
  EXPECT_EQ(0, rasPfds[0].revents);
}

TEST_F(RasMicrotest, GetNewPollEntryExpandsAgainWhenEverySlotIsOccupied) {
  int index;
  ASSERT_EQ(ncclSuccess, rasGetNewPollEntry(&index));
  ASSERT_EQ(RAS_INCREMENT, nRasPfds);
  for (int i = 0; i < nRasPfds; ++i) rasPfds[i].fd = i + 10;
  ASSERT_EQ(ncclSuccess, rasGetNewPollEntry(&index));
  EXPECT_EQ(RAS_INCREMENT, index);
  EXPECT_EQ(2 * RAS_INCREMENT, nRasPfds);
  EXPECT_EQ(NCCL_INVALID_SOCKET, rasPfds[index].fd);
  EXPECT_EQ(0, rasPfds[index].events);
  EXPECT_EQ(0, rasPfds[index].revents);
  rasPfds[index].fd = 99;
  int next = -1;
  ASSERT_EQ(ncclSuccess, rasGetNewPollEntry(&next));
  EXPECT_EQ(RAS_INCREMENT + 1, next);
  EXPECT_EQ(2 * RAS_INCREMENT, nRasPfds);
}
