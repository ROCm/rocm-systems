/******************************************************************************
 * Copyright (c) Microsoft Corporation.
 * Modifications Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include <sys/resource.h>

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "bootstrap.hpp"
#include "log.hpp"
#include "utils.hpp"
#include "util.hpp"
#include "socket.hpp"
#include "memfabric/amdsmi_loader.hpp"
#include "memfabric/pod_detection.hpp"

namespace rocshmem {

/* Socket Interface Selection type */
enum bootstrapInterface_t { findSubnetIf = -1, dontCareIf = -2 };

struct ExtInfo {
  int rank;
  int nRanks;
  SocketAddress extAddressListenRoot;
  SocketAddress extAddressListen;
};

 void Bootstrap::groupBarrier(const std::vector<int>& ranks) {
  int dummy = 0;
  for (auto rank : ranks) {
    if (rank != this->getRank()) {
      this->send(static_cast<void*>(&dummy), sizeof(dummy), rank, 0);
    }
  }
  for (auto rank : ranks) {
    if (rank != this->getRank()) {
      this->recv(static_cast<void*>(&dummy), sizeof(dummy), rank, 0);
    }
  }
}

 void Bootstrap::groupAllGather(void* allData, int size, const std::vector<int>& ranks) {
   char* data = static_cast<char*>(allData);
   int rank = this->getRank();
   int nRanks = ranks.size();
   int rank_pos = -1;

   // Confirm that rank is in the vectors of ranks
   for (size_t i = 0; i < ranks.size(); i++) {
     if (rank == ranks[i]) {
       rank_pos = i;
       break;
     }
   }

   if (rank_pos == -1) {
     ERROR("groupAllGather: called with process that is not in list of ranks");
   }

   LOG_TRACE("groupAllGather: rank %d nranks %d size %d", rank, nRanks, size);

   int sendto = (rank_pos + 1 + nRanks) % nRanks;
   int recvfrom = (rank_pos - 1 + nRanks) % nRanks;
   for (int i = 0; i < nRanks - 1; i++) {
     size_t rSlice = (rank_pos - i - 1 + nRanks) % nRanks;
     size_t sSlice = (rank_pos - i + nRanks) % nRanks;

     char *tmpsend = data + sSlice * size;
     char *tmprecv = data + rSlice * size;
     this->send(tmpsend, size, ranks[sendto], i);
     this->recv(tmprecv, size, ranks[recvfrom], i);
   }

   //LOG_TRACE("groupAllGather: rank %d nranks %d size %d - DONE", rank, nRanks, size);
 }

 void Bootstrap::groupAlltoall(void* allData, int size, const std::vector<int>& ranks) {
   char* data = static_cast<char*>(allData);
   int num_pes = ranks.size();
   int rank = this->getRank();
   int rank_pos = -1;

   // Confirm that rank is in the vectors of ranks
   for (size_t i = 0; i < ranks.size(); i++) {
     if (rank == ranks[i]) {
       rank_pos = i;
       break;
     }
   }

   if (rank_pos == -1) {
     ERROR("groupAlltoall: called with process that is not in list of ranks");
   }

   LOG_TRACE("groupAlltoall: rank %d nranks %d size %d", rank, num_pes, size);

   // Since this is an in-place algorithm, allocate temporary receive buffer
   char *recv_buf = new char[size * num_pes];
   std::memset(recv_buf, 0, num_pes * size);

   // Perform pairwise exchange - local copy is omitted
   for (int step = 1; step < num_pes; step++) {
     int sendto   = (rank_pos + step) % num_pes;
     int recvfrom = (rank_pos + num_pes - step) % num_pes;

     char *tmpsend = (char*)data + (ptrdiff_t)sendto * size;
     char *tmprecv = (char*)recv_buf + (ptrdiff_t)recvfrom * size;

     this->send(tmpsend, size, ranks[sendto], step /* used as tag */);
     this->recv(tmprecv, size, ranks[recvfrom], step);
   }

   //Since this is an in_place all-to-all, copy data back into the user buffer
   for (int step = 0; step < num_pes; step++) {
     if (step == rank_pos) continue;
     std::memcpy(&data[step*size], &recv_buf[step*size], size);
   }

   //LOG_TRACE("groupAlltoall: rank %d nranks %d size %d DONE ", rank, num_pes, size);
   delete[] recv_buf;
 }

 void Bootstrap::send(const std::vector<char>& data, int peer, int tag) {
  size_t size = data.size();
  send((void*)&size, sizeof(size_t), peer, tag);
  send((void*)data.data(), data.size(), peer, tag + 1);
}

 void Bootstrap::recv(std::vector<char>& data, int peer, int tag) {
  size_t size;
  recv((void*)&size, sizeof(size_t), peer, tag);
  data.resize(size);
  recv((void*)data.data(), data.size(), peer, tag + 1);
}

struct UniqueIdInternal {
  uint64_t magic;
  union SocketAddress addr;
};
static_assert(sizeof(UniqueIdInternal) <= sizeof(rocshmem_uniqueid_t), "UniqueIdInternal is too large to fit into rocshmem_uniqueid_t");

class TcpBootstrap::Impl {
 public:
  static rocshmem_uniqueid_t createUniqueId();
  static rocshmem_uniqueid_t getUniqueId(const UniqueIdInternal& uniqueId);

  Impl(int rank, int nRanks);
  ~Impl();
  void initialize(const rocshmem_uniqueid_t& uniqueId, int64_t timeoutSec);
  void establishConnections(int64_t timeoutSec);
  rocshmem_uniqueid_t getUniqueId() const;
  int getRank();
  int getNranks();
  int getNranksPerNode();
  std::vector<int> getLocalRanks();
  std::vector<int> getIpcCapableRanks();
  void allGather(void* allData, int size);
  void send(void* data, int size, int peer, int tag);
  void recv(void* data, int size, int peer, int tag);
  void barrier();
  void close();

 private:
  UniqueIdInternal uniqueId_;
  int rank_;
  int nRanks_;
  int nRanksPerNode_;
  bool netInitialized;
  std::unique_ptr<Socket> listenSockRoot_;
  std::unique_ptr<Socket> listenSock_;
  std::unique_ptr<Socket> ringRecvSocket_;
  std::unique_ptr<Socket> ringSendSocket_;
  std::vector<SocketAddress> peerCommAddresses_;
  std::vector<int> barrierArr_;
  std::unique_ptr<uint32_t> abortFlagStorage_;
  volatile uint32_t* abortFlag_;
  std::thread rootThread_;
  SocketAddress netIfAddr_;
  std::unordered_map<std::pair<int, int>, std::shared_ptr<Socket>, PairHash> peerSendSockets_;
  std::unordered_map<std::pair<int, int>, std::shared_ptr<Socket>, PairHash> peerRecvSockets_;
  // TLS mode only: incoming peer connections are accepted (handshake + peer/tag
  // header) by a background thread and handed to recv() through
  // peerRecvSockets_, guarded by peerRecvMutex_.
  std::thread peerAcceptThread_;
  std::atomic<bool> peerAcceptStop_{false};
  std::mutex peerRecvMutex_;
  std::condition_variable peerRecvCv_;
  std::vector<int> localRanks_;
  std::vector<int> ipcCapableRanks_;

  void netSend(Socket* sock, const void* data, int size);
  bool netRecv(Socket* sock, void* data, int size);

  std::shared_ptr<Socket> getPeerSendSocket(int peer, int tag);
  std::shared_ptr<Socket> getPeerRecvSocket(int peer, int tag);
  void peerAcceptLoop();
  void stopPeerAcceptThread();

  static void assignPortToUniqueId(UniqueIdInternal& uniqueId);
  static void netInit(std::string ipPortPair, std::string interface, SocketAddress& netIfAddr);
  std::vector<int> detectIpcCapableRanks();

  void bootstrapCreateRoot();
  void bootstrapRoot();
  void getRemoteAddresses(Socket* listenSock, std::vector<SocketAddress>& rankAddresses,
                          std::vector<SocketAddress>& rankAddressesRoot, int& rank);
  void sendHandleToPeer(int peer, const std::vector<SocketAddress>& rankAddresses,
                        const std::vector<SocketAddress>& rankAddressesRoot);
};

rocshmem_uniqueid_t TcpBootstrap::Impl::createUniqueId() {
  UniqueIdInternal uniqueId;
  SocketAddress netIfAddr;
  netInit("", "", netIfAddr);
  getRandomData(&uniqueId.magic, sizeof(uniqueId.magic));
  std::memcpy(&uniqueId.addr, &netIfAddr, sizeof(SocketAddress));
  assignPortToUniqueId(uniqueId);
  return getUniqueId(uniqueId);
}

rocshmem_uniqueid_t TcpBootstrap::Impl::getUniqueId(const UniqueIdInternal& uniqueId) {
  rocshmem_uniqueid_t ret;
  std::memcpy(&ret, &uniqueId, sizeof(uniqueId));
  return ret;
}

TcpBootstrap::Impl::Impl(int rank, int nRanks)
    : rank_(rank),
      nRanks_(nRanks),
      nRanksPerNode_(0),
      netInitialized(false),
      peerCommAddresses_(nRanks, SocketAddress()),
      barrierArr_(nRanks, 0),
      abortFlagStorage_(new uint32_t(0)),
      abortFlag_(abortFlagStorage_.get()) {}

rocshmem_uniqueid_t TcpBootstrap::Impl::getUniqueId() const { return getUniqueId(uniqueId_); }

int TcpBootstrap::Impl::getRank() { return rank_; }

int TcpBootstrap::Impl::getNranks() { return nRanks_; }

std::vector<int>  TcpBootstrap::Impl::getLocalRanks() {
  // Ensure localRanks_ is populated
  if (localRanks_.empty() && nRanksPerNode_ == 0) {
    getNranksPerNode();  // This populates localRanks_
  }
  return localRanks_;
}

std::vector<int>  TcpBootstrap::Impl::getIpcCapableRanks() {
#ifdef HAVE_AMDSMI_GPU_FABRIC_INFO
  // Lazy initialization: detect IPC-capable ranks on first call
  if (ipcCapableRanks_.empty()) {
    ipcCapableRanks_ = detectIpcCapableRanks();
  }
  return ipcCapableRanks_;
#else
  // This function should not be called without HAVE_AMDSMI_GPU_FABRIC_INFO
  // Callers should check allocator type and call getLocalRanks() instead
  fprintf(stderr, "ROCSHMEM_ERROR: getIpcCapableRanks() called but HAVE_AMDSMI_GPU_FABRIC_INFO is not defined.\n"
                  "This is a programming error. Use getLocalRanks() instead.\n");
  abort();
#endif
}

void TcpBootstrap::Impl::initialize(const rocshmem_uniqueid_t& uniqueId, int64_t timeoutSec) {
  if (!netInitialized) {
    netInit("", "", netIfAddr_);
    netInitialized = true;
  }

  std::memcpy(&uniqueId_, &uniqueId, sizeof(uniqueId_));
  if (rank_ == 0) {
    bootstrapCreateRoot();
  }

  char line[SOCKET_NAME_MAXLEN + 1];
  SocketToString(&uniqueId_.addr, line, sizeof(line));
  LOG_INFO("rank %d nranks %d - connecting to %s", rank_, nRanks_, line);
  establishConnections(timeoutSec);
}

TcpBootstrap::Impl::~Impl() {
  stopPeerAcceptThread();
  if (abortFlag_) {
    *abortFlag_ = 1;
  }
  if (rootThread_.joinable()) {
    rootThread_.join();
  }
}

void TcpBootstrap::Impl::getRemoteAddresses(Socket* listenSock, std::vector<SocketAddress>& rankAddresses,
                                            std::vector<SocketAddress>& rankAddressesRoot, int& rank) {
  ExtInfo info;
  SocketAddress zero;
  std::memset(&zero, 0, sizeof(SocketAddress));

  {
    Socket sock(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown, abortFlag_);
    sock.accept(listenSock);
    if (!netRecv(&sock, &info, sizeof(info))) {
      LOG_WARN("Bootstrap Root : discarding malformed check-in");
      return;
    }
  }

  if (this->nRanks_ != info.nRanks) {
    ERROR("Bootstrap Root : mismatch in rank count from procs %d : %d\n", this->nRanks_, info.nRanks);
    return;
  }

  // info.rank is peer-supplied and is used below to index nRanks_-element
  // vectors. Reject out-of-range values before any subscript to prevent a
  // heap out-of-bounds read/write (CWE-129/CWE-787).
  if (info.rank < 0 || info.rank >= this->nRanks_) {
    ERROR("Bootstrap Root : invalid rank %d of %d from peer\n", info.rank, this->nRanks_);
    return;
  }

  if (std::memcmp(&zero, &rankAddressesRoot[info.rank], sizeof(SocketAddress)) != 0) {
    ERROR("Bootstrap Root : rank %d of %d has already checked in\n", info.rank, this->nRanks_);
    return;
  }

  // Save the connection handle for that rank
  rankAddressesRoot[info.rank] = info.extAddressListenRoot;
  rankAddresses[info.rank] = info.extAddressListen;
  rank = info.rank;
}

void TcpBootstrap::Impl::sendHandleToPeer(int peer, const std::vector<SocketAddress>& rankAddresses,
                                          const std::vector<SocketAddress>& rankAddressesRoot) {
  int next = (peer + 1) % nRanks_;
  Socket sock(&rankAddressesRoot[peer], uniqueId_.magic, SocketTypeBootstrap, abortFlag_);
  sock.connect();
  netSend(&sock, &rankAddresses[next], sizeof(SocketAddress));
}

void TcpBootstrap::Impl::assignPortToUniqueId(UniqueIdInternal& uniqueId) {
  std::unique_ptr<Socket> socket = std::make_unique<Socket>(&uniqueId.addr, uniqueId.magic, SocketTypeBootstrap);
  socket->bind();
  uniqueId.addr = socket->getAddr();
}

void TcpBootstrap::Impl::bootstrapCreateRoot() {
  listenSockRoot_ = std::make_unique<Socket>(&uniqueId_.addr, uniqueId_.magic, SocketTypeBootstrap, abortFlag_, 0);
  listenSockRoot_->bindAndListen();
  uniqueId_.addr = listenSockRoot_->getAddr();

  rootThread_ = std::thread([this]() {
      // try {
      bootstrapRoot();
      //} catch (const std::exception& e) {
      //if (abortFlag_ && *abortFlag_) r;
      //throw e;
      //}
  });
}

void TcpBootstrap::Impl::bootstrapRoot() {
  int numCollected = 0;
  std::vector<SocketAddress> rankAddresses(nRanks_, SocketAddress());
  // for initial rank <-> root information exchange
  std::vector<SocketAddress> rankAddressesRoot(nRanks_, SocketAddress());

  std::memset(rankAddresses.data(), 0, sizeof(SocketAddress) * nRanks_);
  std::memset(rankAddressesRoot.data(), 0, sizeof(SocketAddress) * nRanks_);

  LOG_TRACE("BEGIN bootstrapRoot");
  /* Receive addresses from all ranks */
  do {
    int rank;
    getRemoteAddresses(listenSockRoot_.get(), rankAddresses, rankAddressesRoot, rank);
    ++numCollected;
    LOG_INFO("Received connect from rank %d total %d/%d", rank, numCollected, nRanks_);
  } while (numCollected < nRanks_ && (!abortFlag_ || *abortFlag_ == 0));

  if (abortFlag_ && *abortFlag_) {
    LOG_TRACE("ABORTED");
    return;
  }

  LOG_TRACE("COLLECTED ALL %d HANDLES", nRanks_);

  // Send the connect handle for the next rank in the AllGather ring
  for (int peer = 0; peer < nRanks_; ++peer) {
    sendHandleToPeer(peer, rankAddresses, rankAddressesRoot);
  }

  LOG_TRACE("DONE bootstrapRoot");
}

void TcpBootstrap::Impl::netInit(std::string ipPortPair, std::string interface,
                                 SocketAddress& netIfAddr) {
  char netIfName[MAX_IF_NAME_SIZE + 1];
  if (!ipPortPair.empty()) {
    if (interface != "") {
      // we know the <interface>
      int ret = FindInterfaces(netIfName, &netIfAddr, MAX_IF_NAME_SIZE, 1, interface.c_str());
      if (ret <= 0) {
        ERROR("NET/Socket : No interface named %s found\n", interface.c_str());
        return;
      }
    } else {
      // we do not know the <interface> try to match it next
      SocketAddress remoteAddr;
      SocketGetAddrFromString(&remoteAddr, ipPortPair.c_str());
      if (FindInterfaceMatchSubnet(netIfName, &netIfAddr, &remoteAddr, MAX_IF_NAME_SIZE, 1) <= 0) {
        ERROR("NET/Socket : No usable listening interface found\n");
        return;
      }
    }

  } else {
    int ret = FindInterfaces(netIfName, &netIfAddr, MAX_IF_NAME_SIZE, 1);
    if (ret <= 0) {
      ERROR("TcpBootstrap : no socket interface found\n");
      return;
    }
  }

  char line[SOCKET_NAME_MAXLEN + MAX_IF_NAME_SIZE + 2];
  std::snprintf(line, sizeof(line), " %s:", netIfName);
  SocketToString(&netIfAddr, line + strlen(line), sizeof(line) - strlen(line));
  LOG_INFO("TcpBootstrap : Using%s", line);
}

#define TIMEOUT(__exp)                                                      \
  do {                                                                      \
    try {                                                                   \
      __exp;                                                                \
    } catch (const Error& e) {                                              \
      if (e.getErrorCode() == ErrorCode::Timeout) {                         \
        throw Error("TcpBootstrap connection timeout", ErrorCode::Timeout); \
      }                                                                     \
      throw;                                                                \
    }                                                                       \
  } while (0);

void TcpBootstrap::Impl::establishConnections(int64_t timeoutSec) {
  const int64_t connectionTimeoutUs = timeoutSec * 1000000;
  Timer timer;
  SocketAddress nextAddr;
  ExtInfo info;

  LOG_TRACE("establishConnections: rank %d nranks %d", rank_, nRanks_);

  auto getLeftTime = [&]() {
    if (connectionTimeoutUs < 0) {
      // no timeout: always return a large number
      return int64_t(1e9);
    }
    int64_t timeout = connectionTimeoutUs - timer.elapsed();
    if (timeout <= 0) {
      ERROR("TcpBootstrap connection timeout\n");
      return (long int)-1;
    }
    return timeout;
  };

  info.rank = rank_;
  info.nRanks = nRanks_;

  uint64_t magic = uniqueId_.magic;
  // Create socket for other ranks to contact me
  listenSock_ = std::make_unique<Socket>(&netIfAddr_, magic, SocketTypeBootstrap, abortFlag_);
  listenSock_->bindAndListen();
  info.extAddressListen = listenSock_->getAddr();

  {
    // Create socket for root to contact me
    Socket lsock(&netIfAddr_, magic, SocketTypeBootstrap, abortFlag_);
    lsock.bindAndListen();
    info.extAddressListenRoot = lsock.getAddr();

    // stagger connection times to avoid an overload of the root
    auto randomSleep = [](int rank) {
      timespec tv;
      tv.tv_sec = rank / 1000;
      tv.tv_nsec = 1000000 * (rank % 1000);
      LOG_TRACE("rank %d delaying connection to root by %ld sec %ld nsec", rank,
            tv.tv_sec, tv.tv_nsec);
      (void)nanosleep(&tv, NULL);
    };
    if (nRanks_ > 128) {
      randomSleep(rank_);
    }

    // send info on my listening socket to root
    {
      Socket sock(&uniqueId_.addr, magic, SocketTypeBootstrap, abortFlag_);
      //TIMEOUT(sock.connect(getLeftTime()));
      sock.connect(getLeftTime());
      netSend(&sock, &info, sizeof(info));
    }

    // get info on my "next" rank in the bootstrap ring from root
    {
      Socket sock(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown, abortFlag_);
      //TIMEOUT(sock.accept(&lsock, getLeftTime()));
      sock.accept(&lsock, getLeftTime());
      if (!netRecv(&sock, &nextAddr, sizeof(SocketAddress))) {
        ERROR("TcpBootstrap: malformed ring address from root\n");
      }
    }
  }

  // Connect to the next rank and accept from the previous rank in the
  // AllGather ring, progressing both together (modeled on RCCL's
  // socketRingConnectStart/Finish in src/bootstrap.cc). With TLS a connect cannot
  // complete until the peer is accepting, so connecting first and accepting
  // second would deadlock with every rank waiting in its connect.
  ringSendSocket_ = std::make_unique<Socket>(&nextAddr, magic, SocketTypeBootstrap, abortFlag_);
  ringRecvSocket_ = std::make_unique<Socket>(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown,
                                             abortFlag_);
  ringSendSocket_->beginConnect();
  ringRecvSocket_->beginAccept(listenSock_.get());
  for (bool sendReady = false, recvReady = false; !(sendReady && recvReady);) {
    if (!sendReady) sendReady = ringSendSocket_->progress();
    if (!recvReady) recvReady = ringRecvSocket_->progress();
    if (*abortFlag_) {
      ERROR("TcpBootstrap ring setup aborted\n");
    }
    getLeftTime();  // aborts on timeout
  }

  // With TLS, a peer's send() cannot connect until this rank accepts, so
  // accept in the background rather than only inside recv(). This restores
  // the plaintext property that send() does not wait for the receiver to call
  // recv(); without it, send-then-recv patterns (groupAllGather, groupAlltoall)
  // deadlock.
  if (tls::enabled()) {
    peerAcceptThread_ = std::thread([this]() { peerAcceptLoop(); });
  }

  // AllGather all listen handlers
  peerCommAddresses_[rank_] = listenSock_->getAddr();
  allGather(peerCommAddresses_.data(), sizeof(SocketAddress));

  LOG_TRACE("rank %d nranks %d - DONE", rank_, nRanks_);
}

int TcpBootstrap::Impl::getNranksPerNode() {
  if (nRanksPerNode_ > 0) return nRanksPerNode_;
  int nRanksPerNode = 0;
  bool useIpv4 = peerCommAddresses_[rank_].sa.sa_family == AF_INET;
  for (int i = 0; i < nRanks_; i++) {
    if (useIpv4) {
      if (peerCommAddresses_[i].sin.sin_addr.s_addr ==
          peerCommAddresses_[rank_].sin.sin_addr.s_addr) {
        localRanks_.push_back(i);
        nRanksPerNode++;
      }
    } else {
      if (std::memcmp(&(peerCommAddresses_[i].sin6.sin6_addr),
                      &(peerCommAddresses_[rank_].sin6.sin6_addr),
                      sizeof(in6_addr)) == 0) {
        localRanks_.push_back(i);
        nRanksPerNode++;
      }
    }
  }
  nRanksPerNode_ = nRanksPerNode;
  return nRanksPerNode_;
}

std::vector<int> TcpBootstrap::Impl::detectIpcCapableRanks() {
  std::vector<int> ipcCapableRanks;

  // Detect local pod IDs using the shared utility function
  PodIds localPodIds = detectLocalPodIds();
  if (IS_PODIDS_ZERO(localPodIds)) {
    // Detection failed, return empty (will fallback to localRanks_)
    LOG_TRACE("Rank %d: Pod detection failed, returning empty", rank_);
    return ipcCapableRanks;
  }

  LOG_TRACE("Rank %d: ppod_id[0-3]=%02x%02x%02x%02x, vpod_id=%u",
            rank_, localPodIds.physicalPodId[0], localPodIds.physicalPodId[1],
            localPodIds.physicalPodId[2], localPodIds.physicalPodId[3],
            localPodIds.virtualPodId);

  // AllGather pod IDs across all ranks using Bootstrap's allGather
  std::vector<PodIds> allPodIds(nRanks_);
  allPodIds[rank_] = localPodIds;
  allGather(allPodIds.data(), sizeof(PodIds));

  LOG_TRACE("Rank %d completed allGather of PodIds", rank_);

  // Match IPC-capable ranks using the shared utility function
  ipcCapableRanks = matchIpcCapableRanks(rank_, allPodIds);

  LOG_TRACE("Rank %d found %zu IPC-capable ranks", rank_, ipcCapableRanks.size());

  return ipcCapableRanks;
}

void TcpBootstrap::Impl::allGather(void* allData, int size) {
  char* data = static_cast<char*>(allData);
  int rank = rank_;
  int nRanks = nRanks_;

  LOG_TRACE("allGather: rank %d nranks %d size %d", rank, nRanks, size);

  /* Simple ring based AllGather
   * At each step i receive data from (rank-i-1) from left
   * and send previous step's data from (rank-i) to right
   */
  for (int i = 0; i < nRanks - 1; i++) {
    size_t rSlice = (rank - i - 1 + nRanks) % nRanks;
    size_t sSlice = (rank - i + nRanks) % nRanks;

    // Send slice to the right
    netSend(ringSendSocket_.get(), data + sSlice * size, size);
    // Recv slice from the left
    if (!netRecv(ringRecvSocket_.get(), data + rSlice * size, size)) {
      ERROR("TcpBootstrap allGather: malformed message from previous rank\n");
    }
  }

  //LOG_TRACE("allGather: rank %d nranks %d size %d - DONE", rank, nRanks, size);
}

std::shared_ptr<Socket> TcpBootstrap::Impl::getPeerSendSocket(int peer, int tag) {
  auto it = peerSendSockets_.find(std::make_pair(peer, tag));
  if (it != peerSendSockets_.end()) {
    return it->second;
  }
  auto sock = std::make_shared<Socket>(&peerCommAddresses_[peer], uniqueId_.magic,
                                       SocketTypeBootstrap, abortFlag_);
  sock->connect();
  netSend(sock.get(), &rank_, sizeof(int));
  netSend(sock.get(), &tag, sizeof(int));
  peerSendSockets_[std::make_pair(peer, tag)] = sock;
  return sock;
}

void TcpBootstrap::Impl::peerAcceptLoop() {
  while (!peerAcceptStop_.load()) {
    auto sock = std::make_shared<Socket>(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown, abortFlag_);
    sock->beginAccept(listenSock_.get());
    bool ready = false;
    while (!peerAcceptStop_.load() && !(ready = sock->progress())) {
    }
    if (!ready) return;
    // The sender writes the peer/tag header right after connecting, so it gets
    // the same per-connection budget as the hello (ROCSHMEM_BOOTSTRAP_HANDSHAKE_TIMEOUT).
    // Bounded and stop-aware, so a peer that stalls here cannot block
    // stopPeerAcceptThread()'s join.
    int recvPeer, recvTag;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(bootstrapHandshakeTimeoutMs());
    if (!recvFrameUntil(sock.get(), &recvPeer, sizeof(int), deadline, &peerAcceptStop_) ||
        !recvFrameUntil(sock.get(), &recvTag, sizeof(int), deadline, &peerAcceptStop_)) {
      if (!peerAcceptStop_.load()) {
        LOG_WARN("TcpBootstrap: malformed or incomplete peer header, dropping connection");
      }
      continue;
    }
    {
      std::lock_guard<std::mutex> lock(peerRecvMutex_);
      peerRecvSockets_[std::make_pair(recvPeer, recvTag)] = sock;
    }
    peerRecvCv_.notify_all();
  }
}

void TcpBootstrap::Impl::stopPeerAcceptThread() {
  if (!peerAcceptThread_.joinable()) return;
  peerAcceptStop_.store(true);
  peerAcceptThread_.join();
}

std::shared_ptr<Socket> TcpBootstrap::Impl::getPeerRecvSocket(int peer, int tag) {
  if (peerAcceptThread_.joinable()) {
    std::unique_lock<std::mutex> lock(peerRecvMutex_);
    for (;;) {
      auto it = peerRecvSockets_.find(std::make_pair(peer, tag));
      if (it != peerRecvSockets_.end()) return it->second;
      if (*abortFlag_) {
        ERROR("TcpBootstrap: aborted while waiting for peer %d tag %d\n", peer, tag);
      }
      peerRecvCv_.wait_for(lock, std::chrono::milliseconds(10));
    }
  }

  auto it = peerRecvSockets_.find(std::make_pair(peer, tag));
  if (it != peerRecvSockets_.end()) {
    return it->second;
  }
  for (;;) {
    auto sock = std::make_shared<Socket>(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown,
                                         abortFlag_);
    sock->accept(listenSock_.get());
    int recvPeer, recvTag;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(bootstrapHandshakeTimeoutMs());
    if (!recvFrameUntil(sock.get(), &recvPeer, sizeof(int), deadline, nullptr) ||
        !recvFrameUntil(sock.get(), &recvTag, sizeof(int), deadline, nullptr)) {
      LOG_WARN("TcpBootstrap: malformed or incomplete peer header, dropping connection");
      continue;
    }
    peerRecvSockets_[std::make_pair(recvPeer, recvTag)] = sock;
    if (recvPeer == peer && recvTag == tag) {
      return sock;
    }
  }
}

void sendFrame(Socket* sock, const void* data, int size) {
  sock->send(&size, sizeof(int));
  sock->send(const_cast<void*>(data), size);
}

bool recvFrame(Socket* sock, void* data, int size) {
  int recvSize;
  sock->recv(&recvSize, sizeof(int));
  // The length prefix is peer-controlled. Anything other than the exact
  // expected size is a protocol violation: a shorter frame would leave part of
  // `data` uninitialized, a longer one would overrun it. Fail closed without
  // reading the payload so the caller can drop the connection.
  if (recvSize != size) {
    LOG_WARN("bootstrap: invalid message length %d (expected %d); dropping connection", recvSize, size);
    return false;
  }
  sock->recv(data, recvSize);
  return true;
}

bool recvFrameUntil(Socket* sock, void* data, int size, std::chrono::steady_clock::time_point deadline,
                    const std::atomic<bool>* stop) {
  auto readExact = [&](void* buf, int n) {
    int offset = 0;
    while (offset < n) {
      bool closed = false;
      if (!sock->tryRecv(buf, n, &offset, &closed) || closed) return false;
      if (offset == n) break;
      if ((stop != nullptr && stop->load()) || std::chrono::steady_clock::now() >= deadline) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
  };
  int recvSize = 0;
  if (!readExact(&recvSize, sizeof(recvSize))) return false;
  if (recvSize != size) {
    LOG_WARN("bootstrap: invalid message length %d (expected %d); dropping connection", recvSize, size);
    return false;
  }
  if (size > 0) {
    std::vector<char> buf(size);
    if (!readExact(buf.data(), size)) return false;
    std::memcpy(data, buf.data(), size);
  }
  return true;
}

void TcpBootstrap::Impl::netSend(Socket* sock, const void* data, int size) { sendFrame(sock, data, size); }

bool TcpBootstrap::Impl::netRecv(Socket* sock, void* data, int size) { return recvFrame(sock, data, size); }

void TcpBootstrap::Impl::send(void* data, int size, int peer, int tag) {
  auto sock = getPeerSendSocket(peer, tag);
  netSend(sock.get(), data, size);
}

void TcpBootstrap::Impl::recv(void* data, int size, int peer, int tag) {
  auto sock = getPeerRecvSocket(peer, tag);
  if (!netRecv(sock.get(), data, size)) {
    ERROR("TcpBootstrap recv: malformed message from peer %d tag %d\n", peer, tag);
  }
}

void TcpBootstrap::Impl::barrier() { allGather(barrierArr_.data(), sizeof(int)); }

void TcpBootstrap::Impl::close() {
  stopPeerAcceptThread();
  listenSockRoot_.reset(nullptr);
  listenSock_.reset(nullptr);
  ringRecvSocket_.reset(nullptr);
  ringSendSocket_.reset(nullptr);
  peerSendSockets_.clear();
  peerRecvSockets_.clear();
}

 rocshmem_uniqueid_t TcpBootstrap::createUniqueId() { return Impl::createUniqueId(); }

 TcpBootstrap::TcpBootstrap(int rank, int nRanks) { pimpl_ = std::make_unique<Impl>(rank, nRanks); }

 rocshmem_uniqueid_t TcpBootstrap::getUniqueId() const { return pimpl_->getUniqueId(); }

 int TcpBootstrap::getRank() { return pimpl_->getRank(); }

 int TcpBootstrap::getNranks() { return pimpl_->getNranks(); }

 int TcpBootstrap::getNranksPerNode() { return pimpl_->getNranksPerNode(); }

 std::vector<int> TcpBootstrap::getLocalRanks() { return pimpl_->getLocalRanks(); }

 std::vector<int> TcpBootstrap::getIpcCapableRanks() { return pimpl_->getIpcCapableRanks(); }

 void TcpBootstrap::send(void* data, int size, int peer, int tag) {
  pimpl_->send(data, size, peer, tag);
}

 void TcpBootstrap::recv(void* data, int size, int peer, int tag) {
  pimpl_->recv(data, size, peer, tag);
}

 void TcpBootstrap::allGather(void* allData, int size) { pimpl_->allGather(allData, size); }

 void TcpBootstrap::initialize(rocshmem_uniqueid_t uniqueId, int64_t timeoutSec) {
  pimpl_->initialize(uniqueId, timeoutSec);
}

 void TcpBootstrap::barrier() { pimpl_->barrier(); }

 TcpBootstrap::~TcpBootstrap() { pimpl_->close(); }

}  // namespace rocshmem
