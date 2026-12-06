/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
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
/**
 * @acknowledgements:
 * - Original implementation by: Sidler, David, AMD RAD
 */
#ifndef LIBRARY_SRC_SDMA_ANVIL_HPP_
#define LIBRARY_SRC_SDMA_ANVIL_HPP_

#include <array>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "anvil_device.hpp"
#include "anvil_engine_map.hpp"
#include "hsa/hsa_ext_amd.h"
#include "hsakmt/hsakmt.h"
#include "hsakmt/hsakmttypes.h"

namespace sdma_anvil {

// How an engine was chosen for one peer, and the values that explain the choice. The two failure
// logs that report it -- the queue-create error and the missing-xGMI-id error -- need the same
// fields, so they travel as one record: a second copy means the next diagnostic field has to be
// remembered in two places.
struct EngineSelection {
  int engineId{-1};  // -1 when no engine could be mapped for this pair
  int srcDeviceId{-1};
  int dstDeviceId{-1};
  // Result of hsa_amd_memory_get_preferred_copy_engine. queried stays false when the agents were
  // not valid enough to ask, which is different from asking and being refused.
  hsa_status_t preferredStatus{HSA_STATUS_ERROR};
  uint32_t preferredMask{0};
  bool preferredQueried{false};
  bool usedPreferred{false};
  // Engine counts this node reports, which bound every id above.
  uint32_t numSdmaEngines{0};
  uint32_t numSdmaXgmiEngines{0};
  uint32_t numSdmaEnginesTotal{0};
};

class SdmaQueue {
 public:
  SdmaQueue(int localDeviceId, int remoteDeviceId, const hsa_agent_t& localAgent, uint32_t engineId,
            const EngineSelection& selection);
  ~SdmaQueue();

  SdmaQueueDeviceHandle* deviceHandle() const;
  SdmaQueueSingleProducerDeviceHandle* singleProducerDeviceHandle() const;
  void dump(std::ofstream& logFile);
  // False when the constructor could not create an SDMA queue. The constructor releases whatever it
  // acquired before giving up, so an invalid queue must be dropped without being used or destroyed
  // any further.
  bool valid() const;
  // Status of the queue-creation attempt, so the caller can tell an exhausted queue budget
  // (NO_MEMORY) apart from other failures.
  HSAKMT_STATUS createStatus() const;
  uint32_t engineId() const { return engineId_; }
  // How the engine was chosen. RCCL's AnvilEngineChoice test checks it against the mask HSA
  // reported; rocSHMEM's own tests do not create SDMA queues.
  const EngineSelection& selection() const { return selection_; }
  // True when KFD placed the queue on a doorbell slot a GPU write cannot reach
  // (gpuDoorbellMisrouted). Such a queue is valid but has no device handles: it only holds the slot
  // so the next create on the same engine gets a usable one.
  bool doorbellMisrouted() const;

 private:
  bool valid_{false};
  bool doorbellMisrouted_{false};
  HSAKMT_STATUS createStatus_{HSAKMT_STATUS_ERROR};
  int remoteDeviceId_{-1};
  uint32_t engineId_{0};
  EngineSelection selection_;
  uint64_t* cachedWptr_{nullptr};
  uint64_t* committedWptr_{nullptr};
  void* queueBuffer_{nullptr};
  HsaQueueResource queue_{};
  SdmaQueueDeviceHandle* deviceHandle_{nullptr};
  SdmaQueueSingleProducerDeviceHandle* singleProducerDeviceHandle_{nullptr};
};

class AnvilLib {
 private:
  // Make constructor private
  AnvilLib() = default;

 public:
  ~AnvilLib();
  // access to singleton
  static AnvilLib& getInstance();

  AnvilLib(const AnvilLib&) = delete;
  AnvilLib& operator=(const AnvilLib&) = delete;

 public:
  void init();
  bool connect(int srcDeviceId, int dstDeviceId, int numChannels = 1);
  void disconnect();
  // Drop only the queues held for one destination. The channel map is process-global and a
  // second communicator reuses a previous create's queues, so a failed create must not take
  // disconnect()'s whole-process path and destroy handles already live on the GPU.
  void disconnectDevice(int dstDeviceId);
  // Queues this process currently holds, counted across all engines. The budget is otherwise only
  // visible in a log line, which leaves the refusal in connect() and the teardown in
  // disconnectDevice() with nothing a test can assert: a refused connect must leave this unchanged
  // and a fully abandoned create must bring it back to where it started.
  uint32_t queuesUsed() const { return queuesUsedTotal_; }
  SdmaQueue* getSdmaQueue(int srcDeviceId, int dstDeviceId, int channel_idx = 0);
  // `vec` is the channel list the queue is stored in: the local-device map or the remote-peer map.
  SdmaQueue* createSdmaQueue(std::vector<std::unique_ptr<SdmaQueue>>& vec, int srcDeviceId,
                             int dstDeviceId, uint32_t engineId, const EngineSelection& selection,
                             int* channelIdx = nullptr);
  SdmaQueue* createSdmaQueue(int srcDeviceId, int dstDeviceId, uint32_t engineId,
                             const EngineSelection& selection, int* channelIdx = nullptr);
  // Queues for an off-host peer, keyed by peerKey so they never share a ring with a local peer.
  bool connectRemotePeer(int srcDeviceId, uint64_t peerKey, int numChannels = 1);
  SdmaQueue* getRemotePeerQueue(uint64_t peerKey, int channel_idx = 0);
  void disconnectRemotePeer(uint64_t peerKey);
  // This process's queues per engine, across both maps. Empty when the engine total is unknown.
  std::vector<uint32_t> queuesPerEngine() const;
  // SDMA engines on the GPU, odd ones included; 0 when unknown. On MI450 the MES scheduler places
  // queues round-robin over all of them whatever engine a queue asks for, so this, not the
  // usable-engine count, is how many queues can each have an engine to themselves.
  uint32_t sdmaEngineCount() const { return numSdmaEnginesTotal_; }

 private:
  /*
   * OAM MAP
   * src\dst    0  1 2 3 4 5 6 7
   * 0         0 7 6 1 2 4 5 3
   * 1         7 0 1 5 4 2 3 6
   * 2         5 1 0 6 7 3 2 4
   * 3         1 6 5 0 3 7 4 2
   * 4         2 4 7 3 0 5 6 1
   * 5         4 2 3 7 6 0 1 5
   * 6         5 3 2 4 6 1 0 7
   * 7         3 6 4 2 1 5 7 0
   */
  static constexpr size_t kMi300xOamMapDim = 8;
  std::array<std::array<int, kMi300xOamMapDim>, kMi300xOamMapDim> mi300xOamMap = {{
      {0, 7, 6, 1, 2, 4, 5, 3},
      {7, 0, 1, 5, 4, 2, 3, 6},
      {5, 1, 0, 6, 7, 3, 2, 4},
      {1, 6, 5, 0, 3, 7, 4, 2},
      {2, 4, 7, 3, 0, 5, 6, 1},
      {4, 2, 3, 7, 6, 0, 1, 5},
      {5, 3, 2, 4, 6, 1, 0, 7},
      {3, 6, 4, 2, 1, 5, 7, 0}}};

  uint32_t numSdmaEngines_{0};
  uint32_t numSdmaXgmiEngines_{0};
  uint32_t numSdmaEnginesTotal_{0};
  // KFD caps user SDMA queues per engine, so a partition with few engines also has a small total
  // queue budget. Track usage to refuse a mesh that cannot fit before KFD returns NO_MEMORY part
  // way through building it.
  uint32_t numSdmaQueuesPerEngine_{0};
  // Queues this process uses, counted across all engines. Parked queues are not counted: they sit
  // on the slots sdmaQueueBudget() already leaves out. connect() compares this against that budget.
  // A single engine filling up first is caught by KFD rejecting the engine-pinned create.
  uint32_t queuesUsedTotal_{0};
  // Queues created on GPU-unreachable doorbell slots. KFD hands out an engine's first free slot, so
  // they stay held until disconnect() to keep later creates on reachable slots.
  std::vector<std::unique_ptr<SdmaQueue>> parkedQueues_;
  HSAKMT_STATUS lastQueueStatus_{HSAKMT_STATUS_SUCCESS};
  // Selection in progress, so getOamId can report why the map was consulted without the caller
  // threading the same values back down.
  EngineSelection selection_;

  void buildGpuAgentMap();
  hsa_agent_t getHipGpuAgent(int hipDeviceId) const;
  void querySdmaEngineCounts();
  // Pop `vec` back to `keep` entries, crediting each popped queue to the budget.
  void releaseQueues(std::vector<std::unique_ptr<SdmaQueue>>& vec, size_t keep);
  // `peerKey` is set for a remote-peer connect and null for a local one.
  void reportQueueBudget(uint32_t used, int numChannels, const uint64_t* peerKey = nullptr) const;
  int getOamId(int deviceId);
  int getSdmaEngineIdFromOamMap(int srcDeviceId, int dstDeviceId);
  // Chooses an engine for the pair and records why, so the caller can hand the same record to
  // every queue it then creates.
  EngineSelection getSdmaEngineId(int srcDeviceId, int dstDeviceId);

  std::once_flag init_flag;
  std::vector<hsa_agent_t> gpuAgentsByHipDev_;
  std::unordered_map<int, std::vector<std::unique_ptr<SdmaQueue>>> sdma_channels_;
  std::unordered_map<uint64_t, std::vector<std::unique_ptr<SdmaQueue>>> remote_peer_channels_;
};

extern AnvilLib& anvil;

// Initialize the Anvil subsystem (HSA + KFD). Idempotent.
bool initEndpoint();
// Mark the subsystem inactive. Does not destroy queues or shut down HSA/KFD.
void shutdownEndpoint();

inline void checkHipError(hipError_t err, const char* msg, const char* file, int line) {
  if (err != hipSuccess) {
    std::cerr << "HIP error at " << file << ":" << line << " - " << msg << "\n"
              << "  Code: " << err << " (" << hipGetErrorString(err) << ")" << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

#define ANVIL_CHECK_HIP_ERROR(cmd) sdma_anvil::checkHipError((cmd), #cmd, __FILE__, __LINE__)

// Allow access to peerDeviceId from deviceId
inline void EnablePeerAccess(int const deviceId, int const peerDeviceId) {
  int canAccess;
  ANVIL_CHECK_HIP_ERROR(hipDeviceCanAccessPeer(&canAccess, deviceId, peerDeviceId));
  if (!canAccess) {
    std::cerr << "Unable to enable peer access from GPU devices " << deviceId << " to "
              << peerDeviceId << "\n";
  }

  ANVIL_CHECK_HIP_ERROR(hipSetDevice(deviceId));
  hipError_t error = hipDeviceEnablePeerAccess(peerDeviceId, 0);
  if (error != hipSuccess && error != hipErrorPeerAccessAlreadyEnabled) {
    std::cerr << "Unable to enable peer to peer access from " << deviceId << "  to " << peerDeviceId
              << " (" << hipGetErrorString(error) << ")\n";
  }
}


}  // namespace sdma_anvil

#endif  // LIBRARY_SRC_SDMA_ANVIL_HPP_
