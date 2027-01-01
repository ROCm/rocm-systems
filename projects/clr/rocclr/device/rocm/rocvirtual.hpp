/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "platform/commandqueue.hpp"
#include "rocdefs.hpp"
#include "rocdevice.hpp"
#include "utils/flags.hpp"
#include "utils/nontemporal.hpp"
#include "utils/util.hpp"
#include "rocprintf.hpp"
#include "rocsched.hpp"
#include "device/device.hpp"
#include "os/os.hpp"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <stack>
#include <string>
#include <thread>
#include <vector>

namespace amd::roc {
class Device;
class Memory;
class ProfilingSignal;
class Timestamp;

constexpr static uint64_t kInvalidAqlSlot = std::numeric_limits<uint64_t>::max();

struct AqlSlotReservation {
  uint64_t start_slot;
  size_t packet_count;
  uint64_t barrier_bit_slot_before_reservation;
};

//! True while the calling thread is inside HsaAmdSignalHandler (async-events thread).
bool InAsyncSignalHandler();

// Initial HSA signal value
constexpr static hsa_signal_value_t kInitSignalValueOne = 1;

//! Offset of event_id in a metadata-prefetch packet. The CP takes the completion signal's
//! event_id from there, and trusts 0 to mean the signal has no event.
constexpr static size_t kMetadataEventIdOffset =
    offsetof(hsa_amd_metadata_kernel_dispatch_packet_t, event_id);
static_assert(kMetadataEventIdOffset == offsetof(hsa_amd_metadata_barrier_packet_t, event_id),
              "kernel dispatch and barrier metadata packets must place event_id alike");

// Timeouts for HSA signal wait
constexpr static uint64_t kTimeout100us = 100 * K;
constexpr static uint64_t kUnlimitedWait = std::numeric_limits<uint64_t>::max();
constexpr static uint64_t kInvalidQueueIndex = std::numeric_limits<uint64_t>::max();

constexpr static uint64_t kTimeout4Secs = 4 * M;

inline bool WaitForSignal(hsa_signal_t signal, bool active_wait = false, bool yield = false,
                          bool device_memory = false) {
  const hsa_wait_state_t wait_state = active_wait ? HSA_WAIT_STATE_ACTIVE : HSA_WAIT_STATE_BLOCKED;

  // A load of a completed host-memory signal is cheaper than a wait call. Each wait loads the
  // value first, and a load of a device-memory signal is a PCIe read, so those skip the check.
  if (!device_memory && Hsa::signal_load_relaxed(signal) < kInitSignalValueOne) {
    return true;
  }
  // When it is blocked wait, we wait in active state for 100 us before proceeding to wait in
  // blocked state indefinitely.
  if (!active_wait) {
    ClPrint(amd::LOG_INFO, amd::LOG_SIG, "Host active wait for Signal = (0x%lx) for %d ns",
            signal.handle, kTimeout100us);
    if (Hsa::signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, kInitSignalValueOne,
                                  kTimeout100us, HSA_WAIT_STATE_ACTIVE) == 0) {
      return true;
    }
    if (HIP_SKIP_ABORT_ON_GPU_ERROR && amd::Device::IsGPUInError()) {
      ClPrint(amd::LOG_ERROR, amd::LOG_SIG,
              "Device not Stable, while waiting for Signal ="
              "(0x%lx) for %d ns",
              signal.handle, kTimeout100us);
      return true;
    }
  }

  // This is unlimited wait, but we wait for 4 secs and check if the device is
  // unstable, if so we return, otherwise we continue to wait in the while loop.
  while (Hsa::signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, kInitSignalValueOne,
                                   kTimeout4Secs, wait_state) != 0) {
    if (HIP_SKIP_ABORT_ON_GPU_ERROR && amd::Device::IsGPUInError()) {
      ClPrint(amd::LOG_ERROR, amd::LOG_SIG,
              "Device not Stable, while waiting for Signal ="
              "(0x%lx) for %d ns",
              signal.handle, kTimeout4Secs);
      return true;
    }
    if (yield && wait_state == HSA_WAIT_STATE_ACTIVE) {
      amd::Os::yield();
    }
  }

  return true;
}

//! Waits for the issued operations among several that share a completion signal, after a failure
//! left the rest unissued. The signal settles at unissued_ops.
inline void WaitForIssuedOps(hsa_signal_t signal, hsa_signal_value_t unissued_ops) {
  while (Hsa::signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, unissued_ops + 1,
                                    kTimeout4Secs, HSA_WAIT_STATE_BLOCKED) > unissued_ops) {
    if (HIP_SKIP_ABORT_ON_GPU_ERROR && amd::Device::IsGPUInError()) {
      return;
    }
  }
}

// Timestamp for keeping track of some profiling information for various commands
// including EnqueueNDRangeKernel and clEnqueueCopyBuffer.
class Timestamp : public amd::ReferenceCountedObject {
 private:
  static double ticksToTime_;

  uint64_t start_;
  uint64_t end_;
  VirtualGPU* gpu_;                        //!< Virtual GPU, associated with this timestamp
  amd::Command& command_;                  //!< Command, associated with this timestamp
  amd::Command* parsedCommand_;            //!< Command down the list, considering command_ as head
  std::vector<ProfilingSignal*> signals_;  //!< The list of all signals, associated with the TS
  hsa_signal_t callback_signal_;  //!< Signal associated with a callback for possible later update
  std::recursive_mutex lock_;     //!< Serialize timestamp update
  bool accum_ena_ = false;        //!< If TRUE then the accumulation of execution times has started
  bool hasHwProfiling_ = false;   //!< If TRUE then HwProfiling is enabled for the command
  bool blocking_ = true;          //!< If TRUE callback is blocking

  //! Extract timing from a single signal and update accumulators
  void ExtractSignalTiming(ProfilingSignal* signal,
                           uint64_t& start, uint64_t& end,
                           uint64_t& sdmaStart, uint64_t& sdmaEnd, bool completed);

  Timestamp(const Timestamp&) = delete;
  Timestamp& operator=(const Timestamp&) = delete;

 public:
  Timestamp(VirtualGPU* gpu, amd::Command& command)
      : start_(std::numeric_limits<uint64_t>::max()),
        end_(0),
        gpu_(gpu),
        command_(command),
        parsedCommand_(nullptr),
        callback_signal_(hsa_signal_t{}) {}

  ~Timestamp() {}

  void getTime(uint64_t* start, uint64_t* end) {
    checkGpuTime();
    *start = start_;
    *end = end_;
  }

  void AddProfilingSignal(ProfilingSignal* signal) {
    signals_.push_back(signal);
    hasHwProfiling_ = true;
  }

  const std::vector<ProfilingSignal*>& Signals() const { return signals_; }

  const bool HwProfiling() const { return hasHwProfiling_; }

  //! Finds execution ticks on GPU
  //! If single_signal is nullptr, processes all signals and clears the list
  //! If single_signal is provided, processes only that signal with merge enabled
  //! completed tells that single_signal is known to have completed
  void checkGpuTime(ProfilingSignal* single_signal = nullptr, bool completed = false);

  // Start a timestamp (get timestamp from OS)
  void start() { start_ = amd::Os::timeNanos(); }

  // End a timestamp (get timestamp from OS)
  void end() {
    // Timestamp value can be updated by HW profiling if current command had a stall.
    // Although CPU TS should be still valid in this situation, there are cases in VM mode
    // when CPU timeline is out of sync with GPU timeline and shifted time can be reported
    if (end_ == 0) {
      end_ = amd::Os::timeNanos();
    }
  }

  static void setGpuTicksToTime(double ticksToTime) { ticksToTime_ = ticksToTime; }
  static double getGpuTicksToTime() { return ticksToTime_; }

  //! Returns amd::command assigned to this timestamp
  amd::Command& command() const { return command_; }

  //! Sets the parsed command
  void setParsedCommand(amd::Command* command) { parsedCommand_ = command; }

  //! Gets the parsed command
  amd::Command* getParsedCommand() const { return parsedCommand_; }

  //! Returns virtual GPU device, used with this timestamp
  VirtualGPU* gpu() const { return gpu_; }

  //! Updates the callback signal
  void SetCallbackSignal(hsa_signal_t callback_signal, bool blocking = true) {
    callback_signal_ = callback_signal;
    blocking_ = blocking;
  }
  //! Returns the callback signal
  hsa_signal_t GetCallbackSignal() const { return callback_signal_; }

  //! Return if callback is blocking/non-blocking
  bool GetBlocking() { return blocking_; }
};

class VirtualGPU : public device::VirtualDevice {
 public:
  class ManagedBuffer : public amd::EmbeddedObject {
   public:
    //! The number of chunks the arg pool will be divided
    ManagedBuffer(VirtualGPU& gpu, uint32_t pool_size, uint32_t num_signals)
        : gpu_(gpu), pool_size_(pool_size), pool_signal_(num_signals),
          num_chunk_signals_(num_signals) {}
    ~ManagedBuffer();

    //! Allocates all necessary resources to manage memory
    bool Create(amd::Device::MemorySegment mem_segment);

    //! Acquires memory for use on the gpu
    address Acquire(uint32_t size);

    //! Acquires custom aligned memory for use on the gpu
    address Acquire(uint32_t size, uint32_t alignment);

    //! Reset mem pool
    void ResetPool();

   private:
    VirtualGPU& gpu_;                        //!< Queue object for ROCm device
    address pool_base_ = nullptr;            //!< Memory pool base address
    uint32_t pool_size_;                     //!< Memory pool base size
    uint32_t pool_chunk_end_ = 0;            //!< The end offset of the current chunk
    uint32_t active_chunk_ = 0;              //!< The index of the current active chunk
    uint32_t pool_cur_offset_ = 0;           //!< Current active offset for update
    std::vector<hsa_signal_t> pool_signal_;  //!< Pool of HSA signals to manage multiple chunks
    uint32_t num_chunk_signals_;                   //!< Number of signals used per chunk
  };
  class MemoryDependency : public amd::EmbeddedObject {
   public:
    //! Default constructor
    MemoryDependency()
        : memObjectsInQueue_(nullptr), numMemObjectsInQueue_(0), maxMemObjectsInQueue_(0) {}

    ~MemoryDependency() { delete[] memObjectsInQueue_; }

    //! Creates memory dependency structure
    bool create(size_t numMemObj);

    //! Notify the tracker about new kernel
    void newKernel() { endMemObjectsInQueue_ = numMemObjectsInQueue_; }

    //! Validates memory object on dependency
    void validate(VirtualGPU& gpu, const Memory* memory, bool readOnly);

    //! Clear memory dependency
    void clear(bool all = true);

    //! Max number of mem objects in the queue
    size_t maxMemObjectsInQueue() const { return maxMemObjectsInQueue_; }

   private:
    struct MemoryState {
      uint64_t start_;  //! Busy memory start address
      uint64_t end_;    //! Busy memory end address
      bool readOnly_;   //! Current GPU state in the queue
    };

    MemoryState* memObjectsInQueue_;  //!< Memory object state in the queue
    size_t endMemObjectsInQueue_;     //!< End of mem objects in the queue
    size_t numMemObjectsInQueue_;     //!< Number of mem objects in the queue
    size_t maxMemObjectsInQueue_;     //!< Maximum number of mem objects in the queue
  };

  //! Hands out the completion signals of the operations on the queue. Subclasses decide how a
  //! signal is proven free before its reuse.
  class HwQueueTracker {
   public:
    static constexpr uint32_t kInvalidAbceRing = std::numeric_limits<uint32_t>::max();

    HwQueueTracker(const VirtualGPU& gpu) : gpu_(gpu) {}

    virtual ~HwQueueTracker();

    //! Creates a pool of signals for tracking of HW operations on the queue
    bool Create();

    //! Finds a free signal for the upcoming operation. aql_slot is the AQL packet that completes
    //! the signal in queue order, and barrier_bit whether it was published with the barrier bit.
    //! Leave aql_slot invalid for operations that complete outside queue order.
    //! Set timing_only when only the host reads the use, for its timestamps.
    hsa_signal_t ActiveSignal(hsa_signal_value_t init_val = kInitSignalValueOne,
                              Timestamp* ts = nullptr, bool attach_signal = true,
                              uint64_t aql_slot = kInvalidAqlSlot, bool barrier_bit = false,
                              bool timing_only = false);

    //! The HW queue changed, so AQL slots of earlier uses no longer prove anything
    virtual void NoteQueueChange() {}

    //! True if the next use should keep its barrier bit, so that its completion can retire pins
    //! that no other proof reaches
    virtual bool NeedsFence() const { return false; }

    //! The HW queue is idle and about to be released: every AQL packet on it has launched
    virtual void NoteQueueDrained() {}

    //! Wait for the curent active signal. Can idle the queue
    virtual bool WaitCurrent();

    //! Process the timing of the completed signal before its reuse. Requires the execution() lock
    void ProcessSignalTiming(ProfilingSignal* signal);

    //! Update current active engine
    void SetActiveEngine(HwQueueEngine engine = HwQueueEngine::Compute) {
      engine_ = engine;
      abce_ring_ = kInvalidAbceRing;
    }
    HwQueueEngine GetActiveEngine() const { return engine_; }

    //! Returns the last submitted signal for a wait
    std::vector<hsa_signal_t>& WaitingSignal(HwQueueEngine engine = HwQueueEngine::Compute,
                                             uint32_t abce_ring = kInvalidAbceRing);

    //! Resets current signal back to the previous one. It's necessary in a case of ROCr failure.
    virtual void ResetCurrentSignal() = 0;

    //! Adds an external signal(submission in another queue) for dependency tracking
    void AddExternalSignal(ProfilingSignal* signal) { external_signals_.push_back(signal); }

    //! Get the last active signal on the queue
    ProfilingSignal* GetLastSignal() const { return signal_list_[current_id_]; }

    //! Clear external signals
    void ClearExternalSignals() { external_signals_.clear(); }

    //! Empty check for external signals
    bool IsExternalSignalListEmpty() const { return external_signals_.empty(); }

    //! Adds a raw signal for dependency tracking
    void AddDynamicQueueWait(hsa_signal_t signal) { dynamic_queue_waits_.push_back(signal); }

    //! Keeps a submitted signal from being rearmed until ReleaseHeldSignals
    virtual void HoldSignal(ProfilingSignal* /*signal*/) {}

    //! Mark for ReleaseHeldSignals: number of signals currently held
    virtual size_t HeldSignalCount() const { return 0; }

    //! Drops the HoldSignal references taken since mark once their waits have been captured
    virtual void ReleaseHeldSignals(size_t /*mark*/ = 0) {}

    //! Keeps the pins and the held signals until the queue retires the packets submitted so far
    virtual void KeepUntilRetired(const std::vector<void*>& pins);

    //! Most signals a caller may acquire before submitting the ops that use them
    virtual size_t MaxUnsubmittedSignals() const { return std::numeric_limits<size_t>::max(); }

   protected:
    //! Returns the signal attributes for the requested scope and updates interrupt
    uint64_t SignalAttributes(bool& interrupt) const;

    //! Creates HSA signal with the specified scope
    bool CreateSignal(ProfilingSignal* signal, bool interrupt = false) const;

    //! Creates count HSA signals with the specified scope. When the queue's signals live in
    //! device memory they come from one allocation, there if device_memory is set
    bool CreateSignals(uint32_t count, bool interrupt, std::vector<ProfilingSignal*>& signals,
                       bool device_memory = true) const;

    //! Wait for the provided signal
    bool CpuWaitForSignal(ProfilingSignal* signal);

    //! Readies newly created signals (armed, stores flushed) before the ring or an idle list
    //! hands them out
    virtual void PreparePooledSignals(const std::vector<ProfilingSignal*>& /*signals*/) {}

    //! Returns an idle signal with or without interrupt for ActiveSignal to put in the current
    //! slot, creating one when none is idle. nullptr if creation failed.
    virtual ProfilingSignal* TakeIdleSignal(bool interrupt) = 0;

    //! Keeps a signal the ring no longer holds (a new one, or a taken one that went unused) until a
    //! swap or the ring needs it. Each tracker owns its idle signals and releases them when
    //! destroyed.
    virtual void KeepIdleSignal(ProfilingSignal* signal) = 0;

    //! Puts a signal in the current slot whose memory suits the use
    virtual void PlaceForUse(bool /*host_memory*/) {}

    //! Moves current_id_ to the slot of the next use and makes its signal reusable
    virtual void AcquireSlot() = 0;

    //! Starts a use of the current slot's signal at init_val. blocking_callback means the value
    //! stays above 0 after the packet retires.
    void BeginUse(ProfilingSignal* signal, hsa_signal_value_t init_val, uint64_t aql_slot,
                  bool barrier_bit, bool blocking_callback);

    //! The tracker's part of BeginUse: sets the value for the use and records it
    virtual void ArmForUse(ProfilingSignal* signal, hsa_signal_value_t init_val, uint64_t aql_slot,
                           bool barrier_bit, bool blocking_callback) = 0;

    //! Registers the async handler that processes ts once the signal drops below init_value
    virtual hsa_status_t SetAsyncHandler(ProfilingSignal* signal, Timestamp* ts,
                                         hsa_signal_value_t init_value) = 0;

    //! True if the GPU may still be working on the last use of the signal
    virtual bool IsBusy(const ProfilingSignal* signal) const = 0;

    //! The signal's last use is known complete from host bookkeeping, without reading it
    virtual bool IsKnownRetired(const ProfilingSignal* signal) const { return false; }

    //! The operations consuming the waits of the previous WaitingSignal call have been submitted
    virtual void NoteWaitsSubmitted() = 0;

    //! A GPU waiter will read the busy signal. Every operation submitted until the next
    //! WaitingSignal call may poll it, not just the one owning the following slot, so the signal
    //! is pinned with a reference until the tracker proves those consumers passed it. aql_waiter
    //! means the consumers are packets on this VirtualGPU's AQL queue, which may own no use.
    virtual void NoteGpuWait(ProfilingSignal* signal, bool aql_waiter);

    //! A GPU wait captured by one WaitingSignal call. Holding a reference keeps the owner from
    //! rearming the signal while a waiter may still read the old use.
    struct PinnedWait {
      ProfilingSignal* signal;
      uint64_t close_seq = 0;         //!< Uses below this sequence consume the wait, 0 while open
      uint64_t close_aql = 0;         //!< AQL packets below this slot consume the wait
      uint64_t queue_gen = 0;         //!< HW queue generation of those packets
      bool consumers_passed = false;  //!< The queue drained, so every AQL consumer launched
      bool aql_waiter = false;        //!< The consumers are AQL packets on this queue
    };

    //! Closes the pins captured by the last WaitingSignal call at the next use sequence
    void CloseOpenPins(uint64_t close_aql, uint64_t queue_gen);

    //! Drops every pin, open, closed or awaiting a fence. The consumers must be complete or
    //! abandoned.
    void ReleaseAllPins();

    HwQueueEngine engine_ = HwQueueEngine::Unknown;  //!< Engine used in the current operations
    uint32_t abce_ring_ = kInvalidAbceRing;  //!< Exact coordinator ring for the last ABCE copy
    //! The ring: one signal per use, handed out in submission order. A slot's signal may be
    //! swapped for another kind (TakeIdleSignal / KeepIdleSignal) or, in RetiringSignalTracker,
    //! for an idle one while another holder keeps it (ReplaceHeldSignal).
    std::vector<ProfilingSignal*> signal_list_;
    size_t current_id_ = 0;                          //!< Last submitted signal
    const VirtualGPU& gpu_;                          //!< VirtualGPU, associated with this tracker
    std::vector<ProfilingSignal*> external_signals_;  //!< External signals for a wait in this queue
    std::vector<hsa_signal_t> dynamic_queue_waits_;   //!< Extra raw signals for a wait in this queue
    std::vector<hsa_signal_t> waiting_signals_;       //!< Current waiting signals in this queue
    uint64_t next_use_seq_ = 1;                       //!< Sequence number of the next use
    //! Pinned GPU waits, oldest first. Closed pins precede the num_open_pins_ open ones, and
    //! their close_seq never decreases along the deque. An open pin of AQL waiters may already
    //! hold the close_seq of a fence use that followed it.
    std::deque<PinnedWait> pins_;
    size_t num_open_pins_ = 0;                        //!< Pins from the last WaitingSignal call
    //! Closed pins of AQL waiters that no fence use followed yet, for LegacySignalTracker. The
    //! next fence use moves them into pins_, after the closed pins and ahead of the open ones.
    std::vector<ProfilingSignal*> unfenced_pins_;
    //! Pins of AQL waiters that no fence use followed when the HW queue changed. Their consumers
    //! may still be queued on the earlier queue, which a fence use on the new one doesn't order,
    //! so they are held until the tracker is destroyed, as RetiringSignalTracker does.
    std::vector<ProfilingSignal*> stale_pins_;
  };

  //! Reads and resets each signal when it is handed out
  class LegacySignalTracker final : public HwQueueTracker {
   public:
    LegacySignalTracker(const VirtualGPU& gpu) : HwQueueTracker(gpu) {}

    ~LegacySignalTracker() override;

    void ResetCurrentSignal() override;

    //! Pins of AQL waiters wait for a fence use. The AQL barrier optimization may clear the
    //! barrier bit of every use when other streams on the HW queue publish barrier packets after
    //! them, which would keep the pins forever, so past kMaxUnfencedPins the next use keeps it.
    //! Until a use with a signal follows, the stream's packets then wait for all earlier packets
    //! on the HW queue, as they would without the optimization.
    bool NeedsFence() const override { return unfenced_pins_.size() >= kMaxUnfencedPins; }

    //! Pins awaiting a fence on the earlier HW queue are not retired by one on the new queue
    void NoteQueueChange() override;

    //! Every packet on the idle queue launched, past the waits that the pins awaiting a fence guard
    void NoteQueueDrained() override;

   private:
    static constexpr size_t kMaxUnfencedPins = 64;

    void AcquireSlot() override;
    void ArmForUse(ProfilingSignal* signal, hsa_signal_value_t init_val, uint64_t aql_slot,
                   bool barrier_bit, bool blocking_callback) override;
    hsa_status_t SetAsyncHandler(ProfilingSignal* signal, Timestamp* ts,
                                 hsa_signal_value_t init_value) override;
    bool IsBusy(const ProfilingSignal* signal) const override;
    ProfilingSignal* TakeIdleSignal(bool interrupt) override;
    void KeepIdleSignal(ProfilingSignal* signal) override;
    //! Closes the open pins. A pin of AQL waiters closes at the first fence use after it, since
    //! its consumers may own no use; until then it waits in unfenced_pins_.
    void NoteWaitsSubmitted() override;

    //! A fence use, whose packet was published on the AQL queue with the barrier bit, starts at
    //! fence_seq. Its completion proves that every earlier packet on the queue completed, so it
    //! closes the pins of AQL waiters that no fence followed yet at fence_seq + 1.
    void NoteFenceUse(uint64_t fence_seq);

    //! Wait for the next active signal
    void WaitNext();

    //! Records that the use of a slot signal completed. AcquireSlot reuses the slots in use
    //! order and waits each use before its reuse, so every earlier use completed too.
    void NoteCompleted(const ProfilingSignal* signal);

    //! Reads, without waiting, the uses following the next slot until one is busy or every
    //! closed pin's consumers are proven complete
    void ProbeCompleted();

    //! Drops the closed pins whose consumers all completed
    void ReleaseCompletedPins();

    uint64_t completed_below_seq_ = 1;  //!< Every use below this sequence completed
    std::stack<ProfilingSignal*> idle_irq_signals_;  //!< Idle signals with interrupt
    std::stack<ProfilingSignal*> idle_signals_;      //!< Idle signals without interrupt
  };

  //! Proves reuse from host memory instead of reading every signal, and rearms signals ahead of
  //! use with one flush per batch. For device-memory signals, where every host access crosses
  //! PCIe.
  //!
  //! Signals the ring does not hold wait, armed, in idle lists by kind (KeepIdleSignal):
  //! interrupt, plain in device memory and plain in host memory. Plain signals are created in
  //! batches in device memory; when that runs out, a batch falls back to host memory.
  //! TakeIdleSignal hands out interrupt and plain signals, TakeHostSignal host-memory ones for
  //! the uses PlaceForUse puts in host memory.
  class RetiringSignalTracker final : public HwQueueTracker {
   public:
    RetiringSignalTracker(const VirtualGPU& gpu)
        : HwQueueTracker(gpu), max_signals_(16 * ROC_SIGNAL_POOL_SIZE) {}

    ~RetiringSignalTracker() override;

    void NoteQueueChange() override;
    void NoteQueueDrained() override;
    bool WaitCurrent() override;
    void ResetCurrentSignal() override;
    //! The ring starts with this many slots and never shrinks, so a chunk can't wrap onto its own
    //! unsubmitted signals
    size_t MaxUnsubmittedSignals() const override { return ROC_SIGNAL_POOL_SIZE; }
    void HoldSignal(ProfilingSignal* signal) override;
    size_t HeldSignalCount() const override { return held_signals_.size(); }
    void ReleaseHeldSignals(size_t mark = 0) override;
    void KeepUntilRetired(const std::vector<void*>& pins) override;

   private:
    void PreparePooledSignals(const std::vector<ProfilingSignal*>& signals) override;
    //! A timing-only use gets a host-memory signal, whose timestamps the host reads without
    //! crossing the bus. So does an SDMA use: a GPU waiter then polls the signal across the bus,
    //! which costs less than the reads and flush a device-memory signal adds to the submission
    //! and the synchronize. Any other use, which a GPU waiter or a sync may read, gets a
    //! device-memory signal.
    void PlaceForUse(bool host_memory) override;
    //! Returns an armed signal of the requested kind: an idle one, else a new one (plain ones are
    //! created in a batch). Plain signals are preferred in device memory; after a batch fell back
    //! to host memory, idle host-memory signals are used before allocating again.
    ProfilingSignal* TakeIdleSignal(bool interrupt) override;
    //! Files an armed signal under its kind: interrupt, plain in host memory, or plain in device
    //! memory
    void KeepIdleSignal(ProfilingSignal* signal) override;
    //! Advances current_id_ to an armed slot
    void AcquireSlot() override;
    void ArmForUse(ProfilingSignal* signal, hsa_signal_value_t init_val, uint64_t aql_slot,
                   bool barrier_bit, bool blocking_callback) override;
    hsa_status_t SetAsyncHandler(ProfilingSignal* signal, Timestamp* ts,
                                 hsa_signal_value_t init_value) override;
    bool IsBusy(const ProfilingSignal* signal) const override;
    bool IsKnownRetired(const ProfilingSignal* signal) const override;
    void NoteWaitsSubmitted() override;
    void NoteGpuWait(ProfilingSignal* signal, bool aql_waiter) override;

    //! True if the last use of the signal is known to be complete without reading its value
    bool IsRetired(const ProfilingSignal* signal) const;

    //! Records that the last use of the signal completed
    void MarkCompleted(ProfilingSignal* signal);

    //! Proves retirement from host memory, rearms retired slots ahead of current_id_ with one
    //! flush, and releases pins whose waiters have passed
    void Reclaim();

    //! A slot whose use Reclaim proved retired, and the armed slots ahead of current_id_ before it
    struct RetiredSlot {
      size_t slot;
      size_t num_armed_before;
    };

    //! Caches the timing of the retired device-memory uses a Timestamp will read, with one pass
    //! of overlapping streaming loads instead of a bus round trip per signal
    void CacheRetiredTiming(const RetiredSlot* retired, size_t num_retired);

    //! A use whose packet was published with the barrier bit. Its completion proves that every
    //! earlier packet on the HW queue completed.
    struct FenceUse {
      ProfilingSignal* signal;
      uint64_t use_seq;  //!< The signal's use_seq_ for this use; a newer one means it completed
      uint64_t aql_slot;
    };

    //! Records a fence use, dropping the oldest once kMaxFences are tracked
    void NoteFence(ProfilingSignal* signal);

    //! Advances retired_below_ with the newest fence the read index passed, once that fence's
    //! signal shows it completed. The packet processor may release a slot before its packet
    //! completes, so the read index alone proves nothing.
    void RefreshRetiredBelow();

    //! Reads the newest unretired fence within kArmBatch uses of the slot
    void ProbeFence(size_t first_offset);

    //! Parks the slot's signal, which another holder still keeps, and puts an idle plain signal in
    //! the slot. False if no idle signal can be had.
    bool ReplaceHeldSignal(size_t slot);

    //! Returns an armed host-memory signal, refilled with one batched allocation
    ProfilingSignal* TakeHostSignal();

    //! Arms parked signals the tracker holds the last reference to and files them as idle
    void RecycleParked();

    //! Closes the pins captured by the last WaitingSignal call
    void ClosePins();

    //! Drops pins whose consumers have all passed their waits
    void ReleasePins(bool release_all = false);

    hsa_signal_value_t LoadValue(const ProfilingSignal* signal) const;

    //! Stores without an HDP flush; FlushStores publishes the last store to device memory
    void StoreValue(ProfilingSignal* signal, hsa_signal_value_t value);

    //! Makes the stores visible to every GPU: fences them out of this core, and flushes HDP when
    //! this device's AQL rings are in system memory
    void FlushStores();

    static constexpr size_t kArmBatch = 32;       //!< Slots rearmed per flush
    static constexpr size_t kLowWatermark = 16;   //!< Armed slots left before reclaiming
    static constexpr uint32_t kIdleBatch = 64;    //!< Signals per batch of new idle signals
    static constexpr size_t kMaxFences = 256;     //!< Fence uses tracked per queue

    uint64_t oldest_unretired_seq_ = 1;  //!< Every use below this sequence completed
    uint64_t queue_gen_ = 1;          //!< Generation of the current HW queue
    uint64_t retired_below_ = 0;      //!< Every packet below this slot on queue_gen_ completed
    std::deque<FenceUse> fences_;     //!< Fence uses not yet proven complete, in slot order
    size_t num_armed_ahead_ = 0;      //!< Armed slots following current_id_
    bool reclaim_stalled_ = false;    //!< The last reclaim stopped at a busy signal
    //! The last batch of new plain signals fell back to host memory (device memory ran out).
    //! Until a batch lands in device memory again, plain requests reuse idle host signals.
    bool plain_batch_in_host_memory_ = false;
    const size_t max_signals_;        //!< Ring size beyond which reuse waits on a signal
    //! Idle armed plain signals in device memory, for ring growth, ReplaceHeldSignal and swaps,
    //! including the ones swapped out of the ring. KeepIdleSignal files host-memory ones,
    //! including those of a batch that fell back, in idle_host_signals_.
    std::vector<ProfilingSignal*> idle_device_signals_;
    std::vector<ProfilingSignal*> idle_host_signals_;  //!< Idle armed plain host-memory signals
    std::vector<ProfilingSignal*> idle_irq_signals_;   //!< Idle armed signals with interrupt
    //! Retired signals swapped out while shared, oldest first. Reusing them avoids destroying and
    //! recreating device-memory signals.
    std::deque<ProfilingSignal*> parked_signals_;
    std::vector<ProfilingSignal*> held_signals_;   //!< References taken by HoldSignal
    ProfilingSignal* unflushed_store_ = nullptr;  //!< Last direct store not yet flushed
    hsa_signal_value_t unflushed_value_ = 0;      //!< Value of unflushed_store_
  };

  class MetaDataPreloader : public amd::EmbeddedObject {
    public:
      //! Set the metadata ring buffer base for the current queue.
      void SetQueueBase(void* ring_buffer, uint32_t version_header = 0) {
        queue_base_ = ring_buffer;
        if (queue_base_ != nullptr) {
          metadata_version_header_ = version_header;
        }
        pending_descriptor_ = nullptr;
        pending_preload_length_ = 0;
        pending_preload_offset_ = 0;
        pending_kernargs_ = nullptr;
        pending_kernarg_bytes_ = 0;
      }

      //! Stage the kernel descriptor, preload info and host copy of the kernel arguments for
      //! the next dispatch. Call before dispatchAqlPacket.
      void PrepareDispatch(const hsa_amd_metadata_kernel_descriptor_t* descriptor,
                           uint16_t preload_length, uint16_t preload_offset,
                           const uint8_t* kernargs, size_t kernarg_bytes) {
        pending_descriptor_ = descriptor;
        pending_preload_length_ = preload_length;
        pending_preload_offset_ = preload_offset;
        pending_kernargs_ = kernargs;
        pending_kernarg_bytes_ = kernarg_bytes;
      }

      //! The next packet's completion signal has this event_id, so the metadata needn't read it
      //! from the signal and bring a device-memory signal's line into the CPU cache
      void SetCompletionEventId(uint32_t event_id) { completion_event_id_ = event_id; }

      //! Write the metadata prefetch packet for the AQL slot at |index|.
      //! |use_movdir64b|: use atomic 64B writes (no sfence between body/header).
      //! |device_mem_ring_buf|: ring buffer is in device memory (WC on a PCIe host, WB on
      //!   A+A) — stages locally then copies with MOVDIR64B or NT stores, so no scattered
      //!   stores cross the bus or stay in the CPU cache.
      template <class AqlPacket>
      inline void SetMetadata(AqlPacket* packet, uint16_t header,
                              uint64_t index, bool use_movdir64b,
                              bool device_mem_ring_buf, uint32_t rest = 0,
                              AqlPacket* aql_loc = nullptr) {
        if (!HasMetadataQueue()) {
          completion_event_id_ = -1;
          return;
        }
        auto* dst = static_cast<uint8_t*>(queue_base_) + index * kMetadataPacketSize;
        FillMetadata(packet, header, dst, use_movdir64b, device_mem_ring_buf);
        completion_event_id_ = -1;

        // For Format 4 (DISPATCH_LD), set the launch_descriptor pointer in the AQL packet
        // to point to the launch_descriptor structure in the metadata packet
        if constexpr (std::is_same_v<AqlPacket, hsa_amd_ext_kernel_dispatch_packet_t>) {
          hsa_amd_packet_type8_t amd_format = static_cast<hsa_amd_packet_type8_t>(rest & 0xFF);
          if (amd_format == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD) {
            auto* metadata = GetMetadataPacket(index);
            if (metadata != nullptr && aql_loc != nullptr) {
              // Set the pointer in both the local packet copy and the queue location
              auto* launch_desc = const_cast<amd_launch_descriptor_t*>(&metadata->launch_descriptor);
              packet->launch_descriptor = launch_desc;
              aql_loc->launch_descriptor = launch_desc;
            }
          }
        }
      }

      //! Build the metadata-prefetch packet for a captured (graph) dispatch into a
      //! caller-provided, zero-initialized host buffer.  Mirrors SetMetadata but
      //! targets plain host memory — no NT/MOVDIR64B stores or fences needed.
      //! The buffer is flattened and later bulk-copied to the metadata ring at
      //! graph-launch time.
      template <class AqlPacket>
      inline void CaptureMetadata(AqlPacket* packet, uint16_t header, uint8_t* dst) {
        if (!HasMetadataQueue() || dst == nullptr) {
          completion_event_id_ = -1;
          return;
        }
        FillMetadata(packet, header, dst, false, false);
        completion_event_id_ = -1;
      }

      //! Set the launch descriptor version (called once from VirtualGPU::create)
      void SetLaunchDescriptorVersion(uint8_t version) {
        launch_descriptor_version_ = version;
      }

      //! Copy the dynamic data prefetch config into the preloader state
      void SetDynDataPrefetchRegions(const amd::DynDataPrefetchConfig& cfg) {
        dyn_data_prefetch_enabled_ = true;
        dyn_data_prefetch_num_regions_ = cfg.numRegions;
        dyn_data_prefetch_hints_ = cfg.hints;
        for (uint32_t i = 0; i < cfg.numRegions && i < amd::kDynDataPrefetchMaxRegions; ++i) {
          dyn_data_prefetch_regions_[i] = cfg.regions[i];
        }
      }

      //! Reset the dynamic data prefetch state after dispatch
      void ClearDynDataPrefetchConfig() {
        dyn_data_prefetch_enabled_ = false;
      }

      //! Whether the current queue has a valid metadata ring buffer. This is the
      //! single gate for all metadata work: the ring base is an optional resource
      //! provided by ROCr/firmware (HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_RING_BUFFER)
      //! and is null when no queue is assigned or the queue lacks prefetch support.
      bool HasMetadataQueue() const { return queue_base_ != nullptr; }

      //! Returns the metadata ring buffer base (nullptr if no metadata queue)
      void* GetQueueBase() const { return queue_base_; }

      //! Returns the metadata packet slot for the given (masked) queue index,
      //! or nullptr if no metadata queue is attached. For logging/diagnostics.
      const hsa_amd_metadata_kernel_dispatch_packet_t* GetMetadataPacket(uint64_t index) const {
        if (!IsAttached()) {
          return nullptr;
        }
        return reinterpret_cast<const hsa_amd_metadata_kernel_dispatch_packet_t*>(
            static_cast<uint8_t*>(queue_base_) + index * kMetadataPacketSize);
      }

    private:
      //! Dispatch and barrier metadata packets share the ring, so their slot size
      //! must be identical for uniform indexing.
      static_assert(sizeof(hsa_amd_metadata_kernel_dispatch_packet_t) ==
                        sizeof(hsa_amd_metadata_barrier_packet_t),
                    "metadata packet types must share a uniform ring slot size");
      static constexpr size_t kMetadataPacketSize =
          sizeof(hsa_amd_metadata_kernel_dispatch_packet_t);

      //! Return whether the loader is attached to a gpu queue
      bool IsAttached() const { return queue_base_ != nullptr; }

      //! Populate the metadata packet at |dst| from the given AQL packet.
      //! Shared by SetMetadata() (ring-buffer destination with NT/MOVDIR64B
      //! writes) and CaptureMetadata() (host-buffer destination with plain stores).
      template <class AqlPacket>
      void FillMetadata(AqlPacket* packet, uint16_t header, uint8_t* dst,
                        bool use_movdir64b, bool device_mem_ring_buf) {
        if constexpr (std::is_same_v<AqlPacket, hsa_kernel_dispatch_packet_t> ||
                     std::is_same_v<AqlPacket, hsa_amd_ext_kernel_dispatch_packet_t>) {
          if (pending_descriptor_ == nullptr) {
            return;
          }
          auto* metadata = reinterpret_cast<hsa_amd_metadata_kernel_dispatch_packet_t*>(dst);
          auto* dispatch_packet = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(packet);
          SetPacket(dispatch_packet, header, metadata, use_movdir64b, device_mem_ring_buf);
        } else if constexpr (std::is_same_v<AqlPacket, hsa_barrier_and_packet_t> ||
                             std::is_same_v<AqlPacket, hsa_barrier_or_packet_t> ||
                             std::is_same_v<AqlPacket, hsa_amd_barrier_value_packet_t>) {
          auto* metadata = reinterpret_cast<hsa_amd_metadata_barrier_packet_t*>(dst);
          SetPacket(packet, header, metadata, use_movdir64b, device_mem_ring_buf);
        }
      }

      //! Get type from aql packet header
      uint8_t GetType(uint16_t header) const {
        return (header >> HSA_PACKET_HEADER_TYPE) & ((1 << HSA_PACKET_HEADER_WIDTH_TYPE) - 1);
      }

      //! Write the metadata prefetch packet for kernel dispatch.
      //! Unified function covering MOVDIR64B, legacy+device-mem (staged NT),
      //! and legacy+system-mem (direct write) paths.  The assembly logic is
      //! shared; only the final write to the ring buffer differs.
      void SetPacket(hsa_kernel_dispatch_packet_t* aql, uint16_t header,
                     hsa_amd_metadata_kernel_dispatch_packet_t* metadata,
                     bool use_movdir64b, bool device_mem_ring_buf);

      //! Fill the body (everything except the 4 header dwords) of a kernel-dispatch
      //! metadata packet from |aql| and the staged descriptor/preload state. Returns
      //! the header dword value the caller should write into header0..header3.
      //! |target_is_zeroed| signals that |metadata| is already zero-initialized so
      //! redundant memsets of required-zero fields can be skipped. Shared by the
      //! queue-write path (SetPacket) and the graph-capture path (CaptureMetadata).
      uint32_t FillKernelDispatchMetadata(hsa_kernel_dispatch_packet_t* aql, uint16_t header,
                                          hsa_amd_metadata_kernel_dispatch_packet_t* metadata,
                                          bool target_is_zeroed);

      //! Write the metadata prefetch packet for barrier.
      //! Unified function covering MOVDIR64B, legacy+device-mem (staged NT),
      //! and legacy+system-mem (direct write) paths — analogous to the
      //! kernel-dispatch SetPacket.
      template <class AqlBarrierPacket>
      void SetPacket(AqlBarrierPacket* aql, uint16_t header,
                     hsa_amd_metadata_barrier_packet_t* metadata,
                     bool use_movdir64b, bool device_mem_ring_buf) const {
        const uint32_t metadata_header = GetType(header) | metadata_version_header_;
        uint32_t event_id = 0;
        if (aql->completion_signal.handle != 0) {
          event_id = completion_event_id_ >= 0
                         ? static_cast<uint32_t>(completion_event_id_)
                         : amd_signal_from_handle(aql->completion_signal.handle)->event_id;
        }
        if (use_movdir64b) {
          alignas(64) uint8_t seg0[64] = {};
          *reinterpret_cast<uint32_t*>(seg0) = metadata_header;
          *reinterpret_cast<uint32_t*>(seg0 + 4) = event_id;
          amd::movdir64b_copy64(metadata, seg0);
        } else {
          metadata->event_id = event_id;
          if (device_mem_ring_buf) {
            amd::nontemporalStoreFence();
          }
          metadata->header0 = metadata_header;
        }
      }

      void* queue_base_ = nullptr;        //!< The buffer base of prefetching queue
      uint32_t metadata_version_header_ = 0; //!< Pre-shifted version bits for metadata headers
      //! event_id of the next packet's completion signal if known, else -1 to read it
      int64_t completion_event_id_ = -1;
      const hsa_amd_metadata_kernel_descriptor_t* pending_descriptor_ = nullptr;
      const uint8_t* pending_kernargs_ = nullptr;  //!< Host copy of the kernel arguments
      size_t pending_kernarg_bytes_ = 0;           //!< Bytes valid at pending_kernargs_
      uint16_t pending_preload_length_ = 0;
      uint16_t pending_preload_offset_ = 0;

      uint8_t launch_descriptor_version_ = AMD_LAUNCH_DESCRIPTOR_VERSION_NONE;
      bool dyn_data_prefetch_enabled_ = false;
      uint8_t dyn_data_prefetch_hints_ = 0;
      uint32_t dyn_data_prefetch_num_regions_ = 0;
      amd::DynDataPrefetchRegion dyn_data_prefetch_regions_[amd::kDynDataPrefetchMaxRegions] = {};
  };

  VirtualGPU(Device& device, bool profiling = false, bool cooperative = false,
             const std::vector<uint32_t>& cuMask = {},
             amd::CommandQueue::Priority priority = amd::CommandQueue::Priority::Normal,
             bool dedicated_queue = false);
  ~VirtualGPU();

  bool create();
  const Device& dev() const { return roc_device_; }

  void profilingBegin(amd::Command& command, bool sdmaProfiling = false);
  void profilingEnd(bool clearHwEvent = false);

  void updateCommandsState(amd::Command* list) const;

  void submitReadMemory(amd::ReadMemoryCommand& cmd) override;
  void submitWriteMemory(amd::WriteMemoryCommand& cmd) override;
  void submitCopyMemory(amd::CopyMemoryCommand& cmd) override;
  void submitCopyMemoryP2P(amd::CopyMemoryP2PCommand& cmd) override;
  void submitBatchCopyMemory(amd::BatchCopyMemoryCommand& cmd) override;
  void SubmitBatchCopyMemoryRect(amd::BatchCopyMemoryRectCommand& cmd) override;
  void SubmitBatchWriteMemory(amd::BatchWriteMemoryCommand& cmd) override;
  void SubmitBatchReadMemory(amd::BatchReadMemoryCommand& cmd) override;
  void submitMapMemory(amd::MapMemoryCommand& cmd) override;
  void submitUnmapMemory(amd::UnmapMemoryCommand& cmd) override;
  void submitKernel(amd::NDRangeKernelCommand& cmd) override;
  bool submitKernelInternal(
      const amd::NDRangeContainer& sizes,                  //!< Workload sizes
      const amd::Kernel& kernel,                           //!< Kernel for execution
      const_address parameters,                            //!< Parameters for the kernel
      void* event_handle,                                  //!< Handle to OCL event for debugging
      uint32_t sharedMemBytes = 0,                         //!< Shared memory size
      amd::NDRangeKernelCommand* vcmd = nullptr,           //!< Original launch command
      hsa_kernel_dispatch_packet_t* aql_packet = nullptr,  //!< Scheduler launch
      bool attach_signal = false);
  void submitNativeFn(amd::NativeFnCommand& cmd) override;
  void submitMarker(amd::Marker& cmd) override;
  void CompleteCpuWait(amd::Command& cmd) override;
  void submitAccumulate(amd::AccumulateCommand& cmd) override;
  void submitAcquireExtObjects(amd::AcquireExtObjectsCommand& cmd) override;
  void submitReleaseExtObjects(amd::ReleaseExtObjectsCommand& cmd) override;
  void submitPerfCounter(amd::PerfCounterCommand& cmd) override;

  void flush(amd::Command* list = nullptr, bool wait = false) override;
  void submitFillMemory(amd::FillMemoryCommand& cmd) override;
  void submitStreamOperation(amd::StreamOperationCommand& cmd) override;
  void submitBatchMemoryOperation(amd::BatchMemoryOperationCommand& cmd) override;
  void submitVirtualMap(amd::VirtualMapCommand& cmd) override;
  void submitMigrateMemObjects(amd::MigrateMemObjectsCommand& cmd) override;

  void submitSvmFreeMemory(amd::SvmFreeMemoryCommand& cmd) override;
  void submitSvmCopyMemory(amd::SvmCopyMemoryCommand& cmd) override;
  void submitSvmFillMemory(amd::SvmFillMemoryCommand& cmd) override;
  void submitSvmMapMemory(amd::SvmMapMemoryCommand& cmd) override;
  void submitSvmUnmapMemory(amd::SvmUnmapMemoryCommand& cmd) override;
  void submitSvmPrefetchAsync(amd::SvmPrefetchAsyncCommand& cmd) override;
  void SubmitSvmPrefetchBatchAsync(amd::SvmPrefetchBatchAsyncCommand& cmd) override;
  void SubmitSvmDiscardBatchAsync(amd::SvmDiscardBatchAsyncCommand& cmd) override;
  void submitSignal(amd::SignalCommand& cmd) override {}
  void submitMakeBuffersResident(amd::MakeBuffersResidentCommand& cmd) override {}

  void submitThreadTraceMemObjects(amd::ThreadTraceMemObjectsCommand& cmd) override {}
  void submitThreadTrace(amd::ThreadTraceCommand& vcmd) override {}

  virtual void submitExternalSemaphoreCmd(amd::ExternalSemaphoreCmd& cmd) override;

  virtual address allocKernelArguments(size_t size, size_t alignment) final;
  virtual void ReleaseSdmaEngines() final;  //!< Release SDMA engine assignments
  virtual void ReleaseAllHwQueues() final;
  virtual void ReleaseHwQueue() final;

  /**
   * @brief Waits on an outstanding kernel without regard to how
   * it was dispatched - with or without a signal
   *
   * @return bool true if Wait returned successfully, false otherwise
   */
  bool releaseGpuMemoryFence(bool skip_copy_wait = false);
  //! Issues the pending fork wait (DEBUG_CLR_GRAPH_FAST_LAUNCH) as a barrier without signal
  void FlushPendingForkWait();
  //! Drops the pending fork wait and its reference
  void ReleasePendingForkWait();

  hsa_agent_t gpu_device() const { return gpu_device_; }
  hsa_queue_t* gpu_queue() { return gpu_queue_; }

  //! Set the active HW queue and keep the metadata preloader in sync.
  void SetGpuQueue(hsa_queue_t* queue);

  //! Ensure a HW queue is held, acquiring one (with the last_hwq_ affinity hint) if a
  //! dynamic-queue reclaim released it. No-op for dedicated queues or when one is already held.
  //! Caller must hold the execution() lock.
  void AcquireHwQueueIfNeeded();

  //! Snapshot the current HW queue as preferred for future re-acquisition (used by graph launch).
  //! Only updates if the queue is still valid — avoids clobbering a hint saved by ReleaseHwQueue.
  void SetPreferredQueue() override {
    std::scoped_lock lock(execution());
    if (gpu_queue_ != nullptr) {
      last_hwq_ = gpu_queue_;
    }
  }
  //! Acquire a HW queue using the preferred hint, then clear the hint
  void AcquireQueueWithPreference() override;

  //! Pin the HW queue so ReleaseHwQueue() becomes a no-op (used by graph internal streams)
  void PinQueue() override { queue_pinned_ = true; }
  //! Unpin the HW queue, allowing ReleaseHwQueue() to release it again
  void UnpinQueue() override { queue_pinned_ = false; }
  //! Release current HW queue and acquire a new one, avoiding queues with IDs in the excluded set
  bool ReacquireQueueExcluding(const std::unordered_set<uint64_t>& excluded_ids) override;

  // Return pointer to PrintfDbg
  PrintfDbg* printfDbg() const { return printfdbg_; }

  //! Returns memory dependency class
  MemoryDependency& memoryDependency() { return memoryDependency_; }

  //! Detects memory dependency for HSA kernels and uses appropriate AQL header
  bool processMemObjects(const amd::Kernel& kernel,  //!< AMD kernel object for execution
                         const_address params,       //!< Pointer to the param's store
                         size_t& ldsAddress,         //!< LDS usage
                         bool cooperativeGroups,     //!< Dispatch with cooperative groups
                         bool& imageBufferWrtBack,   //!< Image buffer write back is required
                         std::vector<device::Memory*>& wrtBackImageBuffer  //!< Images for writeback
  );

  //! Returns a managed buffer for staging copies
  ManagedBuffer& Staging() { return managed_buffer_; }

  //! Adds a pinned memory object into a map
  void addPinnedMem(amd::Memory* mem);

  void enableSyncBlit() const;

  void hasPendingDispatch() { SetStateFlag(kHasPendingDispatch); }
  bool IsPendingDispatch() const { return GetStateFlag(kHasPendingDispatch); }
  void addSystemScope() override {
    SetStateFlag(kAddSystemScope);
    fence_state_ = amd::Device::CacheState::kCacheStateInvalid;
  }
  void SetCopyCommandType(cl_command_type type) { copy_command_type_ = type; }

  HwQueueTracker& Barriers() { return *barriers_; }

  Timestamp* timestamp() const { return timestamp_; }
  amd::Command* command() const { return command_; }

  void* allocKernArg(size_t size, size_t alignment);
  //! Returns the size of one managed kernarg pool chunk.
  size_t KernArgPoolChunkSize() const;
  bool isFenceDirty() const override { return fence_dirty_.load(std::memory_order_acquire); }
  void setFenceDirty(bool state) { fence_dirty_.store(state, std::memory_order_release); }
  void WaitCompleteSignal(hsa_signal_t signal);

  void HiddenHeapInit() override;
  uint64_t getQueueID() override;

  //! Add completion signal to the scheduler queue thread's event list.
  //! Wakes the scheduler queue thread if it's sleeping.
  void addSchedulerEvent(hsa_signal_t signal) {
    {
      std::lock_guard<std::mutex> lock(scheduler_mutex_);
      pendingSchedulerEvents_.push_back(signal);
    }
    scheduler_cv_.notify_one();
  }

  //! Returns true if the scheduler queue thread is running
  bool isSchedulerQueueThreadRunning() const {
    return schedulerQueueThreadRunning_.load(std::memory_order_relaxed);
  }

  //! Start the scheduler queue thread on first use
  void startSchedulerQueueThread();

  //! Analyzes a crashed AQL queue to find a broken AQL packet.
  //! Returns the faulting kernel name ("<not identified>" if not found).
  std::string AnalyzeAqlQueue() const;

  //! Emits the hang report itself. Called by AnalyzeAqlQueue, which brackets it
  //! with the banner.
  std::string AnalyzeAqlQueueBody() const;
  bool ForceIrq() const { return GetStateFlag(kForceIrq); }

  //! SDMA engine affinity management
  uint32_t AssignedSdmaEngine() const {
    return assigned_sdma_engine_;
  }
  void SetAssignedSdmaEngine(uint32_t engine_mask) {
    assigned_sdma_engine_ = engine_mask;
  }
  void ClearAssignedSdmaEngine() {
    assigned_sdma_engine_ = 0;
  }
  bool hasAssignedSdmaEngine() const {
    return assigned_sdma_engine_ != 0;
  }

  void* getOrCreateHostcallBuffer();

 private:
  //! Release pinned memory after previously submitted work on the queue has completed.
  void SchedulePinnedMemoryRelease(amd::HostQueue& queue, std::vector<amd::Memory*> pinned_memory);

  //! Apply and consume a pending system-scope request without changing queue fence state.
  void applySystemScopeRequest(uint16_t& header);

  //! Apply fence-scope adjustments to the AQL header (system scope promotion,
  //! consecutive-system-scope optimization, fence_state_ tracking).
  void adjustHeader(uint16_t& header);

  //! Dispatches a barrier with blocking HSA signals
  void dispatchBlockingWait(hsa_kernel_dispatch_packet_t* packet,
                            hsa_amd_packet_type8_t amd_format = 0);

  //! Select ext-dispatch AQL packet format. Format 4 (DISPATCH_LD) is used only when
  //! dynamic data prefetch is enabled and the device reports ucode support.
  hsa_amd_packet_type8_t SelectExtDispatchAmdFormat(
      bool ext_dispatch_packet, const amd::NDRangeKernelCommand* vcmd) const;

  //! Dispatch (or capture, when graph-capturing) a kernel dispatch packet.
  //! Handles both hsa_kernel_dispatch_packet_t and hsa_amd_ext_kernel_dispatch_packet_t.
  template <typename AqlPacket> bool dispatchAqlPacket(AqlPacket* packet, uint16_t header,
                                                       uint16_t rest, bool blocking = true,
                                                       bool attach_signal = false);

  //! Fast-path dispatch: pre-built flat contiguous buffer
  bool dispatchGraphForkWait(amd::Command* wait_cmd, amd::AccumulateCommand* anchor) override;
  bool dispatchAqlPacketBatchFlat(amd::AlignedVector64<uint8_t>& flatPacketData,
                                  const std::vector<uint32_t>& validFullHeaders,
                                  amd::AccumulateCommand* vcmd = nullptr,
                                  bool attach_signal = false,
                                  bool pre_patched = false,
                                  bool blocking = false,
                                  const std::vector<uint8_t>* flatMetadataData = nullptr,
                                  bool hasLaunchDescriptors = true) override;

  template <typename AqlPacket> bool dispatchGenericAqlPacket(AqlPacket* packet, uint16_t header,
                                                              uint16_t rest, bool blocking,
                                                              bool attach_signal = false);

  bool dispatchCounterAqlPacket(hsa_ext_amd_aql_pm4_packet_t* packet, const uint32_t gfxVersion,
                                bool blocking, const hsa_ven_amd_aqlprofile_1_00_pfn_t* extApi);
  void dispatchBarrierPacket(uint16_t packetHeader, bool skipSignal = false,
                             hsa_signal_t signal = hsa_signal_t{0}, bool depSignalsSet = false,
                             bool skipTs = false);
  void dispatchBarrierValuePacket(uint16_t packetHeader, bool resolveDepSignal = false,
                                  hsa_signal_t signal = hsa_signal_t{0},
                                  hsa_signal_value_t value = 0, hsa_signal_value_t mask = 0,
                                  hsa_signal_condition32_t cond = HSA_SIGNAL_CONDITION_EQ,
                                  bool skipTs = false,
                                  hsa_signal_t completionSignal = hsa_signal_t{0});
  //! Places the pending waits on the packet that resolves them: two to five in a barrier-AND's
  //! dep_signal (DEBUG_CLR_GRAPH_FAST_LAUNCH), any other number in a barrier-value packet, with nop
  //! barriers ahead of it for the waits past the first. Returns true for the barrier-AND.
  bool PlaceBarrierWaits(hsa_amd_barrier_value_packet_t& value_packet,
                         hsa_barrier_and_packet_t& and_packet);
  //! Submits a split graph end marker, the packet resolving the waits and the nop barrier with
  //! the interrupt signal, in one slot reservation with one doorbell: a second reservation's
  //! locked compare-and-swap would wait for the first packet's ring and doorbell stores to land.
  //! Returns the first packet's signal.
  ProfilingSignal* dispatchSplitEndMarker();
  //! True if a barrier of the current command needs timestamps: a timed event record, or a
  //! command created under queue or activity profiling
  bool BarrierTimestamps() const;
  void initializeDispatchPacket(hsa_kernel_dispatch_packet_t* packet, amd::NDRangeContainer& sizes);

  //! Write an AQL packet to the ring buffer with metadata prefetch.
  //! Selects MOVDIR64B only for device-memory queues with CPU support;
  //! otherwise uses the legacy NT-store path.
  //! Brackets the serialized publish, so a reservation's packets must arrive in slot order and
  //! this must be the last ring store for the slot.
  template <typename AqlPacket>
  void writePacketToRingBuffer(AqlPacket* aql_loc, AqlPacket* packet, uint16_t header,
                               uint16_t rest, uint32_t queue_mask, uint64_t index,
                               const AqlSlotReservation& reservation);

  //! Ring the queue doorbell via direct UC store or ROCr signal.
  void ringQueueDoorbell(uint64_t index);

  //! Snapshot shared barrier state before atomically reserving AQL queue slots. Spins until
  //! the ring has room for all \p packet_count slots, so the write index never leads the read
  //! index by a full ring and the reserved slots are free to write on return.
  AqlSlotReservation ReserveAqlSlots(size_t packet_count);
  //! Debug option: blocks until every earlier reservation on this physical queue has ended.
  void SerializeAqlHeaderPublishBegin(const AqlSlotReservation& reservation);
  //! Debug option: drains this reservation's header writes, then releases the next reservation.
  void SerializeAqlHeaderPublishEnd(const AqlSlotReservation& reservation);

  //! Clear a caller-requested barrier when prior queue state already preserves stream ordering.
  void OptimizeStreamOrderingBarrier(uint16_t& header,
                                     const AqlSlotReservation& reservation) const;

  //! Record a final packet header in the shared HW-queue barrier state.
  void RecordAqlPacketHeader(const AqlSlotReservation& reservation, size_t packet_offset,
                             uint16_t header);

  //! Record the final slot in a submission as this VirtualGPU's previous packet.
  void CompleteAqlSubmission(const AqlSlotReservation& reservation);

  void resetKernArgPool() { managed_kernarg_buffer_.ResetPool(); }

  uint64_t getVQVirtualAddress();

  bool createSchedulerParam();

  //! Returns TRUE if virtual queue was successfully allocated
  bool createVirtualQueue(uint deviceQueueSize);

  //! Common function for fill memory used by both svm Fill and non-svm fill
  bool fillMemory(cl_command_type type,         //!< the command type
                  amd::Memory* amdMemory,       //!< memory object to fill
                  const void* pattern,          //!< pattern to fill the memory
                  size_t patternSize,           //!< pattern size
                  const amd::Coord3D& surface,  //!< Whole Surface of mem object.
                  const amd::Coord3D& origin,   //!< memory origin
                  const amd::Coord3D& size,     //!< memory size for filling
                  bool forceBlit = false        //!< force shader blit path
  );

  //! Common function for memory copy used by both svm Copy and non-svm Copy
  bool copyMemory(cl_command_type type,            //!< the command type
                  amd::Memory& srcMem,             //!< source memory object
                  amd::Memory& dstMem,             //!< destination memory object
                  bool entire,                     //!< flag of entire memory copy
                  const amd::Coord3D& srcOrigin,   //!< source memory origin
                  const amd::Coord3D& dstOrigin,   //!< destination memory object
                  const amd::Coord3D& size,        //!< copy size
                  const amd::BufferRect& srcRect,  //!< region of source for copy
                  const amd::BufferRect& dstRect,  //!< region of destination for copy
                  amd::CopyMetadata copyMetadata = amd::CopyMetadata()  //!< Memory copy MetaData
  );

  //! Updates AQL header for the upcoming dispatch
  void setAqlHeader(uint16_t header) { aqlHeader_ = header; }

  //! Resets the current queue state. Note: should be called after AQL queue becomes idle
  void ResetQueueStates();

  //! Record the last write index and whether the last packet is idle-trackable. Only tracker-owned
  //! signals (from Barriers().ActiveSignal()) qualify; set skip_signal for externally-provided or
  //! absent completion signals. IsQueueIdle() reads the tracker-owned signal at check time.
  inline void TrackQueueProgress(hsa_signal_t completion_signal, uint64_t index,
                                 bool skip_signal = false) {
    last_write_index_ = index;
    if (!skip_signal && completion_signal.handle != 0) {
      last_packet_with_signal_index_ = index;
    }
  }
  template <typename AqlPacket>
  inline void TrackQueueProgress(const AqlPacket& packet, uint64_t index,
                                 bool skip_signal = false) {
    TrackQueueProgress(packet.completion_signal, index, skip_signal);
  }

  //! Returns true if the queue is considered as idle, i.e. all submitted packets are complete.
  //! Note: it doesn't track the state of caches.
  bool IsQueueIdle() const;

  //! True if this marker records the same event as the preceding barrier with no
  //! intervening dispatch or sync. Caller must hold the execution() lock.
  bool ShouldCoalesceMarker(const amd::Marker& vcmd) const {
    // A zero coalesceEvent() means the record didn't opt in or isn't a record,
    // so it can never be coalesced.
    uint64_t event_id = vcmd.coalesceEvent();
    if (event_id == 0 || event_id != last_barrier_coalesce_event_) {
      return false;
    }
    if (IsPendingDispatch() || vcmd.syncedSinceRecord()) {
      return false;
    }
    return true;
  }

  //! Set the coalescing window to the given event and its barrier's HwEvent,
  //! retaining the new signal and releasing the previously held one. Pass
  //! (0, nullptr) to end the window. Caller must hold the execution() lock.
  void SetCoalesceWindow(uint64_t event_id, void* hw_event);

  //! Attach a ProfilingSignal to a command as its HwEvent, releasing any prior
  //! one and retaining the new one. No-op if cmd or hw_event is null.
  static void AttachHwEvent(amd::Command* cmd, void* hw_event);

  //! Queue state flags — using atomic with bit operations to handle concurrent
  //! access from multiple threads under different locks (or no locks).
  enum StateFlags : uint8_t {
    kHasPendingDispatch = 1 << 0,
    kProfiling = 1 << 1,
    kCooperative = 1 << 2,
    kAddSystemScope = 1 << 3,
    kTrackingCreated = 1 << 4,
    kRetainExternalSignals = 1 << 5,
    kForceIrq = 1 << 6,
  };

  void SetStateFlag(StateFlags flag) {
    state_.fetch_or(flag, std::memory_order_release);
  }

  void ClearStateFlag(StateFlags flag) {
    state_.fetch_and(~flag, std::memory_order_release);
  }

  bool GetStateFlag(StateFlags flag) const {
    return (state_.load(std::memory_order_acquire) & flag) != 0;
  }

  bool TestAndClearStateFlag(StateFlags flag) {
    return (state_.fetch_and(static_cast<uint8_t>(~flag), std::memory_order_acq_rel) & flag) != 0;
  }

  std::atomic<uint8_t> state_{0};

  Timestamp* timestamp_;
  bool sdma_profiling_for_cmd_ = false;  //!< SDMA profiling enabled for current command
  amd::Command* command_;   //!< Current command
  //! Monotonic client coalesce id of the last barrier from submitMarker, used to
  //! coalesce consecutive records. Execution() lock only. 0 = no window open.
  uint64_t last_barrier_coalesce_event_ = 0;
  //! Retained ProfilingSignal of that last barrier; a coalesced record reuses it
  //! as its HwEvent so query/sync observe correct readiness. Released on reset.
  void* last_barrier_hw_event_ = nullptr;
  //! DEBUG_CLR_GRAPH_FAST_LAUNCH: a fork wait of the launch whose end marker is
  //! pending_fork_anchor_, held for that launch's first ext dispatch on this queue
  ProfilingSignal* pending_fork_wait_ = nullptr;
  const amd::Command* pending_fork_anchor_ = nullptr;
  hsa_agent_t gpu_device_;  //!< Physical device
  hsa_queue_t* gpu_queue_;                //!< Active queue associated with a vgpu
  bool device_mem_ring_buf_ = false;           //!< Queue ring buffer is in device memory
  bool use_movdir64b_ = false;                 //!< Use MOVDIR64B for AQL packet writes
  //! Cached hardware doorbell for the active queue (UC MMIO). Non-null only when
  //! DEBUG_CLR_DIRECT_DOORBELL is enabled and the doorbell id query succeeded.
  volatile uint64_t* doorbell_ptr_ = nullptr;
  //! Largest barrier-bit slot shared by every VirtualGPU using the physical HW queue.
  std::shared_ptr<std::atomic<uint64_t>> largest_aql_barrier_bit_slot_;
  //! Serialized-publish state shared by every VirtualGPU using the physical HW queue.
  std::shared_ptr<std::atomic<uint64_t>> serialize_aql_header_publish_;
  //! Final AQL slot submitted by this stream, or kInvalidAqlSlot before its first packet.
  uint64_t last_aql_packet_slot_ = kInvalidAqlSlot;
  alignas(64) hsa_barrier_and_packet_t barrier_packet_ {};
  alignas(64) hsa_amd_barrier_value_packet_t barrier_value_packet_ {};

  uint64_t cached_read_dispatch_id_ = 0;  //!< Cached read_dispatch_id to avoid DRAM reads
                                          //!< when queue is not full. GPU updates to
                                          //!< amd_queue_t.read_dispatch_id probe-invalidate
                                          //!< CPU caches; this local copy stays in L1/L2.
  uint32_t skippedDispatches_;  //!< Count of consecutive dispatches that skipped the doorbell flush.
  uint32_t dispatch_id_;  //!< This variable must be updated atomically.
  Device& roc_device_;    //!< roc device object
  PrintfDbg* printfdbg_;
  MemoryDependency memoryDependency_;  //!< Memory dependency class
  uint16_t aqlHeader_;                 //!< AQL header for dispatch

  amd::Memory* virtualQueue_;  //!< Virtual device queue
  uint deviceQueueSize_;       //!< Device queue size
  uint maskGroups_;            //!< The number of mask groups processed in the scheduler by
                               //!< one thread
  uint schedulerThreads_;      //!< The number of scheduler threads

  hsa_queue_t* schedulerQueue_;
  //! Cached hardware doorbell for the scheduler queue (UC MMIO). Non-null only when
  //! DEBUG_CLR_DIRECT_DOORBELL is enabled and the doorbell id query succeeded.
  volatile uint64_t* schedulerDoorbell_ = nullptr;

  std::thread schedulerQueueThread_;                  //!< Host thread that monitors the scheduler queue
  std::atomic<bool> schedulerQueueThreadRunning_;     //!< Flag to indicate if the thread is running
  std::mutex scheduler_mutex_;                        //!< Lock to synchronize scheduler thread
  std::condition_variable scheduler_cv_;              //!< Condition to wake scheduler thread
  std::once_flag scheduler_thread_init_;              //!< Ensures thread is initialized exactly once
  std::vector<hsa_signal_t> pendingSchedulerEvents_;  //!< Pending scheduler completion signals

  std::unique_ptr<HwQueueTracker> barriers_;  //!< Tracks active barriers in ROCr

  ManagedBuffer managed_buffer_;          //!< Memory manager for staging copies
  ManagedBuffer managed_kernarg_buffer_;  //!< Managed memory for kernel args

  static constexpr uint32_t kStagingPoolNumSignals = 4; //!< Hsa Signal count for Staging Buffer
  static constexpr uint32_t kKernArgPoolNumSignals = 16; //!< Hsa Signal count for KernArg Buffer
  MetaDataPreloader metadata_preloader_; //!< Proloader of kernel meta data

  friend class Timestamp;

  //  PM4 packet for gfx8 performance counter
  enum {
    SLOT_PM4_SIZE_DW = HSA_VEN_AMD_AQLPROFILE_LEGACY_PM4_PACKET_SIZE / sizeof(uint32_t),
    SLOT_PM4_SIZE_AQLP = HSA_VEN_AMD_AQLPROFILE_LEGACY_PM4_PACKET_SIZE / 64
  };

  uint16_t dispatchPacketHeaderNoSync_;
  uint16_t dispatchPacketHeader_;

  //!< bit-vector representing the CU mask. Each active bit represents using one CU
  const std::vector<uint32_t> cuMask_;
  amd::CommandQueue::Priority priority_;  //!< The priority for the hsa queue
  bool dedicated_queue_;                  //!< TRUE if this VirtualGPU has a dedicated queue (e.g., null stream)
  bool queue_pinned_ = false;             //!< TRUE if queue is pinned by graph (blocks ReleaseHwQueue)
  hsa_queue_t* last_hwq_ = nullptr;       //!< Last HW queue used, for preferred re-acquisition hint
  //! Threads in CompleteCpuWait() (several can sync one stream); ReleaseHwQueue() skips while > 0
  std::atomic<uint32_t> cpu_waits_in_progress_{0};

  cl_command_type copy_command_type_;  //!< Type of the copy command, used for ROC profiler
                                       //!< OCL doesn't distinguish different copy types,
                                       //!< but ROC profiler expects D2H or H2D detection
  int fence_state_;                    //!< Fence scope
                                       //!< kUnknown/kFlushedToDevice/kFlushedToSystem
  std::atomic<bool> fence_dirty_;      //!< Fence modified flag
  bool heap_init_fence_emitted_ = false;  //!< True once this queue has emitted system scope
                                          //!< fence after hidden heap init.

  uint64_t last_write_index_ = kInvalidQueueIndex; //!< The last HW queue write index for any packet
  uint64_t last_packet_with_signal_index_ = kInvalidQueueIndex; //!< The last HW queue write index for a packet
                                              //!< with a completion signal

  //! SDMA engine affinity tracking for this VirtualGPU/stream
  uint32_t assigned_sdma_engine_ = 0;           //!< Assigned SDMA engine mask for all operations

  void* hostcallBuffer_;        //!< Hostcall buffer
  size_t hostcallBufferSize_ = 0; //!< Byte size of hostcallBuffer_, for hostFree

  using KernelArgImpl = device::Settings::KernelArgImpl;
};
}  // namespace amd::roc
