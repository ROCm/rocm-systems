/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "top.hpp"
#include "CL/cl.h"
#include "device/device.hpp"
#include "platform/command.hpp"
#include "platform/program.hpp"
#include "platform/perfctr.hpp"
#include "platform/memory.hpp"
#include "utils/concurrent.hpp"
#include "thread/thread.hpp"
#include "thread/monitor.hpp"
#include "utils/versions.hpp"

#include "device/rocm/rocrctx.hpp"
#include "device/rocm/rocsettings.hpp"
#include "device/rocm/rocvirtual.hpp"
#include "device/rocm/rocdefs.hpp"
#include "device/rocm/rocprintf.hpp"
#include "device/rocm/rocglinterop.hpp"


#include <atomic>
#include <iostream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

/*! \addtogroup HSA
 *  @{
 */

//! HSA Device Implementation
namespace amd::roc {

/**
 * @brief List of environment variables that could be used to
 * configure the behavior of Hsa Runtime
 */
#define ENVVAR_HSA_POLL_KERNEL_COMPLETION "HSA_POLL_COMPLETION"

//! Forward declarations
class Command;
class Device;
class GpuCommand;
class Heap;
class HeapBlock;
class Program;
class Kernel;
class Memory;
class Resource;
class VirtualDevice;
class PrintfDbg;
class AbceEngineSet;

struct RegularWork;

class ProfilingSignal : public amd::ReferenceCountedObject {
 public:
  //! Sentinel for dispatch_slot_ when this signal doesn't time a reported graph dispatch.
  static constexpr uint32_t kNoDispatchSlot = std::numeric_limits<uint32_t>::max();

  hsa_signal_t signal_;   //!< HSA signal to track profiling information
  Timestamp* ts_;         //!< Timestamp object associated with the signal
  HwQueueEngine engine_;  //!< Engine used with this signal
  const bool hints_;      //!< The CP firmware of the device decodes handle hints
  //! AccumulateCommand dispatch record this signal supplies timing for.
  uint32_t dispatch_slot_ = kNoDispatchSlot;
  std::recursive_mutex lock_;  //!< Signal lock for update
  //! HW queue and slot of the packet, if it completes after all earlier packets in the queue
  uint64_t barrier_queue_id_ = 0;
  uint64_t barrier_slot_ = std::numeric_limits<uint64_t>::max();

  //! Reuse bookkeeping, touched only by the owning tracker: use_seq_ and use_fence_ by every
  //! tracker, the rest by RetiringSignalTracker. Kept out of flags_ because timestamp processing
  //! updates flags_ from other threads.
  uint64_t use_seq_ = 0;         //!< Queue sequence of the last use, 0 if none or rolled back
  uint64_t use_aql_slot_ = kInvalidAqlSlot;  //!< AQL packet completing the use, if it retires
                                             //!< in queue order
  uint64_t use_queue_gen_ = 0;   //!< HW queue generation the packet was submitted to
  bool use_fence_ = false;       //!< The packet was published with the barrier bit
  bool use_retired_ = true;      //!< The last use is known to be complete
  bool armed_ = false;           //!< The value holds kInitSignalValueOne, visible to the GPU
  bool in_device_memory_ = false;  //!< Host stores to the value need FlushSignalStores
  uint32_t event_id_ = 0;          //!< amd_signal_t::event_id, which never changes
  bool binary_use_ = false;  //!< The current use starts at 1 and only its packet decrements it
  bool timed_use_ = true;    //!< The current use captures timestamps
  //! Bit 0: a host check or wait on any thread saw the current use's value reach 0, unlike
  //! use_retired_, which only the owning tracker updates. The other bits count uses, so a check
  //! that loaded the previous use can't mark this one. Holders keep the signal from being reused,
  //! so the value stays 0 until the next use.
  std::atomic<uint64_t> use_completion_{0};
  static constexpr uint64_t kUseCompleteBit = 1;

  //! Starts tracking a new use. Every path that hands the signal out for a use must call it:
  //! HwQueueTracker::BeginUse for queue signals, ResetHwEvents for graph signals.
  void StartUse() {
    const uint64_t completion = use_completion_.load(std::memory_order_relaxed);
    use_completion_.store((completion | kUseCompleteBit) + 1, std::memory_order_release);
  }

  //! Marks the use whose use_completion_ was loaded as completion finished. Fails if a newer use
  //! started since, which must not be marked.
  void MarkUseComplete(uint64_t completion) {
    use_completion_.compare_exchange_strong(completion, completion | kUseCompleteBit,
                                            std::memory_order_release, std::memory_order_relaxed);
  }

  typedef union {
    struct {
      //! The current use's timing was read out or it has none to read. Says nothing about
      //! whether the GPU finished the use; use_completion_ tracks that.
      uint32_t timing_processed_ : 1;
      uint32_t interrupt_ : 1;  //!< True if the signal will trigger an interrupt
      uint32_t reserved_ : 30;
    };
    uint32_t data_;
  } Flags;

  Flags flags_;

  //! Cached timing data - populated when the signal's use completes and reused by its Timestamp;
  //! an event query (CacheTimingData with refresh) translates it again
  struct CachedTiming {
    uint64_t start_ = 0;   //!< Cached start timestamp from HSA
    uint64_t end_ = 0;     //!< Cached end timestamp from HSA
    bool valid_ = false;   //!< True if timing data has been cached
    uint64_t start_tick_ = 0;  //!< Raw GPU start tick kept for an event's refresh, 0 if none
    uint64_t end_tick_ = 0;    //!< Raw GPU end tick kept for an event's refresh, 0 if none
  };
  CachedTiming cached_timing_;

  explicit ProfilingSignal(bool hints)
      : ts_(nullptr), engine_(HwQueueEngine::Compute), hints_(hints) {
    signal_.handle = 0;
    flags_.data_ = 0;
    flags_.timing_processed_ = true;
    dispatch_slot_ = kNoDispatchSlot;
  }

  virtual ~ProfilingSignal();
  std::recursive_mutex& LockSignalOps() { return lock_; }

  //! Cache timing data from HSA for this signal. A later call returns the cache; with refresh it
  //! translates the timing again with ROCr's current clock pair (roc::Device::getHwEventTime).
  //! completed skips the value check when the caller already knows the signal completed.
  void CacheTimingData(hsa_agent_t gpu_device, bool completed = false, bool refresh = false);

  //! Caches the timing of a completed compute use from the raw start and end ticks the caller
  //! read from the signal, as CacheTimingData would
  void CacheTimingFromTicks(hsa_agent_t gpu_device, uint64_t start_tick, uint64_t end_tick);

  //! Reset cached timing for signal reuse
  void ResetCachedTiming() {
    std::scoped_lock lock(lock_);
    cached_timing_.start_ = 0;
    cached_timing_.end_ = 0;
    cached_timing_.valid_ = false;
    cached_timing_.start_tick_ = 0;
    cached_timing_.end_tick_ = 0;
    dispatch_slot_ = kNoDispatchSlot;
  }

  //! Check if timing is already cached
  bool IsTimingCached() const { return cached_timing_.valid_; }

  //! Get cached timing values
  void GetCachedTiming(uint64_t& start, uint64_t& end) {
    std::scoped_lock lock(lock_);
    start = cached_timing_.start_;
    end = cached_timing_.end_;
  }

  //! The handle for the completion_signal of the AQL packet ending the current use. Without
  //! timestamps the CP may skip capturing them; with them it captures them even when the queue
  //! doesn't profile. Only AQL packets accept the hinted handle.
  hsa_signal_t PacketHandle(bool timestamps) {
    // A skipped capture leaves the timestamps of an earlier use in the signal
    timed_use_ = timestamps;
    if (!hints_) {
      return signal_;
    }
    uint64_t hints = AMD_SIGNAL_HINT_INTR_NONE;
    if (flags_.interrupt_) {
      // A use that starts above 1, such as a blocking callback at 2, has a waiter that wakes
      // before the value reaches 0
      hints = binary_use_ ? AMD_SIGNAL_HINT_INTR_ON_ZERO : AMD_SIGNAL_HINT_INTR_DEFAULT;
    }
    if (binary_use_) {
      hints |= AMD_SIGNAL_HINT_VALUE_BINARY;
    }
    hints |= timestamps ? AMD_SIGNAL_HINT_TS_ON : AMD_SIGNAL_HINT_TS_OFF;
    return hsa_amd_signal_set_hints(signal_, hints);
  }
};

class Sampler : public device::Sampler {
 public:
  //! Constructor
  Sampler(const Device& dev) : dev_(dev) {}

  //! Default destructor for the device memory object
  virtual ~Sampler();

  //! Creates a device sampler from the OCL sampler state
  bool create(const amd::Sampler& owner  //!< AMD sampler object
  );

 private:
  void fillSampleDescriptor(hsa_ext_sampler_descriptor_v3_t& samplerDescriptor,
                            const amd::Sampler& sampler) const;
  Sampler& operator=(const Sampler&);

  //! Disable operator=
  Sampler(const Sampler&);

  const Device& dev_;  //!< Device object associated with the sampler

  hsa_ext_sampler_t hsa_sampler;
};

// A NULL Device type used only for offline compilation
// Only functions that are used for compilation will be in this device
class NullDevice : public amd::Device {
 public:
  //! constructor
  NullDevice(){};

  //! create the device
  bool create(const amd::Isa& isa);

  //! Initialise all the offline devices that can be used for compilation
  static bool init();
  //! Teardown for offline devices
  static void tearDown();

  //! Destructor for the Null device
  virtual ~NullDevice();

  const Settings& settings() const { return static_cast<Settings&>(*settings_); }

  //! Construct an device program object from the ELF assuming it is valid
  device::Program* createProgram(amd::Program& owner,
                                 amd::option::Options* options = nullptr) override;

  // List of dummy functions which are disabled for NullDevice

  //! Create a new virtual device environment.
  device::VirtualDevice* createVirtualDevice(amd::CommandQueue* queue = nullptr,
                                             bool cooperative = false) override {
    ShouldNotReachHere();
    return nullptr;
  }

  virtual bool registerSvmMemory(void* ptr, size_t size) const {
    ShouldNotReachHere();
    return false;
  }

  virtual void deregisterSvmMemory(void* ptr) const { ShouldNotReachHere(); }

  //! Just returns nullptr for the dummy device
  device::Memory* createMemory(
      amd::Memory& owner, amd::Memory::ErrorCode* errorCode) const override {
    ShouldNotReachHere();
    return nullptr;
  }
  device::Memory* createMemory(size_t size, size_t alignment = 0) const override {
    ShouldNotReachHere();
    return nullptr;
  }
  //! Sampler object allocation
  bool createSampler(const amd::Sampler& owner,  //!< abstraction layer sampler object
                     device::Sampler** sampler   //!< device sampler object
  ) const override {
    ShouldNotReachHere();
    return true;
  }

  //! Just returns nullptr for the dummy device
  device::Memory* createView(
      amd::Memory& owner,           //!< Owner memory object
      const device::Memory& parent  //!< Parent device memory object for the view
  ) const override {
    ShouldNotReachHere();
    return nullptr;
  }

  device::Signal* createSignal() const override {
    ShouldNotReachHere();
    return nullptr;
  }

  //! Just returns nullptr for the dummy device
  void* svmAlloc(amd::Context& context,   //!< The context used to create a buffer
                 size_t size,             //!< size of svm spaces
                 size_t alignment,        //!< alignment requirement of svm spaces
                 cl_svm_mem_flags flags,  //!< flags of creation svm spaces
                 void* svmPtr             //!< existing svm pointer for mGPU case
  ) const override {
    ShouldNotReachHere();
    return nullptr;
  }

  //! Just returns nullptr for the dummy device
  void svmFree(void* ptr  //!< svm pointer needed to be freed
  ) const override {
    ShouldNotReachHere();
    return;
  }

  void* virtualAlloc(void* req_addr, size_t size, size_t alignment) override {
    ShouldNotReachHere();
    return nullptr;
  }

  bool virtualFree(void* addr) override {
    ShouldNotReachHere();
    return true;
  }

  cl_int virtualMap(void* va, size_t size, amd::Memory* phys) override {
    ShouldNotReachHere();
    return CL_INVALID_OPERATION;
  }

  cl_int virtualUnmap(void* va, size_t size) override {
    ShouldNotReachHere();
    return CL_INVALID_OPERATION;
  }

  virtual bool SetMemAccess(void* va_addr, size_t va_size, VmmAccess access_flags,
                            VmmLocationType = VmmLocationType::kDevice,
                            int numaNode = -1) override {
    ShouldNotReachHere();
    return false;
  }

  virtual bool GetMemAccess(void* va_addr, VmmAccess* access_flags_ptr) const override {
    ShouldNotReachHere();
    return false;
  }

  virtual bool ValidateMemAccess(amd::Memory& mem, bool read_write) const override {
    ShouldNotReachHere();
    return true;
  }

  [[nodiscard]] bool writeDeviceGlobal(amd::Memory& dst, size_t offset, size_t size,
                                       const void* src) const override {
    ShouldNotReachHere();
    return false;
  }

  //! Determine if we can use device memory for SVM
  const bool forceFineGrain(amd::Memory* memory) const {
    return (memory->getContext().devices().size() > 1);
  }

  virtual bool importExtSemaphore(void** extSemahore, const amd::Os::FileDesc& handle,
                                  amd::ExternalSemaphoreHandleType sem_handle_type) override {
    ShouldNotReachHere();
    return false;
  }

  void DestroyExtSemaphore(void* extSemaphore) override { ShouldNotReachHere(); }

  //! Acquire external graphics API object in the host thread
  //! Needed for OpenGL objects on CPU device

  bool bindExternalDevice(uint flags, void* const pDevice[], void* pContext,
                          bool validateOnly) override {
    ShouldNotReachHere();
    return false;
  }

  bool unbindExternalDevice(uint flags, void* const pDevice[], void* pContext,
                            bool validateOnly) override {
    ShouldNotReachHere();
    return false;
  }

  //! Releases non-blocking map target memory
  virtual void freeMapTarget(amd::Memory& mem, void* target) { ShouldNotReachHere(); }

  //! Empty implementation on Null device
  bool globalFreeMemory(size_t* freeMemory) const override {
    ShouldNotReachHere();
    return false;
  }

  //! Empty implementation on Null device
  bool amdFileRead(amd::Os::FileDesc handle, void* devicePtr, uint64_t size, int64_t file_offset,
                uint64_t* size_copied, int32_t* status) override {
    ShouldNotReachHere();
    return false;
  }

  //! Empty implementation on Null device
  bool amdFileWrite(amd::Os::FileDesc handle, void* devicePtr, uint64_t size, int64_t file_offset,
                 uint64_t* size_copied, int32_t* status) override {
    ShouldNotReachHere();
    return false;
  }

  bool SetClockMode(const cl_set_device_clock_mode_input_amd setClockModeInput,
                    cl_set_device_clock_mode_output_amd* pSetClockModeOutput) override {
    return true;
  }

  bool IsHwEventReady(const amd::Event& event, bool wait = false,
                      amd::SyncPolicy policy = amd::SyncPolicy::Auto) const override {
    return false;
  }

  void getHwEventTime(const amd::Event& event, uint64_t* start, uint64_t* end) const override {};
  void ReleaseGlobalSignal(void* signal) const override {}

#if DEVICE_ADDRESS_SANITIZER
  virtual device::UriLocator* createUriLocator() const {
    ShouldNotReachHere();
    return nullptr;
  }
#endif

 private:
  static constexpr bool offlineDevice_ = true;
};

struct AgentInfo {
  hsa_agent_t agent;
  hsa_amd_memory_pool_t fine_grain_pool;
  hsa_amd_memory_pool_t coarse_grain_pool;
  hsa_amd_memory_pool_t kern_arg_pool;
  hsa_amd_memory_pool_t ext_fine_grain_pool;
};

//! A HSA device ordinal (physical HSA device)
class Device : public NullDevice {
 public:
  //! Initialise the whole HSA device subsystem (init, device enumeration, etc).
  static bool init();
  static void tearDown();

  //! Lookup all AMD HSA devices and memory regions.
  static hsa_status_t iterateAgentCallback(hsa_agent_t agent, void* data);
  static hsa_status_t iterateGpuMemoryPoolCallback(hsa_amd_memory_pool_t region, void* data);
  static hsa_status_t iterateCpuMemoryPoolCallback(hsa_amd_memory_pool_t region, void* data);
  static hsa_status_t loaderQueryHostAddress(const void* device, const void** host);

  //! Returns the AMD HSA loader extension function table.
  static const hsa_ven_amd_loader_1_03_pfn_t& loaderExtensionTable() {
    return amd_loader_ext_table;
  }

  static bool loadHsaModules();

  hsa_agent_t getBackendDevice() const { return bkendDevice_; }
  //! Get the CPU agent with the least NUMA distance to this GPU
  const hsa_agent_t& getCpuAgent() const { return cpu_agent_info_->agent; }

  //! Returns the KFD topology node ID cached when the HSA agents were enumerated.
  //! Returns UINT32_MAX if the agent was not enumerated.
  static uint32_t agentDriverNodeId(hsa_agent_t agent);

  //! Get the CPU agent that is in a 'index' NUMA node
  const hsa_agent_t getCpuAgent(int index) const {
    if ((index < 0) || (static_cast<size_t>(index) >= cpu_agents_.size())) {
      // Return default CPU agent
      return cpu_agent_info_->agent;
    }
    return cpu_agents_[index].agent;
  }

  void setupCpuAgent();  // Setup the CPU agent which has the least NUMA distance to this GPU
  //! Whether the agent shares physical memory with the CPU. Distinct from a FULL profile:
  //! MI300A reports BASE while still being an APU.
  static bool agentIsAPU(hsa_agent_t agent);

  void checkAtomicSupport();  //!< Check the support for pcie atomics

  //! Destructor for the physical HSA device
  virtual ~Device();

  // Temporary, delete it later when HSA Runtime and KFD is fully fucntional.
  void fake_device();

  ///////////////////////////////////////////////////////////////////////////////
  // TODO: Below are all mocked up virtual functions from amd::Device, they may
  // need real implementation.
  ///////////////////////////////////////////////////////////////////////////////

  //! Instantiate a new virtual device
  virtual device::VirtualDevice* createVirtualDevice(amd::CommandQueue* queue = nullptr,
                                                     bool cooperative = false) override;

  //! Construct an device program object from the ELF assuming it is valid
  virtual device::Program* createProgram(amd::Program& owner,
                                         amd::option::Options* options = nullptr) override;

  virtual device::Memory* createMemory(
      amd::Memory& owner, amd::Memory::ErrorCode* errorCode) const override;
  virtual device::Memory* createMemory(size_t size, size_t alignment = 0) const override;
  //! Sampler object allocation
  virtual bool createSampler(const amd::Sampler& owner,  //!< abstraction layer sampler object
                             device::Sampler** sampler   //!< device sampler object
  ) const override;

  //! Just returns nullptr for the dummy device
  virtual device::Memory* createView(
      amd::Memory& owner,           //!< Owner memory object
      const device::Memory& parent  //!< Parent device memory object for the view
  ) const override {
    return nullptr;
  }

  virtual device::Signal* createSignal() const override;
  virtual device::Signal* createIpcSignal() const override;

  //! Acquire external graphics API object in the host thread
  //! Needed for OpenGL objects on CPU device
  virtual bool bindExternalDevice(uint flags, void* const pDevice[], void* pContext,
                                  bool validateOnly) override;

  /**
   * @brief Removes the external device as an available device.
   *
   * @note: The current implementation is to avoid build break
   * and does not represent actual / correct implementation. This
   * needs to be done.
   */
  bool unbindExternalDevice(
      uint flags,               //!< Enum val. for ext.API type: GL, D3D10, etc.
      void* const gfxDevice[],  //!< D3D device do D3D, HDC/Display handle of X Window for GL
      void* gfxContext,         //!< HGLRC/GLXContext handle
      bool validateOnly         //!< Only validate if the device can inter-operate with
                                //!< pDevice/pContext, do not bind.
  ) override;

  //! Gets free memory on a GPU device
  virtual bool globalFreeMemory(size_t* freeMemory) const override;
  virtual void* hostAlloc(size_t size, size_t alignment,
                          MemorySegment mem_seg = MemorySegment::kNoAtomics,
                          const void* agentInfo = nullptr, bool allowAllAgentsAccess = true) const override;  // nullptr uses default CPU agent
  virtual void hostFree(void* ptr, size_t size = 0) const override;

  virtual bool amdFileRead(amd::Os::FileDesc handle, void* devicePtr, uint64_t size, int64_t file_offset,
                        uint64_t* size_copied, int32_t* status) override;
  virtual bool amdFileWrite(amd::Os::FileDesc handle, void* devicePtr, uint64_t size, int64_t file_offset,
                         uint64_t* size_copied, int32_t* status) override;

  bool deviceAllowAccess(void* dst) const override;

  bool allowPeerAccess(device::Memory* memory) const override;
  void deviceVmemRelease(uint64_t mem_handle) const;
  uint64_t deviceVmemAlloc(size_t size, uint64_t flags) const;

  //! Allocate a host-resident VMM handle on a CPU NUMA pool. The node selector is resolved to a
  //! CPU agent. numaNode = -1 resolves to calling thread's current node (HostNumaCurrent).
  //! numaNode = -2 resolves to default ROCr CPU agent (Host). numaNode >= 0 resolves to that
  //! particular NUMA node. Returns 0 on failure.
  uint64_t hostVmemAlloc(size_t size, uint64_t flags, int numaNode) const;

  //! Recovers the location, owning device and size of a VMM allocation from its
  //! ROCr handle. Returns false when ROCr cannot report them - an imported handle
  //! whose placement the kernel could not describe, or (under ROCR_DLL_LOAD) a
  //! ROCr too old to export hsa_amd_vmem_get_vmem_info - leaving the caller on
  //! its default.
  bool getVmmAllocInfo(amd::Memory& amd_mem_obj, amd::Device::VmmLocationType* location_type,
                       int* device_id, size_t* size) const override;

  void* deviceLocalAlloc(size_t size,
                        const AllocationFlags& flags = AllocationFlags{}, bool allowAllAgentsAccess = true) const override;
  void* reserveMemory(size_t size, size_t alignment) const;
  void releaseMemory(void* ptr, size_t size) const;
  void memFree(void* ptr, size_t size) const;

  virtual void* svmAlloc(amd::Context& context, size_t size, size_t alignment,
                         cl_svm_mem_flags flags = CL_MEM_READ_WRITE, void* svmPtr = nullptr) const override;

  virtual void svmFree(void* ptr) const override;

  virtual bool SetSvmAttributes(const void* dev_ptr, size_t count, amd::MemoryAdvice advice,
                                bool use_cpu = false, int numa_id = kDefaultNumaNode) const override;
  virtual bool GetSvmAttributes(void** data, size_t* data_sizes, int* attributes,
                                size_t num_attributes, const void* dev_ptr, size_t count) const override;
  virtual size_t ScratchLimitCurrent() const final;
  virtual bool UpdateScratchLimitCurrent(size_t limit) const final;
  virtual size_t PersistingL2CacheSizeCurrent() const final;
  virtual size_t PersistingL2CacheSizeMax() const final;
  virtual bool UpdatePersistingL2CacheSizeCurrent(size_t size) const final;
  virtual void* virtualAlloc(void* req_addr, size_t size, size_t alignment) override;
  virtual bool virtualFree(void* addr) override;

  virtual cl_int virtualMap(void* va, size_t size, amd::Memory* phys) override;
  virtual cl_int virtualUnmap(void* va, size_t size) override;

  //! Maps phys at va. With track_mapping, creates the VA sub-object, wires MemObjMap, resolves
  //! the owning agent on its existing device views, and rolls the sub-object back if the map
  //! fails. phys must not be nullptr.
  [[nodiscard]] cl_int MapPhysicalToVirtual(void* va, size_t size, amd::Memory* phys,
                                            bool track_mapping) const;

  //! Unmaps va. With track_mapping, also tears down the VA sub-object bookkeeping, and va must
  //! name a range this runtime previously mapped and bookkept.
  [[nodiscard]] cl_int UnmapVirtual(void* va, size_t size, bool track_mapping) const;

  virtual bool SetMemAccess(void* va_addr, size_t va_size, VmmAccess access_flags,
                            VmmLocationType = VmmLocationType::kDevice,
                            int numaNode = -1) override;
  virtual bool GetMemAccess(void* va_addr, VmmAccess* access_flags_ptr) const override;
  virtual bool ValidateMemAccess(amd::Memory& mem, bool read_write) const override { return true; }

  virtual VmmExportStatus ExportShareableVMMHandle(amd::Memory& amd_mem_obj, int flags,
                                                 void* shareableHandle,
                                                 amd::Memory::HandleType handle_type) override;

  bool ImportShareableHSAHandle(void* osHandle, uint64_t* hsa_handle_ptr,
                                amd::Memory::HandleType handle_type) const;

  virtual amd::Memory* ImportShareableVMMHandle(void* osHandle,
                                                amd::Memory::HandleType handle_type) override;

  virtual bool SetClockMode(const cl_set_device_clock_mode_input_amd setClockModeInput,
                            cl_set_device_clock_mode_output_amd* pSetClockModeOutput) override;

  virtual bool IsHwEventReady(const amd::Event& event, bool wait = false,
                              amd::SyncPolicy policy = amd::SyncPolicy::Auto) const override;
  virtual void getHwEventTime(const amd::Event& event, uint64_t* start, uint64_t* end) const override;
  virtual void ReleaseGlobalSignal(void* signal) const override;
  virtual void RetainGlobalSignal(void* signal) const override;
  virtual bool CreateHwEvents(int count, bool batched,
                              std::vector<void*>& hw_events) const override;
  //! Creates signals, from one allocation when batched, else from the ROCr signal pool.
  //! A batch costs an allocation, so batched is for pooled signals. device_memory places the
  //! batch in device memory, which requires a batch. Each signal is destroyed individually
  //! either way. in_device_memory reports where the signals were placed.
  bool CreateSignals(uint32_t count, hsa_signal_value_t initial_value, uint64_t attributes,
                     bool batched, bool device_memory, hsa_signal_t* signals,
                     bool& in_device_memory) const;
  //! True if queue completion signals are batched in device memory
  bool QueueDeviceSignals() const { return queue_device_signals_; }
  //! A batched command keeps its completion signal until the batch completes, and replacing a
  //! device-memory signal costs a device allocation, so those queues complete batches sooner
  size_t SubmissionBatchLimit() const override {
    constexpr size_t kDeviceSignalBatchLimit = 256;
    return (QueueDeviceSignals() && flagIsDefault(DEBUG_CLR_MAX_BATCH_SIZE))
               ? kDeviceSignalBatchLimit
               : DEBUG_CLR_MAX_BATCH_SIZE;
  }
  //! Makes earlier host stores to device-memory signal values visible to the GPU. When ROCr
  //! reports that stores to device memory come over PCIe, re-store the last one and read it back.
  //! last_stored must be in device memory, or the readback does not drain HDP.
  void FlushSignalStores(hsa_signal_t last_stored, hsa_signal_value_t value) const;
  //! Host stores to this device's memory come over PCIe through HDP and must be flushed before
  //! the device can observe them (HSA_AMD_AGENT_INFO_PCIE_STORES_NEED_FLUSH)
  bool PcieStoresNeedFlush() const { return pcie_stores_need_flush_; }
  //! AQL completion signal handles carry hints the CP firmware decodes. Known once the device has
  //! a VirtualGPU (ResolveCpFirmwareCaps); a signal created before that carries no hints. The pooled
  //! signals rely on one existing first: graph instantiate captures its packets on a VirtualGPU
  //! before it prepopulates the HW event pool, and gate signals are taken by a VirtualGPU.
  bool SignalHints() const { return signal_hints_.load(std::memory_order_relaxed); }
  //! AQL queue ring buffers are placed in device memory. A profiler tool scans and rewrites the
  //! packets from the host, so its queues keep system-memory rings.
  bool AqlRingsInDeviceMemory() const {
    return settings().aql_device_ring_buf_ && info_.largeBar_ &&
           Hsa::amd_queue_create_available() &&
           !amd::activity_prof::tool_attached.load(std::memory_order_relaxed);
  }
  virtual void DestroyHwEvent(void* hw_event) const override;
  virtual bool AcquireHwEvents(int count, std::vector<void*>& hw_events) const override;
  virtual void ReturnHwEvents(std::vector<void*>& hw_events) const override;
  virtual void ResetHwEvents(const std::vector<void*>& hw_events) const override;
  virtual void QuiesceHwEvents(const std::vector<void*>& hw_events) const override;
  virtual uint8_t* CreateBarrierPacket(int num_deps) const override;
  virtual void ApplyHwEventPatches(const std::vector<HwEventPatch>& patches,
                                   const std::vector<void*>& hw_events, bool profiled,
                                   void* external_hw_event) const override;
  virtual bool CreateUserEvent(amd::UserEvent* event) const override;
  virtual void SetUserEvent(amd::UserEvent* event) const override;

  virtual bool importExtSemaphore(void** extSemaphore, const amd::Os::FileDesc& handle,
                                  amd::ExternalSemaphoreHandleType sem_handle_type) override;
  virtual void DestroyExtSemaphore(void* extSemaphore) override;

  //! Allocate host memory in terms of numa policy set by user
  void* hostNumaAlloc(size_t size, size_t alignment, MemorySegment mem_seg) const;

  //! Pin a host pointer allocated by C/C++ or OS allocator (i.e. ordinary system DRAM) and
  //! return a new device pointer accessible by the GPU agent(s).
  //! mapAllAgents locks the range to every GPU agent in one call instead of just this one.
  void* hostLock(void* hostMem, size_t size, MemorySegment memSegment,
                 bool mapAllAgents = false) const;

  [[nodiscard]] bool writeDeviceGlobal(amd::Memory& dst, size_t offset, size_t size,
                                       const void* src) const override;

  //! Returns transfer engine object
  const device::BlitManager& xferMgr() const { return xferQueue()->blitMgr(); }

  const size_t alloc_granularity() const { return alloc_granularity_; }

  const hsa_profile_t agent_profile() const { return agent_profile_; }

  //! Finds an appropriate map target
  amd::Memory* findMapTarget(size_t size) const;

  //! Adds a map target to the cache
  bool addMapTarget(amd::Memory* memory) const;

  //! Returns a ROC memory object from AMD memory object
  [[nodiscard]] roc::Memory* getRocMemory(amd::Memory* mem  //!< Pointer to AMD memory object
  ) const;

  //! Create internal blit program
  bool createBlitProgram();

  // P2P agents avaialble for this device
  const std::vector<hsa_agent_t>& p2pAgents() const { return p2p_agents_; }

  //! Returns the list of HSA agents used for IPC memory attach
  const hsa_agent_t* IpcAgents() const { return p2p_agents_list_; }

  // User enabled peer devices
  const bool isP2pEnabled() const { return (enabled_p2p_devices_.size() > 0) ? true : false; }

  // Update the global free memory size
  void updateFreeMemory(size_t size, bool free);

  //! Returns the lock object for the virtual gpus list
  std::recursive_mutex& vgpusAccess() const { return vgpusAccess_; }

#ifdef _WIN32
  //! D3D interop accessors - return adapter LUID for device matching
  const LUID& getDeviceLUID() const { return deviceLuid_; }
  bool hasValidLUID() const { return luidValid_; }
#endif

  typedef std::vector<VirtualGPU*> VirtualGPUs;
  //! Returns the list of all virtual GPUs running on this device
  const VirtualGPUs& vgpus() const { return vgpus_; }
  VirtualGPUs vgpus_;  //!< The list of all running virtual gpus (lock protected)

  VirtualGPU* xferQueue() const;

  //! Cooperative-launch queue, created on first cooperative launch
  VirtualGPU* coopQueue() const;

  struct QueueExtras {
    void* metadataRingBuffer = nullptr;
    //! Cached hardware doorbell (UC MMIO), only set when DEBUG_CLR_DIRECT_DOORBELL is enabled.
    volatile uint64_t* doorbellPtr = nullptr;
    bool deviceMemRingBuf = false;
    //! Largest barrier-bit slot shared by every VirtualGPU using this physical queue.
    std::shared_ptr<std::atomic<uint64_t>> largestAqlBarrierBitSlot;
    //! Regular work of every VirtualGPU using this physical queue
    std::shared_ptr<RegularWork> regularWork;
    //! Start slot of the reservation cleared to write its AQL header next.
    std::shared_ptr<std::atomic<uint64_t>> serializeAqlHeaderPublish;
  };

  //! Acquire HSA queue. This method can create a new HSA queue or
  hsa_queue_t* acquireQueue(
      uint32_t queue_size_hint, bool coop_queue = false, const std::vector<uint32_t>& cuMask = {},
      amd::CommandQueue::Priority priority = amd::CommandQueue::Priority::Normal,
      bool managed = false, bool dedicated_queue = false,
      hsa_queue_t* preferred = nullptr,
      const std::unordered_set<uint64_t>* excluded_ids = nullptr,
      void** metadata_ring_buffer = nullptr);

  //! Release HSA queue
  void releaseQueue(hsa_queue_t*, const std::vector<uint32_t>& cuMask = {}, bool coop_queue = false,
                    bool managed = false);

  hsa_queue_t* AcquireActiveQueue(amd::CommandQueue::Priority priority,
                                   hsa_queue_t* preferred = nullptr,
                                   const std::unordered_set<uint64_t>* excluded_ids = nullptr);
  bool ReleaseActiveQueue(hsa_queue_t* queue, amd::CommandQueue::Priority priority);
  struct GraphQueueMove {
    hsa_queue_t* current = nullptr;
    uint64_t last_slot = 0;
    hsa_queue_t* selected = nullptr;
  };
  //! Track how many references to a pooled queue belong to pinned graph streams
  void AdjustGraphBindings(hsa_queue_t* queue, int delta);
  //! Move pinned graph references to the queues preferred for the next replay under a single
  //! pool lock acquisition. waited_slots lists the slots of other queues the launch stream
  //! already waits for. Sets move.selected when a stream moves, or leaves it nullptr to keep it.
  void SelectGraphQueues(GraphQueueMove* moves, size_t count,
                         std::unordered_set<uint64_t>& avoid, uint64_t launch_qid,
                         const std::pair<uint64_t, uint64_t>* waited_slots, size_t waited_count);

  //! Look up per-queue extras (metadata ring buffer and placement).
  QueueExtras GetQueueExtras(hsa_queue_t* queue);

  //! Return the pre-computed metadata packet version header bits
  uint32_t MetadataVersionHeader() const { return metadata_version_header_; }

  //! Return multi GPU grid launch sync buffer
  address MGSync() const { return mg_sync_; }

  //! Returns value for corresponding Link Attributes in a vector, given other device
  virtual bool findLinkInfo(const amd::Device& other_device, std::vector<LinkAttrType>* link_attr) override;

  bool HasAtomics64Link(amd::Memory& memory) override;

  //! Returns a GPU memory object from AMD memory object
  roc::Memory* getGpuMemory(amd::Memory* mem  //!< Pointer to AMD memory object
  ) const;

  //! Initialize memory in AMD HMM on the current device or keeps it in the host memory
  bool SvmAllocInit(void* memory, size_t size) const;

  void getGlobalCUMask(std::string_view cuMaskStr);

  static hsa_status_t BackendErrorCallBackHandler(const hsa_amd_event_t* event, void* data);

  static void RegisterBackendErrorCb();

  virtual amd::Memory* GetArenaMemObj(const void* ptr, size_t& offset, size_t size = 0) override;

  virtual uint32_t getPreferredNumaNode() const final { return preferred_numa_node_; }

  virtual uint32_t numHostNumaNodes() const final {
    return static_cast<uint32_t>(cpu_agents_.size());
  }

  const bool isFineGrainSupported() const override;

  //! Returns True if memory pointer is known to ROCr (excludes HMM allocations)
  bool IsValidAllocation(const void* dev_ptr, size_t size, hsa_amd_pointer_info_t* ptr_info);

  //! Allocates hidden heap for device memory allocations
  void HiddenHeapAlloc(const VirtualGPU& gpu);
  //! Init hidden heap for device memory allocations
  void HiddenHeapInit(const VirtualGPU& gpu);
  bool isXgmi() const override { return !PcieStoresNeedFlush(); }

  //! SDMA engine allocation for per-stream affinity
  uint32_t AllocateSdmaEngine(VirtualGPU* vgpu, HwQueueEngine engine_type,
                              hsa_agent_t peerAgent, hsa_agent_t copyAgent) const {
    return sdma_engine_allocator_.AllocateEngine(vgpu, engine_type, peerAgent, copyAgent);
  }
  void ReleaseSdmaEngine(VirtualGPU* vgpu) const {
    sdma_engine_allocator_.ReleaseEngine(vgpu);
  }
  //! Lazily created device-owned ABCE engine set, or nullptr when disabled/unsupported.
  AbceEngineSet* abceEngineSet() const { return abce_engine_set_.get(); }
  //! As above, but brings the engine set up if this is the first caller, as the
  //! first stream on the device is.
  AbceEngineSet* getOrCreateAbceEngineSet();
  //! Returns the map of code objects to kernels
  const auto& KernelMap() const { return kernel_map_; }
  //! Adds a kernel to the kernel map
  void AddKernel(Kernel& gpuKernel) const;
  //! Removes a kernel from the kernel map
  void RemoveKernel(Kernel& gpuKernel) const;

  // Returns the number of allocated queues for a given priority on this device
  uint32_t NumQueues(uint qIndex) const { return num_queues_[qIndex].load(); }

  //! enum for keeping the total and available queue priorities
  enum QueuePriority : uint { Low = 0, Normal = 1, High = 2, Total = 3 };

  //! Returns the number of hardware pipes
  uint32_t NumHwPipes() const { return numHwPipes_; }

  //! Returns true if PM4 emulation is enabled
  bool IsPm4Emulation() const { return pm4_emulation_; }

  //! Returns true if ringing an AQL doorbell is a plain store to a mapped page (native
  //! Linux/KFD). False on Windows and on WSL, where it is a D3DKMTSubmitCommandToHwQueue
  //! round trip and worth batching.
  bool IsDoorbellCheap() const { return doorbell_cheap_; }

  //! Waits until all VirtualGPU QueuedAsyncHandlers are zero (30s timeout).
  void WaitForHsaAsyncHandlersIdle() override;

  //! Destroy all queues whose destroy was deferred from the async-events thread.
  //! Must only be called on an app thread (e.g. acquireQueue, ~Device).
  void DrainDeferredQueueDestroys();

  //! Current number of queues pending deferred destroy.
  size_t DeferredQueueCount();

 private:
  bool create();

  //! Construct a new physical HSA device
  Device(hsa_agent_t bkendDevice);

  static constexpr int kDefaultNumaNode = -1;

  //! Queues with destroy deferred from an async-handler-driven ~VirtualGPU, drained on app threads.
  static constexpr size_t kDeferredQueueDrainThreshold = 8;
  std::vector<hsa_queue_t*> deferredQueueDestroy_;
  std::mutex deferredQueueDestroyLock_;

  bool SetSvmAttributesInt(const void* dev_ptr, size_t count, amd::MemoryAdvice advice,
                           bool first_alloc = false, bool use_cpu = false,
                           int numa_id = kDefaultNumaNode) const;
  static constexpr hsa_signal_value_t InitSignalValue = 1;

  static hsa_ven_amd_loader_1_03_pfn_t amd_loader_ext_table;

  std::recursive_mutex* mapCacheOps_;    //!< Lock to serialise cache for the map resources
  std::vector<amd::Memory*>* mapCache_;  //!< Map cache info structure

  bool populateOCLDeviceConstants();
  static bool isHsaInitialized_;
  static bool hostVmemSupported_;
  static std::vector<hsa_agent_t> gpu_agents_;
  static std::vector<AgentInfo> cpu_agents_;
  static std::unordered_map<uint64_t, uint32_t> agent_driver_node_ids_;
  uint32_t preferred_numa_node_;
  std::vector<hsa_agent_t> p2p_agents_;   //!< List of P2P agents available for this device
  mutable std::mutex lock_allow_access_;  //!< To serialize allow_access calls
  hsa_agent_t bkendDevice_;
  uint32_t pciDeviceId_;
  hsa_agent_t* p2p_agents_list_ = nullptr;
  hsa_profile_t agent_profile_;
  hsa_amd_memory_pool_t group_segment_;

  AgentInfo* cpu_agent_info_;

  hsa_amd_memory_pool_t gpuvm_segment_;
  hsa_amd_memory_pool_t gpu_fine_grained_segment_;
  hsa_amd_memory_pool_t gpu_ext_fine_grained_segment_;
  //! Device kernarg pool. Allocations from it are executable, as kernarg
  //! buffers must be (SWDEV-543723), without asking for it per allocation,
  //! which keeps them eligible for ROCr's suballocator.
  hsa_amd_memory_pool_t gpu_kernarg_segment_;
  hsa_amd_memory_pool_t device_signal_pool_{0};  //!< Pool for signals in device memory, if any
  bool graph_device_signals_ = false;  //!< Graph signals live in device_signal_pool_
  bool queue_device_signals_ = false;  //!< Queue signals live in device_signal_pool_
  //! Armed HW events that graphs take their signal sets from and give back when destroyed
  mutable std::vector<void*> graph_hw_events_;
  mutable std::mutex graph_hw_events_lock_;
  bool pcie_stores_need_flush_ = true;  //!< Stores to device memory come over PCIe through HDP
  //! AQL completion signal handles carry hints; set by ResolveCpFirmwareCaps while other threads
  //! may create signals
  std::atomic<bool> signal_hints_{false};
  std::once_flag cpCapsOnce_;  //!< Guards ResolveCpFirmwareCaps

  //! Asks ROCr for the CP firmware capabilities (ext dispatch packet, signal hints) once, before
  //! the device's first VirtualGPU
  void ResolveCpFirmwareCaps();
  hsa_signal_t prefetch_signal_;  //!< Prefetch signal, used to explicitly prefetch SVM on device
  std::atomic<int> cache_state_;  //!< State of cache, kUnknown/kFlushedToDevice/kFlushedToSystem

  size_t gpuvm_segment_max_alloc_;
  size_t alloc_granularity_;
  static constexpr bool offlineDevice_ = false;
  VirtualGPU* xferQueue_;  //!< Transfer queue, created on demand
  mutable std::once_flag xferQueueOnce_;  //!< Serialises lazy creation of xferQueue_
  VirtualGPU* coopQueue_;  //!< Cooperative-launch queue, created on demand
  mutable std::once_flag coopQueueOnce_;  //!< Serialises lazy creation of coopQueue_

  std::atomic<size_t> freeMem_;       //!< Total of free memory available
  mutable std::recursive_mutex vgpusAccess_;  //!< Lock to serialise virtual gpu list access
  bool hsa_exclusive_gpu_access_;  //!< TRUE if current device was moved into exclusive GPU access
                                   //!< mode
  static address mg_sync_;         //!< MGPU grid launch sync memory (SVM location)

  //! Pre-computed metadata packet version header bits
  uint32_t metadata_version_header_ = 0;
  bool metadata_version_queried_ = false;

#ifdef _WIN32
  // D3D interop device properties
  LUID deviceLuid_;     //!< Adapter LUID for D3D interop validation
  bool luidValid_;      //!< True if LUID was successfully extracted from HSA
#endif

  struct QueueInfo {
    int refCount;             //! Reference counter. Shows how many time the queue was shared
    bool hasDedicatedQueue_;  //! True if this queue is a dedicated queue (e.g., null stream)
    int graphBindings = 0;    //!< Part of refCount held by pinned graph streams

    // Constructor
    QueueInfo() : refCount(0), hasDedicatedQueue_(false) {}

    //! Regular streams holding the queue. Graph internal streams keep their reference for the
    //! lifetime of the graph, so refCount doesn't tell if anybody competes for the queue.
    int RegularRefs() const { return refCount - graphBindings; }

    //! Get the current hardware queue depth (wptr - rptr)
    static uint64_t GetHwQueueDepth(hsa_queue_t* queue) {
      uint64_t wptr = Hsa::queue_load_write_index_relaxed(queue);
      uint64_t rptr = Hsa::queue_load_read_index_relaxed(queue);
      return wptr - rptr;
    }

    //! Get a combined metric for queue selection (lower is better)
    uint64_t GetLoadMetric(hsa_queue_t* queue, uint32_t mode = 1) const {
      auto depth = GetHwQueueDepth(queue);

      // Dedicated queue penalty: prefer regular queues, but use dedicated if regular queues
      // have depth > ~128 packets. Penalty = 128 << 4 = 2048.
      uint64_t dedicated_queue_penalty = hasDedicatedQueue_ ? 2048 : 0;

      // Advanced weighted metric: Give queue depth significantly more weight than refCount
      uint64_t metric = dedicated_queue_penalty + (depth << 4) + static_cast<uint64_t>(refCount);
      return metric;
    }
  };

  struct QueueCompare {
    // Customized queue compare operator to make sure the queues are sorted in the creation order
    bool operator()(hsa_queue_t* lhs, hsa_queue_t* rhs) const { return lhs->id < rhs->id; }
  };
  //! a vector for keeping Pool of HSA queues with low, normal and high priorities for recycling
  std::vector<std::map<hsa_queue_t*, QueueInfo, QueueCompare>> queuePool_;
  amd::Monitor active_queue_access_;            //!< Lock to serialise virtual gpu list access
  std::atomic<uint32_t> num_queues_[QueuePriority::Total] = {};  //!< Per-priority queue counters

  //! Use dynamic queues mode to get a queue from pool
  hsa_queue_t* getQueueFromPool(const uint qIndex, bool force_reuse = false,
                                hsa_queue_t* preferred = nullptr,
                                const std::unordered_set<uint64_t>* excluded_ids = nullptr);

  //! Per-queue extras (metadata ring buffer and placement), keyed by queue pointer.
  //! Populated at queue creation, erased when non-pooled queues are destroyed.
  std::unordered_map<hsa_queue_t*, QueueExtras> queue_extras_;

  //! returns value for corresponding LinkAttrbutes in a vector given Memory pool.
  virtual bool findLinkInfo(const hsa_amd_memory_pool_t& pool,
                            std::vector<LinkAttrType>* link_attr);

  hsa_amd_memory_pool_t getHostMemoryPool(MemorySegment mem_seg,
                                          const AgentInfo* agentInfo = nullptr) const;
  //! Read and Write mask for device<->host
  uint32_t maxSdmaReadMask_;
  uint32_t maxSdmaWriteMask_;
  uint32_t maxSdmaD2DMask_ = 0;  //!< Engine mask for same-device D2D copies
  bool isXgmi_;  //!< Flag to indicate if there is XGMI between CPU<->GPU
  bool isAPU_ = false;  //!< Flag to indicate the agent shares physical memory with the CPU
  bool pm4_emulation_ = false;  //!< Flag to indicate if PM4 emulation is enabled
  bool doorbell_cheap_ = IS_LINUX;  //!< Doorbell is an MMIO store, see IsDoorbellCheap()
  uint32_t numHwPipes_;  //!< Number of hardware pipes

  //! SDMA engine allocator for per-stream affinity
  struct SdmaEngineAllocator {
    amd::Monitor lock_;  //!< Protects the allocation state
    std::unordered_map<VirtualGPU*, uint32_t> vgpu_to_engine_;  //!< VirtualGPU -> engine mask
    //! Peer agent handle -> engines ROCr has reported as usable for P2P with that peer
    std::unordered_map<uint64_t, uint32_t> peer_engine_mask_;
    std::atomic<uint32_t> next_rr_engine_{0};  //!< RR counter for sdma engine selection
    const Device& device_;  //!< Reference to parent device for accessing masks

    SdmaEngineAllocator(const Device& device) : device_(device) {}

    //! Allocate an SDMA engine for a VirtualGPU
    //! Queries HSA for engine status and preferred engines, then allocates
    //! For inter-GPU copies, strongly prefers recommended engines even if already allocated
    uint32_t AllocateEngine(VirtualGPU* vgpu, HwQueueEngine engine_type,
                           hsa_agent_t peerAgent, hsa_agent_t copyAgent);

    //! Release engine allocation for a VirtualGPU
    void ReleaseEngine(VirtualGPU* vgpu);
  };
  mutable SdmaEngineAllocator sdma_engine_allocator_;

  //! Device-owned ABCE engine set (host SDMA rings + shared orchestrator).
  //! Null unless DEBUG_CLR_ENABLE_ABCE is set and the runtime supports it.
  std::once_flag abce_engine_set_once_;
  std::unique_ptr<AbceEngineSet> abce_engine_set_;

  //! Code object to kernel info map (used in the crash dump analysis)
  mutable std::map<uint64_t, Kernel&> kernel_map_;

  //! Friend function callbackQueue can access and set device class variables.
  friend void callbackQueue(hsa_status_t status, hsa_queue_t* queue, void* data);

 public:
  std::atomic<uint> numOfVgpus_;  //!< Virtual gpu unique index

  //! Returns the valid SDMA engine bitmask for the given operation type.
  //! Note: maxSdmaD2DMask_ is intentionally NOT used here — it is queried for
  //! self-to-self copies only and must not restrict peer D2D engine allocation.
  //! Use GetSdmaD2DMask() for the same-device engine count heuristic.
  uint32_t GetSdmaValidMask(HwQueueEngine engine_type) const {
    return (engine_type == HwQueueEngine::SdmaD2H) ? maxSdmaReadMask_ : maxSdmaWriteMask_;
  }

  //! Returns the SDMA engine mask for same-device D2D copies (0 if unavailable).
  //! Used only by the blit-vs-SDMA heuristic, not for engine allocation.
  uint32_t GetSdmaD2DMask() const { return maxSdmaD2DMask_; }

#if DEVICE_ADDRESS_SANITIZER
  virtual device::UriLocator* createUriLocator() const;
#endif
};  // class roc::Device

void callbackQueue(hsa_status_t status, hsa_queue_t* queue, void* data);

}  // namespace amd::roc

/**
 * @}
 */
