////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2023-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#ifndef HSA_RUNTME_CORE_INC_DRIVER_H_
#define HSA_RUNTME_CORE_INC_DRIVER_H_

#include <cstdint>
#include <limits>
#include <string>

#include "core/inc/memory_region.h"
#include "hsakmt/hsakmttypes.h"
#include "inc/hsa.h"
#include "core/inc/hsa_internal.h"

namespace rocr {
namespace core {

class Driver;
class Queue;

enum class DriverQuery { GET_DRIVER_VERSION };

enum class DriverType {
  XDNA = 0,
  KFD,
#ifdef HSAKMT_VIRTIO_ENABLED
  KFD_VIRTIO,
#endif
  NUM_DRIVER_TYPES
};

/// @brief Handle for a driver memory allocation and export / import.
struct DriverMemoryHandle {
  /// @brief Driver-native allocation id
  /// - allocation address / thunk buffer handle for @ref KfdDriver
  /// - XDNA BO handle for @ref XdnaDriver
  uint64_t handle{};
  /// @brief Virtual address of this allocation, or nullptr if the driver exposes none.
  /// Whether FreeMemory unmaps it is driver-defined: an allocation may borrow a
  /// mapping owned by something else, in which case FreeMemory leaves it intact.
  void* vaddr{};
  int dmabuf_fd{-1};
  uint64_t mmap_offset{0};
  size_t size{0};
  hsa_fabric_handle_t fabric_handle{};
  /// @brief Driver that created this handle.
  ///
  /// Native ids are only meaningful to their own driver and are not unique across drivers, so
  /// this is what lets a driver recognize one of its own handles when one is passed back to it.
  const Driver* owner{nullptr};
  /// @brief False when the allocation is borrowed from the handle that owns it and so
  /// must not be released when this handle is destroyed.
  ///
  /// Only @ref Driver::ImportMemoryHandle can produce a borrowed handle, and only when the
  /// import resolves to an allocation the importing driver already owns.
  bool owns_allocation{true};
};

/// @brief Placement of a dmabuf-backed allocation as reported by the kernel driver.
struct DmaBufInfo {
  /// @brief Allocation size in bytes.
  uint64_t size{0};
  /// @brief Driver id of the node owning the buffer object. For host memory this is
  /// the GPU that performed the DRM import, not a CPU node, so it must not be used
  /// to infer host-vs-device.
  uint32_t node_id{0};
  /// @brief True when the buffer is device-local (VRAM); false for host (GTT/USERPTR).
  bool is_device_memory{false};
};

/// @brief Format of a shareable memory handle for export and import.
///
/// Selects how @ref ExportMemoryHandle and @ref ImportMemoryHandle encode the
/// external reference to a driver memory allocation.
enum ShareType {
  /// @brief POSIX file descriptor for a DMA-BUF object (local or same-machine sharing).
  DMABUF_FD,
  /// @brief Globally unique fabric handle for multi-node / cross-domain sharing.
  FABRIC_HANDLE,
};

/// @brief Kernel driver interface.
///
/// @details A class used to provide an interface between the core runtime
/// and agent kernel drivers. It also maintains state associated with active
/// kernel drivers.
class Driver {
public:
  Driver(DriverType kernel_driver_type, std::string devnode_name);
  virtual ~Driver() = default;

  /// @brief Initialize the driver's state after opening.
  virtual hsa_status_t Init() = 0;

  /// @brief Release the driver's resources and close the kernel-mode
  /// driver.
  virtual hsa_status_t ShutDown() = 0;

  /// @brief Get driver version information.
  /// @retval DriverVersionInfo containing the driver's version information.
  const HsaVersionInfo& Version() const { return version_; }

  /// @brief Query the kernel-model driver.
  /// @retval HSA_STATUS_SUCCESS if the kernel-model driver query was
  /// successful.
  virtual hsa_status_t QueryKernelModeDriver(DriverQuery query) = 0;

  /// @brief Open a connection to the driver using name_.
  /// @retval HSA_STATUS_SUCCESS if the driver was opened successfully.
  virtual hsa_status_t Open() = 0;

  /// @brief Close a connection to the open driver using fd_.
  /// @retval HSA_STATUS_SUCCESS if the driver was opened successfully.
  virtual hsa_status_t Close() = 0;

  /// @brief Get the system properties for nodes managed by this driver.
  virtual hsa_status_t GetSystemProperties(HsaSystemProperties& sys_props) const = 0;

  /// @brief Get the properties for a specific node managed by this driver.
  virtual hsa_status_t GetNodeProperties(HsaNodeProperties& node_props, uint32_t node_id) const = 0;

  /// @brief Get the edge (IO link) properties of a specific node (that is
  /// managed by this driver) in the topology graph.
  /// @param[out] io_link_props IO link properties of the node specified by @p node_id.
  /// @param[in] node_id ID of the node whose link properties are being queried.
  virtual hsa_status_t GetEdgeProperties(std::vector<HsaIoLinkProperties>& io_link_props,
                                         uint32_t node_id) const = 0;

  /// @brief Get the memory properties of a specific node.
  /// @param[in] node_id Node ID of the agent.
  /// @param[out] mem_props Memory properties of the node specified by @p node_id.
  /// @retval HSA_STATUS_SUCCESS if the driver sucessfully returns the node's
  /// memory properties.
  virtual hsa_status_t GetMemoryProperties(uint32_t node_id,
                                           std::vector<HsaMemoryProperties>& mem_props) const = 0;

  /// @brief Get the cache properties of a specific node.
  /// @param[in] node_ide Node ID of the agent.
  /// @param[out] cache_props Cache properties of the node specified by @p node_id.
  /// @retval HSA_STATUS_SUCCESS if the driver successfully returns the node's cache properties.
  virtual hsa_status_t GetCacheProperties(uint32_t node_id, uint32_t processor_id,
                                          std::vector<HsaCacheProperties>& cache_props) const = 0;

  /// @brief Allocate agent-accessible memory (system or agent-local memory).
  /// @param[out] handle driver identity for this allocation. The handle word and
  /// size are populated; export-only fields (dmabuf_fd/mmap_offset/fabric_handle)
  /// are left unset and filled lazily by ExportMemoryHandle/CreateShareableHandle.
  /// The handle must be passed to @ref FreeMemory to release the allocation.
  /// @retval HSA_STATUS_SUCCESS if memory was successfully allocated or
  /// hsa_status_t error code if the memory allocation failed.
  virtual hsa_status_t AllocateMemory(const MemoryRegion& mem_region,
                                      MemoryRegion::AllocateFlags alloc_flags, size_t size,
                                      uint32_t node_id, DriverMemoryHandle* handle) = 0;

  /// @brief Free memory allocated by @ref AllocateMemory.
  /// @param[in] handle driver identity returned by @ref AllocateMemory.
  virtual hsa_status_t FreeMemory(const DriverMemoryHandle& handle) = 0;

  /// @brief Describes the allocation containing @p ptr, for @c hsa_amd_pointer_info.
  ///
  /// @c GPUAddress is the address the agent uses for the allocation, which need not equal its
  /// host address. @c MappedNodes may point into @p info.
  ///
  /// @param[in] ptr address to describe.
  /// @param[in] region region the allocation was made from, or nullptr if the runtime has no
  /// record of the allocation.
  /// @param[in] alloc_flags flags the allocation was made with.
  /// @param[in] handle handle @ref AllocateMemory returned for the allocation, or nullptr if
  /// @p region is.
  /// @param[out] info the allocation, in the thunk's terms.
  /// @retval HSA_STATUS_ERROR_INVALID_ALLOCATION if the driver cannot describe @p ptr.
  virtual hsa_status_t QueryPointerInfo(const void* ptr, const MemoryRegion* region,
                                        MemoryRegion::AllocateFlags alloc_flags,
                                        const DriverMemoryHandle* handle,
                                        HsaPointerInfo* info) const {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  /// @brief Create an agent dispatch queue with user-mode access rights.
  /// @param[in] node_id Node ID of the agent on which the queue is being created.
  /// @param[in] type Queue's type.
  /// @param[in] queue_pct Maximum percentage of a queue's occupancy allowed.
  /// @param[in] priority Queue's priority for scheduling.
  /// @param[in] sdma_engine_id ID of the SDMA engine on which the queue is being created. Only used
  /// if @p type is one of the SDMA queue types.
  /// @param[in] queue_addr Address of the queue's ring buffer.
  /// @param[in] queue_size_bytes Size of the queue's ring buffer in bytes.
  /// @param[in] queue_metadata_size_bytes Size of the queue's metadata ring buffer in bytes.
  /// @param[in] event HsaEvent for event-driven callbacks.
  /// @param[out] queue_resource Queue resource information populated by the driver.
  virtual hsa_status_t CreateQueue(uint32_t node_id, HSA_QUEUE_TYPE type, uint32_t queue_pct,
                                   HSA::hsa_amd_queue_priority_internal_t priority, uint32_t sdma_engine_id,
                                   void* queue_addr, uint64_t queue_size_bytes, uint64_t queue_metadata_size_bytes,
                                   HsaEvent* event, HsaQueueResource& queue_resource) const = 0;

  /// @brief Destroy a queue.
  /// @param queue_id Kernel-mode driver's assigned queue ID.
  virtual hsa_status_t DestroyQueue(HSA_QUEUEID queue_id) const = 0;

  /// @brief Update a queue's properties.
  /// @param[in] queue_id Kernel-mode driver's assigned queue ID.
  /// @param[in] queue_pct Maximum percentage of a queue's occupancy allowed.
  /// @param[in] priority Queue's priority for scheduling.
  /// @param[in] queue_addr Queue's ring buffer base address.
  /// @param[in] queue_size_bytes Size of the queue's ring buffer in bytes.
  /// @param[in] event HsaEvent for event-driven callbacks.
  virtual hsa_status_t UpdateQueue(HSA_QUEUEID queue_id, uint32_t queue_pct,
                                   HSA::hsa_amd_queue_priority_internal_t priority, void* queue_addr,
                                   uint64_t queue_size_bytes, HsaEvent* event) const = 0;

  /// @brief Set the CU mask for a queue.
  /// @details This sets the CU bitmask for a queue. The CU mask determines which CUs
  /// a queue's dispatches can target. Currently this is only supported for GPU devices.
  /// @param[in] queue_id Kernel-mode driver's assigned queue ID.
  /// @param[in] cu_mask_count Number of CU bits in the mask.
  /// @param[in] queue_cu_mask New CU mask for the queue.
  virtual hsa_status_t SetQueueCUMask(HSA_QUEUEID queue_id, uint32_t cu_mask_count,
                                      uint32_t* queue_cu_mask) const = 0;

  /// @brief Allocate global wave sync (GWS) resource for a queue. This is only supported for GPUs.
  /// GWS can be used to synchronize wavefronts across the entire GPU device.
  /// @param[in] queue_id Kernel-mode driver's assigned queue ID.
  /// @param[in] num_gws Number of GWS slots.
  /// @param[in] first_gws First GWS slot.
  virtual hsa_status_t AllocQueueGWS(HSA_QUEUEID queue_id, uint32_t num_gws,
                                     uint32_t* first_gws) const = 0;

  /// @brief Exports a memory object.
  ///
  /// @param[in] agent agent that owns the memory
  /// @param[in] handle driver memory handle to export
  /// @param[in] type @ref ShareType to export
  /// @param[out] export_handle output handle; @p int* for @p DMABUF_FD,
  ///             @p hsa_fabric_handle_t* for @p FABRIC_HANDLE
  virtual hsa_status_t ExportMemoryHandle(const core::Agent& agent,
                                          const DriverMemoryHandle& handle, ShareType type,
                                          void* export_handle) = 0;

  /// @brief Imports a memory object from a shareable handle.
  ///
  /// @note The handle must be destroyed with @ref DestroyMemoryHandle.
  ///
  /// @param[in] agent agent to import the memory for
  /// @param[out] handle handle to the imported memory; @p handle->size is set to the
  ///             imported allocation size in bytes
  /// @param[in] type @ref ShareType to import
  /// @param[in] import_handle input handle; @p DriverMemoryHandle* whose
  ///             @p dmabuf_fd field is read for @p DMABUF_FD and whose
  ///             @p fabric_handle field is read for @p FABRIC_HANDLE
  /// @param[in] mem address of existing buffer, used to bypass import
  virtual hsa_status_t ImportMemoryHandle(const core::Agent& agent, DriverMemoryHandle* handle,
                                          ShareType type, void* import_handle,
                                          void* mem = nullptr) = 0;

  /// @brief Queries the placement of an allocation from its dmabuf fd alone.
  ///
  /// Used to recover the properties of an imported allocation, which carries no
  /// region of its own. Deliberately takes only an fd: the per-GPU import stays
  /// deferred until set-access time.
  ///
  /// @param[in] dmabuf_fd fd to query; not consumed
  /// @param[out] info placement of the underlying allocation
  /// @retval HSA_STATUS_ERROR_INVALID_ARGUMENT driver cannot describe this fd;
  ///         callers leave the placement unresolved and keep legacy behaviour.
  virtual hsa_status_t QueryDmaBufInfo(int dmabuf_fd, DmaBufInfo* info) const {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  /// @brief Maps the memory associated with the handle.
  ///
  /// @param[in] handle handle to the memory object
  /// @param[in] mem virtual address associated with the handle
  /// @param[in] offset memory offset in bytes
  /// @param[in] size memory size in bytes
  /// @param[out] perms new permissions
  /// @param[in] node_id driver node id of the target GPU
  virtual hsa_status_t Map(const core::DriverMemoryHandle& handle, void *mem,
                           size_t offset, size_t size,
                           hsa_access_permission_t perms, uint32_t node_id) = 0;

  /// @brief Unmaps the memory associated with the handle.
  ///
  /// @param[in] handle handle to the memory object
  /// @param[in] mem virtual address associated with the handle
  /// @param[in] offset memory offset in bytes
  /// @param[in] size memory size in bytes
  /// @param[in] node_id driver node id of the target GPU
  virtual hsa_status_t Unmap(const core::DriverMemoryHandle& handle, void *mem,
                             size_t offset, size_t size, uint32_t node_id) = 0;

  /// @brief Places a CPU view of the handle on a range the caller has reserved.
  ///
  /// Defaults to mapping the driver's device file at the handle's mmap offset. Drivers that
  /// cannot map at a caller-chosen address override this.
  ///
  /// @param[in] handle handle to the memory object
  /// @param[in] node_id driver node id of the agent owning the allocation
  /// @param[in] va reserved address to place the mapping on
  /// @param[in] offset memory offset in bytes
  /// @param[in] size memory size in bytes
  /// @param[in] perms permissions to map with
  /// @retval HSA_STATUS_ERROR_INVALID_ALLOCATION no CPU view of this handle is deliverable
  virtual hsa_status_t MapHostMemory(const core::DriverMemoryHandle& handle, uint32_t node_id,
                                     void* va, size_t offset, size_t size,
                                     hsa_access_permission_t perms);

  /// @brief Changes the permissions of a CPU view created by @ref MapHostMemory.
  ///
  /// @param[in] handle handle to the memory object
  /// @param[in] va address the mapping was placed on
  /// @param[in] size memory size in bytes
  /// @param[in] perms new permissions
  /// @param[out] view_retained optional; cleared when dropping to NONE tore the view down, so
  ///             the caller must not ask for it to be unmapped later
  virtual hsa_status_t ProtectHostMemory(const core::DriverMemoryHandle& handle, void* va,
                                         size_t size, hsa_access_permission_t perms,
                                         bool* view_retained = nullptr);

  /// @brief Tears down a CPU view created by @ref MapHostMemory, leaving va a bare reservation.
  ///
  /// @param[in] handle handle to the memory object
  /// @param[in] va address the mapping was placed on
  /// @param[in] size memory size in bytes
  virtual hsa_status_t UnmapHostMemory(const core::DriverMemoryHandle& handle, void* va,
                                       size_t size);

  /// @brief Whether a CPU grant requires the allocation to have been created CPU-mappable, so
  /// that the runtime must rebuild a device-local one before it can grant the access.
  virtual bool HostGrantRequiresHostAccessibleAlloc() const { return false; }

  /// @brief Whether CPU views come from the runtime mapping a device file at an mmap offset,
  /// rather than the driver placing them itself. Gates mmap offset recovery and parked mappings.
  virtual bool MapsHostMemoryViaDeviceFile() const { return true; }

  /// @brief Maps the virtual address to the physical address and creates a handle to share this
  /// mapping.
  ///
  /// @note The handle must be destroyed with @ref DestroyMemoryHandle.
  ///
  /// @param[in,out] handle on input, the allocation handle from @ref AllocateMemory whose native id
  /// and size identify the memory to share; on success, transformed in place into the shareable
  /// memory handle (which must be destroyed with @ref DestroyMemoryHandle). Left unchanged on
  /// failure.
  /// @param[in] agent agent associated with the allocation
  /// @param[out] offset memory offset in bytes
  virtual hsa_status_t CreateShareableHandle(DriverMemoryHandle* handle, const core::Agent& agent,
                                             uint64_t* offset) = 0;

  /// @brief Destroys the handle created during @ref CreateShareableHandle.
  ///
  /// @param[in] handle handle of the object to destroy
  virtual hsa_status_t DestroyMemoryHandle(core::DriverMemoryHandle* handle) = 0;

  /// @brief Acquire a streaming performance monitor on an agent.
  /// @param[in] preferred_node_id Node ID of the preferred agent.
  virtual hsa_status_t SPMAcquire(uint32_t preferred_node_id) const = 0;
  /// @brief Release a streaming performance monitor on an agent.
  /// @param[in] preferred_node_id Node ID of the preferred agent.
  virtual hsa_status_t SPMRelease(uint32_t preferred_node_id) const = 0;
  /// @brief Setup the destination user-mode buffer for streaming performance monitor data.
  /// @param[in] preferred_node_id Node ID of the preferred agent.
  /// @param[in] size_bytes Size of the destination buffer in bytes.
  /// @param[in, out] timeout Timeout in milliseconds.
  /// @param[out] size_copied Size of data copied in bytes.
  /// @param[in] dest_mem_addr Destination address for streaming performance data. Set to NULL to
  /// stop copy on previous buffer.
  /// @param[out] is_spm_data_loss Data was lost if true.
  virtual hsa_status_t SPMSetDestBuffer(uint32_t preferred_node_id, uint32_t size_bytes,
                                        uint32_t* timeout, uint32_t* size_copied,
                                        void* dest_mem_addr, bool* is_spm_data_loss) const = 0;
  /// @brief Open anonymous file descriptor to enable events and read SMI events.
  /// @param[in] node_id Node ID to receive the SMI event from.
  /// @param[out] fd Anonymous file descriptor.
  /// @retval HSA_STATUS_ERROR_INVALID_AGENT if the agent's driver doesn't support
  /// SMI events.
  virtual hsa_status_t OpenSMI(uint32_t node_id, int* fd) const {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  /// @brief Imports an OS-native external semaphore handle (e.g. a
  /// Vulkan-exported NT handle on Windows) into the kernel-mode driver
  /// and returns an opaque hsa_amd_external_semaphore_t whose lifecycle
  /// the runtime owns.
  /// @param[in] node_id Node ID of the agent that will use the semaphore.
  /// @param[in] nt_handle OS-native handle (NT handle for Win32 types).
  /// @param[in] type Handle type from the public hsa_amd extension.
  /// @param[out] out_sem On success, the imported semaphore.
  /// @retval HSA_STATUS_ERROR_INVALID_AGENT if the agent's driver does
  /// not support external semaphore import.
  virtual hsa_status_t ImportExternalSemaphore(uint32_t node_id, void* nt_handle,
                                               hsa_amd_external_semaphore_handle_type_t type,
                                               hsa_amd_external_semaphore_t* out_sem) const {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  /// @brief Releases an external semaphore handle previously returned by
  /// @ref ImportExternalSemaphore.
  /// @param[in] sem Semaphore to release.
  /// @retval HSA_STATUS_ERROR_INVALID_AGENT if the driver does not support
  /// external semaphores.
  virtual hsa_status_t DestroyExternalSemaphore(hsa_amd_external_semaphore_t sem) const {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  /// @brief Submits a GPU-side signal of an imported external semaphore on
  /// the given KMD queue.
  /// @param[in] queue_id KMD queue id (HSA_QUEUEID) the signal is appended to.
  /// @param[in] sem Semaphore from @ref ImportExternalSemaphore.
  /// @param[in] value Payload for timeline semaphores (ignored for binary).
  /// @retval HSA_STATUS_ERROR_NOT_SUPPORTED if the driver does not support
  /// external semaphores.
  virtual hsa_status_t SignalExternalSemaphore(uint64_t queue_id,
                                               hsa_amd_external_semaphore_t sem,
                                               uint64_t value) const {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
  }

  /// @brief Submits a GPU-side wait on an imported external semaphore on the
  /// given KMD queue.
  /// @param[in] queue_id KMD queue id (HSA_QUEUEID) the wait is appended to.
  /// @param[in] sem Semaphore from @ref ImportExternalSemaphore.
  /// @param[in] value Payload for timeline semaphores (ignored for binary).
  /// @retval HSA_STATUS_ERROR_NOT_SUPPORTED if the driver does not support
  /// external semaphores.
  virtual hsa_status_t WaitExternalSemaphore(uint64_t queue_id,
                                             hsa_amd_external_semaphore_t sem,
                                             uint64_t value) const {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
  }

  /// @brief Sets trap handler and trap buffer to be used for all queues associated
  /// with the specified NodeId within this process context
  /// @param[in] node_id Node ID of the agent
  /// @param[in] base Trap handler base address
  /// @param[in] base_size Trap handler base size
  /// @param[in] buffer_base Trap buffer base address
  /// @param[in] buffer_base_size Trap buffer size
  /// @return HSA_STATUS_SUCCESS if the driver successfully sets the trap handler.
  virtual hsa_status_t SetTrapHandler(uint32_t node_id, const void* base, uint64_t base_size,
                                      const void* buffer_base, uint64_t buffer_base_size) const = 0;

  /// @brief Forward the RAS-poison SIGBUS delay to the kernel driver for a node.
  /// @param[in] node_id  Node ID of the agent.
  /// @param[in] delay_ms Delay in ms (UINT32_MAX disables the opt-in).
  /// @return HSA_STATUS_SUCCESS, or HSA_STATUS_ERROR if the kernel/driver does
  ///         not support the opt-in (callers may treat as non-fatal).
  virtual hsa_status_t SetSigbusDelay(uint32_t /*node_id*/, uint32_t /*delay_ms*/) const {
    return HSA_STATUS_ERROR;
  }

  /// @brief Gets the device handle for a specific node.
  /// @param node_id Node ID of the agent
  /// @param device_handle Device handle
  /// @return HSA_STATUS_SUCCESS if the driver successfully returns the device
  virtual hsa_status_t GetDeviceHandle(uint32_t node_id, void** device_handle) const = 0;

  /// @brief Gets the device file descriptor for a specific node.
  /// @param[in] node_id Node ID of the agent
  /// @param[out] fd
  /// @return HSA_STATUS_SUCCESS if the driver successfully returns the file descriptor
  virtual hsa_status_t GetDeviceFd(uint32_t node_id, int *fd) const = 0;

  /// @brief Gets clock counters for particular Node
  /// @param[in] node_id Node ID of the agent
  /// @param[out] clock_counter Clock counter
  /// @return HSA_STATUS_SUCCESS if the driver successfully returns the clock
  virtual hsa_status_t GetClockCounters(uint32_t node_id,
                                        HsaClockCounters* clock_counter) const = 0;

  /// @brief Gets the offset between the clock that stamps AQL/SDMA packets and the
  /// GPUClockCounter returned by GetClockCounters, inferred from a packet tick that
  /// predates the calibration taken at agent creation.
  /// @param[in] node_id Node ID of the agent
  /// @param[in] raw_tick Raw packet timestamp, earlier than @p t0.GPUClockCounter
  /// @param[in] t0 Clock counters sampled at agent creation
  /// @param[in,out] t1 Most recent clock counters; the driver may refresh them
  /// @param[out] offset GPU ticks to subtract from raw packet timestamps; 0 when the
  ///             clocks share an epoch or no offset can be established
  /// @return HSA_STATUS_SUCCESS
  virtual hsa_status_t GetTimestampEpochOffset(uint32_t /*node_id*/, uint64_t /*raw_tick*/,
                                               const HsaClockCounters& /*t0*/,
                                               HsaClockCounters* /*t1*/,
                                               int64_t* offset) const {
    *offset = 0;
    return HSA_STATUS_SUCCESS;
  }

  /// @brief Get the tile configuration for a specific node.
  ///
  /// @param[in] node_id Node ID of the agent
  /// @param[out] config Pointer to tile configuration
  /// @return HSA_STATUS_SUCCESS if the driver successfully returns the tile configuration.
  virtual hsa_status_t GetTileConfig(uint32_t node_id, HsaGpuTileConfig* config) const = 0;

  /// @brief Check if the HSA KMT Model is enabled
  /// @param[out] enable True if the model is enabled, false otherwise
  virtual hsa_status_t IsModelEnabled(bool* enable) const = 0;

  /// @brief Gets the wallclock frequency for a specific node.
  /// @param[in] node_id Node ID of the agent
  /// @param[out] frequency Pointer to the wallclock frequency
  /// @return HSA_STATUS_SUCCESS if the wallclock frequency was successfully retrieved, or an error
  /// code.
  virtual hsa_status_t GetWallclockFrequency(uint32_t node_id, uint64_t* frequency) const = 0;

  /// @brief Allocates scratch memory for the agent.
  /// @param[in] node_id Node ID of the agent
  /// @param[in] size Size of the scratch memory
  /// @param[out] mem Pointer to the scratch memory
  /// @return HSA_STATUS_SUCCESS if scratch memory allocated successfully.
  virtual hsa_status_t AllocateScratchMemory(uint32_t node_id, uint64_t size, void** mem) const = 0;

  /// @brief Inquires memory available for allocation as a memory buffer
  /// @param[in] node_id Node ID of the agent
  /// @param[out] available_size Available memory size in bytes
  /// @return HSA_STATUS_SUCCESS if the driver successfully returns the available memory size.
  virtual hsa_status_t AvailableMemory(uint32_t node_id, uint64_t* available_size) const = 0;

  /// @brief Register memory to GPU
  /// @param[in] ptr Address of memory to be registered
  /// @param[in] size Size of memory
  /// @param[in] mem_flags Flags of memory registering
  /// @return HSA_STATUS_SUCCESS if memory registered successfully.
  virtual hsa_status_t RegisterMemory(void* ptr, uint64_t size, HsaMemFlags mem_flags) const = 0;

  /// @brief Unregisters with a memory
  /// @param[in] ptr Pointer of memory
  /// @return HSA_STATUS_SUCCESS if deregister memory successfully.
  virtual hsa_status_t DeregisterMemory(void* ptr) const = 0;

  /// @brief Make the memory is resident and can be accessed by GPU
  /// @param[in] mem address of memory to be made resident
  /// @param[in] size size of memory
  /// @param[out] alternate_va alternate virtual address
  /// @param[in] mem_flags memory flags can be null
  /// @param[in] num_nodes number of nodes to be used can be 0 if not used
  /// @param[in] nodes nodes to be used can be null
  /// @return HSA_STATUS_SUCCESS if the driver successfully makes the memory
  virtual hsa_status_t MakeMemoryResident(const void* mem, size_t size, uint64_t* alternate_va,
                                          const HsaMemFlags* mem_flags = nullptr,
                                          uint32_t num_nodes = 0,
                                          const uint32_t* nodes = nullptr) const = 0;

  /// @brief Releases the residency of the memory
  /// @param[in] mem address of memory to be made unresident
  /// @return HSA_STATUS_SUCCESS if the driver successfully releases the residency
  virtual hsa_status_t MakeMemoryUnresident(const void* mem) const = 0;

  /// @brief Gets the queue save area information for a specific queue.
  /// @param[in]  queue_id Queue ID of the queue
  /// @param[out] address Address of the queue save area
  /// @param[out] size Size of the used queue save area in bytes
  /// @return HSA_STATUS_SUCCESS if the driver successfully returns the queue save area information
  virtual hsa_status_t GetQueueSaveAreaInfo(HSA_QUEUEID queue_id, void** address, size_t* size) const = 0;

  /// @brief Sets the persisting GL2 cache size for a GPU node.
  /// @param[in] node_id Node ID of the agent.
  /// @param[in] cache_size The requested cache size in bytes.
  /// @return HSA_STATUS_SUCCESS if the driver successfully sets the persisting cache size.
  virtual hsa_status_t SetPersistingCacheSize(uint32_t node_id, uint64_t cache_size) = 0;

  /// @brief Checks if the accelerator is ready to be used.
  /// @param[in] agent Agent to check the readiness of.
  /// @param[out] ready True if the accelerator is ready, false otherwise.
  /// @return HSA_STATUS_SUCCESS if the driver successfully checks the accelerator readiness.
  virtual hsa_status_t CheckAcceleratorReadiness(core::Agent& agent, bool* ready) const = 0;

  /// Unique identifier for supported kernel-mode drivers.
  const DriverType kernel_driver_type_;

protected:
 HsaVersionInfo version_{std::numeric_limits<uint32_t>::max(),
                         std::numeric_limits<uint32_t>::max()};

 const std::string devnode_name_;
 int fd_ = -1;
};

} // namespace core
} // namespace rocr

#endif // header guard
