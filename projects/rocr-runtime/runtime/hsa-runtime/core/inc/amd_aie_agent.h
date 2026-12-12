////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2022-2026, Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef HSA_RUNTIME_CORE_INC_AMD_AIE_AGENT_H_
#define HSA_RUNTIME_CORE_INC_AMD_AIE_AGENT_H_

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string_view>

#include "core/inc/agent.h"

namespace rocr {
namespace AMD {

/// @brief Class to represent an AIE device.
class AieAgent : public core::Agent {
public:
 /// @brief AIE agent constructor.
 /// @param [in] node Node id.
 /// @param [in] node_props Node properties.
 AieAgent(uint32_t node, const HsaNodeProperties& node_props);

 ~AieAgent();

 hsa_status_t VisitRegion(bool include_peer,
                          hsa_status_t (*callback)(hsa_region_t region, void* data),
                          void* data) const override;

 hsa_status_t IterateRegion(hsa_status_t (*callback)(hsa_region_t region, void* data),
                            void* data) const override;

 hsa_status_t IterateCache(hsa_status_t (*callback)(hsa_cache_t cache, void* data),
                           void* value) const override;

 hsa_status_t IterateSupportedIsas(hsa_status_t (*callback)(hsa_isa_t isa, void* data),
                                   void* data) const override;

 hsa_status_t GetInfo(hsa_agent_info_t attribute, void* value) const override;

 core::Agent* GetNearestCpuAgent() const override;

 void InitDerivedCuid() override;

 hsa_status_t QueueCreate(size_t size, hsa_queue_type32_t queue_type, uint64_t flags,
                          core::HsaEventCallback event_callback, void* data,
                          uint32_t private_segment_size, uint32_t group_segment_size,
                          bool metadata_queue,
                          core::Queue** queue) override;

 const std::vector<const core::Isa*>& supported_isas() const override { return supported_isas_; }

 const std::vector<std::shared_ptr<const core::MemoryRegion>>& regions() const override { return regions_; }

 /// @brief Getter for the AIE system allocator.
 const std::function<void*(size_t size, size_t align, core::MemoryRegion::AllocateFlags flags)>&
 system_allocator() const {
   return system_allocator_;
 }

 /// @brief Getter for the AIE system deallocator.
 const std::function<void(void*)>& system_deallocator() const { return system_deallocator_; }

 /// @brief Getter for the AIE node properties.
 ///
 /// NumArrays, NumCUPerArray and NumNeuralCores are zero in these until @ref GetGeometry has
 /// succeeded; use @ref GetGeometry for them.
 const HsaNodeProperties& properties() const { return node_props_; }

 /// @brief Architecture name accepted in AIE hsaco section names.
 std::string_view arch_name() const { return arch_name_; }

 /// @brief Reports the array geometry of this agent.
 ///
 /// The first call queries the device, which resumes it if it is suspended and can take over
 /// 100 ms; later calls return the values it recorded. That first call also asks the driver for
 /// its version, which checks that the driver answers and records the version for
 /// Driver::Version(). A query that fails is reported to the caller and made again by the next
 /// call.
 ///
 /// @param[out] num_cols number of array columns a hardware context on this agent can be given;
 /// may be null
 /// @param[out] num_core_rows number of core tiles in each column; may be null
 [[nodiscard]] hsa_status_t GetGeometry(uint32_t* num_cols, uint32_t* num_core_rows);

 /// @brief Epoch incremented when a code object with PdiInsts PDIs is destroyed.
 /// Queues clear their PDI caches when this changes, because freed BO handles may be reused.
 uint64_t PdiReleaseEpoch() const { return pdi_release_epoch_.load(std::memory_order_seq_cst); }

 /// @brief Advance the PDI release epoch before freeing the code object's BOs.
 void ReleasePdis() { pdi_release_epoch_.fetch_add(1, std::memory_order_seq_cst); }

private:
  /// @brief Query the driver to get the region list owned by this agent.
  void InitRegionList();

  /// @brief Setup the memory allocators used by this agent.
  void InitAllocators();

  std::vector<std::shared_ptr<const core::MemoryRegion>> regions_;
  std::function<void *(size_t size, size_t align,
                       core::MemoryRegion::AllocateFlags flags)>
      system_allocator_;

  std::function<void(void*)> system_deallocator_;

  const hsa_profile_t profile_ = HSA_PROFILE_BASE;
  /// @brief Queue-size limits: 0x40 for aie2/aie2p KMQ chain limits, kUmqMaxCmds for the aie4 UMQ
  /// ring-slot cap enforced by CERT (see amd_xdna_driver.h).
  uint32_t min_aql_size_ = 0x40;
  uint32_t max_aql_size_ = 0x40;
  const uint32_t max_queues_ = 1;

  /// @brief Node properties. NumArrays, NumCUPerArray and NumNeuralCores are zero until
  /// GetGeometry() has succeeded, which sets them under @ref geometry_lock_.
  HsaNodeProperties node_props_;
  /// @brief Guards the geometry fields of @ref node_props_ and @ref geometry_known_.
  std::mutex geometry_lock_;
  /// @brief Whether the geometry has been queried successfully.
  bool geometry_known_ = false;
  /// @brief Whether a failed geometry query has been reported, so that it is reported once.
  bool geometry_failure_reported_ = false;
  /// @brief node_props_.AMDName for use as the agent's hsaco arch name.
  std::string_view arch_name_;
  /// @brief Number of code objects destroyed on this agent.
  std::atomic<uint64_t> pdi_release_epoch_{0};
};

} // namespace AMD
} // namespace rocr

#endif // header guard
