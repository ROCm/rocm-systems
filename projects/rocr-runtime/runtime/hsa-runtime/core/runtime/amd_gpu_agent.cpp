////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2025, Advanced Micro Devices, Inc. All rights reserved.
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

#include "core/inc/amd_gpu_agent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <climits>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <memory>
#include <utility>
#include <iomanip>
#include <cmath>

#include "core/inc/amd_aql_queue.h"
#include "core/inc/amd_blit_kernel.h"
#include "core/inc/amd_blit_sdma.h"
#include "core/inc/amd_gpu_pm4.h"
#include "core/inc/sdma_registers.h"
#include "core/inc/amd_memory_region.h"
#include "core/inc/default_signal.h"
#include "core/inc/interrupt_signal.h"
#include "core/inc/isa.h"
#include "core/inc/runtime.h"
#include "core/util/os.h"
#include "core/util/atomic_helpers.h"
#include "inc/hsa_ext_image.h"
#include "inc/hsa_ven_amd_aqlprofile.h"
#include "inc/hsa_ven_amd_pc_sampling.h"

#include "core/inc/amd_trap_handler_v1.h"
#include "core/inc/hsa_api_trace_int.h"
// Generated header
#include "amd_trap_handler_v2.h"
#include "amd_blit_shaders_v2.h"

#if defined(__linux__)
// libdrm headers
#include <xf86drm.h>
#include <amdgpu.h>
#endif

#ifdef HSA_ENABLE_AMDCUID_SUPPORT
#include "amd_cuid.h"
#endif

// Size of scratch (private) segment pre-allocated per thread, in bytes.
#define DEFAULT_SCRATCH_BYTES_PER_THREAD 2048
#define MAX_WAVE_SCRATCH 8387584  // See COMPUTE_TMPRING_SIZE.WAVESIZE
#define MAX_WAVE_SCRATCH_GFX12 67106816 // 2MB stack size per wave
#define MAX_NUM_DOORBELLS 0x400

namespace rocr {

namespace AMD {
const uint64_t CP_DMA_DATA_TRANSFER_CNT_MAX = (1 << 26) - 1;

GpuAgent::GpuAgent(HSAuint32 node, const HsaNodeProperties& node_props, bool xnack_mode,
                   uint32_t index, core::DriverType driver_type)
    : GpuAgentInt(node, driver_type),
      properties_(node_props),
      current_coherency_type_(HSA_AMD_COHERENCY_TYPE_COHERENT),
      scratch_used_large_(0),
      queues_(),
      queue_pool_(this),
      trap_code_buf_(NULL),
      trap_code_buf_size_(0),
      doorbell_queue_map_(NULL),
      memory_bus_width_(0),
      memory_max_frequency_(0),
      enum_index_(index),
      ape1_base_(0),
      sdma_blit_used_mask_(0),
      scratch_limit_async_threshold_(0),
      scratch_cache_(
          [this](void* base, size_t size, bool large) { ReleaseScratch(base, size, large); }),
      trap_handler_tma_region_(NULL),
      rec_sdma_eng_override_(false),
      sdma_native_(node_props.NativeSDMASupported),
      pcs_hosttrap_data_(),
      pcs_stochastic_data_(),
      xgmi_cpu_gpu_(false),
      large_bar_enabled_(false),
      extended_aql_dispatch_supported_(false),
      workgroup_clusters_supported_(false),
      kern_cluster_max_dim_({ INT32_MAX, UINT16_MAX, UINT16_MAX }),
      cluster_max_dim_({ 1, 1, 1 }),
      persisting_l2_cache_size_(0) {
  const bool is_apu_node = (properties_.NumCPUCores > 0);
  profile_ = (is_apu_node) ? HSA_PROFILE_FULL : HSA_PROFILE_BASE;

  // Only DoorbellType 2 (HSA_CAP_DOORBELL_TYPE_2_0) is supported by the HSA runtime.
  // Doorbell types are assigned by the kernel in kfd_topology.c based on ASIC generation:
  //   0 = PRE_1_0: Kaveri, Hawaii, Tonga
  //   1 = 1_0:     Carrizo, Fiji, Polaris10, Polaris11, Polaris12, Vegam
  //   2 = 2_0:     Vega and newer (GCN 5.0+, GC IP >= 9.0.1)
  //   3 =          Reserved for future use
  //
  // NOTE: DoorbellType is currently a 2-bit field (bits 12-13 of capability).
  // As AMD adds new GPU generations, this field may be widened or new values
  // added. When that happens, update this switch to accept the new type(s).
  // The default case ensures unrecognized future types are skipped gracefully
  // rather than aborting HSA initialization for all devices in the system.
  switch (node_props.Capability.ui32.DoorbellType) {
    case 2: // HSA_CAP_DOORBELL_TYPE_2_0 — supported
      break;
    case 0: // HSA_CAP_DOORBELL_TYPE_PRE_1_0 — deprecated (Kaveri, Hawaii, Tonga)
    case 1: // HSA_CAP_DOORBELL_TYPE_1_0 — deprecated (Fiji, Polaris, Vegam)
    default: {
      // Fall through to default for any unrecognized future doorbell types.
      // This prevents a single unsupported/new GPU from killing initialization
      // for all devices. DiscoverGpu will catch this and skip the device.
      std::ostringstream msg;
      msg << "Agent creation failed.\nThe GPU node uses unsupported doorbell type "
          << node_props.Capability.ui32.DoorbellType
          << " (only type 2 is currently supported).\n";
      const std::string msg_str = msg.str();
      throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ISA, msg_str.c_str());
    }
  }

  hsa_status_t err = driver().GetClockCounters(node_id(), &t0_);
  t1_ = t0_;
  historical_clock_ratio_ = 0.0;
  gpu_clock_offset_ = 0;
  assert(err == HSA_STATUS_SUCCESS && "hsaGetClockCounters error");

  num_h2d_d2h_engines_ = properties_.NumSdmaEngines > 2 ? 2 : properties_.NumSdmaEngines;
  num_p2p_engines_ =  properties_.NumSdmaXgmiEngines ? properties_.NumSdmaXgmiEngines
                      : (properties_.NumSdmaEngines > 2 ? properties_.NumSdmaEngines - 2 : 0);

  const core::Isa *isa_base;

  if (node_props.OverrideEngineId.Value != 0) {
     isa_base = core::IsaRegistry::GetIsa(
         core::Isa::Version(node_props.OverrideEngineId.ui32.Major,
                            node_props.OverrideEngineId.ui32.Minor,
                            node_props.OverrideEngineId.ui32.Stepping));
  } else {
     isa_base = core::IsaRegistry::GetIsa(
         core::Isa::Version(node_props.EngineId.ui32.Major,
                            node_props.EngineId.ui32.Minor,
                            node_props.EngineId.ui32.Stepping));
  }

  if (!isa_base) {
    throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ISA, "Agent creation failed.\nThe GPU node has an unrecognized id.\n");
  }

  rocr::core::IsaFeature sramecc = rocr::core::IsaFeature::Unsupported;
  if (isa_base->IsSrameccSupported()) {
    switch (core::Runtime::runtime_singleton_->flag().sramecc_enable()) {
      case Flag::SRAMECC_DISABLED:
        sramecc = core::IsaFeature::Disabled;
        break;
      case Flag::SRAMECC_ENABLED:
        sramecc = core::IsaFeature::Enabled;
        break;
      case Flag::SRAMECC_DEFAULT:
        sramecc = node_props.Capability.ui32.SRAM_EDCSupport == 1 ? core::IsaFeature::Enabled
                                                                  : core::IsaFeature::Disabled;
        break;
    }
  }

  rocr::core::IsaFeature xnack = rocr::core::IsaFeature::Unsupported;
  if (isa_base->IsXnackSupported()) {
    // TODO: This needs to be obtained form KFD once HMM implemented.
    xnack = xnack_mode ? core::IsaFeature::Enabled
                      : core::IsaFeature::Disabled;
  }

  const core::Isa* isa;
  if (node_props.OverrideEngineId.Value != 0) {
    isa = core::IsaRegistry::GetIsa(
          core::Isa::Version(node_props.OverrideEngineId.ui32.Major, node_props.OverrideEngineId.ui32.Minor,
                             node_props.OverrideEngineId.ui32.Stepping), sramecc, xnack);
  } else {
  // Set instruction set architecture via node property, only on GPU device.
    isa = core::IsaRegistry::GetIsa(
          core::Isa::Version(node_props.EngineId.ui32.Major, node_props.EngineId.ui32.Minor,
                             node_props.EngineId.ui32.Stepping), sramecc, xnack);
  }

  if (isa == nullptr) {
    assert(false && "ISA registry inconsistency.");
    throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ISA,
                              "ISA registry inconsistency: could not find ISA for GPU.");
  }

  // A0 silicon requires the "strict" ISA variant. Re-point A0 devices to the
  // strict variant by name so the reported ISA and code-object
  // selection target the A0-safe ISA. Later steppings keep the base target.
  if (properties_.Capability.ui32.ASICRevision == 0 &&
      !core::Runtime::runtime_singleton_->flag().disable_gfx12_strict()) {
    const std::string strict_name =
        "amdgcn-amd-amdhsa--" + isa->GetProcessorName() + "-strict";
    const core::Isa* strict_isa = core::IsaRegistry::GetIsa(strict_name);
    // gfx1250 (12.5.0) A0 must have a registered strict variant.
    // Later 12.5 steppings (e.g. gfx1251) have no -strict target.
    if (isa->GetMajorVersion() == 12 && isa->GetMinorVersion() == 5 &&
        isa->GetStepping() == 0)
      assert(strict_isa != nullptr && "A0 strict ISA variant is not registered.");
    if (strict_isa != nullptr) isa = strict_isa;
  }

  supported_isas_.push_back(isa);
  if (!supported_isas_[0]->GetIsaGeneric().empty()) {
    supported_isas_.push_back(core::IsaRegistry::GetIsa(supported_isas_[0]->GetIsaGeneric()));
  }

  if (supported_isas_[0]->GetMajorVersion() == 12 && supported_isas_[0]->GetMinorVersion() >= 5) {
    extended_aql_dispatch_supported_ = true;
    workgroup_clusters_supported_ = true;
  }

  if (workgroup_clusters_supported_) {
    // A cluster places each workgroup on its own CU and must fit in one shader
    // engine. NumShaderBanks counts the shader engines on the whole agent,
    // including every XCC, so it is not divided by NumXcc again. Harvesting is
    // within one shader engine (8/8 or 9/7), so every engine has the same
    // active CU count. NumArrays * NumCUPerArray is the pre-harvest CU count
    // of one shader engine and overstates that count.
    uint64_t num_cu_per_se = 0;
    if (properties_.NumShaderBanks != 0 && properties_.NumSIMDPerCU != 0) {
      const uint64_t num_cus =
          static_cast<uint64_t>(properties_.NumFComputeCores) / properties_.NumSIMDPerCU;
      num_cu_per_se = num_cus / properties_.NumShaderBanks;
    }
    // Topology that cannot describe a cluster leaves the max size at {1, 1, 1}.
    if (num_cu_per_se == 0)
      workgroup_clusters_supported_ = false;
    else
      cluster_max_dim_ = { num_cu_per_se, num_cu_per_se, num_cu_per_se };
  }

  max_wave_scratch_ = (supported_isas_[0]->GetMajorVersion() >= 12) ? MAX_WAVE_SCRATCH_GFX12 : MAX_WAVE_SCRATCH;

  current_coherency_type((profile_ == HSA_PROFILE_FULL)
                             ? HSA_AMD_COHERENCY_TYPE_COHERENT
                             : HSA_AMD_COHERENCY_TYPE_NONCOHERENT);

  max_queues_ = core::Runtime::runtime_singleton_->flag().max_queues();
#if !defined(HSA_LARGE_MODEL) || !defined(__linux__)
  if (max_queues_ == 0) {
    max_queues_ = 10;
  }
  max_queues_ = std::min(10U, max_queues_);
#else
  if (max_queues_ == 0) {
    max_queues_ = 128;
  }
  max_queues_ = std::min(128U, max_queues_);
#endif

  // Initialize libdrm device handle
  InitLibDrm();

  // Store CUID for this agent
  InitDerivedCuid();

  bool model_enabled;
  err = driver().IsModelEnabled(&model_enabled);
  assert(err == HSA_STATUS_SUCCESS && "IsModelEnabled failed");
  if (model_enabled) {
    wallclock_frequency_ = 0;
  } else {
    // Prefer cached node properties when available (in KHz)
    if (properties_.WallClockKHz != 0) {
      wallclock_frequency_ = uint64_t(properties_.WallClockKHz) * 1000ull;
    } else {
      // Fallback to driver query if properties do not provide it
      err = driver().GetWallclockFrequency(node_id(), &wallclock_frequency_);
      if (err != HSA_STATUS_SUCCESS) {
        throw AMD::hsa_exception(err, "Agent creation failed.\nGetWallclockFrequency error.\n");
      }
    }
  }

  // Nearest CPU, not the first: with several CPU nodes the first may reach this GPU only over
  // the fabric. The xGMI host check reads the link from the GPU side: the thunk keeps at most
  // one link per remote node, so the CPU node can report a fabric link to this GPU while the GPU
  // reports its xGMI link to the CPU.
  const core::Agent* nearest_cpu = GetNearestCpuAgent();
  const auto host_link =
      core::Runtime::runtime_singleton_->GetLinkInfo(node_id(), nearest_cpu->node_id());
  xgmi_cpu_gpu_ = (host_link.info.link_type == HSA_AMD_LINK_INFO_TYPE_XGMI);
  const auto link_info =
      core::Runtime::runtime_singleton_->GetLinkInfo(nearest_cpu->node_id(), node_id());

  // With HSA_DEVICE_MEM_NO_HOST_ACCESS the CPU cannot access device memory, so treat the
  // device as small-BAR.
  if (link_info.num_hop >= 1 && !properties_.Integrated &&
      !core::Runtime::runtime_singleton_->flag().device_mem_no_host_access()) {
    large_bar_enabled_ = true;
  }

  // Populate region list.
  InitRegionList();

  // Populate cache list.
  InitCacheList();

  // Initialize thresholds for async-scratch handling
  InitAsyncScratchThresholds();
}

GpuAgent::~GpuAgent() {
  for (auto& blit : blits_) blit.reset();

  regions_.clear();
}

namespace {

  // Precompiled shader implementation, selected by name and agent ISA.
  struct ASICShader {
    const void* code;
    size_t size;
    int num_sgprs;
    int num_vgprs;
  };

  struct CompiledShader {
    ASICShader compute_9;
    ASICShader compute_90a;
    ASICShader compute_942;
    ASICShader compute_1010;
    ASICShader compute_10;
    ASICShader compute_11;
    ASICShader compute_12;
    ASICShader compute_1250;
    // Blob for gfx1250 revision 0 when it differs from compute_1250; zeroed otherwise.
    ASICShader compute_1250_rev0;
    ASICShader compute_13;
  };

  const std::map<std::string, CompiledShader> compiled_shaders = {
      {"TrapHandler",
       {
           {kCodeTrapHandler9, sizeof(kCodeTrapHandler9), 2, 4},            // gfx9
           {kCodeTrapHandler90a, sizeof(kCodeTrapHandler90a), 2, 4},        // gfx90a
           {NULL, 0, 0, 0},                                                 // gfx942
           {kCodeTrapHandler1010, sizeof(kCodeTrapHandler1010), 2, 4},      // gfx1010
           {kCodeTrapHandler10, sizeof(kCodeTrapHandler10), 2, 4},          // gfx10
           {NULL, 0, 0, 0},                                                 // gfx11
           // GFX12_TODO: Using one for GFX10 for now.
           //             If NULL is used (like GFX11), get an assert.
           {kCodeTrapHandler10, sizeof(kCodeTrapHandler10), 2, 4},          // gfx12
           {NULL, 0, 0, 0},                                                 // gfx1250
           {NULL, 0, 0, 0},                                                 // gfx1250_rev0
           {NULL, 0, 0, 0},                                                 // gfx13
       }},
      {"TrapHandlerKfdExceptions",
       {
           {kCodeTrapHandlerV2_9, sizeof(kCodeTrapHandlerV2_9), 2, 4},      // gfx9
           {kCodeTrapHandlerV2_9, sizeof(kCodeTrapHandlerV2_9), 2, 4},      // gfx90a
           {kCodeTrapHandlerV2_942, sizeof(kCodeTrapHandlerV2_942), 2, 4},  // gfx942
           {kCodeTrapHandlerV2_1010, sizeof(kCodeTrapHandlerV2_1010), 2, 4},// gfx1010
           {kCodeTrapHandlerV2_10, sizeof(kCodeTrapHandlerV2_10), 2, 4},    // gfx10
           {kCodeTrapHandlerV2_11, sizeof(kCodeTrapHandlerV2_11), 2, 4},    // gfx11
           {kCodeTrapHandlerV2_12, sizeof(kCodeTrapHandlerV2_12), 2, 4},    // gfx12
           {kCodeTrapHandlerV2_1250, sizeof(kCodeTrapHandlerV2_1250), 2, 4},  // gfx1250 rev 1+
           {kCodeTrapHandlerV2_1250_rev0, sizeof(kCodeTrapHandlerV2_1250_rev0), 2, 4},  // gfx1250 rev 0
           {kCodeTrapHandlerV2_13, sizeof(kCodeTrapHandlerV2_13), 2, 4},    // gfx13
       }},
      {"CopyAligned",
       {
           {kCodeCopyAligned9, sizeof(kCodeCopyAligned9), 32, 12},          // gfx9
           {kCodeCopyAligned9, sizeof(kCodeCopyAligned9), 32, 12},          // gfx90a
           {kCodeCopyAligned9, sizeof(kCodeCopyAligned9), 32, 12},          // gfx942
           {kCodeCopyAligned10, sizeof(kCodeCopyAligned10), 32, 12},        // gfx1010
           {kCodeCopyAligned10, sizeof(kCodeCopyAligned10), 32, 12},        // gfx10
           {kCodeCopyAligned11, sizeof(kCodeCopyAligned11), 32, 12},        // gfx11
           {kCodeCopyAligned12, sizeof(kCodeCopyAligned12), 32, 12},        // gfx12
           {kCodeCopyAligned1250, sizeof(kCodeCopyAligned1250), 32, 12},    // gfx1250
           {NULL, 0, 0, 0},                                                 // gfx1250_rev0 (no revision-specific blob)
           {kCodeCopyAligned13, sizeof(kCodeCopyAligned13), 32, 12},        // gfx13
       }},
      {"CopyMisaligned",
       {
           {kCodeCopyMisaligned9, sizeof(kCodeCopyMisaligned9), 23, 10},    // gfx9
           {kCodeCopyMisaligned9, sizeof(kCodeCopyMisaligned9), 23, 10},    // gfx90a
           {kCodeCopyMisaligned9, sizeof(kCodeCopyMisaligned9), 23, 10},    // gfx942
           {kCodeCopyMisaligned10, sizeof(kCodeCopyMisaligned10), 23, 10},  // gfx1010
           {kCodeCopyMisaligned10, sizeof(kCodeCopyMisaligned10), 23, 10},  // gfx10
           {kCodeCopyMisaligned11, sizeof(kCodeCopyMisaligned11), 23, 10},  // gfx11
           {kCodeCopyMisaligned12, sizeof(kCodeCopyMisaligned12), 23, 10},  // gfx12
           {kCodeCopyMisaligned1250, sizeof(kCodeCopyMisaligned1250), 23, 10},  // gfx1250
           {NULL, 0, 0, 0},                                                     // gfx1250_rev0 (no revision-specific blob)
           {kCodeCopyMisaligned13, sizeof(kCodeCopyMisaligned13), 23, 10},  // gfx13
       }},
      {"Fill",
       {
           {kCodeFill9, sizeof(kCodeFill9), 19, 8},                         // gfx9
           {kCodeFill9, sizeof(kCodeFill9), 19, 8},                         // gfx90a
           {kCodeFill9, sizeof(kCodeFill9), 19, 8},                         // gfx942
           {kCodeFill10, sizeof(kCodeFill10), 19, 8},                       // gfx1010
           {kCodeFill10, sizeof(kCodeFill10), 19, 8},                       // gfx10
           {kCodeFill11, sizeof(kCodeFill11), 19, 8},                       // gfx11
           {kCodeFill12, sizeof(kCodeFill12), 19, 8},                       // gfx12
           {kCodeFill1250, sizeof(kCodeFill1250), 19, 8},                   // gfx1250
           {NULL, 0, 0, 0},                                                 // gfx1250_rev0 (no revision-specific blob)
           {kCodeFill13, sizeof(kCodeFill13), 19, 8},                       // gfx13
       }},
      {"SwapCopy",
       {
           {kCodeSwapCopy9, sizeof(kCodeSwapCopy9), 19, 16},          // gfx9
           {kCodeSwapCopy9, sizeof(kCodeSwapCopy9), 19, 16},          // gfx90a
           {kCodeSwapCopy9, sizeof(kCodeSwapCopy9), 19, 16},          // gfx942
           {kCodeSwapCopy1010, sizeof(kCodeSwapCopy1010), 19, 16},    // gfx1010
           {kCodeSwapCopy10, sizeof(kCodeSwapCopy10), 19, 16},        // gfx10
           {kCodeSwapCopy11, sizeof(kCodeSwapCopy11), 19, 16},        // gfx11
           {kCodeSwapCopy12, sizeof(kCodeSwapCopy12), 19, 16},        // gfx12
           {kCodeSwapCopy1250, sizeof(kCodeSwapCopy1250), 19, 16},    // gfx1250
           {NULL, 0, 0, 0},                                           // gfx1250_rev0 (no revision-specific blob)
           // The gfx13 build of blit_swapCopy.s assembles but has not run on
           // gfx13 hardware. Left unsupported until it does.
           {NULL, 0, 0, 0},                                           // gfx13 (not supported)
       }},
      {"BroadcastCopy",
       {
           {kCodeBroadcastCopy9, sizeof(kCodeBroadcastCopy9), 20, 20},        // gfx9
           {kCodeBroadcastCopy9, sizeof(kCodeBroadcastCopy9), 20, 20},        // gfx90a
           {kCodeBroadcastCopy9, sizeof(kCodeBroadcastCopy9), 20, 20},        // gfx942
           {kCodeBroadcastCopy1010, sizeof(kCodeBroadcastCopy1010), 20, 20},  // gfx1010
           {kCodeBroadcastCopy10, sizeof(kCodeBroadcastCopy10), 20, 20},      // gfx10
           {kCodeBroadcastCopy11, sizeof(kCodeBroadcastCopy11), 20, 20},      // gfx11
           {kCodeBroadcastCopy12, sizeof(kCodeBroadcastCopy12), 20, 20},      // gfx12
           {kCodeBroadcastCopy1250, sizeof(kCodeBroadcastCopy1250), 20, 20},  // gfx1250
           {NULL, 0, 0, 0},                                                   // gfx1250_rev0 (no revision-specific blob)
           // The gfx13 build of blit_broadcastCopy.s assembles but has not run
           // on gfx13 hardware. Left unsupported until it does.
           {NULL, 0, 0, 0},                                                   // gfx13 (not supported)
       }}};

  // @brief Returns the shader named func_name built for isa, or NULL when this
  // generation has no build of it. Single source of truth for both
  // GpuAgent::AssembleShader and GpuAgent::IsShaderAvailable.
  const ASICShader* SelectASICShader(const char* func_name, const core::Isa& isa,
                                     uint32_t asic_revision) {
    auto compiled_shader_it = compiled_shaders.find(func_name);
    assert(compiled_shader_it != compiled_shaders.end() &&
           "Precompiled shader unavailable");

    const ASICShader* asic_shader = NULL;

    switch (isa.GetMajorVersion()) {
      case 9:
        if((isa.GetMinorVersion() == 0) && (isa.GetStepping() == 10)) {
          asic_shader = &compiled_shader_it->second.compute_90a;
        } else if(isa.GetMinorVersion() == 4 || isa.GetMinorVersion() == 5) {
          asic_shader = &compiled_shader_it->second.compute_942;
        } else {
          asic_shader = &compiled_shader_it->second.compute_9;
        }
        break;
      case 10:
        if(isa.GetMinorVersion() == 1)
          asic_shader = &compiled_shader_it->second.compute_1010;
        else
          asic_shader = &compiled_shader_it->second.compute_10;
        break;
      case 11:
          asic_shader = &compiled_shader_it->second.compute_11;
        break;
      case 12:
          if (isa.GetMinorVersion() == 5 && isa.GetStepping() == 0 && asic_revision == 0) {
            // gfx1250 revision 0 uses the trap handler built with the VOP3PX PC fixup.
            const ASICShader& rev0 = compiled_shader_it->second.compute_1250_rev0;
            // Revision 0 must not fall back to the handler built without the fixup.
            assert((rev0.code != NULL ||
                    std::strcmp(func_name, "TrapHandlerKfdExceptions") != 0) &&
                   "Incomplete shader table entry for this revision");
            asic_shader =
                (rev0.code != NULL) ? &rev0 : &compiled_shader_it->second.compute_1250;
          } else if (isa.GetMinorVersion() >= 5) {
            asic_shader = &compiled_shader_it->second.compute_1250;
          } else {
            asic_shader = &compiled_shader_it->second.compute_12;
          }
        break;
      case 13:
        asic_shader = &compiled_shader_it->second.compute_13;
        break;
      default:
        assert(false && "Precompiled shader unavailable for target");
        return NULL;
    }

    if (asic_shader->code == NULL || asic_shader->size == 0 ||
        asic_shader->num_sgprs == 0 || asic_shader->num_vgprs == 0) {
      return NULL;
    }

    return asic_shader;
  }

}  // namespace

bool GpuAgent::IsShaderAvailable(const char* func_name) const {
  return SelectASICShader(func_name, *supported_isas()[0],
                          properties_.Capability.ui32.ASICRevision) != NULL;
}

void GpuAgent::AssembleShader(const char* func_name, AssembleTarget assemble_target,
                              void*& code_buf, size_t& code_buf_size) const {
  const ASICShader* asic_shader = SelectASICShader(func_name, *supported_isas()[0],
                                                   properties_.Capability.ui32.ASICRevision);
  assert(asic_shader != NULL && "Invalid shader");
  if (asic_shader == NULL) {
    code_buf = NULL;
    code_buf_size = 0;
    return;
  }

  // Allocate a GPU-visible buffer for the shader.
  size_t header_size =
      (assemble_target == AssembleTarget::AQL ? sizeof(amd_kernel_code_t) : 0);
  code_buf_size = AlignUp(header_size + asic_shader->size, 0x1000);

  // NonPaged: GPU-executed code, and a trap handler that can itself fault turns one fault into a
  // retry storm.
  code_buf = system_allocator()(code_buf_size, 0x1000,
                                core::MemoryRegion::AllocateExecutable |
                                    core::MemoryRegion::AllocateExecutableBlitKernelObject |
                                    core::MemoryRegion::AllocateNonPaged);
  if (code_buf == nullptr) {
    assert(false && "Code buffer allocation failed");
    throw AMD::hsa_exception(HSA_STATUS_ERROR_OUT_OF_RESOURCES,
                              "Failed to allocate code buffer for shader.");
  }

  memset(code_buf, 0, code_buf_size);

  // Populate optional code object header.
  if (assemble_target == AssembleTarget::AQL) {
    amd_kernel_code_t* header = reinterpret_cast<amd_kernel_code_t*>(code_buf);

    int gran_sgprs = std::max(0, (int(asic_shader->num_sgprs) - 1) / 8);
    // gfx1250 changed the VGPR granularity from 4 to 16: the field is now
    // max(0, ceil(vgprs_used / 16) - 1). See SWDEV-512636 / SWDEV-510239.
    const int vgpr_gran = (supported_isas()[0]->GetMajorVersion() == 12 &&
                           supported_isas()[0]->GetMinorVersion() >= 5)
                              ? 16
                              : 4;
    int gran_vgprs =
        std::max(0, (int(asic_shader->num_vgprs) + vgpr_gran - 1) / vgpr_gran - 1);

    header->kernel_code_entry_byte_offset = sizeof(amd_kernel_code_t);
    AMD_HSA_BITS_SET(header->kernel_code_properties,
                     AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_KERNARG_SEGMENT_PTR,
                     1);
    // ENABLE_WAVEFRONT_SIZE32 must match the wavefront size used to compile blit shaders.
    AMD_HSA_BITS_SET(header->kernel_code_properties,
                     AMD_KERNEL_CODE_PROPERTIES_ENABLE_WAVEFRONT_SIZE32,
                     supported_isas()[0]->GetWavefront().IsWavefrontSize64() ? 0 : 1);
    AMD_HSA_BITS_SET(header->compute_pgm_rsrc1,
                     AMD_COMPUTE_PGM_RSRC_ONE_GRANULATED_WAVEFRONT_SGPR_COUNT,
                     gran_sgprs);
    AMD_HSA_BITS_SET(header->compute_pgm_rsrc1,
                     AMD_COMPUTE_PGM_RSRC_ONE_GRANULATED_WORKITEM_VGPR_COUNT,
                     gran_vgprs);
    AMD_HSA_BITS_SET(header->compute_pgm_rsrc1,
                     AMD_COMPUTE_PGM_RSRC_ONE_FLOAT_DENORM_MODE_16_64, 3);
    AMD_HSA_BITS_SET(header->compute_pgm_rsrc1,
                     AMD_COMPUTE_PGM_RSRC_ONE_ENABLE_IEEE_MODE, 1);
    AMD_HSA_BITS_SET(header->compute_pgm_rsrc2,
                     AMD_COMPUTE_PGM_RSRC_TWO_USER_SGPR_COUNT, 2);
    AMD_HSA_BITS_SET(header->compute_pgm_rsrc2,
                     AMD_COMPUTE_PGM_RSRC_TWO_ENABLE_SGPR_WORKGROUP_ID_X, 1);

    // gfx90a, gfx942, gfx950
    if ((supported_isas()[0]->GetMajorVersion() == 9) &&
        (((supported_isas()[0]->GetMinorVersion() == 0) && (supported_isas()[0]->GetStepping() == 10)) ||
        (supported_isas()[0]->GetMinorVersion() == 4 || supported_isas()[0]->GetMinorVersion() == 5))) {
      // Program COMPUTE_PGM_RSRC3.ACCUM_OFFSET for 0 ACC VGPRs on gfx90a.
      // FIXME: Assemble code objects from source at build time
      int gran_accvgprs = ((gran_vgprs + 1) * 8) / 4 - 1;
      header->max_scratch_backing_memory_byte_size = uint64_t(gran_accvgprs) << 32;
    }
    header->wavefront_size = supported_isas()[0]->GetWavefront().IsWavefrontSize64() ? AMD_POWERTWO_64 : AMD_POWERTWO_32;
    header->workitem_vgpr_count = asic_shader->num_vgprs;
  }

  // Copy shader code into the GPU-visible buffer.
  memcpy((void*)(uintptr_t(code_buf) + header_size), asic_shader->code,
         asic_shader->size);
}

void GpuAgent::ReleaseShader(void* code_buf, size_t code_buf_size) const {
  system_deallocator()(code_buf);
}

void GpuAgent::InitRegionList() {
  const bool is_apu_node = (properties_.NumCPUCores > 0);

  std::vector<HsaMemoryProperties> mem_props(properties_.NumMemoryBanks);
  if (HSA_STATUS_SUCCESS == driver().GetMemoryProperties(node_id(), mem_props)) {
    for (uint32_t mem_idx = 0; mem_idx < properties_.NumMemoryBanks;
         ++mem_idx) {
      // Ignore the one(s) with unknown size.
      if (mem_props[mem_idx].SizeInBytes == 0) {
        continue;
      }

      switch (mem_props[mem_idx].HeapType) {
        case HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE:
        case HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC:
          if (!is_apu_node) {
            mem_props[mem_idx].VirtualBaseAddress = 0;
          }

          memory_bus_width_ = mem_props[mem_idx].Width;
          memory_max_frequency_ = mem_props[mem_idx].MemoryClockMax;
        case HSA_HEAPTYPE_GPU_LDS:
        case HSA_HEAPTYPE_GPU_SCRATCH: {
          std::shared_ptr<MemoryRegion> region = std::make_shared<MemoryRegion>(false, false, false, false, true, this, mem_props[mem_idx]);
          regions_.push_back(region);

          if (region->IsLocalMemory()) {
            // Extended Fine-Grain memory
            if (!(supported_isas()[0]->GetMajorVersion() == 12 && supported_isas()[0]->GetMinorVersion() == 0))
              regions_.push_back(
                  std::make_shared<MemoryRegion>(false, false, false, true, true, this, mem_props[mem_idx]));

            // Expose VRAM as uncached/fine grain over PCIe (if enabled) or XGMI.
            bool user_visible = (properties_.HiveID != 0) ||
                core::Runtime::runtime_singleton_->flag().fine_grain_pcie();

            regions_.push_back(std::make_shared<MemoryRegion>(true, false, false, false, user_visible, this,
                                                mem_props[mem_idx]));

            // Device kernarg memory. Allocations carry execute permission
            // without the caller asking for it, so they stay eligible for the
            // region's fragment allocator and small kernarg buffers no longer
            // cost one buffer object each. Only host-visible VRAM is useful
            // here since the CPU writes the arguments, and only on a discrete
            // GPU: an APU's kernel arguments already live in system memory.
            //
            // This is a third view of the same coarse-grained memory. Its pool
            // reports HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT and no grain
            // flag, so callers that pick a device pool by grain, including HIP
            // runtimes that predate this pool, never select it. It is not
            // published through hsa_agent_iterate_regions at all (see
            // IterateRegion), as hsa.h requires KERNARG regions to be fine
            // grained. Inside ROCr, use MemoryRegion::IsGeneralCoarseLocal().
            //
            // HSA_AMD_REGION_INFO_HOST_ACCESSIBLE is false here as for all
            // device memory; HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS for the CPU
            // agent says whether the host can write the arguments.
            if (!is_apu_node && mem_props[mem_idx].HeapType == HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC) {
              regions_.push_back(std::make_shared<MemoryRegion>(false, true, false, false, true,
                                                                this, mem_props[mem_idx]));
            }
          }
          break;
        }
        case HSA_HEAPTYPE_SYSTEM:
          if (is_apu_node) {
            memory_bus_width_ = mem_props[mem_idx].Width;
            memory_max_frequency_ = mem_props[mem_idx].MemoryClockMax;
          }
          break;
        case HSA_HEAPTYPE_MMIO_REMAP:
          // Remap offsets defined in kfd_ioctl.h
          HDP_flush_.HDP_MEM_FLUSH_CNTL = (uint32_t*)mem_props[mem_idx].VirtualBaseAddress;
          HDP_flush_.HDP_REG_FLUSH_CNTL = HDP_flush_.HDP_MEM_FLUSH_CNTL + 1;
          break;
        default:
          continue;
      }
    }
  }
}

void GpuAgent::InitScratchPool() {

  if (!core::Runtime::runtime_singleton_->flag().enable_scratch()) {
    scratch_pool_. ~SmallHeap();

    // Reconstruct the object as default to allow ~GpuAgent to destruct the member variable
    new (&scratch_pool_) SmallHeap();
    return;
  }

  scratch_per_thread_ =
      core::Runtime::runtime_singleton_->flag().scratch_mem_size();
  if (scratch_per_thread_ == 0)
    scratch_per_thread_ = DEFAULT_SCRATCH_BYTES_PER_THREAD;

  // Scratch length is: waves/CU * threads/wave * queues * #CUs *
  // scratch/thread
  const uint32_t num_cu =
      properties_.NumFComputeCores / properties_.NumSIMDPerCU;
  queue_scratch_len_ = AlignUp(32 * 64 * num_cu * scratch_per_thread_, 65536);
  size_t max_scratch_len = queue_scratch_len_ * max_queues_;

#if defined(HSA_LARGE_MODEL) && defined(__linux__)
  // For 64-bit linux use max queues unless otherwise specified
  if ((max_scratch_len == 0) || (max_scratch_len > MaxScratchDevice())) {
    max_scratch_len = MaxScratchDevice();  // 4GB per XCC aperture max
  }
#endif

  void* scratch_base = nullptr;
  hsa_status_t err = driver().AllocateScratchMemory(node_id(), max_scratch_len, &scratch_base);
  debug_warning(err == HSA_STATUS_SUCCESS && "AllocateScratchMemory failed");
  assert((err != HSA_STATUS_SUCCESS || IsMultipleOf(scratch_base, 0x1000)) &&
         "Scratch base is not page aligned!");

  scratch_pool_. ~SmallHeap();
  if (HSA_STATUS_SUCCESS == err) {
    new (&scratch_pool_) SmallHeap(scratch_base, max_scratch_len);
  } else {
    new (&scratch_pool_) SmallHeap();
  }
}

void GpuAgent::InitAsyncScratchThresholds() {
  if (!AsyncScratchReclaimEnabled()) return;

  scratch_limit_async_threshold_ =
      core::Runtime::runtime_singleton_->flag().scratch_single_limit_async();

  if (!scratch_limit_async_threshold_) {
    // User did not set env var HSA_SCRATCH_SINGLE_LIMIT_ASYNC
    scratch_limit_async_threshold_ =
      core::Runtime::runtime_singleton_->flag().DEFAULT_SCRATCH_SINGLE_LIMIT_ASYNC_PER_XCC *
      (uint64_t)(properties().NumXcc);
  }
}

void GpuAgent::ReserveScratch()
{
  size_t reserved_sz = core::Runtime::runtime_singleton_->flag().scratch_single_limit();
  if (reserved_sz > MaxScratchDevice()) {
    fprintf(stdout, "User specified scratch limit exceeds device limits (requested:%zu max:%zu)!\n",
                    reserved_sz, MaxScratchDevice());
    reserved_sz = MaxScratchDevice();
  }

  size_t available;
  [[maybe_unused]] hsa_status_t mem_err = driver().AvailableMemory(node_id(), &available);
  assert(mem_err == HSA_STATUS_SUCCESS && "AvailableMemory failed");
  std::lock_guard<std::mutex> lock(scratch_lock_);
  if (!scratch_cache_.reserved_bytes() && reserved_sz && available > 8 * reserved_sz) {
    // The reservation is an optimization: it pre-binds a block that
    // AcquireQueueMainScratch can fall back on as one of its retry tiers. Queue
    // creation does not depend on it, so a failure here continues without one.
    HSAuint64 alt_va;
    void* reserved_base = scratch_pool_.alloc(reserved_sz);
    if (reserved_base == nullptr) {
      if (core::Runtime::runtime_singleton_->flag().enable_queue_fault_message())
        fprintf(stderr,
                "Scratch reserve of %zu bytes failed, continuing without a reserved block.\n",
                reserved_sz);
      return;
    }

    if (driver().MakeMemoryResident(reserved_base, reserved_sz, &alt_va) == HSA_STATUS_SUCCESS)
      scratch_cache_.reserve(reserved_sz, reserved_base);
    else {
      scratch_pool_.free(reserved_base);
      if (core::Runtime::runtime_singleton_->flag().enable_queue_fault_message())
        fprintf(stderr,
                "Scratch reserve of %zu bytes could not be mapped, continuing without a "
                "reserved block.\n",
                reserved_sz);
      return;
    }
  }
}

void GpuAgent::InitCacheList() {
  // Get GPU cache information.
  // Similar to getting CPU cache but here we use FComputeIdLo.
  cache_props_.resize(properties_.NumCaches);
  if (HSA_STATUS_SUCCESS !=
      driver().GetCacheProperties(node_id(), properties_.FComputeIdLo, cache_props_)) {
    cache_props_.clear();
  } else {
    // Only store GPU D-cache.
    for (size_t cache_id = 0; cache_id < cache_props_.size(); ++cache_id) {
      const HsaCacheType type = cache_props_[cache_id].CacheType;
      if (type.ui32.HSACU != 1 || type.ui32.Instruction == 1) {
        cache_props_.erase(cache_props_.begin() + cache_id);
        --cache_id;
      }
    }
  }

  // Update cache objects
  caches_.clear();
  caches_.resize(cache_props_.size());
  char name[64];
  GetInfo(HSA_AGENT_INFO_NAME, name);
  std::string deviceName = name;
  for (size_t i = 0; i < caches_.size(); i++)
    caches_[i].reset(new core::Cache(deviceName + " L" + std::to_string(cache_props_[i].CacheLevel),
                                     cache_props_[i].CacheLevel, cache_props_[i].CacheSize));
}

size_t GpuAgent::GetMaxPersistingL2CacheSize() const {
  for (const auto& cache : cache_props_) {
    if ((cache.CacheLevel == 2) && (cache.PersistingCacheSizeMax)) {
      return cache.PersistingCacheSizeMax;
    }
  }
  return 0;
}

void GpuAgent::InitDerivedCuid() {
  memset(derived_cuid_, 0, sizeof(derived_cuid_));

#ifdef HSA_ENABLE_AMDCUID_SUPPORT
  // Build the render node path from system property
  std::string device_node =
      "/sys/class/drm/renderD" + std::to_string(properties_.DrmRenderMinor);

  // Retrieve the handle for a GPU device using its system path
  amdcuid_id_t handle{};
  amdcuid_status_t status =
      amdcuid_get_handle_by_dev_path(device_node.c_str(), AMDCUID_DEVICE_TYPE_GPU, &handle);

  if (status != AMDCUID_STATUS_SUCCESS) {
    debug_print("Secondary CUID not available: failed to get device handle.\n");
    return;
  }

  // Query the derived CUID using the device handle
  uint32_t cuid_length = sizeof(derived_cuid_);
  status = amdcuid_query_device_property(handle, AMDCUID_QUERY_DERIVED_CUID,
                                         derived_cuid_, &cuid_length);

  if (status != AMDCUID_STATUS_SUCCESS) {
    debug_print("Secondary CUID not available: query failed.\n");
    memset(derived_cuid_, 0, sizeof(derived_cuid_));
  }

#else
  debug_print_n(1, "Secondary CUID not available: AMDCUID support not enabled.\n");
#endif
}

void GpuAgent::InitLibDrm() {
  hsa_status_t status;

  HsaAMDGPUDeviceHandle device_handle;
  status = driver().GetDeviceHandle(node_id(), &device_handle);
  if (status != HSA_STATUS_SUCCESS)
    throw AMD::hsa_exception(status,
                             "Agent creation failed.\nlibdrm get device handle failed.\n");

  ldrm_dev_ = (amdgpu_device_handle)device_handle;
  libthunk_dev_ = device_handle;
}

hsa_status_t GpuAgent::IterateRegion(
    hsa_status_t (*callback)(hsa_region_t region, void* data),
    void* data) const {
  // hsa.h requires a KERNARG region to be fine grained, so the coarse-grained
  // device kernarg region is published only through the memory pool API.
  struct Filter {
    hsa_status_t (*callback)(hsa_region_t region, void* data);
    void* data;
  } filter = {callback, data};

  return VisitRegion(
      true,
      [](hsa_region_t region, void* data) -> hsa_status_t {
        const auto* filter = static_cast<const Filter*>(data);
        const auto* amd_region =
            static_cast<const AMD::MemoryRegion*>(core::MemoryRegion::Convert(region));
        if (amd_region->kernarg() && amd_region->IsLocalMemory()) return HSA_STATUS_SUCCESS;
        return filter->callback(region, filter->data);
      },
      &filter);
}

hsa_status_t GpuAgent::IterateCache(hsa_status_t (*callback)(hsa_cache_t cache, void* data),
                                    void* data) const {
  AMD::callback_t<decltype(callback)> call(callback);
  for (size_t i = 0; i < caches_.size(); i++) {
    hsa_status_t stat = call(core::Cache::Convert(caches_[i].get()), data);
    if (stat != HSA_STATUS_SUCCESS) return stat;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::IterateSupportedIsas(
                    hsa_status_t (*callback)(hsa_isa_t isa, void* data),
                                                          void* data) const {
  AMD::callback_t<decltype(callback)> call(callback);
  for (const auto& isa : supported_isas()) {
    hsa_status_t stat = call(core::Isa::Handle(isa), data);
    if (stat != HSA_STATUS_SUCCESS) return stat;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::VisitRegion(bool include_peer,
                                   hsa_status_t (*callback)(hsa_region_t region,
                                                            void* data),
                                   void* data) const {
  if (include_peer) {
    // Only expose system, local, and LDS memory of the blit agent.
    const auto& gpu_ids = core::Runtime::runtime_singleton_->gpu_ids();
    for (auto& gpu_id : gpu_ids) {
      if (this->node_id() == gpu_id) {
        hsa_status_t stat = VisitRegion(regions_, callback, data);
        if (stat != HSA_STATUS_SUCCESS) {
          return stat;
        }
      }
    }

    // Also expose system regions accessible by this agent.
    hsa_status_t stat =
        VisitRegion(core::Runtime::runtime_singleton_->system_regions_fine(),
                    callback, data);
    if (stat != HSA_STATUS_SUCCESS) {
      return stat;
    }

    return VisitRegion(
        core::Runtime::runtime_singleton_->system_regions_coarse(), callback,
        data);
  }

  // Only expose system, local, and LDS memory of this agent.
  return VisitRegion(regions_, callback, data);
}

hsa_status_t GpuAgent::VisitRegion(
    const std::vector<std::shared_ptr<const core::MemoryRegion>>& regions,
    hsa_status_t (*callback)(hsa_region_t region, void* data),
    void* data) const {
  AMD::callback_t<decltype(callback)> call(callback);
  for (const auto& region : regions) {
    if (!region->user_visible()) continue;

    const AMD::MemoryRegion* amd_region =
        reinterpret_cast<const AMD::MemoryRegion*>(region.get());

    // Only expose system, local, and LDS memory.
    if (amd_region->IsSystem() || amd_region->IsLocalMemory() ||
        amd_region->IsLDS()) {
      hsa_region_t region_handle = core::MemoryRegion::Convert(region.get());
      hsa_status_t status = call(region_handle, data);
      if (status != HSA_STATUS_SUCCESS) {
        return status;
      }
    }
  }

  return HSA_STATUS_SUCCESS;
}

core::Queue* GpuAgent::CreateInterceptibleQueue(void (*callback)(hsa_status_t status,
                                                                 hsa_queue_t* source, void* data),
                                                void* data, bool metadata_prefetch, const uint32_t in_size) {
  // Disabled intercept of internal queues pending tools updates.
  core::Queue* queue = nullptr;
  uint32_t size = std::max(in_size, minAqlSize_);
  size = std::min(size, maxAqlSize_);

  QueueCreate(size, HSA_QUEUE_TYPE_MULTI, HSA_AMD_QUEUE_CREATE_SYSTEM_MEM, callback, data, 0, 0,
              metadata_prefetch, &queue);
  if (queue != nullptr)
    core::Runtime::runtime_singleton_->InternalQueueCreateNotify(core::Queue::Convert(queue),
                                                                 this->public_handle());
  return queue;
}

core::Blit* GpuAgent::CreateBlitSdma(bool use_xgmi, int rec_eng) {
  AMD::BlitSdmaBase* sdma;
  size_t copy_size_override = 0;
  constexpr size_t copy_size_overrides[2] = {0x3fffff, 0x3fffffff};

  /*
   * On DXG SDMA packets placed in the queue are wrapped inside GCR packets by
   * underlying driver and submitted into another queue. So GCR is not needed.
   */
  auto isDXG = core::Runtime::runtime_singleton_->thunkLoader()->IsDXG();

  switch (supported_isas()[0]->GetMajorVersion()) {
    case 9:
      sdma = new BlitSdmaV4();
      copy_size_override = (supported_isas()[0]->GetMinorVersion() >= 4 ||
                            (supported_isas()[0]->GetMinorVersion() == 0 && supported_isas()[0]->GetStepping() == 10)) ?
                            copy_size_overrides[1] : copy_size_overrides[0];
      break;
    case 10:
      sdma = (isDXG ? static_cast<BlitSdmaBase*>(new BlitSdmaV4()) : static_cast<BlitSdmaBase*>(new BlitSdmaV5()));
      copy_size_override = supported_isas()[0]->GetMinorVersion() < 3 ? copy_size_overrides[0] :
                                                         copy_size_overrides[1];
      break;
    case 11:
    case 12:
      if (core::Runtime::runtime_singleton_->thunkLoader()->IsDXG() && !sdma_native_) {
        sdma = static_cast<BlitSdmaBase*>(new BlitSdmaV4());
      } else if (supported_isas()[0]->GetMinorVersion() >= 5) {
        sdma = static_cast<BlitSdmaBase*>(new BlitSdmaV6());
      } else {
        sdma = static_cast<BlitSdmaBase*>(new BlitSdmaV5());
      }
      copy_size_override = copy_size_overrides[1];
      break;
    case 13:
      sdma = new BlitSdmaV6();
      copy_size_override = copy_size_overrides[1];
      break;
    default:
      assert(false && "Unexpected device major version.");
      return nullptr;
  }

  Flag::SDMA_OVERRIDE copy_size_override_setting =
    core::Runtime::runtime_singleton_->flag().enable_sdma_copy_size_override();
  if (copy_size_override_setting == Flag::SDMA_DISABLE) copy_size_override = 0;

  rec_eng = uses_rec_sdma_eng_id_mask_ || !use_xgmi ? rec_eng : -1;

  if (sdma->Initialize(*this, use_xgmi, copy_size_override, rec_eng) != HSA_STATUS_SUCCESS) {
    sdma->Destroy();
    delete sdma;
    sdma = nullptr;
  }

  return sdma;
}

uint32_t GpuAgent::NumSdmaEnginesTotal() const {
  return static_cast<uint32_t>(properties_.NumSdmaEngines) +
         static_cast<uint32_t>(properties_.NumSdmaXgmiEngines);
}

bool GpuAgent::SupportsSdmaQueueByEngineId() const {
  // Targeting a specific SDMA engine at queue creation
  // (HSA_QUEUE_SDMA_BY_ENG_ID) requires kernel interface >= 1.17.
  const auto kfd_version = core::Runtime::runtime_singleton_->KfdVersion().version;
  return kfd_version.KernelInterfaceMajorVersion > 1 ||
         (kfd_version.KernelInterfaceMajorVersion == 1 &&
          kfd_version.KernelInterfaceMinorVersion >= 17);
}

uint32_t GpuAgent::NextSdmaUserQueueEngineId() {
  const uint32_t num_engines = NumSdmaEnginesTotal();
  assert(num_engines != 0 && "No SDMA engines available for round-robin selection.");
  return sdma_user_queue_rr_index_.fetch_add(1, std::memory_order_relaxed) % num_engines;
}

core::Blit* GpuAgent::CreateBlitKernel(core::Queue* queue) {
  AMD::BlitKernel* kernl = new AMD::BlitKernel(queue);

  if (kernl->Initialize(*this) != HSA_STATUS_SUCCESS) {
    kernl->Destroy();
    delete kernl;
    kernl = NULL;
  }

  return kernl;
}

void GpuAgent::InitDma() {
  // Setup lazy init pointers on queues and blits.
  auto queue_lambda = [this](HSA::hsa_amd_queue_priority_internal_t priority = HSA::HSA_AMD_QUEUE_PRIORITY_NORMAL) {
    auto queue = CreateInterceptibleQueue(false);
    if (queue == nullptr)
      throw AMD::hsa_exception(HSA_STATUS_ERROR_OUT_OF_RESOURCES,
                               "Internal queue creation failed.");

    if (priority != HSA::HSA_AMD_QUEUE_PRIORITY_NORMAL)
      if (queue->SetPriority(priority) != HSA_STATUS_SUCCESS)
        throw AMD::hsa_exception(HSA_STATUS_ERROR,
                                "Failed to increase queue priority for PC Sampling");
    return queue;
  };

  // Enable profiling on the internal blit copy queues right after creation to avoid
  // having to unmap and remap the queue for CP FW to re-read the queue properties when
  // profiling is later turned on. If profiling is disabled later on these queues, then
  // the queue unmap and remap will be triggered.
  queues_[QueueBlitOnly].reset([queue_lambda]() {
    auto queue = queue_lambda();
    queue->SetProfiling(true);
    return queue;
  });
  // Share utility queue with device-to-host blits.
  queues_[QueueUtility].reset([queue_lambda]() {
    auto queue = queue_lambda();
    queue->SetProfiling(true);
    return queue;
  });

  // Dedicated compute queue for PC Sampling CP-DMA commands. We need a dedicated queue that runs at
  // highest priority because we do not want the CP-DMA commands to be delayed/blocked due to
  // other dispatches/barriers that could be in the other AQL queues.
  queues_[QueuePCSampling].reset([queue_lambda]() { return queue_lambda(HSA::HSA_AMD_QUEUE_PRIORITY_MAXIMUM); });

  // Decide which engine to use for blits.
  auto blit_lambda = [this](bool prefer_xgmi, lazy_ptr<core::Queue>& queue, bool isHostToDev, uint32_t rec_eng) {
    if (PrefersSdmaBlit()) {
      // On gfx90a ensure that HostToDevice queue is created first and so is placed on SDMA0.
      if ((!prefer_xgmi) && (!isHostToDev) && (supported_isas()[0]->GetMajorVersion() == 9) &&
          (supported_isas()[0]->GetMinorVersion() == 0) && (supported_isas()[0]->GetStepping() == 10)) {
        GetBlitObject(BlitHostToDev);
        *blits_[BlitHostToDev];
      }

      // gfx94x is more efficient with reverse order of SDMA0/1 for host<->device copies
      if (!prefer_xgmi && supported_isas()[0]->GetMajorVersion() == 9 && supported_isas()[0]->GetMinorVersion() >= 4)
        rec_eng = (rec_eng + 1) % properties_.NumSdmaEngines;

      // Check support for targeted SDMA engines
      auto kfd_version = core::Runtime::runtime_singleton_->KfdVersion().version;
      if (!(kfd_version.KernelInterfaceMajorVersion > 1 ||
            (kfd_version.KernelInterfaceMajorVersion == 1 &&
             kfd_version.KernelInterfaceMinorVersion >= 17)))
        rec_eng = -1;

      // Observing strange behavior when fixing host<->device engines
      // on GFX9 devices older than GFX90a, so bypass engine fix.
      if (!prefer_xgmi && supported_isas()[0]->GetMajorVersion() == 9 && supported_isas()[0]->GetMinorVersion() == 0
          && supported_isas()[0]->GetStepping() < 10)
        rec_eng = -1;

      // devices without dedicated xGMI SDMA engines should not target specific
      // SDMA engines for queue creation as resources are limited.
      if (!properties_.NumSdmaXgmiEngines) {
        rec_eng = -1;
        prefer_xgmi = false;
      }

      auto ret = CreateBlitSdma(prefer_xgmi, rec_eng);
      if (ret != nullptr) return ret;
    }

    auto ret = CreateBlitKernel((*queue).get());
    if (ret == nullptr)
      throw AMD::hsa_exception(HSA_STATUS_ERROR_OUT_OF_RESOURCES, "Blit creation failed.");
    return ret;
  };

  // Determine and instantiate the number of blit objects to
  // engage. The total number is sum of three plus number of
  // sdma-xgmi engines
  uint32_t blit_cnt_ = DefaultBlitCount + num_p2p_engines_;
  blits_.resize(blit_cnt_);

  // Initialize blit objects used for D2D, H2D, D2H, and
  // P2P copy operations.
  // -- Blit at index BlitDevToDev(0) deals with copies within local framebuffer and always engages a Blit Kernel
  // -- Blit at index BlitHostToDev(1) deals with copies from Host to Device (H2D) and could engage either a Blit
  //    Kernel or sDMA
  // -- Blit at index BlitDevToHost(2) deals with copies from Device to Host (D2H) and Peer to Peer (P2P) over PCIe.
  //    It could engage either a Blit Kernel or sDMA
  // -- Blit at index DefaultBlitCount(3) and beyond deal exclusively P2P. These can be over xGMI engines or SDMA
  //    engines when number of SDMA engines > 2
  blits_[BlitDevToDev].reset([this]() {
    auto ret = CreateBlitKernel((*queues_[QueueUtility]).get());
    if (ret == nullptr)
      throw AMD::hsa_exception(HSA_STATUS_ERROR_OUT_OF_RESOURCES, "Blit creation failed.");
    return ret;
  });
  blits_[BlitHostToDev].reset(
      [blit_lambda, this]() { return blit_lambda(false, queues_[QueueBlitOnly], true, 0); });
  blits_[BlitDevToHost].reset(
      [blit_lambda, this]() { return blit_lambda(false, queues_[QueueUtility], false, 1); });

  // XGMI engines.
  for (uint32_t idx = DefaultBlitCount; idx < blit_cnt_; idx++) {
    const int eng = idx - 1;
    blits_[idx].reset(
        [blit_lambda, this, eng]() { return blit_lambda(true, queues_[QueueUtility], false, eng); });
  }

  // GWS queues.
  InitGWS();
}

void GpuAgent::InitGWS() {
  gws_queue_.queue_.reset([this]() {
    if (properties_.NumGws == 0) return (core::Queue*)nullptr;
    const uint32_t defaultGWSQueueSize = 0x4000; // 16KB
    std::unique_ptr<core::Queue> queue(CreateInterceptibleQueue(true, defaultGWSQueueSize));
    if (queue == nullptr)
      throw AMD::hsa_exception(HSA_STATUS_ERROR_OUT_OF_RESOURCES,
                               "Internal queue creation failed.");

    auto err = static_cast<AqlQueue*>(queue.get())->EnableGWS(1);
    if (err != HSA_STATUS_SUCCESS) throw AMD::hsa_exception(err, "GWS allocation failed.");

    gws_queue_.ref_ct_ = 0;
    return queue.release();
  });
}

void GpuAgent::GWSRelease() {
  std::lock_guard<std::mutex> lock(gws_queue_.lock_);
  gws_queue_.ref_ct_--;
  if (gws_queue_.ref_ct_ != 0) return;
  InitGWS();
}

void GpuAgent::PreloadBlits() {
  for (auto& blit : blits_) {
    blit.touch();
  }
}

void GpuAgent::ReleaseResources() {
  if (this->Enabled()) {
    this->Disable();

    // Remove all shared hardware queues from pool
    queue_pool_.Cleanup();

    for (auto& blit : blits_) {
      if (!blit.empty()) {
        [[maybe_unused]] hsa_status_t destroy_st = blit->Destroy();
        assert(destroy_st == HSA_STATUS_SUCCESS);
      }
    }
    // SDMA queues are gone; free wait/signal chains while the signal pool is alive.
    RetireWaitSignalChains(true);

    for (int i = 0; i < QueueCount; i++)
      queues_[i].reset();
    // Destroy the GWS-access queue here. It is a GpuAgent member that would
    // otherwise only be released by ~GpuAgent's automatic member destruction,
    // which runs after Runtime::Unload() has cleared SharedSignalPool. At that
    // point its ~AqlQueue stores to an already-freed queue_inactive_signal,
    // causing a use-after-free at process exit. Releasing it here, while the
    // signal pool and async handler are still alive, lets ~AqlQueue tear down
    // safely.
    {
      std::lock_guard<std::mutex> gws_lock(gws_queue_.lock_);
      gws_queue_.queue_.reset();
      gws_queue_.ref_ct_ = 0;
    }

    // hsa_shut_down invalidates application-owned queues. Destroy any queues
    // still registered after the runtime-owned queue pools have been cleaned.
    for (auto* queue : GetAqlQueues()) {
      queue->Destroy();
    }

    if (ape1_base_ != 0) {
      _aligned_free(reinterpret_cast<void*>(ape1_base_));
    }

    scratch_cache_.trim(true);
    scratch_cache_.free_reserve();

    if (scratch_pool_.base() != NULL) {
      core::DriverMemoryHandle scratch_handle{};
      scratch_handle.handle = reinterpret_cast<uint64_t>(scratch_pool_.base());
      scratch_handle.size = scratch_pool_.size();
      driver().FreeMemory(scratch_handle);
    }

    system_deallocator()(doorbell_queue_map_);

    if (trap_code_buf_ != NULL)
      system_deallocator()(trap_code_buf_);
  }
}

hsa_status_t GpuAgent::PostToolsInit() {
  // Defer memory allocation until agents have been discovered.
  InitAllocators();
  InitScratchPool();
  BindTrapHandler();
  InitDma();

  const auto& flag = core::Runtime::runtime_singleton_->flag();
  if (flag.poison_sigbus_delay_set())
    driver().SetSigbusDelay(node_id(), flag.poison_sigbus_delay_ms());

  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::DmaCopy(void* dst, const void* src, size_t size) {
  return blits_[BlitDevToDev]->SubmitLinearCopyCommand(dst, src, size);
}

// Assign direct peer gang factor to GPU
void GpuAgent::RegisterGangPeer(core::Agent& peer, unsigned int max_bandwidth_factor) {
  gang_peers_info_[peer.public_handle().handle] = max_bandwidth_factor;
}

// Assign direct peer recommended SDMA engine IDs to GPU
void GpuAgent::RegisterRecSdmaEngIdMaskPeer(core::Agent& peer, uint32_t rec_sdma_eng_id_mask) {
  auto kfd_version = core::Runtime::runtime_singleton_->KfdVersion().version;
  bool rec_eng_enabled = core::Runtime::runtime_singleton_->flag().enable_sdma_recommended_eng() !=
                         Flag::SDMA_DISABLE;

  // Assume all recommended masks with single recommended engine (IsPowerOfTwo)
  // will only support targeting that engine and will not gang.
  // Also assume support is uniform for every device in the system.
  uses_rec_sdma_eng_id_mask_ = (kfd_version.KernelInterfaceMajorVersion > 1 ||
                                 (kfd_version.KernelInterfaceMajorVersion == 1 &&
                                  kfd_version.KernelInterfaceMinorVersion >= 17)) &&
                               supported_isas()[0]->GetMajorVersion() == 9 && supported_isas()[0]->GetMinorVersion() >= 4 &&
                               IsPowerOfTwo(rec_sdma_eng_id_mask) && rec_eng_enabled;

  rec_sdma_eng_id_peers_info_[peer.public_handle().handle] = uses_rec_sdma_eng_id_mask_ ?
                                                             rec_sdma_eng_id_mask : 0;
}

// Destroy gang signal
static bool GangCopyCompleteHandler(hsa_signal_value_t, void *arg ) {
  core::Signal *gang_signal = reinterpret_cast<core::Signal*>(arg);
  if (gang_signal->IsValid()) {
    gang_signal->DestroySignal();
    if (!gang_signal->IsValid()) {
      return false;
    }
  }
  return false;
}

hsa_status_t GpuAgent::DmaCopy(void* dst, core::Agent& dst_agent,
                               const void* src, core::Agent& src_agent,
                               size_t size,
                               std::vector<core::Signal*>& dep_signals,
                               core::Signal& out_signal) {
  // Recommended SDMA engine copies only have gang factor 1
  uint32_t rec_mask = 0;
  DmaPreferredEngine(dst_agent, src_agent, &rec_mask);
  // Prefer an idle recommended engine, searching only this host copy's own direction so a
  // busy H2D engine never spills onto the D2H engine (or vice versa). gfx94x recommends
  // ENGINE_1|ENGINE_2 for D2H, so both stay eligible there.
  const bool host_copy = src_agent.device_type() == core::Agent::kAmdCpuDevice ||
                         dst_agent.device_type() == core::Agent::kAmdCpuDevice;
  uint32_t idle_mask = rec_mask;
  if (host_copy) {
    const bool is_h2d = src_agent.device_type() == core::Agent::kAmdCpuDevice;
    const bool isGfx94x = (supported_isas()[0]->GetMajorVersion() == 9 &&
                          (supported_isas()[0]->GetMinorVersion() == 4 ||
                           supported_isas()[0]->GetMinorVersion() == 5));
    const uint32_t direction_mask =
        is_h2d ? HSA_AMD_SDMA_ENGINE_0
               : (isGfx94x ? (HSA_AMD_SDMA_ENGINE_1 | HSA_AMD_SDMA_ENGINE_2) : HSA_AMD_SDMA_ENGINE_1);
    idle_mask = rec_mask & direction_mask;
  }
  uint32_t rec_sdma_eng = FirstFreeSdmaEngine(idle_mask);
  // Fall back within the same direction; rec_mask is used only when it has no bit for it.
  if (!rec_sdma_eng) rec_sdma_eng = NthSdmaEngine(idle_mask ? idle_mask : rec_mask, 0);
  if (rec_sdma_eng)
    return DmaCopyOnEngine(dst, dst_agent, src, src_agent, size,
                           dep_signals, out_signal, rec_sdma_eng, false);

  if (profiling_enabled()) {
    // Track the agent so we could translate the resulting timestamp to system
    // domain correctly.
    out_signal.async_copy_agent(core::Agent::Convert(this->public_handle()));
  }

  // Calculate the number of gang items
  unsigned int gang_factor = 1;
  if (core::Runtime::runtime_singleton_->flag().enable_sdma_gang() != Flag::SDMA_DISABLE &&
      size >= 4096 && dst_agent.device_type() == core::Agent::kAmdGpuDevice) {
    // Peers that were never registered (e.g. an agent disabled by
    // ROCR_VISIBLE_DEVICES) have no entry. Look up without inserting one.
    auto it = gang_peers_info_.find(dst_agent.public_handle().handle);
    if (it != gang_peers_info_.end()) gang_factor = it->second;
  }
  // Use non-D2D (auxillary) SDMA engines in the event of xGMI D2D support
  // when xGMI SDMA context is not available.
  // We only gang on platforms with XGMI engines. No need to gang on platforms that use
  // SDMA engines for p2p because we can achieve full line rate with a single copy operation.
  bool has_aux_gang = gang_factor > 1 &&
                      gang_factor >= properties_.NumSdmaEngines &&
                      !!!properties_.NumSdmaXgmiEngines;
  if (gang_factor > 1) {
    gang_factor = has_aux_gang ?
                      std::min(gang_factor, properties_.NumSdmaEngines) :
                      std::min(gang_factor, properties_.NumSdmaXgmiEngines);
  }

  // For non-gang H2D/D2H copies, bypass the gang lock entirely.
  // H2D uses BlitHostToDev, D2H uses BlitDevToHost. Since they use separate engines
  // and separate blit objects, no serialization needed.
  if (gang_factor <= 1) {
    const bool is_h2d = (src_agent.device_type() == core::Agent::kAmdCpuDevice);
    lazy_ptr<core::Blit>& blit = GetBlitObject(is_h2d ? BlitHostToDev : BlitDevToHost);
    std::vector<core::Signal*> no_gang;
    return blit->SubmitLinearCopyCommand(dst, src, size, dep_signals, out_signal, no_gang);
  }

  // Gang copy path
  std::lock_guard<std::mutex> lock(sdma_gang_lock_);
  // Manage internal gang signals
  std::vector<core::Signal*> gang_signals;
  // Bound written as i + 1 < gang_factor: gang_factor is unsigned, so
  // gang_factor - 1 would wrap if it were ever below 1.
  for (unsigned int i = 0; i + 1 < gang_factor; i++) {
    core::Signal *gang_signal;

    // Initial value is 2 where 1 is for gang-leader to ack and
    // 1 for non-leader gang item to decrement
    gang_signal = new core::DefaultSignal(2);

    // Fall back to non-gang copy
    if (!gang_signal->IsValid()) {
      for (int j = 0; j < gang_signals.size(); j++) gang_signals[j]->DestroySignal();
      gang_factor = 1;
      break;
    }

    core::Runtime::runtime_singleton_->SetAsyncSignalHandler(
                                       core::Signal::Convert(gang_signal),
                                       HSA_SIGNAL_CONDITION_EQ, 0, GangCopyCompleteHandler,
                                       reinterpret_cast<void*>(gang_signal));
    gang_signals.push_back(gang_signal);
  }

  // Bind the Blit object that will drive this copy operation
  size_t offset = 0, remainder_size = size;
  int gang_sig_count = 0;
  for (int i = 0; i < gang_factor; i++) {
    // Set leader and gang status to blit
    lazy_ptr<core::Blit>& blit = gang_factor > 1 ?
                                 (has_aux_gang ? GetBlitObject(i + 1) : GetBlitObject(i + DefaultBlitCount)) :
                                 GetBlitObject(dst_agent, src_agent, size);
    blit->GangLeader(gang_factor > 1 && !i);

    hsa_status_t stat;
    size_t chunk = std::min(remainder_size, (size + gang_factor - 1)/gang_factor);
    if (!blit->GangLeader() && !gang_signals.empty()) {
      stat = blit->SubmitLinearCopyCommand(reinterpret_cast<uint8_t*>(dst) + offset,
                                           reinterpret_cast<const uint8_t*>(src) + offset,
                                           chunk, dep_signals,
                                           *gang_signals[gang_sig_count], gang_signals);
      gang_sig_count++;
    } else {
      stat = blit->SubmitLinearCopyCommand(reinterpret_cast<uint8_t*>(dst) + offset,
                                           reinterpret_cast<const uint8_t*>(src) + offset,
                                           chunk, dep_signals,
                                           out_signal, gang_signals);
    }

    if (stat)
      return stat;

    offset += chunk;
    remainder_size -= chunk;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::ResolveDmaEngine(core::Agent& dst_agent, core::Agent& src_agent,
                                        bool force_copy_on_sdma, int* engine_offset) {
  // engine_offset is an index into blits_, not an SDMA engine count. blits_ is
  // always sized DefaultBlitCount + num_p2p_engines_, so BlitHostToDev(1) and
  // BlitDevToHost(2) are valid everywhere, regardless of how many SDMA engines
  // it has. Bounding by the engine count instead rejected BlitDevToHost
  // whenever NumSdmaEngines == 1 (e.g. gfx1151).
  if (*engine_offset < 0 || *engine_offset >= static_cast<int>(blits_.size())) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // check if dst and src are the same gpu or over xGMI.
  bool is_same_gpu = (src_agent.public_handle().handle == dst_agent.public_handle().handle) &&
                     (dst_agent.public_handle().handle == public_handle_.handle);

  bool is_p2p = !is_same_gpu && src_agent.device_type() == core::Agent::kAmdGpuDevice &&
                                dst_agent.device_type() == core::Agent::kAmdGpuDevice;

  if ((is_p2p &&
      core::Runtime::runtime_singleton_->flag().enable_peer_sdma() == Flag::SDMA_DISABLE) ||
      core::Runtime::runtime_singleton_->flag().enable_sdma() == Flag::SDMA_DISABLE) {
    // Note  that VDI/HIP will call DmaCopy instead of DmaCopyOnEngine for P2P copies, but
    // we still want to handle force Blit Kernels in this function in case other libraries
    // decide to use DmaCopyOnEngine for P2P copies

    *engine_offset = BlitDevToDev;
  } else {
    bool use_p2p_engines = is_p2p && dst_agent.HiveId() && src_agent.HiveId() == dst_agent.HiveId() &&
                         num_p2p_engines_;

    // On platforms with dedicated xGMI SDMA engines, a P2P copy MUST target one of
    // those engines: a host-facing SDMA engine physically cannot drive the xGMI link,
    // so targeting an H2D/D2H engine for P2P is a hardware error. On platforms without
    // dedicated xGMI engines (e.g. gfx125+) every SDMA engine is equivalent and
    // P2P-capable, so the H2D/D2H-vs-P2P split is only a load-balancing preference
    // (steered via DmaPreferredEngine) and must not be enforced as a hard rejection.
    bool p2p_engine_is_mandatory = use_p2p_engines && properties_.NumSdmaXgmiEngines;

    // Due to a RAS issue, GFX90a can only support H2D copies on SDMA0
    bool is_h2d_blit = (src_agent.device_type() == core::Agent::kAmdCpuDevice &&
      dst_agent.device_type() == core::Agent::kAmdGpuDevice);
    bool limit_h2d_blit = supported_isas()[0]->GetVersion() == core::Isa::Version(9, 0, 10);

    // Ensure engine selection is within proper range based on transfer type
    if ((p2p_engine_is_mandatory && !rec_sdma_eng_override_ &&
         *engine_offset <= num_h2d_d2h_engines_) ||
        (!is_h2d_blit && !is_same_gpu && limit_h2d_blit && *engine_offset == BlitHostToDev)) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    *engine_offset = is_same_gpu && !force_copy_on_sdma ? BlitDevToDev : *engine_offset;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::DmaCopyOnEngine(void* dst, core::Agent& dst_agent, const void* src,
                                       core::Agent& src_agent, size_t size,
                                       std::vector<core::Signal*>& dep_signals,
                                       core::Signal& out_signal, int engine_offset,
                                       bool force_copy_on_sdma) {
  // At this point it is guaranteed that one of
  // the two devices is a GPU, potentially both
  assert(((src_agent.device_type() == core::Agent::kAmdGpuDevice) ||
          (dst_agent.device_type() == core::Agent::kAmdGpuDevice)) &&
         ("Both devices are CPU agents which is not expected"));

  hsa_status_t status = ResolveDmaEngine(dst_agent, src_agent, force_copy_on_sdma, &engine_offset);
  if (status != HSA_STATUS_SUCCESS) return status;

  lazy_ptr<core::Blit>& blit = GetBlitObject(engine_offset);

  if (profiling_enabled()) {
    // Track the agent so we could translate the resulting timestamp to system
    // domain correctly.
    out_signal.async_copy_agent(core::Agent::Convert(this->public_handle()));
  }

  // gfx125+ fast path: WaitSignal packets in one doorbell submission.
  // Profiled copies defer completion until after the end timestamp.
  if (blit->isSDMA()) {
    BlitSdmaBase* sdma_blit = static_cast<BlitSdmaBase*>((*blit).get());
    if (sdma_blit->IsGfx125Plus()) {
      return sdma_blit->SubmitLinearCopyBodyWaitSignal(
          dst, src, size, dep_signals, out_signal);
    }
  }

  std::vector<core::Signal*> gang_signals(0);

  hsa_status_t stat = blit->SubmitLinearCopyCommand(dst, src, size, dep_signals, out_signal,
                                                    gang_signals);

  return stat;
}

bool GpuAgent::DmaEngineIsFree(uint32_t engine_offset) {
  // Atomic load to pair with atomic write in GetBlitObject
  uint32_t mask = sdma_blit_used_mask_.load(std::memory_order_relaxed);
  if (!(mask & (1 << engine_offset))) return true;

  // A status query must not construct the blit, since blits_[] caches it for every
  // later copy. Nothing is queued on an engine whose blit is not built yet.
  lazy_ptr<core::Blit>& blit = blits_[engine_offset];
  if (blit.empty()) return true;

  return blit->isSDMA() && blit->Idle();
}

hsa_status_t GpuAgent::DmaCopyStatus(core::Agent& dst_agent, core::Agent& src_agent,
                                     uint32_t *engine_ids_mask) {
  assert(((src_agent.device_type() == core::Agent::kAmdGpuDevice) ||
          (dst_agent.device_type() == core::Agent::kAmdGpuDevice)) &&
         ("Both devices are CPU agents which is not expected"));

  *engine_ids_mask = 0;
  if (src_agent.device_type() == core::Agent::kAmdGpuDevice &&
                   dst_agent.device_type() == core::Agent::kAmdGpuDevice &&
                     dst_agent.HiveId() && src_agent.HiveId() == dst_agent.HiveId() &&
                       num_p2p_engines_ > 0) {
    //Find a free p2p SDMA engine
    // Without dedicated xGMI engines (e.g. gfx125+) every SDMA engine is P2P-capable,
    // so advertise all free engines rather than only the preferred P2P band. The
    // preference toward the P2P engines is still expressed via DmaPreferredEngine;
    // here we report the full set of engines a P2P copy may legally run on.
    if (rec_sdma_eng_override_ || !properties_.NumSdmaXgmiEngines) {
      for (int i = 0; i < (num_h2d_d2h_engines_ + num_p2p_engines_); i++) {
        if (DmaEngineIsFree(BlitHostToDev + i)) {
          *engine_ids_mask |= (HSA_AMD_SDMA_ENGINE_0 << i);
        }
      }
    } else {
      for (int i = 0; i < num_p2p_engines_; i++) {
        if (DmaEngineIsFree(DefaultBlitCount + i)) {
          *engine_ids_mask |= (HSA_AMD_SDMA_ENGINE_2 << i);
        }
      }
    }
  } else {
    bool is_h2d_blit = (src_agent.device_type() == core::Agent::kAmdCpuDevice &&
      dst_agent.device_type() == core::Agent::kAmdGpuDevice);
    // Due to a RAS issue, GFX90a can only support H2D copies on SDMA0
    bool limit_h2d_blit = supported_isas()[0]->GetVersion() == core::Isa::Version(9, 0, 10);

    // Check if H2D is free
    if (DmaEngineIsFree(BlitHostToDev)) {
      if (is_h2d_blit || !limit_h2d_blit) {
        *engine_ids_mask |= HSA_AMD_SDMA_ENGINE_0;
      }
    }

    // Check is D2H is free
    if (DmaEngineIsFree(BlitDevToHost)) {
      *engine_ids_mask |= num_h2d_d2h_engines_ > 1 ?
                          HSA_AMD_SDMA_ENGINE_1 :
                          HSA_AMD_SDMA_ENGINE_0;
    }
    // Find a free p2p SDMA engine for H2D/D2H though it may be lower bandwidth when using XGMI links
    for (int i = 0; i < num_p2p_engines_; i++) {
      if (DmaEngineIsFree(DefaultBlitCount + i)) {
         *engine_ids_mask |= (HSA_AMD_SDMA_ENGINE_2 << i);
      }
    }
  }

  return !!(*engine_ids_mask) ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR_OUT_OF_RESOURCES;
}

hsa_status_t GpuAgent::DmaPreferredEngine(core::Agent& dst_agent, core::Agent& src_agent,
                                          uint32_t *recommended_ids_mask) {
  // gfx125+: all SDMA engines are equivalent — return all engines regardless of direction.
  if (supported_isas()[0]->GetMajorVersion() == 12 && supported_isas()[0]->GetMinorVersion() >= 5) {
    uint32_t total = num_h2d_d2h_engines_ + num_p2p_engines_;
    *recommended_ids_mask = (1u << total) - 1;
    return HSA_STATUS_SUCCESS;
  }

  // From the collected data, gfx94x performance is better only for first 3 SDMA engines
  bool isGfx94x = (supported_isas()[0]->GetMajorVersion() == 9 &&
                  (supported_isas()[0]->GetMinorVersion() == 4 || supported_isas()[0]->GetMinorVersion() == 5));

  if (isGfx94x &&
      ((src_agent.device_type() == core::Agent::kAmdCpuDevice &&
        dst_agent.device_type() == core::Agent::kAmdGpuDevice) ||
        (src_agent.device_type() == core::Agent::kAmdGpuDevice &&
        dst_agent.device_type() == core::Agent::kAmdCpuDevice))) {

    if (src_agent.device_type() == core::Agent::kAmdCpuDevice) {
      // Host to Device: Use SDMA engine 0 if available
      *recommended_ids_mask = HSA_AMD_SDMA_ENGINE_0;
    } else {
      // Device to Host: Use SDMA engines 1 and 2 if available
      *recommended_ids_mask = HSA_AMD_SDMA_ENGINE_1;

      if (properties_.NumSdmaEngines + properties_.NumSdmaXgmiEngines > 2) {
        *recommended_ids_mask |= HSA_AMD_SDMA_ENGINE_2;
      }
    }
  } else {
    // Unregistered peers have no entry. Look up without inserting one.
    auto it = rec_sdma_eng_id_peers_info_.find(dst_agent.public_handle().handle);
    *recommended_ids_mask = (it != rec_sdma_eng_id_peers_info_.end()) ? it->second : 0;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::QueryPreferredEngine(core::Agent& dst_agent, core::Agent& src_agent,
                                            uint32_t* recommended_ids_mask) {
  hsa_status_t err = DmaPreferredEngine(dst_agent, src_agent, recommended_ids_mask);
  if (err != HSA_STATUS_SUCCESS) return err;

  // gfx94x: recommend only ENGINE_1 for host copies. It gives the best D2H rate, and a
  // caller that finds it taken falls back to ENGINE_0, which runs alongside ENGINE_1
  // faster than ENGINE_2 does. Internal routing is unchanged.
  const bool isGfx94x = (supported_isas()[0]->GetMajorVersion() == 9 &&
                         supported_isas()[0]->GetMinorVersion() == 4);
  const bool host_copy = (src_agent.device_type() == core::Agent::kAmdCpuDevice &&
                          dst_agent.device_type() == core::Agent::kAmdGpuDevice) ||
                         (src_agent.device_type() == core::Agent::kAmdGpuDevice &&
                          dst_agent.device_type() == core::Agent::kAmdCpuDevice);
  if (isGfx94x && num_h2d_d2h_engines_ > 1 && host_copy)
    *recommended_ids_mask = HSA_AMD_SDMA_ENGINE_1;
  return HSA_STATUS_SUCCESS;
}

namespace {

// One engine's share, split into as many sequential same-ring reservations
// as it takes to fit each one under BlitSdmaBase::kQueueSize. Every chunk but
// the last is queued with emit_completion=false, so the group's single
// completion lands on the last chunk only. A later chunk's reservation waits
// for the engine to drain the earlier ones, so DmaCopyFanOutOp splits only
// when the call has no dep_signals, and on gfx125+ it queues the prologue that
// releases the body WAIT before any chunk. Work queued earlier by other calls,
// on this ring or ahead of the prologue on the coordinator's ring, can still
// hold a chunk, as for any reservation.
// Returns false only if a single entry's packets do not fit one reservation.
bool PlanEngineRingSplit(BlitSdmaBase* blit, hsa_amd_memory_copy_op_type_t op,
                          void* const* dst_list, const void* const* src_list,
                          const size_t* size_list, const std::vector<uint32_t>& group_indices,
                          bool ind_src, bool ind_dst,
                          const std::vector<core::Signal*>& body_deps, core::Signal& body_out,
                          const size_t* dst_size_list,
                          std::vector<std::vector<uint32_t>>* chunks_out) {
  size_t pos = 0;
  const size_t n = group_indices.size();
  while (pos < n) {
    size_t lo = 1, hi = n - pos;
    size_t fit_count = 0;
    while (lo <= hi) {
      const size_t mid = lo + (hi - lo) / 2;
      std::vector<uint32_t> probe(group_indices.begin() + pos, group_indices.begin() + pos + mid);
      uint64_t reserve_bytes = 0;
      const hsa_status_t stat = blit->SubmitBodies(
          op, dst_list, src_list, size_list, probe, ind_src, ind_dst, body_deps, body_out,
          nullptr, dst_size_list, /*size_check_only=*/true, &reserve_bytes);
      if (stat == HSA_STATUS_SUCCESS) {
        fit_count = mid;
        lo = mid + 1;
      } else {
        if (mid == 0) break;
        hi = mid - 1;
      }
    }
    if (fit_count == 0) return false;
    chunks_out->emplace_back(group_indices.begin() + pos, group_indices.begin() + pos + fit_count);
    pos += fit_count;
  }
  return true;
}

}  // namespace

hsa_status_t GpuAgent::ResolveFanOutEngines(size_t num_entries,
                                            const hsa_agent_t* dst_agent_list,
                                            const size_t* size_list, uint32_t coord_engine,
                                            uint32_t max_engines, FanOutEngine* coord,
                                            std::vector<FanOutEngine>* out_engines) {
  const uint32_t total_sdma = num_h2d_d2h_engines_ + num_p2p_engines_;

  uint32_t coord_idx = coord_engine ? coord_engine : BlitHostToDev;
  BlitSdmaBase* coordinator = nullptr;

  std::vector<FanOutEngine>& engines = *out_engines;
  engines.assign(num_entries, FanOutEngine{nullptr, 0});

  // Resolve coordinator from topology when not explicitly supplied.
  // Use a deterministic base engine (entry 0) so the engine set rotates within
  // this copy, not across successive API calls.
  if (!coord_engine) {
    uint32_t eng_mask = 0;
    DmaPreferredEngine(*this, *this, &eng_mask);
    if (eng_mask && total_sdma > 0) {
      uint32_t base = NthSdmaEngine(eng_mask, 0);
      if (base) coord_idx = base;
    }
  }

  lazy_ptr<core::Blit>& coord_blit = GetBlitObject(coord_idx);
  if (!coord_blit->isSDMA())
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  coordinator = static_cast<BlitSdmaBase*>((*coord_blit).get());

  std::fill(engines.begin(), engines.end(), FanOutEngine{coordinator, coord_idx});

  constexpr size_t kLargeCopyMinSize = 1ull << 30;
  constexpr uint32_t kMaxCopiesPerEngine = 8;
  const bool use_large_copy_grouping =
      std::all_of(size_list, size_list + num_entries,
                  [](size_t size) { return size >= kLargeCopyMinSize; });

  // Fan out body entries across multiple engines unless capped to 1.
  if (!max_engines || max_engines > 1) {
    if (coordinator->IsGfx125Plus() && total_sdma > 0 && dst_agent_list &&
        use_large_copy_grouping) {
      // gfx125+ copies at or above 1 GiB: pack up to eight copies per engine,
      // then move to the next engine. Smaller copies use the per-entry
      // multi-engine fan-out path below.
      uint32_t eng_mask = 0;
      DmaPreferredEngine(*this, *this, &eng_mask);

      uint32_t num_engines = rocr::os::Popcount(eng_mask);
      if (max_engines) num_engines = std::min(num_engines, max_engines);
      for (uint32_t d = 0; d < num_entries; ++d) {
        const uint32_t engine_slot =
            (d / kMaxCopiesPerEngine) % num_engines;
        const uint32_t eng_idx = NthSdmaEngine(eng_mask, engine_slot);
        lazy_ptr<core::Blit>& blit = GetBlitObject(eng_idx);
        if (blit->isSDMA()) {
          engines[d] = {static_cast<BlitSdmaBase*>((*blit).get()), eng_idx};
        }
      }
    } else if (dst_agent_list) {
      std::set<uint32_t> usedEngines;
      std::vector<uint32_t> unresolved;

      for (uint32_t d = 0; d < num_entries; ++d) {
        if (max_engines && usedEngines.size() >= max_engines) {
          unresolved.push_back(d);
          continue;
        }
        core::Agent* dst_agent = core::Agent::Convert(dst_agent_list[d]);
        uint32_t rec_mask = 0;
        DmaPreferredEngine(*dst_agent, *this, &rec_mask);
        int rec_eng = NthSdmaEngine(rec_mask, d);
        if (rec_eng) {
          lazy_ptr<core::Blit>& blit = GetBlitObject(rec_eng);
          if (blit->isSDMA()) {
            engines[d] = {static_cast<BlitSdmaBase*>((*blit).get()),
                          static_cast<uint32_t>(rec_eng)};
            usedEngines.insert(static_cast<uint32_t>(rec_eng));
          }
        } else {
          unresolved.push_back(d);
        }
      }

      for (uint32_t d : unresolved) {
        if (total_sdma == 0) continue;
        int picked = 0;
        for (uint32_t e = 0; e < total_sdma; ++e) {
          uint32_t candidate = BlitHostToDev + e;
          if (usedEngines.find(candidate) == usedEngines.end()) {
            picked = candidate;
            break;
          }
        }
        if (!picked)
          picked = BlitHostToDev + (d % total_sdma);
        lazy_ptr<core::Blit>& blit = GetBlitObject(picked);
        if (blit->isSDMA()) {
          engines[d] = {static_cast<BlitSdmaBase*>((*blit).get()),
                        static_cast<uint32_t>(picked)};
          usedEngines.insert(static_cast<uint32_t>(picked));
        }
      }
    }
  }

  *coord = FanOutEngine{coordinator, coord_idx};
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::DmaCopyFanOutOp(
    hsa_amd_memory_copy_op_type_t op,
    core::Signal& out_signal,
    std::vector<core::Signal*>& dep_signals,
    size_t num_entries,
    const void* const* src_list,
    void* const* dst_list,
    const hsa_agent_t* dst_agent_list,
    const size_t* size_list,
    uint32_t coord_engine,
    uint32_t max_engines,
    const size_t* dst_size_list) {
  if (profiling_enabled())
    out_signal.async_copy_agent(core::Agent::Convert(this->public_handle()));

  // Resolve per-entry SDMA engines.
  FanOutEngine coord{};
  std::vector<FanOutEngine> engines;
  const hsa_status_t resolved = ResolveFanOutEngines(num_entries, dst_agent_list, size_list,
                                                     coord_engine, max_engines, &coord, &engines);
  if (resolved != HSA_STATUS_SUCCESS) return resolved;
  BlitSdmaBase* const coordinator = coord.blit;
  const uint32_t coord_idx = coord.idx;

  if (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP && !coordinator->SwapSupported())
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  // Swap ops alignment validation
  if (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP) {
    const size_t kAlign = coordinator->IsGfx125Plus()
        ? SDMA_PKT_COPY_LINEAR_SWAP_GFX1250::kAlignment_  // 32
        : SDMA_PKT_COPY_LINEAR_SWAP::kAlignment_;         // 64
    for (uint32_t d = 0; d < num_entries; ++d) {
      if ((reinterpret_cast<uintptr_t>(dst_list[d]) & (kAlign - 1)) != 0 ||
          (reinterpret_cast<uintptr_t>(src_list[d]) & (kAlign - 1)) != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }

  // Reject asymmetric swaps before this op submits; the caller decomposes them.
  if (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP && dst_size_list != nullptr) {
    for (uint32_t d = 0; d < num_entries; ++d) {
      if (dst_size_list[d] != size_list[d] && !engines[d].blit->NativeAsymmetricSwapSupported())
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }

  const bool is_indirect =
      (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC) ||
      (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST) ||
      (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST);

  if (is_indirect && !coordinator->IndirectCopySupported())
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  bool requires_multi_packet = false;
  if (is_indirect) {
    const size_t max_single_copy = coordinator->MaxSingleLinearCopySize();
    for (uint32_t d = 0; d < num_entries; ++d) {
      if (size_list[d] > max_single_copy) {
        requires_multi_packet = true;
        break;
      }
    }
  }

  const char* op_name =
      (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP) ? "Swap" :
      is_indirect ? "Indirect" : "Copy";

  // Indirect copies that can't chunk a >max entry are rejected: the indirect
  // packet has no offset field, so the classic body has no indirect variant.
  if (requires_multi_packet) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  const bool fused = coordinator->IsGfx125Plus();

  // The rendezvous decrement has no non-atomic variant, so every engine this
  // call uses needs the 64-bit platform atomic, not only the coordinator's.
  if (fused) {
    bool all_atomic = coordinator->PlatformAtomicSupport();
    for (uint32_t d = 0; all_atomic && d < num_entries; ++d)
      all_atomic = engines[d].blit->PlatformAtomicSupport();
    if (!all_atomic) {
      LogPrint(HSA_AMD_LOG_FLAG_SDMA,
               "SDMA FanOut(%s): refused, gfx125+ fan-out needs 64-bit platform atomics "
               "on every participating engine",
               op_name);
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }

  const bool need_prologue = !fused || profiling_enabled();

  // Derive indirection flags from op for SubmitBodies.
  const bool ind_src = (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC) ||
                       (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST);
  const bool ind_dst = (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST) ||
                       (op == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST);

  // --- Signal allocation ---
  core::unique_signal_ptr prologue_signal;
  if (need_prologue) {
    prologue_signal.reset(new core::DefaultSignal(1));
    if (!prologue_signal->IsValid()) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Body deps:
  // - gfx125+ with profiling: first body packet waits on prologue_signal.
  // - gfx125+ without profiling: first body packet waits on user dep_signals directly.
  // - classic: bodies poll prologue_signal + user deps (classic only reads [0]).
  std::vector<core::Signal*> body_deps;
  if (need_prologue) {
    if (fused) {
      body_deps.push_back(prologue_signal.get());
    } else {
      body_deps.reserve(1 + dep_signals.size());
      body_deps.push_back(prologue_signal.get());
      body_deps.insert(body_deps.end(), dep_signals.begin(), dep_signals.end());
    }
  } else {
    body_deps = dep_signals;
  }

  // --- Group entries by engine ---
  std::map<uint32_t, std::vector<uint32_t>> engine_groups;
  for (uint32_t d = 0; d < num_entries; ++d)
    engine_groups[engines[d].idx].push_back(d);

  // The caller's completion signal is shared by every operation of a batch and
  // is initialised to the operation count, so this operation may only decrement
  // it, exactly once, at the end. The engines therefore rendezvous on signals
  // this operation owns.
  //
  // With platform atomics one counter initialised to the group count serves all
  // groups. Without them the engine has no decrement packet, so each group
  // fences a signal of its own to 0 and the epilogue polls every one of them.
  const bool use_body_signals = !fused && !coordinator->PlatformAtomicSupport();
  const size_t num_groups = engine_groups.size();

  // On the fused path the coordinator never waits on its own contribution: its
  // body packets carry no rendezvous SIGNAL and its epilogue follows them
  // in-order on the same ring. Only the groups on other engines decrement the
  // rendezvous counter, so the counter is sized to those groups alone. This
  // also keeps an inline SIGNAL and a poll of the same address from ever
  // becoming adjacent packets on one ring.
  const size_t num_remote_groups =
      num_groups - (engine_groups.count(coord_idx) ? 1 : 0);

  // A lone engine group with no epilogue to emit needs no rendezvous: its final
  // body packet already carries the one permitted decrement. The classic path
  // always emits an epilogue, so it always rendezvous.
  const bool need_rendezvous = !fused || num_groups > 1 ||
                               coordinator->FanOutEpilogueRequired(out_signal);

  std::vector<core::unique_signal_ptr> rendezvous_signal_ptrs;
  std::vector<core::Signal*> rendezvous_signals;
  if (need_rendezvous) {
    const size_t count = use_body_signals ? num_groups : 1;
    const hsa_signal_value_t initial_value =
        use_body_signals ? 1
                         : static_cast<hsa_signal_value_t>(
                               fused ? num_remote_groups : num_groups);
    rendezvous_signal_ptrs.reserve(count);
    rendezvous_signals.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      rendezvous_signal_ptrs.emplace_back(new core::DefaultSignal(initial_value));
      if (!rendezvous_signal_ptrs.back()->IsValid())
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      rendezvous_signals.push_back(rendezvous_signal_ptrs.back().get());
    }
  }

  // Each submission below rings its engine's doorbell before it returns, so as
  // soon as one of them succeeds its packets are visible to that engine and the
  // engine may write the signal value locations they name. A later submission
  // failure must not destroy those signals: the engine would then write into
  // freed and possibly recycled memory and silently corrupt an unrelated
  // signal. Leak the signals on that path instead. They are small, and the
  // operation has already failed.
  //
  // Declared after the owning pointers so that it is destroyed before them.
  bool packets_live = false;
  MAKE_NAMED_SCOPE_GUARD(leakLiveSignals, [&]() {
    if (!packets_live) return;
    for (auto& rp : rendezvous_signal_ptrs) rp.release();
    prologue_signal.release();
  });

  // Drives a fused prologue to 0 once the caller's dependencies reach 0. On
  // profiled gfx125+ it is the only gate in front of the bodies, so it must
  // be neither released early nor left at 1.
  auto release_prologue_after_deps = [&]() noexcept {
    if (!fused || !prologue_signal) return;
    struct DepRelease {
      std::atomic<size_t> remaining;
      core::Signal* prologue;
    };
    try {
      std::vector<core::Signal*> pending_deps;
      for (core::Signal* s : dep_signals)
        if (s->LoadRelaxed() != 0) pending_deps.push_back(s);
      if (pending_deps.empty()) {
        prologue_signal->StoreRelease(0);
        return;
      }
      auto* rel = new DepRelease{{pending_deps.size()}, prologue_signal.get()};
      for (core::Signal* s : pending_deps) {
        core::Runtime::runtime_singleton_->SetAsyncSignalHandler(
            core::Signal::Convert(s), HSA_SIGNAL_CONDITION_EQ, 0,
            [](hsa_signal_value_t, void* arg) -> bool {
              auto* r = reinterpret_cast<DepRelease*>(arg);
              if (r->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                r->prologue->StoreRelease(0);
                delete r;
              }
              return false;
            },
            reinterpret_cast<void*>(rel));
      }
    } catch (...) {
      // No memory for the deferred release: wait for the deps on this thread.
      for (core::Signal* s : dep_signals)
        s->WaitRelaxed(HSA_SIGNAL_CONDITION_EQ, 0, -1, HSA_WAIT_STATE_BLOCKED);
      prologue_signal->StoreRelease(0);
    }
  };

  // A later submission failure must not stall engines that already queued
  // bodies waiting on the prologue signal. The lost prologue also polled the
  // caller's dependencies, so releasing it immediately would let queued
  // bodies run before those deps are satisfied; release_prologue_after_deps
  // defers that release until the deps actually reach 0.
  auto fail = [&](hsa_status_t err) {
    if (!packets_live) return err;
    release_prologue_after_deps();
    LogPrint(HSA_AMD_LOG_FLAG_SDMA,
             "SDMA FanOut: error %d after the first submission, leaking %zu signal(s)",
             static_cast<int>(err), rendezvous_signal_ptrs.size() + (prologue_signal ? 1 : 0));
    return err;
  };

  hsa_status_t stat;

  // A batch copy with dependencies charges the op's reservations up front (see
  // SdmaRingBudget), so an op whose ring space could wait on a POLL of the same
  // call is refused with nothing queued.
  SdmaRingBudget* budget = SdmaRingBudget::Current();
  std::vector<std::pair<const BlitSdmaBase*, uint64_t>> reservations;
  uint64_t reserve_bytes = 0;
  bool admitted = false;
  // Populated only for an engine group whose share needed more than one
  // reservation (see PlanEngineRingSplit); keyed by engine index. Every
  // sub-vector is a consecutive slice of that engine's original entry order.
  std::map<uint32_t, std::vector<std::vector<uint32_t>>> split_plans;
  MAKE_SCOPE_GUARD([&]() {
    if (admitted) budget->Settle();
  });
  auto admit = [&]() {
    if (budget == nullptr) return HSA_STATUS_SUCCESS;
    if (!budget->Admit(reservations)) {
      LogPrint(HSA_AMD_LOG_FLAG_SDMA,
               "SDMA FanOut(%s): refused, its ring space could wait on a dependency of the call",
               op_name);
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
    admitted = true;
    return HSA_STATUS_SUCCESS;
  };

  if (fused) {
    // === gfx125+ WaitSignal path (1 doorbell for coordinator) ===

    core::Signal* const rendezvous =
        need_rendezvous ? rendezvous_signals[0] : nullptr;
    core::Signal& group_signal = rendezvous ? *rendezvous : out_signal;

    // Gather coordinator group entries.
    std::vector<void*> coord_dsts;
    std::vector<const void*> coord_srcs;
    std::vector<size_t> coord_sizes_a, coord_sizes_b;
    {
      auto it = engine_groups.find(coord_idx);
      if (it != engine_groups.end()) {
        const auto& idxs = it->second;
        coord_dsts.reserve(idxs.size());
        coord_srcs.reserve(idxs.size());
        coord_sizes_a.reserve(idxs.size());
        coord_sizes_b.reserve(idxs.size());
        for (uint32_t d : idxs) {
          coord_dsts.push_back(dst_list[d]);
          coord_srcs.push_back(src_list[d]);
          coord_sizes_a.push_back(size_list[d]);
          coord_sizes_b.push_back(dst_size_list ? dst_size_list[d] : size_list[d]);
        }
      }
    }

    // Size every group before the first doorbell, so a ring-capacity failure
    // fails the op with nothing queued. With no dep_signals a share that
    // overflows one reservation is split and queued as several sequential
    // same-ring calls on that engine instead of refusing the call.
    for (const auto& grp : engine_groups) {
      if (grp.first == coord_idx) continue;
      BlitSdmaBase* grp_blit = engines[grp.second[0]].blit;
      stat = grp_blit->SubmitBodies(
          op, dst_list, src_list, size_list, grp.second, ind_src, ind_dst, body_deps,
          group_signal, nullptr, dst_size_list, true, &reserve_bytes);
      if (stat == HSA_STATUS_SUCCESS) {
        reservations.emplace_back(grp_blit, reserve_bytes);
        continue;
      }
      if (stat != HSA_STATUS_ERROR_OUT_OF_RESOURCES || !dep_signals.empty() ||
          !PlanEngineRingSplit(grp_blit, op, dst_list, src_list, size_list, grp.second, ind_src,
                               ind_dst, body_deps, group_signal, dst_size_list,
                               &split_plans[grp.first]))
        return stat;
      for (const auto& chunk : split_plans[grp.first]) {
        uint64_t chunk_reserve = 0;
        stat = grp_blit->SubmitBodies(op, dst_list, src_list, size_list, chunk, ind_src, ind_dst,
                                      body_deps, group_signal, nullptr, dst_size_list, true,
                                      &chunk_reserve);
        if (stat != HSA_STATUS_SUCCESS) return stat;
        reservations.emplace_back(grp_blit, chunk_reserve);
      }
    }

    // A profiled call always decomposes: its bodies WAIT on prologue_signal,
    // so the prologue must be queued, on its own doorbell, before any body
    // that waits on it. Otherwise this tries the single packed submission
    // first and falls back only when the coordinator's own share does not
    // fit one reservation.
    bool decomposed = !split_plans.empty() || need_prologue;
    const auto coord_grp = engine_groups.find(coord_idx);
    if (!decomposed) {
      stat = coordinator->SubmitFusedCoordinator(
          dep_signals, out_signal, prologue_signal.get(), rendezvous,
          static_cast<uint32_t>(num_remote_groups), op, coord_dsts, coord_srcs, coord_sizes_a,
          coord_sizes_b, ind_src, ind_dst, body_deps, true, &reserve_bytes);
      if (stat == HSA_STATUS_SUCCESS) {
        reservations.emplace_back(coordinator, reserve_bytes);
      } else if (stat == HSA_STATUS_ERROR_OUT_OF_RESOURCES && dep_signals.empty()) {
        decomposed = true;
      } else {
        return stat;
      }
    }
    // The coordinator's own body packets complete this op directly only when
    // no epilogue follows (the lone group, nothing allocated to rendezvous
    // on); otherwise the epilogue, next in ring order, is this group's
    // completion and these packets must touch neither out_signal nor the
    // rendezvous counter, which is sized to the remote groups alone.
    const bool coord_completes = (rendezvous == nullptr);
    if (decomposed) {
      if (need_prologue) {
        stat = coordinator->SubmitPrologue(dep_signals, out_signal, *prologue_signal, true, true,
                                           &reserve_bytes);
        if (stat != HSA_STATUS_SUCCESS) return stat;
        reservations.emplace_back(coordinator, reserve_bytes);
      }
      if (coord_grp != engine_groups.end()) {
        stat = coordinator->SubmitBodies(
            op, dst_list, src_list, size_list, coord_grp->second, ind_src, ind_dst, body_deps,
            out_signal, nullptr, dst_size_list, true, &reserve_bytes);
        if (stat == HSA_STATUS_SUCCESS) {
          reservations.emplace_back(coordinator, reserve_bytes);
        } else {
          if (stat != HSA_STATUS_ERROR_OUT_OF_RESOURCES || !dep_signals.empty() ||
              !PlanEngineRingSplit(coordinator, op, dst_list, src_list, size_list,
                                   coord_grp->second, ind_src, ind_dst, body_deps, out_signal,
                                   dst_size_list, &split_plans[coord_idx]))
            return stat;
          for (const auto& chunk : split_plans[coord_idx]) {
            uint64_t chunk_reserve = 0;
            stat = coordinator->SubmitBodies(op, dst_list, src_list, size_list, chunk, ind_src,
                                             ind_dst, body_deps, out_signal, nullptr,
                                             dst_size_list, true, &chunk_reserve);
            if (stat != HSA_STATUS_SUCCESS) return stat;
            reservations.emplace_back(coordinator, chunk_reserve);
          }
        }
      }
      if (rendezvous) {
        stat = coordinator->SubmitEpilogue(out_signal, rendezvous_signals, true, &reserve_bytes);
        if (stat != HSA_STATUS_SUCCESS) return stat;
        reservations.emplace_back(coordinator, reserve_bytes);
      }
    }
    stat = admit();
    if (stat != HSA_STATUS_SUCCESS) return stat;

    // Queues one engine group, as planned chunks when split_plans has it;
    // only the last chunk completes, by the rule @p completes describes.
    auto submit_group = [&](uint32_t eng, const std::vector<uint32_t>& idxs, BlitSdmaBase* blit,
                            core::Signal& target, bool completes) -> hsa_status_t {
      const auto plan_it = split_plans.find(eng);
      const size_t num_chunks = plan_it != split_plans.end() ? plan_it->second.size() : 1;
      LogPrint(HSA_AMD_LOG_FLAG_SDMA,
               "SDMA FanOut(%s) Bodies: engine %02u, entries=%zu, chunks=%zu, "
               "completion_signal=0x%zx, rendezvous_signal=%p",
               op_name, eng, idxs.size(), num_chunks,
               core::Signal::Convert(&out_signal).handle, rendezvous);
      if (plan_it == split_plans.end()) {
        return blit->SubmitBodies(op, dst_list, src_list, size_list, idxs, ind_src, ind_dst,
                                  body_deps, target, nullptr, dst_size_list,
                                  /*size_check_only=*/false, /*reserve_bytes=*/nullptr,
                                  /*emit_completion=*/completes);
      }
      const std::vector<std::vector<uint32_t>>& chunks = plan_it->second;
      for (size_t c = 0; c < chunks.size(); ++c) {
        const bool last_chunk = c + 1 == chunks.size();
        const hsa_status_t s = blit->SubmitBodies(
            op, dst_list, src_list, size_list, chunks[c], ind_src, ind_dst, body_deps, target,
            nullptr, dst_size_list, /*size_check_only=*/false, /*reserve_bytes=*/nullptr,
            /*emit_completion=*/completes && last_chunk);
        if (s != HSA_STATUS_SUCCESS) return s;
      }
      return HSA_STATUS_SUCCESS;
    };

    if (decomposed && need_prologue) {
      LogPrint(HSA_AMD_LOG_FLAG_SDMA,
               "SDMA FanOut(%s) Prologue: coordinator %02u, completion_signal=0x%zx, "
               "prologue_signal=%p",
               op_name, coord_idx, core::Signal::Convert(&out_signal).handle,
               prologue_signal.get());
      stat = coordinator->SubmitPrologue(dep_signals, out_signal, *prologue_signal, true);
      if (stat != HSA_STATUS_SUCCESS) return fail(stat);
      packets_live = true;
    }

    // Submit non-coordinator engine bodies first (they start working while
    // the coordinator's poll/epilogue waits for them).
    for (const auto& grp : engine_groups) {
      if (grp.first == coord_idx) continue;
      stat = submit_group(grp.first, grp.second, engines[grp.second[0]].blit, group_signal, true);
      if (stat != HSA_STATUS_SUCCESS) return fail(stat);
      packets_live = true;
    }

    if (decomposed) {
      if (coord_grp != engine_groups.end()) {
        stat = submit_group(coord_idx, coord_grp->second, coordinator, out_signal, coord_completes);
        if (stat != HSA_STATUS_SUCCESS) return fail(stat);
        packets_live = true;
      }
      if (rendezvous) {
        LogPrint(HSA_AMD_LOG_FLAG_SDMA,
                 "SDMA FanOut(%s) Epilogue: coordinator %02u, completion_signal=0x%zx, "
                 "rendezvous_signal=%p",
                 op_name, coord_idx, core::Signal::Convert(&out_signal).handle, rendezvous);
        stat = coordinator->SubmitEpilogue(out_signal, rendezvous_signals);
        if (stat != HSA_STATUS_SUCCESS) return fail(stat);
        packets_live = true;
      }
    } else {
      // Coordinator: prologue + coord bodies + epilogue in one doorbell.
      LogPrint(HSA_AMD_LOG_FLAG_SDMA,
               "SDMA FanOut(%s) Coordinator: engine %02u, coord_entries=%zu, "
               "other_groups=%zu, completion_signal=0x%zx, prologue_signal=%p, "
               "rendezvous_signal=%p",
               op_name, coord_idx, coord_dsts.size(), num_remote_groups,
               core::Signal::Convert(&out_signal).handle,
               prologue_signal ? prologue_signal.get() : nullptr, rendezvous);
      stat = coordinator->SubmitFusedCoordinator(
          dep_signals, out_signal,
          prologue_signal.get(), rendezvous,
          static_cast<uint32_t>(num_remote_groups),
          op, coord_dsts, coord_srcs, coord_sizes_a, coord_sizes_b,
          ind_src, ind_dst, body_deps);
      if (stat != HSA_STATUS_SUCCESS) return fail(stat);
      packets_live = true;
    }

  } else {
    // === Classic path (gfx942 etc.): separate prologue/bodies/epilogue ===

    // Size every group before the prologue rings, as on the fused path. With
    // no dep_signals a share that overflows one reservation is split and
    // queued as several sequential same-ring calls on that engine instead of
    // refusing the call.
    {
      size_t size_grp_idx = 0;
      for (const auto& grp : engine_groups) {
        BlitSdmaBase* grp_blit = engines[grp.second[0]].blit;
        core::Signal* size_group_sig =
            use_body_signals ? rendezvous_signals[size_grp_idx] : rendezvous_signals[0];
        stat = grp_blit->SubmitBodies(
            op, dst_list, src_list, size_list, grp.second, ind_src, ind_dst, body_deps,
            *size_group_sig, nullptr, dst_size_list, true, &reserve_bytes);
        if (stat == HSA_STATUS_SUCCESS) {
          reservations.emplace_back(grp_blit, reserve_bytes);
        } else {
          if (stat != HSA_STATUS_ERROR_OUT_OF_RESOURCES || !dep_signals.empty() ||
              !PlanEngineRingSplit(grp_blit, op, dst_list, src_list, size_list, grp.second,
                                   ind_src, ind_dst, body_deps, *size_group_sig, dst_size_list,
                                   &split_plans[grp.first]))
            return stat;
          for (const auto& chunk : split_plans[grp.first]) {
            uint64_t chunk_reserve = 0;
            stat = grp_blit->SubmitBodies(op, dst_list, src_list, size_list, chunk, ind_src,
                                          ind_dst, body_deps, *size_group_sig, nullptr,
                                          dst_size_list, true, &chunk_reserve);
            if (stat != HSA_STATUS_SUCCESS) return stat;
            reservations.emplace_back(grp_blit, chunk_reserve);
          }
        }
        ++size_grp_idx;
      }
      if (budget != nullptr) {
        if (need_prologue) {
          stat = coordinator->SubmitPrologue(dep_signals, out_signal, *prologue_signal, fused, true,
                                             &reserve_bytes);
          if (stat != HSA_STATUS_SUCCESS) return stat;
          reservations.emplace_back(coordinator, reserve_bytes);
        }
        stat = coordinator->SubmitEpilogue(out_signal, rendezvous_signals, true, &reserve_bytes);
        if (stat != HSA_STATUS_SUCCESS) return stat;
        reservations.emplace_back(coordinator, reserve_bytes);
      }
      stat = admit();
      if (stat != HSA_STATUS_SUCCESS) return stat;
    }

    // Prologue
    if (need_prologue) {
      LogPrint(HSA_AMD_LOG_FLAG_SDMA,
               "SDMA FanOut(%s) Prologue: coordinator %02u, num_entries=%zu, "
               "use_body_signals=%d, completion_signal=0x%zx, prologue_signal=0x%zx",
               op_name, coord_idx, num_entries, use_body_signals,
               core::Signal::Convert(&out_signal).handle,
               core::Signal::Convert(prologue_signal.get()).handle);
      stat = coordinator->SubmitPrologue(dep_signals, out_signal,
                                         *prologue_signal, fused);
      if (stat != HSA_STATUS_SUCCESS) return stat;
      packets_live = true;
    }

    // Bodies: one SubmitBodies call per engine group, or several sequential
    // same-ring calls when PlanEngineRingSplit found the group needs it. Each
    // group completes on a rendezvous signal, never on the caller's
    // completion signal; only the last chunk of a split group emits it.
    size_t grp_idx = 0;
    for (const auto& grp : engine_groups) {
      const std::vector<uint32_t>& idxs = grp.second;
      core::Signal* group_sig =
          use_body_signals ? rendezvous_signals[grp_idx] : rendezvous_signals[0];
      core::Signal* body_sig = use_body_signals ? group_sig : nullptr;
      const auto plan_it = split_plans.find(grp.first);
      const size_t num_chunks = plan_it != split_plans.end() ? plan_it->second.size() : 1;
      LogPrint(HSA_AMD_LOG_FLAG_SDMA,
               "SDMA FanOut(%s) Bodies: engine %02u, entries=%zu, chunks=%zu, "
               "completion_signal=0x%zx, rendezvous_signal=%p",
               op_name, grp.first, idxs.size(), num_chunks,
               core::Signal::Convert(&out_signal).handle,
               group_sig);
      if (plan_it == split_plans.end()) {
        stat = engines[idxs[0]].blit->SubmitBodies(
            op, dst_list, src_list, size_list, idxs,
            ind_src, ind_dst, body_deps, *group_sig, body_sig, dst_size_list);
        if (stat != HSA_STATUS_SUCCESS) return fail(stat);
        packets_live = true;
        ++grp_idx;
        continue;
      }
      const std::vector<std::vector<uint32_t>>& chunks = plan_it->second;
      for (size_t c = 0; c < chunks.size(); ++c) {
        const bool last_chunk = c + 1 == chunks.size();
        stat = engines[idxs[0]].blit->SubmitBodies(
            op, dst_list, src_list, size_list, chunks[c],
            ind_src, ind_dst, body_deps, *group_sig, body_sig, dst_size_list,
            /*size_check_only=*/false, /*reserve_bytes=*/nullptr, /*emit_completion=*/last_chunk);
        if (stat != HSA_STATUS_SUCCESS) return fail(stat);
        packets_live = true;
      }
      ++grp_idx;
    }

    // Epilogue
    LogPrint(HSA_AMD_LOG_FLAG_SDMA,
             "SDMA FanOut(%s) Epilogue: coordinator %02u, completion_signal=0x%zx, "
             "rendezvous_signals=%zu",
             op_name, coord_idx, core::Signal::Convert(&out_signal).handle,
             rendezvous_signals.size());
    stat = coordinator->SubmitEpilogue(out_signal, rendezvous_signals);
    if (stat != HSA_STATUS_SUCCESS) return fail(stat);
    packets_live = true;
  }

  // --- Async cleanup: destroy the signals this operation owns when it ends ---
  // Every packet is already queued, so the op itself succeeded; a failure here
  // only leaks prologue_signal/rendezvous_signal_ptrs (leakLiveSignals above
  // still owns that release) and must not fail the call.
  try {
    struct CleanupCtx {
      core::Signal* prologue = nullptr;
      std::vector<core::Signal*> rendezvous;
    };
    auto ctx = std::make_unique<CleanupCtx>();
    ctx->rendezvous.reserve(rendezvous_signal_ptrs.size());

    // Mirror the pointers before releasing: if reserve() throws, leakLiveSignals
    // is still armed and leaks them safely on unwind instead of destroying them.
    if (prologue_signal) ctx->prologue = prologue_signal.get();
    for (auto& rp : rendezvous_signal_ptrs) ctx->rendezvous.push_back(rp.get());
    if (prologue_signal) prologue_signal.release();
    for (auto& rp : rendezvous_signal_ptrs) rp.release();
    leakLiveSignals.Dismiss();

    if (ctx->prologue || !ctx->rendezvous.empty()) {
      core::Runtime::runtime_singleton_->SetAsyncSignalHandler(
          core::Signal::Convert(&out_signal),
          HSA_SIGNAL_CONDITION_EQ, 0,
          [](hsa_signal_value_t, void* arg) -> bool {
            auto* c = reinterpret_cast<CleanupCtx*>(arg);
            if (c->prologue) c->prologue->DestroySignal();
            for (auto* s : c->rendezvous) s->DestroySignal();
            delete c;
            return false;
          },
          reinterpret_cast<void*>(ctx.get()));
      ctx.release();
    }
  } catch (...) {
    LogPrint(HSA_AMD_LOG_FLAG_SDMA, "SDMA FanOut: cleanup not registered, leaking signals");
  }

  return HSA_STATUS_SUCCESS;
}

// Formats a destination pointer list for SDMA debug logging. Only called from
// within LogPrint (guarded by the log flag), so it costs nothing when SDMA
// logging is disabled. Caps the output so a large fan-out cannot flood the log.
static std::string FormatDstList(void* const* dsts, size_t num) {
  constexpr size_t kMaxShown = 16;
  std::string out = "[";
  const size_t shown = std::min(num, kMaxShown);
  char buf[32];
  for (size_t i = 0; i < shown; ++i) {
    snprintf(buf, sizeof(buf), "%s%p", i ? ", " : "", dsts[i]);
    out += buf;
  }
  if (num > kMaxShown) out += ", ...";
  out += "]";
  return out;
}

bool GpuAgent::PrefersSdmaBlit() const {
  // User SDMA queues are unsupported on gfx1013.
  bool use_sdma = supported_isas()[0]->GetVersion() != std::make_tuple(10, 1, 3);

  const Flag::SDMA_OVERRIDE sdma_override =
      core::Runtime::runtime_singleton_->flag().enable_sdma();
  if (sdma_override != Flag::SDMA_DEFAULT) use_sdma = (sdma_override == Flag::SDMA_ENABLE);

  return use_sdma && (HSA_PROFILE_BASE == profile_);
}

uint32_t GpuAgent::MaxBroadcastDestinations() const {
  // No engine can service a broadcast when SDMA is unavailable and the
  // compute-shader fallback isn't built for this generation.
  if (!PrefersSdmaBlit() && !IsShaderAvailable("BroadcastCopy")) return 0;

  // Neither routing caps the destination count below the API's own limit:
  // both split an oversized request rather than refuse it. The v2 op's
  // size_t count is still bounded by this v1-derived ceiling.
  return std::numeric_limits<decltype(hsa_amd_memory_copy_op_t::num_entries)>::max();
}

hsa_status_t GpuAgent::DmaCopyBroadcast(
    const core::AmdMemoryCopyOpInternal& op,
    std::vector<core::Signal*>& dep_signals) {

  core::Signal* out_signal_obj = core::Signal::Convert(op.completion_signal);
  core::Signal& out_signal = *out_signal_obj;

  const size_t num_entries = op.num_entries;

  // Size thresholds for multi-destination copy path selection.
  // kMulticastMaxSize: gfx125+ multicast/fan-out crossover (256 KB).
  //   At/below this the single-engine multicast packet wins. Above it,
  //   DmaCopyFanOutOp uses per-entry multi-engine fan-out below 1 GiB and
  //   packs up to eight copies per engine at or above 1 GiB.
  // kB2BMinSize/kB2BMaxSize: per-copy size window for linearB2B on non-gfx125+.
  //   Below kB2BMinSize the broadcast packet (2-dst) is used instead; above
  //   kB2BMaxSize fan-out parallelises across engines. Kept consistent with
  //   DmaCopyMulti and independent of the gfx125+ multicast threshold.
  constexpr size_t kMulticastMaxSize = kBcastMulticastMaxSize;
  constexpr size_t kB2BMinSize = kLinearB2BMinSize;
  constexpr size_t kB2BMaxSize = kLinearB2BMaxSize;

  // Try HW broadcast/multicast or linearB2B on one engine.
  {
    lazy_ptr<core::Blit>& blit = GetBlitObject(BlitHostToDev);
    if (blit->isSDMA()) {
      BlitSdmaBase* sdma_blit = static_cast<BlitSdmaBase*>((*blit).get());

      // Common to every submission path below.
      if (profiling_enabled())
        out_signal.async_copy_agent(core::Agent::Convert(this->public_handle()));

      if (sdma_blit->IsGfx125Plus()) {
        // gfx125+: multicast for copies <= 256 KB. Below this threshold the
        // single-engine multicast packet matches or beats fan-out (saves
        // per-destination signal overhead). Above it, the single engine's
        // serialised writes become the bottleneck, so fan-out across multiple
        // SDMA engines wins on aggregate bandwidth.
        // HSA_SDMA_MULTICAST: 1=force on, 0=force off, unset=auto (threshold).
        //
        // The multicast packet addresses at most kMaxMulticastDsts
        // destinations, so a broadcast with more than that takes fan-out
        // instead of being rejected for a request the agent can still
        // complete. Without this guard the accepted destination count would
        // depend on the transfer size, since only copies at or under the
        // threshold take the multicast route at all.
        const auto mc_flag = core::Runtime::runtime_singleton_->flag().sdma_multicast();
        const bool use_multicast =
            (num_entries <= BlitSdmaBase::kMaxMulticastDsts) &&
            ((mc_flag == Flag::SDMA_ENABLE) ||
             (mc_flag == Flag::SDMA_DEFAULT && op.size <= kMulticastMaxSize));
        if (use_multicast) {
          // SubmitLinearCopyMulticastCommand picks the WaitSignal packet
          // when profiling is off and the timestamp-capable plain packet when on.
          std::vector<void*> dsts(op.dst_list, op.dst_list + num_entries);
          LogPrint(HSA_AMD_LOG_FLAG_SDMA,
                   "SDMA Multicast engine %02u, src=%p, num_entries=%zu, size=%zu, "
                   "dsts=%s, dep_signal=0x%zx, completion_signal=0x%zx",
                   BlitHostToDev, op.src, num_entries, op.size,
                   FormatDstList(op.dst_list, num_entries).c_str(),
                   dep_signals.empty() ? 0 : core::Signal::Convert(dep_signals[0]).handle,
                   core::Signal::Convert(out_signal_obj).handle);
          return sdma_blit->SubmitLinearCopyMulticastCommand(
              dsts, op.src, op.size, dep_signals, out_signal, profiling_enabled());
        }
        // Larger than the multicast limit: fall through to fan-out below.
      } else {
        // Non-gfx125+: linearB2B for [16KB, 64KB], broadcast for < 16KB,
        // else fall through to fan-out which parallelises across engines.
        // HSA_SDMA_LINEAR_B2B: 1=force B2B, 0=force broadcast, unset=auto
        // (kept consistent with DmaCopyMulti, which honors the same override).
        const auto b2b_flag = core::Runtime::runtime_singleton_->flag().sdma_linear_b2b();
        const bool use_linear_b2b = (b2b_flag == Flag::SDMA_ENABLE) ||
            (b2b_flag == Flag::SDMA_DEFAULT && op.size >= kB2BMinSize &&
             op.size <= kB2BMaxSize);

        if (use_linear_b2b) {
          LogPrint(HSA_AMD_LOG_FLAG_SDMA,
                   "SDMA linearB2B engine %02u, src=%p, num_entries=%zu, size=%zu, "
                   "dsts=%s, dep_signal=0x%zx, completion_signal=0x%zx",
                   BlitHostToDev, op.src, num_entries, op.size,
                   FormatDstList(op.dst_list, num_entries).c_str(),
                   dep_signals.empty() ? 0 : core::Signal::Convert(dep_signals[0]).handle,
                   core::Signal::Convert(out_signal_obj).handle);
          std::vector<const void*> srcs(num_entries, op.src);
          std::vector<size_t> sizes(num_entries, op.size);
          return DmaCopyFanOutOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, out_signal,
                                 dep_signals, num_entries, srcs.data(),
                                 op.dst_list, nullptr, sizes.data(),
                                 BlitHostToDev, 1);
        }

        if (sdma_blit->BroadcastSupported() && op.size < kB2BMinSize) {
          LogPrint(HSA_AMD_LOG_FLAG_SDMA,
                   "SDMA Broadcast engine %02u, src=%p, num_entries=%zu, size=%zu, "
                   "dsts=%s, dep_signal=0x%zx, completion_signal=0x%zx",
                   BlitHostToDev, op.src, num_entries, op.size,
                   FormatDstList(op.dst_list, num_entries).c_str(),
                   dep_signals.empty() ? 0 : core::Signal::Convert(dep_signals[0]).handle,
                   core::Signal::Convert(out_signal_obj).handle);
          std::vector<void*> dsts(op.dst_list, op.dst_list + num_entries);
          const hsa_status_t bcast = sdma_blit->SubmitLinearCopyBroadcastCommand(
              dsts, op.src, op.size, dep_signals, out_signal);
          // INVALID_ARGUMENT for a non-zero size: no shared packet fits this destination pair and
          // nothing was queued. Fan-out serves it only with SDMA atomics; without them its epilogue
          // completes the batch-shared signal with an absolute value computed at submission.
          if (bcast != HSA_STATUS_ERROR_INVALID_ARGUMENT || op.size == 0 ||
              !sdma_blit->PlatformAtomicSupport())
            return bcast;
        }
      }
    }
  }

  // Fall back to fan-out: expand broadcast into per-entry arrays.
  std::vector<const void*> srcs(num_entries, op.src);
  std::vector<size_t> sizes(num_entries, op.size);

  return DmaCopyFanOutOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, out_signal, dep_signals,
                         num_entries, srcs.data(), op.dst_list,
                         op.dst_agent_list, sizes.data());
}


bool GpuAgent::LinearEntriesUseB2B(const core::AmdMemoryCopyOpInternal& op) {
  const auto b2b_flag = core::Runtime::runtime_singleton_->flag().sdma_linear_b2b();
  for (size_t e = 0; e < op.num_entries; e++) {
    if (b2b_flag != Flag::SDMA_ENABLE &&
        !(b2b_flag == Flag::SDMA_DEFAULT && op.size_list[e] >= kLinearB2BMinSize &&
          op.size_list[e] <= kLinearB2BMaxSize))
      return false;
  }
  return true;
}

bool GpuAgent::BroadcastMayFanOut(const core::AmdMemoryCopyOpInternal& op) {
  // Mirrors DmaCopyBroadcast's route selection.
  lazy_ptr<core::Blit>& blit = GetBlitObject(BlitHostToDev);
  if (!blit->isSDMA()) return true;
  BlitSdmaBase* sdma_blit = static_cast<BlitSdmaBase*>((*blit).get());
  const Flag& flag = core::Runtime::runtime_singleton_->flag();
  if (sdma_blit->IsGfx125Plus()) {
    const auto mc_flag = flag.sdma_multicast();
    const bool use_multicast =
        (op.num_entries <= BlitSdmaBase::kMaxMulticastDsts) &&
        ((mc_flag == Flag::SDMA_ENABLE) ||
         (mc_flag == Flag::SDMA_DEFAULT && op.size <= kBcastMulticastMaxSize));
    return !use_multicast;
  }
  const auto b2b_flag = flag.sdma_linear_b2b();
  const bool use_linear_b2b = (b2b_flag == Flag::SDMA_ENABLE) ||
      (b2b_flag == Flag::SDMA_DEFAULT && op.size >= kLinearB2BMinSize &&
       op.size <= kLinearB2BMaxSize);
  if (use_linear_b2b) return false;
  if (!sdma_blit->BroadcastSupported() || op.size >= kLinearB2BMinSize) return true;
  // The broadcast packet serves the op unless a destination pair differs in its low address
  // bits; DmaCopyBroadcast then fans out only with platform atomics.
  if (op.size == 0 || !sdma_blit->PlatformAtomicSupport()) return false;
  constexpr size_t kMask = SDMA_PKT_COPY_LINEAR_BROADCAST::kDstAlignMask_;
  for (size_t i = 0; i + 1 < op.num_entries; i += 2) {
    if ((reinterpret_cast<uintptr_t>(op.dst_list[i]) & kMask) !=
        (reinterpret_cast<uintptr_t>(op.dst_list[i + 1]) & kMask))
      return true;
  }
  return false;
}

void GpuAgent::PrepareBatchOpEngines(const core::AmdMemoryCopyOpInternal& op, uint32_t index) {
  FanOutEngine coord{};
  std::vector<FanOutEngine> engines;
  switch (op.type) {
  case HSA_AMD_MEMORY_COPY_OP_LINEAR: {
    if (op.num_entries > 0) {
      // linearB2B runs on BlitHostToDev alone, which planning already created.
      if (!LinearEntriesUseB2B(op))
        (void)ResolveFanOutEngines(op.num_entries, op.dst_agent_list, op.size_list, 0, 0, &coord,
                                   &engines);
      return;
    }
    // Without a wait or signal, planning already created this op's engine.
    if (op.wait.function == HSA_AMD_MEMORY_COPY_WAIT_ALWAYS &&
        op.signal.operation == HSA_AMD_MEMORY_COPY_SIGNAL_NONE)
      return;
    // DmaCopyBatch rotates a wait/signal copy's engine by its op index.
    core::Agent* dst_agent = core::Agent::Convert(op.dst_agent);
    core::Agent* src_agent = core::Agent::Convert(op.src_agent);
    uint32_t rec_mask = 0;
    DmaPreferredEngine(*dst_agent, *src_agent, &rec_mask);
    int engine_offset = NthSdmaEngine(rec_mask, index);
    if (!engine_offset) {
      const bool is_h2d = (src_agent->device_type() == core::Agent::kAmdCpuDevice &&
                           dst_agent->device_type() == core::Agent::kAmdGpuDevice);
      engine_offset = is_h2d ? BlitHostToDev : BlitDevToHost;
    }
    if (ResolveDmaEngine(*dst_agent, *src_agent, true, &engine_offset) == HSA_STATUS_SUCCESS)
      (void)GetBlitObject(engine_offset)->isSDMA();
    return;
  }
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST: {
    if (!BroadcastMayFanOut(op)) return;
    const std::vector<size_t> sizes(op.num_entries, op.size);
    (void)ResolveFanOutEngines(op.num_entries, op.dst_agent_list, sizes.data(), 0, 0, &coord,
                               &engines);
    return;
  }
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP: {
    // A shader swap runs on BlitDevToDev, which planning already created.
    if (SwapUsesShaderBlit()) return;
    if (op.num_entries == 0) {
      const size_t size_arr[1] = {op.src_size};
      (void)ResolveFanOutEngines(1, &op.dst_agent, size_arr, 0, 0, &coord, &engines);
      return;
    }
    (void)ResolveFanOutEngines(op.num_entries, op.dst_agent_list, op.size_list, 0, 0, &coord,
                               &engines);
    return;
  }
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC:
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST:
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST: {
    if (op.num_entries == 0) {
      const size_t size_arr[1] = {op.size};
      (void)ResolveFanOutEngines(1, &op.dst_agent, size_arr, 0, 0, &coord, &engines);
      return;
    }
    (void)ResolveFanOutEngines(op.num_entries, op.dst_agent_list, op.size_list, 0, 0, &coord,
                               &engines);
    return;
  }
  default:
    // RECT resolved its engine during planning.
    return;
  }
}

bool GpuAgent::SwapUsesShaderBlit() {
  lazy_ptr<core::Blit>& sdma_blit = GetBlitObject(BlitHostToDev);
  BlitSdmaBase* const sdma_base = sdma_blit->isSDMA()
      ? static_cast<BlitSdmaBase*>((*sdma_blit).get())
      : nullptr;
  return sdma_base == nullptr || !(sdma_base->SwapSupported() || sdma_base->IsGfx125Plus());
}

hsa_status_t GpuAgent::DmaCopySwap(
    const core::AmdMemoryCopyOpInternal& op,
    std::vector<core::Signal*>& dep_signals) {

  core::Signal* out_signal_obj = core::Signal::Convert(op.completion_signal);
  core::Signal& out_signal = *out_signal_obj;

  // Route by capability: where SDMA has no usable swap sub-op, the shader
  // blit serves the op instead. gfx125+ reaches the swap packet through its
  // own condition and stays on the native path.
  if (SwapUsesShaderBlit())
    return DmaCopyBatchFallback(op, dep_signals);

  if (op.num_entries == 0) {
    const void* src_arr[1] = { op.src };
    void* dst_arr[1] = { op.dst };
    hsa_agent_t dst_agent_arr[1] = { op.dst_agent };
    size_t size_arr[1] = { op.src_size };
    size_t dst_size_arr[1] = { op.dst_size };
    return DmaCopyFanOutOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, out_signal,
                           dep_signals, 1,
                           src_arr, dst_arr, dst_agent_arr, size_arr,
                           /*coord_engine=*/0, /*max_engines=*/0, dst_size_arr);
  }

  // Multi-entry swaps are symmetric only.
  return DmaCopyFanOutOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, out_signal,
                         dep_signals, op.num_entries,
                         const_cast<const void* const*>(op.src_list),
                         op.dst_list, op.dst_agent_list, op.size_list);
}

hsa_status_t GpuAgent::DmaCopyIndirect(
    const core::AmdMemoryCopyOpInternal& op,
    std::vector<core::Signal*>& dep_signals) {

  core::Signal* out_signal_obj = core::Signal::Convert(op.completion_signal);
  core::Signal& out_signal = *out_signal_obj;

  // Each entry becomes a separate indirect packet routed to an SDMA engine by
  // DmaCopyFanOutOp; the packet's per-entry indirect mode is taken from op.type
  // (all entries in one HSA op share the same INDIRECT_{SRC,DST,SRCDST} kind).
  const auto op_type = static_cast<hsa_amd_memory_copy_op_type_t>(op.type);

  if (op.num_entries == 0) {
    // Single indirect transfer using the scalar fields.
    const void* src_arr[1] = { op.src };
    void* dst_arr[1] = { op.dst };
    hsa_agent_t dst_agent_arr[1] = { op.dst_agent };
    size_t size_arr[1] = { op.size };
    return DmaCopyFanOutOp(op_type, out_signal, dep_signals, 1,
                           src_arr, dst_arr, dst_agent_arr, size_arr);
  }

  return DmaCopyFanOutOp(op_type, out_signal, dep_signals, op.num_entries,
                         const_cast<const void* const*>(op.src_list),
                         op.dst_list, op.dst_agent_list, op.size_list);
}

hsa_status_t GpuAgent::DmaCopyBatchFallback(
    const core::AmdMemoryCopyOpInternal& op,
    std::vector<core::Signal*>& dep_signals) {
  core::Signal& out_signal = *core::Signal::Convert(op.completion_signal);

  switch (op.type) {
  case HSA_AMD_MEMORY_COPY_OP_LINEAR: {
    // BlitDevToDev linear copy shader. Covers both the multi-entry batch
    // (hipMemcpyBatchAsync H2D/D2H) and the single scalar op. Under SDMA=0
    // this is the same shader the single-entry LINEAR path lands on, since
    // DmaCopyOnEngine forces engine_offset = BlitDevToDev when SDMA is disabled
    // (covering local H2D/D2H as well as peer entries the copy agent can map).
    lazy_ptr<core::Blit>& blit_dev = GetBlitObject(BlitDevToDev);

    if (op.num_entries > 0) {
      // One synchronous dispatch per entry; abort on the first failure
      // before touching the completion signal.
      for (core::Signal* sig : dep_signals)
        sig->WaitRelaxed(HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX,
                         HSA_WAIT_STATE_BLOCKED);
      for (size_t d = 0; d < op.num_entries; ++d) {
        hsa_status_t status =
            DmaCopy(op.dst_list[d], op.src_list[d], op.size_list[d]);
        if (status != HSA_STATUS_SUCCESS) return status;
      }
      // GPU barrier, not host SubRelease: out_signal may be device-pool/HDP
      // backed and shared with a concurrent GPU decrement from the same batch.
      return blit_dev->SubmitCompletionBarrier(out_signal);
    }

    // Scalar form: same shape as the list form above, including the GPU
    // barrier decrement; the decrement may still be pending on return.
    for (core::Signal* sig : dep_signals)
      sig->WaitRelaxed(HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX,
                       HSA_WAIT_STATE_BLOCKED);
    hsa_status_t status = DmaCopy(op.dst, op.src, op.size);
    if (status != HSA_STATUS_SUCCESS) return status;
    return blit_dev->SubmitCompletionBarrier(out_signal);
  }
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP: {
    // Swap shader fallback: bidirectional exchange via BlitKernel. No
    // alignment gate, unlike the native path - the shader handles any
    // alignment via a 16-byte chunk plus byte tail.
    if (op.num_entries == 0 && op.src_size != op.dst_size) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    lazy_ptr<core::Blit>& blit_dev = GetBlitObject(BlitDevToDev);

    // Route by capability rather than assuming the fallback blit implements
    // swap; if it does not, reject rather than silently no-op.
    if (!blit_dev->SupportsSwapCopyCommand())
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    // async_copy_agent() is set inside SubmitSwapCopyCommand once the
    // dispatch count is known, not here: a multi-dispatch submission's
    // completion does not time the copy (see the comment there).

    if (op.num_entries == 0) {
      return blit_dev->SubmitSwapCopyCommand(const_cast<void*>(op.src), op.dst, op.src_size,
                                             dep_signals, out_signal);
    }

    // List form: src_list / dst_list hold the two sides of each exchange.
    return blit_dev->SubmitSwapCopyCommand(op.num_entries, op.src_list, op.dst_list,
                                           op.size_list, dep_signals, out_signal);
  }
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST: {
    // Broadcast shader fallback: one source written to each of op.dst_list.
    lazy_ptr<core::Blit>& blit_dev = GetBlitObject(BlitDevToDev);

    // Reject where the broadcast shader is not built for this ISA, rather than
    // completing without copying anything. BlitDevToDev is always a kernel blit.
    if (!IsShaderAvailable("BroadcastCopy")) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    // async_copy_agent() is set inside SubmitBroadcastCopyCommand once the
    // dispatch count is known, not here - same reasoning as the SWAP case
    // above.

    return blit_dev->SubmitBroadcastCopyCommand(op.src, op.dst_list, op.num_entries, op.size,
                                                dep_signals, out_signal);
  }
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC:
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST:
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST:
  case HSA_AMD_MEMORY_COPY_OP_RECT:
    // No shader-blit equivalent yet for indirect or rect.
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // No default case: keep the switch exhaustive over hsa_amd_memory_copy_op_t
  // so a newly added op type triggers a compiler warning here instead of being
  // silently rejected.
  return HSA_STATUS_ERROR_INVALID_ARGUMENT;
}

void GpuAgent::RetireWaitSignalChains(bool all) {
  std::lock_guard<std::mutex> lock(ws_retire_lock_);
  // op_done may still carry a fan-out cleanup handler after chain_done completes.
  auto done = [](const std::array<core::Signal*, 3>& c) {
    return c[2]->LoadRelaxed() == 0 && !c[1]->IsRetained();
  };
  // A pending user wait must not hold back chains that completed after it.
  for (auto it = ws_retire_.begin(); it != ws_retire_.end();) {
    if (!all && !done(*it)) {
      ++it;
      continue;
    }
    for (core::Signal* s : *it)
      if (s) s->DestroySignal();
    it = ws_retire_.erase(it);
  }
}

bool GpuAgent::BatchOpUsesShaderFallback(const core::AmdMemoryCopyOpInternal& op) {
  return (op.type == HSA_AMD_MEMORY_COPY_OP_RECT)
      ? core::Runtime::runtime_singleton_->flag().enable_sdma() == Flag::SDMA_DISABLE
      : !GetBlitObject(BlitHostToDev)->isSDMA();
}

hsa_status_t GpuAgent::PlanSwapShaderBlit(const core::AmdMemoryCopyOpInternal& op, size_t num_deps) {
  lazy_ptr<core::Blit>& blit_dev = GetBlitObject(BlitDevToDev);
  if (op.num_entries == 0 && op.src_size != op.dst_size) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  if (!blit_dev->SupportsSwapCopyCommand()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  const core::Signal& out_signal = *core::Signal::Convert(op.completion_signal);
  if (op.num_entries == 0) {
    void* a[1] = {const_cast<void*>(op.src)};
    void* b[1] = {op.dst};
    const size_t sizes[1] = {op.src_size};
    return blit_dev->PlanSwapCopyCommand(1, a, b, sizes, num_deps, out_signal);
  }
  return blit_dev->PlanSwapCopyCommand(op.num_entries, op.src_list, op.dst_list, op.size_list,
                                       num_deps, out_signal);
}

void GpuAgent::RectOpRoute(const core::AmdMemoryCopyOpInternal& op, hsa_amd_copy_direction_t* dir,
                           core::Agent** peer) {
  const bool from_host =
      core::Agent::Convert(op.src_agent)->device_type() == core::Agent::kAmdCpuDevice;
  *dir = from_host ? hsaHostToDevice : hsaDeviceToDevice;
  *peer = nullptr;
  if (from_host) return;
  *peer = core::Agent::Convert(op.dst_agent_list[0]);
  for (size_t e = 1; e < op.num_entries; ++e) {
    if (op.dst_agent_list[e].handle != op.dst_agent_list[0].handle) {
      *peer = nullptr;
      return;
    }
  }
}

lazy_ptr<core::Blit>& GpuAgent::RectBlit(hsa_amd_copy_direction_t dir, core::Agent* peer_agent) {
  const bool use_peer_engine =
      dir != hsaHostToDevice && peer_agent != nullptr &&
      peer_agent->device_type() == core::Agent::kAmdGpuDevice &&
      peer_agent->public_handle().handle != public_handle_.handle && peer_agent->HiveId() &&
      peer_agent->HiveId() == HiveId() && properties_.NumSdmaXgmiEngines &&
      core::Runtime::runtime_singleton_->flag().enable_peer_sdma() != Flag::SDMA_DISABLE;
  if (use_peer_engine) {
    uint32_t rec_mask = 0;
    DmaPreferredEngine(*peer_agent, *this, &rec_mask);
    const uint32_t rec_sdma_eng = NthSdmaEngine(rec_mask, 0);
    const bool rec_in_range = rec_sdma_eng >= DefaultBlitCount && rec_sdma_eng < blits_.size();
    lazy_ptr<core::Blit>& peer_blit =
        rec_in_range ? GetBlitObject(rec_sdma_eng) : GetXgmiBlit(*peer_agent);
    if (peer_blit->isSDMA()) return peer_blit;
  }
  return GetBlitObject((dir == hsaHostToDevice) ? BlitHostToDev : BlitDevToHost);
}

hsa_status_t GpuAgent::PlanDmaCopyBatchFallback(const core::AmdMemoryCopyOpInternal& op,
                                                std::vector<core::Signal*>& dep_signals) {
  lazy_ptr<core::Blit>& blit_dev = GetBlitObject(BlitDevToDev);
  switch (op.type) {
  case HSA_AMD_MEMORY_COPY_OP_LINEAR: {
    // The fallback host-waits its dependencies; that wait must come before any reservation, so
    // an unwritten reserved range is never held across it.
    BlitQueueBudget* budget = BlitQueueBudget::Current();
    if (budget != nullptr) {
      budget->WaitBeforeReserve(&dep_signals);
    } else {
      for (core::Signal* sig : dep_signals)
        sig->WaitRelaxed(HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
    }
    return blit_dev->PlanCompletionBarrier();
  }
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP:
    return PlanSwapShaderBlit(op, dep_signals.size());
  case HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST: {
    if (!IsShaderAvailable("BroadcastCopy")) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    return blit_dev->PlanBroadcastCopyCommand(op.src, op.dst_list, op.num_entries, op.size,
                                              dep_signals.size());
  }
  default:
    // DmaCopyBatchFallback rejects every other type: indirect and rect have no shader-blit
    // equivalent yet.
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
}

hsa_status_t GpuAgent::PlanDmaCopyBatch(const core::AmdMemoryCopyOpInternal* ops, uint32_t num_ops,
                                        std::vector<core::Signal*>& dep_signals) {
  // Mirrors the routing of DmaCopyBatch for every op that can reach a shader blit.
  for (uint32_t i = 0; i < num_ops; ++i) {
    const core::AmdMemoryCopyOpInternal& op = ops[i];
    const bool has_wait = op.wait.function != HSA_AMD_MEMORY_COPY_WAIT_ALWAYS;
    const bool has_signal = op.signal.operation != HSA_AMD_MEMORY_COPY_SIGNAL_NONE;
    const bool has_ws = has_wait || has_signal;
    hsa_status_t status = HSA_STATUS_SUCCESS;

    if (BatchOpUsesShaderFallback(op)) {
      if (has_ws) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      status = PlanDmaCopyBatchFallback(op, dep_signals);
      if (status != HSA_STATUS_SUCCESS) return status;
      continue;
    }

    if (has_ws) {
      lazy_ptr<core::Blit>& h2d = GetBlitObject(BlitHostToDev);
      if (!h2d->isSDMA()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      BlitSdmaBase* ws_blit = static_cast<BlitSdmaBase*>((*h2d).get());
      if (!ws_blit->MemoryWaitSignalSupported(has_signal)) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      // All SDMA engines of this agent share one ISA, so H2D decides the poll encoding.
      if (has_wait && !ws_blit->MemoryWaitEncodable(op.wait.value, op.wait.mask))
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      // A single linear copy with a wait or signal runs on SDMA only; mirror the
      // engine pick DmaCopyBatch makes so an unresolvable engine fails here too.
      if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR && op.num_entries == 0) {
        core::Agent* dst_agent = core::Agent::Convert(op.dst_agent);
        core::Agent* src_agent = core::Agent::Convert(op.src_agent);
        uint32_t rec_mask = 0;
        DmaPreferredEngine(*dst_agent, *src_agent, &rec_mask);
        int engine_offset = NthSdmaEngine(rec_mask, i);
        if (!engine_offset) {
          bool is_h2d = (src_agent->device_type() == core::Agent::kAmdCpuDevice &&
                         dst_agent->device_type() == core::Agent::kAmdGpuDevice);
          engine_offset = is_h2d ? BlitHostToDev : BlitDevToHost;
        }
        status = ResolveDmaEngine(*dst_agent, *src_agent, true, &engine_offset);
        if (status != HSA_STATUS_SUCCESS) return status;
        if (!GetBlitObject(engine_offset)->isSDMA()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        continue;
      }
    }

    if (op.type == HSA_AMD_MEMORY_COPY_OP_RECT) {
      // A blit created lazily after Reserve() can fall back to a kernel blit whose
      // initialization waits on QueueUtility behind this call's unwritten reservation;
      // create it now, during planning, before any op is reserved.
      hsa_amd_copy_direction_t dir;
      core::Agent* peer;
      RectOpRoute(op, &dir, &peer);
      if (!RectBlit(dir, peer)->isSDMA()) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      continue;
    }

    // An op with a wait runs behind the wait command's signal alone.
    const size_t num_deps = has_wait ? 1 : dep_signals.size();
    if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP) {
      if (SwapUsesShaderBlit()) status = PlanSwapShaderBlit(op, num_deps);
    } else if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR && op.num_entries == 0) {
      core::Agent* dst_agent = core::Agent::Convert(op.dst_agent);
      core::Agent* src_agent = core::Agent::Convert(op.src_agent);
      uint32_t rec_mask = 0;
      DmaPreferredEngine(*dst_agent, *src_agent, &rec_mask);
      int engine_offset = int(NthSdmaEngine(rec_mask, 0));
      if (!engine_offset) {
        bool is_h2d = (src_agent->device_type() == core::Agent::kAmdCpuDevice &&
                       dst_agent->device_type() == core::Agent::kAmdGpuDevice);
        engine_offset = is_h2d ? BlitHostToDev : BlitDevToHost;
      }
      status = ResolveDmaEngine(*dst_agent, *src_agent, true, &engine_offset);
      if (status != HSA_STATUS_SUCCESS) return status;
      status = GetBlitObject(engine_offset)->PlanLinearCopyCommand(num_deps, op.size);
    }
    if (status != HSA_STATUS_SUCCESS) return status;
  }

  // A blit created after Reserve() that falls back to a kernel blit initialises through
  // QueueUtility, behind any slots this call reserved there. When this call reserves that queue,
  // through any blit, create every engine its SDMA-served ops can submit to now.
  BlitQueueBudget* budget = BlitQueueBudget::Current();
  lazy_ptr<core::Queue>& utility = queues_[QueueUtility];
  if (budget == nullptr || utility.empty() || !budget->Gates(utility->public_handle()))
    return HSA_STATUS_SUCCESS;
  for (uint32_t i = 0; i < num_ops; ++i) {
    if (BatchOpUsesShaderFallback(ops[i])) continue;
    PrepareBatchOpEngines(ops[i], i);
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::DmaCopyBatch(const core::AmdMemoryCopyOpInternal* ops,
                                    uint32_t num_ops,
                                    std::vector<core::Signal*>& dep_signals,
                                    uint32_t first_op_index) {
  if (num_ops == 0) {
    return HSA_STATUS_SUCCESS;
  }

  bool retired = false;
  for (uint32_t i = 0; i < num_ops; ++i) {
    const bool has_wait = ops[i].wait.function != HSA_AMD_MEMORY_COPY_WAIT_ALWAYS;
    const bool has_signal = ops[i].signal.operation != HSA_AMD_MEMORY_COPY_SIGNAL_NONE;

    hsa_status_t status;

    // SDMA disabled: route the op through the shader-blit fallback helper,
    // which selects the appropriate blit shader per op type (or rejects ops
    // with no shader equivalent yet). Done before the switch so all SDMA=0
    // shader-selection lives in one place.
    //
    // The H2D blit is used as the SDMA-availability probe on the assumption
    // that SDMA is enabled/disabled globally (the HSA_ENABLE_SDMA=0 case this
    // fallback targets). If per-direction SDMA availability ever diverges this
    // probe would need to move per-entry, but today all blits share one state.
    //
    // RECT ops read the flag instead: the probe creates an H2D SDMA queue on the copy agent, and
    // those queues are few and shared by every process (8 per host-facing engine). A process
    // that finds none would get a shader blit and have every RECT op rejected, though the op
    // would not use that queue. DmaCopyRect checks the engine it does use.
    if (BatchOpUsesShaderFallback(ops[i])) {
      // Shader blits cannot poll or signal user memory.
      if (has_wait || has_signal) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      status = DmaCopyBatchFallback(ops[i], dep_signals);
      if (status != HSA_STATUS_SUCCESS)
        return status;
      continue;
    }

    core::AmdMemoryCopyOpInternal op = ops[i];
    std::vector<core::Signal*> wait_deps, signal_deps;
    std::vector<core::Signal*>* op_deps = &dep_signals;
    std::array<core::Signal*, 3> chain{};  // wait_done, op_done, chain_done
    const bool has_ws = has_wait || has_signal;
    // Wait/signal commands go on the H2D engine; only probe it when needed (see RECT above).
    BlitSdmaBase* ws_blit = nullptr;
    if (has_ws) {
      if (!retired) {
        RetireWaitSignalChains(false);
        retired = true;
      }
      lazy_ptr<core::Blit>& h2d = GetBlitObject(BlitHostToDev);
      if (!h2d->isSDMA()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      ws_blit = static_cast<BlitSdmaBase*>((*h2d).get());
      if (!ws_blit->MemoryWaitSignalSupported(has_signal)) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    // Single linear copy: wait, copy and signal go in one submission on the copy's engine.
    if (has_ws && op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR && op.num_entries == 0) {
      core::Agent* dst_agent = core::Agent::Convert(op.dst_agent);
      core::Agent* src_agent = core::Agent::Convert(op.src_agent);
      uint32_t rec_mask = 0;
      DmaPreferredEngine(*dst_agent, *src_agent, &rec_mask);
      // Rotate by the op's position in this agent's share of the batch.
      int engine_offset = NthSdmaEngine(rec_mask, first_op_index + i);
      if (!engine_offset) {
        bool is_h2d = (src_agent->device_type() == core::Agent::kAmdCpuDevice &&
                       dst_agent->device_type() == core::Agent::kAmdGpuDevice);
        engine_offset = is_h2d ? BlitHostToDev : BlitDevToHost;
      }
      status = ResolveDmaEngine(*dst_agent, *src_agent, true, &engine_offset);
      if (status != HSA_STATUS_SUCCESS) return status;
      lazy_ptr<core::Blit>& blit = GetBlitObject(engine_offset);
      if (!blit->isSDMA()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      core::Signal& out_signal = *core::Signal::Convert(op.completion_signal);
      if (profiling_enabled())
        out_signal.async_copy_agent(core::Agent::Convert(this->public_handle()));
      status = static_cast<BlitSdmaBase*>((*blit).get())
                   ->SubmitLinearCopyWaitSignal(op.dst, op.src, op.size, op.wait.addr,
                                                op.wait.function, op.wait.value, op.wait.mask,
                                                op.signal.addr, op.signal.operation, op.signal.data,
                                                dep_signals, out_signal);
      if (status != HSA_STATUS_SUCCESS) return status;
      continue;
    }

    // Other ops: user wait/signal are standalone SDMA commands chained by internal
    // signals: deps -> wait -> op -> signal -> completion_signal -> chain_done.
    if (has_ws) {
      core::unique_signal_ptr wait_done(has_wait ? new core::DefaultSignal(1) : nullptr);
      core::unique_signal_ptr op_done(new core::DefaultSignal(1));
      core::unique_signal_ptr chain_done(new core::DefaultSignal(1));
      if ((wait_done && !wait_done->IsValid()) || !op_done->IsValid() || !chain_done->IsValid())
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      wait_deps.reserve(1);
      signal_deps.reserve(1);
      // Submitted commands may still touch the chain, so it is leaked on failures after the wait.
      chain = {wait_done.release(), op_done.release(), chain_done.release()};
      op.completion_signal = core::Signal::Convert(chain[1]);
      signal_deps.push_back(chain[1]);
    }
    auto destroy_chain = [&chain]() {
      for (core::Signal* sig : chain)
        if (sig) sig->DestroySignal();
    };
    // The signal and chain_done follow the op on ws_blit: charge them before the op is checked.
    SdmaRingBudget* budget = has_ws ? SdmaRingBudget::Current() : nullptr;
    MAKE_SCOPE_GUARD([&]() {
      if (budget == nullptr) return;
      budget->DrawHeld(false);
      budget->ReleaseHeld(ws_blit);
    });
    if (budget != nullptr) {
      uint64_t signal_bytes = 0;
      status = ws_blit->SubmitMemorySignal(op.signal.addr, op.signal.operation, op.signal.data,
                                           signal_deps,
                                           *core::Signal::Convert(ops[i].completion_signal),
                                           chain[1], &signal_bytes);
      if (status == HSA_STATUS_SUCCESS &&
          !budget->Hold(ws_blit, {signal_bytes, ws_blit->CommandReserveBound(0, 0, *chain[2])})) {
        LogPrint(HSA_AMD_LOG_FLAG_SDMA,
                 "SDMA wait/signal: op could wait on ring space behind its own poll, refused");
        status = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      }
      if (status != HSA_STATUS_SUCCESS) {
        destroy_chain();
        return status;
      }
    }
    if (has_wait) {
      status = ws_blit->SubmitMemoryWait(op.wait.addr, op.wait.function, op.wait.value,
                                         op.wait.mask, dep_signals, *chain[0]);
      if (status != HSA_STATUS_SUCCESS) {
        // Nothing reached the ring yet.
        destroy_chain();
        return status;
      }
      wait_deps.push_back(chain[0]);
      op_deps = &wait_deps;
    }
    core::Signal& out_signal = *core::Signal::Convert(op.completion_signal);

    switch (op.type) {
    case HSA_AMD_MEMORY_COPY_OP_LINEAR: {
      if (op.num_entries > 0) {
        // Multi-entry linear: check if all entries qualify for B2B (serialize
        // on one engine) or use full fan-out across engines.
        const bool all_b2b = LinearEntriesUseB2B(op);
        if (all_b2b) {
          status = DmaCopyFanOutOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, out_signal, *op_deps,
                                   op.num_entries, const_cast<const void* const*>(op.src_list),
                                   op.dst_list, nullptr, op.size_list, BlitHostToDev, 1);
        } else {
          status = DmaCopyFanOutOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, out_signal, *op_deps,
                                   op.num_entries, const_cast<const void* const*>(op.src_list),
                                   op.dst_list, op.dst_agent_list, op.size_list);
        }
      } else {
        core::Agent* dst_agent = core::Agent::Convert(op.dst_agent);
        core::Agent* src_agent = core::Agent::Convert(op.src_agent);
        uint32_t rec_mask = 0;
        DmaPreferredEngine(*dst_agent, *src_agent, &rec_mask);
        uint32_t engine_offset = NthSdmaEngine(rec_mask, 0);
        if (!engine_offset) {
          bool is_h2d = (src_agent->device_type() == core::Agent::kAmdCpuDevice &&
                         dst_agent->device_type() == core::Agent::kAmdGpuDevice);
          engine_offset = is_h2d ? BlitHostToDev : BlitDevToHost;
        }
        status = DmaCopyOnEngine(op.dst, *dst_agent, op.src, *src_agent, op.size, *op_deps,
                                 out_signal, engine_offset, true);
      }
      break;
    }
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST:
      status = DmaCopyBroadcast(op, *op_deps);
      break;
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP:
      status = DmaCopySwap(op, *op_deps);
      break;
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC:
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST:
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST:
      status = DmaCopyIndirect(op, *op_deps);
      break;
    case HSA_AMD_MEMORY_COPY_OP_RECT: {
      hsa_amd_copy_direction_t dir;
      core::Agent* peer;
      RectOpRoute(op, &dir, &peer);
      status = DmaCopyRect(op.rect_src, op.rect_dst, op.range_list, op.num_entries, dir, *op_deps,
                           out_signal, peer);
      break;
    }
    default:
      status = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      break;
    }

    // Fan-out ops may have partially submitted; the chain is leaked.
    if (status != HSA_STATUS_SUCCESS) return status;
    if (!has_ws) continue;

    core::Signal& user_signal = *core::Signal::Convert(ops[i].completion_signal);
    // chain[1] times the op only when it reports a copy agent; a multi-dispatch shader
    // op completes it on the trailer barrier, which never times anything. Report no
    // timestamps rather than the barrier's own start time in that case.
    const bool op_timed = profiling_enabled() && chain[1]->async_copy_agent() != nullptr;
    user_signal.async_copy_agent(op_timed ? core::Agent::Convert(this->public_handle())
                                          : nullptr);
    if (budget != nullptr) budget->DrawHeld(true);
    status = ws_blit->SubmitMemorySignal(op.signal.addr, op.signal.operation, op.signal.data,
                                         signal_deps, user_signal, op_timed ? chain[1] : nullptr);
    if (status != HSA_STATUS_SUCCESS) return status;

    // completion_signal may be recycled by the caller, so retire the chain on a
    // fence we own, ordered after the signal command on the same queue.
    std::vector<core::Signal*> no_deps, gang_signals;
    status = ws_blit->SubmitCommand(nullptr, 0, 0, no_deps, *chain[2], gang_signals);
    if (status != HSA_STATUS_SUCCESS) return status;
    // Every command is queued, so failing to track the chain only leaks it.
    try {
      std::lock_guard<std::mutex> lock(ws_retire_lock_);
      ws_retire_.push_back(chain);
    } catch (...) {
      LogPrint(HSA_AMD_LOG_FLAG_SDMA, "SDMA wait/signal: chain not tracked, leaking signals");
    }
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::DmaCopyRect(const hsa_amd_memory_copy_rect_ptr_t* srcs,
                                   const hsa_amd_memory_copy_rect_ptr_t* dsts,
                                   const hsa_dim3_t* ranges, size_t num_rects,
                                   hsa_amd_copy_direction_t dir,
                                   std::vector<core::Signal*>& dep_signals,
                                   core::Signal& out_signal, core::Agent* peer_agent) {
  if (supported_isas()[0]->GetMajorVersion() < 9) return HSA_STATUS_ERROR_INVALID_AGENT;

  // SubmitCopyRectCommand's packet count is still uint16_t; refuse instead of
  // truncating a v2-only count the SDMA rect packet cannot describe.
  if (num_rects > std::numeric_limits<uint16_t>::max())
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  // On platforms with dedicated xGMI engines, rects to another GPU of the hive go on
  // that link's engine, as DmaCopy does for linear copies; the blit queues are shared by every
  // peer and copy direction, and a host-facing engine cannot drive the xGMI link. Elsewhere
  // (PCIe peers, gfx125+ where every engine is equivalent) rects keep the blit queues.
  lazy_ptr<core::Blit>& blit = RectBlit(dir, peer_agent);
  if (!blit->isSDMA()) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  if (profiling_enabled()) {
    // Track the agent so we could translate the resulting timestamp to system
    // domain correctly.
    out_signal.async_copy_agent(core::Agent::Convert(this->public_handle()));
  }

  BlitSdmaBase* sdmaBlit = static_cast<BlitSdmaBase*>((*blit).get());
  hsa_status_t stat =
      sdmaBlit->SubmitCopyRectCommand(srcs, dsts, ranges, num_rects, dep_signals, out_signal);

  return stat;
}

hsa_status_t GpuAgent::DmaFill(void* ptr, uint32_t value, size_t count) {
  return blits_[BlitDevToDev]->SubmitLinearFillCommand(ptr, value, count);
}

hsa_status_t GpuAgent::EnableDmaProfiling(bool enable) {
  for (auto& blit : blits_) {
    if (!blit.empty()) {
      const hsa_status_t stat = blit->EnableProfiling(enable);
      if (stat != HSA_STATUS_SUCCESS) {
        return stat;
      }
    }
  }

  if (enable) CheckClockTicks();

  return HSA_STATUS_SUCCESS;
}

void GpuAgent::GetInfoMemoryProperties(uint8_t value[8]) const {
  auto setFlag = [&](uint32_t bit) {
    assert(bit < 8 * 8 && "Flag value exceeds input parameter size");

    uint index = bit / 8;
    uint subBit = bit % 8;
    ((uint8_t*)value)[index] |= 1 << subBit;
  };

  // Fill the HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU flag
  if (properties_.Integrated)
      setFlag(HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU);
}

void GpuAgent::GetInfoMemoryCopyProperties(uint8_t value[8]) const {
  auto setFlag = [&](uint32_t bit) {
    assert(bit < 8 * 8 && "Flag value exceeds input parameter size");

    uint index = bit / 8;
    uint subBit = bit % 8;
    ((uint8_t*)value)[index] |= 1 << subBit;
  };

  // None of these operation types has a shader-blit equivalent, so all need SDMA.
  if (!PrefersSdmaBlit()) return;

  const int32_t major = supported_isas()[0]->GetMajorVersion();
  const int32_t minor = supported_isas()[0]->GetMinorVersion();

  // DmaCopyRect rejects ISAs older than gfx9.
  if (major >= 9) setFlag(HSA_AMD_MEMORY_COPY_PROPERTY_RECT);

  // A broadcast is served by the SDMA multicast/broadcast packet or by per-destination
  // fan-out, so every agent that copies with SDMA accepts it.
  if (MaxBroadcastDestinations() > 0) setFlag(HSA_AMD_MEMORY_COPY_PROPERTY_BROADCAST);

  // gfx125+ fan-out refuses copies without 64-bit platform atomics (DmaCopyFanOutOp).
  // Read the link to the nearest CPU, as the SDMA blit does, so the query agrees.
  const bool gfx125plus = BlitSdmaBase::IsaSupportsIndirectCopy(major, minor);
  const core::Runtime::LinkInfo link = core::Runtime::runtime_singleton_->GetLinkInfo(
      node_id(), GetNearestCpuAgent()->node_id());
  const bool fanout_atomics = !gfx125plus || link.info.atomic_support_64bit;

  if (BlitSdmaBase::IsaSupportsSwap(major, minor) && fanout_atomics)
    setFlag(HSA_AMD_MEMORY_COPY_PROPERTY_SWAP);
  if (gfx125plus && fanout_atomics) setFlag(HSA_AMD_MEMORY_COPY_PROPERTY_INDIRECT);
}

void GpuAgent::GetAqlInfoProperties(uint8_t value[8]) const {
  auto setFlag = [&](uint32_t bit) {
    assert(bit < 8 * 8 && "Flag value exceeds input parameter size");

    uint index = bit / 8;
    uint subBit = bit % 8;
    ((uint8_t*)value)[index] |= 1 << subBit;
  };

  // Fill the HSA_AMD_AQL_PROPERTY_EXT_DISPATCH
  if (ExtendedAqlDispatchSupported())
      setFlag(HSA_AMD_AQL_PROPERTY_EXT_DISPATCH);

  // Fill the HSA_AMD_AQL_PROPERTY_SIGNAL_HINTS
  if (SignalHintsSupported())
      setFlag(HSA_AMD_AQL_PROPERTY_SIGNAL_HINTS);
}


hsa_status_t GpuAgent::GetInfo(hsa_agent_info_t attribute, void* value) const {
  // agent, and vendor name size limit
  const size_t attribute_u = static_cast<size_t>(attribute);
  // agent, and vendor name length limit excluding terminating nul character.
  constexpr size_t hsa_name_size = 63;

  switch (attribute_u) {
    case HSA_AGENT_INFO_NAME: {
      const std::string& name = supported_isas()[0]->GetProcessorName();
      const size_t n = std::min(name.size(), hsa_name_size);
      std::memset(value, 0, hsa_name_size + 1);
      std::memcpy(value, name.data(), n);
      break;
    }
    case HSA_AGENT_INFO_VENDOR_NAME:
      std::memset(value, 0, hsa_name_size + 1);
      std::memcpy(value, "AMD", sizeof("AMD"));
      break;
    case HSA_AGENT_INFO_FEATURE:
      *((hsa_agent_feature_t*)value) = HSA_AGENT_FEATURE_KERNEL_DISPATCH;
      break;
    case HSA_AGENT_INFO_MACHINE_MODEL:
#if defined(HSA_LARGE_MODEL)
      *((hsa_machine_model_t*)value) = HSA_MACHINE_MODEL_LARGE;
#else
      *((hsa_machine_model_t*)value) = HSA_MACHINE_MODEL_SMALL;
#endif
      break;
    case HSA_AGENT_INFO_BASE_PROFILE_DEFAULT_FLOAT_ROUNDING_MODES:
    case HSA_AGENT_INFO_DEFAULT_FLOAT_ROUNDING_MODE:
      *((hsa_default_float_rounding_mode_t*)value) =
          HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR;
      break;
    case HSA_AGENT_INFO_FAST_F16_OPERATION:
      *((bool*)value) = true;
      break;
    case HSA_AGENT_INFO_PROFILE:
      *((hsa_profile_t*)value) = profile_;
      break;
    case HSA_AGENT_INFO_WAVEFRONT_SIZE:
      *((uint32_t*)value) = properties_.WaveFrontSize;
      break;
    case HSA_AGENT_INFO_WORKGROUP_MAX_DIM: {
      // TODO: must be per-device
      const uint16_t group_size[3] = {1024, 1024, 1024};
      std::memcpy(value, group_size, sizeof(group_size));
    } break;
    case HSA_AGENT_INFO_WORKGROUP_MAX_SIZE:
      // TODO: must be per-device
      *((uint32_t*)value) = 1024;
      break;
    case HSA_AGENT_INFO_GRID_MAX_DIM: {
      /*
       * This query is marked as deprecated but we still return some valid
       * values when possible.
       */
      hsa_dim3_t* dim3 = reinterpret_cast<hsa_dim3_t*>(value);

      dim3->x = static_cast<uint32_t>(std::min(kern_cluster_max_dim_.x,
        static_cast<uint64_t>(INT32_MAX)));

      dim3->y = static_cast<uint32_t>(std::min(kern_cluster_max_dim_.y,
        static_cast<uint64_t>(UINT16_MAX)));

      dim3->z = static_cast<uint32_t>(std::min(kern_cluster_max_dim_.z,
        static_cast<uint64_t>(UINT16_MAX)));
    } break;
    case HSA_AGENT_INFO_GRID_MAX_SIZE:
      *((uint32_t*)value) = static_cast<uint32_t>(std::min(kern_cluster_max_dim_.x,
        static_cast<uint64_t>(INT32_MAX)));
      break;
    case HSA_AGENT_INFO_FBARRIER_MAX_SIZE:
      // TODO: to confirm
      *((uint32_t*)value) = 32;
      break;
    case HSA_AGENT_INFO_QUEUES_MAX:
      *((uint32_t*)value) = max_queues_;
      break;
    case HSA_AGENT_INFO_QUEUE_MIN_SIZE:
      *((uint32_t*)value) = minAqlSize_;
      break;
    case HSA_AGENT_INFO_QUEUE_MAX_SIZE:
      *((uint32_t*)value) = maxAqlSize_;
      break;
    case HSA_AGENT_INFO_QUEUE_TYPE:
      *((hsa_queue_type32_t*)value) = HSA_QUEUE_TYPE_MULTI;
      break;
    case HSA_AGENT_INFO_NODE:
      // TODO: associate with OS NUMA support (numactl / GetNumaProcessorNode).
      *((uint32_t*)value) = node_id();
      break;
    case HSA_AGENT_INFO_DEVICE:
      *((hsa_device_type_t*)value) = HSA_DEVICE_TYPE_GPU;
      break;
    case HSA_AGENT_INFO_CACHE_SIZE: {
      std::memset(value, 0, sizeof(uint32_t) * 4);
      assert(cache_props_.size() > 0 && "GPU cache info missing.");
      const size_t num_cache = cache_props_.size();
      for (size_t i = 0; i < num_cache; ++i) {
        const uint32_t line_level = cache_props_[i].CacheLevel;
          /*
           * L1 Cache is per CU.
           * For L2 Cache and above, we report total for the partition so we sum
           * all the node entries.
           */
        if (line_level >= 2)
          reinterpret_cast<uint32_t*>(value)[line_level - 1] += cache_props_[i].CacheSize * 1024;
        else if (reinterpret_cast<uint32_t*>(value)[line_level - 1] == 0)
          reinterpret_cast<uint32_t*>(value)[line_level - 1] = cache_props_[i].CacheSize * 1024;
      }
    } break;
    case HSA_AGENT_INFO_ISA:
      *((hsa_isa_t*)value) = core::Isa::Handle(supported_isas()[0]);
      break;
    case HSA_AGENT_INFO_EXTENSIONS: {
      memset(value, 0, sizeof(uint8_t) * 128);

      auto setFlag = [&](uint32_t bit) {
        assert(bit < 128 * 8 && "Extension value exceeds extension bitmask");
        uint index = bit / 8;
        uint subBit = bit % 8;
        ((uint8_t*)value)[index] |= 1 << subBit;
      };

      if (core::hsa_internal_api_table().finalizer_api.hsa_ext_program_finalize_fn != NULL) {
        setFlag(HSA_EXTENSION_FINALIZER);
      }

      if (core::hsa_internal_api_table().image_api.hsa_ext_image_create_fn != NULL) {
        setFlag(HSA_EXTENSION_IMAGES);
      }

      if (core::hsa_internal_api_table().pcs_api.hsa_ven_amd_pcs_iterate_configuration_fn != NULL) {
        setFlag(HSA_EXTENSION_AMD_PC_SAMPLING);
      }

      if (core::Runtime::runtime_singleton_->AqlProfileAvailable()) {
        setFlag(HSA_EXTENSION_AMD_AQLPROFILE);
      }

      setFlag(HSA_EXTENSION_AMD_PROFILER);

      break;
    }
    case HSA_AGENT_INFO_VERSION_MAJOR:
      *((uint16_t*)value) = 1;
      break;
    case HSA_AGENT_INFO_VERSION_MINOR:
      *((uint16_t*)value) = 1;
      break;
    case HSA_EXT_AGENT_INFO_IMAGE_1D_MAX_ELEMENTS:
    case HSA_EXT_AGENT_INFO_IMAGE_1DA_MAX_ELEMENTS:
    case HSA_EXT_AGENT_INFO_IMAGE_1DB_MAX_ELEMENTS:
    case HSA_EXT_AGENT_INFO_IMAGE_2D_MAX_ELEMENTS:
    case HSA_EXT_AGENT_INFO_IMAGE_2DA_MAX_ELEMENTS:
    case HSA_EXT_AGENT_INFO_IMAGE_2DDEPTH_MAX_ELEMENTS:
    case HSA_EXT_AGENT_INFO_IMAGE_2DADEPTH_MAX_ELEMENTS:
    case HSA_EXT_AGENT_INFO_IMAGE_3D_MAX_ELEMENTS:
    case HSA_EXT_AGENT_INFO_IMAGE_ARRAY_MAX_LAYERS:
      if (!supported_isas()[0]->HasImageSupport())
        *((uint32_t*)value) = 0;
      else
        return hsa_amd_image_get_info_max_dim(public_handle(), attribute, value);
      break;
    case HSA_EXT_AGENT_INFO_MAX_IMAGE_RD_HANDLES:
      // TODO: hardcode based on OCL constants.
      *((uint32_t*)value) = supported_isas()[0]->HasImageSupport() ? 128 : 0;
      break;
    case HSA_EXT_AGENT_INFO_MAX_IMAGE_RORW_HANDLES:
      *((uint32_t*)value) = supported_isas()[0]->HasImageSupport() ? 64 : 0;
      break;
    case HSA_EXT_AGENT_INFO_MAX_SAMPLER_HANDLERS:
      *((uint32_t*)value) = supported_isas()[0]->HasImageSupport() ? 16 : 0;
      break;
    case HSA_EXT_AGENT_INFO_IMAGE_SUPPORT:
      *((uint32_t*)value) = supported_isas()[0]->HasImageSupport();
      break;
    case HSA_AMD_AGENT_INFO_CHIP_ID:
      *((uint32_t*)value) = properties_.DeviceId;
      break;
    case HSA_AMD_AGENT_INFO_CACHELINE_SIZE:
      for (auto& cache : cache_props_) {
        if ((cache.CacheLevel == 2) && (cache.CacheLineSize != 0)) {
          *((uint32_t*)value) = cache.CacheLineSize;
          return HSA_STATUS_SUCCESS;
        }
      }
      // Fallback for when KFD is returning zero.
      *((uint32_t*)value) = 256;
      break;
    case HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT:
      *((uint32_t*)value) =
          (properties_.NumFComputeCores / properties_.NumSIMDPerCU);
      break;
    case HSA_AMD_AGENT_INFO_MAX_CLOCK_FREQUENCY:
      *((uint32_t*)value) = properties_.MaxEngineClockMhzFCompute;
      break;
    case HSA_AMD_AGENT_INFO_DRIVER_NODE_ID:
      *((uint32_t*)value) = node_id();
      break;
    case HSA_AMD_AGENT_INFO_MAX_ADDRESS_WATCH_POINTS:
      *((uint32_t*)value) = static_cast<uint32_t>(
          1 << properties_.Capability.ui32.WatchPointsTotalBits);
      break;
    case HSA_AMD_AGENT_INFO_BDFID:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.LocationId);
      break;
    case HSA_AMD_AGENT_INFO_MEMORY_WIDTH:
      *((uint32_t*)value) = memory_bus_width_;
      break;
    case HSA_AMD_AGENT_INFO_MEMORY_MAX_FREQUENCY:
      *((uint32_t*)value) = memory_max_frequency_;
      break;

    // The code copies HsaNodeProperties.MarketingName a Unicode string
    // which is encoded in UTF-16 as a 7-bit ASCII string
    case HSA_AMD_AGENT_INFO_PRODUCT_NAME: {
      std::memset(value, 0, HSA_PUBLIC_NAME_SIZE);
      char* temp = reinterpret_cast<char*>(value);
      for (uint32_t idx = 0;
           properties_.MarketingName[idx] != 0 && idx < HSA_PUBLIC_NAME_SIZE - 1; idx++) {
        temp[idx] = (uint8_t)properties_.MarketingName[idx];
      }
      break;
    }
    case HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU:
      *((uint32_t*)value) = static_cast<uint32_t>(
          properties_.NumSIMDPerCU * properties_.MaxWavesPerSIMD);
      break;
    case HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU:
      *((uint32_t*)value) = properties_.NumSIMDPerCU;
      break;
    case HSA_AMD_AGENT_INFO_NUM_SHADER_ENGINES:
      *((uint32_t*)value) = properties_.NumShaderBanks;
      break;
    case HSA_AMD_AGENT_INFO_NUM_SHADER_ARRAYS_PER_SE:
      *((uint32_t*)value) = properties_.NumArrays;
      break;
    case HSA_AMD_AGENT_INFO_HDP_FLUSH:
      *((hsa_amd_hdp_flush_t*)value) = HDP_flush_;
      break;
    case HSA_AMD_AGENT_INFO_DOMAIN:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.Domain);
      break;
    case HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES:
      *((bool*)value) = properties_.NumGws != 0;
      break;
    case HSA_AMD_AGENT_INFO_UUID: {
      uint64_t uuid_value = static_cast<uint64_t>(properties_.UniqueID);

      // Either device does not support UUID e.g. a Gfx8 device,
      // or runtime is using an older thunk library that does not
      // support UUID's
      if (uuid_value == 0) {
        char uuid_tmp[] = "GPU-XX";
        snprintf((char*)value, sizeof(uuid_tmp), "%s", uuid_tmp);
        break;
      }

      // Device supports UUID, build UUID string to return
      std::stringstream ss;
      ss << "GPU-" << std::setfill('0') << std::setw(sizeof(uint64_t) * 2) << std::hex
         << uuid_value;
      snprintf((char*)value, (ss.str().length() + 1), "%s", (char*)ss.str().c_str());
      break;
    }
    case HSA_AMD_AGENT_INFO_ASIC_REVISION:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.Capability.ui32.ASICRevision);
      break;
    case HSA_AMD_AGENT_INFO_SVM_DIRECT_HOST_ACCESS:
      assert(regions_.size() != 0 && "No device local memory found!");
      *((bool*)value) = properties_.Capability.ui32.CoherentHostAccess == 1;
      break;
    case HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT:
      if (core::Runtime::runtime_singleton_->flag().coop_cu_count() &&
          !(core::Runtime::runtime_singleton_->flag().cu_mask(enum_index_).empty())) {
        debug_warning("Cooperative launch and CU masking are currently incompatible!");
        *((uint32_t*)value) = 0;
        break;
      }

      if (core::Runtime::runtime_singleton_->flag().coop_cu_count() &&
          (supported_isas()[0]->GetMajorVersion() == 9) && (supported_isas()[0]->GetMinorVersion() == 0) &&
          (supported_isas()[0]->GetStepping() == 10)) {
        uint32_t count = 0;
        [[maybe_unused]] hsa_status_t cu_err =
            GetInfo((hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &count);
        assert(cu_err == HSA_STATUS_SUCCESS && "CU count query failed.");
        *((uint32_t*)value) = (count & 0xFFFFFFF8) - 8;  // value = floor(count/8)*8-8
        break;
      }
      return GetInfo((hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, value);
    case HSA_AMD_AGENT_INFO_MEMORY_AVAIL: {
      HSAuint64 availableBytes;
      hsa_status_t status;

      status = driver().AvailableMemory(node_id(), &availableBytes);

      if (status != HSA_STATUS_SUCCESS) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

      for (const auto& r : regions()) availableBytes += ((AMD::MemoryRegion*)(r.get()))->GetCacheSize();

      const size_t free_scratch = scratch_cache_.free_bytes();
      const size_t reserved_scratch = scratch_cache_.reserved_bytes();
      availableBytes += free_scratch - std::min(free_scratch, reserved_scratch);

      *((uint64_t*)value) = availableBytes;
      break;
    }
    case HSA_AMD_AGENT_INFO_TIMESTAMP_FREQUENCY:
      *((uint64_t*)value) = wallclock_frequency_;
      break;
    case HSA_AMD_AGENT_INFO_ASIC_FAMILY_ID:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.FamilyID);
      break;
    case HSA_AMD_AGENT_INFO_UCODE_VERSION:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.uCodeEngineVersions.uCodeCompute);
      break;
    case HSA_AMD_AGENT_INFO_SDMA_UCODE_VERSION:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.uCodeEngineVersions.uCodeSDMA);
      break;
    case HSA_AMD_AGENT_INFO_NUM_SDMA_ENG:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.NumSdmaEngines);
      break;
    case HSA_AMD_AGENT_INFO_NUM_SDMA_XGMI_ENG:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.NumSdmaXgmiEngines);
      break;
    case HSA_AMD_AGENT_INFO_IOMMU_SUPPORT:
      if (properties_.Capability.ui32.HSAMMUPresent)
        *((hsa_amd_iommu_version_t*)value) = HSA_IOMMU_SUPPORT_V2;
      else
        *((hsa_amd_iommu_version_t*)value) = HSA_IOMMU_SUPPORT_NONE;
      break;
    case HSA_AMD_AGENT_INFO_NUM_XCC:
      *((uint32_t*)value) = static_cast<uint32_t>(properties_.NumXcc);
      break;
    case HSA_AMD_AGENT_INFO_DRIVER_UID:
      *((uint32_t*)value) = KfdGpuID();
      break;
    case HSA_AMD_AGENT_INFO_NEAREST_CPU:
      *((hsa_agent_t*)value) = GetNearestCpuAgent()->public_handle();
      break;
    case HSA_AMD_AGENT_INFO_MEMORY_PROPERTIES:
      memset(value, 0, sizeof(uint8_t) * 8);
      GetInfoMemoryProperties((uint8_t*)value);
      break;
    case HSA_AMD_AGENT_INFO_MEMORY_COPY_PROPERTIES:
      memset(value, 0, sizeof(uint8_t) * 8);
      GetInfoMemoryCopyProperties((uint8_t*)value);
      break;
    case HSA_AMD_AGENT_INFO_AQL_EXTENSIONS:
      memset(value, 0, sizeof(uint8_t) * 8);
      GetAqlInfoProperties((uint8_t*)value);
      break;
    case HSA_AMD_AGENT_INFO_SCRATCH_LIMIT_MAX:
      *((uint64_t*)value) = MaxScratchDevice();
      break;
    case HSA_AMD_AGENT_INFO_SCRATCH_LIMIT_CURRENT:
      *((uint64_t*)value) = scratch_limit_async_threshold_;
      break;
    case HSA_AMD_AGENT_INFO_CLOCK_COUNTERS: {
      HsaClockCounters hsakmt_counters = {};
      hsa_amd_clock_counters_t* counters = static_cast<hsa_amd_clock_counters_t*>(value);

      hsa_status_t err = driver().GetClockCounters(node_id(), &hsakmt_counters);
      if (err == HSA_STATUS_SUCCESS) {
        counters->cpu_clock_counter = hsakmt_counters.CPUClockCounter;
        counters->gpu_clock_counter = hsakmt_counters.GPUClockCounter;
        counters->system_clock_counter = hsakmt_counters.SystemClockCounter;
        counters->system_clock_frequency = hsakmt_counters.SystemClockFrequencyHz;
        break;
      }
      return HSA_STATUS_ERROR;
    }
    case HSA_AMD_AGENT_INFO_PM4_EMULATION:
      *((bool*)value) = properties_.Capability2.ui32.AqlEmulationPm4_;
      break;
    case HSA_AMD_AGENT_INFO_LUID:
      static_cast<hsa_luid_t*>(value)->low = properties_.LuidLowPart;
      static_cast<hsa_luid_t*>(value)->high = properties_.LuidHighPart;
      break;
    case HSA_AMD_AGENT_INFO_HAS_EXPERT_SCHED_MODE: {
      // Requires KFD version >= 1.20 AND GFX major version >= 12
      auto kfd_version = core::Runtime::runtime_singleton_->KfdVersion().version;
      *((bool*)value) = (kfd_version.KernelInterfaceMajorVersion > 1 ||
                         (kfd_version.KernelInterfaceMajorVersion == 1 &&
                          kfd_version.KernelInterfaceMinorVersion >= 20)) &&
                        properties_.EngineId.ui32.Major >= 12;
      break;
    }
    case HSA_AMD_AGENT_INFO_CUID: {
      uint8_t* cuid = static_cast<uint8_t*>(value);
      memcpy(cuid, derived_cuid_, sizeof(derived_cuid_));
      break;
    }
    case HSA_AMD_AGENT_INFO_KERNEL_CLUSTER_MAX_DIM:
    case HSA_AMD_AGENT_INFO_KERNEL_WG_MAX_DIM:
      memcpy(value, &kern_cluster_max_dim_, sizeof(kern_cluster_max_dim_));
      break;
    case HSA_AMD_AGENT_INFO_KERNEL_WG_MAX_SIZE:
    case HSA_AMD_AGENT_INFO_KERNEL_CLUSTER_MAX_SIZE:
      *((uint64_t*)value) = kern_cluster_max_dim_.x * kern_cluster_max_dim_.y * kern_cluster_max_dim_.z;
      break;
    case HSA_AMD_AGENT_INFO_CLUSTER_MAX_DIM:
      memcpy(value, &cluster_max_dim_, sizeof(cluster_max_dim_));
      break;
    case HSA_AMD_AGENT_INFO_CLUSTER_MAX_SIZE:
      *((uint64_t*)value) = cluster_max_dim_.x;
      break;
    case HSA_AMD_AGENT_INFO_MAX_DATA_PREFETCH_REGIONS:
      if (supported_isas()[0]->GetMajorVersion() == 12 && supported_isas()[0]->GetMinorVersion() >= 5) {
        *((uint32_t*)value) = AMD_LAUNCH_DESCRIPTOR_MAX_PREFETCH_REGIONS;
      } else {
        *((uint32_t*)value) = 0;
      }
      break;
    case HSA_AMD_AGENT_INFO_HOST_ALLOC_DMABUF_SUPPORTED:
      // GPU agents can participate in host memory DMA-BUF export if the system supports virtual memory APIs
      *static_cast<bool*>(value) = core::Runtime::runtime_singleton_->VirtualMemApiSupported();
      break;
  case HSA_AMD_AGENT_INFO_REQUEST_PERSISTING_L2_CACHE_SIZE:{
        *((size_t*)value) = persisting_l2_cache_size_;
        break;
    }
  case HSA_AMD_AGENT_INFO_MAX_PERSISTING_L2_CACHE_SIZE: {
        *((size_t*)value) = GetMaxPersistingL2CacheSize();
        break;
      }
    case HSA_AMD_AGENT_INFO_PCIE_STORES_NEED_FLUSH:
      *static_cast<bool*>(value) = PcieStoresNeedFlush();
      break;
    case HSA_AMD_AGENT_INFO_HOST_ATOMICS_SUPPORTED:
      *static_cast<bool*>(value) = HostAtomicsSupported();
      break;
    case HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS:
      *static_cast<uint32_t*>(value) = MaxBroadcastDestinations();
      break;
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      break;
  }
  return HSA_STATUS_SUCCESS;
}

// CP FW writes amd_queue_t::caps only once it has processed a packet on the queue, so the first
// query runs an empty barrier-AND on the utility queue and reads the bits there.
uint32_t GpuAgent::CpFirmwareCaps() const {
  std::call_once(cp_caps_once_, [this]() {
    core::unique_signal_ptr completion(new core::DefaultSignal(1));
    if (!completion->IsValid()) return;
    core::Queue* queue = (*queues_[QueueUtility]).get();
    hsa_queue_t& hsa_queue = queue->amd_queue_.hsa_queue;
    const uint64_t index = queue->AddWriteIndexAcqRel(1);
    while (index - queue->LoadReadIndexRelaxed() >= hsa_queue.size) {
      os::YieldThread();
    }
    auto* packet = reinterpret_cast<hsa_barrier_and_packet_t*>(hsa_queue.base_address) +
                   (index & (hsa_queue.size - 1));
    memset(reinterpret_cast<uint8_t*>(packet) + sizeof(uint32_t), 0,
           sizeof(*packet) - sizeof(uint32_t));
    packet->completion_signal = core::Signal::Convert(completion.get());
    atomic::Store(reinterpret_cast<uint32_t*>(packet),
                  uint32_t(HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE),
                  std::memory_order_release);
    core::Signal::Convert(hsa_queue.doorbell_signal)->StoreRelease(index);
    completion->WaitAcquire(HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
    cp_caps_ = queue->amd_queue_.caps;
  });
  return cp_caps_;
}

bool GpuAgent::SignalHintsSupported() const {
  return (CpFirmwareCaps() & AMD_QUEUE_CAPS_CP_SIGNAL_HINTS) != 0;
}

// gfx12.5 supports the packet natively, without asking the firmware. The firmware's packet has
// clusters of 1: cluster_max_dim_ stays {1, 1, 1}.
bool GpuAgent::ExtendedAqlDispatchSupported() const {
  return extended_aql_dispatch_supported_ ||
         ((CpFirmwareCaps() & AMD_QUEUE_CAPS_CP_EXT_KERNEL_DISPATCH) != 0);
}

hsa_status_t GpuAgent::SetAgentAttribute(hsa_agent_info_t attribute, void* value) {
  const size_t attribute_u = static_cast<size_t>(attribute);

  switch (attribute_u) {
    case HSA_AMD_AGENT_ATTRIBUTE_REQUEST_PERSISTING_L2_CACHE_SIZE: {
      const size_t requested = *((size_t*)value);

      // Validate against hardware maximum
      const size_t maxSize = GetMaxPersistingL2CacheSize();
      if (requested > maxSize) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

      hsa_status_t status = driver().SetPersistingCacheSize(node_id(), requested);

      if (status != HSA_STATUS_SUCCESS) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      persisting_l2_cache_size_ = requested;
      break;
    }
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      break;
  }
  return HSA_STATUS_SUCCESS;
}
hsa_status_t GpuAgent::QueueCreate(size_t size, hsa_queue_type32_t queue_type, uint64_t flags,
                                   core::HsaEventCallback event_callback, void* data,
                                   uint32_t private_segment_size, uint32_t group_segment_size,
                                   bool metadata_queue, core::Queue** queue) {
  // Handle GWS queues.
  if (queue_type == HSA_QUEUE_TYPE_COOPERATIVE) {
    std::lock_guard<std::mutex> lock(gws_queue_.lock_);
    auto ret = (*gws_queue_.queue_).get();
    if (ret != nullptr) {
      gws_queue_.ref_ct_++;
      *queue = ret;
      return HSA_STATUS_SUCCESS;
    }
    return HSA_STATUS_ERROR_INVALID_QUEUE_CREATION;
  }

  // AQL queues must be a power of two in length.
  if (!IsPowerOfTwo(size)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Enforce max size
  if (size > maxAqlSize_) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Enforce min size
  if (size < minAqlSize_) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Allocate scratch memory
  ScratchInfo scratch = {0};
  if (private_segment_size == UINT_MAX) {
    private_segment_size = (profile_ == HSA_PROFILE_BASE) ? 0 : scratch_per_thread_;
  }

  if (private_segment_size > 262128) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Asynchronous reclaim flag bit is set by CP FW on queue-connect, we will update this when
  // we get the first scratch request.
  scratch.async_reclaim = false;

  scratch.main_lanes_per_wave = 64;
  scratch.main_size_per_thread = AlignUp(private_segment_size, 1024 / scratch.main_lanes_per_wave);
  if (scratch.main_size_per_thread > 262128) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  scratch.main_size_per_thread = private_segment_size;

  const uint32_t num_cu = properties_.NumFComputeCores / properties_.NumSIMDPerCU;
  scratch.main_size = scratch.main_size_per_thread * properties_.MaxSlotsScratchCU *
      scratch.main_lanes_per_wave * num_cu;
  scratch.main_size =
      (core::Runtime::runtime_singleton_->flag().enable_scratch()) ? scratch.main_size : 0;
  scratch.main_queue_base = nullptr;
  scratch.main_queue_process_offset = 0;

  MAKE_NAMED_SCOPE_GUARD(scratchGuard, [&]() {
    if (scratch.main_queue_base != nullptr) ReleaseQueueMainScratch(scratch);
  });

  if (scratch.main_size != 0) {
    AcquireQueueMainScratch(scratch);
    if (scratch.main_queue_base == nullptr) {
      LogPrint(HSA_AMD_LOG_FLAG_INFO,
               "Failed to allocate scratch memory for queue, size=%zu, node=%u",
               scratch.main_size, node_id());
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
  }

  // Ensure utility queue has been created.
  // Deferring longer risks exhausting queue count before ISA upload and invalidation capability is
  // ensured.
  queues_[QueueUtility].touch();

  bool dev_mem_queue_descriptor = (flags & HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR) != 0;

  // Create an HW AQL queue
  core::SharedQueue* shared_queue = nullptr;

  if (dev_mem_queue_descriptor) {
    shared_queue = static_cast<core::SharedQueue*>(finegrain_allocator()(
        sizeof(core::SharedQueue),
        core::MemoryRegion::AllocateUncached | MemoryRegion::AllocateQueueObject));
  } else if (isMES()) {
    shared_queue =
        static_cast<core::SharedQueue*>(core::Runtime::runtime_singleton_->system_allocator()(
            sizeof(core::SharedQueue), MemoryRegion::GetPageSize(),
            MemoryRegion::AllocateGTTAccess | MemoryRegion::AllocateNonPaged |
                MemoryRegion::AllocateQueueObject,
            node_id()));
  } else {
    shared_queue = static_cast<core::SharedQueue*>(system_allocator()(
        sizeof(core::SharedQueue), MemoryRegion::GetPageSize(),
        MemoryRegion::AllocateQueueObject));
  }

  if (!shared_queue) {
    LogPrint(HSA_AMD_LOG_FLAG_INFO,
             "Failed to allocate shared queue descriptor memory, node=%u", node_id());
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  auto aql_queue = new AqlQueue(shared_queue, this, size, node_id(), scratch, event_callback, data,
                                metadata_queue, flags);
  *queue = aql_queue;

  {
    std::lock_guard<std::mutex> lock(aql_queues_lock_);
    aql_queues_.push_back(aql_queue);
  }

  if (doorbell_queue_map_) {
    // Calculate index of the queue doorbell within the doorbell aperture.
    auto doorbell_addr = uintptr_t(aql_queue->signal_.hardware_doorbell_ptr);
    auto doorbell_idx = (doorbell_addr >> 3) & (MAX_NUM_DOORBELLS - 1);
    doorbell_queue_map_[doorbell_idx] = &aql_queue->amd_queue_;
  }

  scratchGuard.Dismiss();
  return HSA_STATUS_SUCCESS;
}

void GpuAgent::UnregisterAqlQueue(core::Queue* queue) {
  std::lock_guard<std::mutex> lock(aql_queues_lock_);
  auto queue_it = std::find(aql_queues_.begin(), aql_queues_.end(), queue);
  if (queue_it != aql_queues_.end()) {
    aql_queues_.erase(queue_it);

    // Clear the doorbell queue map entry to prevent stale pointer dereference
    // by the trap handler after queue destruction.
    if (doorbell_queue_map_) {
      auto aql_queue = static_cast<AqlQueue*>(queue);
      auto doorbell_addr = uintptr_t(aql_queue->signal_.hardware_doorbell_ptr);
      auto doorbell_idx = (doorbell_addr >> 3) & (MAX_NUM_DOORBELLS - 1);
      doorbell_queue_map_[doorbell_idx] = nullptr;
    }
  }
}

void GpuAgent::AcquireQueueMainScratch(ScratchInfo& scratch) {
  assert(scratch.main_queue_base == nullptr &&
         "AcquireQueueMainScratch called while holding scratch.");
  if (scratch.main_size == 0) {
    scratch.main_size = queue_scratch_len_;
    scratch.main_size_per_thread = scratch_per_thread_;
  }
  scratch.retry = false;

  // Fail scratch allocation if per wave limits are exceeded.
  uint64_t size_per_wave = AlignUp(scratch.main_size_per_thread * properties_.WaveFrontSize, 1024);
  if (size_per_wave > max_wave_scratch_) return;

  /*
  Determine size class needed.

  Scratch allocations come in two flavors based on how it is retired.  Small allocations may be
  kept bound to a queue and reused by firmware.  This memory can not be reclaimed by the runtime
  on demand so must be kept small to avoid egregious OOM conditions.  Other allocations, aka large,
  may be used by firmware only for one dispatch and are then surrendered to the runtime.  This has
  significant latency so we don't want to make all scratch allocations large (ie single use).

  Note that the designation "large" is for contrast with "small", which must really be small
  amounts of memory, and does not always imply a large quantity of memory is needed.  Other
  properties of the allocation may require single use and so qualify the allocation or use as
  "large".

  Here we decide on the boundaries for small scratch allocations.  Both the largest small single
  allocation and the maximum amount of memory bound by small allocations are limited.  Additionally
  some legacy devices do not support large scratch.

  For small scratch we must allocate enough memory for every physical scratch slot.
  For large scratch compute the minimum memory needed to run the dispatch without limiting
  occupancy.
  Limit total bound small scratch allocations to 1/8th of scratch pool and 1/4 of that for a single
  allocation.
  */
  bool large;

  std::lock_guard<std::mutex> lock(scratch_lock_);
  const size_t small_limit = scratch_pool_.size() >> 3;
  bool use_reclaim = true;

  large = (scratch.main_size > scratch.use_once_limit) ||
          (!AsyncScratchReclaimEnabled() &&
            ((scratch_pool_.size() - scratch_pool_.remaining() - scratch_cache_.free_bytes() +
             scratch.main_size) > small_limit));

  if (core::Runtime::runtime_singleton_->flag().no_scratch_reclaim()) {
    large = false;
    use_reclaim = false;
  }

  // If large is selected then the scratch will not be retained.
  // In that case allocate the minimum necessary for the dispatch since we don't need all slots.
  if (large) scratch.main_size = scratch.dispatch_size;

  // Ensure mapping will be in whole pages.
  scratch.main_size = AlignUp(scratch.main_size, os::PageSize());

  /*
  Sequence of attempts is:
    check cache
    attempt a new allocation
    trim unused blocks from cache
    attempt a new allocation
    check cache for sufficient used block, steal and wait (not implemented)
    trim used blocks from cache, evaluate retry
    reduce occupancy
  */

  // Lambda called in place.
  // Used to allow exit from nested loops.
  [&]() {
    // Check scratch cache
    scratch.large = large;
    if (scratch_cache_.allocMain(scratch)) return;

    // Attempt new allocation.
    for (int i = 0; i < 3; i++) {
      if (large)
        scratch.main_queue_base = scratch_pool_.alloc_high(scratch.main_size);
      else
        scratch.main_queue_base = scratch_pool_.alloc(scratch.main_size);

      scratch.large = large |
          (scratch.main_queue_base != nullptr &&
           (scratch.main_queue_base > scratch_pool_.high_split()));
      assert(((!scratch.large) | use_reclaim) && "Large scratch used with reclaim disabled.");

      if (scratch.main_queue_base != nullptr) {
        HSAuint64 alternate_va;
        if ((profile_ == HSA_PROFILE_FULL) ||
            (driver().MakeMemoryResident(scratch.main_queue_base, scratch.main_size,
                                         &alternate_va) == HSA_STATUS_SUCCESS)) {
          if (scratch.large) scratch_used_large_ += scratch.main_size;
          scratch_cache_.insertMain(scratch);
          return;
        }
      }

      // Scratch request failed allocation or mapping.
      scratch_pool_.free(scratch.main_queue_base);
      scratch.main_queue_base = nullptr;

      // Release cached scratch and retry.
      // First iteration trims unused blocks, second trims all. 3rd uses reserved memory
      switch (i) {
        case 0:
          scratch_cache_.trim(false);
          break;
        case 1:
          scratch_cache_.trim(true);
          break;
        case 2:
          if (scratch_cache_.use_reserved(scratch)) return;
      }
    }

    // Retry if large may yield needed space.
    if (scratch_used_large_ != 0) {
      if (AddScratchNotifier(scratch.queue_retry, 0x8000000000000000ull)) scratch.retry = true;
      return;
    }

    // Fail scratch allocation if reducing occupancy is disabled.
    // gfx13+ SPI accounts scratch pressure per CU. The legacy trimming path
    // reduces queue occupancy by shrinking a per-engine scratch allocation model,
    // which does not match gfx13 slot accounting. Disable it until trimming is
    // taught the gfx13 per-CU model.
    if (scratch.cooperative || (!use_reclaim) ||
        core::Runtime::runtime_singleton_->flag().no_scratch_thread_limiter() ||
        supported_isas()[0]->GetMajorVersion() >= 13)
      return;

    // Attempt to trim the maximum number of concurrent waves to allow scratch to fit.
    if (core::Runtime::runtime_singleton_->flag().enable_queue_fault_message())
      debug_print("Failed to map requested scratch (%zd) - reducing queue occupancy.\n",
                  scratch.main_size);
    const uint64_t num_cus = properties_.NumFComputeCores / properties_.NumSIMDPerCU;
    const uint64_t se_per_xcc = properties_.NumShaderBanks / properties_.NumXcc;

    const uint64_t total_waves = scratch.main_size / size_per_wave;
    uint64_t waves_per_cu = AlignUp(total_waves / num_cus, scratch.main_waves_per_group);

    while (waves_per_cu != 0) {
      size_t size = waves_per_cu * num_cus * size_per_wave;
      void* base = scratch_pool_.alloc_high(size);
      HSAuint64 alternate_va;
      if ((base != nullptr) &&
          ((profile_ == HSA_PROFILE_FULL) ||
           (driver().MakeMemoryResident(base, size, &alternate_va) == HSA_STATUS_SUCCESS))) {
        // Scratch allocated and either full profile or map succeeded.
        scratch.main_queue_base = base;
        scratch.main_size = size;
        scratch.large = true;
        scratch_used_large_ += scratch.main_size;
        scratch_cache_.insertMain(scratch);
        if (core::Runtime::runtime_singleton_->flag().enable_queue_fault_message())
          debug_print("  %zd scratch mapped, %.2f%% occupancy.\n", scratch.main_size,
                      float(waves_per_cu * num_cus) / scratch.dispatch_slots * 100.0f);
        return;
      }
      scratch_pool_.free(base);

      // Wave count must be divisible by #SEs in an XCC. If occupancy must be reduced
      // such that waves_per_cu < waves_per_group, continue reducing by #SEs per XCC
      // (only allowed if waves_per_group is a multiple #SEs per XCC).
      waves_per_cu -= (waves_per_cu <= scratch.main_waves_per_group &&
                       se_per_xcc < scratch.main_waves_per_group &&
                       scratch.main_waves_per_group % se_per_xcc == 0)
                       ? se_per_xcc
                       : scratch.main_waves_per_group;
    }

    // Failed to allocate minimal scratch
    assert(scratch.main_queue_base == nullptr && "bad scratch data");
    if (core::Runtime::runtime_singleton_->flag().enable_queue_fault_message())
      debug_print("  Could not allocate scratch for one wave per CU.\n");
    return;
  }();

  scratch.main_queue_process_offset = uintptr_t(scratch.main_queue_base);
}

/* Should be called with scratch_lock_ */
void GpuAgent::ReleaseQueueMainScratch(ScratchInfo& scratch) {
  assert(scratch.main_queue_base);

  scratch_cache_.freeMain(scratch);
  scratch.main_queue_base = nullptr;
}

void GpuAgent::AcquireQueueAltScratch(ScratchInfo& scratch) {
  assert(scratch.async_reclaim && "Acquire Alt Scratch when FW does not support it");
  assert(scratch.alt_queue_base == nullptr &&
         "AcquireQueueAltScratch called while holding alt scratch.");

  // Fail scratch allocation if per wave limits are exceeded.
  uint64_t size_per_wave = AlignUp(scratch.alt_size_per_thread * properties_.WaveFrontSize, 1024);
  if (size_per_wave > max_wave_scratch_) return;

  std::lock_guard<std::mutex> lock(scratch_lock_);

  // Ensure mapping will be in whole pages.
  scratch.alt_size = AlignUp(scratch.alt_size, os::PageSize());

  /*
  Sequence of attempts is:
    check cache
    attempt a new allocation
    trim unused blocks from cache
    attempt a new allocation
    check cache for sufficient used block, steal and wait (not implemented)
    trim used blocks from cache, evaluate retry
  */

  // Lambda called in place.
  // Used to allow exit from nested loops.
  [&]() {
    // Check scratch cache
    if (scratch_cache_.allocAlt(scratch)) return;

    // Attempt new allocation.
    for (int i = 0; i < 2; i++) {
      scratch.alt_queue_base = scratch_pool_.alloc(scratch.alt_size);
      if (scratch.alt_queue_base != nullptr) {
        HSAuint64 alternate_va;
        if ((profile_ == HSA_PROFILE_FULL) ||
            (driver().MakeMemoryResident(scratch.alt_queue_base, scratch.alt_size, &alternate_va) ==
             HSA_STATUS_SUCCESS)) {
          scratch_cache_.insertAlt(scratch);
          return;
        }
      }

      // Scratch request failed allocation or mapping.
      scratch_pool_.free(scratch.alt_queue_base);
      scratch.alt_queue_base = nullptr;

      // Release cached scratch and retry.
      // First iteration trims unused blocks, second trims all. 3rd uses reserved memory
      switch (i) {
        case 0:
          scratch_cache_.trim(false);
          break;
        case 1:
          scratch_cache_.trim(true);
          break;
      }
    }

    if (core::Runtime::runtime_singleton_->flag().enable_queue_fault_message())
      debug_print("  Could not allocate alt scratch.\n");
    return;
  }();

  scratch.alt_queue_process_offset = uintptr_t(scratch.alt_queue_base);
}

/* Should be called with scratch_lock_ */
void GpuAgent::ReleaseQueueAltScratch(ScratchInfo& scratch) {
  assert(scratch.alt_queue_base);

  scratch_cache_.freeAlt(scratch);
  scratch.alt_queue_base = nullptr;
}

void GpuAgent::ReleaseScratch(void* base, size_t size, bool large) {
  if (profile_ == HSA_PROFILE_BASE) {
    if (HSA_STATUS_SUCCESS != driver().MakeMemoryUnresident(base)) {
      assert(false && "Unmap scratch subrange failed!");
    }
  }
  scratch_pool_.free(base);

  if (large) scratch_used_large_ -= size;

  // Notify waiters that additional scratch may be available.
  for (auto notifier : scratch_notifiers_) {
    HSA::hsa_signal_or_relaxed(notifier.first, notifier.second);
  }
  ClearScratchNotifiers();
}

// Go through all the AQL queues and try to release scratch memory
void GpuAgent::AsyncReclaimScratchQueues() {
  std::vector<core::Queue*> queues;
  {
    std::lock_guard<std::mutex> lock(aql_queues_lock_);
    queues = aql_queues_;
  }
  for (auto iter : queues) {
    auto aqlQueue = static_cast<AqlQueue*>(iter);
    aqlQueue->AsyncReclaimMainScratch();
    aqlQueue->AsyncReclaimAltScratch();
  }
}

hsa_status_t GpuAgent::SetAsyncScratchThresholds(size_t use_once_limit) {
  if (use_once_limit > MaxScratchDevice()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  scratch_limit_async_threshold_ = use_once_limit;

  std::vector<core::Queue*> queues;
  {
    std::lock_guard<std::mutex> lock(aql_queues_lock_);
    queues = aql_queues_;
  }
  for (auto iter : queues) {
    auto aqlQueue = static_cast<AqlQueue*>(iter);
    aqlQueue->CheckScratchLimits();
  }
  return HSA_STATUS_SUCCESS;
}

void GpuAgent::TranslateTime(core::Signal* signal, hsa_amd_profiling_dispatch_time_t& time) {
  uint64_t start, end;
  signal->GetRawTs(start, end);

  if (!RawTsValid(start, end)) {
    debug_print("Signal %p time stamps may be invalid (start=%" PRIu64 ", end=%" PRIu64 ", t0=%" PRIu64 ").\n",
                &signal->signal_, start, end, t0_.GPUClockCounter);
    time.start = 0;
    time.end = 0;
    return;
  }

  TranslateTimePair(start, end, time.start, time.end);
}

void GpuAgent::TranslateTime(core::Signal* signal, hsa_amd_profiling_async_copy_time_t& time) {
  uint64_t start, end;
  signal->GetRawTs(start, end);

  if (!RawTsValid(start, end)) {
    debug_print("Signal %p async copy time stamps may be invalid (start=%" PRIu64 ", end=%" PRIu64 ", t0=%" PRIu64 ").\n",
                &signal->signal_, start, end, t0_.GPUClockCounter);
    time.start = 0;
    time.end = 0;
    return;
  }

  TranslateTimePair(start, end, time.start, time.end);
}

/*
Times during program execution are interpolated to adjust for relative clock drift.
Interval timing may appear as ticks well before process start, leading to large errors due to
frequency adjustment (ie the profiling with NTP problem).  This is fixed by using a fixed frequency
for early times.
Intervals larger than t0_ will be frequency adjusted.  This admits a numerical error of not more
than twice the frequency stability (~10^-5).
*/
void GpuAgent::SyncClocksForTick(uint64_t tick) {
  // Limit errors due to correlated pair certainty to ~0.5us.
  // extrapolated time < (0.5us / half clock read certainty) * delay between clock measures
  // clock read certainty is <4us.
  // At most one re-synchronization is performed.  Either test leads to the same
  // remedy, so the first to fire returns: a tick still out of bounds against a
  // pair that was just measured disagrees with the CPU clock itself, and a
  // second query cannot bring it back into range.
  if (((t1_.GPUClockCounter - t0_.GPUClockCounter) >> 2) + t1_.GPUClockCounter < tick) {
    SyncClocks();
    return;
  }

  // A pair with no GPU span yields no ratio, so there is no extrapolation
  // bound to test.  TranslateTimeLocked handles the same case on its side.
  if (t1_.GPUClockCounter == t0_.GPUClockCounter) return;

  // Only allow short (error bounded) extrapolation for times during program execution.
  // Limit errors due to relative frequency drift to ~0.5us.  Sync clocks at 16Hz.
  const int64_t max_extrapolation = core::Runtime::runtime_singleton_->sys_clock_freq() >> 4;

  const double ratio = double(t1_.SystemClockCounter - t0_.SystemClockCounter) /
      double(t1_.GPUClockCounter - t0_.GPUClockCounter);

  if (int64_t(ratio * double(int64_t(tick - t1_.GPUClockCounter))) >= max_extrapolation)
    SyncClocks();
}

// @brief Remove any packet-clock epoch offset from @p tick.  Assumes t1_lock_ is held.
//
// Packet timestamps may have a fixed epoch offset from GetClockCounters'
// GPUClockCounter (same clock domain, different base), e.g. on Windows and WSL
// (DXG).  The offset is subtracted before interpolation (0 until first
// detection).  gpu_clock_offset_ is read and written under t1_lock_ to avoid
// data races.
int64_t GpuAgent::EpochOffsetForTickLocked(uint64_t tick) {
#ifdef _WIN32
  return gpu_clock_offset_;
#else
  // Detect the offset here as well as in RawTsValid, so scalar conversions through
  // hsa_amd_profiling_convert_tick_to_system_domain (e.g. CLR's batched
  // CacheTimingFromTicks, which reads raw start_ts/end_ts and converts them
  // directly) latch it without depending on an earlier signal-based profiling
  // query.  t1_lock_ is already held, so call the locked helper directly; it is a
  // no-op once latched.  Detecting before the tick < t0_ branch in
  // TranslateTimeLocked also keeps an epoch-offset tick from seeding
  // historical_clock_ratio_.
  return ClockEpochOffsetLocked(tick);
#endif
}

void GpuAgent::TranslateTimePair(uint64_t start_tick, uint64_t end_tick, uint64_t& start_out,
                                 uint64_t& end_out) {
  std::lock_guard<std::mutex> lock(t1_lock_);

  // Both endpoints are rebased against one epoch offset, resolved from the
  // later tick to match the single-tick path.  Resolving it per tick would let
  // the two endpoints sit on different bases and so change the interval.
  //
  // ClockEpochOffsetLocked only latches for a tick below t0_, so an interval
  // whose end is above t0_ and whose start is below it no longer latches from
  // the start.  RawTsValid rejects that pair before it reaches here.
  const int64_t offset = EpochOffsetForTickLocked(end_tick);
  start_tick -= offset;
  end_tick -= offset;

  // Re-synchronization is decided once, driven by the later of the two ticks,
  // so that both translations below read the same correlated pair.  A tick out
  // of range is extrapolated from that pair rather than triggering a second
  // sync for its own benefit.
  SyncClocksForTick(end_tick);

  // Order is important, we want to translate the end time first to ensure that packet duration is
  // not impacted by clock measurement latency jitter.
  end_out = TranslateTimeLocked(end_tick);

  // On Windows the epoch offset is detected inside TranslateTimeLocked, so the
  // value resolved above was the pre-detection one and the call just made may
  // have latched a real offset.  Re-read it and remove whatever was newly
  // latched from start_tick: the offset applied to the two endpoints has to be
  // the same one, or a corrected end is paired with an uncorrected start and
  // the interval inverts.  Elsewhere the re-read is idempotent and subtracts
  // zero.
  start_tick -= EpochOffsetForTickLocked(end_tick) - offset;

  start_out = TranslateTimeLocked(start_tick);
}

uint64_t GpuAgent::TranslateTime(uint64_t tick) {
  std::lock_guard<std::mutex> lock(t1_lock_);

  tick -= EpochOffsetForTickLocked(tick);

  SyncClocksForTick(tick);
  return TranslateTimeLocked(tick);
}

uint64_t GpuAgent::TranslateTimeLocked(uint64_t tick) {
  // Good for ~300 yrs
  // uint64_t sysdelta = t1_.SystemClockCounter - t0_.SystemClockCounter;
  // uint64_t gpudelta = t1_.GPUClockCounter - t0_.GPUClockCounter;
  // int64_t offtick = int64_t(tick - t1_.GPUClockCounter);
  //__int128 num = __int128(sysdelta)*__int128(offtick) +
  //__int128(gpudelta)*__int128(t1_.SystemClockCounter);
  //__int128 sysLarge = num / __int128(gpudelta);
  // return sysLarge;

  // Good for ~3.5 months.
  uint64_t system_tick = 0;
  int64_t elapsed = 0;
  double ratio;

  // A pair with no GPU span carries no rate, and the ratio below would be a
  // division of zero by zero.  Returning the pair's system time keeps NaN out
  // of system_tick and, more importantly, out of historical_clock_ratio_,
  // which is latched once and would poison every later translation.
  const uint64_t gpu_span = t1_.GPUClockCounter - t0_.GPUClockCounter;
  if (gpu_span == 0) return t1_.SystemClockCounter;

  // The correlated pair is fixed here: re-synchronization was already decided by
  // SyncClocksForTick, so back-to-back translations share one calibration.
  ratio = double(t1_.SystemClockCounter - t0_.SystemClockCounter) / double(gpu_span);
  elapsed = int64_t(ratio * double(int64_t(tick - t1_.GPUClockCounter)));

  system_tick = uint64_t(elapsed) + t1_.SystemClockCounter;

  // tick predates HSA startup - extrapolate with fixed clock ratio
  if (tick < t0_.GPUClockCounter) {
    if (historical_clock_ratio_ == 0.0) historical_clock_ratio_ = ratio;
    system_tick = uint64_t(historical_clock_ratio_ * double(int64_t(tick - t0_.GPUClockCounter))) +
        t0_.SystemClockCounter;
  }

#ifdef _WIN32
  // Detect epoch mismatch: only trigger when translated time is in the future,
  // which proves AQL timestamps have an epoch offset from D3DKMT's GPU clock.
  // If TranslateTime is called long after dispatch, system_tick <= now, so no
  // false offset is computed.  Retries on subsequent calls until detected.
  if (gpu_clock_offset_ == 0) {
    int64_t now = int64_t(os::TimeNanos());
    if (int64_t(system_tick) > now) {
      gpu_clock_offset_ = int64_t(double(int64_t(system_tick) - now) / ratio);
      // Re-translate this first event with the corrected offset.
      elapsed = int64_t(ratio * double((int64_t(tick) - gpu_clock_offset_) - int64_t(t1_.GPUClockCounter)));
      system_tick = uint64_t(elapsed) + t1_.SystemClockCounter;
    }
  }
#endif

  return system_tick;
}

/* This function is deprecated */
bool GpuAgent::current_coherency_type(hsa_amd_coherency_type_t type) {
  current_coherency_type_ = type;
  return true;
}

uint16_t GpuAgent::GetMicrocodeVersion() const {
  return (properties_.uCodeEngineVersions.uCodeCompute);
}

void GpuAgent::SyncClocks() {
  [[maybe_unused]] hsa_status_t sync_err = driver().GetClockCounters(node_id(), &t1_);
  assert(sync_err == HSA_STATUS_SUCCESS && "hsaGetClockCounters error");
}

bool GpuAgent::RawTsValid(uint64_t start, uint64_t end) {
  if ((start == 0) || (end == 0)) return false;
  // The upstream check, lock-free: ticks that do not predate t0_ are valid.  This
  // is the common case on every platform and keeps t1_lock_ off the native path.
  if ((start >= t0_.GPUClockCounter) && (end >= t0_.GPUClockCounter)) return true;
  // A tick predates t0_: valid only if the packet clock lags the calibration clock
  // by an epoch offset (WSL/DXG, negative offset) that explains it.  A zero or
  // positive offset (KFD, native Windows) leaves these ticks invalid, as upstream.
  const int64_t off = ClockEpochOffset(end);
  if (off >= 0) return false;
  const uint64_t lag = uint64_t(-off);
  return (start + lag >= t0_.GPUClockCounter) && (end + lag >= t0_.GPUClockCounter);
}

int64_t GpuAgent::ClockEpochOffset(uint64_t raw_tick) {
  std::lock_guard<std::mutex> lock(t1_lock_);
  return ClockEpochOffsetLocked(raw_tick);
}

// The caller must hold t1_lock_.  Only a tick that predates t0_ can reveal an
// offset, so ticks at or after t0_ (every valid tick on KFD) return without asking
// the driver.  The driver decides whether such a tick is an epoch offset; see
// KfdDriver::GetTimestampEpochOffset for the WSL heuristic and its limits.
int64_t GpuAgent::ClockEpochOffsetLocked(uint64_t raw_tick) {
  if (gpu_clock_offset_ != 0 || raw_tick == 0 || raw_tick >= t0_.GPUClockCounter)
    return gpu_clock_offset_;
  int64_t offset = 0;
  if (driver().GetTimestampEpochOffset(node_id(), raw_tick, t0_, &t1_, &offset) ==
          HSA_STATUS_SUCCESS &&
      offset != 0)
    gpu_clock_offset_ = offset;
  return gpu_clock_offset_;
}

hsa_status_t GpuAgent::UpdateTrapHandlerWithPCS(pcs_sampling_data_t* pcs_hosttrap_buffers,
                                                pcs_sampling_data_t* pcs_stochastic_buffers,
                                                uint32_t per_xcc_size) {
  // Assemble the trap handler source code.
  void* tma_addr = nullptr;
  uint64_t tma_size = 0;

  assert(core::Runtime::runtime_singleton_->KfdVersion().supports_exception_debugging);

  AssembleShader("TrapHandlerKfdExceptions", AssembleTarget::ISA, trap_code_buf_,
                 trap_code_buf_size_);

  /* pcs_hosttrap_buffers and pcs_stochastic_buffers are NULL until PC sampling is enabled */
  if (pcs_hosttrap_buffers || pcs_stochastic_buffers) {
    // ON non-large BAR systems, we cannot access device memory so we create a host copy
    // and then do a DmaCopy to device memory
    pcs_tma2_t* tma_region_host = (pcs_tma2_t*)system_allocator()(sizeof(pcs_tma2_t), 0x1000, 0);
    if (tma_region_host == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

    MAKE_SCOPE_GUARD([&]() { system_deallocator()(tma_region_host); });
    std::memset(tma_region_host, 0, sizeof(pcs_tma2_t));

    // Populate TMA2 structure
    tma_region_host->host_trap_buffers = pcs_hosttrap_buffers;
    tma_region_host->stochastic_trap_buffers = pcs_stochastic_buffers;
    tma_region_host->per_xcc_size = per_xcc_size;

    if (!trap_handler_tma_region_) {
      trap_handler_tma_region_ = (uint64_t*)finegrain_allocator()(sizeof(pcs_tma2_t), 0);
      if (trap_handler_tma_region_ == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

      // NearestCpuAgent owns pool returned system_allocator()
      auto cpuAgent = GetNearestCpuAgent()->public_handle();

      [[maybe_unused]] hsa_status_t allow_ret =
          AMD::hsa_amd_agents_allow_access(1, &cpuAgent, NULL, trap_handler_tma_region_);
      assert(allow_ret == HSA_STATUS_SUCCESS);
    }

    /* On non-large BAR systems, we may not be able to access device memory, so do a DmaCopy */
    if (DmaCopy(trap_handler_tma_region_, tma_region_host, sizeof(pcs_tma2_t)) !=
        HSA_STATUS_SUCCESS) {
      finegrain_deallocator()(trap_handler_tma_region_);
      trap_handler_tma_region_ = nullptr;
      return HSA_STATUS_ERROR;
    }

    tma_size = sizeof(pcs_tma2_t);
    tma_addr = trap_handler_tma_region_;
  } else if (trap_handler_tma_region_) {
    finegrain_deallocator()(trap_handler_tma_region_);
    trap_handler_tma_region_ = NULL;
  }

  // Bind the trap handler to this node.
  return driver().SetTrapHandler(node_id(), trap_code_buf_, trap_code_buf_size_, tma_addr,
                                 tma_size);
}

void GpuAgent::WarnIfNoSecondLevelTrapHandler() {
  if (!trap_handler_unavailable_) return;

  // One message per agent, however many queues it ends up with.
  if (queue_exception_warned_.exchange(true)) return;

  // Cap 0 is deliberate: the per-agent latch above bounds this, and a shared
  // call-site cap would hide the second affected agent.
  log_warning_n(0,
                "No second-level trap handler bound for GPU node %u (%s): exception "
                "debugging is not available to the runtime. A device-side abort will not "
                "be reported, and on gfx11 the dispatch never retires, so the host may "
                "wait indefinitely. PC sampling is unavailable.\n",
                node_id(), supported_isas()[0]->GetIsaName().c_str());
}

void GpuAgent::BindTrapHandler() {
  // Assemble the trap handler source code.
  void* tma_addr = nullptr;
  uint64_t tma_size = 0;

  if (core::Runtime::runtime_singleton_->KfdVersion().supports_exception_debugging) {
    AssembleShader("TrapHandlerKfdExceptions", AssembleTarget::ISA, trap_code_buf_,
                   trap_code_buf_size_);
  } else {
    if (supported_isas()[0]->GetMajorVersion() >= 11 ||
       (supported_isas()[0]->GetMajorVersion() == 9 &&
        (supported_isas()[0]->GetMinorVersion() == 4 || supported_isas()[0]->GetMinorVersion() == 5)) ||
       (supported_isas()[0]->GetMajorVersion() == 10 && supported_isas()[0]->GetMinorVersion() == 3 &&
        supported_isas()[0]->GetStepping() == 6)) {
      // No second-level trap handler on this path, soft error. Record it so the
      // first queue created on this agent can report it.
      trap_handler_unavailable_ = true;
      return;
    }

    AssembleShader("TrapHandler", AssembleTarget::ISA, trap_code_buf_, trap_code_buf_size_);

    // Make an empty map from doorbell index to queue.
    // The trap handler uses this to retrieve a wave's amd_queue_v2_t*.
    auto doorbell_queue_map_size = MAX_NUM_DOORBELLS * sizeof(amd_queue_v2_t*);

    doorbell_queue_map_ = (amd_queue_v2_t**)system_allocator()(doorbell_queue_map_size, 0x1000, 0);
    if (doorbell_queue_map_ == NULL)
      throw AMD::hsa_exception(HSA_STATUS_ERROR_OUT_OF_RESOURCES,
                               "Doorbell queue map allocation failed.");

    memset(doorbell_queue_map_, 0, doorbell_queue_map_size);

    tma_addr = doorbell_queue_map_;
    tma_size = doorbell_queue_map_size;
  }

  // Bind the trap handler to this node.
  [[maybe_unused]] hsa_status_t trap_err =
      driver().SetTrapHandler(node_id(), trap_code_buf_, trap_code_buf_size_, tma_addr, tma_size);
  assert(trap_err == HSA_STATUS_SUCCESS && "SetTrapHandler() failed");
}

void GpuAgent::InvalidateCodeCaches(void *ptr, size_t size) {
  if (supported_isas()[0]->GetMajorVersion() > 13) {
    assert(false && "Code cache invalidation not implemented for this agent");
  }

  if (core::Runtime::runtime_singleton_->flag().enable_dtif() &&
      core::Runtime::runtime_singleton_->flag().enable_dtif_skip_inv_code_cache()) {
    return;
  }

  // Invalidate caches which may hold lines of code object allocation.
  uint32_t cache_inv[8] = {0};
  uint32_t cache_inv_size_dw;

  if (supported_isas()[0]->GetMajorVersion() < 10) {
      cache_inv[1] = PM4_ACQUIRE_MEM_DW1_COHER_CNTL(
          PM4_ACQUIRE_MEM_COHER_CNTL_SH_ICACHE_ACTION_ENA |
          PM4_ACQUIRE_MEM_COHER_CNTL_SH_KCACHE_ACTION_ENA |
          PM4_ACQUIRE_MEM_COHER_CNTL_TC_ACTION_ENA |
          PM4_ACQUIRE_MEM_COHER_CNTL_TC_WB_ACTION_ENA);

      cache_inv_size_dw = 7;
  } else {
      cache_inv[7] = PM4_ACQUIRE_MEM_DW7_GCR_CNTL(
          PM4_ACQUIRE_MEM_GCR_CNTL_GLI_INV(1) |
          PM4_ACQUIRE_MEM_GCR_CNTL_GLK_INV |
          PM4_ACQUIRE_MEM_GCR_CNTL_GLV_INV |
          PM4_ACQUIRE_MEM_GCR_CNTL_GL1_INV |
          PM4_ACQUIRE_MEM_GCR_CNTL_GL2_INV);

      cache_inv_size_dw = 8;
  }

  cache_inv[0] = PM4_HDR(PM4_HDR_IT_OPCODE_ACQUIRE_MEM, cache_inv_size_dw);

  if (ptr) {
    size_t size_granule = (size + 0xFF) >> 8;
    cache_inv[2] = PM4_ACQUIRE_MEM_DW2_COHER_SIZE(size_granule);
    cache_inv[3] = PM4_ACQUIRE_MEM_DW3_COHER_SIZE_HI(size_granule >> 32);
    cache_inv[4] = PM4_ACQUIRE_MEM_DW4_COHER_BASE((uint64_t)ptr);
    cache_inv[5] = PM4_ACQUIRE_MEM_DW4_COHER_BASE_HI((uint64_t)ptr);
  } else {
    cache_inv[2] = PM4_ACQUIRE_MEM_DW2_COHER_SIZE(0xFFFFFFFF);
    cache_inv[3] = PM4_ACQUIRE_MEM_DW3_COHER_SIZE_HI(0xFF);
  }

  // Submit the command to the utility queue and wait for it to complete.
  queues_[QueueUtility]->ExecutePM4(cache_inv, cache_inv_size_dw * sizeof(uint32_t));
}

lazy_ptr<core::Blit>& GpuAgent::GetBlitObject(uint32_t engine_offset) {
  sdma_blit_used_mask_.fetch_or(1 << engine_offset, std::memory_order_relaxed);
  return blits_[engine_offset];
}

lazy_ptr<core::Blit>& GpuAgent::GetXgmiBlit(const core::Agent& dst_agent) {
  // Determine if destination is a member xgmi peers list
  uint32_t xgmi_engine_cnt = properties_.NumSdmaXgmiEngines;
  assert((xgmi_engine_cnt > 0) && ("Illegal condition, should not happen"));

  std::lock_guard<std::mutex> lock(xgmi_peer_list_lock_);

  for (uint32_t idx = 0; idx < xgmi_peer_list_.size(); idx++) {
    uint64_t dst_handle = dst_agent.public_handle().handle;
    uint64_t peer_handle = xgmi_peer_list_[idx]->public_handle().handle;
    if (peer_handle == dst_handle) {
      return blits_[(idx % xgmi_engine_cnt) + DefaultBlitCount];
    }
  }

  // Add agent to the xGMI neighbours list
  xgmi_peer_list_.push_back(&dst_agent);
  return GetBlitObject(((xgmi_peer_list_.size() - 1) % xgmi_engine_cnt) + DefaultBlitCount);
}

lazy_ptr<core::Blit>& GpuAgent::GetPcieBlit(const core::Agent& dst_agent,
                                            const core::Agent& src_agent) {
  bool is_h2d = (src_agent.device_type() == core::Agent::kAmdCpuDevice &&
                 dst_agent.device_type() == core::Agent::kAmdGpuDevice);

  lazy_ptr<core::Blit>& blit = GetBlitObject(is_h2d ? BlitHostToDev : BlitDevToHost);
  return blit;
}

lazy_ptr<core::Blit>& GpuAgent::GetBlitObject(const core::Agent& dst_agent,
                                              const core::Agent& src_agent,
                                              const size_t size) {
  // At this point it is guaranteed that one of
  // the two devices is a GPU, potentially both
  assert(((src_agent.device_type() == core::Agent::kAmdGpuDevice) ||
          (dst_agent.device_type() == core::Agent::kAmdGpuDevice)) &&
         ("Both devices are CPU agents which is not expected"));

  // Determine if Src and Dst devices are same and are the copying device
  // Such a copy is in the device local memory, which can only be saturated by a blit kernel.
  if ((src_agent.public_handle().handle) == (dst_agent.public_handle().handle) &&
      (dst_agent.public_handle().handle == public_handle_.handle)) {
    // If the copy is very small then cache flush overheads can dominate.
    // Choose a (potentially) SDMA enabled engine to avoid cache flushing.
    if (size < core::Runtime::runtime_singleton_->flag().force_sdma_size()) {
      return GetBlitObject(BlitDevToHost);
    }
    return blits_[BlitDevToDev];
  }

  if (core::Runtime::runtime_singleton_->flag().enable_peer_sdma() == Flag::SDMA_DISABLE
      && src_agent.device_type() == core::Agent::kAmdGpuDevice
      && dst_agent.device_type() == core::Agent::kAmdGpuDevice) {
      return blits_[BlitDevToDev];
  }

  // Acquire Hive Id of Src and Dst devices - ignore hive id for CPU devices.
  // CPU-GPU connections should always use the host (aka pcie) facing SDMA engines, even if the
  // connection is XGMI.
  uint64_t src_hive_id =
      (src_agent.device_type() == core::Agent::kAmdGpuDevice) ? src_agent.HiveId() : 0;
  uint64_t dst_hive_id =
      (dst_agent.device_type() == core::Agent::kAmdGpuDevice) ? dst_agent.HiveId() : 0;

  // Bind to a PCIe facing Blit object if the two
  // devices have different Hive Ids. This can occur
  // for following scenarios:
  //
  //  Neither device claims membership in a Hive
  //   srcId = 0 <-> dstId = 0;
  //
  //  Src device claims membership in a Hive
  //   srcId = 0x1926 <-> dstId = 0;
  //
  //  Dst device claims membership in a Hive
  //   srcId = 0 <-> dstId = 0x1123;
  //
  //  Both device claims membership in a Hive
  //  and the  Hives are different
  //   srcId = 0x1926 <-> dstId = 0x1123;
  //
  if ((dst_hive_id != src_hive_id) || (dst_hive_id == 0)) {
    return GetPcieBlit(dst_agent, src_agent);
  }

  // Accommodates platforms where devices have xGMI
  // links but without sdmaXgmiEngines e.g. Vega 20
  if (properties_.NumSdmaXgmiEngines == 0) {
    return GetPcieBlit(dst_agent, src_agent);
  }

  return GetXgmiBlit(dst_agent);
}

void GpuAgent::Trim() {
  Agent::Trim();
  AsyncReclaimScratchQueues();
  std::lock_guard<std::mutex> lock(scratch_lock_);
  scratch_cache_.trim(false);
}

void GpuAgent::InitAllocators() {
  for (const auto& pool : GetNearestCpuAgent()->regions()) {
    if (pool->kernarg()) {
      const core::MemoryRegion* pool_ptr = pool.get();
      system_allocator_ = [pool_ptr](size_t size, size_t alignment,
                                 MemoryRegion::AllocateFlags alloc_flags) -> void* {
        assert(alignment <= os::PageSize());
        void* ptr = nullptr;
        return (HSA_STATUS_SUCCESS ==
                core::Runtime::runtime_singleton_->AllocateMemory(pool_ptr, size, alloc_flags, &ptr))
            ? ptr
            : nullptr;
      };

      system_deallocator_ = [](void* ptr) { core::Runtime::runtime_singleton_->FreeMemory(ptr); };
    }
  }
  assert(system_allocator_ && "Nearest NUMA node did not have a kernarg pool.");

  // Setup this GPU's fine-grain and coarse-grain allocators.
  for (const auto& region : regions()) {
    const AMD::MemoryRegion* amd_region = static_cast<const AMD::MemoryRegion*>(region.get());

    auto region_allocator = [amd_region](size_t size,
                                     MemoryRegion::AllocateFlags alloc_flags) -> void* {
      void* ptr = nullptr;
       return (HSA_STATUS_SUCCESS ==
               core::Runtime::runtime_singleton_->AllocateMemory(amd_region, size, alloc_flags, &ptr))
           ? ptr
           : nullptr;
    };

    auto region_deallocator = [](void* ptr) { core::Runtime::runtime_singleton_->FreeMemory(ptr); };

    if (amd_region->IsLocalMemory() && amd_region->fine_grain()) {
      finegrain_allocator_ = region_allocator;
      finegrain_deallocator_ = region_deallocator;
    } else if (amd_region->IsGeneralCoarseLocal()) {
      coarsegrain_allocator_ = region_allocator;
      coarsegrain_deallocator_ = region_deallocator;
    }
  }
  assert(finegrain_allocator_ && "GPU agent does not have a fine-grain allocator");
  assert(coarsegrain_allocator_ && "GPU agent does not have a coarse-grain allocator");
}

core::Agent* GpuAgent::GetNearestCpuAgent() const {
  core::Agent* nearCpu = nullptr;
  uint32_t dist = -1u;
  for (auto cpu : core::Runtime::runtime_singleton_->cpu_agents()) {
    const core::Runtime::LinkInfo link_info =
        core::Runtime::runtime_singleton_->GetLinkInfo(node_id(), cpu->node_id());
    if (link_info.info.numa_distance < dist) {
      dist = link_info.info.numa_distance;
      nearCpu = cpu;
    }
  }
  return nearCpu;
}

hsa_status_t ConvertHsaKmtPcSamplingInfoToHsa(HsaPcSamplingInfo* hsaKmtPcSampling,
                                              hsa_ven_amd_pcs_configuration_t* hsaPcSampling) {
  assert(hsaKmtPcSampling && "Invalid hsaKmtPcSampling");
  assert(hsaPcSampling && "Invalid hsaPcSampling");

  switch (hsaKmtPcSampling->method) {
    case HSA_PC_SAMPLING_METHOD_KIND_HOSTTRAP_V1:
      hsaPcSampling->method = HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1;
      break;
    case HSA_PC_SAMPLING_METHOD_KIND_STOCHASTIC_V1:
      hsaPcSampling->method = HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1;
      break;
    default:
      // Sampling method not supported do not return this method to the user
      return HSA_STATUS_ERROR;
  }
  switch (hsaKmtPcSampling->units) {
    case HSA_PC_SAMPLING_UNIT_INTERVAL_MICROSECONDS:
      hsaPcSampling->units = HSA_VEN_AMD_PCS_INTERVAL_UNITS_MICRO_SECONDS;
      break;
    case HSA_PC_SAMPLING_UNIT_INTERVAL_CYCLES:
      hsaPcSampling->units = HSA_VEN_AMD_PCS_INTERVAL_UNITS_CLOCK_CYCLES;
      break;
    case HSA_PC_SAMPLING_UNIT_INTERVAL_INSTRUCTIONS:
      hsaPcSampling->units = HSA_VEN_AMD_PCS_INTERVAL_UNITS_INSTRUCTIONS;
      break;
    default:
      // Sampling unit not supported do not return this method to the user
      return HSA_STATUS_ERROR;
  }

  hsaPcSampling->min_interval = hsaKmtPcSampling->value_min;
  hsaPcSampling->max_interval = hsaKmtPcSampling->value_max;
  hsaPcSampling->flags = hsaKmtPcSampling->flags;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::PcSamplingIterateConfig(hsa_ven_amd_pcs_iterate_configuration_callback_t cb,
                                               void* cb_data) {
   uint32_t size = 0;

  if (!core::Runtime::runtime_singleton_->KfdVersion().supports_exception_debugging)
    return HSA_STATUS_ERROR;

  // First query to get size of list needed
  HSAKMT_STATUS ret = HSAKMT_CALL(hsaKmtPcSamplingQueryCapabilities(node_id(), NULL, 0, &size));
  if (ret != HSAKMT_STATUS_SUCCESS || size == 0) return HSA_STATUS_ERROR;

  std::vector<HsaPcSamplingInfo> sampleInfoList(size);
  ret = HSAKMT_CALL(hsaKmtPcSamplingQueryCapabilities(node_id(), sampleInfoList.data(), sampleInfoList.size(),
                                          &size));

  if (ret != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  for (uint32_t i = 0; i < size; i++) {
    hsa_ven_amd_pcs_configuration_t hsaPcSampling;
    if (ConvertHsaKmtPcSamplingInfoToHsa(&sampleInfoList[i], &hsaPcSampling) == HSA_STATUS_SUCCESS
        && cb(&hsaPcSampling, cb_data) == HSA_STATUS_INFO_BREAK)
          return HSA_STATUS_SUCCESS;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::PcSamplingCreate(pcs::PcsRuntime::PcSamplingSession& session) {
  hsa_status_t ret;
  HsaPcSamplingInfo sampleInfo = {};
  HsaPcSamplingTraceId thunkId;

  // IOCTL id does not exist at the moment, so passing 0 is OK,
  // since it will be overridden later in this function.
  ret = PcSamplingCreateFromId(0, session);
  if (ret != HSA_STATUS_SUCCESS) return ret;

  // Obtain the sampling information from the session.
  session.GetHsaKmtSamplingInfo(&sampleInfo);

  // Pass the sampling information to the kernel driver to create PC
  // sampling session.
  HSAKMT_STATUS retkmt = HSAKMT_CALL(hsaKmtPcSamplingCreate(node_id(), &sampleInfo, &thunkId));
  if (retkmt != HSAKMT_STATUS_SUCCESS) {
    return (retkmt == HSAKMT_STATUS_KERNEL_ALREADY_OPENED) ? (hsa_status_t)HSA_STATUS_ERROR_RESOURCE_BUSY
            : HSA_STATUS_ERROR;
  }

  debug_print("Created PC sampling session with thunkId:%d\n", thunkId);

  session.SetThunkId(thunkId);

  return ret;
}

hsa_status_t GpuAgent::PcSamplingCreateFromId(HsaPcSamplingTraceId ioctlId,
                                              pcs::PcsRuntime::PcSamplingSession& session) {
  // Determine the sampling method from the session
  hsa_ven_amd_pcs_method_kind_t sampling_method = session.method();

  pcs_data_t* pcs_data = nullptr;

  if (sampling_method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1) {
    pcs_data = &pcs_hosttrap_data_;
  } else if (sampling_method == HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1) {
    pcs_data = &pcs_stochastic_data_;
  } else {
    // Unsupported sampling method
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Ensure only one session is active at a time for the given method
  if (pcs_data->session)
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;  // TODO: For now, we can only have
                                               // 1 pc sampling session at a
                                               // time. As a final solution, we
                                               // want to be able to support
                                               // multiple sessions at a time.
                                               // But this makes the
                                               // session.HandleSampleData more
                                               // complicated if multiple
                                               // sessions have different buffer
                                               // sizes.

  // Initialize per-XCC structures
  pcs_data->num_xcc = properties_.NumXcc;

  // Detect if we need PM4 fallback (non-large-BAR systems cannot use CPU atomics on VRAM)
  pcs_data->use_pm4_fallback = !LargeBarEnabled();

  if (is_gfx1250()) pcs_data->use_pm4_fallback = true;

  // Allocate cache-line aligned per-XCC data array
  // Each per_xcc_pcs_data_t is 64-byte aligned to prevent false sharing between XCCs
  pcs_data->xcc_data = new per_xcc_pcs_data_t[pcs_data->num_xcc]();
  for (uint32_t i = 0; i < pcs_data->num_xcc; i++) {
    pcs_data->xcc_data[i].device_data = nullptr;  // Set during per-XCC device allocation
    pcs_data->xcc_data[i].host_write_offset = 0;
    pcs_data->xcc_data[i].host_read_offset = 0;
    pcs_data->xcc_data[i].lost_sample_count.store(0, std::memory_order_relaxed);
    pcs_data->xcc_data[i].which_buffer.store(0, std::memory_order_relaxed);
    pcs_data->xcc_data[i].thread = nullptr;
    pcs_data->xcc_data[i].done_sig0.handle = 0;
    pcs_data->xcc_data[i].done_sig1.handle = 0;
    pcs_data->xcc_data[i].host_buffer_begin = nullptr;  // Set after host_buffer allocation
    // PM4 drain resources (per-XCC to avoid races on multi-XCC systems)
    pcs_data->xcc_data[i].old_val = nullptr;
    pcs_data->xcc_data[i].cmd_data = nullptr;
    pcs_data->xcc_data[i].cmd_data_sz = 0;
    pcs_data->xcc_data[i].exec_pm4_signal.handle = 0;
  }

  // Create scope guard before per-XCC allocations to ensure cleanup on early return
  MAKE_NAMED_SCOPE_GUARD(freeResources, [&]() {
    // Free per-XCC data array and destroy signals
    if (pcs_data->xcc_data) {
      for (uint32_t i = 0; i < pcs_data->num_xcc; i++) {
        if (pcs_data->xcc_data[i].done_sig0.handle)
          HSA::hsa_signal_destroy(pcs_data->xcc_data[i].done_sig0);
        if (pcs_data->xcc_data[i].done_sig1.handle)
          HSA::hsa_signal_destroy(pcs_data->xcc_data[i].done_sig1);
        // Clean up per-XCC PM4 drain resources
        if (pcs_data->xcc_data[i].old_val) {
          system_deallocator()(pcs_data->xcc_data[i].old_val);
          pcs_data->xcc_data[i].old_val = nullptr;
        }
        if (pcs_data->xcc_data[i].cmd_data) {
          free(pcs_data->xcc_data[i].cmd_data);
          pcs_data->xcc_data[i].cmd_data = nullptr;
        }
        if (pcs_data->xcc_data[i].exec_pm4_signal.handle) {
          HSA::hsa_signal_destroy(pcs_data->xcc_data[i].exec_pm4_signal);
          pcs_data->xcc_data[i].exec_pm4_signal.handle = 0;
        }
      }
      delete[] pcs_data->xcc_data;
      pcs_data->xcc_data = nullptr;
    }

    if (pcs_data->device_data_base) {
      finegrain_deallocator()(pcs_data->device_data_base);
      pcs_data->device_data_base = nullptr;
    }
    if (pcs_data->host_buffer) {
      system_deallocator()(pcs_data->host_buffer);
      pcs_data->host_buffer = nullptr;
    }
    if (pcs_data->staging_buffer) {
      system_deallocator()(pcs_data->staging_buffer);
      pcs_data->staging_buffer = nullptr;
    }
  });

  // PM4 fallback requires PCSampling queue and per-XCC resources
  if (pcs_data->use_pm4_fallback) {
    // Force creating of PC Sampling queue to trigger exception early in case we exceed max
    // available CP queues on this agent
    queues_[QueuePCSampling].touch();

    // Allocate per-XCC PM4 resources to avoid races on multi-XCC systems
    for (uint32_t i = 0; i < pcs_data->num_xcc; i++) {
      // Allocate PM4 command buffer (4KB, same as amd_aql_queue->pm4_ib_size_b_)
      pcs_data->xcc_data[i].cmd_data_sz = 0x1000;
      pcs_data->xcc_data[i].cmd_data = (uint32_t*)malloc(pcs_data->xcc_data[i].cmd_data_sz);
      if (!pcs_data->xcc_data[i].cmd_data) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

      // Signal for PM4 completion
      if (HSA::hsa_signal_create(1, 0, NULL, &pcs_data->xcc_data[i].exec_pm4_signal) !=
          HSA_STATUS_SUCCESS)
        return HSA_STATUS_ERROR;

      // Staging area for atomic return value (must be host-accessible for PM4 COPY_DATA)
      pcs_data->xcc_data[i].old_val = (uint64_t*)system_allocator()(sizeof(uint64_t), 0x1000, 0);
      if (!pcs_data->xcc_data[i].old_val) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

      if (AMD::hsa_amd_agents_allow_access(1, &public_handle_, NULL, pcs_data->xcc_data[i].old_val) !=
          HSA_STATUS_SUCCESS)
        return HSA_STATUS_ERROR;
    }
  }
  // else: CPU atomic path - no queue or PM4 resources needed

  // Max trap buffer size (256 MB default) to limit device VRAM usage
  const size_t max_trap_buffer_size =
      core::Runtime::runtime_singleton_->flag().pc_sampling_max_device_buffer_size();

  /*
   * Per-XCC Device-Buffer to Host-Buffer to User-Buffer copy logic
   *
   * On multi-XCC GPUs, each XCC operates independently with its own set of
   * buffers and monitoring thread. This eliminates atomic contention
   * between XCCs that would occur with a shared buffer architecture.
   *
   * Device-buffer = buffer written by 2nd level trap handler (per-XCC, in VRAM)
   * Host-buffer   = buffer inside ROCr (per-XCC partition of system memory)
   * User-buffer   = Session buffer with size specified in PCSamplingSessionCreate
   *
   * Memory Layout (8 XCC example):
   *
   *   Device Memory (VRAM):
   *   +------------------+------------------+-----+------------------+
   *   | XCC0 DeviceBuf   | XCC1 DeviceBuf   | ... | XCC7 DeviceBuf   |
   *   | [meta][buf0|buf1]| [meta][buf0|buf1]| ... | [meta][buf0|buf1]|
   *   +------------------+------------------+-----+------------------+
   *
   *   Host Memory (System RAM):
   *   +------------------+------------------+-----+------------------+
   *   | XCC0 HostBuf     | XCC1 HostBuf     | ... | XCC7 HostBuf     |
   *   +------------------+------------------+-----+------------------+
   *                      ^
   *                      host_buffer_begin[1] points here
   *
   * Conditions for the buffer sizes:
   * - Host buffer is at least 2x bigger than device buffer (allows double-buffering)
   * - Host buffer is at least 2x bigger than User-Buffer (allows callback delivery)
   * - Each XCC gets an independent partition: per_xcc_host_buffer_size = total / num_xcc
   *
   * Threading model:
   * - Each XCC has exactly one dedicated monitoring thread
   * - Each XCC's thread only accesses its own xcc_data[xcc_id]
   * - Per-XCC mutex serializes thread vs PcSamplingFlush() for that XCC only
   * - No cross-XCC contention: XCC N cannot block XCC M
   *
   * Key:
   * Device-Buffer[==--][----] : Device-Buffer#0 has size 4*N, is half-full
   *                             Device-Buffer#1 has size 4*N, is empty
   *
   * Host-Buffer[=---------] : Host Buffer has size 10*N, contains N bytes of data.
   *
   * Per-XCC offsets (not global):
   *   wptr = host_write_offset (where device->host copies land)
   *   rptr = host_read_offset  (where user callback reads from)
   *
   * N will vary based on the User-buffer size. This example shows relative sizes
   * between each copy for a SINGLE XCC. Each XCC operates identically but independently.
   *
   * ============================================================================
   * SINGLE XCC EXAMPLE (same logic applies to each XCC independently)
   * ============================================================================
   *
   * 1. Initial state
   *    - User has created a new session with buffer size = 7*N
   *    - This XCC's partition is initialized
   *
   *    Device-Buffer[---][---]
   *    Host-Buffer[--------------] wptr=0 rptr=0
   *    User-Buffer[-------]
   *
   *    -- Device Buffer has size 3*N (each of 2 ping-pong buffers)
   *    -- Host-Buffer has size 14*N (2x User-Buffer, per-XCC)
   *    -- User-Buffer has size 7*N
   *
   * 2. Device Buffer#0 hits watermark (80% full)
   *    State at beginning:
   *    Device-Buffer[===][---]
   *    Host-Buffer[--------------]
   *    User-Buffer[-------]
   *
   *    -- Trap handler signals done_sig0, thread wakes up
   *    -- Copy 3*N from Device-Buffer#0 to Host-Buffer
   *    -- Trap handler now writes to Device-Buffer#1 (ping-pong swap)
   *    -- Not enough data to invoke user callback yet
   *
   *    State at end:
   *    Device-Buffer[---][=--]
   *    Host-Buffer[===-----------] wptr=3 rptr=0
   *    User-Buffer[-------]
   *
   * 3. Device Buffer#1 hits watermark
   *    State at beginning:
   *    Device-Buffer[---][===]
   *    Host-Buffer[===-----------]
   *    User-Buffer[-------]
   *
   *    -- Trap handler signals done_sig1, thread wakes up
   *    -- Copy 3*N from Device-Buffer#1 to Host-Buffer
   *    -- Trap handler now writes to Device-Buffer#0
   *    -- Still not enough data for user callback
   *
   *    State at end:
   *    Device-Buffer[=--][---]
   *    Host-Buffer[======--------] wptr=6 rptr=0
   *    User-Buffer[-------]
   *
   * 4. Device Buffer#0 hits watermark
   *    State at beginning:
   *    Device-Buffer[===][---]
   *    Host-Buffer[======--------]
   *    User-Buffer[-------]
   *
   *    -- Copy 3*N from Device-Buffer#0 to Host-Buffer
   *    -- Trap handler now writes to Device-Buffer#1
   *
   *    Device-Buffer[---][=--]
   *    Host-Buffer[=========-----] wptr=9 rptr=0
   *    User-Buffer[-------]
   *
   *    -- Now have enough data (9*N >= 7*N). Invoke user callback
   *    -- to copy 7*N to user. Callback is called under per-XCC mutex.
   *    -- NOTE: Samples from different XCCs may be delivered out of order
   *    -- (XCC0 callback before XCC3, etc.) - this is expected behavior.
   *
   *    Device-Buffer[---][=--]
   *    Host-Buffer[-------==-----] wptr=9 rptr=7
   *    User-Buffer[=======]
   *
   *    -- User processes User-Buffer
   *
   *    Device-Buffer[---][=--]
   *    Host-Buffer[-------==-----] wptr=9 rptr=7
   *    User-Buffer[-------]
   *
   * 5. Device Buffer#1 hits watermark
   *    State at end:
   *    Device-Buffer[=--][---]
   *    Host-Buffer[-------=====--] wptr=12 rptr=7
   *    User-Buffer[-------]
   *
   * 6. Device Buffer#0 hits watermark
   *    State at beginning:
   *    Device-Buffer[===][---]
   *    Host-Buffer[-------=====--] wptr=12 rptr=7
   *    User-Buffer[-------]
   *
   *    -- Not enough contiguous space after wptr (only 2*N left)
   *    -- DMA can only copy to contiguous memory, so we wrap around
   *    -- and copy to the beginning of this XCC's Host-Buffer partition
   *
   *    Device-Buffer[---][=--]
   *    Host-Buffer[===----=====--] wptr=3 rptr=7
   *    User-Buffer[-------]
   *
   *    -- Now have enough data. Invoke user callback.
   *    -- Callback receives two buffer segments for wrap-around:
   *    --   segment1 = index 7-12 (5*N bytes at end)
   *    --   segment2 = index 0-2  (2*N bytes at beginning)
   *
   *    Device-Buffer[---][=--]
   *    Host-Buffer[--=-----------] wptr=3 rptr=2
   *    User-Buffer[=======]
   *
   *    -- User processes User-Buffer
   *
   * 7. Device Buffer#1 hits watermark
   *    State at end:
   *    Device-Buffer[=--][---]
   *    Host-Buffer[--====--------] wptr=6 rptr=2
   *    User-Buffer[-------]
   *
   * ============================================================================
   * MULTI-XCC CONCURRENT OPERATION (8 XCC example)
   * ============================================================================
   *
   * Each XCC operates the above state machine independently:
   *
   *   XCC0: Host-Buffer[===-------] wptr=3 rptr=0  | Thread0 waiting on done_sig1
   *   XCC1: Host-Buffer[------====] wptr=10 rptr=6 | Thread1 in user callback
   *   XCC2: Host-Buffer[=---------] wptr=1 rptr=0  | Thread2 waiting on done_sig0
   *   ...
   *   XCC7: Host-Buffer[====------] wptr=4 rptr=0  | Thread7 copying from device
   *
   * No XCC blocks another. Lost sample counters are per-XCC to avoid races.
   *
   * Buffer sizing strategy:
   * - Total host allocation should be ~2x buffer_size (for double-buffering), NOT num_xcc * buffer_size
   * - Each XCC gets buffer_size / num_xcc share of the total
   * - Callbacks happen when aggregate data across all XCCs reaches buffer_size
   *
   * Example: buffer_size=1GB, num_xcc=4
   *   - per_xcc_host_buffer_size = 2 * (1GB / 4) = 512MB per XCC
   *   - Total host allocation = 512MB * 4 = 2GB (reasonable 2x overhead)
   *   - Callback triggers when sum of pending data across all XCCs >= 1GB
   */

  size_t trap_buffer_size = 0;
  size_t per_xcc_host_buffer_size = 0;

  // Per-XCC share of the requested buffer_size
  const size_t per_xcc_buffer_share = session.buffer_size() / pcs_data->num_xcc;

  if (per_xcc_buffer_share > 2 * max_trap_buffer_size) {
    // Large buffer request: use max trap buffer, scale host buffer proportionally
    trap_buffer_size = max_trap_buffer_size;
    per_xcc_host_buffer_size = 2 * AlignUp(per_xcc_buffer_share, trap_buffer_size);
  } else {
    // Normal case: trap buffer is half of per-XCC share
    trap_buffer_size = std::max(per_xcc_buffer_share / 2, session.sample_size());
    per_xcc_host_buffer_size = 2 * per_xcc_buffer_share;
  }

  // Ensure minimum viable buffer size (at least 2x sample size for double-buffering). Host
  // buffers must hold whole samples: the overflow clamp writes up to the free space, and a
  // partial sample would misalign every record read after it. AlignUp would work as well.
  per_xcc_host_buffer_size = std::max(AlignDown(per_xcc_host_buffer_size, session.sample_size()),
                                      2 * session.sample_size());
  trap_buffer_size = std::max(trap_buffer_size, session.sample_size());

  // Total host buffer ~= 2 * buffer_size (reasonable overhead, not num_xcc multiplier)
  pcs_data->host_buffer_size = per_xcc_host_buffer_size * pcs_data->num_xcc;
  pcs_data->per_xcc_host_buffer_size = per_xcc_host_buffer_size;
  pcs_data->host_buffer = (uint8_t*)system_allocator()(pcs_data->host_buffer_size, 0x1000, 0);
  if (!pcs_data->host_buffer) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  if (AMD::hsa_amd_agents_allow_access(1, &public_handle_, NULL, pcs_data->host_buffer) !=
      HSA_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  // Allocate staging buffer for combined callback delivery
  // Size = buffer_size (threshold for delivery). Data from all XCCs is copied here
  // before making a single callback to profiler. Protected by delivery_mutex.
  pcs_data->staging_buffer_size = session.buffer_size();
  pcs_data->staging_buffer = (uint8_t*)system_allocator()(pcs_data->staging_buffer_size, 0x1000, 0);
  if (!pcs_data->staging_buffer) {
    // Let freeResources scope guard handle cleanup of host_buffer
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  pcs_data->staging_offset = 0;

  // Cache per-XCC host buffer pointers (avoids calculation in hot path)
  for (uint32_t i = 0; i < pcs_data->num_xcc; i++) {
    pcs_data->xcc_data[i].host_buffer_begin =
        pcs_data->host_buffer + (i * per_xcc_host_buffer_size);
  }

  auto cpuAgent = GetNearestCpuAgent()->public_handle();
  hsa_agent_t agents_to_grant[2] = {cpuAgent, public_handle_};

  // Allocate contiguous device memory for all XCCs, each XCC gets deviceAllocSize bytes
  size_t deviceAllocSize = AlignUp(sizeof(pcs_sampling_data_t) + (2 * trap_buffer_size), 256);
  size_t totalDeviceAllocSize = deviceAllocSize * pcs_data->num_xcc;
  pcs_data->per_xcc_device_stride = deviceAllocSize;  // Cache for trap handler update in Destroy

  pcs_data->device_data_base = (pcs_sampling_data_t*)finegrain_allocator()(totalDeviceAllocSize, 0);
  if (pcs_data->device_data_base == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  if (AMD::hsa_amd_agents_allow_access(2, agents_to_grant, NULL, pcs_data->device_data_base) !=
      HSA_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  // Cache buf_size to avoid reading from device memory in hot path
  pcs_data->samples_per_trap_buffer = trap_buffer_size / session.sample_size();

  // Initialize device buffer for each XCC with metadata and double-buffer signals
  for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
    // Calculate this XCC's offset into the contiguous device allocation
    pcs_data->xcc_data[xcc_id].device_data =
        (pcs_sampling_data_t*)((uint8_t*)pcs_data->device_data_base + (xcc_id * deviceAllocSize));

    // Create host-side init structure (device memory may not be directly accessible)
    pcs_sampling_data_t* init_data =
        (pcs_sampling_data_t*)system_allocator()(sizeof(pcs_sampling_data_t), 0x1000, 0);
    if (!init_data) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

    MAKE_SCOPE_GUARD([&]() { system_deallocator()(init_data); });

    memset(init_data, 0, sizeof(*init_data));

    init_data->buf_size = pcs_data->samples_per_trap_buffer;

    if (HSA::hsa_signal_create(1, 0, NULL, &init_data->done_sig0) != HSA_STATUS_SUCCESS)
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    // Copy immediately so freeResources scope guard can clean up if done_sig1 creation fails
    pcs_data->xcc_data[xcc_id].done_sig0 = init_data->done_sig0;

    if (HSA::hsa_signal_create(1, 0, NULL, &init_data->done_sig1) != HSA_STATUS_SUCCESS)
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    pcs_data->xcc_data[xcc_id].done_sig1 = init_data->done_sig1;

    // Set watermarks at 80% to trigger early flush before buffer fills.
    // Trap handler signals when written samples reach watermark, allowing ROCR to copy
    // data while trap handler writes to the other buffer.
    constexpr float kPCSamplingWatermarkFraction = 0.8f;
    init_data->buf_watermark0 = kPCSamplingWatermarkFraction * init_data->buf_size;
    init_data->buf_watermark1 = kPCSamplingWatermarkFraction * init_data->buf_size;

    // DMA copy init structure to device (required for non-large BAR systems)
    if (DmaCopy(pcs_data->xcc_data[xcc_id].device_data, init_data, sizeof(*init_data)) !=
        HSA_STATUS_SUCCESS) {
      debug_print("Failed to dmaCopy for XCC %u!\n", xcc_id);
      return HSA_STATUS_ERROR;
    }

    // Zero-fill the sample data buffers following the metadata structure
    uint8_t* device_buf_ptr =
        reinterpret_cast<uint8_t*>(pcs_data->xcc_data[xcc_id].device_data) + sizeof(pcs_sampling_data_t);
    size_t count_in_bytes = deviceAllocSize - sizeof(pcs_sampling_data_t);
    size_t count_in_dwords = count_in_bytes / sizeof(uint32_t);
    if (DmaFill(device_buf_ptr, 0, count_in_dwords) != HSA_STATUS_SUCCESS) {
      debug_print("Failed to dmaFill for XCC %u!\n", xcc_id);
      return HSA_STATUS_ERROR;
    }
  }

  pcs_data->session = &session;

  // Trap handler adds XCC_ID * per_xcc_size to base address.
  // Preserve the other method's buffer pointer only if it has an active session.
  // Note: Create/Destroy are not thread-safe across methods - caller must serialize.
  pcs_sampling_data_t* hosttrap_buffers =
      (sampling_method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1)
          ? pcs_data->device_data_base
          : (pcs_hosttrap_data_.session ? pcs_hosttrap_data_.device_data_base : nullptr);
  pcs_sampling_data_t* stochastic_buffers =
      (sampling_method == HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1)
          ? pcs_data->device_data_base
          : (pcs_stochastic_data_.session ? pcs_stochastic_data_.device_data_base : nullptr);

  /* A stride of 0 tells the trap handler to use the buffer base directly.  A single-XCC
     agent allocates one buffer, so the base is the only valid address. */
  const uint32_t per_xcc_size =
      (properties_.NumXcc > 1) ? static_cast<uint32_t>(deviceAllocSize) : 0;

  if (UpdateTrapHandlerWithPCS(hosttrap_buffers, stochastic_buffers, per_xcc_size) !=
      HSA_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  session.SetThunkId(ioctlId);

  freeResources.Dismiss();

  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::PcSamplingDestroy(pcs::PcsRuntime::PcSamplingSession& session) {
  if (PcSamplingStop(session) != HSA_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  HSAKMT_STATUS retKmt = HSAKMT_CALL(hsaKmtPcSamplingDestroy(node_id(), session.ThunkId()));
  hsa_ven_amd_pcs_method_kind_t sampling_method = session.method();

  pcs_data_t* pcs_data = nullptr;

  if (sampling_method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1) {
    pcs_data = &pcs_hosttrap_data_;
  } else if (sampling_method == HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1) {
    pcs_data = &pcs_stochastic_data_;
  } else {
    // Unsupported sampling method
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Session is made inactive
  pcs_data->session = nullptr;

  pcs_sampling_data_t* hosttrap_buffers =
      (sampling_method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1)
          ? nullptr  // Clear hosttrap (being destroyed)
          : pcs_hosttrap_data_.device_data_base;  // Preserve if still active
  pcs_sampling_data_t* stochastic_buffers =
      (sampling_method == HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1)
          ? nullptr  // Clear stochastic (being destroyed)
          : pcs_stochastic_data_.device_data_base;  // Preserve if still active

  uint32_t per_xcc_size = 0;
  if (properties_.NumXcc > 1) {
    if (hosttrap_buffers)
      per_xcc_size = std::max(per_xcc_size,
                              static_cast<uint32_t>(pcs_hosttrap_data_.per_xcc_device_stride));
    if (stochastic_buffers)
      per_xcc_size = std::max(per_xcc_size,
                              static_cast<uint32_t>(pcs_stochastic_data_.per_xcc_device_stride));
  }

  hsa_status_t tma_status = UpdateTrapHandlerWithPCS(hosttrap_buffers, stochastic_buffers, per_xcc_size);
  if (tma_status != HSA_STATUS_SUCCESS) {
    debug_print("Warning: UpdateTrapHandlerWithPCS failed in PcSamplingDestroy (status=%d)\n", tma_status);
  }

  // Destroy per-XCC signals, PM4 resources, and free xcc_data array
  if (pcs_data->xcc_data) {
    for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
      if (pcs_data->xcc_data[xcc_id].done_sig0.handle)
        HSA::hsa_signal_destroy(pcs_data->xcc_data[xcc_id].done_sig0);
      if (pcs_data->xcc_data[xcc_id].done_sig1.handle)
        HSA::hsa_signal_destroy(pcs_data->xcc_data[xcc_id].done_sig1);
      // Clean up per-XCC PM4 drain resources
      if (pcs_data->xcc_data[xcc_id].old_val) {
        system_deallocator()(pcs_data->xcc_data[xcc_id].old_val);
        pcs_data->xcc_data[xcc_id].old_val = nullptr;
      }
      if (pcs_data->xcc_data[xcc_id].cmd_data) {
        free(pcs_data->xcc_data[xcc_id].cmd_data);
        pcs_data->xcc_data[xcc_id].cmd_data = nullptr;
      }
      if (pcs_data->xcc_data[xcc_id].exec_pm4_signal.handle) {
        HSA::hsa_signal_destroy(pcs_data->xcc_data[xcc_id].exec_pm4_signal);
        pcs_data->xcc_data[xcc_id].exec_pm4_signal.handle = 0;
      }
    }
    delete[] pcs_data->xcc_data;
    pcs_data->xcc_data = nullptr;
  }

  if (pcs_data->device_data_base) {
    finegrain_deallocator()(pcs_data->device_data_base);
    pcs_data->device_data_base = nullptr;
  }

  if (pcs_data->host_buffer) {
    system_deallocator()(pcs_data->host_buffer);
    pcs_data->host_buffer = nullptr;
  }

  if (pcs_data->staging_buffer) {
    system_deallocator()(pcs_data->staging_buffer);
    pcs_data->staging_buffer = nullptr;
  }

  return (retKmt == HSAKMT_STATUS_SUCCESS) ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
}

hsa_status_t GpuAgent::PcSamplingStart(pcs::PcsRuntime::PcSamplingSession& session) {
  if (session.isActive()) return HSA_STATUS_SUCCESS;

  auto method = session.method();

  pcs_data_t* pcs_data = nullptr;
  const char* thread_name = nullptr;
  if (method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1) {
    pcs_data = &pcs_hosttrap_data_;
    thread_name = "PcSamplingHostTrapThread";
  } else if (method == HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1) {
    pcs_data = &pcs_stochastic_data_;
    thread_name = "PcSamplingStochasticThread";
  } else {
    // Unsupported sampling method
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (pcs_data->session && pcs_data->session->isActive()) {
    debug_warning("Already have a PC sampling session in progress!");
    return (hsa_status_t)HSA_STATUS_ERROR_RESOURCE_BUSY;
  }

  pcs_data->session = &session;
  pcs_data->session->start();

  // Reset per-XCC state for a fresh session. PcSamplingStop uses -1 on the
  // done signals as an exit sentinel to wake worker threads, so restore the
  // expected initial values before creating new monitoring threads.
  //
  // which_buffer is deliberately left alone: it shadows bit 63 of the device's buf_write_val,
  // which survives a stop/start pair. Forcing it back to 0 here would make the host drain
  // buf_written_val0 while the trap handler keeps filling buffer 1, and the WAIT_REG_MEM in
  // the PM4 flush path would then poll for a count that never arrives.
  for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
    pcs_data->xcc_data[xcc_id].host_write_offset = 0;
    pcs_data->xcc_data[xcc_id].host_read_offset = 0;
    HSA::hsa_signal_store_screlease(pcs_data->xcc_data[xcc_id].done_sig0, 1);
    HSA::hsa_signal_store_screlease(pcs_data->xcc_data[xcc_id].done_sig1, 1);
  }
  pcs_data->consumer_exit.store(false, std::memory_order_relaxed);
  pcs_data->pending_flush_count = 0;

  struct ThreadData {
    GpuAgent* agent;
    pcs_data_t* pcs_data;
    const char* thread_name_base;
    uint32_t xcc_id;
  };

  // Create one sampling thread per XCC to handle buffer flushes independently.
  // Each thread is lightweight - uses hsa_signal_wait with HSA_WAIT_STATE_BLOCKED which
  // yields to the OS scheduler (kernel-level futex wait), not busy-spinning.
  //
  // TODO: Future optimization for large multi-GPU systems (e.g., 8 GPUs × 8 XCCs = 64 threads):
  // Consider thread pooling where a single thread monitors multiple XCCs for lower sampling
  // frequencies (higher latency tolerance). The 1:1 model is simple and correct for now -
  // single-producer-single-consumer per XCC eliminates all cross-XCC coordination overhead.
  for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
    auto* thread_data = new ThreadData{this, pcs_data, thread_name, xcc_id};

    pcs_data->xcc_data[xcc_id].thread = os::CreateThread(
        [](void* arg) -> void {
          auto* thread_data = static_cast<ThreadData*>(arg);
          try {
            GpuAgent* agent = thread_data->agent;
            pcs_data_t* pcs_data = thread_data->pcs_data;
            uint32_t xcc_id = thread_data->xcc_id;

            // Create thread name with XCC ID for easier debugging
            char thread_name[64];
            int written = snprintf(thread_name, sizeof(thread_name), "%s_XCC%u",
                                   thread_data->thread_name_base, xcc_id);
            assert(written > 0 && (size_t)written < sizeof(thread_name));
            // The assert is compiled out under NDEBUG; on an encoding error the
            // buffer is indeterminate, so fall back to a fixed diagnostic label.
            if (written < 0) snprintf(thread_name, sizeof(thread_name), "pcs_xcc");

            agent->PcSamplingThreadPerXCC(*pcs_data, xcc_id, thread_name);
          } catch (...) {
            debug_print("Exception caught in PcSamplingThreadPerXCC (XCC %u). Exiting the thread!\n",
                        thread_data->xcc_id);
          }
          delete thread_data;
        },
        thread_data);

    if (!pcs_data->xcc_data[xcc_id].thread) {
      delete thread_data;

      // Cleanup any sampling threads that were already created for earlier XCCs
      // before reporting the failure for this XCC.
      pcs_data->session->stop();
      for (uint32_t cleanup_xcc_id = 0; cleanup_xcc_id < xcc_id; cleanup_xcc_id++) {
        if (pcs_data->xcc_data[cleanup_xcc_id].thread) {
          // Wake up blocked thread by sending exit sentinel (-1) before waiting.
          // Threads are blocked in infinite signal wait and must be woken first.
          HSA::hsa_signal_store_screlease(pcs_data->xcc_data[cleanup_xcc_id].done_sig0, -1);
          HSA::hsa_signal_store_screlease(pcs_data->xcc_data[cleanup_xcc_id].done_sig1, -1);
          os::WaitForThread(pcs_data->xcc_data[cleanup_xcc_id].thread);
          os::CloseThread(pcs_data->xcc_data[cleanup_xcc_id].thread);
          pcs_data->xcc_data[cleanup_xcc_id].thread = nullptr;
        }
      }

      throw AMD::hsa_exception(HSA_STATUS_ERROR_OUT_OF_RESOURCES,
                               "Failed to start PC Sampling thread.");
    }
  }

  // Create consumer thread for aggregated callback delivery
  try {
    pcs_data->consumer_thread = std::thread([this, pcs_data]() {
      PcSamplingConsumerThread(*pcs_data);
    });
  } catch (...) {
    // Consumer thread creation failed - cleanup XCC threads
    pcs_data->session->stop();
    for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
      if (pcs_data->xcc_data[xcc_id].thread) {
        HSA::hsa_signal_store_screlease(pcs_data->xcc_data[xcc_id].done_sig0, -1);
        HSA::hsa_signal_store_screlease(pcs_data->xcc_data[xcc_id].done_sig1, -1);
        os::WaitForThread(pcs_data->xcc_data[xcc_id].thread);
        os::CloseThread(pcs_data->xcc_data[xcc_id].thread);
        pcs_data->xcc_data[xcc_id].thread = nullptr;
      }
    }
    pcs_data->session = nullptr;
    throw AMD::hsa_exception(HSA_STATUS_ERROR_OUT_OF_RESOURCES,
                             "Failed to start PC Sampling consumer thread.");
  }

  if (HSAKMT_CALL(hsaKmtPcSamplingStart(node_id(), session.ThunkId())) == HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_SUCCESS;

  // Cleanup threads if kernel driver failed to start sampling
  debug_print("Failed to start PC sampling session with thunkId:%d\n", session.ThunkId());
  pcs_data->session->stop();

  // Stop consumer thread first.
  // Store + notify must be under same lock to prevent lost-wakeup race.
  // The consumer's wait() predicate checks consumer_exit under this same lock, so either:
  // 1. Consumer is waiting: we set exit flag, then notify wakes it up
  // 2. Consumer checks predicate: it sees exit=true and doesn't wait
  {
    std::lock_guard<std::mutex> lock(pcs_data->consumer_mutex);
    pcs_data->consumer_exit.store(true, std::memory_order_relaxed);
    pcs_data->consumer_cv.notify_one();
  }
  if (pcs_data->consumer_thread.joinable()) {
    pcs_data->consumer_thread.join();
  }

  // Stop XCC threads
  for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
    if (pcs_data->xcc_data[xcc_id].thread) {
      HSA::hsa_signal_store_screlease(pcs_data->xcc_data[xcc_id].done_sig0, -1);
      HSA::hsa_signal_store_screlease(pcs_data->xcc_data[xcc_id].done_sig1, -1);
      os::WaitForThread(pcs_data->xcc_data[xcc_id].thread);
      os::CloseThread(pcs_data->xcc_data[xcc_id].thread);
      pcs_data->xcc_data[xcc_id].thread = nullptr;
    }
  }
  pcs_data->session = nullptr;

  return HSA_STATUS_ERROR;
}

hsa_status_t GpuAgent::PcSamplingStop(pcs::PcsRuntime::PcSamplingSession& session) {
  if (!session.isActive()) return HSA_STATUS_SUCCESS;

  pcs_data_t* pcs_data = nullptr;
  auto method = session.method();

  if (method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1) {
    pcs_data = &pcs_hosttrap_data_;
  } else if (method == HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1) {
    pcs_data = &pcs_stochastic_data_;
  } else {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Stop sampling at KFD level first - this ensures no new trap handler invocations.
  // Must happen before session.stop() so that isActive() check in flush spin loop
  // doesn't race with trap handlers still writing to buffers.
  HSAKMT_STATUS retKmt = HSAKMT_CALL(hsaKmtPcSamplingStop(node_id(), session.ThunkId()));

  // Now safe to mark session inactive - trap handlers are quiesced
  session.stop();

  // Wake up XCC threads waiting on signals by setting value to -1 (exit sentinel)
  for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
    HSA::hsa_signal_store_screlease(pcs_data->xcc_data[xcc_id].done_sig0, -1);
    HSA::hsa_signal_store_screlease(pcs_data->xcc_data[xcc_id].done_sig1, -1);
  }

  // Wait for all per-XCC threads to exit
  for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
    if (pcs_data->xcc_data[xcc_id].thread) {
      os::WaitForThread(pcs_data->xcc_data[xcc_id].thread);
      os::CloseThread(pcs_data->xcc_data[xcc_id].thread);
      pcs_data->xcc_data[xcc_id].thread = nullptr;
    }
  }

  // Stop consumer thread before final flush. This ordering is intentional:
  // 1. XCC threads have already exited, so host_read/write_offset are stable
  // 2. Consumer may have unprocessed notifications - that's OK, Flush handles it
  // 3. Stopping consumer first avoids wasteful concurrent access (both use same buffers/mutexes)
  // 4. Final flush reads all data from host buffers and delivers via callback
  //
  // Store + notify must be under same lock to prevent lost-wakeup race.
  // The consumer's wait() predicate checks consumer_exit under this same lock, so either:
  // 1. Consumer is waiting: we set exit flag, then notify wakes it up
  // 2. Consumer checks predicate: it sees exit=true and doesn't wait
  {
    std::lock_guard<std::mutex> lock(pcs_data->consumer_mutex);
    pcs_data->consumer_exit.store(true, std::memory_order_relaxed);
    pcs_data->consumer_cv.notify_one();
  }
  if (pcs_data->consumer_thread.joinable()) {
    pcs_data->consumer_thread.join();
  }

  // Flush any remaining samples after consumer is stopped.
  // This delivers partial data that didn't reach callback threshold.
  PcSamplingFlush(session);

  pcs_data->session = nullptr;

  return (retKmt == HSAKMT_STATUS_SUCCESS) ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
}

hsa_status_t GpuAgent::PcSamplingFlushDeviceBuffersPerXCC(
    pcs_data_t* pcs_data, pcs::PcsRuntime::PcSamplingSession& session, uint32_t xcc_id) {
  // pcs_data is passed directly - no method dispatch needed (eliminates branch in hot path)

  if (!pcs_data->xcc_data[xcc_id].device_data) {
    return HSA_STATUS_SUCCESS;
  }

  uint32_t next_buffer;
  uint64_t reset_write_val;
  uint32_t to_copy = 0;
  uint8_t* buffer[2];

  // Get references to this XCC's buffers and state (using cached values)
  const uint32_t which_buffer =
      pcs_data->xcc_data[xcc_id].which_buffer.load(std::memory_order_acquire);
  const size_t per_xcc_host_buffer_size = pcs_data->per_xcc_host_buffer_size;
  uint8_t* host_buffer_begin = pcs_data->xcc_data[xcc_id].host_buffer_begin;
  const size_t samples_per_trap_buffer = pcs_data->samples_per_trap_buffer;

  // Double buffers start after the metadata structure
  buffer[0] = reinterpret_cast<uint8_t*>(pcs_data->xcc_data[xcc_id].device_data) + sizeof(pcs_sampling_data_t);
  buffer[1] = buffer[0] + samples_per_trap_buffer * session.sample_size();

  /*
   * Double-buffer atomic swap mechanism:
   * We use a double-buffer mechanism so that trap handler calls are writing to one buffer while
   * rocr is copying data from the other buffer.
   *
   * 1. Atomically swap buffers on the device. Future trap handler calls will put their data into
   *    next_buffer.
   * 2. Return a 64-bit packed value to ROCr; the upper bit is the old buffer and can be ignored.
   *    The lower 63 bits are how many trap handler entrances happened before the atomic swap
   *    i.e., what value to wait for in buf_written_val to know all previous trap entries were
   *    done.
   *
   * CPU atomic exchange on fine-grained memory bypasses per-XCC GL2 cache.
   */
  next_buffer = (which_buffer + 1) % 2;
  reset_write_val = (uint64_t)next_buffer << 63;

  uint64_t sample_count = rocr::atomic::Exchange(
      reinterpret_cast<uint64_t*>(&pcs_data->xcc_data[xcc_id].device_data->buf_write_val), reset_write_val,
      std::memory_order_acq_rel);

  // Mask off upper bit to get sample count from old value
  sample_count &= (ULLONG_MAX >> 1);

  // Clamp to buffer capacity if overflow occurred (samples were lost)
  if (sample_count > samples_per_trap_buffer) {
    pcs_data->xcc_data[xcc_id].lost_sample_count.fetch_add(
        sample_count - samples_per_trap_buffer, std::memory_order_relaxed);
    sample_count = samples_per_trap_buffer;
  }

  to_copy = sample_count * session.sample_size();

  // Calculate write position in this XCC's circular host buffer region
  uint64_t write_offset = pcs_data->xcc_data[xcc_id].host_write_offset;

  uint64_t buffer_offset = write_offset % per_xcc_host_buffer_size;
  uint8_t* host_write_ptr = host_buffer_begin + buffer_offset;
  size_t contiguous_space = per_xcc_host_buffer_size - buffer_offset;
  size_t bytes_copied = 0;

  if (to_copy > 0) {
    // Use atomics for synchronization with GPU - rocr::atomic provides
    // cross-platform atomic operations with proper memory ordering.
    uint32_t* bwv_written = (which_buffer == 0)
        ? &pcs_data->xcc_data[xcc_id].device_data->buf_written_val0
        : &pcs_data->xcc_data[xcc_id].device_data->buf_written_val1;

    // Wait for GPU to finish writing samples (per-XCC isolation eliminates contention)
    // Check session.isActive() to avoid spinning forever if session is stopping.
    uint32_t expected_written = (uint32_t)sample_count;

    while (rocr::atomic::Load(bwv_written, std::memory_order_acquire) < expected_written) {
      // Exit early if session is being stopped - prevents infinite spin during shutdown
      if (!session.isActive()) {
        uint32_t actual_written = rocr::atomic::Load(bwv_written, std::memory_order_acquire);
        if (actual_written < expected_written) {
          pcs_data->xcc_data[xcc_id].lost_sample_count.fetch_add(
              expected_written - actual_written, std::memory_order_relaxed);
        }
        sample_count = actual_written;
        to_copy = sample_count * session.sample_size();
        break;
      }
      cpu_relax();
    }

    // NOTE: Caller (PcSamplingFlush or PcSamplingThreadPerXCC) must hold host_buffer_mutex.
    // Lock protects host_read_offset and prevents TOCTOU race with consumer thread.

    // Guard against host buffer overflow: ensure write doesn't lap the reader
    uint64_t read_offset = pcs_data->xcc_data[xcc_id].host_read_offset;
    bytes_copied = to_copy;

    if ((write_offset + bytes_copied) - read_offset > per_xcc_host_buffer_size) {
      // Host buffer overflow: would overwrite unread data. Drop samples to prevent corruption.
      size_t overflow_bytes = (write_offset + bytes_copied) - read_offset - per_xcc_host_buffer_size;
      pcs_data->xcc_data[xcc_id].lost_sample_count.fetch_add(
          overflow_bytes / session.sample_size(), std::memory_order_relaxed);
      debug_print("PC Sampling XCC %u: host buffer overflow, dropped %zu bytes\n",
                  xcc_id, overflow_bytes);
      // Clamp bytes_copied to available space
      bytes_copied = per_xcc_host_buffer_size - (write_offset - read_offset);
    }

    // Copy samples to host buffer, handling wrap-around if needed
    if (bytes_copied > 0) {
      size_t first_copy = std::min(bytes_copied, contiguous_space);
      size_t second_copy = bytes_copied - first_copy;
      memcpy(host_write_ptr, buffer[which_buffer], first_copy);
      if (second_copy > 0) {
        memcpy(host_buffer_begin, buffer[which_buffer] + first_copy, second_copy);
      }
      pcs_data->xcc_data[xcc_id].host_write_offset = write_offset + bytes_copied;
    }

    // Reset written counter so trap handler can reuse this buffer
    rocr::atomic::Store(bwv_written, 0U, std::memory_order_release);
  }

  pcs_data->xcc_data[xcc_id].which_buffer.store(next_buffer, std::memory_order_release);
  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::PcSamplingFlushDeviceBuffersPerXCC_PM4(
    pcs_data_t* pcs_data, pcs::PcsRuntime::PcSamplingSession& session, uint32_t xcc_id) {
  // Drain the trap buffers entirely on the command processor so the copy stays in the same
  // coherent domain as the trap handler's payload writes.
  // Uses ATOMIC_MEM for buffer swap, WAIT_REG_MEM + DMA_DATA for copy, WRITE_DATA for reset.

  if (!pcs_data->xcc_data[xcc_id].device_data) {
    return HSA_STATUS_SUCCESS;
  }

  // ExecutePM4 stages the command stream in the queue's single indirect buffer and returns as
  // soon as the doorbell is rung, so a concurrent submission would overwrite commands the
  // command processor has not fetched yet. Hold the lock across both submit-and-wait pairs.
  std::lock_guard<std::mutex> pm4_lock(pcs_pm4_mutex_);

  uint32_t next_buffer;
  uint64_t reset_write_val;
  uint32_t to_copy = 0;

  // PM4 command sizes (in DWORDs)
  const uint32_t atomic_ex_cmd_sz = 9;
  const uint32_t wait_reg_mem_cmd_sz = 7;
  const uint32_t acquire_mem_cmd_sz = 8;
  const uint32_t dma_data_cmd_sz = 7;
  const uint32_t copy_data_cmd_sz = 6;
  const uint32_t write_data_cmd_sz = 5;
  const uint32_t pred_exec_cmd_sz = 2;

  // Get references to this XCC's buffers and state (using cached values)
  const uint32_t which_buffer =
      pcs_data->xcc_data[xcc_id].which_buffer.load(std::memory_order_acquire);
  const size_t per_xcc_host_buffer_size = pcs_data->per_xcc_host_buffer_size;
  uint8_t* host_buffer_begin = pcs_data->xcc_data[xcc_id].host_buffer_begin;
  const size_t samples_per_trap_buffer = pcs_data->samples_per_trap_buffer;

  // Per-XCC scratch (cmd_data / old_val / exec_pm4_signal): each thread builds its
  // command stream and owns its completion signal independently. The shared-queue
  // submit-and-wait itself is serialized by pcs_pm4_mutex_ (see lock above).
  uint32_t* cmd_data = pcs_data->xcc_data[xcc_id].cmd_data;
  const size_t cmd_data_sz = pcs_data->xcc_data[xcc_id].cmd_data_sz;
  uint64_t* old_val = pcs_data->xcc_data[xcc_id].old_val;
  hsa_signal_t& exec_pm4_signal = pcs_data->xcc_data[xcc_id].exec_pm4_signal;

  // Device buffer addresses for PM4 commands
  uint64_t buf_write_val_addr =
      reinterpret_cast<uint64_t>(&pcs_data->xcc_data[xcc_id].device_data->buf_write_val);
  uint64_t buf_written_val_addr[2] = {
      reinterpret_cast<uint64_t>(&pcs_data->xcc_data[xcc_id].device_data->buf_written_val0),
      reinterpret_cast<uint64_t>(&pcs_data->xcc_data[xcc_id].device_data->buf_written_val1)};

  // Device sample buffers (start after pcs_sampling_data_t header)
  uint8_t* device_buffer[2];
  device_buffer[0] =
      reinterpret_cast<uint8_t*>(pcs_data->xcc_data[xcc_id].device_data) + sizeof(pcs_sampling_data_t);
  device_buffer[1] = device_buffer[0] + samples_per_trap_buffer * session.sample_size();

  /*
   * Double-buffer atomic swap mechanism (PM4 drain path):
   * We use a double-buffer mechanism so that trap handler calls are writing to one buffer while
   * ROCr is copying data from the other buffer.
   *
   * 1. Atomically swap buffers on the device via ATOMIC_MEM PM4 command. Future trap handler
   *    calls will put their data into next_buffer.
   * 2. Return a 64-bit packed value to ROCr; the upper bit is the old buffer and can be ignored.
   *    The lower 63 bits are how many trap handler entrances happened before the atomic swap
   *    i.e., what value to wait for in buf_written_val to know all previous trap entries were
   *    done.
   */
  next_buffer = (which_buffer + 1) % 2;
  reset_write_val = (uint64_t)next_buffer << 63;

  // Build PM4 command packet for atomic buffer swap
  unsigned int i = 0;
  if (properties_.NumXcc > 1) i += pred_exec_cmd_sz;  // Reserve space for PRED_EXEC
  memset(cmd_data, 0, cmd_data_sz);

  // ATOMIC_MEM: Atomically swap buf_write_val, return old value
  cmd_data[i++] = PM4_HDR(PM4_HDR_IT_OPCODE_ATOMIC_MEM, atomic_ex_cmd_sz);
  cmd_data[i++] = PM4_ATOMIC_MEM_DW1_ATOMIC(PM4_ATOMIC_MEM_GL2_OP_ATOMIC_SWAP_RTN_64);
  cmd_data[i++] = PM4_ATOMIC_MEM_DW2_ADDR_LO(buf_write_val_addr);
  cmd_data[i++] = PM4_ATOMIC_MEM_DW3_ADDR_HI(buf_write_val_addr >> 32);
  cmd_data[i++] = PM4_ATOMIC_MEM_DW4_SRC_DATA_LO((uint64_t)reset_write_val);
  cmd_data[i++] = PM4_ATOMIC_MEM_DW5_SRC_DATA_HI(((uint64_t)reset_write_val) >> 32);
  i += 3;  // Reserved DWORDs

  // COPY_DATA: Copy atomic return value to host-accessible old_val
  cmd_data[i++] = PM4_HDR(PM4_HDR_IT_OPCODE_COPY_DATA, copy_data_cmd_sz);
  cmd_data[i++] =
      PM4_COPY_DATA_DW1(PM4_COPY_DATA_SRC_SEL_ATOMIC_RETURN_DATA | PM4_COPY_DATA_DST_SEL_TC_12 |
                        PM4_COPY_DATA_COUNT_SEL | PM4_COPY_DATA_WR_CONFIRM);
  i += 2;  // Reserved
  cmd_data[i++] = PM4_COPY_DATA_DW4_DST_ADDR_LO((uint64_t)old_val);
  cmd_data[i++] = PM4_COPY_DATA_DW5_DST_ADDR_HI(((uint64_t)old_val) >> 32);

  // Add PRED_EXEC wrapper for multi-XCC (execute only on VirtualXccId 0).
  // Rationale: PM4 commands access fine-grained GPU memory that is globally visible across all XCCs.
  // While each XCC thread has its own device buffer, the PM4 atomic and copy operations work on
  // memory addresses, not execution units. We route all PM4 commands through XCC 0's command
  // processor to avoid multi-XCC scheduling complexity. This is acceptable because:
  // 1. PM4 operations are I/O bound (memory transfers), not compute bound
  // 2. Each XCC thread builds its command stream independently; the submit-and-wait
  //    on the shared queue is serialized by pcs_pm4_mutex_
  // 3. Parallelism remains at the sampling and command-construction level; only the
  //    PM4 submit-and-wait on the shared queue is serialized
  if (properties_.NumXcc > 1) {
    cmd_data[0] = PM4_HDR(PM4_HDR_IT_OPCODE_PRED_EXEC, pred_exec_cmd_sz);
    cmd_data[1] = PM4_PRED_EXEC_DW2_EXEC_COUNT(i - pred_exec_cmd_sz) |
                  PM4_PRED_EXEC_DW2_VIRTUALXCCID_SELECT(0x1);
  }

  if (i * sizeof(uint32_t) > cmd_data_sz) {
    debug_print("PC Sampling XCC %u: PM4 atomic swap packet overflow (%u > %zu)\n",
                xcc_id, i * (uint32_t)sizeof(uint32_t), cmd_data_sz);
    return HSA_STATUS_ERROR;
  }

  // Execute atomic swap PM4 packet
  HSA::hsa_signal_store_screlease(exec_pm4_signal, 1);
  queues_[QueuePCSampling]->ExecutePM4(cmd_data, i * sizeof(uint32_t), HSA_FENCE_SCOPE_NONE,
                                       HSA_FENCE_SCOPE_SYSTEM, &exec_pm4_signal);

  hsa_signal_value_t val;
  do {
    val = HSA::hsa_signal_wait_scacquire(exec_pm4_signal, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX,
                                         HSA_WAIT_STATE_BLOCKED);
    // Session stopped: device swap already issued but the host selector flip below is
    // skipped. Safe only because this path is reached during teardown, when no worker
    // is bound to a done_sig.
    if (val == -1) return HSA_STATUS_SUCCESS;
    if (val == 0) break;
  } while (true);

  // Extract sample count from returned value (mask off buffer select bit)
  uint64_t sample_count = *old_val & (ULLONG_MAX >> 1);

  // Clamp to buffer capacity if overflow occurred
  if (sample_count > samples_per_trap_buffer) {
    pcs_data->xcc_data[xcc_id].lost_sample_count.fetch_add(
        sample_count - samples_per_trap_buffer, std::memory_order_relaxed);
    sample_count = samples_per_trap_buffer;
  }

  to_copy = sample_count * session.sample_size();

  // Calculate host buffer write position
  uint64_t write_offset = pcs_data->xcc_data[xcc_id].host_write_offset;
  size_t bytes_to_copy = to_copy;

  // NOTE: Caller (PcSamplingFlush or PcSamplingThreadPerXCC) must hold host_buffer_mutex.
  // Lock protects host_read_offset - prevents TOCTOU race where consumer advances offset
  // after we calculate addresses but before the DMA completes.
  {
    uint64_t read_offset = pcs_data->xcc_data[xcc_id].host_read_offset;
    if ((write_offset + bytes_to_copy) - read_offset > per_xcc_host_buffer_size) {
      // Host buffer overflow: would overwrite unread data. Drop samples to prevent corruption.
      size_t overflow_bytes = (write_offset + bytes_to_copy) - read_offset - per_xcc_host_buffer_size;
      pcs_data->xcc_data[xcc_id].lost_sample_count.fetch_add(
          overflow_bytes / session.sample_size(), std::memory_order_relaxed);
      debug_print("PC Sampling XCC %u: PM4 host buffer overflow, dropped %zu bytes\n",
                  xcc_id, overflow_bytes);
      // Clamp bytes_to_copy to available space
      bytes_to_copy = per_xcc_host_buffer_size - (write_offset - read_offset);
      to_copy = bytes_to_copy;
    }
  }

  uint64_t buffer_offset = write_offset % per_xcc_host_buffer_size;
  uint8_t* host_write_ptr = host_buffer_begin + buffer_offset;

  /*
   * Build PM4 commands for WAIT_REG_MEM + DMA_DATA + WRITE_DATA:
   *
   * 1. Wait for all trap handlers to finish writing values to this buffer by waiting for
   *    buf_written_val to equal sample_count (returned from atomic swap).
   * 2. Copy the values out of device buffer to the host buffers via DMA_DATA.
   * 3. Reset buf_written_val so that we start writing to beginning of this buffer on the next
   *    buffer swap.
   */
  i = 0;
  if (properties_.NumXcc > 1) i += pred_exec_cmd_sz;
  memset(cmd_data, 0, cmd_data_sz);

  // WAIT_REG_MEM: Wait for trap handler to finish writing samples.
  // The completion counter must be polled with GREATER-OR-EQUAL, not strict EQUAL.
  // The trap-handler counter atomics run at SYSTEM scope, so the completion value is
  // already visible to the CP past GL2; an overshoot past the armed reference still
  // satisfies the poll instead of hanging on a value that is never matched exactly.
  cmd_data[i++] =
      PM4_HDR(PM4_HDR_IT_OPCODE_WAIT_REG_MEM, wait_reg_mem_cmd_sz);
  cmd_data[i++] = PM4_WAIT_REG_MEM_DW1(PM4_WAIT_REG_MEM_FUNCTION_GREATER_OR_EQUAL_REF |
                                       PM4_WAIT_REG_MEM_MEM_SPACE_MEMORY_SPACE |
                                       PM4_WAIT_REG_MEM_OPERATION_WAIT_REG_MEM);
  cmd_data[i++] = PM4_WAIT_REG_MEM_DW2_MEM_POLL_ADDR_LO(buf_written_val_addr[which_buffer]);
  cmd_data[i++] = PM4_WAIT_REG_MEM_DW3_MEM_POLL_ADDR_HI(buf_written_val_addr[which_buffer] >> 32);
  cmd_data[i++] = PM4_WAIT_REG_MEM_DW4_REFERENCE(sample_count);
  cmd_data[i++] = 0xFFFFFFFF;  // Mask
  cmd_data[i++] = PM4_WAIT_REG_MEM_DW6(PM4_WAIT_REG_MEM_POLL_INTERVAL(4) |
                                       PM4_WAIT_REG_MEM_OPTIMIZE_ACE_OFFLOAD_MODE);

  // ACQUIRE_MEM: writeback GL2 before the DMA on GFX12 only. Its trap handler writes the
  // sample payload with vector global_store scope:SCOPE_SYS and the CP DMA reads relative to
  // GL2, so a GL2_WB is needed on the CP side. GFX9 deliberately omits this: its trap handler
  // writes the payload with scalar stores and already flushes them to the TCC/L2 domain the
  // DMA reads through (s_dcache_wb + s_waitcnt lgkmcnt(0) in trap_handler.s) before it
  // increments the counter this path's WAIT_REG_MEM polls, so the payload is already visible.
  if (supported_isas()[0]->GetMajorVersion() == 12 &&
      (supported_isas()[0]->GetMinorVersion() == 0 || supported_isas()[0]->GetMinorVersion() == 5)) {
    cmd_data[i++] =
        PM4_HDR(PM4_HDR_IT_OPCODE_ACQUIRE_MEM, acquire_mem_cmd_sz);
    cmd_data[i++] = 0;                                // DW1: COHER_CNTL
    cmd_data[i++] = 0;                                // DW2: COHER_SIZE
    cmd_data[i++] = 0;                                // DW3: COHER_SIZE_HI
    cmd_data[i++] = 0;                                // DW4: COHER_BASE_LO
    cmd_data[i++] = 0;                                // DW5: COHER_BASE_HI
    cmd_data[i++] = 4;                                // DW6: POLL_INTERVAL
    cmd_data[i++] = PM4_ACQUIRE_MEM_GCR_CNTL_GL2_WB;  // DW7: GCR_CNTL (GL2_WB=1)
  }

  // DMA_DATA: Copy samples from device to host buffer, handling circular buffer wrap-around
  // DMA can only copy to contiguous memory, so we may need two DMA commands if the copy
  // would cross the end of the circular buffer.
  uint8_t* src_ptr = device_buffer[which_buffer];
  size_t contiguous_space = per_xcc_host_buffer_size - buffer_offset;
  size_t first_copy = std::min((size_t)to_copy, contiguous_space);
  size_t second_copy = (size_t)to_copy - first_copy;

  // Helper lambda to emit DMA_DATA command(s) for a contiguous region.
  auto emit_dma_data = [&](uint8_t* src, uint8_t* dst, size_t bytes, bool is_last) {
    while (bytes > 0) {
      uint32_t chunk = std::min(bytes, (size_t)CP_DMA_DATA_TRANSFER_CNT_MAX);
      cmd_data[i++] = PM4_HDR(PM4_HDR_IT_OPCODE_DMA_DATA, dma_data_cmd_sz);
      cmd_data[i++] = PM4_DMA_DATA_DW1(PM4_DMA_DATA_DST_SEL_DST_ADDR_USING_L2 |
                                       PM4_DMA_DATA_SRC_SEL_SRC_ADDR_USING_L2);
      cmd_data[i++] = PM4_DMA_DATA_DW2_SRC_ADDR_LO((uint64_t)src);
      cmd_data[i++] = PM4_DMA_DATA_DW3_SRC_ADDR_HI(((uint64_t)src) >> 32);
      cmd_data[i++] = PM4_DMA_DATA_DW4_DST_ADDR_LO((uint64_t)dst);
      cmd_data[i++] = PM4_DMA_DATA_DW5_DST_ADDR_HI(((uint64_t)dst) >> 32);
      bool last_chunk = (chunk >= bytes) && is_last;
      if (last_chunk) {
        cmd_data[i++] = PM4_DMA_DATA_DW6(PM4_DMA_DATA_BYTE_COUNT(chunk) | PM4_DMA_DATA_DIS_WC_LAST);
      } else {
        cmd_data[i++] = PM4_DMA_DATA_DW6(PM4_DMA_DATA_BYTE_COUNT(chunk) | PM4_DMA_DATA_DIS_WC);
      }
      src += chunk;
      dst += chunk;
      bytes -= chunk;
    }
  };

  // First copy: from current position to end of buffer (or all data if no wrap needed)
  if (first_copy > 0) {
    emit_dma_data(src_ptr, host_write_ptr, first_copy, second_copy == 0);
  }

  // Second copy: wrap around to beginning of buffer
  if (second_copy > 0) {
    emit_dma_data(src_ptr + first_copy, host_buffer_begin, second_copy, true);
  }

  // WRITE_DATA: Reset buf_written_val for next cycle
  cmd_data[i++] = PM4_HDR(PM4_HDR_IT_OPCODE_WRITE_DATA, write_data_cmd_sz);
  cmd_data[i++] = PM4_WRITE_DATA_DW1(PM4_WRITE_DATA_DST_SEL_TC_L2 |
                                     PM4_WRITE_DATA_WR_CONFIRM_WAIT_CONFIRMATION);
  cmd_data[i++] = PM4_WRITE_DATA_DW2_DST_MEM_ADDR_LO(buf_written_val_addr[which_buffer]);
  cmd_data[i++] = PM4_WRITE_DATA_DW3_DST_MEM_ADDR_HI(buf_written_val_addr[which_buffer] >> 32);
  cmd_data[i++] = PM4_WRITE_DATA_DW4_DATA(0);

  // Add PRED_EXEC wrapper for multi-XCC (see atomic swap comment for rationale)
  if (properties_.NumXcc > 1) {
    cmd_data[0] = PM4_HDR(PM4_HDR_IT_OPCODE_PRED_EXEC, pred_exec_cmd_sz);
    cmd_data[1] = PM4_PRED_EXEC_DW2_EXEC_COUNT(i - pred_exec_cmd_sz) |
                  PM4_PRED_EXEC_DW2_VIRTUALXCCID_SELECT(0x1);
  }

  if (i * sizeof(uint32_t) > cmd_data_sz) {
    debug_print("PC Sampling XCC %u: PM4 copy packet overflow (%u > %zu)\n",
                xcc_id, i * (uint32_t)sizeof(uint32_t), cmd_data_sz);
    return HSA_STATUS_ERROR;
  }

  // Execute copy PM4 packet
  HSA::hsa_signal_store_screlease(exec_pm4_signal, 1);
  queues_[QueuePCSampling]->ExecutePM4(cmd_data, i * sizeof(uint32_t), HSA_FENCE_SCOPE_NONE,
                                       HSA_FENCE_SCOPE_SYSTEM, &exec_pm4_signal);

  do {
    val = HSA::hsa_signal_wait_scacquire(exec_pm4_signal, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX,
                                         HSA_WAIT_STATE_BLOCKED);
    if (val == -1) return HSA_STATUS_SUCCESS;
    if (val == 0) break;
  } while (true);

  // Update host write offset (overflow already checked before PM4 execution)
  // NOTE: Caller holds host_buffer_mutex, so direct access is safe.
  if (to_copy > 0) {
    pcs_data->xcc_data[xcc_id].host_write_offset = write_offset + to_copy;
  }

  pcs_data->xcc_data[xcc_id].which_buffer.store(next_buffer, std::memory_order_release);
  return HSA_STATUS_SUCCESS;
}

void GpuAgent::PcSamplingThreadPerXCC(pcs_data_t& pcs_data, uint32_t xcc_id,
                                      const char* thread_name) {
  try {
    // This thread flushes device->host buffers only. Callback delivery is handled
    // by the consumer thread which aggregates data across all XCCs.
    pcs::PcsRuntime::PcSamplingSession& session = *pcs_data.session;
    per_xcc_pcs_data_t& xcc = pcs_data.xcc_data[xcc_id];

    // Get this XCC's double-buffer done signals
    hsa_signal_t done_sig[] = {xcc.done_sig0, xcc.done_sig1};

    while (true) {
      // Re-read the selector on every iteration: PcSamplingFlush can move it from another
      // thread, and the wait below binds to one signal object for its whole duration.
      uint32_t cur = xcc.which_buffer.load(std::memory_order_acquire);

      // Wait for trap handler to signal buffer is ready (val=0) or exit (val=-1)
      hsa_signal_value_t val = HSA::hsa_signal_wait_scacquire(
          done_sig[cur], HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);

      if (val == -1) {
        // Exit signal received - notify consumer and exit.
        // Increment + notify must be under same lock to prevent lost-wakeup race.
        // The consumer's wait() predicate checks pending_flush_count under this same lock, so either:
        // 1. Consumer is waiting: we increment, then notify wakes it up
        // 2. Consumer checks predicate: it sees our incremented count and doesn't wait
        {
          std::lock_guard<std::mutex> lock(pcs_data.consumer_mutex);
          pcs_data.pending_flush_count++;
          pcs_data.consumer_cv.notify_one();
        }
        break;
      } else if (val != 0) {
        // Spurious wakeup - continue waiting
        continue;
      }

      // Reset signal for next buffer fill cycle
      HSA::hsa_signal_store_screlease(done_sig[cur], 1);

      // Flush device buffer to host buffer (under per-XCC mutex)
      {
        std::lock_guard<std::mutex> lock(xcc.host_buffer_mutex);

        hsa_status_t flush_status = pcs_data.use_pm4_fallback
            ? PcSamplingFlushDeviceBuffersPerXCC_PM4(&pcs_data, session, xcc_id)
            : PcSamplingFlushDeviceBuffersPerXCC(&pcs_data, session, xcc_id);

        if (flush_status != HSA_STATUS_SUCCESS) {
          debug_print("%s (XCC %u)::Flush failed with status %d\n", thread_name, xcc_id, flush_status);
          break;
        }
      }

      // Notify consumer thread that new data is available.
      // Increment + notify must be under same lock to prevent lost-wakeup race.
      // The consumer's wait() predicate checks pending_flush_count under this same lock, so either:
      // 1. Consumer is waiting: we increment, then notify wakes it up
      // 2. Consumer checks predicate: it sees our incremented count and doesn't wait
      {
        std::lock_guard<std::mutex> lock(pcs_data.consumer_mutex);
        pcs_data.pending_flush_count++;
        pcs_data.consumer_cv.notify_one();
      }
    }

    debug_print("%s (XCC %u)::Exiting\n", thread_name, xcc_id);
  } catch (const std::exception& e) {
    debug_print("Exception in %s (XCC %u): %s\n", thread_name, xcc_id, e.what());
  } catch (...) {
    debug_print("Unknown exception in %s (XCC %u)\n", thread_name, xcc_id);
  }
}

void GpuAgent::PcSamplingDeliverAggregatedSamples(pcs_data_t& pcs_data,
                                                   pcs::PcsRuntime::PcSamplingSession& session) {
  // Aggregate samples from all XCCs into staging buffer, then deliver if threshold reached.
  // Key design: always drain per-XCC host buffers to staging buffer first, then check threshold.
  // This reduces per-XCC host buffer pressure and prevents overflow, since data moves out
  // immediately even if not enough for delivery yet.
  const size_t buffer_size = session.buffer_size();
  const size_t per_xcc_host_buffer_size = pcs_data.per_xcc_host_buffer_size;

  // Use delivery_mutex to serialize with PcSamplingFlush
  std::lock_guard<std::mutex> delivery_lock(pcs_data.delivery_mutex);

  // Get current staging offset (accumulates across calls until threshold reached)
  // Protected by delivery_mutex
  uint8_t* staging_buffer = pcs_data.staging_buffer;
  size_t staging_offset = pcs_data.staging_offset;

  // Drain all available data from per-XCC host buffers into staging buffer.
  // This immediately frees space in per-XCC buffers, reducing overflow risk.
  for (uint32_t xcc_id = 0; xcc_id < pcs_data.num_xcc; xcc_id++) {
    per_xcc_pcs_data_t& xcc = pcs_data.xcc_data[xcc_id];
    std::lock_guard<std::mutex> lock(xcc.host_buffer_mutex);

    uint8_t* host_buffer_begin = xcc.host_buffer_begin;
    uint64_t read_offset = xcc.host_read_offset;
    uint64_t write_offset = xcc.host_write_offset;

    while (read_offset + session.sample_size() <= write_offset && staging_offset < buffer_size) {
      size_t available_bytes = write_offset - read_offset;
      size_t bytes_to_copy = std::min(available_bytes, buffer_size - staging_offset);
      bytes_to_copy = (bytes_to_copy / session.sample_size()) * session.sample_size();

      if (bytes_to_copy == 0) break;

      uint64_t buffer_offset = read_offset % per_xcc_host_buffer_size;
      uint8_t* read_ptr = host_buffer_begin + buffer_offset;

      // Handle wrap-around in circular buffer when copying to staging buffer
      if (buffer_offset + bytes_to_copy <= per_xcc_host_buffer_size) {
        // No wrap - single contiguous copy
        memcpy(staging_buffer + staging_offset, read_ptr, bytes_to_copy);
      } else {
        // Wrap-around - two copies needed
        size_t bytes_before_wrap = per_xcc_host_buffer_size - buffer_offset;
        size_t bytes_after_wrap = bytes_to_copy - bytes_before_wrap;
        memcpy(staging_buffer + staging_offset, read_ptr, bytes_before_wrap);
        memcpy(staging_buffer + staging_offset + bytes_before_wrap, host_buffer_begin, bytes_after_wrap);
      }

      read_offset += bytes_to_copy;
      xcc.host_read_offset = read_offset;
      staging_offset += bytes_to_copy;
    }
  }

  // Update staging offset (persists accumulated data for next call)
  pcs_data.staging_offset = staging_offset;

  // Only deliver if we've reached the threshold
  if (staging_offset < buffer_size) {
    return;
  }

  // Collect lost samples from all XCCs
  size_t total_lost_samples = 0;
  for (uint32_t xcc_id = 0; xcc_id < pcs_data.num_xcc; xcc_id++) {
    total_lost_samples += pcs_data.xcc_data[xcc_id].lost_sample_count.exchange(0, std::memory_order_relaxed);
  }

  // Make one callback to profiler with the combined staging buffer
  session.HandleSampleData(staging_buffer, staging_offset, nullptr, 0, total_lost_samples);

  // Reset staging offset after delivery
  pcs_data.staging_offset = 0;
}

void GpuAgent::PcSamplingConsumerThread(pcs_data_t& pcs_data) {
  try {
    pcs::PcsRuntime::PcSamplingSession& session = *pcs_data.session;

    while (!pcs_data.consumer_exit.load(std::memory_order_acquire)) {
      // Wait for XCC threads to notify us of new data
      {
        std::unique_lock<std::mutex> lock(pcs_data.consumer_mutex);
        pcs_data.consumer_cv.wait(lock, [&pcs_data]() {
          // pending_flush_count is protected by consumer_mutex, plain read is safe.
          // consumer_exit uses relaxed because the mutex provides synchronization.
          return pcs_data.pending_flush_count > 0 ||
                 pcs_data.consumer_exit.load(std::memory_order_relaxed);
        });
        // Reset pending count - we'll check all XCCs
        pcs_data.pending_flush_count = 0;
      }

      if (pcs_data.consumer_exit.load(std::memory_order_acquire)) {
        break;
      }

      // Try to deliver aggregated samples (threshold check is inside)
      PcSamplingDeliverAggregatedSamples(pcs_data, session);
    }

    debug_print("PcSamplingConsumerThread::Exiting\n");
  } catch (const std::exception& e) {
    debug_print("Exception in PcSamplingConsumerThread: %s\n", e.what());
  } catch (...) {
    debug_print("Unknown exception in PcSamplingConsumerThread\n");
  }
}

hsa_status_t GpuAgent::PcSamplingFlush(pcs::PcsRuntime::PcSamplingSession& session) {
  pcs_data_t* pcs_data = nullptr;

  if (session.method() == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1) {
    pcs_data = &pcs_hosttrap_data_;
  } else if (session.method() == HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1) {
    pcs_data = &pcs_stochastic_data_;
  } else {
    return HSA_STATUS_SUCCESS;
  }

  if (pcs_data->session == nullptr) {
    return HSA_STATUS_SUCCESS;
  }

  // Flush all remaining samples from each XCC's buffer region.
  // This is called on session stop to deliver any partial data that didn't reach
  // the aggregation threshold during normal operation.
  // Data is combined into staging buffer for single callback delivery.
  const size_t per_xcc_host_buffer_size = pcs_data->per_xcc_host_buffer_size;
  const size_t buffer_size = session.buffer_size();
  hsa_status_t first_error = HSA_STATUS_SUCCESS;

  // Use delivery_mutex to serialize with consumer thread
  std::lock_guard<std::mutex> delivery_lock(pcs_data->delivery_mutex);

  // First, flush device buffers to host buffers for all XCCs
  auto drain_active_buffer = [&](uint32_t xcc_index) {
    return pcs_data->use_pm4_fallback
        ? PcSamplingFlushDeviceBuffersPerXCC_PM4(pcs_data, session, xcc_index)
        : PcSamplingFlushDeviceBuffersPerXCC(pcs_data, session, xcc_index);
  };

  for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
    per_xcc_pcs_data_t& xcc = pcs_data->xcc_data[xcc_id];
    std::lock_guard<std::mutex> lock(xcc.host_buffer_mutex);

    // Two swaps == net identity: which_buffer returns to the worker's bound half.
    // BOTH drains MUST run unconditionally regardless of the first status; an odd
    // swap count reintroduces the permanent selector desync this fix resolves.
    const uint32_t before =
        pcs_data->xcc_data[xcc_id].which_buffer.load(std::memory_order_acquire);
    hsa_status_t flush_status = drain_active_buffer(xcc_id);       // swap 1
    hsa_status_t other_half_status = drain_active_buffer(xcc_id);  // swap 2
    const uint32_t after =
        pcs_data->xcc_data[xcc_id].which_buffer.load(std::memory_order_acquire);
    if (after != before) {
      log_warning_n(1, "PC sampling XCC %u: flush left the buffer selector at %u, expected %u\n",
                    xcc_id, after, before);
    }
    assert(after == before && "PcSamplingFlush must leave the selector on the worker's half");
    if (flush_status == HSA_STATUS_SUCCESS) flush_status = other_half_status;

    if (flush_status != HSA_STATUS_SUCCESS) {
      if (first_error == HSA_STATUS_SUCCESS) first_error = flush_status;
    }
  }

  // Aggregate lost samples across all XCCs
  size_t total_lost_samples = 0;
  for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc; xcc_id++) {
    total_lost_samples += pcs_data->xcc_data[xcc_id].lost_sample_count.exchange(0, std::memory_order_relaxed);
  }

  // Deliver all remaining samples using staging buffer for combined callbacks
  // Loop until all XCCs are drained.
  // Start with any data already accumulated in staging buffer from normal operation.
  // Protected by delivery_mutex - no atomic needed
  uint8_t* staging_buffer = pcs_data->staging_buffer;
  bool more_data = true;
  size_t staging_offset = pcs_data->staging_offset;

  while (more_data) {
    more_data = false;

    // Copy samples from all XCCs into staging buffer, up to buffer_size
    for (uint32_t xcc_id = 0; xcc_id < pcs_data->num_xcc && staging_offset < buffer_size; xcc_id++) {
      per_xcc_pcs_data_t& xcc = pcs_data->xcc_data[xcc_id];
      std::lock_guard<std::mutex> lock(xcc.host_buffer_mutex);

      uint8_t* host_buffer_begin = xcc.host_buffer_begin;
      uint64_t read_offset = xcc.host_read_offset;
      uint64_t write_offset = xcc.host_write_offset;

      while (read_offset + session.sample_size() <= write_offset && staging_offset < buffer_size) {
        size_t available_bytes = write_offset - read_offset;
        size_t bytes_to_copy = std::min(available_bytes, buffer_size - staging_offset);
        bytes_to_copy = (bytes_to_copy / session.sample_size()) * session.sample_size();

        if (bytes_to_copy == 0) break;

        uint64_t buffer_offset = read_offset % per_xcc_host_buffer_size;
        uint8_t* read_ptr = host_buffer_begin + buffer_offset;

        // Handle wrap-around when copying to staging buffer
        if (buffer_offset + bytes_to_copy <= per_xcc_host_buffer_size) {
          memcpy(staging_buffer + staging_offset, read_ptr, bytes_to_copy);
        } else {
          size_t bytes_before_wrap = per_xcc_host_buffer_size - buffer_offset;
          size_t bytes_after_wrap = bytes_to_copy - bytes_before_wrap;
          memcpy(staging_buffer + staging_offset, read_ptr, bytes_before_wrap);
          memcpy(staging_buffer + staging_offset + bytes_before_wrap, host_buffer_begin, bytes_after_wrap);
        }

        read_offset += bytes_to_copy;
        xcc.host_read_offset = read_offset;
        staging_offset += bytes_to_copy;
      }

      // Check if this XCC still has more data
      if (xcc.host_read_offset + session.sample_size() <= xcc.host_write_offset) {
        more_data = true;
      }
    }

    // Make one callback with combined staging buffer
    if (staging_offset > 0) {
      session.HandleSampleData(staging_buffer, staging_offset, nullptr, 0, total_lost_samples);
      total_lost_samples = 0;  // Only report lost samples on first callback
      staging_offset = 0;      // Reset for next iteration
    }
  }

  // Reset staging offset after flush completes
  pcs_data->staging_offset = 0;

  return first_error;
}

hsa_status_t GpuAgent::AcquireCountedQueue(hsa_queue_type_t type,
                                           HSA::hsa_amd_queue_priority_internal_t priority,
                                           void (*callback)(hsa_status_t, hsa_queue_t*, void*),
                                           void* data, uint64_t flags,
                                           hsa_queue_t** out_queue) {
  return queue_pool_.AcquireQueue(type, priority, callback, data, flags, out_queue);
}

hsa_status_t GpuAgent::ReleaseCountedQueue(hsa_queue_t* queue) {
  return queue_pool_.ReleaseQueue(queue);
}

hsa_status_t GpuAgent::Preload(uint64_t flags) {
  if (!(flags & HSA_AMD_AGENT_PRELOAD_SKIP_CLOCK_SYNC)) {
    CheckClockTicks();
  }

  if (!(flags & HSA_AMD_AGENT_PRELOAD_SKIP_BLITS)) {
    PreloadBlits();
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t GpuAgent::CheckAcceleratorReadiness() {
  /*
   * Confirm the accelerator has reached a ready state before exporting cross-domain
   * fabric handles. Cache a positive result only; a not-ready state may transition
   * later, so re-check until ready. If the accelerator never becomes ready, or faults
   * after cross-domain imports are used, accesses can VM-fault the process.
   */
  if (accelerator_ready_.load(std::memory_order_relaxed)) {
    return HSA_STATUS_SUCCESS;
  }

  bool ready = false;
  if (driver().CheckAcceleratorReadiness(*this, &ready) != HSA_STATUS_SUCCESS || !ready) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_RESOURCE_NOT_READY);
  }

  accelerator_ready_.store(true, std::memory_order_relaxed);
  return HSA_STATUS_SUCCESS;
}

}  // namespace AMD
}  // namespace rocr
