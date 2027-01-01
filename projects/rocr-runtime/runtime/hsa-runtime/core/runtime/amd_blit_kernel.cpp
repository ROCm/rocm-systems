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

#include "core/inc/amd_blit_kernel.h"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <string>
#include <atomic>

#include "core/inc/amd_gpu_agent.h"
#include "core/inc/default_signal.h"
#include "core/inc/hsa_internal.h"
#include "core/inc/runtime.h"
#include "core/util/timer.h"
#include "core/util/utils.h"
#include "core/util/logging.h"

namespace rocr {
namespace AMD {

static constexpr const char kBlitKernelSource_[] = R"(
  function s_load_dword_offset(byte_offset)
    return byte_offset
  end

  // Memory copy for all cases except:
  //  (src_addr & 0x3) != (dst_addr & 0x3)
  //
  // Kernel argument buffer:
  //   [DW  0, 1]  Phase 1 src start address
  //   [DW  2, 3]  Phase 1 dst start address
  //   [DW  4, 5]  Phase 2 src start address
  //   [DW  6, 7]  Phase 2 dst start address
  //   [DW  8, 9]  Phase 3 src start address
  //   [DW 10,11]  Phase 3 dst start address
  //   [DW 12,13]  Phase 4 src start address
  //   [DW 14,15]  Phase 4 dst start address
  //   [DW 16,17]  Phase 4 src end address
  //   [DW 18,19]  Phase 4 dst end address
  //   [DW 20   ]  Total number of workitems

  var kCopyAlignedVecWidth = 4
  var kCopyAlignedUnroll = 1

  shader CopyAligned
    type(CS)
    user_sgpr_count(2)
    sgpr_count(32)
    vgpr_count(8 + (kCopyAlignedUnroll * kCopyAlignedVecWidth))

    // Retrieve kernel arguments.
    s_load_dwordx4          s[4:7], s[0:1], s_load_dword_offset(0x0)
    s_load_dwordx4          s[8:11], s[0:1], s_load_dword_offset(0x10)
    s_load_dwordx4          s[12:15], s[0:1], s_load_dword_offset(0x20)
    s_load_dwordx4          s[16:19], s[0:1], s_load_dword_offset(0x30)
    s_load_dwordx4          s[20:23], s[0:1], s_load_dword_offset(0x40)
    s_load_dword            s24, s[0:1], s_load_dword_offset(0x50)
    s_waitcnt               lgkmcnt(0)

    // Compute workitem id.
    s_lshl_b32              s2, s2, 0x6
    v_add_u32               v0, vcc, s2, v0

    // =====================================================
    // Phase 1: Byte copy up to 0x100 destination alignment.
    // =====================================================

    // Compute phase source address.
    v_mov_b32               v3, s5
    v_add_u32               v2, vcc, v0, s4
    v_addc_u32              v3, vcc, v3, 0x0, vcc

    // Compute phase destination address.
    v_mov_b32               v5, s7
    v_add_u32               v4, vcc, v0, s6
    v_addc_u32              v5, vcc, v5, 0x0, vcc

  L_COPY_ALIGNED_PHASE_1_LOOP:
    // Mask off lanes (or branch out) after phase end.
    v_cmp_lt_u64            vcc, v[2:3], s[8:9]
    s_cbranch_vccz          L_COPY_ALIGNED_PHASE_1_DONE
    s_and_b64               exec, exec, vcc

    // Load from/advance the source address.
    flat_load_ubyte         v1, v[2:3]
    s_waitcnt               vmcnt(0)
    v_add_u32               v2, vcc, v2, s24
    v_addc_u32              v3, vcc, v3, 0x0, vcc

    // Write to/advance the destination address.
    flat_store_byte         v[4:5], v1
    v_add_u32               v4, vcc, v4, s24
    v_addc_u32              v5, vcc, v5, 0x0, vcc

    // Repeat until branched out.
    s_branch                L_COPY_ALIGNED_PHASE_1_LOOP

  L_COPY_ALIGNED_PHASE_1_DONE:
    // Restore EXEC mask for all lanes.
    s_mov_b64               exec, 0xFFFFFFFFFFFFFFFF

    // ========================================================
    // Phase 2: Unrolled dword[x4] copy up to last whole block.
    // ========================================================

    // Compute unrolled dword[x4] stride across all threads.
    if kCopyAlignedVecWidth == 4
      s_lshl_b32            s25, s24, 0x4
    else
      s_lshl_b32            s25, s24, 0x2
    end

    // Compute phase source address.
    if kCopyAlignedVecWidth == 4
      v_lshlrev_b32         v1, 0x4, v0
    else
      v_lshlrev_b32         v1, 0x2, v0
    end

    v_mov_b32               v3, s9
    v_add_u32               v2, vcc, v1, s8
    v_addc_u32              v3, vcc, v3, 0x0, vcc

    // Compute phase destination address.
    v_mov_b32               v5, s11
    v_add_u32               v4, vcc, v1, s10
    v_addc_u32              v5, vcc, v5, 0x0, vcc

  L_COPY_ALIGNED_PHASE_2_LOOP:
    // Branch out after phase end.
    v_cmp_lt_u64            vcc, v[2:3], s[12:13]
    s_cbranch_vccz          L_COPY_ALIGNED_PHASE_2_DONE

    // Load from/advance the source address.
    for var i = 0; i < kCopyAlignedUnroll; i ++
      if kCopyAlignedVecWidth == 4
        flat_load_dwordx4   v[8 + (i * 4)], v[2:3]
      else
        flat_load_dword     v[8 + i], v[2:3]
      end

      v_add_u32             v2, vcc, v2, s25
      v_addc_u32            v3, vcc, v3, 0x0, vcc
    end

    // Write to/advance the destination address.
    s_waitcnt               vmcnt(0)

    for var i = 0; i < kCopyAlignedUnroll; i ++
      if kCopyAlignedVecWidth == 4
        flat_store_dwordx4  v[4:5], v[8 + (i * 4)]
      else
        flat_store_dword    v[4:5], v[8 + i]
      end

      v_add_u32             v4, vcc, v4, s25
      v_addc_u32            v5, vcc, v5, 0x0, vcc
    end

    // Repeat until branched out.
    s_branch                L_COPY_ALIGNED_PHASE_2_LOOP

  L_COPY_ALIGNED_PHASE_2_DONE:

    // ===========================================
    // Phase 3: Dword copy up to last whole dword.
    // ===========================================

    // Compute dword stride across all threads.
    s_lshl_b32              s25, s24, 0x2

    // Compute phase source address.
    v_lshlrev_b32           v1, 0x2, v0
    v_mov_b32               v3, s13
    v_add_u32               v2, vcc, v1, s12
    v_addc_u32              v3, vcc, v3, 0x0, vcc

    // Compute phase destination address.
    v_mov_b32               v5, s15
    v_add_u32               v4, vcc, v1, s14
    v_addc_u32              v5, vcc, v5, 0x0, vcc

  L_COPY_ALIGNED_PHASE_3_LOOP:
    // Mask off lanes (or branch out) after phase end.
    v_cmp_lt_u64            vcc, v[2:3], s[16:17]
    s_cbranch_vccz          L_COPY_ALIGNED_PHASE_3_DONE
    s_and_b64               exec, exec, vcc

    // Load from/advance the source address.
    flat_load_dword         v1, v[2:3]
    v_add_u32               v2, vcc, v2, s25
    v_addc_u32              v3, vcc, v3, 0x0, vcc
    s_waitcnt               vmcnt(0)

    // Write to/advance the destination address.
    flat_store_dword        v[4:5], v1
    v_add_u32               v4, vcc, v4, s25
    v_addc_u32              v5, vcc, v5, 0x0, vcc

    // Repeat until branched out.
    s_branch                L_COPY_ALIGNED_PHASE_3_LOOP

  L_COPY_ALIGNED_PHASE_3_DONE:
    // Restore EXEC mask for all lanes.
    s_mov_b64               exec, 0xFFFFFFFFFFFFFFFF

    // =============================
    // Phase 4: Byte copy up to end.
    // =============================

    // Compute phase source address.
    v_mov_b32               v3, s17
    v_add_u32               v2, vcc, v0, s16
    v_addc_u32              v3, vcc, v3, 0x0, vcc

    // Compute phase destination address.
    v_mov_b32               v5, s19
    v_add_u32               v4, vcc, v0, s18
    v_addc_u32              v5, vcc, v5, 0x0, vcc

    // Mask off lanes (or branch out) after phase end.
    v_cmp_lt_u64            vcc, v[2:3], s[20:21]
    s_cbranch_vccz          L_COPY_ALIGNED_PHASE_4_DONE
    s_and_b64               exec, exec, vcc

    // Load from the source address.
    flat_load_ubyte         v1, v[2:3]
    s_waitcnt               vmcnt(0)

    // Write to the destination address.
    flat_store_byte         v[4:5], v1

  L_COPY_ALIGNED_PHASE_4_DONE:
    s_endpgm
  end

  // Memory copy for this case:
  //  (src_addr & 0x3) != (dst_addr & 0x3)
  //
  // Kernel argument buffer:
  //   [DW  0, 1]  Phase 1 src start address
  //   [DW  2, 3]  Phase 1 dst start address
  //   [DW  4, 5]  Phase 2 src start address
  //   [DW  6, 7]  Phase 2 dst start address
  //   [DW  8, 9]  Phase 2 src end address
  //   [DW 10,11]  Phase 2 dst end address
  //   [DW 12   ]  Total number of workitems

  var kCopyMisalignedUnroll = 4

  shader CopyMisaligned
    type(CS)
    user_sgpr_count(2)
    sgpr_count(23)
    vgpr_count(6 + kCopyMisalignedUnroll)

    // Retrieve kernel arguments.
    s_load_dwordx4          s[4:7], s[0:1], s_load_dword_offset(0x0)
    s_load_dwordx4          s[8:11], s[0:1], s_load_dword_offset(0x10)
    s_load_dwordx4          s[12:15], s[0:1], s_load_dword_offset(0x20)
    s_load_dword            s16, s[0:1], s_load_dword_offset(0x30)
    s_waitcnt               lgkmcnt(0)

    // Compute workitem id.
    s_lshl_b32              s2, s2, 0x6
    v_add_u32               v0, vcc, s2, v0

    // ===================================================
    // Phase 1: Unrolled byte copy up to last whole block.
    // ===================================================

    // Compute phase source address.
    v_mov_b32               v3, s5
    v_add_u32               v2, vcc, v0, s4
    v_addc_u32              v3, vcc, v3, 0x0, vcc

    // Compute phase destination address.
    v_mov_b32               v5, s7
    v_add_u32               v4, vcc, v0, s6
    v_addc_u32              v5, vcc, v5, 0x0, vcc

  L_COPY_MISALIGNED_PHASE_1_LOOP:
    // Branch out after phase end.
    v_cmp_lt_u64            vcc, v[2:3], s[8:9]
    s_cbranch_vccz          L_COPY_MISALIGNED_PHASE_1_DONE

    // Load from/advance the source address.
    for var i = 0; i < kCopyMisalignedUnroll; i ++
      flat_load_ubyte       v[6 + i], v[2:3]
      v_add_u32             v2, vcc, v2, s16
      v_addc_u32            v3, vcc, v3, 0x0, vcc
    end

    // Write to/advance the destination address.
    s_waitcnt               vmcnt(0)

    for var i = 0; i < kCopyMisalignedUnroll; i ++
      flat_store_byte       v[4:5], v[6 + i]
      v_add_u32             v4, vcc, v4, s16
      v_addc_u32            v5, vcc, v5, 0x0, vcc
    end

    // Repeat until branched out.
    s_branch                L_COPY_MISALIGNED_PHASE_1_LOOP

  L_COPY_MISALIGNED_PHASE_1_DONE:

    // =============================
    // Phase 2: Byte copy up to end.
    // =============================

    // Compute phase source address.
    v_mov_b32               v3, s9
    v_add_u32               v2, vcc, v0, s8
    v_addc_u32              v3, vcc, v3, 0x0, vcc

    // Compute phase destination address.
    v_mov_b32               v5, s11
    v_add_u32               v4, vcc, v0, s10
    v_addc_u32              v5, vcc, v5, 0x0, vcc

  L_COPY_MISALIGNED_PHASE_2_LOOP:
    // Mask off lanes (or branch out) after phase end.
    v_cmp_lt_u64            vcc, v[2:3], s[12:13]
    s_cbranch_vccz          L_COPY_MISALIGNED_PHASE_2_DONE
    s_and_b64               exec, exec, vcc

    // Load from/advance the source address.
    flat_load_ubyte         v1, v[2:3]
    v_add_u32               v2, vcc, v2, s16
    v_addc_u32              v3, vcc, v3, 0x0, vcc
    s_waitcnt               vmcnt(0)

    // Write to/advance the destination address.
    flat_store_byte         v[4:5], v1
    v_add_u32               v4, vcc, v4, s16
    v_addc_u32              v5, vcc, v5, 0x0, vcc

    // Repeat until branched out.
    s_branch                L_COPY_MISALIGNED_PHASE_2_LOOP

  L_COPY_MISALIGNED_PHASE_2_DONE:
    s_endpgm
  end

  // Memory fill for dword-aligned region.
  //
  // Kernel argument buffer:
  //   [DW  0, 1]  Phase 1 dst start address
  //   [DW  2, 3]  Phase 2 dst start address
  //   [DW  4, 5]  Phase 2 dst end address
  //   [DW  6   ]  Value to fill memory with
  //   [DW  7   ]  Total number of workitems

  var kFillVecWidth = 4
  var kFillUnroll = 1

  shader Fill
    type(CS)
    user_sgpr_count(2)
    sgpr_count(19)
    vgpr_count(8)

    // Retrieve kernel arguments.
    s_load_dwordx4          s[4:7], s[0:1], s_load_dword_offset(0x0)
    s_load_dwordx4          s[8:11], s[0:1], s_load_dword_offset(0x10)
    s_waitcnt               lgkmcnt(0)

    // Compute workitem id.
    s_lshl_b32              s2, s2, 0x6
    v_add_u32               v0, vcc, s2, v0

    // Copy fill pattern into VGPRs.
    for var i = 0; i < kFillVecWidth; i ++
      v_mov_b32           v[4 + i], s10
    end

    // ========================================================
    // Phase 1: Unrolled dword[x4] fill up to last whole block.
    // ========================================================

    // Compute unrolled dword[x4] stride across all threads.
    if kFillVecWidth == 4
      s_lshl_b32            s12, s11, 0x4
    else
      s_lshl_b32            s12, s11, 0x2
    end

    // Compute phase destination address.
    if kFillVecWidth == 4
      v_lshlrev_b32         v1, 0x4, v0
    else
      v_lshlrev_b32         v1, 0x2, v0
    end

    v_mov_b32               v3, s5
    v_add_u32               v2, vcc, v1, s4
    v_addc_u32              v3, vcc, v3, 0x0, vcc

  L_FILL_PHASE_1_LOOP:
    // Branch out after phase end.
    v_cmp_lt_u64            vcc, v[2:3], s[6:7]
    s_cbranch_vccz          L_FILL_PHASE_1_DONE

    // Write to/advance the destination address.
    for var i = 0; i < kFillUnroll; i ++
      if kFillVecWidth == 4
        flat_store_dwordx4  v[2:3], v[4:7]
      else
        flat_store_dword    v[2:3], v4
      end

      v_add_u32             v2, vcc, v2, s12
      v_addc_u32            v3, vcc, v3, 0x0, vcc
    end

    // Repeat until branched out.
    s_branch                L_FILL_PHASE_1_LOOP

  L_FILL_PHASE_1_DONE:

    // ==============================
    // Phase 2: Dword fill up to end.
    // ==============================

    // Compute dword stride across all threads.
    s_lshl_b32              s12, s11, 0x2

    // Compute phase destination address.
    v_lshlrev_b32           v1, 0x2, v0
    v_mov_b32               v3, s7
    v_add_u32               v2, vcc, v1, s6
    v_addc_u32              v3, vcc, v3, 0x0, vcc

  L_FILL_PHASE_2_LOOP:
    // Mask off lanes (or branch out) after phase end.
    v_cmp_lt_u64            vcc, v[2:3], s[8:9]
    s_cbranch_vccz          L_FILL_PHASE_2_DONE
    s_and_b64               exec, exec, vcc

    // Write to/advance the destination address.
    flat_store_dword        v[2:3], v4
    v_add_u32               v2, vcc, v2, s12
    v_addc_u32              v3, vcc, v3, 0x0, vcc

    // Repeat until branched out.
    s_branch                L_FILL_PHASE_2_LOOP

  L_FILL_PHASE_2_DONE:
    s_endpgm
  end
)";

// Search kernel source for variable definition and return value.
int GetKernelSourceParam(const char* paramName) {
  std::string paramDef = std::string("var ") + paramName + " = ";

  const char* paramDefPtr = strstr(kBlitKernelSource_, paramDef.c_str());
  assert(paramDefPtr != nullptr);

  const char* paramValPtr = paramDefPtr + paramDef.size();
  const char* paramEndPtr = strchr(paramValPtr, '\n');
  assert(paramEndPtr != nullptr);

  std::string paramVal(paramValPtr, paramEndPtr);
  return std::stoi(paramVal);
}


#define DEFINE_KERNEL_PARAM_FUNC(name) \
static int& name() { \
    static std::once_flag initFlag; \
    static int val; \
    std::call_once(initFlag, [&]() { \
        val = GetKernelSourceParam(#name); \
    }); \
    return val; \
}

// Use the macro to define the functions
DEFINE_KERNEL_PARAM_FUNC(kCopyAlignedVecWidth)
DEFINE_KERNEL_PARAM_FUNC(kCopyAlignedUnroll)
DEFINE_KERNEL_PARAM_FUNC(kCopyMisalignedUnroll)
DEFINE_KERNEL_PARAM_FUNC(kFillVecWidth)
DEFINE_KERNEL_PARAM_FUNC(kFillUnroll)

static unsigned extractAqlBits(unsigned v, unsigned pos, unsigned width) {
  return (v >> pos) & ((1 << width) - 1);
};

BlitKernel::BlitKernel(core::Queue* queue)
    : core::Blit(),
      queue_(queue),
      kernarg_async_(NULL),
      kernarg_async_mask_(0),
      kernarg_segment_size_(0),
      kernarg_seq_(0),
      kernarg_payload_(NULL),
      bytes_queued_(0),
      last_queued_(0),
      pending_search_index_(0),
      num_cus_(0) {
  completion_signal_.handle = 0;
}

BlitKernel::~BlitKernel() {}

hsa_status_t BlitKernel::Initialize(const core::Agent& agent) {
  agent_ = &agent;
  queue_bitmask_ = queue_->public_handle()->size - 1;

  bytes_written_.resize(queue_->public_handle()->size);
  memset(&bytes_written_[0], -1, bytes_written_.size() * sizeof(BytesWritten));

  hsa_status_t status = HSA::hsa_signal_create(1, 0, NULL, &completion_signal_);
  if (HSA_STATUS_SUCCESS != status) {
    return status;
  }

  const AMD::GpuAgent* gpuAgent = static_cast<const AMD::GpuAgent*>(agent_);

  // Kernarg ring is kKernargSegments_ segments of one AQL-queue-size each, so
  // a slot is reused only once every kKernargSegments_ laps of this object's
  // own dispatch sequence.
  kernarg_segment_size_ = queue_->public_handle()->size;
  const uint32_t kernarg_ring_size = kernarg_segment_size_ * kKernargSegments_;
  kernarg_async_mask_ = kernarg_ring_size - 1;

  kernarg_async_ = reinterpret_cast<KernelArgs*>(
      gpuAgent->system_allocator()(kernarg_ring_size * AlignUp(sizeof(KernelArgs), 16),
                                  16, core::MemoryRegion::AllocateNoFlags));

  // One retirement-gate signal per kernarg-ring segment, initially already
  // retired (0) so the first lap through each segment never waits.
  kernarg_segment_epoch_.resize(kKernargSegments_);
  for (auto& epoch : kernarg_segment_epoch_) {
    status = HSA::hsa_signal_create(0, 0, NULL, &epoch);
    if (HSA_STATUS_SUCCESS != status) {
      return status;
    }
  }

  // Obtain the number of compute units in the underlying agent.
  num_cus_ = gpuAgent->properties().NumFComputeCores / 4;

  // Assemble shaders to AQL code objects; an unbuilt optional shader is left
  // unregistered rather than failing blit engine init.
  struct KernelShader {
    KernelType type;
    const char* name;
    bool optional;
  };
  static const KernelShader kernel_shaders[] = {
      {KernelType::CopyAligned, "CopyAligned", false},
      {KernelType::CopyMisaligned, "CopyMisaligned", false},
      {KernelType::Fill, "Fill", false},
      {KernelType::SwapCopy, "SwapCopy", true},
      {KernelType::BroadcastCopy, "BroadcastCopy", true}};

  for (const KernelShader& kernel_shader : kernel_shaders) {
    if (kernel_shader.optional && !gpuAgent->IsShaderAvailable(kernel_shader.name)) continue;

    KernelCode& kernel = kernels_[kernel_shader.type];
    gpuAgent->AssembleShader(kernel_shader.name, AMD::GpuAgent::AssembleTarget::AQL,
                             kernel.code_buf_, kernel.code_buf_size_);
    // Publish the code object the same way RegionMemory::Freeze() does.
    gpuAgent->PcieWcFlush(kernel.code_buf_, kernel.code_buf_size_);
    const_cast<AMD::GpuAgent*>(gpuAgent)->InvalidateCodeCaches(kernel.code_buf_,
                                                               kernel.code_buf_size_);
  }

  if (agent_->profiling_enabled()) {
    return EnableProfiling(true);
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::Destroy() {
  std::lock_guard<std::mutex> guard(lock_);

  const AMD::GpuAgent* gpuAgent = static_cast<const AMD::GpuAgent*>(agent_);

  // The shared AQL queue is still live here, and a segment-entry epoch
  // marker never covers dispatches issued after the last one, so publish one
  // more barrier-bit marker on its own signal and wait for it, bounded, to
  // prove this queue is fully drained before freeing anything it still names.
  // hsa_signal_create and a public wait both check IS_OPEN, which is already
  // false this late in hsa_shut_down (the latter silently waits zero time
  // instead of failing), so build and poll the signal directly instead.
  // A failed allocation is handled like a full ring: nothing is freed.
  core::Signal* flush = nullptr;
  try {
    flush = new core::DefaultSignal(1);
  } catch (const std::bad_alloc&) {
    flush = nullptr;
  }

  bool published = false;
  if (flush != nullptr) {
    std::lock_guard<std::mutex> res_lock(reservation_lock_);
    uint64_t reserved;
    if (TryAcquireWriteIndex(1, &reserved)) {
      PublishBarrierMarker(core::Signal::Convert(flush), reserved);
      ReleaseWriteIndex(reserved, 1);
      published = true;
    }
    // Else the queue has no room for even one more packet; fall through to
    // the same timeout handling below rather than spin for space that may
    // never open up.
  }

  bool drained = false;
  if (published) {
    const timer::fast_clock::time_point deadline =
        timer::fast_clock::now() + std::chrono::seconds(1);
    do {
      if (flush->LoadRelaxed() == 0) {
        drained = true;
        break;
      }
      os::YieldThread();
    } while (timer::fast_clock::now() < deadline);
  }
  if (!drained) {
    log_warning_n(0,
                  "BlitKernel::Destroy: could not drain this queue before teardown; "
                  "leaking its shader code, kernarg ring, kernarg payload ring and segment markers.\n");
  }

  // An unpublished or already-retired marker cannot be written by the CP
  // again; only a published-but-unretired one can.
  if (flush != nullptr && (!published || drained)) {
    flush->DestroySignal();
  }

  // Release counters here, while the shared signal pool is still alive; a
  // counter whose trailing barrier has not retired is left and leaked rather
  // than force-freed.
  {
    std::lock_guard<std::mutex> counters_guard(internal_counters_lock_);
    const uint64_t read_index = queue_->LoadReadIndexAcquire();
    for (const InternalCounter& c : internal_counters_) {
      if (drained || (c.barrier_index != UINT64_MAX && read_index > c.barrier_index + 1 &&
                      c.signal->LoadRelaxed() == 0)) {
        c.signal->DestroySignal();
      } else {
        LogWarning(rocr::LOG_BLIT,
                   "[blit kernel] leaking internal dispatch counter: its trailing "
                   "barrier (queue index 0x%" PRIx64 ") had not retired at shutdown "
                   "(read index 0x%" PRIx64 ")",
                   c.barrier_index, read_index);
      }
    }
    internal_counters_.clear();
  }

  if (drained) {
    for (auto kernel_pair : kernels_) {
      gpuAgent->ReleaseShader(kernel_pair.second.code_buf_,
                             kernel_pair.second.code_buf_size_);
    }
    if (kernarg_async_ != NULL) {
      gpuAgent->system_deallocator()(kernarg_async_);
    }
    void* kernarg_payload = kernarg_payload_.exchange(NULL, std::memory_order_acquire);
    if (kernarg_payload != NULL) {
      gpuAgent->system_deallocator()(kernarg_payload);
    }
    for (auto& epoch : kernarg_segment_epoch_) {
      if (epoch.handle != 0) core::Signal::Convert(epoch)->DestroySignal();
    }
  }

  if (completion_signal_.handle != 0) {
    core::Signal* signal = core::Signal::Convert(completion_signal_);
    signal->DestroySignal();
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::SubmitLinearCopyCommand(void* dst, const void* src,
                                                 size_t size) {
  // Protect completion_signal_.
  std::lock_guard<std::mutex> guard(lock_);
  // A host-waited copy never takes a batch call's reserved slots.
  BlitQueueBudget::Pause unbudgeted;

  if (core::Runtime::runtime_singleton_->flag().enable_dtif_fast_copy()) {
    LogPrint(HSA_AMD_LOG_FLAG_BLIT_KERNEL_PKTS, "[ROCDTIF blit kernel] src = %p, dst = %p, size = 0x%lx", src, dst, size);
    memcpy(dst, src, size);
    LogPrint(HSA_AMD_LOG_FLAG_BLIT_KERNEL_PKTS, "[ROCDTIF blit kernel] Fast copy success");
    return HSA_STATUS_SUCCESS;
  }

  HSA::hsa_signal_store_relaxed(completion_signal_, 1);

  std::vector<core::Signal*> dep_signals(0);
  std::vector<core::Signal*> gang_signals(0);

  hsa_status_t stat = SubmitLinearCopyCommand(
      dst, src, size, dep_signals, *core::Signal::Convert(completion_signal_), gang_signals);

  if (stat != HSA_STATUS_SUCCESS) {
    return stat;
  }

  // Wait for the packet to finish.
  if (HSA::hsa_signal_wait_scacquire(completion_signal_, HSA_SIGNAL_CONDITION_LT, 1, uint64_t(-1),
                                     HSA_WAIT_STATE_ACTIVE) != 0) {
    // Signal wait returned unexpected value.
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

void BlitKernel::SubmitDependentSignalBarriers(uint64_t barrier_start_index,
                                               std::vector<core::Signal*>& dep_signals,
                                               hsa_signal_t completion_signal) {
  const uint16_t kBarrierPacketHeader = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
      (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

  if (dep_signals.empty()) {
    if (completion_signal.handle == 0) return;
    // Decrement completion_signal via a dependency-free BARRIER_AND.

    hsa_barrier_and_packet_t barrier_packet = {0};
    barrier_packet.header = HSA_PACKET_TYPE_INVALID;
    barrier_packet.completion_signal = completion_signal;

    hsa_barrier_and_packet_t* queue_buffer =
        reinterpret_cast<hsa_barrier_and_packet_t*>(queue_->public_handle()->base_address);

    std::atomic_thread_fence(std::memory_order_acquire);
    queue_buffer[barrier_start_index & queue_bitmask_] = barrier_packet;
    std::atomic_thread_fence(std::memory_order_release);
    if (queue_->IsDeviceMemRingBuf() && queue_->needsPcieOrdering()) {
      store_fence();
    }
#if defined(__linux__) || defined(__FreeBSD__)
    __atomic_store_n(&(queue_buffer[barrier_start_index & queue_bitmask_].header),
                     kBarrierPacketHeader, __ATOMIC_RELEASE);
#else
    std::atomic_ref<uint16_t> atomic_header(
        queue_buffer[barrier_start_index & queue_bitmask_].header);
    atomic_header.store(kBarrierPacketHeader, std::memory_order_release);
#endif

    LogDebug(rocr::LOG_AQL,
             "HWq=%p, id=%" PRIu64 ", Barrier Header = 0x%x, dep_signal=[none], "
             "completion_signal=0x%zx rptr=%" PRIu64 ", wptr=%" PRIu64,
             queue_->public_handle()->base_address, queue_->public_handle()->id,
             kBarrierPacketHeader, barrier_packet.completion_signal.handle,
             queue_->LoadReadIndexRelaxed(), barrier_start_index);

    return;
  }

  // Insert barrier packets to handle dependent signals. The barrier bit is
  // left clear; read-index ordering already enforces it.
  hsa_barrier_and_packet_t barrier_packet = {0};
  barrier_packet.header = HSA_PACKET_TYPE_INVALID;

  hsa_barrier_and_packet_t* queue_buffer =
      reinterpret_cast<hsa_barrier_and_packet_t*>(
          queue_->public_handle()->base_address);

  uint64_t barrier_index = barrier_start_index;
  const size_t dep_signal_count = dep_signals.size();
  for (size_t i = 0; i < dep_signal_count; ++i) {
    const size_t idx = i % 5;
    barrier_packet.dep_signal[idx] = core::Signal::Convert(dep_signals[i]);
    if (i == (dep_signal_count - 1) || idx == 4) {
      // Only the last barrier signals completion, and only when the caller has
      // no dispatch of its own to carry the signal.
      if (i == (dep_signal_count - 1)) barrier_packet.completion_signal = completion_signal;

      std::atomic_thread_fence(std::memory_order_acquire);
      queue_buffer[(barrier_index)&queue_bitmask_] = barrier_packet;
      std::atomic_thread_fence(std::memory_order_release);
      if (queue_->IsDeviceMemRingBuf() && queue_->needsPcieOrdering()) {
        store_fence();
      }
#if defined(__linux__) || defined(__FreeBSD__)
      __atomic_store_n(&(queue_buffer[barrier_index & queue_bitmask_].header),
                       kBarrierPacketHeader, __ATOMIC_RELEASE);
#else
      std::atomic_ref<uint16_t> atomic_header(queue_buffer[barrier_index & queue_bitmask_].header);
      atomic_header.store(kBarrierPacketHeader, std::memory_order_release);
#endif

      LogDebug(rocr::LOG_AQL,
                   "HWq=%p, id=%" PRIu64 ", Barrier Header = "
                   "0x%x (type=%d, barrier=%d, acquire=%d, release=%d), "
                   "dep_signal=[0x%zx 0x%zx 0x%zx 0x%zx 0x%zx], completion_signal=0x%zx "
                   "rptr=%" PRIu64 ", wptr=%" PRIu64,
                   queue_->public_handle()->base_address, queue_->public_handle()->id,
                   kBarrierPacketHeader,
                   extractAqlBits(kBarrierPacketHeader, HSA_PACKET_HEADER_TYPE,
                                  HSA_PACKET_HEADER_WIDTH_TYPE),
                   extractAqlBits(kBarrierPacketHeader, HSA_PACKET_HEADER_BARRIER,
                                  HSA_PACKET_HEADER_WIDTH_BARRIER),
                   extractAqlBits(kBarrierPacketHeader, HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE,
                                  HSA_PACKET_HEADER_WIDTH_SCACQUIRE_FENCE_SCOPE),
                   extractAqlBits(kBarrierPacketHeader, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                                  HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE),
                   barrier_packet.dep_signal[0].handle, barrier_packet.dep_signal[1].handle,
                   barrier_packet.dep_signal[2].handle, barrier_packet.dep_signal[3].handle,
                   barrier_packet.dep_signal[4].handle, barrier_packet.completion_signal.handle,
                   queue_->LoadReadIndexRelaxed(), barrier_index);

      ++barrier_index;

      memset(&barrier_packet, 0, sizeof(hsa_barrier_and_packet_t));
      barrier_packet.header = HSA_PACKET_TYPE_INVALID;
    }
  }
}

hsa_status_t BlitKernel::SubmitLinearCopyCommand(
    void* dst, const void* src, size_t size,
    std::vector<core::Signal*>& dep_signals, core::Signal& out_signal,
    std::vector<core::Signal*>& gang_signals) {

  if (core::Runtime::runtime_singleton_->flag().enable_dtif_fast_copy() && dep_signals.empty()) {
    LogPrint(HSA_AMD_LOG_FLAG_BLIT_KERNEL_PKTS, "[ROCDTIF blit kernel] src = %p, dst = %p, size = 0x%lx", src, dst, size);
    memcpy(dst, src, size);
    LogPrint(HSA_AMD_LOG_FLAG_BLIT_KERNEL_PKTS, "[ROCDTIF blit kernel] Fast copy success");

    hsa_signal_t signal = {(core::Signal::Convert(&out_signal)).handle};
    if (signal.handle) {
      LogPrint(HSA_AMD_LOG_FLAG_BLIT_KERNEL_PKTS, "[ROCDTIF blit kernel] completion_signal = 0x%zx", signal.handle);
      hsa_signal_subtract_relaxed(signal, 1);
    }
    return HSA_STATUS_SUCCESS;
  }

  // Reserve write index for a kernarg-ring segment marker (rare), barrier(s)
  // and dispatch packet. out_signal is the dispatch's own completion signal;
  // the marker gates kernarg-slot reuse separately.
  const uint32_t num_barrier_packet = uint32_t((dep_signals.size() + 4) / 5);
  uint32_t total_num_packet = num_barrier_packet + 1;

  // Enough dependencies to need more barrier packets than the ring holds is a
  // request the queue cannot express. Report it instead of waiting for room
  // that will never appear.
  if (!ReservationFits(total_num_packet + kMaxKernargMarkersPerClaim))
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  uint64_t write_index;
  KernargClaim claim;
  const BlitQueueBudget::TakeResult taken = BlitQueueBudget::TakeFrom(
      this, total_num_packet, 1, &write_index, &claim.first);
  if (taken == BlitQueueBudget::TakeResult::kMismatch) return HSA_STATUS_ERROR;
  if (taken == BlitQueueBudget::TakeResult::kUnreserved) {
    std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
    write_index = AcquireWriteIndexUnreserved(total_num_packet, &lock, 1, &claim);
    total_num_packet += claim.markers;
    RecordBlitHistory(size, write_index + total_num_packet - 1);
  }

  uint64_t write_index_temp = write_index;

  // A reserved (batch) claim's marker was already published by Reserve().
  PublishKernargClaimMarkers(claim, &write_index);

  SubmitDependentSignalBarriers(write_index, dep_signals);
  write_index += num_barrier_packet;

  // Insert dispatch packet for copy kernel.
  uint32_t kernarg_index;
  KernelArgs* args = AsyncKernelArgAt(claim.first, 0, kernarg_index);
  PopulateLinearCopyDispatch(write_index, args, dst, src, size,
                             core::Signal::Convert(&out_signal));

  // Submit marker(s), barrier(s) and dispatch packet.
  ReleaseWriteIndex(write_index_temp, total_num_packet);

  return HSA_STATUS_SUCCESS;
}

void BlitKernel::PopulateLinearCopyDispatch(uint64_t index, KernelArgs* args, void* dst,
                                            const void* src, size_t size,
                                            hsa_signal_t completion_signal) {
  KernelCode* kernel_code = nullptr;
  int num_workitems = 0;

  bool aligned = ((uintptr_t(src) & 0x3) == (uintptr_t(dst) & 0x3));

  if (aligned) {
    // Use dword-based aligned kernel.
    kernel_code = &kernels_[KernelType::CopyAligned];

    // Compute the size of each copy phase.
    num_workitems = kBlitWorkgroupSize * kBlitWorkgroupsPerCU * num_cus_;

    // Phase 1 (byte copy) ends when destination is 0x100-aligned.
    uintptr_t src_start = uintptr_t(src);
    uintptr_t dst_start = uintptr_t(dst);
    uint64_t phase1_size =
        std::min(size, uint64_t(0x100 - (dst_start & 0xFF)) & 0xFF);

    // Phase 2 (unrolled dwordx4 copy) ends when last whole block fits.
    uint64_t phase2_block = num_workitems * sizeof(uint32_t) *
                            kCopyAlignedUnroll() * kCopyAlignedVecWidth();
    uint64_t phase2_size = ((size - phase1_size) / phase2_block) * phase2_block;

    // Phase 3 (dword copy) ends when last whole dword fits.
    uint64_t phase3_size =
        ((size - phase1_size - phase2_size) / sizeof(uint32_t)) *
        sizeof(uint32_t);

    args->copy_aligned.phase1_src_start = src_start;
    args->copy_aligned.phase1_dst_start = dst_start;
    args->copy_aligned.phase2_src_start = src_start + phase1_size;
    args->copy_aligned.phase2_dst_start = dst_start + phase1_size;
    args->copy_aligned.phase3_src_start = src_start + phase1_size + phase2_size;
    args->copy_aligned.phase3_dst_start = dst_start + phase1_size + phase2_size;
    args->copy_aligned.phase4_src_start =
        src_start + phase1_size + phase2_size + phase3_size;
    args->copy_aligned.phase4_dst_start =
        dst_start + phase1_size + phase2_size + phase3_size;
    args->copy_aligned.phase4_src_end = src_start + size;
    args->copy_aligned.phase4_dst_end = dst_start + size;
    args->copy_aligned.num_workitems = num_workitems;
  } else {
    // Use byte-based misaligned kernel.
    kernel_code = &kernels_[KernelType::CopyMisaligned];

    // Compute the size of each copy phase.
    num_workitems = kBlitWorkgroupSize * kBlitWorkgroupsPerCU * num_cus_;

    // Phase 1 (unrolled byte copy) ends when last whole block fits.
    uintptr_t src_start = uintptr_t(src);
    uintptr_t dst_start = uintptr_t(dst);
    uint64_t phase1_block =
        num_workitems * sizeof(uint8_t) * kCopyMisalignedUnroll();
    uint64_t phase1_size = (size / phase1_block) * phase1_block;

    args->copy_misaligned.phase1_src_start = src_start;
    args->copy_misaligned.phase1_dst_start = dst_start;
    args->copy_misaligned.phase2_src_start = src_start + phase1_size;
    args->copy_misaligned.phase2_dst_start = dst_start + phase1_size;
    args->copy_misaligned.phase2_src_end = src_start + size;
    args->copy_misaligned.phase2_dst_end = dst_start + size;
    args->copy_misaligned.num_workitems = num_workitems;
  }

  PopulateQueue(index, uintptr_t(kernel_code->code_buf_), args, num_workitems,
                completion_signal);
}

hsa_status_t BlitKernel::SubmitLinearFillCommand(void* ptr, uint32_t value,
                                                 size_t count) {
  std::lock_guard<std::mutex> guard(lock_);

  // Reject misaligned base address.
  if ((uintptr_t(ptr) & 0x3) != 0) {
    return HSA_STATUS_ERROR;
  }

  // Compute the size of each fill phase.
  int num_workitems = 64 * num_cus_;

  // Phase 1 (unrolled dwordx4 copy) ends when last whole block fits.
  uintptr_t dst_start = uintptr_t(ptr);
  uint64_t fill_size = count * sizeof(uint32_t);

  uint64_t phase1_block =
      num_workitems * sizeof(uint32_t) * kFillUnroll() * kFillVecWidth();
  uint64_t phase1_size = (fill_size / phase1_block) * phase1_block;

  if (!ReservationFits(1 + kMaxKernargMarkersPerClaim)) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  // Submit dispatch packet.
  HSA::hsa_signal_store_relaxed(completion_signal_, 1);

  uint64_t write_index;
  uint32_t total_num_packet = 1;
  KernargClaim claim;
  {
    std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
    write_index = AcquireWriteIndexUnreserved(total_num_packet, &lock, 1, &claim);
    total_num_packet += claim.markers;
    RecordBlitHistory(fill_size, write_index + total_num_packet - 1);
  }

  const uint64_t write_index_temp = write_index;
  PublishKernargClaimMarkers(claim, &write_index);

  uint32_t kernarg_index;
  KernelArgs* args = AsyncKernelArgAt(claim.first, 0, kernarg_index);
  args->fill.phase1_dst_start = dst_start;
  args->fill.phase2_dst_start = dst_start + phase1_size;
  args->fill.phase2_dst_end = dst_start + fill_size;
  args->fill.fill_value = value;
  args->fill.num_workitems = num_workitems;

  PopulateQueue(write_index, uintptr_t(kernels_[KernelType::Fill].code_buf_),
                args, num_workitems, completion_signal_);

  ReleaseWriteIndex(write_index_temp, total_num_packet);

  // Wait for the packet to finish.
  if (HSA::hsa_signal_wait_scacquire(completion_signal_, HSA_SIGNAL_CONDITION_LT, 1, uint64_t(-1),
                                     HSA_WAIT_STATE_ACTIVE) != 0) {
    // Signal wait returned unexpected value.
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::EnableProfiling(bool enable) {
  queue_->SetProfiling(enable);
  return HSA_STATUS_SUCCESS;
}

uint32_t BlitKernel::KernargMarkersFor(uint32_t count) const {
  if (count == 0) return 0;
  const uint64_t seq = kernarg_seq_;
  const uint64_t next_entry = (seq + kernarg_segment_size_ - 1) & ~uint64_t(kernarg_segment_size_ - 1);
  return next_entry < seq + count ? 1 : 0;
}

uint32_t BlitKernel::KernargEntrySegment() const {
  const uint64_t entry =
      (kernarg_seq_ + kernarg_segment_size_ - 1) & ~uint64_t(kernarg_segment_size_ - 1);
  return static_cast<uint32_t>((entry / kernarg_segment_size_) % kKernargSegments_);
}

void BlitKernel::WaitForKernargSegment(uint32_t count) {
  // Done before any packet is reserved, as no reservation of this call may be
  // left unwritten while waiting. epoch[(segment+2) % kKernargSegments_]'s
  // marker follows every prior occupant of the entered segment.
  if (KernargMarkersFor(count) == 0) return;
  const uint32_t wait_segment = (KernargEntrySegment() + 2) % kKernargSegments_;
  HSA::hsa_signal_wait_scacquire(kernarg_segment_epoch_[wait_segment], HSA_SIGNAL_CONDITION_EQ, 0,
                                 UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
}

void BlitKernel::ClaimAsyncKernelArgs(uint32_t count, KernargClaim* claim) {
  // This object's own dispatch sequence, not the shared queue's write index,
  // which other writers also advance. A claim fits in one segment, so it
  // enters at most one; WaitForKernargSegment already waited for its reuse.
  assert(count <= kernarg_segment_size_);
  claim->first = static_cast<uint32_t>(kernarg_seq_);
  claim->markers = KernargMarkersFor(count);
  if (claim->markers != 0) {
    claim->segment = KernargEntrySegment();
    HSA::hsa_signal_store_relaxed(kernarg_segment_epoch_[claim->segment], 1);
  }
  kernarg_seq_ += count;
}

void BlitKernel::PublishBarrierMarker(hsa_signal_t completion_signal, uint64_t write_index) {
  // Barrier bit (not the BARRIER_AND dep_signal wait) forces this packet to
  // wait for every packet submitted before it on this queue, so its
  // completion proves everything before it has retired.
  static const uint16_t kEpochMarkerHeader = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
      (1 << HSA_PACKET_HEADER_BARRIER) |
      (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

  hsa_barrier_and_packet_t* queue_buffer =
      reinterpret_cast<hsa_barrier_and_packet_t*>(queue_->public_handle()->base_address);

  hsa_barrier_and_packet_t marker = {0};
  marker.header = HSA_PACKET_TYPE_INVALID;
  marker.completion_signal = completion_signal;
  std::atomic_thread_fence(std::memory_order_acquire);
  queue_buffer[write_index & queue_bitmask_] = marker;
  std::atomic_thread_fence(std::memory_order_release);
  if (queue_->IsDeviceMemRingBuf() && queue_->needsPcieOrdering()) {
    store_fence();
  }
#if defined(__linux__) || defined(__FreeBSD__)
  __atomic_store_n(&(queue_buffer[write_index & queue_bitmask_].header), kEpochMarkerHeader,
                   __ATOMIC_RELEASE);
#else
  std::atomic_ref<uint16_t> atomic_header(queue_buffer[write_index & queue_bitmask_].header);
  atomic_header.store(kEpochMarkerHeader, std::memory_order_release);
#endif
}

void BlitKernel::PublishKernargClaimMarkers(const KernargClaim& claim,
                                            uint64_t* write_index_inout) {
  for (uint32_t i = 0; i < claim.markers; ++i) {
    PublishBarrierMarker(kernarg_segment_epoch_[claim.segment], *write_index_inout);
    ++*write_index_inout;
  }
}

static thread_local BlitQueueBudget* current_blit_budget = nullptr;

BlitQueueBudget::BlitQueueBudget(bool engaged) : prev_(current_blit_budget), engaged_(engaged) {
  if (engaged_) current_blit_budget = this;
}

BlitQueueBudget::~BlitQueueBudget() {
  for (Queue& q : queues_) Seal(q);
  if (engaged_) current_blit_budget = prev_;
}

BlitQueueBudget* BlitQueueBudget::Current() { return current_blit_budget; }

BlitQueueBudget::Pause::Pause() : saved_(current_blit_budget) { current_blit_budget = nullptr; }

BlitQueueBudget::Pause::~Pause() { current_blit_budget = saved_; }

hsa_status_t BlitQueueBudget::Plan(BlitKernel* blit, uint64_t num_packet, uint32_t num_kernarg,
                                   uint64_t bytes, bool gated, bool fallback) {
  if (num_packet == 0) return HSA_STATUS_SUCCESS;
  const hsa_queue_t* handle = blit->queue_->public_handle();
  try {
    auto q = std::find_if(queues_.begin(), queues_.end(),
                          [handle](const Queue& entry) { return entry.queue == handle; });
    if (q == queues_.end()) {
      queues_.push_back(Queue{handle, {}, 0, 0, false, false, false, 0, 0, false});
      q = queues_.end() - 1;
    }
    auto p = std::find_if(q->participants.begin(), q->participants.end(),
                          [blit](const Participant& entry) { return entry.blit == blit; });
    if (p == q->participants.end()) {
      q->participants.push_back(Participant{blit, 0, 0, 0, 0});
      p = q->participants.end() - 1;
    }
    q->packets += num_packet;
    q->ops++;
    // Every shader op of a gated call is reserved, so the call is refused before any
    // submission if a queue lacks room; only the unreserved fallback marker is exempt.
    q->gated = q->gated || gated || !fallback;
    q->fallback = q->fallback || fallback;
    p->kernargs += num_kernarg;
    p->bytes += bytes;
  } catch (const std::bad_alloc&) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  return HSA_STATUS_SUCCESS;
}

bool BlitQueueBudget::Gates(const hsa_queue_t* queue) const {
  for (const Queue& q : queues_)
    if (q.queue == queue && q.gated) return true;
  return false;
}

hsa_status_t BlitQueueBudget::Reserve(bool* out_of_room) {
  if (out_of_room != nullptr) *out_of_room = false;
  std::vector<Queue*> gated;
  try {
    for (Queue& q : queues_) {
      if (!q.gated) continue;
      // A fallback op on this queue always writes unreserved, regardless of what this call
      // reserves: this Reserve() call runs before any op submits, so the fallback op's own
      // write lands after whatever range is reserved here and can never write it to release it.
      // Refuse the whole call before reserving anything rather than let that op stall forever.
      if (q.fallback) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      BlitKernel* blit = q.participants.front().blit;
      // One op's own limits were checked by its Plan call; several ops must share one reservation.
      if (q.ops > 1 && q.packets > blit->MaxReservationPackets())
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      uint64_t max_markers = 0;
      for (const Participant& p : q.participants)
        if (p.kernargs != 0) max_markers += BlitKernel::kMaxKernargMarkersPerClaim;
      if (q.packets + max_markers > UINT32_MAX ||
          !blit->ReservationFits(uint32_t(q.packets + max_markers)))
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      gated.push_back(&q);
    }
  } catch (const std::bad_alloc&) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Waiting only once the call is known to fit keeps a refused call from blocking first.
  if (wait_deps_ != nullptr) {
    for (core::Signal* sig : *wait_deps_)
      sig->WaitRelaxed(HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
  }

  // A fixed queue order keeps the reservation and release sequence deterministic across calls.
  std::sort(gated.begin(), gated.end(), [](const Queue* a, const Queue* b) {
    return std::less<const hsa_queue_t*>()(a->queue, b->queue);
  });

  // Every participant across every gated queue of this call is locked up front, in one global
  // pointer order, before this call reserves anything, and this call never blocks on one lock
  // while already holding another: a call that reserves on more than one queue must never
  // acquire a later queue's lock while it is still holding an earlier queue's unwritten
  // reservation, because that reservation already stalls its queue (nothing has written the
  // range yet), and an unrelated call waiting on THAT queue to drain can need the very lock
  // this call blocks on - a cross-call cycle through, not around, the ring. So each lock is
  // either taken instantly (try_lock) or, when nothing else is held yet, waited on alone; any
  // try_lock failure releases everything this call holds and restarts from the lock that was
  // busy, never leaving this call holding one lock while waiting on another.
  std::vector<BlitKernel*> locks;
  std::vector<size_t> held;
  try {
    for (Queue* q : gated)
      for (Participant& p : q->participants) locks.push_back(p.blit);
    std::sort(locks.begin(), locks.end(), std::less<BlitKernel*>());
    locks.erase(std::unique(locks.begin(), locks.end()), locks.end());
    held.reserve(locks.size());
  } catch (const std::bad_alloc&) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  // Rotate the starting lock through every index (mod locks.size()) instead of only ever moving
  // forward, so a lock this call could not get on one attempt is retried, not abandoned, once a
  // later attempt starts from it.
  for (size_t first = 0; !locks.empty();) {
    locks[first]->reservation_lock_.lock();
    held.clear();
    size_t failed = locks.size();
    for (size_t step = 1; step < locks.size(); ++step) {
      const size_t i = (first + step) % locks.size();
      if (locks[i]->reservation_lock_.try_lock()) {
        held.push_back(i);
      } else {
        failed = i;
        break;
      }
    }
    if (failed == locks.size()) break;  // every lock in the set is now held
    for (size_t i : held) locks[i]->reservation_lock_.unlock();
    locks[first]->reservation_lock_.unlock();
    first = failed;
  }

  // Every lock is held, so no claim below can move; wait for segment reuse on
  // every queue before reserving any, so no unwritten range is held while waiting.
  for (Queue* q : gated)
    for (Participant& p : q->participants) p.blit->WaitForKernargSegment(p.kernargs);

  hsa_status_t status = HSA_STATUS_SUCCESS;
  size_t admitted = 0;
  for (; admitted < gated.size(); ++admitted) {
    Queue* q = gated[admitted];
    BlitKernel* lead = q->participants.front().blit;
    uint64_t markers = 0;
    for (const Participant& p : q->participants) markers += p.blit->KernargMarkersFor(p.kernargs);
    const uint32_t packets = uint32_t(q->packets + markers);
    if (!lead->TryAcquireWriteIndex(packets, &q->start)) {
      status = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      // Retryable only when no earlier queue was admitted: an admitted queue is sealed as no-ops
      // below, and retrying would spend that ring space again on every attempt.
      if (out_of_room != nullptr) *out_of_room = (admitted == 0);
      break;
    }
    q->packets = packets;
    // Publish each claim's segment marker now, so a refused or sealed call
    // never leaves an armed epoch without its marker.
    uint64_t cursor = q->start;
    for (Participant& p : q->participants) {
      BlitKernel::KernargClaim claim;
      p.blit->ClaimAsyncKernelArgs(p.kernargs, &claim);
      p.kernarg_first = claim.first;
      p.blit->PublishKernargClaimMarkers(claim, &cursor);
      p.blit->RecordBlitHistory(p.bytes, q->start + q->packets - 1);
    }
    q->cursor = cursor;
    q->reserved = true;
  }

  for (auto blit = locks.rbegin(); blit != locks.rend(); ++blit) (*blit)->reservation_lock_.unlock();

  if (status != HSA_STATUS_SUCCESS) {
    // A call with dependency signals or waits must never wait for ring room: a dependency
    // barrier already written on one queue stalls that queue until this call's other
    // submissions release it, so waiting here for another queue to drain can deadlock against
    // the call's own barriers. Release every range this call already reserved, as no-ops, and
    // refuse the whole call instead of publishing any of it.
    for (size_t k = 0; k < admitted; ++k) Seal(*gated[k]);
    return status;
  }
  return HSA_STATUS_SUCCESS;
}

BlitQueueBudget::TakeResult BlitQueueBudget::Take(BlitKernel* blit, uint64_t num_packet,
                                                  uint32_t num_kernarg, uint64_t* index,
                                                  uint32_t* kernarg_first) {
  const hsa_queue_t* handle = blit->queue_->public_handle();
  auto q = std::find_if(queues_.begin(), queues_.end(),
                        [handle](const Queue& entry) { return entry.queue == handle; });
  if (q == queues_.end()) return TakeResult::kUnreserved;
  if (q->failed) return TakeResult::kMismatch;
  if (!q->reserved) return TakeResult::kUnreserved;
  auto p = std::find_if(q->participants.begin(), q->participants.end(),
                        [blit](const Participant& entry) { return entry.blit == blit; });
  if (p == q->participants.end() || q->cursor + num_packet > q->start + q->packets ||
      uint64_t(p->kernargs_taken) + num_kernarg > p->kernargs) {
    // The plan missed this submission, which unreserved could wait behind the call's own
    // barriers. Release the reservation and fail the submission.
    assert(false && "batch copy plan disagrees with its submissions");
    Seal(*q);
    q->failed = true;  // Later submissions on this queue fail too instead of waiting unreserved.
    return TakeResult::kMismatch;
  }
  *index = q->cursor;
  *kernarg_first = p->kernarg_first + p->kernargs_taken;
  q->cursor += num_packet;
  p->kernargs_taken += num_kernarg;
  return TakeResult::kTaken;
}

BlitQueueBudget::TakeResult BlitQueueBudget::TakeFrom(BlitKernel* blit, uint64_t num_packet,
                                                      uint32_t num_kernarg, uint64_t* index,
                                                      uint32_t* kernarg_first) {
  BlitQueueBudget* budget = Current();
  if (budget == nullptr) return TakeResult::kUnreserved;
  return budget->Take(blit, num_packet, num_kernarg, index, kernarg_first);
}

void BlitQueueBudget::Seal(Queue& q) noexcept {
  if (!q.reserved) return;
  q.reserved = false;
  const uint64_t end = q.start + q.packets;
  if (q.cursor == end) return;
  BlitKernel* blit = q.participants.front().blit;
  blit->WriteNoOpBarriers(q.cursor, end - q.cursor);
  blit->ReleaseWriteIndex(q.start, uint32_t(q.packets));
  q.cursor = end;
}

bool BlitKernel::ReservationFits(uint32_t num_packet) const {
  return uint64_t(num_packet) <= uint64_t(queue_->public_handle()->size);
}

uint32_t BlitKernel::MaxReservationPackets() const {
  const uint32_t queue_size = queue_bitmask_ + 1;

  // Bound a reservation to half the ring. BlitQueueBudget::Reserve takes one
  // TryAcquireWriteIndex attempt per queue and refuses the whole call rather than wait for room
  // (see Reserve), so a reservation sized to the whole ring would only ever be admitted when the
  // ring happens to be completely empty; the half-ring bound leaves room other traffic on the
  // same blit is using, so a reservation has a realistic chance of fitting on its one attempt.
  return std::max(1u, queue_size / kReservationRingDivisor);
}

uint64_t BlitKernel::AcquireWriteIndexUnreserved(uint32_t num_packet,
                                                 std::unique_lock<std::mutex>* lock,
                                                 uint32_t num_kernarg, KernargClaim* claim) {
  // A reservation larger than the ring can never be satisfied. Callers check
  // this with ReservationFits and fail the submission, because there is no
  // value this function could return that would be correct.
  assert((num_kernarg != 0) == (claim != nullptr));
  assert(ReservationFits(num_packet + (num_kernarg != 0 ? kMaxKernargMarkersPerClaim : 0)));

  while (true) {
    // Hold the lock only for one CAS attempt while waiting. A BlitQueueBudget::Reserve() call on
    // another thread takes this same lock blockingly for its first queue and must never be
    // blocked behind a wait for ring room, so a failed attempt's wait must happen lock-free.
    *lock = std::unique_lock<std::mutex>(reservation_lock_);
    WaitForKernargSegment(num_kernarg);
    const uint32_t markers = KernargMarkersFor(num_kernarg);
    uint64_t write_index;
    if (TryAcquireWriteIndex(num_packet + markers, &write_index)) {
      if (claim != nullptr) {
        ClaimAsyncKernelArgs(num_kernarg, claim);
        assert(claim->markers == markers);
      }
      return write_index;
    }
    lock->unlock();
    os::YieldThread();
  }
}

bool BlitKernel::TryAcquireWriteIndex(uint32_t num_packet, uint64_t* write_index) {
  assert(ReservationFits(num_packet));
  const uint64_t queue_size = queue_->public_handle()->size;
  // Read index first: it never passes any later-loaded write index, so the room math cannot wrap.
  const uint64_t read = queue_->LoadReadIndexRelaxed();
  uint64_t index = queue_->LoadWriteIndexRelaxed();
  while (index + num_packet - read <= queue_size) {
    const uint64_t prev = queue_->CasWriteIndexAcqRel(index, index + num_packet);
    if (prev == index) {
      *write_index = index;
      return true;
    }
    index = prev;
  }
  return false;
}

void BlitKernel::ReleaseWriteIndex(uint64_t write_index, uint32_t num_packet) {
  // Update doorbell register with last packet id.
  core::Signal* doorbell =
      core::Signal::Convert(queue_->public_handle()->doorbell_signal);
  doorbell->StoreRelease(write_index + num_packet - 1);
}

void BlitKernel::PopulateQueue(uint64_t index, uint64_t code_handle, void* args,
                               uint32_t grid_size_x,
                               hsa_signal_t completion_signal) {
  assert(IsMultipleOf(args, 16));

  hsa_kernel_dispatch_packet_t packet = { };

  static const uint16_t kDispatchPacketHeader =
      (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

  packet.header = kInvalidPacketHeader;
  packet.kernel_object = code_handle;
  packet.kernarg_address = args;

  // Setup working size.
  const int kNumDimension = 1;
  packet.setup = kNumDimension << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  packet.grid_size_x = AlignUp(static_cast<uint32_t>(grid_size_x), kBlitWorkgroupSize);
  packet.grid_size_y = packet.grid_size_z = 1;
  packet.workgroup_size_x = kBlitWorkgroupSize;
  packet.workgroup_size_y = packet.workgroup_size_z = 1;

  packet.completion_signal = completion_signal;

  // Populate queue buffer with AQL packet.
  hsa_kernel_dispatch_packet_t* queue_buffer =
      reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
          queue_->public_handle()->base_address);
  std::atomic_thread_fence(std::memory_order_acquire);
  queue_buffer[index & queue_bitmask_] = packet;
  std::atomic_thread_fence(std::memory_order_release);
  if (queue_->IsDeviceMemRingBuf() && queue_->needsPcieOrdering()) {
    // Ensure the packet body is written as header may get reordered when writing over PCIE
    store_fence();
  }
#if defined(__linux__) || defined(__FreeBSD__)
  __atomic_store_n(&(queue_buffer[index & queue_bitmask_].full_header),
                    kDispatchPacketHeader | packet.setup << 16, __ATOMIC_RELEASE);
#else
  std::atomic_ref<uint32_t> atomic_header(queue_buffer[index & queue_bitmask_].full_header);
  atomic_header.store(kDispatchPacketHeader | packet.setup << 16, std::memory_order_release);
#endif
  LogDebug(
      rocr::LOG_AQL,
      "HWq=%p, id=%" PRIu64 ", Dispatch Header = "
      "0x%x (type=%d, barrier=%d, acquire=%d, release=%d), "
      "setup=%d, grid=[%zu, %zu, %zu], workgroup=[%zu, %zu, %zu], private_seg_size=%zu, "
      "group_seg_size=%zu, kernel_obj=0x%zx, kernarg_address=0x%zx, completion_signal=0x%zx "
      "rptr=%" PRIu64 ", wptr=%" PRIu64,
      queue_->public_handle()->base_address, queue_->public_handle()->id, kDispatchPacketHeader,
      extractAqlBits(kDispatchPacketHeader, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE),
      extractAqlBits(kDispatchPacketHeader, HSA_PACKET_HEADER_BARRIER,
                     HSA_PACKET_HEADER_WIDTH_BARRIER),
      extractAqlBits(kDispatchPacketHeader, HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE,
                     HSA_PACKET_HEADER_WIDTH_SCACQUIRE_FENCE_SCOPE),
      extractAqlBits(kDispatchPacketHeader, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                     HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE),
      packet.setup, static_cast<size_t>(packet.grid_size_x),
      static_cast<size_t>(packet.grid_size_y), static_cast<size_t>(packet.grid_size_z),
      static_cast<size_t>(packet.workgroup_size_x), static_cast<size_t>(packet.workgroup_size_y),
      static_cast<size_t>(packet.workgroup_size_z),
      static_cast<size_t>(packet.private_segment_size),
      static_cast<size_t>(packet.group_segment_size), packet.kernel_object,
      reinterpret_cast<uintptr_t>(packet.kernarg_address), completion_signal.handle,
      queue_->LoadReadIndexRelaxed(), index);
}

BlitKernel::KernelArgs* BlitKernel::AsyncKernelArgAt(uint32_t first, uint32_t offset,
                                                     uint32_t& index) {
  // No wait here: the claim that returned @p first already waited for these
  // slots' prior occupants to retire.
  index = (first + offset) & kernarg_async_mask_;
  KernelArgs* arg = &kernarg_async_[index];
  assert(IsMultipleOf(arg, 16));
  return arg;
}

void BlitKernel::RecordBlitHistory(uint64_t size, uint64_t index) {
  uint64_t queued = bytes_queued_;
  bytes_queued_ += size;
  bytes_written_[index & queue_bitmask_].bytes = queued;
  bytes_written_[index & queue_bitmask_].index = index;
  // A batch call's reservation records its end index before its packets are written.
  last_queued_ = std::max(last_queued_, index);
}

uint64_t BlitKernel::PendingBytes() {
  uint64_t read = queue_->LoadReadIndexRelaxed();
  uint64_t index = pending_search_index_.load();
  uint64_t last = last_queued_;
  // If the last blit command has been run then the blit is empty.
  if (read > last) return 0;

  index = Max(index, read);
  while (index <= last) {
    // Ensure any record we use was not wrapped.
    if (index == bytes_written_[index & queue_bitmask_].index) {
      uint64_t ret = bytes_queued_ - bytes_written_[index & queue_bitmask_].bytes;

      // Store max search index.
      uint64_t old = pending_search_index_.load();
      while (old < index) {
        if (pending_search_index_.compare_exchange_strong(old, index)) break;
      }

      return ret;
    }
    index++;
  }
  debug_warning(false && "Race between PendingBytes and blit submission detected.");
  // Zero is a valid return in this case since the command which was last when the search started is
  // now complete.
  return 0;
}

core::Signal* BlitKernel::MakeInternalDispatchCounter(uint64_t total_dispatches) {
  // System-memory counter: the dispatches' decrements are atomics that order after their data
  // writes, and only this queue's CP decrements it. Allocation failure returns nullptr.
  try {
    core::Signal* counter = new core::DefaultSignal(hsa_signal_value_t(total_dispatches));
    if (!counter->IsValid()) {
      counter->DestroySignal();
      return nullptr;
    }
    return counter;
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}

bool BlitKernel::RegisterInternalDispatchCounter(core::unique_signal_ptr& counter) {
  std::lock_guard<std::mutex> lock(internal_counters_lock_);
  try {
    // UINT64_MAX marks a counter whose trailing barrier is not queued yet; it is never reclaimed.
    internal_counters_.push_back({counter.get(), UINT64_MAX});
  } catch (const std::bad_alloc&) {
    return false;
  }
  counter.release();
  return true;
}

void BlitKernel::SetInternalCounterBarrier(const core::Signal* counter, uint64_t barrier_index) {
  std::lock_guard<std::mutex> lock(internal_counters_lock_);
  for (InternalCounter& c : internal_counters_) {
    if (c.signal == counter) {
      c.barrier_index = barrier_index;
      return;
    }
  }
  assert(false && "internal dispatch counter was not registered");
}

void BlitKernel::ReclaimRetiredInternalCounters() {
  std::lock_guard<std::mutex> lock(internal_counters_lock_);
  // The CP starts the packet after a barrier only once the barrier has fully
  // completed, so read_index > barrier_index + 1 proves the counter is no longer read.
  const uint64_t read_index = queue_->LoadReadIndexAcquire();
  auto it = internal_counters_.begin();
  while (it != internal_counters_.end()) {
    if (it->barrier_index != UINT64_MAX && read_index > it->barrier_index + 1 &&
        it->signal->LoadRelaxed() == 0) {
      it->signal->DestroySignal();
      it = internal_counters_.erase(it);
    } else {
      ++it;
    }
  }
}

void BlitKernel::WriteNoOpBarriers(uint64_t index, uint64_t count) {
  hsa_barrier_and_packet_t* buffer =
      reinterpret_cast<hsa_barrier_and_packet_t*>(queue_->public_handle()->base_address);
  for (uint64_t i = 0; i < count; ++i) {
    // One dependency-free BARRIER_AND per slot, published like any other packet.
    hsa_barrier_and_packet_t packet = {0};
    packet.header = kInvalidPacketHeader;
    const uint64_t slot = (index + i) & queue_bitmask_;
    buffer[slot] = packet;
    std::atomic_thread_fence(std::memory_order_release);
    if (queue_->IsDeviceMemRingBuf() && queue_->needsPcieOrdering()) {
      store_fence();
    }
    const uint16_t header = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
        (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
        (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
#if defined(__linux__) || defined(__FreeBSD__)
    __atomic_store_n(&buffer[slot].header, header, __ATOMIC_RELEASE);
#else
    std::atomic_ref<uint16_t> atomic_header(buffer[slot].header);
    atomic_header.store(header, std::memory_order_release);
#endif
  }
}

hsa_status_t BlitKernel::SubmitEmptyCopyCommand(std::vector<core::Signal*>& dep_signals,
                                                core::Signal& out_signal) {
  // Unreachable from the public API, which rejects every zero-size swap
  // entry (hsa_ext_amd.cpp), so total_dispatches == 0 never reaches here.
  // Kept as a guard for internal callers.
  if (dep_signals.empty()) {
    assert(false && "SubmitEmptyCopyCommand reached with no dependencies");
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  const uint32_t num_barrier_packet = uint32_t((dep_signals.size() + 4) / 5);

  if (!ReservationFits(num_barrier_packet)) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  uint64_t write_index;
  uint32_t kernarg_first;
  const BlitQueueBudget::TakeResult taken = BlitQueueBudget::TakeFrom(
      this, num_barrier_packet, 0, &write_index, &kernarg_first);
  if (taken == BlitQueueBudget::TakeResult::kMismatch) return HSA_STATUS_ERROR;
  if (taken == BlitQueueBudget::TakeResult::kUnreserved) {
    std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
    write_index = AcquireWriteIndexUnreserved(num_barrier_packet, &lock);
    RecordBlitHistory(0, write_index + num_barrier_packet - 1);
  }

  SubmitDependentSignalBarriers(write_index, dep_signals, core::Signal::Convert(&out_signal));

  ReleaseWriteIndex(write_index, num_barrier_packet);

  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::SubmitCompletionBarrier(core::Signal& out_signal) {
  if (!ReservationFits(1)) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  uint64_t write_index;
  uint32_t kernarg_first;
  const BlitQueueBudget::TakeResult taken =
      BlitQueueBudget::TakeFrom(this, 1, 0, &write_index, &kernarg_first);
  if (taken == BlitQueueBudget::TakeResult::kMismatch) return HSA_STATUS_ERROR;
  if (taken == BlitQueueBudget::TakeResult::kUnreserved) {
    std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
    write_index = AcquireWriteIndexUnreserved(1, &lock);
    RecordBlitHistory(0, write_index);
  }

  std::vector<core::Signal*> no_deps;
  SubmitDependentSignalBarriers(write_index, no_deps, core::Signal::Convert(&out_signal));

  ReleaseWriteIndex(write_index, 1);

  return HSA_STATUS_SUCCESS;
}

uint32_t BlitKernel::MaxDispatchesPerReservation(uint32_t num_barrier_packet) const {
  const uint32_t max_packet = MaxReservationPackets();
  // Barrier packets cannot split across reservations, so a long dependency
  // list still gets one reservation with a single dispatch behind it.
  if (max_packet <= num_barrier_packet) return 1;
  return max_packet - num_barrier_packet;
}

hsa_status_t BlitKernel::ShapeSwapCopy(uint32_t num_entries, void* const* addr_a_list,
                                       void* const* addr_b_list, const size_t* size_list,
                                       size_t num_dep_signals, const core::Signal& out_signal,
                                       SwapShape* shape) const {
  if (!SupportsSwapCopyCommand()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  if (num_entries == 0 || addr_a_list == nullptr || addr_b_list == nullptr ||
      size_list == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  for (uint32_t e = 0; e < num_entries; ++e) {
    if (addr_a_list[e] == nullptr || addr_b_list[e] == nullptr) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }

  // Count the dispatches up front so out_signal can be raised in one step and
  // so a batch whose entries exceed one dispatch's reach is split rather than
  // rejected - the native SDMA swap path chunks oversized transfers too.
  shape->dispatches = 0;
  shape->bytes = 0;
  for (uint32_t e = 0; e < num_entries; ++e) {
    const size_t sz = size_list[e];
    if (sz == 0) continue;
    shape->dispatches += (sz + kMaxSwapBytesPerDispatch - 1) / kMaxSwapBytesPerDispatch;
    // Swap moves 2x the size (read both, write both).
    shape->bytes += uint64_t(sz) * 2;
  }

  if (num_dep_signals > uint64_t(UINT32_MAX) * 5) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  shape->barriers = uint32_t((num_dep_signals + 4) / 5);

  if (shape->dispatches == 0) {
    // Unreachable from the public API (see SubmitEmptyCopyCommand).
    if (num_dep_signals == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    shape->counter = false;
    shape->packets = shape->barriers;
    return ReservationFits(shape->barriers) ? HSA_STATUS_SUCCESS
                                            : HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Multi-dispatch: complete into a private counter and let a trailing GPU barrier decrement
  // out_signal, since a host write isn't atomic against a concurrent GPU decrement when
  // out_signal is device-pool/HDP-backed.
  shape->counter = shape->dispatches > 1;
  shape->packets = shape->barriers + shape->dispatches + (shape->counter ? 1 : 0);

  if (num_dep_signals != 0) {
    // An op with its own dependencies is one reservation, capped at half the ring once it needs
    // more than one dispatch. Ops sharing a gated queue are capped together in Reserve().
    if (shape->dispatches > 1 && shape->packets > MaxReservationPackets())
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    if (shape->packets + kMaxKernargMarkersPerClaim > UINT32_MAX ||
        !ReservationFits(uint32_t(shape->packets + kMaxKernargMarkersPerClaim)))
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::ShapeBroadcastCopy(const void* src, void* const* dst_list,
                                           uint32_t num_destinations, size_t size,
                                           size_t num_dep_signals, BroadcastShape* shape) const {
  // Initialize() registers a kernel only where its shader is built for this
  // ISA, so presence is the capability.
  if (kernels_.count(KernelType::BroadcastCopy) == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  if (src == NULL || dst_list == NULL || num_destinations == 0 ||
      num_destinations > kMaxBroadcastDestinations || size == 0) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  for (uint32_t i = 0; i < num_destinations; ++i) {
    if (dst_list[i] == NULL) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // A dispatch covers at most kMaxBroadcastDstPerDispatch destinations and
  // kMaxBroadcastBytesPerDispatch bytes of each, so a request is split along
  // both axes rather than rejected.
  const uint64_t dst_groups =
      (uint64_t(num_destinations) + kMaxBroadcastDstPerDispatch - 1) / kMaxBroadcastDstPerDispatch;
  shape->size_slices =
      (uint64_t(size) + kMaxBroadcastBytesPerDispatch - 1) / kMaxBroadcastBytesPerDispatch;
  shape->dispatches = dst_groups * shape->size_slices;
  // Dispatch count is carried in 32-bit quantities elsewhere and must not wrap.
  if (shape->dispatches > UINT32_MAX) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  shape->bytes = uint64_t(size) > UINT64_MAX / num_destinations
                     ? UINT64_MAX
                     : uint64_t(size) * num_destinations;

  if (num_dep_signals > uint64_t(UINT32_MAX) * 5) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  shape->barriers = uint32_t((num_dep_signals + 4) / 5);

  // Multi-dispatch: complete into a private counter and let a trailing GPU barrier decrement
  // out_signal, since a host write isn't atomic against a concurrent GPU decrement when
  // out_signal is device-pool/HDP-backed.
  shape->counter = shape->dispatches > 1;
  shape->packets = shape->barriers + shape->dispatches + (shape->counter ? 1 : 0);

  if (num_dep_signals != 0) {
    // An op with its own dependencies is one reservation, capped at half the ring once it needs
    // more than one dispatch. Ops sharing a gated queue are capped together in Reserve().
    if (shape->dispatches > 1 && shape->packets > MaxReservationPackets())
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    if (shape->packets + kMaxKernargMarkersPerClaim > UINT32_MAX ||
        !ReservationFits(uint32_t(shape->packets + kMaxKernargMarkersPerClaim)))
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::EnsureKernargPayloadRing(void*& ring) {
  ring = kernarg_payload_.load(std::memory_order_acquire);
  if (ring != NULL) return HSA_STATUS_SUCCESS;

  std::lock_guard<std::mutex> guard(kernarg_payload_lock_);
  ring = kernarg_payload_.load(std::memory_order_relaxed);
  if (ring != NULL) return HSA_STATUS_SUCCESS;

  // Allocated on first use: most agents never run an operation needing a
  // payload, and the ring is not small.
  const size_t ring_size = size_t(kernarg_async_mask_ + 1) * kKernargPayloadBytesPerSlot;

  const AMD::GpuAgent* gpuAgent = static_cast<const AMD::GpuAgent*>(agent_);
  void* buf = gpuAgent->system_allocator()(ring_size, 16, core::MemoryRegion::AllocateNoFlags);
  if (buf == NULL) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  ring = buf;
  kernarg_payload_.store(ring, std::memory_order_release);
  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::SubmitBroadcastCopyCommand(const void* src, void* const* dst_list,
                                                    uint32_t num_destinations, size_t size,
                                                    std::vector<core::Signal*>& dep_signals,
                                                    core::Signal& out_signal) {
  BroadcastShape shape;
  hsa_status_t err =
      ShapeBroadcastCopy(src, dst_list, num_destinations, size, dep_signals.size(), &shape);
  if (err != HSA_STATUS_SUCCESS) return err;

  void* payload_ring = NULL;
  err = EnsureKernargPayloadRing(payload_ring);
  if (err != HSA_STATUS_SUCCESS) return err;

  // Only a dispatch completing out_signal directly reports its timestamps, so profiling is
  // claimed for that shape alone; always set explicitly so a reused signal reports no stale agent.
  out_signal.async_copy_agent(!shape.counter && agent_->profiling_enabled()
                                  ? core::Agent::Convert(agent_->public_handle())
                                  : nullptr);

  // Dispatches complete into a private counter and a trailing GPU barrier decrements out_signal:
  // a host write is not atomic against a concurrent GPU decrement of a device-pool signal, and a
  // device-memory out_signal must not be released ahead of this GPU's data. See ShapeBroadcastCopy.
  core::unique_signal_ptr counter;
  hsa_signal_t dispatch_signal = core::Signal::Convert(&out_signal);
  // Built before any packet, so a failure never leaves a written but unpublished reservation.
  std::vector<core::Signal*> counter_dep;
  if (shape.counter) {
    ReclaimRetiredInternalCounters();
    counter.reset(MakeInternalDispatchCounter(shape.dispatches));
    if (counter == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    try {
      counter_dep.push_back(counter.get());
    } catch (const std::bad_alloc&) {
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
    dispatch_signal = core::Signal::Convert(counter.get());
  }
  core::Signal* const counter_signal = counter.get();

  uint64_t slab_index;
  uint32_t slab_kernarg;
  const BlitQueueBudget::TakeResult taken = BlitQueueBudget::TakeFrom(
      this, shape.packets, uint32_t(shape.dispatches), &slab_index, &slab_kernarg);
  if (taken == BlitQueueBudget::TakeResult::kMismatch) return HSA_STATUS_ERROR;
  if (shape.counter && !RegisterInternalDispatchCounter(counter)) {
    // Taken slots are this submission's to fill; no-ops keep the queue moving.
    if (taken == BlitQueueBudget::TakeResult::kTaken) {
      WriteNoOpBarriers(slab_index, shape.packets);
      ReleaseWriteIndex(slab_index, uint32_t(shape.packets));
    }
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Dispatch g drives destination group (g / size_slices) over slice (g % size_slices).
  struct Slice {
    uint32_t first_dst;
    uint32_t dst_count;
    size_t offset;
    size_t bytes;
  };
  const auto slice_at = [&](uint64_t g) {
    Slice s;
    s.first_dst = uint32_t(g / shape.size_slices) * kMaxBroadcastDstPerDispatch;
    s.dst_count = std::min(kMaxBroadcastDstPerDispatch, num_destinations - s.first_dst);
    s.offset = size_t(g % shape.size_slices) * kMaxBroadcastBytesPerDispatch;
    s.bytes = std::min(kMaxBroadcastBytesPerDispatch, size - s.offset);
    return s;
  };

  uint64_t dispatched = 0;
  uint64_t trailer_barrier_index = UINT64_MAX;

  // Writes barriers_now dependency barriers, dispatches_now dispatches starting at dispatch
  // index first_dispatch and, if requested, the trailing barrier from write_index on, then
  // rings the doorbell.
  auto emit = [&](uint64_t write_index, uint32_t kernarg_first, uint32_t barriers_now,
                  uint64_t first_dispatch, uint32_t dispatches_now, bool trailer) {
    if (barriers_now != 0) SubmitDependentSignalBarriers(write_index, dep_signals);

    for (uint32_t d = 0; d < dispatches_now; ++d) {
      const Slice slice = slice_at(first_dispatch + d);

      // Split each destination over 2^log2_parts workgroups, up to the linear copy's
      // per-CU density and never below kMinBroadcastChunkBytes per part.
      const uint64_t saturating_workgroups =
          uint64_t(kBlitWorkgroupsPerCU) * uint64_t(std::max(num_cus_, 1));
      uint32_t log2_parts = 0;
      while ((uint64_t(slice.dst_count) << (log2_parts + 1)) <= saturating_workgroups &&
             (uint64_t(slice.bytes) >> (log2_parts + 1)) >= kMinBroadcastChunkBytes) {
        ++log2_parts;
      }
      const uint32_t total_workitems =
          kBlitWorkgroupSize * slice.dst_count * (1u << log2_parts);

      // The destination list travels in the slot of the kernarg ring that this
      // dispatch owns, so it stays alive exactly as long as the kernarg does
      // and needs no completion callback to reclaim it.
      uint32_t kernarg_index;
      KernelArgs* args = AsyncKernelArgAt(kernarg_first, d, kernarg_index);
      static_assert(size_t(kMaxBroadcastDstPerDispatch) * sizeof(uint64_t) <=
                        kKernargPayloadBytesPerSlot,
                    "a broadcast destination list must fit one payload slot");
      uint64_t* dst_list_gpu = static_cast<uint64_t*>(KernargPayload(payload_ring, kernarg_index));

      // Each address is advanced to this slice's byte range, which is what
      // lets the shader keep describing a slice with a 32-bit copy_size.
      for (uint32_t i = 0; i < slice.dst_count; ++i) {
        dst_list_gpu[i] = reinterpret_cast<uint64_t>(dst_list[slice.first_dst + i]) + slice.offset;
      }

      args->broadcast.src_addr = reinterpret_cast<uint64_t>(src) + slice.offset;
      args->broadcast.dst_list_addr = reinterpret_cast<uint64_t>(dst_list_gpu);
      args->broadcast.num_destinations = slice.dst_count;
      args->broadcast.copy_size = static_cast<uint32_t>(slice.bytes);
      args->broadcast.log2_parts = log2_parts;

      PopulateQueue(write_index + barriers_now + d,
                    uintptr_t(kernels_[KernelType::BroadcastCopy].code_buf_), args,
                    total_workitems, dispatch_signal);
    }

    const uint32_t total_num_packet = barriers_now + dispatches_now + (trailer ? 1 : 0);
    if (trailer) {
      trailer_barrier_index = write_index + barriers_now + dispatches_now;
      SubmitDependentSignalBarriers(trailer_barrier_index, counter_dep,
                                    core::Signal::Convert(&out_signal));
    }
    ReleaseWriteIndex(write_index, total_num_packet);
  };

  if (taken == BlitQueueBudget::TakeResult::kTaken) {
    // The batch call reserved this op's packets as one contiguous range.
    emit(slab_index, slab_kernarg, shape.barriers, 0, uint32_t(shape.dispatches), shape.counter);
  } else if (!dep_signals.empty()) {
    // ShapeBroadcastCopy bounded a gated op to one reservation.
    uint64_t write_index;
    KernargClaim claim;
    {
      std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
      write_index = AcquireWriteIndexUnreserved(uint32_t(shape.packets), &lock,
                                                uint32_t(shape.dispatches), &claim);
      RecordBlitHistory(shape.bytes, write_index + claim.markers + shape.packets - 1);
    }
    PublishKernargClaimMarkers(claim, &write_index);
    emit(write_index, claim.first, shape.barriers, 0, uint32_t(shape.dispatches), shape.counter);
  } else {
    while (dispatched < shape.dispatches) {
      const uint64_t remaining = shape.dispatches - dispatched;
      // Keep one slot free in every reservation for the trailing barrier.
      const uint32_t dispatch_cap = MaxDispatchesPerReservation(shape.counter ? 1u : 0u);
      const uint32_t dispatches_now = uint32_t(std::min<uint64_t>(remaining, dispatch_cap));
      const bool trailer = shape.counter && dispatches_now == remaining;
      const uint32_t total_num_packet = dispatches_now + (trailer ? 1u : 0u);

      uint64_t write_index;
      KernargClaim claim;
      {
        std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
        write_index = AcquireWriteIndexUnreserved(total_num_packet, &lock, dispatches_now, &claim);
        // Attribute the bytes to the first reservation only; later ones extend the packet range
        // those same bytes are pending behind.
        RecordBlitHistory(dispatched == 0 ? shape.bytes : 0,
                          write_index + claim.markers + total_num_packet - 1);
      }
      PublishKernargClaimMarkers(claim, &write_index);
      emit(write_index, claim.first, 0, dispatched, dispatches_now, trailer);
      dispatched += dispatches_now;
    }
  }

  assert(shape.counter == (trailer_barrier_index != UINT64_MAX) &&
         "a counter-completed submission must queue exactly one trailing barrier");

  if (counter_signal != nullptr) SetInternalCounterBarrier(counter_signal, trailer_barrier_index);

  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::PlanLinearCopyCommand(size_t num_dep_signals, size_t size) {
  if (core::Runtime::runtime_singleton_->flag().enable_dtif_fast_copy() && num_dep_signals == 0)
    return HSA_STATUS_SUCCESS;
  const uint64_t packets = (uint64_t(num_dep_signals) + 4) / 5 + 1;
  if (packets + kMaxKernargMarkersPerClaim > UINT32_MAX ||
      !ReservationFits(uint32_t(packets + kMaxKernargMarkersPerClaim)))
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  BlitQueueBudget* budget = BlitQueueBudget::Current();
  if (budget == nullptr) return HSA_STATUS_SUCCESS;
  return budget->Plan(this, packets, 1, size, num_dep_signals != 0);
}

hsa_status_t BlitKernel::PlanSwapCopyCommand(uint32_t num_entries, void* const* addr_a_list,
                                             void* const* addr_b_list, const size_t* size_list,
                                             size_t num_dep_signals,
                                             const core::Signal& out_signal) {
  SwapShape shape;
  hsa_status_t err = ShapeSwapCopy(num_entries, addr_a_list, addr_b_list, size_list,
                                   num_dep_signals, out_signal, &shape);
  if (err != HSA_STATUS_SUCCESS) return err;
  BlitQueueBudget* budget = BlitQueueBudget::Current();
  if (budget == nullptr) return HSA_STATUS_SUCCESS;
  return budget->Plan(this, shape.packets, uint32_t(shape.dispatches), shape.bytes,
                      num_dep_signals != 0);
}

hsa_status_t BlitKernel::PlanBroadcastCopyCommand(const void* src, void* const* dst_list,
                                                  uint32_t num_destinations, size_t size,
                                                  size_t num_dep_signals) {
  BroadcastShape shape;
  hsa_status_t err =
      ShapeBroadcastCopy(src, dst_list, num_destinations, size, num_dep_signals, &shape);
  if (err != HSA_STATUS_SUCCESS) return err;
  // Allocated before Reserve, so the submit cannot fail on it after earlier ops are written.
  void* payload_ring = NULL;
  err = EnsureKernargPayloadRing(payload_ring);
  if (err != HSA_STATUS_SUCCESS) return err;
  BlitQueueBudget* budget = BlitQueueBudget::Current();
  if (budget == nullptr) return HSA_STATUS_SUCCESS;
  return budget->Plan(this, shape.packets, uint32_t(shape.dispatches), shape.bytes,
                      num_dep_signals != 0);
}

bool BlitKernel::ShapeLinearCopyList(uint32_t num_entries, const size_t* size_list,
                                     size_t num_dep_signals, LinearListShape* shape) const {
  if (num_entries == 0 || num_dep_signals > uint64_t(UINT32_MAX) * 5) return false;
  shape->dispatches = num_entries;
  shape->barriers = uint32_t((num_dep_signals + 4) / 5);
  // Multi-dispatch: complete into a private counter and let a trailing GPU barrier decrement
  // out_signal, as ShapeBroadcastCopy does.
  shape->counter = num_entries > 1;
  shape->packets = shape->barriers + shape->dispatches + (shape->counter ? 1 : 0);
  shape->bytes = 0;
  for (uint32_t i = 0; size_list != nullptr && i < num_entries; ++i)
    shape->bytes = size_list[i] > UINT64_MAX - shape->bytes ? UINT64_MAX
                                                             : shape->bytes + size_list[i];
  // One reservation, capped at half the ring once it needs more than one dispatch.
  if (shape->dispatches > 1 && shape->packets > MaxReservationPackets()) return false;
  return shape->packets + kMaxKernargMarkersPerClaim <= UINT32_MAX &&
      ReservationFits(uint32_t(shape->packets + kMaxKernargMarkersPerClaim));
}

bool BlitKernel::LinearCopyListsFit(const uint32_t* num_entries, uint32_t count,
                                    size_t num_dep_signals) const {
  // Same limits BlitQueueBudget::Reserve() applies to ops sharing this queue.
  uint64_t packets = 0;
  for (uint32_t i = 0; i < count; ++i) {
    LinearListShape shape;
    if (!ShapeLinearCopyList(num_entries[i], nullptr, num_dep_signals, &shape)) return false;
    packets += shape.packets;
  }
  if (count > 1 && packets > MaxReservationPackets()) return false;
  return packets + kMaxKernargMarkersPerClaim <= UINT32_MAX &&
      ReservationFits(uint32_t(packets + kMaxKernargMarkersPerClaim));
}

hsa_status_t BlitKernel::PlanLinearCopyListCommand(uint32_t num_entries, const size_t* size_list,
                                                   size_t num_dep_signals) {
  LinearListShape shape;
  if (!ShapeLinearCopyList(num_entries, size_list, num_dep_signals, &shape))
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  BlitQueueBudget* budget = BlitQueueBudget::Current();
  if (budget == nullptr) return HSA_STATUS_SUCCESS;
  return budget->Plan(this, shape.packets, uint32_t(shape.dispatches), shape.bytes,
                      num_dep_signals != 0);
}

hsa_status_t BlitKernel::SubmitLinearCopyListCommand(uint32_t num_entries, void* const* dst_list,
                                                     const void* const* src_list,
                                                     const size_t* size_list,
                                                     std::vector<core::Signal*>& dep_signals,
                                                     core::Signal& out_signal) {
  LinearListShape shape;
  if (!ShapeLinearCopyList(num_entries, size_list, dep_signals.size(), &shape))
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  // Only a dispatch completing out_signal directly reports its timestamps.
  out_signal.async_copy_agent(!shape.counter && agent_->profiling_enabled()
                                  ? core::Agent::Convert(agent_->public_handle())
                                  : nullptr);

  // Built before any packet, so a failure never leaves a written but unpublished reservation.
  core::unique_signal_ptr counter;
  hsa_signal_t dispatch_signal = core::Signal::Convert(&out_signal);
  std::vector<core::Signal*> counter_dep;
  if (shape.counter) {
    ReclaimRetiredInternalCounters();
    counter.reset(MakeInternalDispatchCounter(shape.dispatches));
    if (counter == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    try {
      counter_dep.push_back(counter.get());
    } catch (const std::bad_alloc&) {
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
    dispatch_signal = core::Signal::Convert(counter.get());
  }
  core::Signal* const counter_signal = counter.get();

  uint64_t write_index;
  uint32_t kernarg_first;
  const BlitQueueBudget::TakeResult taken = BlitQueueBudget::TakeFrom(
      this, shape.packets, uint32_t(shape.dispatches), &write_index, &kernarg_first);
  if (taken == BlitQueueBudget::TakeResult::kMismatch) return HSA_STATUS_ERROR;
  if (shape.counter && !RegisterInternalDispatchCounter(counter)) {
    // Taken slots are this submission's to fill; no-ops keep the queue moving.
    if (taken == BlitQueueBudget::TakeResult::kTaken) {
      WriteNoOpBarriers(write_index, shape.packets);
      ReleaseWriteIndex(write_index, uint32_t(shape.packets));
    }
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  if (taken == BlitQueueBudget::TakeResult::kUnreserved) {
    KernargClaim claim;
    {
      std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
      write_index = AcquireWriteIndexUnreserved(uint32_t(shape.packets), &lock,
                                                uint32_t(shape.dispatches), &claim);
      RecordBlitHistory(shape.bytes, write_index + claim.markers + shape.packets - 1);
    }
    PublishKernargClaimMarkers(claim, &write_index);
    kernarg_first = claim.first;
  }

  // Every entry sits behind the dependency barriers, which the CP processes in order.
  SubmitDependentSignalBarriers(write_index, dep_signals);
  for (uint32_t d = 0; d < num_entries; ++d) {
    uint32_t kernarg_index;
    KernelArgs* args = AsyncKernelArgAt(kernarg_first, d, kernarg_index);
    PopulateLinearCopyDispatch(write_index + shape.barriers + d, args, dst_list[d], src_list[d],
                               size_list[d], dispatch_signal);
  }
  uint64_t trailer_barrier_index = UINT64_MAX;
  if (shape.counter) {
    trailer_barrier_index = write_index + shape.barriers + shape.dispatches;
    SubmitDependentSignalBarriers(trailer_barrier_index, counter_dep,
                                  core::Signal::Convert(&out_signal));
  }
  ReleaseWriteIndex(write_index, uint32_t(shape.packets));

  if (counter_signal != nullptr) SetInternalCounterBarrier(counter_signal, trailer_barrier_index);

  return HSA_STATUS_SUCCESS;
}

hsa_status_t BlitKernel::PlanCompletionBarrier() {
  BlitQueueBudget* budget = BlitQueueBudget::Current();
  if (budget == nullptr) return HSA_STATUS_SUCCESS;
  // Only caller: the SDMA-disabled LINEAR fallback, which submits outside any reservation.
  // Mark the queue so Reserve() refuses to mix it with a gated op on the same queue.
  return budget->Plan(this, 1, 0, 0, false, true);
}

hsa_status_t BlitKernel::SubmitSwapCopyCommand(uint32_t num_entries, void* const* addr_a_list,
                                               void* const* addr_b_list, const size_t* size_list,
                                               std::vector<core::Signal*>& dep_signals,
                                               core::Signal& out_signal) {
  SwapShape shape;
  hsa_status_t err = ShapeSwapCopy(num_entries, addr_a_list, addr_b_list, size_list,
                                   dep_signals.size(), out_signal, &shape);
  if (err != HSA_STATUS_SUCCESS) return err;

  if (shape.dispatches == 0) return SubmitEmptyCopyCommand(dep_signals, out_signal);

  // Only a dispatch completing out_signal directly reports its timestamps, so profiling is
  // claimed for that shape alone; always set explicitly so a reused signal reports no stale agent.
  out_signal.async_copy_agent(!shape.counter && agent_->profiling_enabled()
                                  ? core::Agent::Convert(agent_->public_handle())
                                  : nullptr);

  // Dispatches complete into a private counter and a trailing GPU barrier decrements out_signal:
  // a host write is not atomic against a concurrent GPU decrement of a device-pool signal, and a
  // device-memory out_signal must not be released ahead of this GPU's data. See ShapeSwapCopy.
  core::unique_signal_ptr counter;
  hsa_signal_t dispatch_signal = core::Signal::Convert(&out_signal);
  // Built before any packet, so a failure never leaves a written but unpublished reservation.
  std::vector<core::Signal*> counter_dep;
  if (shape.counter) {
    ReclaimRetiredInternalCounters();
    counter.reset(MakeInternalDispatchCounter(shape.dispatches));
    if (counter == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    try {
      counter_dep.push_back(counter.get());
    } catch (const std::bad_alloc&) {
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
    dispatch_signal = core::Signal::Convert(counter.get());
  }
  core::Signal* const counter_signal = counter.get();

  uint64_t slab_index;
  uint32_t slab_kernarg;
  const BlitQueueBudget::TakeResult taken = BlitQueueBudget::TakeFrom(
      this, shape.packets, uint32_t(shape.dispatches), &slab_index, &slab_kernarg);
  if (taken == BlitQueueBudget::TakeResult::kMismatch) return HSA_STATUS_ERROR;
  if (shape.counter && !RegisterInternalDispatchCounter(counter)) {
    // Taken slots are this submission's to fill; no-ops keep the queue moving.
    if (taken == BlitQueueBudget::TakeResult::kTaken) {
      WriteNoOpBarriers(slab_index, shape.packets);
      ReleaseWriteIndex(slab_index, uint32_t(shape.packets));
    }
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Walk the entries as a flat stream of chunks. entry / offset carry the position across
  // reservations.
  uint32_t entry = 0;
  size_t offset = 0;
  uint64_t trailer_barrier_index = UINT64_MAX;

  // Writes barriers_now dependency barriers, dispatches_now dispatches and, if requested, the
  // trailing barrier from write_index on, then rings the doorbell.
  auto emit = [&](uint64_t write_index, uint32_t kernarg_first, uint32_t barriers_now,
                  uint32_t dispatches_now, bool trailer) {
    if (barriers_now != 0) SubmitDependentSignalBarriers(write_index, dep_signals);

    for (uint32_t d = 0; d < dispatches_now; ++d) {
      // Skip entries that are empty or already fully dispatched. The bound is redundant with the
      // dispatch count, but keeps a miscount from walking off the caller's arrays.
      while (entry < num_entries && offset >= size_list[entry]) {
        ++entry;
        offset = 0;
      }

      size_t chunk = 0;
      uint32_t chunk_entry = num_entries - 1;
      if (entry < num_entries) {
        chunk_entry = entry;
        chunk = std::min(size_list[entry] - offset, kMaxSwapBytesPerDispatch);
      } else {
        // Unreachable; emit an empty dispatch rather than an INVALID packet, which would stall
        // the queue.
        assert(false && "swap dispatch count disagrees with the entry sizes");
        offset = 0;
      }

      // Grid is the sum of the vectorized and trailing-byte phases, which use disjoint thread
      // ranges.
      const uint32_t bytes_per_thread = kSwapBytesPerWorkitem;
      const uint32_t sz = static_cast<uint32_t>(chunk);
      const uint32_t total_workitems = (sz / bytes_per_thread) + (sz % bytes_per_thread);

      uint32_t kernarg_index;
      KernelArgs* args = AsyncKernelArgAt(kernarg_first, d, kernarg_index);
      args->swap.addr_a = reinterpret_cast<uint64_t>(addr_a_list[chunk_entry]) + offset;
      args->swap.addr_b = reinterpret_cast<uint64_t>(addr_b_list[chunk_entry]) + offset;
      args->swap.swap_size = sz;

      PopulateQueue(write_index + barriers_now + d,
                    uintptr_t(kernels_[KernelType::SwapCopy].code_buf_), args, total_workitems,
                    dispatch_signal);

      offset += chunk;
    }

    const uint32_t total_num_packet = barriers_now + dispatches_now + (trailer ? 1 : 0);
    if (trailer) {
      trailer_barrier_index = write_index + barriers_now + dispatches_now;
      SubmitDependentSignalBarriers(trailer_barrier_index, counter_dep,
                                    core::Signal::Convert(&out_signal));
    }
    ReleaseWriteIndex(write_index, total_num_packet);
  };

  if (taken == BlitQueueBudget::TakeResult::kTaken) {
    // The batch call reserved this op's packets as one contiguous range.
    emit(slab_index, slab_kernarg, shape.barriers, uint32_t(shape.dispatches), shape.counter);
  } else if (!dep_signals.empty()) {
    // ShapeSwapCopy bounded a gated op to one reservation.
    uint64_t write_index;
    KernargClaim claim;
    {
      std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
      write_index = AcquireWriteIndexUnreserved(uint32_t(shape.packets), &lock,
                                                uint32_t(shape.dispatches), &claim);
      RecordBlitHistory(shape.bytes, write_index + claim.markers + shape.packets - 1);
    }
    PublishKernargClaimMarkers(claim, &write_index);
    emit(write_index, claim.first, shape.barriers, uint32_t(shape.dispatches), shape.counter);
  } else {
    uint64_t remaining = shape.dispatches;
    bool first_reservation = true;
    while (remaining != 0) {
      // Keep one slot free in every reservation for the trailing barrier.
      const uint32_t dispatch_cap = MaxDispatchesPerReservation(shape.counter ? 1u : 0u);
      const uint32_t dispatches_now = uint32_t(std::min<uint64_t>(remaining, dispatch_cap));
      const bool trailer = shape.counter && dispatches_now == remaining;
      const uint32_t total_num_packet = dispatches_now + (trailer ? 1u : 0u);

      uint64_t write_index;
      KernargClaim claim;
      {
        std::unique_lock<std::mutex> lock(reservation_lock_, std::defer_lock);
        write_index = AcquireWriteIndexUnreserved(total_num_packet, &lock, dispatches_now, &claim);
        // Attribute the bytes to the first reservation only; later ones extend the packet range
        // those same bytes are pending behind.
        RecordBlitHistory(first_reservation ? shape.bytes : 0,
                          write_index + claim.markers + total_num_packet - 1);
        first_reservation = false;
      }
      PublishKernargClaimMarkers(claim, &write_index);
      emit(write_index, claim.first, 0, dispatches_now, trailer);
      remaining -= dispatches_now;
    }
  }

  assert(shape.counter == (trailer_barrier_index != UINT64_MAX) &&
         "a counter-completed submission must queue exactly one trailing barrier");

  if (counter_signal != nullptr) SetInternalCounterBarrier(counter_signal, trailer_barrier_index);

  return HSA_STATUS_SUCCESS;
}

}  // namespace amd
}  // namespace rocr
