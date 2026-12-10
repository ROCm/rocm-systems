/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "top.hpp"
#include "os/os.hpp"
#include "device/device.hpp"
#include "rocsettings.hpp"
#include "device/rocm/rocglinterop.hpp"

#include <algorithm>
#include <limits>
#include <mutex>

namespace amd::roc {

// ================================================================================================
Settings::Settings() {
  // Initialize the HSA device default settings

  // Set this to true when we drop the flag
  doublePrecision_ = ::CL_KHR_FP64;

  enableLocalMemory_ = HSA_LOCAL_MEMORY_ENABLE;

  maxWorkGroupSize_ = 1024;
  preferredWorkGroupSize_ = 256;

  kernargPoolSize_ = HSA_KERNARG_POOL_SIZE;

  // Determine if user is requesting Non-Coherent mode
  // for system memory. By default system memory is
  // operates or is programmed to be in Coherent mode.
  // Users can turn it off for hardware that does not
  // support this feature naturally
  char* nonCoherentMode = getenv("OPENCL_USE_NC_MEMORY_POLICY");
  enableNCMode_ = (nonCoherentMode) ? true : false;

  // Disable image DMA by default (ROCM runtime doesn't support it)
  imageDMA_ = false;

  stagedXferSize_ = flagIsDefault(GPU_STAGING_BUFFER_SIZE) ? 1 * Mi : GPU_STAGING_BUFFER_SIZE * Mi;

  // Initialize transfer buffer size to 1MB by default
  xferBufSize_ = 1024 * Ki;

  pinnedXferSize_ = GPU_PINNED_XFER_SIZE * Mi;
  pinnedMinXferSize_ =
      flagIsDefault(GPU_PINNED_MIN_XFER_SIZE) ? 64 * Ki : GPU_PINNED_MIN_XFER_SIZE * Mi;

  sdmaCopyThreshold_ = GPU_FORCE_BLIT_COPY_SIZE * Ki;

  // Don't support Denormals for single precision by default
  singleFpDenorm_ = false;

  apuSystem_ = false;

  // Device enqueuing settings
  numDeviceEvents_ = 1024;
  numWaitEvents_ = 8;

  lcWavefrontSize64_ = true;
  imageBufferWar_ = false;

  // GPU_FORCE_BLIT_COPY_SIZE=0 set explicitly forces SDMA for every copy class. Otherwise the flag is the
  // host/staging cutoff and raises the P2P/IPC cutoff above its built-in size. OpenCL assigns 0 when the
  // flag is unset, which is not a request to force SDMA.
  constexpr size_t kP2pBlitSize = 1024 * Ki;  // built-in P2P/IPC shader cutoff
  const bool forceSdma = !flagIsDefault(GPU_FORCE_BLIT_COPY_SIZE) && GPU_FORCE_BLIT_COPY_SIZE == 0;
  sdma_p2p_threshold_ = forceSdma ? 0 : std::max(kP2pBlitSize, sdmaCopyThreshold_);

  if (!flagIsDefault(ROC_P2P_SDMA_SIZE)) {
    static std::once_flag warned;
    std::call_once(warned, [] {
      LogWarning(
          "ROC_P2P_SDMA_SIZE is deprecated and ignored; use GPU_FORCE_BLIT_COPY_SIZE (0 forces SDMA "
          "for every copy class)");
    });
  }
  hmmFlags_ = (!flagIsDefault(ROC_HMM_FLAGS)) ? ROC_HMM_FLAGS : 0;

  rocr_backend_ = true;

  cpu_wait_for_signal_ = ROC_CPU_WAIT_FOR_SIGNAL;
  system_scope_signal_ = ROC_SYSTEM_SCOPE_SIGNAL;

  // Use coarse grain system memory for kernel arguments by default (to keep GPU cache)
  fgs_kernel_arg_ = false;
  barrier_value_packet_ = false;
  split_end_marker_ = false;
  ext_dispatch_packet_ = false;
  kernel_arg_impl_ = KernelArgImpl::HostKernelArgs;
  aql_device_ring_buf_ = false;
  gwsInitSupported_ = true;
  limit_blit_wg_ = 16;

  dynamic_queues_ = amd::IS_HIP ? DEBUG_HIP_DYNAMIC_QUEUES : 0;
  // note: OCL user events don't allow CPU blocking calls in DD mode
  blocking_blit_ = amd::IS_HIP;

  max_hw_queues_ = GPU_MAX_HW_QUEUES;
  aql_barrier_opt_ = amd::IS_HIP && DEBUG_CLR_AQL_BARRIER_OPT;

  queue_pipe_dist_ = false;
}

// ================================================================================================
bool Settings::create(bool fullProfile, const amd::Isa& isa, bool enableXNACK, bool coop_groups,
                      bool pcieStoresNeedFlush, bool isAPU) {
  uint32_t gfxipMajor = isa.versionMajor();
  uint32_t gfxipMinor = isa.versionMinor();
  uint32_t gfxStepping = isa.versionStepping();

  customHostAllocator_ = false;

  // gfx942 pins only above 1 MiB; pinning below that causes performance drops (ROCM-27725).
  // gfx1151 does not pin at any size, using the memcpy path is faster (ROCM-28901).
  // Other APUs keep the default threshold.
  if (isAPU && flagIsDefault(GPU_PINNED_MIN_XFER_SIZE)) {
    constexpr size_t kNeverPinXferSize = std::numeric_limits<size_t>::max();
    const bool isGfx1151 = (gfxipMajor == 11 && gfxipMinor == 5 && gfxStepping == 1);
    const bool isGfx942 = (gfxipMajor == 9 && gfxipMinor == 4 && gfxStepping == 2);
    if (isGfx1151) {
      pinnedMinXferSize_ = kNeverPinXferSize;
    } else if (isGfx942) {
      pinnedMinXferSize_ = 1 * Mi;
    }
  }

  if (fullProfile) {
    pinnedXferSize_ = 0;
    stagedXferSize_ = 0;
    xferBufSize_ = 0;
    apuSystem_ = true;
  } else {
    pinnedXferSize_ = std::max(pinnedXferSize_, pinnedMinXferSize_);
  }
  enableXNACK_ = enableXNACK;

  // Enable extensions
  enableExtension(ClKhrByteAddressableStore);
  enableExtension(ClKhrGlobalInt32BaseAtomics);
  enableExtension(ClKhrGlobalInt32ExtendedAtomics);
  enableExtension(ClKhrLocalInt32BaseAtomics);
  enableExtension(ClKhrLocalInt32ExtendedAtomics);
  enableExtension(ClKhrInt64BaseAtomics);
  enableExtension(ClKhrInt64ExtendedAtomics);
  enableExtension(ClKhr3DImageWrites);
  enableExtension(ClAmdMediaOps);
  enableExtension(ClAmdMediaOps2);
  enableExtension(ClKhrImage2dFromBuffer);
  enableExtension(ClKhrGlSharing);

  // Enable platform extension
  enableExtension(ClAmdDeviceAttributeQuery);

  // Enable KHR double precision extension
  enableExtension(ClKhrFp64);
  enableExtension(ClKhrSubGroups);
  enableExtension(ClKhrDepthImages);
  enableExtension(ClAmdCopyBufferP2P);
  enableExtension(ClKhrFp16);
  supportDepthsRGB_ = true;

  enableExtension(ClAmdAssemblyProgram);
  // enable subnormals for gfx900 and later
  if (gfxipMajor >= 9) {
    singleFpDenorm_ = true;
    enableCoopGroups_ = GPU_ENABLE_COOP_GROUPS & coop_groups;
    enableCoopMultiDeviceGroups_ = GPU_ENABLE_COOP_GROUPS & coop_groups;
  }

  // gfx120x CP firmware rejects barrier-value packets as malformed
  if ((gfxipMajor == 9 && gfxipMinor == 0 && gfxStepping == 10) ||
      ((gfxipMajor == 9 && gfxipMinor >= 4 &&
        (gfxStepping == 0 || gfxStepping == 1 || gfxStepping == 2))) ||
      (gfxipMajor == 12 && gfxipMinor >= 5)) {
    barrier_value_packet_ = true;
    queue_pipe_dist_ = dynamic_queues_ >= 1;
  }
  // The split end marker resolves up to one wait on a barrier-value packet. On gfx12+ its second
  // signal-completing barrier on the launch queue costs more GPU time than the split saves the
  // other queues
  split_end_marker_ = barrier_value_packet_ && (gfxipMajor < 12);

  if ((gfxipMajor == 9 && gfxipMinor >= 4) ||
      (gfxipMajor == 12 && gfxipMinor >= 5)) {
    sdma_swap_supported_ = true;
    sdma_swap_alignment_ = (gfxipMajor == 12) ? 32 : 64;
    // Batch waits/signals are enabled on the same ASICs as swap.
    sdma_wait_signal_supported_ = true;
  }

  setKernelArgImpl(isa, pcieStoresNeedFlush);

  if (gfxipMajor >= 10) {
     enableWave32Mode_ = true;
     // Disable wgp mode for gfx1250 and later
     if (gfxipMajor == 12 && gfxipMinor >= 5) {
        enableWgpMode_ = false;
     } else {
        enableWgpMode_ = GPU_ENABLE_WGP_MODE;
     }
     if (gfxipMajor == 10 && gfxipMinor == 1) {
       // GFX10.1 HW doesn't support custom pitch. Enable double copy workaround
       // TODO: This should be updated when ROCr support custom pitch
       imageBufferWar_ = GPU_IMAGE_BUFFER_WAR;
     }
  }

  if (!flagIsDefault(GPU_ENABLE_WAVE32_MODE)) {
    enableWave32Mode_ = GPU_ENABLE_WAVE32_MODE;
  }

  lcWavefrontSize64_ = !enableWave32Mode_;

  if (gfxipMajor > 10 || (gfxipMajor == 9 && gfxipMinor >= 4)) {
    gwsInitSupported_ = false;
  }

  if (GPU_MIPMAP) {
    enableExtension(ClKhrMipMapImage);
    enableExtension(ClKhrMipMapImageWrites);
  }

  // The ext kernel dispatch packet carries one dependency in its dep_signal. gfx12.5 supports it
  // natively; for other devices it depends on the CP firmware, which ROCr reports once the device
  // has a queue, so Device::ResolveCpFirmwareCaps() replaces this ISA default before the device's
  // first VirtualGPU. The carveout stays gfx12.5's.
  const bool gfx125 = (gfxipMajor == 12 && gfxipMinor >= 5);
  ext_dispatch_packet_ = gfx125;
  if (gfx125) {
    groupMemCarveout_ = true;
  }

  // SDMA indirect copies dereference pointer slots before copying.
  if (gfxipMajor == 12 && gfxipMinor >= 5) {
    sdma_indirect_supported_ = true;
    sdma_indirect_max_size_ = 0x3fffffff;  // ROCr MaxSingleLinearCopySize
  }

  // Older SDMA polls compare one dword.
  sdma_poll64_supported_ = (gfxipMajor == 12 && gfxipMinor >= 5);

  sdma_asymmetric_swap_supported_ = false;

#if defined(_WIN32)
  if (gfxipMajor >= 11) {
    // Due to driver limitation, the D3D sharing extensions are only supported on
    // GFX11 or later.
    enableExtension(ClKhrD3d10Sharing);
    enableExtension(ClKhrD3d11Sharing);
    enableExtension(ClKhrD3d9Sharing);
    enableExtension(ClAmdPlanarYuv);
  }
#endif

  // Override current device settings
  override();

  return true;
}

// ================================================================================================
void Settings::override() {
  // Limit reported workgroup size
  if (GPU_MAX_WORKGROUP_SIZE != 0) {
    preferredWorkGroupSize_ = GPU_MAX_WORKGROUP_SIZE;
  }

  if (!flagIsDefault(GPU_XFER_BUFFER_SIZE)) {
    xferBufSize_ = GPU_XFER_BUFFER_SIZE * Ki;
  }

  if (!flagIsDefault(AMD_GPU_FORCE_SINGLE_FP_DENORM)) {
    switch (AMD_GPU_FORCE_SINGLE_FP_DENORM) {
      case 0:
        singleFpDenorm_ = false;
        break;
      case 1:
        singleFpDenorm_ = true;
        break;
      default:
        break;
    }
  }
  if (!flagIsDefault(GPU_ENABLE_COOP_GROUPS)) {
    enableCoopGroups_ = GPU_ENABLE_COOP_GROUPS;
    enableCoopMultiDeviceGroups_ = GPU_ENABLE_COOP_GROUPS;
  }

  if (!flagIsDefault(ROC_USE_FGS_KERNARG)) {
    fgs_kernel_arg_ = ROC_USE_FGS_KERNARG;
  }

  if (!flagIsDefault(DEBUG_CLR_BLIT_KERNARG_OPT)) {
    kernel_arg_opt_ = DEBUG_CLR_BLIT_KERNARG_OPT;
  }
}

// ================================================================================================
void Settings::setKernelArgImpl(const amd::Isa& isa, bool pcieStoresNeedFlush) {
  const uint32_t gfxipMajor = isa.versionMajor();
  const uint32_t gfxipMinor = isa.versionMinor();
  const uint32_t gfxStepping = isa.versionStepping();

  const bool isGfx94x = gfxipMajor == 9 && gfxipMinor >= 4 &&
                        (gfxStepping == 0 || gfxStepping == 1 || gfxStepping == 2);
  const bool isGfx90a = (gfxipMajor == 9 && gfxipMinor == 0 && gfxStepping == 10);
  // gfx12+ includes Navi4x (gfx120x) as well as gfx125x
  const bool isGfx12Plus = gfxipMajor >= 12;

  auto kernelArgImpl = KernelArgImpl::HostKernelArgs;

  if (!pcieStoresNeedFlush) {
    // Host stores reach device memory over coherent xGMI, so they need none of the manual
    // memory ordering workarounds that PCIe does
    kernelArgImpl = KernelArgImpl::DeviceKernelArgs;
  } else if (isGfx94x || isGfx90a || isGfx12Plus) {
    // Implement the kernel argument readback workaround
    // (write all args -> sfence -> write last byte -> mfence -> read last byte)
    kernelArgImpl = KernelArgImpl::DeviceKernelArgsReadback;
  }

  // Enable device kernel args by default on gfx94x and gfx12+. Device-memory AQL
  // ring buffers are controlled separately via DEBUG_CLR_AQL_DEV_QUEUE below.
  if (isGfx94x || isGfx12Plus) {
    kernel_arg_impl_ = kernelArgImpl;
    kernel_arg_opt_ = true;
    aql_device_ring_buf_ = DEBUG_CLR_AQL_DEV_QUEUE > 0;
  }

  if (!flagIsDefault(HIP_FORCE_DEV_KERNARG)) {
    kernel_arg_impl_ = kernelArgImpl & (HIP_FORCE_DEV_KERNARG ? 0xF : 0x0);
  }
}
}  // namespace amd::roc
