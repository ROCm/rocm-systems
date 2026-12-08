/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>
#include <hip/texture_types.h>
#include "hip_platform.hpp"
#include "hip_internal.hpp"
#include "platform/command.hpp"
#include "platform/program.hpp"
#include "platform/runtime.hpp"
#include "utils/flags.hpp"

#include <unordered_map>
#include <mutex>
#include <limits>
#include <cmath>

namespace hip_impl {
// ================================================================================================
hipError_t ihipOccupancyMaxActiveBlocksPerMultiprocessor(
    int* maxBlocksPerCU, int* numBlocksPerGrid, int* bestBlockSize, const amd::Device& device,
    hipFunction_t func, int inputBlockSize, size_t dynamicSMemSize, bool bCalcPotentialBlkSz) {
  const auto* kernel = hip::asKernel(func);

  const auto* wrkGrpInfo = kernel->getDeviceKernel(device)->workGroupInfo();
  const int maxWorkGroupSize = static_cast<int>(device.info().maxWorkGroupSize_);

  if (!bCalcPotentialBlkSz) {
    if (inputBlockSize <= 0) {
      return hipErrorInvalidValue;
    }
    *bestBlockSize = 0;
    if (inputBlockSize > maxWorkGroupSize) {
      *maxBlocksPerCU = 0;
      *numBlocksPerGrid = 0;
      return hipSuccess;
    }
  } else if (inputBlockSize > maxWorkGroupSize || inputBlockSize <= 0) {
    inputBlockSize = maxWorkGroupSize;
  }

  // Find wave occupancy per CU => simd_per_cu * GPR usage
  // Limited by SPI 32 per CU, hence 8 per SIMD
  const size_t MaxWavesPerSimd = (device.isa().versionMajor() <= 9) ? 8 : 16;
  const size_t wavefrontSize = wrkGrpInfo->wavefrontSize_;
  const bool adjust_for_wave64 = device.isa().versionMajor() >= 10 && wavefrontSize == 64;
  const uint32_t VgprGranularity = adjust_for_wave64
      ? device.info().vgprAllocGranularity_ >> 1
      : device.info().vgprAllocGranularity_;
  const size_t maxVGPRs = adjust_for_wave64
      ? device.info().vgprsPerSimd_ >> 1
      : device.info().vgprsPerSimd_;

  const size_t VgprWaves = wrkGrpInfo->usedVGPRs_ > 0
      ? maxVGPRs / amd::roundUp<size_t>(wrkGrpInfo->usedVGPRs_, VgprGranularity)
      : MaxWavesPerSimd;

  if (VgprWaves == 0) {
    // This should not happen ideally, but in case the value is
    // incorrect, it can lead to a crash. By returning error, API can exit gracefully.
    return hipErrorUnknown;
  }

  // A wave costs its granule-rounded SGPRs plus the trap handler's reserve;
  // omitting the reserve over-reports SGPR-bound kernels by a wave per SIMD.
  // Mirrors LLVM AMDGPUUtils::getOccupancyWithNumSGPRs().
  constexpr size_t DefaultSgprAllocGranule = 16;
  const size_t sgprAllocGranule = device.info().sgprAllocGranularity_ != 0
      ? device.info().sgprAllocGranularity_
      : DefaultSgprAllocGranule;

  const size_t sgprsPerWave =
      amd::roundUp<size_t>(wrkGrpInfo->usedSGPRs_, sgprAllocGranule) +
      device.info().sgprTrapHandlerReserve_;
  const size_t GprWaves = wrkGrpInfo->usedSGPRs_ > 0
      ? std::min(VgprWaves, device.info().sgprsPerSimd_ / sgprsPerWave)
      : VgprWaves;

  if (GprWaves == 0) {
    // As above: a bad SGPR count would zero alu_limited_threads, and hence
    // bestBlockSize, giving a divide by zero when bestBlocksPerCU is computed.
    return hipErrorUnknown;
  }

  // The table contains SIMD per CU, not per WGP, so when WGP mode is set
  // on kernel metadata, multiply the number of SIMDs by 2, to account for
  // 2CUs in 1 WGP.
  const uint32_t simdPerCU = wrkGrpInfo->isWGPMode_
      ? device.isa().simdPerCU() * 2
      : device.isa().simdPerCU();

  const size_t alu_occupancy = simdPerCU * std::min(MaxWavesPerSimd, GprWaves);
  const int alu_limited_threads = static_cast<int>(alu_occupancy * wavefrontSize);

  // The LDS limit must be expressed in the same unit as the ALU limit computed
  // above. In WGP mode a workgroup allocates out of the LDS pool of the whole
  // WGP (2 CUs), so the per-CU pool has to be doubled to match. Kernels
  // compiled with -mcumode report isWGPMode_ == false and keep the per-CU pool.
  const uint64_t lds_pool_size = static_cast<uint64_t>(device.info().localMemSizePerCU_) *
      (wrkGrpInfo->isWGPMode_ ? 2 : 1);

  // HW allocates LDS in fixed size alignment, so a workgroup is accounted for
  // the aligned size rather than for the exact number of bytes requested.
  const size_t lds_granularity = device.isa().ldsAlignment();
  const size_t requested_lds = wrkGrpInfo->usedLDSSize_ + dynamicSMemSize;
  const size_t total_used_lds = lds_granularity != 0
      ? ((requested_lds + lds_granularity - 1) / lds_granularity) * lds_granularity
      : requested_lds;

  const int lds_occupancy_wgs = total_used_lds != 0
      ? static_cast<int>(lds_pool_size / total_used_lds) : INT_MAX;
  // Calculate how many blocks of inputBlockSize we can fit per CU
  // Need to align with hardware wavefront size. If they want 65 threads, but
  // waves are 64, then we need 128 threads per block.
  // So this calculates how many blocks we can fit.
  const int aligned_input_size = amd::alignUp(inputBlockSize, wrkGrpInfo->wavefrontSize_);
  *maxBlocksPerCU = alu_limited_threads / aligned_input_size;
  // Cap by physical wavefront-slot limit.  Compute per physical CU first
  // (using the base simdPerCU, not the WGP-doubled value) to avoid the
  // rounding error where floor(2N/W) > 2*floor(N/W).  Then scale to the
  // kernel's scheduling unit (WGP or CU).
  const uint32_t waves_per_block = aligned_input_size / wrkGrpInfo->wavefrontSize_;
  const size_t phys_simds = device.isa().simdPerCU();  // per physical CU, not WGP-doubled
  const size_t phys_occ = phys_simds * std::min(MaxWavesPerSimd, GprWaves);
  int wave_slot_limit_per_cu = waves_per_block > 0
      ? static_cast<int>(phys_occ / waves_per_block) : INT_MAX;
  // Scale to WGP if the kernel uses WGP mode (2 physical CUs per scheduling unit)
  if (wrkGrpInfo->isWGPMode_) {
    wave_slot_limit_per_cu *= 2;
  }
  *maxBlocksPerCU = std::min(*maxBlocksPerCU, wave_slot_limit_per_cu);
  // Unless those blocks are further constrained by LDS size.
  *maxBlocksPerCU = std::min(*maxBlocksPerCU, lds_occupancy_wgs);

  // The count above is per scheduling unit of the kernel: a WGP for a WGP mode
  // kernel, a single CU for a kernel compiled with -mcumode.
  if (wrkGrpInfo->isWGPMode_ != device.settings().enableWgpMode_) {
    *maxBlocksPerCU = wrkGrpInfo->isWGPMode_
        ? (*maxBlocksPerCU / 2) : (*maxBlocksPerCU * 2);
  }

  // Return optimal block size: min of ALU limit and requested size
  *bestBlockSize = std::min(alu_limited_threads, aligned_input_size);
  // Calculate blocks per CU for full occupancy, capped by wavefront-slot and LDS limits.
  // Use waves derived from bestBlockSize (not aligned_input_size) so the cap
  // matches the block size that numBlocksPerGrid is computed for.
  int bestBlocksPerCU = alu_limited_threads / (*bestBlockSize);
  // Same physical-CU rounding as maxBlocksPerCU to keep occupancy consistent.
  const uint32_t best_waves =
      (*bestBlockSize + wrkGrpInfo->wavefrontSize_ - 1) / wrkGrpInfo->wavefrontSize_;
  if (best_waves > 0) {
    int best_wave_limit = static_cast<int>(phys_occ / best_waves);
    if (wrkGrpInfo->isWGPMode_) best_wave_limit *= 2;
    if (best_wave_limit > 0) {
      bestBlocksPerCU = std::min(bestBlocksPerCU, best_wave_limit);
    }
  }
  const uint32_t maxCUs = (wrkGrpInfo->isWGPMode_ != device.settings().enableWgpMode_)
      ? (wrkGrpInfo->isWGPMode_
          ? device.info().maxComputeUnits_ / 2
          : device.info().maxComputeUnits_ * 2)
      : device.info().maxComputeUnits_;
  *numBlocksPerGrid = maxCUs * std::min(bestBlocksPerCU, lds_occupancy_wgs);

  return hipSuccess;
}
}  // namespace hip_impl

namespace hip {
constexpr unsigned __hipFatMAGIC2 = 0x48495046;  // "HIPF"

// Static member definition
PlatformState* PlatformState::platform_ = nullptr;

struct __CudaFatBinaryWrapper {
  unsigned int magic;
  unsigned int version;
  void* binary;
  void* dummy1;
};

// Forward declarations
hipError_t ihipModuleLaunchKernel(hipFunction_t f, amd::LaunchParams& launch_params,
                                  hipStream_t hStream, void** kernelParams, void** extra,
                                  hipEvent_t startEvent, hipEvent_t stopEvent,
                                  uint32_t flags = 0, uint32_t params = 0,
                                  uint32_t gridId = 0, uint32_t numGrids = 0,
                                  uint64_t prevGridSum = 0, uint64_t allGridSum = 0,
                                  uint32_t firstDevice = 0,
                                  const amd::DynDataPrefetchConfig* dynDataPrefetchConfig = nullptr);

// ================================================================================================
void** __hipRegisterFatBinary(const void* data) {
  const __CudaFatBinaryWrapper* fbwrapper = reinterpret_cast<const __CudaFatBinaryWrapper*>(data);

  // Validate version early
  if (fbwrapper->version != 1) {
    LogPrintfError("Cannot Register fat binary. Invalid version: %u", fbwrapper->version);
    return nullptr;
  }

  bool success = false;
  hip::FatBinaryInfo** fat_binary_info = nullptr;

  // Check for HIPK magic (kpack'd binary with external device code)
  if (fbwrapper->magic == symbols::kHipkMagic) {
    // For HIPK binaries, fbwrapper->binary points to msgpack metadata
    // Route through AddKpackBinary which will error if ROCM_KPACK_ENABLED=OFF
    fat_binary_info = PlatformState::Instance().StatCO().AddKpackBinary(fbwrapper->binary, data, success);
  } else if (fbwrapper->magic == __hipFatMAGIC2) {
    // Normal HIPF path
    fat_binary_info = PlatformState::Instance().StatCO().AddFatBinary(fbwrapper->binary, success);
  } else {
    LogPrintfError("Cannot Register fat binary. Invalid FatMagic: 0x%x", fbwrapper->magic);
    return nullptr;
  }

  return success ? reinterpret_cast<void**>(fat_binary_info) : nullptr;
}

// ================================================================================================
void __hipRegisterFunction(void** modules, const void* hostFunction, char* deviceFunction,
                           const char* deviceName, unsigned int threadLimit, uint3* tid, uint3* bid,
                           dim3* blockDim, dim3* gridDim, int* wSize) {
  auto* fat_binary_modules = reinterpret_cast<hip::FatBinaryInfo**>(modules);

  static const bool enable_deferred_loading = []() {
    const char* var = getenv("HIP_ENABLE_DEFERRED_LOADING");
    return var ? atoi(var) != 0 : true;
  }();

  // Compiler might share same hostFunction, so avoid creating duplicate hip::Function.
  // hip::Function is stored in map with hostFunction as key to prevent leaks.
  auto& platform = PlatformState::Instance();
  if (platform.StatCO().GetFuncName(hostFunction) == nullptr) {
    hip::Function* func = new hip::Function(std::string(deviceName), fat_binary_modules);
    hipError_t hip_error = platform.StatCO().RegisterFunction(hostFunction, func);
    guarantee(hip_error == hipSuccess, "Cannot register Static function, error: %d", hip_error);
  }

  if (!enable_deferred_loading) {
    HIP_INIT_VOID();

    for (size_t dev_idx = 0; dev_idx < g_devices.size(); ++dev_idx) {
      hipFunction_t hfunc = nullptr;
      hipError_t hip_error = platform.StatCO().GetFunc(&hfunc, hostFunction, dev_idx);
      guarantee(hip_error == hipSuccess, "Cannot retrieve Static function, error: %d", hip_error);
    }
  }
}

// ================================================================================================
// Registers a device-side global variable with host-side shadow copy for
// tracking state between kernel executions.
void __hipRegisterVar(void** modules,       // The device modules containing code object
                      void* var,            // The shadow variable in host code
                      char* hostVar,        // Variable name in host code
                      char* deviceVar,      // Variable name in device code
                      int ext,              // Whether this variable is external
                      size_t size,          // Size of the variable
                      int constant,         // Whether this variable is constant
                      int global) {         // Unknown, always 0
  auto* fat_binary_modules = reinterpret_cast<hip::FatBinaryInfo**>(modules);
  hip::Var* var_ptr = new hip::Var(std::string(hostVar), hip::Var::DeviceVarKind::DVK_Variable,
                                   size, fat_binary_modules);
  hipError_t err = PlatformState::Instance().StatCO().RegisterGlobalVar(var, var_ptr);
  guarantee((err == hipSuccess), "Cannot register Static Global Var, error:%d", err);
}

// ================================================================================================
void __hipRegisterSurface(
    void** modules,       // The device modules containing code object
    void* var,            // The shadow variable in host code
    char* hostVar,        // Variable name in host code
    char* deviceVar,      // Variable name in device code
    int type, int ext) {
  auto* fat_binary_modules = reinterpret_cast<hip::FatBinaryInfo**>(modules);
  hip::Var* var_ptr = new hip::Var(std::string(hostVar), hip::Var::DeviceVarKind::DVK_Surface,
                                   sizeof(surfaceReference), fat_binary_modules);
  hipError_t err = PlatformState::Instance().StatCO().RegisterGlobalVar(var, var_ptr);
  guarantee((err == hipSuccess), "Cannot register Static Glbal Var, err:%d", err);
}

// ================================================================================================
void __hipRegisterManagedVar(
    void* hipModule,  // Pointer to hip module returned from __hipRegisterFatbinary
    void** pointer,   // Pointer to a chunk of managed memory with size \p size and alignment \p
                      // align HIP runtime allocates such managed memory and assign it to \p pointer
    void* init_value,  // Initial value to be copied into \p pointer
    const char* name,  // Name of the variable in code object
    size_t size, unsigned align) {
  static const bool enable_deferred_loading = []() {
#ifdef _WIN32  // Don't defer loading for windows
    return false;
#else
    const char* var = getenv("HIP_ENABLE_DEFERRED_LOADING");
    return var ? atoi(var) != 0 : true;
#endif
  }();

  hip::Var* var_ptr = new hip::Var(std::string(name), hip::Var::DeviceVarKind::DVK_Managed, pointer,
                                   size, align, reinterpret_cast<hip::FatBinaryInfo**>(hipModule));

  if (enable_deferred_loading) {
    *pointer = amd::Os::reserveMemory(0, size, align, amd::Os::MEM_PROT_RW);
    guarantee(*pointer != nullptr, "Cannot reserve host memory for Static Managed Var");
    ::memcpy(*pointer, init_value, size);
  } else {
    HIP_INIT_VOID();
    hipError_t status = ihipMallocManaged(pointer, size, align, /*use_host_ptr=*/false,
                                         ManagedMemOwner::kModuleVariable);
    var_ptr->SetManagedVarMapped(true);
    if (status == hipSuccess) {
      hip::Stream* stream = hip::getNullStream();
      if (stream != nullptr) {
        status = ihipMemcpy(*pointer, init_value, size, hipMemcpyHostToDevice, *stream);
        guarantee(status == hipSuccess, "Error during memcpy to managed memory, error: %d", status);
      } else {
        ClPrint(amd::LOG_ERROR, amd::LOG_API, "Host Queue is NULL");
      }
    } else {
      guarantee(false, "Error during allocation of managed memory!, error: %d", status);
    }
  }

  hipError_t status = PlatformState::Instance().StatCO().RegisterManagedVar(var_ptr);
  guarantee(status == hipSuccess, "Cannot register Static Managed Var, error: %d", status);
}

// ================================================================================================
void __hipRegisterTexture(
    void** modules,       // The device modules containing code object
    void* var,            // The shadow variable in host code
    char* hostVar,        // Variable name in host code
    char* deviceVar,      // Variable name in device code
    int type, int norm, int ext) {
  auto* fat_binary_modules = reinterpret_cast<hip::FatBinaryInfo**>(modules);
  hip::Var* var_ptr = new hip::Var(std::string(hostVar), hip::Var::DeviceVarKind::DVK_Texture,
                                   sizeof(textureReference), fat_binary_modules);
  hipError_t err = PlatformState::Instance().StatCO().RegisterGlobalVar(var, var_ptr);
  guarantee((err == hipSuccess), "Cannot register Static Global Var, status: %d", err);
}

// ================================================================================================
void __hipUnregisterFatBinary(void** modules) {
  auto* fat_binary_modules = reinterpret_cast<hip::FatBinaryInfo**>(modules);
  static std::once_flag unregister_device_sync;
  // If SKIP ABORT is set and GPU is in error, dont need to sync streams.
  if (!HIP_SKIP_ABORT_ON_GPU_ERROR || !amd::Device::IsGPUInError()) {
    std::call_once(unregister_device_sync, []() {
      for (const auto& hipDevice : g_devices) {
        hipDevice->SyncAllStreams(true);
        // SyncAllStreams only guarantees the GPU finished and the host observed
        // the completion signals — the HSA async-handler thread can still be
        // inside a completion callback.  That callback reports kernel names that
        // point into the Kernel objects RemoveFatBinary is about to destroy, so
        // the handlers have to be drained too, not just the streams.
        for (auto* device : hipDevice->devices()) {
          device->WaitForHsaAsyncHandlersIdle();
        }
      }
    });
  }
  hipError_t err = PlatformState::Instance().StatCO().RemoveFatBinary(fat_binary_modules);
  guarantee((err == hipSuccess), "Cannot Unregister Fat Binary, error:%d", err);
}

// ================================================================================================
hipError_t hipConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem, hipStream_t stream) {
  HIP_INIT_API(hipConfigureCall, gridDim, blockDim, sharedMem, stream);

  PlatformState::Instance().ConfigureCall(gridDim, blockDim, sharedMem, stream);

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t __hipPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem,
                                      hipStream_t stream) {
  HIP_INIT_API_NOLOG(__hipPushCallConfiguration);

  PlatformState::Instance().ConfigureCall(gridDim, blockDim, sharedMem, stream);

  HIP_RETURN_NOLOG(hipSuccess);
}

// ================================================================================================
hipError_t __hipPopCallConfiguration(dim3* gridDim, dim3* blockDim, size_t* sharedMem,
                                     hipStream_t* stream) {
  HIP_INIT_API_NOLOG(__hipPopCallConfiguration);

  ihipExec_t exec;
  PlatformState::Instance().PopExec(exec);
  *gridDim = exec.gridDim_;
  *blockDim = exec.blockDim_;
  *sharedMem = exec.sharedMem_;
  *stream = exec.hStream_;

  HIP_RETURN_NOLOG(hipSuccess);
}

// ================================================================================================
hipError_t hipSetupArgument(const void* arg, size_t size, size_t offset) {
  HIP_INIT_API(hipSetupArgument, arg, size, offset);

  PlatformState::Instance().SetupArgument(arg, size, offset);

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipLaunchByPtr(const void* hostFunction) {
  HIP_INIT_API(hipLaunchByPtr, hostFunction);

  ihipExec_t exec;
  PlatformState::Instance().PopExec(exec);

  const auto* stream = reinterpret_cast<hip::Stream*>(exec.hStream_);
  const auto deviceId = stream ? stream->DeviceId() : ihipGetDevice();
  if (deviceId == -1) {
    LogPrintfError("Wrong DeviceId: %d", deviceId);
    HIP_RETURN(hipErrorNoDevice);
  }

  hipFunction_t func = nullptr;
  const hipError_t hip_error =
      PlatformState::Instance().StatCO().GetFunc(&func, hostFunction, deviceId);
  if (hip_error != hipSuccess || !func) {
    LogPrintfError("Could not retrieve hostFunction: 0x%x", hostFunction);
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  size_t size = exec.arguments_.size();
  void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &exec.arguments_[0],
                   HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};

  STREAM_CAPTURE(hipLaunchByPtr, exec.hStream_, func, exec.blockDim_, exec.gridDim_,
                 exec.sharedMem_, extra);

  const amd::Device* device = g_devices[deviceId]->devices()[0];
  amd::HIPLaunchParams launch_params(exec.gridDim_.x, exec.gridDim_.y, exec.gridDim_.z,
                                           exec.blockDim_.x, exec.blockDim_.y, exec.blockDim_.z,
                                           exec.sharedMem_, *device, 0, 0, 0, 1, 1, 1);
  if (!launch_params.IsValidConfig() ||
      launch_params.local_.product() > device->info().maxWorkGroupSize_) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(ihipModuleLaunchKernel(
      func, launch_params, exec.hStream_, nullptr, extra, nullptr, nullptr));
}

// ================================================================================================
hipError_t hipGetSymbolAddress(void** devPtr, const void* symbol) {
  HIP_INIT_API(hipGetSymbolAddress, devPtr, symbol);

  if (devPtr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  size_t sym_size = 0;
  HIP_RETURN_ONFAIL(PlatformState::Instance().StatCO().GetGlobalVar(symbol, ihipGetDevice(), devPtr,
                                                                &sym_size));

  HIP_RETURN(hipSuccess, *devPtr);
}

// ================================================================================================
hipError_t hipGetSymbolSize(size_t* sizePtr, const void* symbol) {
  HIP_INIT_API(hipGetSymbolSize, sizePtr, symbol);

  if (sizePtr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  hipDeviceptr_t device_ptr = nullptr;
  HIP_RETURN_ONFAIL(
      PlatformState::Instance().StatCO().GetGlobalVar(symbol, ihipGetDevice(), &device_ptr, sizePtr));

  HIP_RETURN(hipSuccess, *sizePtr);
}

// ================================================================================================
hipError_t ihipCreateGlobalVarObj(const char* name, hipModule_t hmod, amd::Memory** amd_mem_obj,
                                  hipDeviceptr_t* dptr, size_t* bytes) {
  // Get Device Program pointer
  auto* program = as_amd(reinterpret_cast<cl_program>(hmod));
  auto* dev_program = program->getDeviceProgram(*hip::getCurrentDevice()->devices()[0]);

  if (!dev_program) {
    LogPrintfError("Cannot get Device Function for module: 0x%x", hmod);
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  // Find the global Symbols
  if (!dev_program->createGlobalVarObj(amd_mem_obj, dptr, bytes, name)) {
    LogPrintfError("Cannot create Global Var obj for symbol: %s", name);
    HIP_RETURN(hipErrorInvalidSymbol);
  }

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipOccupancyAvailableDynamicSMemPerBlock(size_t* dynamicSmemSize, const void* f,
                                                    int numBlocks, int blockSize){
  HIP_INIT_API(hipOccupancyAvailableDynamicSMemPerBlock, dynamicSmemSize, f, numBlocks, blockSize);
  if (dynamicSmemSize == nullptr || numBlocks <= 0 || blockSize <= 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  hipFunction_t func = nullptr;
  const int dev_id = ihipGetDevice();
  const hipError_t hip_error = PlatformState::Instance().StatCO().GetFunc(&func, f, dev_id);

  if (hip_error != hipSuccess || !func) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  amd::Kernel* func_kernel = hip::asKernel(func);
  if (func_kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  hipDeviceProp_t prop = {};
  HIP_RETURN_ONFAIL(ihipGetDeviceProperties(&prop, dev_id));

  if (blockSize > prop.maxThreadsPerMultiProcessor) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  const amd::Device& device = *hip::getCurrentDevice()->devices()[dev_id];
  const amd::Kernel& kernel = *func_kernel;
  auto* device_kernel = kernel.getDeviceKernel(device);
  if (device_kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  const auto* wrkGrpInfo = device_kernel->workGroupInfo();
  const int staticSharedMemoryUsage = wrkGrpInfo->usedLDSSize_;
  const int maxDynamicSharedSizeBytes = wrkGrpInfo->maxDynamicSharedSizeBytes_;
  const int maxNumBlocks = prop.maxThreadsPerMultiProcessor / blockSize;
  const int maxSharedMemoryPerMultiProcessor = prop.maxSharedMemoryPerMultiProcessor -
      staticSharedMemoryUsage * std::min(numBlocks, maxNumBlocks);
  const int maxDynamicSmemSize = std::min(maxSharedMemoryPerMultiProcessor / maxNumBlocks,
                                          maxDynamicSharedSizeBytes);
  const int alignmentSize = device.isa().ldsAlignment();

  const int dynamic_smem_size = std::max(maxDynamicSmemSize,
                                         std::min(maxSharedMemoryPerMultiProcessor / numBlocks,
                                                  maxDynamicSharedSizeBytes));
  *dynamicSmemSize = amd::alignDown(dynamic_smem_size, alignmentSize);

  HIP_RETURN(hipSuccess);
}
}  // namespace hip

namespace hip_impl {

// ================================================================================================
// @launchConfig  a launch configuration that might have the cluster size unconfigured
// @return        hipErrorInvalidClusterSize if the cluster dimensions are not specified
//                hipErrorInvalidValue if the parameters contain inconsistent cluster dimensions
//                hipSuccess otherwise
static hipError_t clusterDimensions(dim3& dimensions, const hipLaunchConfig_t& launchConfig,
                                    const device::Kernel::WorkGroupInfo& wrkGrpInfo,
                                    const amd::device::Info& deviceInfo) {
  unsigned int numAttr = 0;
  const size_t* infoClusterSize = wrkGrpInfo.clusterSize_;

  dimensions = {std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                std::numeric_limits<uint32_t>::max()};

  while (numAttr < launchConfig.numAttrs) {
    const hipLaunchAttribute& attr = launchConfig.attrs[numAttr];

    if (attr.id == hipLaunchAttributeClusterDimension) {
      dimensions.x = attr.val.clusterDim.x;
      dimensions.y = attr.val.clusterDim.y;
      dimensions.z = attr.val.clusterDim.z;
    }

    numAttr++;
  }

  if (dimensions.x == std::numeric_limits<uint32_t>::max()) {
    // the cluster size must be specified at least once in either launchConfig
    // or in the metadata of the actual device symbol. Also it cannot be zero
    // in any dimension
    if (!wrkGrpInfo.hasClusterAttr_) {
      return hipErrorInvalidClusterSize;
    }

    dimensions.x = infoClusterSize[0];
    dimensions.y = infoClusterSize[1];
    dimensions.z = infoClusterSize[2];

    // make sure the symbol's cluster dimension matches launchConfig, otherwise
    // return an error (if __cluster_dims__() is specified, any of its dimensions is > 0)
  } else if (wrkGrpInfo.hasClusterAttr_ &&
             (dimensions.x != infoClusterSize[0] || dimensions.y != infoClusterSize[1] ||
              dimensions.z != infoClusterSize[2])) {
    return hipErrorInvalidClusterSize;
  }

  if (dimensions.x == 0 || dimensions.y == 0 || dimensions.z == 0 ||
      dimensions.x * dimensions.y * dimensions.z > deviceInfo.clusterMaxSize_ ||
      // ensure each grid dimension is divisible by the associated cluster dimension
      launchConfig.gridDim.x % dimensions.x || launchConfig.gridDim.y % dimensions.y ||
      launchConfig.gridDim.z % dimensions.z)
    return hipErrorInvalidClusterSize;

  return hipSuccess;
}

// ================================================================================================
// Only the supplied stream can select a different device. isValid resolves the per-thread handle.
static inline hipError_t resolveClusterOccupancyDeviceAndStream(
    const hipLaunchConfig_t* config, int* output, hip::Device*& device,
    const hip::Stream*& stream) {
  // Validate input arguments.
  if (config == nullptr || output == nullptr) {
    return hipErrorInvalidValue;
  }

  hipStream_t streamHandle = config->stream;

  // Validate the stream.
  if (!hip::isValid(streamHandle)) {
    return hipErrorInvalidHandle;
  }

  CHECK_STREAM_DETACHED(streamHandle);

  // Resolve the device and stream.
  if (streamHandle == nullptr || streamHandle == hipStreamLegacy) {
    device = hip::getCurrentDevice();
    stream = nullptr;
  } else {
    stream = reinterpret_cast<hip::Stream*>(streamHandle);
    device = stream->GetDevice();
  }

  return hipSuccess;
}

// KFD interleaves gfx1250 mask bits across XCCs. Count only bits in the physical range.
static inline unsigned countClusterUnits(const amd::device::Info& info,
                                         const std::vector<uint32_t>& mask,
                                         std::vector<int>& enabled) {
  const auto& global = info.globalCUMask_;
  unsigned total = 0;
  for (unsigned bit = 0; bit < info.maxPhysicalComputeUnits_; ++bit) {
    const unsigned word = bit / 32;
    if (word >= mask.size() || (!global.empty() && word >= global.size())) break;
    const uint32_t bits = global.empty() ? mask[word] : mask[word] & global[word];
    if (bits & (1u << (bit % 32))) {
      ++enabled[bit % enabled.size()];
      ++total;
    }
  }
  return total;
}

// A zero cluster size requests the maximum potential size instead of an active cluster count.
static inline int clusterOccupancy(const amd::Device& device, const hip::Stream* stream,
                                   int size = 0, int blocks = 0) {
  const auto& info = device.info();
  const int engines = static_cast<int>(info.numberOfShaderEngines_);
  if (!engines) return 0;
  const auto perSE = [size, blocks](int units) {
    // Each block needs a distinct WGP. gfx1250 allows at most 15 clusters per SE.
    return !size || units < size ? 0 : std::min(15, blocks * units / size);
  };
  const int full = size ? perSE(info.maxComputeUnits_ / engines) * engines : info.clusterMaxSize_;
  const auto& global = info.globalCUMask_;
  const auto& mask = stream && !stream->GetCUMask().empty() ? stream->GetCUMask() : global;
  if (mask.empty()) return full;

  const int xccs = info.numberOfXccs_;
  const bool paired = device.isa().versionMajor() == 12 && device.isa().versionMinor() == 5 &&
                      engines == 2 * xccs;
  std::vector<int> enabled(paired ? xccs : 1, 0);
  unsigned total = countClusterUnits(info, mask, enabled);
  // Queue creation falls back to the global mask for an empty intersection.
  if (!total && !global.empty()) total = countClusterUnits(info, global, enabled);
  if (total == info.maxPhysicalComputeUnits_) return full;

  // CLR lacks per-array harvest counts. Bound the largest SE from below and take
  // the minimum residency across all possible splits between the two SEs per XCC.
  const int width = paired ? 2 : engines;
  int result = 0;
  for (int n : enabled) {
    const int guaranteed = (n + width - 1) / width;
    if (!size) {
      result = std::max(result, std::min(full, guaranteed));
    } else if (paired) {
      int lower = perSE(n);
      for (int left = 1; left <= n / 2; ++left) {
        lower = std::min(lower, perSE(left) + perSE(n - left));
      }
      result += lower;
    } else {
      // Unknown topology: only one SE is guaranteed to have this many units.
      result = perSE(size == 1 ? n : guaranteed);
    }
  }
  return result;
}

// ================================================================================================
// conversion routines between float and half precision
static inline std::uint32_t f32_as_u32(float f) {
  union {
    float f;
    std::uint32_t u;
  } v;
  v.f = f;
  return v.u;
}

// ================================================================================================
static inline float u32_as_f32(std::uint32_t u) {
  union {
    float f;
    std::uint32_t u;
  } v;
  v.u = u;
  return v.f;
}

// ================================================================================================
static inline int clamp_int(int i, int l, int h) { return std::min(std::max(i, l), h); }

// ================================================================================================
// half float, the f16 is in the low 16 bits of the input argument
static inline float __convert_half_to_float(std::uint32_t a) noexcept {
  std::uint32_t u = ((a << 13) + 0x70000000U) & 0x8fffe000U;

  std::uint32_t v =
      f32_as_u32(u32_as_f32(u) * u32_as_f32(0x77800000U) /*0x1.0p+112f*/) + 0x38000000U;

  u = (a & 0x7fff) != 0 ? v : u;

  return u32_as_f32(u) * u32_as_f32(0x07800000U) /*0x1.0p-112f*/;
}

// ================================================================================================
// float half with nearest even rounding
// The lower 16 bits of the result is the bit pattern for the f16
static inline uint32_t __convert_float_to_half(float a) noexcept {
  const uint32_t u = f32_as_u32(a);
  const int e = static_cast<int>((u >> 23) & 0xff) - 127 + 15;
  const uint32_t m = ((u >> 11) & 0xffe) | ((u & 0xfff) != 0);
  const uint32_t i = 0x7c00 | (m != 0 ? 0x0200 : 0);
  const uint32_t n = (static_cast<uint32_t>(e) << 12) | m;
  const uint32_t s = (u >> 16) & 0x8000;
  const int b = clamp_int(1 - e, 0, 13);
  uint32_t d = (0x1000 | m) >> b;
  d |= (d << b) != (0x1000 | m);
  uint32_t v = e < 1 ? d : n;
  v = (v >> 2) + (((v & 0x7) == 3) | ((v & 0x7) > 5));
  v = e > 30 ? 0x7c00 : v;
  v = e == 143 ? i : v;
  return s | v;
}

// ================================================================================================
extern "C"
#if !defined(_MSC_VER)
    __attribute__((weak))
#endif
    float
    __gnu_h2f_ieee(unsigned short h) {
  return __convert_half_to_float((std::uint32_t)h);
}

// ================================================================================================
extern "C"
#if !defined(_MSC_VER)
    __attribute__((weak))
#endif
    unsigned short
    __gnu_f2h_ieee(float f) {
  return (unsigned short)__convert_float_to_half(f);
}

}  // namespace hip_impl

namespace hip {
// ================================================================================================
hipError_t ihipLaunchKernel(const void* hostFunction, dim3 gridDim, dim3 blockDim, void** args,
                            size_t sharedMemBytes, hipStream_t stream, hipEvent_t startEvent,
                            hipEvent_t stopEvent, int flags, dim3 clusterDim = {1, 1, 1},
                            bool clusterDimsSpecified = false,
                            const amd::DynDataPrefetchConfig* dynDataPrefetchConfig = nullptr) {
  if (hostFunction == nullptr) {
    return hipErrorInvalidDeviceFunction;
  }

  const int deviceId = hip::Stream::DeviceId(stream);

  const auto [hip_error, func] = [&]() -> std::pair<hipError_t, hipFunction_t> {
    hipFunction_t f = nullptr;
    const hipError_t err = PlatformState::Instance().StatCO().GetFunc(&f, hostFunction, deviceId);

    // If successful lookup with valid function, use it
    if (err == hipSuccess && f) {
      return {hipSuccess, f};
    }

    // Not in the registered table: only a hipFunction_t from a dynamically loaded
    // module can be cast, any other pointer would fault on dereference.
    if (err == hipErrorInvalidSymbol) {
      if (PlatformState::Instance().IsValidFuncHandle(hostFunction)) {
        return {hipSuccess, reinterpret_cast<hipFunction_t>(const_cast<void*>(hostFunction))};
      }
      return {hipErrorInvalidDeviceFunction, nullptr};
    }

    // Propagate all other errors
    return {err, nullptr};
  }();

  if (hip_error != hipSuccess) {
    return hip_error;
  }

  constexpr auto gridDimYZmax = static_cast<uint64_t>(std::numeric_limits<uint16_t>::max()) + 1;
  const amd::Device* device = g_devices[deviceId]->devices()[0];
  if (device->isa().versionMajor() >= 12 &&
      (gridDim.y > gridDimYZmax || gridDim.z > gridDimYZmax)) {
    return hipErrorInvalidConfiguration;
  }

  amd::HIPLaunchParams launch_params(gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y,
                                     blockDim.z, sharedMemBytes, *device, 0, 0, 0, clusterDim.x,
                                     clusterDim.y, clusterDim.z, clusterDimsSpecified);
  if (!launch_params.IsValidConfig()) {
    return hipErrorInvalidConfiguration;
  }

  return ihipModuleLaunchKernel(func, launch_params, stream, args, nullptr, startEvent, stopEvent,
                                flags, 0, 0, 0, 0, 0, 0, dynDataPrefetchConfig);
}

// ================================================================================================
hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, hipFunction_t f,
                                                              int blockSize,
                                                              size_t dynSharedMemPerBlk) {
  HIP_INIT_API(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor, f, blockSize,
               dynSharedMemPerBlk);
  if (numBlocks == nullptr || (f == nullptr)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  const amd::Device& device = *hip::getCurrentDevice()->devices()[0];
  int max_blocks_per_grid = 0;
  int best_block_size = 0;
  const hipError_t ret = hip_impl::ihipOccupancyMaxActiveBlocksPerMultiprocessor(
      numBlocks, &max_blocks_per_grid, &best_block_size, device, f, blockSize, dynSharedMemPerBlk,
      false);
  HIP_RETURN(ret);
}

// ================================================================================================
hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, hipFunction_t f, int blockSize, size_t dynSharedMemPerBlk, unsigned int flags) {
  HIP_INIT_API(hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, f, blockSize,
               dynSharedMemPerBlk, flags);
  if (numBlocks == nullptr || (f == nullptr)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (flags != hipOccupancyDefault && flags != hipOccupancyDisableCachingOverride) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  const amd::Device& device = *hip::getCurrentDevice()->devices()[0];
  int max_blocks_per_grid = 0;
  int best_block_size = 0;
  const hipError_t ret = hip_impl::ihipOccupancyMaxActiveBlocksPerMultiprocessor(
      numBlocks, &max_blocks_per_grid, &best_block_size, device, f, blockSize, dynSharedMemPerBlk,
      false);
  HIP_RETURN(ret);
}

// ================================================================================================
hipError_t hipOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize, const void* f,
                                             size_t dynSharedMemPerBlk, int blockSizeLimit) {
  HIP_INIT_API(hipOccupancyMaxPotentialBlockSize, f, dynSharedMemPerBlk, blockSizeLimit);
  if (!gridSize || !blockSize) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  hipFunction_t func = nullptr;
  const hipError_t hip_error =
      PlatformState::Instance().StatCO().GetFunc(&func, f, ihipGetDevice());
  if (hip_error != hipSuccess || !func) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }
  const amd::Device& device = *hip::getCurrentDevice()->devices()[0];
  int max_blocks_per_grid = 0;
  int num_blocks = 0;
  int best_block_size = 0;
  const hipError_t ret = hip_impl::ihipOccupancyMaxActiveBlocksPerMultiprocessor(
      &num_blocks, &max_blocks_per_grid, &best_block_size, device, func, blockSizeLimit,
      dynSharedMemPerBlk, true);
  if (ret == hipSuccess) {
    *blockSize = best_block_size;
    *gridSize = max_blocks_per_grid;
  }
  HIP_RETURN(ret);
}

// ================================================================================================
hipError_t hipModuleOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize, hipFunction_t f,
                                                   size_t dynSharedMemPerBlk, int blockSizeLimit) {
  HIP_INIT_API(hipModuleOccupancyMaxPotentialBlockSize, f, dynSharedMemPerBlk, blockSizeLimit);
  if ((gridSize == nullptr) || (blockSize == nullptr) || (f == nullptr)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  const amd::Device& device = *hip::getCurrentDevice()->devices()[0];
  int max_blocks_per_grid = 0;
  int num_blocks = 0;
  int best_block_size = 0;
  const hipError_t ret = hip_impl::ihipOccupancyMaxActiveBlocksPerMultiprocessor(
      &num_blocks, &max_blocks_per_grid, &best_block_size, device, f, blockSizeLimit,
      dynSharedMemPerBlk, true);
  if (ret == hipSuccess) {
    *blockSize = best_block_size;
    *gridSize = max_blocks_per_grid;
  }
  HIP_RETURN(ret);
}

// ================================================================================================
hipError_t hipModuleOccupancyMaxPotentialBlockSizeWithFlags(int* gridSize, int* blockSize,
                                                            hipFunction_t f,
                                                            size_t dynSharedMemPerBlk,
                                                            int blockSizeLimit,
                                                            unsigned int flags) {
  HIP_INIT_API(hipModuleOccupancyMaxPotentialBlockSizeWithFlags, f, dynSharedMemPerBlk,
               blockSizeLimit, flags);
  if ((gridSize == nullptr) || (blockSize == nullptr) || (f == nullptr)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (flags != hipOccupancyDefault && flags != hipOccupancyDisableCachingOverride) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  const amd::Device& device = *hip::getCurrentDevice()->devices()[0];
  int max_blocks_per_grid = 0;
  int num_blocks = 0;
  int best_block_size = 0;
  const hipError_t ret = hip_impl::ihipOccupancyMaxActiveBlocksPerMultiprocessor(
      &num_blocks, &max_blocks_per_grid, &best_block_size, device, f, blockSizeLimit,
      dynSharedMemPerBlk, true);
  if (ret == hipSuccess) {
    *blockSize = best_block_size;
    *gridSize = max_blocks_per_grid;
  }
  HIP_RETURN(ret);
}

// ================================================================================================
hipError_t hipOccupancyMaxPotentialClusterSize(int* clusterSize, const void* f,
                                               const hipLaunchConfig_t* config) {
  HIP_INIT_API(hipOccupancyMaxPotentialClusterSize, clusterSize, f, config);

  hip::Device* target;
  const hip::Stream* stream;
  HIP_RETURN_ONFAIL(
      hip_impl::resolveClusterOccupancyDeviceAndStream(config, clusterSize, target, stream));
  const amd::Device& device = *target->devices()[0];
  hipFunction_t func = nullptr;
  hipError_t hip_error = PlatformState::Instance().StatCO().GetFunc(&func, f, target->deviceId());
  const amd::device::Info& deviceInfo = device.info();

  *clusterSize = 0;

  if (hip_error != hipSuccess || func == nullptr) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  const amd::Kernel* kernel = hip::asKernel(func);
  const device::Kernel::WorkGroupInfo* wrkGrpInfo = kernel->getDeviceKernel(device)->workGroupInfo();

  const size_t total_used_lds = wrkGrpInfo->usedLDSSize_ + config->dynamicSmemBytes;

  if (device.info().localMemSizePerCU_ < total_used_lds) {
    // not enough shared memory to run any cluster which is not an error;
    // simply means the maximum cluster size will be zero for this particular device
    HIP_RETURN(hipSuccess);
  }

  if (deviceInfo.clusterMaxSize_ == 0) {
    HIP_RETURN(hipErrorInvalidClusterSize);
  }

  // the block size is bigger than what the CU can execute
  if (config->blockDim.x * config->blockDim.y * config->blockDim.z >
      device.info().maxWorkGroupSize_) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  *clusterSize = hip_impl::clusterOccupancy(device, stream);
  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, const void* f,
                                                                 int blockSize,
                                                                 size_t dynamicSMemSize,
                                                                 unsigned int flags) {
  HIP_INIT_API(hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, f, blockSize, dynamicSMemSize,
               flags);
  if (numBlocks == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (flags != hipOccupancyDefault && flags != hipOccupancyDisableCachingOverride) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  hipFunction_t func = nullptr;
  hipError_t ret = PlatformState::Instance().StatCO().GetFunc(&func, f, ihipGetDevice());
  if (ret != hipSuccess || !func) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  const amd::Device& device = *hip::getCurrentDevice()->devices()[0];
  int max_blocks_per_grid = 0;
  int best_block_size = 0;
  ret = hip_impl::ihipOccupancyMaxActiveBlocksPerMultiprocessor(
      numBlocks, &max_blocks_per_grid, &best_block_size, device, func, blockSize, dynamicSMemSize,
      false);
  HIP_RETURN(ret);
}

// ================================================================================================
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* f,
                                                        int blockSize, size_t dynamicSMemSize) {
  HIP_INIT_API(hipOccupancyMaxActiveBlocksPerMultiprocessor, f, blockSize, dynamicSMemSize);
  if (numBlocks == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  hipFunction_t func = nullptr;
  hipError_t ret = PlatformState::Instance().StatCO().GetFunc(&func, f, ihipGetDevice());
  if (ret != hipSuccess || !func) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  const amd::Device& device = *hip::getCurrentDevice()->devices()[0];
  int max_blocks_per_grid = 0;
  int best_block_size = 0;
  ret = hip_impl::ihipOccupancyMaxActiveBlocksPerMultiprocessor(
      numBlocks, &max_blocks_per_grid, &best_block_size, device, func, blockSize, dynamicSMemSize,
      false);
  HIP_RETURN(ret);
}

// ================================================================================================
hipError_t hipOccupancyMaxActiveClusters(int* numClusters, const void* f,
                                         const hipLaunchConfig_t* config) {
  HIP_INIT_API(hipOccupancyMaxActiveClusters, numClusters, f, config);
  dim3 clusterDim;
  int totalClusterSize;
  hip::Device* target;
  const hip::Stream* stream;
  HIP_RETURN_ONFAIL(
      hip_impl::resolveClusterOccupancyDeviceAndStream(config, numClusters, target, stream));
  const amd::Device& device = *target->devices()[0];
  hipFunction_t func = nullptr;
  hipError_t hip_error = PlatformState::Instance().StatCO().GetFunc(&func, f, target->deviceId());
  const amd::device::Info& deviceInfo = device.info();
  if ((hip_error != hipSuccess) || (func == nullptr)) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  const amd::Kernel* kernel = hip::asKernel(func);
  const device::Kernel::WorkGroupInfo* wrkGrpInfo = kernel->getDeviceKernel(device)->workGroupInfo();

  hip_error = hip_impl::clusterDimensions(clusterDim, *config, *wrkGrpInfo, deviceInfo);

  if (hip_error != hipSuccess) {
    HIP_RETURN(hip_error);
  }

  totalClusterSize = clusterDim.x * clusterDim.y * clusterDim.z;

  if (deviceInfo.clusterMaxSize_ == 0 && totalClusterSize > 0) {
    HIP_RETURN(hipErrorInvalidClusterSize);
  }

  if (!totalClusterSize) {
    *numClusters = 0;
    HIP_RETURN(hipSuccess);
  }

  // the block size is bigger than what the CU can execute
  if (config->blockDim.x * config->blockDim.y * config->blockDim.z >
      device.info().maxWorkGroupSize_) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  int maxBlocksPerGrid = 0;
  int numBlocks = 0;
  int bestBlockSize = 0;
  const dim3& blockDim = config->blockDim;
  const size_t total_used_lds = wrkGrpInfo->usedLDSSize_ + config->dynamicSmemBytes;

  if (total_used_lds > device.info().localMemSizePerCU_) {
    // not an error; simply 0 cluster can be launched
    *numClusters = 0;
    HIP_RETURN(hipSuccess);
  }

  hip_error = hip_impl::ihipOccupancyMaxActiveBlocksPerMultiprocessor(
      &numBlocks, &maxBlocksPerGrid, &bestBlockSize, device, func,
      blockDim.x * blockDim.y * blockDim.z, config->dynamicSmemBytes, false);

  if (hip_error == hipSuccess) {
    *numClusters = hip_impl::clusterOccupancy(device, stream, totalClusterSize, numBlocks);
  }

  HIP_RETURN(hip_error);
}

// ================================================================================================
hipError_t PlatformState::Init() {
  std::scoped_lock lock(lock_);
  if (initialized_ || g_devices.empty()) {
    return hipSuccess;
  }
  statCO_.ResizeForDevices(g_devices.size());

  amd::RuntimeTearDown::RegisterTearDownCallback("PlatformState static fatbin cleanup", [this]() {
    statCO_.RemoveAllFatBinaries();
  });

  IHIP_RETURN_ONFAIL(statCO_.EnsureAllManagedVarsAreMapped());
  initialized_ = true;
  return hipSuccess;
}

// ================================================================================================
hipError_t PlatformState::LoadModule(hipModule_t* module, const char* fname, const void* image) {
  if (module == nullptr) {
    return hipErrorInvalidValue;
  }

  auto dynCo = std::make_unique<hip::DynCO>();
  const hipError_t hip_error = dynCo->loadCodeObject(fname, image);
  if (hip_error != hipSuccess) {
    return hip_error;
  }

  *module = dynCo->getModule();
  assert(*module != nullptr);

  std::scoped_lock lock(lock_);
  const auto [it, inserted] = dynCO_map_.try_emplace(*module, dynCo.get());
  if (!inserted) {
    return hipErrorAlreadyMapped;
  }
  dynCo.release();

  return hipSuccess;
}

// ================================================================================================
hipError_t PlatformState::RegisterLibraryModule(hipModule_t hmod, hip::DynCO* dynCO) {
  if (hmod == nullptr || dynCO == nullptr) {
    return hipErrorInvalidValue;
  }

  std::scoped_lock lock(lock_);

  const auto [it, inserted] = dynCO_map_.try_emplace(hmod, dynCO);
  if (!inserted) {
    return (it->second == dynCO) ? hipSuccess : hipErrorAlreadyMapped;
  }
  library_modules_.insert(hmod);

  return hipSuccess;
}

// ================================================================================================
void PlatformState::UnregisterLibraryModule(hipModule_t hmod) {
  std::scoped_lock lock(lock_);

  if (library_modules_.erase(hmod) == 0) {
    return;
  }

  dynCO_map_.erase(hmod);
  RemoveTexRefs(hmod);
}

// ================================================================================================
hipError_t PlatformState::UnloadModule(hipModule_t hmod) {
  std::scoped_lock lock(lock_);

  // Modules returned by hipLibraryGetModule() are owned by their library.
  // Unloading them should be done via hipLibraryUnload(), which also tears down the library's DynCO.
  if (library_modules_.find(hmod) != library_modules_.end()) {
    LogPrintfError("Module %p is owned by a library, unload it with hipLibraryUnload", hmod);
    return hipErrorNotPermitted;
  }

  if (auto it = dynCO_map_.find(hmod); it == dynCO_map_.end()) {
    return hipErrorNotFound;
  } else {
    delete it->second;
    dynCO_map_.erase(it);  // Iterator-based erase avoids second lookup
  }

  RemoveTexRefs(hmod);

  return hipSuccess;
}

// ================================================================================================
void PlatformState::RemoveTexRefs(hipModule_t hmod) {
  for (auto tex_it = texRef_map_.begin(); tex_it != texRef_map_.end(); ) {
    if (tex_it->second.first == hmod) {
      tex_it = texRef_map_.erase(tex_it);
    } else {
      ++tex_it;
    }
  }
}

// ================================================================================================
hipError_t PlatformState::GetDynFunc(hipFunction_t* hfunc, hipModule_t hmod,
                                     const char* func_name) {
  if (func_name[0] == '\0') {
    return hipErrorNotFound;
  }

  std::scoped_lock lock(lock_);

  const auto it = dynCO_map_.find(hmod);
  if (it == dynCO_map_.end()) {
    LogPrintfError("Cannot find the module: 0x%x", hmod);
    return hipErrorNotFound;
  }

  return it->second->getDynFunc(hfunc, func_name);
}

// ================================================================================================
hipError_t PlatformState::GetFuncCount(unsigned int* count, hipModule_t hmod) {
  std::scoped_lock lock(lock_);

  const auto it = dynCO_map_.find(hmod);
  if (it == dynCO_map_.end()) {
    LogPrintfError("Cannot find the module: 0x%x", hmod);
    return hipErrorNotFound;
  }
  return it->second->getFuncCount(count);
}

// ================================================================================================
hipError_t PlatformState::EnumerateFunctions(hipFunction_t* functions, unsigned int numFunctions,
                                             hipModule_t hmod) {
  std::unordered_map<hipModule_t, hip::DynCO*>::iterator it;
  {
    std::scoped_lock lock(lock_);
    it = dynCO_map_.find(hmod);
    if (it == dynCO_map_.end()) {
      LogPrintfError("Cannot find the module: %p", hmod);
      return hipErrorNotFound;
    }
  }
  return it->second->enumerateFunctions(functions, numFunctions);
}

// ================================================================================================
hipError_t PlatformState::GetDynGlobalVar(const char* hostVar, hipModule_t hmod,
                                          hipDeviceptr_t* dev_ptr, size_t* size_ptr) {
  std::scoped_lock lock(lock_);

  if (hostVar == nullptr) {
    return hipErrorInvalidValue;
  }

  const auto it = dynCO_map_.find(hmod);
  if (it == dynCO_map_.end()) {
    LogPrintfError("Cannot find the module: 0x%x", hmod);
    return hipErrorNotFound;
  }
  return it->second->GetGlobal(hostVar, reinterpret_cast<void**>(dev_ptr), size_ptr);
}

// ================================================================================================
hipError_t PlatformState::RegisterTexRef(textureReference* texRef, hipModule_t hmod,
                                         std::string name) {
  std::scoped_lock lock(lock_);
  texRef_map_.insert(std::make_pair(texRef, std::make_pair(hmod, name)));
  return hipSuccess;
}

// ================================================================================================
hipError_t PlatformState::GetDynTexGlobalVar(textureReference* texRef, hipDeviceptr_t* dev_ptr,
                                             size_t* size_ptr) {
  std::scoped_lock lock(lock_);

  const auto tex_it = texRef_map_.find(texRef);
  if (tex_it == texRef_map_.end()) {
    LogPrintfError("Cannot find the texRef Entry: 0x%x", texRef);
    return hipErrorNotFound;
  }

  const auto& tex_ref_entry = tex_it->second;
  const auto it = dynCO_map_.find(tex_ref_entry.first);
  if (it == dynCO_map_.end()) {
    LogPrintfError("Cannot find the module: 0x%x", tex_ref_entry.first);
    return hipErrorNotFound;
  }

  amd::Memory* mem = nullptr;
  IHIP_RETURN_ONFAIL(it->second->GetDeviceVar(&mem, tex_ref_entry.second));
  *dev_ptr = memDevPtr(mem);
  *size_ptr = mem->getSize();

  return hipSuccess;
}

// ================================================================================================
hipError_t PlatformState::GetDynTexRef(const char* hostVar, hipModule_t hmod,
                                       textureReference** texRef) {
  std::scoped_lock lock(lock_);

  const auto it = dynCO_map_.find(hmod);
  if (it == dynCO_map_.end()) {
    LogPrintfError("Cannot find the module: 0x%x", hmod);
    return hipErrorNotFound;
  }

  amd::Memory* mem = nullptr;
  IHIP_RETURN_ONFAIL(it->second->GetDeviceVar(&mem, hostVar));

  if (mem->getSize() != sizeof(textureReference)) {
    return hipErrorNotFound;
  }

  hip::Var* var = it->second->getVar(hostVar);
  if (var->shadowVptr == nullptr) {
    var->shadowVptr = new texture<char>();
  }
  *texRef = reinterpret_cast<textureReference*>(var->shadowVptr);
  return hipSuccess;
}

// ================================================================================================
void PlatformState::SetupArgument(const void* arg, size_t size, size_t offset) {
  auto& arguments = hip::tls.exec_stack_.top().arguments_;
  const size_t required_size = offset + size;
  arguments.resize(std::max(arguments.size(), required_size));
  std::memcpy(&arguments[offset], arg, size);
}

// ================================================================================================
void PlatformState::ConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem,
                                  hipStream_t stream) {
  hip::tls.exec_stack_.push(ihipExec_t{gridDim, blockDim, sharedMem, stream});
}

// ================================================================================================
void PlatformState::PopExec(ihipExec_t& exec) {
  exec = std::move(hip::tls.exec_stack_.top());
  hip::tls.exec_stack_.pop();
}

// ================================================================================================
void* PlatformState::GetDynamicLibraryHandle() {
  std::scoped_lock lock(lock_);

  if (dynamicLibraryHandle_ != nullptr) {
    return dynamicLibraryHandle_;
  }

#ifdef _WIN32
  static const std::string libName = "amdhip64.dll";
#else
  static const std::string libName = "libamdhip64.so." + std::to_string(HIP_VERSION_MAJOR);
#endif

  dynamicLibraryHandle_ = amd::Os::loadLibrary(libName.c_str());
  return dynamicLibraryHandle_;
}

// ================================================================================================
void PlatformState::SetDynamicLibraryHandle(void* handle) {
  std::scoped_lock lock(lock_);
  dynamicLibraryHandle_ = handle;
}

}  // namespace hip
