/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include "hip/hip_runtime.h"
#include "hip_internal.hpp"
#include "hip_library.hpp"
#include "hip_platform.hpp"
#include "utils/debug.hpp"

namespace hip {
void LibraryContainer::KernelDeleter::operator()(amd::Kernel* kernel) const {
  auto& platform = PlatformState::Instance();
  platform.UnregisterLibraryFunction(reinterpret_cast<hipKernel_t>(kernel));
  platform.UnregisterFuncHandle(kernel);
  kernel->release();
}

hipError_t LibraryContainer::GetKernelName(const char** name, hipKernel_t kernel) {
  std::scoped_lock<std::mutex> lock(lib_mutex_);
  for (const auto &it : kernels_) {
    if (it.second.get() == asKernel(kernel)) {
      *name = it.first.c_str();
      return hipSuccess;
    }
  }
  return hipErrorInvalidValue;
}

hipError_t LibraryContainer::EnumerateKernels(hipKernel_t* k, unsigned int maxKernels) {
  const auto names = dynco_->getFunctionNames();
  auto maxCount = (maxKernels > names.size()) ? names.size() : maxKernels;
  unsigned int count = 0;
  for (const auto& name : names) {
    if (count >= maxCount) break;
    hipKernel_t kern;
    auto ret = GetKernel(&kern, name);
    if (ret != hipSuccess) {
      return ret;
    }
    k[count++] = kern;
  }
  return hipSuccess;
}

hipError_t LibraryContainer::GetKernel(hipKernel_t* k, const std::string& name) {
  std::scoped_lock lock(lib_mutex_);
  if (auto it = kernels_.find(name); it != kernels_.end()) {
    *k = reinterpret_cast<hipKernel_t>(it->second.get());
    return hipSuccess;
  }

  // The castable library handle must be distinct from a device-bound function handle.
  KernelHandle kernel(dynco_->CreateKernelFromLoadedModule(name));
  if (kernel == nullptr) {
    return hipErrorNotFound;
  }
  const auto handle = reinterpret_cast<hipKernel_t>(kernel.get());
  auto& platform = PlatformState::Instance();
  platform.RegisterFuncHandle(kernel.get());
  if (!platform.RegisterLibraryFunction(handle, reinterpret_cast<hipLibrary_t>(this))) {
    return hipErrorAlreadyMapped;
  }
  kernels_.emplace(name, std::move(kernel));
  *k = handle;
  return hipSuccess;
}

hipError_t LibraryContainer::EnsureDeviceLoaded(int device) {
  const char* fname = filename_.empty() ? nullptr : filename_.c_str();
  const void* image = filename_.empty() ? image_storage_.data() : nullptr;
  return dynco_->loadCodeObject(device, fname, image);
}

hipError_t LibraryContainer::GetFunctionForKernel(hipFunction_t* function, hipKernel_t kernel,
                                                  int device) {
  const char* name = nullptr;
  if (GetKernelName(&name, kernel) != hipSuccess) {
    return hipErrorInvalidHandle;
  }
  IHIP_RETURN_ONFAIL(EnsureDeviceLoaded(device));
  return dynco_->GetFunctionByName(function, name, device);
}

size_t LibraryContainer::KernelCount() { return dynco_->getFunctionNames().size(); }

hipError_t LibraryContainer::GetGlobal(const std::string& name, void** dptr, size_t* bytes) {
  const int device = hip::ihipGetDevice();
  IHIP_RETURN_ONFAIL(EnsureDeviceLoaded(device));
  return dynco_->GetGlobal(name, device, dptr, bytes);
}

hipError_t LibraryContainer::GetManaged(const std::string& name, void** dptr, size_t* bytes) {
  return dynco_->GetManaged(name, dptr, bytes);
}

hipError_t LibraryContainer::GetModule(hipModule_t* module) {
  const int device = hip::ihipGetDevice();
  IHIP_RETURN_ONFAIL(EnsureDeviceLoaded(device));

  std::scoped_lock<std::mutex> lock(lib_mutex_);
  if (registered_modules_.empty()) {
    registered_modules_.resize(g_devices.size());
  }
  hipModule_t& registered = registered_modules_[device];
  if (registered == nullptr) {
    const hipModule_t hmod = dynco_->getModule(device);
    IHIP_RETURN_ONFAIL(
        hip::PlatformState::Instance().RegisterLibraryModule(hmod, dynco_.get(), device));
    registered = hmod;
  }
  *module = registered;
  return hipSuccess;
}

LibraryContainer::LibraryContainer(const char* code_object) : input_image_(code_object) {}

LibraryContainer::LibraryContainer(const std::string &file_name) : filename_(file_name) {}

LibraryContainer::~LibraryContainer() {
  // No lock here on purpose: destruction is the user's responsibility to
  // serialize against any in-flight Kernel/Enumerate/GetGlobal calls (same
  // contract CUDA documents for cuLibraryUnload). Locking would falsely
  // suggest safety while the mutex itself is about to be destroyed.
  kernels_.clear();

  for (const hipModule_t module : registered_modules_) {
    if (module != nullptr) {
      hip::PlatformState::Instance().UnregisterLibraryModule(module);
    }
  }
  // dynco_ unique_ptr destruction frees vars, functions, and the underlying fatbin.
}

// BuildIt builds and loads the Library, default behavior is lazy load.
// This function needs to be called before any query on library.
hipError_t LibraryContainer::BuildIt() {
  if (built_.load(std::memory_order_acquire)) {
    return hipSuccess;
  }
  std::scoped_lock<std::mutex> lock(lib_mutex_);
  if (built_.load(std::memory_order_relaxed)) {
    return hipSuccess;
  }
  if (filename_.empty() && input_image_ == nullptr) {
    return hipErrorInvalidValue;
  }

  const int device = hip::ihipGetDevice();
  auto dynco = std::make_unique<hip::DynCO>();
  const char* fname = filename_.empty() ? nullptr : filename_.c_str();
  std::vector<char>* input_storage = filename_.empty() ? &image_storage_ : nullptr;
  IHIP_RETURN_ONFAIL(dynco->loadCodeObject(device, fname, input_image_, input_storage));

  dynco_ = std::move(dynco);
  built_.store(true, std::memory_order_release);
  return hipSuccess;
}

hipError_t ResolveLibraryKernelIfCast(hipFunction_t& function, int device) {
  hipLibrary_t library = nullptr;
  const auto kernel = reinterpret_cast<hipKernel_t>(function);

  // GetFunctionLibrary returns false for hipFunction_t because only handles from
  // hipLibraryGetKernel are registered.
  if (kernel == nullptr || !hip::PlatformState::Instance().GetFunctionLibrary(kernel, &library)) {
    return hipSuccess;
  }
  // The handle came from hipLibraryGetKernel and was cast to hipFunction_t. Replace it with the
  // hipFunction_t loaded for the requested device.
  if (device < 0 || static_cast<size_t>(device) >= g_devices.size()) {
    return hipErrorInvalidDevice;
  }
  auto* container = reinterpret_cast<hip::LibraryContainer*>(library);
  return container->GetFunctionForKernel(&function, kernel, device);
}

namespace {
// Validate a hipKernel_t and return its hipFunction_t for device.
hipError_t GetFunctionFromKernel(hipFunction_t* function, hipKernel_t kernel, int device) {
  if (!PlatformState::Instance().IsValidFuncHandle(kernel)) {
    return hipErrorInvalidHandle;
  }
  hipLibrary_t library = nullptr;
  if (!PlatformState::Instance().GetFunctionLibrary(kernel, &library)) {
    *function = reinterpret_cast<hipFunction_t>(kernel);
    return hipSuccess;
  }
  if (device < 0 || static_cast<size_t>(device) >= g_devices.size()) {
    return hipErrorInvalidDevice;
  }
  auto* container = reinterpret_cast<hip::LibraryContainer*>(library);
  return container->GetFunctionForKernel(function, kernel, device);
}
}  // namespace

hipError_t hipLibraryLoadData(hipLibrary_t* library, const void* image, hipJitOption* jitOptions,
                              void** jitOptionsValues, unsigned int numJitOptions,
                              hipLibraryOption* libraryOptions, void** libraryOptionValues,
                              unsigned int numLibraryOptions) {
  HIP_INIT_API(hipLibraryLoadData, library, image, jitOptions, jitOptionsValues, numJitOptions,
               libraryOptions, libraryOptionValues, numLibraryOptions);
  if (library == nullptr || image == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  // We do not support JIT options
  if (numJitOptions > 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto* l = new hip::LibraryContainer((const char*)image);
  *library = reinterpret_cast<hipLibrary_t>(l);
  HIP_RETURN(hipSuccess);
}

hipError_t hipLibraryLoadFromFile(hipLibrary_t* library, const char* fname,
                                  hipJitOption* jitOptions, void** jitOptionsValues,
                                  unsigned int numJitOptions, hipLibraryOption* libraryOptions,
                                  void** libraryOptionValues, unsigned int numLibraryOptions) {
  HIP_INIT_API(hipLibraryLoadFromFile, library, fname, jitOptions, jitOptionsValues, numJitOptions,
               libraryOptions, libraryOptionValues, numLibraryOptions);
  if (library == nullptr || fname == nullptr || numJitOptions > 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  // Check if file exists, also use the nothrow version
  std::error_code ferr{};
  if (!std::filesystem::exists(fname, ferr)) {
    LogPrintfError("Cannot access %s: %s", fname,
                   ferr ? ferr.message().c_str() : "file does not exist");
    HIP_RETURN(hipErrorInvalidValue);
  }
  auto* l = new hip::LibraryContainer(std::string(fname));
  *library = reinterpret_cast<hipLibrary_t>(l);
  HIP_RETURN(hipSuccess);
}

hipError_t hipLibraryUnload(hipLibrary_t library) {
  HIP_INIT_API(hipLibraryUnload, library);
  if (library == nullptr) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  auto l = reinterpret_cast<hip::LibraryContainer*>(library);
  delete l;
  HIP_RETURN(hipSuccess);
}

hipError_t hipLibraryGetKernelCount(unsigned int* count, hipLibrary_t library) {
  HIP_INIT_API(hipLibraryGetKernelCount, count, library);
  if (library == nullptr || count == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  auto l = reinterpret_cast<hip::LibraryContainer*>(library);
  auto ret = l->BuildIt();
  if (ret != hipSuccess) {
    HIP_RETURN(ret);
  }
  *count = static_cast<int>(l->KernelCount());
  HIP_RETURN(hipSuccess);
}

hipError_t hipLibraryGetKernel(hipKernel_t* kernel, hipLibrary_t library, const char* kname) {
  HIP_INIT_API(hipLibraryGetKernel, kernel, library, kname);
  if (library == nullptr || kname == nullptr || kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  auto l = reinterpret_cast<hip::LibraryContainer*>(library);
  auto ret = l->BuildIt();
  if (ret != hipSuccess) {
    HIP_RETURN(ret);
  }
  ret = l->GetKernel(kernel, kname);
  HIP_RETURN(ret);
}

hipError_t hipLibraryGetGlobal(void** dptr, size_t* bytes, hipLibrary_t library,
                               const char* name) {
  HIP_INIT_API(hipLibraryGetGlobal, dptr, bytes, library, name);
  if ((dptr == nullptr && bytes == nullptr) || name == nullptr || strlen(name) == 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (library == nullptr) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  auto* l = reinterpret_cast<hip::LibraryContainer*>(library);
  auto ret = l->BuildIt();
  if (ret != hipSuccess) {
    HIP_RETURN(ret);
  }
  HIP_RETURN(l->GetGlobal(std::string{name}, dptr, bytes));
}

hipError_t hipLibraryGetManaged(void** dptr, size_t* bytes, hipLibrary_t library,
                                const char* name) {
  HIP_INIT_API(hipLibraryGetManaged, dptr, bytes, library, name);
  if ((dptr == nullptr && bytes == nullptr) || name == nullptr || strlen(name) == 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (library == nullptr) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  auto* l = reinterpret_cast<hip::LibraryContainer*>(library);
  auto ret = l->BuildIt();
  if (ret != hipSuccess) {
    HIP_RETURN(ret);
  }
  HIP_RETURN(l->GetManaged(std::string{name}, dptr, bytes));
}

hipError_t hipLibraryGetModule(hipModule_t* pMod, hipLibrary_t library) {
  HIP_INIT_API(hipLibraryGetModule, pMod, library);
  if (pMod == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (library == nullptr) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  auto* l = reinterpret_cast<hip::LibraryContainer*>(library);
  auto ret = l->BuildIt();
  if (ret != hipSuccess) {
    HIP_RETURN(ret);
  }
  HIP_RETURN(l->GetModule(pMod));
}

hipError_t hipLibraryEnumerateKernels(hipKernel_t* kernels, unsigned int numKernels,
                                      hipLibrary_t library) {
  HIP_INIT_API(hipLibraryEnumerateKernels, kernels, numKernels, library);
  if (kernels == nullptr || library == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto l = reinterpret_cast<hip::LibraryContainer*>(library);
  auto ret = l->BuildIt();
  if (ret != hipSuccess) {
    HIP_RETURN(ret);
  }

  if (numKernels == 0) {
    HIP_RETURN(hipSuccess);
  }

  HIP_RETURN(l->EnumerateKernels(kernels, numKernels));
}

hipError_t hipKernelGetLibrary(hipLibrary_t* library, hipKernel_t kernel) {
  HIP_INIT_API(hipKernelGetLibrary, library, kernel);
  if (library == nullptr || kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if (!hip::PlatformState::Instance().GetFunctionLibrary(kernel, library)) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  HIP_RETURN(hipSuccess);
}

hipError_t hipKernelGetName(const char** name, hipKernel_t kernel) {
  HIP_INIT_API(hipKernelGetName, name, kernel);
  if (name == nullptr || kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  hipLibrary_t library;
  if (!hip::PlatformState::Instance().GetFunctionLibrary(kernel, &library)) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  auto l = reinterpret_cast<hip::LibraryContainer*>(library);
  auto ret = l->GetKernelName(name, kernel);

  HIP_RETURN(ret);
}

hipError_t hipKernelGetParamInfo(hipKernel_t kernel, size_t paramIndex, size_t* paramOffset,
                                 size_t* paramSize ) {
  HIP_INIT_API(hipKernelGetParamInfo, kernel, paramIndex, paramOffset, paramSize);
  if (kernel == nullptr || paramOffset == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (!hip::PlatformState::Instance().IsValidFuncHandle(kernel)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  const auto* const d_kernel = hip::asKernel(reinterpret_cast<hipFunction_t>(kernel));
  const amd::KernelSignature& signature = d_kernel->signature();
  if (paramIndex >= signature.numParameters()) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  const amd::KernelParameterDescriptor& desc = signature.at(paramIndex);
  *paramOffset = desc.offset_;
  if (paramSize != nullptr) {
    *paramSize = desc.size_;
  }
  HIP_RETURN(hipSuccess);
}

hipError_t hipKernelGetAttribute(int* pi, hipFunction_attribute attrib, hipKernel_t kernel,
                                 hipDevice_t dev) {
  HIP_INIT_API(hipKernelGetAttribute, pi, attrib, kernel, dev);
  if (pi == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if (kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  if (dev < 0 || static_cast<size_t>(dev) >= hip::g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }


  // Load code object for the target device if not already loaded
  hipFunction_t target_kernel = nullptr;
  hipError_t status = GetFunctionFromKernel(&target_kernel, kernel, dev);
  if (status != hipSuccess) {
    HIP_RETURN(status);
  }

  const auto* const d_kernel = hip::asKernel(target_kernel);
  const auto& device = *hip::g_devices[dev]->devices()[0];

  auto* dev_kernel = d_kernel->getDeviceKernel(device);
  if (dev_kernel == nullptr) {
    HIP_RETURN(hipErrorMissingConfiguration);
  }
  const auto* wrkGrpInfoPtr = dev_kernel->workGroupInfo();
  if (wrkGrpInfoPtr == nullptr) {
    HIP_RETURN(hipErrorMissingConfiguration);
  }
  const auto& wrkGrpInfo = *wrkGrpInfoPtr;

  switch (attrib) {
    case HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
      *pi = static_cast<int>(wrkGrpInfo.size_);
      break;
    case HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
      *pi = static_cast<int>(wrkGrpInfo.localMemSize_);
      break;
    case HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
      *pi = static_cast<int>(wrkGrpInfo.constMemSize_ - 1);
      break;
    case HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
      *pi = static_cast<int>(wrkGrpInfo.privateMemSize_);
      break;
    case HIP_FUNC_ATTRIBUTE_NUM_REGS:
      *pi = static_cast<int>(wrkGrpInfo.usedVGPRs_);
      break;
    case HIP_FUNC_ATTRIBUTE_PTX_VERSION:
    case HIP_FUNC_ATTRIBUTE_BINARY_VERSION:
      *pi = device.isa().versionMajor() * 10 + device.isa().versionMinor();
      break;
    case HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA:
      *pi = 0;
      break;
    case HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
      *pi = wrkGrpInfo.kernelPreferredShmemCarveout_;
      break;
    case HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
      *pi = wrkGrpInfo.kernelMaxDynamicSharedSizeBytes_;
      break;
    case HIP_FUNC_ATTRIBUTE_CLUSTER_DIM_MUST_BE_SET:
      *pi = wrkGrpInfo.hasClusterAttr_;
      break;
    case HIP_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH:
    case HIP_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT:
    case HIP_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH: {
      const int index = attrib - HIP_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH;
      *pi = wrkGrpInfo.hasClusterAttr_ && wrkGrpInfo.clusterSize_[index] != 0
                ? static_cast<int>(wrkGrpInfo.clusterSize_[index])
                : wrkGrpInfo.runtimeClusterSize_[index];
      break;
    }
    case HIP_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED:
      *pi = wrkGrpInfo.nonPortableClusterSizeAllowed_;
      break;
    case HIP_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE:
      *pi = wrkGrpInfo.clusterSchedulingPolicyPreference_;
      break;
    default:
      HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(hipSuccess);
}

hipError_t hipKernelSetAttribute(hipFunction_attribute attrib, int value, hipKernel_t kernel,
                                 hipDevice_t dev) {
  HIP_INIT_API(hipKernelSetAttribute, attrib, value, kernel, dev);

  if (kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  if (dev < 0 || static_cast<size_t>(dev) >= hip::g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  // Load code object for the target device if not already loaded
  hipFunction_t targetKernel = nullptr;
  hipError_t status = GetFunctionFromKernel(&targetKernel, kernel, dev);
  if (status != hipSuccess) {
    HIP_RETURN(status);
  }

  amd::Kernel* d_kernel = hip::asKernel(targetKernel);
  device::Kernel* deviceKernel =
      const_cast<device::Kernel*>(d_kernel->getDeviceKernel(*hip::g_devices[dev]->devices()[0]));
  if (deviceKernel == nullptr) {
    HIP_RETURN(hipErrorMissingConfiguration);
  }

  device::Kernel::WorkGroupInfo* wrkGrpInfo = deviceKernel->workGroupInfo();

  if (wrkGrpInfo == nullptr) {
    HIP_RETURN(hipErrorMissingConfiguration);
  }

  switch (attrib) {
    case HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
    case HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
    case HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
    case HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
    case HIP_FUNC_ATTRIBUTE_NUM_REGS:
    case HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA:
    case HIP_FUNC_ATTRIBUTE_PTX_VERSION:
    case HIP_FUNC_ATTRIBUTE_BINARY_VERSION:
      HIP_RETURN(hipErrorInvalidValue);
      break;
    case HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
      if ((value < 0) || (static_cast<size_t>(value) >
                          (wrkGrpInfo->availableLDSSize_ - wrkGrpInfo->localMemSize_))) {
        HIP_RETURN(hipErrorInvalidValue);
      }
      wrkGrpInfo->kernelMaxDynamicSharedSizeBytes_ = value;
      if (!wrkGrpInfo->hasFuncMaxDynamicSharedSize_) {
        wrkGrpInfo->maxDynamicSharedSizeBytes_ = value;
      }
      break;
    case HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
      break;
    default:
      HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(hipSuccess);
}

hipError_t hipKernelSetAttributeForDevice(hipKernel_t kernel, hipFuncAttribute attr, int value,
                                          int device) {
  HIP_INIT_API(hipKernelSetAttributeForDevice, kernel, attr, value, device);

  if (kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }
  if (device < 0 || static_cast<size_t>(device) >= hip::g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  switch (attr) {
    case hipFuncAttributeMaxDynamicSharedMemorySize:
    case hipFuncAttributePreferredSharedMemoryCarveout:
    case hipFuncAttributeRequiredClusterWidth:
    case hipFuncAttributeRequiredClusterHeight:
    case hipFuncAttributeRequiredClusterDepth:
    case hipFuncAttributeNonPortableClusterSizeAllowed:
    case hipFuncAttributeClusterSchedulingPolicyPreference:
      break;
    default:
      HIP_RETURN(hipErrorInvalidValue);
  }

  // Load code object for the target device if not already loaded
  hipFunction_t target_kernel = nullptr;
  hipError_t status = GetFunctionFromKernel(&target_kernel, kernel, device);
  if (status == hipErrorInvalidHandle) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }
  if (status != hipSuccess) {
    HIP_RETURN(status);
  }

  amd::Kernel* amd_kernel = hip::asKernel(target_kernel);
  const amd::Device& amd_device = *hip::g_devices[device]->devices()[0];
  amd::device::Kernel* device_kernel =
      const_cast<amd::device::Kernel*>(amd_kernel->getDeviceKernel(amd_device));
  if (device_kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  amd::device::Kernel::WorkGroupInfo* work_group_info = device_kernel->workGroupInfo();

  switch (attr) {
    case hipFuncAttributeMaxDynamicSharedMemorySize: {
      const size_t maximum = work_group_info->availableLDSSize_ - work_group_info->localMemSize_;
      if (value < 0 || static_cast<size_t>(value) > maximum) {
        HIP_RETURN(hipErrorInvalidValue);
      }
      work_group_info->kernelMaxDynamicSharedSizeBytes_ = value;
      if (!work_group_info->hasFuncMaxDynamicSharedSize_) {
        work_group_info->maxDynamicSharedSizeBytes_ = value;
      }
      break;
    }
    case hipFuncAttributePreferredSharedMemoryCarveout:
      if (value < -1 || value > 100) {
        HIP_RETURN(hipErrorInvalidValue);
      }
      work_group_info->kernelPreferredShmemCarveout_ = value;
      if (!work_group_info->hasFuncPreferredShmemCarveout_) {
        work_group_info->groupMemCarveout_ = value;
        // override whatever setting we had in coarseMemCarveout_
        work_group_info->coarseMemCarveout_ = hipFuncCachePreferNone;
      }
      break;
    case hipFuncAttributeRequiredClusterWidth:
    case hipFuncAttributeRequiredClusterHeight:
    case hipFuncAttributeRequiredClusterDepth: {
      if (value < 0) {
        HIP_RETURN(hipErrorInvalidValue);
      }
      const int index = attr - hipFuncAttributeRequiredClusterWidth;
      if (work_group_info->hasClusterAttr_ && work_group_info->clusterSize_[index] != 0) {
        if (value != static_cast<int>(work_group_info->clusterSize_[index])) {
          HIP_RETURN(hipErrorInvalidValue);
        }
      } else {
        work_group_info->runtimeClusterSize_[index] = value;
      }
      break;
    }
    case hipFuncAttributeNonPortableClusterSizeAllowed:
      work_group_info->nonPortableClusterSizeAllowed_ = value;
      break;
    case hipFuncAttributeClusterSchedulingPolicyPreference:
      if (value < hipClusterSchedulingPolicyDefault ||
          value > hipClusterSchedulingPolicyLoadBalancing) {
        HIP_RETURN(hipErrorInvalidValue);
      }
      work_group_info->clusterSchedulingPolicyPreference_ = value;
      break;
    default:
      HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(hipSuccess);
}

hipError_t hipKernelSetCacheConfig(hipKernel_t kernel, hipFuncCache_t config, hipDevice_t device)
{
  HIP_INIT_API(hipKernelSetCacheConfig, kernel, config, device);
  hipError_t status = hipSuccess;

  if (kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }

  if (device < 0 || static_cast<size_t>(device) >= hip::g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  hipLibrary_t library = nullptr;
  if (!hip::PlatformState::Instance().GetFunctionLibrary(kernel, &library)) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }

  // Load code object for the target device if not already loaded
  hipFunction_t targetKernel = nullptr;
  status = GetFunctionFromKernel(&targetKernel, kernel, device);
  if (status != hipSuccess) {
    HIP_RETURN(status);
  }

  amd::Kernel* amdKernel = hip::asKernel(targetKernel);
  const amd::Device& amdDevice = *hip::g_devices[device]->devices()[0];
  amd::device::Kernel* deviceKernel =
      const_cast<amd::device::Kernel*>(amdKernel->getDeviceKernel(amdDevice));
  if (deviceKernel == nullptr) {
    HIP_RETURN(hipErrorInvalidDeviceFunction);
  }

  device::Kernel::WorkGroupInfo* wrkGrpInfo = deviceKernel->workGroupInfo();

  if (wrkGrpInfo == nullptr) {
    HIP_RETURN(hipErrorMissingConfiguration);
  }

  switch (config) {
  case hipFuncCachePreferNone:
  case hipFuncCachePreferShared:
  case hipFuncCachePreferL1:
  case hipFuncCachePreferEqual:
    wrkGrpInfo->coarseMemCarveout_ = static_cast<uint32_t>(config);
    break;
  default:
    status = hipErrorInvalidValue;
  }

  HIP_RETURN(status);
}

hipError_t hipKernelGetFunction(hipFunction_t* pFunc, hipKernel_t kernel) {
  HIP_INIT_API(hipKernelGetFunction, pFunc, kernel);

  if (pFunc == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (kernel == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  HIP_RETURN(GetFunctionFromKernel(pFunc, kernel, hip::ihipGetDevice()));
}
}  // namespace hip
