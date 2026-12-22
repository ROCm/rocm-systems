/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hip_internal.hpp"
#include "hip_fatbin.hpp"
#include "device/device.hpp"
#include "hip_code_object.hpp"

#include <atomic>
#include <unordered_set>

namespace hip_impl {

hipError_t ihipOccupancyMaxActiveBlocksPerMultiprocessor(
    int* maxBlocksPerCU, int* numBlocksPerGrid, int* bestBlockSize, const amd::Device& device,
    hipFunction_t func, int inputBlockSize, size_t dynamicSMemSize, bool bCalcPotentialBlkSz);
}  // namespace hip_impl

namespace hip {
class PlatformState {
 public:
  hipError_t Init();

  // Dynamic Code Objects functions
  hipError_t LoadModule(hipModule_t* module, const char* fname, const void* image = nullptr);
  hipError_t UnloadModule(hipModule_t hmod);

  //! Publishes a library-owned DynCO under its module handle so the
  //! hipModuleGet*() functions can use handle returned by hipLibraryGetModule().
  hipError_t RegisterLibraryModule(hipModule_t hmod, hip::DynCO* dynCO, int device_id);
  void UnregisterLibraryModule(hipModule_t hmod);

  //! Tracks kernel handles from creation to release, so IsValidFuncHandle() can
  //! reject a pointer that never came from the runtime.
  void RegisterFuncHandle(const void* hfunc) {
    std::scoped_lock lock(funcHandleLock_);
    funcHandles_.insert(hfunc);
  }

  void UnregisterFuncHandle(const void* hfunc) {
    std::scoped_lock lock(funcHandleLock_);
    funcHandles_.erase(hfunc);
  }

  bool IsValidFuncHandle(const void* hfunc) {
    std::scoped_lock lock(funcHandleLock_);
    return funcHandles_.find(hfunc) != funcHandles_.end();
  }

  hipError_t GetDynFunc(hipFunction_t* hfunc, hipModule_t hmod, const char* func_name);
  hipError_t GetFuncCount(unsigned int* count, hipModule_t hmod);
  hipError_t EnumerateFunctions(hipFunction_t* functions, unsigned int numFunctions,
                                hipModule_t hmod);
  hipError_t GetDynGlobalVar(const char* hostVar, hipModule_t hmod, hipDeviceptr_t* dev_ptr,
                             size_t* size_ptr);
  hipError_t GetDynTexRef(const char* hostVar, hipModule_t hmod, textureReference** texRef);

  hipError_t RegisterTexRef(textureReference* texRef, hipModule_t hmod, std::string name);
  hipError_t GetDynTexGlobalVar(textureReference* texRef, hipDeviceptr_t* dev_ptr,
                                size_t* size_ptr);

  // Singleton instance
  static PlatformState& Instance() {
    if (platform_ == nullptr) {
      // __hipRegisterFatBinary() will call this when app starts, thus
      // there is no multiple entry issue here.
      platform_ = new PlatformState();
    }
    return *platform_;
  }

  // Load hip dynamic library
  void* GetDynamicLibraryHandle();
  void SetDynamicLibraryHandle(void* handle);

  // Exec Functions
  void SetupArgument(const void* arg, size_t size, size_t offset);
  void ConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem, hipStream_t stream);
  void PopExec(ihipExec_t& exec);

  // Logging lock accessor
  std::recursive_mutex& GetLogLock() { return lg_lock_; }

  // Friend functions for logging access
  friend hipError_t hipExtEnableLogging();
  friend hipError_t hipExtDisableLogging();
  friend hipError_t hipExtSetLoggingParams(size_t log_level, size_t log_size, size_t log_mask);

  inline bool RegisterLibraryFunction(const hipKernel_t f, const hipLibrary_t l) {
    std::scoped_lock lock(funcHandleLock_);
    const bool inserted = library_functions_.try_emplace(f, l).second;
    if (inserted && library_functions_.size() == 1) {
      has_library_kernels_.store(true, std::memory_order_release);
    }
    return inserted;
  }

  inline bool UnregisterLibraryFunction(const hipKernel_t f) {
    std::scoped_lock lock(funcHandleLock_);
    const bool removed = library_functions_.erase(f) > 0;
    if (removed && library_functions_.empty()) {
      has_library_kernels_.store(false, std::memory_order_release);
    }
    return removed;
  }

  inline bool GetFunctionLibrary(const hipKernel_t f, hipLibrary_t* lib) {
    if (!has_library_kernels_.load(std::memory_order_acquire)) {
      return false;
    }
    std::scoped_lock lock(funcHandleLock_);
    return GetFunctionLibraryLocked(f, lib);
  }

  //! Returns whether the handle is valid and sets *library to its owning library, if any.
  bool LookupFuncHandle(hipKernel_t handle, hipLibrary_t* library) {
    std::scoped_lock lock(funcHandleLock_);
    *library = nullptr;
    return GetFunctionLibraryLocked(handle, library) || funcHandles_.count(handle) != 0;
  }

  hip::StatCO& StatCO() { return statCO_; }  //!< Static Code object var
  bool IsInitialized() const { return initialized_; }

 private:
  PlatformState() : statCO_(*this), log_level_(0), log_size_(0), log_mask_(0) {}
  ~PlatformState() {}

  //! Caller must hold funcHandleLock_.
  bool GetFunctionLibraryLocked(hipKernel_t kernel, hipLibrary_t* library) const {
    auto it = library_functions_.find(kernel);
    if (it == library_functions_.end()) {
      return false;
    }
    *library = it->second;
    return true;
  }

  //! Remove all the texture references associated with the module
  void RemoveTexRefs(hipModule_t hmod);

  std::recursive_mutex lock_;       //!< Guards PlatformState globals
  std::recursive_mutex lg_lock_;    //!< Lock for logging operations
  static PlatformState* platform_;  //!< Singleton instance

  // Identifies which API is responsible for destroying the module's DynCO.
  enum class ModuleOwner {
    Standalone,  //!< PlatformState destroys it through hipModuleUnload
    Library,     //!< LibraryContainer destroys it through hipLibraryUnload
  };

  // Information needed to dispatch a module API to the correct code object and device.
  struct ModuleEntry {
    hip::DynCO* code_object;  //!< DynCO containing this device's loaded module
    int device_id;  //!< Ordinal of the module's device, which may not be the current device.
    ModuleOwner owner;
  };
  // A library uses one DynCO for modules loaded on several devices. Each hipModule_t names one
  // device's module, so several entries may share code_object; device_id selects that module and
  // owner decides whether hipModuleUnload or hipLibraryUnload destroys it.
  std::unordered_map<hipModule_t, ModuleEntry> module_registry_;
  //! Guards funcHandles_ and library_functions_. Kept separate from module teardown.
  std::mutex funcHandleLock_;
  std::unordered_set<const void*> funcHandles_;
  hip::StatCO statCO_;              //!< Static Code object var
  bool initialized_{false};         //!< Platform initialization state
  //! Texture reference map: texRef -> (module, name)
  std::unordered_map<textureReference*, std::pair<hipModule_t, std::string>> texRef_map_;
  void* dynamicLibraryHandle_{nullptr};  //!< Handle to dynamic library
  //! Library function map: kernel -> library
  std::unordered_map<hipKernel_t, hipLibrary_t> library_functions_;
  // Updated under funcHandleLock_ so driver launches can skip the lock when the map is empty.
  std::atomic_bool has_library_kernels_{false};
  size_t log_level_;  //!< Logging level
  size_t log_size_;   //!< Logging buffer size
  size_t log_mask_;   //!< Logging mask
};
}  // namespace hip
