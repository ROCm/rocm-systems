/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <atomic>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "hip_code_object.hpp"

namespace hip {
// An abstract Library container.
//
// Owns a hip::DynCO under the hood; all kernel/global/managed lookups delegate
// to the DynCO so that hipModuleGet* and hipLibraryGet* share a single
// implementation of code-object symbol resolution.
class LibraryContainer {
 public:
  // Create from pointer
  explicit LibraryContainer(const char* code_object);  // from pointer
  // Create from file
  explicit LibraryContainer(const std::string &file_name);  // deep copy from file
  ~LibraryContainer();

  // Load and build the library
  hipError_t BuildIt();

  // Get the total Kernel count in Library
  size_t KernelCount();

  // Return the public kernel handle, which stays the same across devices.
  hipError_t GetKernel(hipKernel_t* k, const std::string& name);
  // Load the device's module if needed and return the function for this library kernel.
  hipError_t GetFunctionForKernel(hipFunction_t* function, hipKernel_t kernel, int device);

  // Enumerate atmost maxKernels kernel handles in this library
  hipError_t EnumerateKernels(hipKernel_t* k, unsigned int maxKernels);
  hipError_t GetKernelName(const char** name, hipKernel_t kernel);

  // Variable lookups for hipLibraryGetGlobal / hipLibraryGetManaged
  hipError_t GetGlobal(const std::string& name, void** dptr, size_t* bytes);
  hipError_t GetManaged(const std::string& name, void** dptr, size_t* bytes);

  // Return the library-owned module for the current device.
  hipError_t GetModule(hipModule_t* module);

 private:
  LibraryContainer() = delete;
  LibraryContainer(const LibraryContainer&) = delete;
  LibraryContainer(const LibraryContainer&&) = delete;
  LibraryContainer& operator=(const LibraryContainer&) = delete;
  LibraryContainer& operator=(const LibraryContainer&&) = delete;

  // Load the requested device's module on first use. The library must already be built.
  hipError_t EnsureDeviceLoaded(int device);

  struct KernelDeleter {
    void operator()(amd::Kernel* kernel) const;
  };
  // Existing code expects hipKernel_t to point to amd::Kernel. This is a stable public handle
  // built from one loaded module. Device-specific APIs replace it with that device's actual kernel.
  using KernelHandle = std::unique_ptr<amd::Kernel, KernelDeleter>;

  std::mutex lib_mutex_;
  std::atomic_bool built_ = false;
  std::string filename_;              // empty when loading from image
  const char* input_image_ = nullptr; // caller-owned image, used only when filename_ is empty
  std::vector<char> image_storage_;   // image copy needed for lazy-load of secondary devices
  std::unique_ptr<hip::DynCO> dynco_;
  // Module handles registered with PlatformState, indexed by device.
  std::vector<hipModule_t> registered_modules_;
  // Public kernel handles by name, stable across device switches.
  std::map<std::string, KernelHandle> kernels_;
};
}  // namespace hip
