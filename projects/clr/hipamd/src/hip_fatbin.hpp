/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef HIP_FAT_BINARY_HPP
#define HIP_FAT_BINARY_HPP

#include "hip/hip_runtime.h"
#include "hip/hip_runtime_api.h"
#include "hip_internal.hpp"
#include "platform/program.hpp"

#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

namespace hip {

// Fat Binary Info
class FatBinaryInfo {
 public:
  // Parameters for kpack'd (split device code) binaries
  struct KpackParams {
    const void* metadata;      //!< Msgpack metadata from .rocm_kpack_ref section
    std::string binary_path;   //!< Path to the host binary
    uint64_t bundle_index;     //!< Bundle index for multi-TU binaries (0-based)
  };

  FatBinaryInfo(const char* fname, const void* image);
  // Constructor for kpack'd (split device code) binaries
  explicit FatBinaryInfo(KpackParams kpack_params);
  ~FatBinaryInfo();

  hipError_t ExtractFatBinaryUsingCOMGR(const std::vector<hip::Device*>& devices,
                                        std::vector<char>* image_storage = nullptr);
  hipError_t ExtractKpackBinary(const std::vector<hip::Device*>& devices);
  hipError_t AddDevProgram(hip::Device* device, const void* binary_image, size_t binary_size,
                           amd::Os::FileDesc fdesc);
  hipError_t BuildProgram(const int device_id);
  void ReleaseProgram(int device_id);

  // Device Id bounds check
  inline void DeviceIdCheck(const int device_id) const {
    guarantee(device_id >= 0, "Invalid DeviceId less than 0");
    guarantee(static_cast<size_t>(device_id) < dev_programs_.size(),
              "Invalid DeviceId, greater than no of device programs!");
  }

  // Getter Methods
  amd::Program* GetProgram(int device_id) const {
    DeviceIdCheck(device_id);
    return dev_programs_[device_id].program;
  }

  hipModule_t Module(int device_id) const {
    return reinterpret_cast<hipModule_t>(as_cl(GetProgram(device_id)));
  }

  hipError_t GetModule(int device_id, hipModule_t* hmod) const {
    *hmod = Module(device_id);
    return hipSuccess;
  }

  //! Returns the lock for this fatbinary access
  std::recursive_mutex& FatBinaryLock() { return fb_lock_; }

 private:
  void ReleaseImageAndFile();

  std::string fname_;  //!< File name
  size_t foffset_;     //!< File Offset where the fat binary is present.

  const void* image_;  //!< File mapping or in-memory image.
  size_t image_size_;  //!< Length of the mapping or retained copy, zero for a borrowed pointer.
  bool image_mapped_;  //!< Only file mappings are unmapped at unload.

  // Only used for FBs where image is directly passed
  std::string uri_;  //!< Uniform resource indicator

  // Kpack parameters for split device code binaries (nullopt for normal fat binaries)
  std::optional<KpackParams> kpack_params_;

  struct DeviceProgram : public amd::EmbeddedObject {
    amd::Program* program = nullptr;
    std::vector<std::unique_ptr<char[]>> allocations;

    char* AllocateCodeObject(size_t size) {
      return allocations.emplace_back(std::unique_ptr<char[]>(new char[size])).get();
    }
  };

  std::recursive_mutex fb_lock_;  //!< Guards program creation and code object allocations.
  std::vector<DeviceProgram> dev_programs_;
  // Batch extraction and Kpack can share a code object across multiple programs.
  std::unordered_set<const void*> code_obj_allocations_;
};

};  // namespace hip

#endif  // HIP_FAT_BINARY_HPP
