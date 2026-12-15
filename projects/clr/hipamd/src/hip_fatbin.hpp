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

#include <atomic>
#include <optional>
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

  // Device Id bounds check
  inline void DeviceIdCheck(const int device_id) const {
    guarantee(device_id >= 0, "Invalid DeviceId less than 0");
    guarantee(static_cast<size_t>(device_id) < dev_programs_.size(),
              "Invalid DeviceId, greater than no of device programs!");
  }

  // Getter Methods
  amd::Program* GetProgram(int device_id) const {
    DeviceIdCheck(device_id);
    return dev_programs_[device_id].program_;
  }

  hipModule_t Module(int device_id) const {
    return reinterpret_cast<hipModule_t>(as_cl(GetProgram(device_id)));
  }

  //! Returns the lock for this fatbinary access
  std::recursive_mutex& FatBinaryLock() { return fb_lock_; }

 private:
  struct DeviceProgram : public amd::EmbeddedObject {
    amd::Program* program_ = nullptr;
    std::optional<hipError_t> init_status_;
  };

  void ReleaseImageAndFile();

  std::string fname_;  //!< File name
  size_t foffset_;     //!< File Offset where the fat binary is present.

  // When loaded from a file, image_ is the mmap address; fd is closed once
  // ExtractFatBinaryUsingCOMGR has dup'd it for every per-device handoff.
  const void* image_;  //!< Image
  size_t image_size_;  //!< Mapped image size (only valid when image_mapped_ is true)
  bool image_mapped_;  //!< flag to detect if image is mapped

  // Only used for FBs where image is directly passed
  std::string uri_;  //!< Uniform resource indicator

  // Kpack parameters for split device code binaries (nullopt for normal fat binaries)
  std::optional<KpackParams> kpack_params_;

  std::vector<DeviceProgram> dev_programs_;
  std::recursive_mutex fb_lock_;  //!< Guards program initialization and kernel creation.

  std::unordered_set<const void*> code_obj_allocations_;  //!< Track allocations for code objects
};

// Compiler registration cookies identify these slots, which can be read before taking sclock_.
using FatBinarySlot = std::atomic<FatBinaryInfo*>;

};  // namespace hip

#endif  // HIP_FAT_BINARY_HPP
