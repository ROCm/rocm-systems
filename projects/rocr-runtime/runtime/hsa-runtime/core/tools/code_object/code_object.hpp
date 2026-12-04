////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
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
// deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in the
//    documentation and/or other materials provided with the distribution.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#ifndef HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_CODE_OBJECT_HPP_
#define HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_CODE_OBJECT_HPP_

#include "core/tools/code_object/registry.h"
#include "inc/hsa_api_trace.h"

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace rocr {
namespace core {
namespace tools {

class CodeObjectRegistry {
 public:
  explicit CodeObjectRegistry(amd_code_object_registry_v1* storage);
  ~CodeObjectRegistry();

  CodeObjectRegistry(const CodeObjectRegistry&) = delete;
  CodeObjectRegistry& operator=(const CodeObjectRegistry&) = delete;
  CodeObjectRegistry(CodeObjectRegistry&&) = delete;
  CodeObjectRegistry& operator=(CodeObjectRegistry&&) = delete;

  // Call before any loads; retired arrays remain readable until destruction.
  void Initialize(bool enabled);
  void Reset();
  uint64_t Load(const hsa_tools_code_object_load_t& record,
                amd_code_object_registry_entry_v1* event_entry = nullptr);
  uint64_t Unload(const void* key);

 private:
  struct Allocation {
    Allocation* next;
    amd_code_object_registry_entry_v1* entries;
  };

  bool GrowLocked(amd_code_object_registry_entry_v1** entries, uint64_t* capacity);
  void BeginUpdateLocked();
  void EndUpdateLocked();

  amd_code_object_registry_v1* storage_;
  std::atomic<bool> enabled_{true};
  bool published_{false};
  uint64_t next_load_id_{1};
  Allocation* allocations_{nullptr};
  std::unordered_map<const void*, uint64_t> active_;
  std::mutex mutex_;
};

void InitializeCodeObjectRegistry(bool enabled);
void ResetCodeObjectRegistry();
void InstallCodeObjectTool(ToolsApiTable* tools_api);

}  // namespace tools
}  // namespace core
}  // namespace rocr

#endif  // HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_CODE_OBJECT_HPP_
