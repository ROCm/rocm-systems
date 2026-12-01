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

#include "core/tools/code_object/code_object.hpp"

#include "core/util/utils.h"

#include <new>

extern "C" {
HSA_API amd_code_object_registry_v1 _amdgpu_code_object_registry = {};
}

namespace rocr {
namespace core {
namespace tools {
namespace {

CodeObjectRegistry& GlobalRegistry() {
  // Runtime::Unload can run from exit handlers after function-local statics are destroyed.
  static auto* registry = new CodeObjectRegistry(&_amdgpu_code_object_registry);
  return *registry;
}

// The optional rocm_hsa TraceLogging provider attaches at these two seams.
void TraceLoad(const hsa_tools_code_object_load_t&, const amd_code_object_registry_entry_v1&) {}
void TraceUnload(uint64_t) {}

void CodeObjectLoad(const hsa_tools_code_object_load_t* record) {
  if (record == nullptr) return;
  try {
    amd_code_object_registry_entry_v1 event_entry = {};
    const uint64_t load_id = GlobalRegistry().Load(*record, &event_entry);
    if (load_id != 0) TraceLoad(*record, event_entry);
  } catch (const std::bad_alloc&) {
    debug_warning("Failed to record code object load: out of memory");
  }
}

void CodeObjectUnload(const void* key) {
  try {
    const uint64_t load_id = GlobalRegistry().Unload(key);
    if (load_id != 0) TraceUnload(load_id);
  } catch (const std::bad_alloc&) {
    debug_warning("Failed to record code object unload: out of memory");
  }
}

}  // namespace

void InitializeCodeObjectRegistry(bool enabled) { GlobalRegistry().Initialize(enabled); }

void ResetCodeObjectRegistry() { GlobalRegistry().Reset(); }

void InstallCodeObjectTool(ToolsApiTable* tools_api) {
  tools_api->code_object_load_fn = CodeObjectLoad;
  tools_api->code_object_unload_fn = CodeObjectUnload;
}

}  // namespace tools
}  // namespace core
}  // namespace rocr
