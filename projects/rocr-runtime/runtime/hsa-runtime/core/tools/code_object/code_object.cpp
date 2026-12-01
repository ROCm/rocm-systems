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

#if defined(__linux__)

#include "core/tools/code_object/memfd_publisher.hpp"

#include <atomic>
#include <cstdio>
#include <new>

#include <pthread.h>

namespace rocr {
namespace core {
namespace tools {
namespace {

std::atomic<CodeObjectPublisher*> g_publisher = nullptr;

CodeObjectPublisher& GlobalPublisher();

void PrepareFork() { GlobalPublisher().PrepareFork(); }
void ParentFork() { GlobalPublisher().ParentFork(); }
void ChildFork() { GlobalPublisher().ChildFork(); }

CodeObjectPublisher& GlobalPublisher() {
  // HIP finalization can call hsa_shut_down after function-local statics are destroyed.
  static auto* publisher = [] {
    auto* instance = new CodeObjectPublisher();
    g_publisher.store(instance);
    return instance;
  }();
  static const bool fork_hooks_registered = [] {
    return pthread_atfork(PrepareFork, ParentFork, ChildFork) == 0;
  }();
  (void)fork_hooks_registered;
  return *publisher;
}

void CodeObjectLoad(const hsa_tools_code_object_load_t* record) {
  if (record == nullptr) return;
  try {
    GlobalPublisher().Load(*record);
  } catch (const std::bad_alloc&) {
    GlobalPublisher().AllocationFailure();
    std::fprintf(stderr, "Failed to publish code object: out of memory\n");
  }
}

void CodeObjectUnload(const void* key) {
  try {
    GlobalPublisher().Unload(key);
  } catch (const std::bad_alloc&) {
    GlobalPublisher().AllocationFailure();
    std::fprintf(stderr, "Failed to publish code object unload: out of memory\n");
  }
}

__attribute__((destructor)) void LibraryCleanup() { CleanupCodeObjectPublisher(); }

}  // namespace

void InitializeCodeObjectPublisher() {
  if (!GlobalPublisher().Start())
    std::fprintf(stderr, "Failed to start code-object memfd publisher\n");
}

void ShutdownCodeObjectPublisher() { GlobalPublisher().Shutdown(); }

void InstallCodeObjectTool(ToolsApiTable* tools_api) {
  if (tools_api == nullptr) return;
  tools_api->code_object_load_fn = CodeObjectLoad;
  tools_api->code_object_unload_fn = CodeObjectUnload;
}

void CleanupCodeObjectPublisher() {
  if (auto* publisher = g_publisher.load()) publisher->Stop();
}

}  // namespace tools
}  // namespace core
}  // namespace rocr

#else

namespace rocr {
namespace core {
namespace tools {

void InitializeCodeObjectPublisher() {}
void ShutdownCodeObjectPublisher() {}
void InstallCodeObjectTool(ToolsApiTable* tools_api) {
  if (tools_api == nullptr) return;
  tools_api->code_object_load_fn = nullptr;
  tools_api->code_object_unload_fn = nullptr;
}
void CleanupCodeObjectPublisher() {}

}  // namespace tools
}  // namespace core
}  // namespace rocr

#endif
