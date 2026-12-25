////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2020, Advanced Micro Devices, Inc. All rights reserved.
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
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include "core/inc/ipc_signal.h"

#include <algorithm>
#include <utility>

#include "core/inc/runtime.h"
#include "core/util/os.h"
#include "core/inc/exceptions.h"

namespace rocr {
namespace core {

std::mutex IPCSignal::lock_;
std::condition_variable IPCSignal::detached_;
std::map<IPCSignal::IPCHandleKey, IPCSignal*> IPCSignal::attachments_;

IPCSignal::~IPCSignal() {
  std::lock_guard<std::mutex> lock(lock_);
  auto it = attachments_.find(ipc_handle_);
  if (it != attachments_.end() && it->second == this) attachments_.erase(it);
  detached_.notify_all();
}

SharedMemory::SharedMemory(const hsa_amd_ipc_memory_t* handle, size_t len) {
  hsa_status_t err = Runtime::runtime_singleton_->IPCAttach(handle, len, 0, NULL, &ptr_);
  if (err != HSA_STATUS_SUCCESS) throw AMD::hsa_exception(err, "IPC memory attach failed.");
}

SharedMemory::SharedMemory(SharedMemory&& rhs) {
  ptr_ = rhs.ptr_;
  rhs.ptr_ = nullptr;
}

SharedMemory::~SharedMemory() {
  if (ptr_ == nullptr) return;
  auto err = Runtime::runtime_singleton_->IPCDetach(ptr_);
  assert(err == HSA_STATUS_SUCCESS && "IPC detach failed.");
}

void IPCSignal::CreateHandle(Signal* signal, hsa_amd_ipc_signal_t* ipc_handle) {
  if (!signal->isIPC())
    throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT, "Signal must be IPC enabled.");
  SharedSignal* shared = SharedSignal::Convert(Convert(signal));
  hsa_status_t err = Runtime::runtime_singleton_->IPCCreate(shared, AlignUp(sizeof(SharedSignal), os::PageSize()), ipc_handle);
  if (err != HSA_STATUS_SUCCESS) throw AMD::hsa_exception(err, "IPC memory create failed.");
}

Signal* IPCSignal::Attach(const hsa_amd_ipc_signal_t* ipc_signal_handle) {
  IPCHandleKey key;
  std::copy_n(ipc_signal_handle->handle, key.size(), key.begin());

  // Reuse an existing attachment before importing the shared memory again. The
  // underlying DRM import is not idempotent for repeated imports of the same
  // handle, while HSA signal handles are reference-counted.
  // Keep this lock across the import so two threads cannot import the same key
  // concurrently. On the dmabuf path, this also serializes other attaches and
  // destroys while IPCClientImport waits up to 10 seconds to connect and 10
  // seconds to receive the exported handle.
  std::unique_lock<std::mutex> lock(lock_);
  while (true) {
    auto it = attachments_.find(key);
    if (it == attachments_.end()) break;
    Signal* ret = Signal::DuplicateHandle(Signal::Convert(it->second));
    if (ret != nullptr) return ret;
    // Release() has removed this signal from ipcMap_, so it can no longer be
    // duplicated, but its destructor has not removed the attachment yet. Do
    // not import the same handle until that mapping is fully destroyed.
    detached_.wait(lock);
  }

  SharedMemorySignal shared(ipc_signal_handle);

  if (!(shared.signal()->IsIPC()))
    throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                             "IPC memory does not contain an IPC signal abi block.");

  hsa_signal_t handle = SharedSignal::Convert(shared.signal());

  Signal* ret = core::Signal::DuplicateHandle(handle);
  if (ret == nullptr) {
    ret = new IPCSignal(std::move(shared), key);
    attachments_.emplace(key, static_cast<IPCSignal*>(ret));
  }
  return ret;
}

}  // namespace core
}  // namespace rocr
