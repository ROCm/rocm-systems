// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include <inc/hsa_api_trace.h>

#include <atomic>

namespace {
void (*previous_load)(const hsa_tools_code_object_load_t*) = nullptr;
void (*previous_unload)(const void*) = nullptr;

void WrappedLoad(const hsa_tools_code_object_load_t* record);
void WrappedUnload(const void* key);
}  // namespace

extern "C" {
std::atomic<uint32_t> rocr_code_object_wrapper_loads{0};
std::atomic<uint32_t> rocr_code_object_wrapper_unloads{0};
}

namespace {
void WrappedLoad(const hsa_tools_code_object_load_t* record) {
  rocr_code_object_wrapper_loads.fetch_add(1, std::memory_order_relaxed);
  if (previous_load != nullptr) previous_load(record);
}

void WrappedUnload(const void* key) {
  rocr_code_object_wrapper_unloads.fetch_add(1, std::memory_order_relaxed);
  if (previous_unload != nullptr) previous_unload(key);
}
}  // namespace

extern "C" bool OnLoad(HsaApiTable* table, uint64_t, uint64_t, const char* const*) {
  if (table == nullptr || table->tools_ == nullptr) return false;
  previous_load = table->tools_->code_object_load_fn;
  previous_unload = table->tools_->code_object_unload_fn;
  table->tools_->code_object_load_fn = WrappedLoad;
  table->tools_->code_object_unload_fn = WrappedUnload;
  return true;
}
