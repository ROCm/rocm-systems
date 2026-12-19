/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include <hip/hip_runtime.h>

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "rocshmem/rocshmem.hpp"
#include "constmem.hpp"
#include "kernel_launchers.hpp"
#include "log.hpp"
#include "util.hpp"

namespace rocshmem {

// Kernel function pointer table — filled by rocshmem_kernel_ptrs_init() (device lib).
static KernelLaunchers s_kernels;

void rocshmem_register_kernel_ptrs(const KernelLaunchers& launchers) {
  s_kernels = launchers;
}

const KernelLaunchers& rocshmem_get_kernel_ptrs() {
  return s_kernels;
}

// Device-lib init functions — registered by an __attribute__((constructor)) in
// rocshmem_gpu.cpp (device lib) via rocshmem_register_device_init_fns().
// Both stay nullptr when the device lib is absent (bitcode-only builds).
static DeviceInitFn s_device_sym_ptrs_fn = nullptr;
static DeviceInitFn s_kernel_ptrs_fn     = nullptr;

void rocshmem_register_device_init_fns(DeviceInitFn sym_ptrs_fn, DeviceInitFn kernel_ptrs_fn) {
  s_device_sym_ptrs_fn = sym_ptrs_fn;
  s_kernel_ptrs_fn     = kernel_ptrs_fn;
}

void rocshmem_call_device_init_fns() {
  if (s_device_sym_ptrs_fn)
    s_device_sym_ptrs_fn();
  if (s_kernel_ptrs_fn)
    s_kernel_ptrs_fn();
}

// Shadow pointers for the device symbols defined in rocshmem_gpu.cpp.
// Populated once by rocshmem_device_sym_ptrs_init() (called from device lib at
// backend init time). Using stored const void* lets the host library call the
// C-API hipMemcpyToSymbol / hipGetSymbolAddress without holding a direct
// reference to the shadow variables that live in rocshmem_device.
// When the device lib is absent (bitcode-only builds), these stay nullptr and
// the hipMemcpyToSymbol calls are skipped; rocshmem_hipmodule_init() uses the
// host-side mirrors below to still initialize the loaded HSACO module.
static const void* s_ctx_sym      = nullptr;
static const void* s_world_sym    = nullptr;
static const void* s_shared_sym   = nullptr;
static const void* s_constmem_sym = nullptr;

// Host-side mirrors of the values written to device symbols.  Always updated
// alongside hipMemcpyToSymbol so rocshmem_hipmodule_init() can copy them into a
// loaded HSACO module even when the main binary has no device image.
static rocshmem_ctx_t s_ctx_host_mirror     = {nullptr, nullptr};
static rocshmem_team_t s_world_host_mirror  = ROCSHMEM_TEAM_INVALID;
static rocshmem_team_t s_shared_host_mirror = ROCSHMEM_TEAM_INVALID;
static constmem_t s_constmem_host_mirror    = {};

void rocshmem_register_device_sym_ptrs(const void* ctx_sym, const void* world_sym,
                                       const void* shared_sym, const void* constmem_sym) {
  s_ctx_sym      = ctx_sym;
  s_world_sym    = world_sym;
  s_shared_sym   = shared_sym;
  s_constmem_sym = constmem_sym;
}

__host__ void* rocshmem_get_device_ctx() {
  if (s_ctx_sym) {
    rocshmem_ctx_t ctx = {nullptr, nullptr};
    CHECK_HIP(::hipMemcpyFromSymbol(&ctx, s_ctx_sym, sizeof(rocshmem_ctx_t)));
    return ctx.ctx_opaque;
  }
  return s_ctx_host_mirror.ctx_opaque;
}

static int copy_device_symbol_to_module(const void* shadow_ptr, const char* module_symbol_name,
                                        size_t expected_size, hipModule_t module,
                                        hipStream_t stream, const char* label) {
  void* source{nullptr};
  hipError_t err = ::hipGetSymbolAddress(&source, shadow_ptr);
  if (err != hipSuccess) {
    LOG_ERROR("Failed to get address of built-in %s: %s", label, hipGetErrorString(err));
    return ROCSHMEM_ERROR;
  }
  if (source == nullptr) {
    LOG_ERROR("Built-in %s has null address", label);
    return ROCSHMEM_ERROR;
  }

  void* target{nullptr};
  size_t symbol_size{0};
  err = hipModuleGetGlobal(&target, &symbol_size, module, module_symbol_name);
  if (err != hipSuccess) {
    LOG_ERROR("Failed to get %s symbol from module: %s", label, hipGetErrorString(err));
    return ROCSHMEM_ERROR;
  }
  if (symbol_size != expected_size) {
    LOG_ERROR("Symbol size mismatch for %s. Expected %zu, got %zu", label, expected_size,
              symbol_size);
    return ROCSHMEM_ERROR;
  }

  err = hipMemcpyAsync(target, source, expected_size, hipMemcpyDeviceToDevice, stream);
  if (err != hipSuccess) {
    LOG_ERROR("Failed to copy %s to device: %s", label, hipGetErrorString(err));
    return ROCSHMEM_ERROR;
  }
  return ROCSHMEM_SUCCESS;
}

// Copy from a host-side mirror directly to a named symbol in a loaded module.
static int copy_host_mirror_to_module(const void* host_src, size_t size, const char* symbol_name,
                                      hipModule_t module, hipStream_t stream, const char* label) {
  void* target{nullptr};
  size_t symbol_size{0};
  hipError_t err = hipModuleGetGlobal(&target, &symbol_size, module, symbol_name);
  if (err != hipSuccess) {
    LOG_ERROR("Failed to get %s symbol from module: %s", label, hipGetErrorString(err));
    return ROCSHMEM_ERROR;
  }
  if (symbol_size != size) {
    LOG_ERROR("Symbol size mismatch for %s. Expected %zu, got %zu", label, size, symbol_size);
    return ROCSHMEM_ERROR;
  }
  err = hipMemcpyAsync(target, host_src, size, hipMemcpyHostToDevice, stream);
  if (err != hipSuccess) {
    LOG_ERROR("Failed to copy %s to module: %s", label, hipGetErrorString(err));
    return ROCSHMEM_ERROR;
  }
  return ROCSHMEM_SUCCESS;
}

__host__ int rocshmem_hipmodule_init(hipModule_t module, hipStream_t stream) {
  if (stream == nullptr) {
    stream = hipStreamPerThread;
  }

  if (s_ctx_sym) {
    if (copy_device_symbol_to_module(s_ctx_sym, "ROCSHMEM_CTX_DEFAULT", sizeof(rocshmem_ctx_t),
                                     module, stream, "ROCSHMEM_CTX_DEFAULT") != ROCSHMEM_SUCCESS) {
      return ROCSHMEM_ERROR;
    }
  } else {
    if (copy_host_mirror_to_module(&s_ctx_host_mirror, sizeof(rocshmem_ctx_t),
                                   "ROCSHMEM_CTX_DEFAULT", module, stream,
                                   "ROCSHMEM_CTX_DEFAULT") != ROCSHMEM_SUCCESS) {
      return ROCSHMEM_ERROR;
    }
  }

  if (s_world_sym) {
    if (copy_device_symbol_to_module(s_world_sym, "ROCSHMEM_TEAM_WORLD", sizeof(rocshmem_team_t),
                                     module, stream, "ROCSHMEM_TEAM_WORLD") != ROCSHMEM_SUCCESS) {
      return ROCSHMEM_ERROR;
    }
  } else {
    if (copy_host_mirror_to_module(&s_world_host_mirror, sizeof(rocshmem_team_t),
                                   "ROCSHMEM_TEAM_WORLD", module, stream,
                                   "ROCSHMEM_TEAM_WORLD") != ROCSHMEM_SUCCESS) {
      return ROCSHMEM_ERROR;
    }
  }

  if (s_shared_sym) {
    if (copy_device_symbol_to_module(s_shared_sym, "ROCSHMEM_TEAM_SHARED", sizeof(rocshmem_team_t),
                                     module, stream, "ROCSHMEM_TEAM_SHARED") != ROCSHMEM_SUCCESS) {
      return ROCSHMEM_ERROR;
    }
  } else {
    if (copy_host_mirror_to_module(&s_shared_host_mirror, sizeof(rocshmem_team_t),
                                   "ROCSHMEM_TEAM_SHARED", module, stream,
                                   "ROCSHMEM_TEAM_SHARED") != ROCSHMEM_SUCCESS) {
      return ROCSHMEM_ERROR;
    }
  }

  {
    void* probe{nullptr};
    size_t probe_size{0};
    if (hipModuleGetGlobal(&probe, &probe_size, module, "_ZN8rocshmem8constmemE") == hipSuccess) {
      if (s_constmem_sym) {
        copy_device_symbol_to_module(s_constmem_sym, "_ZN8rocshmem8constmemE", sizeof(constmem_t),
                                     module, stream, "constmem");
      } else {
        copy_host_mirror_to_module(&s_constmem_host_mirror, sizeof(constmem_t),
                                   "_ZN8rocshmem8constmemE", module, stream, "constmem");
      }
    } else {
      LOG_WARN(
          "constmem not in module — module does not use rocshmem "
          "device APIs that read constmem directly");
    }
  }
  return ROCSHMEM_SUCCESS;
}

__host__ void upload_constmem(const constmem_t* values) {
  s_constmem_host_mirror = *values;
  if (s_constmem_sym) {
    CHECK_HIP(
        ::hipMemcpyToSymbol(s_constmem_sym, values, sizeof(constmem_t), 0, hipMemcpyHostToDevice));
  }
}

__host__ void set_internal_ctx(rocshmem_ctx_t* ctx) {
  s_ctx_host_mirror = *ctx;
  if (s_ctx_sym) {
    CHECK_HIP(
        ::hipMemcpyToSymbol(s_ctx_sym, ctx, sizeof(rocshmem_ctx_t), 0, hipMemcpyHostToDevice));
  }
}

__host__ void set_team_world_device(rocshmem_team_t team_world) {
  s_world_host_mirror = team_world;
  if (s_world_sym) {
    CHECK_HIP(::hipMemcpyToSymbol(s_world_sym, &team_world, sizeof(rocshmem_team_t), 0,
                                  hipMemcpyHostToDevice));
  }
}

__host__ void set_team_shared_device(rocshmem_team_t team_shared) {
  s_shared_host_mirror = team_shared;
  if (s_shared_sym) {
    CHECK_HIP(::hipMemcpyToSymbol(s_shared_sym, &team_shared, sizeof(rocshmem_team_t), 0,
                                  hipMemcpyHostToDevice));
  }
}

}  // namespace rocshmem
