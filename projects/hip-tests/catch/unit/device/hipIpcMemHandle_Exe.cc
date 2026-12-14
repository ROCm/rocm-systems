/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

#include "hipIpcHandleHex.hh"

namespace {

void checkHipResult(hipError_t actual, const char* operation, hipError_t expected = hipSuccess) {
  if (actual == expected) {
    return;
  }
  std::fprintf(stderr, "%s: expected %s (%d), got %s (%d)\n", operation, hipGetErrorName(expected),
               static_cast<int>(expected), hipGetErrorName(actual), static_cast<int>(actual));
  std::exit(EXIT_FAILURE);
}

// The standalone importer does not link Catch2.
#define HIP_CHECK(call) checkHipResult((call), #call)
#define HIP_CHECK_ERROR(call, expected) checkHipResult((call), #call, (expected))

void checkPointerType(const void* ptr, const char* operation, hipMemoryType expected) {
  hipPointerAttribute_t attributes{};
  checkHipResult(hipPointerGetAttributes(&attributes, ptr), operation);
  if (attributes.type != expected) {
    std::fprintf(stderr, "%s: expected memory type %d, got %d\n", operation,
                 static_cast<int>(expected), static_cast<int>(attributes.type));
    std::exit(EXIT_FAILURE);
  }
}

void checkReferenceCounting(void* first, void* second) {
  if (first != second) {
    std::fprintf(stderr, "Expected both opens to return the same pointer, got %p and %p\n", first,
                 second);
    std::exit(EXIT_FAILURE);
  }

  // The two opens hold separate references to one mapping. It must survive the first close
  // and be released on the final close. Check the memory type because hipPointerGetAttributes
  // can succeed even after the mapping is gone.
  HIP_CHECK(hipIpcCloseMemHandle(first));
  checkPointerType(second, "hipPointerGetAttributes (after first close)", hipMemoryTypeDevice);
  HIP_CHECK(hipIpcCloseMemHandle(second));
  checkPointerType(second, "hipPointerGetAttributes (after final close)", hipMemoryTypeUnregistered);
}

void openInTwoContexts(hipIpcMemHandle_t handle, int device) {
  void* first{};
  hipCtx_t firstContext{};
  hipCtx_t secondContext{};
  hipCtx_t current{};
  HIP_CHECK(hipIpcOpenMemHandle(&first, handle, hipIpcMemLazyEnablePeerAccess));
  HIP_CHECK(hipCtxGetCurrent(&firstContext));
  HIP_CHECK(hipCtxCreate(&secondContext, 0, device));
  HIP_CHECK(hipCtxGetCurrent(&current));
  if (firstContext == nullptr || secondContext == nullptr || current != secondContext) {
    std::fprintf(stderr, "Could not establish the importing contexts\n");
    std::exit(EXIT_FAILURE);
  }

  void* second{};
#if defined(__HIP_PLATFORM_AMD__)
  // AMD's legacy context API retains the device's primary context.
  if (firstContext != secondContext) {
    std::fprintf(stderr, "Expected hipCtxCreate to retain the primary context\n");
    std::exit(EXIT_FAILURE);
  }
  HIP_CHECK(hipIpcOpenMemHandle(&second, handle, hipIpcMemLazyEnablePeerAccess));
  checkReferenceCounting(first, second);
  HIP_CHECK(hipCtxDestroy(secondContext));
#else
  if (firstContext == secondContext) {
    std::fprintf(stderr, "Expected hipCtxCreate to return a distinct importing context\n");
    std::exit(EXIT_FAILURE);
  }
  HIP_CHECK_ERROR(hipIpcOpenMemHandle(&second, handle, hipIpcMemLazyEnablePeerAccess),
                  hipErrorInvalidResourceHandle);
  HIP_CHECK(hipCtxDestroy(secondContext));
  HIP_CHECK(hipIpcCloseMemHandle(first));
#endif
}

void closeReferenceCounting(hipIpcMemHandle_t handle) {
  void* first{};
  void* second{};
  HIP_CHECK(hipIpcOpenMemHandle(&first, handle, hipIpcMemLazyEnablePeerAccess));
  HIP_CHECK(hipIpcOpenMemHandle(&second, handle, hipIpcMemLazyEnablePeerAccess));
  checkReferenceCounting(first, second);
}

}  // namespace

int main(int argc, char** argv) {
  const bool createContext = argc == 3 && std::string_view{argv[2]} == "--create-context";
  if (argc != 2 && !createContext) {
    std::fprintf(stderr,
                 "Usage: %s <device-id> [--create-context]\n"
                 "Default: reopen in the same context and verify reference counting.\n"
                 "  --create-context  Call hipCtxCreate on the same device between opens.\n"
                 "                    Check rejection in a distinct context or reference\n"
                 "                    counting if the primary context is retained.\n",
                 argv[0]);
    return EXIT_FAILURE;
  }

  char* end{};
  errno = 0;
  const long device = std::strtol(argv[1], &end, 10);
  if (end == argv[1] || *end != '\0' || errno == ERANGE || device < 0 ||
      device > std::numeric_limits<int>::max()) {
    std::fprintf(stderr, "Invalid device ID: '%s'\n", argv[1]);
    return EXIT_FAILURE;
  }

  const char* ipcHandle = std::getenv("HIP_IPC_HANDLE");
  const std::string hex = ipcHandle == nullptr ? "" : ipcHandle;
  constexpr auto kHandleHexSize = 2 * sizeof(hipIpcMemHandle_t{}.reserved);
  if (hex.size() != kHandleHexSize) {
    std::fprintf(stderr, "HIP_IPC_HANDLE must be %zu characters\n", kHandleHexSize);
    return EXIT_FAILURE;
  }
  const auto handle = hexToIpcHandle<hipIpcMemHandle_t>(hex);

  const int deviceId = static_cast<int>(device);
  HIP_CHECK(hipSetDevice(deviceId));

  if (createContext) {
    openInTwoContexts(handle, deviceId);
  } else {
    closeReferenceCounting(handle);
  }
  return EXIT_SUCCESS;
}
