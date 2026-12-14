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

#include "hipIpcHandleHex.hh"
#include "hipIpcMemHandleTest.hh"

namespace {

bool checkHipResult(hipError_t actual, const char* operation, hipError_t expected = hipSuccess) {
  if (actual == expected) {
    return true;
  }
  std::fprintf(stderr, "%s: expected %s (%d), got %s (%d)\n", operation, hipGetErrorName(expected),
               static_cast<int>(expected), hipGetErrorName(actual), static_cast<int>(actual));
  return false;
}

bool openHandle(void** ptr, hipIpcMemHandle_t handle, const char* operation,
                hipError_t expected = hipSuccess) {
  return checkHipResult(hipIpcOpenMemHandle(ptr, handle, hipIpcMemLazyEnablePeerAccess), operation,
                        expected);
}

bool checkPointerType(const void* ptr, const char* operation, hipMemoryType expected) {
  hipPointerAttribute_t attributes{};
  if (!checkHipResult(hipPointerGetAttributes(&attributes, ptr), operation)) {
    return false;
  }
  if (attributes.type != expected) {
    std::fprintf(stderr, "%s: expected memory type %d, got %d\n", operation,
                 static_cast<int>(expected), static_cast<int>(attributes.type));
    return false;
  }
  return true;
}

bool checkReferenceCounting(void* first, void* second) {
  if (first != second) {
    std::fprintf(stderr, "Expected both opens to return the same pointer, got %p and %p\n", first,
                 second);
    return false;
  }

  // An unregistered address can still return hipSuccess; the type tells us if it is mapped.
  return checkHipResult(hipIpcCloseMemHandle(first), "hipIpcCloseMemHandle (first close)") &&
         checkPointerType(second, "hipPointerGetAttributes (after first close)",
                          hipMemoryTypeDevice) &&
         checkHipResult(hipIpcCloseMemHandle(second), "hipIpcCloseMemHandle (final close)") &&
         checkPointerType(second, "hipPointerGetAttributes (after final close)",
                          hipMemoryTypeUnregistered);
}

bool openInTwoContexts(hipIpcMemHandle_t handle, int device) {
  void* first{};
  hipCtx_t firstContext{};
  hipCtx_t secondContext{};
  hipCtx_t current{};
  if (!openHandle(&first, handle, "hipIpcOpenMemHandle (first context)") ||
      !checkHipResult(hipCtxGetCurrent(&firstContext), "hipCtxGetCurrent (first context)") ||
      !checkHipResult(hipCtxCreate(&secondContext, 0, device), "hipCtxCreate (second context)") ||
      !checkHipResult(hipCtxGetCurrent(&current), "hipCtxGetCurrent (second context)")) {
    return false;
  }
  if (firstContext == nullptr || secondContext == nullptr || current != secondContext) {
    std::fprintf(stderr, "Could not establish the importing contexts\n");
    return false;
  }

  void* second{};
  if (firstContext == secondContext) {
#if defined(__HIP_PLATFORM_AMD__)
    // hipCtxCreate can retain AMD's primary context, making this a same-context reopen.
    return openHandle(&second, handle, "hipIpcOpenMemHandle (aliased context)") &&
           checkReferenceCounting(first, second) &&
           checkHipResult(hipCtxDestroy(secondContext), "hipCtxDestroy (aliased context)");
#else
    std::fprintf(stderr, "Expected hipCtxCreate to return a distinct importing context\n");
    return false;
#endif
  }

  return openHandle(&second, handle, "hipIpcOpenMemHandle (second context)",
                    hipErrorInvalidResourceHandle) &&
         checkHipResult(hipCtxDestroy(secondContext), "hipCtxDestroy (second context)") &&
         checkHipResult(hipIpcCloseMemHandle(first), "hipIpcCloseMemHandle (first context)");
}

bool closeReferenceCounting(hipIpcMemHandle_t handle) {
  void* first{};
  void* second{};
  return openHandle(&first, handle, "hipIpcOpenMemHandle (first open)") &&
         openHandle(&second, handle, "hipIpcOpenMemHandle (second open)") &&
         checkReferenceCounting(first, second);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: %s <open-in-two-contexts|close-reference-counting> <device-id>\n",
                 argv[0]);
    return EXIT_FAILURE;
  }

  using HipTest::IpcMemHandleScenario;
  using HipTest::ipcMemHandleScenarioArg;
  const std::string scenario(argv[1]);
  const bool testOpen =
      scenario == ipcMemHandleScenarioArg(IpcMemHandleScenario::openInTwoContexts);
  if (!testOpen &&
      scenario != ipcMemHandleScenarioArg(IpcMemHandleScenario::closeReferenceCounting)) {
    std::fprintf(stderr, "Unknown IPC scenario: '%s'\n", argv[1]);
    return EXIT_FAILURE;
  }

  char* end{};
  errno = 0;
  const long device = std::strtol(argv[2], &end, 10);
  if (end == argv[2] || *end != '\0' || errno == ERANGE || device < 0 ||
      device > std::numeric_limits<int>::max()) {
    std::fprintf(stderr, "Invalid device ID: '%s'\n", argv[2]);
    return EXIT_FAILURE;
  }

  const char* ipcHandle = std::getenv("HIP_IPC_HANDLE");
  const std::string hex = ipcHandle == nullptr ? "" : ipcHandle;
  constexpr auto kHandleHexSize = 2 * sizeof(hipIpcMemHandle_t{}.reserved);
  if (hex.size() != kHandleHexSize ||
      hex.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
    std::fprintf(stderr, "HIP_IPC_HANDLE must contain %zu hexadecimal digits\n", kHandleHexSize);
    return EXIT_FAILURE;
  }
  const auto handle = hexToIpcHandle<hipIpcMemHandle_t>(hex);

  const int deviceId = static_cast<int>(device);
  if (!checkHipResult(hipSetDevice(deviceId), "hipSetDevice")) {
    return EXIT_FAILURE;
  }

  if (testOpen) {
    return openInTwoContexts(handle, deviceId) ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  return closeReferenceCounting(handle) ? EXIT_SUCCESS : EXIT_FAILURE;
}
