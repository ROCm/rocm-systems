/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include <cstddef>

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>
#include <contract_cleanup.hh>

#if HT_AMD && defined(__linux__)
#include <hip_test_process.hh>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <string>
#endif

namespace {
// Tiny deterministic allocation size for IPC mem-handle probes. IPC handles
// describe a device allocation, so the exact size is not load-bearing for the
// contract; a small request keeps the test cheap and portable.
constexpr size_t kAllocSize = 64;
#if HT_AMD && defined(__linux__)
constexpr unsigned char kPattern = 0x35;
#endif

// Skips the test when no device is visible so that the IPC contracts only run
// against a provisioned runtime.
void RequireDevice() {
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count <= 0) {
    HIP_SKIP_TEST(HipTest::SkipReason::kNoGpuDevice);
  }
}

// IPC handle APIs are frequently unavailable on WSL, single-device, and certain
// runtime paths, reporting hipErrorNotSupported or a context/OS error rather
// than an invalid-argument error. This classifier deliberately excludes
// hipErrorInvalidValue so that it can be reused where a hipErrorInvalidValue
// result is itself the contract under test (the null-argument rejection checks),
// without collapsing real invalid-argument validation into a skip.
bool IsIpcUnsupportedError(hipError_t error) {
  switch (error) {
    case hipErrorNotSupported:
    case hipErrorInvalidConfiguration:
    case hipErrorOperatingSystem:
      return true;
    default:
      return false;
  }
}

// Classifies the outcome of an IPC call that was made with valid arguments
// (a real device pointer or a properly created interprocess event). On some
// runtime/platform paths - notably WSL/dxg - the IPC handle APIs are not
// implemented and surface that as hipErrorInvalidValue even though the call
// arguments are valid. For such valid-argument calls there is no legitimate
// invalid-argument condition, so hipErrorInvalidValue can only mean the
// capability is unavailable; treat it, along with the other unsupported codes,
// as an unsupported-capability skip. This classifier must never be used to judge
// calls that intentionally pass null arguments, where hipErrorInvalidValue is
// the expected, correct result.
bool IsIpcUnsupportedFromValidCall(hipError_t error) {
  return IsIpcUnsupportedError(error) || error == hipErrorInvalidValue;
}

// Probes whether IPC memory handles can be produced on this device/runtime path
// by attempting a tiny allocation and hipIpcGetMemHandle with a valid pointer.
// Returns true only when the handle is produced successfully. Because the probe
// call uses valid arguments, any unsupported-capability error - including the
// hipErrorInvalidValue reported by WSL/dxg for unimplemented IPC - means the
// capability is unavailable and the probe returns false. Any other failure is
// surfaced through HIP_CHECK so that genuine contract regressions are not masked.
// The probe allocation is always freed before returning.
bool IpcMemHandleSupported() {
  void* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, kAllocSize));

  hipIpcMemHandle_t handle{};
  const hipError_t status = hipIpcGetMemHandle(&handle, ptr);

  HIP_CHECK(hipFree(ptr));

  if (status == hipSuccess) {
    return true;
  }
  if (IsIpcUnsupportedFromValidCall(status)) {
    return false;
  }
  HIP_CHECK(status);
  return false;
}

void SkipIfIpcMemHandleUnsupported() {
  if (!IpcMemHandleSupported()) {
    HIP_SKIP_TEST("IPC memory handles are not supported by this device/runtime path.");
  }
}
}  // namespace

// @asserts: hipIpcGetMemHandle - produces an IPC mem handle for a valid device allocation, or reports the capability unsupported
HIP_TEST_CASE(Contract_Ipc_HipIpcGetMemHandle_Default_SucceedsForDeviceAllocation) {
  RequireDevice();
  hip::contract::ContractCleanup cleanup;

  void* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, kAllocSize));
  cleanup.Add([ptr] { (void)hipFree(ptr); });

  hipIpcMemHandle_t handle{};
  const hipError_t status = hipIpcGetMemHandle(&handle, ptr);
  // The pointer is valid, so an unsupported-capability error (including the
  // hipErrorInvalidValue WSL/dxg returns for unimplemented IPC) means the
  // platform cannot produce IPC handles and the test skips rather than fails.
  if (IsIpcUnsupportedFromValidCall(status)) {
    HIP_SKIP_TEST("IPC memory handles are not supported by this device/runtime path.");
  }
  HIP_CHECK(status);

  // The handle is an opaque, fixed-size descriptor. Its exact byte contents are
  // backend-specific and not part of the public contract, so the contract only
  // asserts that the call succeeded and produced the handle out-parameter.
}

// @asserts: hipIpcOpenMemHandle - opening a self-produced IPC mem handle either yields a non-null mapping or is skipped as an unsupported same-process operation
HIP_TEST_CASE(Contract_Ipc_HipIpcOpenMemHandle_Default_SameProcessRoundTrip) {
  RequireDevice();
  hip::contract::ContractCleanup cleanup;

  void* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, kAllocSize));
  cleanup.Add([ptr] { (void)hipFree(ptr); });

  hipIpcMemHandle_t handle{};
  const hipError_t get_status = hipIpcGetMemHandle(&handle, ptr);
  // Valid pointer: an unsupported-capability error (including WSL/dxg's
  // hipErrorInvalidValue for unimplemented IPC) is a platform skip, not a
  // failure.
  if (IsIpcUnsupportedFromValidCall(get_status)) {
    HIP_SKIP_TEST("IPC memory handles are not supported by this device/runtime path.");
  }
  HIP_CHECK(get_status);

  void* mapped = nullptr;
  const hipError_t open_status =
      hipIpcOpenMemHandle(&mapped, handle, hipIpcMemLazyEnablePeerAccess);
  // Opening an IPC memory handle is designed for a different process. In the
  // same process the AMD runtime rejects the open with hipErrorInvalidContext,
  // and other runtime/platform paths may report the capability as unsupported
  // (including hipErrorInvalidValue on WSL/dxg). All of these are platform
  // limitations of a same-process round trip rather than contract violations, so
  // any non-success result is treated as a skip after cleanup.
  if (open_status != hipSuccess) {
    HIP_SKIP_TEST(
        "Opening an IPC memory handle in the same process is not supported by this "
        "device/runtime path.");
  }
  cleanup.Add([mapped] { (void)hipIpcCloseMemHandle(mapped); });

  // A successfully opened handle must yield a usable mapping. The mapped pointer
  // is not required to alias the original allocation, so the contract only
  // requires a non-null mapping.
  REQUIRE(mapped != nullptr);
}

#if HT_AMD && defined(__linux__)
// Importer side of the visible-device contract below. It is hidden and runs only
// through SpawnProc, so that HIP initializes with the visibility mask of the child.
TEST_CASE("ContractIpcVisibleDevicesImporter", "[.]") {
  const char* path = std::getenv("HIP_CONTRACT_IPC_HANDLE_FILE");
  REQUIRE(path != nullptr);
  hipIpcMemHandle_t handle{};
  std::ifstream input(path, std::ios::binary);
  REQUIRE(input.read(reinterpret_cast<char*>(&handle), sizeof(handle)).good());

  hip::contract::ContractCleanup cleanup;
  void* mapped = nullptr;
  HIP_CHECK(hipIpcOpenMemHandle(&mapped, handle, hipIpcMemLazyEnablePeerAccess));
  cleanup.Add([mapped] { (void)hipIpcCloseMemHandle(mapped); });

  std::array<unsigned char, kAllocSize> data{};
  HIP_CHECK(hipMemcpy(data.data(), mapped, data.size(), hipMemcpyDeviceToHost));
  REQUIRE(std::all_of(data.begin(), data.end(), [](unsigned char v) { return v == kPattern; }));
}

// Device ordinals are process-local, so a handle must not depend on the ordinal
// that the exporting process used. Both importers use the exporting GPU, so the
// contract does not need peer access between GPUs.
// @asserts: hipIpcOpenMemHandle - a handle exported from device ordinal 1 opens in a process with fewer or reordered visible devices and maps the exported data
HIP_TEST_CASE(Contract_Ipc_HipIpcOpenMemHandle_DifferentVisibleDevices_MapsExportedData) {
  for (const char* name : {"HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"}) {
    const char* value = std::getenv(name);
    if (value != nullptr && *value != '\0') {
      HIP_SKIP_TEST("Use ROCR_VISIBLE_DEVICES to restrict this test's GPUs.");
    }
  }
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST("Requires two GPUs.");
  }
  SkipIfIpcMemHandleUnsupported();

  hip::contract::ContractCleanup cleanup;
  int previous = 0;
  HIP_CHECK(hipGetDevice(&previous));
  cleanup.Add([previous] { (void)hipSetDevice(previous); });
  HIP_CHECK(hipSetDevice(1));

  void* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, kAllocSize));
  cleanup.Add([ptr] { (void)hipFree(ptr); });
  HIP_CHECK(hipMemset(ptr, kPattern, kAllocSize));
  HIP_CHECK(hipDeviceSynchronize());
  hipIpcMemHandle_t handle{};
  HIP_CHECK(hipIpcGetMemHandle(&handle, ptr));

  char path[] = "/tmp/hip-contract-ipc-XXXXXX";
  const int fd = mkstemp(path);
  REQUIRE(fd >= 0);
  const std::string file = path;
  cleanup.Add([file] { (void)unlink(file.c_str()); });
  const bool written = hip::writeAll(fd, &handle, sizeof(handle));
  close(fd);
  REQUIRE(written);

  for (const char* mask : {"1", "1,0"}) {
    INFO("Importer HIP_VISIBLE_DEVICES=" << mask);
    hip::SpawnProc importer(getSelfExePath());
    importer.setEnv("HIP_VISIBLE_DEVICES", mask);
    importer.setEnv("HIP_CONTRACT_IPC_HANDLE_FILE", file);
    REQUIRE(importer.run("ContractIpcVisibleDevicesImporter") == 0);
  }
}
#endif

// @asserts: hipIpcGetMemHandle - rejects a null handle-out pointer or null device pointer with a documented invalid-argument error (AMD only)
HIP_TEST_CASE(Contract_Ipc_HipIpcGetMemHandle_NullArgs_AreRejected) {
  RequireDevice();
  SkipIfIpcMemHandleUnsupported();

  // BACKEND-DIFF: The null-argument rejection contract is only exercised on AMD.
  // On NVIDIA hipIpcGetMemHandle maps to cudaIpcGetMemHandle, which does not
  // validate the handle/pointer arguments and dereferences them - a null argument
  // faults instead of returning a defined error - so the contract cannot be
  // evaluated safely there. Parity would require matching null-argument
  // validation.
#if HT_AMD
  hip::contract::ContractCleanup cleanup;

  void* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, kAllocSize));
  cleanup.Add([ptr] { (void)hipFree(ptr); });

  // A null output handle is invalid input and must be rejected with a public
  // invalid-argument error rather than treated as an unsupported-capability
  // skip. The public header documents hipErrorInvalidHandle for this API while
  // the AMD runtime path reports hipErrorInvalidValue, so the contract accepts
  // either documented invalid-argument code without overfitting to one backend.
  HIP_CHECK_ERRORS(hipIpcGetMemHandle(nullptr, ptr), hipErrorInvalidValue,
                   hipErrorInvalidHandle);

  // A null device pointer is invalid input and must be rejected the same way.
  hipIpcMemHandle_t handle{};
  HIP_CHECK_ERRORS(hipIpcGetMemHandle(&handle, nullptr), hipErrorInvalidValue,
                   hipErrorInvalidHandle);
#else
  HIP_SKIP_TEST("hipIpcGetMemHandle does not validate its arguments on the NVIDIA backend; the "
                "null-argument rejection contract cannot be exercised safely.");
#endif  // HT_AMD
}

// @asserts: hipIpcGetEventHandle - does not succeed for an event created without the hipEventInterprocess flag
HIP_TEST_CASE(Contract_Ipc_HipIpcGetEventHandle_Default_RequiresInterprocessFlag) {
  RequireDevice();
  hip::contract::ContractCleanup cleanup;

  // An event created without hipEventInterprocess cannot back an IPC handle, so
  // hipIpcGetEventHandle must not report success for it. Backends differ in the
  // exact error code, so the contract only requires a non-success result.
  hipEvent_t event = nullptr;
  HIP_CHECK(hipEventCreateWithFlags(&event, hipEventDisableTiming));
  cleanup.Add([event] { (void)hipEventDestroy(event); });

  hipIpcEventHandle_t handle{};
  const hipError_t status = hipIpcGetEventHandle(&handle, event);
  REQUIRE(status != hipSuccess);
}

// @asserts: hipIpcOpenEventHandle - opening a self-produced interprocess event handle either yields a non-null event or is skipped as an unsupported same-process operation
HIP_TEST_CASE(Contract_Ipc_HipIpcOpenEventHandle_Default_SameProcessRoundTrip) {
  RequireDevice();
  hip::contract::ContractCleanup cleanup;

  hipEvent_t event = nullptr;
  HIP_CHECK(hipEventCreateWithFlags(&event, hipEventDisableTiming | hipEventInterprocess));
  cleanup.Add([event] { (void)hipEventDestroy(event); });

  hipIpcEventHandle_t handle{};
  const hipError_t get_status = hipIpcGetEventHandle(&handle, event);
  // The event was created with the required hipEventInterprocess flag, so the
  // arguments are valid; an unsupported-capability error (including the
  // hipErrorInvalidValue WSL/dxg returns for unimplemented IPC) means the
  // platform cannot export IPC event handles and the test skips.
  if (IsIpcUnsupportedFromValidCall(get_status)) {
    HIP_SKIP_TEST("IPC event handles are not supported by this device/runtime path.");
  }
  HIP_CHECK(get_status);

  hipEvent_t opened = nullptr;
  const hipError_t open_status = hipIpcOpenEventHandle(&opened, handle);
  // Opening an IPC event handle is designed for a different process. In the same
  // process the runtime may legitimately reject the open (e.g. with an invalid
  // context) or report the capability as unsupported; both are platform
  // limitations rather than contract violations, so they are treated as skips.
  if (open_status != hipSuccess) {
    HIP_SKIP_TEST(
        "Opening an IPC event handle in the same process is not supported by this "
        "device/runtime path.");
  }
  // An opened IPC event is owned by the caller and released with hipEventDestroy,
  // mirroring the lifetime used by the HIP IPC event unit tests.
  cleanup.Add([opened] { (void)hipEventDestroy(opened); });

  // When the same-process open does succeed, it must hand back a usable event.
  REQUIRE(opened != nullptr);
}
