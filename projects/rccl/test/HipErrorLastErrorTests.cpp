/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// HIP failures injected through the public API must reach ncclGetLastError(), which is what rccl-tests prints
// after "unhandled cuda error". Each test is isolated: the injections hide devices or leave HIP errors behind.

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>

#include "common/ProcessIsolatedTestRunner.hpp"
#include "gtest/gtest.h"

namespace RcclUnitTesting
{

namespace
{
// Returns the reason this host cannot run the test, or "" when it can.
// GTEST_SKIP() must be issued by the caller: it expands to a bare return.
std::string gpuSkipReason()
{
    int count = 0;
    if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
    {
        (void)hipGetLastError();
        return "no HIP device";
    }
    return "";
}

// Read from sysfs rather than from RCCL, so the skip cannot depend on the code under test. RCCL's default
// discovery counts a GPU as on the fabric when its ualink node reports UALoE or UALLink, active or ready.
std::string fabricSkipReason(int dev)
{
    char busId[32] = "";
    if(hipDeviceGetPCIBusId(busId, sizeof(busId), dev) != hipSuccess)
    {
        (void)hipGetLastError();
        return "no PCI bus ID for GPU " + std::to_string(dev);
    }
    std::string bdf(busId);
    std::transform(bdf.begin(), bdf.end(), bdf.begin(), [](unsigned char c) { return std::tolower(c); });
    auto readAttr = [&bdf](const char* attr) {
        std::ifstream file("/sys/bus/pci/devices/" + bdf + "/ualink/" + attr);
        std::string value;
        file >> value;
        return value;
    };
    const std::string type = readAttr("link_type");
    const std::string state = readAttr("accel_state");
    if((type == "UALoE" || type == "UALLink") && (state == "active" || state == "ready")) return "";
    return "GPU " + std::to_string(dev) + " (" + bdf + ") is not on an active UALoE/UALLink fabric (link_type '" +
           type + "', accel_state '" + state + "')";
}

// The start of rcclCudaErrorHandler's message; the file, line and any fabric note follow.
std::string hipFailurePrefix(hipError_t err, const char* call)
{
    return "HIP failure " + std::to_string(static_cast<int>(err)) + " '" + hipGetErrorString(err) + "' from " +
           call + " at ";
}

// Fails ncclMemAlloc on device 0 with a request no GPU can satisfy, and returns the last error.
std::string lastErrorAfterOversizedAlloc()
{
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    EXPECT_EQ(hipSetDevice(0), hipSuccess);
    EXPECT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);
    void* ptr = nullptr;
    EXPECT_EQ(ncclMemAlloc(&ptr, totalBytes * 64), ncclUnhandledCudaError);
    EXPECT_EQ(ptr, nullptr);
    return ncclGetLastError(nullptr);
}
} // namespace

// No GPU needed: with every device hidden, the first HIP call in ncclMemAlloc fails.
TEST(HipErrorLastError, NoVisibleDeviceNamesTheFailingCall)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "HipErrorLastError.NoVisibleDeviceNamesTheFailingCall",
        []() {
#if ROCM_VERSION >= 70000
            const char* firstCall = "hipGetDevice(&cudaDev)";
#else
            // Below ROCm 7.0, ncclMemAlloc has no VMM path and starts with hipMalloc.
            const char* firstCall = "hipMalloc(ptr, size)";
#endif
            void* ptr = nullptr;
            EXPECT_EQ(ncclMemAlloc(&ptr, 1 << 20), ncclUnhandledCudaError);
            const std::string msg = ncclGetLastError(nullptr);
            EXPECT_EQ(msg.rfind(hipFailurePrefix(hipErrorNoDevice, firstCall), 0), 0u) << msg;
            EXPECT_NE(msg.find(" at allocator.cc:"), std::string::npos) << msg;
            EXPECT_EQ(msg.find("[fabric"), std::string::npos) << msg;
        },
        {{"HIP_VISIBLE_DEVICES", "-1"}});
}

// NCCL_CUMEM_ENABLE=0 keeps ncclMemAlloc on hipMalloc, whose failure goes through CUDACHECK.
TEST(HipErrorLastError, OutOfMemoryNamesTheFailingCall)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "HipErrorLastError.OutOfMemoryNamesTheFailingCall",
        []() {
            if(auto reason = gpuSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
            const std::string msg = lastErrorAfterOversizedAlloc();
            EXPECT_EQ(msg.rfind(hipFailurePrefix(hipErrorOutOfMemory, "hipMalloc(ptr, size)"), 0), 0u) << msg;
            EXPECT_NE(msg.find(" at allocator.cc:"), std::string::npos) << msg;
        },
        {{"NCCL_CUMEM_ENABLE", "0"}});
}

// Comm init caches the fabric state, so on a UALoE GPU the failure carries it. Nothing changed in between.
TEST(HipErrorLastError, AfterCommInitAFabricGpuAddsItsFabricState)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "HipErrorLastError.AfterCommInitAFabricGpuAddsItsFabricState",
        []() {
            if(auto reason = gpuSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
            int dev = 0;
            if(auto reason = fabricSkipReason(dev); !reason.empty()) GTEST_SKIP() << reason;
            ncclComm_t comm = nullptr;
            ASSERT_EQ(ncclCommInitAll(&comm, 1, &dev), ncclSuccess);
            char busId[32] = "";
            ASSERT_EQ(hipDeviceGetPCIBusId(busId, sizeof(busId), dev), hipSuccess);

            const std::string msg = lastErrorAfterOversizedAlloc();
            EXPECT_EQ(msg.rfind(hipFailurePrefix(hipErrorOutOfMemory, "hipMalloc(ptr, size)"), 0), 0u) << msg;
            EXPECT_NE(msg.find(std::string(" [fabric ") + busId + ": state "), std::string::npos) << msg;
            EXPECT_NE(msg.find(", unchanged since init]"), std::string::npos) << msg;
            EXPECT_EQ(ncclCommDestroy(comm), ncclSuccess);
        },
        {{"NCCL_CUMEM_ENABLE", "0"}});
}

TEST(HipErrorLastError, FabricCheckOffAddsNoFabricState)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "HipErrorLastError.FabricCheckOffAddsNoFabricState",
        []() {
            if(auto reason = gpuSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
            int dev = 0;
            // Off the fabric there is no note to suppress, so the check below would pass without the parameter.
            if(auto reason = fabricSkipReason(dev); !reason.empty()) GTEST_SKIP() << reason;
            ncclComm_t comm = nullptr;
            ASSERT_EQ(ncclCommInitAll(&comm, 1, &dev), ncclSuccess);
            const std::string msg = lastErrorAfterOversizedAlloc();
            EXPECT_EQ(msg.rfind(hipFailurePrefix(hipErrorOutOfMemory, "hipMalloc(ptr, size)"), 0), 0u) << msg;
            EXPECT_EQ(msg.find("[fabric"), std::string::npos) << msg;
            EXPECT_EQ(ncclCommDestroy(comm), ncclSuccess);
        },
        {{"NCCL_CUMEM_ENABLE", "0"}, {"RCCL_FABRIC_CHECK_ON_ERROR", "0"}});
}

// Baseline: an argument error is a WARN, which reached ncclGetLastError() before HIP failures did.
TEST(HipErrorLastError, InvalidDeviceReachesLastErrorAsBefore)
{
    RUN_ISOLATED_TEST("HipErrorLastError.InvalidDeviceReachesLastErrorAsBefore", []() {
        if(auto reason = gpuSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
        int count = 0;
        ASSERT_EQ(hipGetDeviceCount(&count), hipSuccess);
        ncclComm_t comm = nullptr;
        EXPECT_EQ(ncclCommInitAll(&comm, 1, &count), ncclInvalidArgument);
        const std::string msg = ncclGetLastError(nullptr);
        EXPECT_EQ(msg, "Invalid device " + std::to_string(count) + " (totalnDev=" + std::to_string(count) + ")");
    });
}

} // namespace RcclUnitTesting
