/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "backend.h"
#include "batch/batch.h"
#include "context.h"
#include "hipfile.h"
#include "hipfile-test.h"
#include "hipfile-warnings.h"
#include "mbackend.h"
#include "mhip.h"
#include "mmountinfo.h"
#include "mstate.h"
#include "msys.h"
#include "state.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <future>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <stdexcept>
#include <syslog.h>
#include <system_error>
#include <vector>

using namespace hipFile;
using namespace testing;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

struct HipFileDriverAdmin : public HipFileUnopened {};

// Ensure that hipFileOpen() and hipFileClose() increment and
// decrement the reference count
TEST_F(HipFileDriverAdmin, OpenClose)
{
    const int64_t N = 10;

    ASSERT_EQ(hipFileUseCount(), 0);

    for (int64_t i = 1; i <= N; i++) {
        ASSERT_EQ(hipFileDriverOpen(), HIPFILE_SUCCESS);
        ASSERT_EQ(hipFileUseCount(), i);
    }

    for (int64_t i = N; i >= 1; i--) {
        ASSERT_EQ(hipFileDriverClose(), HIPFILE_SUCCESS);
        ASSERT_EQ(hipFileUseCount(), i - 1);
    }

    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure that closing the driver when it isn't open fails and leaves the
// reference count at zero
TEST_F(HipFileDriverAdmin, CloseWithoutOpen)
{
    ASSERT_EQ(hipFileUseCount(), 0);
    ASSERT_EQ(hipFileDriverClose(), HipFileOpError(hipFileDriverNotInitialized));
    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure that decrementing a reference count of zero throws, rather than
// tearing down the driver state again
TEST_F(HipFileDriverAdmin, DecrRefCountAtZeroThrows)
{
    ASSERT_EQ(hipFileUseCount(), 0);
    ASSERT_THROW(Context<DriverState>::get()->decrRefCount(), DriverNotInitialized);
    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure that hipFileDriverClose() checks the reference count when it
// decrements it, not beforehand. The mock reports a count of one, as a
// thread sees just before another thread closes the last reference, while
// the count that it decrements is already zero.
TEST_F(HipFileDriverAdmin, CloseChecksCountWhenDecrementing)
{
    StrictMock<MDriverState> mds;

    EXPECT_CALL(mds, getRefCount).WillRepeatedly(Return(1));
    EXPECT_CALL(mds, decrRefCount).WillOnce([&mds] { mds.DriverState::decrRefCount(); });

    ASSERT_EQ(hipFileDriverClose(), HipFileOpError(hipFileDriverNotInitialized));
}

// Ensure hipFileHandleRegister() initializes the driver
// and DOES bump the reference count
TEST_F(HipFileDriverAdmin, HandleRegisterInitsDriver)
{
    StrictMock<MSys>            msys{};
    StrictMock<MLibMountHelper> mlibmounthelper{};

    hipFileHandle_t handle{};
    hipFileDescr_t  descr{};

    descr.handle.fd = 1234;
    descr.type      = hipFileHandleTypeOpaqueFD;
    descr.fs_ops    = nullptr;

    ASSERT_EQ(hipFileUseCount(), 0);
    expect_file_registration(msys, mlibmounthelper);
    ASSERT_EQ(hipFileHandleRegister(&handle, &descr), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 1);
}

// Ensure hipFileHandleRegister() handles a file descriptor
// of zero (technically a legal POSIX value) and DOES bump
// the reference count
TEST_F(HipFileDriverAdmin, HandleRegisterGoodFD)
{
    StrictMock<MSys>            msys{};
    StrictMock<MLibMountHelper> mlibmounthelper{};

    hipFileHandle_t handle{};
    hipFileDescr_t  descr{};

    descr.handle.fd = 0;
    descr.type      = hipFileHandleTypeOpaqueFD;
    descr.fs_ops    = nullptr;

    expect_file_registration(msys, mlibmounthelper);

    ASSERT_EQ(hipFileUseCount(), 0);
    ASSERT_EQ(hipFileHandleRegister(&handle, &descr), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 1);
    hipFileHandleDeregister(handle);
    ASSERT_EQ(hipFileUseCount(), 1);
}

// Ensure hipFileHandleRegister() fails when passed a negative file
// descriptor and does NOT bump the reference count
TEST_F(HipFileDriverAdmin, HandleRegisterBadFD)
{
    StrictMock<MSys>            msys{};
    StrictMock<MLibMountHelper> mlibmounthelper{};

    hipFileHandle_t handle{};
    hipFileDescr_t  descr{};

    descr.handle.fd = -1;
    descr.type      = hipFileHandleTypeOpaqueFD;

    EXPECT_CALL(msys, statx).WillOnce(Throw(std::system_error(EBADF, std::generic_category())));

    ASSERT_EQ(hipFileUseCount(), 0);
    ASSERT_NE(hipFileHandleRegister(&handle, &descr), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure hipFileHandleDeregister() does NOT bump the driver reference
// count when passed a NULL or unregistered pointer
TEST_F(HipFileDriverAdmin, HandleDeregisterDoesNotInitDriver)
{
    StrictMock<MSys>            msys{};
    StrictMock<MLibMountHelper> mlibmounthelper{};

    // Check NULL
    ASSERT_EQ(hipFileUseCount(), 0);
    hipFileHandleDeregister(nullptr);
    ASSERT_EQ(hipFileUseCount(), 0);

    // Check unregistered handle
    hipFileHandle_t handle{};

    ASSERT_EQ(hipFileUseCount(), 0);
    hipFileHandleDeregister(handle);
    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure that closing the driver will also close any open handles. This
// is checked by trying to re-register a handle, which should fail if
// the handle were still open.
TEST_F(HipFileDriverAdmin, CloseDeregistersFile)
{
    StrictMock<MSys>            msys{};
    StrictMock<MLibMountHelper> mlibmounthelper{};

    hipFileHandle_t handle{};
    hipFileDescr_t  descr{};

    descr.handle.fd = 1234;
    descr.type      = hipFileHandleTypeOpaqueFD;
    descr.fs_ops    = nullptr;

    ASSERT_EQ(hipFileUseCount(), 0);
    expect_file_registration(msys, mlibmounthelper);
    ASSERT_EQ(hipFileHandleRegister(&handle, &descr), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 1);
    ASSERT_EQ(hipFileDriverClose(), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 0);
    expect_file_registration(msys, mlibmounthelper);
    ASSERT_EQ(hipFileHandleRegister(&handle, &descr), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 1);
}

// Ensure that registering a buffer increments the driver reference
// count
TEST_F(HipFileDriverAdmin, BufRegisterInitsDriver)
{
    StrictMock<MHip> mhip;

    expect_buffer_registration(mhip, hipMemoryTypeDevice);

    ASSERT_EQ(hipFileUseCount(), 0);
    ASSERT_EQ(hipFileBufRegister(reinterpret_cast<void *>(0x1), 0, 0), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 1);
}

// Ensure that buffer deregistration does not increment the driver
// reference count (the odd error mimics cuFile)
TEST_F(HipFileDriverAdmin, BufDeregisterDoesNotInitDriver)
{
    ASSERT_EQ(hipFileUseCount(), 0);
    ASSERT_EQ(hipFileBufDeregister(nullptr), HipFileOpError(hipFileDriverClosing));
    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure that closing the driver also closes open buffers. This is
// checked by attempting to re-register a buffer, which should fail
// if it's already registered.
TEST_F(HipFileDriverAdmin, CloseDeregistersBuffer)
{
    StrictMock<MHip> mhip;

    ASSERT_EQ(hipFileUseCount(), 0);
    expect_buffer_registration(mhip, hipMemoryTypeDevice);
    ASSERT_EQ(hipFileBufRegister(reinterpret_cast<void *>(0x1), 0, 0), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 1);

    ASSERT_EQ(hipFileDriverClose(), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 0);

    expect_buffer_registration(mhip, hipMemoryTypeDevice);
    ASSERT_EQ(hipFileBufRegister(reinterpret_cast<void *>(0x1), 0, 0), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 1);
}

// Ensure hipFileReadAsync():
// * Returns hipFileInvalidValue when called w/o a driver init
// * Initializes the driver and returns a reference count of 1 (like cuFile)
TEST_F(HipFileDriverAdmin, ReadAsyncInitsDriver)
{
    ASSERT_EQ(hipFileReadAsync(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
              HipFileOpError(hipFileInvalidValue));
    ASSERT_EQ(hipFileUseCount(), 1);
}

// Ensure hipFileWriteAsync():
// * Returns hipFileInvalidValue when called w/o a driver init
// * Initializes the driver and returns a reference count of 1 (like cuFile)
TEST_F(HipFileDriverAdmin, WriteAsyncInitsDriver)
{
    // Error value matches cuFile
    ASSERT_EQ(hipFileWriteAsync(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
              HipFileOpError(hipFileInvalidValue));
    ASSERT_EQ(hipFileUseCount(), 1);
}

// Ensure hipFileRead():
// * Returns -1 (like cuFile) when called w/o a driver init
// * Does NOT initialize the driver and returns a reference count of 0
TEST_F(HipFileDriverAdmin, ReadDoesNotInitsDriver)
{
    ASSERT_EQ(hipFileRead(nullptr, nullptr, 0, 0, 0), -1);
    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure hipFileWrite():
// * Returns -1 (like cuFile) when called w/o a driver init
// * Does NOT initialize the driver and returns a reference count of 0
TEST_F(HipFileDriverAdmin, WriteDoesNotInitDriver)
{
    ASSERT_EQ(hipFileWrite(nullptr, nullptr, 0, 0, 0), -1);
    ASSERT_EQ(hipFileUseCount(), 0);
}

namespace {

// A DriverState whose backends are mocks
struct DriverStateWithMockBackends : public DriverState {
    MOCK_METHOD(std::vector<std::shared_ptr<Backend>>, getBackends, (), (const, override));
};

}

// Ensure that when a backend's teardown throws, hipFileDriverClose():
// * Logs the error
// * Still tears down the other backends
// * Succeeds and leaves a reference count of 0
TEST_F(HipFileDriverAdmin, CloseContinuesAfterBackendTeardownError)
{
    const StrictMock<MSys>                  msys{};
    const auto                              failing_backend{std::make_shared<StrictMock<MBackend>>()};
    const auto                              backend{std::make_shared<StrictMock<MBackend>>()};
    StrictMock<DriverStateWithMockBackends> state{};
    const ContextOverride<DriverState>      co{&state};

    EXPECT_CALL(state, getBackends)
        .WillOnce(Return(std::vector<std::shared_ptr<Backend>>{failing_backend, backend}));
    EXPECT_CALL(*failing_backend, driver_state_teardown)
        .WillOnce(Throw(std::runtime_error{"teardown failed"}));
    EXPECT_CALL(msys, syslog(LOG_ERR, _));
    EXPECT_CALL(*backend, driver_state_teardown);

    ASSERT_EQ(hipFileDriverOpen(), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileDriverClose(), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure that hipFileDriverClose() tears down the driver state without
// holding its lock, so that while a backend's teardown runs:
// * Other calls don't wait for it
// * A buffer registered meanwhile goes into the new state and survives
TEST_F(HipFileDriverAdmin, RegisterDuringTeardown)
{
    StrictMock<MHip>                        mhip;
    const auto                              backend{std::make_shared<StrictMock<MBackend>>()};
    StrictMock<DriverStateWithMockBackends> state{};
    const ContextOverride<DriverState>      co{&state};
    std::promise<void>                      teardown_started;
    std::promise<void>                      teardown_released;
    auto                                    released{teardown_released.get_future()};
    void *const                             buf{reinterpret_cast<void *>(0x1)};

    EXPECT_CALL(state, getBackends).WillOnce(Return(std::vector<std::shared_ptr<Backend>>{backend}));
    EXPECT_CALL(*backend, driver_state_teardown).WillOnce([&] {
        teardown_started.set_value();
        released.wait();
    });

    ASSERT_EQ(hipFileDriverOpen(), HIPFILE_SUCCESS);
    auto closed{std::async(std::launch::async, [] { return hipFileDriverClose(); })};
    teardown_started.get_future().wait();

    // If the teardown held the lock, the registration would wait for it
    expect_buffer_registration(mhip, hipMemoryTypeDevice);
    auto       registered{std::async(std::launch::async, [buf] { return hipFileBufRegister(buf, 0, 0); })};
    const auto status{registered.wait_for(std::chrono::seconds{10})};
    teardown_released.set_value();

    ASSERT_EQ(status, std::future_status::ready);
    ASSERT_EQ(registered.get(), HIPFILE_SUCCESS);
    ASSERT_EQ(closed.get(), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 1);
    ASSERT_NE(state.getRegisteredBuffer(buf), nullptr);
}

// Ensure that closing the driver while a registered buffer is in use, as by
// in-flight I/O, doesn't log that the buffer was destroyed while in use
TEST_F(HipFileDriverAdmin, CloseWithBufferInUseDoesNotLog)
{
    StrictMock<MHip>                        mhip;
    NiceMock<MSys>                          msys{};
    StrictMock<DriverStateWithMockBackends> state{};
    const ContextOverride<DriverState>      co{&state};
    void *const                             buf{reinterpret_cast<void *>(0x1)};

    EXPECT_CALL(state, getBackends).WillOnce(Return(std::vector<std::shared_ptr<Backend>>{}));
    EXPECT_CALL(msys, syslog).Times(0);

    expect_buffer_registration(mhip, hipMemoryTypeDevice);
    ASSERT_EQ(hipFileBufRegister(buf, 0, 0), HIPFILE_SUCCESS);
    const auto in_use{state.getRegisteredBuffer(buf)};

    ASSERT_EQ(hipFileDriverClose(), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileUseCount(), 0);
}

// Ensure that closing the driver destroys its batch contexts
TEST_F(HipFileDriverAdmin, CloseDestroysBatchContexts)
{
    StrictMock<DriverStateWithMockBackends> state{};
    const ContextOverride<DriverState>      co{&state};

    EXPECT_CALL(state, getBackends).WillOnce(Return(std::vector<std::shared_ptr<Backend>>{}));

    ASSERT_EQ(hipFileDriverOpen(), HIPFILE_SUCCESS);
    const auto handle{state.createBatchContext(1)};
    ASSERT_NE(state.getBatchContext(handle), nullptr);

    ASSERT_EQ(hipFileDriverClose(), HIPFILE_SUCCESS);
    ASSERT_THROW(state.getBatchContext(handle), InvalidBatchHandle);
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
