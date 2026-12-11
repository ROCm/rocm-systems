/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "stream.h"

#include <mutex>

namespace hipFile {

class MStream : public IStream {
public:
    MStream()
    {
        // Most tests use a stream that can't be held on a wait value. A test that needs a slot sets its
        // own expectation.
        EXPECT_CALL(*this, signalSlot)
            .Times(::testing::AnyNumber())
            .WillRepeatedly(::testing::Return(nullptr));
        // The mock has nothing to allocate.
        EXPECT_CALL(*this, ensureAsyncBuffer).Times(::testing::AnyNumber());
        EXPECT_CALL(*this, ensureSignalSlot).Times(::testing::AnyNumber());
    }
    MOCK_METHOD(hipStream_t, getHipStream, (), (const, override));
    MOCK_METHOD(hipDevice_t, getHipDevice, (), (const, override));
    MOCK_METHOD(bool, fixedBufferOffset, (), (const, override));
    MOCK_METHOD(bool, fixedFileOffset, (), (const, override));
    MOCK_METHOD(bool, fixedIOSize, (), (const, override));
    MOCK_METHOD(bool, pageAligned, (), (const, override));
    MOCK_METHOD(std::unique_lock<std::mutex>, getLock, (), (override));
    MOCK_METHOD(void *, asyncBufferHostPtr, (), (const, override));
    MOCK_METHOD(void *, asyncBufferDevPtr, (), (const, override));
    MOCK_METHOD(size_t, asyncBufferSize, (), (const, override));
    MOCK_METHOD(uint64_t *, signalSlot, (), (const, override));
    MOCK_METHOD(uint64_t, nextSignalTarget, (), (override));
    MOCK_METHOD(void, ensureAsyncBuffer, (size_t transfer_size), (override));
    MOCK_METHOD(void, ensureSignalSlot, (), (override));
};

}
