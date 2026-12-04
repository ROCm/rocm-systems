// MIT License
//
// Copyright (c) 2023-2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/rocprofiler-sdk/buffer.hpp"
#include "lib/common/units.hpp"

#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>

#include <gtest/gtest.h>

#include <pthread.h>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <typeinfo>
#include <vector>

TEST(rocprofiler_lib, buffer)
{
    namespace buffer = ::rocprofiler::buffer;
    namespace common = ::rocprofiler::common;

    // other tests in this binary may have allocated buffers already: destroying a buffer frees
    // its slot but does not shrink the registry, so check the change in size
    const auto initial_size = buffer::get_buffers()->size();
    auto       buffer_id    = buffer::allocate_buffer();

    EXPECT_TRUE(buffer_id) << "failed to allocate buffer";
    EXPECT_GT(buffer_id->handle, 0);
    EXPECT_TRUE(buffer::is_valid_buffer_id(*buffer_id)) << "id=" << buffer_id->handle;
    ASSERT_EQ(buffer::get_buffers()->size(), initial_size + 1)
        << "incorrect number of buffers created";

    // get pointer to buffer
    auto* buffer_v = buffer::get_buffer(*buffer_id);
    ASSERT_NE(buffer_v, nullptr) << "get_buffer returned a nullptr. id=" << buffer_id->handle;
    EXPECT_EQ(buffer_v->buffer_id, buffer_id->handle);

    buffer_v->watermark = common::units::get_page_size();
    EXPECT_EQ(buffer_v->get_internal_buffer().get_num_record_headers(), 0);

    EXPECT_TRUE(buffer_v->get_internal_buffer().allocate(sizeof(rocprofiler_buffer_id_t)));

    EXPECT_EQ(buffer_v->get_internal_buffer().capacity(), common::units::get_page_size());

    auto data = *buffer_id;
    buffer_v->emplace(1, 1, data);

    EXPECT_EQ(buffer_v->get_internal_buffer().get_num_record_headers(), 1);

    auto flush_status = buffer::flush(*buffer_id, true);
    EXPECT_EQ(flush_status, ROCPROFILER_STATUS_SUCCESS);

    auto destroy_status = rocprofiler_destroy_buffer(*buffer_id);
    EXPECT_EQ(destroy_status, ROCPROFILER_STATUS_SUCCESS);
}

namespace
{
void
collect_records(rocprofiler_context_id_t,
                rocprofiler_buffer_id_t,
                rocprofiler_record_header_t** headers,
                size_t                        num_headers,
                void*                         data,
                uint64_t)
{
    auto* values = static_cast<std::vector<uint64_t>*>(data);
    for(size_t i = 0; i < num_headers; ++i)
        values->emplace_back(*static_cast<uint64_t*>(headers[i]->payload));
}
}  // namespace

TEST(rocprofiler_lib, buffer_blocking_flush_after_busy_flush)
{
    namespace buffer = ::rocprofiler::buffer;
    namespace common = ::rocprofiler::common;

    auto buffer_id = buffer::allocate_buffer();
    ASSERT_TRUE(buffer_id);
    auto* buff = buffer::get_buffer(*buffer_id);
    ASSERT_NE(buff, nullptr);
    for(size_t i = 0; i < buff->buffers.size(); ++i)
        ASSERT_TRUE(buff->get_internal_buffer(i).allocate(common::units::get_page_size()));
    buff->watermark = common::units::get_page_size();

    auto delivered      = std::vector<uint64_t>{};
    buff->callback      = collect_records;
    buff->callback_data = &delivered;

    // record 1 lands in half 0
    uint64_t first = 1;
    buff->emplace(1, 1, first);

    // a non-blocking (watermark) flush races a writer holding half 0: it returns BUSY after
    // switching the active half to 1, without flushing half 0
    buff->syncer.at(0).test_and_set();
    EXPECT_EQ(buffer::flush(*buffer_id, false), ROCPROFILER_STATUS_ERROR_BUFFER_BUSY);
    buff->syncer.at(0).clear();

    // record 2 lands in the active half 1
    uint64_t second = 2;
    buff->emplace(1, 1, second);

    // the tool's final blocking flush delivers both records, oldest first
    EXPECT_EQ(buffer::flush(*buffer_id, true), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(delivered, (std::vector<uint64_t>{1, 2}));
    for(size_t i = 0; i < buff->buffers.size(); ++i)
        EXPECT_TRUE(buff->get_internal_buffer(i).is_empty()) << "records left in half " << i;

    EXPECT_EQ(rocprofiler_destroy_buffer(*buffer_id), ROCPROFILER_STATUS_SUCCESS);
}
