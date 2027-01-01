// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "internal.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>

struct rcot_session
{
    explicit rcot_session(pid_t target_pid)
    : memory{target_pid}
    {}

    rocprofiler::codeobj::target_memory memory;
};

static_assert(sizeof(rcot_code_object_t) == RCOT_CODE_OBJECT_V1_SIZE,
              "rcot v1 size must remain stable");

namespace rocprofiler::codeobj
{
namespace
{
thread_local char last_error[2048] = {};

void
clear_error()
{
    last_error[0] = '\0';
}

}  // namespace

int
fail(int status, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    (void) std::vsnprintf(last_error, sizeof(last_error), format, args);
    va_end(args);
    return status;
}
}  // namespace rocprofiler::codeobj

extern "C" int
rcot_open(pid_t pid, rcot_session_t** session)
{
    rocprofiler::codeobj::clear_error();
    if(session == nullptr || pid <= 0)
        return rocprofiler::codeobj::fail(
            RCOT_INVALID_ARGUMENT, "rcot_open requires a positive pid and an output pointer");
    *session = nullptr;

    try
    {
        auto      created = std::make_unique<rcot_session_t>(pid);
        const int status  = created->memory.open();
        if(status != RCOT_OK) return status;
        *session = created.release();
        return RCOT_OK;
    } catch(const std::bad_alloc&)
    {
        return rocprofiler::codeobj::fail(RCOT_ERROR, "out of memory opening pid %d", pid);
    } catch(...)
    {
        return rocprofiler::codeobj::fail(RCOT_ERROR, "unexpected failure opening pid %d", pid);
    }
}

extern "C" int
rcot_snapshot(rcot_session_t* session, rcot_object_cb callback, void* user)
{
    rocprofiler::codeobj::clear_error();
    if(session == nullptr || callback == nullptr)
        return rocprofiler::codeobj::fail(RCOT_INVALID_ARGUMENT,
                                          "rcot_snapshot requires a session and callback");

    try
    {
        auto registries = std::vector<uint64_t>{};
        int  status     = rocprofiler::codeobj::discover_registries(session->memory, registries);
        if(status != RCOT_OK) return status;

        auto     records           = std::vector<rocprofiler::codeobj::owned_record>{};
        uint64_t snapshot_uri_size = 0;
        bool     found_registry    = false;
        for(const uint64_t address : registries)
        {
            status = rocprofiler::codeobj::read_registry(
                session->memory, address, records, snapshot_uri_size);
            if(status == RCOT_NOT_FOUND) continue;
            if(status != RCOT_OK) return status;
            found_registry = true;
        }
        if(!found_registry)
            return rocprofiler::codeobj::fail(
                RCOT_NOT_FOUND, "pid %d has no code-object data", session->memory.pid());

        std::vector<uint8_t> bytes;
        for(auto& record : records)
        {
            rocprofiler::codeobj::fetch_bytes(session->memory, record, bytes);
            record.fields.uri = record.uri.c_str();
            callback(&record.fields, user);
            record.fields.elf = nullptr;
        }
        return RCOT_OK;
    } catch(const std::bad_alloc&)
    {
        return rocprofiler::codeobj::fail(
            RCOT_ERROR, "out of memory taking snapshot for pid %d", session->memory.pid());
    } catch(...)
    {
        return rocprofiler::codeobj::fail(
            RCOT_ERROR, "unexpected snapshot failure for pid %d", session->memory.pid());
    }
}

extern "C" int
rcot_fetch_bytes(rcot_session_t*           session,
                 const rcot_code_object_t* input,
                 rcot_object_cb            callback,
                 void*                     user)
{
    rocprofiler::codeobj::clear_error();
    if(session == nullptr || input == nullptr || callback == nullptr)
        return rocprofiler::codeobj::fail(
            RCOT_INVALID_ARGUMENT, "rcot_fetch_bytes requires a session, record, and callback");

    try
    {
        if(input->size < RCOT_CODE_OBJECT_V1_SIZE)
            return rocprofiler::codeobj::fail(
                RCOT_INVALID_ARGUMENT,
                "rcot_fetch_bytes input->size=%llu is smaller than v1 size %u",
                static_cast<unsigned long long>(input->size),
                RCOT_CODE_OBJECT_V1_SIZE);
        rocprofiler::codeobj::owned_record record;
        const size_t                       copy_size = std::min(static_cast<size_t>(input->size),
                                          static_cast<size_t>(RCOT_CODE_OBJECT_V1_SIZE));
        std::memcpy(&record.fields, input, copy_size);
        const bool has_uri = record.fields.uri != nullptr;
        if(has_uri) record.uri = record.fields.uri;
        record.fields.size     = RCOT_CODE_OBJECT_V1_SIZE;
        record.fields.reserved = 0;
        std::vector<uint8_t> bytes;
        rocprofiler::codeobj::fetch_bytes(session->memory, record, bytes);
        record.fields.uri = has_uri ? record.uri.c_str() : nullptr;
        callback(&record.fields, user);
        return RCOT_OK;
    } catch(const std::bad_alloc&)
    {
        return rocprofiler::codeobj::fail(
            RCOT_ERROR, "out of memory fetching bytes for pid %d", session->memory.pid());
    } catch(...)
    {
        return rocprofiler::codeobj::fail(
            RCOT_ERROR, "unexpected byte fetch failure for pid %d", session->memory.pid());
    }
}

extern "C" int
rcot_close(rcot_session_t* session)
{
    rocprofiler::codeobj::clear_error();
    if(session == nullptr)
        return rocprofiler::codeobj::fail(RCOT_INVALID_ARGUMENT, "rcot_close requires a session");
    const std::unique_ptr<rcot_session_t> owner{session};
    return RCOT_OK;
}

extern "C" const char*
rcot_last_error(void)
{
    return rocprofiler::codeobj::last_error;
}
