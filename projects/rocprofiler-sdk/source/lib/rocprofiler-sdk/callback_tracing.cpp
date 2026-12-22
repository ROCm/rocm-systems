// MIT License
//
// Copyright (c) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "lib/common/scope_destructor.hpp"
#include "lib/rocprofiler-sdk/code_object/code_object.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/context/domain.hpp"
#include "lib/rocprofiler-sdk/hip/event.hpp"
#include "lib/rocprofiler-sdk/hip/graph.hpp"
#include "lib/rocprofiler-sdk/hip/hip.hpp"
#include "lib/rocprofiler-sdk/hip/stream.hpp"
#include "lib/rocprofiler-sdk/hipfile/hipfile.hpp"
#include "lib/rocprofiler-sdk/hsa/async_copy.hpp"
#include "lib/rocprofiler-sdk/hsa/hsa.hpp"
#include "lib/rocprofiler-sdk/hsa/memory_allocation.hpp"
#include "lib/rocprofiler-sdk/hsa/scratch_memory.hpp"
#include "lib/rocprofiler-sdk/kernel_dispatch/kernel_dispatch.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/kernel_replay.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_tracker.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/replay_callbacks.hpp"
#include "lib/rocprofiler-sdk/marker/marker.hpp"
#include "lib/rocprofiler-sdk/ompt/ompt.hpp"
#include "lib/rocprofiler-sdk/range_replay/range_replay.hpp"
#include "lib/rocprofiler-sdk/range_replay/replay_callbacks.hpp"
#include "lib/rocprofiler-sdk/rccl/rccl.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/rocdecode/rocdecode.hpp"
#include "lib/rocprofiler-sdk/rocjpeg/rocjpeg.hpp"
#include "lib/rocprofiler-sdk/rocshmem/rocshmem.hpp"
#include "lib/rocprofiler-sdk/runtime_initialization.hpp"

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/hip/table_id.h>
#include <rocprofiler-sdk/hipfile/table_id.h>
#include <rocprofiler-sdk/hsa/table_id.h>
#include <rocprofiler-sdk/marker/table_id.h>
#include <rocprofiler-sdk/rccl/table_id.h>
#include <rocprofiler-sdk/rocdecode/table_id.h>
#include <rocprofiler-sdk/rocjpeg/table_id.h>
#include <rocprofiler-sdk/rocshmem/table_id.h>

#include <atomic>
#include <cstdint>
#include <vector>

#define RETURN_STATUS_ON_FAIL(...)                                                                 \
    if(rocprofiler_status_t _status; (_status = __VA_ARGS__) != ROCPROFILER_STATUS_SUCCESS)        \
    {                                                                                              \
        return _status;                                                                            \
    }

namespace rocprofiler
{
namespace callback_tracing
{
namespace
{
#define ROCPROFILER_CALLBACK_TRACING_KIND_STRING(CODE)                                             \
    template <>                                                                                    \
    struct callback_tracing_kind_string<ROCPROFILER_CALLBACK_TRACING_##CODE>                       \
    {                                                                                              \
        static constexpr auto value =                                                              \
            std::pair<const char*, size_t>{#CODE, std::string_view{#CODE}.length()};               \
    };

template <size_t Idx>
struct callback_tracing_kind_string;

ROCPROFILER_CALLBACK_TRACING_KIND_STRING(NONE)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HSA_CORE_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HSA_AMD_EXT_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HSA_IMAGE_EXT_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HSA_FINALIZE_EXT_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HIP_RUNTIME_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HIP_COMPILER_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(MARKER_CORE_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(MARKER_CONTROL_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(MARKER_NAME_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(CODE_OBJECT)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(SCRATCH_MEMORY)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(KERNEL_DISPATCH)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(MEMORY_COPY)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(MEMORY_ALLOCATION)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(RCCL_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(OMPT)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(RUNTIME_INITIALIZATION)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(ROCDECODE_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(ROCJPEG_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HIP_STREAM)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(MARKER_CORE_RANGE_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HIP_GRAPH)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(ROCSHMEM_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HIPFILE_API)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(KERNEL_REPLAY)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(HIP_EVENT)
ROCPROFILER_CALLBACK_TRACING_KIND_STRING(RANGE_REPLAY)

template <size_t Idx, size_t... Tail>
std::pair<const char*, size_t>
get_kind_name(rocprofiler_callback_tracing_kind_t kind, std::index_sequence<Idx, Tail...>)
{
    if(kind == Idx) return callback_tracing_kind_string<Idx>::value;
    // recursion until tail empty
    if constexpr(sizeof...(Tail) > 0) return get_kind_name(kind, std::index_sequence<Tail...>{});
    return {nullptr, 0};
}

auto
get_unsupported()
{
    auto unsupported = std::unordered_set<rocprofiler_callback_tracing_kind_t>{};

    // #if ROCPROFILER_SDK_USE_SYSTEM_RCCL == 0
    //     // Built against RCCL which does not support API tracing
    //     unsupported.emplace(ROCPROFILER_CALLBACK_TRACING_RCCL_API);
    // #endif

    return unsupported;
}
}  // namespace
}  // namespace callback_tracing
}  // namespace rocprofiler

extern "C" {
rocprofiler_status_t
rocprofiler_configure_callback_tracing_service(rocprofiler_context_id_t               context_id,
                                               rocprofiler_callback_tracing_kind_t    kind,
                                               const rocprofiler_tracing_operation_t* operations,
                                               size_t                            operations_count,
                                               rocprofiler_callback_tracing_cb_t callback,
                                               void*                             callback_args)
{
    static auto unsupported = ::rocprofiler::callback_tracing::get_unsupported();

    if(rocprofiler::registration::get_init_status() > -1)
        return ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;

    // a tool built against a newer rocprofiler-sdk may pass kinds this library does not know
    if(kind <= ROCPROFILER_CALLBACK_TRACING_NONE || kind >= ROCPROFILER_CALLBACK_TRACING_LAST)
        return ROCPROFILER_STATUS_ERROR_KIND_NOT_FOUND;

    if(unsupported.count(kind) > 0) return ROCPROFILER_STATUS_ERROR_NOT_IMPLEMENTED;

    auto* ctx = rocprofiler::context::get_mutable_registered_context(context_id);

    if(!ctx) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;

    if(!ctx->callback_tracer)
        ctx->callback_tracer = std::make_unique<rocprofiler::context::callback_tracing_service>();

    if(ctx->callback_tracer->callback_data.at(kind).callback)
        return ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED;

    // Kernel replay runs one replay loop per dispatch (a single pass count + plan), so only one
    // context may own it process-wide. Reject a second subscriber instead of silently sharing the
    // planner -- otherwise replay_pass_count is last-writer-wins and one tool's user_data is
    // delivered to another. Claimed atomically: an already-registered check followed by a later
    // flag store would be a check-then-act pair that two concurrent configurations could both
    // pass. Claimed before mutating ctx so a rejection leaves it unconfigured.
    bool claimed_replay = false;
    if(kind == ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY)
    {
        if(rocprofiler::kernel_replay::has_registered_replay_context() ||
           !rocprofiler::kernel_replay::try_claim_replay_service())
            return ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED;
        claimed_replay = true;
    }

    // Hand the claim back if this configuration fails after taking it, so a rejected attempt does
    // not leave replay owned by nobody for the rest of the process.
    auto _replay_claim_guard = rocprofiler::common::scope_destructor{[&claimed_replay]() {
        if(claimed_replay) rocprofiler::kernel_replay::release_replay_service_claim();
    }};

    // Range replay is single-subscriber for the same reason: one plan per range. Same atomic
    // claim, same reason it cannot be a plain registered-context check.
    bool claimed_range_replay = false;
    if(kind == ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY)
    {
        if(rocprofiler::range_replay::has_registered_range_replay_context() ||
           !rocprofiler::range_replay::try_claim_range_replay_service())
            return ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED;
        claimed_range_replay = true;
    }

    auto _range_replay_claim_guard =
        rocprofiler::common::scope_destructor{[&claimed_range_replay]() {
            if(claimed_range_replay)
                rocprofiler::range_replay::release_range_replay_service_claim();
        }};

    RETURN_STATUS_ON_FAIL(rocprofiler::context::add_domain(ctx->callback_tracer->domains, kind));

    ctx->callback_tracer->callback_data.at(kind) = {callback, callback_args};

    for(size_t i = 0; i < operations_count; ++i)
    {
        RETURN_STATUS_ON_FAIL(rocprofiler::context::add_domain_op(
            ctx->callback_tracer->domains, kind, operations[i]));
    }

    if(kind == ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY)
    {
        rocprofiler::kernel_replay::memory_tracker::set_tracking_enabled(true);
        // Configuration succeeded: keep the claim taken above.
        claimed_replay = false;
    }

    if(kind == ROCPROFILER_CALLBACK_TRACING_HIP_EVENT)
        rocprofiler::hip::event::set_service_configured(true);

    // Range replay snapshots and restores the same device memory kernel replay does, so it needs
    // the same allocation inventory.
    if(kind == ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY)
    {
        rocprofiler::kernel_replay::memory_tracker::set_tracking_enabled(true);
        // Configuration succeeded: keep the claim taken above.
        claimed_range_replay = false;
    }

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_query_callback_tracing_kind_name(rocprofiler_callback_tracing_kind_t kind,
                                             const char**                        name,
                                             uint64_t*                           name_len)
{
    auto&& val = rocprofiler::callback_tracing::get_kind_name(
        kind, std::make_index_sequence<ROCPROFILER_CALLBACK_TRACING_LAST>{});

    if(name) *name = val.first;
    if(name_len) *name_len = val.second;

    return (val.first) ? ROCPROFILER_STATUS_SUCCESS : ROCPROFILER_STATUS_ERROR_KIND_NOT_FOUND;
}

rocprofiler_status_t
rocprofiler_query_callback_tracing_kind_operation_name(rocprofiler_callback_tracing_kind_t kind,
                                                       rocprofiler_tracing_operation_t operation,
                                                       const char**                    name,
                                                       uint64_t*                       name_len)
{
    if(kind < ROCPROFILER_CALLBACK_TRACING_NONE || kind >= ROCPROFILER_CALLBACK_TRACING_LAST)
        return ROCPROFILER_STATUS_ERROR_KIND_NOT_FOUND;

    const char* val = nullptr;
    switch(kind)
    {
        case ROCPROFILER_CALLBACK_TRACING_NONE:
        case ROCPROFILER_CALLBACK_TRACING_LAST:
        {
            return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_CORE_API:
        {
            val = rocprofiler::hsa::name_by_id<ROCPROFILER_HSA_TABLE_ID_Core>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_AMD_EXT_API:
        {
            val = rocprofiler::hsa::name_by_id<ROCPROFILER_HSA_TABLE_ID_AmdExt>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_IMAGE_EXT_API:
        {
            val = rocprofiler::hsa::name_by_id<ROCPROFILER_HSA_TABLE_ID_ImageExt>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_FINALIZE_EXT_API:
        {
            val = rocprofiler::hsa::name_by_id<ROCPROFILER_HSA_TABLE_ID_FinalizeExt>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_SCRATCH_MEMORY:
        {
            val = rocprofiler::hsa::scratch_memory::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_API:
        {
            val = rocprofiler::marker::name_by_id<ROCPROFILER_MARKER_TABLE_ID_RoctxCore>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CONTROL_API:
        {
            val = rocprofiler::marker::name_by_id<ROCPROFILER_MARKER_TABLE_ID_RoctxControl>(
                operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_NAME_API:
        {
            val = rocprofiler::marker::name_by_id<ROCPROFILER_MARKER_TABLE_ID_RoctxName>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_RCCL_API:
        {
            val = rocprofiler::rccl::name_by_id<ROCPROFILER_RCCL_TABLE_ID>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API:
        {
            val = rocprofiler::hip::name_by_id<ROCPROFILER_HIP_TABLE_ID_Runtime>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_COMPILER_API:
        {
            val = rocprofiler::hip::name_by_id<ROCPROFILER_HIP_TABLE_ID_Compiler>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT:
        {
            val = rocprofiler::code_object::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH:
        {
            val = rocprofiler::kernel_dispatch::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY:
        {
            val = rocprofiler::kernel_replay::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_EVENT:
        {
            val = rocprofiler::hip::event::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY:
        {
            val = rocprofiler::range_replay::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MEMORY_COPY:
        {
            val = rocprofiler::hsa::async_copy::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_OMPT:
        {
            val = rocprofiler::ompt::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MEMORY_ALLOCATION:
        {
            val = rocprofiler::hsa::memory_allocation::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_RUNTIME_INITIALIZATION:
        {
            val = rocprofiler::runtime_init::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_ROCDECODE_API:
        {
            val =
                rocprofiler::rocdecode::name_by_id<ROCPROFILER_ROCDECODE_TABLE_ID_CORE>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_ROCJPEG_API:
        {
            val = rocprofiler::rocjpeg::name_by_id<ROCPROFILER_ROCJPEG_TABLE_ID_CORE>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_STREAM:
        {
            val = rocprofiler::hip::stream::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_RANGE_API:
        {
            val = rocprofiler::marker::name_by_id<ROCPROFILER_MARKER_TABLE_ID_RoctxCoreRange>(
                operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_GRAPH:
        {
            val = rocprofiler::hip::graph::name_by_id(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_ROCSHMEM_API:
        {
            val = rocprofiler::rocshmem::name_by_id<ROCPROFILER_ROCSHMEM_TABLE_ID_CORE>(operation);
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIPFILE_API:
        {
            val = rocprofiler::hipfile::name_by_id<ROCPROFILER_HIPFILE_TABLE_ID_CORE>(operation);
            break;
        }
    }

    if(!val)
    {
        if(name) *name = nullptr;
        if(name_len) *name_len = 0;

        return ROCPROFILER_STATUS_ERROR_OPERATION_NOT_FOUND;
    }

    if(name) *name = val;
    if(name_len) *name_len = strnlen(val, 4096);

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_iterate_callback_tracing_kinds(rocprofiler_callback_tracing_kind_cb_t callback,
                                           void*                                  data)
{
    for(uint32_t i = 0; i < ROCPROFILER_CALLBACK_TRACING_LAST; ++i)
    {
        auto _success = callback(static_cast<rocprofiler_callback_tracing_kind_t>(i), data);
        if(_success != 0) break;
    }

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_iterate_callback_tracing_kind_operations(
    rocprofiler_callback_tracing_kind_t              kind,
    rocprofiler_callback_tracing_kind_operation_cb_t callback,
    void*                                            data)
{
    auto ops = std::vector<uint32_t>{};

    switch(kind)
    {
        case ROCPROFILER_CALLBACK_TRACING_NONE:
        case ROCPROFILER_CALLBACK_TRACING_LAST:
        {
            return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_CORE_API:
        {
            ops = rocprofiler::hsa::get_ids<ROCPROFILER_HSA_TABLE_ID_Core>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_AMD_EXT_API:
        {
            ops = rocprofiler::hsa::get_ids<ROCPROFILER_HSA_TABLE_ID_AmdExt>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_IMAGE_EXT_API:
        {
            ops = rocprofiler::hsa::get_ids<ROCPROFILER_HSA_TABLE_ID_ImageExt>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_FINALIZE_EXT_API:
        {
            ops = rocprofiler::hsa::get_ids<ROCPROFILER_HSA_TABLE_ID_FinalizeExt>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_SCRATCH_MEMORY:
        {
            ops = rocprofiler::hsa::scratch_memory::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_API:
        {
            ops = rocprofiler::marker::get_ids<ROCPROFILER_MARKER_TABLE_ID_RoctxCore>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CONTROL_API:
        {
            ops = rocprofiler::marker::get_ids<ROCPROFILER_MARKER_TABLE_ID_RoctxControl>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_NAME_API:
        {
            ops = rocprofiler::marker::get_ids<ROCPROFILER_MARKER_TABLE_ID_RoctxName>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_RCCL_API:
        {
            ops = rocprofiler::rccl::get_ids<ROCPROFILER_RCCL_TABLE_ID>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API:
        {
            ops = rocprofiler::hip::get_ids<ROCPROFILER_HIP_TABLE_ID_Runtime>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_COMPILER_API:
        {
            ops = rocprofiler::hip::get_ids<ROCPROFILER_HIP_TABLE_ID_Compiler>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT:
        {
            ops = rocprofiler::code_object::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH:
        {
            ops = rocprofiler::kernel_dispatch::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY:
        {
            ops = rocprofiler::kernel_replay::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_EVENT:
        {
            ops = rocprofiler::hip::event::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY:
        {
            ops = rocprofiler::range_replay::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MEMORY_COPY:
        {
            ops = rocprofiler::hsa::async_copy::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_OMPT:
        {
            ops = rocprofiler::ompt::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MEMORY_ALLOCATION:
        {
            ops = rocprofiler::hsa::memory_allocation::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_RUNTIME_INITIALIZATION:
        {
            ops = rocprofiler::runtime_init::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_ROCDECODE_API:
        {
            ops = rocprofiler::rocdecode::get_ids<ROCPROFILER_ROCDECODE_TABLE_ID_CORE>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_ROCJPEG_API:
        {
            ops = rocprofiler::rocjpeg::get_ids<ROCPROFILER_ROCJPEG_TABLE_ID_CORE>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_STREAM:
        {
            ops = rocprofiler::hip::stream::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_RANGE_API:
        {
            ops = rocprofiler::marker::get_ids<ROCPROFILER_MARKER_TABLE_ID_RoctxCoreRange>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_GRAPH:
        {
            ops = rocprofiler::hip::graph::get_ids();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_ROCSHMEM_API:
        {
            ops = rocprofiler::rocshmem::get_ids<ROCPROFILER_ROCSHMEM_TABLE_ID_CORE>();
            break;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIPFILE_API:
        {
            ops = rocprofiler::hipfile::get_ids<ROCPROFILER_HIPFILE_TABLE_ID_CORE>();
            break;
        }
    }

    for(const auto& itr : ops)
    {
        auto _success = callback(kind, itr, data);
        if(_success != 0) break;
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_iterate_callback_tracing_kind_operation_args(
    rocprofiler_callback_tracing_record_t            record,
    rocprofiler_callback_tracing_operation_args_cb_t callback,
    int32_t                                          max_deref,
    void*                                            user_data)
{
    if(max_deref > 1 && record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        const char* name = "(unknown)";
        rocprofiler_query_callback_tracing_kind_operation_name(
            record.kind, record.operation, &name, nullptr);
        ROCP_WARNING << __FUNCTION__
                     << " invoked with a max dereference count > 1 when the record.phase == "
                     << "ROCPROFILER_CALLBACK_PHASE_ENTER for '" << name
                     << "' record. This may result in a segmentation fault";
    }

    switch(record.kind)
    {
        case ROCPROFILER_CALLBACK_TRACING_NONE:
        case ROCPROFILER_CALLBACK_TRACING_LAST:
        {
            return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_CORE_API:
        {
            // hsa_queue_destroy releases and may unmap the hsa_queue_t* before the exit callback
            // runs, so dereferencing its queue argument on exit is a use-after-free.
            const auto effective_max_deref =
                (record.operation == ROCPROFILER_HSA_CORE_API_ID_hsa_queue_destroy &&
                 record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT)
                    ? 0
                    : max_deref;
            rocprofiler::hsa::iterate_args<ROCPROFILER_HSA_TABLE_ID_Core>(
                record.operation,
                *static_cast<rocprofiler_callback_tracing_hsa_api_data_t*>(record.payload),
                callback,
                effective_max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_AMD_EXT_API:
        {
            rocprofiler::hsa::iterate_args<ROCPROFILER_HSA_TABLE_ID_AmdExt>(
                record.operation,
                *static_cast<rocprofiler_callback_tracing_hsa_api_data_t*>(record.payload),
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_IMAGE_EXT_API:
        {
            rocprofiler::hsa::iterate_args<ROCPROFILER_HSA_TABLE_ID_ImageExt>(
                record.operation,
                *static_cast<rocprofiler_callback_tracing_hsa_api_data_t*>(record.payload),
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_HSA_FINALIZE_EXT_API:
        {
            rocprofiler::hsa::iterate_args<ROCPROFILER_HSA_TABLE_ID_FinalizeExt>(
                record.operation,
                *static_cast<rocprofiler_callback_tracing_hsa_api_data_t*>(record.payload),
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_RANGE_API:
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_API:
        {
            rocprofiler::marker::iterate_args<ROCPROFILER_MARKER_TABLE_ID_RoctxCore>(
                record.operation,
                *static_cast<rocprofiler_callback_tracing_marker_api_data_t*>(record.payload),
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_CONTROL_API:
        {
            rocprofiler::marker::iterate_args<ROCPROFILER_MARKER_TABLE_ID_RoctxControl>(
                record.operation,
                *static_cast<rocprofiler_callback_tracing_marker_api_data_t*>(record.payload),
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_MARKER_NAME_API:
        {
            rocprofiler::marker::iterate_args<ROCPROFILER_MARKER_TABLE_ID_RoctxName>(
                record.operation,
                *static_cast<rocprofiler_callback_tracing_marker_api_data_t*>(record.payload),
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_COMPILER_API:
        {
            rocprofiler::hip::iterate_args<ROCPROFILER_HIP_TABLE_ID_Compiler>(
                record.operation,
                static_cast<rocprofiler_callback_tracing_hip_api_data_t*>(record.payload)->args,
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API:
        {
            rocprofiler::hip::iterate_args<ROCPROFILER_HIP_TABLE_ID_Runtime>(
                record.operation,
                static_cast<rocprofiler_callback_tracing_hip_api_data_t*>(record.payload)->args,
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_OMPT:
        {
            rocprofiler::ompt::iterate_args(
                record.operation,
                *static_cast<rocprofiler_callback_tracing_ompt_data_t*>(record.payload),
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_ROCDECODE_API:
        {
            rocprofiler::rocdecode::iterate_args<ROCPROFILER_ROCDECODE_TABLE_ID_CORE>(
                record.operation,
                static_cast<rocprofiler_callback_tracing_rocdecode_api_data_t*>(record.payload)
                    ->args,
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_ROCSHMEM_API:
        {
            rocprofiler::rocshmem::iterate_args<ROCPROFILER_ROCSHMEM_TABLE_ID_CORE>(
                record.operation,
                static_cast<rocprofiler_callback_tracing_rocshmem_api_data_t*>(record.payload)
                    ->args,
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_HIPFILE_API:
        {
            rocprofiler::hipfile::iterate_args<ROCPROFILER_HIPFILE_TABLE_ID_CORE>(
                record.operation,
                static_cast<rocprofiler_callback_tracing_hipfile_api_data_t*>(record.payload)->args,
                callback,
                max_deref,
                user_data);
            return ROCPROFILER_STATUS_SUCCESS;
        }
        case ROCPROFILER_CALLBACK_TRACING_SCRATCH_MEMORY:
        case ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT:
        case ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH:
        case ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY:
        case ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY:
        case ROCPROFILER_CALLBACK_TRACING_MEMORY_COPY:
        case ROCPROFILER_CALLBACK_TRACING_MEMORY_ALLOCATION:
        case ROCPROFILER_CALLBACK_TRACING_RCCL_API:
        case ROCPROFILER_CALLBACK_TRACING_RUNTIME_INITIALIZATION:
        case ROCPROFILER_CALLBACK_TRACING_ROCJPEG_API:
        case ROCPROFILER_CALLBACK_TRACING_HIP_STREAM:
        case ROCPROFILER_CALLBACK_TRACING_HIP_GRAPH:
        case ROCPROFILER_CALLBACK_TRACING_HIP_EVENT:
        {
            return ROCPROFILER_STATUS_ERROR_NOT_IMPLEMENTED;
        }
    }

    return ROCPROFILER_STATUS_ERROR_NOT_IMPLEMENTED;
}
}

#undef RETURN_STATUS_ON_FAIL
