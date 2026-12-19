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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/experimental/code_object_notify.h>
#include <rocprofiler-sdk/experimental/thread_trace.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include "lib/common/environment.hpp"
#include "lib/common/filesystem.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/code_object/code_object.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/kfd/resource.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/thread_trace/code_object.hpp"
#include "lib/rocprofiler-sdk/thread_trace/core.hpp"

#include <gtest/gtest.h>
#include <hsa/hsa.h>

#include <unistd.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

extern "C" {
size_t
rocprofiler_test_c_ext_agent_size(void);
size_t
rocprofiler_test_c_ext_agent_align(void);
size_t
rocprofiler_test_c_ext_agent_offset_type(void);
size_t
rocprofiler_test_c_ext_agent_offset_reserved(void);
size_t
rocprofiler_test_c_ext_agent_offset_value(void);
size_t
rocprofiler_test_c_ext_agent_value_size(void);
size_t
rocprofiler_test_c_ext_agent_offset_win_luid(void);
size_t
rocprofiler_test_c_ext_agent_offset_win_phys_idx(void);
size_t
rocprofiler_test_c_ext_agent_offset_win_reserved(void);

size_t
rocprofiler_test_c_ext_sym_size(void);
size_t
rocprofiler_test_c_ext_sym_align(void);
size_t
rocprofiler_test_c_ext_sym_offset_size(void);
size_t
rocprofiler_test_c_ext_sym_offset_kernel_name(void);
size_t
rocprofiler_test_c_ext_sym_offset_kernel_object(void);
size_t
rocprofiler_test_c_ext_sym_offset_kernel_entry_address(void);
size_t
rocprofiler_test_c_ext_sym_offset_kernel_code_entry_byte_offset(void);
size_t
rocprofiler_test_c_ext_sym_offset_kernarg_segment_size(void);
size_t
rocprofiler_test_c_ext_sym_offset_kernarg_segment_alignment(void);
size_t
rocprofiler_test_c_ext_sym_offset_group_segment_size(void);
size_t
rocprofiler_test_c_ext_sym_offset_private_segment_size(void);
size_t
rocprofiler_test_c_ext_sym_offset_sgpr_count(void);
size_t
rocprofiler_test_c_ext_sym_offset_arch_vgpr_count(void);
size_t
rocprofiler_test_c_ext_sym_offset_accum_vgpr_count(void);
size_t
rocprofiler_test_c_ext_sym_offset_reserved(void);

size_t
rocprofiler_test_c_ext_load_size(void);
size_t
rocprofiler_test_c_ext_load_align(void);
size_t
rocprofiler_test_c_ext_load_offset_size(void);
size_t
rocprofiler_test_c_ext_load_offset_agent_id(void);
size_t
rocprofiler_test_c_ext_load_offset_load_base(void);
size_t
rocprofiler_test_c_ext_load_offset_load_size(void);
size_t
rocprofiler_test_c_ext_load_offset_load_delta(void);
size_t
rocprofiler_test_c_ext_load_offset_memory_base(void);
size_t
rocprofiler_test_c_ext_load_offset_memory_size(void);
size_t
rocprofiler_test_c_ext_load_offset_uri(void);
size_t
rocprofiler_test_c_ext_load_offset_symbols(void);
size_t
rocprofiler_test_c_ext_load_offset_symbol_count(void);
}

namespace
{
using namespace rocprofiler;

const rocprofiler_agent_t*
find_first_gpu_agent()
{
    for(const auto* ag : agent::get_agents())
    {
        if(ag && ag->type == ROCPROFILER_AGENT_TYPE_GPU && ag->runtime_visibility.hsa != 0 &&
           ag->drm_render_minor != 0)
            return ag;
    }
    return nullptr;
}

const rocprofiler_agent_t*
find_first_cpu_agent()
{
    for(const auto* ag : agent::get_agents())
    {
        if(ag && ag->type == ROCPROFILER_AGENT_TYPE_CPU) return ag;
    }
    return nullptr;
}

rocprofiler_external_agent_id_t
make_drm_agent_id(uint32_t drm_render_minor)
{
    auto id                   = rocprofiler_external_agent_id_t{};
    id.type                   = ROCPROFILER_EXTERNAL_AGENT_ID_DRM_RENDER_MINOR;
    id.reserved               = 0;
    id.value.drm_render_minor = drm_render_minor;
    return id;
}

rocprofiler_external_agent_id_t
make_rocp_agent_id(rocprofiler_agent_id_t agent_id)
{
    auto id           = rocprofiler_external_agent_id_t{};
    id.type           = ROCPROFILER_EXTERNAL_AGENT_ID_ROCPROFILER;
    id.reserved       = 0;
    id.value.agent_id = agent_id;
    return id;
}

rocprofiler_external_kernel_symbol_t
make_symbol(const char* name, uint64_t kernel_object, uint64_t entry_addr)
{
    auto sym                          = rocprofiler_external_kernel_symbol_t{};
    sym.size                          = sizeof(rocprofiler_external_kernel_symbol_t);
    sym.kernel_name                   = name;
    sym.kernel_object                 = kernel_object;
    sym.kernel_entry_address          = entry_addr;
    sym.kernel_code_entry_byte_offset = static_cast<int64_t>(entry_addr - kernel_object);
    sym.kernarg_segment_size          = 64;
    sym.kernarg_segment_alignment     = 16;
    sym.group_segment_size            = 4096;
    sym.private_segment_size          = 128;
    sym.sgpr_count                    = 48;
    sym.arch_vgpr_count               = 32;
    sym.accum_vgpr_count              = 0;
    sym.reserved                      = 0;
    return sym;
}

rocprofiler_external_code_object_load_t
make_load_info(uint32_t                                     drm_render_minor,
               const void*                                  memory_base,
               uint64_t                                     memory_size,
               const rocprofiler_external_kernel_symbol_t** symbols,
               uint64_t                                     symbol_count,
               const char*                                  uri = nullptr)
{
    auto info         = rocprofiler_external_code_object_load_t{};
    info.size         = sizeof(rocprofiler_external_code_object_load_t);
    info.agent_id     = make_drm_agent_id(drm_render_minor);
    info.load_base    = 0x7000000000ULL;
    info.load_size    = 0x4000ULL;
    info.load_delta   = 0x6fffff0000LL;
    info.memory_base  = memory_base;
    info.memory_size  = memory_size;
    info.uri          = uri;
    info.symbols      = symbols;
    info.symbol_count = symbol_count;
    return info;
}

struct recorded_event_t
{
    rocprofiler_tracing_operation_t        operation{0};
    rocprofiler_callback_phase_t           phase{};
    uint64_t                               code_object_id{0};
    uint64_t                               kernel_id{0};
    uint64_t                               user_data_in{0};
    rocprofiler_agent_id_t                 agent_id{0};
    uint64_t                               load_base{0};
    uint64_t                               load_size{0};
    int64_t                                load_delta{0};
    rocprofiler_code_object_storage_type_t storage_type{ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_NONE};
    uint64_t                               memory_base{0};
    uint64_t                               memory_size{0};
    std::string                            uri{};
    std::string                            kernel_name{};
    uint64_t                               kernel_object{0};
    uint64_t                               kernel_entry_address{0};
    int64_t                                kernel_code_entry_byte_offset{0};
    uint32_t                               kernarg_segment_size{0};
    uint32_t                               kernarg_segment_alignment{0};
    uint32_t                               group_segment_size{0};
    uint32_t                               private_segment_size{0};
    uint32_t                               sgpr_count{0};
    uint32_t                               arch_vgpr_count{0};
    uint32_t                               accum_vgpr_count{0};
};

struct callback_collector_t
{
    std::mutex                    mtx{};
    std::vector<recorded_event_t> events{};
    uint64_t                      tag_counter{100};

    static void callback(rocprofiler_callback_tracing_record_t record,
                         rocprofiler_user_data_t*              user_data,
                         void*                                 client_data)
    {
        auto* self = static_cast<callback_collector_t*>(client_data);
        auto  lk   = std::unique_lock{self->mtx};

        recorded_event_t ev{};
        ev.operation = record.operation;
        ev.phase     = record.phase;
        if(user_data)
        {
            ev.user_data_in = user_data->value;
            if(record.phase == ROCPROFILER_CALLBACK_PHASE_LOAD)
                user_data->value = ++self->tag_counter;
        }

        if(record.operation == ROCPROFILER_CODE_OBJECT_LOAD)
        {
            auto* data =
                static_cast<rocprofiler_callback_tracing_code_object_load_data_t*>(record.payload);
            ev.code_object_id = data->code_object_id;
            ev.agent_id       = data->rocp_agent;
            ev.load_base      = data->load_base;
            ev.load_size      = data->load_size;
            ev.load_delta     = data->load_delta;
            ev.storage_type   = data->storage_type;
            ev.memory_base    = data->memory_base;
            ev.memory_size    = data->memory_size;
            if(data->uri) ev.uri = data->uri;
        }
        else if(record.operation == ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER)
        {
            auto* data = static_cast<
                rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(
                record.payload);
            ev.code_object_id = data->code_object_id;
            ev.kernel_id      = data->kernel_id;
            if(data->kernel_name) ev.kernel_name = data->kernel_name;
            ev.kernel_object                 = data->kernel_object;
            ev.kernel_entry_address          = data->kernel_address.handle;
            ev.kernel_code_entry_byte_offset = data->kernel_code_entry_byte_offset;
            ev.kernarg_segment_size          = data->kernarg_segment_size;
            ev.kernarg_segment_alignment     = data->kernarg_segment_alignment;
            ev.group_segment_size            = data->group_segment_size;
            ev.private_segment_size          = data->private_segment_size;
            ev.sgpr_count                    = data->sgpr_count;
            ev.arch_vgpr_count               = data->arch_vgpr_count;
            ev.accum_vgpr_count              = data->accum_vgpr_count;
        }
        self->events.emplace_back(std::move(ev));
    }
};

rocprofiler_context_id_t
create_and_start_code_object_context(callback_collector_t& collector)
{
    static std::atomic<uint32_t> next_client{100};
    const uint32_t               client_id = next_client.fetch_add(1);

    registration::init_logging();
    registration::set_init_status(-1);
    context::push_client(client_id);
    rocprofiler_context_id_t ctx{0};
    EXPECT_EQ(rocprofiler_create_context(&ctx), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(
        rocprofiler_configure_callback_tracing_service(ctx,
                                                       ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT,
                                                       nullptr,
                                                       0,
                                                       callback_collector_t::callback,
                                                       &collector),
        ROCPROFILER_STATUS_SUCCESS);
    context::pop_client(client_id);
    registration::set_init_status(1);
    EXPECT_EQ(rocprofiler_start_context(ctx), ROCPROFILER_STATUS_SUCCESS);
    return ctx;
}
}  // namespace

TEST(code_object_notify, c_abi_layout_matches_cpp)
{
    EXPECT_EQ(rocprofiler_test_c_ext_agent_size(), sizeof(rocprofiler_external_agent_id_t));
    EXPECT_EQ(rocprofiler_test_c_ext_agent_size(), 24u);
    EXPECT_EQ(rocprofiler_test_c_ext_agent_align(), alignof(rocprofiler_external_agent_id_t));
    EXPECT_EQ(rocprofiler_test_c_ext_agent_offset_type(),
              offsetof(rocprofiler_external_agent_id_t, type));
    EXPECT_EQ(rocprofiler_test_c_ext_agent_offset_reserved(),
              offsetof(rocprofiler_external_agent_id_t, reserved));
    EXPECT_EQ(rocprofiler_test_c_ext_agent_offset_value(),
              offsetof(rocprofiler_external_agent_id_t, value));
    EXPECT_EQ(rocprofiler_test_c_ext_agent_value_size(), 16u);
    EXPECT_EQ(rocprofiler_test_c_ext_agent_offset_win_luid(),
              offsetof(rocprofiler_external_agent_id_t, value.windows_adapter.luid));
    EXPECT_EQ(
        rocprofiler_test_c_ext_agent_offset_win_phys_idx(),
        offsetof(rocprofiler_external_agent_id_t, value.windows_adapter.physical_adapter_index));
    EXPECT_EQ(rocprofiler_test_c_ext_agent_offset_win_reserved(),
              offsetof(rocprofiler_external_agent_id_t, value.windows_adapter.reserved));

    EXPECT_EQ(rocprofiler_test_c_ext_sym_size(), sizeof(rocprofiler_external_kernel_symbol_t));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_align(), alignof(rocprofiler_external_kernel_symbol_t));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_size(),
              offsetof(rocprofiler_external_kernel_symbol_t, size));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_kernel_name(),
              offsetof(rocprofiler_external_kernel_symbol_t, kernel_name));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_kernel_object(),
              offsetof(rocprofiler_external_kernel_symbol_t, kernel_object));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_kernel_entry_address(),
              offsetof(rocprofiler_external_kernel_symbol_t, kernel_entry_address));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_kernel_code_entry_byte_offset(),
              offsetof(rocprofiler_external_kernel_symbol_t, kernel_code_entry_byte_offset));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_kernarg_segment_size(),
              offsetof(rocprofiler_external_kernel_symbol_t, kernarg_segment_size));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_kernarg_segment_alignment(),
              offsetof(rocprofiler_external_kernel_symbol_t, kernarg_segment_alignment));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_group_segment_size(),
              offsetof(rocprofiler_external_kernel_symbol_t, group_segment_size));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_private_segment_size(),
              offsetof(rocprofiler_external_kernel_symbol_t, private_segment_size));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_sgpr_count(),
              offsetof(rocprofiler_external_kernel_symbol_t, sgpr_count));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_arch_vgpr_count(),
              offsetof(rocprofiler_external_kernel_symbol_t, arch_vgpr_count));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_accum_vgpr_count(),
              offsetof(rocprofiler_external_kernel_symbol_t, accum_vgpr_count));
    EXPECT_EQ(rocprofiler_test_c_ext_sym_offset_reserved(),
              offsetof(rocprofiler_external_kernel_symbol_t, reserved));

    EXPECT_EQ(rocprofiler_test_c_ext_load_size(), sizeof(rocprofiler_external_code_object_load_t));
    EXPECT_EQ(rocprofiler_test_c_ext_load_size(), 96u);
    EXPECT_EQ(rocprofiler_test_c_ext_load_align(),
              alignof(rocprofiler_external_code_object_load_t));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_size(),
              offsetof(rocprofiler_external_code_object_load_t, size));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_agent_id(),
              offsetof(rocprofiler_external_code_object_load_t, agent_id));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_load_base(),
              offsetof(rocprofiler_external_code_object_load_t, load_base));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_load_size(),
              offsetof(rocprofiler_external_code_object_load_t, load_size));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_load_delta(),
              offsetof(rocprofiler_external_code_object_load_t, load_delta));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_memory_base(),
              offsetof(rocprofiler_external_code_object_load_t, memory_base));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_memory_size(),
              offsetof(rocprofiler_external_code_object_load_t, memory_size));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_uri(),
              offsetof(rocprofiler_external_code_object_load_t, uri));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_symbols(),
              offsetof(rocprofiler_external_code_object_load_t, symbols));
    EXPECT_EQ(rocprofiler_test_c_ext_load_offset_symbol_count(),
              offsetof(rocprofiler_external_code_object_load_t, symbol_count));
}

TEST(code_object_notify, argument_and_abi_validation)
{
    uint64_t id = 0xdeadbeefULL;
    EXPECT_EQ(rocprofiler_notify_code_object_load(nullptr, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(id, 0u);

    auto info = make_load_info(0x7fffffffu, nullptr, 0, nullptr, 0);

    // Truncated load struct size
    info.size = sizeof(rocprofiler_external_code_object_load_t) - 1;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INCOMPATIBLE_ABI);
    info.size = sizeof(rocprofiler_external_code_object_load_t);

    // Non-zero reserved field on agent_id
    info.agent_id.reserved = 1;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    info.agent_id.reserved = 0;

    // Invalid / unset agent_id.type values
    info.agent_id.type = ROCPROFILER_EXTERNAL_AGENT_ID_NONE;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    info.agent_id.type = ROCPROFILER_EXTERNAL_AGENT_ID_LAST;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    info.agent_id.type = 999u;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    // Zero handle for ROCPROFILER agent id
    info.agent_id = make_rocp_agent_id(rocprofiler_agent_id_t{0});
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    // Non-zero unused union bytes for ROCPROFILER agent id
    info.agent_id              = make_rocp_agent_id(rocprofiler_agent_id_t{1});
    info.agent_id.value.raw[8] = 0x55;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    // Zero DRM render minor
    info.agent_id = make_drm_agent_id(0);
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    // Non-zero unused union bytes for DRM render minor
    info.agent_id              = make_drm_agent_id(128);
    info.agent_id.value.raw[4] = 0xAA;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    // Windows adapter: non-zero reserved rejected, valid returns NOT_IMPLEMENTED
    info.agent_id                            = rocprofiler_external_agent_id_t{};
    info.agent_id.type                       = ROCPROFILER_EXTERNAL_AGENT_ID_WINDOWS_ADAPTER;
    info.agent_id.value.windows_adapter.luid = 0x1122334455667788ULL;
    info.agent_id.value.windows_adapter.physical_adapter_index = 0;
    info.agent_id.value.windows_adapter.reserved               = 1;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    info.agent_id.value.windows_adapter.reserved = 0;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_NOT_IMPLEMENTED);

    info.agent_id = make_drm_agent_id(0x7fffffffu);

    // Non-zero memory_size with null memory_base
    info.memory_size = 64;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    info.memory_size = 0;

    // Non-zero symbol_count with null symbols array
    info.symbol_count = 1;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    // Null element inside symbols pointer array
    auto                                        valid_sym   = make_symbol("k0.kd", 0x1000, 0x1100);
    const rocprofiler_external_kernel_symbol_t* sym_ptrs[2] = {&valid_sym, nullptr};
    info.symbols                                            = sym_ptrs;
    info.symbol_count                                       = 2;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    // Truncated symbol struct size
    auto bad_size_sym = make_symbol("k1.kd", 0x2000, 0x2100);
    bad_size_sym.size = sizeof(rocprofiler_external_kernel_symbol_t) - 1;
    sym_ptrs[1]       = &bad_size_sym;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INCOMPATIBLE_ABI);

    // Non-zero reserved field on symbol struct
    auto bad_rsv_sym     = make_symbol("k1.kd", 0x2000, 0x2100);
    bad_rsv_sym.reserved = 42;
    sym_ptrs[1]          = &bad_rsv_sym;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    // Null kernel_name
    auto null_name_sym = make_symbol(nullptr, 0x2000, 0x2100);
    sym_ptrs[1]        = &null_name_sym;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    // Unknown DRM render minor
    info.symbols      = nullptr;
    info.symbol_count = 0;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_AGENT_NOT_FOUND);

    // Unknown ROCPROFILER agent handle
    info.agent_id = make_rocp_agent_id(rocprofiler_agent_id_t{0xdeadbeefcafebabeULL});
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
              ROCPROFILER_STATUS_ERROR_AGENT_NOT_FOUND);

    // CPU agent handle must not match a GPU code object load
    if(const auto* cpu = find_first_cpu_agent())
    {
        info.agent_id = make_rocp_agent_id(cpu->id);
        EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &id),
                  ROCPROFILER_STATUS_ERROR_AGENT_NOT_FOUND);
    }

    // Invalid unload IDs
    EXPECT_EQ(rocprofiler_notify_code_object_unload(0), ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(rocprofiler_notify_code_object_unload(0x12345678ULL),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
}

TEST(code_object_notify, resolve_by_rocprofiler_agent_id)
{
    const auto* gpu = find_first_gpu_agent();
    if(!gpu) GTEST_SKIP() << "no GPU agent available";

    callback_collector_t collector{};
    auto                 ctx = create_and_start_code_object_context(collector);

    auto info     = make_load_info(gpu->drm_render_minor, nullptr, 0, nullptr, 0);
    info.agent_id = make_rocp_agent_id(gpu->id);

    uint64_t id = 0;
    ASSERT_EQ(rocprofiler_notify_code_object_load(&info, &id), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_NE(id, 0u);
    {
        auto lk = std::unique_lock{collector.mtx};
        ASSERT_EQ(collector.events.size(), 1u);
        EXPECT_EQ(collector.events[0].agent_id.handle, gpu->id.handle);
    }
    ASSERT_EQ(rocprofiler_notify_code_object_unload(id), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);
}

TEST(code_object_notify, load_unload_callbacks_and_symbol_lookup)
{
    const auto* gpu = find_first_gpu_agent();
    if(!gpu) GTEST_SKIP() << "no GPU agent available";

    callback_collector_t collector{};
    auto                 ctx = create_and_start_code_object_context(collector);

    std::array<uint8_t, 64> fake_elf{};
    auto                    sym0 = make_symbol("kernel_alpha.kd", 0x7000001000ULL, 0x7000001040ULL);
    auto                    sym1 = make_symbol("kernel_beta.kd", 0x7000002000ULL, 0x7000002080ULL);
    sym1.arch_vgpr_count         = 64;
    sym1.accum_vgpr_count        = 16;
    const rocprofiler_external_kernel_symbol_t* sym_ptrs[] = {&sym0, &sym1};

    auto info = make_load_info(gpu->drm_render_minor,
                               fake_elf.data(),
                               fake_elf.size(),
                               sym_ptrs,
                               2,
                               "memory://hrx/test_module");

    uint64_t code_object_id = 0;
    ASSERT_EQ(rocprofiler_notify_code_object_load(&info, &code_object_id),
              ROCPROFILER_STATUS_SUCCESS);
    ASSERT_NE(code_object_id, 0u);

    // Verify kernel_object lookup is live while loaded
    auto loc0 = code_object::locate_kernel(sym0.kernel_object);
    ASSERT_TRUE(loc0.has_value());
    ASSERT_NE(loc0->name, nullptr);
    EXPECT_EQ(*loc0->name, "kernel_alpha.kd");
    EXPECT_EQ(loc0->segment_size, sym0.kernarg_segment_size);

    auto loc1 = code_object::locate_kernel(sym1.kernel_object);
    ASSERT_TRUE(loc1.has_value());
    ASSERT_NE(loc1->name, nullptr);
    EXPECT_EQ(*loc1->name, "kernel_beta.kd");

    // Verify LOAD callbacks order and payload fields
    {
        auto lk = std::unique_lock{collector.mtx};
        ASSERT_EQ(collector.events.size(), 3u);

        const auto& co_ev = collector.events[0];
        EXPECT_EQ(co_ev.operation, ROCPROFILER_CODE_OBJECT_LOAD);
        EXPECT_EQ(co_ev.phase, ROCPROFILER_CALLBACK_PHASE_LOAD);
        EXPECT_EQ(co_ev.code_object_id, code_object_id);
        EXPECT_EQ(co_ev.agent_id.handle, gpu->id.handle);
        EXPECT_EQ(co_ev.load_base, info.load_base);
        EXPECT_EQ(co_ev.load_size, info.load_size);
        EXPECT_EQ(co_ev.load_delta, info.load_delta);
        EXPECT_EQ(co_ev.storage_type, ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY);
        EXPECT_EQ(co_ev.memory_base, reinterpret_cast<uint64_t>(fake_elf.data()));
        EXPECT_EQ(co_ev.memory_size, fake_elf.size());
        EXPECT_EQ(co_ev.uri, "memory://hrx/test_module");

        const auto& s0_ev = collector.events[1];
        EXPECT_EQ(s0_ev.operation, ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER);
        EXPECT_EQ(s0_ev.phase, ROCPROFILER_CALLBACK_PHASE_LOAD);
        EXPECT_EQ(s0_ev.code_object_id, code_object_id);
        EXPECT_EQ(s0_ev.kernel_id, loc0->kernel_id);
        EXPECT_EQ(s0_ev.kernel_name, "kernel_alpha.kd");
        EXPECT_EQ(s0_ev.kernel_object, sym0.kernel_object);
        EXPECT_EQ(s0_ev.kernel_entry_address, sym0.kernel_entry_address);
        EXPECT_EQ(s0_ev.kernel_code_entry_byte_offset, sym0.kernel_code_entry_byte_offset);
        EXPECT_EQ(s0_ev.sgpr_count, sym0.sgpr_count);
        EXPECT_EQ(s0_ev.arch_vgpr_count, sym0.arch_vgpr_count);

        const auto& s1_ev = collector.events[2];
        EXPECT_EQ(s1_ev.operation, ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER);
        EXPECT_EQ(s1_ev.phase, ROCPROFILER_CALLBACK_PHASE_LOAD);
        EXPECT_EQ(s1_ev.kernel_name, "kernel_beta.kd");
        EXPECT_EQ(s1_ev.arch_vgpr_count, 64u);
        EXPECT_EQ(s1_ev.accum_vgpr_count, 16u);
    }

    // Unload and verify UNLOAD callbacks, cleared memory_base, preserved user_data, and map cleanup
    ASSERT_EQ(rocprofiler_notify_code_object_unload(code_object_id), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_FALSE(code_object::locate_kernel(sym0.kernel_object).has_value());
    EXPECT_FALSE(code_object::locate_kernel(sym1.kernel_object).has_value());

    // Double unload must be rejected without firing duplicate callbacks
    EXPECT_EQ(rocprofiler_notify_code_object_unload(code_object_id),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    {
        auto lk = std::unique_lock{collector.mtx};
        ASSERT_EQ(collector.events.size(), 6u);

        const auto& co_unld = collector.events[3];
        EXPECT_EQ(co_unld.operation, ROCPROFILER_CODE_OBJECT_LOAD);
        EXPECT_EQ(co_unld.phase, ROCPROFILER_CALLBACK_PHASE_UNLOAD);
        EXPECT_EQ(co_unld.code_object_id, code_object_id);
        EXPECT_EQ(co_unld.storage_type, ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_NONE);
        EXPECT_EQ(co_unld.memory_base, 0u);
        EXPECT_EQ(co_unld.memory_size, 0u);
        EXPECT_EQ(co_unld.user_data_in, 101u);

        EXPECT_EQ(collector.events[4].operation,
                  ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER);
        EXPECT_EQ(collector.events[4].phase, ROCPROFILER_CALLBACK_PHASE_UNLOAD);
        EXPECT_EQ(collector.events[4].user_data_in, 102u);

        EXPECT_EQ(collector.events[5].operation,
                  ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER);
        EXPECT_EQ(collector.events[5].phase, ROCPROFILER_CALLBACK_PHASE_UNLOAD);
        EXPECT_EQ(collector.events[5].user_data_in, 103u);
    }

    EXPECT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);
}

TEST(code_object_notify, forward_abi_extensibility_mixed_symbol_sizes)
{
    const auto* gpu = find_first_gpu_agent();
    if(!gpu) GTEST_SKIP() << "no GPU agent available";

    callback_collector_t collector{};
    auto                 ctx = create_and_start_code_object_context(collector);

    struct extended_symbol_t
    {
        rocprofiler_external_kernel_symbol_t base{};
        uint64_t                             future_field_a{0x1122334455667788ULL};
        uint64_t                             future_field_b{0x99aabbccddeeff00ULL};
    };
    struct extended_load_t
    {
        rocprofiler_external_code_object_load_t base{};
        uint64_t                                future_flags{0xabcdefULL};
    };

    auto              sym_v1 = make_symbol("sym_v1.kd", 0x7100001000ULL, 0x7100001040ULL);
    extended_symbol_t sym_v2{};
    sym_v2.base      = make_symbol("sym_v2.kd", 0x7100002000ULL, 0x7100002040ULL);
    sym_v2.base.size = sizeof(extended_symbol_t);

    // Pointer-to-pointer array allows mixing descriptors with different struct sizes cleanly.
    const rocprofiler_external_kernel_symbol_t* sym_ptrs[] = {&sym_v1, &sym_v2.base};

    extended_load_t ext_load{};
    ext_load.base      = make_load_info(gpu->drm_render_minor, nullptr, 0, sym_ptrs, 2);
    ext_load.base.size = sizeof(extended_load_t);

    uint64_t code_object_id = 0;
    ASSERT_EQ(rocprofiler_notify_code_object_load(&ext_load.base, &code_object_id),
              ROCPROFILER_STATUS_SUCCESS);
    ASSERT_NE(code_object_id, 0u);

    {
        auto lk = std::unique_lock{collector.mtx};
        ASSERT_EQ(collector.events.size(), 3u);
        EXPECT_EQ(collector.events[0].storage_type, ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_NONE);
        EXPECT_EQ(collector.events[0].uri,
                  "memory://" + std::to_string(::getpid()) + "#offset=0&size=0");
        EXPECT_EQ(collector.events[1].kernel_name, "sym_v1.kd");
        EXPECT_EQ(collector.events[2].kernel_name, "sym_v2.kd");
    }

    ASSERT_EQ(rocprofiler_notify_code_object_unload(code_object_id), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);
}

TEST(code_object_notify, thread_trace_registry_and_iterate_loaded)
{
    const auto* gpu = find_first_gpu_agent();
    if(!gpu) GTEST_SKIP() << "no GPU agent available";

    struct tt_event_t
    {
        rocprofiler_agent_id_t agent{0};
        uint64_t               id{0};
        uint64_t               addr{0};
        uint64_t               size{0};
    };
    std::vector<tt_event_t> loads{};
    std::vector<uint64_t>   unloads{};

    auto registry = thread_trace::code_object::CodeobjCallbackRegistry{
        [&](rocprofiler_agent_id_t agent, uint64_t id, uint64_t addr, uint64_t size) {
            loads.push_back({agent, id, addr, size});
        },
        [&](uint64_t id) { unloads.push_back(id); }};

    auto     info = make_load_info(gpu->drm_render_minor, nullptr, 0, nullptr, 0);
    uint64_t id   = 0;
    ASSERT_EQ(rocprofiler_notify_code_object_load(&info, &id), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(loads.size(), 1u);
    EXPECT_EQ(loads[0].agent.handle, gpu->id.handle);
    EXPECT_EQ(loads[0].id, id);
    EXPECT_EQ(loads[0].addr, static_cast<uint64_t>(info.load_delta));
    EXPECT_EQ(loads[0].size, info.load_size);

    // Late-registered listener must observe already-loaded external code objects via
    // IterateLoaded()
    std::vector<tt_event_t> late_loads{};
    auto                    late_registry = thread_trace::code_object::CodeobjCallbackRegistry{
        [&](rocprofiler_agent_id_t agent, uint64_t co_id, uint64_t addr, uint64_t size) {
            late_loads.push_back({agent, co_id, addr, size});
        },
        [](uint64_t) {}};
    late_registry.IterateLoaded();
    bool found_in_iterate = false;
    for(const auto& ev : late_loads)
        if(ev.id == id) found_in_iterate = true;
    EXPECT_TRUE(found_in_iterate);

    // Unloading an unknown ID must not notify thread_trace registries
    EXPECT_EQ(rocprofiler_notify_code_object_unload(id + 9999),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_TRUE(unloads.empty());

    ASSERT_EQ(rocprofiler_notify_code_object_unload(id), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(unloads.size(), 1u);
    EXPECT_EQ(unloads[0], id);
}

TEST(code_object_notify, device_thread_trace_code_object_shell_without_hsa)
{
    const auto* gpu = find_first_gpu_agent();
    if(!gpu) GTEST_SKIP() << "no GPU agent available";
    if(common::get_env("ROCPROFILER_SQTT_FORCE_HSA", false) ||
       !kfd::kfd_copy_queue_t::is_supported(gpu->gfx_target_version) ||
       !common::filesystem::exists("/dev/kfd"))
    {
        GTEST_SKIP() << "Direct KFD thread trace not supported on this agent";
    }

    auto shader_cb = [](rocprofiler_thread_trace_shader_data_t, rocprofiler_user_data_t) {};

    thread_trace::thread_trace_parameter_pack codeobj_params{};
    codeobj_params.shader_cb_fn  = shader_cb;
    codeobj_params.buffer_size   = 0x100000;
    codeobj_params.resource_mode = ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_CODE_OBJECT;

    thread_trace::DeviceThreadTracer tracer{};
    tracer.add_agent(gpu->id, codeobj_params);

    // Shell ThreadTracerAgent is registered immediately in CODE_OBJECT mode, with deferred alloc.
    ASSERT_EQ(tracer.get_agents().count(gpu->id), 1u);
    EXPECT_EQ(tracer.get_agents().at(gpu->id)->factory, nullptr);

    // Re-configuring to HSA mode replaces/removes the pre-allocated CODE_OBJECT shell.
    auto hsa_params          = codeobj_params;
    hsa_params.resource_mode = ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_HSA;
    tracer.add_agent(gpu->id, hsa_params);
    EXPECT_EQ(tracer.get_agents().count(gpu->id), 0u);

    // Re-configure back to CODE_OBJECT mode, verify start/stop keep allocation deferred.
    tracer.add_agent(gpu->id, codeobj_params);
    ASSERT_EQ(tracer.get_agents().count(gpu->id), 1u);
    tracer.start_context();
    EXPECT_EQ(tracer.get_agents().at(gpu->id)->factory, nullptr);
    tracer.stop_context();
    tracer.resource_deinit();
}

TEST(code_object_notify, device_thread_trace_notify_triggers_kfd_start)
{
    // Bootstrap the process KFD VM via hsa_init() without registering HSA tables with
    // rocprofiler-sdk (thread_trace::initialize(HsaApiTable*) is never called), matching
    // non-ROCr runtimes like HRX that acquire the KFD VM before loading code objects.
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);

    const auto* gpu = find_first_gpu_agent();
    if(!gpu) GTEST_SKIP() << "no GPU agent available";
    if(common::get_env("ROCPROFILER_SQTT_FORCE_HSA", false) ||
       !kfd::kfd_copy_queue_t::is_supported(gpu->gfx_target_version) ||
       !common::filesystem::exists("/dev/kfd"))
    {
        GTEST_SKIP() << "Direct KFD thread trace not supported on this agent";
    }

    auto shader_cb = [](rocprofiler_thread_trace_shader_data_t, rocprofiler_user_data_t) {};

    thread_trace::thread_trace_parameter_pack codeobj_params{};
    codeobj_params.shader_cb_fn  = shader_cb;
    codeobj_params.buffer_size   = 0x1000000;
    codeobj_params.resource_mode = ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_CODE_OBJECT;

    thread_trace::DeviceThreadTracer tracer{};
    tracer.add_agent(gpu->id, codeobj_params);
    ASSERT_EQ(tracer.get_agents().count(gpu->id), 1u);
    tracer.start_context();
    EXPECT_EQ(tracer.get_agents().at(gpu->id)->factory, nullptr);

    auto     info = make_load_info(gpu->drm_render_minor, nullptr, 0, nullptr, 0);
    uint64_t id   = 0;
    ASSERT_EQ(rocprofiler_notify_code_object_load(&info, &id), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_NE(tracer.get_agents().at(gpu->id)->factory, nullptr);

    ASSERT_EQ(rocprofiler_notify_code_object_unload(id), ROCPROFILER_STATUS_SUCCESS);
    tracer.stop_context();
    tracer.resource_deinit();
}

TEST(code_object_notify, concurrent_load_and_unload)
{
    const auto* gpu = find_first_gpu_agent();
    if(!gpu) GTEST_SKIP() << "no GPU agent available";

    callback_collector_t collector{};
    auto                 ctx = create_and_start_code_object_context(collector);

    constexpr int                kThreads    = 4;
    constexpr int                kIterations = 16;
    std::mutex                   id_mtx{};
    std::unordered_set<uint64_t> seen_ids{};
    std::vector<std::thread>     threads{};
    threads.reserve(kThreads);

    for(int t = 0; t < kThreads; ++t)
    {
        threads.emplace_back([&, t]() {
            for(int i = 0; i < kIterations; ++i)
            {
                std::string name = "k_" + std::to_string(t) + "_" + std::to_string(i) + ".kd";
                uint64_t    addr = 0x7200000000ULL + (static_cast<uint64_t>(t) << 20) +
                                (static_cast<uint64_t>(i) << 8);
                auto sym = make_symbol(name.c_str(), addr, addr + 0x40);
                const rocprofiler_external_kernel_symbol_t* ptr = &sym;
                auto info = make_load_info(gpu->drm_render_minor, nullptr, 0, &ptr, 1);

                uint64_t id = 0;
                ASSERT_EQ(rocprofiler_notify_code_object_load(&info, &id),
                          ROCPROFILER_STATUS_SUCCESS);
                ASSERT_NE(id, 0u);
                {
                    auto lk = std::unique_lock{id_mtx};
                    EXPECT_TRUE(seen_ids.insert(id).second);
                }
                ASSERT_EQ(rocprofiler_notify_code_object_unload(id), ROCPROFILER_STATUS_SUCCESS);
            }
        });
    }
    for(auto& th : threads)
        th.join();

    EXPECT_EQ(seen_ids.size(), static_cast<size_t>(kThreads * kIterations));
    {
        auto lk = std::unique_lock{collector.mtx};
        // Each iteration emits: CO_LOAD(LOAD), SYM(LOAD), CO_LOAD(UNLOAD), SYM(UNLOAD)
        EXPECT_EQ(collector.events.size(), static_cast<size_t>(kThreads * kIterations * 4));
    }

    EXPECT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);
}

// Keep last so running the binary without --gtest_filter does not shut down earlier tests.
TEST(code_object_notify, finalize_unloads_remaining_and_rejects_future_loads)
{
    const auto* gpu = find_first_gpu_agent();
    if(!gpu) GTEST_SKIP() << "no GPU agent available";

    callback_collector_t collector{};
    auto                 ctx = create_and_start_code_object_context(collector);

    auto sym = make_symbol("still_loaded.kd", 0x7300001000ULL, 0x7300001040ULL);
    const rocprofiler_external_kernel_symbol_t* ptr = &sym;
    auto     info = make_load_info(gpu->drm_render_minor, nullptr, 0, &ptr, 1);
    uint64_t id   = 0;
    ASSERT_EQ(rocprofiler_notify_code_object_load(&info, &id), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_TRUE(code_object::locate_kernel(sym.kernel_object).has_value());

    code_object::finalize();

    EXPECT_FALSE(code_object::locate_kernel(sym.kernel_object).has_value());
    {
        auto lk = std::unique_lock{collector.mtx};
        ASSERT_EQ(collector.events.size(), 4u);
        EXPECT_EQ(collector.events[2].operation, ROCPROFILER_CODE_OBJECT_LOAD);
        EXPECT_EQ(collector.events[2].phase, ROCPROFILER_CALLBACK_PHASE_UNLOAD);
        EXPECT_EQ(collector.events[2].code_object_id, id);
        EXPECT_EQ(collector.events[3].operation,
                  ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER);
        EXPECT_EQ(collector.events[3].phase, ROCPROFILER_CALLBACK_PHASE_UNLOAD);
    }

    // Future loads after finalize must fail cleanly; late unloads succeed as no-ops.
    uint64_t after_id = 0xdeadbeefULL;
    EXPECT_EQ(rocprofiler_notify_code_object_load(&info, &after_id),
              ROCPROFILER_STATUS_ERROR_FINALIZED);
    EXPECT_EQ(after_id, 0u);
    EXPECT_EQ(rocprofiler_notify_code_object_unload(id), ROCPROFILER_STATUS_SUCCESS);

    EXPECT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);
}
