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

// C half of the code_object_notify ABI test.
// Compiles <rocprofiler-sdk/experimental/code_object_notify.h> as pure C and exposes
// struct sizes, alignments, and field offsets so the C++ test verifies layout parity.

#include <rocprofiler-sdk/experimental/code_object_notify.h>

#include <stddef.h>
#include <stdint.h>

typedef struct rocprofiler_external_agent_id_t         ext_agent_c_t;
typedef struct rocprofiler_external_kernel_symbol_t    ext_sym_c_t;
typedef struct rocprofiler_external_code_object_load_t ext_load_c_t;

size_t
rocprofiler_test_c_ext_agent_size(void)
{
    return sizeof(ext_agent_c_t);
}

size_t
rocprofiler_test_c_ext_agent_align(void)
{
    return _Alignof(ext_agent_c_t);
}

size_t
rocprofiler_test_c_ext_agent_offset_type(void)
{
    return offsetof(ext_agent_c_t, type);
}

size_t
rocprofiler_test_c_ext_agent_offset_reserved(void)
{
    return offsetof(ext_agent_c_t, reserved);
}

size_t
rocprofiler_test_c_ext_agent_offset_value(void)
{
    return offsetof(ext_agent_c_t, value);
}

size_t
rocprofiler_test_c_ext_agent_value_size(void)
{
    return sizeof(((ext_agent_c_t*) 0)->value);
}

size_t
rocprofiler_test_c_ext_agent_offset_win_luid(void)
{
    return offsetof(ext_agent_c_t, value.windows_adapter.luid);
}

size_t
rocprofiler_test_c_ext_agent_offset_win_phys_idx(void)
{
    return offsetof(ext_agent_c_t, value.windows_adapter.physical_adapter_index);
}

size_t
rocprofiler_test_c_ext_agent_offset_win_reserved(void)
{
    return offsetof(ext_agent_c_t, value.windows_adapter.reserved);
}

size_t
rocprofiler_test_c_ext_sym_size(void)
{
    return sizeof(ext_sym_c_t);
}

size_t
rocprofiler_test_c_ext_sym_align(void)
{
    return _Alignof(ext_sym_c_t);
}

size_t
rocprofiler_test_c_ext_sym_offset_size(void)
{
    return offsetof(ext_sym_c_t, size);
}

size_t
rocprofiler_test_c_ext_sym_offset_kernel_name(void)
{
    return offsetof(ext_sym_c_t, kernel_name);
}

size_t
rocprofiler_test_c_ext_sym_offset_kernel_object(void)
{
    return offsetof(ext_sym_c_t, kernel_object);
}

size_t
rocprofiler_test_c_ext_sym_offset_kernel_entry_address(void)
{
    return offsetof(ext_sym_c_t, kernel_entry_address);
}

size_t
rocprofiler_test_c_ext_sym_offset_kernel_code_entry_byte_offset(void)
{
    return offsetof(ext_sym_c_t, kernel_code_entry_byte_offset);
}

size_t
rocprofiler_test_c_ext_sym_offset_kernarg_segment_size(void)
{
    return offsetof(ext_sym_c_t, kernarg_segment_size);
}

size_t
rocprofiler_test_c_ext_sym_offset_kernarg_segment_alignment(void)
{
    return offsetof(ext_sym_c_t, kernarg_segment_alignment);
}

size_t
rocprofiler_test_c_ext_sym_offset_group_segment_size(void)
{
    return offsetof(ext_sym_c_t, group_segment_size);
}

size_t
rocprofiler_test_c_ext_sym_offset_private_segment_size(void)
{
    return offsetof(ext_sym_c_t, private_segment_size);
}

size_t
rocprofiler_test_c_ext_sym_offset_sgpr_count(void)
{
    return offsetof(ext_sym_c_t, sgpr_count);
}

size_t
rocprofiler_test_c_ext_sym_offset_arch_vgpr_count(void)
{
    return offsetof(ext_sym_c_t, arch_vgpr_count);
}

size_t
rocprofiler_test_c_ext_sym_offset_accum_vgpr_count(void)
{
    return offsetof(ext_sym_c_t, accum_vgpr_count);
}

size_t
rocprofiler_test_c_ext_sym_offset_reserved(void)
{
    return offsetof(ext_sym_c_t, reserved);
}

size_t
rocprofiler_test_c_ext_load_size(void)
{
    return sizeof(ext_load_c_t);
}

size_t
rocprofiler_test_c_ext_load_align(void)
{
    return _Alignof(ext_load_c_t);
}

size_t
rocprofiler_test_c_ext_load_offset_size(void)
{
    return offsetof(ext_load_c_t, size);
}

size_t
rocprofiler_test_c_ext_load_offset_agent_id(void)
{
    return offsetof(ext_load_c_t, agent_id);
}

size_t
rocprofiler_test_c_ext_load_offset_load_base(void)
{
    return offsetof(ext_load_c_t, load_base);
}

size_t
rocprofiler_test_c_ext_load_offset_load_size(void)
{
    return offsetof(ext_load_c_t, load_size);
}

size_t
rocprofiler_test_c_ext_load_offset_load_delta(void)
{
    return offsetof(ext_load_c_t, load_delta);
}

size_t
rocprofiler_test_c_ext_load_offset_memory_base(void)
{
    return offsetof(ext_load_c_t, memory_base);
}

size_t
rocprofiler_test_c_ext_load_offset_memory_size(void)
{
    return offsetof(ext_load_c_t, memory_size);
}

size_t
rocprofiler_test_c_ext_load_offset_uri(void)
{
    return offsetof(ext_load_c_t, uri);
}

size_t
rocprofiler_test_c_ext_load_offset_symbols(void)
{
    return offsetof(ext_load_c_t, symbols);
}

size_t
rocprofiler_test_c_ext_load_offset_symbol_count(void)
{
    return offsetof(ext_load_c_t, symbol_count);
}
