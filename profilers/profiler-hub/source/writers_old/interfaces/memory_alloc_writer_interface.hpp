// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "profiler-hub/cpp/writer_types_old.hpp"
#include "writers_old/interfaces/api_writer_base.hpp"

namespace profiler_hub
{

template <typename Derived>
class memory_alloc_writer_interface : public api_writer_base<Derived>
{
public:
    void insert(const writer_types_old::memory_alloc_data_t& data,
                const writer_types_old::trace_environment_t& trace_env)
    {
        this->self().insert_impl(data, trace_env);
    }
};

}  // namespace profiler_hub
