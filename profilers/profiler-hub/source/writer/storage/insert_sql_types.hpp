// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "profiler-hub/cpp/version.hpp"

namespace profiler_hub::writer
{

/**
 * The SQL of one write API version: the sdk schema it writes and one INSERT per table.
 * Table names end in {{uuid}}, like in the schema.
 */
struct insert_sql_t
{
    version_t schema_version;

    const char* string;
    const char* node;
    const char* process;
    const char* thread;
    const char* agent;
    const char* pmc;
    const char* stream;
    const char* queue;
    const char* code_object;
    const char* kernel_symbol;
    const char* track;
    const char* event;
    const char* arg;
    const char* pmc_event;
    const char* region;
    const char* sample;
    const char* kernel_dispatch;
    const char* memory_copy;
    const char* memory_alloc;
};

}  // namespace profiler_hub::writer
