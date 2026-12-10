// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Internal. What every version writer has, whatever API version it writes: the context
// and the writer of the records that are the same in every version (api::common). The
// version writers of a version derive from it and add the writers of its own structs.
#pragma once

#include "writers/shared/info_writer.hpp"
#include "writers/shared/writer_context.hpp"

#include <profiler-hub/cpp/storage.hpp>

#include <memory>

namespace profiler_hub::writers
{

class writer_resources
{
public:
    virtual ~writer_resources() = default;

    writer_resources(const writer_resources&)            = delete;
    writer_resources& operator=(const writer_resources&) = delete;
    writer_resources(writer_resources&&)                 = delete;
    writer_resources& operator=(writer_resources&&)      = delete;

    void flush() { ctx->backend->flush(); }

    // The storage has to outlive the context, so it is declared first.
    std::unique_ptr<storage_t>      storage;
    std::shared_ptr<writer_context> ctx;

    // Set by the version writers, which own the statements the writer uses.
    std::unique_ptr<info_writer> info;

protected:
    explicit writer_resources(std::unique_ptr<storage_t> storage_in)
    : storage(std::move(storage_in))
    , ctx(writer_context_factory::create(storage))
    {}
};

}  // namespace profiler_hub::writers
