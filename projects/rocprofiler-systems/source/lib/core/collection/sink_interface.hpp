// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/counter_schema.hpp"

#include <cstdint>
#include <span>

namespace rocprofsys::collection
{
/** Where sources write. All methods may be called from any thread, concurrently. */
class sink_interface
{
public:
    sink_interface()                                 = default;
    sink_interface(const sink_interface&)            = delete;
    sink_interface& operator=(const sink_interface&) = delete;
    sink_interface(sink_interface&&)                 = delete;
    sink_interface& operator=(sink_interface&&)      = delete;
    virtual ~sink_interface()                        = default;

    /**
     * Registers a schema. Equal schemas get the same id (also across re-setup).
     * @throws std::invalid_argument for a schema without columns
     */
    [[nodiscard]] virtual schema_id register_schema(
        const counter_schema& description) = 0;

    /**
     * One sample of a registered schema: one value per column, k_no_value where there is
     * none. `values` only has to live until the call returns. Never throws: a sample the
     * storage rejects is dropped and counted.
     */
    virtual void write_sample(schema_id schema, std::uint64_t timestamp_ns,
                              std::span<const double> values) noexcept = 0;

    /** A pause of all sources that began at begin_ns (timeline ns). Never throws. */
    virtual void write_gap(std::uint64_t begin_ns) noexcept = 0;
};
}  // namespace rocprofsys::collection
