// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/v1/writer_types.hpp>

#include "writer/core/keys.hpp"
#include "writer/core/registry.hpp"
#include "writer/core/writer_state.hpp"
#include "writer/interfaces/rows.hpp"

#include <optional>
#include <vector>

namespace profiler_hub::writer
{

// One function per v1 record type. Each checks the record, resolves what it refers to and
// hands finished rows to the storage. A later API version adds an overload for a record
// it changes, and keeps using these for the others.

// Register: one row, no transaction. The entity counts as registered once its row is
// stored. Registering it again is a warning.
void
record(writer_state_t& state, const writer_types::v1::node_info_t& node);
void
record(writer_state_t& state, const writer_types::v1::process_info_t& process);
void
record(writer_state_t& state, const writer_types::v1::agent_info_t& agent);
void
record(writer_state_t& state, const writer_types::v1::pmc_info_t& pmc);
void
record(writer_state_t& state, const writer_types::v1::thread_info_t& thread);
void
record(writer_state_t& state, const writer_types::v1::stream_info_t& stream);
void
record(writer_state_t& state, const writer_types::v1::queue_info_t& queue);
void
record(writer_state_t& state, const writer_types::v1::code_object_info_t& code_object);
void
record(writer_state_t& state, const writer_types::v1::kernel_symbol_info_t& symbol);
void
record(writer_state_t& state, const writer_types::v1::track_info_t& track);

// Insert: all rows in one transaction. The record is checked before the transaction
// begins.
void
record(writer_state_t&                              state,
       const writer_types::v1::region_data_t&       region,
       const writer_types::v1::trace_environment_t& environment);
void
record(writer_state_t&                               state,
       const writer_types::v1::pmc_event_data_t&     pmc_event,
       const writer_types::v1::pmc_info_unique_id_t& pmc_id);
void
record(writer_state_t&                                 state,
       const writer_types::v1::kernel_dispatch_data_t& dispatch,
       const writer_types::v1::trace_environment_t&    environment);
void
record(writer_state_t&                              state,
       const writer_types::v1::memory_copy_data_t&  copy,
       const writer_types::v1::trace_environment_t& environment);
void
record(writer_state_t&                              state,
       const writer_types::v1::memory_alloc_data_t& alloc,
       const writer_types::v1::trace_environment_t& environment);

// The parts the functions above are made of, for the record functions of later versions.
namespace v1
{

[[nodiscard]] agent_key_t
to_key(const writer_types::v1::agent_unique_id_t& agent);
[[nodiscard]] std::optional<agent_key_t>
to_key(const std::optional<writer_types::v1::agent_unique_id_t>& agent);
[[nodiscard]] pmc_key_t
to_key(const writer_types::v1::pmc_info_unique_id_t& pmc);
[[nodiscard]] track_key_t
to_key(const writer_types::v1::track_info_t& track);

void
check_event(const std::optional<writer_types::v1::event_data_t>& event);

void
check_args(const std::vector<writer_types::v1::arg_data_t>& args, bool has_event);

/**
 * The track of the sample an insert adds by itself. There is one when the environment has
 * a track_name and the record has an event. The environment then needs a thread_id too.
 * Without an event the track_name is ignored.
 */
[[nodiscard]] std::optional<row_id_t>
find_sample_track(const registry_t&                            registry,
                  const writer_types::v1::trace_environment_t& environment,
                  bool                                         has_event);

/** Returns the row id of the event, or nothing when the record has none. */
[[nodiscard]] std::optional<row_id_t>
store_event(writer_state_t&                                      state,
            const std::optional<writer_types::v1::event_data_t>& event);

void
store_args(writer_state_t&                                  state,
           const std::vector<writer_types::v1::arg_data_t>& args,
           const std::optional<row_id_t>&                   event_id);

/** Adds the sample for a track from find_sample_track(). Does nothing without one. */
void
store_sample(writer_state_t&                  state,
             const std::optional<row_id_t>&   track_id,
             const std::optional<row_id_t>&   event_id,
             writer_types::v1::timestamp_ns_t timestamp);

}  // namespace v1

}  // namespace profiler_hub::writer
