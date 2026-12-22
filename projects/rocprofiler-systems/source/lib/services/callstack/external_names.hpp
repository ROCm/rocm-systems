// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Names that still live in external/cpu-snap. This file goes when they have moved here.

#include <cpu_snap/core/chunk_framer.hpp>
#include <cpu_snap/core/frame_limits.hpp>
#include <cpu_snap/core/records.hpp>
#include <cpu_snap/core/types.hpp>
#include <cpu_snap/sampling/clock_kind.hpp>
#include <cpu_snap/sampling/dl_module_watcher.hpp>
#include <cpu_snap/sampling/flat_tid_map.hpp>
#include <cpu_snap/sampling/frame_trie.hpp>
#include <cpu_snap/sampling/temporal_diff_filter.hpp>
#include <cpu_snap/sampling/time.hpp>

namespace rocprofsys::services::callstack
{
using ::cpu_snap::core::chunk_framer;
using ::cpu_snap::core::chunk_header;
using ::cpu_snap::core::k_default_callchain_depth;
using ::cpu_snap::core::k_default_chunk_bytes;
using ::cpu_snap::core::maps_delta_record;
using ::cpu_snap::core::maps_init_record;
using ::cpu_snap::core::module_info;
using ::cpu_snap::core::new_node_record;
using ::cpu_snap::core::record_type;
using ::cpu_snap::core::record_variant;
using ::cpu_snap::core::sample_record;
using ::cpu_snap::core::sink_fn;
using ::cpu_snap::core::type_of;
using ::cpu_snap::sampling::clock_kind;
using ::cpu_snap::sampling::dl_module_watcher;
using ::cpu_snap::sampling::flat_tid_map;
using ::cpu_snap::sampling::internal::frame_trie;
using ::cpu_snap::sampling::internal::temporal_diff_filter;
using ::cpu_snap::sampling::utils::clock_now_ns;
}  // namespace rocprofsys::services::callstack
