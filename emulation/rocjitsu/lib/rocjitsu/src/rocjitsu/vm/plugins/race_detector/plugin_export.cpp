// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file plugin_export.cpp
/// @brief Loader exports for librocjitsu_plugin_race.so.
///
/// Kept separate from plugin.cpp so the plugin sources can also be linked
/// into the unit-test binary without colliding on the shared loader exports.

#include "rocjitsu/vm/plugins/plugin_exports.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"

ROCJITSU_DEFINE_PLUGIN(rocjitsu::plugins::race_detector::RaceDetectorPlugin, "race",
                       R"({"trace_context":{"type":"number","default":128,
                       "description":"Instruction context before elision (2-256); waits, barriers and control flow are retained."},
                       "lds_waw":{"type":"boolean","default":false,
                       "description":"Report unordered overlapping LDS writes, regardless of stored values or later reads."},
                       "global_max_records":{"type":"number","default":0,
                       "description":"Maximum global access range records per gfx1250 dispatch. Zero disables global checking."},
                       "trace":{"type":"object","optional":true,
                       "description":"Trace one dispatch and workgroup, with optional event filters."},
                       "lds_flush":{"type":"boolean","default":false,
                       "description":"On CDNA 5, report missing LDS flushes between DS or FLAT writes and tensor or asynchronous stores from LDS. To also check loads into LDS, enable lds_waw."}})")
