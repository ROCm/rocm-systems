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
                       "trace":{"type":"object","optional":true,
                       "description":"Trace one dispatch and workgroup, with optional event filters."},
                       "lds_flush":{"type":"boolean","default":false,
                       "description":"On CDNA 5, report a tensor or asynchronous copy of LDS bytes stored by an earlier DS or FLAT write, when no LDS flush is ordered between the write and the copy."}})")
