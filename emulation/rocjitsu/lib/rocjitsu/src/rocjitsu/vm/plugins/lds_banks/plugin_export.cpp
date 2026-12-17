// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file plugin_export.cpp
/// @brief Loader exports for librocjitsu_plugin_lds-banks.so.

#include "rocjitsu/vm/plugins/lds_banks/plugin.h"
#include "rocjitsu/vm/plugins/plugin_exports.h"

ROCJITSU_DEFINE_PLUGIN(rocjitsu::plugins::lds_banks::LdsBanksPlugin, "lds-banks", R"json({})json")
