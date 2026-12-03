/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <string>
#include <vector>

namespace Catch {
struct ConfigData;
}

namespace HipTest {
namespace Isolation {
int initialize();
int configure(const Catch::ConfigData& config, const std::vector<std::string>& customArguments);
void invoke(const char* name, void (*body)());
int finish(int status);
}  // namespace Isolation
}  // namespace HipTest
