// MIT License
//
// Copyright (c) 2017-2025 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

// One IP instance from the IP-discovery tree.
struct discovery_table_entry_t
{
    int                   die{0};
    std::vector<uint32_t> segments{};  // Base address segments listed in base_addr
    int                   major{0};
    int                   minor{0};
    int                   revision{0};
    int                   id{0};        // Instance directory number
    int                   instance{0};  // Value from the num_instance file
    std::string           ipname{};
};

using discovery_table_t = std::vector<discovery_table_entry_t>;

// AQLPROFILE_INTERNAL_CUSTOM_IP_DISCOVERY_PATH replaces the sysfs PCI device directory, so the IP
// discovery tree is read from <path>/ip_discovery. Only gfx10 to gfx12 read it; gfx9 uses
// built-in register offsets.
bool
use_custom_ip_discovery_path();

discovery_table_t
parse_ip_discovery(uint32_t domain, uint32_t bdf);
