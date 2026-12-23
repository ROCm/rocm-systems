// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>

namespace rocprofsys
{

struct node_info
{
private:
    node_info();

public:
    ~node_info()                               = default;
    node_info(const node_info&)                = default;
    node_info(node_info&&) noexcept            = default;
    node_info& operator=(const node_info&)     = default;
    node_info& operator=(node_info&&) noexcept = default;

    static node_info& get_instance();

    std::uint64_t id   = 0;
    std::uint64_t hash = 0;
    std::string   machine_id;
    std::string   system_name;
    std::string   node_name;
    std::string   release;
    std::string   version;
    std::string   machine;
    std::string   domain_name;
    std::string   boot_id;        // /proc/sys/kernel/random/boot_id
    std::string   pid_namespace;  // /proc/self/ns/pid link target
};

const node_info&
get_node_info();
}  // namespace rocprofsys
