// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "node_info.hpp"
#include <cstdint>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sys/utsname.h>
#include <system_error>

#include "logger/debug.hpp"

namespace rocprofsys
{

node_info::node_info()
{
    if(auto boot_id_file = std::ifstream{ "/proc/sys/kernel/random/boot_id" };
       !(boot_id_file >> boot_id))
    {
        LOG_WARNING("Error: Unable to read the boot ID from "
                    "/proc/sys/kernel/random/boot_id!");
    }

    std::error_code error;
    pid_namespace = std::filesystem::read_symlink("/proc/self/ns/pid", error).string();
    if(error)
    {
        LOG_WARNING("Error: Unable to read the PID namespace from /proc/self/ns/pid: {}",
                    error.message());
    }

    struct utsname sys_info;
    if(uname(&sys_info) != 0)
    {
        LOG_WARNING("Error: Unable to get system information!");
        return;
    }

    system_name = sys_info.sysname;
    node_name   = sys_info.nodename;
    release     = sys_info.release;
    version     = sys_info.version;
    machine     = sys_info.machine;
    domain_name = sys_info.domainname;

    auto ifs = std::ifstream{ "/etc/machine-id" };
    if(!ifs.is_open())
    {
        LOG_WARNING("Error: Unable to open /etc/machine-id!");
        return;
    }
    if(!(ifs >> machine_id) || machine_id.empty())
    {
        LOG_WARNING("Error: Unable to read machine ID from /etc/machine-id!");
    }

    hash =
        std::hash<std::string>{}(machine_id) % std::numeric_limits<std::int64_t>::max();
    id = hash % std::numeric_limits<size_t>::max();
}

node_info&
node_info::get_instance()
{
    static node_info instance;
    return instance;
}

}  // namespace rocprofsys
