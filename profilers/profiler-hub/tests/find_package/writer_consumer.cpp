// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <profiler-hub/cpp/writer/writer.hpp>

#include <filesystem>

int
main(int argc, char** argv)
{
    if(argc != 2 || !profiler_hub::is_writer_api_supported(1)) return 1;
    profiler_hub::writer_t writer{ argv[1] };
    writer.register_string("installed-package");
    writer.flush_in_memory_data_to_disk();
    return std::filesystem::remove(argv[1]) ? 0 : 1;
}
