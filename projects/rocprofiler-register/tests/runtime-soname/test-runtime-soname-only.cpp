// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "hsa-runtime.hpp"

#include <rocprofiler-register/rocprofiler-register.h>

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>

namespace
{
namespace fs = std::filesystem;

struct remove_directory
{
    fs::path value;

    ~remove_directory()
    {
        auto ec = std::error_code{};
        fs::remove_all(value, ec);
    }
};

bool
copy_library(const fs::path& source, const fs::path& destination)
{
    auto ec = std::error_code{};
    if(!fs::is_regular_file(source, ec) || ec)
    {
        std::cerr << "Test FAILED: fixture library does not exist: " << source << '\n';
        return false;
    }

    fs::copy_file(source, destination, fs::copy_options::overwrite_existing, ec);
    if(ec)
    {
        std::cerr << "Test FAILED: could not copy " << source << " to " << destination
                  << ": " << ec.message() << '\n';
        return false;
    }
    return true;
}

bool
verify_loaded_library(const char* symbol_name, const fs::path& expected_library)
{
    dlerror();
    auto* symbol = dlsym(RTLD_DEFAULT, symbol_name);
    if(auto* error = dlerror(); error != nullptr || symbol == nullptr)
    {
        std::cerr << "Test FAILED: could not find " << symbol_name << ": "
                  << ((error != nullptr) ? error : "symbol address was null") << '\n';
        return false;
    }

    auto info = Dl_info{};
    if(dladdr(symbol, &info) == 0 || info.dli_fname == nullptr)
    {
        std::cerr << "Test FAILED: could not identify the library providing "
                  << symbol_name << '\n';
        return false;
    }

    auto ec = std::error_code{};
    if(!fs::equivalent(fs::path{ info.dli_fname }, expected_library, ec) || ec)
    {
        std::cerr << "Test FAILED: " << symbol_name << " was loaded from "
                  << info.dli_fname << " instead of the expected runtime library at "
                  << expected_library << '\n';
        return false;
    }

    std::cout << "Verified " << symbol_name << " loaded from " << info.dli_fname << '\n';
    return true;
}

bool
verify_sdk_received_api_table()
{
    // Resolving rocprofiler_set_api_table proves only that the SDK was loaded. The
    // fixture counter proves rocprofiler-register continued far enough to propagate HSA
    // after helper selection failed.
    using get_call_count_t = uint32_t (*)();
    auto* get_call_count   = reinterpret_cast<get_call_count_t>(
        dlsym(RTLD_DEFAULT, "rocprofiler_test_set_api_table_calls"));
    if(get_call_count == nullptr || get_call_count() == 0)
    {
        std::cerr << "Test FAILED: startup SDK did not receive the HSA API table\n";
        return false;
    }
    return true;
}

int
run_child(std::string_view mode,
          const fs::path&  register_library,
          const fs::path&  expected_library,
          const fs::path&  expected_sdk_library)
{
    if(!verify_loaded_library("rocprofiler_register_library_api_table", register_library))
        return 1;

    hsa_init();

    if(mode == "sdk" || mode == "sdk-attach-helper-missing")
    {
        if(!verify_loaded_library("rocprofiler_set_api_table", expected_library))
            return 1;
        if(!verify_sdk_received_api_table()) return 1;
    }
    else if(mode == "attach" || mode == "attach-core")
    {
        if(!verify_loaded_library("rocprofiler_attach_set_api_table", expected_library))
            return 1;
    }
    else
    {
        std::cerr << "Test FAILED: unknown child mode " << mode << '\n';
        return 1;
    }

    if(mode == "attach-core")
    {
        using register_attach_t =
            rocprofiler_register_error_code_t (*)(const char*, const char*);
        auto* register_attach = reinterpret_cast<register_attach_t>(
            dlsym(RTLD_DEFAULT, "rocprofiler_register_attach"));
        if(register_attach == nullptr)
        {
            std::cerr << "Test FAILED: could not find rocprofiler_register_attach\n";
            return 1;
        }

        constexpr auto* tool   = "runtime-soname-unused-tool";
        constexpr auto* filter = "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX";
        constexpr auto* extra  = "ROCPROF_TEST_REJECTED_ATTACH_ONLY";
        if(setenv("ROCP_TOOL_LIBRARIES", "runtime-soname-startup-tool", 1) != 0 ||
           setenv(filter, "original", 1) != 0 || unsetenv(extra) != 0 ||
           register_attach(nullptr, tool) != ROCP_REG_SUCCESS)
        {
            std::cerr << "Test FAILED: initial attachment was not accepted\n";
            return 1;
        }
        if(!verify_loaded_library("rocprofiler_set_api_table", expected_sdk_library))
            return 1;

        constexpr char assignments[] = "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX\0rejected\0"
                                       "ROCPROF_TEST_REJECTED_ATTACH_ONLY\0new";
        struct
        {
            uint32_t count;
            char     data[sizeof(assignments)];
        } request{ 2, {} };
        std::memcpy(request.data, assignments, sizeof(assignments));

        if(register_attach(reinterpret_cast<const char*>(&request), tool) !=
           ROCP_REG_ATTACH_KERNEL_INCLUDE_MISMATCH)
        {
            std::cerr << "Test FAILED: attach did not propagate the filter rejection\n";
            return 1;
        }
        const auto* restored = std::getenv(filter);
        if(!restored || std::string_view{ restored } != "original" ||
           std::getenv(extra) || register_attach(nullptr, tool) != ROCP_REG_SUCCESS)
        {
            std::cerr << "Test FAILED: rejected attach did not restore the accepted "
                         "environment\n";
            return 1;
        }
        // An ordinary SDK error can have the same value as a register filter error.
        if(setenv(filter, "non-protocol-error", 1) != 0)
        {
            std::cerr << "Test FAILED: could not configure the SDK fixture to return an "
                         "ordinary SDK error\n";
            return 1;
        }
        const auto status = register_attach(nullptr, tool);
        if(status != ROCP_REG_ROCPROFILER_ERROR)
        {
            std::cerr << "Test FAILED: expected a generic attach error ("
                      << ROCP_REG_ROCPROFILER_ERROR << ") for an ordinary SDK error, got "
                      << status << '\n';
            return 1;
        }
        if(setenv(filter, "original", 1) != 0 ||
           register_attach(nullptr, tool) != ROCP_REG_SUCCESS)
        {
            std::cerr << "Test FAILED: could not reattach with the original filter after "
                         "a generic SDK error\n";
            return 1;
        }
    }

    return 0;
}

bool
set_child_environment(const char*     mode,
                      const fs::path& runtime_directory,
                      const fs::path& register_library,
                      const fs::path& additional_library_directory,
                      const fs::path& register_library_override)
{
    unsetenv("ROCP_TOOL_ATTACH");
    unsetenv("ROCP_TOOL_LIBRARIES");
    unsetenv("ROCPROFILER_REGISTER_FORCE_LOAD");
    unsetenv("ROCPROFILER_REGISTER_LIBRARY");

    auto status = 0;
    if(std::string_view{ mode } == "sdk")
    {
        status = setenv("ROCPROFILER_REGISTER_FORCE_LOAD", "1", 1);
        if(status == 0) status = setenv("ROCP_TOOL_ATTACH", "0", 1);
    }
    else if(std::string_view{ mode } == "sdk-attach-helper-missing")
    {
        // Model a partial installation: attachment is requested, but startup SDK
        // profiling must remain available when no compatible helper can be selected.
        status = setenv("ROCPROFILER_REGISTER_FORCE_LOAD", "1", 1);
        if(status == 0) status = setenv("ROCP_TOOL_ATTACH", "1", 1);
    }
    else if(std::string_view{ mode } == "attach" ||
            std::string_view{ mode } == "attach-core")
        status = setenv("ROCP_TOOL_ATTACH", "1", 1);
    else
        return false;

    auto library_path = runtime_directory.string();
    if(!additional_library_directory.empty())
        library_path =
            additional_library_directory.string() + ":" + std::move(library_path);

    auto preload = register_library.string();
    if(auto* current = std::getenv("LD_PRELOAD"); current != nullptr && *current != '\0')
        preload = std::string{ current } + ":" + preload;

    if(status != 0 || setenv("LD_LIBRARY_PATH", library_path.c_str(), 1) != 0 ||
       setenv("LD_PRELOAD", preload.c_str(), 1) != 0 ||
       setenv("ROCPROFILER_REGISTER_LOG_LEVEL", "info", 1) != 0)
        return false;

    return register_library_override.empty() ||
           setenv("ROCPROFILER_REGISTER_LIBRARY", register_library_override.c_str(), 1) ==
               0;
}

bool
execute_child(const fs::path& executable,
              const char*     mode,
              const fs::path& runtime_directory,
              const fs::path& register_library,
              const fs::path& expected_library,
              const fs::path& additional_library_directory = {},
              const fs::path& register_library_override    = {},
              bool            expect_success               = true,
              const fs::path& expected_sdk_library         = {})
{
    auto child_pid = fork();
    if(child_pid < 0)
    {
        std::cerr << "Test FAILED: fork failed: " << std::strerror(errno) << '\n';
        return false;
    }

    if(child_pid == 0)
    {
        if(!set_child_environment(mode,
                                  runtime_directory,
                                  register_library,
                                  additional_library_directory,
                                  register_library_override))
        {
            std::fprintf(stderr, "Test FAILED: could not configure child environment\n");
            _exit(127);
        }

        execl(executable.c_str(),
              executable.c_str(),
              "--child",
              mode,
              register_library.c_str(),
              expected_library.c_str(),
              expected_sdk_library.c_str(),
              nullptr);
        std::fprintf(stderr, "Test FAILED: exec failed: %s\n", std::strerror(errno));
        _exit(127);
    }

    auto status = 0;
    if(waitpid(child_pid, &status, 0) != child_pid)
    {
        std::cerr << "Test FAILED: waitpid failed: " << std::strerror(errno) << '\n';
        return false;
    }

    if(expect_success && (!WIFEXITED(status) || WEXITSTATUS(status) != 0))
    {
        std::cerr << "Test FAILED: " << mode << " child did not exit successfully";
        if(WIFSIGNALED(status)) std::cerr << " (signal " << WTERMSIG(status) << ')';
        std::cerr << '\n';
        return false;
    }
    if(!expect_success && (!WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT))
    {
        std::cerr << "Test FAILED: " << mode
                  << " child did not abort after the invalid explicit override";
        if(WIFEXITED(status)) std::cerr << " (exit code " << WEXITSTATUS(status) << ')';
        if(WIFSIGNALED(status)) std::cerr << " (signal " << WTERMSIG(status) << ')';
        std::cerr << '\n';
        return false;
    }
    return true;
}
}  // namespace

int
main(int argc, char** argv)
{
    if(argc == 6 && std::string_view{ argv[1] } == "--child")
        return run_child(argv[2], argv[3], argv[4], argv[5]);

    if(argc != 14)
    {
        std::cerr << "Usage: " << argv[0]
                  << " <layout> <register-library> <register-soname> <sdk-v1-library> "
                     "<sdk-v1-soname> <sdk-unversioned> <sdk-v0-library> "
                     "<sdk-v0-soname> <attach-library> <attach-soname> "
                     "<attach-unversioned> <incompatible-attach-library> "
                     "<incompatible-attach-soname>\n";
        return 1;
    }

    auto layout = std::string_view{ argv[1] };

    auto ec = std::error_code{};
    auto runtime_directory_template =
        (fs::temp_directory_path(ec) / "rocprofiler-register-runtime-soname-XXXXXX")
            .string();
    if(ec)
    {
        std::cerr << "Test FAILED: could not locate temporary directory: " << ec.message()
                  << '\n';
        return 1;
    }

    auto* runtime_directory_value = mkdtemp(runtime_directory_template.data());
    if(runtime_directory_value == nullptr)
    {
        std::cerr << "Test FAILED: could not create temporary directory: "
                  << std::strerror(errno) << '\n';
        return 1;
    }
    auto runtime_directory = fs::path{ runtime_directory_value };
    auto cleanup           = remove_directory{ runtime_directory };

    auto register_library = runtime_directory / argv[3];
    if(!copy_library(argv[2], register_library)) return 1;

    auto        sdk_expected                 = fs::path{};
    auto        attach_expected              = fs::path{};
    auto        run_sdk                      = false;
    auto        run_attach                   = false;
    auto        additional_library_directory = fs::path{};
    auto        register_library_override    = fs::path{};
    auto        expect_sdk_success           = true;
    const auto* sdk_mode                     = "sdk";
    const auto* attach_mode                  = "attach";
    auto        attach_sdk_expected          = fs::path{};

    auto create_additional_library_directory = [&]() {
        additional_library_directory = runtime_directory / "global";
        fs::create_directory(additional_library_directory, ec);
        if(ec)
            std::cerr << "Test FAILED: could not create conflicting library directory: "
                      << ec.message() << '\n';
        return !ec;
    };

    if(layout == "soname-v1")
    {
        sdk_expected    = runtime_directory / argv[5];
        attach_expected = runtime_directory / argv[10];
        run_sdk         = true;
        run_attach      = true;
        if(!copy_library(argv[4], sdk_expected) ||
           !copy_library(argv[9], attach_expected))
            return 1;
    }
    else if(layout == "unversioned")
    {
        sdk_expected    = runtime_directory / argv[6];
        attach_expected = runtime_directory / argv[11];
        run_sdk         = true;
        run_attach      = true;
        if(!copy_library(argv[4], sdk_expected) ||
           !copy_library(argv[9], attach_expected))
            return 1;
    }
    else if(layout == "sdk-soversion-zero")
    {
        sdk_expected = runtime_directory / argv[8];
        run_sdk      = true;
        if(!copy_library(argv[7], sdk_expected)) return 1;
    }
    else if(layout == "sdk-soversion-precedence")
    {
        sdk_expected = runtime_directory / argv[5];
        run_sdk      = true;
        if(!copy_library(argv[7], runtime_directory / argv[8]) ||
           !copy_library(argv[4], sdk_expected))
            return 1;
    }
    else if(layout == "sdk-entrypoint-fallback")
    {
        sdk_expected = runtime_directory / argv[5];
        run_sdk      = true;
        if(!copy_library(argv[9], runtime_directory / argv[6]) ||
           !copy_library(argv[4], sdk_expected))
            return 1;
    }
    else if(layout == "sdk-attach-helper-missing")
    {
        sdk_expected = runtime_directory / argv[5];
        sdk_mode     = "sdk-attach-helper-missing";
        run_sdk      = true;
        // Shadow both helper names with a DSO that lacks the required entry point. This
        // prevents the test host's installed helper from satisfying the lookup and makes
        // the partial installation deterministic.
        if(!copy_library(argv[4], sdk_expected) ||
           !copy_library(argv[12], runtime_directory / argv[13]) ||
           !copy_library(argv[12], runtime_directory / argv[11]))
            return 1;
    }
    else if(layout == "sdk-colocated-precedence")
    {
        sdk_expected                 = runtime_directory / argv[5];
        additional_library_directory = runtime_directory / "global";
        run_sdk                      = true;

        fs::create_directory(additional_library_directory, ec);
        if(ec)
        {
            std::cerr << "Test FAILED: could not create conflicting library directory: "
                      << ec.message() << '\n';
            return 1;
        }

        if(!copy_library(argv[7], additional_library_directory / argv[6]) ||
           !copy_library(argv[4], sdk_expected))
            return 1;
    }
    else if(layout == "sdk-explicit-override-no-fallback")
    {
        sdk_expected              = runtime_directory / argv[5];
        register_library_override = runtime_directory / "invalid-sdk-library";
        expect_sdk_success        = false;
        run_sdk                   = true;
        if(!copy_library(argv[9], register_library_override) ||
           !copy_library(argv[4], sdk_expected))
            return 1;
    }
    else if(layout == "attach-sdk-colocated-precedence")
    {
        // a stale SDK installation colocated with rocprofiler-register must not win over
        // an SDK installation selected through LD_LIBRARY_PATH
        run_attach = true;
        if(!create_additional_library_directory()) return 1;
        attach_expected = additional_library_directory / argv[10];
        if(!copy_library(argv[9], runtime_directory / argv[10]) ||
           !copy_library(argv[4], runtime_directory / argv[5]) ||
           !copy_library(argv[9], attach_expected) ||
           !copy_library(argv[4], additional_library_directory / argv[5]))
            return 1;
    }
    else if(layout == "attach-no-sibling-sdk-prefers-register-dir")
    {
        run_attach = true;
        if(!create_additional_library_directory()) return 1;
        attach_expected = runtime_directory / argv[10];
        if(!copy_library(argv[9], additional_library_directory / argv[10]) ||
           !copy_library(argv[9], attach_expected) ||
           !copy_library(argv[4], runtime_directory / argv[5]))
            return 1;
    }
    else if(layout == "attach-register-dir-fallback")
    {
        run_attach = true;
        if(!create_additional_library_directory()) return 1;
        attach_expected = runtime_directory / argv[10];
        if(!copy_library(argv[9], additional_library_directory / argv[10]) ||
           !copy_library(argv[9], attach_expected))
            return 1;
    }
    else if(layout == "attach-core-follows-attach-library")
    {
        run_attach  = true;
        attach_mode = "attach-core";
        if(!create_additional_library_directory()) return 1;
        attach_expected     = additional_library_directory / argv[10];
        attach_sdk_expected = additional_library_directory / argv[5];
        if(!copy_library(argv[9], attach_expected) ||
           !copy_library(argv[4], attach_sdk_expected) ||
           !copy_library(argv[4], runtime_directory / argv[5]))
            return 1;
    }
    else
    {
        std::cerr << "Test FAILED: unknown layout " << layout << '\n';
        return 1;
    }

    auto executable = fs::canonical("/proc/self/exe", ec);
    if(ec)
    {
        std::cerr << "Test FAILED: could not resolve test executable: " << ec.message()
                  << '\n';
        return 1;
    }

    if(run_sdk && !execute_child(executable,
                                 sdk_mode,
                                 runtime_directory,
                                 register_library,
                                 sdk_expected,
                                 additional_library_directory,
                                 register_library_override,
                                 expect_sdk_success))
        return 1;
    if(run_attach && !execute_child(executable,
                                    attach_mode,
                                    runtime_directory,
                                    register_library,
                                    attach_expected,
                                    additional_library_directory,
                                    {},
                                    true,
                                    attach_sdk_expected))
        return 1;

    std::cout << "Test PASSED: " << layout << '\n';
    return 0;
}
