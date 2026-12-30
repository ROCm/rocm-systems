// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocprof-sys-causal.hpp"

#include "common/defines.h"
#include "common/delimit.hpp"
#include "common/env_vars.hpp"
#include "common/environment.hpp"
#include "common/path.hpp"
#include "common/string_utility.hpp"
#include "core/mproc.hpp"
#include "core/utility.hpp"

#include <fmt/ranges.h>

#include <algorithm>
#include <timemory/log/color.hpp>
#include <timemory/log/logger.hpp>
#include <timemory/log/macros.hpp>
#include <timemory/utility/argparse.hpp>
#include <timemory/utility/console.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gnu/lib-names.h>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace color    = ::tim::log::color;
namespace console  = ::tim::utility::console;
namespace argparse = ::tim::argparse;
namespace path     = rocprofsys::common::path;
namespace env_vars = rocprofsys::env_vars;
using rocprofsys::get_env;
using rocprofsys::common::update_mode;
using ::rocprofsys::utility::parse_numeric_range;
using ::tim::log::monochrome;
using ::tim::log::stream;

namespace
{
int  verbose       = 0;
auto updated_envs  = std::unordered_set<std::string_view>{};
auto original_envs = std::unordered_set<std::string>{};
auto child_pids    = std::unordered_set<pid_t>{};
auto launcher      = std::string{};

inline signal_handler&
get_signal_handler(int _sig)
{
    static auto _v  = std::unordered_map<int, signal_handler>{};
    auto const  itr = _v.emplace(_sig, signal_handler{});
    return itr.first->second;
}

void
create_signal_handler(int sig, signal_handler& sh, void (*func)(int))
{
    if(sig < 1)
    {
        return;
    }
    sh.m_custom_sigaction.sa_handler = func;
    sigemptyset(&sh.m_custom_sigaction.sa_mask);
    sh.m_custom_sigaction.sa_flags = SA_RESTART;
    if(sigaction(sig, &sh.m_custom_sigaction, &sh.m_original_sigaction) == -1)
    {
        std::cerr << "Failed to create signal handler for " << sig << std::endl;
    }
}

void
forward_signal(int sig)
{
    for(auto const itr : child_pids)
    {
        TIMEMORY_PRINTF_WARNING(stderr, "Killing pid=%i with signal %i...\n", itr, sig);
        kill(itr, sig);
        diagnose_status(itr, wait_pid(itr));
    }
    signal(sig, SIG_DFL);
    kill(getpid(), sig);
}
}  // namespace

int
get_verbose()
{
    const auto* _log_level = std::getenv(env_vars::LOG_LEVEL);
    if(_log_level != nullptr)
    {
        verbose = env_vars::log_level_to_verbose(_log_level);
    }
    return verbose;
}

void
forward_signals(const std::set<int>& _signals)
{
    for(auto const itr : _signals)
    {
        create_signal_handler(itr, get_signal_handler(itr), &forward_signal);
    }
}

void
add_child_pid(pid_t _v)
{
    child_pids.emplace(_v);
}

void
remove_child_pid(pid_t _v)
{
    child_pids.erase(_v);
}

int
wait_pid(pid_t _pid, int _opts)
{
    return ::rocprofsys::mproc::wait_pid(_pid, _opts);
}

int
diagnose_status(pid_t _pid, int _status)
{
    return ::rocprofsys::mproc::diagnose_status(_pid, _status, get_verbose());
}

const std::unordered_set<std::string_view>&
get_updated_envs()
{
    return updated_envs;
}

std::vector<std::string>
get_initial_environment()
{
    auto _env = std::vector<std::string>{};
    if(environ != nullptr)
    {
        for(int idx = 0; environ[idx] != nullptr; ++idx)
        {
            original_envs.emplace(environ[idx]);
            _env.emplace_back(environ[idx]);
        }
    }

    update_env(_env, env_vars::MODE, "causal");
    update_env(_env, env_vars::USE_CAUSAL, true);
    update_env(_env, env_vars::USE_SAMPLING, false);
    update_env(_env, env_vars::TRACE, false);
    update_env(_env, env_vars::PROFILE, false);
    update_env(_env, env_vars::USE_PROCESS_SAMPLING, false);
    update_env(_env, env_vars::THREAD_POOL_SIZE,
               get_env<int>(env_vars::THREAD_POOL_SIZE, 0));
    update_env(_env, env_vars::LAUNCHER, "rocprof-sys-causal");

    // Ensure libomptarget.so can be found by the target (OpenMP/HIP apps)
    if(auto const llvm_dir = rocprofsys::common::discover_llvm_libdir_for_ompt();
       !llvm_dir.empty())
    {
        update_env(_env, "LD_LIBRARY_PATH", llvm_dir, /*append=*/true);
    }

    return _env;
}

void
prepare_command_for_run(char* _exe, std::vector<char*>& _argv)
{
    if(!launcher.empty())
    {
        bool _injected = false;
        auto _new_argv = std::vector<char*>{};
        for(auto* itr : _argv)
        {
            if(!_injected && std::regex_search(itr, std::regex{ launcher }))
            {
                _new_argv.emplace_back(_exe);
                _new_argv.emplace_back(strdup("--"));
                _injected = true;
            }
            _new_argv.emplace_back(itr);
        }

        if(!_injected)
        {
            throw std::runtime_error(fmt::format(
                R"(rocprof-sys-causal was unable to match "{}" to any arguments on the command line: "{}")",
                launcher, fmt::join(_argv, " ")));
        }

        std::swap(_argv, _new_argv);
    }
}

void
prepare_environment_for_run(std::vector<std::string>& _env)
{
    if(launcher.empty())
    {
        update_env(_env, "LD_PRELOAD",
                   fmt::format("{}:{}", LIBPTHREAD_SO,
                               path::realpath(
                                   path::get_internal_libpath("librocprof-sys-dl.so"))),
                   true);
        update_env(_env, env_vars::SCRIPT_DIR, path::get_internal_script_path());
        update_env(_env, env_vars::ROOT, path::get_rocprofsys_root());
    }
}

template <typename Tp>
void
update_env(std::vector<std::string>& _environ, std::string_view _env_var, Tp&& _env_val,
           bool _append, std::string_view _join_delim)
{
    auto const _mode = _append ? update_mode::append : update_mode::replace;
    rocprofsys::common::update_env(_environ, _env_var, std::forward<Tp>(_env_val), _mode,
                                   _join_delim, updated_envs, original_envs);
}

template <typename Tp>
void
add_default_env(std::vector<std::string>& _environ, std::string_view _env_var,
                Tp&& _env_val)
{
    auto       _key = fmt::format("{}=", _env_var);
    const auto exists =
        std::any_of(_environ.begin(), _environ.end(), [&_key](const std::string& entry) {
            return std::string_view{ entry }.starts_with(_key);
        });

    if(exists)
    {
        return;
    }

    rocprofsys::common::update_env(_environ, _env_var, std::forward<Tp>(_env_val),
                                   update_mode::replace, ":", updated_envs,
                                   original_envs);
}

std::vector<char*>
parse_args(int argc, char** argv, std::vector<std::string>& _env,
           std::vector<std::map<std::string_view, std::string>>& _causal_envs)
{
    using parser_t     = argparse::argument_parser;
    using parser_err_t = parser_t::result_type;

    auto const help_check = [](parser_t& p, int _argc, char** _argv) {
        std::unordered_set<std::string> help_args = { "-h", "--help", "-?" };
        return (p.exists("help") || _argc == 1 ||
                (_argc > 1 && help_args.contains(_argv[1])));
    };

    auto       _pec        = EXIT_SUCCESS;
    auto const help_action = [&_pec, argc, argv](parser_t& p) {
        if(_pec != EXIT_SUCCESS)
        {
            std::stringstream msg;
            msg << "Error in command:";
            for(int i = 0; i < argc; ++i)
            {
                msg << " " << argv[i];
            }
            msg << "\n\n";
            stream(std::cerr, color::fatal()) << msg.str();
            std::cerr << std::flush;
        }

        p.print_help();
        exit(_pec);
    };

    const auto* _desc = R"desc(
    Causal profiling usually requires multiple runs to reliably resolve the speedup estimates.
    This executable is designed to streamline that process.
    For example (assume all commands end with '-- <exe> <args>'):

        rocprof-sys-causal -n 5 -- <exe>                  # runs <exe> 5x with causal profiling enabled

        rocprof-sys-causal -s 0 5,10,15,20                # runs <exe> 2x with virtual speedups:
                                                        #   - 0
                                                        #   - randomly selected from 5, 10, 15, and 20

        rocprof-sys-causal -F func_A func_B func_(A|B)    # runs <exe> 3x with the function scope limited to:
                                                        #   1. func_A
                                                        #   2. func_B
                                                        #   3. func_A or func_B
    General tips:
    - Insert progress points at hotspots in your code or use rocprof-sys's runtime instrumentation
        - Note: binary rewrite will produce a incompatible new binary
    - Collect a flat profile via sampling
        - E.g., rocprof-sys-sample -F -- <exe> <args>
        - Inspect sampling_wall_clock.txt and sampling_cpu_clock.txt for functions to target
    - Run rocprof-sys-causal in "function" mode first (does not require debug info)
    - Run rocprof-sys-causal in "line" mode when you are targeting one function (requires debug info)
        - Preferably, use predictions from the "function" mode to determine which function to target
    - Limit the virtual speedups to a smaller pool, e.g., 0,5,10,25,50, to get reliable predictions quicker
    - Make use of the binary, source, and function scope to limit the functions/lines selected for experiments
        - Note: source scope requires debug info
    )desc";

    auto parser = parser_t{ path::filename(argv[0]), _desc };

    parser.on_error([](parser_t&, const parser_err_t& _err) {
        stream(std::cerr, color::fatal()) << _err << "\n";
        exit(EXIT_FAILURE);
    });

    parser.enable_help();
    parser.enable_version("rocprof-sys-causal", ROCPROFSYS_ARGPARSE_VERSION_INFO);

    auto const _cols = std::get<0>(console::get_columns());
    if(_cols > parser.get_help_width() + 8)
    {
        parser.set_description_width(
            std::min<int>(_cols - parser.get_help_width() - 8, 120));
    }

    parser.start_group("DEBUG OPTIONS", "");

    parser.add_argument({ "--log-level" }, "Log level")
        .max_count(1)
        .dtype("string")
        .choices({ "trace", "debug", "info", "warn", "error", "critical", "off" })
        .action([&](parser_t& p) {
            update_env(_env, env_vars::LOG_LEVEL, p.get<std::string>("log-level"));
        });

    parser.add_argument({ "--monochrome" }, "Disable colorized output")
        .max_count(1)
        .dtype("bool")
        .action([&](parser_t& p) {
            auto const _monochrome = p.get<bool>("monochrome");
            monochrome()           = _monochrome;
            p.set_use_color(!_monochrome);
            update_env(_env, env_vars::MONOCHROME, _monochrome ? "1" : "0");
            update_env(_env, "MONOCHROME", _monochrome ? "1" : "0");
        });
    parser.add_argument({ "--debug" }, "[DEPRECATED Use --log-level=debug] Debug output")
        .max_count(1)
        .action([&](parser_t& p) {
            update_env(_env, env_vars::DEBUG_MODE, p.get<bool>("debug"));
            update_env(_env, env_vars::LOG_LEVEL, "debug");
        });
    parser
        .add_argument({ "-v", "--verbose" },
                      "[DEPRECATED Use --log-level=trace] Verbose output")
        .count(1)
        .action([&](parser_t& p) {
            auto const _v = p.get<int>("verbose");
            verbose       = _v;
            update_env(_env, env_vars::VERBOSE, _v);

            constexpr std::array<const char*, 5> log_levels = { "off", "info", "debug",
                                                                "debug", "trace" };

            auto const index =
                std::clamp(_v + 1, 0, static_cast<int>(log_levels.size() - 1));
            update_env(_env, env_vars::LOG_LEVEL, log_levels[index]);
        });

    std::string _config_file      = {};
    std::string _config_folder    = "rocprof-sys-causal-config";
    bool        _generate_configs = false;
    bool        _add_defaults     = true;

    parser.start_group("GENERAL OPTIONS", "");
    parser.add_argument({ "-c", "--config" }, "Base configuration file")
        .min_count(0)
        .dtype("filepath")
        .action([&](parser_t& p) {
            _config_file = fmt::format(
                "{}", fmt::join(p.get<std::vector<std::string>>("config"), ":"));
        });
    parser
        .add_argument(
            { "-l", "--launcher" },
            "When running MPI jobs, rocprof-sys-causal needs to be *before* the "
            "executable "
            "which launches the MPI processes (i.e. before `mpirun`, `srun`, etc.). Pass "
            "the name of the target executable (or a regex for matching to the name of "
            "the target) for causal profiling, e.g., `rocprof-sys-causal -l foo -- "
            "mpirun "
            "-n 4 foo`. This ensures that the rocprof-sys library is LD_PRELOADed on the "
            "proper target")
        .count(1)
        .dtype("executable")
        .action([&](parser_t& p) { launcher = p.get<std::string>("launcher"); });
    parser
        .add_argument({ "-g", "--generate-configs" },
                      "Generate config files instead of passing environment variables "
                      "directly. If no arguments are provided, the config files will be "
                      "placed in ${PWD}/rocprof-sys-causal-config folder")
        .min_count(0)
        .max_count(1)
        .dtype("folder")
        .action([&](parser_t& p) {
            _generate_configs = true;
            auto _dir         = p.get<std::string>("generate-configs");
            if(!_dir.empty())
            {
                _config_folder = std::move(_dir);
            }

            try
            {
                std::filesystem::create_directories(_config_folder);
            } catch(const std::filesystem::filesystem_error& e)
            {
                stream(std::cerr, color::warning())
                    << "Failed to create config folder '" << _config_folder
                    << "': " << e.code().message() << "\n";
            }
        });
    parser
        .add_argument({ "--no-defaults" },
                      "Do not activate default features which are recommended for causal "
                      "profiling. For example: PID-tagging of output files and "
                      "timestamped subdirectories are disabled by default. Kokkos tools "
                      "support is added by default (ROCPROFSYS_USE_KOKKOSP=ON) because, "
                      "for Kokkos applications, the Kokkos-Tools callbacks are used for "
                      "progress points. Activation of OpenMP tools support is similar")
        .min_count(0)
        .max_count(1)
        .dtype("bool")
        .action([&](parser_t& p) { _add_defaults = !p.get<bool>("no-defaults"); });

    parser.start_group("CAUSAL PROFILING OPTIONS (General)",
                       "These settings will be applied to all causal profiling runs");
    parser
        .add_argument({ "-m", "--mode" },
                      "Causal profiling mode. Function mode tends to resolve statistics "
                      "faster than line mode (due to smaller sampling space). Ideally, "
                      "use function mode first to identify a function to target and then "
                      "switch to line mode + function scope setting")
        .count(1)
        .dtype("string")
        .choices({ "function", "line" })
        .choice_alias("function", { "func" })
        .action([&](parser_t& p) {
            update_env(_env, env_vars::CAUSAL_MODE, p.get<std::string>("mode"));
        });

    parser.add_argument({ "-b", "--backend" }, "Causal profiling sampling backend.")
        .count(1)
        .dtype("string")
        .choices({ "auto", "perf", "timer" })
        .action([&](parser_t& p) {
            update_env(_env, env_vars::CAUSAL_BACKEND, p.get<std::string>("backend"));
        });

    parser
        .add_argument({ "-o", "--output-name" },
                      "Output filename of causal profiling data w/o extension")
        .min_count(1)
        .dtype("filename")
        .action([&](parser_t& p) {
            update_env(_env, env_vars::CAUSAL_FILE, p.get<std::string>("output-name"));
        });

    bool _reset = false;

    parser
        .add_argument({ "-r", "--reset" },
                      "Overwrite any existing experiment results during the first run")
        .max_count(1)
        .dtype("bool")
        .action([&](parser_t& p) { _reset = p.get<bool>("reset"); });

    parser
        .add_argument({ "-e", "--end-to-end" },
                      "Single causal experiment for the entire application runtime")
        .max_count(1)
        .dtype("bool")
        .action([&](parser_t& p) {
            update_env(_env, env_vars::CAUSAL_END_TO_END, p.get<bool>("end-to-end"));
        });

    parser
        .add_argument({ "-w", "--wait" },
                      "Set the wait time (i.e. delay) before starting the first causal "
                      "experiment (in seconds)")
        .count(1)
        .dtype("seconds")
        .action([&](parser_t& p) {
            update_env(_env, env_vars::CAUSAL_DELAY, p.get<double>("wait"));
        });

    parser
        .add_argument(
            { "-d", "--duration" },
            "Set the length of time (in seconds) to perform causal experimentationafter "
            "the first experiment is started. Once this amount of time has elapsed, no "
            "more causal experiments will be started but any currently running "
            "experiment will be allowed to finish.")
        .count(1)
        .dtype("seconds")
        .action([&](parser_t& p) {
            update_env(_env, env_vars::CAUSAL_DURATION, p.get<double>("duration"));
        });

    std::int64_t _niterations       = 1;
    auto         _virtual_speedups  = std::vector<std::string>{};
    auto         _function_scopes   = std::vector<std::string>{};
    auto         _binary_scopes     = std::vector<std::string>{};
    auto         _source_scopes     = std::vector<std::string>{};
    auto         _function_excludes = std::vector<std::string>{};
    auto         _binary_excludes   = std::vector<std::string>{};
    auto         _source_excludes   = std::vector<std::string>{};

    parser
        .add_argument({ "-n", "--iterations" },
                      "Number of times to repeat the combination of run configurations")
        .count(1)
        .dtype("int")
        .action([&](parser_t& p) { _niterations = p.get<std::int64_t>("iterations"); });

    parser.start_group(
        "CAUSAL PROFILING OPTIONS (Combinatorial)",
        "Each individual argument to these options will multiply the number runs by the "
        "number of arguments and the number of iterations. E.g. -n 2 -B \"MAIN\" -F "
        "\"foo\" \"bar\" will produce 4 runs: 2 iterations x 1 binary scope x 2 function "
        "scopes (MAIN+foo, MAIN+bar, MAIN+foo, MAIN+bar)");

    parser
        .add_argument(
            { "-s", "--speedups" },
            "Pool of virtual speedups to sample from during experimentation. "
            "Each space designates a group and multiple speedups can be "
            "grouped together by commas, e.g. '-s 0 0,10,20-50' is two groups: "
            "group #1 is '0' and group #2 is '0 10 20 25 30 35 40 45 50' -- "
            "unless end-to-end mode is activated: in end-to-end mode, only one "
            "speedup is selected for the entire run so all groups are "
            "expanded. If a range is specified, the default increment is 5, "
            "however, this can be overridden by suffixing the range with a colon and the "
            "desired increment, e.g., '0-40:10' would expand to '0 10 20 30 40'")
        .min_count(1)
        .max_count(-1)
        .dtype("integer | range | range:increment")
        .action([&](parser_t& p) {
            auto const _val = p.get<std::vector<std::string>>("speedups");
            if(p.get<bool>("end-to-end"))
            {
                _virtual_speedups.clear();
                for(const auto& itr : _val)
                {
                    for(const auto& ditr : rocprofsys::delimit(itr, ",; \t\n\r"))
                    {
                        for(auto const nitr :
                            parse_numeric_range<std::int64_t, std::vector<std::int64_t>>(
                                ditr, "virtual speedup", 5L))
                        {
                            _virtual_speedups.emplace_back(std::to_string(nitr));
                        }
                    }
                }
            }
            else
            {
                _virtual_speedups = _val;
            }
        });

    parser
        .add_argument({ "-B", "--binary-scope" },
                      "Restricts causal experiments to the binaries matching the list of "
                      "regular expressions. Each space designates a group and multiple "
                      "scopes can be grouped together with a semi-colon")
        .min_count(0)
        .max_count(-1)
        .dtype("integers")
        .action([&](parser_t& p) {
            _binary_scopes = p.get<std::vector<std::string>>("binary-scope");
        });

    parser
        .add_argument({ "-S", "--source-scope" },
                      "Restricts causal experiments to the source files or source file + "
                      "lineno pairs (i.e. <file> or <file>:<line>) matching the list of "
                      "regular expressions. Each space designates a group and multiple "
                      "scopes can be grouped together with a semi-colon")
        .min_count(0)
        .max_count(-1)
        .dtype("integers")
        .action([&](parser_t& p) {
            _source_scopes = p.get<std::vector<std::string>>("source-scope");
        });

    parser
        .add_argument(
            { "-F", "--function-scope" },
            "Restricts causal experiments to the functions matching the list of "
            "regular expressions. Each space designates a group and multiple "
            "scopes can be grouped together with a semi-colon")
        .min_count(0)
        .max_count(-1)
        .dtype("regex-list")
        .action([&](parser_t& p) {
            _function_scopes = p.get<std::vector<std::string>>("function-scope");
        });

    parser
        .add_argument(
            { "-BE", "--binary-exclude" },
            "Excludes causal experiments from being performed on the binaries matching "
            "the list of regular expressions. Each space designates a group and multiple "
            "excludes can be grouped together with a semi-colon")
        .min_count(0)
        .max_count(-1)
        .dtype("integers")
        .action([&](parser_t& p) {
            _binary_excludes = p.get<std::vector<std::string>>("binary-exclude");
        });

    parser
        .add_argument(
            { "-SE", "--source-exclude" },
            "Excludes causal experiments from being performed on the code from the "
            "source files or source file + lineno pair (i.e. <file> or <file>:<line>) "
            "matching the list of regular expressions. Each space designates a group and "
            "multiple excludes can be grouped together with a semi-colon")
        .min_count(0)
        .max_count(-1)
        .dtype("integers")
        .action([&](parser_t& p) {
            _source_excludes = p.get<std::vector<std::string>>("source-exclude");
        });

    parser
        .add_argument(
            { "-FE", "--function-exclude" },
            "Excludes causal experiments from being performed on the functions matching "
            "the list of regular expressions. Each space designates a group and multiple "
            "excludes can be grouped together with a semi-colon")
        .min_count(0)
        .max_count(-1)
        .dtype("regex-list")
        .action([&](parser_t& p) {
            _function_excludes = p.get<std::vector<std::string>>("function-exclude");
        });

    parser.end_group();

    auto _inpv = std::vector<char*>{};
    auto _outv = std::vector<char*>{};
    bool _hash = false;
    for(int i = 0; i < argc; ++i)
    {
        if(_hash)
        {
            _outv.emplace_back(argv[i]);
        }
        else if(std::string_view{ argv[i] } == "--")
        {
            _hash = true;
        }
        else
        {
            _inpv.emplace_back(argv[i]);
        }
    }

    auto const _cerr = parser.parse_args(_inpv.size(), _inpv.data());
    if(help_check(parser, argc, argv))
    {
        help_action(parser);
    }
    else if(_cerr)
    {
        throw std::runtime_error(_cerr.what());
    }

    _niterations         = std::max<std::int64_t>(_niterations, 1);
    auto const _get_size = [](const auto& _v) { return std::max<size_t>(_v.size(), 1); };

    auto       _causal_envs_tmp = std::vector<std::map<std::string_view, std::string>>{};
    auto const _fill = [&_causal_envs_tmp](std::string_view _env_var, const auto& _data,
                                           bool _quote) {
        if(_data.empty())
        {
            return;
        }
        if(_causal_envs_tmp.empty())
        {
            _causal_envs_tmp.emplace_back();
        }
        auto const _tmp = _causal_envs_tmp;
        _causal_envs_tmp.clear();
        _causal_envs_tmp.reserve(_data.size() * _tmp.size());
        for(auto ditr : _data)
        {
            if(_quote)
            {
                ditr.insert(0, "\"");
                ditr += "\"";
            }

            // duplicate the env, add the env variable, emplace back
            for(auto itr : _tmp)
            {
                itr[_env_var] = ditr;
                _causal_envs_tmp.emplace_back(itr);
            }
        }
    };

    if(_add_defaults)
    {
        add_default_env(_env, env_vars::TIME_OUTPUT, false);
        add_default_env(_env, env_vars::USE_PID, false);
        add_default_env(_env, env_vars::USE_KOKKOSP, true);

#if defined(ROCPROFSYS_USE_OMPT) && ROCPROFSYS_USE_OMPT > 0
        add_default_env(_env, env_vars::USE_OMPT, true);
#endif

#if(defined(ROCPROFSYS_USE_MPI) && ROCPROFSYS_USE_MPI > 0) ||                            \
    (defined(ROCPROFSYS_USE_MPI_HEADERS) && ROCPROFSYS_USE_MPI_HEADERS > 0)
        add_default_env(_env, env_vars::USE_MPIP, true);
#endif
    }

    _fill(env_vars::CAUSAL_BINARY_EXCLUDE, _binary_excludes, _generate_configs);
    _fill(env_vars::CAUSAL_SOURCE_EXCLUDE, _source_excludes, _generate_configs);
    _fill(env_vars::CAUSAL_FUNCTION_EXCLUDE, _function_excludes, _generate_configs);

    _fill(env_vars::CAUSAL_BINARY_SCOPE, _binary_scopes, _generate_configs);
    _fill(env_vars::CAUSAL_SOURCE_SCOPE, _source_scopes, _generate_configs);
    _fill(env_vars::CAUSAL_FUNCTION_SCOPE, _function_scopes, _generate_configs);

    _fill(env_vars::CAUSAL_FIXED_SPEEDUP, _virtual_speedups, false);

    // make sure at least one env exists
    if(_causal_envs_tmp.empty())
    {
        _causal_envs_tmp.emplace_back();
    }

    // duplicate for the number of iterations
    _causal_envs.clear();
    _causal_envs.reserve(_niterations * _causal_envs_tmp.size());
    for(std::int64_t i = 0; i < _niterations; ++i)
    {
        for(const auto& itr : _causal_envs_tmp)
        {
            _causal_envs.emplace_back(itr);
        }
    }

    if(_generate_configs)
    {
        auto _is_omni_cfg = [](std::string_view itr) {
            return (itr.starts_with("ROCPROFSYS") &&
                    !rocprofsys::utility::string::has_env_key(itr, env_vars::MODE) &&
                    !itr.starts_with("ROCPROFSYS_DEBUG_") &&
                    itr.find('=') != std::string::npos);
            // rocprof-sys has miscellaneous env options starting with ROCPROFSYS_DEBUG_
            // that are not official options
        };

        auto _omni_env_m = std::map<std::string, std::string>{};
        for(const auto& itr : _env)
        {
            if(_is_omni_cfg(itr))
            {
                auto const parsed = *rocprofsys::utility::string::split_key_value(itr);
                _omni_env_m.emplace(std::string{ parsed.key },
                                    std::string{ parsed.value });
            }
        }

        _env.erase(
            std::ranges::remove_if(
                _env, [&](const std::string& entry) { return _is_omni_cfg(entry); })
                .begin(),
            _env.end());

        auto _omni_env = std::vector<std::pair<std::string, std::string>>{};
        // make sure that ROCPROFSYS_CONFIG_FILE is the first entry
        {
            auto const citr = _omni_env_m.find(std::string{ env_vars::CONFIG_FILE });
            if(citr != _omni_env_m.end())
            {
                _omni_env.emplace_back(citr->first, citr->second);
                _omni_env_m.erase(citr);
            }
        }
        for(const auto& itr : _omni_env_m)
        {
            _omni_env.emplace_back(itr.first, itr.second);
        }

        _causal_envs_tmp = std::move(_causal_envs);
        _causal_envs.clear();
        auto const _write_config =
            [_omni_env](std::ostream&                                  _os,
                        const std::map<std::string_view, std::string>& _data) {
                size_t _width = 0;
                for(const auto& itr : _omni_env)
                {
                    _width = std::max(_width, itr.first.length());
                }

                for(const auto& itr : _data)
                {
                    _width = std::max(_width, itr.first.length());
                }

                _os << "# rocprofsys common settings\n";
                for(const auto& itr : _omni_env)
                {
                    _os << std::setw(_width + 1) << std::left << itr.first << " = "
                        << itr.second << "\n";
                }

                _os << "\n# rocprofsys causal settings\n";
                for(const auto& itr : _data)
                {
                    _os << std::setw(_width + 1) << std::left << itr.first << " = "
                        << itr.second << "\n";
                }
            };

        const auto nwidth =
            rocprofsys::utility::string::decimal_width(_causal_envs_tmp.size());
        for(size_t i = 0; i < _causal_envs_tmp.size(); ++i)
        {
            std::stringstream fname{};
            fname.fill('0');
            fname << _config_folder << "/causal-" << std::setw(nwidth) << i << ".cfg";
            std::ofstream _ofs{ fname.str() };
            _write_config(_ofs, _causal_envs_tmp.at(i));
            auto       _cfg_name = _config_file.empty()
                                       ? fname.str()
                                       : fmt::format("{}:{}", _config_file, fname.str());
            auto const _cfg =
                std::map<std::string_view, std::string>{ { env_vars::CONFIG_FILE,
                                                           _cfg_name } };
            _causal_envs.emplace_back(_cfg);
        }
    }

    if(_reset)
    {
        _causal_envs.front().emplace(env_vars::CAUSAL_FILE_RESET, std::string{ "true" });
    }

    return _outv;
}

// explicit instantiation for usage in rocprof-sys-causal.cpp
template void
update_env(std::vector<std::string>&, std::string_view, const std::string& _env_val,
           bool _append, std::string_view);
