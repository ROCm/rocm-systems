// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "module_function.hpp"
#include "InstructionCategories.h"
#include "common/path.hpp"
#include "common/regex_utility.hpp"
#include "fwd.hpp"
#include "internal_libs.hpp"
#include "log.hpp"
#include "rocprof-sys-instrument.hpp"

#include <stdexcept>

module_function::width_t&
module_function::get_width()
{
    static width_t _instance = []() {
        width_t _tmp;
        _tmp.fill(0);
        return _tmp;
    }();
    return _instance;
}

void
module_function::reset_width()
{
    get_width().fill(0);
}

void
module_function::update_width(const module_function& rhs)
{
    get_width()[0] = std::max<size_t>(get_width()[0], rhs.module_name.length());
    get_width()[1] = std::max<size_t>(get_width()[1], rhs.function_name.length());
    get_width()[2] = std::max<size_t>(get_width()[2], rhs.signature.get().length());
}

string_t
module_function::get_source_object_name(procedure_t* func)
{
    if(!func)
    {
        return string_t{};
    }
    auto*       module = func->getModule();
    auto const* object = module ? module->getObject() : nullptr;
    auto        _name  = object ? object->name() : string_t{};
    return _name;
}

module_function::module_function(module_t* mod, procedure_t* proc)
: module{ mod }
, function{ proc }
, symtab_function{ proc->isInstrumentable() ? get_symtab_function(proc) : nullptr }
, flow_graph{ proc->getCFG() }
, module_name{ get_name(module) }
, function_name{ get_name(function) }
{
    ROCPROFSYS_ADD_LOG_ENTRY("Adding function", function_name, "from module",
                             module_name);

    if(!function->isInstrumentable())
    {
        verbprintf(1,
                   "Warning! module function generated for un-instrumentable "
                   "function: %s [%s]\n",
                   function_name.c_str(), module_name.c_str());
    }

    auto _range = std::pair<address_t, address_t>{};
    if(function->getAddressRange(_range.first, _range.second))
    {
        start_address = _range.first;
        address_range = _range.second - _range.first;
    }

    signature = get_func_file_line_info(module, function);

    // make sure all exist
    for(int i = 0; i <= instruction_category_t::c_NoCategory; ++i)
    {
        instruction_types[static_cast<instruction_category_t>(i)] = 0;
    }

    if(function->isInstrumentable())
    {
        // this information is potentially not available and
        // appears to be the cause of a segfault in testing
        // so only attempt to extract it for instrumentable
        // functions
        if(flow_graph)
        {
            flow_graph->getAllBasicBlocks(basic_blocks);
            flow_graph->getOuterLoops(loop_blocks);
        }

        instructions.reserve(basic_blocks.size());
        size_t _n = 0;
        for(const auto& itr : basic_blocks)
        {
            std::vector<std::pair<instruction_t, address_t>> _instructions{};
            try
            {
                if(itr->getInstructions(_instructions))
                {
                    auto const _num_instr = _instructions.size();
                    num_instructions += _num_instr;
                    for(auto&& iitr : _instructions)
                    {
                        instruction_types[iitr.first.getCategory()] += 1;
                    }
                    // num_instructions += _instructions.size();
                    if(debug_print || verbose_level > 3 || instr_print)
                    {
                        instructions.emplace_back(std::move(_instructions));
                    }
                }
                else
                {
                    // on average, the number of instructions is address range / 4
                    auto const _num_instr =
                        (itr->getEndAddress() - itr->getStartAddress()) / 4;
                    verbprintf(2,
                               "No instructions found for basic block %zu in %s. "
                               "Approximating with %lu...\n",
                               _n, function_name.c_str(), _num_instr);
                    num_instructions += _num_instr;
                }
            } catch(std::runtime_error& _e)
            {
                errprintf(1, "Dyninst error: %s\n", _e.what());
            }
            ++_n;
        }
    }
}

void
module_function::write_header(std::ostream& os)
{
    auto const w0 = std::min<size_t>(get_width()[0], k_absolute_max_width);
    auto const w1 = std::min<size_t>(get_width()[1], k_absolute_max_width);
    auto const w2 = std::min<size_t>(get_width()[2], k_absolute_max_width);

    std::stringstream ss;
    ss << std::setw(14) << "StartAddress" << " " << std::setw(14) << "AddressRange" << " "
       << std::setw(14) << "#Instructions" << " " << std::setw(6) << "Ratio" << " "
       << std::setw(7) << "Linkage" << " " << std::setw(10) << "Visibility" << "  "
       << std::setw(w0 + 8) << std::left << "Module" << " " << std::setw(w1 + 8)
       << std::left << "Function" << " " << std::setw(w2 + 8) << std::left
       << "FunctionSignature" << "\n";
    os << ss.str();
}

bool
module_function::should_instrument() const
{
    return should_instrument(false);
}

bool
module_function::should_coverage_instrument() const
{
    // hard constraints
    if(!is_instrumentable())
    {
        return false;
    }
    if(!can_instrument_entry())
    {
        return false;
    }
    if(is_internal_constrained())
    {
        return false;
    }
    if(is_module_constrained())
    {
        return false;
    }
    if(is_routine_constrained())
    {
        return false;
    }

    // should be before user selection
    constexpr int absolute_min_instructions = 2;
    if(num_instructions < absolute_min_instructions)
    {
        messages.emplace_back(
            2, "Skipping", "function",
            fmt::format("less-than-{}-instructions", absolute_min_instructions),
            function_name);
        return false;
    }

    // user selection
    if(is_user_excluded())
    {
        return false;
    }

    if(is_overlapping_constrained())
    {
        return false;
    }
    if(is_entry_trap_constrained())
    {
        return false;
    }

    // user selection
    if(!file_restrict.empty() || !func_restrict.empty())
    {
        return !is_user_restricted();
    }
    if(is_user_included())
    {
        return true;
    }

    if(is_address_range_constrained())
    {
        return false;
    }
    if(is_num_instructions_constrained())
    {
        return false;
    }
    if(is_instruction_constrained())
    {
        return false;
    }

    return true;
}

bool
module_function::should_instrument(bool coverage) const
{
    // hard constraints
    if(!is_instrumentable())
    {
        return false;
    }
    if(!can_instrument_entry())
    {
        return false;
    }
    if(!coverage && !can_instrument_exit())
    {
        return false;
    }
    if(is_internal_constrained())
    {
        return false;
    }
    if(is_module_constrained())
    {
        return false;
    }
    if(is_routine_constrained())
    {
        return false;
    }

    // should be before user selection
    constexpr int absolute_min_instructions = 2;
    if(num_instructions < absolute_min_instructions)
    {
        messages.emplace_back(
            2, "Skipping", "function",
            fmt::format("less-than-{}-instructions", absolute_min_instructions),
            function_name);
        return false;
    }

    // user selection
    if(is_user_excluded())
    {
        return false;
    }

    // should be applied before dynamic-callsite check
    if(is_overlapping_constrained())
    {
        return false;
    }
    if(is_entry_trap_constrained())
    {
        return false;
    }
    if(!coverage && is_exit_trap_constrained())
    {
        return false;
    }

    // needs to be applied before address range and number of instruction constraints
    if(is_dynamic_callsite_forced())
    {
        return true;
    }

    // user selection
    if(!file_restrict.empty() || !func_restrict.empty())
    {
        return !is_user_restricted();
    }
    if(is_user_included())
    {
        return true;
    }

    // do not apply visibility and linkage constraints to code coverage
    if(!coverage)
    {
        if(is_linkage_constrained())
        {
            return false;
        }
        if(is_visibility_constrained())
        {
            return false;
        }
    }

    if(is_address_range_constrained())
    {
        return false;
    }
    if(is_num_instructions_constrained())
    {
        return false;
    }
    if(is_instruction_constrained())
    {
        return false;
    }

    return true;
}

bool
module_function::is_instrumentable() const
{
    if(!function->isInstrumentable())
    {
        messages.emplace_back(2, "Skipping", "module", "not-instrumentable", module_name);
        return false;
    }

    return true;
}

bool
module_function::is_user_restricted() const
{
    if(!file_restrict.empty())
    {
        if(rocprofsys::utility::regex_match_any(module_name, file_restrict))
        {
            messages.emplace_back(2, "Forcing", "module", "module-restrict-regex",
                                  module_name);
            return false;
        }

        messages.emplace_back(3, "Skipping", "module", "module-restrict-regex",
                              module_name);
        return true;
    }

    if(!func_restrict.empty())
    {
        if(rocprofsys::utility::regex_match_any(function_name, func_restrict))
        {
            messages.emplace_back(2, "Forcing", "function", "function-restrict-regex",
                                  function_name);
            return false;
        }
        if(rocprofsys::utility::regex_match_any(signature.get(), func_restrict))
        {
            messages.emplace_back(2, "Forcing", "function", "function-restrict-regex",
                                  signature.get());
            return false;
        }
        else
        {
            messages.emplace_back(3, "Skipping", "function", "function-restrict-regex",
                                  function_name);
            return true;
        }
    }

    return false;
}

bool
module_function::is_user_included() const
{
    if(!file_include.empty())
    {
        if(rocprofsys::utility::regex_match_any(module_name, file_include))
        {
            messages.emplace_back(2, "Forcing", "module", "module-include-regex",
                                  module_name);
            return true;
        }
    }

    if(!func_include.empty())
    {
        if(rocprofsys::utility::regex_match_any(function_name, func_include))
        {
            messages.emplace_back(2, "Forcing", "function", "function-include-regex",
                                  function_name);
            return true;
        }
        if(rocprofsys::utility::regex_match_any(signature.get(), func_include))
        {
            messages.emplace_back(2, "Forcing", "function", "function-include-regex",
                                  signature.get());
            return true;
        }
    }

    return contains_user_callsite();
}

bool
module_function::is_user_excluded() const
{
    if(!file_exclude.empty())
    {
        if(rocprofsys::utility::regex_match_any(module_name, file_exclude))
        {
            messages.emplace_back(2, "Skipping", "module", "module-exclude-regex",
                                  module_name);
            return true;
        }
    }

    if(!func_exclude.empty())
    {
        if(rocprofsys::utility::regex_match_any(function_name, func_exclude))
        {
            messages.emplace_back(2, "Skipping", "function", "function-exclude-regex",
                                  function_name);
            return true;
        }
        if(rocprofsys::utility::regex_match_any(signature.get(), func_exclude))
        {
            messages.emplace_back(2, "Skipping", "function", "function-exclude-regex",
                                  signature.get());
            return true;
        }
    }

    return false;
}

bool
module_function::is_overlapping() const
{
    procedure_vec_t _overlapping{};
    return function->findOverlapping(_overlapping);
}

symbol_linkage_t
module_function::get_linkage() const
{
    constexpr auto unknown_v = SymTab::Symbol::SL_UNKNOWN;

    if(symtab_function == nullptr)
    {
        return unknown_v;
    }
    symbol_linkage_t _v = unknown_v;
    for(const auto& itr : symtab_data.symbols.at(symtab_function))
    {
        auto const litr = itr->getLinkage();
        if(litr > unknown_v)
        {
            _v = (_v == unknown_v) ? litr : std::min(_v, litr);
        }
    }
    return _v;
}

symbol_visibility_t
module_function::get_visibility() const
{
    constexpr auto unknown_v = SymTab::Symbol::SV_UNKNOWN;

    if(symtab_function == nullptr)
    {
        return unknown_v;
    }
    symbol_visibility_t _v = unknown_v;
    for(const auto& itr : symtab_data.symbols.at(symtab_function))
    {
        auto const litr = itr->getVisibility();
        if(litr > unknown_v)
        {
            _v = (_v == unknown_v) ? litr : std::min(_v, litr);
        }
    }
    return _v;
}

// Dyninst names a module either after the source file its code was compiled
// from, taken from the debug info, e.g. "/home/me/src/app.cpp", or, when that
// code has no debug info, after the object holding it, i.e. the binary or
// library file itself, e.g. "/home/me/bin/app".
//
// Constraints that search a module name for the name of a known component must
// tell the two apart: a source path names the code, so it is searched whole,
// whereas an object path names a file the user may keep in any directory, so
// only its filename is searched. E.g. "/home/me/dyninst-tests/app" is
// not part of dyninst.
//
// Returns whichever of the two the caller should search, so the result refers
// to module_base and is valid for as long as it is.
const string_t&
module_function::get_module_identity(const string_t& module_base) const
{
    auto const* _object = module ? module->getObject() : nullptr;

    // module_name is the object's own path when the code had no debug info
    const bool _is_object_module =
        _object != nullptr &&
        module_base == rocprofsys::path::filename(_object->pathName());

    return _is_object_module ? module_base : module_name;
}

bool
module_function::is_internal_constrained() const
{
    auto const _report = [&](const string_t& _action, const std::string& _type,
                             const string_t& _reason, int _lvl) {
        messages.emplace_back(_lvl, _action, _type, _reason, module_name);
        return true;
    };

    const auto& _gnu_libs = get_internal_libs_data();

    auto const  _module_base = rocprofsys::path::filename(module_name);
    auto const  _module_real = rocprofsys::path::realpath(module_name);
    const auto& _module_id   = get_module_identity(_module_base);

    if(std::regex_search(_module_id,
                         std::regex{ "lib(rocprof-sys|rocprofsys|timemory|perfetto)" }))
    {
        return _report("Excluding", "module", "rocprofsys", 3);
    }
    if(std::regex_match(module_name,
                        std::regex{ ".*/source/lib/"
                                    "(core|common|binary|"
                                    "rocprofsys|rocprofsys-dl|"
                                    "rocprofsys-user)/.*/.*\\.(h|c|cpp|hpp)$" }))
    {
        return _report("Excluding", "module", "rocprofsys", 3);
    }

    if(std::regex_search(function_name,
                         std::regex{ "10rocprofsys|rocprofsys|rocprofsys(::|_)" }))
    {
        return _report("Excluding", "function", "rocprofsys", 3);
    }
    if(std::regex_search(function_name, std::regex{ "3tim|tim::|timemory(::|_)" }))
    {
        return _report("Excluding", "function", "timemory", 3);
    }
    if(std::regex_search(function_name, std::regex{ "9perfetto|perfetto(::|_)" }))
    {
        return _report("Excluding", "function", "perfetto", 3);
    }

    if(_gnu_libs.contains(module_name) || _gnu_libs.contains(_module_real) ||
       _gnu_libs.contains(_module_base))
    {
        return _report("Excluding", "module", "internal library", 3);
    }

    for(const auto& litr : _gnu_libs)
    {
        if(_module_base == rocprofsys::path::filename(litr.first) ||
           litr.second.contains(_module_base) || _module_real == litr.first ||
           litr.second.contains(_module_real) || litr.second.contains(module_name))
        {
            return _report("Excluding", "module",
                           fmt::format("internal library {}", litr.first), 3);
        }

        for(const auto& fitr : litr.second)
        {
            if(fitr.second.contains(function_name))
            {
                return _report("Excluding", "function",
                               fmt::format("internal library {}", litr.first), 3);
            }
        }
    }

    return false;
}

bool
module_function::is_module_constrained() const
{
    auto const regex_opts = std::regex_constants::egrep | std::regex_constants::optimize;
    auto const _report = [&](const string_t& _action, const string_t& _reason, int _lvl) {
        messages.emplace_back(_lvl, _action, "module", _reason, module_name);
        return true;
    };

    if(module->isSystemLib())
    {
        return _report("Excluding", "system library", 3);
    }

    // always instrument these modules
    if(module_name == "DEFAULT_MODULE" || module_name == "LIBRARY_MODULE")
    {
        // return _report("Skipping", "default module", 2);
        return false;
    }

    auto const  _module_base = rocprofsys::path::filename(module_name);
    const auto& _module_id   = get_module_identity(_module_base);

    static std::regex const ext_regex{ "\\.(s|S)$", regex_opts };
    static std::regex const sys_regex{ "^(s|k|e|w)_[A-Za-z_0-9\\-]+\\.(c|C)$",
                                       regex_opts };
    static std::regex const sys_build_regex{ "^(\\.\\./sysdeps/|/build/)", regex_opts };
    static std::regex const dyninst_regex{ "(dyninst|DYNINST|(^|/)RT[[:graph:]]+\\.c$)",
                                           regex_opts };
    static std::regex const dependlib_regex{ "^(lib|)(rocprof-sys|rocprofsys|"
                                             "pthread|caliper|gotcha|papi|"
                                             "cupti|TAU|likwid|pfm|nvperf|unwind)",
                                             regex_opts };
    static std::regex const sanitizer_regex{
        "(^lib(clang_rt\\.|(a|l|t|ub)san\\.)|(^|/)compiler-rt/)", regex_opts
    };
    static std::regex const language_runtime_regex{
        "(^(lib(omp|gomp|iomp5|omptarget)[.-]|libFortranRuntime|libflang_rt))|"
        "((^|/)(openmp/runtime|flang-rt)/)",
        regex_opts
    };
    static std::regex const core_cmod_regex{
        "^(malloc|(f|)lock|sig|sem)[a-z_]+(|64|_r|_l)\\.c$"
    };
    static std::regex const core_lib_regex{ "lib(elf)(-|\\.)", regex_opts };
    // static std::regex prefix_regex{ "^(_|\\.[a-zA-Z0-9])", regex_opts };

    // file extensions that should not be instrumented
    if(std::regex_search(module_name, ext_regex))
    {
        return _report("Excluding", "file extension", 3);
    }

    // system modules that should not be instrumented (wastes time)
    if(std::regex_search(module_name, sys_regex) ||
       std::regex_search(module_name, sys_build_regex))
    {
        return _report("Excluding", "system module", 3);
    }

    // dyninst modules that must not be instrumented
    if(std::regex_search(_module_id, dyninst_regex))
    {
        return _report("Excluding", "dyninst module", 3);
    }

    // modules used by rocprof-sys and dependent libraries
    if(std::regex_search(_module_id, core_lib_regex) ||
       std::regex_search(module_name, core_cmod_regex))
    {
        return _report("Excluding", "core module", 3);
    }

    // modules used by rocprof-sys and dependent libraries
    if(std::regex_search(module_name, dependlib_regex))
    {
        return _report("Excluding", "dependency module", 3);
    }

    // sanitizer runtimes are not application code and instrumenting them is very slow
    if(std::regex_search(_module_id, sanitizer_regex))
    {
        return _report("Excluding", "sanitizer runtime module", 3);
    }

    // OpenMP and Fortran runtimes are not application code; OpenMP regions are
    // traced through OMPT instead
    if(std::regex_search(_module_id, language_runtime_regex))
    {
        return _report("Excluding", "language runtime module", 3);
    }

    // known set of modules whose starting sequence of characters suggest it should not be
    // instrumented (wastes time)
    // if(std::regex_search(module_name, prefix_regex))
    //    return _report("Excluding", "prefix match", 3);

    return false;
}

bool
module_function::is_routine_constrained() const
{
    auto const regex_opts = std::regex_constants::egrep | std::regex_constants::optimize;
    auto const _report = [&](const string_t& _action, const string_t& _reason, int _lvl) {
        messages.emplace_back(_lvl, _action, "function", _reason, function_name);
        return true;
    };

    auto const npos = std::string::npos;
    if(function_name.find("rocprofsys") != npos)
    {
        return _report("Skipping", "rocprofsys-function", 1);
    }

    if(function_name.find("FunctionInfo") != npos ||
       function_name.find("_L_lock") != npos || function_name.find("_L_unlock") != npos)
    {
        return _report("Skipping", "function-constraint", 2);
    }

    static std::regex const exclude("(rocprofsys|rocprof-sys|tim::|MPI_Init|MPI_"
                                    "Finalize|dyninst|DYNINST|tm_clones)",
                                    regex_opts);
    // static std::regex exclude_printf("(|v|f)printf$", regex_opts);
    static std::regex const exclude_cxx(
        "(std::_Sp_counted_base|std::(use|has)_facet|std::locale|::sentry|^std::_|::_(M|"
        "S)_|::basic_string[a-zA-Z,<>: ]+::_M_create|::__|::_(Alloc|State)|"
        "std::(basic_|)(ifstream|ios|istream|ostream|stream))",
        regex_opts);

    static std::regex const exclude_fortran(
        "(log2visit|Log2VisitHelper)",  // From LLVM's libFortranRuntime.a library
        regex_opts);

    static std::regex const leading(
        "^(\\.|frame_dummy|transaction clone|virtual thunk|non-virtual thunk|"
        "\\(|targ|kmp_threadprivate_|Kokkos::Profiling::|_IO_|___|"
        "__(GI|cxa|libc|IO|rpc|run|call|pthread|dl|nl|nss|new|old|internal|argp|malloc|"
        "libio|printf)_)",
        regex_opts);
    static std::regex const trailing("(_internal)$", regex_opts);
    // static std::regex trailing(
    //    "(_|\\.part\\.[0-9]+|\\.constprop\\.[0-9]+|\\.|\\.[0-9]+)$", regex_opts);
    static strset_t const whole = []() {
        auto const _v   = get_whole_function_names();
        auto       _ret = _v;
        for(std::string const _ext : { "64", "_l", "_r" })
        {
            for(const auto& itr : _v)
            {
                _ret.emplace(itr + _ext);
            }
        }
        return _ret;
    }();

    // don't instrument the functions when key is found anywhere in function name
    if(std::regex_search(function_name, exclude) ||
       std::regex_search(function_name, exclude_cxx) ||
       std::regex_search(function_name, exclude_fortran))
    {
        return _report("Excluding", "critical", 3);
    }

    // if(std::regex_search(function_name, exclude_printf))
    //{
    //    return _report("Excluding", "critical-printf", 3);
    //}

    if(whole.contains(function_name))
    {
        return _report("Excluding", "critical-whole-match", 3);
    }

    // don't instrument the functions when key is found at the start of the
    // function name
    if(std::regex_search(function_name, leading))
    {
        return _report("Excluding", "recommended-leading-match", 3);
    }

    // don't instrument the functions when key is found at the end of the function
    // name
    if(std::regex_search(function_name, trailing))
    {
        return _report("Excluding", "recommended-trailing-match", 3);
    }

    return false;
}

bool
module_function::is_overlapping_constrained() const
{
    if(!allow_overlapping && is_overlapping())
    {
        messages.emplace_back(2, "Skipping", "function", "overlapping", function_name);
        return true;
    }

    return false;
}

bool
module_function::contains_dynamic_callsites() const
{
    if(flow_graph)
    {
        return flow_graph->containsDynamicCallsites();
    }

    return false;
}

bool
module_function::contains_user_callsite() const
{
    if(caller_include.empty())
    {
        return false;
    }

    std::vector<BPatch_point*> call_points;
    function->getCallPoints(call_points);
    for(const auto& call_point : call_points)
    {
        if(rocprofsys::utility::regex_match_any(
               std::string(get_name(call_point->getCalledFunction())), caller_include))
        {
            messages.emplace_back(2, "Forcing", "function", "caller-include-regex",
                                  function_name);
            return true;
        }
    }

    return false;
}

bool
module_function::is_dynamic_callsite_forced() const
{
    if(instr_dynamic_callsites && contains_dynamic_callsites())
    {
        messages.emplace_back(2, "Forcing", "function", "dynamic-callsites",
                              function_name);
        return true;
    }

    return false;
}

bool
module_function::is_address_range_constrained() const
{
    if(!loop_blocks.empty())
    {
        return is_loop_address_range_constrained();
    }

    if(address_range < min_address_range)
    {
        messages.emplace_back(2, "Skipping", "function", "min-address-range",
                              function_name);
        return true;
    }
    return false;
}

bool
module_function::is_instruction_constrained() const
{
    if(!instruction_exclude.empty())
    {
        for(auto&& itr : instructions)
        {
            auto _instrss = std::stringstream{};
            for(auto&& iitr : itr)
            {
                _instrss << " " << iitr.first.format();
            }

            auto _instr = _instrss.str();
            if(!_instr.empty())
            {
                _instr = _instr.substr(1);
                if(rocprofsys::utility::regex_match_any(_instr, instruction_exclude))
                {
                    messages.emplace_back(2, "Skipping", "function",
                                          "instruction-exclude-regex", function_name);
                    return true;
                }
            }
        }
    }
    return false;
}

bool
module_function::is_loop_address_range_constrained() const
{
    if(loop_blocks.empty())
    {
        return false;
    }

    if(address_range < min_loop_address_range)
    {
        messages.emplace_back(2, "Skipping", "function", "min-address-range-loop",
                              function_name);
        return true;
    }

    return false;
}

bool
module_function::is_num_instructions_constrained() const
{
    if(!loop_blocks.empty())
    {
        return is_loop_num_instructions_constrained();
    }

    if(num_instructions < min_instructions)
    {
        messages.emplace_back(2, "Skipping", "function", "min-instructions",
                              function_name);
        return true;
    }

    return false;
}

bool
module_function::is_loop_num_instructions_constrained() const
{
    if(loop_blocks.empty())
    {
        return false;
    }

    if(num_instructions < min_loop_instructions)
    {
        messages.emplace_back(2, "Skipping", "function", "min-instructions-loop",
                              function_name);
        return true;
    }

    return false;
}

bool
module_function::is_visibility_constrained() const
{
    auto const _visibility = get_visibility();
    return (_visibility != SV_UNKNOWN && !enabled_visibility.contains(_visibility));
}

bool
module_function::is_linkage_constrained() const
{
    auto const _linkage = get_linkage();
    return (_linkage != SL_UNKNOWN && !enabled_linkage.contains(_linkage));
}

bool
module_function::can_instrument_entry() const
{
    size_t _num_points = 0;
    size_t _num_traps  = 0;

    std::tie(_num_points, _num_traps) = query_instr(function, BPatch_entry);

    if(_num_points == 0)
    {
        messages.emplace_back(3, "Skipping", "function", "no-instrumentable-entry-point",
                              function_name);
        return false;
    }

    return true;
}

bool
module_function::can_instrument_exit() const
{
    size_t _num_points = 0;
    size_t _num_traps  = 0;

    std::tie(_num_points, _num_traps) = query_instr(function, BPatch_exit);

    if(_num_points == 0)
    {
        messages.emplace_back(3, "Skipping", "function", "no-instrumentable-exit-point",
                              function_name);
        return false;
    }

    return true;
}

bool
module_function::is_entry_trap_constrained() const
{
    if(instr_traps)
    {
        return false;
    }

    size_t _num_points = 0;
    size_t _num_traps  = 0;

    std::tie(_num_points, _num_traps) = query_instr(function, BPatch_entry);

    if(!instr_traps && (_num_points - _num_traps) == 0)
    {
        messages.emplace_back(3, "Skipping", "function",
                              "entry-point-trap-instrumentation", function_name);
        return true;
    }

    return false;
}

bool
module_function::is_exit_trap_constrained() const
{
    if(instr_traps)
    {
        return false;
    }

    size_t _num_points = 0;
    size_t _num_traps  = 0;

    std::tie(_num_points, _num_traps) = query_instr(function, BPatch_exit);

    if((_num_points - _num_traps) == 0)
    {
        messages.emplace_back(3, "Skipping", "function",
                              "exit-point-trap-instrumentation", function_name);
        return true;
    }

    return false;
}

std::pair<size_t, size_t>
module_function::operator()(address_space_t* _addr_space, procedure_t* _entr_trace,
                            procedure_t* _entr_trace_args, procedure_t* _exit_trace) const
{
    std::pair<size_t, size_t> _count = { 0, 0 };

    if(!function || !module)
    {
        return _count;
    }

    auto const _name            = signature.get();
    auto const _source_obj_name = get_source_object_name(function);

    // Arguments passed to rocprofsys_push_trace_with_args must be serialized into
    // the shared wire format (see rocprofsys::get_args_string)
    rocprofsys::function_args_t _args{};
    if(!_source_obj_name.empty())
    {
        _args.push_back({ .arg_number = 0U,
                          .arg_type   = "string",
                          .arg_name   = "source_object",
                          .arg_value  = _source_obj_name });
    }
    auto const _serialized_args = rocprofsys::get_args_string(_args);
    bool const use_args_entr    = (!_serialized_args.empty() && _entr_trace_args);

    auto _trace_entr = use_args_entr
                           ? rocprofsys_call_expr(_name.c_str(), _serialized_args)
                           : rocprofsys_call_expr(_name.c_str());
    auto _trace_exit = rocprofsys_call_expr(_name.c_str());

    auto const _entr = _trace_entr.get(use_args_entr ? _entr_trace_args : _entr_trace);
    auto const _exit = _trace_exit.get(_exit_trace);

    if(insert_instr(_addr_space, function, _entr, BPatch_entry) &&
       insert_instr(_addr_space, function, _exit, BPatch_exit))
    {
        messages.emplace_back(1, "Instrumenting", "function", "no-constraint",
                              function_name);
        ++_count.first;
    }

    for(size_t i = 0; i < loop_blocks.size(); ++i)
    {
        if(!loop_level_instr)
        {
            continue;
        }
        if(!flow_graph)
        {
            continue;
        }

        auto*      itr             = loop_blocks.at(i);
        auto const _is_constrained = [this](bool _v, const std::string& _label,
                                            const std::string& _mname) {
            if(_v)
            {
                messages.emplace_back(3, "Skipping", "function-loop", _label, _mname);
                return true;
            }
            return false;
        };

        auto const lname =
            get_loop_file_line_info(module, function, flow_graph, itr).set_loop_number(i);
        auto const _lname = lname.get();

        size_t _points             = 0;
        size_t _ntraps             = 0;
        std::tie(_points, _ntraps) = query_instr(function, BPatch_entry, flow_graph, itr);

        if(_is_constrained(_points == 0, "no-instrumentable-loop-entry-point", _lname))
        {
            continue;
        }
        if(_is_constrained(!instr_loop_traps && _points == _ntraps,
                           "loop-entry-point-trap-instrumentation", _lname))
        {
            continue;
        }

        std::tie(_points, _ntraps) = query_instr(function, BPatch_exit, flow_graph, itr);

        if(_is_constrained(_points == 0, "no-instrumentable-loop-exit-point", _lname))
        {
            continue;
        }
        if(_is_constrained(!instr_loop_traps && _points == _ntraps,
                           "loop-exit-point-trap-instrumentation", _lname))
        {
            continue;
        }

        auto       _ltrace_entr = use_args_entr
                                      ? rocprofsys_call_expr(_lname.c_str(), _serialized_args)
                                      : rocprofsys_call_expr(_lname.c_str());
        auto       _ltrace_exit = rocprofsys_call_expr(_lname.c_str());
        auto const _lentr =
            _ltrace_entr.get(use_args_entr ? _entr_trace_args : _entr_trace);
        auto const _lexit = _ltrace_exit.get(_exit_trace);

        if(insert_instr(_addr_space, function, _lentr, BPatch_entry, flow_graph, itr,
                        instr_loop_traps) &&
           insert_instr(_addr_space, function, _lexit, BPatch_exit, flow_graph, itr,
                        instr_loop_traps))
        {
            messages.emplace_back(1, "Loop Instrumenting", "function", "no-constraint",
                                  _lname);
            ++_count.second;
        }
    }

    return _count;
}

void
module_function::register_source(address_space_t* _addr_space, procedure_t* _entr_trace,
                                 const std::vector<point_t*>& _entr_points) const
{
    switch(coverage_mode)
    {
        case CODECOV_FUNCTION:
        {
            auto const _name = signature.get_coverage(false);
            auto       _trace_entr =
                rocprofsys_call_expr(signature.m_file, signature.m_name,
                                     signature.m_row.first, start_address, _name);
            auto const _entr = _trace_entr.get(_entr_trace);

            if(insert_instr(_addr_space, _entr_points, _entr, BPatch_entry))
            {
                messages.emplace_back(1, "Code Coverage", "function", "no-constraint",
                                      _name);
            }
            break;
        }
        case CODECOV_BASIC_BLOCK:
        {
            for(auto&& itr : get_basic_block_file_line_info(module, function))
            {
                auto const  _start_addr = itr.second.start_address;
                auto const& _signature  = itr.second.signature;
                auto const  _name       = _signature.get_coverage(true);
                auto        _trace_entr =
                    rocprofsys_call_expr(_signature.m_file, _signature.m_name,
                                         _signature.m_row.first, _start_addr, _name);
                auto const _entr = _trace_entr.get(_entr_trace);

                if(insert_instr(_addr_space, _entr_points, _entr, BPatch_entry))
                {
                    messages.emplace_back(1, "Code Coverage", "basic_block",
                                          "no-constraint", _name);
                }
            }
            break;
        }
        case CODECOV_NONE: break;
    }
}

std::pair<size_t, size_t>
module_function::register_coverage(address_space_t* _addr_space,
                                   procedure_t*     _entr_trace) const
{
    std::pair<size_t, size_t> _count = { 0, 0 };
    switch(coverage_mode)
    {
        case CODECOV_FUNCTION:
        {
            auto _trace_entr =
                rocprofsys_call_expr(signature.m_file, signature.m_name, start_address);
            auto const _entr = _trace_entr.get(_entr_trace);

            if(insert_instr(_addr_space, function, _entr, BPatch_entry))
            {
                messages.emplace_back(1, "Code Coverage", "function", "no-constraint",
                                      signature.get_coverage(false));
                ++_count.first;
            }
            break;
        }
        case CODECOV_BASIC_BLOCK:
        {
            for(auto&& itr : get_basic_block_file_line_info(module, function))
            {
                auto const  _start_addr = itr.second.start_address;
                auto const& _signature  = itr.second.signature;
                auto        _trace_entr = rocprofsys_call_expr(_signature.m_file,
                                                               _signature.m_name, _start_addr);
                auto const  _entr       = _trace_entr.get(_entr_trace);

                if(insert_instr(_addr_space, _entr, BPatch_entry, itr.first))
                {
                    ++_count.second;
                    messages.emplace_back(1, "Code Coverage", "basic_block",
                                          "no-constraint", _signature.get_coverage(true));
                }
            }
            break;
        }
        case CODECOV_NONE: break;
    }
    return _count;
}
