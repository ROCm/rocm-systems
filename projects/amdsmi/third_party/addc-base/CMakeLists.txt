# Copyright Advanced Micro Devices, Inc. SPDX-License-Identifier: MIT

# addc-base (https://github.com/amd/addc-base) decodes CPER records into AFIDs and the JSON
# event report. upstream/ is the unmodified upstream tree pinned in SOURCE; this file is the only
# entry point amdsmi uses. It always builds that snapshot (no package lookup, no download) and
# exposes one target:
#
#   amd_smi_addc   static, position-independent archive holding every archive upstream builds.
#                  Its only usage requirement is the C header include path (addc/lib_c.h):
#                  no C++20, no nlohmann_json. Nothing is installed here; amdsmi installs the
#                  archive with libamd_smi_static.
#
# AMDSMI_ADDC_BUILD_TESTS=ON also builds upstream's own tests and a C smoke test (ctest in this
# directory's build tree). The test executables are never folded into the archive.

cmake_minimum_required(VERSION 3.20)
project(amd_smi_addc_base LANGUAGES C CXX)

option(AMDSMI_ADDC_BUILD_TESTS "Build and register addc-base's own tests and a C smoke test" OFF)

# addc-base uses C++20 <span> and std::views::reverse over a vector (upstream
# src/addc-decoder/pcie/decoder.cpp:536); compile both, so an old
# compiler or standard library stops here instead of deep inside upstream.
include(CheckCXXSourceCompiles)
# The check runs at C++20 whatever the parent's CMAKE_CXX_STANDARD (amdsmi uses 17), which is
# restored afterwards, unset if it was unset.
set(_addc_had_std FALSE)
if(DEFINED CMAKE_CXX_STANDARD)
    set(_addc_had_std TRUE)
    set(_addc_saved_std "${CMAKE_CXX_STANDARD}")
endif()
set(CMAKE_CXX_STANDARD 20)
check_cxx_source_compiles(
    "#include <array>
     #include <ranges>
     #include <span>
     #include <vector>
     int main() {
         std::array<unsigned char, 2> a{1, 2};
         std::span<unsigned char> s(a);
         std::vector<unsigned char> b(s.begin(), s.end());
         unsigned v = 0;
         for (unsigned char& c : std::views::reverse(s)) v = v * 10 + c;
         for (unsigned char& c : std::views::reverse(b)) v = v * 10 + c;
         return v == 2121 ? 0 : 1;
     }"
    AMDSMI_ADDC_HAS_CXX20
)
if(_addc_had_std)
    set(CMAKE_CXX_STANDARD "${_addc_saved_std}")
else()
    unset(CMAKE_CXX_STANDARD)
endif()
if(NOT AMDSMI_ADDC_HAS_CXX20)
    message(
        FATAL_ERROR
        "addc-base needs a C++20 compiler and standard library with <span> and std::views::reverse "
        "(GCC 10 or newer, or Clang 16 or newer); found ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}. "
        "See CMakeFiles/CMakeConfigureLog.yaml for the failing check AMDSMI_ADDC_HAS_CXX20."
    )
endif()

# No C++20 modules in addc-base. CMake >= 3.28 would otherwise scan its sources for them, which
# needs clang-scan-deps and fails with compilers that do not ship it.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# nlohmann/json 3.12.0 from nlohmann_json/ beside this file, so upstream neither probes nor downloads it.
# Upstream takes any nlohmann_json::nlohmann_json it can see, so a parent that defines one would
# silently replace the pinned headers. That is refused unless the parent asks for it.
option(
    AMDSMI_ADDC_USE_PARENT_NLOHMANN_JSON
    "Build addc-base against the parent project's nlohmann_json::nlohmann_json instead of the pinned 3.12.0 headers"
    OFF
)
if(TARGET nlohmann_json::nlohmann_json)
    if(NOT AMDSMI_ADDC_USE_PARENT_NLOHMANN_JSON)
        message(
            FATAL_ERROR
            "nlohmann_json::nlohmann_json is already defined by a parent project, but addc-base is pinned "
            "to nlohmann/json 3.12.0 in ${CMAKE_CURRENT_SOURCE_DIR}/nlohmann_json. "
            "Set AMDSMI_ADDC_USE_PARENT_NLOHMANN_JSON=ON to build addc-base against the parent's target instead."
        )
    endif()
    get_target_property(_addc_json_includes nlohmann_json::nlohmann_json INTERFACE_INCLUDE_DIRECTORIES)
    message(
        STATUS
        "addc-base: AMDSMI_ADDC_USE_PARENT_NLOHMANN_JSON=ON, using the parent's nlohmann_json::nlohmann_json "
        "(include directories: ${_addc_json_includes}) instead of the pinned 3.12.0"
    )
elseif(AMDSMI_ADDC_USE_PARENT_NLOHMANN_JSON)
    message(
        FATAL_ERROR
        "AMDSMI_ADDC_USE_PARENT_NLOHMANN_JSON=ON, but no parent project defines nlohmann_json::nlohmann_json"
    )
else()
    add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
    set_target_properties(
        nlohmann_json::nlohmann_json
        PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/nlohmann_json/include"
    )
endif()

set(ADDC_LIB_STATIC ON)
set(ADDC_ENABLE_CLI OFF)
set(ADDC_ENABLE_TESTS ${AMDSMI_ADDC_BUILD_TESTS})
set(ADDC_INSTALL OFF)
set(ADDC_ENABLE_INSTALL_HEADERS OFF)
set(ADDC_WERROR OFF)
if(AMDSMI_ADDC_BUILD_TESTS)
    enable_testing()
endif()
# Only what amd_smi_addc needs is built, unless the tests are asked for.
if(AMDSMI_ADDC_BUILD_TESTS)
    add_subdirectory(upstream "${CMAKE_CURRENT_BINARY_DIR}/upstream")
else()
    add_subdirectory(upstream "${CMAKE_CURRENT_BINARY_DIR}/upstream" EXCLUDE_FROM_ALL)
endif()

# Fold every static archive upstream builds into one. A new upstream archive is picked up here;
# upstream's test executables are skipped; a target of any other kind fails the configure.
get_property(_addc_targets DIRECTORY upstream PROPERTY BUILDSYSTEM_TARGETS)
add_library(amd_smi_addc STATIC)
foreach(_addc_target IN LISTS _addc_targets)
    get_target_property(_addc_type ${_addc_target} TYPE)
    if(_addc_type STREQUAL "INTERFACE_LIBRARY")
        continue()
    endif()
    if(_addc_type STREQUAL "EXECUTABLE" AND AMDSMI_ADDC_BUILD_TESTS)
        target_compile_options(${_addc_target} PRIVATE -w)
        continue()
    endif()
    if(NOT _addc_type STREQUAL "STATIC_LIBRARY")
        message(FATAL_ERROR "addc-base target ${_addc_target} is a ${_addc_type}; this file folds static archives only")
    endif()
    # Upstream code is built with upstream's warnings, not amdsmi's -Wall -Wextra.
    target_compile_options(${_addc_target} PRIVATE -w)
    target_sources(amd_smi_addc PRIVATE $<TARGET_OBJECTS:${_addc_target}>)
    add_dependencies(amd_smi_addc ${_addc_target})
endforeach()
set_target_properties(amd_smi_addc PROPERTIES LINKER_LANGUAGE CXX)
# SYSTEM, so a consumer building with -Werror does not fail on upstream headers.
target_include_directories(
    amd_smi_addc
    SYSTEM
    INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/upstream/include>
)

if(AMDSMI_ADDC_BUILD_TESTS)
    add_executable(amd_smi_addc_c_smoke tests/c_smoke.c)
    target_link_libraries(amd_smi_addc_c_smoke PRIVATE amd_smi_addc)
    set_target_properties(amd_smi_addc_c_smoke PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME addc-c-smoke COMMAND amd_smi_addc_c_smoke)
endif()
