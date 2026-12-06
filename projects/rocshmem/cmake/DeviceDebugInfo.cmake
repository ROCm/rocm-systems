###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################

###############################################################################
# DEVICE (GPU) DEBUG INFO LEVEL
###############################################################################
# rocSHMEM is built with -fgpu-rdc, so every executable's device link pulls in
# the device code of the whole library, once per GPU target. With full debug
# info (-g) that device DWARF (mostly variable locations and types) is ~2/3 of
# each code object and, across many GPU targets, pushes executables such as
# rocshmem_functional_tests past the 2 GiB that x86-64 32-bit PC-relative
# relocations can reach ("relocation R_X86_64_PC32 out of range"). This hits
# sanitizer builds with debug info for many GPU targets (e.g. TheRock's
# asan-debug, host-asan-debug and tsan presets).
#
# For sanitizer builds this caps the *device* debug info at line tables
# (file:line, function names, inlined frames). That is what device stack
# traces, sanitizer reports, profiler source mapping and rocgdb
# breakpoints/stepping need. Host debug info is left exactly as the build
# provides it.
#
# ROCSHMEM_DEVICE_DEBUG_INFO:
#   AUTO  (default) sanitizer build -> LINES, otherwise -> FULL
#   FULL  device debug info follows the build flags (previous behaviour)
#   LINES -Xarch_device -gline-tables-only, only if debug info is enabled
#   NONE  -Xarch_device -g0
#
# "Sanitizer build" means rocSHMEM's ASAN option is ON, or CMAKE_CXX_FLAGS +
# CMAKE_CXX_FLAGS_<BUILD_TYPE> contain a -fsanitize= flag naming address or
# thread. Super-projects inject sanitizers through the compiler flags (TheRock:
# "-fsanitize=address" for ASAN, "-Xarch_host -fsanitize=address" for
# HOST_ASAN, "-fsanitize=thread" for TSAN) and leave rocSHMEM's ASAN option
# OFF, so both must be checked.
#
# "Debug info enabled" means the last debug-level flag in CMAKE_CXX_FLAGS +
# CMAKE_CXX_FLAGS_<BUILD_TYPE> is not -g0 (e.g. -g, -g1, -ggdb, -gdwarf-4 or
# flags injected by a super-project toolchain), or ASAN is ON (ASAN adds host
# -g). LINES must not be applied otherwise: on its own, -gline-tables-only
# would *enable* device debug info in a build without debug info.
#
# Placement: directory-scope compile options come after CMAKE_CXX_FLAGS and
# CMAKE_CXX_FLAGS_<CONFIG> on the compile line, so they override a -g from
# those, and they are not exported to consumers of roc::rocshmem. Any later
# plain -g (target, interface or source options) would re-enable full device
# debug info, so options added after this must not use a bare -g (ASAN uses
# -Xarch_host -g; src/CMakeLists.txt re-applies ROCSHMEM_DEVICE_DEBUG_FLAG
# after its -gno-heterogeneous-dwarf workaround, which resets the level).
#
# Sets ROCSHMEM_DEVICE_DEBUG_FLAG: the device flag applied ("" if none).
###############################################################################
include_guard(GLOBAL)

set(ROCSHMEM_DEVICE_DEBUG_INFO "AUTO" CACHE STRING
    "GPU debug info level when debug info is enabled: AUTO (sanitizer build=LINES, else FULL), FULL, LINES, NONE")
set_property(CACHE ROCSHMEM_DEVICE_DEBUG_INFO PROPERTY STRINGS AUTO FULL LINES NONE)

string(TOUPPER "${ROCSHMEM_DEVICE_DEBUG_INFO}" _rocshmem_ddi_level)
if(NOT _rocshmem_ddi_level MATCHES "^(AUTO|FULL|LINES|NONE)$")
  message(FATAL_ERROR
    "ROCSHMEM_DEVICE_DEBUG_INFO='${ROCSHMEM_DEVICE_DEBUG_INFO}' is invalid; "
    "use AUTO, FULL, LINES or NONE")
endif()

string(TOUPPER "${CMAKE_BUILD_TYPE}" _rocshmem_ddi_build_type)
separate_arguments(_rocshmem_ddi_flags UNIX_COMMAND
  "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_rocshmem_ddi_build_type}}")

# Is debug info enabled? Take the last debug-level flag so "-g ... -g0" counts
# as disabled. Modifiers such as -gz or -gsplit-dwarf are not level flags.
# Is this a sanitizer build? Any -fsanitize= flag naming address or thread
# (also in lists such as -fsanitize=address,undefined).
set(_rocshmem_ddi_last "")
set(_rocshmem_ddi_sanitizer OFF)
foreach(_rocshmem_ddi_flag IN LISTS _rocshmem_ddi_flags)
  if(_rocshmem_ddi_flag MATCHES "^-g(gdb|[0-3]|line-tables-only|dwarf(-[0-9])?)?$")
    set(_rocshmem_ddi_last "${_rocshmem_ddi_flag}")
  elseif(_rocshmem_ddi_flag MATCHES "^-fsanitize=(.*,)?(address|thread)(,.*)?$")
    set(_rocshmem_ddi_sanitizer ON)
  endif()
endforeach()
set(_rocshmem_ddi_debug_on OFF)
if(_rocshmem_ddi_last AND NOT _rocshmem_ddi_last STREQUAL "-g0")
  set(_rocshmem_ddi_debug_on ON)
endif()
if(ASAN)
  set(_rocshmem_ddi_debug_on ON)
  set(_rocshmem_ddi_sanitizer ON)
endif()

if(_rocshmem_ddi_level STREQUAL "AUTO")
  if(_rocshmem_ddi_sanitizer)
    set(_rocshmem_ddi_level LINES)
  else()
    set(_rocshmem_ddi_level FULL)
  endif()
endif()

set(ROCSHMEM_DEVICE_DEBUG_FLAG "")
if(_rocshmem_ddi_level STREQUAL "LINES" AND _rocshmem_ddi_debug_on)
  set(ROCSHMEM_DEVICE_DEBUG_FLAG "-gline-tables-only")
elseif(_rocshmem_ddi_level STREQUAL "NONE")
  set(ROCSHMEM_DEVICE_DEBUG_FLAG "-g0")
endif()

if(ROCSHMEM_DEVICE_DEBUG_FLAG)
  # SHELL: keeps "-Xarch_device <flag>" together; CMake's option
  # de-duplication could otherwise drop a repeated -Xarch_device.
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_device ${ROCSHMEM_DEVICE_DEBUG_FLAG}>")
endif()

message(STATUS "rocSHMEM device debug info: ${_rocshmem_ddi_level} "
               "(sanitizer build: ${_rocshmem_ddi_sanitizer}, "
               "debug info enabled: ${_rocshmem_ddi_debug_on}, "
               "device flag: '${ROCSHMEM_DEVICE_DEBUG_FLAG}')")
