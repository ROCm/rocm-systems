# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# ROCclr abstracts the usage of multiple AMD compilers and runtimes.
# It is possible to support multiple backends concurrently in the same binary.
option(ROCCLR_ENABLE_HSA   "Enable support for HSA runtime"    ON)
option(ROCCLR_ENABLE_PAL   "Enable support for PAL runtime"    OFF)

if((NOT ROCCLR_ENABLE_HSA) AND (NOT ROCCLR_ENABLE_PAL))
  message(FATAL "Support for at least one runtime needs to be enabled!")
endif()

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

find_package(AMD_OPENCL)

add_library(rocclr STATIC)

include(ROCclrCompilerOptions)
# Applies -Werror if CLR_ENABLE_WERROR is set
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/CLRWarnings.cmake")

# To Fix path issue due to current dir (cmake folder - cmake/../) in debuginfo
get_filename_component(_ROCCLR_SRC_DIR_PATH "${CMAKE_CURRENT_LIST_DIR}/../" REALPATH)
set(ROCCLR_SRC_DIR "${_ROCCLR_SRC_DIR_PATH}")

mark_as_advanced(ROCCLR_SRC_DIR)
set(ROCCLR_INCLUDE_DIR "${ROCCLR_SRC_DIR}/include" PARENT_SCOPE)
mark_as_advanced(ROCCLR_INCLUDE_DIR)

set_target_properties(rocclr PROPERTIES
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON)

if(WIN32)
  set_target_properties(rocclr PROPERTIES CXX_STANDARD 20)
else()
  set_target_properties(rocclr PROPERTIES CXX_STANDARD 17)
endif()

target_sources(rocclr PRIVATE
  ${ROCCLR_SRC_DIR}/compiler/lib/utils/options.cpp
  ${ROCCLR_SRC_DIR}/device/appprofile.cpp
  ${ROCCLR_SRC_DIR}/device/blit.cpp
  ${ROCCLR_SRC_DIR}/device/blitcl.cpp
  ${ROCCLR_SRC_DIR}/device/comgrctx.cpp
  ${ROCCLR_SRC_DIR}/device/devhcmessages.cpp
  ${ROCCLR_SRC_DIR}/device/devhcprintf.cpp
  ${ROCCLR_SRC_DIR}/device/devhostcall.cpp
  ${ROCCLR_SRC_DIR}/device/device.cpp
  ${ROCCLR_SRC_DIR}/device/devkernel.cpp
  ${ROCCLR_SRC_DIR}/device/devprogram.cpp
  ${ROCCLR_SRC_DIR}/elf/elf.cpp
  ${ROCCLR_SRC_DIR}/os/alloc.cpp
  ${ROCCLR_SRC_DIR}/os/os_posix.cpp
  ${ROCCLR_SRC_DIR}/os/os_win32.cpp
  ${ROCCLR_SRC_DIR}/os/os.cpp
  ${ROCCLR_SRC_DIR}/platform/activity.cpp
  ${ROCCLR_SRC_DIR}/platform/agent.cpp
  ${ROCCLR_SRC_DIR}/platform/command.cpp
  ${ROCCLR_SRC_DIR}/platform/commandqueue.cpp
  ${ROCCLR_SRC_DIR}/platform/context.cpp
  ${ROCCLR_SRC_DIR}/platform/kernel.cpp
  ${ROCCLR_SRC_DIR}/platform/vmheap.cpp
  ${ROCCLR_SRC_DIR}/platform/memory.cpp
  ${ROCCLR_SRC_DIR}/platform/program.cpp
  ${ROCCLR_SRC_DIR}/platform/runtime.cpp
  ${ROCCLR_SRC_DIR}/platform/interop_gl.cpp
  ${ROCCLR_SRC_DIR}/thread/thread.cpp
  ${ROCCLR_SRC_DIR}/utils/debug.cpp
  ${ROCCLR_SRC_DIR}/utils/flags.cpp)

find_package(Git)

option(THEROCK_PIN_ROCCLR_GITHASH
  "Diagnostic: pin ROCCLR_VERSION_GITHASH to a fixed placeholder instead of the \
checked-out commit's short hash. runtime.cpp (the sole consumer of this macro) links \
into nearly every HIP consumer, so with this OFF (default), the embedded hash makes \
that one object file's bytes -- and therefore the checksum of nearly every test \
binary -- change on every commit, even when runtime.cpp itself is untouched. Intended \
for checksum-based test-selection tooling that needs a stable baseline across \
commits; never for production/shared builds, where the real commit hash is useful \
version info." OFF)

set(ROCCLR_VERSION_GITHASH "not_found")
if(THEROCK_PIN_ROCCLR_GITHASH)
  set(ROCCLR_VERSION_GITHASH "pinned")
elseif(GIT_FOUND)
  # Get commit short hash
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    RESULT_VARIABLE git_result
    OUTPUT_VARIABLE git_output
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if (git_result EQUAL 0)
    set(ROCCLR_VERSION_GITHASH ${git_output})
  endif()
endif()

target_compile_definitions(rocclr PRIVATE ROCCLR_VERSION_GITHASH="${ROCCLR_VERSION_GITHASH}")

if(USE_NEW_HOSTCALL_IMPL)
  target_compile_definitions(rocclr PRIVATE USE_NEW_HOSTCALL_IMPL)
endif()

if(WIN32)
  target_sources(rocclr PRIVATE
  ${ROCCLR_SRC_DIR}/platform/interop_d3d9.cpp
  ${ROCCLR_SRC_DIR}/platform/interop_d3d10.cpp
  ${ROCCLR_SRC_DIR}/platform/interop_d3d11.cpp)
  if(ROCCLR_ENABLE_HSA)
    target_sources(rocclr PRIVATE
    ${ROCCLR_SRC_DIR}/device/rocm/rocd3d9interop.cpp
    ${ROCCLR_SRC_DIR}/device/rocm/rocd3d10interop.cpp
    ${ROCCLR_SRC_DIR}/device/rocm/rocd3d11interop.cpp)
  endif()
  target_link_libraries(rocclr PRIVATE dxguid.lib)
  target_compile_definitions(rocclr PUBLIC ATI_OS_WIN)
else()
  target_compile_definitions(rocclr PUBLIC ATI_OS_LINUX)
endif()

# Unconditional: clr::warnings is empty unless CLR_ENABLE_WERROR is on.
target_link_libraries(rocclr PRIVATE clr::warnings)

if(CMAKE_SIZEOF_VOID_P EQUAL 4)
  target_compile_definitions(rocclr PUBLIC ATI_BITS_32)
endif()

target_compile_definitions(rocclr PUBLIC
  LITTLEENDIAN_CPU
  ${AMD_OPENCL_DEFS})

target_include_directories(rocclr PUBLIC
  ${ROCCLR_SRC_DIR}/../
  ${ROCCLR_SRC_DIR}
  ${ROCCLR_SRC_DIR}/compiler/lib
  ${ROCCLR_SRC_DIR}/compiler/lib/include
  ${ROCCLR_SRC_DIR}/compiler/lib/backends/common
  ${ROCCLR_SRC_DIR}/device
  ${ROCCLR_SRC_DIR}/elf
  ${ROCCLR_SRC_DIR}/include
  ${AMD_OPENCL_INCLUDE_DIRS})

target_link_libraries(rocclr PUBLIC Threads::Threads)
# IPC on Windows is not supported
if(UNIX)
  target_link_libraries(rocclr PUBLIC rt)
endif()

include(ROCclrLC)

if(ROCCLR_ENABLE_HSA)
  include(ROCclrHSA)
endif()

if(ROCCLR_ENABLE_PAL)
  include(ROCclrPAL)
endif()
