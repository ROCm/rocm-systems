# ##############################################################################
# Copyright (c) 2023 - 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# ##############################################################################

cmake_minimum_required(VERSION 3.15)
# ROCM Path
if(DEFINED ENV{ROCM_PATH})
  set(ROCM_PATH $ENV{ROCM_PATH} CACHE PATH "Default ROCm installation path")
elseif(ROCM_PATH)
  message("-- INFO:ROCM_PATH Set -- ${ROCM_PATH}")
else()
  set(ROCM_PATH /opt/rocm CACHE PATH "Default ROCm installation path")
endif()

# Set AMD Clang as default compiler
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED On)
set(CMAKE_CXX_EXTENSIONS ON)
if(NOT WIN32)
  if (NOT DEFINED CMAKE_CXX_COMPILER)
    set(CMAKE_C_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang)
    set(CMAKE_CXX_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang++)
  endif()
endif()

# rocdecode Version
set(VERSION "1.14.0")

# Set Project Version and Language
project(rocdecode VERSION ${VERSION} LANGUAGES CXX)

set(CMAKE_INSTALL_LIBDIR "lib" CACHE STRING "Library install directory")
set(CMAKE_INSTALL_INCLUDEDIR "include" CACHE STRING "Include install directory")
include(GNUInstallDirs)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR})

# avoid setting the default installation path to /usr/local
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX ${ROCM_PATH} CACHE PATH "${PROJECT_NAME} default installation path" FORCE)
endif(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)

set(DEFAULT_BUILD_TYPE "Release")
set(ENHANCED_MESSAGE ON)

if(ENHANCED_MESSAGE)
  string(ASCII 27 Esc)
  set(ColourReset "${Esc}[m")
  set(Red "${Esc}[31m")
  set(Green "${Esc}[32m")
  set(Yellow "${Esc}[33m")
  set(Blue "${Esc}[34m")
  set(BoldBlue "${Esc}[1;34m")
  set(Magenta "${Esc}[35m")
  set(Cyan "${Esc}[36m")
  set(White "${Esc}[37m")
endif()
message("-- ${BoldBlue}${PROJECT_NAME} Version -- ${VERSION}${ColourReset}")
message("-- ${BoldBlue}${PROJECT_NAME} Install Path -- ${CMAKE_INSTALL_PREFIX}${ColourReset}")

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH}/lib/cmake)

# rocdecode Build Type
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "${DEFAULT_BUILD_TYPE}" CACHE STRING "rocdecode Default Build Type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release")
endif()
if(NOT WIN32)
  if(CMAKE_BUILD_TYPE MATCHES Debug)
    # -O0 -- Don't Optimize output file
    # -g  -- generate debugging information, dwarf-4 for making valgrind work
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -gdwarf-4")
  else()
    # -O3   -- Optimize output file
    # -fPIC -- Generate position-independent code if possible
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -DNDEBUG -fPIC")
  endif()
endif()
message("-- ${BoldBlue}${PROJECT_NAME} Build Type -- ${CMAKE_BUILD_TYPE}${ColourReset}")

# Developer options
# Add an option for enabling the rocprofiler-register
option(ROCDECODE_ENABLE_ROCPROFILER_REGISTER "Enable rocprofiler-register support" ON)
# Add an option for enabling FFMPEG avcodec host-based decoder
option(ROCDECODE_ENABLE_HOST_DECODER "Enable rocdecode-host-based decoder support" ON)

set (HIP_PLATFORM amd CACHE STRING "HIP platform")
find_package(HIP QUIET)
find_package(Libva QUIET)
if(NOT WIN32)
  find_package(Libdrm_amdgpu QUIET)
endif()
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads QUIET)

if(NOT WIN32)
  if(ROCDECODE_ENABLE_ROCPROFILER_REGISTER)
    find_package(rocprofiler-register QUIET
      HINTS $ENV{rocprofiler_register_ROOT} $ENV{ROCPROFILER_REGISTER_ROOT} ${CMAKE_INSTALL_PREFIX}
      PATHS ${ROCM_PATH})
  endif()
else()
  # Not available on Windows. Clear any value inherited from an enclosing scope
  # -- a superbuild parent that found the package would otherwise leave
  # rocprofiler-register_FOUND true here, and the link and compile-definition
  # blocks below would act on a package this branch never searched for.
  set(rocprofiler-register_FOUND FALSE)
  if(ROCDECODE_ENABLE_ROCPROFILER_REGISTER)
    # The option defaults to ON, so say plainly that it has no effect here
    # rather than silently producing a build without profiling support.
    message("-- ${Yellow}NOTE: rocprofiler-register is not available on Windows -- ROCDECODE_ENABLE_ROCPROFILER_REGISTER ignored${ColourReset}")
  endif()
endif()
if(ROCDECODE_ENABLE_HOST_DECODER)
  find_package(FFmpeg QUIET)
endif()

# On Windows we don't need Libdrm_amdgpu (vaon12 replaces DRM)
set(_deps_met FALSE)
if(NOT WIN32)
  if(HIP_FOUND AND Libva_FOUND AND Libdrm_amdgpu_FOUND AND Threads_FOUND)
    set(_deps_met TRUE)
  endif()
else()
  # Win32 threads are provided by the CRT; no separate thread library is needed.
  if(HIP_FOUND AND Libva_FOUND)
    set(_deps_met TRUE)
  endif()
endif()

if(_deps_met)

  # HIP
  set(LINK_LIBRARY_LIST ${LINK_LIBRARY_LIST} hip::host)
  # LibVA - headers only, needed for VA-API type definitions.
  # On Linux, libva is loaded at runtime via dlopen with
  # RTLD_LOCAL | RTLD_DEEPBIND (see vaapi_loader.cpp) to prevent symbol
  # collision with any system libva.so.2 in the same process.
  # On Windows, rocm_sysdeps_va_win32.dll and rocm_sysdeps_va.dll are likewise
  # loaded at runtime via LoadLibraryExW (see vaapi_loader.cpp).
  # No direct link-time dependency on libva is needed on either platform.
  include_directories(${LIBVA_INCLUDE_DIR})

  if(NOT WIN32)
    # DRM_AMDGPU
    include_directories(${LIBDRM_AMDGPU_INCLUDE_DIR})
    set(LINK_LIBRARY_LIST ${LINK_LIBRARY_LIST} ${LIBDRM_AMDGPU_LIBRARY})
  else()
    # vaon12: va_win32.h header; d3d12/dxgi for CreateSharedHandle interop
    # FindLibva locates va/va_win32.h separately from va/va.h, so a staging
    # layout that splits them would satisfy Libva_FOUND above and then fail on
    # the include. Normally both resolve to the same directory and this is a
    # no-op.
    include_directories(${LIBVA_WIN32_INCLUDE_DIR})
    set(LINK_LIBRARY_LIST ${LINK_LIBRARY_LIST} d3d12 dxgi)
  endif()

  # rocprofiler
  if (rocprofiler-register_FOUND)
    set(LINK_LIBRARY_LIST ${LINK_LIBRARY_LIST} rocprofiler-register::rocprofiler-register)
  endif()

  if(NOT WIN32)
    # Threads library (required for std::thread support)
    set(LINK_LIBRARY_LIST ${LINK_LIBRARY_LIST} Threads::Threads)
  endif()

  # local include files
  include_directories(${CMAKE_CURRENT_SOURCE_DIR}/api ${CMAKE_CURRENT_SOURCE_DIR}/src/rocdecode ${CMAKE_CURRENT_SOURCE_DIR}/src/parser ${CMAKE_CURRENT_SOURCE_DIR}/src/rocdecode/vaapi)
  # source files
  file(GLOB_RECURSE SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
  list(FILTER SOURCES EXCLUDE REGEX "${CMAKE_CURRENT_SOURCE_DIR}/src/rocdecode-host/*.*")
  # rocdecode library
  add_library(${PROJECT_NAME} SHARED ${SOURCES})

  if(NOT WIN32)
    # --all-warnings/-Wall       -- Enable most warning messages
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
  else()
    target_compile_definitions(${PROJECT_NAME} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    # /-prefixed flags are MSVC syntax: a GNU-driver compiler on Windows reads
    # them as input filenames, so gate on the compiler rather than on WIN32.
    if(MSVC)
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W3")
      # Suppress warnings from pre-existing code and external headers:
      # C4200: zero-sized array in va.h (vaon12 external header)
      # C4018: signed/unsigned mismatch in parser files (pre-existing, also on Linux)
      # C4267: size_t conversion in parser files (pre-existing, also on Linux)
      # C4244: narrowing conversion in parser files (pre-existing, also on Linux)
      # C4146: unary minus on unsigned in parser files (pre-existing, also on Linux)
      target_compile_options(${PROJECT_NAME} PRIVATE /wd4200 /wd4018 /wd4267 /wd4244 /wd4146)
    endif()
  endif()
  if(NOT WIN32)
    target_link_libraries(${PROJECT_NAME} ${LINK_LIBRARY_LIST})
  else()
    # On Windows the implementation libraries are linked PRIVATE so they stay out
    # of the exported INTERFACE_LINK_LIBRARIES. The VA import libs
    # (rocm_sysdeps_va*.lib) resolve to absolute build-tree paths; if propagated,
    # a consumer relinking against the installed target (the ctest
    # build-and-test samples, on a different machine) fails on a path that
    # doesn't exist there. Windows-only to avoid changing the established
    # transitive-linking behavior on Linux.
    #
    # hip::host stays PUBLIC: the installed public header rocdecode.h includes
    # hip/hip_runtime.h, so it is a genuine usage requirement for consumers that
    # link only rocdecode::rocdecode. It is an imported target (relocatable), so
    # unlike the raw .lib paths it does not reintroduce the build-tree leak.
    set(_PRIVATE_LINK_LIBRARY_LIST ${LINK_LIBRARY_LIST})
    list(REMOVE_ITEM _PRIVATE_LINK_LIBRARY_LIST hip::host)
    target_link_libraries(${PROJECT_NAME}
      PUBLIC hip::host
      PRIVATE ${_PRIVATE_LINK_LIBRARY_LIST})
  endif()

  set_target_properties(${PROJECT_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)
  if(NOT WIN32)
    set_target_properties(${PROJECT_NAME} PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
  else()
    set_target_properties(${PROJECT_NAME} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    # Embed the version in a VERSIONINFO resource, which File Explorer reads the
    # DLL's file and product details from.
    set(ROCDECODE_RC_ORIGINAL_FILENAME "${CMAKE_SHARED_LIBRARY_PREFIX}${PROJECT_NAME}${CMAKE_SHARED_LIBRARY_SUFFIX}")
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/src/rocdecode/rocdecode.rc.in ${CMAKE_CURRENT_BINARY_DIR}/rocdecode.rc @ONLY)
    target_sources(${PROJECT_NAME} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/rocdecode.rc)
  endif()

  if(NOT WIN32)
    set_target_properties(${PROJECT_NAME} PROPERTIES INSTALL_RPATH "$ORIGIN;$ORIGIN/rocm_sysdeps/lib" BUILD_WITH_INSTALL_RPATH TRUE)
    # Link against libdl for dlopen/dlsym/dlclose. On Windows,
    # LoadLibraryExW/GetProcAddress come from kernel32, linked by default.
    target_link_libraries(${PROJECT_NAME} dl)
  endif()

  # rocprofiler
  if (rocprofiler-register_FOUND)
    string(REPLACE "." ";" VERSION_LIST ${VERSION})
    list(GET VERSION_LIST 0 VERSION_MAJOR)
    list(GET VERSION_LIST 1 VERSION_MINOR)
    list(GET VERSION_LIST 2 VERSION_PATCH)
    target_compile_definitions(${PROJECT_NAME} PRIVATE ROCDECODE_ROCPROFILER_REGISTER=1
      ROCDECODE_ROCP_REG_VERSION_MAJOR=${VERSION_MAJOR}
      ROCDECODE_ROCP_REG_VERSION_MINOR=${VERSION_MINOR}
      ROCDECODE_ROCP_REG_VERSION_PATCH=${VERSION_PATCH})
  endif()

  # make rocdecode-host for decoding on HOST only if FFMPEG is available
  if(ROCDECODE_ENABLE_HOST_DECODER AND FFMPEG_FOUND)
    add_subdirectory(src/rocdecode-host)
  else()
    if(NOT FFMPEG_FOUND)
      message("-- ${Yellow}${PROJECT_NAME} -- FFMPEG NOT Found; rocdecode-host exculded${ColourReset}")
    endif()
  endif()

  # Generate BUILD_INFO
  configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/api/rocdecode_version.h.in ${CMAKE_CURRENT_BINARY_DIR}/rocdecode_version.h @ONLY )

  # install rocdecode libs -- {ROCM_PATH}/lib
  if(NOT WIN32)
    install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} NAMELINK_SKIP)
    install(TARGETS ${PROJECT_NAME} EXPORT ${PROJECT_NAME}-targets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} NAMELINK_ONLY)
  else()
    install(TARGETS ${PROJECT_NAME} EXPORT ${PROJECT_NAME}-targets
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  endif()
  # install rocdecode include files -- {ROCM_PATH}/include/rocdecode
  install(FILES api/rocdecode/rocdecode.h api/rocdecode/rocparser.h api/rocdecode/roc_bitstream_reader.h
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME})
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/rocdecode_version.h
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME})
  # install rocdecode api trace include file -- {ROCM_PATH}/include/rocdecode/amd_detail
  install(FILES api/amd_detail/rocdecode_api_trace.h
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}/amd_detail)

  # install rocdecode samples -- {ROCM_PATH}/share/rocdecode
  install(DIRECTORY cmake DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME})
  install(DIRECTORY utils/rocvideodecode DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/utils)
  install(FILES samples/README.md DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples)
  install(FILES samples/videoDecode/CMakeLists.txt samples/videoDecode/README.md samples/videoDecode/videodecode.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecode)
  install(FILES samples/videoDecodeRaw/CMakeLists.txt samples/videoDecodeRaw/README.md samples/videoDecodeRaw/videodecoderaw.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecodeRaw)
  install(FILES samples/videoDecodeMem/CMakeLists.txt samples/videoDecodeMem/README.md samples/videoDecodeMem/videodecodemem.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecodeMem)
  install(FILES samples/videoDecodeCaps/CMakeLists.txt samples/videoDecodeCaps/README.md samples/videoDecodeCaps/videodecodecaps.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecodeCaps)
  install(FILES samples/videoDecodePerf/CMakeLists.txt samples/videoDecodePerf/README.md samples/videoDecodePerf/videodecodeperf.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecodePerf)
  install(FILES samples/videoDecodeRGB/CMakeLists.txt samples/videoDecodeRGB/README.md samples/videoDecodeRGB/videodecrgb.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecodeRGB)
  install(FILES samples/videoDecodeBatch/CMakeLists.txt samples/videoDecodeBatch/README.md samples/videoDecodeBatch/videodecodebatch.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecodeBatch)
  install(FILES samples/rocdecDecode/CMakeLists.txt samples/rocdecDecode/README.md samples/rocdecDecode/rocdecdecode.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/rocdecDecode)
  install(FILES samples/videoDecodePicFiles/CMakeLists.txt samples/videoDecodePicFiles/README.md samples/videoDecodePicFiles/videodecodepicfiles.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecodePicFiles)
  install(FILES samples/videoDecodeAsync/CMakeLists.txt samples/videoDecodeAsync/README.md samples/videoDecodeAsync/videodecodeasync.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples/videoDecodeAsync)
  install(FILES samples/common.h DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples)
  install(FILES utils/md5.h DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/utils)
  install(FILES utils/video_demuxer.h DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/utils)
  install(FILES utils/colorspace_kernels.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/utils)
  install(FILES utils/colorspace_kernels.h DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/utils)
  install(FILES utils/resize_kernels.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/utils)
  install(FILES utils/resize_kernels.h DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/utils)
  install(FILES utils/video_post_process.h DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/utils)
  install(FILES data/videos/AMD_driving_virtual_20-H265.mp4 data/videos/AMD_driving_virtual_20-H265.265 data/videos/AMD_driving_virtual_20-H264.mp4 data/videos/AMD_driving_virtual_20-H264.264 data/videos/AMD_driving_virtual_20-AV1.mp4 data/videos/AMD_driving_virtual_20-AV1.ivf data/videos/AMD_driving_virtual_20-VP9.ivf DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/video)
  install(DIRECTORY data/frames/ DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/frames)
  install(FILES data/md5/AMD_driving_virtual_20-H265_yuv420.md5 data/md5/AMD_driving_virtual_20-H264_yuv420.md5 data/md5/AMD_driving_virtual_20-AV1_yuv420.md5 data/md5/AMD_driving_virtual_20-VP9_yuv420.md5 DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/md5)
  # install license information - {ROCM_PATH}/share/doc/rocdecode
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR})
  # install test cmake
  install(FILES test/CMakeLists.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test)
  install(PROGRAMS test/run_rocdecode.py DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test)
  install(DIRECTORY test/testScripts DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test)
  install(FILES test/rocDecodeNegativeApiTests/CMakeLists.txt test/rocDecodeNegativeApiTests/README.md test/rocDecodeNegativeApiTests/rocdecode_api_negative_tests.cpp test/rocDecodeNegativeApiTests/rocdecode_api_negative_tests.h test/rocDecodeNegativeApiTests/rocdecodenegativetest.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test/rocDecodeNegativeApiTests)
  install(FILES test/rocDecodeDestroyAtExitTest/CMakeLists.txt test/rocDecodeDestroyAtExitTest/rocdecodedestroyatexittest.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test/rocDecodeDestroyAtExitTest)
  install(FILES test/rocDecodeDeviceContextTest/CMakeLists.txt test/rocDecodeDeviceContextTest/rocdecodedevicecontexttest.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test/rocDecodeDeviceContextTest)
  install(FILES test/rocDecodeParserRecoveryTest/CMakeLists.txt test/rocDecodeParserRecoveryTest/rocdecodeparserrecoverytest.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test/rocDecodeParserRecoveryTest)
  install(FILES test/rocDecodeHostDecodeStatusTest/CMakeLists.txt test/rocDecodeHostDecodeStatusTest/rocdecodehostdecodestatustest.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test/rocDecodeHostDecodeStatusTest)
  if(WIN32)
    install(FILES test/rocDecodeMissingVaLibTest/CMakeLists.txt test/rocDecodeMissingVaLibTest/rocdecodemissingvalibtest.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/test/rocDecodeMissingVaLibTest)
  endif()

  message("-- ${White}AMD ROCm ${PROJECT_NAME} -- CMAKE_CXX_FLAGS:${CMAKE_CXX_FLAGS}${ColourReset}")
  message("-- ${White}AMD ROCm ${PROJECT_NAME} -- Link Libraries: ${LINK_LIBRARY_LIST}${ColourReset}")

  # Cmake module config file configurations
  set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake_modules/" CACHE INTERNAL "Default module path.")

  # Export the package for use from the build-tree
  ## (this registers the build-tree with a global CMake-registry)
  export(PACKAGE ${PROJECT_NAME})
  set(CONF_LIB_DIR "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}")

  # Create the rocdecode-config.cmake and rocdecode-config-version files
  include(CMakePackageConfigHelpers)
  set(CONFIG_PACKAGE_INSTALL_DIR ${CONF_LIB_DIR}/cmake/${PROJECT_NAME})
  set(LIB_INSTALL_DIR  "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}")
  set(INCLUDE_INSTALL_DIR  "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_INCLUDEDIR}")
  set(BIN_INSTALL_DIR  "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}")

  # Generate config Version File for rocdecode
  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}-config-version.cmake
    VERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}"
    COMPATIBILITY SameMajorVersion
  )

  # Generate Config File for rocdecode
  configure_package_config_file(
    ${CMAKE_MODULE_PATH}/${PROJECT_NAME}-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}-config.cmake
    INSTALL_DESTINATION ${CONFIG_PACKAGE_INSTALL_DIR}
    PATH_VARS LIB_INSTALL_DIR INCLUDE_INSTALL_DIR BIN_INSTALL_DIR
  )

  # Install the rocdecode-config.cmake and rocdecode-config-version.cmake
  install(FILES
    "${PROJECT_BINARY_DIR}/${PROJECT_NAME}-config.cmake"
    "${PROJECT_BINARY_DIR}/${PROJECT_NAME}-config-version.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}"
  )

  # Install the export set for use with the install-tree
  install(EXPORT ${PROJECT_NAME}-targets
    FILE ${PROJECT_NAME}-targets.cmake
    NAMESPACE ${PROJECT_NAME}::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}"
  )

  # Option to build test binaries during the main build (without running them)
  option(BUILD_TESTS "Build test binaries and install to share/${PROJECT_NAME}/bin" OFF)

  # Not supported on Windows: the nested ExternalProject builds assume a
  # single-config generator (CMAKE_BUILD_TYPE, an unsuffixed executable directly
  # in BINARY_DIR) and $ORIGIN install RPATHs, none of which hold for the
  # Visual Studio generator. Build the samples from share/rocdecode/samples
  # instead, as documented in the install guide.
  if(BUILD_TESTS AND NOT WIN32)
    include(ExternalProject)
    set(ROCDECODE_TEST_BIN_DIR ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/bin)
    set(ROCDECODE_STAGE_DIR ${CMAKE_BINARY_DIR}/stage)

    # Stage-install the library and its cmake/include artifacts into the build
    # tree so ExternalProject find_package() works without requiring a prior
    # sudo make install. cmake --install --prefix rewrites all install paths,
    # and configure_package_config_file generates relocatable relative paths,
    # so the staged config correctly resolves headers and libs.
    add_custom_target(stage_${PROJECT_NAME}
      COMMAND ${CMAKE_COMMAND} --install ${CMAKE_BINARY_DIR} --prefix ${ROCDECODE_STAGE_DIR}
      DEPENDS ${PROJECT_NAME}
      COMMENT "Staging ${PROJECT_NAME} into build tree for test builds"
    )

    # Assemble the search prefix for the nested test configures.
    #
    # In a standalone build this is just the stage dir (so find_package(rocdecode)
    # resolves the freshly staged config), and ROCM_PATH covers HIP, libva, etc.
    #
    # Under TheRock, ROCM_PATH is empty and every dependency lives in the
    # super-project build tree. TheRock injects a dependency provider into the
    # parent configure (via CMAKE_PROJECT_TOP_LEVEL_INCLUDES), but that provider
    # errors on any find_package() for a package it knows about yet that was not
    # declared as a dependency -- which includes rocdecode itself -- so it cannot
    # be forwarded to the test configures. Instead forward the toolchain (for the
    # HIP-aware compiler and flags) and turn the provider's package map
    # (THEROCK_PACKAGE_DIR_<pkg>) into an ordinary CMAKE_PREFIX_PATH so the nested
    # configures find HIP and friends by normal config search. These variables are
    # undefined in a standalone build, leaving the prefix at just the stage dir.
    set(ROCDECODE_TEST_PREFIX_PATH "${ROCDECODE_STAGE_DIR}")
    foreach(_therock_pkg IN LISTS THEROCK_PROVIDED_PACKAGES)
      if(DEFINED THEROCK_PACKAGE_DIR_${_therock_pkg})
        list(APPEND ROCDECODE_TEST_PREFIX_PATH "${THEROCK_PACKAGE_DIR_${_therock_pkg}}")
      endif()
    endforeach()
    # ExternalProject_Add splits CMAKE_ARGS on ';', so pass the multi-entry prefix
    # through a custom LIST_SEPARATOR that the sub-build restores to ';'.
    string(REPLACE ";" "|" ROCDECODE_TEST_PREFIX_PATH_ALT "${ROCDECODE_TEST_PREFIX_PATH}")

    # Forward the toolchain only when the top-level build set one, and as an
    # absolute path: a relative CMAKE_TOOLCHAIN_FILE is resolved against the
    # top-level build dir, but each ExternalProject configures in its own build
    # dir where that relative path would not resolve. Empty expands to no argument.
    set(ROCDECODE_TEST_TOOLCHAIN_ARG "")
    if(CMAKE_TOOLCHAIN_FILE)
      get_filename_component(ROCDECODE_TEST_TOOLCHAIN_FILE
        "${CMAKE_TOOLCHAIN_FILE}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
      set(ROCDECODE_TEST_TOOLCHAIN_ARG
        "-DCMAKE_TOOLCHAIN_FILE=${ROCDECODE_TEST_TOOLCHAIN_FILE}")
    endif()

    # RPATH for the installed test binaries. They install under
    # share/<project>/bin while librocdecode, HIP and the bundled sysdeps install
    # to the lib dir -- so at runtime they must load the installed librocdecode
    # (whose own RPATH resolves its sysdeps), not the build-tree stage copy the
    # nested configure links against. Derive the $ORIGIN-relative hop from the bin
    # dir to the lib dir so the RPATH tracks either path if it changes instead of
    # hard-coding '../../..'. Use GNUInstallDirs' absolute CMAKE_INSTALL_FULL_*
    # forms (not prefix + CMAKE_INSTALL_*, which is wrong if a *DIR is overridden
    # with an absolute path) so file(RELATIVE_PATH) gets two real absolute paths.
    # This keeps the tree relocatable as a whole -- the same $ORIGIN scheme
    # librocdecode itself uses; relocating an individual binary out of the tree is
    # unsupported, as for any $ORIGIN-relative ROCm binary. BUILD_WITH_INSTALL_RPATH
    # bakes it into the built binary, which the macro copies verbatim
    # (install(PROGRAMS) does no RPATH rewriting). '|' is the LIST_SEPARATOR
    # restored to ';' in the sub-build.
    file(RELATIVE_PATH ROCDECODE_TEST_BIN_TO_LIB
      "${CMAKE_INSTALL_FULL_DATADIR}/${PROJECT_NAME}/bin"
      "${CMAKE_INSTALL_FULL_LIBDIR}")
    set(ROCDECODE_TEST_INSTALL_RPATH
      "$ORIGIN/${ROCDECODE_TEST_BIN_TO_LIB}|$ORIGIN/${ROCDECODE_TEST_BIN_TO_LIB}/rocm_sysdeps/lib")

    # Helper macro to add one ExternalProject test and register its install.
    macro(rocdecode_add_test_ext TEST_EXE TEST_SOURCE_DIR)
      ExternalProject_Add(test_${TEST_EXE}
        SOURCE_DIR ${TEST_SOURCE_DIR}
        LIST_SEPARATOR "|"
        CMAKE_ARGS -DROCM_PATH=${ROCM_PATH}
                   ${ROCDECODE_TEST_TOOLCHAIN_ARG}
                   "-DCMAKE_PREFIX_PATH=${ROCDECODE_TEST_PREFIX_PATH_ALT}"
                   -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
                   -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                   -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
                   "-DCMAKE_INSTALL_RPATH=${ROCDECODE_TEST_INSTALL_RPATH}"
        BUILD_ALWAYS ON
        INSTALL_COMMAND ""
        DEPENDS stage_${PROJECT_NAME}
      )
      ExternalProject_Get_Property(test_${TEST_EXE} BINARY_DIR)
      install(PROGRAMS ${BINARY_DIR}/${TEST_EXE} DESTINATION ${ROCDECODE_TEST_BIN_DIR} OPTIONAL)
    endmacro()

    # Samples that do NOT require FFmpeg
    rocdecode_add_test_ext(videodecoderaw    ${CMAKE_CURRENT_SOURCE_DIR}/samples/videoDecodeRaw)
    rocdecode_add_test_ext(rocdecdecode      ${CMAKE_CURRENT_SOURCE_DIR}/samples/rocdecDecode)
    rocdecode_add_test_ext(videodecodecaps   ${CMAKE_CURRENT_SOURCE_DIR}/samples/videoDecodeCaps)

    # Extended tests (require FFmpeg)
    if(FFMPEG_FOUND AND ENABLE_EXTENDED_TESTS)
      rocdecode_add_test_ext(videodecode      ${CMAKE_CURRENT_SOURCE_DIR}/samples/videoDecode)
      rocdecode_add_test_ext(videodecodeperf  ${CMAKE_CURRENT_SOURCE_DIR}/samples/videoDecodePerf)
      rocdecode_add_test_ext(videodecodebatch ${CMAKE_CURRENT_SOURCE_DIR}/samples/videoDecodeBatch)
      rocdecode_add_test_ext(videodecodergb   ${CMAKE_CURRENT_SOURCE_DIR}/samples/videoDecodeRGB)
      rocdecode_add_test_ext(videodecodemem   ${CMAKE_CURRENT_SOURCE_DIR}/samples/videoDecodeMem)
      rocdecode_add_test_ext(videodecodeasync ${CMAKE_CURRENT_SOURCE_DIR}/samples/videoDecodeAsync)
    endif()
  elseif(BUILD_TESTS)
    # Reached only when BUILD_TESTS=ON and WIN32, which the branch above excludes.
    message(WARNING "BUILD_TESTS=ON is ignored on Windows: no test binaries will be built "
                    "or installed to ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/bin. "
                    "Build the samples from ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/samples "
                    "after installing instead -- see the install guide.")
  endif()

  # make test with CTest
  set(BUILD_FROM_SOURCE ON)
  enable_testing()
  include(CTest)
  add_subdirectory(test)

else()
  message("-- ${Red}AMD ROCm ${PROJECT_NAME} -- unmet dependencies${ColourReset}")
  if(NOT HIP_FOUND)
    message(FATAL_ERROR "-- ERROR!: HIP Not Found!")
  endif()
  if(NOT Libva_FOUND)
    message(FATAL_ERROR "-- ERROR!: libva Not Found!")
  endif()
  if(NOT WIN32 AND NOT Libdrm_amdgpu_FOUND)
    message(FATAL_ERROR "-- ERROR!: libdrm_amdgpu Not Found!")
  endif()
  if(NOT WIN32 AND NOT Threads_FOUND)
    message(FATAL_ERROR "-- ERROR!: Threads Not Found!")
  endif()
endif()
