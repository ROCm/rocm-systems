# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ======================================================================================
# DyninstRuntime.cmake
#
# Build and install Dyninst's runtime library (libdyninstAPI_RT)
# ======================================================================================

# Nothing links libdyninstAPI_RT, so it is not part of "all"; build it explicitly.
# Needs the bundled Dyninst (ROCPROFSYS_BUILD_DYNINST=ON).

include_guard(GLOBAL)

if(NOT TARGET dyninstAPI_RT)
    return()
endif()

# Build tree: rocprof-sys-instrument searches lib/rocprofiler-systems, rewritten
# binaries need lib
set(_rt_dir ${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
file(MAKE_DIRECTORY ${_rt_dir}/${PROJECT_NAME})
add_custom_target(
    rocprofiler-systems-dyninstAPI_RT-link
    ALL
    COMMAND
        ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE:dyninstAPI_RT>
        ${_rt_dir}/libdyninstAPI_RT.so
    COMMAND
        ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE:dyninstAPI_RT>
        ${_rt_dir}/${PROJECT_NAME}/libdyninstAPI_RT.so
    DEPENDS dyninstAPI_RT
    COMMENT "Linking dyninstAPI_RT into the build tree"
)

# Keep it in lib/rocprofiler-systems because the pip wheel only keeps that tree;
# COMPONENT dyninst is the same as for the other Dyninst libraries (Packages.cmake).
install(
    TARGETS dyninstAPI_RT
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/${PROJECT_NAME}
    COMPONENT dyninst
)

# Rewritten binaries record the name libdyninstAPI_RT.so, so link it in lib (running
# them fails with exit 127 otherwise). Only this name is safe with ldconfig; any other
# link needs its SONAME link installed too (ROCm/omnitrace#355).
install(
    CODE
        "
    set(_libdir \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}\")
    file(CREATE_LINK
        \"${PROJECT_NAME}/$<TARGET_SONAME_FILE_NAME:dyninstAPI_RT>\"
        \"\${_libdir}/libdyninstAPI_RT.so\" SYMBOLIC)
    "
    COMPONENT dyninst
)
