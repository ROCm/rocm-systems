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

# Build tree: like the install tree, the library is only in lib/rocprofiler-systems, where
# rocprof-sys-instrument looks for it and adds that folder to the RUNPATH of the binaries
# it rewrites.
set(_rt_dir ${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/${PROJECT_NAME})
file(MAKE_DIRECTORY ${_rt_dir})
add_custom_target(
    rocprofiler-systems-dyninstAPI_RT-link
    ALL
    COMMAND
        ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE:dyninstAPI_RT>
        ${_rt_dir}/libdyninstAPI_RT.so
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

# Nothing is linked in lib/: like the other third-party libraries, libdyninstAPI_RT only
# lives in lib/rocprofiler-systems. Rewritten binaries record the bare name
# libdyninstAPI_RT.so, and rocprof-sys-instrument adds that folder to their RUNPATH so it
# is found. Do not add links with other names to lib/ without installing their SONAME link
# too: ldconfig would create it and no package would own it (ROCm/omnitrace#355).
