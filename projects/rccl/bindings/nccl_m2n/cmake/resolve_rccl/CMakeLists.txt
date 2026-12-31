# Resolve an installed RCCL through its CMake package, for a build that was not handed an
# M2N_RCCL_HOME. RFC0019 asks a binding to find its component with find_package() rather than
# relative paths into the native project, so this is the discovery path for
# `pip install ./projects/rccl/bindings/nccl_m2n` against an installed ROCm.
#
# Configure it and read the install prefix out of the file it writes:
#
#   cmake -S cmake/resolve_rccl -B <builddir> -DOUT=<file> \
#       -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)"
#
# A project rather than a `cmake -P` script because rccl-config.cmake pulls in hip, whose config
# calls add_library(), which script mode forbids. CXX is enabled for the same reason: hip's config
# goes through FindThreads, which needs a compiler.
#
# Against a ROCm SDK this needs rocm[devel] and rocm[libraries] both installed: devel carries the
# headers and the CMake package, and its lib/librccl.so.1 is a symlink into the libraries wheel,
# so with devel alone the imported target points at a file that is not there.

cmake_minimum_required(VERSION 3.20)
project(resolve_rccl LANGUAGES CXX)

if(NOT DEFINED OUT)
  message(FATAL_ERROR "Set -DOUT=<file> to the file the resolved install prefix is written to.")
endif()

find_package(rccl CONFIG REQUIRED)

# rccl-config.cmake sits in <prefix>/lib/cmake/rccl, so the install prefix is three levels up.
get_filename_component(RCCL_HOME "${rccl_DIR}/../../.." ABSOLUTE)

# Makefile.rocm takes headers from <prefix>/include and links <prefix>/lib/librccl.so. The device
# API headers are what older RCCL packages lack, and nccl_m2n does not build without them.
foreach(required include/nccl.h include/nccl_device.h lib/librccl.so)
  if(NOT EXISTS "${RCCL_HOME}/${required}")
    message(FATAL_ERROR
      "RCCL at ${RCCL_HOME} has no ${required}. nccl_m2n needs the device API headers and a "
      "librccl to link; a ROCm from before the device API shipped shows up exactly like this.")
  endif()
endforeach()

message(STATUS "RCCL for nccl_m2n: ${RCCL_HOME}")
file(WRITE "${OUT}" "${RCCL_HOME}")
