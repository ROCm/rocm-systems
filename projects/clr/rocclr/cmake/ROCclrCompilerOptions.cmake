# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

include_guard()

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  if (CMAKE_VERSION VERSION_LESS "3.20")
    # This code is neccessary to avoid this command line warning:
    # "Overriding /GR with /GR- cl: command line warning D9025"
    #
    # /GR is implied by MSVC anyway. So getting rid of it doesn't matter.
    string(REPLACE "/GR" "" CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS})
  endif()
else()
  # Emit one section per function/global so a consumer linking with --gc-sections can
  # discard whatever it doesn't reference, instead of pulling in a whole .o for one
  # needed symbol. No behavior change; only has an effect when combined with
  # --gc-sections at the final link.
  target_compile_options(rocclr PRIVATE -ffunction-sections -fdata-sections)
endif()
