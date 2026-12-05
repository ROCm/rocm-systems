################################################################################
##
## The University of Illinois/NCSA
## Open Source License (NCSA)
##
## Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
##
## Developed by:
##
##                 AMD Research and AMD HSA Software Development
##
##                 Advanced Micro Devices, Inc.
##
##                 www.amd.com
##
## Permission is hereby granted, free of charge, to any person obtaining a copy
## of this software and associated documentation files (the "Software"), to
## deal with the Software without restriction, including without limitation
## the rights to use, copy, modify, merge, publish, distribute, sublicense,
## and/or sell copies of the Software, and to permit persons to whom the
## Software is furnished to do so, subject to the following conditions:
##
##  - Redistributions of source code must retain the above copyright notice,
##    this list of conditions and the following disclaimers.
##  - Redistributions in binary form must reproduce the above copyright
##    notice, this list of conditions and the following disclaimers in
##    the documentation and/or other materials provided with the distribution.
##  - Neither the names of Advanced Micro Devices, Inc,
##    nor the names of its contributors may be used to endorse or promote
##    products derived from this Software without specific prior written
##    permission.
##
## THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
## IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
## FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
## THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
## OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
## ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
## DEALINGS WITH THE SOFTWARE.
##
################################################################################
##
## Configure-time probe for GPU targets the selected toolchain can build.
##
## The shader target lists are written against the newest ISA the runtime
## supports, while the clang and device-libs used to build it may be older or
## newer.  Naming a target the toolchain does not know is a hard build failure,
## so probe each target once and let the caller drop the ones that fail.
##
## Two stages, because the two failures mean different things:
##
##   amd_filter_gfx_targets    does this clang know the target at all?
##   amd_can_build_gfx_source  can it build this shader source for that target?
##
## The first failing is routine - an older toolchain predates an ISA, which is
## the case this module exists for, and it reports at STATUS.  The second
## failing means the shader source and the toolchain disagree about the same
## ISA, which is a mismatch someone should see, so it reports at WARNING.
##
################################################################################

##==========================================
## _amd_gfx_language_flag(<language> <out_var>)
##
## The -x flag that selects <language>, or a fatal error for anything this
## module does not build.
##==========================================
function(_amd_gfx_language_flag LANGUAGE OUT_VAR)
  if(LANGUAGE STREQUAL "assembler")
    set(${OUT_VAR} "-x;assembler" PARENT_SCOPE)
  elseif(LANGUAGE STREQUAL "opencl")
    set(${OUT_VAR} "-x;cl" PARENT_SCOPE)
  else()
    message(FATAL_ERROR "amd_gfx_target_probe: unknown language '${LANGUAGE}'")
  endif()
endfunction(_amd_gfx_language_flag)

##==========================================
## _amd_gfx_toolchain_key(<clang> <extra> <out_var>)
##
## Short hash identifying the toolchain a cached probe answer came from, so a
## toolchain swap in an existing build directory re-probes rather than reusing
## the previous answer.  Two toolchains disagree about which targets exist,
## which is the whole reason for the probe.
##==========================================
function(_amd_gfx_toolchain_key CLANG_EXE EXTRA OUT_VAR)
  execute_process(COMMAND ${CLANG_EXE} --version
                  OUTPUT_VARIABLE CLANG_VERSION_OUTPUT
                  ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  string(MD5 KEY "${CLANG_EXE}:${CLANG_VERSION_OUTPUT}:${EXTRA}")
  string(SUBSTRING "${KEY}" 0 8 KEY)
  set(${OUT_VAR} ${KEY} PARENT_SCOPE)
endfunction(_amd_gfx_toolchain_key)

##==========================================
## _amd_gfx_device_lib_key(<clang> <language> <target> <source> <out_var>
##                         [<extra clang flag> ...])
##
## Short hash of the device-library bitcode clang links when it builds
## <source> for <target> with these flags, so a device-library update under an
## unchanged clang re-probes.  Assembler links no device library: empty key.
##==========================================
function(_amd_gfx_device_lib_key CLANG_EXE LANGUAGE TARGET_ID SOURCE OUT_VAR)
  set(${OUT_VAR} "" PARENT_SCOPE)
  if(LANGUAGE STREQUAL "assembler")
    return()
  endif()

  _amd_gfx_language_flag("${LANGUAGE}" LANGUAGE_FLAGS)
  ## "-###" is quoted because an unquoted # starts a CMake comment.  It prints
  ## the driver jobs, with every bitcode file resolved, and runs none of them.
  execute_process(
    COMMAND ${CLANG_EXE} "-###" ${LANGUAGE_FLAGS} -target amdgcn-amd-amdhsa
            -mcpu=${TARGET_ID} ${ARGN}
            -o "${CMAKE_CURRENT_BINARY_DIR}/amd_gfx_device_lib_probe.out" "${SOURCE}"
    OUTPUT_VARIABLE DRIVER_OUTPUT
    ERROR_VARIABLE DRIVER_OUTPUT)

  string(REGEX MATCHALL "\"[^\"]+\\.bc\"" BITCODE_FILES "${DRIVER_OUTPUT}")
  set(IDENTITY "")
  foreach(BITCODE_FILE IN LISTS BITCODE_FILES)
    ## -### quotes every argument and doubles every backslash.
    string(REPLACE "\"" "" BITCODE_FILE "${BITCODE_FILE}")
    string(REPLACE "\\\\" "/" BITCODE_FILE "${BITCODE_FILE}")
    if(EXISTS "${BITCODE_FILE}")
      file(MD5 "${BITCODE_FILE}" BITCODE_HASH)
      string(APPEND IDENTITY "${BITCODE_FILE}:${BITCODE_HASH};")
    endif()
  endforeach()

  string(MD5 KEY "${IDENTITY}")
  string(SUBSTRING "${KEY}" 0 8 KEY)
  set(${OUT_VAR} "_${KEY}" PARENT_SCOPE)
endfunction(_amd_gfx_device_lib_key)

##==========================================
## amd_filter_gfx_targets(<clang> <language> <targets> <out_supported>
##                        <out_unsupported> [<extra clang flag> ...])
##
## Stage one.  Compiles a trivial source for each target in <targets> with the
## flags the caller passes, and splits the list into the targets this clang
## knows and the ones it does not.  <language> is "assembler" or "opencl".
## Pass the same flags the real build uses: a target can fail for want of a
## device library just as easily as for want of ISA support, and only the real
## flags surface that.
##
## A target that survives this stage is still only known to exist.  Whether its
## shader source assembles is amd_can_build_gfx_source's question.
##==========================================
function(amd_filter_gfx_targets CLANG_EXE LANGUAGE TARGETS OUT_SUPPORTED OUT_UNSUPPORTED)

  set(EXTRA_FLAGS ${ARGN})
  _amd_gfx_language_flag("${LANGUAGE}" LANGUAGE_FLAGS)

  if(LANGUAGE STREQUAL "assembler")
    set(PROBE_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/amd_gfx_probe.s")
    file(WRITE "${PROBE_SOURCE}" "s_endpgm\n")
  else()
    set(PROBE_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/amd_gfx_probe.cl")
    file(WRITE "${PROBE_SOURCE}" "kernel void amd_gfx_probe(global int* out) { *out = 0; }\n")
  endif()

  _amd_gfx_toolchain_key("${CLANG_EXE}" "${LANGUAGE}:${EXTRA_FLAGS}" TOOLCHAIN_KEY)

  set(SUPPORTED "")
  set(UNSUPPORTED "")

  foreach(TARGET_ID IN LISTS TARGETS)
    _amd_gfx_device_lib_key("${CLANG_EXE}" "${LANGUAGE}" "${TARGET_ID}" "${PROBE_SOURCE}"
                            DEVICE_LIB_KEY ${EXTRA_FLAGS})
    string(MAKE_C_IDENTIFIER "AMD_GFX_PROBE_${TOOLCHAIN_KEY}${DEVICE_LIB_KEY}_${TARGET_ID}" CACHE_VAR)

    if(NOT DEFINED ${CACHE_VAR})
      execute_process(
        COMMAND ${CLANG_EXE} ${LANGUAGE_FLAGS} -target amdgcn-amd-amdhsa
                -mcpu=${TARGET_ID} ${EXTRA_FLAGS}
                -o "${PROBE_SOURCE}.${TARGET_ID}.out" "${PROBE_SOURCE}"
        RESULT_VARIABLE PROBE_RESULT
        OUTPUT_QUIET ERROR_QUIET)
      file(REMOVE "${PROBE_SOURCE}.${TARGET_ID}.out")
      if(PROBE_RESULT EQUAL 0)
        set(${CACHE_VAR} TRUE CACHE INTERNAL "${CLANG_EXE} builds ${LANGUAGE} for ${TARGET_ID}")
      else()
        set(${CACHE_VAR} FALSE CACHE INTERNAL "${CLANG_EXE} builds ${LANGUAGE} for ${TARGET_ID}")
      endif()
    endif()

    if(${CACHE_VAR})
      list(APPEND SUPPORTED ${TARGET_ID})
    else()
      list(APPEND UNSUPPORTED ${TARGET_ID})
    endif()
  endforeach()

  file(REMOVE "${PROBE_SOURCE}")

  if(NOT SUPPORTED)
    ## Every target failing is a broken toolchain, not a target gap: dropping
    ## them all would produce a runtime with no device code and no complaint.
    message(FATAL_ERROR
      "${CLANG_EXE} built none of the requested ${LANGUAGE} targets (${TARGETS}).\n"
      "Check the compiler and the device libraries it resolves.")
  endif()

  if(UNSUPPORTED)
    message(STATUS "This toolchain does not know ${LANGUAGE} target(s): ${UNSUPPORTED} - skipping")
  endif()

  set(${OUT_SUPPORTED} ${SUPPORTED} PARENT_SCOPE)
  set(${OUT_UNSUPPORTED} ${UNSUPPORTED} PARENT_SCOPE)

endfunction(amd_filter_gfx_targets)

##==========================================
## amd_can_build_gfx_source(<clang> <language> <target> <source> <out_var>
##                          [<extra clang flag> ...])
##
## Stage two.  Builds the real shader source the way the real build will, for
## one target, and sets <out_var> to TRUE or FALSE.  Knowing a target exists
## is not enough: a shader written for a newer assembler fails on an older one
## even though both accept the -mcpu name.
##
## Probe one (target, source, flags) tuple at a time rather than one per
## target, because the same target is built more than once from different
## sources and different -defsym values, and those can fail independently.
##
## A failure here is reported at WARNING, not STATUS.  Unlike an unknown
## target, it means this source and this toolchain disagree about an ISA both
## of them claim to support, and the resulting runtime silently loses that
## target's shader.
##==========================================
function(amd_can_build_gfx_source CLANG_EXE LANGUAGE TARGET_ID SOURCE OUT_VAR)

  set(EXTRA_FLAGS ${ARGN})
  _amd_gfx_language_flag("${LANGUAGE}" LANGUAGE_FLAGS)

  ## Key on the source path and its content as well, so editing a shader
  ## re-probes it instead of reusing the answer for the previous text.
  file(MD5 "${SOURCE}" SOURCE_HASH)
  ## The answer below is about this text, so an edit must rerun configure.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SOURCE}")
  _amd_gfx_toolchain_key("${CLANG_EXE}"
                         "${LANGUAGE}:${SOURCE}:${SOURCE_HASH}:${EXTRA_FLAGS}" PROBE_KEY)
  _amd_gfx_device_lib_key("${CLANG_EXE}" "${LANGUAGE}" "${TARGET_ID}" "${SOURCE}"
                          DEVICE_LIB_KEY ${EXTRA_FLAGS})
  string(MAKE_C_IDENTIFIER "AMD_GFX_SOURCE_PROBE_${PROBE_KEY}${DEVICE_LIB_KEY}_${TARGET_ID}" CACHE_VAR)

  if(NOT DEFINED ${CACHE_VAR})
    set(PROBE_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/amd_gfx_probe_${PROBE_KEY}_${TARGET_ID}.out")
    execute_process(
      COMMAND ${CLANG_EXE} ${LANGUAGE_FLAGS} -target amdgcn-amd-amdhsa
              -mcpu=${TARGET_ID} ${EXTRA_FLAGS} -o "${PROBE_OUTPUT}" "${SOURCE}"
      RESULT_VARIABLE PROBE_RESULT
      OUTPUT_QUIET ERROR_VARIABLE PROBE_ERROR)
    file(REMOVE "${PROBE_OUTPUT}")
    if(PROBE_RESULT EQUAL 0)
      set(${CACHE_VAR} TRUE CACHE INTERNAL "${CLANG_EXE} builds ${SOURCE} for ${TARGET_ID}")
    else()
      set(${CACHE_VAR} FALSE CACHE INTERNAL "${CLANG_EXE} builds ${SOURCE} for ${TARGET_ID}")
      get_filename_component(SOURCE_NAME "${SOURCE}" NAME)
      string(STRIP "${PROBE_ERROR}" PROBE_ERROR)
      message(WARNING
        "${CLANG_EXE} knows ${TARGET_ID} but cannot build ${SOURCE_NAME} for it, "
        "so ${TARGET_ID} will have no ${SOURCE_NAME} shader in this runtime.\n"
        "${PROBE_ERROR}")
    endif()
  endif()

  set(${OUT_VAR} ${${CACHE_VAR}} PARENT_SCOPE)

endfunction(amd_can_build_gfx_source)

##==========================================
## amd_get_clang_path(<out_var>)
##
## Path of the clang the imported 'clang' target refers to, for use by
## execute_process at configure time.
##==========================================
function(amd_get_clang_path OUT_VAR)
  get_property(CLANG_PATH TARGET clang PROPERTY LOCATION)
  if(NOT CLANG_PATH)
    message(FATAL_ERROR "amd_get_clang_path: the imported 'clang' target has no LOCATION")
  endif()
  set(${OUT_VAR} ${CLANG_PATH} PARENT_SCOPE)
endfunction(amd_get_clang_path)
