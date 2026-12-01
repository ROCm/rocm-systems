################################################################################
##
## The University of Illinois/NCSA
## Open Source License (NCSA)
##
## Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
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

cmake_minimum_required ( VERSION 3.7 )

# Import target 'clang' and 'llvm-objcopy'
find_package(Clang REQUIRED HINTS ${CMAKE_PREFIX_PATH}/llvm PATHS /opt/rocm/llvm )
find_package(LLVM REQUIRED HINTS ${CMAKE_PREFIX_PATH}/llvm PATHS /opt/rocm/llvm )

include(amd_gfx_target_probe)

# gfx1250 is built twice from the same source.  The default build takes no
# -defsym and so drops the trap-during-VOP3PX instruction fixup; it serves
# revision 1 and later.  The _rev0 build opts the fixup back in with
# HAVE_VOP3PX_FIXUP=1.  GpuAgent::AssembleShader picks between them using the
# ASIC revision reported by KFD.  The opt-in direction is deliberate: a target
# added here without a matching ASM_DEFSYM entry gets the handler without the
# rewind, which is correct everywhere except revision 0.
set (TARGET_DEVS "gfx900;gfx942;gfx950;gfx1010;gfx1030;gfx1100;gfx1200;gfx1250;gfx1250;gfx1310")
set (POSTFIX "9;942;950;1010;10;11;12;1250;1250_rev0;13")
set (SOURCE_SUFFIX ";;;;;;_gfx12;_gfx12;_gfx12;_gfx13")
set (ASM_DEFSYM ";;;;;;;;HAVE_VOP3PX_FIXUP=1;")

# The four lists above are indexed in parallel, so a miscounted separator in
# any one of them silently pairs a value with the wrong target rather than
# failing.  Keep them the same length.
list (LENGTH TARGET_DEVS    _n_devs)
list (LENGTH POSTFIX        _n_postfix)
list (LENGTH SOURCE_SUFFIX  _n_suffix)
list (LENGTH ASM_DEFSYM     _n_defsym)
if (NOT _n_postfix EQUAL _n_devs OR
    NOT _n_suffix  EQUAL _n_devs OR
    NOT _n_defsym  EQUAL _n_devs)
  message (FATAL_ERROR
    "Trap handler target lists must be the same length: "
    "TARGET_DEVS=${_n_devs} POSTFIX=${_n_postfix} "
    "SOURCE_SUFFIX=${_n_suffix} ASM_DEFSYM=${_n_defsym}")
endif()

# A target this clang does not know cannot be assembled, so drop it rather than
# failing the build.  The blob it would have produced is still declared by the
# generated header, and AssembleShader rejects it at run time.
amd_get_clang_path(CLANG_EXECUTABLE)
# Probe the distinct targets only - gfx1250 is listed twice - and leave
# TARGET_DEVS itself alone, since it is indexed in parallel with the lists above.
set (PROBE_DEVS ${TARGET_DEVS})
list (REMOVE_DUPLICATES PROBE_DEVS)
amd_filter_gfx_targets("${CLANG_EXECUTABLE}" assembler "${PROBE_DEVS}"
                       SUPPORTED_DEVS UNSUPPORTED_DEVS)

if(${CMAKE_VERBOSE_MAKEFILE})
  get_property(clang_path TARGET clang PROPERTY LOCATION)
  get_property(objcopy_path TARGET llvm-objcopy PROPERTY LOCATION)
  message("Using clang from: ${clang_path}")
  message("Using llvm-objcopy from: ${objcopy_path}")
  message("Trap handlers assembled for: ${SUPPORTED_DEVS}")
endif()

##==========================================
##  Add custom command to generate a kernel code object file
##==========================================
function(gen_kernel_bc TARGET_ID INPUT_FILE OUTPUT_FILE DEFSYM)

  set(CODE_OBJECT "${OUTPUT_FILE}.hsaco")

  ## Assembler symbol overrides, e.g. HAVE_VOP3PX_FIXUP=1.  The source provides
  ## a default for every such symbol under .ifndef, so an empty DEFSYM yields
  ## the handler with every optional fixup left out.
  set(DEFSYM_ARG "")
  if(NOT "${DEFSYM}" STREQUAL "")
    set(DEFSYM_ARG "-Wa,-defsym,${DEFSYM}")
  endif()

  separate_arguments(CLANG_ARG_LIST UNIX_COMMAND
  "-x assembler -target amdgcn-amd-amdhsa -mcpu=${TARGET_ID} ${DEFSYM_ARG} -o ${CODE_OBJECT} ${INPUT_FILE}")

  ## Add custom command to produce a code object file.
  add_custom_command(OUTPUT ${CODE_OBJECT} COMMAND clang ${CLANG_ARG_LIST}
    DEPENDS ${INPUT_FILE} clang
    COMMENT "BUILDING bitcode for ${OUTPUT_FILE}..."
    VERBATIM)

  separate_arguments(OBJCOPY_ARG_LIST UNIX_COMMAND "--dump-section=.text=${OUTPUT_FILE} ${CODE_OBJECT}")

  ## Extract .text segment
  add_custom_command(OUTPUT ${OUTPUT_FILE}
                     COMMAND llvm-objcopy ${OBJCOPY_ARG_LIST}
                     DEPENDS ${CODE_OBJECT} llvm-objcopy
                     COMMENT "Extracting binary for ${OUTPUT_FILE}..."
                     VERBATIM)

  if(${CMAKE_VERBOSE_MAKEFILE})
    message("     Trap Handler Source: " ${INPUT_FILE})
    message("     Trap Handler Binary: " ${OUTPUT_FILE})
  endif()

endfunction(gen_kernel_bc)

##==========================================
## Find device code object name and forward to custom command
##==========================================
function(build_kernel TRAP_HANDLER_NAME TARGET_ID POSTFIX SOURCE_SUFFIX DEFSYM)

  ## generate trap handler object code files
  set (CODE_OBJECT_FILE "${TRAP_HANDLER_NAME}_${POSTFIX}")
  set (TRAP_FILE "${CMAKE_CURRENT_SOURCE_DIR}/trap_handler${SOURCE_SUFFIX}.s")
  gen_kernel_bc(${TARGET_ID} ${TRAP_FILE} ${CODE_OBJECT_FILE} "${DEFSYM}")

  ## Build a list of code object file names
  ## These will be target dependencies.
  set (HSACO_TARG_LIST ${HSACO_TARG_LIST} "${CODE_OBJECT_FILE}" PARENT_SCOPE)

endfunction(build_kernel)

##==========================================
## Build the kernel for a list of devices
##==========================================
function(build_kernel_for_devices TRAP_HANDLER_NAME)

  set(HSACO_TARG_LIST "")
  set(ABSENT_BLOB_LIST "")

  list(LENGTH TARGET_DEVS dev_count)
  math(EXPR dev_count "${dev_count} - 1")

  ## First pass: decide, per entry, whether this toolchain can produce the blob.
  ## Two ways it cannot: clang does not know the target at all, or it knows it
  ## but cannot assemble this revision of the handler source for it.
  set(CAN_BUILD_LIST "")
  set(BROKEN_DEVS "")
  foreach(ind RANGE ${dev_count})
    list(GET TARGET_DEVS ${ind} dev)
    list(GET SOURCE_SUFFIX ${ind} suffix)
    list(GET ASM_DEFSYM ${ind} defsym)

    set(can_build TRUE)
    if(NOT dev IN_LIST SUPPORTED_DEVS)
      set(can_build FALSE)
    else()
      set(defsym_arg "")
      if(NOT "${defsym}" STREQUAL "")
        set(defsym_arg "-Wa,-defsym,${defsym}")
      endif()
      amd_can_build_gfx_source("${CLANG_EXECUTABLE}" assembler ${dev}
                               "${CMAKE_CURRENT_SOURCE_DIR}/trap_handler${suffix}.s"
                               can_build ${defsym_arg})
    endif()

    list(APPEND CAN_BUILD_LIST ${can_build})
    if(NOT can_build)
      list(APPEND BROKEN_DEVS ${dev})
    endif()
  endforeach(ind)

  ## A target listed more than once is one target built several ways, and
  ## AssembleShader selects between those blobs by ASIC revision.  Dropping one
  ## of them leaves the selector a valid pointer to the wrong blob, which binds
  ## a handler built for a different revision instead of failing.  So the
  ## variants of a target stand or fall together.
  if(BROKEN_DEVS)
    list(REMOVE_DUPLICATES BROKEN_DEVS)
  endif()

  ## Second pass: emit the blobs that survived, name the rest.
  foreach(ind RANGE ${dev_count})
    list(GET TARGET_DEVS ${ind} dev)
    list(GET POSTFIX ${ind} post)
    list(GET SOURCE_SUFFIX ${ind} suffix)
    list(GET ASM_DEFSYM ${ind} defsym)
    list(GET CAN_BUILD_LIST ${ind} can_build)

    if(dev IN_LIST BROKEN_DEVS)
      set(can_build FALSE)
    endif()

    if(NOT can_build)
      ## Still name the blob for the generated header, so that the shader table
      ## in amd_gpu_agent.cpp compiles against a toolchain missing this target.
      list(APPEND ABSENT_BLOB_LIST "${TRAP_HANDLER_NAME}_${post}")
      continue()
    endif()

    if(${CMAKE_VERBOSE_MAKEFILE})
      message("\n  Generating: ${dev} ...")
    endif()
    build_kernel(${TRAP_HANDLER_NAME} ${dev} ${post} "${suffix}" "${defsym}")
  endforeach(ind)

  if(NOT HSACO_TARG_LIST)
    ## No trap handler for any target is a broken toolchain, not a target gap.
    message(FATAL_ERROR
      "No trap handler could be built for any of: ${TARGET_DEVS}.\n"
      "Check the compiler and the device libraries it resolves.")
  endif()

  if(ABSENT_BLOB_LIST)
    message(STATUS "Trap handler blobs this toolchain cannot build: ${ABSENT_BLOB_LIST}")
  endif()

  set(HSACO_TARG_LIST ${HSACO_TARG_LIST} PARENT_SCOPE)
  set(ABSENT_BLOB_LIST ${ABSENT_BLOB_LIST} PARENT_SCOPE)

endfunction(build_kernel_for_devices)

##==========================================
## Create Trap Handler Object Code blobs file
##==========================================
function(generate_bytecodeStrm HeaderFILE)

  separate_arguments(ARG_LIST UNIX_COMMAND "${CMAKE_CURRENT_BINARY_DIR}/${HeaderFILE}.h")
  set(ARG_LIST ${ARG_LIST} ${HSACO_TARG_LIST})

  ## Blobs this toolchain could not assemble are declared, not emitted.
  if(ABSENT_BLOB_LIST)
    set(ARG_LIST ${ARG_LIST} "--absent" ${ABSENT_BLOB_LIST})
  endif()

  ## Add a custom command that generates amd_trap_handler_v2.h
  ## This depends on all the generated code object files and the Python generator script.

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_custom_command(
    OUTPUT ${HeaderFILE}.h
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/create_trap_handler_header.py ${ARG_LIST}
    COMMENT "Collating trap handlers..."
    DEPENDS ${HSACO_TARG_LIST} ${CMAKE_CURRENT_SOURCE_DIR}/create_trap_handler_header.py)


  ## Export a target that builds (and depends on) amd_trap_handler_v2.h
  add_custom_target( ${HeaderFILE} DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${HeaderFILE}.h )

endfunction(generate_bytecodeStrm)

##==========================================
## Main function calls
##==========================================

build_kernel_for_devices("kCodeTrapHandlerV2")
generate_bytecodeStrm("amd_trap_handler_v2")
