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

if(${CMAKE_VERBOSE_MAKEFILE})
  get_property(clang_path TARGET clang PROPERTY LOCATION)
  get_property(objcopy_path TARGET llvm-objcopy PROPERTY LOCATION)
  message("Using clang from: ${clang_path}")
  message("Using llvm-objcopy from: ${objcopy_path}")
  message("Trap handlers assembled for: ${TARGET_DEVS}")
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
  set(HSACO_MISSING_LIST "")

  list(LENGTH TARGET_DEVS dev_count)
  math(EXPR dev_count "${dev_count} - 1")
  foreach(ind RANGE ${dev_count})
    list(GET TARGET_DEVS ${ind} dev)
    list(GET POSTFIX ${ind} post)
    list(GET SOURCE_SUFFIX ${ind} suffix)
    list(GET ASM_DEFSYM ${ind} defsym)
    hsa_clang_supports_target(${dev} supported)
    if(NOT supported)
      list(APPEND HSACO_MISSING_LIST "${TRAP_HANDLER_NAME}_${post}")
      continue()
    endif()
    if(${CMAKE_VERBOSE_MAKEFILE})
      message("\n  Generating: ${dev} ...")
    endif()
    build_kernel(${TRAP_HANDLER_NAME} ${dev} ${post} "${suffix}" "${defsym}")
  endforeach(ind)

  set(HSACO_TARG_LIST ${HSACO_TARG_LIST} PARENT_SCOPE)
  set(HSACO_MISSING_LIST ${HSACO_MISSING_LIST} PARENT_SCOPE)

endfunction(build_kernel_for_devices)

##==========================================
## Create Trap Handler Object Code blobs file
##==========================================
function(generate_bytecodeStrm HeaderFILE)

  separate_arguments(ARG_LIST UNIX_COMMAND "${CMAKE_CURRENT_BINARY_DIR}/${HeaderFILE}.h")
  set(ARG_LIST ${ARG_LIST} ${HSACO_TARG_LIST})
  if(HSACO_MISSING_LIST)
    set(ARG_LIST ${ARG_LIST} --missing ${HSACO_MISSING_LIST})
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
# A clang that can assemble none of the targets is broken, not just older than ROCr.
if(NOT HSACO_TARG_LIST)
  get_property(clang_path TARGET clang PROPERTY LOCATION)
  message(FATAL_ERROR "${clang_path} cannot assemble any trap handler target: ${TARGET_DEVS}")
endif()
generate_bytecodeStrm("amd_trap_handler_v2")
