# cmake/DeviceLinkerFatObject.cmake
#
# dl_add_fat_object, included by DeviceLinker.cmake. Kept separate so that a test can configure it with
# stand-ins for the DL_* variables and dl_fat_object_flags.

# Depfiles hold absolute paths, so CMP0116 NEW is safe; set here to silence its dev warning.
if(POLICY CMP0116)
  cmake_policy(SET CMP0116 NEW)
endif()

# dl_add_fat_object(<name> <source> [SUPPRESS_WARNINGS]
#                   [GPU_TARGETS ...] [DEFINES ...] [EXTRA_FLAGS ...]
#                   [EXTRA_DEPENDS ...])
# Builds ${DEVICE_BUILD_DIR}/<name>.o and appends it to DEVICE_LINKER_OBJECTS.
# GPU_TARGETS (bare names, e.g. gfx942) limits the object to those of the
# build's targets; if none of them are being built, the object is skipped.
# On CMake >= 3.20 a compiler depfile tracks the headers the object includes. clang writes it from the host pass
# only, so a header included only under __HIP_DEVICE_COMPILE__ or an arch macro (__gfx1250__) is not tracked.
function(dl_add_fat_object NAME SRC)
  cmake_parse_arguments(FO "SUPPRESS_WARNINGS" ""
    "GPU_TARGETS;DEFINES;EXTRA_FLAGS;EXTRA_DEPENDS" ${ARGN})
  if(FO_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "dl_add_fat_object(${NAME}): unknown arguments: ${FO_UNPARSED_ARGUMENTS}")
  endif()
  set(_arch_flags ${DL_OFFLOAD_ARCH_FLAGS})
  if(FO_GPU_TARGETS)
    set(_arch_flags "")
    foreach(_gpu ${DL_GPU_TARGETS})
      if(_gpu IN_LIST FO_GPU_TARGETS)
        list(APPEND _arch_flags "--offload-arch=${DL_TARGET_ID_${_gpu}}")
      endif()
    endforeach()
    if(NOT _arch_flags)
      message(STATUS "Device Linker: skipping ${NAME}, none of ${FO_GPU_TARGETS} in GPU_TARGETS")
      return()
    endif()
  endif()
  set(_obj "${DEVICE_BUILD_DIR}/${NAME}.o")
  list(TRANSFORM FO_DEFINES PREPEND "-D")
  dl_fat_object_flags(_common DEFINES ${FO_DEFINES})
  set(_flags "")
  set(_depfile "")
  if(FO_SUPPRESS_WARNINGS)
    list(APPEND _flags -w)
  endif()
  # Below CMake 3.20 (no custom-command DEPFILE for Makefiles), touch <source> or delete the object after a
  # header edit.
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.20")
    list(APPEND _flags -MD -MF "${DEVICE_BUILD_DIR}/${NAME}.d")
    set(_depfile DEPFILE "${DEVICE_BUILD_DIR}/${NAME}.d")
  endif()
  add_custom_command(
    OUTPUT  ${_obj}
    COMMAND ${DL_CLANG}
      -x hip ${_arch_flags}
      ${_common}
      ${_flags}
      ${FO_EXTRA_FLAGS}
      -c -o ${_obj}
      ${SRC}
    DEPENDS ${SRC} ${FO_EXTRA_DEPENDS}
    ${_depfile}
    COMMENT "DL compile: ${NAME}"
    VERBATIM
  )
  set(DEVICE_LINKER_OBJECTS ${DEVICE_LINKER_OBJECTS} ${_obj} PARENT_SCOPE)
endfunction()
