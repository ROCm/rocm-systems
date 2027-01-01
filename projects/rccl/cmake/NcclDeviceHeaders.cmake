# cmake/NcclDeviceHeaders.cmake
#
# rccl_stage_nccl_device_headers, used by src/CMakeLists.txt. Kept separate so that a test can build it.

# rccl_stage_nccl_device_headers(<out_var> <from_include_dir> <to_include_dir> <file>...)
# Copies <from_include_dir>/nccl_device.h and <from_include_dir>/nccl_device/ into <to_include_dir> and sets <out_var>
# to the copy rule's OUTPUT. <file>... are the files the copy depends on. Those under nccl_device/ have their copies
# declared as BYPRODUCTS: the rccl target and the device-linker fat objects include the copies, and Ninja only waits
# for, and re-checks after the copy, a file that some rule declares. Undeclared, an edited header rebuilds the
# objects that include it one build late.
function(rccl_stage_nccl_device_headers OUT_VAR FROM TO)
  set(_byproducts "")
  foreach(_file IN LISTS ARGN)
    file(RELATIVE_PATH _rel "${FROM}" "${_file}")
    if(_rel MATCHES "^nccl_device/")
      list(APPEND _byproducts "${TO}/${_rel}")
    endif()
  endforeach()
  # copy_directory_if_different was added in CMake 3.26.
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.26")
    set(_output "${TO}/nccl_device.h")
    add_custom_command(
      OUTPUT ${_output}
      BYPRODUCTS ${_byproducts}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${TO}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${FROM}/nccl_device.h" "${TO}/"
      COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${FROM}/nccl_device" "${TO}/nccl_device"
      DEPENDS ${ARGN}
      VERBATIM
    )
  else()
    # On older CMake, copy_directory is unconditional and can retrigger rebuilds.
    # Use a touched stamp to keep OUTPUT >= DEPENDS after successful staging; nccl_device.h's copy is then a
    # BYPRODUCT too.
    set(_output "${TO}/.nccl_device_headers.stamp")
    add_custom_command(
      OUTPUT ${_output}
      BYPRODUCTS "${TO}/nccl_device.h" ${_byproducts}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${TO}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${FROM}/nccl_device.h" "${TO}/"
      COMMAND ${CMAKE_COMMAND} -E copy_directory "${FROM}/nccl_device" "${TO}/nccl_device"
      COMMAND ${CMAKE_COMMAND} -E touch "${_output}"
      DEPENDS ${ARGN}
      COMMENT "Staging nccl_device headers into include/"
      VERBATIM
    )
  endif()
  set(${OUT_VAR} ${_output} PARENT_SCOPE)
endfunction()
