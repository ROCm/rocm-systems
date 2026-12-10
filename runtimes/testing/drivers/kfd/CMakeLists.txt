# SPDX-License-Identifier: MIT

enable_language(C)
get_filename_component(
    _uapi_root
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../api-headers/include"
    ABSOLUTE
)
set(_uapi_inputs
    "${_uapi_root}/uapi/linux/kfd_ioctl.h"
    "${_uapi_root}/uapi/linux/drm/drm.h"
    "${_uapi_root}/uapi/linux/drm/drm_mode.h"
)
add_library(kfd_test_uapi INTERFACE)
target_include_directories(kfd_test_uapi SYSTEM INTERFACE "${_uapi_root}")
add_executable(kfd-version-contract version_contract.c)
target_link_libraries(kfd-version-contract PRIVATE kfd_test_uapi)
runtime_test_native(kfd-version-contract kfd ${_uapi_inputs})
runtime_test_register_suite(kfd kfd kfd-version-contract kfd.version-contract FALSE)
