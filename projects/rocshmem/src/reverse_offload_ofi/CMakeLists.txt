# libfabric is loaded at runtime via dlopen; no compile-time link required.
# If LIBFABRIC_DIR is set we still pull in the include path so that the system
# headers can be used for verification builds, but it is not mandatory.
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(LIBFABRIC QUIET libfabric)
endif()

target_sources(${PROJECT_NAME} PRIVATE
    ofi_transport.cpp
    ofi_wrapper.cpp
    ro_ofi_team.cpp
    context_ro_ofi_device.cpp
    context_ro_ofi_host.cpp
    backend_ro_ofi.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../reverse_offload/queue.cpp
    # Needed for build_queue_element and device queue helpers
    ${CMAKE_CURRENT_SOURCE_DIR}/../reverse_offload/context_ro_device.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${LIBFABRIC_INCLUDE_DIRS}   # optional; empty when libfabric headers absent
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# dl is required for dlopen/dlsym in ofi_wrapper.cpp
target_link_libraries(${PROJECT_NAME} PRIVATE dl)
