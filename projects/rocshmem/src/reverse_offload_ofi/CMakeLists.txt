# Find libfabric (PKG_CONFIG_PATH already extended by top-level CMakeLists
# when LIBFABRIC_DIR is set)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBFABRIC REQUIRED libfabric)

target_sources(${PROJECT_NAME} PRIVATE
    ofi_transport.cpp
    ro_ofi_team.cpp
    context_ro_ofi_device.cpp
    context_ro_ofi_host.cpp
    backend_ro_ofi.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../reverse_offload/queue.cpp
    # Needed for build_queue_element and device queue helpers
    ${CMAKE_CURRENT_SOURCE_DIR}/../reverse_offload/context_ro_device.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${LIBFABRIC_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(${PROJECT_NAME} PRIVATE ${LIBFABRIC_LINK_LIBRARIES})
