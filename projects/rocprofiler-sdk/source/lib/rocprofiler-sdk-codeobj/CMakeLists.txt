#
# Out-of-process code-object reader library
#

add_library(rocprofiler-sdk-codeobj-shared-library SHARED)
add_library(rocprofiler-sdk::rocprofiler-sdk-codeobj ALIAS
            rocprofiler-sdk-codeobj-shared-library)

target_sources(
    rocprofiler-sdk-codeobj-shared-library
    PRIVATE co_bytes.cpp discovery.cpp rcot.cpp registry.cpp target_memory.cpp xxh64.cpp)

target_include_directories(
    rocprofiler-sdk-codeobj-shared-library
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

target_link_libraries(
    rocprofiler-sdk-codeobj-shared-library
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags
            rocprofiler-sdk::rocprofiler-sdk-memcheck)

set_target_properties(
    rocprofiler-sdk-codeobj-shared-library
    PROPERTIES OUTPUT_NAME rocprofiler-sdk-codeobj
               EXPORT_NAME rocprofiler-sdk-codeobj
               LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}
               SOVERSION ${PROJECT_VERSION_MAJOR}
               VERSION ${PROJECT_VERSION}
               SKIP_BUILD_RPATH OFF
               BUILD_RPATH "\$ORIGIN"
               INSTALL_RPATH "\$ORIGIN")

install(
    TARGETS rocprofiler-sdk-codeobj-shared-library
    DESTINATION ${CMAKE_INSTALL_LIBDIR}
    COMPONENT core
    EXPORT rocprofiler-sdk-targets)
