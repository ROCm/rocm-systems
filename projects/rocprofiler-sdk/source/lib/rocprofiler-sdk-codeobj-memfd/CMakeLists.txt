# Linux x86-64 RCMF code-object reader

find_package(Threads REQUIRED)

add_library(rocprofiler-sdk-codeobj-memfd-shared-library SHARED)
add_library(rocprofiler-sdk::rocprofiler-sdk-codeobj-memfd ALIAS
            rocprofiler-sdk-codeobj-memfd-shared-library)

target_sources(rocprofiler-sdk-codeobj-memfd-shared-library
               PRIVATE memfd.cpp transport.cpp verify.cpp xxh64.cpp)
target_include_directories(
    rocprofiler-sdk-codeobj-memfd-shared-library
    PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${PROJECT_SOURCE_DIR}/../../shared/rocm-codeobj/include)
target_link_libraries(
    rocprofiler-sdk-codeobj-memfd-shared-library
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags
            rocprofiler-sdk::rocprofiler-sdk-memcheck Threads::Threads)
set_target_properties(
    rocprofiler-sdk-codeobj-memfd-shared-library
    PROPERTIES OUTPUT_NAME rocprofiler-sdk-codeobj-memfd
               EXPORT_NAME rocprofiler-sdk-codeobj-memfd
               LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}
               SOVERSION ${PROJECT_VERSION_MAJOR}
               VERSION ${PROJECT_VERSION}
               BUILD_RPATH "\$ORIGIN"
               INSTALL_RPATH "\$ORIGIN")

install(
    TARGETS rocprofiler-sdk-codeobj-memfd-shared-library
    DESTINATION ${CMAKE_INSTALL_LIBDIR}
    COMPONENT core
    EXPORT rocprofiler-sdk-targets)
