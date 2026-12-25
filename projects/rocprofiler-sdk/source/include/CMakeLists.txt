#
#
#
set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME "development")

add_subdirectory(rocprofiler-sdk)
add_subdirectory(rocprofiler-sdk-rocattach)
add_subdirectory(rocprofiler-sdk-roctx)
add_subdirectory(rocprofiler-sdk-rocpd)
if(ROCPROFILER_BUILD_CODEOBJ_MEMFD)
    add_subdirectory(rocprofiler-sdk-codeobj)
endif()
