#
#
#
set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME "development")

add_subdirectory(rocprofiler-sdk)
if(ROCPROFILER_BUILD_CODEOBJ_READER)
    add_subdirectory(rocprofiler-sdk-codeobj)
endif()
add_subdirectory(rocprofiler-sdk-rocattach)
add_subdirectory(rocprofiler-sdk-roctx)
add_subdirectory(rocprofiler-sdk-rocpd)
