#
#
#

if(rocprofiler-sdk_BUILD_TREE OR rocprofiler-sdk-tests_BUILD_TREE)
    # unit tests are directly added in rocprofiler-sdk build tree.
    return()
endif()

# this package is from the installation
find_package(rocprofiler-sdk-tests)

if(rocprofiler-sdk-tests_FOUND)
    rocprofiler_sdk_tests_add_tests()
    if(TEST rocprofiler_sdk.unit.buffering.save_load)
        # The serialization test creates a data file in its working directory.
        set_tests_properties(rocprofiler_sdk.unit.buffering.save_load
                             PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
endif()
