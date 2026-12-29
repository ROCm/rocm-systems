# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

if(HIP_PLATFORM MATCHES "nvidia")
    set(TEST_SRC
        assert.cc
    )
    hip_add_exe_to_target(NAME AssertionTest
                          TEST_SRC ${TEST_SRC}
                          TEST_TARGET_NAME build_tests
                          LINKER_LIBS nvrtc)
elseif(HIP_PLATFORM MATCHES "amd")
    set(TEST_SRC
        static_assert.cc
        assert.cc
    )
    if(UNIX)
        set(TEST_SRC ${TEST_SRC} assert_stack.cc device_abort.cc)

        # Helper process for device_abort.cc: a device abort terminates the whole process.
        add_executable(deviceAbort_exe EXCLUDE_FROM_ALL deviceAbort_exe.cc)
        set_source_files_properties(deviceAbort_exe.cc PROPERTIES LANGUAGE ${GPGPU_LANGUAGE})
        target_link_libraries(deviceAbort_exe ${GPGPU_LINKER_LIBRARIES})
        add_dependencies(build_tests deviceAbort_exe)
        set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS deviceAbort_exe)
    endif()
    hip_add_exe_to_target(NAME AssertionTest
                          TEST_SRC ${TEST_SRC}
                          TEST_TARGET_NAME build_tests
                          LINKER_LIBS hiprtc::hiprtc)
    if(UNIX)
        add_dependencies(AssertionTest deviceAbort_exe)
        if(TARGET device_abort)  # STANDALONE_TESTS per-file target
            add_dependencies(device_abort deviceAbort_exe)
        endif()
    endif()
endif()
