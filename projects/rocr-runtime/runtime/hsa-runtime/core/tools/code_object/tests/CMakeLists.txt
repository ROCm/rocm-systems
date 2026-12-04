if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    return()
endif()

set(ROCR_CODEOBJ_GTEST_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../../rocprofiler-sdk/external/googletest"
    CACHE PATH
    "GoogleTest source directory for code-object tool tests"
)
if(EXISTS "${ROCR_CODEOBJ_GTEST_SOURCE_DIR}/CMakeLists.txt")
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    add_subdirectory(
        "${ROCR_CODEOBJ_GTEST_SOURCE_DIR}"
        googletest
        EXCLUDE_FROM_ALL
    )
else()
    find_package(GTest REQUIRED)
endif()
find_package(Threads REQUIRED)

add_executable(
    rocr-code-object-publisher-tests
    publisher_test.cpp
    publisher_server_test.cpp
    ../code_object.cpp
    ../memfd_publisher.cpp
    ../memfd_server.cpp
    ../xxh64.cpp
)
target_compile_features(rocr-code-object-publisher-tests PRIVATE cxx_std_17)
target_include_directories(
    rocr-code-object-publisher-tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../.. ${ROCM_CODEOBJ_INCLUDE_DIR}
)
target_link_libraries(
    rocr-code-object-publisher-tests
    PRIVATE GTest::gtest_main Threads::Threads
)
if(UNIX)
    target_compile_options(
        rocr-code-object-publisher-tests
        PRIVATE -Wall -Wextra -Werror
    )
endif()
add_test(
    NAME rocr-code-object-publisher-tests
    COMMAND rocr-code-object-publisher-tests
)
set_tests_properties(rocr-code-object-publisher-tests PROPERTIES TIMEOUT 120)

set(ROCR_CODEOBJ_GPU_TARGET
    "gfx1201"
    CACHE STRING
    "GPU target for the code-object end-to-end fixture"
)
find_program(ROCR_CODEOBJ_HIPCC hipcc)
find_program(
    ROCR_CODEOBJ_BUNDLER
    clang-offload-bundler
    HINTS /opt/rocm/llvm/bin
)
if(ROCR_CODEOBJ_HIPCC AND ROCR_CODEOBJ_BUNDLER)
    set(fixture "${CMAKE_CURRENT_BINARY_DIR}/rocr-code-object-e2e.hsaco")
    set(bundle "${CMAKE_CURRENT_BINARY_DIR}/rocr-code-object-e2e.bundle")
    add_custom_command(
        OUTPUT "${fixture}"
        COMMAND
            "${ROCR_CODEOBJ_HIPCC}" --genco
            --offload-arch=${ROCR_CODEOBJ_GPU_TARGET}
            "${CMAKE_CURRENT_SOURCE_DIR}/e2e_fixture.hip" -o "${bundle}"
        COMMAND
            "${ROCR_CODEOBJ_BUNDLER}" --type=o
            --targets=hipv4-amdgcn-amd-amdhsa--${ROCR_CODEOBJ_GPU_TARGET}
            --input=${bundle} --output=${fixture} --unbundle
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/e2e_fixture.hip"
        VERBATIM
    )
    add_executable(
        rocr-code-object-memfd-e2e-tests
        e2e_test.cpp
        e2e_target.cpp
        ../xxh64.cpp
        "${fixture}"
    )
    target_compile_features(rocr-code-object-memfd-e2e-tests PRIVATE cxx_std_17)
    target_include_directories(
        rocr-code-object-memfd-e2e-tests
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../..
            ${ROCM_CODEOBJ_INCLUDE_DIR}
    )
    target_compile_definitions(
        rocr-code-object-memfd-e2e-tests
        PRIVATE ROCR_CODEOBJ_FIXTURE_PATH="${fixture}"
    )
    target_link_libraries(
        rocr-code-object-memfd-e2e-tests
        PRIVATE hsa-runtime64 GTest::gtest_main Threads::Threads
    )
    if(UNIX)
        target_compile_options(
            rocr-code-object-memfd-e2e-tests
            PRIVATE -Wall -Wextra -Werror
        )
    endif()
    add_test(
        NAME rocr-code-object-memfd-e2e-tests
        COMMAND rocr-code-object-memfd-e2e-tests
    )
    set_tests_properties(
        rocr-code-object-memfd-e2e-tests
        PROPERTIES TIMEOUT 120
    )

    set(ROCR_CODEOBJ_SDK_INCLUDE_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../../rocprofiler-sdk/source/include"
        CACHE PATH
        "SDK public include directory for RCMF integration tests"
    )
    set(ROCR_CODEOBJ_SDK_LIBRARY
        ""
        CACHE FILEPATH
        "SDK RCMF library for integration tests"
    )
    if(ROCR_CODEOBJ_SDK_LIBRARY)
        add_executable(
            rocr-code-object-sdk-integration-tests
            sdk_integration_test.cpp
            e2e_target.cpp
            ../xxh64.cpp
            "${fixture}"
        )
        target_compile_features(
            rocr-code-object-sdk-integration-tests
            PRIVATE cxx_std_17
        )
        target_include_directories(
            rocr-code-object-sdk-integration-tests
            PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../..
                ${ROCR_CODEOBJ_SDK_INCLUDE_DIR}
        )
        target_compile_definitions(
            rocr-code-object-sdk-integration-tests
            PRIVATE ROCR_CODEOBJ_FIXTURE_PATH="${fixture}"
        )
        target_link_libraries(
            rocr-code-object-sdk-integration-tests
            PRIVATE
                hsa-runtime64
                ${ROCR_CODEOBJ_SDK_LIBRARY}
                GTest::gtest_main
                Threads::Threads
        )
        if(UNIX)
            target_compile_options(
                rocr-code-object-sdk-integration-tests
                PRIVATE -Wall -Wextra -Werror
            )
        endif()
        add_test(
            NAME rocr-code-object-sdk-integration-tests
            COMMAND rocr-code-object-sdk-integration-tests
        )
        set_tests_properties(
            rocr-code-object-sdk-integration-tests
            PROPERTIES TIMEOUT 120
        )
    endif()
endif()
