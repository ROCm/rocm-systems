if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(
        STATUS
        "Code-object tool tests require Linux target-memory and fd APIs"
    )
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
    rocr-code-object-tool-tests
    registry_test.cpp
    ../registry.cpp
    ../xxh64.cpp
)
target_compile_features(rocr-code-object-tool-tests PRIVATE cxx_std_17)
target_include_directories(
    rocr-code-object-tool-tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../..
)
target_link_libraries(
    rocr-code-object-tool-tests
    PRIVATE GTest::gtest_main Threads::Threads
)
if(UNIX)
    target_compile_options(rocr-code-object-tool-tests PRIVATE -Wall -Werror)
endif()
add_test(NAME rocr-code-object-tool-tests COMMAND rocr-code-object-tool-tests)

set(ROCR_CODEOBJ_INCLUDE_DIR
    ""
    CACHE PATH
    "librocprofiler-sdk-codeobj include directory"
)
set(ROCR_CODEOBJ_LIBRARY
    ""
    CACHE FILEPATH
    "librocprofiler-sdk-codeobj shared library"
)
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
if(
    ROCR_CODEOBJ_INCLUDE_DIR
    AND ROCR_CODEOBJ_LIBRARY
    AND ROCR_CODEOBJ_HIPCC
    AND ROCR_CODEOBJ_BUNDLER
)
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

    enable_language(ASM)
    set(embedded_asm "${CMAKE_CURRENT_BINARY_DIR}/rocr-code-object-embedded.S")
    add_custom_command(
        OUTPUT "${embedded_asm}"
        COMMAND
            "${CMAKE_COMMAND}" -DINPUT=${fixture} -DOUTPUT=${embedded_asm} -P
            "${CMAKE_CURRENT_SOURCE_DIR}/embed_fixture.cmake"
        DEPENDS "${fixture}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_fixture.cmake"
        VERBATIM
    )

    add_library(rocr-code-object-tool-wrapper SHARED tool_wrapper.cpp)
    target_compile_features(rocr-code-object-tool-wrapper PRIVATE cxx_std_17)
    target_include_directories(
        rocr-code-object-tool-wrapper
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../..
    )

    add_executable(
        rocr-code-object-e2e-tests
        e2e_test.cpp
        e2e_target.cpp
        ../xxh64.cpp
        "${fixture}"
        "${embedded_asm}"
    )
    target_compile_features(rocr-code-object-e2e-tests PRIVATE cxx_std_17)
    target_include_directories(
        rocr-code-object-e2e-tests
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../..
            ${ROCR_CODEOBJ_INCLUDE_DIR}
    )
    target_compile_definitions(
        rocr-code-object-e2e-tests
        PRIVATE
            ROCR_CODEOBJ_FIXTURE_PATH="${fixture}"
            ROCR_CODEOBJ_WRAPPER_LIBRARY="$<TARGET_FILE:rocr-code-object-tool-wrapper>"
    )
    target_link_libraries(
        rocr-code-object-e2e-tests
        PRIVATE
            hsa-runtime64
            ${ROCR_CODEOBJ_LIBRARY}
            GTest::gtest_main
            Threads::Threads
    )
    if(UNIX)
        target_compile_options(
            rocr-code-object-e2e-tests
            PRIVATE -Wall -Wextra -Werror
        )
    endif()
    add_test(NAME rocr-code-object-e2e-tests COMMAND rocr-code-object-e2e-tests)
    set_tests_properties(rocr-code-object-e2e-tests PROPERTIES TIMEOUT 120)
else()
    message(
        STATUS
        "Code-object end-to-end tests disabled: reader paths and HIP tools are required"
    )
endif()
