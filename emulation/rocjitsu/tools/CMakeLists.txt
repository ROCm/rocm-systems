# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

include(rj_configure_target)

set(RJ_TOOL_OBJECT_LIBS
    rocjitsu_analysis
    rocjitsu_code
    rocjitsu_code_object
    rocjitsu_executable
    rocjitsu_isa
    rocjitsu_amdgpu_isa_model_registry
    simdojo_headers
)

add_library(rocjitsu_tooling STATIC dbt_translate.cpp)
target_include_directories(rocjitsu_tooling PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(rocjitsu_tooling PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(
    rocjitsu_tooling
    PUBLIC ${RJ_TOOL_OBJECT_LIBS} util flatbuffers Threads::Threads
)
rj_configure_target(rocjitsu_tooling TOOL)

add_library(rocjitsu_translate_cli STATIC dbt_translate_cli.cpp)
target_include_directories(
    rocjitsu_translate_cli
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    rocjitsu_translate_cli
    PUBLIC rocjitsu_tooling rocjitsu_cli
)
rj_configure_target(rocjitsu_translate_cli TOOL)

add_library(rocjitsu_cli_json STATIC rocjitsu/json_output.cpp)
target_include_directories(
    rocjitsu_cli_json
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/rocjitsu"
)
rj_configure_target(rocjitsu_cli_json WARNINGS)

add_executable(rj_waitcheck waitcheck_main.cpp)
target_link_libraries(
    rj_waitcheck
    PRIVATE
        rocjitsu_cli
        rocjitsu_cli_json
        rocjitsu_waitcheck_internal
        rocjitsu_amdgpu_isa_model_registry
        rocjitsu_executable
)
rj_configure_target(rj_waitcheck PRIVATE_INCLUDES WARNINGS)

add_executable(rj_dbt_translate rj_dbt_translate_main.cpp)
target_link_libraries(rj_dbt_translate PRIVATE rocjitsu_translate_cli)
rj_configure_target(rj_dbt_translate TOOL)
install(TARGETS rj_dbt_translate RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_executable(rj_code_mutate rj_code_mutate.cpp)
target_link_libraries(
    rj_code_mutate
    PRIVATE
        rocjitsu_cli
        rocjitsu_dbt_internal
        rocjitsu_amdgpu_isa_model_registry
)
rj_configure_target(rj_code_mutate PRIVATE_INCLUDES WARNINGS)

add_executable(
    rj_decode_benchmark
    rj_decode_benchmark.cpp
    decode_benchmark_cli.cpp
)
target_link_libraries(
    rj_decode_benchmark
    PRIVATE
        rocjitsu_cli
        rocjitsu_analysis_internal
        rocjitsu_amdgpu_isa_model_registry
)
rj_configure_target(rj_decode_benchmark PRIVATE_INCLUDES WARNINGS)

if(BUILD_TESTING)
    include(GoogleTest)
    add_executable(
        rocjitsu_benchmark_cli_test
        ../tests/tools/benchmark_cli_test.cpp
        decode_benchmark_cli.cpp
    )
    target_include_directories(
        rocjitsu_benchmark_cli_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(
        rocjitsu_benchmark_cli_test
        PRIVATE rocjitsu_cli GTest::gtest_main
    )
    rj_configure_target(rocjitsu_benchmark_cli_test PRIVATE_INCLUDES WARNINGS)
    rj_add_gtest_tests(rocjitsu_benchmark_cli_test TEST_PREFIX "cli." TEST_FILTER "*")
    if(RJ_INSTALL_TESTS)
        file(
            APPEND "${RJ_INSTALL_CTEST_FILE}"
            "include(\"rocjitsu_benchmark_cli_test.cmake\")\n"
        )
    endif()

    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    if(RJ_INSTALL_TESTS)
        install(
            FILES
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/tools/cli_fixtures.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/tools/test_decode_benchmark_cli.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/tools/test_shared_cli_tools.py
            DESTINATION ${RJ_INSTALL_TEST_DIR}/tools
        )
    endif()
    rj_add_test(
        NAME cli.decode_benchmark_process
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../tests/tools/test_decode_benchmark_cli.py
            $<TARGET_FILE:rj_decode_benchmark>
        INSTALL_COMMAND
            python3
            tools/test_decode_benchmark_cli.py
            bin/rj_decode_benchmark
    )
endif()

# Ahead-of-time population of the shared translation tier.
#
# Deliberately narrow: the fixed-profile translator, the store, and nothing else
# -- not rocjitsu_tooling, and not the hook, which contributes nothing to
# translation. The tier is keyed on the TRANSLATOR's build id, so this tool and
# the hook share entries only for as long as they resolve the same shared object;
# keeping the dependency list this short is what makes that easy to see.
#
# The store is compiled in rather than linked, as the hook does: neither wants a
# library dependency for one source file. TOOL is not used here because its
# generated-header and schema dependencies would assert a relationship this tool
# does not have.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(
        rj_pretranslate
        rj_pretranslate.cpp
        ${ROCJITSU_SRC_DIR}/rocjitsu/code/dbt/translation_store.cpp
    )
    target_link_libraries(
        rj_pretranslate
        PRIVATE
            rocjitsu_cli
            rocjitsu_gfx1250_b0_to_a0
            Threads::Threads
            ${CMAKE_DL_LIBS}
    )
    rj_configure_target(rj_pretranslate PRIVATE_INCLUDES WARNINGS)
    # Bind to the translator installed beside us. Two copies would carry two
    # build ids, and entries written against one would be invisible to a runtime
    # resolving the other -- a silent loss of every pre-translated object.
    set_target_properties(
        rj_pretranslate
        PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
    )
endif()

if(RJ_BUILD_CONSAN_COMPILER OR RJ_BUILD_CONSAN_ANALYZER)
    configure_file(
        consan_application_contract.py
        consan_application_contract.py
        COPYONLY
    )
endif()

if(RJ_BUILD_CONSAN_COMPILER)
    configure_file(
        consan_prepare_application.py
        consan_prepare_application.py
        COPYONLY
    )
    add_executable(rj_consan_prepare rj_consan_prepare.cpp)
    target_link_libraries(
        rj_consan_prepare
        PRIVATE rocjitsu_consan_compiler rocjitsu_amdgpu_isa_model_registry
    )
    rj_configure_target(rj_consan_prepare PRIVATE_INCLUDES WARNINGS)
endif()

if(RJ_BUILD_CONSAN_ANALYZER)
    configure_file(
        consan_analyze_application.py
        consan_analyze_application.py
        COPYONLY
    )
    add_executable(rj_consan_analyze rj_consan_analyze.cpp)
    target_link_libraries(rj_consan_analyze PRIVATE rocjitsu_consan_analysis)
    rj_configure_target(rj_consan_analyze WARNINGS)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(
            rj_consan_analyze
            PRIVATE
                "LINKER:-Map,${CMAKE_CURRENT_BINARY_DIR}/rj_consan_analyze.link.map"
        )
    endif()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Private shared-RAM keeper. Exec gives it an independent address space, so it
    # cannot retain application mappings inherited when an allocation forks it.
    add_executable(
        rocjitsu_memory
        rocjitsu_memory.cpp
        ${ROCJITSU_SRC_DIR}/rocjitsu/kmd/linux/memory_keeper.cpp
        ${ROCJITSU_SRC_DIR}/rocjitsu/kmd/linux/memory_keeper_protocol.cpp
        ${ROCJITSU_SRC_DIR}/rocjitsu/kmd/linux/host_calls.cpp
    )
    target_compile_definitions(rocjitsu_memory PRIVATE RJ_STANDALONE_KEEPER)
    target_link_libraries(rocjitsu_memory PRIVATE util Threads::Threads)
    rj_configure_target(rocjitsu_memory PRIVATE_INCLUDES WARNINGS)
    set_target_properties(
        rocjitsu_memory
        PROPERTIES OUTPUT_NAME rocjitsu-memory
    )
    # Exec deliberately omits application loader configuration. Keep the private
    # helper independent of LD_LIBRARY_PATH for compiler runtime libraries.
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        # Some C++ drivers also link libm even when the helper uses no math symbols.
        target_link_options(
            rocjitsu_memory
            PRIVATE -static-libstdc++ -static-libgcc "LINKER:--as-needed"
        )
    endif()
    add_dependencies(rocjitsu_kmd rocjitsu_memory)
    if(ROCJITSU_BUILD_EMBED_LIBRARY)
        install(
            TARGETS rocjitsu_memory
            RUNTIME
                DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/rocjitsu-embed
                COMPONENT rocjitsu-embed
        )
    endif()
    install(
        TARGETS rocjitsu_memory
        RUNTIME DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/rocjitsu
    )
endif()

if(ROCJITSU_ENABLE_VFIO)
    install(
        PROGRAMS ${PROJECT_SOURCE_DIR}/scripts/run-vfio-guest.py
        DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    if(BUILD_TESTING)
        if(RJ_INSTALL_TESTS)
            install(
                FILES
                    ${PROJECT_SOURCE_DIR}/tests/tools/test_vfio_guest_launcher.py
                DESTINATION ${RJ_INSTALL_TEST_DIR}/tools
            )
        endif()
        rj_add_test(
            NAME cli.vfio_guest_launcher
            COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/tools/test_vfio_guest_launcher.py
                    ${PROJECT_SOURCE_DIR}/scripts/run-vfio-guest.py
            INSTALL_COMMAND python3 -B tools/test_vfio_guest_launcher.py
                            \${RJ_INSTALLED_BINDIR}/run-vfio-guest.py
            TIMEOUT 60
        )
    endif()
endif()

if(BUILD_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    rj_add_test(
        NAME cli.tools_process
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../tests/tools/test_shared_cli_tools.py
            $<TARGET_FILE:rj_dbt_translate> $<TARGET_FILE:rj_pretranslate>
            $<TARGET_FILE:rj_ip_discovery> $<TARGET_FILE:rj_decode_fuzz>
            $<TARGET_FILE:rocjitsu_bin>
        INSTALL_COMMAND
            python3
            tools/test_shared_cli_tools.py
            \${RJ_INSTALLED_BINDIR}/rj_dbt_translate
            \${RJ_INSTALLED_BINDIR}/rj_pretranslate
            bin/rj-ip-discovery
            bin/rj_decode_fuzz
            \${RJ_INSTALLED_BINDIR}/rocjitsu
    )
endif()
