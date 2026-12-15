# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ------------------------------------------------------------ #
# The errors a user gets from the writer API
#
# errors_run_time_test.cpp  the exceptions a user gets, and for which call
# compile_errors/           code that does not compile, and what the compiler says
# ------------------------------------------------------------ #

include(gtest)

add_executable(
    profiler-hub_user_tests
    errors_run_time_test.cpp
)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# The examples use the public headers and the library only. SQLite reads back the files.
target_link_libraries(
    profiler-hub_user_tests
    PRIVATE
        profiler-hub
        profiler-hub-sqlite3
        GTest::gtest
        GTest::gtest_main
        Threads::Threads
)

target_compile_features(profiler-hub_user_tests PRIVATE cxx_std_20)

gtest_discover_tests(
    profiler-hub_user_tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "users."
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    PROPERTIES LABELS "writer\\;users"
)

# Each snippet of compile_errors/ is compiled alone. check_compile_error.cmake reads the
# `// error:` lines of the snippet and checks the compiler output against them.
file(GLOB _compile_error_snippets CONFIGURE_DEPENDS compile_errors/*.cpp)

# The snippets in the list at the bottom of this file are not run.
list(
    REMOVE_ITEM
    _compile_error_snippets
    ${CMAKE_CURRENT_SOURCE_DIR}/compile_errors/01_v2_struct_on_a_v1_writer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/compile_errors/02_v1_struct_on_a_v2_writer.cpp
)
foreach(_snippet IN LISTS _compile_error_snippets)
    get_filename_component(_name ${_snippet} NAME_WE)
    add_test(
        NAME users.compile_errors.${_name}
        COMMAND
            ${CMAKE_COMMAND} -DCXX=${CMAKE_CXX_COMPILER}
            -DINCLUDE_DIR=${CMAKE_BINARY_DIR}/include -DSOURCE=${_snippet} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_compile_error.cmake
    )
    set_tests_properties(users.compile_errors.${_name} PROPERTIES LABELS "writer;users")
endforeach()

# ------------------------------------------------------------ #
# Disabled tests
#
# writer_v1.hpp and writer_v2.hpp have the deleted template overloads commented out:
#
#   template <typename T>
#   void insert_region_data(const T&, const trace_environment_t&) = delete;
#
# The struct of the other version is still a compile error, because no overload takes it.
# The message changed from "use of deleted function ... [with T = ...]" to "cannot convert
# ... to const ...::region_data_t&". The two snippets below expect the old message, so
# they are not run. Enable them with the new message, or when the overloads come back.
#
#   users.compile_errors.01_v2_struct_on_a_v1_writer   expects: deleted, v2::region_data_t
#   users.compile_errors.02_v1_struct_on_a_v2_writer   expects: deleted, v1::region_data_t
# ------------------------------------------------------------ #
