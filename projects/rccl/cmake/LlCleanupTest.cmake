option(RCCL_TEST_LL_CLEANUP "Use shortened LL cleanup and flag periods for isolated tests" OFF)

if(RCCL_TEST_LL_CLEANUP)
  if(NOT BUILD_TESTS OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(FATAL_ERROR "RCCL_TEST_LL_CLEANUP requires BUILD_TESTS=ON and CMAKE_BUILD_TYPE=Debug")
  endif()
  add_compile_definitions(TEST_LL_CLEANUP)
  message(WARNING
    "RCCL_TEST_LL_CLEANUP changes LL wire flags. Use this test-only library on every rank; "
    "do not mix it with normal RCCL libraries or deploy it for production.")
endif()
