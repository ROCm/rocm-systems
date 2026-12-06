## SPDX-License-Identifier: MIT
## SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.

# Unit tests for rocdbgapi.
#
# Tests added here must NOT depend on /dev/kfd, dxg/libdxg, or a real
# GPU.

# Toolchain smoke test.  Confirms that GoogleTest is wired up on the
# host platform.  Uses the add_dbgapi_unit_test() helper which applies
# the standard labels ("dbgapi", "unit", OS label), C++17 settings,
# GTest/GMock linkage, and CTest working directory.
add_dbgapi_unit_test(dbgapi_smoke_test SOURCES smoke_test.cpp)

# Internal-symbol check: links amd-dbgapi-internal and calls a function from
# src/utils.cpp that the public library does not export.
add_dbgapi_unit_test(dbgapi_internal_symbol_test
  SOURCES internal_symbol_test.cpp
  LIBS amd-dbgapi-internal
)

# Move construction and move assignment of utils::doubly_linked_list_t and
# its entries.  Header-only; links amd-dbgapi-internal for fatal_error ().
add_dbgapi_unit_test(dbgapi_doubly_linked_list_test
  SOURCES doubly_linked_list_test.cpp
  LIBS amd-dbgapi-internal
)
