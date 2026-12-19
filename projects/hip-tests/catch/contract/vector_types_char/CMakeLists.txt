# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(TEST_SRC
    test_hip_vector_types_char_contract.cc
)

hip_add_exe_to_target(NAME ContractVectorTypesCharTest
                      TEST_SRC ${TEST_SRC}
                      TEST_TARGET_NAME contract_tests)