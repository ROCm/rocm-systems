# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# This replay reads the source configuration, like the Compute contract test.
set(_gfx1100_config
    "${ROCPROFILER_SDK_TESTS_SOURCE_DIR}/../source/share/rocprofiler-sdk/config.yaml")
if(EXISTS "${_gfx1100_config}")
    add_test(
        NAME gfx1100-cycle-metrics-replay
        COMMAND
            ${Python3_EXECUTABLE} -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/validate.py"
            "--sdk-counter-config=${_gfx1100_config}")
    set_tests_properties(
        gfx1100-cycle-metrics-replay
        PROPERTIES LABELS "integration-tests;counter-configuration;recorded-replay")
endif()
