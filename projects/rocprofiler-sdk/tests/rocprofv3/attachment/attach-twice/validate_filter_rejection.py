# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT


def test_retry_captures_kernel_dispatches(json_data):
    data = json_data["rocprofiler-sdk-tool"]
    expected_ids = {
        symbol["kernel_id"]
        for symbol in data["kernel_symbols"]
        if "simple_kernel" in symbol["formatted_kernel_name"]
    }
    dispatches = data["buffer_records"]["kernel_dispatch"]

    assert dispatches, "The successful retry captured no kernel dispatches"
    assert any(
        record["dispatch_info"]["kernel_id"] in expected_ids for record in dispatches
    ), "The original kernel filter did not capture simple_kernel after rejection"
