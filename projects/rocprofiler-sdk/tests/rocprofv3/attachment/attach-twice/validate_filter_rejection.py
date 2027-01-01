# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT


def test_retry_preserves_kernel_filter(json_data):
    data = json_data["rocprofiler-sdk-tool"]
    kernel_names = {
        symbol["kernel_id"]: symbol["formatted_kernel_name"]
        for symbol in data["kernel_symbols"]
    }
    traced_kernels = {
        kernel_names[record["dispatch_info"]["kernel_id"]]
        for record in data["buffer_records"]["kernel_dispatch"]
    }
    assert any("simple_kernel" in name for name in traced_kernels)
    assert any("extra_kernel" in name for name in traced_kernels)

    counters = data["callback_records"]["counter_collection"]
    assert counters, "The successful retry captured no counter records"
    for record in counters:
        kernel_name = kernel_names[record["dispatch_data"]["dispatch_info"]["kernel_id"]]
        assert "simple_kernel" in kernel_name, f"Collected counters for {kernel_name}"
        assert record["records"], f"No counter samples for {kernel_name}"
