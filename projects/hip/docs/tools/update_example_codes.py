# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

import argparse
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/ROCm/rocm-examples/refs/heads/amd-staging"

EXAMPLES = [
    # HIP-Basic
    (
        "HIP-Basic/opengl_interop/main.hip",
        "docs/tools/example_codes/opengl_interop.hip",
    ),
    (
        "HIP-Basic/vulkan_interop/main.hip",
        "docs/tools/example_codes/external_interop.hip",
    ),
    (
        "HIP-Basic/execution_context/main.hip",
        "docs/tools/example_codes/execution_context.hip",
    ),
    # HIP-Doc / Programming-Guide / HIP-C++-Language-Extensions
    (
        "HIP-Doc/Programming-Guide/HIP-C++-Language-Extensions/calling_global_functions/main.hip",
        "docs/tools/example_codes/calling_global_functions.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/HIP-C++-Language-Extensions/extern_shared_memory/main.hip",
        "docs/tools/example_codes/extern_shared_memory.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/HIP-C++-Language-Extensions/launch_bounds/main.hip",
        "docs/tools/example_codes/launch_bounds.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/HIP-C++-Language-Extensions/set_constant_memory/main.hip",
        "docs/tools/example_codes/set_constant_memory.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/HIP-C++-Language-Extensions/template_warp_size_reduction/main.hip",
        "docs/tools/example_codes/template_warp_size_reduction.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/HIP-C++-Language-Extensions/timer/main.hip",
        "docs/tools/example_codes/timer.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/HIP-C++-Language-Extensions/warp_size_reduction/main.hip",
        "docs/tools/example_codes/warp_size_reduction.hip",
    ),
    # HIP-Doc / Programming-Guide / Introduction-to-the-HIP-Programming-Model
    (
        "HIP-Doc/Programming-Guide/Introduction-to-the-HIP-Programming-Model/add_kernel/main.hip",
        "docs/tools/example_codes/add_kernel.hip",
    ),
    # HIP-Doc / Programming-Guide / Porting-CUDA-code-to-HIP
    (
        "HIP-Doc/Programming-Guide/Porting-CUDA-code-to-HIP/address_retrieval/main.cpp",
        "docs/tools/example_codes/address_retrieval.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Porting-CUDA-code-to-HIP/device_code_feature_identification/main.hip",
        "docs/tools/example_codes/device_code_feature_identification.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Porting-CUDA-code-to-HIP/host_code_feature_identification/main.cpp",
        "docs/tools/example_codes/host_code_feature_identification.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Porting-CUDA-code-to-HIP/identifying_host_device_compilation_pass/main.hip",
        "docs/tools/example_codes/identifying_host_device_compilation_pass.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Porting-CUDA-code-to-HIP/load_module/main.cpp",
        "docs/tools/example_codes/load_module.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Porting-CUDA-code-to-HIP/load_module_ex/main.cpp",
        "docs/tools/example_codes/load_module_ex.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Porting-CUDA-code-to-HIP/per_thread_default_stream/main.cpp",
        "docs/tools/example_codes/per_thread_default_stream.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Porting-CUDA-code-to-HIP/pointer_memory_type/main.cpp",
        "docs/tools/example_codes/pointer_memory_type.cpp",
    ),
    # HIP-Doc / Programming-Guide / Programming-for-HIP-Runtime-Compiler
    (
        "HIP-Doc/Programming-Guide/Programming-for-HIP-Runtime-Compiler/compilation_apis/main.cpp",
        "docs/tools/example_codes/compilation_apis.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Programming-for-HIP-Runtime-Compiler/linker_apis/main.cpp",
        "docs/tools/example_codes/linker_apis.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Programming-for-HIP-Runtime-Compiler/linker_apis_file/main.cpp",
        "docs/tools/example_codes/linker_apis_file.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Programming-for-HIP-Runtime-Compiler/linker_apis_options/main.cpp",
        "docs/tools/example_codes/linker_apis_options.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Programming-for-HIP-Runtime-Compiler/lowered_names/main.cpp",
        "docs/tools/example_codes/lowered_names.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Programming-for-HIP-Runtime-Compiler/rtc_error_handling/main.cpp",
        "docs/tools/example_codes/rtc_error_handling.cpp",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Asynchronous-Concurrent-Execution
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Asynchronous-Concurrent-Execution/async_kernel_execution/main.hip",
        "docs/tools/example_codes/async_kernel_execution.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Asynchronous-Concurrent-Execution/event_based_synchronization/main.hip",
        "docs/tools/example_codes/event_based_synchronization.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Asynchronous-Concurrent-Execution/sequential_kernel_execution/main.hip",
        "docs/tools/example_codes/sequential_kernel_execution.hip",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Call-Stack
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Call-Stack/call_stack_management/main.cpp",
        "docs/tools/example_codes/call_stack_management.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Call-Stack/device_recursion/main.hip",
        "docs/tools/example_codes/device_recursion.hip",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Error-Handling
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Error-Handling/error_handling/main.hip",
        "docs/tools/example_codes/error_handling.hip",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / HIP-Graphs
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/HIP-Graphs/graph_capture/main.hip",
        "docs/tools/example_codes/graph_capture.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/HIP-Graphs/graph_creation/main.hip",
        "docs/tools/example_codes/graph_creation.hip",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Initialization
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Initialization/simple_device_query/main.cpp",
        "docs/tools/example_codes/simple_device_query.cpp",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Memory-Management / Device-Memory
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Device-Memory/constant_memory/main.hip",
        "docs/tools/example_codes/constant_memory_device.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Device-Memory/dynamic_shared_memory/main.hip",
        "docs/tools/example_codes/dynamic_shared_memory_device.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Device-Memory/explicit_copy/main.cpp",
        "docs/tools/example_codes/explicit_copy.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Device-Memory/kernel_memory_allocation/main.hip",
        "docs/tools/example_codes/kernel_memory_allocation.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Device-Memory/static_shared_memory/main.hip",
        "docs/tools/example_codes/static_shared_memory_device.hip",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Memory-Management / Host-Memory
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Host-Memory/pageable_host_memory/main.cpp",
        "docs/tools/example_codes/pageable_host_memory.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Host-Memory/pinned_host_memory/main.cpp",
        "docs/tools/example_codes/pinned_host_memory.cpp",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Memory-Management / SOMA
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/SOMA/ipc_memory_pool_device_pointer/main.hip",
        "docs/tools/example_codes/ipc_memory_pool_device_pointer.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/SOMA/ipc_memory_pool_shareable_handle/main.hip",
        "docs/tools/example_codes/ipc_memory_pool_shareable_handle.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/SOMA/stream_ordered_memory_allocation/main.hip",
        "docs/tools/example_codes/stream_ordered_memory_allocation.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/SOMA/ordinary_memory_allocation/main.hip",
        "docs/tools/example_codes/ordinary_memory_allocation.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/SOMA/memory_pool/main.hip",
        "docs/tools/example_codes/memory_pool.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/SOMA/memory_pool_resource_usage_statistics/main.cpp",
        "docs/tools/example_codes/memory_pool_resource_usage_statistics.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/SOMA/memory_pool_threshold/main.hip",
        "docs/tools/example_codes/memory_pool_threshold.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/SOMA/memory_pool_trim/main.cpp",
        "docs/tools/example_codes/memory_pool_trim.cpp",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Memory-Management / Unified-Memory-Management
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Unified-Memory-Management/data_prefetching/main.hip",
        "docs/tools/example_codes/data_prefetching.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Unified-Memory-Management/dynamic_unified_memory/main.hip",
        "docs/tools/example_codes/dynamic_unified_memory.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Unified-Memory-Management/explicit_memory/main.hip",
        "docs/tools/example_codes/explicit_memory.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Unified-Memory-Management/memory_range_attributes/main.hip",
        "docs/tools/example_codes/memory_range_attributes.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Unified-Memory-Management/standard_unified_memory/main.hip",
        "docs/tools/example_codes/standard_unified_memory.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Unified-Memory-Management/static_unified_memory/main.hip",
        "docs/tools/example_codes/static_unified_memory.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Unified-Memory-Management/unified_memory_advice/main.hip",
        "docs/tools/example_codes/unified_memory_advice.hip",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Memory-Management / Virtual-Memory-Management
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Memory-Management/Virtual-Memory-Management/virtual_memory/main.hip",
        "docs/tools/example_codes/virtual_memory.hip",
    ),
    # HIP-Doc / Programming-Guide / Using-HIP-Runtime-API / Multi-Device-Management
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Multi-Device-Management/device_enumeration/main.cpp",
        "docs/tools/example_codes/device_enumeration.cpp",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Multi-Device-Management/device_selection/main.hip",
        "docs/tools/example_codes/device_selection.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Multi-Device-Management/multi_device_synchronization/main.hip",
        "docs/tools/example_codes/multi_device_synchronization.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Multi-Device-Management/p2p_memory_access/main.hip",
        "docs/tools/example_codes/p2p_memory_access.hip",
    ),
    (
        "HIP-Doc/Programming-Guide/Using-HIP-Runtime-API/Multi-Device-Management/p2p_memory_access_host_staging/main.hip",
        "docs/tools/example_codes/p2p_memory_access_host_staging.hip",
    ),
    # HIP-Doc / Reference / CUDA-to-HIP-API-Function-Comparison
    (
        "HIP-Doc/Reference/CUDA-to-HIP-API-Function-Comparison/block_reduction/main.cu",
        "docs/tools/example_codes/block_reduction.cu",
    ),
    # HIP-Doc / Reference / HIP-Complex-Math-API
    (
        "HIP-Doc/Reference/HIP-Complex-Math-API/complex_math/main.hip",
        "docs/tools/example_codes/complex_math.hip",
    ),
    # HIP-Doc / Reference / HIP-Math-API
    (
        "HIP-Doc/Reference/HIP-Math-API/math/main.hip",
        "docs/tools/example_codes/math.hip",
    ),
    # HIP-Doc / Reference / Low-Precision-Floating-Point-Types
    (
        "HIP-Doc/Reference/Low-Precision-Floating-Point-Types/low_precision_float_fp8/main.hip",
        "docs/tools/example_codes/low_precision_float_fp8.hip",
    ),
    (
        "HIP-Doc/Reference/Low-Precision-Floating-Point-Types/low_precision_float_fp16/main.hip",
        "docs/tools/example_codes/low_precision_float_fp16.hip",
    ),
    # HIP-Doc / Tutorials / graph_api
    (
        "HIP-Doc/Tutorials/graph_api/src/main_streams.hip",
        "docs/tools/example_codes/graph_api_tutorial_main_streams.hip",
    ),
    (
        "HIP-Doc/Tutorials/graph_api/src/main_graph_capture.hip",
        "docs/tools/example_codes/graph_api_tutorial_main_graph_capture.hip",
    ),
    (
        "HIP-Doc/Tutorials/graph_api/src/main_graph_creation.hip",
        "docs/tools/example_codes/graph_api_tutorial_main_graph_creation.hip",
    ),
    # HIP-Doc / Tutorials / Programming-Patterns
    (
        "HIP-Doc/Tutorials/Programming-Patterns/bfs/main.hip",
        "docs/tools/example_codes/programming_patterns_bfs.hip",
    ),
    (
        "HIP-Doc/Tutorials/Programming-Patterns/histogram_atomics/main.hip",
        "docs/tools/example_codes/programming_patterns_histogram_atomics.hip",
    ),
    (
        "HIP-Doc/Tutorials/Programming-Patterns/image_convolution/main.hip",
        "docs/tools/example_codes/programming_patterns_image_convolution.hip",
    ),
    (
        "HIP-Doc/Tutorials/Programming-Patterns/kmeans/main.hip",
        "docs/tools/example_codes/programming_patterns_kmeans.hip",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync HIP documentation example codes from ROCm/rocm-examples."
    )
    parser.add_argument(
        "--local-repo",
        type=Path,
        default=None,
        help="Path to a local ROCm/rocm-examples checkout (if omitted, downloads from GitHub).",
    )
    args = parser.parse_args()

    hip_root = Path(__file__).resolve().parents[2]

    for src_rel, dst_rel in EXAMPLES:
        dst = hip_root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if args.local_repo is not None:
            src = args.local_repo / src_rel
            if not src.is_file():
                raise FileNotFoundError(f"Source example not found: {src}")
            shutil.copyfile(src, dst)
        else:
            url = f"{BASE_URL}/{urllib.parse.quote(src_rel, safe='/')}"
            urllib.request.urlretrieve(url, dst)

    print(f"Synced {len(EXAMPLES)} example files.")


if __name__ == "__main__":
    main()
