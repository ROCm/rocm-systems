# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# FIXME: cjatin
# This is a temp hack to pass it on windows since it has a char limit for
# command line. Eventually we need to use rsp files with ninja on windows.
# But this exposes several problems with hipcc and build system on windows.
# While those are fixed, this hack should allow us to pass windows CI.
set(TEST_SRC
  hipGraphAddEmptyNode.cc
  hipGraphAddDependencies.cc
  hipGraphAddEventRecordNode.cc
  hipGraphAddEventWaitNode.cc
  hipGraph.cc
  hipSimpleGraphWithKernel.cc
  hipGraphSdmaMemcpyOrdering.cc
  hipGraphAddMemcpyNode.cc
  hipGraphClone.cc
  hipGraphInstantiateWithFlags.cc
  hipGraphInstantiateWithParams.cc
  hipGraphAddHostNode.cc
  hipGraphAddMemcpyNodeFromSymbol_old.cc
  hipGraphAddMemcpyNodeFromSymbol.cc
  hipGraphChildGraphNodeGetGraph.cc
  hipGraphNodeFindInClone.cc
  hipGraphExecHostNodeSetParams.cc
  hipGraphAddMemcpyNodeToSymbol_old.cc
  hipGraphAddMemcpyNodeToSymbol.cc
  hipGraphExecMemsetNodeSetParams.cc
  hipGraphMemcpyNodeSetParamsToSymbol.cc
  hipGraphDestroyNode.cc
  hipGraphGetNodes.cc
  hipGraphGetRootNodes.cc
  hipGraphGetRootNodes_old.cc
  hipGraphHostNodeSetParams.cc
  hipGraphAddMemcpyNode1D.cc
  hipGraphAddChildGraphNode.cc
  hipGraphNodeGetType.cc
  hipGraphExecMemcpyNodeSetParams1D_old.cc
  hipGraphExecMemcpyNodeSetParams1D.cc
  hipGraphGetEdges.cc
  hipGraphRemoveDependencies.cc
  hipGraphInstantiate.cc
  hipGraphExecUpdate.cc
  hipGraphExecEventRecordNodeSetEvent.cc
  hipGraphEventWaitNodeSetEvent.cc
  hipGraphMemsetNodeGetParams.cc
  hipGraphMemsetNodeSetParams.cc
  hipGraphMemsetNodeFlatAlloc.cc
  hipGraphExecMemcpyNodeSetParamsFromSymbol_old.cc
  hipGraphExecMemcpyNodeSetParamsFromSymbol.cc
  hipGraphEventRecordNodeGetEvent.cc
  hipGraphEventRecordNodeSetEvent.cc
  hipGraphEventWaitNodeGetEvent.cc
  hipGraphExecMemcpyNodeSetParams.cc
  hipGraphExecMemcpyNodeSetParams_old.cc
  hipStreamBeginCapture.cc
  hipStreamCaptureDeviceScopedInvalidation.cc
  hipGraphAddMemcpyNode1D_old.cc
  hipStreamBeginCapture_old.cc
  hipStreamIsCapturing.cc
  hipStreamIsCapturing_old.cc
  hipGraphMemFreeNodeGetParams.cc
  hipGraphAsyncUserObj.cc
  hipGraphExecBatchMemOpNodeSetParams.cc
  hipGraphAddBatchMemOpNode.cc
  hipGraphBatchMemOpNodeSetParams.cc
  hipGraphBatchMemOpNodeCapture.cc
  hipDrvGraphExecMemcpyNodeSetParams.cc
  hipDrvGraphAddMemFreeNode.cc
  hipGraphAddNodeConcurrent.cc
  hipGraphMemcpyBatchNode.cc
  hipGraphNodeGetParams.cc)

if(HIP_PLATFORM MATCHES "amd")
  set(AMD_SRC
    hipStreamCaptureExtModuleLaunchKernel.cc
    hipStreamBeginCaptureToGraph.cc
    hipStreamCaptureNonBlockingInvalidation.cc
    hipGetProcAddressGraphApis.cc
    # Below files are disabled in NVIDIA as PSDB builds are failing due to lower CUDA version.
    hipGraphExecNodeSetParams.cc
    hipGraphNodeSetParams.cc
    hipGraphExecGetFlags.cc
    # this files are disabled for NVIDIA due to lacking corresponding hipStreamGetCaptureInfo_v3 implementation
    hipStreamGetCaptureInfo_old.cc
    hipStreamGetCaptureInfo_v2.cc
    hipStreamUpdateCaptureDependencies.cc
    hipGraphAddNodeBeginCapture.cc
    hipStreamCaptureAPIRestrictions.cc
    hipGraphExternalSemaphoresNodes.cc
    hipGraphInstantiateNullStreamFence.cc
    # hipExtMemcpyBatchAsync and its graph node are AMD extensions
    hipGraphExtMemcpyBatchNode.cc
  )
  set(TEST_SRC ${TEST_SRC} ${AMD_SRC})
endif()

hip_add_exe_to_target(NAME GraphsTest1
                      TEST_SRC ${TEST_SRC}
                      TEST_TARGET_NAME build_tests)

if(HIP_PLATFORM MATCHES "amd" AND UNIX)
  add_executable(hipGraphInstantiateNullStreamFence_exe EXCLUDE_FROM_ALL
                 hipGraphInstantiateNullStreamFence_exe.cc)
  set_source_files_properties(hipGraphInstantiateNullStreamFence_exe.cc
                              PROPERTIES LANGUAGE ${GPGPU_LANGUAGE})
  target_link_libraries(hipGraphInstantiateNullStreamFence_exe
                        ${GPGPU_LINKER_LIBRARIES})
  add_dependencies(GraphsTest1 hipGraphInstantiateNullStreamFence_exe)
  # STANDALONE_TESTS creates a per-file target that also runs this helper.
  if(TARGET hipGraphInstantiateNullStreamFence)
    add_dependencies(hipGraphInstantiateNullStreamFence
                     hipGraphInstantiateNullStreamFence_exe)
  endif()
  set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS
               hipGraphInstantiateNullStreamFence_exe)
endif()

if(HIP_PLATFORM MATCHES "amd")
  # The classic graph scheduler is only used when the flag is set before HIP init.
  add_test(NAME Unit_hipGraphAddChildGraphNode_ChildNodesRunOncePerLaunch_ClassicPath
    COMMAND ${CMAKE_COMMAND} -E env
      "DEBUG_HIP_GRAPH_CLASSIC_PATH=1"
      $<TARGET_FILE:GraphsTest1>
      "Unit_hipGraphAddChildGraphNode_ChildNodesRunOncePerLaunch")
  add_test(NAME Unit_hipGraphAddChildGraphNode_DependentsWaitForChild_ClassicPath
    COMMAND ${CMAKE_COMMAND} -E env
      "DEBUG_HIP_GRAPH_CLASSIC_PATH=1"
      $<TARGET_FILE:GraphsTest1>
      "Unit_hipGraphAddChildGraphNode_DependentsWaitForChild")
  add_test(NAME Unit_hipStreamBeginCaptureToGraph_ModifyChildpGraph_ClassicPath
    COMMAND ${CMAKE_COMMAND} -E env
      "DEBUG_HIP_GRAPH_CLASSIC_PATH=1"
      $<TARGET_FILE:GraphsTest1>
      "Unit_hipStreamBeginCaptureToGraph_ModifyChildpGraph")
endif()

# Collapse tests need scheduling flags set before HIP init.  They live in
# their own binary built directly (bypassing hip_add_exe_to_target) so that
# catch_discover_tests is NOT called — avoiding duplicate env-less entries
# that would fail.  Env vars are wired via cmake -E env in add_test instead.
set_source_files_properties(hipGraphCollapseSmallKernels.cc PROPERTIES LANGUAGE ${GPGPU_LANGUAGE})
add_executable(GraphsCollapseTest EXCLUDE_FROM_ALL
  hipGraphCollapseSmallKernels.cc
  $<TARGET_OBJECTS:Main_Object>
  $<TARGET_OBJECTS:KERNELS>)
set_target_properties(GraphsCollapseTest PROPERTIES LINKER_LANGUAGE ${GPGPU_LANGUAGE})
target_link_libraries(GraphsCollapseTest Catch2::Catch2 ${GPGPU_LINKER_LIBRARIES})
if(UNIX)
  target_link_libraries(GraphsCollapseTest stdc++fs -ldl pthread rt)
endif()
add_dependencies(build_tests GraphsCollapseTest)
add_dependencies(GraphsCollapseTest hip_tests_config)
set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS GraphsCollapseTest)

add_test(NAME Unit_hipGraph_CollapseSmallKernels_SingleStream
  COMMAND ${CMAKE_COMMAND} -E env
    "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0"
    "DEBUG_HIP_GRAPH_MIN_OVERLAP=2"
    "DEBUG_HIP_GRAPH_DOT_PRINT=2"
    $<TARGET_FILE:GraphsCollapseTest>
    "Unit_hipGraph_CollapseSmallKernels_SingleStream")

add_test(NAME Unit_hipGraph_CollapseSmallKernels_MultiStream_Mode2
  COMMAND ${CMAKE_COMMAND} -E env
    "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2"
    "DEBUG_HIP_GRAPH_MIN_OVERLAP=2"
    "DEBUG_HIP_GRAPH_DOT_PRINT=2"
    $<TARGET_FILE:GraphsCollapseTest>
    "Unit_hipGraph_CollapseSmallKernels_MultiStream_Mode2")

# Queue placement of the AMD runtime. The limit of HW queues is read at HIP init. Same wiring as
# GraphsCollapseTest.
if(HIP_PLATFORM MATCHES "amd")
  set_source_files_properties(hipGraphQueueSelection.cc PROPERTIES LANGUAGE ${GPGPU_LANGUAGE})
  add_executable(GraphsQueueSelectionTest EXCLUDE_FROM_ALL
    hipGraphQueueSelection.cc
    $<TARGET_OBJECTS:Main_Object>
    $<TARGET_OBJECTS:KERNELS>)
  set_target_properties(GraphsQueueSelectionTest PROPERTIES LINKER_LANGUAGE ${GPGPU_LANGUAGE})
  target_link_libraries(GraphsQueueSelectionTest Catch2::Catch2 ${GPGPU_LINKER_LIBRARIES})
  if(UNIX)
    target_link_libraries(GraphsQueueSelectionTest stdc++fs -ldl pthread rt)
  endif()
  add_dependencies(build_tests GraphsQueueSelectionTest)
  add_dependencies(GraphsQueueSelectionTest hip_tests_config)
  set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS GraphsQueueSelectionTest)

  foreach(queues 2 3 4)
    foreach(test NotBlockedByUnrelatedStream BranchesOverlapAfterWait ReplayOrderAcrossQueues)
      add_test(NAME Unit_hipGraphLaunch_${test}_${queues}
        COMMAND ${CMAKE_COMMAND} -E env
          "GPU_MAX_HW_QUEUES=${queues}"
          "DEBUG_HIP_GRAPH_MIN_OVERLAP=0"
          $<TARGET_FILE:GraphsQueueSelectionTest>
          "Unit_hipGraphLaunch_${test}")
    endforeach()
  endforeach()
endif()

# Multi-stream launch tests: each runs with DEBUG_CLR_GRAPH_FAST_LAUNCH=0 and =1, which, like the
# graph scheduling flags, are read at HIP init. Same wiring as GraphsCollapseTest.
set_source_files_properties(hipGraphFastLaunch.cc PROPERTIES LANGUAGE ${GPGPU_LANGUAGE})
add_executable(GraphsFastLaunchTest EXCLUDE_FROM_ALL
  hipGraphFastLaunch.cc
  $<TARGET_OBJECTS:Main_Object>
  $<TARGET_OBJECTS:KERNELS>)
set_target_properties(GraphsFastLaunchTest PROPERTIES LINKER_LANGUAGE ${GPGPU_LANGUAGE})
target_link_libraries(GraphsFastLaunchTest Catch2::Catch2 ${GPGPU_LINKER_LIBRARIES})
if(UNIX)
  target_link_libraries(GraphsFastLaunchTest stdc++fs -ldl pthread rt)
endif()
add_dependencies(build_tests GraphsFastLaunchTest)
add_dependencies(GraphsFastLaunchTest hip_tests_config)
set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS GraphsFastLaunchTest)

foreach(fast_launch 0 1)
  # Multi-stream: the slack rule's gate off
  foreach(test BackToBackChains SharedSideStream ConcurrentLaunchers EmptyNodeJoin
                ChildGraphEdges)
    add_test(NAME Unit_hipGraph_FastLaunch_${test}_${fast_launch}
      COMMAND ${CMAKE_COMMAND} -E env
        "DEBUG_CLR_GRAPH_FAST_LAUNCH=${fast_launch}"
        "DEBUG_HIP_GRAPH_MIN_OVERLAP=0"
        "DEBUG_HIP_GRAPH_DOT_PRINT=2"
        $<TARGET_FILE:GraphsFastLaunchTest>
        "Unit_hipGraph_FastLaunch_${test}")
  endforeach()
  # The default collapse rule decides alone: DEBUG_HIP_GRAPH_COLLAPSE_RULE and
  # DEBUG_HIP_GRAPH_MIN_OVERLAP unset
  add_test(NAME Unit_hipGraph_FastLaunch_UncapturedEdgeCollapse_${fast_launch}
    COMMAND ${CMAKE_COMMAND} -E env
      "DEBUG_CLR_GRAPH_FAST_LAUNCH=${fast_launch}"
      "DEBUG_HIP_GRAPH_DOT_PRINT=2"
      $<TARGET_FILE:GraphsFastLaunchTest>
      "Unit_hipGraph_FastLaunch_UncapturedEdgeCollapse")
endforeach()

set_source_files_properties(hipGraphChildMultiStreamSync.cc PROPERTIES LANGUAGE ${GPGPU_LANGUAGE})
add_executable(GraphsChildMultiStreamTest EXCLUDE_FROM_ALL
  hipGraphChildMultiStreamSync.cc
  $<TARGET_OBJECTS:Main_Object>
  $<TARGET_OBJECTS:KERNELS>)
set_target_properties(GraphsChildMultiStreamTest PROPERTIES LINKER_LANGUAGE ${GPGPU_LANGUAGE})
target_link_libraries(GraphsChildMultiStreamTest Catch2::Catch2 ${GPGPU_LINKER_LIBRARIES})
if(UNIX)
  target_link_libraries(GraphsChildMultiStreamTest stdc++fs -ldl pthread rt)
endif()
add_dependencies(build_tests GraphsChildMultiStreamTest)
add_dependencies(GraphsChildMultiStreamTest hip_tests_config)
set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS GraphsChildMultiStreamTest)

foreach(_child_ms_case
    Unit_hipGraphChildMultiStream_ParentChildBoundarySync
    Unit_hipGraphChildMultiStream_SiblingChildren
    Unit_hipGraphChildMultiStream_NestedChild)
  add_test(NAME ${_child_ms_case}
    COMMAND ${CMAKE_COMMAND} -E env
      "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1"
      "DEBUG_HIP_FORCE_GRAPH_QUEUES=4"
      "DEBUG_HIP_GRAPH_DOT_PRINT=2"
      $<TARGET_FILE:GraphsChildMultiStreamTest>
      "${_child_ms_case}")
endforeach()

set(TEST_SRC
  hipStreamGetCaptureInfo.cc
  hipStreamEndCapture.cc
  hipStreamEndCapture_old.cc
  hipGraphMemcpyNodeSetParamsFromSymbol_old.cc
  hipGraphMemcpyNodeSetParamsFromSymbol.cc
  hipGraphExecEventWaitNodeSetEvent.cc
  hipGraphAddMemsetNode.cc
  hipGraphAddKernelNode.cc
  hipGraphMemcpyNodeGetParams.cc
  hipGraphMemcpyNodeGetParams_old.cc
  hipGraphMemcpyNodeSetParams.cc
  hipGraphKernelNodeGetParams.cc
  hipGraphKernelNodeSetParams.cc
  hipGraphExecKernelNodeSetParams.cc
  hipGraphLaunch.cc
  hipGraphLaunch_old.cc
  hipGraphMemcpyNodeSetParams1D.cc
  hipGraphMemcpyNodeSetParams1D_old.cc
  hipGraphExecMemcpyNodeSetParamsToSymbol_old.cc
  hipGraphExecMemcpyNodeSetParamsToSymbol.cc
  hipGraphNodeGetDependentNodes.cc
  hipGraphNodeGetDependencies.cc
  hipGraphHostNodeGetParams.cc
  hipGraphExecChildGraphNodeSetParams.cc
  hipGraphCreate.cc
  hipGraphDestroy.cc
  hipThreadExchangeStreamCaptureMode.cc
  hipLaunchHostFuncWithGraph.cc
  hipUserObjectCreate.cc
  hipUserObjectRelease.cc
  hipUserObjectRetain.cc
  hipGraphReleaseUserObject.cc
  hipGraphRetainUserObject.cc
  hipGraphDebugDotPrint.cc
  hipGraphCloneComplx.cc
  hipGraphNodeSetEnabled.cc
  hipGraphNodeGetEnabled.cc
  hipGraphExecDestroy.cc
  hipGraphUpload.cc
  hipGraphCrossDeviceLaunch.cc
  hipGraphStreamPoolFootprint.cc
  hipGraphKernelNodeCopyAttributes.cc
  hipGraphCycle.cc
  hipGraphPerf.cc
  hipGraphKernelNodeGetAttribute.cc
  hipGraphKernelNodeSetAttribute.cc
  hipGraphMemAllocNodeGetParams.cc
  hipGraphAddMemAllocNode.cc
  hipGraphAddMemFreeNode.cc
  hipGraphAllocNodeMemReuse.cc
  hipDrvGraphMemcpyNodeGetParams.cc
  hipDrvGraphMemcpyNodeSetParams.cc
  hipDeviceSetGraphMemAttribute.cc
  hipDeviceGetGraphMemAttribute.cc
  hipDeviceGraphMemTrim.cc
  hipDrvGraphExecMemsetNodeSetParams.cc
  hipGraphGetId.cc
  hipGraphExecGetId.cc
  hipGraphNodeGetLocalId.cc
  hipGraphNodeGetToolsId.cc
  hipGraphMultiDevice.cc
)

if(HIP_PLATFORM MATCHES "amd")
  set(AMD_SRC
    # hipLaunchAttributePriority not available on older CUDA versions
    hipGraphKernelNodePriority.cc
    # wall_clock64 and __hip_atomic_* builtins are AMD-only
    hipGraphSegmentOrdering.cc
    hipGraphDualStreamCapture.cc
    # hipGraphAddNode, hipGraphNodeParams, hipMemcpyNodeParams are not mapped to Nvidia
    hipGraphAddNode.cc
    # hipDrvGraphAddMemsetNode, HIP_MEMSET_NODE_PARAMS are not mapped to Nvidia
    hipDrvGraphAddMemsetNode.cc
    # hipDrvGraphAddMemcpyNode not mapped to Nvidia
    hipDrvGraphAddMemcpyNode.cc
  )
  set(TEST_SRC ${TEST_SRC} ${AMD_SRC})
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/add_Kernel.code
    COMMAND ${CMAKE_HIP_COMPILER} ${HIP_DEVICE_BUILD_FLAGS_NO_ARCH} ${OFFLOAD_ARCH_LIST}
    --cuda-device-only -x hip ${CMAKE_CURRENT_SOURCE_DIR}/add_Kernel.cpp
    -o ${CMAKE_CURRENT_BINARY_DIR}/add_Kernel.code
    -I${HIP_INCLUDE_DIR} ${HIP_PATH_OPT}
    -I${CMAKE_CURRENT_SOURCE_DIR}/../../include
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/add_Kernel.cpp
    COMMENT "Compiling add_Kernel.code")
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/hipMatMul.code
    COMMAND ${CMAKE_HIP_COMPILER} ${HIP_DEVICE_BUILD_FLAGS_NO_ARCH} ${OFFLOAD_ARCH_LIST}
    --cuda-device-only
    -x hip ${CMAKE_CURRENT_SOURCE_DIR}/hipMatMul.cc
    -o ${CMAKE_CURRENT_BINARY_DIR}/hipMatMul.code
    -I${CMAKE_CURRENT_SOURCE_DIR}/../../../../include/
    -I${HIP_INCLUDE_DIR} ${HIP_PATH_OPT}
    -I${CMAKE_CURRENT_SOURCE_DIR}/../../include
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/hipMatMul.cc
    COMMENT "Compiling hipMatMul.code")
  add_custom_target(hipMatMul DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/hipMatMul.code)
  set_property(GLOBAL APPEND PROPERTY
               G_INSTALL_CUSTOM_TARGETS ${CMAKE_CURRENT_BINARY_DIR}/hipMatMul.code)
  if(UNIX)
    set(TEST_KERNEL_ARG_PREFETCH_SRC hipSimpleGraphWithKernel.cc)
    hip_add_exe_to_target(NAME GraphsKernelArgPrefetchTest
                          TEST_SRC ${TEST_KERNEL_ARG_PREFETCH_SRC}
                          TEST_TARGET_NAME build_tests)
    set_target_properties(GraphsKernelArgPrefetchTest PROPERTIES COMPILE_FLAGS "-DKERNEL_ARG_PREFETCH -mllvm -amdgpu-kernarg-preload-count=16")
  endif()
else()
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/add_Kernel.code
    COMMAND ${CMAKE_HIP_COMPILER}
    --fatbin ${OFFLOAD_ARCH_LIST} -x cu ${CMAKE_CURRENT_SOURCE_DIR}/add_Kernel.cpp
    -o ${CMAKE_CURRENT_BINARY_DIR}/add_Kernel.code
    -I${HIP_INCLUDE_DIR}
    -I${CMAKE_CURRENT_SOURCE_DIR}/../../include
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/add_Kernel.cpp
    COMMENT "Compiling add_Kernel.code")
endif()
add_custom_target(add_Kernel DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/add_Kernel.code)

set_property(GLOBAL APPEND PROPERTY
               G_INSTALL_CUSTOM_TARGETS ${CMAKE_CURRENT_BINARY_DIR}/add_Kernel.code)


hip_add_exe_to_target(NAME GraphsTest2
                      TEST_SRC ${TEST_SRC}
                      TEST_TARGET_NAME build_tests)

# Wire kernel artifacts to the consuming test exes so `make GraphsTest1` /
# `make GraphsTest2` builds all their dependencies. The kernels are loaded at
# runtime by tests in either binary, so wire to both.
add_dependencies(GraphsTest1 add_Kernel)
add_dependencies(GraphsTest2 add_Kernel)
if(HIP_PLATFORM MATCHES "amd")
  add_dependencies(GraphsTest1 hipMatMul)
  add_dependencies(GraphsTest2 hipMatMul)
  if(UNIX)
    add_dependencies(GraphsKernelArgPrefetchTest add_Kernel)
  endif()
endif()
