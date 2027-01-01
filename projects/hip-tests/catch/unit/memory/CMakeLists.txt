# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Common Tests - Test independent of all platforms
set(COMMON_SHARED_SRC DriverContext.cc)

# FIXME: cjatin
# This is a temp hack to pass it on windows since it has a char limit for
# command line. Eventually we need to use rsp files with ninja on windows.
# But this exposes several problems with hipcc and build system on windows.
# While those are fixed, this hack should allow us to pass windows CI.
set(TEST_SRC
    hipMemcpy2DToArray.cc
    hipMemcpy2DToArray_old.cc
    hipMemcpy2DToArrayAsync.cc
    hipMemcpy2DToArrayAsync_old.cc
    hipMemcpy3D.cc
    hipMemcpy3D_old.cc
    hipMemcpy3DAsync.cc
    hipMemcpy3DAsync_old.cc
    hipMemcpyParam2D.cc
    hipMemcpyParam2DAsync.cc
    hipMemcpyParam2DAsync_old.cc
    hipMemcpy2D.cc
    hipMemcpy2D_old.cc
    hipMemcpy2DAsync.cc
    hipMemcpy2DAsync_old.cc
    hipMemcpy2DFromArray.cc
    hipMemcpy2DFromArray_old.cc
    hipMemcpy2DFromArrayAsync.cc
    hipMemcpy2DFromArrayAsync_old.cc
    hipMemcpyAtoD.cc
    hipMemcpyAtoH.cc
    hipMemcpyAtoHAsync.cc
    hipMemcpyDtoA.cc
    hipMemcpyAtoH_old.cc
    hipMemcpyHtoA.cc
    hipMemcpyHtoAAsync.cc
    hipMemcpyAtoA.cc
    hipMemcpyHtoA_old.cc
    hipMemcpyAllApiNegative.cc
    hipMemcpy_MultiThread.cc
    hipMemcpyDynamicQueueChurn.cc
    hipHostRegister.cc
    hipHostUnregister.cc
    hipHostGetFlags.cc
    hipHostGetDevicePointer.cc
    hipMallocHost.cc
    hipMemAllocHost.cc
    hipMallocManaged_MultiScenario.cc
    hipManagedMultiGpuVaConsistency.cc
    hipMemsetNegative.cc
    hipMemset.cc
    hipMemset3D.cc
    hipMemset2D.cc
    hipHostMallocTests.cc
    hipMemset3DFunctional.cc
    hipMemset3DRegressMultiThread.cc
    hipMallocManagedFlagsTst.cc
    hipMemPrefetchAsyncExtTsts.cc
    hipMemAdviseMmap.cc
    hipMallocManaged.cc
    hipMemRangeGetAttribute.cc
    hipMemRangeGetAttribute_old.cc
    hipMemCoherencyTst.cc
    hipMemsetD32.cc
    hipMemsetD16.cc
    hipMemsetD16Async.cc
    hipMemsetD32Async.cc
    hipMemsetD8Async.cc
    hipMemcpy2DArrayToArray.cc
    hipMemcpy3DBatchAsync.cc
    hipMemcpy3DWithAttributesAsync.cc
    hipMemcpyBatchAsync.cc
    hipMemcpyWithAttributesAsync.cc
    hipMemcpyBatchAsync_p2p.cc
    hipMemDiscardBatchAsync.cc
    hipMemsetD2D8.cc
    hipMemsetD2D8Async.cc
    hipMemsetD2D16.cc
    hipMemsetD2D16Async.cc
    hipMemsetD2D32.cc
    hipMemsetD2D32Async.cc
    hipMemcpy3DPeer.cc
    hipMemcpy3DPeerAsync.cc
    hipMemPoolExportPointer.cc
    hipMemPoolExportToShareableHandle.cc
    hipMemPoolImportFromShareableHandle.cc
    hipMemPoolImportPointer.cc)

if(HIP_PLATFORM MATCHES "amd")
  set(TEST_SRC
      ${TEST_SRC}
      hipMemPtrGetInfo.cc
      hipPointerGetAttributes.cc
      hipExtMallocWithFlags.cc
      hipExtMemcpyBatchAsync.cc
      hipMallocMngdMultiThread.cc
      hipMemVmm.cc
      hipArray.cc
      hipMemcpyDeviceToDeviceNoCU.cc
      hipGetProcAddressMemoryApis.cc
      hipGetSymbolMissingFromCodeObject.cc
      # Will be enabled for NVIDIA after fix for SWDEV-551244
      hipMemPrefetchAsync_v2.cc
      hipMemAdvise_v2.cc)
  if(UNIX)
    # Should be compiled for NVIDIA as well after EXSWHTEC-346 is addressed
    # For windows build error occurs undefined symbol: hipPointerSetAttribute
    set(TEST_SRC ${TEST_SRC} hipPointerSetAttribute.cc)
    # The blit program cache is used by the HIP runtime on Linux only.
    set(TEST_SRC ${TEST_SRC} hipBlitProgramCache.cc)
  endif()
endif()
set(TEST_SRC ${TEST_SRC} hipGetSymbolSizeAddress.cc)

hip_add_exe_to_target(NAME MemoryTest1
  TEST_SRC ${TEST_SRC}
  TEST_TARGET_NAME build_tests COMMON_SHARED_SRC ${COMMON_SHARED_SRC})

if(UNIX)
  # link libnuma for numa_available(), numa_max_node(), move_pages(), etc.
  find_package(NUMA QUIET)
  if(NUMA_FOUND)
    set(NUMA "${NUMA_LIBRARIES}")
  else()
    find_library(NUMA NAMES numa REQUIRED)
    find_path(NUMA_INCLUDE_DIR NAMES numa.h)
  endif()
  if(NUMA_INCLUDE_DIR)
    target_include_directories(MemoryTest1 PRIVATE ${NUMA_INCLUDE_DIR})
  endif()
  target_link_libraries(MemoryTest1 ${NUMA})
  # link rt for shm_open/shm_unlink used by cross-platform IPC helpers
  target_link_libraries(MemoryTest1 rt)
endif()

if(HIP_PLATFORM MATCHES "amd" AND UNIX)
  set_source_files_properties(hipMemAdvise_AlignedAllocMem_Exe.cc PROPERTIES LANGUAGE HIP)
  add_executable(hipMemAdviseTstAlignedAllocMem EXCLUDE_FROM_ALL hipMemAdvise_AlignedAllocMem_Exe.cc)
  set_target_properties(hipMemAdviseTstAlignedAllocMem PROPERTIES LINKER_LANGUAGE HIP)
  add_dependencies(MemoryTest1 hipMemAdviseTstAlignedAllocMem)
  set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS hipMemAdviseTstAlignedAllocMem)
  target_link_libraries(hipMemAdviseTstAlignedAllocMem hip::host hip::device)

  # Helper spawned by Unit_hipHostRegister_SharedLockDeviceSubset to exercise
  # hipHostRegister's multi-device shared-lock path under a restricted
  # HIP_VISIBLE_DEVICES subset (see hipHostRegister.cc).
  set_source_files_properties(hipHostRegisterSharedLockSubset_Exe.cc PROPERTIES LANGUAGE HIP)
  add_executable(hipHostRegisterSharedLockSubset_Exe EXCLUDE_FROM_ALL
    hipHostRegisterSharedLockSubset_Exe.cc)
  set_target_properties(hipHostRegisterSharedLockSubset_Exe PROPERTIES LINKER_LANGUAGE HIP)
  add_dependencies(MemoryTest1 hipHostRegisterSharedLockSubset_Exe)
  set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS hipHostRegisterSharedLockSubset_Exe)
  target_link_libraries(hipHostRegisterSharedLockSubset_Exe hip::host hip::device)

  # Helper spawned by the Unit_BlitProgramCache tests with the blit program cache in a
  # directory of its own, to use the runtime's blit kernels whether they are built from
  # source or come from the cache (see hipBlitProgramCache.cc).
  set_source_files_properties(hipBlitProgramCache_Exe.cc PROPERTIES LANGUAGE HIP)
  add_executable(hipBlitProgramCache_Exe EXCLUDE_FROM_ALL hipBlitProgramCache_Exe.cc)
  set_target_properties(hipBlitProgramCache_Exe PROPERTIES LINKER_LANGUAGE HIP)
  add_dependencies(MemoryTest1 hipBlitProgramCache_Exe)
  set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS hipBlitProgramCache_Exe)
  target_link_libraries(hipBlitProgramCache_Exe hip::host hip::device)
endif()

set(TEST_SRC
    hipMemcpyFromSymbol.cc
    hipPtrGetAttribute.cc
    hipMemPoolApi.cc
    hipDeviceGetMemPool.cc
    hipDeviceSetMemPool.cc
    hipMemPoolSetGetAccess.cc
    hipMemPoolSetGetAttribute.cc
    hipMemPoolCreate.cc
    hipMemPoolDestroy.cc
    hipMemPoolMaxAlloc.cc
    hipMemPoolTrimTo.cc
    hipMallocFromPoolAsync.cc
    hipMemcpyPeer.cc
    hipMemcpyPeerAsync.cc
    hipMemcpyPeerAsync_old.cc
    hipMemcpyWithStream_old.cc
    hipMemcpyWithStream.cc
    hipMemcpyWithStreamMultiThread.cc
    hipMemsetAsyncAndKernel.cc
    hipMemset2DAsyncMultiThreadAndKernel.cc
    hipMemcpyDtoD.cc
    hipMemcpyDtoDAsync.cc
    hipMemcpyLargeD2D.cc
    hipMemcpyLarge.cc
    hipHostMalloc.cc
    hipMemcpy_EdgeCases.cc
    hipMemcpy_derivatives.cc
    hipMemcpyAsync.cc
    hipMemcpyAsync_old.cc
    hipMemcpyAsync_derivatives.cc
    hipMemsetFunctional.cc
    hipMalloc.cc
    hipMallocPitch.cc
    hipMalloc3D.cc
    hipMalloc3DArray.cc
    hipArray3DCreate.cc
    hipArrayMaxExtentCopy.cc
    hipDrvMemcpy3D.cc
    hipDrvMemcpy3D_old.cc
    hipDrvMemcpy3DAsync.cc
    hipDrvMemcpy3DAsync_old.cc
    hipPointerGetAttribute.cc
    hipDrvPtrGetAttributes.cc
    hipMemPrefetchAsync.cc
    hipMemPrefetchBatchAsync.cc
    hipMemGetInfo.cc
    hipFree.cc
    hipFreeArray.cc
    hipHostFree.cc
    hipMemcpySync.cc
    hipMemsetSync.cc
    hipMemsetAsync.cc
    hipMemAdvise_old.cc
    hipMemAdvise.cc
    hipMemRangeGetAttributes.cc
    hipFreeAsync.cc
    hipFreeHost.cc
    hipMallocAsync.cc
    hipStreamAttachMemAsync.cc
    hipMemGetAddressRange.cc
    hipMallocMipmappedArray.cc
    hipFreeMipmappedArray.cc
    hipMipmappedArrayMemoryLeak.cc
    hipHostAlloc.cc
    hipMemSetMemPool.cc
    hipMemGetMemPool.cc
    hipMemGetDefaultMemPool.cc
    hipArrayGetSparseProperties.cc)

if(HIP_PLATFORM MATCHES "amd")
  set(TEST_SRC
      ${TEST_SRC}
      # Test below currently doesn't work on NVIDIA, will update based on ticket response
      hipDrvMemcpy2DUnaligned.cc
      # Uses hipDrvMemcpy2DUnaligned
      hipMemcpy2DLarge.cc
      hipArrayGetPlane.cc
      # Below 3 tests should be compiled for NVIDIA as well after EXSWHTEC-349 is addressed
      hipArrayGetInfo.cc
      hipArrayGetDescriptor.cc
      hipArray3DGetDescriptor.cc
      # cudaArrayGetMemoryRequirements only accepts arrays created with cudaArrayDeferredMapping,
      # which HIP does not have
      hipArrayGetMemoryRequirements.cc)
endif()

set(NOT_FOR_gfx90a_AND_ABOVE_TEST hipMallocArray.cc hipArrayCreate.cc) # tests not for gfx90a+
set(gfx90a_AND_ABOVE_TARGETS gfx90a gfx942 gfx950)
function(CheckRejectedArchs OFFLOAD_ARCH_STR_LOCAL)
  set(ARCH_CHECK -1 PARENT_SCOPE)
  set(NOT_GFX90a -1)
  set(GFX90a -1)
  string(REGEX MATCHALL "--offload-arch=gfx[0-9a-z]+" OFFLOAD_ARCH_LIST ${OFFLOAD_ARCH_STR_LOCAL})
  foreach(OFFLOAD_ARCH IN LISTS OFFLOAD_ARCH_LIST)
    string(REGEX MATCHALL "--offload-arch=(gfx[0-9a-z]+)" matches ${OFFLOAD_ARCH})
    if (CMAKE_MATCH_COUNT EQUAL 1)
      if (CMAKE_MATCH_1 IN_LIST gfx90a_AND_ABOVE_TARGETS)
        set(GFX90a 1)
      else()
        set(NOT_GFX90a 1)
      endif()         # CMAKE_MATCH_1
    endif()        # CMAKE_MATCH_COUNT
  endforeach()   # OFFLOAD_ARCH_LIST
  if (${NOT_GFX90a} EQUAL -1 AND ${GFX90a} EQUAL 1)
    set(ARCH_CHECK 1 PARENT_SCOPE)
  endif()
endfunction()  # CheckAcceptedArchs
if(HIP_PLATFORM MATCHES "amd")
  if (DEFINED OFFLOAD_ARCH_STR)
    CheckRejectedArchs(${OFFLOAD_ARCH_STR})
  elseif(DEFINED $ENV{HCC_AMDGPU_TARGET})
    CheckRejectedArchs($ENV{HCC_AMDGPU_TARGET})
  else()
    set(ARCH_CHECK -1)
  endif()
  if(${ARCH_CHECK} EQUAL -1)
    message(STATUS "Adding test: ${NOT_FOR_gfx90a_AND_ABOVE_TEST}")
    set(TEST_SRC ${TEST_SRC} ${NOT_FOR_gfx90a_AND_ABOVE_TEST})
  endif()
else()
  set(TEST_SRC ${TEST_SRC} ${NOT_FOR_gfx90a_AND_ABOVE_TEST})
endif()

hip_add_exe_to_target(NAME MemoryTest2
  TEST_SRC ${TEST_SRC}
  TEST_TARGET_NAME build_tests COMMON_SHARED_SRC ${COMMON_SHARED_SRC})

if(HIP_PLATFORM MATCHES "amd" AND UNIX)
  # Helper spawned by Unit_hipMemGetInfo_ConsistentAcrossConcurrentInit (ROCM-35934). Separate
  # process because it re-execs itself once per concurrent reader.
  set_source_files_properties(hipMemGetInfo_ConcurrentInit_Exe.cc PROPERTIES LANGUAGE HIP)
  add_executable(hipMemGetInfoConcurrentInit EXCLUDE_FROM_ALL hipMemGetInfo_ConcurrentInit_Exe.cc)
  set_target_properties(hipMemGetInfoConcurrentInit PROPERTIES LINKER_LANGUAGE HIP)
  add_dependencies(MemoryTest2 hipMemGetInfoConcurrentInit)
  if(TARGET hipMemGetInfo)  # STANDALONE_TESTS per-file target
    add_dependencies(hipMemGetInfo hipMemGetInfoConcurrentInit)
  endif()

  # The probe reads a figure the whole device shares, so a test allocating beside it changes
  # what is being measured. Catch2 registers tests by appending its discovery script to
  # TEST_INCLUDE_FILES; appending after it leaves the test defined by the time this runs.
  set(HIP_MEM_GET_INFO_SERIAL "${CMAKE_CURRENT_BINARY_DIR}/hipMemGetInfoConcurrentInit_serial.cmake")
  file(WRITE "${HIP_MEM_GET_INFO_SERIAL}"
       "set_tests_properties(Unit_hipMemGetInfo_ConsistentAcrossConcurrentInit\n"
       "                     PROPERTIES RUN_SERIAL TRUE)\n")
  set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${HIP_MEM_GET_INFO_SERIAL}")
  # The packaged test tree is assembled from the global property instead, so it needs the same
  # script, and after the memory discovery scripts for the same reason.
  set_property(GLOBAL APPEND PROPERTY G_INSTALL_CTEST_INCLUDE_FILES "${HIP_MEM_GET_INFO_SERIAL}")
  set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS hipMemGetInfoConcurrentInit)
  target_link_libraries(hipMemGetInfoConcurrentInit hip::host hip::device)
endif()

if(HIP_PLATFORM MATCHES "amd")
  set(TEST_SRC
  inlineVar.cc
  memoryCommon.cc
)

  #hip_add_exe_to_target(NAME InlineVarTest
  #  TEST_SRC ${TEST_SRC}
  #  TEST_TARGET_NAME build_tests COMMON_SHARED_SRC ${COMMON_SHARED_SRC})
  #
  #  set_target_properties(InlineVarTest PROPERTIES COMPILE_FLAGS -fgpu-rdc)
  #  set_target_properties(InlineVarTest PROPERTIES LINK_FLAGS -fgpu-rdc)
endif()

set(TEST_SRC
  hipSVMTestByteGranularity.cpp
  hipSVMTestFineGrainMemoryConsistency.cpp
  hipSVMTestFineGrainSyncBuffers.cpp
  hipSVMTestSharedAddressSpaceFineGrain.cpp
)

hip_add_exe_to_target(NAME SVMAtomicTest
  TEST_SRC ${TEST_SRC}
  TEST_TARGET_NAME build_tests COMMON_SHARED_SRC ${COMMON_SHARED_SRC})

# The 1.5 GiB __device__ symbol is allocated on the device when its code object loads, so these
# tests have their own executable rather than adding that to every test in MemoryTest1 or 2.
hip_add_exe_to_target(NAME MemorySymbolLargeTest
  TEST_SRC hipMemcpySymbolLarge.cc
  TEST_TARGET_NAME build_tests COMMON_SHARED_SRC ${COMMON_SHARED_SRC})

target_link_libraries(SVMAtomicTest hip::host hip::device)
target_link_libraries(MemorySymbolLargeTest hip::host hip::device)
target_link_libraries(MemoryTest1 hip::host hip::device)
target_link_libraries(MemoryTest2 hip::host hip::device)
if(HIP_PLATFORM MATCHES "nvidia")
  set_target_properties(SVMAtomicTest PROPERTIES COMPILE_FLAGS -arch=compute_75)
  set_target_properties(MemoryTest1 PROPERTIES COMPILE_FLAGS -arch=compute_75)
  set_target_properties(MemoryTest2 PROPERTIES COMPILE_FLAGS -arch=compute_75)
endif()
