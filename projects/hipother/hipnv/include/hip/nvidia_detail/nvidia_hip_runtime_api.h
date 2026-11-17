/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef HIP_INCLUDE_HIP_NVIDIA_DETAIL_HIP_RUNTIME_API_H
#define HIP_INCLUDE_HIP_NVIDIA_DETAIL_HIP_RUNTIME_API_H

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>

#include <driver_types.h>
#include <stdio.h>

#define CUDA_9000 9000
#define CUDA_10000 10000
#define CUDA_10010 10010
#define CUDA_10020 10020
#define CUDA_11000 11000
#define CUDA_11010 11010
#define CUDA_11020 11020
#define CUDA_11030 11030
#define CUDA_11040 11040
#define CUDA_11060 11060
#define CUDA_12000 12000
#define CUDA_12020 12020
#define CUDA_12030 12030
#define CUDA_12080 12080
#define CUDA_12090 12090
#define CUDA_13000 13000
#define CUDA_13010 13010
#define CUDA_13020 13020
#define CUDA_13030 13030
#define CUDA_13050 13050

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __cplusplus
#define __dparm(x) = x
#else
#define __dparm(x)
#endif

// Add Deprecated Support for CUDA Mapped HIP APIs
#if defined(__DOXYGEN_ONLY__) || defined(HIP_ENABLE_DEPRECATED)
#define __HIP_DEPRECATED
#elif defined(_MSC_VER)
#define __HIP_DEPRECATED __declspec(deprecated)
#elif defined(__GNUC__)
#define __HIP_DEPRECATED __attribute__((deprecated))
#else
#define __HIP_DEPRECATED
#endif

// Add Deprecated Support for CUDA Mapped HIP APIs
#if defined(__DOXYGEN_ONLY__) || defined(HIP_ENABLE_DEPRECATED)
#define __HIP_DEPRECATED_MSG(msg)
#elif defined(_MSC_VER)
#define __HIP_DEPRECATED_MSG(msg) __declspec(deprecated(msg))
#elif defined(__GNUC__)
#define __HIP_DEPRECATED_MSG(msg) __attribute__((deprecated(msg)))
#else
#define __HIP_DEPRECATED_MSG(msg)
#endif

// TODO -move to include/hip_runtime_api.h as a common implementation.
/**
 * Memory copy types
 *
 */
typedef enum cudaMemcpyKind hipMemcpyKind;
#define hipMemcpyHostToHost cudaMemcpyHostToHost
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipMemcpyDeviceToDeviceNoCU cudaMemcpyDeviceToDevice
#define hipMemcpyDefault cudaMemcpyDefault

typedef enum hipMemoryAdvise {
  hipMemAdviseSetReadMostly,
  hipMemAdviseUnsetReadMostly,
  hipMemAdviseSetPreferredLocation,
  hipMemAdviseUnsetPreferredLocation,
  hipMemAdviseSetAccessedBy,
  hipMemAdviseUnsetAccessedBy
} hipMemoryAdvise;

// hipDataType
#define hipDataType cudaDataType
#define HIP_R_16F CUDA_R_16F
#define HIP_C_16F CUDA_C_16F
#define HIP_R_16BF CUDA_R_16BF
#define HIP_C_16BF CUDA_C_16BF
#define HIP_R_32F CUDA_R_32F
#define HIP_C_32F CUDA_C_32F
#define HIP_R_64F CUDA_R_64F
#define HIP_C_64F CUDA_C_64F
#define HIP_R_4I CUDA_R_4I
#define HIP_C_4I CUDA_C_4I
#define HIP_R_4U CUDA_R_4U
#define HIP_C_4U CUDA_C_4U
#define HIP_R_8I CUDA_R_8I
#define HIP_C_8I CUDA_C_8I
#define HIP_R_8U CUDA_R_8U
#define HIP_C_8U CUDA_C_8U
#define HIP_R_16I CUDA_R_16I
#define HIP_C_16I CUDA_C_16I
#define HIP_R_16U CUDA_R_16U
#define HIP_C_16U CUDA_C_16U
#define HIP_R_32I CUDA_R_32I
#define HIP_C_32I CUDA_C_32I
#define HIP_R_32U CUDA_R_32U
#define HIP_C_32U CUDA_C_32U
#define HIP_R_64I CUDA_R_64I
#define HIP_C_64I CUDA_C_64I
#define HIP_R_64U CUDA_R_64U
#define HIP_C_64U CUDA_C_64U
#define HIP_R_8F_E4M3 CUDA_R_8F_E4M3
#define HIP_R_8F_E5M2 CUDA_R_8F_E5M2

// hip stream operation masks
#define STREAM_OPS_WAIT_MASK_32 0xFFFFFFFF
#define STREAM_OPS_WAIT_MASK_64 0xFFFFFFFFFFFFFFFF

// stream operation flags
#define hipStreamWaitValueGte CU_STREAM_WAIT_VALUE_GEQ
#define hipStreamWaitValueEq CU_STREAM_WAIT_VALUE_EQ
#define hipStreamWaitValueAnd CU_STREAM_WAIT_VALUE_AND
#define hipStreamWaitValueNor CU_STREAM_WAIT_VALUE_NOR
#define hipStreamWriteValueDefault CU_STREAM_WRITE_VALUE_DEFAULT

// hipLibraryPropertyType
#define hipLibraryPropertyType libraryPropertyType
#define HIP_LIBRARY_MAJOR_VERSION MAJOR_VERSION
#define HIP_LIBRARY_MINOR_VERSION MINOR_VERSION
#define HIP_LIBRARY_PATCH_LEVEL PATCH_LEVEL

#define HIP_ARRAY_DESCRIPTOR CUDA_ARRAY_DESCRIPTOR
#define HIP_ARRAY3D_DESCRIPTOR CUDA_ARRAY3D_DESCRIPTOR

// hipArray_Format
#define HIP_AD_FORMAT_UNSIGNED_INT8 CU_AD_FORMAT_UNSIGNED_INT8
#define HIP_AD_FORMAT_UNSIGNED_INT16 CU_AD_FORMAT_UNSIGNED_INT16
#define HIP_AD_FORMAT_UNSIGNED_INT32 CU_AD_FORMAT_UNSIGNED_INT32
#define HIP_AD_FORMAT_SIGNED_INT8 CU_AD_FORMAT_SIGNED_INT8
#define HIP_AD_FORMAT_SIGNED_INT16 CU_AD_FORMAT_SIGNED_INT16
#define HIP_AD_FORMAT_SIGNED_INT32 CU_AD_FORMAT_SIGNED_INT32
#define HIP_AD_FORMAT_HALF CU_AD_FORMAT_HALF
#define HIP_AD_FORMAT_FLOAT CU_AD_FORMAT_FLOAT

// hipArray_Format
#define hipArray_Format CUarray_format

inline static CUarray_format hipArray_FormatToCUarray_format(hipArray_Format format) {
  switch (format) {
    case HIP_AD_FORMAT_UNSIGNED_INT8:
      return CU_AD_FORMAT_UNSIGNED_INT8;
    case HIP_AD_FORMAT_UNSIGNED_INT16:
      return CU_AD_FORMAT_UNSIGNED_INT16;
    case HIP_AD_FORMAT_UNSIGNED_INT32:
      return CU_AD_FORMAT_UNSIGNED_INT32;
    case HIP_AD_FORMAT_SIGNED_INT8:
      return CU_AD_FORMAT_SIGNED_INT8;
    case HIP_AD_FORMAT_SIGNED_INT16:
      return CU_AD_FORMAT_SIGNED_INT16;
    case HIP_AD_FORMAT_SIGNED_INT32:
      return CU_AD_FORMAT_SIGNED_INT32;
    case HIP_AD_FORMAT_HALF:
      return CU_AD_FORMAT_HALF;
    case HIP_AD_FORMAT_FLOAT:
      return CU_AD_FORMAT_FLOAT;
    default:
      return CU_AD_FORMAT_UNSIGNED_INT8;
  }
}

#define HIP_TR_ADDRESS_MODE_WRAP CU_TR_ADDRESS_MODE_WRAP
#define HIP_TR_ADDRESS_MODE_CLAMP CU_TR_ADDRESS_MODE_CLAMP
#define HIP_TR_ADDRESS_MODE_MIRROR CU_TR_ADDRESS_MODE_MIRROR
#define HIP_TR_ADDRESS_MODE_BORDER CU_TR_ADDRESS_MODE_BORDER

// HIPAddress_mode
#define HIPaddress_mode CUaddress_mode

inline static CUaddress_mode hipAddress_modeToCUaddress_mode(HIPaddress_mode mode) {
  switch (mode) {
    case HIP_TR_ADDRESS_MODE_WRAP:
      return CU_TR_ADDRESS_MODE_WRAP;
    case HIP_TR_ADDRESS_MODE_CLAMP:
      return CU_TR_ADDRESS_MODE_CLAMP;
    case HIP_TR_ADDRESS_MODE_MIRROR:
      return CU_TR_ADDRESS_MODE_MIRROR;
    case HIP_TR_ADDRESS_MODE_BORDER:
      return CU_TR_ADDRESS_MODE_BORDER;
    default:
      return CU_TR_ADDRESS_MODE_WRAP;
  }
}

#define HIP_TR_FILTER_MODE_POINT CU_TR_FILTER_MODE_POINT
#define HIP_TR_FILTER_MODE_LINEAR CU_TR_FILTER_MODE_LINEAR

// hipFilter_mode
#define hipFilter_mode CUfilter_mode

inline static CUfilter_mode hipFilter_mode_enumToCUfilter_mode(hipFilter_mode mode) {
  switch (mode) {
    case HIP_TR_FILTER_MODE_POINT:
      return CU_TR_FILTER_MODE_POINT;
    case HIP_TR_FILTER_MODE_LINEAR:
      return CU_TR_FILTER_MODE_LINEAR;
    default:
      return CU_TR_FILTER_MODE_POINT;
  }
}

// hipResourcetype
#define HIP_RESOURCE_TYPE_ARRAY CU_RESOURCE_TYPE_ARRAY
#define HIP_RESOURCE_TYPE_MIPMAPPED_ARRAY CU_RESOURCE_TYPE_MIPMAPPED_ARRAY
#define HIP_RESOURCE_TYPE_LINEAR CU_RESOURCE_TYPE_LINEAR
#define HIP_RESOURCE_TYPE_PITCH2D CU_RESOURCE_TYPE_PITCH2D

// hipResourcetype
#define hipResourcetype CUresourcetype

inline static CUresourcetype hipResourcetype_enumToCUresourcetype(hipResourcetype resType) {
  switch (resType) {
    case HIP_RESOURCE_TYPE_ARRAY:
      return CU_RESOURCE_TYPE_ARRAY;
    case HIP_RESOURCE_TYPE_MIPMAPPED_ARRAY:
      return CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
    case HIP_RESOURCE_TYPE_LINEAR:
      return CU_RESOURCE_TYPE_LINEAR;
    case HIP_RESOURCE_TYPE_PITCH2D:
      return CU_RESOURCE_TYPE_PITCH2D;
    default:
      return CU_RESOURCE_TYPE_ARRAY;
  }
}

// hipStreamPerThread
#define hipStreamPerThread ((cudaStream_t)2)

// hipStreamLegacy
#define hipStreamLegacy ((cudaStream_t)1)

#define hipTexRef CUtexref
typedef CUmipmappedArray hipmipmappedArray;
typedef cudaMipmappedArray_t hipMipmappedArray_t;

#define HIP_TRSA_OVERRIDE_FORMAT CU_TRSA_OVERRIDE_FORMAT
#define HIP_TRSF_READ_AS_INTEGER CU_TRSF_READ_AS_INTEGER
#define HIP_TRSF_NORMALIZED_COORDINATES CU_TRSF_NORMALIZED_COORDINATES
#define HIP_TRSF_SRGB CU_TRSF_SRGB

// hipTextureAddressMode
typedef enum cudaTextureAddressMode hipTextureAddressMode;
#define hipAddressModeWrap cudaAddressModeWrap
#define hipAddressModeClamp cudaAddressModeClamp
#define hipAddressModeMirror cudaAddressModeMirror
#define hipAddressModeBorder cudaAddressModeBorder

// hipTextureFilterMode
typedef enum cudaTextureFilterMode hipTextureFilterMode;
#define hipFilterModePoint cudaFilterModePoint
#define hipFilterModeLinear cudaFilterModeLinear

// hipTextureReadMode
typedef enum cudaTextureReadMode hipTextureReadMode;
#define hipReadModeElementType cudaReadModeElementType
#define hipReadModeNormalizedFloat cudaReadModeNormalizedFloat

// hipChannelFormatKind
typedef enum cudaChannelFormatKind hipChannelFormatKind;
#define hipChannelFormatKindSigned cudaChannelFormatKindSigned
#define hipChannelFormatKindUnsigned cudaChannelFormatKindUnsigned
#define hipChannelFormatKindFloat cudaChannelFormatKindFloat
#define hipChannelFormatKindNone cudaChannelFormatKindNone

// hipMemRangeAttribute
typedef enum cudaMemRangeAttribute hipMemRangeAttribute;
#define hipMemRangeAttributeReadMostly cudaMemRangeAttributeReadMostly
#define hipMemRangeAttributePreferredLocation cudaMemRangeAttributePreferredLocation
#define hipMemRangeAttributeAccessedBy cudaMemRangeAttributeAccessedBy
#define hipMemRangeAttributeLastPrefetchLocation cudaMemRangeAttributeLastPrefetchLocation

#if CUDA_VERSION >= CUDA_12000
typedef enum CUmemRangeHandleType_enum hipMemRangeHandleType;
#define hipMemRangeHandleTypeDmaBufFd CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD
#define hipMemRangeHandleTypeMax CU_MEM_RANGE_HANDLE_TYPE_MAX
#endif

#if CUDA_VERSION >= CUDA_12080
typedef enum CUmemRangeFlags_enum hipMemRangeFlags;
#define hipMemRangeFlagDmaBufMappingTypePcie CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE
#endif

#define hipSurfaceBoundaryMode cudaSurfaceBoundaryMode
#define hipBoundaryModeZero cudaBoundaryModeZero
#define hipBoundaryModeTrap cudaBoundaryModeTrap
#define hipBoundaryModeClamp cudaBoundaryModeClamp

// hipFuncCache
#define hipFuncCachePreferNone cudaFuncCachePreferNone
#define hipFuncCachePreferShared cudaFuncCachePreferShared
#define hipFuncCachePreferL1 cudaFuncCachePreferL1
#define hipFuncCachePreferEqual cudaFuncCachePreferEqual

// hipResourceType
#define hipResourceType cudaResourceType
#define hipResourceTypeArray cudaResourceTypeArray
#define hipResourceTypeMipmappedArray cudaResourceTypeMipmappedArray
#define hipResourceTypeLinear cudaResourceTypeLinear
#define hipResourceTypePitch2D cudaResourceTypePitch2D
//
// hipErrorNoDevice.

// hipResourceViewFormat
typedef enum cudaResourceViewFormat hipResourceViewFormat;
#define hipResViewFormatNone cudaResViewFormatNone
#define hipResViewFormatUnsignedChar1 cudaResViewFormatUnsignedChar1
#define hipResViewFormatUnsignedChar2 cudaResViewFormatUnsignedChar2
#define hipResViewFormatUnsignedChar4 cudaResViewFormatUnsignedChar4
#define hipResViewFormatSignedChar1 cudaResViewFormatSignedChar1
#define hipResViewFormatSignedChar2 cudaResViewFormatSignedChar2
#define hipResViewFormatSignedChar4 cudaResViewFormatSignedChar4
#define hipResViewFormatUnsignedShort1 cudaResViewFormatUnsignedShort1
#define hipResViewFormatUnsignedShort2 cudaResViewFormatUnsignedShort2
#define hipResViewFormatUnsignedShort4 cudaResViewFormatUnsignedShort4
#define hipResViewFormatSignedShort1 cudaResViewFormatSignedShort1
#define hipResViewFormatSignedShort2 cudaResViewFormatSignedShort2
#define hipResViewFormatSignedShort4 cudaResViewFormatSignedShort4
#define hipResViewFormatUnsignedInt1 cudaResViewFormatUnsignedInt1
#define hipResViewFormatUnsignedInt2 cudaResViewFormatUnsignedInt2
#define hipResViewFormatUnsignedInt4 cudaResViewFormatUnsignedInt4
#define hipResViewFormatSignedInt1 cudaResViewFormatSignedInt1
#define hipResViewFormatSignedInt2 cudaResViewFormatSignedInt2
#define hipResViewFormatSignedInt4 cudaResViewFormatSignedInt4
#define hipResViewFormatHalf1 cudaResViewFormatHalf1
#define hipResViewFormatHalf2 cudaResViewFormatHalf2
#define hipResViewFormatHalf4 cudaResViewFormatHalf4
#define hipResViewFormatFloat1 cudaResViewFormatFloat1
#define hipResViewFormatFloat2 cudaResViewFormatFloat2
#define hipResViewFormatFloat4 cudaResViewFormatFloat4
#define hipResViewFormatUnsignedBlockCompressed1 cudaResViewFormatUnsignedBlockCompressed1
#define hipResViewFormatUnsignedBlockCompressed2 cudaResViewFormatUnsignedBlockCompressed2
#define hipResViewFormatUnsignedBlockCompressed3 cudaResViewFormatUnsignedBlockCompressed3
#define hipResViewFormatUnsignedBlockCompressed4 cudaResViewFormatUnsignedBlockCompressed4
#define hipResViewFormatSignedBlockCompressed4 cudaResViewFormatSignedBlockCompressed4
#define hipResViewFormatUnsignedBlockCompressed5 cudaResViewFormatUnsignedBlockCompressed5
#define hipResViewFormatSignedBlockCompressed5 cudaResViewFormatSignedBlockCompressed5
#define hipResViewFormatUnsignedBlockCompressed6H cudaResViewFormatUnsignedBlockCompressed6H
#define hipResViewFormatSignedBlockCompressed6H cudaResViewFormatSignedBlockCompressed6H
#define hipResViewFormatUnsignedBlockCompressed7 cudaResViewFormatUnsignedBlockCompressed7

//! Flags that can be used with hipEventCreateWithFlags:
#define hipEventDefault cudaEventDefault
#define hipEventBlockingSync cudaEventBlockingSync
#define hipEventDisableTiming cudaEventDisableTiming
#define hipEventInterprocess cudaEventInterprocess
#define hipEventReleaseToDevice 0 /* no-op on CUDA platform */
#define hipEventReleaseToSystem 0 /* no-op on CUDA platform */

//! Flags that can be used with hipEventRecordWithFlags.
#define hipEventRecordDefault cudaEventRecordDefault
#define hipEventRecordExternal cudaEventRecordExternal

//! Flags that can be used with hipStreamWaitEvent.
#define hipEventWaitDefault cudaEventWaitDefault
#define hipEventWaitExternal cudaEventWaitExternal

#define hipHostMallocDefault cudaHostAllocDefault
#define hipHostMallocPortable cudaHostAllocPortable
#define hipHostMallocMapped cudaHostAllocMapped
#define hipHostMallocWriteCombined cudaHostAllocWriteCombined
#define hipHostMallocCoherent 0x0
#define hipHostMallocNonCoherent 0x0
#define hipMallocSignalMemory 0x0

#define hipHostAllocDefault cudaHostAllocDefault
#define hipHostAllocPortable cudaHostAllocPortable
#define hipHostAllocMapped cudaHostAllocMapped
#define hipHostAllocWriteCombined cudaHostAllocWriteCombined

#define hipMemAttachGlobal cudaMemAttachGlobal
#define hipMemAttachHost cudaMemAttachHost
#define hipMemAttachSingle cudaMemAttachSingle

#define hipHostRegisterDefault cudaHostRegisterDefault
#define hipHostRegisterPortable cudaHostRegisterPortable
#define hipHostRegisterMapped cudaHostRegisterMapped
#define hipHostRegisterIoMemory cudaHostRegisterIoMemory
#define hipHostRegisterReadOnly cudaHostRegisterReadOnly

#define HIP_LAUNCH_PARAM_BUFFER_POINTER CU_LAUNCH_PARAM_BUFFER_POINTER
#define HIP_LAUNCH_PARAM_BUFFER_SIZE CU_LAUNCH_PARAM_BUFFER_SIZE
#define HIP_LAUNCH_PARAM_END CU_LAUNCH_PARAM_END
#define hipLimitPrintfFifoSize cudaLimitPrintfFifoSize
#define hipLimitMallocHeapSize cudaLimitMallocHeapSize
#define hipLimitStackSize cudaLimitStackSize
#define hipLimitPersistingL2CacheSize cudaLimitPersistingL2CacheSize
#define hipIpcMemLazyEnablePeerAccess cudaIpcMemLazyEnablePeerAccess

#define hipOccupancyDefault cudaOccupancyDefault
#define hipOccupancyDisableCachingOverride cudaOccupancyDisableCachingOverride

#if CUDA_VERSION < 13000
#define hipCooperativeLaunchMultiDeviceNoPreSync cudaCooperativeLaunchMultiDeviceNoPreSync
#define hipCooperativeLaunchMultiDeviceNoPostSync cudaCooperativeLaunchMultiDeviceNoPostSync
#else
// Runtime API flags removed in CUDA 13+, use the driver API equivalents
#define hipCooperativeLaunchMultiDeviceNoPreSync                                                   \
  CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_PRE_LAUNCH_SYNC
#define hipCooperativeLaunchMultiDeviceNoPostSync                                                  \
  CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_POST_LAUNCH_SYNC
#endif

// enum CUjit_option redefines
#define HIPRTC_JIT_MAX_REGISTERS CU_JIT_MAX_REGISTERS
#define HIPRTC_JIT_THREADS_PER_BLOCK CU_JIT_THREADS_PER_BLOCK
#define HIPRTC_JIT_WALL_TIME CU_JIT_WALL_TIME
#define HIPRTC_JIT_INFO_LOG_BUFFER CU_JIT_INFO_LOG_BUFFER
#define HIPRTC_JIT_INFO_LOG_BUFFER_SIZE_BYTES CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES
#define HIPRTC_JIT_ERROR_LOG_BUFFER CU_JIT_ERROR_LOG_BUFFER
#define HIPRTC_JIT_ERROR_LOG_BUFFER_SIZE_BYTES CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
#define HIPRTC_JIT_OPTIMIZATION_LEVEL CU_JIT_OPTIMIZATION_LEVEL
#define HIPRTC_JIT_TARGET_FROM_HIPCONTEXT CU_JIT_TARGET_FROM_CUCONTEXT
#define HIPRTC_JIT_TARGET CU_JIT_TARGET
#define HIPRTC_JIT_FALLBACK_STRATEGY CU_JIT_FALLBACK_STRATEGY
#define HIPRTC_JIT_GENERATE_DEBUG_INFO CU_JIT_GENERATE_DEBUG_INFO
#define HIPRTC_JIT_LOG_VERBOSE CU_JIT_LOG_VERBOSE
#define HIPRTC_JIT_GENERATE_LINE_INFO CU_JIT_GENERATE_LINE_INFO
#define HIPRTC_JIT_CACHE_MODE CU_JIT_CACHE_MODE
#define HIPRTC_JIT_NEW_SM3X_OPT CU_JIT_NEW_SM3X_OPT
#define HIPRTC_JIT_FAST_COMPILE CU_JIT_FAST_COMPILE
#define HIPRTC_JIT_NUM_OPTIONS CU_JIT_NUM_OPTIONS

#define hipJitOptionMaxRegisters CU_JIT_MAX_REGISTERS
#define hipJitOptionThreadsPerBlock CU_JIT_THREADS_PER_BLOCK
#define hipJitOptionWallTime CU_JIT_WALL_TIME
#define hipJitOptionInfoLogBuffer CU_JIT_INFO_LOG_BUFFER
#define hipJitOptionInfoLogBufferSizeBytes CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES
#define hipJitOptionErrorLogBuffer CU_JIT_ERROR_LOG_BUFFER
#define hipJitOptionErrorLogBufferSizeBytes CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
#define hipJitOptionOptimizationLevel CU_JIT_OPTIMIZATION_LEVEL
#define hipJitOptionTargetFromContext CU_JIT_TARGET_FROM_CUCONTEXT
#define hipJitOptionTarget CU_JIT_TARGET
#define hipJitOptionFallbackStrategy CU_JIT_FALLBACK_STRATEGY
#define hipJitOptionGenerateDebugInfo CU_JIT_GENERATE_DEBUG_INFO
#define hipJitOptionLogVerbose CU_JIT_LOG_VERBOSE
#define hipJitOptionGenerateLineInfo CU_JIT_GENERATE_LINE_INFO
#define hipJitOptionCacheMode CU_JIT_CACHE_MODE
#define hipJitOptionSm3xOpt CU_JIT_NEW_SM3X_OPT
#define hipJitOptionFastCompile CU_JIT_FAST_COMPILE
#define hipJitOptionGlobalSymbolNames CU_JIT_GLOBAL_SYMBOL_NAMES
#define hipJitOptionGlobalSymbolAddresses CU_JIT_GLOBAL_SYMBOL_ADDRESSES
#define hipJitOptionGlobalSymbolCount CU_JIT_GLOBAL_SYMBOL_COUNT
#define hipJitOptionLto CU_JIT_LTO
#define hipJitOptionFtz CU_JIT_FTZ
#define hipJitOptionPrecDiv CU_JIT_PREC_DIV
#define hipJitOptionPrecSqrt CU_JIT_PREC_SQRT
#define hipJitOptionFma CU_JIT_FMA
#define hipJitOptionPositionIndependentCode CU_JIT_POSITION_INDEPENDENT_CODE
#define hipJitOptionMinCTAPerSM CU_JIT_MIN_CTA_PER_SM
#define hipJitOptionMaxThreadsPerBlock CU_JIT_MAX_THREADS_PER_BLOCK
#define hipJitOptionOverrideDirectiveValues CU_JIT_OVERRIDE_DIRECTIVE_VALUES
#define hipJitOptionNumOptions CU_JIT_NUM_OPTIONS
#define hipJitInputCubin CU_JIT_INPUT_CUBIN
#define hipJitInputPtx CU_JIT_INPUT_PTX
#define hipJitInputFatBinary CU_JIT_INPUT_FATBINARY
#define hipJitInputObject CU_JIT_INPUT_OBJECT
#define hipJitInputLibrary CU_JIT_INPUT_LIBRARY
#define hipJitInputNvvm CU_JIT_INPUT_NVVM
#define hipJitNumInputTypes CU_JIT_NUM_INPUT_TYPES

typedef cudaEvent_t hipEvent_t;
typedef cudaStream_t hipStream_t;
typedef cudaIpcEventHandle_t hipIpcEventHandle_t;
typedef cudaIpcMemHandle_t hipIpcMemHandle_t;
typedef enum cudaLimit hipLimit_t;
typedef enum cudaFuncAttribute hipFuncAttribute;
typedef enum cudaFuncCache hipFuncCache_t;
typedef CUcontext hipCtx_t;
typedef cudaExecutionContext_t hipExecutionCtx_t;
typedef cudaDevResourceDesc_t hipDevResourceDesc_t;
typedef cudaDevResource hipDevResource;
typedef cudaDevSmResourceGroupParams hipDevSmResourceGroupParams;
typedef cudaDevResourceType hipDevResourceType;
#define hipDevResourceTypeInvalid cudaDevResourceTypeInvalid
#define hipDevResourceTypeSm cudaDevResourceTypeSm
#define hipDevResourceTypeWorkqueueConfig cudaDevResourceTypeWorkqueueConfig
#define hipDevResourceTypeWorkqueue cudaDevResourceTypeWorkqueue
#define hipDevSmResourceGroupDefault cudaDevSmResourceGroupDefault
#define hipDevSmResourceGroupBackfill cudaDevSmResourceGroupBackfill
#define hipDevSmResourceSplitIgnoreSmCoscheduling cudaDevSmResourceSplitIgnoreSmCoscheduling
#define hipDevSmResourceSplitMaxPotentialClusterSize cudaDevSmResourceSplitMaxPotentialClusterSize
#define hipDevWorkqueueConfigScopeDeviceCtx cudaDevWorkqueueConfigScopeDeviceCtx
#define hipDevWorkqueueConfigScopeGreenCtxBalanced cudaDevWorkqueueConfigScopeGreenCtxBalanced
typedef enum cudaDevSmResourceGroup_flags hipDevSmResourceGroup_flags;
typedef enum cudaDevSmResourceSplitByCount_flags hipDevSmResourceSplitByCount_flags;
typedef enum cudaDevWorkqueueConfigScope hipDevWorkqueueConfigScope;
typedef cudaDevSmResource hipDevSmResource;
typedef cudaDevWorkqueueConfigResource hipDevWorkqueueConfigResource;
typedef cudaDevWorkqueueResource hipDevWorkqueueResource;
typedef enum cudaSharedMemConfig hipSharedMemConfig;
typedef CUfunc_cache hipFuncCache;
typedef CUjitInputType hipJitInputType;
typedef CUjit_option hipJitOption;
typedef CUlibraryOption hipLibraryOption;
typedef CUdevice hipDevice_t;
typedef enum cudaDeviceP2PAttr hipDeviceP2PAttr;
#define hipDevP2PAttrPerformanceRank cudaDevP2PAttrPerformanceRank
#define hipDevP2PAttrAccessSupported cudaDevP2PAttrAccessSupported
#define hipDevP2PAttrNativeAtomicSupported cudaDevP2PAttrNativeAtomicSupported
#define hipDevP2PAttrHipArrayAccessSupported cudaDevP2PAttrCudaArrayAccessSupported
#define hipFuncAttributeMaxDynamicSharedMemorySize cudaFuncAttributeMaxDynamicSharedMemorySize
#define hipFuncAttributePreferredSharedMemoryCarveout cudaFuncAttributePreferredSharedMemoryCarveout
#define hipFuncAttributeClusterDimMustBeSet cudaFuncAttributeClusterDimMustBeSet
#define hipFuncAttributeRequiredClusterWidth cudaFuncAttributeRequiredClusterWidth
#define hipFuncAttributeRequiredClusterHeight cudaFuncAttributeRequiredClusterHeight
#define hipFuncAttributeRequiredClusterDepth cudaFuncAttributeRequiredClusterDepth
#define hipFuncAttributeNonPortableClusterSizeAllowed cudaFuncAttributeNonPortableClusterSizeAllowed
#define hipFuncAttributeClusterSchedulingPolicyPreference                                          \
  cudaFuncAttributeClusterSchedulingPolicyPreference
#define hipFuncAttributeMax cudaFuncAttributeMax

#define hipLibraryHostUniversalFunctionAndDataTable                                                \
  CU_LIBRARY_HOST_UNIVERSAL_FUNCTION_AND_DATA_TABLE
#define hipLibraryBinaryIsPreserved CU_LIBRARY_BINARY_IS_PRESERVED

typedef CUlinkState hipLinkState_t;
typedef CUmodule hipModule_t;
typedef CUfunction hipFunction_t;
typedef CUdeviceptr hipDeviceptr_t;
typedef CUlibrary hipLibrary_t;
typedef CUkernel hipKernel_t;
typedef struct cudaArray* hipArray_t;
typedef struct cudaArray* hipArray_const_t;
typedef struct cudaFuncAttributes hipFuncAttributes;
typedef struct cudaLaunchParams hipLaunchParams;
typedef CUDA_LAUNCH_PARAMS hipFunctionLaunchParams;
typedef cudaArrayMemoryRequirements hipArrayMemoryRequirements;
typedef struct cudaArraySparseProperties hipArraySparseProperties;
#define hipArraySparsePropertiesSingleMipTail cudaArraySparsePropertiesSingleMipTail
#define hipFunction_attribute CUfunction_attribute
#define hipPointer_attribute CUpointer_attribute

typedef struct HIP_RESOURCE_DESC_st {
  hipResourcetype resType; /**< Resource type */
  union {
    struct {
      hipArray_t hArray; /**< HIP array */
    } array;
    struct {
      hipMipmappedArray_t hMipmappedArray; /**< HIP mipmapped array */
    } mipmap;
    struct {
      hipDeviceptr_t devPtr;    /**< Device pointer */
      hipArray_Format format;   /**< Array format */
      unsigned int numChannels; /**< Channels per array element */
      size_t sizeInBytes;       /**< Size in bytes */
    } linear;
    struct {
      hipDeviceptr_t devPtr;    /**< Device pointer */
      hipArray_Format format;   /**< Array format */
      unsigned int numChannels; /**< Channels per array element */
      size_t width;             /**< Width of the array in elements */
      size_t height;            /**< Height of the array in elements */
      size_t pitchInBytes;      /**< Pitch between two rows in bytes */
    } pitch2D;
    struct {
      int reserved[32];
    } reserved;
  } res;
  unsigned int flags; /**< Flags (must be zero) */
} HIP_RESOURCE_DESC;

static inline void hipResourceDesTocudaResourceDes(CUDA_RESOURCE_DESC* a,
                                                   const HIP_RESOURCE_DESC* p) {
  switch (p->resType) {
    case HIP_RESOURCE_TYPE_ARRAY:
      a->resType = CU_RESOURCE_TYPE_ARRAY;
    case HIP_RESOURCE_TYPE_MIPMAPPED_ARRAY:
      a->resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
    case HIP_RESOURCE_TYPE_LINEAR:
      a->resType = CU_RESOURCE_TYPE_LINEAR;
    case HIP_RESOURCE_TYPE_PITCH2D:
      a->resType = CU_RESOURCE_TYPE_PITCH2D;
    default:
      a->resType = CU_RESOURCE_TYPE_ARRAY;
  }
  a->res.array.hArray = (CUarray)p->res.array.hArray;
  a->res.mipmap.hMipmappedArray = (CUmipmappedArray)p->res.mipmap.hMipmappedArray;
  a->res.linear.devPtr = p->res.linear.devPtr;
  a->res.linear.format = p->res.linear.format;
  a->res.linear.numChannels = p->res.linear.numChannels;
  a->res.linear.sizeInBytes = p->res.linear.sizeInBytes;
  a->res.pitch2D.devPtr = p->res.pitch2D.devPtr;
  a->res.pitch2D.numChannels = p->res.pitch2D.numChannels;
  a->res.pitch2D.format = p->res.pitch2D.format;
  a->res.pitch2D.width = p->res.pitch2D.width;
  a->res.pitch2D.height = p->res.pitch2D.height;
  a->res.pitch2D.pitchInBytes = p->res.pitch2D.pitchInBytes;
  a->flags = p->flags;
}

/** Operations for hipStreamBatchMemOp*/
typedef enum hipStreamBatchMemOpType {
  hipStreamMemOpWaitValue32 = 0x1,
  hipStreamMemOpWriteValue32 = 0x2,
  hipStreamMemOpWaitValue64 = 0x4,
  hipStreamMemOpWriteValue64 = 0x5,
  hipStreamMemOpBarrier = 0x6,           ///< Currently not supported
  hipStreamMemOpFlushRemoteWrites = 0x3  ///< Currently not supported
} hipStreamBatchMemOpType;

inline static CUstreamBatchMemOpType hipStreamBatchMemOpType_enumToCUstreamBatchMemOpType(
    hipStreamBatchMemOpType memOpType) {
  switch (memOpType) {
    case hipStreamMemOpWaitValue32:
      return CU_STREAM_MEM_OP_WAIT_VALUE_32;
    case hipStreamMemOpWriteValue32:
      return CU_STREAM_MEM_OP_WRITE_VALUE_32;
    case hipStreamMemOpWaitValue64:
      return CU_STREAM_MEM_OP_WAIT_VALUE_64;
    case hipStreamMemOpWriteValue64:
      return CU_STREAM_MEM_OP_WRITE_VALUE_64;
    case hipStreamMemOpBarrier:
      return CU_STREAM_MEM_OP_BARRIER;
    case hipStreamMemOpFlushRemoteWrites:
      return CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES;
    default:
      return CU_STREAM_MEM_OP_WAIT_VALUE_32;
  }
}

typedef union hipStreamBatchMemOpParams_union {
  hipStreamBatchMemOpType operation;
  struct hipStreamMemOpWaitValueParams_t {
    hipStreamBatchMemOpType operation;
    hipDeviceptr_t address;
    union {
      uint32_t value;
      uint64_t value64;
    };
    unsigned int flags;
    hipDeviceptr_t alias;  ///< Not valid for AMD backend. Initial value is unimportant
  } waitValue;
  struct hipStreamMemOpWriteValueParams_t {
    hipStreamBatchMemOpType operation;
    hipDeviceptr_t address;
    union {
      uint32_t value;
      uint64_t value64;
    };
    unsigned int flags;
    hipDeviceptr_t alias;  ///< Not valid for AMD backend. Initial value is unimportant
  } writeValue;
  struct hipStreamMemOpFlushRemoteWritesParams_t {
    hipStreamBatchMemOpType operation;
    unsigned int flags;
  } flushRemoteWrites;  ///< Currently not supported on AMD
  struct hipStreamMemOpMemoryBarrierParams_t {
    hipStreamBatchMemOpType operation;
    unsigned int flags;
  } memoryBarrier;  ///< Currently not supported on AMD
  uint64_t pad[6];
} hipStreamBatchMemOpParams;
// hipStreamBatchMemOpType

typedef struct hipBatchMemOpNodeParams {
  hipCtx_t ctx;
  unsigned int count;
  hipStreamBatchMemOpParams* paramArray;
  unsigned int flags;
} hipBatchMemOpNodeParams;

#define hipStreamBatchMemOpType CUstreamBatchMemOpType

static inline void hipBatchMemOpParamsTocudaBatchMemOpParams(CUstreamBatchMemOpParams* a,
                                                             const hipStreamBatchMemOpParams* p,
                                                             unsigned int count) {
  for (unsigned int i = 0; i < count; i++) {
    if (p[i].waitValue.operation == hipStreamMemOpWaitValue32) {
      a[i].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
      a[i].waitValue.address = p[i].waitValue.address;
      a[i].waitValue.value = (cuuint32_t)(p[i].waitValue.value);
      a[i].waitValue.flags = p[i].waitValue.flags;
      a[i].waitValue.alias = (CUdeviceptr)(p[i].waitValue.alias);
    } else if (p[i].writeValue.operation == hipStreamMemOpWriteValue32) {
      a[i].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
      a[i].writeValue.address = p[i].writeValue.address;
      a[i].writeValue.value = (cuuint32_t)(p[i].writeValue.value);
      a[i].writeValue.flags = p[i].writeValue.flags;
      a[i].writeValue.alias = (CUdeviceptr)(p[i].writeValue.alias);
    } else if (p[i].waitValue.operation == hipStreamMemOpWaitValue64) {
      a[i].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
      a[i].waitValue.address = p[i].waitValue.address;
      a[i].waitValue.value64 = (cuuint64_t)(p[i].waitValue.value64);
      a[i].waitValue.flags = p[i].waitValue.flags;
      a[i].waitValue.alias = (CUdeviceptr)(p[i].waitValue.alias);
    } else if (p[i].writeValue.operation == hipStreamMemOpWriteValue64) {
      a[i].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
      a[i].writeValue.address = p[i].writeValue.address;
      a[i].writeValue.value64 = (cuuint64_t)(p[i].writeValue.value64);
      a[i].writeValue.flags = p[i].writeValue.flags;
      a[i].writeValue.alias = (CUdeviceptr)(p[i].writeValue.alias);
    } else if (p[i].memoryBarrier.operation == hipStreamMemOpBarrier) {
      a[i].memoryBarrier.operation = CU_STREAM_MEM_OP_BARRIER;
      a[i].memoryBarrier.flags = p[i].memoryBarrier.flags;
    } else if (p[i].flushRemoteWrites.operation == hipStreamMemOpFlushRemoteWrites) {
      a[i].flushRemoteWrites.operation = CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES;
      a[i].flushRemoteWrites.flags = p[i].flushRemoteWrites.flags;
    }
  }
}

typedef struct hip_Memcpy2D {
  size_t srcXInBytes;
  size_t srcY;
  hipMemoryType srcMemoryType;
  const void* srcHost;
  hipDeviceptr_t srcDevice;
  hipArray_t srcArray;
  size_t srcPitch;
  size_t dstXInBytes;
  size_t dstY;
  hipMemoryType dstMemoryType;
  void* dstHost;
  hipDeviceptr_t dstDevice;
  hipArray_t dstArray;
  size_t dstPitch;
  size_t WidthInBytes;
  size_t Height;
} hip_Memcpy2D;

typedef struct HIP_MEMCPY3D {
  unsigned int srcXInBytes;
  unsigned int srcY;
  unsigned int srcZ;
  unsigned int srcLOD;
  hipMemoryType srcMemoryType;
  const void* srcHost;
  hipDeviceptr_t srcDevice;
  hipArray_t srcArray;
  unsigned int srcPitch;
  unsigned int srcHeight;
  unsigned int dstXInBytes;
  unsigned int dstY;
  unsigned int dstZ;
  unsigned int dstLOD;
  hipMemoryType dstMemoryType;
  void* dstHost;
  hipDeviceptr_t dstDevice;
  hipArray_t dstArray;
  unsigned int dstPitch;
  unsigned int dstHeight;
  unsigned int WidthInBytes;
  unsigned int Height;
  unsigned int Depth;
} HIP_MEMCPY3D;

static inline void hipMemcpy3DTocudaMemcpy3D(CUDA_MEMCPY3D* a, const HIP_MEMCPY3D* p) {
  a->srcXInBytes = (size_t)p->srcXInBytes;
  a->srcY = (size_t)p->srcY;
  a->srcZ = (size_t)p->srcZ;
  a->srcLOD = (size_t)p->srcLOD;
  switch (p->srcMemoryType) {
    case hipMemoryTypeHost:
      a->srcMemoryType = CU_MEMORYTYPE_HOST;
      break;
    case hipMemoryTypeDevice:
      a->srcMemoryType = CU_MEMORYTYPE_DEVICE;
      break;
    case hipMemoryTypeArray:
      a->srcMemoryType = CU_MEMORYTYPE_ARRAY;
      break;
    default:
      a->srcMemoryType = CU_MEMORYTYPE_UNIFIED;
  }
  a->srcHost = p->srcHost;
  a->srcDevice = (CUdeviceptr)p->srcDevice;
  a->srcArray = (CUarray)p->srcArray;
  a->reserved0 = NULL;
  a->srcPitch = (size_t)p->srcPitch;
  a->srcHeight = (size_t)p->srcHeight;
  a->dstXInBytes = (size_t)p->dstXInBytes;
  a->dstY = (size_t)p->dstY;
  a->dstZ = (size_t)p->dstZ;
  a->dstLOD = (size_t)p->dstLOD;
  switch (p->dstMemoryType) {
    case hipMemoryTypeHost:
      a->dstMemoryType = CU_MEMORYTYPE_HOST;
      break;
    case hipMemoryTypeDevice:
      a->dstMemoryType = CU_MEMORYTYPE_DEVICE;
      break;
    case hipMemoryTypeArray:
      a->dstMemoryType = CU_MEMORYTYPE_ARRAY;
      break;
    default:
      a->dstMemoryType = CU_MEMORYTYPE_UNIFIED;
  }
  a->dstHost = p->dstHost;
  a->dstDevice = (CUdeviceptr)p->dstDevice;
  a->dstArray = (CUarray)p->dstArray;
  a->reserved1 = NULL;
  a->dstPitch = (size_t)p->dstPitch;
  a->dstHeight = (size_t)p->dstHeight;
  a->WidthInBytes = (size_t)p->WidthInBytes;
  a->Height = (size_t)p->Height;
  a->Depth = (size_t)p->Depth;
}

static inline void cudaMemcpy3DToHipMemcpy3D(HIP_MEMCPY3D* a, const CUDA_MEMCPY3D* p) {
  a->srcXInBytes = (unsigned int)p->srcXInBytes;
  a->srcY = (unsigned int)p->srcY;
  a->srcZ = (unsigned int)p->srcZ;
  a->srcLOD = (unsigned int)p->srcLOD;
  switch (p->srcMemoryType) {
    case CU_MEMORYTYPE_HOST:
      a->srcMemoryType = hipMemoryTypeHost;
      break;
    case CU_MEMORYTYPE_DEVICE:
      a->srcMemoryType = hipMemoryTypeDevice;
      break;
    case CU_MEMORYTYPE_ARRAY:
      a->srcMemoryType = hipMemoryTypeArray;
      break;
    default:
      a->srcMemoryType = hipMemoryTypeUnified;
  }
  a->srcHost = p->srcHost;
  a->srcDevice = (hipDeviceptr_t)p->srcDevice;
  a->srcArray = (hipArray_t)p->srcArray;
  a->srcPitch = (unsigned int)p->srcPitch;
  a->srcHeight = (unsigned int)p->srcHeight;
  a->dstXInBytes = (unsigned int)p->dstXInBytes;
  a->dstY = (unsigned int)p->dstY;
  a->dstZ = (unsigned int)p->dstZ;
  a->dstLOD = (unsigned int)p->dstLOD;
  switch (p->dstMemoryType) {
    case CU_MEMORYTYPE_HOST:
      a->dstMemoryType = hipMemoryTypeHost;
      break;
    case CU_MEMORYTYPE_DEVICE:
      a->dstMemoryType = hipMemoryTypeDevice;
      break;
    case CU_MEMORYTYPE_ARRAY:
      a->dstMemoryType = hipMemoryTypeArray;
      break;
    default:
      a->dstMemoryType = hipMemoryTypeUnified;
  }
  a->dstHost = p->dstHost;
  a->dstDevice = (hipDeviceptr_t)p->dstDevice;
  a->dstArray = (hipArray_t)p->dstArray;
  a->dstPitch = (unsigned int)p->dstPitch;
  a->dstHeight = (unsigned int)p->dstHeight;
  a->WidthInBytes = (unsigned int)p->WidthInBytes;
  a->Height = (unsigned int)p->Height;
  a->Depth = (unsigned int)p->Depth;
}

static inline void hipMemcpy2DTocudaMemcpy2D(CUDA_MEMCPY2D* a, const hip_Memcpy2D* p) {
  a->srcXInBytes = (size_t)p->srcXInBytes;
  a->srcY = (size_t)p->srcY;
  switch (p->srcMemoryType) {
    case hipMemoryTypeHost:
      a->srcMemoryType = CU_MEMORYTYPE_HOST;
      break;
    case hipMemoryTypeDevice:
      a->srcMemoryType = CU_MEMORYTYPE_DEVICE;
      break;
    case hipMemoryTypeArray:
      a->srcMemoryType = CU_MEMORYTYPE_ARRAY;
      break;
    default:
      a->srcMemoryType = CU_MEMORYTYPE_UNIFIED;
  }
  a->srcHost = p->srcHost;
  a->srcDevice = (CUdeviceptr)p->srcDevice;
  a->srcArray = (CUarray)p->srcArray;
  a->srcPitch = (size_t)p->srcPitch;
  a->dstXInBytes = (size_t)p->dstXInBytes;
  a->dstY = (size_t)p->dstY;
  switch (p->dstMemoryType) {
    case hipMemoryTypeHost:
      a->dstMemoryType = CU_MEMORYTYPE_HOST;
      break;
    case hipMemoryTypeDevice:
      a->dstMemoryType = CU_MEMORYTYPE_DEVICE;
      break;
    case hipMemoryTypeArray:
      a->dstMemoryType = CU_MEMORYTYPE_ARRAY;
      break;
    default:
      a->dstMemoryType = CU_MEMORYTYPE_UNIFIED;
  }
  a->dstHost = p->dstHost;
  a->dstDevice = (CUdeviceptr)p->dstDevice;
  a->dstArray = (CUarray)p->dstArray;
  a->dstPitch = (size_t)p->dstPitch;
  a->WidthInBytes = (size_t)p->WidthInBytes;
  a->Height = (size_t)p->Height;
}

#if CUDA_VERSION >= CUDA_12020
typedef enum cudaMemcpyFlags hipMemcpyFlags;
#define hipMemcpyFlagDefault cudaMemcpyFlagDefault
#define hipMemcpyFlagPreferOverlapWithCompute cudaMemcpyFlagPreferOverlapWithCompute

typedef enum cudaMemcpySrcAccessOrder hipMemcpySrcAccessOrder;
#define hipMemcpySrcAccessOrderInvalid cudaMemcpySrcAccessOrderInvalid
#define hipMemcpySrcAccessOrderStream cudaMemcpySrcAccessOrderStream
#define hipMemcpySrcAccessOrderDuringApiCall cudaMemcpySrcAccessOrderDuringApiCall
#define hipMemcpySrcAccessOrderAny cudaMemcpySrcAccessOrderAny
#define hipMemcpySrcAccessOrderMax cudaMemcpySrcAccessOrderMax

typedef struct cudaMemcpyAttributes hipMemcpyAttributes;
typedef enum cudaMemcpy3DOperandType hipMemcpy3DOperandType;
#define hipMemcpyOperandTypePointer cudaMemcpyOperandTypePointer
#define hipMemcpyOperandTypeArray cudaMemcpyOperandTypeArray
#define hipMemcpyOperandTypeMax cudaMemcpyOperandTypeMax

typedef struct cudaOffset3D hipOffset3D;
typedef struct cudaMemcpy3DOperand hipMemcpy3DOperand;
typedef struct cudaMemcpy3DBatchOp hipMemcpy3DBatchOp;
typedef struct cudaMemcpy3DPeerParms hipMemcpy3DPeerParms;
#endif

#define hipMemcpy3DParms cudaMemcpy3DParms
#define hipArrayDefault cudaArrayDefault
#define hipArrayLayered cudaArrayLayered
#define hipArraySurfaceLoadStore cudaArraySurfaceLoadStore
#define hipArrayCubemap cudaArrayCubemap
#define hipArrayTextureGather cudaArrayTextureGather

typedef cudaTextureObject_t hipTextureObject_t;
typedef cudaSurfaceObject_t hipSurfaceObject_t;
#define hipTextureType1D cudaTextureType1D
#define hipTextureType1DLayered cudaTextureType1DLayered
#define hipTextureType2D cudaTextureType2D
#define hipTextureType2DLayered cudaTextureType2DLayered
#define hipTextureType3D cudaTextureType3D

#define hipDeviceScheduleAuto cudaDeviceScheduleAuto
#define hipDeviceScheduleSpin cudaDeviceScheduleSpin
#define hipDeviceScheduleYield cudaDeviceScheduleYield
#define hipDeviceScheduleBlockingSync cudaDeviceScheduleBlockingSync
#define hipDeviceScheduleMask cudaDeviceScheduleMask
#define hipDeviceMapHost cudaDeviceMapHost
#define hipDeviceLmemResizeToMax cudaDeviceLmemResizeToMax
#if CUDA_VERSION >= CUDA_12000
#define hipInitDeviceFlagsAreValid cudaInitDeviceFlagsAreValid
#endif

#define hipCpuDeviceId cudaCpuDeviceId
#define hipInvalidDeviceId cudaInvalidDeviceId
typedef struct cudaExtent hipExtent;
typedef struct cudaPitchedPtr hipPitchedPtr;
typedef struct cudaPos hipPos;
#define make_hipExtent make_cudaExtent
#define make_hipPos make_cudaPos
#define make_hipPitchedPtr make_cudaPitchedPtr
// Flags that can be used with hipStreamCreateWithFlags
#define hipStreamDefault cudaStreamDefault
#define hipStreamNonBlocking cudaStreamNonBlocking

typedef cudaMemPool_t hipMemPool_t;
typedef enum cudaMemPoolAttr hipMemPoolAttr;
#define hipMemPoolReuseFollowEventDependencies cudaMemPoolReuseFollowEventDependencies
#define hipMemPoolReuseAllowOpportunistic cudaMemPoolReuseAllowOpportunistic
#define hipMemPoolReuseAllowInternalDependencies cudaMemPoolReuseAllowInternalDependencies
#define hipMemPoolAttrReleaseThreshold cudaMemPoolAttrReleaseThreshold
#define hipMemPoolAttrReservedMemCurrent cudaMemPoolAttrReservedMemCurrent
#define hipMemPoolAttrReservedMemHigh cudaMemPoolAttrReservedMemHigh
#define hipMemPoolAttrUsedMemCurrent cudaMemPoolAttrUsedMemCurrent
#define hipMemPoolAttrUsedMemHigh cudaMemPoolAttrUsedMemHigh
typedef struct cudaMemLocation hipMemLocation;
typedef struct cudaMemPoolProps hipMemPoolProps;
typedef struct cudaMemAccessDesc hipMemAccessDesc;
typedef enum cudaMemAccessFlags hipMemAccessFlags;
#define hipMemAccessFlagsProtNone cudaMemAccessFlagsProtNone
#define hipMemAccessFlagsProtRead cudaMemAccessFlagsProtRead
#define hipMemAccessFlagsProtReadWrite cudaMemAccessFlagsProtReadWrite
typedef enum cudaMemAllocationHandleType hipMemAllocationHandleType;
typedef struct cudaMemPoolPtrExportData hipMemPoolPtrExportData;

typedef struct cudaChannelFormatDesc hipChannelFormatDesc;
typedef struct cudaResourceDesc hipResourceDesc;
typedef struct cudaTextureDesc hipTextureDesc;
typedef struct cudaResourceViewDesc hipResourceViewDesc;
typedef CUDA_TEXTURE_DESC HIP_TEXTURE_DESC;
typedef CUDA_RESOURCE_VIEW_DESC HIP_RESOURCE_VIEW_DESC;
// adding code for hipmemSharedConfig
#define hipSharedMemBankSizeDefault cudaSharedMemBankSizeDefault
#define hipSharedMemBankSizeFourByte cudaSharedMemBankSizeFourByte
#define hipSharedMemBankSizeEightByte cudaSharedMemBankSizeEightByte

// Function Attributes
#define HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
#define HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
#define HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES
#define HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
#define HIP_FUNC_ATTRIBUTE_NUM_REGS CU_FUNC_ATTRIBUTE_NUM_REGS
#define HIP_FUNC_ATTRIBUTE_PTX_VERSION CU_FUNC_ATTRIBUTE_PTX_VERSION
#define HIP_FUNC_ATTRIBUTE_BINARY_VERSION CU_FUNC_ATTRIBUTE_BINARY_VERSION
#define HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA CU_FUNC_ATTRIBUTE_CACHE_MODE_CA
#define HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES                                           \
  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
#define HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT                                        \
  CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
#define HIP_FUNC_ATTRIBUTE_CLUSTER_DIM_MUST_BE_SET CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET
#define HIP_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH
#define HIP_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT
#define HIP_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH
#define HIP_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED                                       \
  CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
#define HIP_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE                                    \
  CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
#define HIP_FUNC_ATTRIBUTE_MAX CU_FUNC_ATTRIBUTE_MAX

// Pointer Attributes
#define HIP_POINTER_ATTRIBUTE_CONTEXT CU_POINTER_ATTRIBUTE_CONTEXT
#define HIP_POINTER_ATTRIBUTE_MEMORY_TYPE CU_POINTER_ATTRIBUTE_MEMORY_TYPE
#define HIP_POINTER_ATTRIBUTE_DEVICE_POINTER CU_POINTER_ATTRIBUTE_DEVICE_POINTER
#define HIP_POINTER_ATTRIBUTE_HOST_POINTER CU_POINTER_ATTRIBUTE_HOST_POINTER
#define HIP_POINTER_ATTRIBUTE_P2P_TOKENS CU_POINTER_ATTRIBUTE_P2P_TOKENS
#define HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS CU_POINTER_ATTRIBUTE_SYNC_MEMOPS
#define HIP_POINTER_ATTRIBUTE_BUFFER_ID CU_POINTER_ATTRIBUTE_BUFFER_ID
#define HIP_POINTER_ATTRIBUTE_IS_MANAGED CU_POINTER_ATTRIBUTE_IS_MANAGED
#define HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL
#define HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE                                            \
  CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE
#define HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR CU_POINTER_ATTRIBUTE_RANGE_START_ADDR
#define HIP_POINTER_ATTRIBUTE_RANGE_SIZE CU_POINTER_ATTRIBUTE_RANGE_SIZE
#define HIP_POINTER_ATTRIBUTE_MAPPED CU_POINTER_ATTRIBUTE_MAPPED
#define HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES
#define HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE                                           \
  CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE
#define HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS CU_POINTER_ATTRIBUTE_ACCESS_FLAGS
#define HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE

typedef enum cudaGraphInstantiateFlags hipGraphInstantiateFlags;
#define hipGraphInstantiateFlagAutoFreeOnLaunch cudaGraphInstantiateFlagAutoFreeOnLaunch
#define hipGraphInstantiateFlagUpload cudaGraphInstantiateFlagUpload
#define hipGraphInstantiateFlagDeviceLaunch cudaGraphInstantiateFlagDeviceLaunch
#define hipGraphInstantiateFlagUseNodePriority cudaGraphInstantiateFlagUseNodePriority

// Driver Entry Point Access
typedef enum cudaDriverEntryPointQueryResult hipDriverEntryPointQueryResult;
#define hipDriverEntryPointSuccess cudaDriverEntryPointSuccess
#define hipDriverEntryPointSymbolNotFound cudaDriverEntryPointSymbolNotFound
#define hipDriverEntryPointVersionNotSufficent cudaDriverEntryPointVersionNotSufficent

#define hipEnableDefault cudaEnableDefault
#define hipEnableLegacyStream cudaEnableLegacyStream
#define hipEnablePerThreadDefaultStream cudaEnablePerThreadDefaultStream

// This conflicts with the definition in hip_runtime_api.h header, while containing struct with
// essentially the same definition
// typedef enum CUdriverProcAddressQueryResult hipDriverProcAddressQueryResult;
#define HIP_GET_PROC_ADDRESS_SUCCESS CU_GET_PROC_ADDRESS_SUCCESS
#define HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND
#define HIP_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT

#define HIP_GET_PROC_ADDRESS_DEFAULT CU_GET_PROC_ADDRESS_DEFAULT
#define HIP_GET_PROC_ADDRESS_LEGACY_STREAM CU_GET_PROC_ADDRESS_LEGACY_STREAM
#define HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM

inline static hipError_t hipCUDAErrorTohipError(cudaError_t cuError) {
  switch (cuError) {
    case cudaSuccess:
      return hipSuccess;
    case cudaErrorProfilerDisabled:
      return hipErrorProfilerDisabled;
    case cudaErrorProfilerNotInitialized:
      return hipErrorProfilerNotInitialized;
    case cudaErrorProfilerAlreadyStarted:
      return hipErrorProfilerAlreadyStarted;
    case cudaErrorProfilerAlreadyStopped:
      return hipErrorProfilerAlreadyStopped;
    case cudaErrorInsufficientDriver:
      return hipErrorInsufficientDriver;
    case cudaErrorUnsupportedLimit:
      return hipErrorUnsupportedLimit;
    case cudaErrorPeerAccessUnsupported:
      return hipErrorPeerAccessUnsupported;
    case cudaErrorInvalidGraphicsContext:
      return hipErrorInvalidGraphicsContext;
    case cudaErrorSharedObjectSymbolNotFound:
      return hipErrorSharedObjectSymbolNotFound;
    case cudaErrorSharedObjectInitFailed:
      return hipErrorSharedObjectInitFailed;
    case cudaErrorOperatingSystem:
      return hipErrorOperatingSystem;
    case cudaErrorIllegalState:
      return hipErrorIllegalState;
    case cudaErrorSetOnActiveProcess:
      return hipErrorSetOnActiveProcess;
    case cudaErrorIllegalAddress:
      return hipErrorIllegalAddress;
    case cudaErrorInvalidSymbol:
      return hipErrorInvalidSymbol;
    case cudaErrorMissingConfiguration:
      return hipErrorMissingConfiguration;
    case cudaErrorMemoryAllocation:
      return hipErrorOutOfMemory;
    case cudaErrorInitializationError:
      return hipErrorNotInitialized;
    case cudaErrorLaunchFailure:
      return hipErrorLaunchFailure;
    case cudaErrorCooperativeLaunchTooLarge:
      return hipErrorCooperativeLaunchTooLarge;
    case cudaErrorPriorLaunchFailure:
      return hipErrorPriorLaunchFailure;
    case cudaErrorLaunchOutOfResources:
      return hipErrorLaunchOutOfResources;
    case cudaErrorInvalidDeviceFunction:
      return hipErrorInvalidDeviceFunction;
    case cudaErrorInvalidConfiguration:
      return hipErrorInvalidConfiguration;
    case cudaErrorInvalidDevice:
      return hipErrorInvalidDevice;
    case cudaErrorInvalidValue:
      return hipErrorInvalidValue;
    case cudaErrorInvalidPitchValue:
      return hipErrorInvalidPitchValue;
    case cudaErrorInvalidDevicePointer:
      return hipErrorInvalidDevicePointer;
    case cudaErrorInvalidMemcpyDirection:
      return hipErrorInvalidMemcpyDirection;
    case cudaErrorInvalidResourceHandle:
      return hipErrorInvalidHandle;
    case cudaErrorNotReady:
      return hipErrorNotReady;
    case cudaErrorNoDevice:
      return hipErrorNoDevice;
    case cudaErrorPeerAccessAlreadyEnabled:
      return hipErrorPeerAccessAlreadyEnabled;
    case cudaErrorPeerAccessNotEnabled:
      return hipErrorPeerAccessNotEnabled;
    case cudaErrorContextIsDestroyed:
      return hipErrorContextIsDestroyed;
    case cudaErrorHostMemoryAlreadyRegistered:
      return hipErrorHostMemoryAlreadyRegistered;
    case cudaErrorHostMemoryNotRegistered:
      return hipErrorHostMemoryNotRegistered;
    case cudaErrorMapBufferObjectFailed:
      return hipErrorMapFailed;
    case cudaErrorAssert:
      return hipErrorAssert;
    case cudaErrorNotSupported:
      return hipErrorNotSupported;
    case cudaErrorCudartUnloading:
      return hipErrorDeinitialized;
    case cudaErrorInvalidKernelImage:
      return hipErrorInvalidImage;
    case cudaErrorUnmapBufferObjectFailed:
      return hipErrorUnmapFailed;
    case cudaErrorNoKernelImageForDevice:
      return hipErrorNoBinaryForGpu;
    case cudaErrorECCUncorrectable:
      return hipErrorECCNotCorrectable;
    case cudaErrorDeviceAlreadyInUse:
      return hipErrorContextAlreadyInUse;
    case cudaErrorInvalidPtx:
      return hipErrorInvalidKernelFile;
    case cudaErrorLaunchTimeout:
      return hipErrorLaunchTimeOut;
#if CUDA_VERSION >= CUDA_10010
    case cudaErrorInvalidSource:
      return hipErrorInvalidSource;
    case cudaErrorFileNotFound:
      return hipErrorFileNotFound;
    case cudaErrorSymbolNotFound:
      return hipErrorNotFound;
    case cudaErrorArrayIsMapped:
      return hipErrorArrayIsMapped;
    case cudaErrorNotMappedAsPointer:
      return hipErrorNotMappedAsPointer;
    case cudaErrorNotMappedAsArray:
      return hipErrorNotMappedAsArray;
    case cudaErrorNotMapped:
      return hipErrorNotMapped;
    case cudaErrorAlreadyAcquired:
      return hipErrorAlreadyAcquired;
    case cudaErrorAlreadyMapped:
      return hipErrorAlreadyMapped;
#endif
#if CUDA_VERSION >= CUDA_10020
    case cudaErrorDeviceUninitialized:
      return hipErrorInvalidContext;
#endif
    case cudaErrorStreamCaptureUnsupported:
      return hipErrorStreamCaptureUnsupported;
    case cudaErrorStreamCaptureInvalidated:
      return hipErrorStreamCaptureInvalidated;
    case cudaErrorStreamCaptureMerge:
      return hipErrorStreamCaptureMerge;
    case cudaErrorStreamCaptureUnmatched:
      return hipErrorStreamCaptureUnmatched;
    case cudaErrorStreamCaptureUnjoined:
      return hipErrorStreamCaptureUnjoined;
    case cudaErrorStreamCaptureIsolation:
      return hipErrorStreamCaptureIsolation;
    case cudaErrorStreamCaptureImplicit:
      return hipErrorStreamCaptureImplicit;
    case cudaErrorCapturedEvent:
      return hipErrorCapturedEvent;
    case cudaErrorStreamCaptureWrongThread:
      return hipErrorStreamCaptureWrongThread;
    case cudaErrorGraphExecUpdateFailure:
      return hipErrorGraphExecUpdateFailure;
#if CUDA_VERSION >= CUDA_13030
    case cudaErrorGraphRecaptureFailure:
      return hipErrorGraphRecaptureFailure;
#endif
    case cudaErrorInvalidChannelDescriptor:
      return hipErrorInvalidChannelDescriptor;
    case cudaErrorInvalidTexture:
      return hipErrorInvalidTexture;
    case cudaErrorInvalidResourceType:
      return hipErrorInvalidResourceType;
    case cudaErrorInvalidResourceConfiguration:
      return hipErrorInvalidResourceConfiguration;
    case cudaErrorStreamDetached:
      return hipErrorStreamDetached;
    case cudaErrorUnknown:
    default:
      return hipErrorUnknown;  // Note - translated error.
  }
}

inline static hipError_t hipCUResultTohipError(CUresult cuError) {
  switch (cuError) {
    case CUDA_SUCCESS:
      return hipSuccess;
    case CUDA_ERROR_OUT_OF_MEMORY:
      return hipErrorOutOfMemory;
    case CUDA_ERROR_INVALID_VALUE:
      return hipErrorInvalidValue;
    case CUDA_ERROR_INVALID_DEVICE:
      return hipErrorInvalidDevice;
    case CUDA_ERROR_DEINITIALIZED:
      return hipErrorDeinitialized;
    case CUDA_ERROR_NO_DEVICE:
      return hipErrorNoDevice;
    case CUDA_ERROR_INVALID_CONTEXT:
      return hipErrorInvalidContext;
    case CUDA_ERROR_NOT_INITIALIZED:
      return hipErrorNotInitialized;
    case CUDA_ERROR_INVALID_HANDLE:
      return hipErrorInvalidHandle;
    case CUDA_ERROR_MAP_FAILED:
      return hipErrorMapFailed;
    case CUDA_ERROR_PROFILER_DISABLED:
      return hipErrorProfilerDisabled;
    case CUDA_ERROR_PROFILER_NOT_INITIALIZED:
      return hipErrorProfilerNotInitialized;
    case CUDA_ERROR_PROFILER_ALREADY_STARTED:
      return hipErrorProfilerAlreadyStarted;
    case CUDA_ERROR_PROFILER_ALREADY_STOPPED:
      return hipErrorProfilerAlreadyStopped;
    case CUDA_ERROR_INVALID_IMAGE:
      return hipErrorInvalidImage;
    case CUDA_ERROR_CONTEXT_ALREADY_CURRENT:
      return hipErrorContextAlreadyCurrent;
    case CUDA_ERROR_UNMAP_FAILED:
      return hipErrorUnmapFailed;
    case CUDA_ERROR_ARRAY_IS_MAPPED:
      return hipErrorArrayIsMapped;
    case CUDA_ERROR_ALREADY_MAPPED:
      return hipErrorAlreadyMapped;
    case CUDA_ERROR_NO_BINARY_FOR_GPU:
      return hipErrorNoBinaryForGpu;
    case CUDA_ERROR_ALREADY_ACQUIRED:
      return hipErrorAlreadyAcquired;
    case CUDA_ERROR_NOT_MAPPED:
      return hipErrorNotMapped;
    case CUDA_ERROR_NOT_MAPPED_AS_ARRAY:
      return hipErrorNotMappedAsArray;
    case CUDA_ERROR_NOT_MAPPED_AS_POINTER:
      return hipErrorNotMappedAsPointer;
    case CUDA_ERROR_ECC_UNCORRECTABLE:
      return hipErrorECCNotCorrectable;
    case CUDA_ERROR_UNSUPPORTED_LIMIT:
      return hipErrorUnsupportedLimit;
    case CUDA_ERROR_CONTEXT_ALREADY_IN_USE:
      return hipErrorContextAlreadyInUse;
    case CUDA_ERROR_PEER_ACCESS_UNSUPPORTED:
      return hipErrorPeerAccessUnsupported;
    case CUDA_ERROR_INVALID_PTX:
      return hipErrorInvalidKernelFile;
    case CUDA_ERROR_INVALID_GRAPHICS_CONTEXT:
      return hipErrorInvalidGraphicsContext;
    case CUDA_ERROR_INVALID_SOURCE:
      return hipErrorInvalidSource;
    case CUDA_ERROR_FILE_NOT_FOUND:
      return hipErrorFileNotFound;
    case CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND:
      return hipErrorSharedObjectSymbolNotFound;
    case CUDA_ERROR_SHARED_OBJECT_INIT_FAILED:
      return hipErrorSharedObjectInitFailed;
    case CUDA_ERROR_OPERATING_SYSTEM:
      return hipErrorOperatingSystem;
    case CUDA_ERROR_ILLEGAL_STATE:
      return hipErrorIllegalState;
    case CUDA_ERROR_NOT_FOUND:
      return hipErrorNotFound;
    case CUDA_ERROR_NOT_READY:
      return hipErrorNotReady;
    case CUDA_ERROR_ILLEGAL_ADDRESS:
      return hipErrorIllegalAddress;
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
      return hipErrorLaunchOutOfResources;
    case CUDA_ERROR_LAUNCH_TIMEOUT:
      return hipErrorLaunchTimeOut;
    case CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
      return hipErrorPeerAccessAlreadyEnabled;
    case CUDA_ERROR_PEER_ACCESS_NOT_ENABLED:
      return hipErrorPeerAccessNotEnabled;
    case CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE:
      return hipErrorSetOnActiveProcess;
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:
      return hipErrorContextIsDestroyed;
    case CUDA_ERROR_ASSERT:
      return hipErrorAssert;
    case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED:
      return hipErrorHostMemoryAlreadyRegistered;
    case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED:
      return hipErrorHostMemoryNotRegistered;
    case CUDA_ERROR_LAUNCH_FAILED:
      return hipErrorLaunchFailure;
    case CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE:
      return hipErrorCooperativeLaunchTooLarge;
    case CUDA_ERROR_NOT_SUPPORTED:
      return hipErrorNotSupported;
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED:
      return hipErrorStreamCaptureUnsupported;
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED:
      return hipErrorStreamCaptureInvalidated;
    case CUDA_ERROR_STREAM_CAPTURE_MERGE:
      return hipErrorStreamCaptureMerge;
    case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED:
      return hipErrorStreamCaptureUnmatched;
    case CUDA_ERROR_STREAM_CAPTURE_UNJOINED:
      return hipErrorStreamCaptureUnjoined;
    case CUDA_ERROR_STREAM_CAPTURE_ISOLATION:
      return hipErrorStreamCaptureIsolation;
    case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT:
      return hipErrorStreamCaptureImplicit;
    case CUDA_ERROR_CAPTURED_EVENT:
      return hipErrorCapturedEvent;
    case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD:
      return hipErrorStreamCaptureWrongThread;
    case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE:
      return hipErrorGraphExecUpdateFailure;
    case CUDA_ERROR_STREAM_DETACHED:
      return hipErrorStreamDetached;
    case CUDA_ERROR_UNKNOWN:
    default:
      return hipErrorUnknown;  // Note - translated error.
  }
}

inline static CUresult hipErrorToCUResult(hipError_t hError) {
  switch (hError) {
    case hipSuccess:
      return CUDA_SUCCESS;
    case hipErrorOutOfMemory:
      return CUDA_ERROR_OUT_OF_MEMORY;
    case hipErrorInvalidValue:
      return CUDA_ERROR_INVALID_VALUE;
    case hipErrorInvalidDevice:
      return CUDA_ERROR_INVALID_DEVICE;
    case hipErrorDeinitialized:
      return CUDA_ERROR_DEINITIALIZED;
    case hipErrorNoDevice:
      return CUDA_ERROR_NO_DEVICE;
    case hipErrorInvalidContext:
      return CUDA_ERROR_INVALID_CONTEXT;
    case hipErrorNotInitialized:
      return CUDA_ERROR_NOT_INITIALIZED;
    case hipErrorInvalidHandle:
      return CUDA_ERROR_INVALID_HANDLE;
    case hipErrorMapFailed:
      return CUDA_ERROR_MAP_FAILED;
    case hipErrorProfilerDisabled:
      return CUDA_ERROR_PROFILER_DISABLED;
    case hipErrorProfilerNotInitialized:
      return CUDA_ERROR_PROFILER_NOT_INITIALIZED;
    case hipErrorProfilerAlreadyStarted:
      return CUDA_ERROR_PROFILER_ALREADY_STARTED;
    case hipErrorProfilerAlreadyStopped:
      return CUDA_ERROR_PROFILER_ALREADY_STOPPED;
    case hipErrorInvalidImage:
      return CUDA_ERROR_INVALID_IMAGE;
    case hipErrorContextAlreadyCurrent:
      return CUDA_ERROR_CONTEXT_ALREADY_CURRENT;
    case hipErrorUnmapFailed:
      return CUDA_ERROR_UNMAP_FAILED;
    case hipErrorArrayIsMapped:
      return CUDA_ERROR_ARRAY_IS_MAPPED;
    case hipErrorAlreadyMapped:
      return CUDA_ERROR_ALREADY_MAPPED;
    case hipErrorNoBinaryForGpu:
      return CUDA_ERROR_NO_BINARY_FOR_GPU;
    case hipErrorAlreadyAcquired:
      return CUDA_ERROR_ALREADY_ACQUIRED;
    case hipErrorNotMapped:
      return CUDA_ERROR_NOT_MAPPED;
    case hipErrorNotMappedAsArray:
      return CUDA_ERROR_NOT_MAPPED_AS_ARRAY;
    case hipErrorNotMappedAsPointer:
      return CUDA_ERROR_NOT_MAPPED_AS_POINTER;
    case hipErrorECCNotCorrectable:
      return CUDA_ERROR_ECC_UNCORRECTABLE;
    case hipErrorUnsupportedLimit:
      return CUDA_ERROR_UNSUPPORTED_LIMIT;
    case hipErrorContextAlreadyInUse:
      return CUDA_ERROR_CONTEXT_ALREADY_IN_USE;
    case hipErrorPeerAccessUnsupported:
      return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
    case hipErrorInvalidKernelFile:
      return CUDA_ERROR_INVALID_PTX;
    case hipErrorInvalidGraphicsContext:
      return CUDA_ERROR_INVALID_GRAPHICS_CONTEXT;
    case hipErrorInvalidSource:
      return CUDA_ERROR_INVALID_SOURCE;
    case hipErrorFileNotFound:
      return CUDA_ERROR_FILE_NOT_FOUND;
    case hipErrorSharedObjectSymbolNotFound:
      return CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND;
    case hipErrorSharedObjectInitFailed:
      return CUDA_ERROR_SHARED_OBJECT_INIT_FAILED;
    case hipErrorOperatingSystem:
      return CUDA_ERROR_OPERATING_SYSTEM;
    case hipErrorIllegalState:
      return CUDA_ERROR_ILLEGAL_STATE;
    case hipErrorNotFound:
      return CUDA_ERROR_NOT_FOUND;
    case hipErrorNotReady:
      return CUDA_ERROR_NOT_READY;
    case hipErrorIllegalAddress:
      return CUDA_ERROR_ILLEGAL_ADDRESS;
    case hipErrorLaunchOutOfResources:
      return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    case hipErrorLaunchTimeOut:
      return CUDA_ERROR_LAUNCH_TIMEOUT;
    case hipErrorPeerAccessAlreadyEnabled:
      return CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED;
    case hipErrorPeerAccessNotEnabled:
      return CUDA_ERROR_PEER_ACCESS_NOT_ENABLED;
    case hipErrorSetOnActiveProcess:
      return CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE;
    case hipErrorContextIsDestroyed:
      return CUDA_ERROR_CONTEXT_IS_DESTROYED;
    case hipErrorAssert:
      return CUDA_ERROR_ASSERT;
    case hipErrorHostMemoryAlreadyRegistered:
      return CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;
    case hipErrorHostMemoryNotRegistered:
      return CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED;
    case hipErrorLaunchFailure:
      return CUDA_ERROR_LAUNCH_FAILED;
    case hipErrorCooperativeLaunchTooLarge:
      return CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE;
    case hipErrorNotPermitted:
      return CUDA_ERROR_NOT_PERMITTED;
    case hipErrorNotSupported:
      return CUDA_ERROR_NOT_SUPPORTED;
    case hipErrorStreamCaptureUnsupported:
      return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    case hipErrorStreamCaptureInvalidated:
      return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    case hipErrorStreamCaptureMerge:
      return CUDA_ERROR_STREAM_CAPTURE_MERGE;
    case hipErrorStreamCaptureUnmatched:
      return CUDA_ERROR_STREAM_CAPTURE_UNMATCHED;
    case hipErrorStreamCaptureUnjoined:
      return CUDA_ERROR_STREAM_CAPTURE_UNJOINED;
    case hipErrorStreamCaptureIsolation:
      return CUDA_ERROR_STREAM_CAPTURE_ISOLATION;
    case hipErrorStreamCaptureImplicit:
      return CUDA_ERROR_STREAM_CAPTURE_IMPLICIT;
    case hipErrorCapturedEvent:
      return CUDA_ERROR_CAPTURED_EVENT;
    case hipErrorStreamCaptureWrongThread:
      return CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD;
    case hipErrorGraphExecUpdateFailure:
      return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    case hipErrorStreamDetached:
      return CUDA_ERROR_STREAM_DETACHED;
    case hipErrorUnknown:
    default:
      return CUDA_ERROR_UNKNOWN;  // Note - translated error.
  }
}

inline static cudaError_t hipErrorToCudaError(hipError_t hError) {
  switch (hError) {
    case hipSuccess:
      return cudaSuccess;
    case hipErrorOutOfMemory:
      return cudaErrorMemoryAllocation;
    case hipErrorProfilerDisabled:
      return cudaErrorProfilerDisabled;
    case hipErrorProfilerNotInitialized:
      return cudaErrorProfilerNotInitialized;
    case hipErrorProfilerAlreadyStarted:
      return cudaErrorProfilerAlreadyStarted;
    case hipErrorProfilerAlreadyStopped:
      return cudaErrorProfilerAlreadyStopped;
    case hipErrorInvalidConfiguration:
      return cudaErrorInvalidConfiguration;
    case hipErrorLaunchOutOfResources:
      return cudaErrorLaunchOutOfResources;
    case hipErrorInvalidValue:
      return cudaErrorInvalidValue;
    case hipErrorInvalidPitchValue:
      return cudaErrorInvalidPitchValue;
    case hipErrorInvalidHandle:
      return cudaErrorInvalidResourceHandle;
    case hipErrorInvalidDevice:
      return cudaErrorInvalidDevice;
    case hipErrorInvalidMemcpyDirection:
      return cudaErrorInvalidMemcpyDirection;
    case hipErrorInvalidDevicePointer:
      return cudaErrorInvalidDevicePointer;
    case hipErrorNotInitialized:
      return cudaErrorInitializationError;
    case hipErrorNoDevice:
      return cudaErrorNoDevice;
    case hipErrorNotReady:
      return cudaErrorNotReady;
    case hipErrorPeerAccessNotEnabled:
      return cudaErrorPeerAccessNotEnabled;
    case hipErrorPeerAccessAlreadyEnabled:
      return cudaErrorPeerAccessAlreadyEnabled;
    case hipErrorHostMemoryAlreadyRegistered:
      return cudaErrorHostMemoryAlreadyRegistered;
    case hipErrorHostMemoryNotRegistered:
      return cudaErrorHostMemoryNotRegistered;
    case hipErrorDeinitialized:
      return cudaErrorCudartUnloading;
    case hipErrorInvalidSymbol:
      return cudaErrorInvalidSymbol;
    case hipErrorInsufficientDriver:
      return cudaErrorInsufficientDriver;
    case hipErrorMissingConfiguration:
      return cudaErrorMissingConfiguration;
    case hipErrorPriorLaunchFailure:
      return cudaErrorPriorLaunchFailure;
    case hipErrorInvalidDeviceFunction:
      return cudaErrorInvalidDeviceFunction;
    case hipErrorInvalidImage:
      return cudaErrorInvalidKernelImage;
    case hipErrorInvalidContext:
#if CUDA_VERSION >= CUDA_10020
      return cudaErrorDeviceUninitialized;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorMapFailed:
      return cudaErrorMapBufferObjectFailed;
    case hipErrorUnmapFailed:
      return cudaErrorUnmapBufferObjectFailed;
    case hipErrorArrayIsMapped:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorArrayIsMapped;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorAlreadyMapped:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorAlreadyMapped;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorNoBinaryForGpu:
      return cudaErrorNoKernelImageForDevice;
    case hipErrorAlreadyAcquired:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorAlreadyAcquired;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorNotMapped:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorNotMapped;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorNotMappedAsArray:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorNotMappedAsArray;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorNotMappedAsPointer:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorNotMappedAsPointer;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorECCNotCorrectable:
      return cudaErrorECCUncorrectable;
    case hipErrorUnsupportedLimit:
      return cudaErrorUnsupportedLimit;
    case hipErrorContextAlreadyInUse:
      return cudaErrorDeviceAlreadyInUse;
    case hipErrorPeerAccessUnsupported:
      return cudaErrorPeerAccessUnsupported;
    case hipErrorInvalidKernelFile:
      return cudaErrorInvalidPtx;
    case hipErrorInvalidGraphicsContext:
      return cudaErrorInvalidGraphicsContext;
    case hipErrorInvalidSource:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorInvalidSource;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorFileNotFound:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorFileNotFound;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorSharedObjectSymbolNotFound:
      return cudaErrorSharedObjectSymbolNotFound;
    case hipErrorSharedObjectInitFailed:
      return cudaErrorSharedObjectInitFailed;
    case hipErrorOperatingSystem:
      return cudaErrorOperatingSystem;
    case hipErrorIllegalState:
      return cudaErrorIllegalState;
    case hipErrorNotFound:
#if CUDA_VERSION >= CUDA_10010
      return cudaErrorSymbolNotFound;
#else
      return cudaErrorUnknown;
#endif
    case hipErrorIllegalAddress:
      return cudaErrorIllegalAddress;
    case hipErrorLaunchTimeOut:
      return cudaErrorLaunchTimeout;
    case hipErrorSetOnActiveProcess:
      return cudaErrorSetOnActiveProcess;
    case hipErrorContextIsDestroyed:
      return cudaErrorContextIsDestroyed;
    case hipErrorAssert:
      return cudaErrorAssert;
    case hipErrorLaunchFailure:
      return cudaErrorLaunchFailure;
    case hipErrorCooperativeLaunchTooLarge:
      return cudaErrorCooperativeLaunchTooLarge;
    case hipErrorStreamCaptureUnsupported:
      return cudaErrorStreamCaptureUnsupported;
    case hipErrorStreamCaptureInvalidated:
      return cudaErrorStreamCaptureInvalidated;
    case hipErrorStreamCaptureMerge:
      return cudaErrorStreamCaptureMerge;
    case hipErrorStreamCaptureUnmatched:
      return cudaErrorStreamCaptureUnmatched;
    case hipErrorStreamCaptureUnjoined:
      return cudaErrorStreamCaptureUnjoined;
    case hipErrorStreamCaptureIsolation:
      return cudaErrorStreamCaptureIsolation;
    case hipErrorStreamCaptureImplicit:
      return cudaErrorStreamCaptureImplicit;
    case hipErrorCapturedEvent:
      return cudaErrorCapturedEvent;
    case hipErrorStreamCaptureWrongThread:
      return cudaErrorStreamCaptureWrongThread;
    case hipErrorGraphExecUpdateFailure:
      return cudaErrorGraphExecUpdateFailure;
#if CUDA_VERSION >= CUDA_13030
    case hipErrorGraphRecaptureFailure:
      return cudaErrorGraphRecaptureFailure;
#endif
    case hipErrorNotPermitted:
      return cudaErrorNotPermitted;
    case hipErrorNotSupported:
      return cudaErrorNotSupported;
    case hipErrorInvalidChannelDescriptor:
      return cudaErrorInvalidChannelDescriptor;
    case hipErrorInvalidTexture:
      return cudaErrorInvalidTexture;
    case hipErrorInvalidResourceType:
      return cudaErrorInvalidResourceType;
    case hipErrorInvalidResourceConfiguration:
      return cudaErrorInvalidResourceConfiguration;
    case hipErrorStreamDetached:
      return cudaErrorStreamDetached;
    // HSA: does not exist in CUDA
    case hipErrorRuntimeMemory:
    // HSA: does not exist in CUDA
    case hipErrorRuntimeOther:
    case hipErrorUnknown:
    case hipErrorTbd:
    default:
      return cudaErrorUnknown;  // Note - translated error.
  }
}

inline static enum cudaMemcpyKind hipMemcpyKindToCudaMemcpyKind(hipMemcpyKind kind) {
  switch (kind) {
    case hipMemcpyHostToHost:
      return cudaMemcpyHostToHost;
    case hipMemcpyHostToDevice:
      return cudaMemcpyHostToDevice;
    case hipMemcpyDeviceToHost:
      return cudaMemcpyDeviceToHost;
    case hipMemcpyDeviceToDevice:
      return cudaMemcpyDeviceToDevice;
    case hipMemcpyDefault:
      return cudaMemcpyDefault;
    default:
      return (hipMemcpyKind)-1;
  }
}

inline static enum cudaTextureAddressMode hipTextureAddressModeToCudaTextureAddressMode(
    hipTextureAddressMode kind) {
  switch (kind) {
    case hipAddressModeWrap:
      return cudaAddressModeWrap;
    case hipAddressModeClamp:
      return cudaAddressModeClamp;
    case hipAddressModeMirror:
      return cudaAddressModeMirror;
    case hipAddressModeBorder:
      return cudaAddressModeBorder;
    default:
      return (hipTextureAddressMode)-1;
  }
}

inline static enum cudaMemRangeAttribute hipMemRangeAttributeToCudaMemRangeAttribute(
    hipMemRangeAttribute kind) {
  switch (kind) {
    case hipMemRangeAttributeReadMostly:
      return cudaMemRangeAttributeReadMostly;
    case hipMemRangeAttributePreferredLocation:
      return cudaMemRangeAttributePreferredLocation;
    case hipMemRangeAttributeAccessedBy:
      return cudaMemRangeAttributeAccessedBy;
    case hipMemRangeAttributeLastPrefetchLocation:
      return cudaMemRangeAttributeLastPrefetchLocation;
    default:
      return (hipMemRangeAttribute)-1;
  }
}

inline static enum cudaMemoryAdvise hipMemoryAdviseTocudaMemoryAdvise(hipMemoryAdvise kind) {
  switch (kind) {
    case hipMemAdviseSetReadMostly:
      return cudaMemAdviseSetReadMostly;
    case hipMemAdviseUnsetReadMostly:
      return cudaMemAdviseUnsetReadMostly;
    case hipMemAdviseSetPreferredLocation:
      return cudaMemAdviseSetPreferredLocation;
    case hipMemAdviseUnsetPreferredLocation:
      return cudaMemAdviseUnsetPreferredLocation;
    case hipMemAdviseSetAccessedBy:
      return cudaMemAdviseSetAccessedBy;
    case hipMemAdviseUnsetAccessedBy:
      return cudaMemAdviseUnsetAccessedBy;
    default:
      return (enum cudaMemoryAdvise) - 1;
  }
}

inline static enum cudaTextureFilterMode hipTextureFilterModeToCudaTextureFilterMode(
    hipTextureFilterMode kind) {
  switch (kind) {
    case hipFilterModePoint:
      return cudaFilterModePoint;
    case hipFilterModeLinear:
      return cudaFilterModeLinear;
    default:
      return (hipTextureFilterMode)-1;
  }
}

inline static enum cudaTextureReadMode hipTextureReadModeToCudaTextureReadMode(
    hipTextureReadMode kind) {
  switch (kind) {
    case hipReadModeElementType:
      return cudaReadModeElementType;
    case hipReadModeNormalizedFloat:
      return cudaReadModeNormalizedFloat;
    default:
      return (hipTextureReadMode)-1;
  }
}

inline static enum cudaChannelFormatKind hipChannelFormatKindToCudaChannelFormatKind(
    hipChannelFormatKind kind) {
  switch (kind) {
    case hipChannelFormatKindSigned:
      return cudaChannelFormatKindSigned;
    case hipChannelFormatKindUnsigned:
      return cudaChannelFormatKindUnsigned;
    case hipChannelFormatKindFloat:
      return cudaChannelFormatKindFloat;
    case hipChannelFormatKindNone:
      return cudaChannelFormatKindNone;
    default:
      return (hipChannelFormatKind)-1;
  }
}

typedef enum cudaExternalMemoryHandleType hipExternalMemoryHandleType;
#define hipExternalMemoryHandleTypeOpaqueFd cudaExternalMemoryHandleTypeOpaqueFd
#define hipExternalMemoryHandleTypeOpaqueWin32 cudaExternalMemoryHandleTypeOpaqueWin32
#define hipExternalMemoryHandleTypeOpaqueWin32Kmt cudaExternalMemoryHandleTypeOpaqueWin32Kmt
#define hipExternalMemoryHandleTypeD3D12Heap cudaExternalMemoryHandleTypeD3D12Heap
#define hipExternalMemoryHandleTypeD3D12Resource cudaExternalMemoryHandleTypeD3D12Resource
#if CUDA_VERSION >= CUDA_10020
#define hipExternalMemoryHandleTypeD3D11Resource cudaExternalMemoryHandleTypeD3D11Resource
#define hipExternalMemoryHandleTypeD3D11ResourceKmt cudaExternalMemoryHandleTypeD3D11ResourceKmt
#define hipExternalMemoryHandleTypeNvSciBuf cudaExternalMemoryHandleTypeNvSciBuf
#endif

typedef struct cudaExternalMemoryHandleDesc hipExternalMemoryHandleDesc;
typedef struct cudaExternalMemoryBufferDesc hipExternalMemoryBufferDesc;
typedef cudaExternalMemory_t hipExternalMemory_t;
typedef struct cudaExternalMemoryMipmappedArrayDesc hipExternalMemoryMipmappedArrayDesc;

typedef enum cudaExternalSemaphoreHandleType hipExternalSemaphoreHandleType;
#define hipExternalSemaphoreHandleTypeOpaqueFd cudaExternalSemaphoreHandleTypeOpaqueFd
#define hipExternalSemaphoreHandleTypeOpaqueWin32 cudaExternalSemaphoreHandleTypeOpaqueWin32
#define hipExternalSemaphoreHandleTypeOpaqueWin32Kmt cudaExternalSemaphoreHandleTypeOpaqueWin32Kmt
#define hipExternalSemaphoreHandleTypeD3D12Fence cudaExternalSemaphoreHandleTypeD3D12Fence
#if CUDA_VERSION >= CUDA_10020
#define hipExternalSemaphoreHandleTypeD3D11Fence cudaExternalSemaphoreHandleTypeD3D11Fence
#define hipExternalSemaphoreHandleTypeNvSciSync cudaExternalSemaphoreHandleTypeNvSciSync
#define hipExternalSemaphoreHandleTypeKeyedMutex cudaExternalSemaphoreHandleTypeKeyedMutex
#define hipExternalSemaphoreHandleTypeKeyedMutexKmt cudaExternalSemaphoreHandleTypeKeyedMutexKmt
#endif
#if CUDA_VERSION >= CUDA_11020
#define hipExternalSemaphoreHandleTypeTimelineSemaphoreFd                                          \
  cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd
#define hipExternalSemaphoreHandleTypeTimelineSemaphoreWin32                                       \
  cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32
#endif

typedef struct cudaExternalSemaphoreHandleDesc hipExternalSemaphoreHandleDesc;
typedef cudaExternalSemaphore_t hipExternalSemaphore_t;
typedef struct cudaExternalSemaphoreSignalParams hipExternalSemaphoreSignalParams;
typedef struct cudaExternalSemaphoreSignalNodeParams hipExternalSemaphoreSignalNodeParams;
typedef struct cudaExternalSemaphoreWaitNodeParams hipExternalSemaphoreWaitNodeParams;
typedef struct cudaExternalSemaphoreWaitParams hipExternalSemaphoreWaitParams;

typedef struct cudaGraphicsResource hipGraphicsResource;
typedef cudaGraphicsResource_t hipGraphicsResource_t;

typedef enum cudaGraphicsRegisterFlags hipGraphicsRegisterFlags;
#define hipGraphicsRegisterFlagsNone cudaGraphicsRegisterFlagsNone
#define hipGraphicsRegisterFlagsReadOnly cudaGraphicsRegisterFlagsReadOnly
#define hipGraphicsRegisterFlagsWriteDiscard cudaGraphicsRegisterFlagsWriteDiscard
#define hipGraphicsRegisterFlagsSurfaceLoadStore cudaGraphicsRegisterFlagsSurfaceLoadStore
#define hipGraphicsRegisterFlagsTextureGather cudaGraphicsRegisterFlagsTextureGather

/**
 * graph types
 *
 */
typedef cudaGraph_t hipGraph_t;
typedef cudaGraphNode_t hipGraphNode_t;
typedef cudaGraphExec_t hipGraphExec_t;
typedef cudaUserObject_t hipUserObject_t;
#if CUDA_VERSION >= CUDA_12030
typedef cudaGraphEdgeData hipGraphEdgeData;
#endif
typedef cudaLaunchConfig_t hipLaunchConfig_t;
typedef cudaLaunchAttribute hipLaunchAttribute;
typedef CUlaunchAttribute hipDrvLaunchAttribute;
typedef CUlaunchConfig HIP_LAUNCH_CONFIG;
typedef CUlaunchAttributeID hipDrvLaunchAttributeID;
typedef CUlaunchAttributeValue hipDrvLaunchAttributeValue;
#define hipLaunchAttributeCooperative cudaLaunchAttributeCooperative
#define hipLaunchAttributeClusterDimension cudaLaunchAttributeClusterDimension
#define hipDrvLaunchAttributeCooperative CU_LAUNCH_ATTRIBUTE_COOPERATIVE

typedef enum cudaGraphNodeType hipGraphNodeType;
#define hipGraphNodeTypeKernel cudaGraphNodeTypeKernel
#define hipGraphNodeTypeMemcpy cudaGraphNodeTypeMemcpy
#define hipGraphNodeTypeMemset cudaGraphNodeTypeMemset
#define hipGraphNodeTypeHost cudaGraphNodeTypeHost
#define hipGraphNodeTypeGraph cudaGraphNodeTypeGraph
#define hipGraphNodeTypeEmpty cudaGraphNodeTypeEmpty
#define hipGraphNodeTypeWaitEvent cudaGraphNodeTypeWaitEvent
#define hipGraphNodeTypeEventRecord cudaGraphNodeTypeEventRecord
#define hipGraphNodeTypeExtSemaphoreSignal cudaGraphNodeTypeExtSemaphoreSignal
#define hipGraphNodeTypeExtSemaphoreWait cudaGraphNodeTypeExtSemaphoreWait
#if CUDA_VERSION >= CUDA_11040
#define hipGraphNodeTypeMemAlloc cudaGraphNodeTypeMemAlloc
#define hipGraphNodeTypeMemFree cudaGraphNodeTypeMemFree
#endif
#define hipGraphNodeTypeMemcpyFromSymbol cudaGraphNodeTypeMemcpyFromSymbol
#define hipGraphNodeTypeMemcpyToSymbol cudaGraphNodeTypeMemcpyToSymbol
#if CUDA_VERSION >= CUDA_13050
#define hipGraphNodeTypeMemcpyBatch cudaGraphNodeTypeMemcpyBatch
#endif
#define hipGraphNodeTypeCount cudaGraphNodeTypeCount

typedef cudaHostFn_t hipHostFn_t;
typedef struct cudaHostNodeParams hipHostNodeParams;
typedef struct cudaKernelNodeParams hipKernelNodeParams;
typedef struct cudaMemsetParams hipMemsetParams;
#if CUDA_VERSION >= CUDA_12020
typedef struct cudaGraphNodeParams hipGraphNodeParams;
typedef struct cudaChildGraphNodeParams hipChildGraphNodeParams;
#endif

#if CUDA_VERSION >= CUDA_12090
typedef enum cudaGraphChildGraphNodeOwnership hipGraphChildGraphNodeOwnership;
#define hipGraphChildGraphOwnershipClone cudaGraphChildGraphOwnershipClone
#define hipGraphChildGraphOwnershipMove cudaGraphChildGraphOwnershipMove
#define hipGraphChildGraphOwnershipInvalid cudaGraphChildGraphOwnershipInvalid
#endif
#if CUDA_VERSION >= CUDA_13050
typedef struct cudaMemcpyBatchNodeParams hipMemcpyBatchNodeParams;
#endif

#if CUDA_VERSION >= CUDA_13030
typedef enum cudaGraphRecaptureStatus hipGraphRecaptureStatus;
#define hipGraphRecaptureEligibleForUpdate cudaGraphRecaptureEligibleForUpdate
#define hipGraphRecaptureIneligibleForUpdate cudaGraphRecaptureIneligibleForUpdate
#define hipGraphRecaptureError cudaGraphRecaptureError

// Returns hipError_t, as declared in hip_runtime_api.h. hipRecaptureCallbackToCuda converts the
// result, because CUDA reads the return value of the callback as a cudaError_t.
typedef hipError_t (*hipGraphRecaptureCallback_t)(void* data, hipGraphNode_t node,
                                                  const hipGraphNodeParams* originalParams,
                                                  const hipGraphNodeParams* recaptureParams,
                                                  hipGraphRecaptureStatus status);

typedef struct hipGraphRecaptureCallbackData {
  hipGraphRecaptureCallback_t callbackFunc;
  void* userData;
} hipGraphRecaptureCallbackData;
#endif

#if CUDA_VERSION >= CUDA_11040
typedef struct cudaMemAllocNodeParams hipMemAllocNodeParams;
#endif

typedef enum cudaGraphExecUpdateResult hipGraphExecUpdateResult;
#define hipGraphExecUpdateSuccess cudaGraphExecUpdateSuccess
#define hipGraphExecUpdateError cudaGraphExecUpdateError
#define hipGraphExecUpdateErrorTopologyChanged cudaGraphExecUpdateErrorTopologyChanged
#define hipGraphExecUpdateErrorNodeTypeChanged cudaGraphExecUpdateErrorNodeTypeChanged
#define hipGraphExecUpdateErrorFunctionChanged cudaGraphExecUpdateErrorFunctionChanged
#define hipGraphExecUpdateErrorParametersChanged cudaGraphExecUpdateErrorParametersChanged
#define hipGraphExecUpdateErrorNotSupported cudaGraphExecUpdateErrorNotSupported
#define hipGraphExecUpdateErrorUnsupportedFunctionChange                                           \
  cudaGraphExecUpdateErrorUnsupportedFunctionChange

typedef enum cudaStreamCaptureMode hipStreamCaptureMode;
#define hipStreamCaptureModeGlobal cudaStreamCaptureModeGlobal
#define hipStreamCaptureModeThreadLocal cudaStreamCaptureModeThreadLocal
#define hipStreamCaptureModeRelaxed cudaStreamCaptureModeRelaxed

typedef enum cudaStreamCaptureStatus hipStreamCaptureStatus;
#define hipStreamCaptureStatusNone cudaStreamCaptureStatusNone
#define hipStreamCaptureStatusActive cudaStreamCaptureStatusActive
#define hipStreamCaptureStatusInvalidated cudaStreamCaptureStatusInvalidated

typedef union cudaKernelNodeAttrValue hipKernelNodeAttrValue;
typedef enum cudaKernelNodeAttrID hipKernelNodeAttrID;
#define hipKernelNodeAttributeAccessPolicyWindow cudaKernelNodeAttributeAccessPolicyWindow
#define hipKernelNodeAttributeCooperative cudaKernelNodeAttributeCooperative
#define hipKernelNodeAttributePriority cudaKernelNodeAttributePriority

#if CUDA_VERSION >= CUDA_12000
typedef union cudaStreamAttrValue hipStreamAttrValue;
typedef enum cudaStreamAttrID hipStreamAttrID;
#define hipStreamAttributeAccessPolicyWindow cudaStreamAttributeAccessPolicyWindow
#define hipStreamAttributeSynchronizationPolicy cudaStreamAttributeSynchronizationPolicy
#define hipStreamAttributeMemSyncDomainMap cudaStreamAttributeMemSyncDomainMap
#define hipStreamAttributeMemSyncDomain cudaStreamAttributeMemSyncDomain
#define hipStreamAttributePriority cudaStreamAttributePriority

typedef enum cudaSynchronizationPolicy hipSynchronizationPolicy;
#define hipSyncPolicyAuto cudaSyncPolicyAuto
#define hipSyncPolicySpin cudaSyncPolicySpin
#define hipSyncPolicyYield cudaSyncPolicyYield
#define hipSyncPolicyBlockingSync cudaSyncPolicyBlockingSync

typedef enum cudaLaunchMemSyncDomain hipLaunchMemSyncDomain;
#define hipLaunchMemSyncDomainDefault cudaLaunchMemSyncDomainDefault
#define hipLaunchMemSyncDomainRemote cudaLaunchMemSyncDomainRemote
#endif

#if CUDA_VERSION >= CUDA_12000
typedef enum cudaGraphInstantiateResult hipGraphInstantiateResult;
#define hipGraphInstantiateSuccess cudaGraphInstantiateSuccess
#define hipGraphInstantiateError cudaGraphInstantiateError
#define hipGraphInstantiateInvalidStructure cudaGraphInstantiateInvalidStructure
#define hipGraphInstantiateNodeOperationNotSupported cudaGraphInstantiateNodeOperationNotSupported
#define hipGraphInstantiateMultipleDevicesNotSupported                                             \
  cudaGraphInstantiateMultipleDevicesNotSupported

#define hipGraphInstantiateParams cudaGraphInstantiateParams
#endif

typedef enum cudaAccessProperty hipAccessProperty;
#define hipAccessPropertyNormal cudaAccessPropertyNormal
#define hipAccessPropertyStreaming cudaAccessPropertyStreaming
#define hipAccessPropertyPersisting cudaAccessPropertyPersisting
typedef struct cudaAccessPolicyWindow hipAccessPolicyWindow;

typedef enum cudaGraphMemAttributeType hipGraphMemAttributeType;
#define hipGraphMemAttrUsedMemCurrent cudaGraphMemAttrUsedMemCurrent
#define hipGraphMemAttrUsedMemHigh cudaGraphMemAttrUsedMemHigh
#define hipGraphMemAttrReservedMemCurrent cudaGraphMemAttrReservedMemCurrent
#define hipGraphMemAttrReservedMemHigh cudaGraphMemAttrReservedMemHigh

typedef enum cudaUserObjectFlags hipUserObjectFlags;
#define hipUserObjectNoDestructorSync cudaUserObjectNoDestructorSync

typedef enum cudaUserObjectRetainFlags hipUserObjectRetainFlags;
#define hipGraphUserObjectMove cudaGraphUserObjectMove

#if CUDA_VERSION >= CUDA_11030
typedef enum cudaStreamUpdateCaptureDependenciesFlags hipStreamUpdateCaptureDependenciesFlags;
#define hipStreamAddCaptureDependencies cudaStreamAddCaptureDependencies
#define hipStreamSetCaptureDependencies cudaStreamSetCaptureDependencies
#endif

#if CUDA_VERSION >= CUDA_11030
typedef enum cudaGraphDebugDotFlags hipGraphDebugDotFlags;
#define hipGraphDebugDotFlagsVerbose cudaGraphDebugDotFlagsVerbose
#define hipGraphDebugDotFlagsKernelNodeParams cudaGraphDebugDotFlagsKernelNodeParams
#define hipGraphDebugDotFlagsMemcpyNodeParams cudaGraphDebugDotFlagsMemcpyNodeParams
#define hipGraphDebugDotFlagsMemsetNodeParams cudaGraphDebugDotFlagsMemsetNodeParams
#define hipGraphDebugDotFlagsHostNodeParams cudaGraphDebugDotFlagsHostNodeParams
#define hipGraphDebugDotFlagsEventNodeParams cudaGraphDebugDotFlagsEventNodeParams
#define hipGraphDebugDotFlagsExtSemasSignalNodeParams cudaGraphDebugDotFlagsExtSemasSignalNodeParams
#define hipGraphDebugDotFlagsExtSemasWaitNodeParams cudaGraphDebugDotFlagsExtSemasWaitNodeParams
#define hipGraphDebugDotFlagsKernelNodeAttributes cudaGraphDebugDotFlagsKernelNodeAttributes
#define hipGraphDebugDotFlagsHandles cudaGraphDebugDotFlagsHandles
#if CUDA_VERSION >= CUDA_13050
#define hipGraphDebugDotFlagsMemcpyBatchNodeParams cudaGraphDebugDotFlagsMemcpyBatchNodeParams
#endif
#endif

#if CUDA_VERSION >= CUDA_10020
#define hipMemAllocationGranularityMinimum CU_MEM_ALLOC_GRANULARITY_MINIMUM
#define hipMemAllocationGranularityRecommended CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
typedef enum CUmemAllocationGranularity_flags_enum hipMemAllocationGranularity_flags;
typedef enum cudaMemLocationType hipMemLocationType;
#define hipMemLocationTypeInvalid cudaMemLocationTypeInvalid
#define hipMemLocationTypeNone cudaMemLocationTypeInvalid
#define hipMemLocationTypeDevice cudaMemLocationTypeDevice
#define hipMemLocationTypeHost cudaMemLocationTypeHost
#define hipMemLocationTypeHostNuma cudaMemLocationTypeHostNuma
#define hipMemLocationTypeHostNumaCurrent cudaMemLocationTypeHostNumaCurrent
#define hipMemHandleTypeNone cudaMemHandleTypeNone
#define hipMemHandleTypePosixFileDescriptor cudaMemHandleTypePosixFileDescriptor
#define hipMemHandleTypeWin32 cudaMemHandleTypeWin32
#define hipMemHandleTypeWin32Kmt cudaMemHandleTypeWin32Kmt
#if CUDA_VERSION >= CUDA_12040
#define hipMemHandleTypeFabric cudaMemHandleTypeFabric
#endif
typedef enum cudaMemAllocationType hipMemAllocationType;
#define hipMemAllocationTypeInvalid cudaMemAllocationTypeInvalid
#define hipMemAllocationTypePinned cudaMemAllocationTypePinned
#define hipMemAllocationTypeMax cudaMemAllocationTypeMax
#define hipMemAllocationTypeManaged cudaMemAllocationTypeManaged
#define hipMemGenericAllocationHandle_t CUmemGenericAllocationHandle
// CUarrayMapInfo mappings
typedef CUarrayMapInfo hipArrayMapInfo;
typedef CUarraySparseSubresourceType hipArraySparseSubresourceType;
#define hipArraySparseSubresourceTypeSparseLevel CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL
#define hipArraySparseSubresourceTypeMiptail CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL
typedef CUmemOperationType hipMemOperationType;
#define hipMemOperationTypeMap CU_MEM_OPERATION_TYPE_MAP
#define hipMemOperationTypeUnmap CU_MEM_OPERATION_TYPE_UNMAP
typedef CUmemHandleType hipMemHandleType;
#define hipMemHandleTypeGeneric CU_MEM_HANDLE_TYPE_GENERIC
// Explicitly declaring hipMemAllocationProp based on CUmemAllocationProp but
// using CUDA runtime members instead Because hipMemAllocationType,
// hipMemAllocationHandleType & hipMemLocation are defined using CUDA runtime
// data types & also used by hipMemPoolProps Currently there doesn't exist CUDA
// inbuilt runtime structure corresponding to CUmemAllocationProp Need to update
// this structure accordingly if CUDA updates CUmemAllocationProp
typedef struct hipMemAllocationProp {
  /** Memory allocation type */
  hipMemAllocationType type;
  /** Requested handle type */
  hipMemAllocationHandleType requestedHandleTypes;
  /** Location of allocation */
  hipMemLocation location;
  /**
   * Windows-specific POBJECT_ATTRIBUTES required when
   * ::CU_MEM_HANDLE_TYPE_WIN32 is specified.  This object attribute's structure
   * includes security attributes that define
   * the scope of which exported allocations may be transferred to other
   * processes.  In all other cases, this field is required to be zero.
   */
  void* win32HandleMetaData;
  struct {
    /**
     * Allocation hint for requesting compressible memory.
     * On devices that support Compute Data Compression, compressible
     * memory can be used to accelerate accesses to data with unstructured
     * sparsity and other compressible data patterns. Applications are
     * expected to query allocation property of the handle obtained with
     * ::cuMemCreate using ::cuMemGetAllocationPropertiesFromHandle to
     * validate if the obtained allocation is compressible or not. Note that
     * compressed memory may not be mappable on all devices.
     */
    unsigned char compressionType;
    /** RDMA capable */
    unsigned char gpuDirectRDMACapable;
    /** Bitmask indicating intended usage for this allocation */
    unsigned short usage;
    unsigned char reserved[4];
  } allocFlags;
} hipMemAllocationProp;
#endif
/**
 * Stream CallBack struct
 */
#define HIPRT_CB CUDART_CB
typedef void(HIPRT_CB* hipStreamCallback_t)(hipStream_t stream, hipError_t status, void* userData);
inline static hipError_t hipInit(unsigned int flags) {
  return hipCUResultTohipError(cuInit(flags));
}

#if CUDA_VERSION >= CUDA_12000
inline static hipError_t hipInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaInitDevice(device, deviceFlags, flags));
}
#endif

inline static hipError_t hipDeviceReset() { return hipCUDAErrorTohipError(cudaDeviceReset()); }

inline static hipError_t hipGetLastError() { return hipCUDAErrorTohipError(cudaGetLastError()); }

inline static hipError_t hipPeekAtLastError() {
  return hipCUDAErrorTohipError(cudaPeekAtLastError());
}

inline static hipError_t hipMalloc(void** ptr, size_t size) {
  return hipCUDAErrorTohipError(cudaMalloc(ptr, size));
}

inline static hipError_t hipMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height) {
  return hipCUDAErrorTohipError(cudaMallocPitch(ptr, pitch, width, height));
}

inline static hipError_t hipMemAllocPitch(hipDeviceptr_t* dptr, size_t* pitch, size_t widthInBytes,
                                          size_t height, unsigned int elementSizeBytes) {
  return hipCUResultTohipError(
      cuMemAllocPitch(dptr, pitch, widthInBytes, height, elementSizeBytes));
}

inline static hipError_t hipMalloc3D(hipPitchedPtr* pitchedDevPtr, hipExtent extent) {
  return hipCUDAErrorTohipError(cudaMalloc3D(pitchedDevPtr, extent));
}

inline static hipError_t hipFree(void* ptr) { return hipCUDAErrorTohipError(cudaFree(ptr)); }

__HIP_DEPRECATED_MSG("use hipHostMalloc instead")
inline static hipError_t hipMallocHost(void** ptr, size_t size) {
  return hipCUDAErrorTohipError(cudaMallocHost(ptr, size));
}

__HIP_DEPRECATED_MSG("use hipHostMalloc instead")
inline static hipError_t hipMemAllocHost(void** ptr, size_t size) {
  return hipCUResultTohipError(cuMemAllocHost(ptr, size));
}

inline static hipError_t hipHostAlloc(void** ptr, size_t size, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaHostAlloc(ptr, size, flags));
}

inline static hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaHostAlloc(ptr, size, flags));
}

inline static hipError_t hipMemAdvise(const void* dev_ptr, size_t count, hipMemoryAdvise advice,
                                      int device) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ uses cudaMemLocation instead of int device
  cudaMemLocation location;
  location.type = cudaMemLocationTypeDevice;
  location.id = device;
  return hipCUDAErrorTohipError(
      cudaMemAdvise(dev_ptr, count, hipMemoryAdviseTocudaMemoryAdvise(advice), location));
#else
  // CUDA < 13 uses int device directly
  return hipCUDAErrorTohipError(
      cudaMemAdvise(dev_ptr, count, hipMemoryAdviseTocudaMemoryAdvise(advice), device));
#endif
}

inline static hipError_t hipMemPrefetchAsync(const void* dev_ptr, size_t count, int device,
                                             hipStream_t stream __dparm(0)) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ uses cudaMemLocation and flags parameter
  cudaMemLocation location;
  location.type = cudaMemLocationTypeDevice;
  location.id = device;
  return hipCUDAErrorTohipError(cudaMemPrefetchAsync(dev_ptr, count, location, 0, stream));
#else
  // CUDA < 13 uses int device directly
  return hipCUDAErrorTohipError(cudaMemPrefetchAsync(dev_ptr, count, device, stream));
#endif
}

inline static hipError_t hipMemPrefetchAsync_v2(const void* dev_ptr, size_t count,
                                                hipMemLocation location, unsigned int flags,
                                                hipStream_t stream __dparm(0)) {
#if CUDA_VERSION >= 13000
  return hipCUDAErrorTohipError(cudaMemPrefetchAsync(dev_ptr, count, location, flags, stream));
#else
  return hipCUDAErrorTohipError(cudaMemPrefetchAsync_v2(dev_ptr, count, location, flags, stream));
#endif
}

#if CUDA_VERSION >= CUDA_13000
inline static hipError_t hipMemPrefetchBatchAsync(void** dev_ptrs, size_t* sizes, size_t count,
                                                  hipMemLocation* locations,
                                                  size_t* location_indices, size_t num_locations,
                                                  unsigned long long flags, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaMemPrefetchBatchAsync(
      dev_ptrs, sizes, count, locations, location_indices, num_locations, flags, stream));
}
#endif

#if CUDA_VERSION >= 13020
inline static hipError_t hipMemDiscardBatchAsync(void** dev_ptrs, size_t* sizes,
                                                 size_t count, unsigned long long flags,
                                                 hipStream_t stream) {
  return hipCUDAErrorTohipError(
      cudaMemDiscardBatchAsync(dev_ptrs, sizes, count, flags, stream));
}

inline static hipError_t hipDrvMemDiscardBatchAsync(hipDeviceptr_t* dptrs, size_t* sizes,
                                                    size_t count, unsigned long long flags,
                                                    hipStream_t stream) {
  return hipCUResultTohipError(
      cuMemDiscardBatchAsync(dptrs, sizes, count, flags, (CUstream)stream));
}

inline static hipError_t hipMemDiscardAndPrefetchBatchAsync(
    void** dptrs, size_t* sizes, size_t count,
    hipMemLocation* prefetchLocs, size_t* prefetchLocIdxs,
    size_t numPrefetchLocs, unsigned long long flags, hipStream_t stream) {
  return hipCUDAErrorTohipError(
      cudaMemDiscardAndPrefetchBatchAsync(dptrs, sizes, count, prefetchLocs,
                                          prefetchLocIdxs, numPrefetchLocs, flags, stream));
}

inline static hipError_t hipDrvMemDiscardAndPrefetchBatchAsync(
    hipDeviceptr_t* dptrs, size_t* sizes, size_t count,
    hipMemLocation* prefetchLocs, size_t* prefetchLocIdxs,
    size_t numPrefetchLocs, unsigned long long flags, hipStream_t stream) {
  CUmemLocation* cuLocs = (CUmemLocation*)malloc(numPrefetchLocs * sizeof(CUmemLocation));
  if (cuLocs == nullptr) {
    return hipErrorOutOfMemory;
  }
  for (size_t i = 0; i < numPrefetchLocs; i++) {
    cuLocs[i].id = prefetchLocs[i].id;
    cuLocs[i].type = (CUmemLocationType)prefetchLocs[i].type;
  }
  hipError_t err = hipCUResultTohipError(
      cuMemDiscardAndPrefetchBatchAsync(dptrs, sizes, count, cuLocs,
                                        prefetchLocIdxs, numPrefetchLocs, flags,
                                        (CUstream)stream));
  free(cuLocs);
  return err;
}
#endif

inline static hipError_t hipMemAdvise_v2(const void* dev_ptr, size_t count, hipMemoryAdvise advice,
                                         hipMemLocation location) {
#if CUDA_VERSION >= 13000
  return hipCUDAErrorTohipError(
      cudaMemAdvise(dev_ptr, count, hipMemoryAdviseTocudaMemoryAdvise(advice), location));
#else
  return hipCUDAErrorTohipError(
      cudaMemAdvise_v2(dev_ptr, count, hipMemoryAdviseTocudaMemoryAdvise(advice), location));
#endif
}

inline static hipError_t hipMemRangeGetAttribute(void* data, size_t data_size,
                                                 hipMemRangeAttribute attribute,
                                                 const void* dev_ptr, size_t count) {
  return hipCUDAErrorTohipError(cudaMemRangeGetAttribute(
      data, data_size, hipMemRangeAttributeToCudaMemRangeAttribute(attribute), dev_ptr, count));
}

inline static hipError_t hipMemRangeGetAttributes(void** data, size_t* data_sizes,
                                                  hipMemRangeAttribute* attributes,
                                                  size_t num_attributes, const void* dev_ptr,
                                                  size_t count) {
  return hipCUDAErrorTohipError(
      cudaMemRangeGetAttributes(data, data_sizes, attributes, num_attributes, dev_ptr, count));
}

inline static hipError_t hipStreamAttachMemAsync(hipStream_t stream, hipDeviceptr_t* dev_ptr,
                                                 size_t length __dparm(0),
                                                 unsigned int flags __dparm(hipMemAttachSingle)) {
  return hipCUDAErrorTohipError(cudaStreamAttachMemAsync(stream, dev_ptr, length, flags));
}

inline static hipError_t hipMallocManaged(void** ptr, size_t size, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaMallocManaged(ptr, size, flags));
}

inline static hipError_t hipMallocArray(hipArray_t* array, const hipChannelFormatDesc* desc,
                                        size_t width, size_t height __dparm(0),
                                        unsigned int flags __dparm(hipArrayDefault)) {
  return hipCUDAErrorTohipError(cudaMallocArray(array, desc, width, height, flags));
}

inline static hipError_t hipMalloc3DArray(hipArray_t* array, const hipChannelFormatDesc* desc,
                                          hipExtent extent, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaMalloc3DArray(array, desc, extent, flags));
}

inline static hipError_t hipFreeArray(hipArray_t array) {
  return hipCUDAErrorTohipError(cudaFreeArray(array));
}

inline static hipError_t hipMipmappedArrayCreate(hipmipmappedArray* pHandle,
                                                 HIP_ARRAY3D_DESCRIPTOR* pMipmappedArrayDesc,
                                                 unsigned int numMipmapLevels) {
  return hipCUResultTohipError(
      cuMipmappedArrayCreate(pHandle, pMipmappedArrayDesc, numMipmapLevels));
}

inline static hipError_t hipMipmappedArrayDestroy(hipmipmappedArray hMipmappedArray) {
  return hipCUResultTohipError(cuMipmappedArrayDestroy(hMipmappedArray));
}

inline static hipError_t hipMipmappedArrayGetLevel(hipArray_t* pLevelArray,
                                                   hipmipmappedArray hMipMappedArray,
                                                   unsigned int level) {
  return hipCUResultTohipError(
      cuMipmappedArrayGetLevel((CUarray*)pLevelArray, hMipMappedArray, level));
}

inline static hipError_t hipMallocMipmappedArray(hipMipmappedArray_t* pHandle,
                                                 const hipChannelFormatDesc* desc, hipExtent extent,
                                                 unsigned int numLevels,
                                                 unsigned int flags __dparm(0)) {
  return hipCUDAErrorTohipError(cudaMallocMipmappedArray(pHandle, desc, extent, numLevels, flags));
}

inline static hipError_t hipFreeMipmappedArray(hipMipmappedArray_t hMipmappedArray) {
  return hipCUDAErrorTohipError(cudaFreeMipmappedArray(hMipmappedArray));
}

inline static hipError_t hipGetMipmappedArrayLevel(hipArray_t* pLevelArray,
                                                   hipMipmappedArray_t hMipMappedArray,
                                                   unsigned int level) {
  return hipCUDAErrorTohipError(cudaGetMipmappedArrayLevel(pLevelArray, hMipMappedArray, level));
}

inline static hipError_t hipHostGetDevicePointer(void** devPtr, void* hostPtr, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaHostGetDevicePointer(devPtr, hostPtr, flags));
}

inline static hipError_t hipHostGetFlags(unsigned int* flagsPtr, void* hostPtr) {
  return hipCUDAErrorTohipError(cudaHostGetFlags(flagsPtr, hostPtr));
}

inline static hipError_t hipHostRegister(void* ptr, size_t size, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaHostRegister(ptr, size, flags));
}

inline static hipError_t hipHostUnregister(void* ptr) {
  return hipCUDAErrorTohipError(cudaHostUnregister(ptr));
}

inline static hipError_t hipFreeHost(void* ptr) {
  return hipCUDAErrorTohipError(cudaFreeHost(ptr));
}

inline static hipError_t hipHostFree(void* ptr) {
  return hipCUDAErrorTohipError(cudaFreeHost(ptr));
}

inline static hipError_t hipSetDevice(int device) {
  return hipCUDAErrorTohipError(cudaSetDevice(device));
}

inline static hipError_t hipChooseDevice(int* device, const hipDeviceProp_t* prop) {
  if (prop == NULL) {
    return hipErrorInvalidValue;
  }

  struct cudaDeviceProp cdprop;
  memset(&cdprop, 0x0, sizeof(struct cudaDeviceProp));
  cdprop.major = prop->major;
  cdprop.minor = prop->minor;
  cdprop.totalGlobalMem = prop->totalGlobalMem;
  cdprop.sharedMemPerBlock = prop->sharedMemPerBlock;
  cdprop.regsPerBlock = prop->regsPerBlock;
  cdprop.warpSize = prop->warpSize;
  cdprop.maxThreadsPerBlock = prop->maxThreadsPerBlock;
#if CUDA_VERSION < 13000
  cdprop.clockRate = prop->clockRate;
#endif
  cdprop.totalConstMem = prop->totalConstMem;
  cdprop.multiProcessorCount = prop->multiProcessorCount;
  cdprop.l2CacheSize = prop->l2CacheSize;
  cdprop.maxThreadsPerMultiProcessor = prop->maxThreadsPerMultiProcessor;
#if CUDA_VERSION < 13000
  cdprop.computeMode = prop->computeMode;
#endif
  cdprop.canMapHostMemory = prop->canMapHostMemory;
#if CUDA_VERSION < 13000
  cdprop.memoryClockRate = prop->memoryClockRate;
#endif
  cdprop.memoryBusWidth = prop->memoryBusWidth;
  return hipCUDAErrorTohipError(cudaChooseDevice(device, &cdprop));
}

inline static hipError_t hipMemcpyHtoD(hipDeviceptr_t dst, void* src, size_t size) {
  return hipCUResultTohipError(cuMemcpyHtoD(dst, src, size));
}

inline static hipError_t hipMemcpyDtoH(void* dst, hipDeviceptr_t src, size_t size) {
  return hipCUResultTohipError(cuMemcpyDtoH(dst, src, size));
}

inline static hipError_t hipMemcpyDtoD(hipDeviceptr_t dst, hipDeviceptr_t src, size_t size) {
  return hipCUResultTohipError(cuMemcpyDtoD(dst, src, size));
}

inline static hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dst, void* src, size_t size,
                                            hipStream_t stream) {
  return hipCUResultTohipError(cuMemcpyHtoDAsync(dst, src, size, stream));
}

inline static hipError_t hipMemcpyDtoHAsync(void* dst, hipDeviceptr_t src, size_t size,
                                            hipStream_t stream) {
  return hipCUResultTohipError(cuMemcpyDtoHAsync(dst, src, size, stream));
}

inline static hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dst, hipDeviceptr_t src, size_t size,
                                            hipStream_t stream) {
  return hipCUResultTohipError(cuMemcpyDtoDAsync(dst, src, size, stream));
}

inline static hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes,
                                   hipMemcpyKind copyKind) {
  return hipCUDAErrorTohipError(cudaMemcpy(dst, src, sizeBytes, copyKind));
}

inline static hipError_t hipMemcpyWithStream(void* dst, const void* src, size_t sizeBytes,
                                             hipMemcpyKind copyKind, hipStream_t stream) {
  cudaError_t error = cudaMemcpyAsync(dst, src, sizeBytes, copyKind, stream);

  if (error != cudaSuccess) return hipCUDAErrorTohipError(error);

  return hipCUDAErrorTohipError(cudaStreamSynchronize(stream));
}

inline static hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes,
                                        hipMemcpyKind copyKind, hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(cudaMemcpyAsync(dst, src, sizeBytes, copyKind, stream));
}

inline static hipError_t hipMemcpyToSymbol(
    const void* symbol, const void* src, size_t sizeBytes, size_t offset __dparm(0),
    hipMemcpyKind copyType __dparm(hipMemcpyKindToCudaMemcpyKind(hipMemcpyHostToDevice))) {
  return hipCUDAErrorTohipError(cudaMemcpyToSymbol(symbol, src, sizeBytes, offset, copyType));
}

inline static hipError_t hipMemcpyToSymbolAsync(const void* symbol, const void* src,
                                                size_t sizeBytes, size_t offset,
                                                hipMemcpyKind copyType,
                                                hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(
      cudaMemcpyToSymbolAsync(symbol, src, sizeBytes, offset, copyType, stream));
}

inline static hipError_t hipMemcpyFromSymbol(
    void* dst, const void* symbolName, size_t sizeBytes, size_t offset __dparm(0),
    hipMemcpyKind kind __dparm(hipMemcpyKindToCudaMemcpyKind(hipMemcpyDeviceToHost))) {
  return hipCUDAErrorTohipError(cudaMemcpyFromSymbol(dst, symbolName, sizeBytes, offset, kind));
}

inline static hipError_t hipMemcpyFromSymbolAsync(void* dst, const void* symbolName,
                                                  size_t sizeBytes, size_t offset,
                                                  hipMemcpyKind kind,
                                                  hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(
      cudaMemcpyFromSymbolAsync(dst, symbolName, sizeBytes, offset, kind, stream));
}

inline static hipError_t hipGetSymbolAddress(void** devPtr, const void* symbolName) {
  return hipCUDAErrorTohipError(cudaGetSymbolAddress(devPtr, symbolName));
}

inline static hipError_t hipGetSymbolSize(size_t* size, const void* symbolName) {
  return hipCUDAErrorTohipError(cudaGetSymbolSize(size, symbolName));
}

inline static hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind));
}

inline static hipMemoryType getHipMemoryType(CUmemorytype type) {
  switch (type) {
    case CU_MEMORYTYPE_HOST:
      return hipMemoryTypeHost;
    case CU_MEMORYTYPE_DEVICE:
      return hipMemoryTypeDevice;
    case CU_MEMORYTYPE_ARRAY:
      return hipMemoryTypeArray;
    case CU_MEMORYTYPE_UNIFIED:
      return hipMemoryTypeUnified;
  }
  return hipMemoryTypeHost;
}

inline static hipError_t hipMemcpyParam2D(const hip_Memcpy2D* pCopy) {
  if (pCopy == NULL) {
    return hipCUResultTohipError(cuMemcpy2D(NULL));
  } else {
    CUDA_MEMCPY2D cudaCopy = {0};
    hipMemcpy2DTocudaMemcpy2D(&cudaCopy, pCopy);
    return hipCUResultTohipError(cuMemcpy2D((const CUDA_MEMCPY2D*)&cudaCopy));
  }
}

inline static hipError_t hipMemcpyParam2DAsync(const hip_Memcpy2D* pCopy,
                                               hipStream_t stream __dparm(0)) {
  if (pCopy == NULL) {
    return hipCUResultTohipError(cuMemcpy2DAsync(NULL, stream));
  } else {
    CUDA_MEMCPY2D cudaCopy = {0};
    hipMemcpy2DTocudaMemcpy2D(&cudaCopy, pCopy);
    return hipCUResultTohipError(cuMemcpy2DAsync((const CUDA_MEMCPY2D*)&cudaCopy, stream));
  }
}

inline static hipError_t hipDrvMemcpy2DUnaligned(const hip_Memcpy2D* pCopy) {
  if (pCopy == NULL) {
    return hipCUResultTohipError(cuMemcpy2DUnaligned(NULL));
  } else {
    CUDA_MEMCPY2D cudaCopy = {0};
    hipMemcpy2DTocudaMemcpy2D(&cudaCopy, pCopy);
    return hipCUResultTohipError(cuMemcpy2DUnaligned((const CUDA_MEMCPY2D*)&cudaCopy));
  }
}

inline static hipError_t hipMemcpy3D(const struct hipMemcpy3DParms* p) {
  return hipCUDAErrorTohipError(cudaMemcpy3D(p));
}

inline static hipError_t hipMemcpy3DAsync(const struct hipMemcpy3DParms* p, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaMemcpy3DAsync(p, stream));
}

inline static hipError_t hipDrvMemcpy3D(const HIP_MEMCPY3D* pcopy) {
  if (pcopy == NULL) {
    return hipCUResultTohipError(cuMemcpy3D(NULL));
  } else {
    CUDA_MEMCPY3D cudaCopy = {0};
    hipMemcpy3DTocudaMemcpy3D(&cudaCopy, pcopy);
    return hipCUResultTohipError(cuMemcpy3D((const CUDA_MEMCPY3D*)&cudaCopy));
  }
}

inline static hipError_t hipDrvMemcpy3DAsync(const HIP_MEMCPY3D* pcopy, hipStream_t stream) {
  if (pcopy == NULL) {
    return hipCUResultTohipError(cuMemcpy3DAsync(NULL, stream));
  } else {
    CUDA_MEMCPY3D cudaCopy = {0};
    hipMemcpy3DTocudaMemcpy3D(&cudaCopy, pcopy);
    return hipCUResultTohipError(cuMemcpy3DAsync((const CUDA_MEMCPY3D*)&cudaCopy, stream));
  }
}

inline static hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                          size_t width, size_t height, hipMemcpyKind kind,
                                          hipStream_t stream) {
  return hipCUDAErrorTohipError(
      cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream));
}

inline static hipError_t hipMemcpy2DFromArray(void* dst, size_t dpitch, hipArray_t src,
                                              size_t wOffset, size_t hOffset, size_t width,
                                              size_t height, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(
      cudaMemcpy2DFromArray(dst, dpitch, src, wOffset, hOffset, width, height, kind));
}

inline static hipError_t hipMemcpy2DFromArrayAsync(void* dst, size_t dpitch, hipArray_t src,
                                                   size_t wOffset, size_t hOffset, size_t width,
                                                   size_t height, hipMemcpyKind kind,
                                                   hipStream_t stream) {
  return hipCUDAErrorTohipError(
      cudaMemcpy2DFromArrayAsync(dst, dpitch, src, wOffset, hOffset, width, height, kind, stream));
}

inline static hipError_t hipMemcpy2DToArray(hipArray_t dst, size_t wOffset, size_t hOffset,
                                            const void* src, size_t spitch, size_t width,
                                            size_t height, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(
      cudaMemcpy2DToArray(dst, wOffset, hOffset, src, spitch, width, height, kind));
}

inline static hipError_t hipMemcpy2DToArrayAsync(hipArray_t dst, size_t wOffset, size_t hOffset,
                                                 const void* src, size_t spitch, size_t width,
                                                 size_t height, hipMemcpyKind kind,
                                                 hipStream_t stream) {
  return hipCUDAErrorTohipError(
      cudaMemcpy2DToArrayAsync(dst, wOffset, hOffset, src, spitch, width, height, kind, stream));
}

inline static hipError_t hipMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes, size_t count,
                                             hipMemcpyAttributes* attrs, size_t* attrsIdxs,
                                             size_t numAttrs, size_t* failIdx, hipStream_t stream) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature: failIdx removed, const qualifiers added
  if (failIdx != nullptr) {
    *failIdx = 0;
  }
  return hipCUDAErrorTohipError(cudaMemcpyBatchAsync(
      reinterpret_cast<void* const*>(dsts), reinterpret_cast<const void* const*>(srcs), sizes,
      count, attrs, attrsIdxs, numAttrs, stream));
#else
  // CUDA < 13 signature: failIdx supported, no const qualifiers
  return hipCUDAErrorTohipError(
      cudaMemcpyBatchAsync(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx, stream));
#endif
}

inline static hipError_t hipMemcpy3DBatchAsync(size_t numOps, hipMemcpy3DBatchOp* opList,
                                               size_t* failIdx, unsigned long long flags,
                                               hipStream_t stream) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature: failIdx removed
  if (failIdx != nullptr) {
    *failIdx = 0;
  }
  return hipCUDAErrorTohipError(cudaMemcpy3DBatchAsync(numOps, opList, flags, stream));
#else
  // CUDA < 13 signature: failIdx supported
  return hipCUDAErrorTohipError(cudaMemcpy3DBatchAsync(numOps, opList, failIdx, flags, stream));
#endif
}
inline static hipError_t hipMemcpyWithAttributesAsync(void* dst, const void* src, size_t size,
                                                      hipMemcpyAttributes* attr,
                                                      hipStream_t stream) {
#if CUDA_VERSION >= 13020
  return hipCUDAErrorTohipError(cudaMemcpyWithAttributesAsync(dst, src, size, attr, stream));
#else
  // Added in CUDA 13.2. On older toolkits this API is exactly a batch of one, and
  // hipMemcpyBatchAsync above already adapts to the pre-13.0 signature.
  void* dsts[1] = {dst};
  void* srcs[1] = {const_cast<void*>(src)};
  size_t sizes[1] = {size};
  size_t attrsIdxs[1] = {0};
  size_t failIdx = 0;
  return hipMemcpyBatchAsync(dsts, srcs, sizes, 1, attr, attrsIdxs, 1, &failIdx, stream);
#endif
}
inline static hipError_t hipMemcpy3DWithAttributesAsync(hipMemcpy3DBatchOp* op,
                                                        unsigned long long flags,
                                                        hipStream_t stream) {
#if CUDA_VERSION >= 13020
  return hipCUDAErrorTohipError(cudaMemcpy3DWithAttributesAsync(op, flags, stream));
#else
  // Added in CUDA 13.2. On older toolkits this API is exactly a batch of one.
  size_t failIdx = 0;
  return hipMemcpy3DBatchAsync(1, op, &failIdx, flags, stream);
#endif
}
inline static hipError_t hipMemcpy3DPeer(hipMemcpy3DPeerParms* p) {
  return hipCUDAErrorTohipError(cudaMemcpy3DPeer(p));
}
inline static hipError_t hipMemcpy3DPeerAsync(hipMemcpy3DPeerParms* p, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaMemcpy3DPeerAsync(p, stream));
}
inline static hipError_t hipMipmappedArrayGetMemoryRequirements(
    hipArrayMemoryRequirements* memoryRequirements, hipMipmappedArray_t mipmap,
    hipDevice_t device) {
  return hipCUDAErrorTohipError(
      cudaMipmappedArrayGetMemoryRequirements(memoryRequirements, mipmap, device));
}
inline static hipError_t hipArrayGetMemoryRequirements(
    hipArrayMemoryRequirements* memoryRequirements, hipArray_t array, hipDevice_t device) {
  return hipCUDAErrorTohipError(cudaArrayGetMemoryRequirements(memoryRequirements, array, device));
}

inline static hipError_t hipArrayGetSparseProperties(hipArraySparseProperties* sparseProperties,
                                                     hipArray_t array) {
  return hipCUDAErrorTohipError(cudaArrayGetSparseProperties(sparseProperties, array));
}

__HIP_DEPRECATED inline static hipError_t hipMemcpyToArray(hipArray_t dst, size_t wOffset,
                                                           size_t hOffset, const void* src,
                                                           size_t count, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaMemcpyToArray(dst, wOffset, hOffset, src, count, kind));
}

__HIP_DEPRECATED inline static hipError_t hipMemcpyFromArray(void* dst, hipArray_const_t srcArray,
                                                             size_t wOffset, size_t hOffset,
                                                             size_t count, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaMemcpyFromArray(dst, srcArray, wOffset, hOffset, count, kind));
}

inline static hipError_t hipMemcpyAtoH(void* dst, hipArray_t srcArray, size_t srcOffset,
                                       size_t count) {
  return hipCUResultTohipError(cuMemcpyAtoH(dst, (CUarray)srcArray, srcOffset, count));
}

inline static hipError_t hipMemcpyHtoA(hipArray_t dstArray, size_t dstOffset, const void* srcHost,
                                       size_t count) {
  return hipCUResultTohipError(cuMemcpyHtoA((CUarray)dstArray, dstOffset, srcHost, count));
}

inline static hipError_t hipDeviceSynchronize() {
  return hipCUDAErrorTohipError(cudaDeviceSynchronize());
}

inline static hipError_t hipDeviceGetCacheConfig(hipFuncCache_t* pCacheConfig) {
  return hipCUDAErrorTohipError(cudaDeviceGetCacheConfig(pCacheConfig));
}

inline static hipError_t hipFuncSetAttribute(const void* func, hipFuncAttribute attr, int value) {
  return hipCUDAErrorTohipError(cudaFuncSetAttribute(func, attr, value));
}

inline static hipError_t hipDeviceSetCacheConfig(hipFuncCache_t cacheConfig) {
  return hipCUDAErrorTohipError(cudaDeviceSetCacheConfig(cacheConfig));
}

inline static hipError_t hipFuncSetSharedMemConfig(const void* func, hipSharedMemConfig config) {
  return hipCUDAErrorTohipError(cudaFuncSetSharedMemConfig(func, config));
}

inline static const char* hipGetErrorString(hipError_t error) {
  return cudaGetErrorString(hipErrorToCudaError(error));
}

inline static const char* hipGetErrorName(hipError_t error) {
  return cudaGetErrorName(hipErrorToCudaError(error));
}

inline static hipError_t hipDrvGetErrorString(hipError_t error, const char** errorString) {
  CUresult err = hipErrorToCUResult(error);
  if (err == CUDA_ERROR_UNKNOWN) {
    return hipCUResultTohipError(cuGetErrorString((CUresult)error, errorString));
  } else {
    return hipCUResultTohipError(cuGetErrorString(err, errorString));
  }
}

inline static hipError_t hipDrvGetErrorName(hipError_t error, const char** errorString) {
  CUresult err = hipErrorToCUResult(error);
  if (err == CUDA_ERROR_UNKNOWN) {
    return hipCUResultTohipError(cuGetErrorName((CUresult)error, errorString));
  } else {
    return hipCUResultTohipError(cuGetErrorName(err, errorString));
  }
}

inline static hipError_t hipGetDeviceCount(int* count) {
  return hipCUDAErrorTohipError(cudaGetDeviceCount(count));
}

inline static hipError_t hipGetDevice(int* device) {
  return hipCUDAErrorTohipError(cudaGetDevice(device));
}

inline static hipError_t hipIpcCloseMemHandle(void* devPtr) {
  return hipCUDAErrorTohipError(cudaIpcCloseMemHandle(devPtr));
}

inline static hipError_t hipIpcGetEventHandle(hipIpcEventHandle_t* handle, hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaIpcGetEventHandle(handle, event));
}

inline static hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* devPtr) {
  return hipCUDAErrorTohipError(cudaIpcGetMemHandle(handle, devPtr));
}

inline static hipError_t hipIpcOpenEventHandle(hipEvent_t* event, hipIpcEventHandle_t handle) {
  return hipCUDAErrorTohipError(cudaIpcOpenEventHandle(event, handle));
}

inline static hipError_t hipIpcOpenMemHandle(void** devPtr, hipIpcMemHandle_t handle,
                                             unsigned int flags) {
  return hipCUDAErrorTohipError(cudaIpcOpenMemHandle(devPtr, handle, flags));
}

inline static hipError_t hipMemset(void* devPtr, int value, size_t count) {
  return hipCUDAErrorTohipError(cudaMemset(devPtr, value, count));
}

inline static hipError_t hipMemsetD32(hipDeviceptr_t devPtr, int value, size_t count) {
  return hipCUResultTohipError(cuMemsetD32(devPtr, value, count));
}

inline static hipError_t hipMemsetAsync(void* devPtr, int value, size_t count,
                                        hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(cudaMemsetAsync(devPtr, value, count, stream));
}

inline static hipError_t hipMemsetD32Async(hipDeviceptr_t devPtr, int value, size_t count,
                                           hipStream_t stream __dparm(0)) {
  return hipCUResultTohipError(cuMemsetD32Async(devPtr, value, count, stream));
}

inline static hipError_t hipMemsetD8(hipDeviceptr_t dest, unsigned char value, size_t sizeBytes) {
  return hipCUResultTohipError(cuMemsetD8(dest, value, sizeBytes));
}

inline static hipError_t hipMemsetD8Async(hipDeviceptr_t dest, unsigned char value,
                                          size_t sizeBytes, hipStream_t stream __dparm(0)) {
  return hipCUResultTohipError(cuMemsetD8Async(dest, value, sizeBytes, stream));
}

inline static hipError_t hipMemsetD16(hipDeviceptr_t dest, unsigned short value, size_t sizeBytes) {
  return hipCUResultTohipError(cuMemsetD16(dest, value, sizeBytes));
}

inline static hipError_t hipMemsetD16Async(hipDeviceptr_t dest, unsigned short value,
                                           size_t sizeBytes, hipStream_t stream __dparm(0)) {
  return hipCUResultTohipError(cuMemsetD16Async(dest, value, sizeBytes, stream));
}

inline static hipError_t hipMemset2D(void* dst, size_t pitch, int value, size_t width,
                                     size_t height) {
  return hipCUDAErrorTohipError(cudaMemset2D(dst, pitch, value, width, height));
}

inline static hipError_t hipMemset2DAsync(void* dst, size_t pitch, int value, size_t width,
                                          size_t height, hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(cudaMemset2DAsync(dst, pitch, value, width, height, stream));
}

inline static hipError_t hipMemset3D(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent) {
  return hipCUDAErrorTohipError(cudaMemset3D(pitchedDevPtr, value, extent));
}

inline static hipError_t hipMemset3DAsync(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent,
                                          hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(cudaMemset3DAsync(pitchedDevPtr, value, extent, stream));
}

inline static hipError_t hipMemsetD2D8(hipDeviceptr_t dst, size_t dstPitch, unsigned char value,
                                       size_t width, size_t height) {
  return hipCUResultTohipError(cuMemsetD2D8(dst, dstPitch, value, width, height));
}
inline static hipError_t hipMemsetD2D8Async(hipDeviceptr_t dst, size_t dstPitch,
                                            unsigned char value, size_t width, size_t height,
                                            hipStream_t stream) {
  return hipCUResultTohipError(cuMemsetD2D8Async(dst, dstPitch, value, width, height, stream));
}

inline static hipError_t hipMemsetD2D16(hipDeviceptr_t dst, size_t dstPitch, unsigned short value,
                                        size_t width, size_t height) {
  return hipCUResultTohipError(cuMemsetD2D16(dst, dstPitch, value, width, height));
}

inline static hipError_t hipMemsetD2D16Async(hipDeviceptr_t dst, size_t dstPitch,
                                             unsigned short value, size_t width, size_t height,
                                             hipStream_t stream) {
  return hipCUResultTohipError(cuMemsetD2D16Async(dst, dstPitch, value, width, height, stream));
}

inline static hipError_t hipMemsetD2D32(hipDeviceptr_t dst, size_t dstPitch, unsigned int value,
                                        size_t width, size_t height) {
  return hipCUResultTohipError(cuMemsetD2D32(dst, dstPitch, value, width, height));
}

inline static hipError_t hipMemsetD2D32Async(hipDeviceptr_t dst, size_t dstPitch,
                                             unsigned int value, size_t width, size_t height,
                                             hipStream_t stream) {
  return hipCUResultTohipError(cuMemsetD2D32Async(dst, dstPitch, value, width, height, stream));
}

inline static hipError_t hipGetDeviceProperties(hipDeviceProp_t* p_prop, int device) {
  if (p_prop == NULL) {
    return hipErrorInvalidValue;
  }

  struct cudaDeviceProp cdprop;
  hipError_t error = hipCUDAErrorTohipError(cudaGetDeviceProperties(&cdprop, device));

  if (error != hipSuccess) {
    return error;
  }

  strncpy(p_prop->name, cdprop.name, 256);
  strncpy(p_prop->uuid.bytes, cdprop.uuid.bytes, 16);
  strncpy(p_prop->luid, cdprop.luid, 8);
  p_prop->luidDeviceNodeMask = cdprop.luidDeviceNodeMask;
  p_prop->totalGlobalMem = cdprop.totalGlobalMem;
  p_prop->sharedMemPerBlock = cdprop.sharedMemPerBlock;
  p_prop->regsPerBlock = cdprop.regsPerBlock;
  p_prop->memPitch = cdprop.memPitch;
  p_prop->maxThreadsPerBlock = cdprop.maxThreadsPerBlock;
  p_prop->maxThreadsDim[0] = cdprop.maxThreadsDim[0];
  p_prop->maxThreadsDim[1] = cdprop.maxThreadsDim[1];
  p_prop->maxThreadsDim[2] = cdprop.maxThreadsDim[2];
  p_prop->maxGridSize[0] = cdprop.maxGridSize[0];
  p_prop->maxGridSize[1] = cdprop.maxGridSize[1];
  p_prop->maxGridSize[2] = cdprop.maxGridSize[2];
#if CUDA_VERSION < 13000
  p_prop->clockRate = cdprop.clockRate;
#endif
  p_prop->totalConstMem = cdprop.totalConstMem;
  p_prop->major = cdprop.major;
  p_prop->minor = cdprop.minor;
  p_prop->textureAlignment = cdprop.textureAlignment;
  p_prop->texturePitchAlignment = cdprop.texturePitchAlignment;
#if CUDA_VERSION < 13000
  p_prop->deviceOverlap = cdprop.deviceOverlap;
#endif
  p_prop->multiProcessorCount = cdprop.multiProcessorCount;
#if CUDA_VERSION < 13000
  p_prop->kernelExecTimeoutEnabled = cdprop.kernelExecTimeoutEnabled;
#endif
  p_prop->integrated = cdprop.integrated;
  p_prop->canMapHostMemory = cdprop.canMapHostMemory;
#if CUDA_VERSION < 13000
  p_prop->computeMode = cdprop.computeMode;
#endif
  p_prop->maxTexture1D = cdprop.maxTexture1D;
  p_prop->maxTexture1DMipmap = cdprop.maxTexture1DMipmap;
#if CUDA_VERSION < 13000
  p_prop->maxTexture1DLinear = cdprop.maxTexture1DLinear;
#endif
  p_prop->maxTexture2D[0] = cdprop.maxTexture2D[0];
  p_prop->maxTexture2D[1] = cdprop.maxTexture2D[1];
  p_prop->maxTexture2DMipmap[0] = cdprop.maxTexture2DMipmap[0];
  p_prop->maxTexture2DMipmap[1] = cdprop.maxTexture2DMipmap[1];
  p_prop->maxTexture2DLinear[0] = cdprop.maxTexture2DLinear[0];
  p_prop->maxTexture2DLinear[1] = cdprop.maxTexture2DLinear[1];
  p_prop->maxTexture2DLinear[2] = cdprop.maxTexture2DLinear[2];
  p_prop->maxTexture2DGather[0] = cdprop.maxTexture2DGather[0];
  p_prop->maxTexture2DGather[1] = cdprop.maxTexture2DGather[1];
  p_prop->maxTexture3D[0] = cdprop.maxTexture3D[0];
  p_prop->maxTexture3D[1] = cdprop.maxTexture3D[1];
  p_prop->maxTexture3D[2] = cdprop.maxTexture3D[2];
  p_prop->maxTexture3DAlt[0] = cdprop.maxTexture3DAlt[0];
  p_prop->maxTexture3DAlt[1] = cdprop.maxTexture3DAlt[1];
  p_prop->maxTexture3DAlt[2] = cdprop.maxTexture3DAlt[2];
  p_prop->maxTextureCubemap = cdprop.maxTextureCubemap;
  p_prop->maxTexture1DLayered[0] = cdprop.maxTexture1DLayered[0];
  p_prop->maxTexture1DLayered[1] = cdprop.maxTexture1DLayered[1];
  p_prop->maxTexture2DLayered[0] = cdprop.maxTexture2DLayered[0];
  p_prop->maxTexture2DLayered[1] = cdprop.maxTexture2DLayered[1];
  p_prop->maxTexture2DLayered[2] = cdprop.maxTexture2DLayered[2];
  p_prop->maxTextureCubemapLayered[0] = cdprop.maxTextureCubemapLayered[0];
  p_prop->maxTextureCubemapLayered[1] = cdprop.maxTextureCubemapLayered[1];
  p_prop->maxSurface1D = cdprop.maxSurface1D;
  p_prop->maxSurface2D[0] = cdprop.maxSurface2D[0];
  p_prop->maxSurface2D[1] = cdprop.maxSurface2D[1];
  p_prop->maxSurface3D[0] = cdprop.maxSurface3D[0];
  p_prop->maxSurface3D[1] = cdprop.maxSurface3D[1];
  p_prop->maxSurface3D[2] = cdprop.maxSurface3D[2];
  p_prop->maxSurface1DLayered[0] = cdprop.maxSurface1DLayered[0];
  p_prop->maxSurface1DLayered[1] = cdprop.maxSurface1DLayered[1];
  p_prop->maxSurface2DLayered[0] = cdprop.maxSurface2DLayered[0];
  p_prop->maxSurface2DLayered[1] = cdprop.maxSurface2DLayered[1];
  p_prop->maxSurface2DLayered[2] = cdprop.maxSurface2DLayered[2];
  p_prop->maxSurfaceCubemap = cdprop.maxSurfaceCubemap;
  p_prop->maxSurfaceCubemapLayered[0] = cdprop.maxSurfaceCubemapLayered[0];
  p_prop->maxSurfaceCubemapLayered[1] = cdprop.maxSurfaceCubemapLayered[1];
  p_prop->surfaceAlignment = cdprop.surfaceAlignment;
  p_prop->concurrentKernels = cdprop.concurrentKernels;
  p_prop->ECCEnabled = cdprop.ECCEnabled;
  p_prop->pciBusID = cdprop.pciBusID;
  p_prop->pciDeviceID = cdprop.pciDeviceID;
  p_prop->pciDomainID = cdprop.pciDomainID;
  p_prop->tccDriver = cdprop.tccDriver;
  p_prop->asyncEngineCount = cdprop.asyncEngineCount;
  p_prop->unifiedAddressing = cdprop.unifiedAddressing;
#if CUDA_VERSION < 13000
  p_prop->memoryClockRate = cdprop.memoryClockRate;
#endif
  p_prop->memoryBusWidth = cdprop.memoryBusWidth;
  p_prop->l2CacheSize = cdprop.l2CacheSize;
  p_prop->maxThreadsPerMultiProcessor = cdprop.maxThreadsPerMultiProcessor;
  p_prop->streamPrioritiesSupported = cdprop.streamPrioritiesSupported;
  p_prop->globalL1CacheSupported = cdprop.globalL1CacheSupported;
  p_prop->localL1CacheSupported = cdprop.localL1CacheSupported;
  p_prop->sharedMemPerMultiprocessor = cdprop.sharedMemPerMultiprocessor;
  p_prop->regsPerMultiprocessor = cdprop.regsPerMultiprocessor;
  p_prop->managedMemory = cdprop.managedMemory;
  p_prop->isMultiGpuBoard = cdprop.isMultiGpuBoard;
  p_prop->multiGpuBoardGroupID = cdprop.multiGpuBoardGroupID;
  p_prop->hostNativeAtomicSupported = cdprop.hostNativeAtomicSupported;
#if CUDA_VERSION < 13000
  p_prop->singleToDoublePrecisionPerfRatio = cdprop.singleToDoublePrecisionPerfRatio;
#endif
  p_prop->pageableMemoryAccess = cdprop.pageableMemoryAccess;
  p_prop->concurrentManagedAccess = cdprop.concurrentManagedAccess;
  p_prop->computePreemptionSupported = cdprop.computePreemptionSupported;
  p_prop->canUseHostPointerForRegisteredMem = cdprop.canUseHostPointerForRegisteredMem;
  p_prop->cooperativeLaunch = cdprop.cooperativeLaunch;
#if CUDA_VERSION < 13000
  p_prop->cooperativeMultiDeviceLaunch = cdprop.cooperativeMultiDeviceLaunch;
#else
  // Property removed in CUDA 13+, report the feature as unsupported
  p_prop->cooperativeMultiDeviceLaunch = 0;
#endif
  p_prop->sharedMemPerBlockOptin = cdprop.sharedMemPerBlockOptin;
  p_prop->pageableMemoryAccessUsesHostPageTables = cdprop.pageableMemoryAccessUsesHostPageTables;
  p_prop->directManagedMemAccessFromHost = cdprop.directManagedMemAccessFromHost;

#if CUDA_VERSION >= 11010
  p_prop->accessPolicyMaxWindowSize = cdprop.accessPolicyMaxWindowSize;
  p_prop->maxBlocksPerMultiProcessor = cdprop.maxBlocksPerMultiProcessor;
  p_prop->persistingL2CacheMaxSize = cdprop.persistingL2CacheMaxSize;
  p_prop->reservedSharedMemPerBlock = cdprop.reservedSharedMemPerBlock;
  p_prop->warpSize = cdprop.warpSize;
#endif

#if CUDA_VERSION >= 12000
  p_prop->clusterLaunch = cdprop.clusterLaunch;
  p_prop->deferredMappingHipArraySupported = cdprop.deferredMappingCudaArraySupported;
  p_prop->gpuDirectRDMAFlushWritesOptions = cdprop.gpuDirectRDMAFlushWritesOptions;
  p_prop->gpuDirectRDMASupported = cdprop.gpuDirectRDMASupported;
  p_prop->gpuDirectRDMAWritesOrdering = cdprop.gpuDirectRDMAWritesOrdering;
  p_prop->hostRegisterReadOnlySupported = cdprop.hostRegisterReadOnlySupported;
  p_prop->hostRegisterSupported = cdprop.hostRegisterSupported;
  p_prop->ipcEventSupported = cdprop.ipcEventSupported;
  p_prop->memoryPoolSupportedHandleTypes = cdprop.memoryPoolSupportedHandleTypes;
  p_prop->memoryPoolsSupported = cdprop.memoryPoolsSupported;
  p_prop->sparseHipArraySupported = cdprop.sparseCudaArraySupported;
  p_prop->timelineSemaphoreInteropSupported = cdprop.timelineSemaphoreInteropSupported;
  p_prop->unifiedFunctionPointers = cdprop.unifiedFunctionPointers;
#endif

  return error;
}

inline static hipError_t hipDeviceGetAttribute(int* pi, hipDeviceAttribute_t attr, int device) {
  enum cudaDeviceAttr cdattr;
  cudaError_t cerror;

  switch (attr) {
    case hipDeviceAttributeMaxThreadsPerBlock:
      cdattr = cudaDevAttrMaxThreadsPerBlock;
      break;
    case hipDeviceAttributeMaxBlockDimX:
      cdattr = cudaDevAttrMaxBlockDimX;
      break;
    case hipDeviceAttributeMaxBlockDimY:
      cdattr = cudaDevAttrMaxBlockDimY;
      break;
    case hipDeviceAttributeMaxBlockDimZ:
      cdattr = cudaDevAttrMaxBlockDimZ;
      break;
    case hipDeviceAttributeMaxGridDimX:
      cdattr = cudaDevAttrMaxGridDimX;
      break;
    case hipDeviceAttributeMaxGridDimY:
      cdattr = cudaDevAttrMaxGridDimY;
      break;
    case hipDeviceAttributeMaxGridDimZ:
      cdattr = cudaDevAttrMaxGridDimZ;
      break;
    case hipDeviceAttributeMaxSharedMemoryPerBlock:
      cdattr = cudaDevAttrMaxSharedMemoryPerBlock;
      break;
    case hipDeviceAttributeTotalConstantMemory:
      cdattr = cudaDevAttrTotalConstantMemory;
      break;
    case hipDeviceAttributeWarpSize:
      cdattr = cudaDevAttrWarpSize;
      break;
    case hipDeviceAttributeMaxRegistersPerBlock:
      cdattr = cudaDevAttrMaxRegistersPerBlock;
      break;
    case hipDeviceAttributeClockRate:
      cdattr = cudaDevAttrClockRate;
      break;
    case hipDeviceAttributeMemoryClockRate:
      cdattr = cudaDevAttrMemoryClockRate;
      break;
    case hipDeviceAttributeMemoryBusWidth:
      cdattr = cudaDevAttrGlobalMemoryBusWidth;
      break;
    case hipDeviceAttributeMultiprocessorCount:
      cdattr = cudaDevAttrMultiProcessorCount;
      break;
    case hipDeviceAttributeComputeMode:
      cdattr = cudaDevAttrComputeMode;
      break;
    case hipDeviceAttributeL2CacheSize:
      cdattr = cudaDevAttrL2CacheSize;
      break;
    case hipDeviceAttributeMaxThreadsPerMultiProcessor:
      cdattr = cudaDevAttrMaxThreadsPerMultiProcessor;
      break;
    case hipDeviceAttributeComputeCapabilityMajor:
      cdattr = cudaDevAttrComputeCapabilityMajor;
      break;
    case hipDeviceAttributeComputeCapabilityMinor:
      cdattr = cudaDevAttrComputeCapabilityMinor;
      break;
    case hipDeviceAttributeConcurrentKernels:
      cdattr = cudaDevAttrConcurrentKernels;
      break;
    case hipDeviceAttributePciBusId:
      cdattr = cudaDevAttrPciBusId;
      break;
    case hipDeviceAttributePciDeviceId:
      cdattr = cudaDevAttrPciDeviceId;
      break;
    case hipDeviceAttributeMaxSharedMemoryPerMultiprocessor:
      cdattr = cudaDevAttrMaxSharedMemoryPerMultiprocessor;
      break;
    case hipDeviceAttributeIsMultiGpuBoard:
      cdattr = cudaDevAttrIsMultiGpuBoard;
      break;
    case hipDeviceAttributeIntegrated:
      cdattr = cudaDevAttrIntegrated;
      break;
    case hipDeviceAttributeMaxTexture1DWidth:
      cdattr = cudaDevAttrMaxTexture1DWidth;
      break;
    case hipDeviceAttributeMaxTexture2DWidth:
      cdattr = cudaDevAttrMaxTexture2DWidth;
      break;
    case hipDeviceAttributeMaxTexture2DHeight:
      cdattr = cudaDevAttrMaxTexture2DHeight;
      break;
    case hipDeviceAttributeMaxTexture3DWidth:
      cdattr = cudaDevAttrMaxTexture3DWidth;
      break;
    case hipDeviceAttributeMaxTexture3DHeight:
      cdattr = cudaDevAttrMaxTexture3DHeight;
      break;
    case hipDeviceAttributeMaxTexture3DDepth:
      cdattr = cudaDevAttrMaxTexture3DDepth;
      break;
    case hipDeviceAttributeMaxPitch:
      cdattr = cudaDevAttrMaxPitch;
      break;
    case hipDeviceAttributeTextureAlignment:
      cdattr = cudaDevAttrTextureAlignment;
      break;
    case hipDeviceAttributeTexturePitchAlignment:
      cdattr = cudaDevAttrTexturePitchAlignment;
      break;
    case hipDeviceAttributeKernelExecTimeout:
      cdattr = cudaDevAttrKernelExecTimeout;
      break;
    case hipDeviceAttributeCanMapHostMemory:
      cdattr = cudaDevAttrCanMapHostMemory;
      break;
    case hipDeviceAttributeEccEnabled:
      cdattr = cudaDevAttrEccEnabled;
      break;
    case hipDeviceAttributeCooperativeLaunch:
      cdattr = cudaDevAttrCooperativeLaunch;
      break;
    case hipDeviceAttributeCooperativeMultiDeviceLaunch:
#if CUDA_VERSION < 13000 && defined(cudaDevAttrCooperativeMultiDeviceLaunch)
      cdattr = cudaDevAttrCooperativeMultiDeviceLaunch;
#else
      // cudaDevAttrCooperativeMultiDeviceLaunch removed in CUDA 13+
      return hipErrorInvalidValue;
#endif
      break;
    case hipDeviceAttributeHostRegisterSupported:
      cdattr = cudaDevAttrHostRegisterSupported;
      break;
    case hipDeviceAttributeConcurrentManagedAccess:
      cdattr = cudaDevAttrConcurrentManagedAccess;
      break;
    case hipDeviceAttributeManagedMemory:
      cdattr = cudaDevAttrManagedMemory;
      break;
    case hipDeviceAttributePageableMemoryAccessUsesHostPageTables:
      cdattr = cudaDevAttrPageableMemoryAccessUsesHostPageTables;
      break;
    case hipDeviceAttributePageableMemoryAccess:
      cdattr = cudaDevAttrPageableMemoryAccess;
      break;
    case hipDeviceAttributeDirectManagedMemAccessFromHost:
      cdattr = cudaDevAttrDirectManagedMemAccessFromHost;
      break;
    case hipDeviceAttributeGlobalL1CacheSupported:
      cdattr = cudaDevAttrGlobalL1CacheSupported;
      break;
    case hipDeviceAttributeMaxBlocksPerMultiProcessor:
      cdattr = cudaDevAttrMaxBlocksPerMultiprocessor;
      break;
    case hipDeviceAttributeMultiGpuBoardGroupID:
      cdattr = cudaDevAttrMultiGpuBoardGroupID;
      break;
    case hipDeviceAttributeReservedSharedMemPerBlock:
      cdattr = cudaDevAttrReservedSharedMemoryPerBlock;
      break;
    case hipDeviceAttributeSingleToDoublePrecisionPerfRatio:
      cdattr = cudaDevAttrSingleToDoublePrecisionPerfRatio;
      break;
    case hipDeviceAttributeStreamPrioritiesSupported:
      cdattr = cudaDevAttrStreamPrioritiesSupported;
      break;
    case hipDeviceAttributeSurfaceAlignment:
      cdattr = cudaDevAttrSurfaceAlignment;
      break;
    case hipDeviceAttributeTccDriver:
      cdattr = cudaDevAttrTccDriver;
      break;
    case hipDeviceAttributeUnifiedAddressing:
      cdattr = cudaDevAttrUnifiedAddressing;
      break;
#if CUDA_VERSION >= CUDA_11020
    case hipDeviceAttributeMemoryPoolsSupported:
      cdattr = cudaDevAttrMemoryPoolsSupported;
      break;
#endif  // CUDA_VERSION >= CUDA_11020
    case hipDeviceAttributeVirtualMemoryManagementSupported:
      return hipCUResultTohipError(cuDeviceGetAttribute(
          pi, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));
    case hipDeviceAttributeDmaBufSupported:
      return hipCUResultTohipError(
          cuDeviceGetAttribute(pi, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, device));
#if CUDA_VERSION >= CUDA_13000
    case hipDeviceAttributeHostAllocDmaBufSupported:
      return hipCUResultTohipError(
          cuDeviceGetAttribute(pi, CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED, device));
#endif
    case hipDeviceAttributeGPUDirectRDMAWithHipVMMSupported:
      return hipCUResultTohipError(cuDeviceGetAttribute(
          pi, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, device));
#if CUDA_VERSION >= CUDA_11030
    case hipDeviceAttributeGPUDirectRDMASupported:
      cdattr = cudaDevAttrGPUDirectRDMASupported;
      break;
    case hipDeviceAttributeGPUDirectRDMAFlushWritesOptions:
      cdattr = cudaDevAttrGPUDirectRDMAFlushWritesOptions;
      break;
    case hipDeviceAttributeGPUDirectRDMAWritesOrdering:
      cdattr = cudaDevAttrGPUDirectRDMAWritesOrdering;
      break;
#endif  // CUDA_VERSION >= CUDA_11030
#if CUDA_VERSION >= CUDA_12040
    case hipDeviceAttributeHandleTypeFabricSupported:
      return hipCUResultTohipError(cuDeviceGetAttribute(
          pi, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device));
#endif
    case hipDeviceAttributeAccessPolicyMaxWindowSize:
      cdattr = cudaDevAttrMaxAccessPolicyWindowSize;
      break;
    case hipDeviceAttributeAsyncEngineCount:
      cdattr = cudaDevAttrAsyncEngineCount;
      break;
    case hipDeviceAttributeCanUseHostPointerForRegisteredMem:
      cdattr = cudaDevAttrCanUseHostPointerForRegisteredMem;
      break;
    case hipDeviceAttributeCanUseStreamWaitValue:
      cdattr = cudaDevAttrReserved92;
      break;
    case hipDeviceAttributeComputePreemptionSupported:
      cdattr = cudaDevAttrComputePreemptionSupported;
      break;
    case hipDeviceAttributeHostNativeAtomicSupported:
      cdattr = cudaDevAttrHostNativeAtomicSupported;
      break;
    case hipDeviceAttributeDeviceOverlap:
      cdattr = cudaDevAttrGpuOverlap;
      break;
    case hipDeviceAttributeLocalL1CacheSupported:
      cdattr = cudaDevAttrLocalL1CacheSupported;
      break;
    case hipDeviceAttributeMaxSurface1D:
      cdattr = cudaDevAttrMaxSurface1DWidth;
      break;
    case hipDeviceAttributeMaxTexture1DLinear:
      cdattr = cudaDevAttrMaxTexture1DLinearWidth;
      break;
    case hipDeviceAttributeMaxTexture1DMipmap:
      cdattr = cudaDevAttrMaxTexture1DMipmappedWidth;
      break;
    case hipDeviceAttributeMaxTextureCubemap:
      cdattr = cudaDevAttrMaxTextureCubemapWidth;
      break;
    case hipDeviceAttributePciDomainId:
      cdattr = cudaDevAttrPciDomainId;
      break;
    case hipDeviceAttributePersistingL2CacheMaxSize:
      cdattr = cudaDevAttrMaxPersistingL2CacheSize;
      break;
    case hipDeviceAttributeMaxRegistersPerMultiprocessor:
      cdattr = cudaDevAttrMaxRegistersPerMultiprocessor;
      break;
    case hipDeviceAttributeSharedMemPerBlockOptin:
      cdattr = cudaDevAttrMaxSharedMemoryPerBlockOptin;
      break;
    case hipDeviceAttributeSharedMemPerMultiprocessor:
      cdattr = cudaDevAttrMaxSharedMemoryPerMultiprocessor;
      break;
    case hipDeviceAttributeMemoryPoolSupportedHandleTypes:
      cdattr = cudaDevAttrMemoryPoolSupportedHandleTypes;
      break;
    case hipDeviceAttributeHostNumaId:
      cdattr = cudaDevAttrHostNumaId;
      break;
    default:
      return hipCUDAErrorTohipError(cudaErrorInvalidValue);
  }
  cerror = cudaDeviceGetAttribute(pi, cdattr, device);
  return hipCUDAErrorTohipError(cerror);
}
#if CUDA_VERSION >= CUDA_10020
inline static CUmemAllocationProp hipMemAllocationPropToCUmemAllocationProp(
    const hipMemAllocationProp* prop) {
  CUmemAllocationProp cuProp;
  cuProp.type = (CUmemAllocationType)prop->type;
  cuProp.requestedHandleTypes = (CUmemAllocationHandleType)prop->requestedHandleTypes;
  cuProp.location.type = (CUmemLocationType)prop->location.type;
  cuProp.location.id = prop->location.id;
  cuProp.win32HandleMetaData = prop->win32HandleMetaData;
  cuProp.allocFlags.compressionType = prop->allocFlags.compressionType;
  cuProp.allocFlags.gpuDirectRDMACapable = prop->allocFlags.gpuDirectRDMACapable;
  cuProp.allocFlags.usage = prop->allocFlags.usage;
  cuProp.allocFlags.reserved[0] = prop->allocFlags.reserved[0];
  cuProp.allocFlags.reserved[1] = prop->allocFlags.reserved[1];
  cuProp.allocFlags.reserved[2] = prop->allocFlags.reserved[2];
  cuProp.allocFlags.reserved[3] = prop->allocFlags.reserved[3];
  return cuProp;
}
inline static hipMemAllocationProp CUmemAllocationPropToHipMemAllocationProp(
    const CUmemAllocationProp* prop) {
  hipMemAllocationProp hipProp;
  hipProp.type = (hipMemAllocationType)prop->type;
  hipProp.requestedHandleTypes = (hipMemAllocationHandleType)prop->requestedHandleTypes;
  hipProp.location.type = (hipMemLocationType)prop->location.type;
  hipProp.location.id = prop->location.id;
  hipProp.win32HandleMetaData = prop->win32HandleMetaData;
  hipProp.allocFlags.compressionType = prop->allocFlags.compressionType;
  hipProp.allocFlags.gpuDirectRDMACapable = prop->allocFlags.gpuDirectRDMACapable;
  hipProp.allocFlags.usage = prop->allocFlags.usage;
  hipProp.allocFlags.reserved[0] = prop->allocFlags.reserved[0];
  hipProp.allocFlags.reserved[1] = prop->allocFlags.reserved[1];
  hipProp.allocFlags.reserved[2] = prop->allocFlags.reserved[2];
  hipProp.allocFlags.reserved[3] = prop->allocFlags.reserved[3];
  return hipProp;
}
inline static CUmemLocation hipMemLocationToCUmemLocation(const hipMemLocation* loc) {
  CUmemLocation cuLoc;
  cuLoc.id = loc->id;
  cuLoc.type = (CUmemLocationType)loc->type;
  return cuLoc;
}
inline static CUmemAccessDesc* hipMemAccessDescToCUmemAccessDesc(const hipMemAccessDesc* desc,
                                                                 size_t count) {
  CUmemAccessDesc* cuDesc = (CUmemAccessDesc*)malloc(sizeof(CUmemAccessDesc) * count);
  for (int i = 0; i < count; i++) {
    cuDesc[i].flags = (CUmemAccess_flags)desc[i].flags;
    cuDesc[i].location.id = (desc[i].location).id;
    cuDesc[i].location.type = (CUmemLocationType)((desc[i].location).type);
  }
  return cuDesc;
}
inline static hipError_t hipMemGetAllocationGranularity(size_t* granularity,
                                                        const hipMemAllocationProp* prop,
                                                        hipMemAllocationGranularity_flags option) {
  if (prop == NULL) {
    return hipCUResultTohipError(cuMemGetAllocationGranularity(granularity, NULL, option));
  } else {
    CUmemAllocationProp cuProp = hipMemAllocationPropToCUmemAllocationProp(prop);
    return hipCUResultTohipError(cuMemGetAllocationGranularity(granularity, &cuProp, option));
  }
}
inline static hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* handle, size_t size,
                                      const hipMemAllocationProp* prop, unsigned long long flags) {
  if (prop == NULL) {
    return hipCUResultTohipError(cuMemCreate(handle, size, NULL, flags));
  } else {
    CUmemAllocationProp cuProp = hipMemAllocationPropToCUmemAllocationProp(prop);
    return hipCUResultTohipError(cuMemCreate(handle, size, &cuProp, flags));
  }
}
inline static hipError_t hipMemRelease(hipMemGenericAllocationHandle_t handle) {
  return hipCUResultTohipError(cuMemRelease(handle));
}
inline static hipError_t hipMemAddressFree(void* devPtr, size_t size) {
  return hipCUResultTohipError(cuMemAddressFree((CUdeviceptr)devPtr, size));
}
inline static hipError_t hipMemAddressReserve(void** ptr, size_t size, size_t alignment, void* addr,
                                              unsigned long long flags) {
  return hipCUResultTohipError(
      cuMemAddressReserve((CUdeviceptr*)ptr, size, alignment, (CUdeviceptr)addr, flags));
}
inline static hipError_t hipMemExportToShareableHandle(void* shareableHandle,
                                                       hipMemGenericAllocationHandle_t handle,
                                                       hipMemAllocationHandleType handleType,
                                                       unsigned long long flags) {
  return hipCUResultTohipError(cuMemExportToShareableHandle(
      shareableHandle, handle, (CUmemAllocationHandleType)handleType, flags));
}
inline static hipError_t hipMemGetAccess(unsigned long long* flags, const hipMemLocation* location,
                                         void* ptr) {
  if (location == NULL) {
    return hipCUResultTohipError(cuMemGetAccess(flags, NULL, (CUdeviceptr)ptr));
  } else {
    CUmemLocation loc = hipMemLocationToCUmemLocation(location);
    return hipCUResultTohipError(cuMemGetAccess(flags, &loc, (CUdeviceptr)ptr));
  }
}
inline static hipError_t hipMemGetAllocationPropertiesFromHandle(
    hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t handle) {
  if (prop == NULL) {
    return hipCUResultTohipError(cuMemGetAllocationPropertiesFromHandle(NULL, handle));
  } else {
    CUmemAllocationProp cuProp;
    auto result = cuMemGetAllocationPropertiesFromHandle(&cuProp, handle);
    *prop = CUmemAllocationPropToHipMemAllocationProp(&cuProp);
    return hipCUResultTohipError(result);
  }
}
inline static hipError_t hipMemImportFromShareableHandle(hipMemGenericAllocationHandle_t* handle,
                                                         void* osHandle,
                                                         hipMemAllocationHandleType shHandleType) {
  return hipCUResultTohipError(
      cuMemImportFromShareableHandle(handle, osHandle, (CUmemAllocationHandleType)shHandleType));
}
inline static hipError_t hipMemMap(void* ptr, size_t size, size_t offset,
                                   hipMemGenericAllocationHandle_t handle,
                                   unsigned long long flags) {
  return hipCUResultTohipError(cuMemMap((CUdeviceptr)ptr, size, offset, handle, flags));
}
inline static hipError_t hipMemMapArrayAsync(hipArrayMapInfo* mapInfoList, unsigned int count,
                                             hipStream_t stream) {
  return hipCUResultTohipError(cuMemMapArrayAsync(mapInfoList, count, stream));
}
inline static hipError_t hipMemRetainAllocationHandle(hipMemGenericAllocationHandle_t* handle,
                                                      void* addr) {
  return hipCUResultTohipError(cuMemRetainAllocationHandle(handle, addr));
}
inline static hipError_t hipMemSetAccess(void* ptr, size_t size, const hipMemAccessDesc* desc,
                                         size_t count) {
  if (desc == NULL) {
    return hipCUResultTohipError(cuMemSetAccess((CUdeviceptr)ptr, size, NULL, count));
  } else {
    CUmemAccessDesc* cuDesc = hipMemAccessDescToCUmemAccessDesc(desc, count);
    auto status = hipCUResultTohipError(cuMemSetAccess((CUdeviceptr)ptr, size, cuDesc, count));
    free(cuDesc);
    return status;
  }
}
inline static hipError_t hipMemUnmap(void* ptr, size_t size) {
  return hipCUResultTohipError(cuMemUnmap((CUdeviceptr)ptr, size));
}
#endif  // CUDA_VERSION >= CUDA_10020

#if CUDA_VERSION >= CUDA_12000
inline static hipError_t hipMemGetHandleForAddressRange(void* handle, hipDeviceptr_t dptr,
                                                        size_t size,
                                                        hipMemRangeHandleType handleType,
                                                        unsigned long long flags) {
  return hipCUResultTohipError(
      cuMemGetHandleForAddressRange(handle, dptr, size, handleType, flags));
}
#endif

inline static hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks,
                                                                      const void* func,
                                                                      int blockSize,
                                                                      size_t dynamicSMemSize) {
  return hipCUDAErrorTohipError(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, func, blockSize, dynamicSMemSize));
}

inline static hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      numBlocks, func, blockSize, dynamicSMemSize, flags));
}

inline static hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, hipFunction_t f, int blockSize, size_t dynamicSMemSize) {
  return hipCUResultTohipError(
      cuOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, f, blockSize, dynamicSMemSize));
}

inline static hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, hipFunction_t f, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
  return hipCUResultTohipError(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      numBlocks, f, blockSize, dynamicSMemSize, flags));
}

// TODO - Match CUoccupancyB2DSize
inline static hipError_t hipModuleOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize,
                                                                 hipFunction_t f,
                                                                 size_t dynSharedMemPerBlk,
                                                                 int blockSizeLimit) {
  return hipCUResultTohipError(cuOccupancyMaxPotentialBlockSize(
      gridSize, blockSize, f, NULL, dynSharedMemPerBlk, blockSizeLimit));
}

inline static hipError_t hipOccupancyAvailableDynamicSMemPerBlock(size_t* dynamicSmemSize,
                                                                  const void* func, int numBlocks,
                                                                  int blockSize) {
  return hipCUDAErrorTohipError(
      cudaOccupancyAvailableDynamicSMemPerBlock(dynamicSmemSize, func, numBlocks, blockSize));
}

// TODO - Match CUoccupancyB2DSize
inline static hipError_t hipModuleOccupancyMaxPotentialBlockSizeWithFlags(
    int* gridSize, int* blockSize, hipFunction_t f, size_t dynSharedMemPerBlk, int blockSizeLimit,
    unsigned int flags) {
  return hipCUResultTohipError(cuOccupancyMaxPotentialBlockSizeWithFlags(
      gridSize, blockSize, f, NULL, dynSharedMemPerBlk, blockSizeLimit, flags));
}

inline static hipError_t hipPointerGetAttributes(hipPointerAttribute_t* attributes,
                                                 const void* ptr) {
  struct cudaPointerAttributes cPA;
  hipError_t err = hipCUDAErrorTohipError(cudaPointerGetAttributes(&cPA, ptr));
  if (err == hipSuccess) {
#if (CUDART_VERSION >= 11000)
    auto memType = cPA.type;
#else
    unsigned memType = cPA.memoryType;  // No auto because CUDA 10.2 doesn't force C++11
#endif
    switch (memType) {
      case cudaMemoryTypeDevice:
        attributes->type = hipMemoryTypeDevice;
        break;
      case cudaMemoryTypeHost:
        attributes->type = hipMemoryTypeHost;
        break;
      case cudaMemoryTypeManaged:
        attributes->type = hipMemoryTypeManaged;
        break;
      default:
        return hipErrorInvalidValue;
    }
    attributes->device = cPA.device;
    attributes->devicePointer = cPA.devicePointer;
    attributes->hostPointer = cPA.hostPointer;
    attributes->isManaged = 0;
    attributes->allocationFlags = 0;
  }
  return err;
}

inline static hipError_t hipPointerGetAttribute(void* data, hipPointer_attribute attribute,
                                                hipDeviceptr_t ptr) {
  hipError_t err = hipCUResultTohipError(cuPointerGetAttribute(data, attribute, ptr));
  if (err == hipSuccess && attribute == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE && data != NULL) {
    *(uint32_t*)data = getHipMemoryType(*(CUmemorytype*)data);
  }
  return err;
}

inline static hipError_t hipDrvPointerGetAttributes(unsigned int numAttributes,
                                                    hipPointer_attribute* attributes, void** data,
                                                    hipDeviceptr_t ptr) {
  hipError_t err =
      hipCUResultTohipError(cuPointerGetAttributes(numAttributes, attributes, data, ptr));
  if (err == hipSuccess && attributes != NULL) {
    for (int i = 0; i < numAttributes; i++) {
      if (attributes[i] == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) {
        *((uint32_t**)data)[i] = getHipMemoryType(*((CUmemorytype**)data)[i]);
        break;
      }
    }
  }
  return err;
}

inline static hipError_t hipMemGetInfo(size_t* free, size_t* total) {
  return hipCUDAErrorTohipError(cudaMemGetInfo(free, total));
}

inline static hipError_t hipEventCreate(hipEvent_t* event) {
  return hipCUDAErrorTohipError(cudaEventCreate(event));
}

inline static hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream __dparm(NULL)) {
  return hipCUDAErrorTohipError(cudaEventRecord(event, stream));
}

inline static hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream __dparm(0),
                                                 unsigned int flags __dparm(0)) {
  return hipCUDAErrorTohipError(cudaEventRecordWithFlags(event, stream, flags));
}

inline static hipError_t hipEventSynchronize(hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaEventSynchronize(event));
}

inline static hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
  return hipCUDAErrorTohipError(cudaEventElapsedTime(ms, start, stop));
}

inline static hipError_t hipEventDestroy(hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaEventDestroy(event));
}

inline static hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaStreamCreateWithFlags(stream, flags));
}

inline static hipError_t hipStreamCreateWithPriority(hipStream_t* stream, unsigned int flags,
                                                     int priority) {
  return hipCUDAErrorTohipError(cudaStreamCreateWithPriority(stream, flags, priority));
}

inline static hipError_t hipDeviceGetStreamPriorityRange(int* leastPriority,
                                                         int* greatestPriority) {
  return hipCUDAErrorTohipError(cudaDeviceGetStreamPriorityRange(leastPriority, greatestPriority));
}

inline static hipError_t hipStreamCreate(hipStream_t* stream) {
  return hipCUDAErrorTohipError(cudaStreamCreate(stream));
}

inline static hipError_t hipStreamSynchronize(hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaStreamSynchronize(stream));
}

inline static hipError_t hipStreamDestroy(hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaStreamDestroy(stream));
}

inline static hipError_t hipStreamGetFlags(hipStream_t stream, unsigned int* flags) {
  return hipCUDAErrorTohipError(cudaStreamGetFlags(stream, flags));
}

inline static hipError_t hipStreamGetId(hipStream_t stream, unsigned long long* streamId) {
  return hipCUDAErrorTohipError(cudaStreamGetId(stream, streamId));
}

inline static hipError_t hipStreamGetPriority(hipStream_t stream, int* priority) {
  return hipCUDAErrorTohipError(cudaStreamGetPriority(stream, priority));
}

inline static hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event,
                                            unsigned int flags) {
  return hipCUDAErrorTohipError(cudaStreamWaitEvent(stream, event, flags));
}

inline static hipError_t hipStreamQuery(hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaStreamQuery(stream));
}

inline static hipError_t hipStreamAddCallback(hipStream_t stream, hipStreamCallback_t callback,
                                              void* userData, unsigned int flags) {
  return hipCUDAErrorTohipError(
      cudaStreamAddCallback(stream, (cudaStreamCallback_t)callback, userData, flags));
}

inline static hipError_t hipStreamGetDevice(hipStream_t stream, hipDevice_t* device) {
  hipCtx_t context;
  auto err = hipCUResultTohipError(cuStreamGetCtx(stream, &context));
  if (err != hipSuccess) return err;

  err = hipCUResultTohipError(cuCtxPushCurrent(context));
  if (err != hipSuccess) return err;

  err = hipCUResultTohipError(cuCtxGetDevice(device));
  if (err != hipSuccess) return err;

  return hipCUResultTohipError(cuCtxPopCurrent(&context));
}

inline static hipError_t hipStreamSetAttribute(hipStream_t stream, hipStreamAttrID attr,
                                               const hipStreamAttrValue* value) {
  return hipCUDAErrorTohipError(cudaStreamSetAttribute(stream, attr, value));
}

inline static hipError_t hipStreamGetAttribute(hipStream_t stream, hipStreamAttrID attr,
                                               hipStreamAttrValue* value_out) {
  return hipCUDAErrorTohipError(cudaStreamGetAttribute(stream, attr, value_out));
}

inline static hipError_t hipStreamCopyAttributes(hipStream_t dst, hipStream_t src) {
  return hipCUDAErrorTohipError(cudaStreamCopyAttributes(dst, src));
}

inline static hipError_t hipDriverGetVersion(int* driverVersion) {
  return hipCUDAErrorTohipError(cudaDriverGetVersion(driverVersion));
}

inline static hipError_t hipRuntimeGetVersion(int* runtimeVersion) {
  return hipCUDAErrorTohipError(cudaRuntimeGetVersion(runtimeVersion));
}

inline static hipError_t hipDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
  return hipCUDAErrorTohipError(cudaDeviceCanAccessPeer(canAccessPeer, device, peerDevice));
}

inline static hipError_t hipDeviceDisablePeerAccess(int peerDevice) {
  return hipCUDAErrorTohipError(cudaDeviceDisablePeerAccess(peerDevice));
}

inline static hipError_t hipDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaDeviceEnablePeerAccess(peerDevice, flags));
}

inline static hipError_t hipCtxDisablePeerAccess(hipCtx_t peerCtx) {
  return hipCUResultTohipError(cuCtxDisablePeerAccess(peerCtx));
}

inline static hipError_t hipCtxEnablePeerAccess(hipCtx_t peerCtx, unsigned int flags) {
  return hipCUResultTohipError(cuCtxEnablePeerAccess(peerCtx, flags));
}

inline static hipError_t hipDevicePrimaryCtxGetState(hipDevice_t dev, unsigned int* flags,
                                                     int* active) {
  return hipCUResultTohipError(cuDevicePrimaryCtxGetState(dev, flags, active));
}

inline static hipError_t hipDevicePrimaryCtxRelease(hipDevice_t dev) {
  return hipCUResultTohipError(cuDevicePrimaryCtxRelease(dev));
}

inline static hipError_t hipDevicePrimaryCtxRetain(hipCtx_t* pctx, hipDevice_t dev) {
  return hipCUResultTohipError(cuDevicePrimaryCtxRetain(pctx, dev));
}

inline static hipError_t hipDevicePrimaryCtxReset(hipDevice_t dev) {
  return hipCUResultTohipError(cuDevicePrimaryCtxReset(dev));
}

inline static hipError_t hipDevicePrimaryCtxSetFlags(hipDevice_t dev, unsigned int flags) {
  return hipCUResultTohipError(cuDevicePrimaryCtxSetFlags(dev, flags));
}

inline static hipError_t hipMemGetAddressRange(hipDeviceptr_t* pbase, size_t* psize,
                                               hipDeviceptr_t dptr) {
  return hipCUResultTohipError(cuMemGetAddressRange(pbase, psize, dptr));
}

inline static hipError_t hipMemcpyPeer(void* dst, int dstDevice, const void* src, int srcDevice,
                                       size_t count) {
  return hipCUDAErrorTohipError(cudaMemcpyPeer(dst, dstDevice, src, srcDevice, count));
}

inline static hipError_t hipMemcpyPeerAsync(void* dst, int dstDevice, const void* src,
                                            int srcDevice, size_t count,
                                            hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, stream));
}

// Profile APIs:
inline static hipError_t hipProfilerStart() { return hipCUDAErrorTohipError(cudaProfilerStart()); }

inline static hipError_t hipProfilerStop() { return hipCUDAErrorTohipError(cudaProfilerStop()); }

inline static hipError_t hipGetDeviceFlags(unsigned int* flags) {
  return hipCUDAErrorTohipError(cudaGetDeviceFlags(flags));
}

inline static hipError_t hipSetDeviceFlags(unsigned int flags) {
  return hipCUDAErrorTohipError(cudaSetDeviceFlags(flags));
}

inline static hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaEventCreateWithFlags(event, flags));
}

inline static hipError_t hipEventQuery(hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaEventQuery(event));
}

inline static hipError_t hipCtxCreate(hipCtx_t* ctx, unsigned int flags, hipDevice_t device) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ uses a different signature with CUctxCreateParams
  CUctxCreateParams params;
  memset(&params, 0, sizeof(params));
  return hipCUResultTohipError(cuCtxCreate(ctx, &params, flags, device));
#else
  return hipCUResultTohipError(cuCtxCreate(ctx, flags, device));
#endif
}

inline static hipError_t hipCtxDestroy(hipCtx_t ctx) {
  return hipCUResultTohipError(cuCtxDestroy(ctx));
}

inline static hipError_t hipDevResourceGenerateDesc(hipDevResourceDesc_t* desc,
                                                    hipDevResource* resources,
                                                    unsigned int nbResources) {
  return hipCUDAErrorTohipError(cudaDevResourceGenerateDesc(desc, resources, nbResources));
}

inline static hipError_t hipDevSmResourceSplit(hipDevResource* result, unsigned int nbGroups,
                                               const hipDevResource* input, 
                                               hipDevResource* remainder, unsigned int flags,
                                               hipDevSmResourceGroupParams* groupParams) {
  return hipCUDAErrorTohipError(cudaDevSmResourceSplit(result, nbGroups, input, remainder, flags, groupParams));
}

inline static hipError_t hipDevSmResourceSplitByCount(hipDevResource* result, unsigned int* nbGroups,
                                                      const hipDevResource* input, 
                                                      hipDevResource* remainder, unsigned int flags,
                                                      unsigned int minCount) {
  return hipCUDAErrorTohipError(cudaDevSmResourceSplitByCount(result, nbGroups, input, remainder, flags, minCount));
}

inline static hipError_t hipDeviceGetDevResource(hipDevice_t device, hipDevResource* resource,
                                                 hipDevResourceType type) {
  return hipCUDAErrorTohipError(cudaDeviceGetDevResource(device, resource, type));
}

inline static hipError_t hipGreenCtxCreate(hipExecutionCtx_t* ctx, hipDevResourceDesc_t desc,
                                           int device, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaGreenCtxCreate(ctx, desc, device, flags));
}

inline static hipError_t hipExecutionCtxDestroy(hipExecutionCtx_t ctx) {
  return hipCUDAErrorTohipError(cudaExecutionCtxDestroy(ctx));
}

inline static hipError_t hipExecutionCtxStreamCreate(hipStream_t* stream, hipExecutionCtx_t greenctx,
                                                      unsigned int flags, int priority) {
  return hipCUDAErrorTohipError(cudaExecutionCtxStreamCreate(stream, greenctx, flags, priority));
}

inline static hipError_t hipDeviceGetExecutionCtx(hipExecutionCtx_t* ctx, int device) {
  return hipCUDAErrorTohipError(cudaDeviceGetExecutionCtx(ctx, device));
}

inline static hipError_t hipExecutionCtxGetDevResource(hipExecutionCtx_t ctx, hipDevResource* resource,
                                                        hipDevResourceType type) {
  return hipCUDAErrorTohipError(cudaExecutionCtxGetDevResource(ctx, resource, type));
}

inline static hipError_t hipExecutionCtxGetDevice(int* device, hipExecutionCtx_t ctx) {
  return hipCUDAErrorTohipError(cudaExecutionCtxGetDevice(device, ctx));
}

inline static hipError_t hipExecutionCtxGetId(hipExecutionCtx_t ctx, unsigned long long* ctxId) {
  return hipCUDAErrorTohipError(cudaExecutionCtxGetId(ctx, ctxId));
}

inline static hipError_t hipStreamGetDevResource(hipStream_t hStream, hipDevResource* resource,
                                                  hipDevResourceType type) {
  return hipCUDAErrorTohipError(cudaStreamGetDevResource(hStream, resource, type));
}

inline static hipError_t hipExecutionCtxRecordEvent(hipExecutionCtx_t ctx, hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaExecutionCtxRecordEvent(ctx, event));
}

inline static hipError_t hipExecutionCtxSynchronize(hipExecutionCtx_t ctx) {
  return hipCUDAErrorTohipError(cudaExecutionCtxSynchronize(ctx));
}

inline static hipError_t hipExecutionCtxWaitEvent(hipExecutionCtx_t ctx, hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaExecutionCtxWaitEvent(ctx, event));
}

inline static hipError_t hipCtxPopCurrent(hipCtx_t* ctx) {
  return hipCUResultTohipError(cuCtxPopCurrent(ctx));
}

inline static hipError_t hipCtxPushCurrent(hipCtx_t ctx) {
  return hipCUResultTohipError(cuCtxPushCurrent(ctx));
}

inline static hipError_t hipCtxSetCurrent(hipCtx_t ctx) {
  return hipCUResultTohipError(cuCtxSetCurrent(ctx));
}

inline static hipError_t hipCtxGetCurrent(hipCtx_t* ctx) {
  return hipCUResultTohipError(cuCtxGetCurrent(ctx));
}

inline static hipError_t hipCtxGetDevice(hipDevice_t* device) {
  return hipCUResultTohipError(cuCtxGetDevice(device));
}

inline static hipError_t hipCtxGetApiVersion(hipCtx_t ctx, unsigned int* apiVersion) {
  return hipCUResultTohipError(cuCtxGetApiVersion(ctx, apiVersion));
}

inline static hipError_t hipCtxGetCacheConfig(hipFuncCache_t* cacheConfig) {
  return hipCUResultTohipError(cuCtxGetCacheConfig((CUfunc_cache*)cacheConfig));
}

inline static hipError_t hipCtxSetCacheConfig(hipFuncCache_t cacheConfig) {
  return hipCUResultTohipError(cuCtxSetCacheConfig((CUfunc_cache)cacheConfig));
}

inline static hipError_t hipCtxSetSharedMemConfig(hipSharedMemConfig config) {
  return hipCUResultTohipError(cuCtxSetSharedMemConfig((CUsharedconfig)config));
}

inline static hipError_t hipCtxGetSharedMemConfig(hipSharedMemConfig* pConfig) {
  return hipCUResultTohipError(cuCtxGetSharedMemConfig((CUsharedconfig*)pConfig));
}

inline static hipError_t hipCtxSynchronize(void) {
  return hipCUResultTohipError(cuCtxSynchronize());
}

inline static hipError_t hipCtxGetFlags(unsigned int* flags) {
  return hipCUResultTohipError(cuCtxGetFlags(flags));
}

inline static hipError_t hipCtxDetach(hipCtx_t ctx) {
  return hipCUResultTohipError(cuCtxDetach(ctx));
}


inline static hipError_t hipDeviceGet(hipDevice_t* device, int ordinal) {
  return hipCUResultTohipError(cuDeviceGet(device, ordinal));
}

inline static hipError_t hipDeviceComputeCapability(int* major, int* minor, hipDevice_t device) {
  return hipCUResultTohipError(cuDeviceComputeCapability(major, minor, device));
}

inline static hipError_t hipDeviceGetName(char* name, int len, hipDevice_t device) {
  return hipCUResultTohipError(cuDeviceGetName(name, len, device));
}

inline static hipError_t hipDeviceGetUuid(hipUUID* uuid, hipDevice_t device) {
  if (uuid == NULL) {
    return hipErrorInvalidValue;
  }
  struct CUuuid_st CUuid;
  hipError_t err = hipCUResultTohipError(cuDeviceGetUuid(&CUuid, device));
  if (err == hipSuccess) {
    strncpy(uuid->bytes, CUuid.bytes, 16);
  }
  return err;
}

#if CUDA_VERSION >= CUDA_10000
inline static hipError_t hipDeviceGetLuid(char* luid, unsigned int* deviceNodeMask,
                                          hipDevice_t device) {
  if (luid == NULL || deviceNodeMask == NULL) {
    return hipErrorInvalidValue;
  }
  return hipCUResultTohipError(cuDeviceGetLuid(luid, deviceNodeMask, device));
}
#endif

inline static hipError_t hipDeviceGetExecAffinitySupport(int* pi, hipExecAffinityType type,
                                                         hipDevice_t dev) {
#if CUDA_VERSION >= CUDA_11040
  if (pi == NULL) {
    return hipErrorInvalidValue;
  }
  int ccMajor = 0;
  CUresult devStatus =
      cuDeviceGetAttribute(&ccMajor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  if (devStatus != CUDA_SUCCESS) {
    return hipCUResultTohipError(devStatus);
  }
  switch (type) {
    case hipExecAffinityTypeCUCount:
      return hipCUResultTohipError(
          cuDeviceGetExecAffinitySupport(pi, CU_EXEC_AFFINITY_TYPE_SM_COUNT, dev));
    case hipExtExecAffinityTypeGranularityCU:
    case hipExtExecAffinityTypeGranularityWGP:
      // CU-masking granularity is AMD-only; no NVIDIA device reports it.
      *pi = 0;
      return hipSuccess;
    default:
      return hipErrorInvalidValue;
  }
#else
  // cuDeviceGetExecAffinitySupport and CUexecAffinityType were introduced in CUDA 11.4.
  (void)pi;
  (void)type;
  (void)dev;
  return hipErrorNotSupported;
#endif
}

inline static hipError_t hipDeviceGetP2PAttribute(int* value, hipDeviceP2PAttr attr, int srcDevice,
                                                  int dstDevice) {
  return hipCUDAErrorTohipError(cudaDeviceGetP2PAttribute(value, attr, srcDevice, dstDevice));
}

inline static hipError_t hipDeviceGetPCIBusId(char* pciBusId, int len, hipDevice_t device) {
  return hipCUDAErrorTohipError(cudaDeviceGetPCIBusId(pciBusId, len, device));
}

inline static hipError_t hipDeviceGetByPCIBusId(int* device, const char* pciBusId) {
  return hipCUDAErrorTohipError(cudaDeviceGetByPCIBusId(device, pciBusId));
}

inline static hipError_t hipDeviceFlushGPUDirectRDMAWrites(
    enum hipFlushGPUDirectRDMAWritesTarget target, enum hipFlushGPUDirectRDMAWritesScope scope) {
  // Validate here rather than deferring to CUDA: cudaDeviceFlushGPUDirectRDMAWrites documents
  // only cudaSuccess and cudaErrorNotSupported, so it is not specified to reject an
  // out-of-domain target or scope. Checking first keeps the hipErrorInvalidValue contract
  // identical on both backends.
  if (target != hipFlushGPUDirectRDMAWritesTargetCurrentDevice) {
    return hipErrorInvalidValue;
  }

#if CUDA_VERSION >= CUDA_11030
  enum cudaFlushGPUDirectRDMAWritesScope cudaScope;
  switch (scope) {
    case hipFlushGPUDirectRDMAWritesToOwner:
      cudaScope = cudaFlushGPUDirectRDMAWritesToOwner;
      break;
    case hipFlushGPUDirectRDMAWritesToAllDevices:
      cudaScope = cudaFlushGPUDirectRDMAWritesToAllDevices;
      break;
    default:
      return hipErrorInvalidValue;
  }

  return hipCUDAErrorTohipError(cudaDeviceFlushGPUDirectRDMAWrites(
      cudaFlushGPUDirectRDMAWritesTargetCurrentDevice, cudaScope));
#else
  if (scope != hipFlushGPUDirectRDMAWritesToOwner &&
      scope != hipFlushGPUDirectRDMAWritesToAllDevices) {
    return hipErrorInvalidValue;
  }
  return hipErrorNotSupported;
#endif  // CUDA_VERSION >= CUDA_11030
}

inline static hipError_t hipDeviceGetSharedMemConfig(hipSharedMemConfig* config) {
  return hipCUDAErrorTohipError(cudaDeviceGetSharedMemConfig(config));
}

inline static hipError_t hipDeviceSetSharedMemConfig(hipSharedMemConfig config) {
  return hipCUDAErrorTohipError(cudaDeviceSetSharedMemConfig(config));
}

inline static hipError_t hipDeviceGetLimit(size_t* pValue, hipLimit_t limit) {
  return hipCUDAErrorTohipError(cudaDeviceGetLimit(pValue, limit));
}

inline static hipError_t hipDeviceSetLimit(hipLimit_t limit, size_t value) {
  return hipCUDAErrorTohipError(cudaDeviceSetLimit(limit, value));
}

inline static hipError_t hipDeviceTotalMem(size_t* bytes, hipDevice_t device) {
  return hipCUResultTohipError(cuDeviceTotalMem(bytes, device));
}

inline static hipError_t hipLinkAddData(hipLinkState_t state, hipJitInputType type, void* data,
                                        size_t size, const char* name, unsigned int numOptions,
                                        hipJitOption* options, void** optionValues) {
  return hipCUResultTohipError(
      cuLinkAddData(state, type, data, size, name, numOptions, options, optionValues));
}
inline static hipError_t hipLinkAddFile(hipLinkState_t state, hipJitInputType type,
                                        const char* path, unsigned int numOptions,
                                        hipJitOption* options, void** optionValues) {
  return hipCUResultTohipError(cuLinkAddFile(state, type, path, numOptions, options, optionValues));
}
inline static hipError_t hipLinkComplete(hipLinkState_t state, void** hipBinOut, size_t* sizeOut) {
  return hipCUResultTohipError(cuLinkComplete(state, hipBinOut, sizeOut));
}
inline static hipError_t hipLinkCreate(unsigned int numOptions, hipJitOption* options,
                                       void** optionValues, hipLinkState_t* stateOut) {
  return hipCUResultTohipError(cuLinkCreate(numOptions, options, optionValues, stateOut));
}
inline static hipError_t hipLinkDestroy(hipLinkState_t state) {
  return hipCUResultTohipError(cuLinkDestroy(state));
}

inline static hipError_t hipModuleLoad(hipModule_t* module, const char* fname) {
  return hipCUResultTohipError(cuModuleLoad(module, fname));
}

inline static hipError_t hipModuleLoadFatBinary(hipModule_t* module, const void* fatbin) {
  return hipCUResultTohipError(cuModuleLoadFatBinary(module, fatbin));
}

inline static hipError_t hipModuleUnload(hipModule_t hmod) {
  CUresult err = cuModuleUnload(hmod);
  // A module obtained from hipLibraryGetModule() is owned by its library, and
  // CUDA reports CUDA_ERROR_NOT_PERMITTED for releasing it here.
  if (err == CUDA_ERROR_NOT_PERMITTED) {
    return hipErrorNotPermitted;
  }
  return hipCUResultTohipError(err);
}

inline static hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t module,
                                              const char* kname) {
  return hipCUResultTohipError(cuModuleGetFunction(function, module, kname));
}

inline static hipError_t hipModuleGetFunctionCount(unsigned int* count, hipModule_t mod) {
  return hipCUResultTohipError(cuModuleGetFunctionCount(count, mod));
}

inline static hipError_t hipModuleEnumerateFunctions(hipFunction_t* functions,
                                                     unsigned int numFunctions, hipModule_t mod) {
  return hipCUResultTohipError(cuModuleEnumerateFunctions(functions, numFunctions, mod));
}

inline static hipError_t hipModuleGetTexRef(hipTexRef* pTexRef, hipModule_t hmod,
                                            const char* name) {
  return hipCUResultTohipError(cuModuleGetTexRef(pTexRef, hmod, name));
}

inline static hipError_t hipFuncGetAttributes(hipFuncAttributes* attr, const void* func) {
  return hipCUDAErrorTohipError(cudaFuncGetAttributes(attr, func));
}

inline static hipError_t hipFuncGetAttribute(int* value, hipFunction_attribute attrib,
                                             hipFunction_t hfunc) {
  return hipCUResultTohipError(cuFuncGetAttribute(value, attrib, hfunc));
}

inline static hipError_t hipModuleGetGlobal(hipDeviceptr_t* dptr, size_t* bytes, hipModule_t hmod,
                                            const char* name) {
  return hipCUResultTohipError(cuModuleGetGlobal(dptr, bytes, hmod, name));
}

inline static hipError_t hipModuleLoadData(hipModule_t* module, const void* image) {
  return hipCUResultTohipError(cuModuleLoadData(module, image));
}
#if CUDA_VERSION >= CUDA_12000
inline static hipError_t hipGetProcAddress(const char* symbol, void** pfn, int version,
                                           uint64_t flags,
                                           hipDriverProcAddressQueryResult* symbolStatus) {
  return hipCUResultTohipError(
      cuGetProcAddress(symbol, pfn, version, flags, (CUdriverProcAddressQueryResult*)symbolStatus));
}
#endif
inline static hipError_t hipModuleLoadDataEx(hipModule_t* module, const void* image,
                                             unsigned int numOptions, hipJitOption* options,
                                             void** optionValues) {
  return hipCUResultTohipError(
      cuModuleLoadDataEx(module, image, numOptions, options, optionValues));
}

inline static hipError_t hipLibraryLoadData(hipLibrary_t* library, const void* code,
                                            hipJitOption* jitOptions, void** jitOptionsValues,
                                            unsigned int numJitOptions,
                                            hipLibraryOption* libraryOptions,
                                            void** libraryOptionValues,
                                            unsigned int numLibraryOptions) {
  return hipCUResultTohipError(cuLibraryLoadData(library, code, jitOptions, jitOptionsValues,
                                                 numJitOptions, libraryOptions, libraryOptionValues,
                                                 numLibraryOptions));
}

inline static hipError_t hipLibraryLoadFromFile(hipLibrary_t* library, const char* fileName,
                                                hipJitOption* jitOptions, void** jitOptionsValues,
                                                unsigned int numJitOptions,
                                                hipLibraryOption* libraryOptions,
                                                void** libraryOptionValues,
                                                unsigned int numLibraryOptions) {
  return hipCUResultTohipError(
      cuLibraryLoadFromFile(library, fileName, jitOptions, jitOptionsValues, numJitOptions,
                            libraryOptions, libraryOptionValues, numLibraryOptions));
}

inline static hipError_t hipLibraryUnload(hipLibrary_t library) {
  return hipCUResultTohipError(cuLibraryUnload(library));
}

inline static hipError_t hipLibraryGetKernel(hipKernel_t* pKernel, hipLibrary_t library,
                                             const char* name) {
  return hipCUResultTohipError(cuLibraryGetKernel(pKernel, library, name));
}

inline static hipError_t hipLibraryGetGlobal(void** dptr, size_t* bytes,
                                             hipLibrary_t library, const char* name) {
  return hipCUDAErrorTohipError(
      cudaLibraryGetGlobal(dptr, bytes, reinterpret_cast<cudaLibrary_t>(library), name));
}

inline static hipError_t hipLibraryGetManaged(void** dptr, size_t* bytes,
                                              hipLibrary_t library, const char* name) {
  return hipCUDAErrorTohipError(
      cudaLibraryGetManaged(dptr, bytes, reinterpret_cast<cudaLibrary_t>(library), name));
}

inline static hipError_t hipLibraryGetModule(hipModule_t* pMod, hipLibrary_t library) {
  return hipCUResultTohipError(cuLibraryGetModule(pMod, library));
}

inline static hipError_t hipLibraryGetKernelCount(unsigned int* count, hipLibrary_t library) {
  return hipCUResultTohipError(cuLibraryGetKernelCount(count, library));
}

inline static hipError_t hipLibraryEnumerateKernels(hipKernel_t* kernels, unsigned int numKernels,
                                                    hipLibrary_t library) {
  return hipCUResultTohipError(cuLibraryEnumerateKernels(kernels, numKernels, library));
}

inline static hipError_t hipKernelGetLibrary(hipLibrary_t* library, hipKernel_t kernel) {
  return hipCUResultTohipError(cuKernelGetLibrary(library, kernel));
}

inline static hipError_t hipKernelGetName(const char** name, hipKernel_t kernel) {
  return hipCUResultTohipError(cuKernelGetName(name, kernel));
}

inline static hipError_t hipKernelGetParamInfo(hipKernel_t kernel, size_t paramIndex,
                                               size_t* paramOffset, size_t* paramSize) {
  return hipCUResultTohipError(cuKernelGetParamInfo(kernel, paramIndex, paramOffset, paramSize));
}
inline static hipError_t hipKernelSetAttribute(hipFunction_attribute attrib, int value, hipKernel_t kernel, hipDevice_t dev) {
  return hipCUResultTohipError(cuKernelSetAttribute(attrib, value, kernel, dev));
}
#if CUDA_VERSION >= CUDA_12080
inline static hipError_t hipKernelSetAttributeForDevice(hipKernel_t kernel, hipFuncAttribute attr,
                                                        int value, int device) {
  return hipCUDAErrorTohipError(cudaKernelSetAttributeForDevice(
      reinterpret_cast<cudaKernel_t>(kernel), static_cast<cudaFuncAttribute>(attr), value, device));
}
#endif

#if CUDA_VERSION >= CUDA_12000
inline static hipError_t hipKernelSetCacheConfig(hipKernel_t kernel, hipFuncCache_t config,
                                                 hipDevice_t dev) {
  return hipCUResultTohipError(cuKernelSetCacheConfig(
      reinterpret_cast<cudaKernel_t>(kernel), static_cast<CUfunc_cache_enum>(config), dev));
}
#endif

inline static hipError_t hipKernelGetFunction(hipFunction_t* pFunc, hipKernel_t kernel) {
  return hipCUResultTohipError(cuKernelGetFunction(pFunc, kernel));
}

inline static hipError_t hipKernelGetAttribute(int* pi, hipFunction_attribute attrib, hipKernel_t kernel,
                                               hipDevice_t dev) {
  return hipCUResultTohipError(cuKernelGetAttribute(pi, attrib, kernel, dev));
}

inline static hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks,
                                         dim3 dimBlocks, void** args, size_t sharedMemBytes,
                                         hipStream_t stream) {
  return hipCUDAErrorTohipError(
      cudaLaunchKernel(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream));
}

inline static hipError_t hipLaunchKernelExC(const hipLaunchConfig_t* config, const void* func,
                                            void** args) {
  return hipCUDAErrorTohipError(cudaLaunchKernelExC(config, func, args));
}

inline static hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned int gridDimX,
                                               unsigned int gridDimY, unsigned int gridDimZ,
                                               unsigned int blockDimX, unsigned int blockDimY,
                                               unsigned int blockDimZ, unsigned int sharedMemBytes,
                                               hipStream_t stream, void** kernelParams,
                                               void** extra) {
  return hipCUResultTohipError(cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
                                              blockDimZ, sharedMemBytes, stream, kernelParams,
                                              extra));
}

inline static hipError_t hipFuncSetCacheConfig(const void* func, hipFuncCache_t cacheConfig) {
  return hipCUDAErrorTohipError(cudaFuncSetCacheConfig(func, cacheConfig));
}

#if CUDA_VERSION < CUDA_12000
__HIP_DEPRECATED inline static hipError_t hipBindTexture(size_t* offset,
                                                         struct textureReference* tex,
                                                         const void* devPtr,
                                                         const hipChannelFormatDesc* desc,
                                                         size_t size __dparm(UINT_MAX)) {
  return hipCUDAErrorTohipError(cudaBindTexture(offset, tex, devPtr, desc, size));
}

__HIP_DEPRECATED inline static hipError_t hipBindTexture2D(
    size_t* offset, struct textureReference* tex, const void* devPtr,
    const hipChannelFormatDesc* desc, size_t width, size_t height, size_t pitch) {
  return hipCUDAErrorTohipError(cudaBindTexture2D(offset, tex, devPtr, desc, width, height, pitch));
}
#endif  // CUDA_VERSION < CUDA_12000

inline static hipChannelFormatDesc hipCreateChannelDesc(int x, int y, int z, int w,
                                                        hipChannelFormatKind f) {
  return cudaCreateChannelDesc(x, y, z, w, hipChannelFormatKindToCudaChannelFormatKind(f));
}

inline static hipChannelFormatDesc hipCreateChannelDescHalf() {
  int e = (int)sizeof(unsigned short) * 8;
  return cudaCreateChannelDesc(e, 0, 0, 0, cudaChannelFormatKindFloat);
}

inline static hipChannelFormatDesc hipCreateChannelDescHalf1() {
  int e = (int)sizeof(unsigned short) * 8;
  return cudaCreateChannelDesc(e, 0, 0, 0, cudaChannelFormatKindFloat);
}

inline static hipChannelFormatDesc hipCreateChannelDescHalf2() {
  int e = (int)sizeof(unsigned short) * 8;
  return cudaCreateChannelDesc(e, e, 0, 0, cudaChannelFormatKindFloat);
}

inline static hipChannelFormatDesc hipCreateChannelDescHalf4() {
  int e = (int)sizeof(unsigned short) * 8;
  return cudaCreateChannelDesc(e, e, e, e, cudaChannelFormatKindFloat);
}

inline static hipError_t hipCreateTextureObject(hipTextureObject_t* pTexObject,
                                                const hipResourceDesc* pResDesc,
                                                const hipTextureDesc* pTexDesc,
                                                const hipResourceViewDesc* pResViewDesc) {
  return hipCUDAErrorTohipError(
      cudaCreateTextureObject(pTexObject, pResDesc, pTexDesc, pResViewDesc));
}

inline static hipError_t hipDestroyTextureObject(hipTextureObject_t textureObject) {
  return hipCUDAErrorTohipError(cudaDestroyTextureObject(textureObject));
}

inline static hipError_t hipCreateSurfaceObject(hipSurfaceObject_t* pSurfObject,
                                                const hipResourceDesc* pResDesc) {
  return hipCUDAErrorTohipError(cudaCreateSurfaceObject(pSurfObject, pResDesc));
}

inline static hipError_t hipDestroySurfaceObject(hipSurfaceObject_t surfaceObject) {
  return hipCUDAErrorTohipError(cudaDestroySurfaceObject(surfaceObject));
}

inline static hipError_t hipGetTextureObjectResourceDesc(hipResourceDesc* pResDesc,
                                                         hipTextureObject_t textureObject) {
  return hipCUDAErrorTohipError(cudaGetTextureObjectResourceDesc(pResDesc, textureObject));
}

#if CUDA_VERSION < CUDA_12000
__HIP_DEPRECATED inline static hipError_t hipGetTextureReference(
    const struct textureReference** texref, const void* symbol) {
  return hipCUDAErrorTohipError(cudaGetTextureReference(texref, symbol));
}

__HIP_DEPRECATED inline static hipError_t hipGetTextureAlignmentOffset(
    size_t* offset, const struct textureReference* texref) {
  return hipCUDAErrorTohipError(cudaGetTextureAlignmentOffset(offset, texref));
}
#endif

#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGetFuncBySymbol(hipFunction_t* functionPtr, const void* symbolPtr) {
  return hipCUDAErrorTohipError(cudaGetFuncBySymbol(functionPtr, symbolPtr));
}
#endif

inline static hipError_t hipGetChannelDesc(hipChannelFormatDesc* desc, hipArray_const_t array) {
  return hipCUDAErrorTohipError(cudaGetChannelDesc(desc, array));
}

inline static hipError_t hipGetDriverEntryPoint(const char* symbol, void** funcPtr,
                                                unsigned long long flags,
                                                hipDriverEntryPointQueryResult* driverStatus) {
  return hipCUDAErrorTohipError(cudaGetDriverEntryPoint(symbol, funcPtr, flags, driverStatus));
}

inline static hipError_t hipLaunchCooperativeKernel(const void* f, dim3 gridDim, dim3 blockDim,
                                                    void** kernelParams,
                                                    unsigned int sharedMemBytes,
                                                    hipStream_t stream) {
  return hipCUDAErrorTohipError(
      cudaLaunchCooperativeKernel(f, gridDim, blockDim, kernelParams, sharedMemBytes, stream));
}

inline static hipError_t hipModuleLaunchCooperativeKernel(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, hipStream_t stream, void** kernelParams) {
  return hipCUResultTohipError(cuLaunchCooperativeKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX,
                                                         blockDimY, blockDimZ, sharedMemBytes,
                                                         stream, kernelParams));
}

inline static hipError_t hipLaunchCooperativeKernelMultiDevice(hipLaunchParams* launchParamsList,
                                                               int numDevices, unsigned int flags) {
#if CUDA_VERSION < 13000
  // cudaLaunchCooperativeKernelMultiDevice available in CUDA < 13
  return hipCUDAErrorTohipError(
      cudaLaunchCooperativeKernelMultiDevice(launchParamsList, numDevices, flags));
#else
  // cudaLaunchCooperativeKernelMultiDevice removed in CUDA 13+
  return hipErrorNotSupported;
#endif
}

inline static hipError_t hipModuleLaunchCooperativeKernelMultiDevice(
    hipFunctionLaunchParams* launchParamsList, unsigned int numDevices, unsigned int flags) {
  return hipCUResultTohipError(
      cuLaunchCooperativeKernelMultiDevice(launchParamsList, numDevices, flags));
}

inline static hipError_t hipImportExternalSemaphore(
    hipExternalSemaphore_t* extSem_out, const hipExternalSemaphoreHandleDesc* semHandleDesc) {
  return hipCUDAErrorTohipError(cudaImportExternalSemaphore(
      extSem_out, (const struct cudaExternalSemaphoreHandleDesc*)semHandleDesc));
}

inline static hipError_t hipSignalExternalSemaphoresAsync(
    const hipExternalSemaphore_t* extSemArray, const hipExternalSemaphoreSignalParams* paramsArray,
    unsigned int numExtSems, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaSignalExternalSemaphoresAsync(
      extSemArray, (const struct cudaExternalSemaphoreSignalParams*)paramsArray, numExtSems,
      stream));
}
inline static hipError_t hipWaitExternalSemaphoresAsync(
    const hipExternalSemaphore_t* extSemArray, const hipExternalSemaphoreWaitParams* paramsArray,
    unsigned int numExtSems, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaWaitExternalSemaphoresAsync(
      extSemArray, (const struct cudaExternalSemaphoreWaitParams*)paramsArray, numExtSems, stream));
}

inline static hipError_t hipDestroyExternalSemaphore(hipExternalSemaphore_t extSem) {
  return hipCUDAErrorTohipError(cudaDestroyExternalSemaphore(extSem));
}

inline static hipError_t hipImportExternalMemory(hipExternalMemory_t* extMem_out,
                                                 const hipExternalMemoryHandleDesc* memHandleDesc) {
  return hipCUDAErrorTohipError(cudaImportExternalMemory(
      extMem_out, (const struct cudaExternalMemoryHandleDesc*)memHandleDesc));
}

inline static hipError_t hipExternalMemoryGetMappedBuffer(
    void** devPtr, hipExternalMemory_t extMem, const hipExternalMemoryBufferDesc* bufferDesc) {
  return hipCUDAErrorTohipError(cudaExternalMemoryGetMappedBuffer(
      devPtr, extMem, (const struct cudaExternalMemoryBufferDesc*)bufferDesc));
}

inline static hipError_t hipExternalMemoryGetMappedMipmappedArray(
    hipMipmappedArray_t* mipmap, hipExternalMemory_t extMem,
    const hipExternalMemoryMipmappedArrayDesc* mipmapDesc) {
  return hipCUDAErrorTohipError(cudaExternalMemoryGetMappedMipmappedArray(
      (cudaMipmappedArray_t*)mipmap, (cudaExternalMemory_t)extMem,
      (const struct cudaExternalMemoryMipmappedArrayDesc*)mipmapDesc));
}

inline static hipError_t hipDestroyExternalMemory(hipExternalMemory_t extMem) {
  return hipCUDAErrorTohipError(cudaDestroyExternalMemory(extMem));
}

inline static hipError_t hipGraphicsMapResources(int count, hipGraphicsResource_t* resources,
                                                 hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(cudaGraphicsMapResources(count, resources, stream));
}

inline static hipError_t hipGraphicsSubResourceGetMappedArray(hipArray_t* array,
                                                              hipGraphicsResource_t resource,
                                                              unsigned int arrayIndex,
                                                              unsigned int mipLevel) {
  return hipCUDAErrorTohipError(
      cudaGraphicsSubResourceGetMappedArray(array, resource, arrayIndex, mipLevel));
}

inline static hipError_t hipGraphicsResourceGetMappedPointer(void** devPtr, size_t* size,
                                                             hipGraphicsResource_t resource) {
  return hipCUDAErrorTohipError(cudaGraphicsResourceGetMappedPointer(devPtr, size, resource));
}

inline static hipError_t hipGraphicsUnmapResources(int count, hipGraphicsResource_t* resources,
                                                   hipStream_t stream __dparm(0)) {
  return hipCUDAErrorTohipError(cudaGraphicsUnmapResources(count, resources, stream));
}

inline static hipError_t hipGraphicsUnregisterResource(hipGraphicsResource_t resource) {
  return hipCUDAErrorTohipError(cudaGraphicsUnregisterResource(resource));
}

#if CUDA_VERSION >= CUDA_11020
// ========================== HIP Stream Ordered Memory Allocator
// =================================
inline static hipError_t hipDeviceGetDefaultMemPool(hipMemPool_t* mem_pool, int device) {
  return hipCUDAErrorTohipError(cudaDeviceGetDefaultMemPool(mem_pool, device));
}

inline static hipError_t hipDeviceSetMemPool(int device, hipMemPool_t mem_pool) {
  return hipCUDAErrorTohipError(cudaDeviceSetMemPool(device, mem_pool));
}

inline static hipError_t hipDeviceGetMemPool(hipMemPool_t* mem_pool, int device) {
  return hipCUDAErrorTohipError(cudaDeviceGetMemPool(mem_pool, device));
}

inline static hipError_t hipMallocAsync(void** dev_ptr, size_t size, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaMallocAsync(dev_ptr, size, stream));
}

inline static hipError_t hipFreeAsync(void* dev_ptr, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaFreeAsync(dev_ptr, stream));
}

inline static hipError_t hipMemPoolTrimTo(hipMemPool_t mem_pool, size_t min_bytes_to_hold) {
  return hipCUDAErrorTohipError(cudaMemPoolTrimTo(mem_pool, min_bytes_to_hold));
}

inline static hipError_t hipMemPoolSetAttribute(hipMemPool_t mem_pool, hipMemPoolAttr attr,
                                                void* value) {
  return hipCUDAErrorTohipError(cudaMemPoolSetAttribute(mem_pool, attr, value));
}

inline static hipError_t hipMemPoolGetAttribute(hipMemPool_t mem_pool, hipMemPoolAttr attr,
                                                void* value) {
  return hipCUDAErrorTohipError(cudaMemPoolGetAttribute(mem_pool, attr, value));
}

inline static hipError_t hipMemPoolSetAccess(hipMemPool_t mem_pool,
                                             const hipMemAccessDesc* desc_list, size_t count) {
  return hipCUDAErrorTohipError(cudaMemPoolSetAccess(mem_pool, desc_list, count));
}

inline static hipError_t hipMemPoolGetAccess(hipMemAccessFlags* flags, hipMemPool_t mem_pool,
                                             hipMemLocation* location) {
  return hipCUDAErrorTohipError(cudaMemPoolGetAccess(flags, mem_pool, location));
}

inline static hipError_t hipMemPoolCreate(hipMemPool_t* mem_pool,
                                          const hipMemPoolProps* pool_props) {
  return hipCUDAErrorTohipError(cudaMemPoolCreate(mem_pool, pool_props));
}

inline static hipError_t hipMemPoolDestroy(hipMemPool_t mem_pool) {
  return hipCUDAErrorTohipError(cudaMemPoolDestroy(mem_pool));
}

inline static hipError_t hipMallocFromPoolAsync(void** dev_ptr, size_t size, hipMemPool_t mem_pool,
                                                hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaMallocFromPoolAsync(dev_ptr, size, mem_pool, stream));
}

inline static hipError_t hipMemPoolExportToShareableHandle(void* shared_handle,
                                                           hipMemPool_t mem_pool,
                                                           hipMemAllocationHandleType handle_type,
                                                           unsigned int flags) {
  return hipCUDAErrorTohipError(
      cudaMemPoolExportToShareableHandle(shared_handle, mem_pool, handle_type, flags));
}

inline static hipError_t hipMemPoolImportFromShareableHandle(hipMemPool_t* mem_pool,
                                                             void* shared_handle,
                                                             hipMemAllocationHandleType handle_type,
                                                             unsigned int flags) {
  return hipCUDAErrorTohipError(
      cudaMemPoolImportFromShareableHandle(mem_pool, shared_handle, handle_type, flags));
}

inline static hipError_t hipMemPoolExportPointer(hipMemPoolPtrExportData* export_data, void* ptr) {
  return hipCUDAErrorTohipError(cudaMemPoolExportPointer(export_data, ptr));
}

inline static hipError_t hipMemPoolImportPointer(void** ptr, hipMemPool_t mem_pool,
                                                 hipMemPoolPtrExportData* export_data) {
  return hipCUDAErrorTohipError(cudaMemPoolImportPointer(ptr, mem_pool, export_data));
}
#endif  // CUDA_VERSION >= CUDA_11020

#if CUDA_VERSION >= CUDA_13000
static inline CUmemLocation cudaMemLocationToCUmemLocation(cudaMemLocation* in) {
  CUmemLocation out{};

  if (!in) {
    out.type = CU_MEM_LOCATION_TYPE_INVALID;
    return out;
  }

  out.id = in->id;

  switch (in->type) {
    case cudaMemLocationTypeDevice:
      out.type = CU_MEM_LOCATION_TYPE_DEVICE;
      return out;
    case cudaMemLocationTypeHostNuma:
      out.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
      return out;
    default:
      out.type = CU_MEM_LOCATION_TYPE_INVALID;
      return out;
  }
}

static inline CUmemAllocationType cudaMemAllocationTypeToCUmemAllocationType(
    cudaMemAllocationType in) {
  CUmemAllocationType out;
  switch (in) {
    case cudaMemAllocationTypeInvalid:
      return CU_MEM_ALLOCATION_TYPE_INVALID;
    case cudaMemAllocationTypePinned:
      return CU_MEM_ALLOCATION_TYPE_PINNED;
    case cudaMemAllocationTypeManaged:
      return CU_MEM_ALLOCATION_TYPE_MANAGED;
    case cudaMemAllocationTypeMax:
      return CU_MEM_ALLOCATION_TYPE_MAX;
    default:
      return CU_MEM_ALLOCATION_TYPE_INVALID;
  }
}

inline static hipError_t hipMemSetMemPool(hipMemLocation* location, hipMemAllocationType type,
                                          hipMemPool_t pool) {
  CUmemLocation cu_location = cudaMemLocationToCUmemLocation(location);
  CUmemAllocationType cu_allocation_type = cudaMemAllocationTypeToCUmemAllocationType(type);
  return hipCUResultTohipError(cuMemSetMemPool(&cu_location, cu_allocation_type, pool));
}

inline static hipError_t hipMemGetMemPool(hipMemPool_t* pool, hipMemLocation* location,
                                          hipMemAllocationType type) {
  CUmemLocation cu_location = cudaMemLocationToCUmemLocation(location);
  CUmemAllocationType cu_allocation_type = cudaMemAllocationTypeToCUmemAllocationType(type);
  return hipCUResultTohipError(cuMemGetMemPool(pool, &cu_location, cu_allocation_type));
}

inline static hipError_t hipMemGetDefaultMemPool(hipMemPool_t* memPool, hipMemLocation* location,
                                                 hipMemAllocationType type) {
  CUmemLocation cu_location = cudaMemLocationToCUmemLocation(location);
  CUmemAllocationType cu_allocation_type = cudaMemAllocationTypeToCUmemAllocationType(type);
  return hipCUResultTohipError(cuMemGetDefaultMemPool(memPool, &cu_location, cu_allocation_type));
}
#endif // CUDA_VERSION >= CUDA_13000

#ifdef __cplusplus
}
#endif

#ifdef __CUDACC__

template <class T>
inline static hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, T func,
                                                                      int blockSize,
                                                                      size_t dynamicSMemSize) {
  return hipCUDAErrorTohipError(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, func, blockSize, dynamicSMemSize));
}

template <class T>
inline static hipError_t hipOccupancyMaxPotentialBlockSize(int* minGridSize, int* blockSize, T func,
                                                           size_t dynamicSMemSize = 0,
                                                           int blockSizeLimit = 0) {
  return hipCUDAErrorTohipError(cudaOccupancyMaxPotentialBlockSize(
      minGridSize, blockSize, func, dynamicSMemSize, blockSizeLimit));
}

template <typename UnaryFunction, class T>
inline static hipError_t hipOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(
    int* min_grid_size, int* block_size, T func, UnaryFunction block_size_to_dynamic_smem_size,
    int block_size_limit = 0, unsigned int flags = 0) {
  return hipCUDAErrorTohipError(cudaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(
      min_grid_size, block_size, func, block_size_to_dynamic_smem_size, block_size_limit, flags));
}

template <class T>
inline static hipError_t hipOccupancyMaxPotentialBlockSizeWithFlags(int* minGridSize,
                                                                    int* blockSize, T func,
                                                                    size_t dynamicSMemSize = 0,
                                                                    int blockSizeLimit = 0,
                                                                    unsigned int flags = 0) {
  return hipCUDAErrorTohipError(cudaOccupancyMaxPotentialBlockSize(
      minGridSize, blockSize, func, dynamicSMemSize, blockSizeLimit, flags));
}

template <class T>
inline static hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, T func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      numBlocks, func, blockSize, dynamicSMemSize, flags));
}

template <class T>
inline static hipError_t hipOccupancyAvailableDynamicSMemPerBlock(size_t* dynamicSmemSize, T func,
                                                                  int numBlocks, int blockSize) {
  return hipCUDAErrorTohipError(
      cudaOccupancyAvailableDynamicSMemPerBlock(dynamicSmemSize, func, numBlocks, blockSize));
}

#if CUDA_VERSION < CUDA_12000
template <class T, int dim, enum cudaTextureReadMode readMode>
inline static hipError_t hipBindTexture(size_t* offset, const struct texture<T, dim, readMode>& tex,
                                        const void* devPtr, size_t size = UINT_MAX) {
  return hipCUDAErrorTohipError(cudaBindTexture(offset, tex, devPtr, size));
}

template <class T, int dim, enum cudaTextureReadMode readMode>
inline static hipError_t hipBindTexture(size_t* offset, struct texture<T, dim, readMode>& tex,
                                        const void* devPtr, const hipChannelFormatDesc& desc,
                                        size_t size = UINT_MAX) {
  return hipCUDAErrorTohipError(cudaBindTexture(offset, tex, devPtr, desc, size));
}

template <class T, int dim, enum cudaTextureReadMode readMode>
__HIP_DEPRECATED inline static hipError_t hipUnbindTexture(struct texture<T, dim, readMode>* tex) {
  return hipCUDAErrorTohipError(cudaUnbindTexture(tex));
}

template <class T, int dim, enum cudaTextureReadMode readMode>
__HIP_DEPRECATED inline static hipError_t hipUnbindTexture(struct texture<T, dim, readMode>& tex) {
  return hipCUDAErrorTohipError(cudaUnbindTexture(tex));
}

template <class T, int dim, enum cudaTextureReadMode readMode>
__HIP_DEPRECATED inline static hipError_t hipBindTextureToArray(
    struct texture<T, dim, readMode>& tex, hipArray_const_t array,
    const hipChannelFormatDesc& desc) {
  return hipCUDAErrorTohipError(cudaBindTextureToArray(tex, array, desc));
}

template <class T, int dim, enum cudaTextureReadMode readMode>
__HIP_DEPRECATED inline static hipError_t hipBindTextureToArray(
    struct texture<T, dim, readMode>* tex, hipArray_const_t array,
    const hipChannelFormatDesc* desc) {
  return hipCUDAErrorTohipError(cudaBindTextureToArray(tex, array, desc));
}

template <class T, int dim, enum cudaTextureReadMode readMode>
__HIP_DEPRECATED inline static hipError_t hipBindTextureToArray(
    struct texture<T, dim, readMode>& tex, hipArray_const_t array) {
  return hipCUDAErrorTohipError(cudaBindTextureToArray(tex, array));
}
#endif  // CUDA_VERSION < CUDA_12000

template <class T> inline static hipChannelFormatDesc hipCreateChannelDesc() {
  return cudaCreateChannelDesc<T>();
}

template <class T>
inline static hipError_t hipLaunchCooperativeKernel(T f, dim3 gridDim, dim3 blockDim,
                                                    void** kernelParams,
                                                    unsigned int sharedMemBytes,
                                                    hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(f), gridDim, blockDim, kernelParams, sharedMemBytes, stream));
}

inline static hipError_t hipDrvLaunchKernelEx(const HIP_LAUNCH_CONFIG* config, hipFunction_t f,
                                              void** params, void** extra) {
  return hipCUResultTohipError(cuLaunchKernelEx(config, f, params, extra));
}

template <typename... KernelArgs, typename... Params>
inline static hipError_t hipLaunchKernelEx(const hipLaunchConfig_t* config,
                                           void (*kernel)(KernelArgs...), Params&&... args) {
  return hipCUDAErrorTohipError(cudaLaunchKernelEx(config, kernel, std::forward<Params>(args)...));
}

inline static hipError_t hipTexObjectCreate(hipTextureObject_t* pTexObject,
                                            const HIP_RESOURCE_DESC* pResDesc,
                                            const HIP_TEXTURE_DESC* pTexDesc,
                                            const HIP_RESOURCE_VIEW_DESC* pResViewDesc) {
  return hipCUResultTohipError(cuTexObjectCreate(
      (CUtexObject*)pTexObject, (CUDA_RESOURCE_DESC*)pResDesc, pTexDesc, pResViewDesc));
}

inline static hipError_t hipTexObjectDestroy(hipTextureObject_t texObject) {
  return hipCUResultTohipError(cuTexObjectDestroy((CUtexObject)texObject));
}

inline static hipError_t hipTexObjectGetResourceDesc(HIP_RESOURCE_DESC* pResDesc,
                                                     hipTextureObject_t texObject) {
  return hipCUResultTohipError(
      cuTexObjectGetResourceDesc((CUDA_RESOURCE_DESC*)pResDesc, (CUtexObject)texObject));
}

inline static hipError_t hipTexObjectGetResourceViewDesc(HIP_RESOURCE_VIEW_DESC* pResViewDesc,
                                                         hipTextureObject_t texObject) {
  return hipCUResultTohipError(
      cuTexObjectGetResourceViewDesc(pResViewDesc, (CUtexObject)texObject));
}

inline static hipError_t hipTexObjectGetTextureDesc(HIP_TEXTURE_DESC* pTexDesc,
                                                    hipTextureObject_t texObject) {
  return hipCUResultTohipError(cuTexObjectGetTextureDesc(pTexDesc, (CUtexObject)texObject));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefGetArray(hipArray_t* pArray, hipTexRef texRef) {
  return hipCUResultTohipError(cuTexRefGetArray((CUarray*)pArray, texRef));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefGetAddressMode(HIPaddress_mode* pam,
                                                                  hipTexRef hTexRef, int dim) {
  return hipCUResultTohipError(cuTexRefGetAddressMode(pam, hTexRef, dim));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefSetAddressMode(hipTexRef hTexRef, int dim,
                                                                  HIPaddress_mode am) {
  return hipCUResultTohipError(cuTexRefSetAddressMode(hTexRef, dim, am));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefSetFilterMode(hipTexRef hTexRef,
                                                                 hipFilter_mode fm) {
  return hipCUResultTohipError(cuTexRefSetFilterMode(hTexRef, fm));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefGetBorderColor(float* pBorderColor,
                                                                  hipTexRef hTexRef) {
  return hipCUResultTohipError(cuTexRefGetBorderColor(pBorderColor, hTexRef));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefSetBorderColor(hipTexRef hTexRef,
                                                                  float* pBorderColor) {
  return hipCUResultTohipError(cuTexRefSetBorderColor(hTexRef, pBorderColor));
}

inline static hipError_t hipTexRefGetAddress(hipDeviceptr_t* dev_ptr, hipTexRef texRef) {
  return hipCUResultTohipError(cuTexRefGetAddress(dev_ptr, texRef));
}

inline static hipError_t hipTexRefSetAddress(size_t* ByteOffset, hipTexRef hTexRef,
                                             hipDeviceptr_t dptr, size_t bytes) {
  return hipCUResultTohipError(cuTexRefSetAddress(ByteOffset, hTexRef, dptr, bytes));
}

inline static hipError_t hipTexRefSetAddress2D(hipTexRef hTexRef, const CUDA_ARRAY_DESCRIPTOR* desc,
                                               hipDeviceptr_t dptr, size_t Pitch) {
  return hipCUResultTohipError(cuTexRefSetAddress2D(hTexRef, desc, dptr, Pitch));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefGetFormat(hipArray_Format* fmt,
                                                             int* NumPackedComponents,
                                                             hipTexRef hTexRef) {
  return hipCUResultTohipError(cuTexRefGetFormat(fmt, NumPackedComponents, hTexRef));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefSetFormat(hipTexRef hTexRef, hipArray_Format fmt,
                                                             int NumPackedComponents) {
  return hipCUResultTohipError(cuTexRefSetFormat(hTexRef, fmt, NumPackedComponents));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefGetFlags(unsigned int* pFlags,
                                                            hipTexRef hTexRef) {
  return hipCUResultTohipError(cuTexRefGetFlags(pFlags, hTexRef));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefSetFlags(hipTexRef hTexRef, unsigned int Flags) {
  return hipCUResultTohipError(cuTexRefSetFlags(hTexRef, Flags));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefSetArray(hipTexRef hTexRef, hipArray_t hArray,
                                                            unsigned int Flags) {
  return hipCUResultTohipError(cuTexRefSetArray(hTexRef, (CUarray)hArray, Flags));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefGetMaxAnisotropy(int* pmaxAniso,
                                                                    hipTexRef hTexRef) {
  return hipCUResultTohipError(cuTexRefGetMaxAnisotropy(pmaxAniso, hTexRef));
}

__HIP_DEPRECATED inline static hipError_t hipTexRefSetMaxAnisotropy(hipTexRef hTexRef,
                                                                    unsigned int maxAniso) {
  return hipCUResultTohipError(cuTexRefSetMaxAnisotropy(hTexRef, maxAniso));
}

inline static hipError_t hipArrayCreate(hipArray_t* pHandle,
                                        const HIP_ARRAY_DESCRIPTOR* pAllocateArray) {
  return hipCUResultTohipError(cuArrayCreate((CUarray*)pHandle, pAllocateArray));
}

inline static hipError_t hipArrayDestroy(hipArray_t hArray) {
  return hipCUResultTohipError(cuArrayDestroy((CUarray)hArray));
}

inline static hipError_t hipArray3DCreate(hipArray_t* pHandle,
                                          const HIP_ARRAY3D_DESCRIPTOR* pAllocateArray) {
  return hipCUResultTohipError(cuArray3DCreate((CUarray*)pHandle, pAllocateArray));
}

inline static hipError_t hipArrayGetInfo(hipChannelFormatDesc* desc, hipExtent* extent,
                                         unsigned int* flags, hipArray_t array) {
  return hipCUDAErrorTohipError(cudaArrayGetInfo(desc, extent, flags, array));
}

inline static hipError_t hipArrayGetDescriptor(HIP_ARRAY_DESCRIPTOR* pArrayDescriptor,
                                               hipArray_t array) {
  return hipCUResultTohipError(cuArrayGetDescriptor(pArrayDescriptor, (CUarray)array));
}

inline static hipError_t hipArray3DGetDescriptor(HIP_ARRAY3D_DESCRIPTOR* pArrayDescriptor,
                                                 hipArray_t array) {
  return hipCUResultTohipError(cuArray3DGetDescriptor(pArrayDescriptor, (CUarray)array));
}

#if CUDA_VERSION >= CUDA_11020
inline static hipError_t hipArrayGetPlane(hipArray_t* pPlaneArray, hipArray_t hArray,
                                          unsigned int planeIdx) {
  return hipCUResultTohipError(cuArrayGetPlane((CUarray*)pPlaneArray, (CUarray)hArray, planeIdx));
}
#endif

inline static hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode) {
  return hipCUDAErrorTohipError(cudaStreamBeginCapture(stream, mode));
}
#if CUDA_VERSION >= CUDA_12030
inline static hipError_t hipStreamBeginCaptureToGraph(hipStream_t stream, hipGraph_t graph,
                                                      const hipGraphNode_t* dependencies,
                                                      const hipGraphEdgeData* dependencyData,
                                                      size_t numDependencies,
                                                      hipStreamCaptureMode mode) {
  return hipCUDAErrorTohipError(cudaStreamBeginCaptureToGraph(
      stream, graph, dependencies, dependencyData, numDependencies, mode));
}
#endif

#if CUDA_VERSION >= CUDA_13030
typedef struct hipRecaptureCallbackAdapter {
  hipGraphRecaptureCallbackData hipData;
  cudaGraphRecaptureCallbackData cudaData;
} hipRecaptureCallbackAdapter;

inline static cudaError_t hipRecaptureCallbackToCuda(void* data, cudaGraphNode_t node,
                                                     const cudaGraphNodeParams* originalParams,
                                                     const cudaGraphNodeParams* recaptureParams,
                                                     cudaGraphRecaptureStatus status) {
  hipRecaptureCallbackAdapter* adapter = (hipRecaptureCallbackAdapter*)data;
  return hipErrorToCudaError(
      adapter->hipData.callbackFunc(adapter->hipData.userData, node, originalParams,
                                    recaptureParams, static_cast<hipGraphRecaptureStatus>(status)));
}

inline static void CUDART_CB hipRecaptureCallbackAdapterDestroy(void* data) { free(data); }

inline static hipError_t hipStreamBeginRecaptureToGraph(
    hipStream_t stream, hipStreamCaptureMode mode, hipGraph_t graph,
    hipGraphRecaptureCallbackData* callbackData) {
  if (callbackData == NULL) {
    return hipCUDAErrorTohipError(cudaStreamBeginRecaptureToGraph(stream, mode, graph, NULL));
  }
  if (callbackData->callbackFunc == NULL) {
    cudaGraphRecaptureCallbackData cudaData = {NULL, callbackData->userData};
    return hipCUDAErrorTohipError(cudaStreamBeginRecaptureToGraph(stream, mode, graph, &cudaData));
  }

  hipRecaptureCallbackAdapter* adapter =
      (hipRecaptureCallbackAdapter*)malloc(sizeof(hipRecaptureCallbackAdapter));
  if (adapter == NULL) {
    return hipErrorOutOfMemory;
  }
  adapter->hipData = *callbackData;
  adapter->cudaData = cudaGraphRecaptureCallbackData{hipRecaptureCallbackToCuda, adapter};

  cudaUserObject_t object;
  cudaError_t err = cudaUserObjectCreate(&object, adapter, hipRecaptureCallbackAdapterDestroy, 1,
                                         cudaUserObjectNoDestructorSync);
  if (err != cudaSuccess) {
    free(adapter);
    return hipCUDAErrorTohipError(err);
  }

  err = cudaStreamBeginRecaptureToGraph(stream, mode, graph, &adapter->cudaData);
  if (err != cudaSuccess) {
    // The destructor frees the adapter.
    (void)cudaUserObjectRelease(object, 1);
    return hipCUDAErrorTohipError(err);
  }

  // Recapture is active and CUDA may call the callback, so if the retain fails the adapter is
  // leaked rather than freed. Ending the capture to unwind would destroy the caller's graph.
  return hipCUDAErrorTohipError(
      cudaGraphRetainUserObject(graph, object, 1, cudaGraphUserObjectMove));
}
#endif

#if CUDA_VERSION >= CUDA_12030 && CUDA_VERSION < 13000
// Note: cudaGraphNodeGetDependentNodes_v2 only exists in CUDA 12.3-12.x
// In CUDA 13+, the main cudaGraphNodeGetDependentNodes function signature was updated
inline static hipError_t hipGraphNodeGetDependentNodes_v2(hipGraphNode_t node,
                                                          hipGraphNode_t* pDependentNodes,
                                                          hipGraphEdgeData* edgeData,
                                                          size_t* pNumDependentNodes) {
  return hipCUDAErrorTohipError(
      cudaGraphNodeGetDependentNodes_v2(node, pDependentNodes, edgeData, pNumDependentNodes));
}
#endif
inline static hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* pGraph) {
  return hipCUDAErrorTohipError(cudaStreamEndCapture(stream, pGraph));
}

inline static hipError_t hipGraphCreate(hipGraph_t* pGraph, unsigned int flags) {
  return hipCUDAErrorTohipError(cudaGraphCreate(pGraph, flags));
}

inline static hipError_t hipGraphDestroy(hipGraph_t graph) {
  return hipCUDAErrorTohipError(cudaGraphDestroy(graph));
}

inline static hipError_t hipGraphExecDestroy(hipGraphExec_t pGraphExec) {
  return hipCUDAErrorTohipError(cudaGraphExecDestroy(pGraphExec));
}

inline static hipError_t hipGraphInstantiate(hipGraphExec_t* pGraphExec, hipGraph_t graph,
                                             hipGraphNode_t* pErrorNode, char* pLogBuffer,
                                             size_t bufferSize) {
  return hipCUDAErrorTohipError(
      cudaGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize));
}

#if CUDA_VERSION >= CUDA_12000
inline static hipError_t hipGraphInstantiateWithParams(
    hipGraphExec_t* pGraphExec, hipGraph_t graph, hipGraphInstantiateParams* instantiateParams) {
  return hipCUDAErrorTohipError(
      cudaGraphInstantiateWithParams(pGraphExec, graph, instantiateParams));
}

inline static hipError_t hipGraphExecGetFlags(hipGraphExec_t graphExec, unsigned long long* flags) {
  return hipCUDAErrorTohipError(cudaGraphExecGetFlags(graphExec, flags));
}
#endif

#if CUDA_VERSION >= CUDA_11040
inline static hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* pGraphExec, hipGraph_t graph,
                                                      unsigned long long flags) {
  return hipCUDAErrorTohipError(cudaGraphInstantiateWithFlags(pGraphExec, graph, flags));
}

inline hipError_t hipGraphAddMemAllocNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                          const hipGraphNode_t* pDependencies,
                                          size_t numDependencies,
                                          hipMemAllocNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(
      cudaGraphAddMemAllocNode(pGraphNode, graph, pDependencies, numDependencies, pNodeParams));
}

inline hipError_t hipGraphMemAllocNodeGetParams(hipGraphNode_t node,
                                                hipMemAllocNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphMemAllocNodeGetParams(node, pNodeParams));
}

inline hipError_t hipGraphAddMemFreeNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                         const hipGraphNode_t* pDependencies,
                                         size_t numDependencies, void* dev_ptr) {
  return hipCUDAErrorTohipError(
      cudaGraphAddMemFreeNode(pGraphNode, graph, pDependencies, numDependencies, dev_ptr));
}

inline hipError_t hipGraphMemFreeNodeGetParams(hipGraphNode_t node, void* dev_ptr) {
  return hipCUDAErrorTohipError(cudaGraphMemFreeNodeGetParams(node, dev_ptr));
}
#endif
inline static hipError_t hipGraphLaunch(hipGraphExec_t graphExec, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaGraphLaunch(graphExec, stream));
}

inline static hipError_t hipGraphAddKernelNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                               const hipGraphNode_t* pDependencies,
                                               size_t numDependencies,
                                               const hipKernelNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(
      cudaGraphAddKernelNode(pGraphNode, graph, pDependencies, numDependencies, pNodeParams));
}

inline static hipError_t hipGraphAddMemcpyNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                               const hipGraphNode_t* pDependencies,
                                               size_t numDependencies,
                                               const hipMemcpy3DParms* pCopyParams) {
  return hipCUDAErrorTohipError(
      cudaGraphAddMemcpyNode(pGraphNode, graph, pDependencies, numDependencies, pCopyParams));
}

#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGraphAddMemcpyNode1D(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                                 const hipGraphNode_t* pDependencies,
                                                 size_t numDependencies, void* dst, const void* src,
                                                 size_t count, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaGraphAddMemcpyNode1D(pGraphNode, graph, pDependencies,
                                                         numDependencies, dst, src, count, kind));
}
#endif

inline static hipError_t hipGraphAddMemsetNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                               const hipGraphNode_t* pDependencies,
                                               size_t numDependencies,
                                               const hipMemsetParams* pMemsetParams) {
  return hipCUDAErrorTohipError(
      cudaGraphAddMemsetNode(pGraphNode, graph, pDependencies, numDependencies, pMemsetParams));
}

inline static hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t* nodes,
                                          size_t* numNodes) {
  return hipCUDAErrorTohipError(cudaGraphGetNodes(graph, nodes, numNodes));
}

inline static hipError_t hipGraphGetRootNodes(hipGraph_t graph, hipGraphNode_t* pRootNodes,
                                              size_t* pNumRootNodes) {
  return hipCUDAErrorTohipError(cudaGraphGetRootNodes(graph, pRootNodes, pNumRootNodes));
}

inline static hipError_t hipGraphKernelNodeGetParams(hipGraphNode_t node,
                                                     hipKernelNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphKernelNodeGetParams(node, pNodeParams));
}

inline static hipError_t hipGraphKernelNodeSetParams(hipGraphNode_t node,
                                                     const hipKernelNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphKernelNodeSetParams(node, pNodeParams));
}

inline static hipError_t hipGraphKernelNodeSetAttribute(hipGraphNode_t hNode,
                                                        hipKernelNodeAttrID attr,
                                                        const hipKernelNodeAttrValue* value) {
  return hipCUDAErrorTohipError(cudaGraphKernelNodeSetAttribute(hNode, attr, value));
}

inline static hipError_t hipGraphKernelNodeGetAttribute(hipGraphNode_t hNode,
                                                        hipKernelNodeAttrID attr,
                                                        hipKernelNodeAttrValue* value) {
  return hipCUDAErrorTohipError(cudaGraphKernelNodeGetAttribute(hNode, attr, value));
}

inline static hipError_t hipGraphMemcpyNodeGetParams(hipGraphNode_t node,
                                                     hipMemcpy3DParms* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphMemcpyNodeGetParams(node, pNodeParams));
}

inline static hipError_t hipGraphMemcpyNodeSetParams(hipGraphNode_t node,
                                                     const hipMemcpy3DParms* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphMemcpyNodeSetParams(node, pNodeParams));
}

inline static hipError_t hipGraphMemsetNodeGetParams(hipGraphNode_t node,
                                                     hipMemsetParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphMemsetNodeGetParams(node, pNodeParams));
}

inline static hipError_t hipGraphMemsetNodeSetParams(hipGraphNode_t node,
                                                     const hipMemsetParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphMemsetNodeSetParams(node, pNodeParams));
}

inline static hipError_t hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode* mode) {
  return hipCUDAErrorTohipError(cudaThreadExchangeStreamCaptureMode(mode));
}

inline static hipError_t hipGraphExecKernelNodeSetParams(hipGraphExec_t hGraphExec,
                                                         hipGraphNode_t node,
                                                         const hipKernelNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphExecKernelNodeSetParams(hGraphExec, node, pNodeParams));
}

inline static hipError_t hipGraphAddDependencies(hipGraph_t graph, const hipGraphNode_t* from,
                                                 const hipGraphNode_t* to, size_t numDependencies) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature update: edgeData is optional array of edge data.
  // If NULL, default (zeroed) edge data is assumed.
  return hipCUDAErrorTohipError(cudaGraphAddDependencies(graph, from, to, NULL, numDependencies));
#else
  return hipCUDAErrorTohipError(cudaGraphAddDependencies(graph, from, to, numDependencies));
#endif
}

inline static hipError_t hipGraphAddEmptyNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                              const hipGraphNode_t* pDependencies,
                                              size_t numDependencies) {
  return hipCUDAErrorTohipError(
      cudaGraphAddEmptyNode(pGraphNode, graph, pDependencies, numDependencies));
}

inline static hipError_t hipStreamWriteValue32(hipStream_t stream, void* ptr, int32_t value,
                                               unsigned int flags) {
  if (value < 0) {
    printf("Warning! value is negative, CUDA accept positive values\n");
  }
  return hipCUResultTohipError(cuStreamWriteValue32(stream, reinterpret_cast<CUdeviceptr>(ptr),
                                                    static_cast<cuuint32_t>(value), flags));
}

inline static hipError_t hipStreamWriteValue64(hipStream_t stream, void* ptr, int64_t value,
                                               unsigned int flags) {
  if (value < 0) {
    printf("Warning! value is negative, CUDA accept positive values\n");
  }
  return hipCUResultTohipError(cuStreamWriteValue64(stream, reinterpret_cast<CUdeviceptr>(ptr),
                                                    static_cast<cuuint64_t>(value), flags));
}

inline static hipError_t hipStreamWaitValue32(hipStream_t stream, void* ptr, int32_t value,
                                              unsigned int flags,
                                              uint32_t mask __dparm(0xFFFFFFFF)) {
  if (value < 0) {
    printf("Warning! value is negative, CUDA accept positive values\n");
  }
  if (mask != STREAM_OPS_WAIT_MASK_32) {
    printf("Warning! mask will not have impact as CUDA ignores it.\n");
  }
  return hipCUResultTohipError(cuStreamWaitValue32(stream, reinterpret_cast<CUdeviceptr>(ptr),
                                                   static_cast<cuuint32_t>(value), flags));
}

inline static hipError_t hipStreamWaitValue64(hipStream_t stream, void* ptr, int64_t value,
                                              unsigned int flags,
                                              uint64_t mask __dparm(0xFFFFFFFFFFFFFFFF)) {
  if (value < 0) {
    printf("Warning! value is negative, CUDA accept positive values\n");
  }
  if (mask != STREAM_OPS_WAIT_MASK_64) {
    printf("Warning! mask will not have impact as CUDA ignores it.\n");
  }
  return hipCUResultTohipError(cuStreamWaitValue64(stream, reinterpret_cast<CUdeviceptr>(ptr),
                                                   static_cast<cuuint64_t>(value), flags));
}

inline static hipError_t hipStreamBatchMemOp(hipStream_t stream, unsigned int count,
                                             hipStreamBatchMemOpParams* paramArray,
                                             unsigned int flags) {
  CUstreamBatchMemOpParams* cuParamArray = new CUstreamBatchMemOpParams[count];
  hipBatchMemOpParamsTocudaBatchMemOpParams(cuParamArray, paramArray, count);
  return hipCUResultTohipError(cuStreamBatchMemOp(stream, count, cuParamArray, flags));
}

inline static hipError_t hipGraphAddBatchMemOpNode(hipGraphNode_t* phGraphNode, hipGraph_t hGraph,
                                                   const hipGraphNode_t* dependencies,
                                                   size_t numDependencies,
                                                   const hipBatchMemOpNodeParams* nodeParams) {
  CUDA_BATCH_MEM_OP_NODE_PARAMS cuBatchMemOpNodeParams;
  CUstreamBatchMemOpParams* cuParamArray = new CUstreamBatchMemOpParams[nodeParams->count];
  hipBatchMemOpParamsTocudaBatchMemOpParams(cuParamArray, nodeParams->paramArray,
                                            nodeParams->count);
  cuBatchMemOpNodeParams.ctx = (CUcontext)nodeParams->ctx;
  cuBatchMemOpNodeParams.count = nodeParams->count;
  cuBatchMemOpNodeParams.paramArray = cuParamArray;
  cuBatchMemOpNodeParams.flags = nodeParams->flags;
  return hipCUResultTohipError(cuGraphAddBatchMemOpNode(phGraphNode, hGraph, dependencies,
                                                        numDependencies, &cuBatchMemOpNodeParams));
  delete[] cuParamArray;
}

inline static hipError_t hipGraphBatchMemOpNodeGetParams(hipGraphNode_t hNode,
                                                         hipBatchMemOpNodeParams* nodeParams_out) {
  return hipCUResultTohipError(
      cuGraphBatchMemOpNodeGetParams(hNode, (CUDA_BATCH_MEM_OP_NODE_PARAMS*)nodeParams_out));
}

inline static hipError_t hipGraphBatchMemOpNodeSetParams(hipGraphNode_t hNode,
                                                         hipBatchMemOpNodeParams* nodeParams) {
  CUstreamBatchMemOpParams* cuParamArray = new CUstreamBatchMemOpParams[nodeParams->count];
  hipBatchMemOpParamsTocudaBatchMemOpParams(cuParamArray, nodeParams->paramArray,
                                            nodeParams->count);
  CUDA_BATCH_MEM_OP_NODE_PARAMS cuBatchMemOpNodeParams;
  cuBatchMemOpNodeParams.ctx = (CUcontext)nodeParams->ctx;
  cuBatchMemOpNodeParams.count = nodeParams->count;
  cuBatchMemOpNodeParams.paramArray = cuParamArray;
  cuBatchMemOpNodeParams.flags = nodeParams->flags;
  return hipCUResultTohipError(cuGraphBatchMemOpNodeSetParams(hNode, &cuBatchMemOpNodeParams));
  delete[] cuParamArray;
}

inline static hipError_t hipGraphExecBatchMemOpNodeSetParams(
    hipGraphExec_t hGraphExec, hipGraphNode_t hNode, const hipBatchMemOpNodeParams* nodeParams) {
  CUstreamBatchMemOpParams* cuParamArray = new CUstreamBatchMemOpParams[nodeParams->count];
  hipBatchMemOpParamsTocudaBatchMemOpParams(cuParamArray, nodeParams->paramArray,
                                            nodeParams->count);
  CUDA_BATCH_MEM_OP_NODE_PARAMS cuBatchMemOpNodeParams;
  cuBatchMemOpNodeParams.ctx = (CUcontext)nodeParams->ctx;
  cuBatchMemOpNodeParams.count = nodeParams->count;
  cuBatchMemOpNodeParams.paramArray = cuParamArray;
  cuBatchMemOpNodeParams.flags = nodeParams->flags;
  return hipCUResultTohipError(
      cuGraphExecBatchMemOpNodeSetParams(hGraphExec, hNode, &cuBatchMemOpNodeParams));
  delete[] cuParamArray;
}

inline static hipError_t hipGraphRemoveDependencies(hipGraph_t graph, const hipGraphNode_t* from,
                                                    const hipGraphNode_t* to,
                                                    size_t numDependencies) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature update:edgeData is optional array of edge data.
  // If NULL, edge data is assumed to be default (zeroed).
  return hipCUDAErrorTohipError(
      cudaGraphRemoveDependencies(graph, from, to, NULL, numDependencies));
#else
  return hipCUDAErrorTohipError(cudaGraphRemoveDependencies(graph, from, to, numDependencies));
#endif
}

inline static hipError_t hipGraphGetEdges(hipGraph_t graph, hipGraphNode_t* from,
                                          hipGraphNode_t* to, size_t* numEdges) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature update: edgeData is optional location to return edge data
  return hipCUDAErrorTohipError(cudaGraphGetEdges(graph, from, to, NULL, numEdges));
#else
  return hipCUDAErrorTohipError(cudaGraphGetEdges(graph, from, to, numEdges));
#endif
}

inline static hipError_t hipGraphNodeGetDependencies(hipGraphNode_t node,
                                                     hipGraphNode_t* pDependencies,
                                                     size_t* pNumDependencies) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature update:
  // edgeData is optional array to return edge data for each dependency
  return hipCUDAErrorTohipError(
      cudaGraphNodeGetDependencies(node, pDependencies, NULL, pNumDependencies));
#else
  return hipCUDAErrorTohipError(
      cudaGraphNodeGetDependencies(node, pDependencies, pNumDependencies));
#endif
}

inline static hipError_t hipGraphNodeGetDependentNodes(hipGraphNode_t node,
                                                       hipGraphNode_t* pDependentNodes,
                                                       size_t* pNumDependentNodes) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature update:
  // edgeData is optional pointer to return edge data for dependent nodes
  return hipCUDAErrorTohipError(
      cudaGraphNodeGetDependentNodes(node, pDependentNodes, NULL, pNumDependentNodes));
#else
  return hipCUDAErrorTohipError(
      cudaGraphNodeGetDependentNodes(node, pDependentNodes, pNumDependentNodes));
#endif
}

inline static hipError_t hipGraphNodeGetType(hipGraphNode_t node, hipGraphNodeType* pType) {
  return hipCUDAErrorTohipError(cudaGraphNodeGetType(node, pType));
}

inline static hipError_t hipGraphNodeGetLocalId(hipGraphNode_t node, unsigned int* nodeId) {
#if CUDA_VERSION >= CUDA_13010
  return hipCUDAErrorTohipError(cudaGraphNodeGetLocalId(node, nodeId));
#else
  return hipErrorNotSupported;
#endif  // CUDA_VERSION >= CUDA_13010
}

inline static hipError_t hipGraphNodeGetToolsId(hipGraphNode_t node, unsigned long long* toolsId) {
#if CUDA_VERSION >= CUDA_13010
  return hipCUDAErrorTohipError(cudaGraphNodeGetToolsId(node, toolsId));
#else
  return hipErrorNotSupported;
#endif  // CUDA_VERSION >= CUDA_13010
}

inline static hipError_t hipGraphGetId(hipGraph_t graph, unsigned int* graphId) {
#if CUDA_VERSION >= CUDA_13010
  return hipCUDAErrorTohipError(cudaGraphGetId(graph, graphId));
#else
  return hipErrorNotSupported;
#endif  // CUDA_VERSION >= CUDA_13010
}

inline static hipError_t hipGraphExecGetId(hipGraphExec_t graphExec, unsigned int* graphId) {
#if CUDA_VERSION >= CUDA_13010
  return hipCUDAErrorTohipError(cudaGraphExecGetId(graphExec, graphId));
#else
  return hipErrorNotSupported;
#endif  // CUDA_VERSION >= CUDA_13010
}

inline static hipError_t hipGraphDestroyNode(hipGraphNode_t node) {
  return hipCUDAErrorTohipError(cudaGraphDestroyNode(node));
}

inline static hipError_t hipGraphClone(hipGraph_t* pGraphClone, hipGraph_t originalGraph) {
  return hipCUDAErrorTohipError(cudaGraphClone(pGraphClone, originalGraph));
}

inline static hipError_t hipGraphNodeFindInClone(hipGraphNode_t* pNode, hipGraphNode_t originalNode,
                                                 hipGraph_t clonedGraph) {
  return hipCUDAErrorTohipError(cudaGraphNodeFindInClone(pNode, originalNode, clonedGraph));
}

inline static hipError_t hipGraphAddChildGraphNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                                   const hipGraphNode_t* pDependencies,
                                                   size_t numDependencies, hipGraph_t childGraph) {
  return hipCUDAErrorTohipError(
      cudaGraphAddChildGraphNode(pGraphNode, graph, pDependencies, numDependencies, childGraph));
}

inline static hipError_t hipGraphChildGraphNodeGetGraph(hipGraphNode_t node, hipGraph_t* pGraph) {
  return hipCUDAErrorTohipError(cudaGraphChildGraphNodeGetGraph(node, pGraph));
}

#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGraphExecChildGraphNodeSetParams(hipGraphExec_t hGraphExec,
                                                             hipGraphNode_t node,
                                                             hipGraph_t childGraph) {
  return hipCUDAErrorTohipError(cudaGraphExecChildGraphNodeSetParams(hGraphExec, node, childGraph));
}
#endif

inline static hipError_t hipStreamGetCaptureInfo(hipStream_t stream,
                                                 hipStreamCaptureStatus* pCaptureStatus,
                                                 unsigned long long* pId) {
  return hipCUDAErrorTohipError(cudaStreamGetCaptureInfo(stream, pCaptureStatus, pId));
}

#if CUDA_VERSION >= CUDA_11030 && CUDA_VERSION < 13000
// Note: cuStreamGetCaptureInfo_v2 only exists in CUDA 11.3-12.x
// In CUDA 13+, it was superseded by v3
inline static hipError_t hipStreamGetCaptureInfo_v2(
    hipStream_t stream, hipStreamCaptureStatus* captureStatus_out,
    unsigned long long* id_out __dparm(0), hipGraph_t* graph_out __dparm(0),
    const hipGraphNode_t** dependencies_out __dparm(0), size_t* numDependencies_out __dparm(0)) {
  return hipCUResultTohipError(cuStreamGetCaptureInfo_v2(
      stream, reinterpret_cast<CUstreamCaptureStatus*>(captureStatus_out),
      reinterpret_cast<cuuint64_t*>(id_out), graph_out, dependencies_out, numDependencies_out));
}
#endif

inline static hipError_t hipStreamIsCapturing(hipStream_t stream,
                                              hipStreamCaptureStatus* pCaptureStatus) {
  return hipCUDAErrorTohipError(cudaStreamIsCapturing(stream, pCaptureStatus));
}

#if CUDA_VERSION >= CUDA_11030
inline static hipError_t hipStreamUpdateCaptureDependencies(hipStream_t stream,
                                                            hipGraphNode_t* dependencies,
                                                            size_t numDependencies,
                                                            unsigned int flags __dparm(0)) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature update:
  // dependencyData is optional array of data associated with each dependency.
  // If NULL, default (zeroed) data is assumed.
  return hipCUDAErrorTohipError(
      cudaStreamUpdateCaptureDependencies(stream, dependencies, NULL, numDependencies, flags));
#else
  return hipCUDAErrorTohipError(
      cudaStreamUpdateCaptureDependencies(stream, dependencies, numDependencies, flags));
#endif
}
#endif

#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGraphAddEventRecordNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                                    const hipGraphNode_t* pDependencies,
                                                    size_t numDependencies, hipEvent_t event) {
  return hipCUDAErrorTohipError(
      cudaGraphAddEventRecordNode(pGraphNode, graph, pDependencies, numDependencies, event));
}

inline static hipError_t hipGraphAddEventWaitNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                                  const hipGraphNode_t* pDependencies,
                                                  size_t numDependencies, hipEvent_t event) {
  return hipCUDAErrorTohipError(
      cudaGraphAddEventWaitNode(pGraphNode, graph, pDependencies, numDependencies, event));
}
#endif

inline static hipError_t hipGraphAddHostNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                             const hipGraphNode_t* pDependencies,
                                             size_t numDependencies,
                                             const hipHostNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(
      cudaGraphAddHostNode(pGraphNode, graph, pDependencies, numDependencies, pNodeParams));
}

#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGraphAddMemcpyNodeFromSymbol(hipGraphNode_t* pGraphNode,
                                                         hipGraph_t graph,
                                                         const hipGraphNode_t* pDependencies,
                                                         size_t numDependencies, void* dst,
                                                         const void* symbol, size_t count,
                                                         size_t offset, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaGraphAddMemcpyNodeFromSymbol(
      pGraphNode, graph, pDependencies, numDependencies, dst, symbol, count, offset, kind));
}

inline static hipError_t hipGraphAddMemcpyNodeToSymbol(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                                       const hipGraphNode_t* pDependencies,
                                                       size_t numDependencies, const void* symbol,
                                                       const void* src, size_t count, size_t offset,
                                                       hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaGraphAddMemcpyNodeToSymbol(
      pGraphNode, graph, pDependencies, numDependencies, symbol, src, count, offset, kind));
}

inline static hipError_t hipGraphEventRecordNodeSetEvent(hipGraphNode_t node, hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaGraphEventRecordNodeSetEvent(node, event));
}

inline static hipError_t hipGraphEventWaitNodeGetEvent(hipGraphNode_t node, hipEvent_t* event_out) {
  return hipCUDAErrorTohipError(cudaGraphEventWaitNodeGetEvent(node, event_out));
}

inline static hipError_t hipGraphEventWaitNodeSetEvent(hipGraphNode_t node, hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaGraphEventWaitNodeSetEvent(node, event));
}
#endif

inline static hipError_t hipGraphExecHostNodeSetParams(hipGraphExec_t hGraphExec,
                                                       hipGraphNode_t node,
                                                       const hipHostNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphExecHostNodeSetParams(hGraphExec, node, pNodeParams));
}

inline static hipError_t hipGraphExecMemcpyNodeSetParams(hipGraphExec_t hGraphExec,
                                                         hipGraphNode_t node,
                                                         hipMemcpy3DParms* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphExecMemcpyNodeSetParams(hGraphExec, node, pNodeParams));
}

#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGraphExecMemcpyNodeSetParams1D(hipGraphExec_t hGraphExec,
                                                           hipGraphNode_t node, void* dst,
                                                           const void* src, size_t count,
                                                           hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(
      cudaGraphExecMemcpyNodeSetParams1D(hGraphExec, node, dst, src, count, kind));
}

inline static hipError_t hipGraphExecMemcpyNodeSetParamsFromSymbol(hipGraphExec_t hGraphExec,
                                                                   hipGraphNode_t node, void* dst,
                                                                   const void* symbol, size_t count,
                                                                   size_t offset,
                                                                   hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaGraphExecMemcpyNodeSetParamsFromSymbol(
      hGraphExec, node, dst, symbol, count, offset, kind));
}

inline static hipError_t hipGraphExecMemcpyNodeSetParamsToSymbol(
    hipGraphExec_t hGraphExec, hipGraphNode_t node, const void* symbol, const void* src,
    size_t count, size_t offset, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(
      cudaGraphExecMemcpyNodeSetParamsToSymbol(hGraphExec, node, symbol, src, count, offset, kind));
}
#endif

inline static hipError_t hipGraphExecMemsetNodeSetParams(hipGraphExec_t hGraphExec,
                                                         hipGraphNode_t node,
                                                         const hipMemsetParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphExecMemsetNodeSetParams(hGraphExec, node, pNodeParams));
}

inline static hipError_t hipGraphExecUpdate(hipGraphExec_t hGraphExec, hipGraph_t hGraph,
                                            hipGraphNode_t* hErrorNode_out,
                                            hipGraphExecUpdateResult* updateResult_out) {
  return hipCUDAErrorTohipError(
      cudaGraphExecUpdate(hGraphExec, hGraph, hErrorNode_out, updateResult_out));
}

#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGraphMemcpyNodeSetParamsFromSymbol(hipGraphNode_t node, void* dst,
                                                               const void* symbol, size_t count,
                                                               size_t offset, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(
      cudaGraphMemcpyNodeSetParamsFromSymbol(node, dst, symbol, count, offset, kind));
}

inline static hipError_t hipGraphMemcpyNodeSetParamsToSymbol(hipGraphNode_t node,
                                                             const void* symbol, const void* src,
                                                             size_t count, size_t offset,
                                                             hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(
      cudaGraphMemcpyNodeSetParamsToSymbol(node, symbol, src, count, offset, kind));
}

inline static hipError_t hipGraphEventRecordNodeGetEvent(hipGraphNode_t node,
                                                         hipEvent_t* event_out) {
  return hipCUDAErrorTohipError(cudaGraphEventRecordNodeGetEvent(node, event_out));
}
#endif

inline static hipError_t hipGraphHostNodeGetParams(hipGraphNode_t node,
                                                   hipHostNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphHostNodeGetParams(node, pNodeParams));
}

inline static hipError_t hipGraphExecExternalSemaphoresSignalNodeSetParams(
    hipGraphExec_t hGraphExec, hipGraphNode_t hNode,
    const hipExternalSemaphoreSignalNodeParams* nodeParams) {
  return hipCUDAErrorTohipError(
      cudaGraphExecExternalSemaphoresSignalNodeSetParams(hGraphExec, hNode, nodeParams));
}

inline static hipError_t hipGraphExecExternalSemaphoresWaitNodeSetParams(
    hipGraphExec_t hGraphExec, hipGraphNode_t hNode,
    const hipExternalSemaphoreWaitNodeParams* nodeParams) {
  return hipCUDAErrorTohipError(
      cudaGraphExecExternalSemaphoresWaitNodeSetParams(hGraphExec, hNode, nodeParams));
}

inline static hipError_t hipGraphAddExternalSemaphoresSignalNode(
    hipGraphNode_t* pGraphNode, hipGraph_t graph, const hipGraphNode_t* pDependencies,
    size_t numDependencies, const hipExternalSemaphoreSignalNodeParams* nodeParams) {
  return hipCUDAErrorTohipError(cudaGraphAddExternalSemaphoresSignalNode(
      pGraphNode, graph, pDependencies, numDependencies, nodeParams));
}

inline static hipError_t hipGraphAddExternalSemaphoresWaitNode(
    hipGraphNode_t* pGraphNode, hipGraph_t graph, const hipGraphNode_t* pDependencies,
    size_t numDependencies, const hipExternalSemaphoreWaitNodeParams* nodeParams) {
  return hipCUDAErrorTohipError(cudaGraphAddExternalSemaphoresWaitNode(
      pGraphNode, graph, pDependencies, numDependencies, nodeParams));
}

inline static hipError_t hipGraphExternalSemaphoresSignalNodeSetParams(
    hipGraphNode_t hNode, const hipExternalSemaphoreSignalNodeParams* nodeParams) {
  return hipCUDAErrorTohipError(cudaGraphExternalSemaphoresSignalNodeSetParams(hNode, nodeParams));
}

inline static hipError_t hipGraphExternalSemaphoresWaitNodeGetParams(
    hipGraphNode_t hNode, hipExternalSemaphoreWaitNodeParams* paramsOut) {
  return hipCUDAErrorTohipError(cudaGraphExternalSemaphoresWaitNodeGetParams(hNode, paramsOut));
}

inline static hipError_t hipGraphExternalSemaphoresWaitNodeSetParams(
    hipGraphNode_t hNode, const hipExternalSemaphoreWaitNodeParams* nodeParams) {
  return hipCUDAErrorTohipError(cudaGraphExternalSemaphoresWaitNodeSetParams(hNode, nodeParams));
}

inline static hipError_t hipGraphExternalSemaphoresSignalNodeGetParams(
    hipGraphNode_t hNode, hipExternalSemaphoreSignalNodeParams* paramsOut) {
  return hipCUDAErrorTohipError(cudaGraphExternalSemaphoresSignalNodeGetParams(hNode, paramsOut));
}

#if CUDA_VERSION >= CUDA_12020
inline static hipError_t hipGraphAddNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                         const hipGraphNode_t* pDependencies,
                                         size_t numDependencies, hipGraphNodeParams* nodeParams) {
#if CUDA_VERSION >= 13000
  // CUDA 13+ signature update:
  // dependencyData is optional edge data for the dependencies.
  // If NULL, the data is assumed to be default (zeroed) for all dependencies.
  return hipCUDAErrorTohipError(
      cudaGraphAddNode(pGraphNode, graph, pDependencies, NULL, numDependencies, nodeParams));
#else
  return hipCUDAErrorTohipError(
      cudaGraphAddNode(pGraphNode, graph, pDependencies, numDependencies, nodeParams));
#endif
}

inline static hipError_t hipGraphExecNodeSetParams(hipGraphExec_t graphExec, hipGraphNode_t node,
                                                   hipGraphNodeParams* nodeParams) {
  return hipCUDAErrorTohipError(cudaGraphExecNodeSetParams(graphExec, node, nodeParams));
}

inline static hipError_t hipGraphNodeSetParams(hipGraphNode_t node,
                                               hipGraphNodeParams* nodeParams) {
  return hipCUDAErrorTohipError(cudaGraphNodeSetParams(node, nodeParams));
}

inline static hipError_t hipGraphNodeGetParams(hipGraphNode_t node,
                                               hipGraphNodeParams* nodeParams) {
#if CUDA_VERSION >= CUDA_13020
  return hipCUDAErrorTohipError(cudaGraphNodeGetParams(node, nodeParams));
#else
  return hipErrorNotSupported;
#endif
}
#endif

#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGraphMemcpyNodeSetParams1D(hipGraphNode_t node, void* dst,
                                                       const void* src, size_t count,
                                                       hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaGraphMemcpyNodeSetParams1D(node, dst, src, count, kind));
}

inline static hipError_t hipGraphExecEventRecordNodeSetEvent(hipGraphExec_t hGraphExec,
                                                             hipGraphNode_t hNode,
                                                             hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaGraphExecEventRecordNodeSetEvent(hGraphExec, hNode, event));
}

inline static hipError_t hipGraphExecEventWaitNodeSetEvent(hipGraphExec_t hGraphExec,
                                                           hipGraphNode_t hNode, hipEvent_t event) {
  return hipCUDAErrorTohipError(cudaGraphExecEventWaitNodeSetEvent(hGraphExec, hNode, event));
}

inline static hipError_t hipDeviceGetGraphMemAttribute(int device, hipGraphMemAttributeType attr,
                                                       void* value) {
  return hipCUDAErrorTohipError(cudaDeviceGetGraphMemAttribute(device, attr, value));
}

inline static hipError_t hipDeviceGetTexture1DLinearMaxWidth(size_t* maxWidthInElements,
                                                             const hipChannelFormatDesc* fmtDesc,
                                                             int device) {
  return hipCUDAErrorTohipError(
      cudaDeviceGetTexture1DLinearMaxWidth(maxWidthInElements, fmtDesc, device));
}

inline static hipError_t hipDeviceSetGraphMemAttribute(int device, hipGraphMemAttributeType attr,
                                                       void* value) {
  return hipCUDAErrorTohipError(cudaDeviceSetGraphMemAttribute(device, attr, value));
}

inline static hipError_t hipDeviceGraphMemTrim(int device) {
  return hipCUDAErrorTohipError(cudaDeviceGraphMemTrim(device));
}

inline static hipError_t hipLaunchHostFunc(hipStream_t stream, hipHostFn_t fn, void* userData) {
  return hipCUDAErrorTohipError(cudaLaunchHostFunc(stream, fn, userData));
}

inline static hipError_t hipUserObjectCreate(hipUserObject_t* object_out, void* ptr,
                                             hipHostFn_t destroy, unsigned int initialRefcount,
                                             unsigned int flags) {
  return hipCUDAErrorTohipError(
      cudaUserObjectCreate(object_out, ptr, destroy, initialRefcount, flags));
}

inline static hipError_t hipUserObjectRelease(hipUserObject_t object,
                                              unsigned int count __dparm(1)) {
  return hipCUDAErrorTohipError(cudaUserObjectRelease(object, count));
}

inline static hipError_t hipUserObjectRetain(hipUserObject_t object,
                                             unsigned int count __dparm(1)) {
  return hipCUDAErrorTohipError(cudaUserObjectRelease(object, count));
}

inline static hipError_t hipGraphRetainUserObject(hipGraph_t graph, hipUserObject_t object,
                                                  unsigned int count __dparm(1),
                                                  unsigned int flags __dparm(0)) {
  return hipCUDAErrorTohipError(cudaGraphRetainUserObject(graph, object, count, flags));
}

inline static hipError_t hipGraphReleaseUserObject(hipGraph_t graph, hipUserObject_t object,
                                                   unsigned int count __dparm(1)) {
  return hipCUDAErrorTohipError(cudaGraphReleaseUserObject(graph, object, count));
}
#endif

inline static hipError_t hipGraphHostNodeSetParams(hipGraphNode_t node,
                                                   const hipHostNodeParams* pNodeParams) {
  return hipCUDAErrorTohipError(cudaGraphHostNodeSetParams(node, pNodeParams));
}
#if CUDA_VERSION >= CUDA_11030
inline static hipError_t hipGraphDebugDotPrint(hipGraph_t graph, const char* path,
                                               unsigned int flags) {
  return hipCUDAErrorTohipError(cudaGraphDebugDotPrint(graph, path, flags));
}
#endif
#if CUDA_VERSION >= CUDA_11000
inline static hipError_t hipGraphKernelNodeCopyAttributes(hipGraphNode_t hSrc,
                                                          hipGraphNode_t hDst) {
  return hipCUDAErrorTohipError(cudaGraphKernelNodeCopyAttributes(hSrc, hDst));
}
#endif
#if CUDA_VERSION >= CUDA_11060
inline static hipError_t hipGraphNodeSetEnabled(hipGraphExec_t hGraphExec, hipGraphNode_t hNode,
                                                unsigned int isEnabled) {
  return hipCUDAErrorTohipError(cudaGraphNodeSetEnabled(hGraphExec, hNode, isEnabled));
}

inline static hipError_t hipGraphNodeGetEnabled(hipGraphExec_t hGraphExec, hipGraphNode_t hNode,
                                                unsigned int* isEnabled) {
  return hipCUDAErrorTohipError(cudaGraphNodeGetEnabled(hGraphExec, hNode, isEnabled));
}

inline static void hipMemsetParamsToCUDAMemsetNodeParams(CUDA_MEMSET_NODE_PARAMS* cuMemsetParams,
                                                         const hipMemsetParams* memsetParams) {
  cuMemsetParams->dst = reinterpret_cast<CUdeviceptr>(memsetParams->dst);
  cuMemsetParams->elementSize = memsetParams->elementSize;
  cuMemsetParams->height = memsetParams->height;
  cuMemsetParams->pitch = memsetParams->pitch;
  cuMemsetParams->value = memsetParams->value;
  cuMemsetParams->width = memsetParams->width;
}

inline static hipError_t hipDrvGraphAddMemsetNode(hipGraphNode_t* phGraphNode, hipGraph_t hGraph,
                                                  const hipGraphNode_t* dependencies,
                                                  size_t numDependencies,
                                                  const hipMemsetParams* memsetParams,
                                                  hipCtx_t ctx) {
  if (memsetParams == nullptr) {
    return hipCUResultTohipError(
        cuGraphAddMemsetNode(phGraphNode, hGraph, dependencies, numDependencies, nullptr, ctx));
  } else {
    CUDA_MEMSET_NODE_PARAMS cuMemsetParams;
    hipMemsetParamsToCUDAMemsetNodeParams(&cuMemsetParams, memsetParams);
    return hipCUResultTohipError(cuGraphAddMemsetNode(phGraphNode, hGraph, dependencies,
                                                      numDependencies, &cuMemsetParams, ctx));
  }
}

inline static hipError_t hipDrvGraphAddMemcpyNode(hipGraphNode_t* phGraphNode, hipGraph_t hGraph,
                                                  const hipGraphNode_t* dependencies,
                                                  size_t numDependencies,
                                                  const HIP_MEMCPY3D* copyParams, hipCtx_t ctx) {
  if (copyParams == NULL) {
    return hipCUResultTohipError(
        (cuGraphAddMemcpyNode(phGraphNode, hGraph, dependencies, numDependencies, NULL, ctx)));
  } else {
    CUDA_MEMCPY3D cudaCopy = {0};
    hipMemcpy3DTocudaMemcpy3D(&cudaCopy, copyParams);
    return hipCUResultTohipError((cuGraphAddMemcpyNode(
        phGraphNode, hGraph, dependencies, numDependencies, (const CUDA_MEMCPY3D*)&cudaCopy, ctx)));
  }
}

#if CUDA_VERSION >= CUDA_10000
inline static hipError_t hipDrvGraphMemcpyNodeGetParams(hipGraphNode_t hNode,
                                                        HIP_MEMCPY3D* nodeParams) {
  if (nodeParams == nullptr) {
    return hipCUResultTohipError(cuGraphMemcpyNodeGetParams(hNode, nullptr));
  } else {
    CUDA_MEMCPY3D cudaCopy = {0};
    hipError_t err =
        hipCUResultTohipError(cuGraphMemcpyNodeGetParams(hNode, (CUDA_MEMCPY3D*)&cudaCopy));
    cudaMemcpy3DToHipMemcpy3D(nodeParams, &cudaCopy);
    return err;
  }
}

inline static hipError_t hipDrvGraphMemcpyNodeSetParams(hipGraphNode_t hNode,
                                                        HIP_MEMCPY3D* nodeParams) {
  if (nodeParams == nullptr) {
    return hipCUResultTohipError(cuGraphMemcpyNodeSetParams(hNode, nullptr));
  } else {
    CUDA_MEMCPY3D cudaCopy = {0};
    hipMemcpy3DTocudaMemcpy3D(&cudaCopy, nodeParams);
    return hipCUResultTohipError(cuGraphMemcpyNodeSetParams(hNode, (CUDA_MEMCPY3D*)&cudaCopy));
  }
}
#endif

#if CUDA_VERSION >= CUDA_10020
inline static hipError_t hipDrvGraphExecMemcpyNodeSetParams(hipGraphExec_t hGraphExec,
                                                            hipGraphNode_t hNode,
                                                            const HIP_MEMCPY3D* copyParams,
                                                            hipCtx_t ctx) {
  if (copyParams == nullptr) {
    return hipCUResultTohipError(cuGraphExecMemcpyNodeSetParams(hGraphExec, hNode, nullptr, ctx));
  } else {
    CUDA_MEMCPY3D cudaCopy = {0};
    hipMemcpy3DTocudaMemcpy3D(&cudaCopy, copyParams);
    return hipCUResultTohipError(
        cuGraphExecMemcpyNodeSetParams(hGraphExec, hNode, (CUDA_MEMCPY3D*)&cudaCopy, ctx));
  }
}

inline static hipError_t hipDrvGraphExecMemsetNodeSetParams(hipGraphExec_t hGraphExec,
                                                            hipGraphNode_t hNode,
                                                            const hipMemsetParams* memsetParams,
                                                            hipCtx_t ctx) {
  if (memsetParams == nullptr) {
    return hipCUResultTohipError(cuGraphExecMemsetNodeSetParams(hGraphExec, hNode, nullptr, ctx));
  } else {
    CUDA_MEMSET_NODE_PARAMS cuMemsetParams;
    hipMemsetParamsToCUDAMemsetNodeParams(&cuMemsetParams, memsetParams);
    return hipCUResultTohipError(
        cuGraphExecMemsetNodeSetParams(hGraphExec, hNode, &cuMemsetParams, ctx));
  }
}
#endif

#if CUDA_VERSION >= CUDA_11040
inline static hipError_t hipDrvGraphAddMemFreeNode(hipGraphNode_t* phGraphNode, hipGraph_t hGraph,
                                                   const hipGraphNode_t* dependencies,
                                                   size_t numDependencies, hipDeviceptr_t dptr) {
  return hipCUResultTohipError(
      cuGraphAddMemFreeNode(phGraphNode, hGraph, dependencies, numDependencies, dptr));
}
#endif

#endif
#if CUDA_VERSION >= CUDA_11010
inline static hipError_t hipGraphUpload(hipGraphExec_t graphExec, hipStream_t stream) {
  return hipCUDAErrorTohipError(cudaGraphUpload(graphExec, stream));
}
#endif
inline static hipError_t hipMemcpyAtoD(hipDeviceptr_t dstDevice, hipArray_t srcArray,
                                       size_t srcOffset, size_t ByteCount) {
  return hipCUResultTohipError(cuMemcpyAtoD(dstDevice, (CUarray)srcArray, srcOffset, ByteCount));
}
inline static hipError_t hipMemcpyDtoA(hipArray_t dstArray, size_t dstOffset,
                                       hipDeviceptr_t srcDevice, size_t ByteCount) {
  return hipCUResultTohipError(cuMemcpyDtoA((CUarray)dstArray, dstOffset, srcDevice, ByteCount));
}
inline static hipError_t hipMemcpyAtoA(hipArray_t dstArray, size_t dstOffset, hipArray_t srcArray,
                                       size_t srcOffset, size_t ByteCount) {
  return hipCUResultTohipError(
      cuMemcpyAtoA((CUarray)dstArray, dstOffset, (CUarray)srcArray, srcOffset, ByteCount));
}
inline static hipError_t hipMemcpyAtoHAsync(void* dstHost, hipArray_t srcArray, size_t srcOffset,
                                            size_t ByteCount, hipStream_t stream) {
  return hipCUResultTohipError(
      cuMemcpyAtoHAsync(dstHost, (CUarray)srcArray, srcOffset, ByteCount, stream));
}
inline static hipError_t hipMemcpyHtoAAsync(hipArray_t dstArray, size_t dstOffset,
                                            const void* srcHost, size_t ByteCount,
                                            hipStream_t stream) {
  return hipCUResultTohipError(
      cuMemcpyHtoAAsync((CUarray)dstArray, dstOffset, srcHost, ByteCount, stream));
}
inline static hipError_t hipMemcpy2DArrayToArray(hipArray_t dst, size_t wOffsetDst,
                                                 size_t hOffsetDst, hipArray_const_t src,
                                                 size_t wOffsetSrc, size_t hOffsetSrc, size_t width,
                                                 size_t height, hipMemcpyKind kind) {
  return hipCUDAErrorTohipError(cudaMemcpy2DArrayToArray(
      dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, width, height, kind));
}

inline static hipError_t hipSetValidDevices(int* device_arr, int len) {
  return hipCUDAErrorTohipError(cudaSetValidDevices(device_arr, len));
}

#endif  //__CUDACC__

#endif  // HIP_INCLUDE_HIP_NVIDIA_DETAIL_HIP_RUNTIME_API_H
