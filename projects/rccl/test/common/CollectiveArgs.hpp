/*************************************************************************
 * Copyright (c) 2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#pragma once
#include <type_traits>

#include "PtrUnion.hpp"
#include "PrepDataFuncs.hpp"
#include "rccl/rccl.h"

namespace RcclUnitTesting
{
  enum MemAllocType
  {
    MEM_ALLOC_HIP           = 0, // Standard hipMalloc
    MEM_ALLOC_MANAGED       = 1, // hipMallocManaged
    MEM_ALLOC_SYMMETRIC_WIN = 2  // ncclMemAlloc + ncclCommWindowRegister
  };
  // Enumeration of all collective functions currently supported
  typedef enum
  {
    ncclCollBroadcast = 0,
    ncclCollReduce,
    ncclCollAllGather,
    ncclCollReduceScatter,
    ncclCollAllReduce,
    ncclCollGather,
    ncclCollScatter,
    ncclCollAlltoAll,
    ncclCollAlltoAllv,
    ncclCollSend,
    ncclCollRecv,
    ncclNumFuncs
  } ncclFunc_t;

  char const ncclFuncNames[ncclNumFuncs][32] =
  {
    "Broadcast",
    "Reduce",
    "AllGather",
    "ReduceScatter",
    "AllReduce",
    "Gather",
    "Scatter",
    "AlltoAll",
    "AlltoAllv",
    "Send",
    "Recv"
  };

  char const ncclDataTypeNames[ncclNumTypes][32] =
  {
    "ncclInt8",
    "ncclUint8",
    "ncclInt32",
    "ncclUint32",
    "ncclInt64",
    "ncclUint64",
    "ncclFloat16",
    "ncclFloat32",
    "ncclFloat64",
    "ncclBfloat16",
    "ncclFloat8e4m3",
    "ncclFloat8e5m2"
  };

  char const ncclRedOpNames[ncclNumOps][32] =
  {
    "sum",
    "prod",
    "max",
    "min",
    "avg"
  };

  class CollectiveArgs;

  #define MAX_RANKS 32
  struct ScalarTransport
  {
    char ptr[MAX_RANKS * sizeof(double)];
  };

  struct OptionalColArgs
  {
    ncclRedOp_t     redOp = ncclSum;
    int             root = 0;               // Used as "peer" for Send/Recv
    ScalarTransport scalarTransport;        // Used for custom reduction operators
    int             scalarMode = -1;        // -1 if scalar not used

    // Bias support for fused AllReduce+Bias operations
    bool            useBias = false;        // Enable bias addition
    void*           biasPtr = nullptr;      // Pointer to bias buffer (GPU memory)
    size_t          biasNumElements = 0;    // Number of elements in bias buffer
    int             biasConstantValue = -1; // If >= 0, use constant value for all bias elements (instead of incremental pattern)
    int             biasPatternPeriod = 0;

    // Input data pattern control (useful for ncclProd to avoid overflow at high rank counts)
    int             inputConstantValue = -1; // If >= 0, use constant value for all input elements (instead of rank-based pattern)

    // allToAllv args
    size_t          sendcounts[MAX_RANKS*MAX_RANKS];
    size_t          sdispls[MAX_RANKS*MAX_RANKS];
    size_t          recvcounts[MAX_RANKS*MAX_RANKS];
    size_t          rdispls[MAX_RANKS*MAX_RANKS];
  };
  // Shipped by value over the parent<->child pipe: fixed-size fields only, a
  // heap pointer would be meaningless in the child.
  static_assert(std::is_trivially_copyable<OptionalColArgs>::value,
                "OptionalColArgs is sent by value over the IPC pipe; "
                "keep it trivially copyable");

  // Function pointer for functions that operate on CollectiveArgs
  // e.g. For filling input / computing expected results
  typedef ErrCode (*CollFuncPtr)(CollectiveArgs &);

  // Workers are exec'd copies of this binary, so under ASLR a parent code address
  // is meaningless in the worker. A CollFuncPtr therefore crosses the pipe as an
  // offset from DefaultPrepareDataFunc, which is constant within one executable
  // image. nullptr maps to offset 0, i.e. DefaultPrepareDataFunc itself.
  inline intptr_t CollFuncPtrToOffset(CollFuncPtr const func)
  {
    return func == nullptr ? 0 : reinterpret_cast<intptr_t>(func) -
                                 reinterpret_cast<intptr_t>(&DefaultPrepareDataFunc);
  }

  inline CollFuncPtr CollFuncPtrFromOffset(intptr_t const offset)
  {
    return reinterpret_cast<CollFuncPtr>(reinterpret_cast<intptr_t>(&DefaultPrepareDataFunc) + offset);
  }

  class CollectiveArgs
  {
  public:
    // Arguments to execute
    int             globalRank;
    int             totalRanks;
    int             deviceId;
    ncclFunc_t      funcType;
    ncclDataType_t  dataType;
    size_t          numInputElements;
    size_t          numOutputElements;
    PtrUnion        localScalar;
    int             streamIdx;
    OptionalColArgs options;

    // Data
    PtrUnion       inputGpu;
    PtrUnion       outputGpu;
    PtrUnion       outputCpu;
    PtrUnion       expected;
    PtrUnion       expectedGpu;        // Device-built expected (UT_DEVICE_DATA mode)
    bool           expectedOnDevice = false; // True once a prep func fills expectedGpu
    bool           usesVerifiableData = false; // Input and expected come from the verifiable generator
    bool           inPlace;
    bool           useManagedMem;
    bool           userRegistered;
    void*          outputRegHandle;
    void*          inputRegHandle;

    ncclWindow_t    inputWin      = nullptr;      // Handle for ncclCommWindowRegister (input)
    ncclWindow_t    outputWin     = nullptr;      // Handle for ncclCommWindowRegister (output)
    size_t         numInputBytesAllocated;
    size_t         numOutputBytesAllocated;
    size_t         numInputElementsAllocated;
    size_t         numOutputElementsAllocated;

    // Bias data for fused AllReduce+Bias operations
    PtrUnion       biasGpu;           // Bias buffer on GPU
    PtrUnion       biasCpu;           // Bias buffer on CPU (for initialization/validation)
    void*          biasRegHandle;     // Handle for registered bias buffer
    size_t         numBiasElements;   // Number of elements in bias buffer
    size_t         numBiasBytesAllocated;  // Number of bytes allocated for bias

    // Set collective arguments
    ErrCode SetArgs(int             const globalRank,
                    int             const totalRanks,
                    int             const deviceId,
                    ncclFunc_t      const funcType,
                    ncclDataType_t  const dataType,
                    size_t          const numInputElements,
                    size_t          const numOutputElements,
                    int             const streamIdx,
                    OptionalColArgs const &optionalArgs = {});

    // Allocates GPU memory for input/output and CPU memory for expected
    // When inPlace is true, input and output share the same memory
    ErrCode AllocateMem(bool   const inPlace,
                        bool   const useManagedMem,
                        bool   const userRegistered);

    // Execute the provided data preparation function to fill input and compute expected results
    ErrCode PrepareData(CollFuncPtr const prepareDataFunc);

    // Compare outputs to expected values
    ErrCode ValidateResults();

    // Deallocate memory
    ErrCode DeallocateMem();

    // Provide a description for the current collective arguments
    std::string GetDescription() const;

    // Returns the number of inputs/outputs based on collective function type
    static void GetNumElementsForFuncType(ncclFunc_t const funcType,
                                          int        const N,
                                          int        const totalRanks,
                                          int*             numInputElements,
                                          int*             numOutputElements);

    // Returns true if collective function performs reduction
    static bool UsesReduce(ncclFunc_t const funcType);

    // Returns true if collective function utilizes a root rank
    static bool UsesRoot(ncclFunc_t const funcType);
    ErrCode AttachMem();

    // In-place collectives share one base allocation. Gather/AllGather keep it in outputGpu
    // and offset inputGpu into it; every other collective keeps it in inputGpu.
    bool   InPlaceBaseIsOutput() const;
    size_t InPlaceBaseBytes() const;
  };
}
