/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#include "TestBed.hpp"
#include "common/ScopedEnv.hpp"

namespace RcclUnitTesting
{
  TEST(Fp8Verifiable, HostMultiplyOperators)
  {
    struct ProductCase
    {
      float left;
      float right;
      float expected;
    };
    ProductCase const cases[] = {
      {0.0f, 2.0f, 0.0f},
      {1.0f, 1.0f, 1.0f},
      {-2.0f, 3.0f, -6.0f},
      {7.0f, -0.5f, -3.5f},
      {-0.25f, -0.5f, 0.125f},
    };
    for (auto const& product : cases)
    {
      rccl_float8 const leftE4M3(product.left);
      rccl_float8 const rightE4M3(product.right);
      rccl_bfloat8 const leftE5M2(product.left);
      rccl_bfloat8 const rightE5M2(product.right);
      EXPECT_FLOAT_EQ(operator*(leftE4M3, rightE4M3), product.expected);
      EXPECT_FLOAT_EQ(operator*(leftE4M3, product.right), product.expected);
      EXPECT_FLOAT_EQ(operator*(leftE5M2, rightE5M2), product.expected);
      EXPECT_FLOAT_EQ(operator*(leftE5M2, product.right), product.expected);
    }
  }

  static ErrCode PrepareFp8DeviceScalarData(CollectiveArgs& args)
  {
    CHECK_CALL(CheckAllocation(args));
    CHECK_HIP(hipSetDevice(args.deviceId));
    // Six ranks multiply by 1/8 and two by -1/8, so the sum is input/2.
    // Every partial sum is exact in both fp8 formats, regardless of ring order.
    double const input[] = {1.0, 2.0, -1.0, -2.0};
    for (size_t i = 0; i < args.numInputElements; ++i)
    {
      CHECK_CALL(args.outputCpu.Set(args.dataType, i, 0, input[i % 4]));
      CHECK_CALL(args.expected.Set(args.dataType, i, 0, input[i % 4] / 2));
    }
    CHECK_HIP(hipMemcpy(args.inputGpu.ptr, args.outputCpu.ptr,
                        args.numInputElements * DataTypeToBytes(args.dataType), hipMemcpyHostToDevice));
    return TEST_SUCCESS;
  }

  static void RunFp8DeviceScalar(ncclDataType_t const dataType)
  {
    ScopedEnv algo("NCCL_ALGO", "Ring");
    ScopedEnv proto("NCCL_PROTO", "Simple");
    TestBed testBed;
    // PtrUnion writes OCP fp8 on the host. gfx942 needs a separate FNUZ scalar
    // conversion, so this case targets the matching host/device format on gfx950.
    if (!testBed.ev.isGfx95 || testBed.ev.GetNumDetectedGpus() < 8 || testBed.ev.maxGpus < 8)
    {
      GTEST_SKIP() << "This device-scalar test requires eight gfx950 GPUs and UT_MAX_GPUS >= 8.";
    }

    OptionalColArgs options;
    options.scalarMode = ncclScalarDevice;
    PtrUnion scalars;
    scalars.Attach(options.scalarTransport.ptr);
    for (int rank = 0; rank < 8; ++rank)
    {
      ASSERT_EQ(TEST_SUCCESS, scalars.Set(dataType, rank, 0, rank % 4 == 3 ? -0.125 : 0.125));
    }

    testBed.InitComms(TestBed::GetDeviceIdsList(8, 8, testBed.ev.GetGpuPriorityOrder()));
    bool isCorrect = true;
    for (bool inPlace : {false, true})
    {
      if (!isCorrect) break;
      // Three trailing bytes exercise the scalar path after the packed body.
      testBed.SetCollectiveArgs(ncclCollAllReduce, dataType, 1048579, 1048579, options);
      testBed.AllocateMem(inPlace, false);
      testBed.PrepareData(-1, -1, -1, PrepareFp8DeviceScalarData);
      testBed.ExecuteCollectives();
      testBed.ValidateResults(isCorrect);
      testBed.DeallocateMem();
    }
    testBed.DestroyComms();
    testBed.Finalize();
    EXPECT_TRUE(isCorrect);
  }

  TEST(Fp8Verifiable, PreMultScalarDevice_E4M3) { RunFp8DeviceScalar(ncclFloat8e4m3); }
  TEST(Fp8Verifiable, PreMultScalarDevice_E5M2) { RunFp8DeviceScalar(ncclFloat8e5m2); }

  TEST(Fp8Verifiable, SumSimpleByteTail)
  {
    ScopedEnv algo("NCCL_ALGO", "Ring");
    ScopedEnv proto("NCCL_PROTO", "Simple");
    TestBed testBed;
    testBed.RunSimpleSweep({ncclCollAllReduce}, {ncclFloat8e4m3, ncclFloat8e5m2}, {ncclSum}, {0},
                           {1048579}, {false, true}, {false}, {false});
    testBed.Finalize();
  }

  // FP8 reductions validated against one expected result from the verifiable
  // generator; see common/VerifiableFp8.hpp. The reference does not depend
  // on the algorithm, so symmetric sweeps rely on RunSimpleSweep skipping rank
  // configurations whose comms report no symmetric kernel support.
  static void RunFp8VerifiableSweep(ncclFunc_t const funcType,
                                    std::vector<ncclRedOp_t> const& redOps,
                                    MemAllocType const memAllocType)
  {
    TestBed testBed;

    std::vector<ncclFunc_t>     const funcTypes       = {funcType};
    std::vector<ncclDataType_t> const dataTypes       = {ncclFloat8e4m3, ncclFloat8e5m2};
    std::vector<int>            const roots           = {0};
    std::vector<int>            const numElements     = {1048576, 12345, 7};
    std::vector<bool>           const inPlaceList     = {false, true};
    std::vector<bool>           const managedMemList  = {false};
    std::vector<bool>           const useHipGraphList = {false};

    testBed.RunSimpleSweep(funcTypes, dataTypes, redOps, roots, numElements,
                           inPlaceList, managedMemList, useHipGraphList, true, memAllocType);
    testBed.Finalize();
  }

  static std::vector<ncclRedOp_t> const kFp8Ops = {ncclSum, ncclProd, ncclMax, ncclMin};

  TEST(Fp8Verifiable, AllReduce)              { RunFp8VerifiableSweep(ncclCollAllReduce,     kFp8Ops,   MEM_ALLOC_HIP); }
  TEST(Fp8Verifiable, Reduce)                 { RunFp8VerifiableSweep(ncclCollReduce,        kFp8Ops,   MEM_ALLOC_HIP); }
  TEST(Fp8Verifiable, ReduceScatter)          { RunFp8VerifiableSweep(ncclCollReduceScatter, kFp8Ops,   MEM_ALLOC_HIP); }
  TEST(Fp8Verifiable, AllReduceSymmetric)     { RunFp8VerifiableSweep(ncclCollAllReduce,     kFp8Ops,   MEM_ALLOC_SYMMETRIC_WIN); }
  TEST(Fp8Verifiable, ReduceScatterSymmetric) { RunFp8VerifiableSweep(ncclCollReduceScatter, kFp8Ops,   MEM_ALLOC_SYMMETRIC_WIN); }

  // Avg on gfx942 guards two fixed bugs: enqueue.cc once encoded the 1/nRanks PreMulSum
  // scalar as OCP FP8 while the device read it as fnuz, halving the average, and one-rank
  // Avg once aborted because the host and device named the fp8 oneRankReduce differently.
  TEST(Fp8Verifiable, AvgAllReduce)              { RunFp8VerifiableSweep(ncclCollAllReduce,     {ncclAvg}, MEM_ALLOC_HIP); }
  TEST(Fp8Verifiable, AvgReduce)                 { RunFp8VerifiableSweep(ncclCollReduce,        {ncclAvg}, MEM_ALLOC_HIP); }
  TEST(Fp8Verifiable, AvgReduceScatter)          { RunFp8VerifiableSweep(ncclCollReduceScatter, {ncclAvg}, MEM_ALLOC_HIP); }
  TEST(Fp8Verifiable, AvgAllReduceSymmetric)     { RunFp8VerifiableSweep(ncclCollAllReduce,     {ncclAvg}, MEM_ALLOC_SYMMETRIC_WIN); }
  TEST(Fp8Verifiable, AvgReduceScatterSymmetric) { RunFp8VerifiableSweep(ncclCollReduceScatter, {ncclAvg}, MEM_ALLOC_SYMMETRIC_WIN); }
}
