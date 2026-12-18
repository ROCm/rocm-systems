/*************************************************************************
 * Copyright (c) 2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#include "TestBed.hpp"
#include "CallCollectiveForked.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "SingleProcMemRegTestUtils.hpp"
#include "StandaloneUtils.hpp"

namespace RcclUnitTesting
{
  TEST(AllReduce, OutOfPlace)
  {
    TestBed testBed;

    // Configuration
    std::vector<ncclFunc_t>     const funcTypes       = {ncclCollAllReduce};
    std::vector<ncclDataType_t> const dataTypes       = {ncclFloat32, ncclFloat8e4m3, ncclFloat8e5m2};
    std::vector<ncclRedOp_t>    const redOps          = {ncclSum};
    std::vector<int>            const roots           = {0};
    std::vector<int>            const numElements     = {393216, 384};
    std::vector<bool>           const inPlaceList     = {false};
    std::vector<bool>           const managedMemList  = {false};
    std::vector<bool>           const useHipGraphList = {false};

    testBed.RunSimpleSweep(funcTypes, dataTypes, redOps, roots, numElements,
                           inPlaceList, managedMemList, useHipGraphList);
    testBed.Finalize();
  }

  TEST(AllReduce, OutOfPlaceGraph)
  {
    TestBed testBed;

    // Configuration
    std::vector<ncclFunc_t>     const funcTypes       = {ncclCollAllReduce};
    std::vector<ncclDataType_t> const dataTypes       = {ncclFloat16, ncclFloat64, ncclFloat8e4m3, ncclFloat8e5m2};
    std::vector<ncclRedOp_t>    const redOps          = {ncclMin};
    std::vector<int>            const roots           = {0};
    std::vector<int>            const numElements     = {12888};
    std::vector<bool>           const inPlaceList     = {false};
    std::vector<bool>           const managedMemList  = {false};
    std::vector<bool>           const useHipGraphList = {true};

    testBed.RunSimpleSweep(funcTypes, dataTypes, redOps, roots, numElements,
                           inPlaceList, managedMemList, useHipGraphList);
    testBed.Finalize();
  }

  TEST(AllReduce, InPlace)
  {
    TestBed testBed;

    // Configuration
    std::vector<ncclFunc_t>     const funcTypes       = {ncclCollAllReduce};
    std::vector<ncclDataType_t> const dataTypes       = {ncclInt32, ncclInt8};
    std::vector<ncclRedOp_t>    const redOps          = {ncclProd};
    std::vector<int>            const roots           = {0};
    std::vector<int>            const numElements     = {384};
    std::vector<bool>           const inPlaceList     = {true};
    std::vector<bool>           const managedMemList  = {false};
    std::vector<bool>           const useHipGraphList = {false};

    testBed.RunSimpleSweep(funcTypes, dataTypes, redOps, roots, numElements,
                           inPlaceList, managedMemList, useHipGraphList);
    testBed.Finalize();
  }

  TEST(AllReduce, InPlaceGraph)
  {
    TestBed testBed;

    // Configuration
    std::vector<ncclFunc_t>     const funcTypes       = {ncclCollAllReduce};
    std::vector<ncclDataType_t> const dataTypes       = {ncclInt32, ncclFloat8e4m3, ncclFloat8e5m2};
    std::vector<ncclRedOp_t>    const redOps          = {ncclMax};
    std::vector<int>            const roots           = {0};
    std::vector<int>            const numElements     = {393216, 12888, 384};
    std::vector<bool>           const inPlaceList     = {true};
    std::vector<bool>           const managedMemList  = {false};
    std::vector<bool>           const useHipGraphList = {true};

    testBed.RunSimpleSweep(funcTypes, dataTypes, redOps, roots, numElements,
                           inPlaceList, managedMemList, useHipGraphList);
    testBed.Finalize();
  }

  TEST(AllReduce, ManagedMem)
  {
    TestBed testBed;

    // Configuration
    std::vector<ncclFunc_t>     const funcTypes       = {ncclCollAllReduce};
    std::vector<ncclDataType_t> const dataTypes       = {ncclUint8, ncclUint64};
    std::vector<ncclRedOp_t>    const redOps          = {ncclSum};
    std::vector<int>            const roots           = {0};
    std::vector<int>            const numElements     = {2500};
    std::vector<bool>           const inPlaceList     = {false};
    std::vector<bool>           const managedMemList  = {true};
    std::vector<bool>           const useHipGraphList = {false};

    testBed.RunSimpleSweep(funcTypes, dataTypes, redOps, roots, numElements,
                           inPlaceList, managedMemList, useHipGraphList);
    testBed.Finalize();
  }

  TEST(AllReduce, Channels)
  {
    TestBed testBed;
    if(testBed.ev.maxGpus >= 8) {
      if(testBed.ev.isGfx94) {
        // Configuration
        std::vector<ncclFunc_t>     const funcTypes       = {ncclCollAllReduce};
        std::vector<ncclDataType_t> const dataTypes       = {ncclBfloat16};
        std::vector<ncclRedOp_t>    const redOps          = {ncclSum};
        std::vector<int>            const roots           = {0};
        std::vector<int>            const numElements     = {64 * 1024 * 1024, 1024};
        std::vector<bool>           const inPlaceList     = {false};
        std::vector<bool>           const managedMemList  = {false};
        std::vector<bool>           const useHipGraphList = {false, true};
        std::vector<const char *>   const channelList     = {"84", "112"};
        bool                        const enableSweep     = false;
        for (auto channel : channelList) {
          setenv("NCCL_MIN_NCHANNELS", channel, 1);
          testBed.RunSimpleSweep(funcTypes, dataTypes, redOps, roots, numElements,
                                inPlaceList, managedMemList, useHipGraphList, enableSweep);
          testBed.Finalize();
          unsetenv("NCCL_MIN_NCHANNELS");
        }
      }
    }
  }

  TEST(AllReduce, ManagedMemGraph)
  {
    TestBed testBed;

    // Configuration
    std::vector<ncclFunc_t>     const funcTypes       = {ncclCollAllReduce};
    std::vector<ncclDataType_t> const dataTypes       = {ncclFloat64, ncclBfloat16};
    std::vector<ncclRedOp_t>    const redOps          = {ncclSum};
    std::vector<int>            const roots           = {0};
    std::vector<int>            const numElements     = {4314};
    std::vector<bool>           const inPlaceList     = {false};
    std::vector<bool>           const managedMemList  = {true};
    std::vector<bool>           const useHipGraphList = {true};

    testBed.RunSimpleSweep(funcTypes, dataTypes, redOps, roots, numElements,
                           inPlaceList, managedMemList, useHipGraphList);
    testBed.Finalize();
  }

  TEST(AllReduce, SingleProcMemReg)
  {
    SingleProcMemRegTestConfig config;
    config.mode = SingleProcMemRegMode::Enabled;
    config.funcTypes = {ncclCollAllReduce};
    config.dataTypes = {ncclFloat64, ncclFloat32, ncclFloat16,
                        ncclBfloat16, ncclFloat8e4m3, ncclFloat8e5m2};
    config.redOps = {ncclSum};
    config.roots = {0};
    // Unaligned element counts designed to break 16-byte alignment:
    // - 1 elem of FP16 = 2 bytes   (NOT 16-byte aligned)
    // - 3 elems of FP32 = 12 bytes (NOT 16-byte aligned)
    // - 7 elems of FP16 = 14 bytes (NOT 16-byte aligned)
    // - 4314 elems of FP16 = 8,628 bytes (8628 / 16 = 539.25 -> NOT 16-byte aligned)
    // - 5003 elems of FP32 = 20,012 bytes (20012 / 16 = 1250.75 -> NOT 16-byte aligned)
    config.numElements = {1, 3, 7, 4314, 5003, 10000001};
    config.inPlaceList = {true, false};
    config.useHipGraphList = {true, false};
    RunSingleProcMemRegTest(config);
  }

  TEST(AllReduce, SingleProcMemRegDisabled)
  {
    RunSingleProcMemRegDisabledTest(ncclCollAllReduce, ncclFloat32, true);
  }

  // This tests using custom pre-mult scalars reductions
  TEST(AllReduce, PreMultScalar)
  {
    TestBed testBed;

    // Configuration
    ncclFunc_t                  const  funcType      = ncclCollAllReduce;
    std::vector<ncclDataType_t> const& dataTypes     = {ncclFloat32};
    ncclRedOp_t                 const  redOp         = ncclSum;
    std::vector<int>            const  numElements   = {384 * 1024, 384 * 32, 384};
    bool                        const  inPlace       = false;
    bool                        const  useManagedMem = false;

    OptionalColArgs options;

    // Terminate the test as soon as first failure occurs
    bool isCorrect = true;
    for (int totalRanks : testBed.ev.GetNumGpusList())
    for (int isMultiProcess : testBed.ev.GetIsMultiProcessList())
    {
      int const numProcesses = isMultiProcess ? totalRanks : 1;
      const std::vector<int>& gpuPriorityOrder = testBed.ev.GetGpuPriorityOrder();
      testBed.InitComms(TestBed::GetDeviceIdsList(numProcesses, totalRanks, gpuPriorityOrder));

      for (int dataIdx = 0; dataIdx < dataTypes.size() && isCorrect; ++dataIdx)
      {
        ncclDataType_t const dataType = dataTypes[dataIdx];

        // Set scalars per rank
        PtrUnion scalarsPerRank;
        scalarsPerRank.AllocateCpuMem(totalRanks * DataTypeToBytes(dataType));
        for (int i = 0;  i < totalRanks; i++)
        {
          double F = i;
          scalarsPerRank.Set(dataType, i, i, F);
        }
        int const numBytes = totalRanks * DataTypeToBytes(dataType);
        memcpy(options.scalarTransport.ptr, scalarsPerRank.ptr, numBytes);
        scalarsPerRank.FreeCpuMem();

        // Test various scalar residence modes
        for (int scalarMode = 0; scalarMode <= 1 && isCorrect; ++scalarMode)
        {
          if (testBed.ev.showNames)
            TEST_INFO("%s %d-ranks AllReduce (custom-scalar Mode %d %s)",
                 isMultiProcess ? "MP" : "SP",
                 totalRanks, scalarMode, ncclDataTypeNames[dataType]);

          for (int i = 0; i < numElements.size() && isCorrect; ++i)
          {
            options.scalarMode = scalarMode;
            options.redOp = redOp;
            testBed.SetCollectiveArgs(funcType, dataType,
                                      numElements[i], numElements[i],
                                      options);
            // For performance, only allocate and prepare data on largest size
            if (i == 0)
            {
              testBed.AllocateMem(inPlace, useManagedMem);
              testBed.PrepareData();
            }
            testBed.ExecuteCollectives();
            testBed.ValidateResults(isCorrect);
          }
          testBed.DeallocateMem();
        }
      }
      testBed.DestroyComms();
    }
    testBed.Finalize();
  }

  // Regression test for FP8 avg scaling by 1/(2*nRanks) wherever the device fp8 type is
  // FNUZ (AICOMRCCL-1945). It discriminates on gfx942 and the software fallback; where host
  // and device are both OCP it only guards the float scalar, whose host half is pinned in
  // test/host/enqueue/enqueue-test.d/redop.inc. One rank runs the separate oneRankReduce kernel.
  //
  // E5M2 is left out: ExpectedReduceFp8 (test/common/DeviceDataOps.hpp) sums in fp8 and
  // divides last, which disagrees with RCCL's pre-scale for a 2-bit mantissa on unpatched
  // builds too (AICOMRCCL-2321).
  TEST(AllReduce, Fp8Avg)
  {
    TestBed testBed;
    testBed.RunSimpleSweep({ncclCollAllReduce}, {ncclFloat8e4m3}, {ncclAvg},
                           /*roots=*/{0}, /*numElements=*/{384, 1024}, /*inPlaceList=*/{false},
                           /*managedMemList=*/{false}, /*useHipGraphList=*/{false});
    testBed.Finalize();
  }

  TEST(AllReduce, UserBufferRegistration)
  {
    const int nranks = 8;
    size_t count = 2048;
    std::vector<int> sendBuff(count, 0);
    std::vector<int> recvBuff(count, 0);
    std::vector<int> expected(count, 0);

    for (int i = 0; i < count; ++i){
        sendBuff[i] = i;
        expected[i] = i * nranks;
    }
    callCollectiveForked(nranks, ncclCollAllReduce, sendBuff, recvBuff, expected);
  }

  TEST(AllReduce, ManagedMemUserBufferRegistration)
  {
    const int nranks = 8;
    size_t count = 2048;
    std::vector<int> sendBuff(count, 0);
    std::vector<int> recvBuff(count, 0);
    std::vector<int> expected(count, 0);
    const bool use_managed_mem = true;
    for (int i = 0; i < count; ++i){
        sendBuff[i] = i;
        expected[i] = i * nranks;
    }
    callCollectiveForked(nranks, ncclCollAllReduce, sendBuff, recvBuff, expected, use_managed_mem);
  }

  // Out-of-place AllReduce on ncclCommRegister'd buffers driven through TestBed, so the
  // separate input and output registrations and their deregistration are exercised.
  TEST(AllReduce, UserBufferRegistrationTestBed)
  {
    TestBed testBed;
    std::vector<ncclDataType_t> dataTypes;
    testBed.GetSupportedDataTypes(dataTypes, {ncclInt32, ncclFloat32});
    if (dataTypes.empty())
      GTEST_SKIP() << "Skipping... test datatypes excluded by UT_DATATYPES.";

    std::vector<int> const numElements    = {1048576, 1024};
    bool             const inPlace        = false;
    bool             const useManagedMem  = false;
    bool             const userRegistered = true;
    int              const totalRanks     = testBed.ev.maxGpus;
    OptionalColArgs options;
    options.redOp = ncclSum;

    bool isCorrect = true;
    for (int isMultiProcess = 0; isMultiProcess <= 1 && isCorrect; ++isMultiProcess)
    {
      if (!(testBed.ev.processMask & (1 << isMultiProcess))) continue;
      int const numProcesses = isMultiProcess ? totalRanks : 1;
      testBed.InitComms(TestBed::GetDeviceIdsList(numProcesses, totalRanks,
                                                  testBed.ev.GetGpuPriorityOrder()));

      for (size_t dtIdx = 0; dtIdx < dataTypes.size() && isCorrect; ++dtIdx)
      for (size_t neIdx = 0; neIdx < numElements.size() && isCorrect; ++neIdx)
      {
        if (testBed.ev.showNames)
          TEST_INFO("%s AllReduce UserBufferRegistration %s [%d elements]",
                    isMultiProcess ? "MP" : "SP", ncclDataTypeNames[dataTypes[dtIdx]],
                    numElements[neIdx]);
        testBed.SetCollectiveArgs(ncclCollAllReduce, dataTypes[dtIdx],
                                  numElements[neIdx], numElements[neIdx], options);
        testBed.AllocateMem(inPlace, useManagedMem, -1, -1, -1, userRegistered);
        testBed.PrepareData();
        testBed.ExecuteCollectives();
        testBed.ValidateResults(isCorrect);
        testBed.DeallocateMem();
      }
      testBed.DestroyComms();
    }
    EXPECT_TRUE(isCorrect);
    testBed.Finalize();
  }

  TEST(AllReduce, ROCTX)
  {
    // Set RCCL_LOG_ROCTX=1 to enable ROCTX logging
    // Verify that ROCTX logging doesn't break functionality when enabled
    setenv("RCCL_LOG_ROCTX", "1", 1);

    const int nranks = 8;
    size_t count = 2048;
    std::vector<int> sendBuff(count, 0);
    std::vector<int> recvBuff(count, 0);
    std::vector<int> expected(count, 0);

    for (int i = 0; i < count; ++i) {
        sendBuff[i] = i;
        expected[i] = i * nranks;
    }
    callCollectiveForked(nranks, ncclCollAllReduce, sendBuff, recvBuff, expected);

    unsetenv("RCCL_LOG_ROCTX");
  }

#ifdef RCCL_ALLREDUCE_WITH_BIAS

  // Named constants for bias test configuration
  namespace BiasTestConstants
  {
  // Element counts for different operations
  constexpr std::initializer_list<int> STANDARD_ELEM_COUNTS    = {2048, 384}; // For Sum/Max/Min
  constexpr std::initializer_list<int> PROD_ELEM_COUNTS_MEDIUM = {32}; // For Int32/Uint32 Prod
  constexpr std::initializer_list<int> PROD_ELEM_COUNTS_LARGE  = {64}; // For Int8/Uint8/Int64/Uint64/Float Prod
  // gfx1250 uses at most 256 worker threads (four 64-lane warps). With the capped
  // scalar unroll of 64, 16384 f16 elements make one full pass. Exercise two
  // full passes and a 17-element partial tail.
  constexpr int GFX1250_CAPPED_CHUNK_TAIL_COUNT = 2 * 16384 + 17;

  // Bias and input pattern constants
  constexpr int BIAS_CONSTANT_ONE = 1; // Use constant bias value of 1 (prevents overflow)
  constexpr int BIAS_INCREMENTAL_PATTERN
      = -1; // Use incremental pattern: bias[i] = i (more thorough testing)
  constexpr int INPUT_RANK_BASED_PATTERN
      = -1; // Use rank-based pattern: input[rank][i] = (rank+i)%256
  constexpr int INPUT_CONSTANT_ONE = 1; // Use constant input value of 1 (prevents overflow)
  } // namespace BiasTestConstants

  /*
   * @brief Helper function for running bias tests with specific datatype and redOp
   * @param dataType Data type
   * @param redOp Reduction operation
   * @param numElements Number of elements
   * @param biasConstVal Bias constant value, -1 for incremental bias
   * @param inputConstVal Input constant value, -1 for rank-based input
   */
  void RunBiasTest(ncclDataType_t   dataType,
                   ncclRedOp_t      redOp,
                   std::vector<int> numElements,
                   int              biasConstVal  = BiasTestConstants::BIAS_INCREMENTAL_PATTERN,
                   int              inputConstVal = BiasTestConstants::INPUT_RANK_BASED_PATTERN,
                   bool             gfx1250Only   = false)
  {
      // Create TestBed first (doesn't create child processes yet)
      TestBed testBed;

      if (gfx1250Only && !testBed.ev.isGfx1250)
      {
          GTEST_SKIP() << "This AllReduce with Bias test requires gfx1250.";
      }
      // Existing bias coverage runs on gfx942 and gfx950. gfx1250 coverage is
      // opt-in per test so unrelated cases are not enabled on a new architecture.
      if (!gfx1250Only && !testBed.ev.isGfx94 && !testBed.ev.isGfx95)
      {
          TEST_INFO("SKIPPED: AllReduce with Bias is only supported on gfx942 or gfx950 architectures.");
          return;
      }

      bool const inPlace       = false;
      bool const useManagedMem = false;
      bool const useHipGraph   = false;

      OptionalColArgs options;
      options.useBias            = true;
      options.redOp              = redOp;
      options.biasConstantValue  = biasConstVal;
      options.inputConstantValue = inputConstVal;

      bool isCorrect = true;

      for(int totalRanks : testBed.ev.GetNumGpusList())
      {
          int const               numProcesses     = totalRanks;
          bool const              isMultiProcess   = true;
          const std::vector<int>& gpuPriorityOrder = testBed.ev.GetGpuPriorityOrder();
          testBed.InitComms(TestBed::GetDeviceIdsList(numProcesses, totalRanks, gpuPriorityOrder));

          for(auto numElem : numElements)
          {
              if(!isCorrect)
                  break;

              if(testBed.ev.showNames)
              {
                  std::string name = testBed.GetTestCaseName(totalRanks,
                                                             isMultiProcess,
                                                             ncclCollAllReduce,
                                                             dataType,
                                                             redOp,
                                                             -1,
                                                             inPlace,
                                                             useManagedMem,
                                                             useHipGraph);
                  TEST_INFO("  %s (with bias, count=%d)", name.c_str(), numElem);
              }

              options.biasNumElements = numElem;

              testBed.SetCollectiveArgs(ncclCollAllReduce,
                                        dataType,
                                        numElem,
                                        numElem,
                                        options,
                                        -1,
                                        0,
                                        -1);
              testBed.AllocateMem(inPlace, useManagedMem);
              testBed.PrepareData();
              testBed.ExecuteCollectives({}, useHipGraph);
              testBed.ValidateResults(isCorrect);
              testBed.DeallocateMem();
          }
          testBed.DestroyComms();
      }
      testBed.Finalize();
  }

  TEST(AllReduce, BiasGfx1250CappedChunksAndTail)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat16,
                  ncclMax,
                  {GFX1250_CAPPED_CHUNK_TAIL_COUNT},
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN,
                  true);
  }

  // Int8 Tests
  TEST(AllReduce, BiasInt8_Sum)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt8,
                  ncclSum,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt8_Max)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt8,
                  ncclMax,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt8_Min)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt8,
                  ncclMin,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt8_Prod)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt8,
                  ncclProd,
                  PROD_ELEM_COUNTS_LARGE,
                  BIAS_CONSTANT_ONE,
                  INPUT_CONSTANT_ONE);
  }

  // Uint8 Tests
  TEST(AllReduce, BiasUint8_Sum)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint8,
                  ncclSum,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint8_Max)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint8,
                  ncclMax,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint8_Min)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint8,
                  ncclMin,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint8_Prod)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint8,
                  ncclProd,
                  PROD_ELEM_COUNTS_LARGE,
                  BIAS_CONSTANT_ONE,
                  INPUT_CONSTANT_ONE);
  }

  // Int32 Tests
  TEST(AllReduce, BiasInt32_Sum)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt32,
                  ncclSum,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt32_Max)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt32,
                  ncclMax,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt32_Min)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt32,
                  ncclMin,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt32_Prod)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt32,
                  ncclProd,
                  PROD_ELEM_COUNTS_MEDIUM,
                  BIAS_CONSTANT_ONE,
                  INPUT_CONSTANT_ONE);
  }

  // Uint32 Tests
  TEST(AllReduce, BiasUint32_Sum)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint32,
                  ncclSum,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint32_Max)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint32,
                  ncclMax,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint32_Min)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint32,
                  ncclMin,
                  STANDARD_ELEM_COUNTS,
                  BIAS_CONSTANT_ONE,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint32_Prod)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint32,
                  ncclProd,
                  PROD_ELEM_COUNTS_MEDIUM,
                  BIAS_CONSTANT_ONE,
                  INPUT_CONSTANT_ONE);
  }

  // Int64 Tests
  TEST(AllReduce, BiasInt64_Sum)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt64,
                  ncclSum,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt64_Max)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt64,
                  ncclMax,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt64_Min)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt64,
                  ncclMin,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasInt64_Prod)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclInt64,
                  ncclProd,
                  PROD_ELEM_COUNTS_LARGE,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_CONSTANT_ONE);
  }

  // Uint64 Tests
  TEST(AllReduce, BiasUint64_Sum)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint64,
                  ncclSum,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint64_Max)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint64,
                  ncclMax,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint64_Min)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint64,
                  ncclMin,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasUint64_Prod)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclUint64,
                  ncclProd,
                  PROD_ELEM_COUNTS_LARGE,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_CONSTANT_ONE);
  }

  // Float32 Tests
  TEST(AllReduce, BiasFloat32_Sum)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat32,
                  ncclSum,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasFloat32_Max)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat32,
                  ncclMax,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasFloat32_Min)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat32,
                  ncclMin,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasFloat32_Prod)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat32,
                  ncclProd,
                  PROD_ELEM_COUNTS_LARGE,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_CONSTANT_ONE);
  }

  // Float64 Tests
  TEST(AllReduce, BiasFloat64_Sum)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat64,
                  ncclSum,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasFloat64_Max)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat64,
                  ncclMax,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasFloat64_Min)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat64,
                  ncclMin,
                  STANDARD_ELEM_COUNTS,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_RANK_BASED_PATTERN);
  }

  TEST(AllReduce, BiasFloat64_Prod)
  {
      using namespace BiasTestConstants;
      RunBiasTest(ncclFloat64,
                  ncclProd,
                  PROD_ELEM_COUNTS_LARGE,
                  BIAS_INCREMENTAL_PATTERN,
                  INPUT_CONSTANT_ONE);
  }

#else
  // If RCCL_ALLREDUCE_WITH_BIAS is not defined, skip all bias tests
  TEST(AllReduce, BiasNotAvailable)
  {
      TEST_INFO("SKIPPED: RCCL_ALLREDUCE_WITH_BIAS not defined - bias tests skipped");
      return;
  }
#endif

  // Regression test for "one-rank avg reduction missing elements"
  // (NVIDIA/nccl GitHub issue #1950, fixed upstream in NCCL v2.29.7-1; AICOMRCCL-1110).
  //
  // On a single-rank communicator, ncclAvg on floating-point types lowers to a
  // PreMulSum reduction (scalar 1/nRanks), which is the only out-of-place path
  // that is serviced by the oneRankReduce kernel (src/device/onerank.cu) rather
  // than a plain memcpy. The kernel divided work across blocks using floor
  // division (nElts/bn) instead of divUp(nElts, bn); when the element count was
  // not a multiple of the launched block count, the trailing (nElts % bn)
  // elements were never written, silently corrupting the tail of the output.
  //
  // Each count below is constructed so that floor(count/numBlocks) is already
  // pack-aligned and the buffer is large enough to launch the maximum of 32
  // blocks. This guarantees the pre-fix kernel under-covers the output by a
  // fixed, non-zero remainder, so ValidateResults observes the corrupted tail.
  // The test fails on the pre-fix kernel and passes once divUp is used.
  TEST(AllReduce, OneRankAvgTailElements)
  {
    TestBed testBed;

    if (testBed.numDevicesAvailable < 1)
      GTEST_SKIP() << "Requires at least 1 GPU";

    ncclFunc_t                  const funcType      = ncclCollAllReduce;
    // At one rank the avg scalar is exactly 1.0, so the harness reference and RCCL agree
    // for both fp8 types. On gfx942 these also launch oneRankReduce on an fp8 type, whose
    // name differs between the host and device passes unless onerank.cu keeps it stable.
    std::vector<ncclDataType_t> const dataTypes     = {ncclFloat32, ncclFloat64, ncclBfloat16,
                                                       ncclFloat8e4m3, ncclFloat8e5m2};
    bool                        const inPlace       = false; // out-of-place: tail of separate output buffer must be written
    bool                        const useManagedMem = false;

    // oneRankReduce only executes for a single-rank communicator.
    testBed.InitComms(1);

    OptionalColArgs options;
    options.redOp = ncclAvg;

    bool isCorrect = true;
    for (int dataIdx = 0; dataIdx < dataTypes.size() && isCorrect; ++dataIdx)
    {
      ncclDataType_t const dataType  = dataTypes[dataIdx];
      size_t         const eltSize   = DataTypeToBytes(dataType);
      // Mirror the kernel: EltPerPack = 16 / sizeof(T), grid.x capped at 32 blocks.
      size_t         const eltPerPack = 16 / eltSize;
      size_t         const numBlocks  = 32;
      // Pack-aligned per-block segment, then add a remainder that is not a
      // multiple of numBlocks so the pre-fix floor division drops the tail.
      size_t         const perBlock   = eltPerPack * 4096;
      size_t         const numElems   = numBlocks * perBlock + 17;

      if (testBed.ev.showNames)
        TEST_INFO("SP 1-rank AllReduce (avg) %s count %zu",
                  ncclDataTypeNames[dataType], numElems);

      testBed.SetCollectiveArgs(funcType, dataType, numElems, numElems, options);
      testBed.AllocateMem(inPlace, useManagedMem);
      testBed.PrepareData();
      testBed.ExecuteCollectives();
      testBed.ValidateResults(isCorrect);
      testBed.DeallocateMem();
    }
    testBed.DestroyComms();
    testBed.Finalize();
  }

  // A NULL comm must be rejected like ncclAllReduceConfig rejects it, not dereferenced before the comm check.
  TEST(AllReduce, NullCommReturnsInvalidArgument)
  {
    RUN_ISOLATED_TEST("AllReduce_NullCommReturnsInvalidArgument", []()
    {
      EXPECT_EQ(ncclInvalidArgument, ncclAllReduce(nullptr, nullptr, 16, ncclFloat32, ncclSum, nullptr, nullptr));
    });
  }

  // Inside a group the rejection must also be recorded as the group error, so ncclGroupEnd reports it.
  TEST(AllReduce, NullCommInsideGroupFailsGroupEnd)
  {
    RUN_ISOLATED_TEST("AllReduce_NullCommInsideGroupFailsGroupEnd", []()
    {
      ASSERT_EQ(ncclSuccess, ncclGroupStart());
      EXPECT_EQ(ncclInvalidArgument, ncclAllReduce(nullptr, nullptr, 16, ncclFloat32, ncclSum, nullptr, nullptr));
      EXPECT_EQ(ncclInvalidArgument, ncclGroupEnd());
    });
  }

  // The other collectives that read comm before ncclEnqueueCheck must reject a NULL comm the same way.
  TEST(AllReduce, NullCommWithBiasReturnsInvalidArgument)
  {
    RUN_ISOLATED_TEST("AllReduce_NullCommWithBiasReturnsInvalidArgument", []()
    {
      float acc = 0.0f;
      EXPECT_EQ(ncclInvalidArgument,
                ncclAllReduceWithBias(nullptr, nullptr, 16, ncclFloat32, ncclSum, nullptr, nullptr, &acc));
    });
  }

  TEST(AllReduce, NullCommBroadcastReturnsInvalidArgument)
  {
    RUN_ISOLATED_TEST("AllReduce_NullCommBroadcastReturnsInvalidArgument", []()
    {
      EXPECT_EQ(ncclInvalidArgument, ncclBroadcast(nullptr, nullptr, 16, ncclFloat32, 0, nullptr, nullptr));
    });
  }

  TEST(AllGather, NullCommReturnsInvalidArgument)
  {
    RUN_ISOLATED_TEST("AllGather_NullCommReturnsInvalidArgument", []()
    {
      EXPECT_EQ(ncclInvalidArgument, ncclAllGather(nullptr, nullptr, 16, ncclFloat32, nullptr, nullptr));
    });
  }

  TEST(ReduceScatter, NullCommReturnsInvalidArgument)
  {
    RUN_ISOLATED_TEST("ReduceScatter_NullCommReturnsInvalidArgument", []()
    {
      EXPECT_EQ(ncclInvalidArgument, ncclReduceScatter(nullptr, nullptr, 16, ncclFloat32, ncclSum, nullptr, nullptr));
    });
  }

  TEST(AlltoAll, NullCommReturnsInvalidArgument)
  {
    RUN_ISOLATED_TEST("AlltoAll_NullCommReturnsInvalidArgument", []()
    {
      EXPECT_EQ(ncclInvalidArgument, ncclAlltoAll(nullptr, nullptr, 16, ncclFloat32, nullptr, nullptr));
    });
  }

  TEST(AlltoAllv, NullCommReturnsInvalidArgument)
  {
    RUN_ISOLATED_TEST("AlltoAllv_NullCommReturnsInvalidArgument", []()
    {
      size_t const counts[1] = {16};
      size_t const displs[1] = {0};
      EXPECT_EQ(ncclInvalidArgument,
                ncclAlltoAllv(nullptr, counts, displs, nullptr, counts, displs, ncclFloat32, nullptr, nullptr));
    });
  }

  // ncclCommCount alone rejects a NULL comm without recording the group error, so ncclGroupEnd would succeed.
  TEST(AlltoAllv, NullCommInsideGroupFailsGroupEnd)
  {
    RUN_ISOLATED_TEST("AlltoAllv_NullCommInsideGroupFailsGroupEnd", []()
    {
      size_t const counts[1] = {16};
      size_t const displs[1] = {0};
      ASSERT_EQ(ncclSuccess, ncclGroupStart());
      EXPECT_EQ(ncclInvalidArgument,
                ncclAlltoAllv(nullptr, counts, displs, nullptr, counts, displs, ncclFloat32, nullptr, nullptr));
      EXPECT_EQ(ncclInvalidArgument, ncclGroupEnd());
    });
  }

  // With a real comm, a NULL count or displacement array must be rejected before the NVTX payload and the size loop
  // read it. This runs with ROCTX compiled in, so it covers the payload guards that host microtests cannot reach.
  TEST(AlltoAllv, NullArrayReturnsInvalidArgument)
  {
    RUN_ISOLATED_TEST("AlltoAllv_NullArrayReturnsInvalidArgument", []()
    {
      int devs[1] = {0};
      ncclComm_t comm = nullptr;
      ASSERT_EQ(ncclSuccess, ncclCommInitAll(&comm, 1, devs));
      ASSERT_EQ(hipSuccess, hipSetDevice(0));

      void* sendbuff = nullptr;
      void* recvbuff = nullptr;
      ASSERT_EQ(hipSuccess, hipMalloc(&sendbuff, 16 * sizeof(float)));
      ASSERT_EQ(hipSuccess, hipMalloc(&recvbuff, 16 * sizeof(float)));
      hipStream_t stream = nullptr;
      ASSERT_EQ(hipSuccess, hipStreamCreate(&stream));

      size_t const counts[1] = {16};
      size_t const displs[1] = {0};
      EXPECT_EQ(ncclInvalidArgument,
                ncclAlltoAllv(sendbuff, nullptr, displs, recvbuff, counts, displs, ncclFloat32, comm, stream));
      EXPECT_EQ(ncclInvalidArgument,
                ncclAlltoAllv(sendbuff, counts, nullptr, recvbuff, counts, displs, ncclFloat32, comm, stream));
      EXPECT_EQ(ncclInvalidArgument,
                ncclAlltoAllv(sendbuff, counts, displs, recvbuff, nullptr, displs, ncclFloat32, comm, stream));
      EXPECT_EQ(ncclInvalidArgument,
                ncclAlltoAllv(sendbuff, counts, displs, recvbuff, counts, nullptr, ncclFloat32, comm, stream));

      ASSERT_EQ(ncclSuccess, ncclGroupStart());
      EXPECT_EQ(ncclInvalidArgument,
                ncclAlltoAllv(sendbuff, nullptr, displs, recvbuff, counts, displs, ncclFloat32, comm, stream));
      EXPECT_EQ(ncclInvalidArgument, ncclGroupEnd());

      ASSERT_EQ(hipSuccess, hipStreamDestroy(stream));
      ASSERT_EQ(hipSuccess, hipFree(sendbuff));
      ASSERT_EQ(hipSuccess, hipFree(recvbuff));
      ASSERT_EQ(ncclSuccess, ncclCommDestroy(comm));
    });
  }
}
