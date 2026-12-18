#ifdef MPI_TESTS_ENABLED

#include <hip/hip_runtime.h>
#include <mpi.h>
#include <gtest/gtest.h>

#include "nccl.h"
#include "algorithms/dda/dda_init_detail.h"
#include "comm.h"
#include "rccl_common.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

constexpr int kRanks = 8;
constexpr int kOperationCount = 7;
constexpr int kSequenceRounds = 2;
constexpr int kCallsPerSequence = kOperationCount * kSequenceRounds + 1;
constexpr int kExecutions = 8;
constexpr size_t kGuardElements = 4;
constexpr uint32_t kGuardWord = 0xa5a5a5a5u;

int worldRank = -1;

[[noreturn]] void fail(const char* operation, const char* reason, int line) {
  std::fprintf(stderr, "FAIL rank=%d line=%d operation=%s reason=%s\n", worldRank, line, operation, reason);
  std::fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, 3);
  std::abort();
}

#define BANKED_HIP_REQUIRE(expression) \
  do { \
    const hipError_t status = (expression); \
    if (status != hipSuccess) fail(#expression, hipGetErrorString(status), __LINE__); \
  } while (false)
#define BANKED_NCCL_REQUIRE(expression) \
  do { \
    const ncclResult_t status = (expression); \
    if (status != ncclSuccess) fail(#expression, ncclGetErrorString(status), __LINE__); \
  } while (false)
#define BANKED_MPI_REQUIRE(expression) \
  do { \
    if ((expression) != MPI_SUCCESS) fail(#expression, "MPI error", __LINE__); \
  } while (false)
#define BANKED_REQUIRE(expression, reason) \
  do { \
    if (!(expression)) fail(#expression, reason, __LINE__); \
  } while (false)

struct Operation {
  ncclFunc_t function;
  size_t count;
  size_t sendElements;
  size_t receiveElements;
  size_t allocationElements;
  float* sendAllocation = nullptr;
  float* receiveAllocation = nullptr;
  float* send = nullptr;
  float* receive = nullptr;
  const char* name;
};

struct Frame {
  int generation;
  uint32_t initialCounter;
};

struct Failure {
  unsigned code;
  int ordinal;
  size_t index;
  float actual;
  float expected;
};

__host__ __device__ float inputValue(int sourceRank, size_t index, int generation, int ordinal) {
  return float((sourceRank + 1) * 17 + int(index % 13) * 2 + (generation % 23) * 3 + ordinal);
}

__device__ void recordFailure(Failure* failure, unsigned code, int ordinal, size_t index, float actual,
                              float expected) {
  if (atomicCAS(&failure->code, 0u, code) == 0u) {
    failure->ordinal = ordinal;
    failure->index = index;
    failure->actual = actual;
    failure->expected = expected;
  }
}

__global__ void fillInput(float* input, size_t elements, int rank, const Frame* frame, int ordinal) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < elements; index += gridDim.x * blockDim.x) {
    input[index] = inputValue(rank, index, frame->generation, ordinal);
  }
}

__global__ void delayRotatingRank(int rank, const Frame* frame, int ordinal) {
  if (threadIdx.x != 0 || rank != (frame->generation + ordinal) % kRanks) return;
  const unsigned long long started = clock64();
  while (clock64() - started < 200000ull) __builtin_amdgcn_s_sleep(1);
}

__global__ void verifyOutput(const float* output, size_t elements, ncclFunc_t function, size_t count, int rank,
                             const Frame* frame, int ordinal, Failure* failure) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < elements; index += gridDim.x * blockDim.x) {
    float expected = 0;
    if (function == ncclFuncAllGather) {
      expected = inputValue(int(index / count), index % count, frame->generation, ordinal);
    } else if (function == ncclFuncAlltoAll) {
      expected = inputValue(int(index / count), size_t(rank) * count + index % count, frame->generation, ordinal);
    } else {
      const size_t sourceIndex = function == ncclFuncReduceScatter ? size_t(rank) * count + index : index;
      for (int sourceRank = 0; sourceRank < kRanks; ++sourceRank)
        expected += inputValue(sourceRank, sourceIndex, frame->generation, ordinal);
    }
    if (output[index] != expected) recordFailure(failure, 1u, ordinal, index, output[index], expected);
  }
}

__global__ void verifyGuardsAndCounter(const float* sendAllocation, const float* receiveAllocation, size_t elements,
                                       const uint32_t* counter, bool banked, const Frame* frame, int ordinal,
                                       Failure* failure) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint32_t* sendWords = reinterpret_cast<const uint32_t*>(sendAllocation);
  const uint32_t* receiveWords = reinterpret_cast<const uint32_t*>(receiveAllocation);
  for (size_t index = 0; index < kGuardElements; ++index) {
    const size_t tail = kGuardElements + elements + index;
    if (sendWords[index] != kGuardWord || sendWords[tail] != kGuardWord || receiveWords[index] != kGuardWord ||
        receiveWords[tail] != kGuardWord) {
      recordFailure(failure, 2u, ordinal, index, 0, 1);
    }
  }
  if (counter != nullptr) {
    const int completed =
      (ordinal / kOperationCount) * 4 + ((ordinal % kOperationCount) < 4 ? ordinal % kOperationCount + 1 : 4);
    const uint32_t expected = frame->initialCounter + (banked ? uint32_t(completed) : 0u);
    const uint32_t actual = counter[dda::common::kIpcStagingBankCallWord];
    if (actual != expected) recordFailure(failure, 3u, ordinal, 0, float(actual), float(expected));
    const uint32_t arrived = counter[dda::common::kIpcStagingBankArrivedWord];
    if (arrived != 0) recordFailure(failure, 4u, ordinal, 0, float(arrived), 0);
  }
}

void drain(hipStream_t stream, ncclComm_t communicator) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
  while (true) {
    const hipError_t status = hipStreamQuery(stream);
    if (status == hipSuccess) return;
    if (status != hipErrorNotReady) fail("hipStreamQuery", hipGetErrorString(status), __LINE__);
    ncclResult_t asynchronous = ncclSuccess;
    BANKED_NCCL_REQUIRE(ncclCommGetAsyncError(communicator, &asynchronous));
    if (asynchronous != ncclSuccess && asynchronous != ncclInProgress)
      fail("ncclCommGetAsyncError", ncclGetErrorString(asynchronous), __LINE__);
    if (std::chrono::steady_clock::now() >= deadline) fail("drain", "90-second stream deadline", __LINE__);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

ncclResult_t launch(const Operation& operation, ncclComm_t communicator, hipStream_t stream) {
  if (operation.function == ncclFuncAllReduce)
    return ncclAllReduce(operation.send, operation.receive, operation.count, ncclFloat32, ncclSum, communicator,
                         stream);
  if (operation.function == ncclFuncAllGather)
    return ncclAllGather(operation.send, operation.receive, operation.count, ncclFloat32, communicator, stream);
  if (operation.function == ncclFuncReduceScatter)
    return ncclReduceScatter(operation.send, operation.receive, operation.count, ncclFloat32, ncclSum, communicator,
                             stream);
  return ncclAlltoAll(operation.send, operation.receive, operation.count, ncclFloat32, communicator, stream);
}

void queueSequence(const std::array<Operation, kOperationCount>& operations, ncclComm_t communicator,
                   hipStream_t stream, Frame* frame, Failure* failure, const uint32_t* counter, bool banked) {
  for (int ordinal = 0; ordinal < kCallsPerSequence; ++ordinal) {
    const int index = ordinal % kOperationCount;
    const Operation& operation = operations[index];
    const size_t allocationBytes = (operation.allocationElements + 2 * kGuardElements) * sizeof(float);
    BANKED_HIP_REQUIRE(hipMemsetAsync(operation.sendAllocation, 0xa5, allocationBytes, stream));
    if (operation.receiveAllocation != operation.sendAllocation)
      BANKED_HIP_REQUIRE(hipMemsetAsync(operation.receiveAllocation, 0xa5, allocationBytes, stream));
    hipLaunchKernelGGL(fillInput, dim3(32), dim3(256), 0, stream, operation.send, operation.sendElements, worldRank,
                       frame, ordinal);
    hipLaunchKernelGGL(delayRotatingRank, dim3(1), dim3(64), 0, stream, worldRank, frame, ordinal);
    BANKED_HIP_REQUIRE(hipGetLastError());
    BANKED_NCCL_REQUIRE(launch(operation, communicator, stream));
    hipLaunchKernelGGL(verifyOutput, dim3(32), dim3(256), 0, stream, operation.receive, operation.receiveElements,
                       operation.function, operation.count, worldRank, frame, ordinal, failure);
    hipLaunchKernelGGL(verifyGuardsAndCounter, dim3(1), dim3(1), 0, stream, operation.sendAllocation,
                       operation.receiveAllocation, operation.allocationElements, counter, banked, frame, ordinal,
                       failure);
    BANKED_HIP_REQUIRE(hipGetLastError());
  }
}

std::array<Operation, kOperationCount> allocateOperations(bool inPlace) {
  std::array<Operation, kOperationCount> operations{
    {{ncclFuncAllReduce, 16384, 16384, 16384, 16384, nullptr, nullptr, nullptr, nullptr, "AR-flat-64KiB"},
     {ncclFuncAllGather, 16384, 16384, 131072, 131072, nullptr, nullptr, nullptr, nullptr, "AG-64KiB-per-rank"},
     {ncclFuncReduceScatter, 8192, 65536, 8192, 65536, nullptr, nullptr, nullptr, nullptr, "RS-32KiB-recv-per-rank"},
     {ncclFuncAlltoAll, 1024, 8192, 8192, 8192, nullptr, nullptr, nullptr, nullptr, "A2A-4KiB-per-peer"},
     {ncclFuncAllReduce, 524288, 524288, 524288, 524288, nullptr, nullptr, nullptr, nullptr,
      "AR-kernel-copy-tree-2MiB-unbanked"},
     {ncclFuncAllReduce, 2097152, 2097152, 2097152, 2097152, nullptr, nullptr, nullptr, nullptr,
      "AR-tree-8MiB-unbanked"},
     {ncclFuncAllReduce, 4194304, 4194304, 4194304, 4194304, nullptr, nullptr, nullptr, nullptr, "AR-16MiB-above-bank"}}
  };
  for (Operation& operation : operations) {
    const size_t allocationBytes = (operation.allocationElements + 2 * kGuardElements) * sizeof(float);
    BANKED_HIP_REQUIRE(hipMalloc(reinterpret_cast<void**>(&operation.sendAllocation), allocationBytes));
    operation.receiveAllocation = operation.sendAllocation;
    if (!inPlace)
      BANKED_HIP_REQUIRE(hipMalloc(reinterpret_cast<void**>(&operation.receiveAllocation), allocationBytes));
    operation.send = operation.sendAllocation + kGuardElements;
    operation.receive = operation.receiveAllocation + kGuardElements;
    if (inPlace && operation.function == ncclFuncAllGather) operation.send += size_t(worldRank) * operation.count;
    if (inPlace && operation.function == ncclFuncReduceScatter)
      operation.receive += size_t(worldRank) * operation.count;
  }
  return operations;
}

void checkRoutes(const std::array<Operation, kOperationCount>& operations, ncclComm_t communicator, bool inPlace,
                 bool capturing, bool banked) {
  for (size_t index = 0; index < operations.size(); ++index) {
    const Operation& operation = operations[index];
    int algorithm = -1;
    int protocol = -1;
    int channels = -1;
    BANKED_NCCL_REQUIRE(rcclGetCollImplInfo(communicator, operation.function, operation.count, ncclFloat32, ncclSum,
                                            operation.send, operation.receive, capturing, &algorithm, &protocol,
                                            &channels));
    if (index < 6 && (algorithm != RCCL_DDA_IPC || protocol != NCCL_PROTO_SIMPLE)) {
      std::fprintf(stderr,
                   "ROUTE rank=%d op=%s inplace=%d capture=%d actualAlgo=%d actualProto=%d channels=%d expectedAlgo=%d "
                   "expectedProto=%d\n",
                   worldRank, operation.name, inPlace, capturing, algorithm, protocol, channels, RCCL_DDA_IPC,
                   NCCL_PROTO_SIMPLE);
      fail("selector", "expected DDA IPC Simple; no fallback allowed", __LINE__);
    }
    if (index < 4) {
      const size_t footprint = operation.sendElements * sizeof(float);
      BANKED_REQUIRE(nccl_dda_detail::ddaIpcCallBanked(communicator->ddaIpcBarrierState, footprint) == banked,
                     "in-kernel staging bank eligibility disagrees with requested mode");
    }
    if (worldRank == 0)
      std::printf("ROUTE op=%s inplace=%d capture=%d algo=%d protocol=%d channels=%d expectedBanked=%d\n",
                  operation.name, inPlace, capturing, algorithm, protocol, channels, banked && index < 4);
  }
}

void runPlacement(ncclComm_t communicator, hipStream_t stream, bool inPlace, bool banked, uint32_t* counter,
                  size_t& calls, bool capturing) {
  auto operations = allocateOperations(inPlace);
  Frame* frame = nullptr;
  Failure* failure = nullptr;
  BANKED_HIP_REQUIRE(hipMalloc(reinterpret_cast<void**>(&frame), sizeof(Frame)));
  BANKED_HIP_REQUIRE(hipMalloc(reinterpret_cast<void**>(&failure), sizeof(Failure)));
  {
    checkRoutes(operations, communicator, inPlace, capturing, banked);
    hipGraph_t graph = nullptr;
    hipGraphExec_t executable = nullptr;
    if (capturing) {
      BANKED_HIP_REQUIRE(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
      queueSequence(operations, communicator, stream, frame, failure, counter, banked);
      BANKED_HIP_REQUIRE(hipStreamEndCapture(stream, &graph));
      BANKED_HIP_REQUIRE(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    }
    for (int iteration = 0; iteration < kExecutions; ++iteration) {
      Frame hostFrame{(inPlace ? 100 : 0) + (capturing ? 10 : 0) + iteration, 0};
      if (counter != nullptr)
        BANKED_HIP_REQUIRE(hipMemcpy(&hostFrame.initialCounter, counter + dda::common::kIpcStagingBankCallWord,
                                     sizeof(uint32_t), hipMemcpyDeviceToHost));
      BANKED_HIP_REQUIRE(hipMemcpyAsync(frame, &hostFrame, sizeof(hostFrame), hipMemcpyHostToDevice, stream));
      BANKED_HIP_REQUIRE(hipMemsetAsync(failure, 0, sizeof(Failure), stream));
      if (capturing) BANKED_HIP_REQUIRE(hipGraphLaunch(executable, stream));
      else queueSequence(operations, communicator, stream, frame, failure, counter, banked);
      drain(stream, communicator);
      Failure result{};
      BANKED_HIP_REQUIRE(hipMemcpy(&result, failure, sizeof(result), hipMemcpyDeviceToHost));
      if (result.code != 0) {
        std::fprintf(
          stderr,
          "MISMATCH rank=%d inplace=%d graph=%d iteration=%d code=%u ordinal=%d index=%zu actual=%.0f expected=%.0f\n",
          worldRank, inPlace, capturing, iteration, result.code, result.ordinal, result.index, result.actual,
          result.expected);
        fail("verification", "mixed production sequence failed", __LINE__);
      }
      BANKED_MPI_REQUIRE(MPI_Barrier(MPI_COMM_WORLD));
      calls += kCallsPerSequence;
    }
    if (capturing) {
      BANKED_HIP_REQUIRE(hipGraphExecDestroy(executable));
      BANKED_HIP_REQUIRE(hipGraphDestroy(graph));
    }
    if (worldRank == 0)
      std::printf("PASS placement=%s mode=%s calls_per_rank=%d\n", inPlace ? "in-place" : "out-of-place",
                  capturing ? "graph" : "direct", kCallsPerSequence * kExecutions);
  }
  for (Operation& operation : operations) {
    if (operation.receiveAllocation != operation.sendAllocation)
      BANKED_HIP_REQUIRE(hipFree(operation.receiveAllocation));
    BANKED_HIP_REQUIRE(hipFree(operation.sendAllocation));
  }
  BANKED_HIP_REQUIRE(hipFree(failure));
  BANKED_HIP_REQUIRE(hipFree(frame));
}

void runMixedProduction(bool capturing) {
  BANKED_MPI_REQUIRE(MPI_Comm_rank(MPI_COMM_WORLD, &worldRank));
  int ranks = 0;
  BANKED_MPI_REQUIRE(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
  if (ranks != kRanks) GTEST_SKIP() << "requires exactly eight MPI ranks";
  const char* bankSetting = std::getenv("RCCL_DDA_IPC_BANKED_SCRATCH");
  if (bankSetting == nullptr) GTEST_SKIP() << "set RCCL_DDA_IPC_BANKED_SCRATCH to 0 or 1 in a fresh process";
  BANKED_REQUIRE(std::strcmp(bankSetting, "0") == 0 || std::strcmp(bankSetting, "1") == 0,
                 "set banking explicitly to 0 or 1 in a fresh process");
  const bool banked = std::strcmp(bankSetting, "1") == 0;
  MPI_Comm local;
  BANKED_MPI_REQUIRE(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, worldRank, MPI_INFO_NULL, &local));
  int localRank = 0;
  int localRanks = 0;
  BANKED_MPI_REQUIRE(MPI_Comm_rank(local, &localRank));
  BANKED_MPI_REQUIRE(MPI_Comm_size(local, &localRanks));
  BANKED_MPI_REQUIRE(MPI_Comm_free(&local));
  if (localRanks != kRanks) GTEST_SKIP() << "requires a single node";
  int deviceCount = 0;
  BANKED_HIP_REQUIRE(hipGetDeviceCount(&deviceCount));
  BANKED_REQUIRE(deviceCount == 1 || deviceCount >= localRanks, "insufficient visible GPUs");
  const int device = deviceCount == 1 ? 0 : localRank;
  BANKED_HIP_REQUIRE(hipSetDevice(device));
  char busId[32]{};
  BANKED_HIP_REQUIRE(hipDeviceGetPCIBusId(busId, sizeof(busId), device));
  std::array<std::array<char, 32>, kRanks> allBusIds{};
  BANKED_MPI_REQUIRE(MPI_Allgather(busId, sizeof(busId), MPI_BYTE, allBusIds.data(), sizeof(busId), MPI_BYTE,
                                   MPI_COMM_WORLD));
  for (int first = 0; first < kRanks; ++first)
    for (int second = first + 1; second < kRanks; ++second)
      BANKED_REQUIRE(std::strcmp(allBusIds[first].data(), allBusIds[second].data()) != 0,
                     "ranks must use distinct GPUs");
  hipDeviceProp_t properties{};
  BANKED_HIP_REQUIRE(hipGetDeviceProperties(&properties, device));
  const bool supportedArch =
    std::strncmp(properties.gcnArchName, "gfx942", 6) == 0 || std::strncmp(properties.gcnArchName, "gfx950", 6) == 0 ||
    std::strncmp(properties.gcnArchName, "gfx120", 6) == 0;
  int allSupported = supportedArch ? 1 : 0;
  BANKED_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &allSupported, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
  if (!allSupported) GTEST_SKIP() << "requires gfx942, gfx950, or gfx120x";
  std::printf("DEVICE rank=%d arch=%s pci=%s banked=%d\n", worldRank, properties.gcnArchName, busId, banked);
  ncclUniqueId identifier{};
  if (worldRank == 0) BANKED_NCCL_REQUIRE(ncclGetUniqueId(&identifier));
  BANKED_MPI_REQUIRE(MPI_Bcast(&identifier, sizeof(identifier), MPI_BYTE, 0, MPI_COMM_WORLD));
  ncclComm_t communicator = nullptr;
  BANKED_NCCL_REQUIRE(ncclCommInitRank(&communicator, kRanks, identifier, worldRank));
  BANKED_REQUIRE(communicator->nRanks == kRanks && communicator->rank == worldRank && communicator->nNodes == 1,
                 "communicator layout or initialization mismatch");
  auto* state = communicator->ddaIpcBarrierState;
  BANKED_REQUIRE(state != nullptr && state->resources != nullptr, "DDA IPC did not initialize");
  BANKED_REQUIRE((state->stagingBankPeerPtrsDev != nullptr) == banked, "actual banking disagrees with requested mode");
  BANKED_REQUIRE(!banked || state->stagingBankBytes == (size_t{8} << 20), "unexpected staging-bank size");
  uint32_t* counter = state->resources->stagingBankCtlBuf == nullptr ?
                        nullptr :
                        static_cast<uint32_t*>(state->resources->stagingBankCtlBuf->get());
  BANKED_REQUIRE(!banked || counter != nullptr, "enabled banking has no call counter");
  hipStream_t stream = nullptr;
  BANKED_HIP_REQUIRE(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  size_t calls = 0;
  runPlacement(communicator, stream, false, banked, counter, calls, capturing);
  runPlacement(communicator, stream, true, banked, counter, calls, capturing);
  drain(stream, communicator);
  BANKED_MPI_REQUIRE(MPI_Barrier(MPI_COMM_WORLD));
  BANKED_NCCL_REQUIRE(ncclCommDestroy(communicator));
  BANKED_HIP_REQUIRE(hipStreamDestroy(stream));
  if (worldRank == 0)
    std::printf("PASS mixed production libRCCL: banking=%d calls_per_rank=%zu; actual IPC Simple selectors; per-call "
                "bank counter; four banked operations plus both unbanked tree modes and an above-bank call; "
                "both placements; "
                "changing inputs; rotating delayed ranks; guards. Float32.\n",
                banked, calls);
}

}

TEST(DdaIpcMPI_BankedScratch, InterleavedCalls) {
  runMixedProduction(false);
}

TEST(DdaIpcMPI_BankedScratch, GraphReplays) {
  runMixedProduction(true);
}

#endif
