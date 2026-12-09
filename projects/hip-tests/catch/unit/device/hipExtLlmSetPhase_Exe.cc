#include <hip/hip_runtime.h>
#include <windows.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define STRINGIFY_VERSION_IMPL(value) #value
#define STRINGIFY_VERSION(value) STRINGIFY_VERSION_IMPL(value)

#define EXPECT_STATUS(call, expected)                                                          \
  do {                                                                                        \
    const int status = (call);                                                                \
    if (status != (expected)) {                                                               \
      std::fprintf(stderr, "%s: got %d, expected %d\n", #call, status, static_cast<int>(expected)); \
      return 1;                                                                               \
    }                                                                                         \
  } while (false)

using SetPhase = int (*)(uint32_t);

__global__ void recordDigit(unsigned* value, unsigned digit) {
  *value = *value * 10 + digit;
}

static int checkTwoStreams(SetPhase setPhase) {
  std::array<hipStream_t, 2> streams{};
  std::array<unsigned, 2> result{};
  unsigned* device = nullptr;
  EXPECT_STATUS(hipMalloc(reinterpret_cast<void**>(&device), sizeof(result)), hipSuccess);
  for (size_t index = 0; index < streams.size(); ++index) {
    EXPECT_STATUS(hipStreamCreateWithFlags(&streams[index], hipStreamNonBlocking), hipSuccess);
    EXPECT_STATUS(hipMemsetAsync(device + index, 0, sizeof(*device), streams[index]), hipSuccess);
  }
  for (uint32_t phase : {3u, 2u, 1u, 0u}) {
    EXPECT_STATUS(setPhase(phase), hipSuccess);
    for (unsigned index = 0; index < streams.size(); ++index) {
      recordDigit<<<1, 1, 0, streams[index]>>>(device + index, phase + index);
      EXPECT_STATUS(hipGetLastError(), hipSuccess);
    }
  }
  for (auto stream : streams) {
    EXPECT_STATUS(hipStreamSynchronize(stream), hipSuccess);
    EXPECT_STATUS(hipStreamDestroy(stream), hipSuccess);
  }
  EXPECT_STATUS(hipMemcpy(result.data(), device, sizeof(result), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_STATUS(hipFree(device), hipSuccess);
  if (result[0] != 3210 || result[1] != 4321) {
    std::fprintf(stderr, "two streams: got [%u, %u], expected [3210, 4321]\n", result[0], result[1]);
    return 1;
  }
  return 0;
}

static int checkWorkerQueue(SetPhase setPhase) {
  constexpr std::array<uint32_t, 4> phases{3, 2, 1, 0};
  std::array<unsigned char, phases.size()> result{};
  hipStream_t stream{};
  unsigned char* device = nullptr;
  EXPECT_STATUS(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
  EXPECT_STATUS(hipMalloc(reinterpret_cast<void**>(&device), result.size()), hipSuccess);
  for (size_t step = 0; step < phases.size(); ++step) {
    EXPECT_STATUS(setPhase(phases[step]), hipSuccess);
    EXPECT_STATUS(hipMemsetAsync(device, static_cast<int>(step + 1), result.size() - step, stream),
                  hipSuccess);
  }
  EXPECT_STATUS(hipStreamSynchronize(stream), hipSuccess);
  EXPECT_STATUS(hipMemcpy(result.data(), device, result.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_STATUS(hipFree(device), hipSuccess);
  EXPECT_STATUS(hipStreamDestroy(stream), hipSuccess);
  for (size_t index = 0; index < result.size(); ++index) {
    if (result[index] != result.size() - index) {
      std::fprintf(stderr, "byte %zu: got %u, expected %zu\n", index,
                   static_cast<unsigned>(result[index]), result.size() - index);
      return 1;
    }
  }
  return checkTwoStreams(setPhase);
}

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  const bool enabled = std::strcmp(argv[1], "supported") == 0;
  if (!enabled && std::strcmp(argv[1], "unsupported") != 0) return 1;
  HMODULE runtime = GetModuleHandleA("amdhip64_" STRINGIFY_VERSION(HIP_VERSION_MAJOR) ".dll");
  if (!runtime) {
    std::fprintf(stderr, "Cannot locate the loaded HIP runtime\n");
    return 1;
  }
  const auto setPhase = reinterpret_cast<SetPhase>(GetProcAddress(runtime, "hipExtLlmSetPhase"));
  if (!setPhase) {
    std::puts("hipExtLlmSetPhase not exported");
    return 77;
  }

  for (uint32_t invalid : {4u, 256u, UINT32_MAX}) {
    EXPECT_STATUS(setPhase(invalid), hipErrorInvalidValue);
  }
  EXPECT_STATUS(hipPeekAtLastError(), hipSuccess);
  const auto expected = enabled ? hipSuccess : hipErrorNotSupported;
  for (uint32_t phase : {0u, 1u, 2u, 3u}) {
    EXPECT_STATUS(setPhase(phase), expected);
    EXPECT_STATUS(hipPeekAtLastError(), hipSuccess);
  }
  EXPECT_STATUS(hipSetDevice(-1), hipErrorInvalidDevice);
  EXPECT_STATUS(hipPeekAtLastError(), hipErrorInvalidDevice);
  EXPECT_STATUS(setPhase(256), hipErrorInvalidValue);
  EXPECT_STATUS(hipPeekAtLastError(), hipErrorInvalidDevice);
  EXPECT_STATUS(setPhase(0), expected);
  EXPECT_STATUS(hipGetLastError(), hipErrorInvalidDevice);
  EXPECT_STATUS(hipGetLastError(), hipSuccess);
  return enabled ? checkWorkerQueue(setPhase) : 0;
}
