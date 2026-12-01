// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// [GPU REQUIRED] External HIP copy-tracing workload driver.
//
// Exercises SDMA copies, genuinely staged pageable copies (kind=1/2), CLR copy kernels,
// aligned & unaligned 2D/rect copies (row fallback PARTIAL), batch copies
// (hipMemcpyBatchAsync SDMA + shader batch SHARED), cross-stream waits (P1 with
// ROC_CPU_WAIT_FOR_SIGNAL=1), and graph capture (dropping pending copy records),
// checking byte-for-byte data integrity for every executed transfer.
//
// Build (on a ROCm GPU host with instrumented libamdhip64):
//   hipcc -std=c++17 -O2 copy_tracing_workloads.cpp -o copy_tracing_workloads
//
// Usage:
//   ./copy_tracing_workloads [--case
//   all|basic_async|staged|large_kernel_copy|rect_2d|batch|cross_stream_wait|graph_capture_only]
//   [--staged-bytes N]

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define HIP_CHECK(expr)                                                                            \
  do {                                                                                             \
    hipError_t err_ = (expr);                                                                      \
    if (err_ != hipSuccess) {                                                                      \
      std::fprintf(stderr, "HIP error at %s:%d: %s returned %d (%s)\n", __FILE__, __LINE__, #expr, \
                   static_cast<int>(err_), hipGetErrorString(err_));                               \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

uint8_t PatternByte(size_t idx, uint8_t seed) {
  return static_cast<uint8_t>((idx * 131u + seed) & 0xFFu);
}

void FillPattern(uint8_t* ptr, size_t n, uint8_t seed) {
  for (size_t i = 0; i < n; ++i) {
    ptr[i] = PatternByte(i, seed);
  }
}

bool VerifyPattern(const uint8_t* ptr, size_t n, uint8_t seed, const char* label) {
  for (size_t i = 0; i < n; ++i) {
    const uint8_t expected = PatternByte(i, seed);
    if (ptr[i] != expected) {
      std::fprintf(stderr, "DATA MISMATCH in %s at byte %zu: got 0x%02x, expected 0x%02x\n", label,
                   i, static_cast<unsigned>(ptr[i]), static_cast<unsigned>(expected));
      return false;
    }
  }
  return true;
}

// Pinned host and device buffers of one case, freed when it returns.
class Buffers {
 public:
  ~Buffers() {
    for (void* p : device_) HIP_CHECK(hipFree(p));
    for (void* p : host_) HIP_CHECK(hipHostFree(p));
  }
  uint8_t* Host(size_t bytes) {
    void* p = nullptr;
    HIP_CHECK(hipHostMalloc(&p, bytes));
    host_.push_back(p);
    return static_cast<uint8_t*>(p);
  }
  uint8_t* Device(size_t bytes) {
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, bytes));
    return Track(p);
  }
  uint8_t* DevicePitch(size_t* pitch, size_t width, size_t height) {
    void* p = nullptr;
    HIP_CHECK(hipMallocPitch(&p, pitch, width, height));
    return Track(p);
  }

 private:
  uint8_t* Track(void* p) {
    device_.push_back(p);
    return static_cast<uint8_t*>(p);
  }
  std::vector<void*> host_;
  std::vector<void*> device_;
};

// Pinned H2D, D2D, D2H of `bytes` (the D2D only of d2d_bytes) on one stream, verified on the host.
bool RunPinnedRoundTrip(size_t bytes, size_t d2d_bytes, uint8_t seed, const char* label) {
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  Buffers buf;
  uint8_t* h_src = buf.Host(bytes);
  uint8_t* h_dst = buf.Host(bytes);
  uint8_t* d_a = buf.Device(bytes);
  uint8_t* d_b = buf.Device(bytes);
  FillPattern(h_src, bytes, seed);
  std::memset(h_dst, 0, bytes);

  HIP_CHECK(hipMemcpyAsync(d_a, h_src, bytes, hipMemcpyHostToDevice, stream));
  HIP_CHECK(hipMemcpyAsync(d_b, d_a, d2d_bytes, hipMemcpyDeviceToDevice, stream));
  // When the D2D covers everything, read back its destination; otherwise read back both.
  HIP_CHECK(
      hipMemcpyAsync(h_dst, d2d_bytes == bytes ? d_b : d_a, bytes, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  bool ok = VerifyPattern(h_dst, bytes, seed, label);
  if (ok && d2d_bytes != bytes) {
    std::memset(h_dst, 0, d2d_bytes);
    HIP_CHECK(hipMemcpyAsync(h_dst, d_b, d2d_bytes, hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    ok = VerifyPattern(h_dst, d2d_bytes, seed, "basic_async D2D");
  }
  HIP_CHECK(hipStreamDestroy(stream));
  return ok;
}

// Case 1: Plain pinned H2D (4 MiB SDMA), same-GPU D2D (256 KiB copy kernel), and pinned D2H
// (4 MiB SDMA) on a stream + hipStreamSynchronize.
bool RunBasicAsync() {
  std::printf("[CASE] basic_async [GPU REQUIRED]\n");
  // 4 MiB (> sdmaCopyThreshold_ -> SDMA); 256 KiB same-GPU D2D -> copy kernel
  return RunPinnedRoundTrip(4u * 1024u * 1024u, 256u * 1024u, 0x11, "basic_async pinned H2D+D2H");
}

// Case 2: Genuinely staged pageable H2D + D2H copy.
// On discrete GPUs, rocclr's default sdmaCopyThreshold_ is 16 KiB and pinnedMinXferSize_ is
// 64 KiB: pageable copies with 16 KiB < size <= 64 KiB go through hsaCopyStagedOrPinned with
// outBuffer.pinnedMem_ == nullptr, setting copyKind_ = 1 (stage in) and 2 (stage out).
bool RunStaged(size_t staged_bytes) {
  std::printf("[CASE] staged bytes=%zu [GPU REQUIRED]\n", staged_bytes);
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  Buffers buf;
  uint8_t* d_buf = buf.Device(staged_bytes);
  std::vector<uint8_t> page_src(staged_bytes);
  std::vector<uint8_t> page_dst(staged_bytes, 0);
  FillPattern(page_src.data(), staged_bytes, 0x22);

  HIP_CHECK(hipMemcpyAsync(d_buf, page_src.data(), staged_bytes, hipMemcpyHostToDevice, stream));
  HIP_CHECK(hipMemcpyAsync(page_dst.data(), d_buf, staged_bytes, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  const bool ok = VerifyPattern(page_dst.data(), staged_bytes, 0x22, "staged pageable H2D+D2H");
  HIP_CHECK(hipStreamDestroy(stream));
  return ok;
}

// Case 3: Large copy that uses the CLR copy kernel (same-GPU D2D 16 MiB).
// In KernelBlitManager::useShaderCopyBufferPath, intra-device D2D without SDMA preference
// routes to shaderCopyBuffer (blit_copy_submit / blit_copy_complete, direction=3, bytes=16MiB).
bool RunLargeKernelCopy() {
  std::printf("[CASE] large_kernel_copy [GPU REQUIRED]\n");
  constexpr size_t kLargeBytes = 16u * 1024u * 1024u;  // 16 MiB (16777216)
  return RunPinnedRoundTrip(kLargeBytes, kLargeBytes, 0x33, "large_kernel_copy 16MiB D2D");
}

// Copies a width x height region from a pinned host buffer to the GPU and back (through a second
// device buffer when d2d), and checks each row and that the destination's padding is untouched.
bool RunRect(size_t width, size_t height, size_t host_pitch, size_t dev_pitch, bool d2d,
             uint8_t seed, hipStream_t stream, const char* label) {
  Buffers buf;
  uint8_t* h_src = buf.Host(host_pitch * height);
  uint8_t* h_dst = buf.Host(host_pitch * height);
  size_t pitch_a = dev_pitch;
  size_t pitch_b = 0;
  uint8_t* d_a = d2d ? buf.DevicePitch(&pitch_a, width, height) : buf.Device(dev_pitch * height);
  uint8_t* d_b = d2d ? buf.DevicePitch(&pitch_b, width, height) : nullptr;
  const uint8_t pad = d2d ? 0x55 : 0;
  std::memset(h_src, d2d ? 0xAA : 0, host_pitch * height);
  std::memset(h_dst, pad, host_pitch * height);
  for (size_t r = 0; r < height; ++r) {
    FillPattern(h_src + r * host_pitch, width, static_cast<uint8_t>(seed + r));
  }

  HIP_CHECK(hipMemcpy2DAsync(d_a, pitch_a, h_src, host_pitch, width, height, hipMemcpyHostToDevice,
                             stream));
  if (d2d) {
    HIP_CHECK(hipMemcpy2DAsync(d_b, pitch_b, d_a, pitch_a, width, height, hipMemcpyDeviceToDevice,
                               stream));
  }
  HIP_CHECK(hipMemcpy2DAsync(h_dst, host_pitch, d2d ? d_b : d_a, d2d ? pitch_b : pitch_a, width,
                             height, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  for (size_t r = 0; r < height; ++r) {
    if (!VerifyPattern(h_dst + r * host_pitch, width, static_cast<uint8_t>(seed + r), label)) {
      return false;
    }
    for (size_t c = width; d2d && c < host_pitch; ++c) {
      if (h_dst[r * host_pitch + c] != pad) {
        std::fprintf(stderr, "%s clobbered padding at row %zu col %zu\n", label, r, c);
        return false;
      }
    }
  }
  return true;
}

// Case 4: Rect / 2D copies:
//   4a: Aligned pinned H2D -> D2D -> D2H (SDMA rect + KernelBlitManager::copyBufferRect)
//   4b: Unaligned pinned H2D/D2H with odd pitches not divisible by 4 and height=16 <= 256 ->
//       reaches DmaBlitManager::copyBufferRect row fallback (HIP_TOOLS_COPY_FLAG_PARTIAL).
bool RunRect2D() {
  std::printf("[CASE] rect_2d [GPU REQUIRED]\n");
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  const bool ok = RunRect(4096u, 64u, 6144u, 0, true, 0x40, stream, "rect_2d aligned") &&
                  RunRect(1021u, 16u, 1537u, 1541u, false, 0x80, stream, "rect_2d unaligned");
  HIP_CHECK(hipStreamDestroy(stream));
  return ok;
}

// Case 5: Batch copies via hipMemcpyBatchAsync (P3: SDMA per-op batch + D2D shader batch
// producing a multi-entry unit with op_count > 1 and HIP_TOOLS_COPY_FLAG_SHARED on complete).
bool RunBatch() {
  std::printf("[CASE] batch [GPU REQUIRED]\n");
  constexpr size_t kCount = 4u;
  constexpr size_t kChunkBytes = 256u * 1024u;  // 256 KiB per entry
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  Buffers buf;
  uint8_t* h_src[kCount] = {};
  uint8_t* h_dst[kCount] = {};
  uint8_t* d_a[kCount] = {};
  uint8_t* d_b[kCount] = {};
  void* srcs[kCount] = {};
  void* dsts[kCount] = {};
  size_t sizes[kCount] = {};
  for (size_t i = 0; i < kCount; ++i) {
    h_src[i] = buf.Host(kChunkBytes);
    h_dst[i] = buf.Host(kChunkBytes);
    d_a[i] = buf.Device(kChunkBytes);
    d_b[i] = buf.Device(kChunkBytes);
    FillPattern(h_src[i], kChunkBytes, static_cast<uint8_t>(0xA0 + i));
    std::memset(h_dst[i], 0, kChunkBytes);
    sizes[i] = kChunkBytes;
  }
  hipMemcpyAttributes ce_attr{};
  ce_attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  ce_attr.srcLocHint.type = hipMemLocationTypeHost;
  ce_attr.dstLocHint.type = hipMemLocationTypeDevice;
  ce_attr.dstLocHint.id = 0;
  ce_attr.flags = hipMemcpyFlagExtPreferCE;
  size_t attr_idx = 0;
  size_t fail_idx = 0;
  auto batch = [&](uint8_t* const* dst, uint8_t* const* src, bool prefer_ce) {
    for (size_t i = 0; i < kCount; ++i) {
      srcs[i] = src[i];
      dsts[i] = dst[i];
    }
    HIP_CHECK(hipMemcpyBatchAsync(dsts, srcs, sizes, kCount, prefer_ce ? &ce_attr : nullptr,
                                  prefer_ce ? &attr_idx : nullptr, prefer_ce ? 1 : 0, &fail_idx,
                                  stream));
  };
  batch(d_a, h_src, true);  // 5a: pinned H2D preferring copy engine (rocrCopyBufferBatch)
  batch(d_b, d_a, false);   // 5b: same-GPU D2D, default attrs (ShaderCopyBufferBatchRaw)
  batch(h_dst, d_b, true);  // 5c: pinned D2H back to host to verify
  HIP_CHECK(hipStreamSynchronize(stream));

  bool ok = true;
  for (size_t i = 0; ok && i < kCount; ++i) {
    ok = VerifyPattern(h_dst[i], kChunkBytes, static_cast<uint8_t>(0xA0 + i), "batch");
  }
  HIP_CHECK(hipStreamDestroy(stream));
  return ok;
}

// Case 6: Cross-stream event wait (P1 owner-only reporting; run with ROC_CPU_WAIT_FOR_SIGNAL=1
// to exercise HwQueueTracker::WaitingSignal -> CpuWaitForSignal(external_signals_[i], false)).
bool RunCrossStreamWait() {
  std::printf("[CASE] cross_stream_wait [GPU REQUIRED]\n");
  constexpr size_t kBytes = 4u * 1024u * 1024u;
  hipStream_t stream_a = nullptr;
  hipStream_t stream_b = nullptr;
  hipEvent_t ev = nullptr;
  HIP_CHECK(hipStreamCreate(&stream_a));
  HIP_CHECK(hipStreamCreate(&stream_b));
  HIP_CHECK(hipEventCreate(&ev));
  Buffers buf;
  uint8_t* h_src = buf.Host(kBytes);
  uint8_t* h_dst = buf.Host(kBytes);
  uint8_t* d_a = buf.Device(kBytes);
  uint8_t* d_b = buf.Device(kBytes);
  FillPattern(h_src, kBytes, 0xC5);
  std::memset(h_dst, 0, kBytes);

  HIP_CHECK(hipMemcpyAsync(d_a, h_src, kBytes, hipMemcpyHostToDevice, stream_a));
  HIP_CHECK(hipEventRecord(ev, stream_a));
  HIP_CHECK(hipStreamWaitEvent(stream_b, ev, 0));
  HIP_CHECK(hipMemcpyAsync(d_b, d_a, kBytes, hipMemcpyDeviceToDevice, stream_b));
  HIP_CHECK(hipMemcpyAsync(h_dst, d_b, kBytes, hipMemcpyDeviceToHost, stream_b));
  HIP_CHECK(hipStreamSynchronize(stream_b));
  HIP_CHECK(hipStreamSynchronize(stream_a));
  const bool ok = VerifyPattern(h_dst, kBytes, 0xC5, "cross_stream_wait");

  HIP_CHECK(hipEventDestroy(ev));
  HIP_CHECK(hipStreamDestroy(stream_b));
  HIP_CHECK(hipStreamDestroy(stream_a));
  return ok;
}

// Case 7: Graph capture only (no launch) — verifies stream capture of copy calls does NOT
// emit copy-trace SUBMIT/COMPLETE events (dispatchAqlPacket graph-capture branch drops copy).
bool RunGraphCaptureOnly() {
  std::printf("[CASE] graph_capture_only [GPU REQUIRED]\n");
  constexpr size_t kBytes = 1024u * 1024u;
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  Buffers buf;
  uint8_t* d_src = buf.Device(kBytes);
  uint8_t* d_dst = buf.Device(kBytes);

  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  HIP_CHECK(hipMemcpyAsync(d_dst, d_src, kBytes, hipMemcpyDeviceToDevice, stream));
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(stream));
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string selected = "all";
  // Default 48 KiB: strictly between default sdmaCopyThreshold_ (16 KiB) and
  // pinnedMinXferSize_ (64 KiB) so pageable H2D/D2H genuinely stages (kind=1/2).
  size_t staged_bytes = 48u * 1024u;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
      selected = argv[++i];
    } else if (std::strcmp(argv[i], "--staged-bytes") == 0 && i + 1 < argc) {
      staged_bytes = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 0));
      if (staged_bytes == 0) {
        std::fprintf(stderr, "Invalid --staged-bytes (must be > 0)\n");
        return 2;
      }
    } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      std::printf(
          "Usage: %s [--case all|basic_async|staged|large_kernel_copy|rect_2d|batch|"
          "cross_stream_wait|graph_capture_only] [--staged-bytes N]\n",
          argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      return 2;
    }
  }

  int device_count = 0;
  hipError_t err = hipGetDeviceCount(&device_count);
  if (err != hipSuccess || device_count <= 0) {
    std::fprintf(
        stderr,
        "ERROR [GPU REQUIRED]: no usable HIP GPU found (hipGetDeviceCount=%d: %s, count=%d)\n",
        static_cast<int>(err), hipGetErrorString(err), device_count);
    return 1;
  }

  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  HIP_CHECK(hipSetDevice(0));
  std::printf("Device 0: %s (gcnArchName=%s)\n", prop.name, prop.gcnArchName);

  bool ok = true;
  bool matched = false;
  // graph_capture_only runs only when selected by name, not under "all"
  auto run_if = [&](const char* name, auto fn, bool in_all = true) {
    if ((in_all && selected == "all") || selected == name) {
      matched = true;
      if (!fn()) {
        std::fprintf(stderr, "FAILED case: %s\n", name);
        ok = false;
      }
    }
  };
  run_if("basic_async", RunBasicAsync);
  run_if("staged", [&] { return RunStaged(staged_bytes); });
  run_if("large_kernel_copy", RunLargeKernelCopy);
  run_if("rect_2d", RunRect2D);
  run_if("batch", RunBatch);
  run_if("cross_stream_wait", RunCrossStreamWait);
  run_if("graph_capture_only", RunGraphCaptureOnly, false);

  if (!matched) {
    std::fprintf(stderr, "Unknown case: %s\n", selected.c_str());
    return 2;
  }
  if (!ok) {
    return 1;
  }

  HIP_CHECK(hipDeviceSynchronize());
  std::printf("WORKLOAD_OK case=%s arch=%s staged_bytes=%zu\n", selected.c_str(), prop.gcnArchName,
              staged_bytes);
  return 0;
}
