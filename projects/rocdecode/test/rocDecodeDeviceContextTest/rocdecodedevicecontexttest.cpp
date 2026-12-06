/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// Checks that a decoder's HIP work runs on the decoder's device whatever device the calling
// thread has current, and that the caller's current device is left as it was.
//
// The decoder is created on device N, then the app thread switches to device 0, as a multi-GPU
// app would. For each displayed frame, rocDecGetVideoFrame is called from that thread; the first
// displayed frame is fetched first from a new thread (whose current device is 0), so that thread
// imports the surface itself. Every call must return imported planes and leave the calling
// thread on device 0.
//
// The planes can't show which device imported them: hipPointerGetAttributes reports device 0 for
// memory mapped with hipExternalMemoryGetMappedBuffer whatever device mapped it, because CLR does
// not record that device. So on Linux the test defines the four HIP calls librocdecode imports and
// frees the interop memory with, and each checks that the decoder's device is current before
// forwarding to HIP (see the end of this file). Without a DeviceGuard these calls run on device 0
// and fail the check. Windows can't redirect a DLL's imports this way, so there the test only
// checks that the calls succeed, leave device 0 current and free the planes.
//
// rocDecReconfigureDecoder and rocDecDestroyDecoder free the interop memory, so each runs with
// imported frames: the clip is decoded, the decoder reconfigured, the clip decoded again and the
// decoder destroyed. Both must succeed, leave device 0 current and release every plane returned
// before them; they report success even when a free fails, so the planes are checked directly.
//
// It needs at least two GPUs; with fewer it prints a skip message and exits with 77. -d selects
// the decoder's device, so -d 0 runs the sequence on a single GPU (without a device switch).

#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <iostream>
#include <set>
#include <string>
#include <thread>
#include <hip/hip_runtime.h>
#include "rocdecode/rocdecode.h"
#include "rocdecode/rocparser.h"
#include "rocdecode/roc_bitstream_reader.h"

namespace {

constexpr int kAppDevice = 0;                // the device the app keeps current
constexpr int kWorkerThreadFrame = 0;        // frame first fetched from a new thread

struct TestState {
    int device_id = 0;                       // the decoder's device
    rocDecDecoderHandle decoder = nullptr;
    RocDecoderCreateInfo create_info = {};
    int frames = 0;
    std::set<void *> planes;                 // planes returned since the last free; must be released by it
    int checks = 0;
    int failures = 0;
    // librocdecode's HIP calls seen by the wrappers at the end of this file (Linux only)
    int import_calls = 0;                    // hipImportExternalMemory + hipExternalMemoryGetMappedBuffer
    int free_calls = 0;                      // hipFree + hipDestroyExternalMemory
};

TestState *g_state = nullptr;                // read by the HIP wrappers

void Check(TestState &t, bool ok, const std::string &what) {
    t.checks++;
    if (!ok) {
        t.failures++;
        std::cerr << "FAILED: " << what << std::endl;
    }
}

int CurrentDevice() {
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) return -1;
    return device;
}

// Calls rocDecGetVideoFrame and checks it returns HIP memory and leaves the calling thread's
// current device unchanged.
void GetFrameAndCheck(TestState &t, int pic_idx, const std::string &caller) {
    int before = CurrentDevice();
    void *planes[3] = {};
    uint32_t pitches[3] = {};
    RocdecProcParams proc_params = {};
    proc_params.progressive_frame = 1;
    rocDecStatus status = rocDecGetVideoFrame(t.decoder, pic_idx, planes, pitches, &proc_params);
    Check(t, status == ROCDEC_SUCCESS, caller + ": rocDecGetVideoFrame returned " + rocDecGetErrorName(status));
    Check(t, CurrentDevice() == before, caller + ": current device changed from " + std::to_string(before) + " to " + std::to_string(CurrentDevice()));
    if (status != ROCDEC_SUCCESS) return;
    for (int i = 0; i < 3 && planes[i]; i++) {
        hipPointerAttribute_t attributes = {};
        hipError_t hip_status = hipPointerGetAttributes(&attributes, planes[i]);
        Check(t, hip_status == hipSuccess && attributes.type != hipMemoryTypeUnregistered,
              caller + ": plane " + std::to_string(i) + " is not HIP memory");
        t.planes.insert(planes[i]);
    }
}

// Checks that every plane returned since the last free has been released by `freed_by`. HIP
// reports a freed pointer as unregistered memory.
void CheckPlanesFreed(TestState &t, const std::string &freed_by) {
    Check(t, !t.planes.empty(), freed_by + ": no imported planes to free");
    int still_allocated = 0;
    for (void *plane : t.planes) {
        hipPointerAttribute_t attributes = {};
        if (hipPointerGetAttributes(&attributes, plane) == hipSuccess && attributes.type != hipMemoryTypeUnregistered) {
            still_allocated++;
        }
    }
    Check(t, still_allocated == 0, freed_by + " left " + std::to_string(still_allocated) + " of " +
          std::to_string(t.planes.size()) + " planes allocated");
    t.planes.clear();
}

#ifndef _WIN32
// Records a HIP call librocdecode made while the decoder exists and checks that it ran on the
// decoder's device.
void CheckLibraryHipCall(const char *api, int TestState::*calls) {
    TestState *t = g_state;
    if (!t || !t->decoder) return;
    (t->*calls)++;
    int device = CurrentDevice();
    Check(*t, device == t->device_id, std::string(api) + " ran on device " + std::to_string(device) +
          ", not the decoder's device " + std::to_string(t->device_id));
}
#endif

// Checks the wrappers saw librocdecode's HIP calls since `before`, so that a build where they are
// not reached fails rather than skipping the device checks.
void CheckLibraryHipCallsSeen(TestState &t, int TestState::*calls, int before, const std::string &what) {
#ifndef _WIN32
    Check(t, t.*calls > before, what + ": the HIP wrappers saw no calls from librocdecode");
#endif
}

int ROCDECAPI HandleSequence(void *user_data, RocdecVideoFormat *format) {
    TestState &t = *static_cast<TestState *>(user_data);
    if (t.decoder) return 1;                 // the test clip has a single sequence
    RocDecoderCreateInfo &ci = t.create_info;
    ci.device_id = static_cast<uint8_t>(t.device_id);
    ci.codec_type = format->codec;
    ci.chroma_format = format->chroma_format;
    ci.output_format = rocDecVideoSurfaceFormat_Native;
    ci.bit_depth_minus_8 = format->bit_depth_luma_minus8;
    ci.num_decode_surfaces = format->min_num_decode_surfaces;
    ci.width = format->coded_width;
    ci.height = format->coded_height;
    ci.max_width = format->coded_width;
    ci.max_height = format->coded_height;
    ci.display_rect.left = static_cast<int16_t>(format->display_area.left);
    ci.display_rect.top = static_cast<int16_t>(format->display_area.top);
    ci.display_rect.right = static_cast<int16_t>(format->display_area.right);
    ci.display_rect.bottom = static_cast<int16_t>(format->display_area.bottom);
    ci.target_width = (format->display_area.right - format->display_area.left + 1) & ~1;
    ci.target_height = (format->display_area.bottom - format->display_area.top + 1) & ~1;
    rocDecStatus status = rocDecCreateDecoder(&t.decoder, &ci);
    Check(t, status == ROCDEC_SUCCESS, std::string("rocDecCreateDecoder returned ") + rocDecGetErrorName(status));
    // rocDecCreateDecoder makes the decoder's device current on this thread; switch back as an
    // app working on another device would.
    if (hipSetDevice(kAppDevice) != hipSuccess) Check(t, false, "hipSetDevice(" + std::to_string(kAppDevice) + ") failed");
    return status == ROCDEC_SUCCESS ? static_cast<int>(ci.num_decode_surfaces) : 0;
}

int ROCDECAPI HandleDecode(void *user_data, RocdecPicParams *params) {
    TestState &t = *static_cast<TestState *>(user_data);
    rocDecStatus status = rocDecDecodeFrame(t.decoder, params);
    Check(t, status == ROCDEC_SUCCESS, std::string("rocDecDecodeFrame returned ") + rocDecGetErrorName(status));
    return status == ROCDEC_SUCCESS;
}

int ROCDECAPI HandleDisplay(void *user_data, RocdecParserDispInfo *disp_info) {
    TestState &t = *static_cast<TestState *>(user_data);
    if (t.frames == kWorkerThreadFrame) {
        // A new thread starts with device 0 current, like a consumer thread in an app. It goes
        // first: rocDecGetVideoFrame imports a surface once and then returns the cached planes,
        // so only the first call for a surface shows which device the import ran on.
        std::thread worker([&t, disp_info] {
            GetFrameAndCheck(t, disp_info->picture_index, "worker thread, frame " + std::to_string(t.frames));
        });
        worker.join();
    }
    GetFrameAndCheck(t, disp_info->picture_index, "app thread, frame " + std::to_string(t.frames));
    t.frames++;
    return 1;
}

// Decodes the whole stream with a new parser; the decoder is created on the first sequence and
// reused after that. Returns the number of frames displayed.
int DecodeStream(TestState &t, const std::string &input_path, rocDecVideoCodec codec) {
    int frames_before = t.frames;
    RocdecBitstreamReader reader = nullptr;
    if (rocDecCreateBitstreamReader(&reader, input_path.c_str()) != ROCDEC_SUCCESS) {
        Check(t, false, "rocDecCreateBitstreamReader failed");
        return 0;
    }
    RocdecParserParams parser_params = {};
    parser_params.codec_type = codec;
    parser_params.max_num_decode_surfaces = 1;
    parser_params.max_display_delay = 1;
    parser_params.user_data = &t;
    parser_params.pfn_sequence_callback = HandleSequence;
    parser_params.pfn_decode_picture = HandleDecode;
    parser_params.pfn_display_picture = HandleDisplay;
    RocdecVideoParser parser = nullptr;
    if (rocDecCreateVideoParser(&parser, &parser_params) != ROCDEC_SUCCESS) {
        Check(t, false, "rocDecCreateVideoParser failed");
        rocDecDestroyBitstreamReader(reader);
        return 0;
    }
    uint8_t *data = nullptr;
    int size = 0;
    int64_t pts = 0;
    do {
        if (rocDecGetBitstreamPicData(reader, &data, &size, &pts) != ROCDEC_SUCCESS) {
            Check(t, false, "rocDecGetBitstreamPicData failed");
            break;
        }
        RocdecSourceDataPacket packet = {};
        packet.payload = data;
        packet.payload_size = static_cast<uint32_t>(size);
        packet.flags = ROCDEC_PKT_TIMESTAMP | (size == 0 ? ROCDEC_PKT_ENDOFSTREAM : 0);
        packet.pts = pts;
        if (rocDecParseVideoData(parser, &packet) != ROCDEC_SUCCESS) {
            Check(t, false, "rocDecParseVideoData failed");
            break;
        }
    } while (size);
    rocDecDestroyVideoParser(parser);
    rocDecDestroyBitstreamReader(reader);
    return t.frames - frames_before;
}

void ShowHelpAndExit(const char *program) {
    std::cout << "Usage: " << program << " -i <raw HEVC/AVC/AV1/VP9 stream> [-d <decoder device id>]" << std::endl
              << "  -d defaults to the last device and needs at least two GPUs; -d 0 runs on one GPU." << std::endl;
    exit(1);
}

}  // namespace

int main(int argc, char **argv) {
    std::string input_path;
    int device_arg = -1;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-i" && i + 1 < argc) input_path = argv[++i];
        else if (arg == "-d" && i + 1 < argc) device_arg = std::atoi(argv[++i]);
        else ShowHelpAndExit(argv[0]);
    }
    if (input_path.empty()) ShowHelpAndExit(argv[0]);

    int num_devices = 0;
    if (hipGetDeviceCount(&num_devices) != hipSuccess || num_devices < 1) {
        std::cerr << "Error: no HIP device found" << std::endl;
        return 1;
    }
    TestState t;
    g_state = &t;
    if (device_arg < 0) {
        if (num_devices < 2) {
            std::cout << "info: Fewer than two GPUs, device context test skipped!" << std::endl;
            return 77;
        }
        t.device_id = num_devices - 1;
    } else if (device_arg >= num_devices) {
        std::cerr << "Error: device " << device_arg << " not found (" << num_devices << " devices)" << std::endl;
        return 1;
    } else {
        t.device_id = device_arg;
    }
    if (t.device_id == kAppDevice) {
        std::cout << "info: The decoder is on the app's device " << kAppDevice << ", so no device switch is exercised." << std::endl;
    }

    RocdecBitstreamReader reader = nullptr;
    rocDecVideoCodec codec = rocDecVideoCodec_HEVC;
    int bit_depth = 8;
    if (rocDecCreateBitstreamReader(&reader, input_path.c_str()) != ROCDEC_SUCCESS ||
        rocDecGetBitstreamCodecType(reader, &codec) != ROCDEC_SUCCESS ||
        rocDecGetBitstreamBitDepth(reader, &bit_depth) != ROCDEC_SUCCESS) {
        std::cerr << "Error: cannot read " << input_path << std::endl;
        return 1;
    }
    RocdecDecodeCaps caps = {};
    caps.device_id = static_cast<uint8_t>(t.device_id);
    caps.codec_type = codec;
    caps.chroma_format = rocDecVideoChromaFormat_420;
    caps.bit_depth_minus_8 = bit_depth - 8;
    rocDecStatus caps_status = rocDecGetDecoderCaps(&caps);
    if (caps_status != ROCDEC_SUCCESS) {
        std::cerr << "Error: rocDecGetDecoderCaps on device " << t.device_id << " returned " << rocDecGetErrorName(caps_status) << std::endl;
        rocDecDestroyBitstreamReader(reader);
        return 1;
    }
    if (!caps.is_supported) {
        std::cout << "info: Codec not supported on device " << t.device_id << ", device context test skipped!" << std::endl;
        rocDecDestroyBitstreamReader(reader);
        return 77;
    }
    rocDecDestroyBitstreamReader(reader);  // used only to find the codec; each pass opens its own
    // rocDecGetDecoderCaps can switch the current device too; start from the app's device.
    if (hipSetDevice(kAppDevice) != hipSuccess) {
        std::cerr << "Error: hipSetDevice(" << kAppDevice << ") failed" << std::endl;
        return 1;
    }

    // Pass 1: decode, then reconfigure with the same parameters, which frees all imported frames.
    int pass1_frames = DecodeStream(t, input_path, codec);
    Check(t, t.decoder != nullptr && pass1_frames > 0, "first pass displayed " + std::to_string(pass1_frames) + " frames");
    CheckLibraryHipCallsSeen(t, &TestState::import_calls, 0, "rocDecGetVideoFrame");
    if (t.decoder) {
        RocdecReconfigureDecoderInfo reconfig = {};
        reconfig.width = t.create_info.width;
        reconfig.height = t.create_info.height;
        reconfig.target_width = t.create_info.target_width;
        reconfig.target_height = t.create_info.target_height;
        reconfig.bit_depth_minus_8 = t.create_info.bit_depth_minus_8;
        reconfig.num_decode_surfaces = t.create_info.num_decode_surfaces;
        reconfig.display_rect.left = t.create_info.display_rect.left;
        reconfig.display_rect.top = t.create_info.display_rect.top;
        reconfig.display_rect.right = t.create_info.display_rect.right;
        reconfig.display_rect.bottom = t.create_info.display_rect.bottom;
        int free_calls = t.free_calls;
        rocDecStatus status = rocDecReconfigureDecoder(t.decoder, &reconfig);
        Check(t, status == ROCDEC_SUCCESS, std::string("rocDecReconfigureDecoder returned ") + rocDecGetErrorName(status));
        Check(t, CurrentDevice() == kAppDevice, "rocDecReconfigureDecoder changed the current device to " + std::to_string(CurrentDevice()));
        CheckPlanesFreed(t, "rocDecReconfigureDecoder");
        CheckLibraryHipCallsSeen(t, &TestState::free_calls, free_calls, "rocDecReconfigureDecoder");

        // Pass 2: decode again into the reconfigured decoder, so it is destroyed with imported
        // frames and its destructor frees them.
        int pass2_frames = DecodeStream(t, input_path, codec);
        Check(t, pass2_frames > 0, "second pass displayed " + std::to_string(pass2_frames) + " frames");
        free_calls = t.free_calls;
        status = rocDecDestroyDecoder(t.decoder);
        Check(t, status == ROCDEC_SUCCESS, std::string("rocDecDestroyDecoder returned ") + rocDecGetErrorName(status));
        Check(t, CurrentDevice() == kAppDevice, "rocDecDestroyDecoder changed the current device to " + std::to_string(CurrentDevice()));
        CheckPlanesFreed(t, "rocDecDestroyDecoder");
        CheckLibraryHipCallsSeen(t, &TestState::free_calls, free_calls, "rocDecDestroyDecoder");
        t.decoder = nullptr;
    }

    std::cout << "info: decoder on device " << t.device_id << ", app on device " << kAppDevice << ": " << t.frames
              << " frames, " << t.import_calls << " HIP imports and " << t.free_calls << " HIP frees checked, "
              << t.checks << " checks, " << t.failures << " failed" << std::endl;
    std::cout << (t.failures ? "FAILED" : "PASSED") << std::endl;
    return t.failures ? 1 : 0;
}

#ifndef _WIN32
// librocdecode imports and frees the interop memory with these HIP calls. The test exports its own
// definitions (ENABLE_EXPORTS in CMakeLists.txt), which the dynamic linker binds librocdecode's
// calls to ahead of libamdhip64's. Each checks the current device and forwards to HIP.
namespace {

template <typename Fn>
Fn RealHipCall(const char *name) {
    Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
    if (!fn) {
        std::cerr << "Error: cannot find " << name << " in HIP: " << dlerror() << std::endl;
        abort();
    }
    return fn;
}

}  // namespace

extern "C" hipError_t hipImportExternalMemory(hipExternalMemory_t *ext_mem, const hipExternalMemoryHandleDesc *desc) {
    static auto real = RealHipCall<hipError_t (*)(hipExternalMemory_t *, const hipExternalMemoryHandleDesc *)>("hipImportExternalMemory");
    CheckLibraryHipCall("hipImportExternalMemory", &TestState::import_calls);
    return real(ext_mem, desc);
}

extern "C" hipError_t hipExternalMemoryGetMappedBuffer(void **dev_ptr, hipExternalMemory_t ext_mem, const hipExternalMemoryBufferDesc *desc) {
    static auto real = RealHipCall<hipError_t (*)(void **, hipExternalMemory_t, const hipExternalMemoryBufferDesc *)>("hipExternalMemoryGetMappedBuffer");
    CheckLibraryHipCall("hipExternalMemoryGetMappedBuffer", &TestState::import_calls);
    return real(dev_ptr, ext_mem, desc);
}

extern "C" hipError_t hipFree(void *ptr) {
    static auto real = RealHipCall<hipError_t (*)(void *)>("hipFree");
    CheckLibraryHipCall("hipFree", &TestState::free_calls);
    return real(ptr);
}

extern "C" hipError_t hipDestroyExternalMemory(hipExternalMemory_t ext_mem) {
    static auto real = RealHipCall<hipError_t (*)(hipExternalMemory_t)>("hipDestroyExternalMemory");
    CheckLibraryHipCall("hipDestroyExternalMemory", &TestState::free_calls);
    return real(ext_mem);
}
#endif
