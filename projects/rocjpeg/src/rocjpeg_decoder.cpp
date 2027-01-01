/*
Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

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

#include "rocjpeg_decoder.h"

namespace {
// Makes device_id the calling thread's current HIP device for the lifetime of the object, then restores the
// previous one, so the library's HIP work runs on the decoder's device without changing the caller's state.
class ScopedHipDevice {
public:
    explicit ScopedHipDevice(int device_id) {
        if (hipGetDevice(&previous_device_id_) != hipSuccess) {
            failed_ = true;
            ErrorLog(g_rocjpeg_logger, "Failed to query the current HIP device");
            return;
        }
        if (previous_device_id_ != device_id) {
            switched_ = hipSetDevice(device_id) == hipSuccess;
            if (!switched_) {
                failed_ = true;
                ErrorLog(g_rocjpeg_logger, "Failed to set the current HIP device to " + ROCJPEG_TOSTR(device_id));
            }
        }
    }
    ~ScopedHipDevice() {
        if (switched_ && hipSetDevice(previous_device_id_) != hipSuccess) {
            ErrorLog(g_rocjpeg_logger, "Failed to restore the current HIP device to " + ROCJPEG_TOSTR(previous_device_id_));
        }
    }
    ScopedHipDevice(const ScopedHipDevice &) = delete;
    ScopedHipDevice &operator=(const ScopedHipDevice &) = delete;
    // True if device_id could not be made current, so HIP work done now could run on another device.
    bool Failed() const { return failed_; }

private:
    int previous_device_id_ = -1;
    bool switched_ = false;
    bool failed_ = false;
};
}  // namespace

RocJpegDecoder::RocJpegDecoder(RocJpegBackend backend, int device_id) :
    num_devices_{0}, device_id_ {device_id}, hip_stream_ {0}, backend_{backend}, initialized_{false} {}

RocJpegDecoder::~RocJpegDecoder() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &[dest, state] : pending_decodes_) {
        RocJpegStatus rocjpeg_status = jpeg_vaapi_decoder_.SyncSurface(state.surface_id);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            ErrorLog(g_rocjpeg_logger, "Failed to sync pending async surface during destroy!");
        }
        jpeg_vaapi_decoder_.SetSurfaceAsIdle(state.surface_id);
    }
    pending_decodes_.clear();
    if (hip_stream_) {
        hipError_t hip_status = hipStreamDestroy(hip_stream_);
        if (hip_status != hipSuccess) {
            ErrorLog(g_rocjpeg_logger, "Failed to destroy the HIP stream!");
        }
    }
    if (hsa_agent_probe_ != nullptr) {
        (void)hipFree(hsa_agent_probe_);
    }
}

/**
 * @brief Initializes the HIP environment for the RocJpegDecoder.
 *
 * This function initializes the HIP environment for the RocJpegDecoder by retrieving the device properties and
 * creating a HIP stream on the device. The device is made current only until this function returns, so the calling
 * thread's current HIP device is left unchanged whether the initialization succeeds or fails.
 *
 * @param device_id The ID of the device to be used for decoding.
 * @return The status of the initialization process.
 *         - ROCJPEG_STATUS_SUCCESS if the initialization is successful.
 *         - ROCJPEG_STATUS_NOT_INITIALIZED if no GPU device is found.
 *         - ROCJPEG_STATUS_INVALID_PARAMETER if the requested device_id is not found.
 *         - ROCJPEG_STATUS_EXECUTION_FAILED if device_id cannot be made current or a HIP call fails.
 */
RocJpegStatus RocJpegDecoder::InitHIP(int device_id) {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, ROCJPEG_TOSTR(device_id));
    CHECK_HIP(hipGetDeviceCount(&num_devices_));
    if (num_devices_ < 1) {
        CriticalLog(g_rocjpeg_logger, "Failed to find any GPU!");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_NOT_INITIALIZED;
    }
    if (device_id >= num_devices_) {
        CriticalLog(g_rocjpeg_logger, "The requested device_id is not found!");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    // hipStreamCreate creates the stream on the current device. The guard makes device_id current only until this
    // function returns, so rocJpegCreate does not move the application's later HIP work to device_id.
    ScopedHipDevice device_guard(device_id);
    if (device_guard.Failed()) {
        CriticalLog(g_rocjpeg_logger, "Failed to make device_id " + ROCJPEG_TOSTR(device_id) + " current!");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_EXECUTION_FAILED;
    }
    CHECK_HIP(hipGetDeviceProperties(&hip_dev_prop_, device_id));
    CHECK_HIP(hipStreamCreate(&hip_stream_));
    FunctionExitLog(g_rocjpeg_logger);
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Initializes the RocJpegDecoder.
 *
 * This function initializes the RocJpegDecoder by performing the following steps:
 * 1. Initializes the HIP device.
 * 2. If the backend is ROCJPEG_BACKEND_HARDWARE, initializes the VA-API JPEG decoder.
 *
 * @return The status of the initialization process.
 *         - ROCJPEG_STATUS_SUCCESS if the initialization is successful.
 *         - An error code if the initialization fails.
 */
RocJpegStatus RocJpegDecoder::InitializeDecoder() {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, "");
    RocJpegStatus rocjpeg_status = ROCJPEG_STATUS_SUCCESS;
    rocjpeg_status = InitHIP(device_id_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        CriticalLog(g_rocjpeg_logger, "Failed to initialize the HIP!");
        FunctionExitLog(g_rocjpeg_logger);
        return rocjpeg_status;
    }
    if (backend_ == ROCJPEG_BACKEND_HARDWARE) {
        std::string gpu_uuid(hip_dev_prop_.uuid.bytes, sizeof(hip_dev_prop_.uuid.bytes));
        char pci_bus_id[64] = {0};
        CHECK_HIP(hipDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device_id_));
        std::string gpu_pci_bdf(pci_bus_id);
        rocjpeg_status = jpeg_vaapi_decoder_.InitializeDecoder(hip_dev_prop_.name, device_id_, gpu_uuid, gpu_pci_bdf);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            CriticalLog(g_rocjpeg_logger, "Failed to initialize the VA-API JPEG decoder!");
            FunctionExitLog(g_rocjpeg_logger);
            return rocjpeg_status;
        }
    } else if (backend_ == ROCJPEG_BACKEND_HYBRID) {
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_NOT_IMPLEMENTED;
    } else {
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    initialized_ = true;
    FunctionExitLog(g_rocjpeg_logger);
    return rocjpeg_status;
}

/**
 * @brief Retrieves the decode capabilities of this decoder.
 *
 * All values read here are written only during InitializeDecoder(), which completes before rocJpegCreate()
 * returns, so no lock is taken and the query never waits behind a decode on the same handle.
 *
 * @param decode_caps Pointer to store the decode capabilities.
 * @return The status of the operation.
 *         - ROCJPEG_STATUS_SUCCESS if the capabilities are filled.
 *         - ROCJPEG_STATUS_INVALID_PARAMETER if decode_caps is nullptr.
 *         - ROCJPEG_STATUS_NOT_INITIALIZED if the decoder failed to initialize; decode_caps is zeroed.
 */
RocJpegStatus RocJpegDecoder::GetDecoderCaps(RocJpegDecodeCaps *decode_caps) const {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(decode_caps));
    if (decode_caps == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Null decode capability struct pointer.");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    memset(decode_caps, 0, sizeof(RocJpegDecodeCaps));
    if (!initialized_) {
        ErrorLog(g_rocjpeg_logger, "The rocJPEG decoder is not initialized!");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_NOT_INITIALIZED;
    }
    switch (backend_) {
        case ROCJPEG_BACKEND_HARDWARE: {
            const VcnJpegSpec &vcn_jpeg_spec = jpeg_vaapi_decoder_.GetCurrentVcnJpegSpec();
            // Without the VCN ROI support, cropping is done while copying/converting the decoded output.
            decode_caps->roi_decode = 1;
            decode_caps->hw_roi_decode = vcn_jpeg_spec.can_roi_decode ? 1 : 0;
            decode_caps->max_components = NUM_COMPONENTS - 1;
            decode_caps->num_jpeg_cores = vcn_jpeg_spec.num_jpeg_cores;
            // These are the limits SubmitDecode/SubmitDecodeBatched enforce on the coded image dimensions.
            // VASurfaceAttribMinWidth/Height are not used here: they bound the allocated VA surface, which is
            // always at least default_surface_width_ x default_surface_height_, so they never reject an image.
            decode_caps->min_width = jpeg_vaapi_decoder_.GetMinPictureWidth();
            decode_caps->min_height = jpeg_vaapi_decoder_.GetMinPictureHeight();
            // The parser rejects dimensions above MAX_SAFE_DIMENSION regardless of the VA-API limit.
            decode_caps->max_width = std::min<uint32_t>(jpeg_vaapi_decoder_.GetMaxPictureWidth(), MAX_SAFE_DIMENSION);
            decode_caps->max_height = std::min<uint32_t>(jpeg_vaapi_decoder_.GetMaxPictureHeight(), MAX_SAFE_DIMENSION);
            // A subsampling is supported if the VA-API driver supports the surface the VCN JPEG decoder writes for it.
            // RocJpegStreamParser rejects ROCJPEG_CSS_411 and ROCJPEG_CSS_UNKNOWN streams, which have no surface format.
            // The internal ChromaSubsampling values match the public RocJpegChromaSubsampling values.
            for (int css = 0; css < ROCJPEG_NUM_CHROMA_SUBSAMPLINGS; css++) {
                RocJpegSurfaceFormat surface_format = jpeg_vaapi_decoder_.GetNativeSurfaceFormat(static_cast<ChromaSubsampling>(css));
                decode_caps->native_surface_format[css] = surface_format;
                if (surface_format != ROCJPEG_SURFACE_FORMAT_NONE) {
                    decode_caps->subsampling_mask |= (1u << css);
                }
            }
            if (decode_caps->subsampling_mask == 0) {
                break;
            }
            decode_caps->is_supported = 1;
            // VA-API only defines VAProfileJPEGBaseline, which InitializeDecoder requires with the VLD entrypoint;
            // RocJpegStreamParser rejects every other frame type (SOF1 to SOF15).
            decode_caps->coding_process_mask = (1u << ROCJPEG_CODING_PROCESS_BASELINE);
            decode_caps->output_format_mask = (1u << ROCJPEG_OUTPUT_FORMAT_MAX) - 1;
            // Must match the RGB surface selection in RocJpegVappiDecoder::SubmitDecode/SubmitDecodeBatched,
            // which uses the VCN color conversion for every subsampling except 4:4:0.
            if (vcn_jpeg_spec.can_convert_to_rgb) {
                decode_caps->hw_rgb_subsampling_mask = decode_caps->subsampling_mask & ~(1u << ROCJPEG_CSS_440);
                // Both masks describe the same capability, so neither is reported on its own: if 4:4:0 is the only
                // supported subsampling, no subsampling uses the VCN color conversion and both stay zero.
                if (decode_caps->hw_rgb_subsampling_mask != 0) {
                    decode_caps->hw_rgb_output_format_mask = (1u << ROCJPEG_OUTPUT_RGB) | (1u << ROCJPEG_OUTPUT_RGB_PLANAR);
                }
            }
            break;
        }
        default:
            FunctionExitLog(g_rocjpeg_logger);
            return ROCJPEG_STATUS_NOT_IMPLEMENTED;
    }
    FunctionExitLog(g_rocjpeg_logger);
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Checks that the crop rectangle of the decode parameters lies within the image.
 *
 * Without this check, a rectangle extending past the image is accepted, and the part of the output
 * outside the image is filled with whatever the decoder surface holds there.
 *
 * @param decode_params The decode parameters holding the crop rectangle.
 * @param jpeg_stream_params The parsed JPEG stream parameters holding the image dimensions.
 * @return ROCJPEG_STATUS_SUCCESS if no cropping is requested or the crop rectangle is within the image,
 *         ROCJPEG_STATUS_INVALID_PARAMETER otherwise.
 */
RocJpegStatus RocJpegDecoder::ValidateCropRectangle(const RocJpegDecodeParams &decode_params, const JpegStreamParameters &jpeg_stream_params) {
    const auto &crop = decode_params.crop_rectangle;
    if (crop.left == 0 && crop.top == 0 && crop.right == 0 && crop.bottom == 0) {
        return ROCJPEG_STATUS_SUCCESS;
    }
    const int32_t width = jpeg_stream_params.picture_parameter_buffer.picture_width;
    const int32_t height = jpeg_stream_params.picture_parameter_buffer.picture_height;
    if (crop.left < 0 || crop.top < 0 || crop.left >= crop.right || crop.top >= crop.bottom ||
        crop.right > width || crop.bottom > height) {
        ErrorLog(g_rocjpeg_logger, "Invalid crop rectangle (left " + ROCJPEG_TOSTR(crop.left) + ", top " + ROCJPEG_TOSTR(crop.top) +
                 ", right " + ROCJPEG_TOSTR(crop.right) + ", bottom " + ROCJPEG_TOSTR(crop.bottom) + ") for a " +
                 ROCJPEG_TOSTR(width) + "x" + ROCJPEG_TOSTR(height) + " image");
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Checks the decode parameters of one image before anything is submitted for it.
 *
 * Checking the output format here, rather than only when the decoded output is copied, rejects an image with an
 * unknown output format before it is decoded, and a batch holding one before any of its images is decoded.
 *
 * @param decode_params The decode parameters to check.
 * @param jpeg_stream_params The parsed JPEG stream parameters holding the image dimensions.
 * @return ROCJPEG_STATUS_SUCCESS if the output format is a RocJpegOutputFormat value below ROCJPEG_OUTPUT_FORMAT_MAX
 *         and the crop rectangle passes ValidateCropRectangle(), ROCJPEG_STATUS_INVALID_PARAMETER otherwise.
 */
RocJpegStatus RocJpegDecoder::ValidateDecodeParams(const RocJpegDecodeParams &decode_params, const JpegStreamParameters &jpeg_stream_params) {
    // Copy the field into an integer rather than read it as a RocJpegOutputFormat: a C caller can store any 32-bit value
    // there, and reading a value outside the range of the enumeration as the enum type is undefined in C++. Compare as
    // unsigned, so that a negative value is rejected as well.
    uint32_t output_format = 0;
    static_assert(sizeof(output_format) == sizeof(decode_params.output_format), "RocJpegOutputFormat is not 32 bits wide");
    std::memcpy(&output_format, &decode_params.output_format, sizeof(output_format));
    if (output_format >= static_cast<uint32_t>(ROCJPEG_OUTPUT_FORMAT_MAX)) {
        ErrorLog(g_rocjpeg_logger, "Invalid output format " + ROCJPEG_TOSTR(static_cast<int32_t>(output_format)));
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    return ValidateCropRectangle(decode_params, jpeg_stream_params);
}

/**
 * @brief Decodes a JPEG image using the RocJpegDecoder.
 *
 * This function decodes a JPEG image from the provided JPEG stream handle and decode parameters,
 * and stores the decoded image in the destination buffer.
 *
 * @param jpeg_stream_handle The handle to the JPEG stream.
 * @param decode_params The decode parameters for the JPEG image.
 * @param destination The destination buffer to store the decoded image.
 * @return The status of the JPEG decoding operation.
 */
RocJpegStatus RocJpegDecoder::Decode(RocJpegStreamHandle jpeg_stream_handle, const RocJpegDecodeParams *decode_params, RocJpegImage *destination) {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(jpeg_stream_handle) + ", " + RocJpegFmtPtr(decode_params) + ", " + RocJpegFmtPtr(destination));
    std::lock_guard<std::mutex> lock(mutex_);
    if (jpeg_stream_handle == nullptr || decode_params == nullptr || destination == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Null pointer");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    if (!pending_decodes_.empty()) {
        ErrorLog(g_rocjpeg_logger, "Asynchronous decodes are pending for this handle!");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_EXECUTION_FAILED;
    }
    auto rocjpeg_stream_handle = static_cast<RocJpegStreamParserHandle*>(jpeg_stream_handle);
    // SubmitDecode writes the crop rectangle into the parameters it is given, so decode a copy
    // rather than the stream handle's own parameters, as DecodeAsync and DecodeBatched do.
    JpegStreamParameters jpeg_stream_params = *rocjpeg_stream_handle->rocjpeg_stream->GetJpegStreamParameters();
    if (ValidateDecodeParams(*decode_params, jpeg_stream_params) != ROCJPEG_STATUS_SUCCESS) {
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }

    // Stays VA_INVALID_SURFACE until SubmitDecode assigns a surface to it.
    VASurfaceID current_surface_id = VA_INVALID_SURFACE;
    RocJpegStatus rocjpeg_status = jpeg_vaapi_decoder_.SubmitDecode(&jpeg_stream_params, current_surface_id, decode_params);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        // Sync and release the surface SubmitDecode acquired before it failed, which may be in flight on the
        // hardware, so its pool entry is not leaked.
        if (current_surface_id != VA_INVALID_SURFACE) {
            jpeg_vaapi_decoder_.SyncSurface(current_surface_id);
            jpeg_vaapi_decoder_.SetSurfaceAsIdle(current_surface_id);
        }
        FunctionExitLog(g_rocjpeg_logger);
        return rocjpeg_status;
    }

    // A single image is just a batch of one. FinalizeDecodeBatched releases the surface even if it fails.
    rocjpeg_status = FinalizeDecodeBatched(&current_surface_id, &jpeg_stream_params, decode_params, destination, 1);
    FunctionExitLog(g_rocjpeg_logger);
    return rocjpeg_status;
}

/**
 * @brief Submits a JPEG decode operation and returns immediately with pending state stored in this decoder handle.
 */
RocJpegStatus RocJpegDecoder::DecodeAsync(RocJpegStreamHandle jpeg_stream_handle, const RocJpegDecodeParams *decode_params, RocJpegImage *destination) {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(jpeg_stream_handle) + ", " + RocJpegFmtPtr(decode_params) + ", " + RocJpegFmtPtr(destination));
    std::lock_guard<std::mutex> lock(mutex_);
    if (jpeg_stream_handle == nullptr || decode_params == nullptr || destination == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Null pointer");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    if (pending_decodes_.count(destination) > 0) {
        ErrorLog(g_rocjpeg_logger, "An async decode is already pending for this destination!");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }

    auto rocjpeg_stream_handle = static_cast<RocJpegStreamParserHandle*>(jpeg_stream_handle);
    const JpegStreamParameters *jpeg_stream_params = rocjpeg_stream_handle->rocjpeg_stream->GetJpegStreamParameters();
    if (ValidateDecodeParams(*decode_params, *jpeg_stream_params) != ROCJPEG_STATUS_SUCCESS) {
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }

    AsyncDecodeState state;
    state.jpeg_stream_params = *jpeg_stream_params;
    state.decode_params = *decode_params;
    // Stays VA_INVALID_SURFACE until SubmitDecode assigns a surface to it.
    state.surface_id = VA_INVALID_SURFACE;

    RocJpegStatus rocjpeg_status = jpeg_vaapi_decoder_.SubmitDecode(&state.jpeg_stream_params, state.surface_id, &state.decode_params);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        // Sync and release the surface SubmitDecode acquired before it failed, which may be in flight on the
        // hardware, so its pool entry is not leaked.
        if (state.surface_id != VA_INVALID_SURFACE) {
            jpeg_vaapi_decoder_.SyncSurface(state.surface_id);
            jpeg_vaapi_decoder_.SetSurfaceAsIdle(state.surface_id);
        }
        FunctionExitLog(g_rocjpeg_logger);
        return rocjpeg_status;
    }
    pending_decodes_.emplace(destination, std::move(state));

    FunctionExitLog(g_rocjpeg_logger);
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Synchronizes a pending asynchronous decode and copies/converts the decoded output.
 */
RocJpegStatus RocJpegDecoder::DecodeSync(RocJpegImage *destination) {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(destination));
    if (destination == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Null pointer");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }

    AsyncDecodeState state;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = pending_decodes_.find(destination);
        if (it == pending_decodes_.end()) {
            ErrorLog(g_rocjpeg_logger, "No asynchronous decode is pending for this destination!");
            FunctionExitLog(g_rocjpeg_logger);
            return ROCJPEG_STATUS_INVALID_PARAMETER;
        }
        state = std::move(it->second);
        pending_decodes_.erase(it);
    }

    // Sync the VA surface and copy the decoded output to the destination without holding the mutex.
    // A single image is just a batch of one. FinalizeDecodeBatched releases the surface even if it fails.
    RocJpegStatus rocjpeg_status = FinalizeDecodeBatched(&state.surface_id, &state.jpeg_stream_params, &state.decode_params, destination, 1);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        FunctionExitLog(g_rocjpeg_logger);
        return rocjpeg_status;
    }
    FunctionExitLog(g_rocjpeg_logger);
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Syncs a flat array of decoded surfaces, copies/converts their output into destinations,
 * issues a single hipStreamSynchronize per sub-batch, then releases all surfaces.
 * @param surface_ids Array of VASurfaceIDs for the decoded surfaces, one per image.
 * @param jpeg_stream_params Array of JPEG stream parameters, one per image.
 * @param decode_params Array of decode parameters, one per image.
 * @param destinations Array of output images, one per image.
 * @param batch_size Number of images in the batch.
 * @return The status of the finalize operation.
 */
RocJpegStatus RocJpegDecoder::FinalizeDecodeBatched(const VASurfaceID *surface_ids, const JpegStreamParameters *jpeg_stream_params,
                                                     const RocJpegDecodeParams *decode_params, RocJpegImage *destinations, int batch_size) {
    // Serialize batched finalization: callers (e.g. DecodeBatchedSync) reach here without
    // holding mutex_, and this touches shared state (the per-kernel param buffers and
    // hip_stream_). A dedicated lock keeps two concurrent finalizations from interleaving
    // without holding mutex_ across the GPU work, so async submits can still proceed.
    std::lock_guard<std::mutex> finalize_lock(finalize_mutex_);
    // FinalizeSubBatches creates its HIP interop imports and kernel parameter buffers on the calling thread's current
    // device, which need not be device_id_ (for example on an application thread that never called hipSetDevice).
    ScopedHipDevice device_guard(device_id_);
    int num_released = 0;
    // If device_id_ could not be made current, fail rather than finish on the wrong device. Going through the
    // failure path below, instead of returning here, still releases every surface.
    RocJpegStatus rocjpeg_status = ROCJPEG_STATUS_EXECUTION_FAILED;
    if (!device_guard.Failed()) {
        rocjpeg_status = FinalizeSubBatches(surface_ids, jpeg_stream_params, decode_params, destinations, batch_size, num_released);
    }
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        // The failing sub-batch and every later one still hold their surfaces. Wait for any copy or kernel already
        // queued for them, then sync each surface (later sub-batches may still be decoding) and release it, so the
        // pool entries are not leaked and are not reused while still being read or written.
        if (hipStreamSynchronize(hip_stream_) != hipSuccess) {
            ErrorLog(g_rocjpeg_logger, "Failed to synchronize the HIP stream while releasing the surfaces of a failed decode!");
        }
        for (int k = num_released; k < batch_size; k++) {
            jpeg_vaapi_decoder_.SyncSurface(surface_ids[k]);
            jpeg_vaapi_decoder_.SetSurfaceAsIdle(surface_ids[k]);
        }
    }
    return rocjpeg_status;
}

RocJpegStatus RocJpegDecoder::FinalizeSubBatches(const VASurfaceID *surface_ids, const JpegStreamParameters *jpeg_stream_params,
                                                 const RocJpegDecodeParams *decode_params, RocJpegImage *destinations, int batch_size,
                                                 int &num_released) {
    VcnJpegSpec current_vcn_jpeg_spec = jpeg_vaapi_decoder_.GetCurrentVcnJpegSpec();
    for (int i = 0; i < batch_size; i += current_vcn_jpeg_spec.num_jpeg_cores) {
        int sub_batch_end = std::min(i + static_cast<int>(current_vcn_jpeg_spec.num_jpeg_cores), batch_size);
        int current_sub_batch_size = sub_batch_end - i;

        // Pass 1: sync all VA surfaces and collect HIP interop device memory for this group.
        // Separating sync from kernel launch allows us to build a stable vector of all
        // interop structs before filling the batch params — no struct lifetime ambiguity.
        std::vector<HipInteropDeviceMem> interop_mems(current_sub_batch_size);
        for (int k = 0; k < current_sub_batch_size; k++) {
            CHECK_ROCJPEG(jpeg_vaapi_decoder_.SyncSurface(surface_ids[i + k]));
            CHECK_ROCJPEG(jpeg_vaapi_decoder_.GetHipInteropMem(surface_ids[i + k], interop_mems[k]));
        }

        // Pass 2: accumulate batched kernel params per format; memcpy work (CopyChannel,
        // apart from the repack of a YUY2 crop with an odd left edge) is issued inline on
        // the stream. One batched launch per kernel type follows the loop.
        ResetBatchedParams();

        for (int k = 0; k < current_sub_batch_size; k++) {
            int idx = i + k;
            HipInteropDeviceMem &mem = interop_mems[k];

            uint16_t chroma_height = 0;
            uint16_t picture_width = 0;
            uint16_t picture_height = 0;
            bool is_roi_valid = false;
            uint32_t roi_width  = decode_params[idx].crop_rectangle.right  - decode_params[idx].crop_rectangle.left;
            uint32_t roi_height = decode_params[idx].crop_rectangle.bottom - decode_params[idx].crop_rectangle.top;

            if (roi_width > 0 && roi_height > 0 &&
                roi_width  <= jpeg_stream_params[idx].picture_parameter_buffer.picture_width &&
                roi_height <= jpeg_stream_params[idx].picture_parameter_buffer.picture_height) {
                is_roi_valid = true;
            }

            picture_width  = is_roi_valid ? roi_width  : jpeg_stream_params[idx].picture_parameter_buffer.picture_width;
            picture_height = is_roi_valid ? roi_height : jpeg_stream_params[idx].picture_parameter_buffer.picture_height;

            if (is_roi_valid && current_vcn_jpeg_spec.can_roi_decode) {
                is_roi_valid = false;
            }

            switch (decode_params[idx].output_format) {
                case ROCJPEG_OUTPUT_NATIVE:
                    CHECK_ROCJPEG(GetChromaHeight(mem.surface_format, picture_height, chroma_height));
                    CHECK_ROCJPEG(CopyChannel(mem, picture_width, picture_height, 0, &destinations[idx], &decode_params[idx], is_roi_valid));
                    if (mem.surface_format == VA_FOURCC_NV12) {
                        CHECK_ROCJPEG(CopyChannel(mem, picture_width, chroma_height, 1, &destinations[idx], &decode_params[idx], is_roi_valid));
                    } else if (mem.surface_format == VA_FOURCC_444P ||
                               mem.surface_format == VA_FOURCC_422V) {
                        CHECK_ROCJPEG(CopyChannel(mem, picture_width, chroma_height, 1, &destinations[idx], &decode_params[idx], is_roi_valid));
                        CHECK_ROCJPEG(CopyChannel(mem, picture_width, chroma_height, 2, &destinations[idx], &decode_params[idx], is_roi_valid));
                    }
                    break;
                case ROCJPEG_OUTPUT_YUV_PLANAR:
                    CHECK_ROCJPEG(GetChromaHeight(mem.surface_format, picture_height, chroma_height));
                    if (mem.surface_format == VA_FOURCC_NV12 || mem.surface_format == VA_FOURCC_422V) {
                        // GetChromaHeight rounds down, to the native chroma height. The planar chroma planes also get
                        // the last chroma row of an odd height, which only the last picture row uses, so they have
                        // (picture_height + 1) >> 1 rows: for the whole image, the rounded up height that
                        // rocJpegGetImageInfo reports; for a crop, the crop height halved and rounded up.
                        chroma_height = (picture_height + 1) >> 1;
                    }
                    CHECK_ROCJPEG(AccumulatePlanarYUVOutputFormat(mem, picture_width, picture_height, chroma_height, &destinations[idx], &decode_params[idx], is_roi_valid));
                    break;
                case ROCJPEG_OUTPUT_Y:
                    CHECK_ROCJPEG(AccumulateYOutputFormat(mem, picture_width, picture_height, &destinations[idx], &decode_params[idx], is_roi_valid));
                    break;
                case ROCJPEG_OUTPUT_RGB:
                    CHECK_ROCJPEG(AccumulateColorConvertToRGB(mem, picture_width, picture_height, &destinations[idx], &decode_params[idx], is_roi_valid));
                    break;
                case ROCJPEG_OUTPUT_RGB_PLANAR:
                    CHECK_ROCJPEG(AccumulateColorConvertToRGBPlanar(mem, picture_width, picture_height, &destinations[idx], &decode_params[idx], is_roi_valid));
                    break;
                default:
                    // The decode functions reject any other output format before submitting the image. Fail rather
                    // than report success with nothing written; FinalizeDecodeBatched releases the surfaces.
                    ErrorLog(g_rocjpeg_logger, "Unknown output format " + ROCJPEG_TOSTR(static_cast<int32_t>(decode_params[idx].output_format)));
                    return ROCJPEG_STATUS_INVALID_PARAMETER;
            }
        }

        // Check the kernels' destinations only now that pass 2 has issued every copy of this group, because a copy can
        // map memory of another device that a kernel then writes (see CheckKernelDestinations).
        CHECK_ROCJPEG(CheckKernelDestinations());
        // One batched launch per kernel type for everything collected in this group.
        CHECK_ROCJPEG(LaunchBatchedParams());

        CHECK_HIP(hipStreamSynchronize(hip_stream_));
        for (int k = 0; k < current_sub_batch_size; k++) {
            jpeg_vaapi_decoder_.SetSurfaceAsIdle(surface_ids[i + k]);
        }
        num_released = sub_batch_end;
    }
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * Decodes a batch of JPEG streams using the specified decode parameters and stores the decoded images in the provided destinations.
 *
 * @param jpeg_streams An array of RocJpegStreamHandle objects representing the JPEG streams to be decoded.
 * @param batch_size The number of JPEG streams in the batch.
 * @param decode_params A pointer to RocJpegDecodeParams object containing the decode parameters.
 * @param destinations An array of RocJpegImage objects where the decoded images will be stored.
 * @return A RocJpegStatus value indicating the success or failure of the decoding operation.
 */
RocJpegStatus RocJpegDecoder::DecodeBatched(RocJpegStreamHandle *jpeg_streams, int batch_size, const RocJpegDecodeParams *decode_params, RocJpegImage *destinations) {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(jpeg_streams) + ", " + ROCJPEG_TOSTR(batch_size) + ", " + RocJpegFmtPtr(decode_params) + ", " + RocJpegFmtPtr(destinations));
    std::lock_guard<std::mutex> lock(mutex_);
    if (jpeg_streams == nullptr || decode_params == nullptr || destinations == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Null pointer");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    if (batch_size <= 0) {
        ErrorLog(g_rocjpeg_logger, "Invalid batch_size: " + ROCJPEG_TOSTR(batch_size));
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    if (!pending_decodes_.empty()) {
        ErrorLog(g_rocjpeg_logger, "Asynchronous decodes are pending for this handle!");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_EXECUTION_FAILED;
    }
    // Validate every image before submitting any, so an invalid one does not leave earlier images in flight.
    for (int i = 0; i < batch_size; i++) {
        if (jpeg_streams[i] == nullptr) {
            ErrorLog(g_rocjpeg_logger, "Null stream handle for the image at index " + ROCJPEG_TOSTR(i));
            FunctionExitLog(g_rocjpeg_logger);
            return ROCJPEG_STATUS_INVALID_PARAMETER;
        }
        auto rocjpeg_stream_handle = static_cast<RocJpegStreamParserHandle*>(jpeg_streams[i]);
        if (ValidateDecodeParams(decode_params[i], *rocjpeg_stream_handle->rocjpeg_stream->GetJpegStreamParameters()) != ROCJPEG_STATUS_SUCCESS) {
            ErrorLog(g_rocjpeg_logger, "Invalid decode parameters for the image at index " + ROCJPEG_TOSTR(i));
            FunctionExitLog(g_rocjpeg_logger);
            return ROCJPEG_STATUS_INVALID_PARAMETER;
        }
    }

    std::vector<VASurfaceID> current_surface_ids;
    std::vector<JpegStreamParameters> jpeg_streams_params;
    // Slots stay VA_INVALID_SURFACE until SubmitDecodeBatched assigns a surface to them.
    current_surface_ids.resize(batch_size, VA_INVALID_SURFACE);
    jpeg_streams_params.resize(batch_size);
    VcnJpegSpec current_vcn_jpeg_spec = jpeg_vaapi_decoder_.GetCurrentVcnJpegSpec();

    for (int i = 0; i < batch_size; i += current_vcn_jpeg_spec.num_jpeg_cores) {
        int batch_end = std::min(i + static_cast<int>(current_vcn_jpeg_spec.num_jpeg_cores), batch_size);
        int current_batch_size = batch_end - i;

        for (int j = i; j < batch_end; j++) {
            auto rocjpeg_stream_handle = static_cast<RocJpegStreamParserHandle*>(jpeg_streams[j]);
            const JpegStreamParameters *jpeg_stream_params = rocjpeg_stream_handle->rocjpeg_stream->GetJpegStreamParameters();
            jpeg_streams_params[j] = std::move(*jpeg_stream_params);
        }

        RocJpegStatus rocjpeg_status = jpeg_vaapi_decoder_.SubmitDecodeBatched(jpeg_streams_params.data() + i, current_batch_size, &decode_params[i], current_surface_ids.data() + i);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            // Sync and release the surfaces of all previous sub-batches and those the failing sub-batch
            // already acquired, which may be in flight on the hardware, so their pool entries are not leaked.
            for (int j = 0; j < batch_end; j++) {
                if (current_surface_ids[j] == VA_INVALID_SURFACE) {
                    continue;
                }
                jpeg_vaapi_decoder_.SyncSurface(current_surface_ids[j]);
                jpeg_vaapi_decoder_.SetSurfaceAsIdle(current_surface_ids[j]);
            }
            FunctionExitLog(g_rocjpeg_logger);
            return rocjpeg_status;
        }
    }

    CHECK_ROCJPEG(FinalizeDecodeBatched(current_surface_ids.data(), jpeg_streams_params.data(), decode_params, destinations, batch_size));

    FunctionExitLog(g_rocjpeg_logger);
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Submits a batch of JPEG decode operations and stores pending state for all images.
 */
RocJpegStatus RocJpegDecoder::DecodeBatchedAsync(RocJpegStreamHandle *jpeg_streams, int batch_size, const RocJpegDecodeParams *decode_params, RocJpegImage *destinations) {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(jpeg_streams) + ", " + ROCJPEG_TOSTR(batch_size) + ", " + RocJpegFmtPtr(decode_params) + ", " + RocJpegFmtPtr(destinations));
    if (jpeg_streams == nullptr || decode_params == nullptr || destinations == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Null pointer");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    if (batch_size <= 0) {
        ErrorLog(g_rocjpeg_logger, "Invalid batch_size: " + ROCJPEG_TOSTR(batch_size));
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int i = 0; i < batch_size; i++) {
            if (pending_decodes_.count(&destinations[i]) > 0) {
                ErrorLog(g_rocjpeg_logger, "An async decode is already pending for destination at index " + ROCJPEG_TOSTR(i));
                FunctionExitLog(g_rocjpeg_logger);
                return ROCJPEG_STATUS_INVALID_PARAMETER;
            }
        }
    }

    std::vector<JpegStreamParameters> jpeg_streams_params(batch_size);
    for (int i = 0; i < batch_size; i++) {
        if (jpeg_streams[i] == nullptr) {
            ErrorLog(g_rocjpeg_logger, "Null stream handle for the image at index " + ROCJPEG_TOSTR(i));
            FunctionExitLog(g_rocjpeg_logger);
            return ROCJPEG_STATUS_INVALID_PARAMETER;
        }
        auto rocjpeg_stream_handle = static_cast<RocJpegStreamParserHandle*>(jpeg_streams[i]);
        const JpegStreamParameters *jpeg_stream_params = rocjpeg_stream_handle->rocjpeg_stream->GetJpegStreamParameters();
        if (ValidateDecodeParams(decode_params[i], *jpeg_stream_params) != ROCJPEG_STATUS_SUCCESS) {
            ErrorLog(g_rocjpeg_logger, "Invalid decode parameters for the image at index " + ROCJPEG_TOSTR(i));
            FunctionExitLog(g_rocjpeg_logger);
            return ROCJPEG_STATUS_INVALID_PARAMETER;
        }
        jpeg_streams_params[i] = *jpeg_stream_params;
    }

    VcnJpegSpec current_vcn_jpeg_spec = jpeg_vaapi_decoder_.GetCurrentVcnJpegSpec();
    // Slots stay VA_INVALID_SURFACE until SubmitDecodeBatched assigns a surface to them.
    std::vector<VASurfaceID> surface_ids(batch_size, VA_INVALID_SURFACE);

    // SubmitDecodeBatched does not touch pending_decodes_ — hold no lock during GPU submission
    // so DecodeBatchedSync can concurrently drain its own states on the sync thread.
    for (int i = 0; i < batch_size; i += current_vcn_jpeg_spec.num_jpeg_cores) {
        int batch_end = std::min(i + static_cast<int>(current_vcn_jpeg_spec.num_jpeg_cores), batch_size);
        int current_batch_size = batch_end - i;

        RocJpegStatus rocjpeg_status = jpeg_vaapi_decoder_.SubmitDecodeBatched(jpeg_streams_params.data() + i, current_batch_size, &decode_params[i], surface_ids.data() + i);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            // Sync and release the surfaces of all previous sub-batches and those the failing sub-batch
            // already acquired, which may be in flight on the hardware, so their pool entries are not leaked.
            for (int j = 0; j < batch_end; j++) {
                if (surface_ids[j] == VA_INVALID_SURFACE) {
                    continue;
                }
                jpeg_vaapi_decoder_.SyncSurface(surface_ids[j]);
                jpeg_vaapi_decoder_.SetSurfaceAsIdle(surface_ids[j]);
            }
            FunctionExitLog(g_rocjpeg_logger);
            return rocjpeg_status;
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int i = 0; i < batch_size; i++) {
            AsyncDecodeState state;
            state.jpeg_stream_params = jpeg_streams_params[i];
            state.decode_params = decode_params[i];
            state.surface_id = surface_ids[i];
            pending_decodes_.emplace(&destinations[i], std::move(state));
        }
    }

    FunctionExitLog(g_rocjpeg_logger);
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Synchronizes all pending asynchronous decodes for a batch and copies/converts the output.
 */
RocJpegStatus RocJpegDecoder::DecodeBatchedSync(RocJpegImage *destinations, int batch_size) {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(destinations) + ", " + ROCJPEG_TOSTR(batch_size));
    if (destinations == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Null pointer");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }

    if (batch_size <= 0) {
        ErrorLog(g_rocjpeg_logger, "Invalid batch_size: " + ROCJPEG_TOSTR(batch_size));
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }

    std::vector<AsyncDecodeState> states(batch_size);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // Check every destination before taking any of them, so an invalid one does not leave the earlier ones
        // removed from pending_decodes_ but never finished, which would leak their surfaces.
        for (int i = 0; i < batch_size; i++) {
            if (pending_decodes_.count(&destinations[i]) == 0) {
                ErrorLog(g_rocjpeg_logger, "No asynchronous decode is pending for destination at index " + ROCJPEG_TOSTR(i));
                FunctionExitLog(g_rocjpeg_logger);
                return ROCJPEG_STATUS_INVALID_PARAMETER;
            }
        }
        for (int i = 0; i < batch_size; i++) {
            auto it = pending_decodes_.find(&destinations[i]);
            states[i] = std::move(it->second);
            pending_decodes_.erase(it);
        }
    }

    // Flatten states into contiguous arrays for FinalizeDecodeBatched.
    std::vector<VASurfaceID> surface_ids(batch_size);
    std::vector<JpegStreamParameters> jpeg_stream_params(batch_size);
    std::vector<RocJpegDecodeParams> decode_params(batch_size);
    for (int i = 0; i < batch_size; i++) {
        surface_ids[i]       = states[i].surface_id;
        jpeg_stream_params[i] = states[i].jpeg_stream_params;
        decode_params[i]     = states[i].decode_params;
    }

    CHECK_ROCJPEG(FinalizeDecodeBatched(surface_ids.data(), jpeg_stream_params.data(), decode_params.data(), destinations, batch_size));

    FunctionExitLog(g_rocjpeg_logger);
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Retrieves the image information from the JPEG stream.
 *
 * This function retrieves the number of components, chroma subsampling, widths, and heights
 * of the image from the given JPEG stream.
 *
 * Only the parsed parameters of the stream handle are read, never decoder state, so no lock is taken and
 * the query does not wait behind a decode on the same handle.
 *
 * @param jpeg_stream_handle The handle to the JPEG stream.
 * @param num_components Pointer to store the number of components in the image.
 * @param subsampling Pointer to store the chroma subsampling of the image.
 * @param widths Array to store the widths of the image components.
 * @param heights Array to store the heights of the image components.
 * @return The status of the operation. Returns ROCJPEG_STATUS_SUCCESS if successful,
 *         or ROCJPEG_STATUS_INVALID_PARAMETER if any of the input parameters are invalid.
 */
RocJpegStatus RocJpegDecoder::GetImageInfo(RocJpegStreamHandle jpeg_stream_handle, uint8_t *num_components, RocJpegChromaSubsampling *subsampling, uint32_t *widths, uint32_t *heights){
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(jpeg_stream_handle) + ", " + RocJpegFmtPtr(num_components) + ", " + RocJpegFmtPtr(subsampling) + ", " + RocJpegFmtPtr(widths) + ", " + RocJpegFmtPtr(heights));
    if (jpeg_stream_handle == nullptr || num_components == nullptr || subsampling == nullptr || widths == nullptr || heights == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Null pointer");
        FunctionExitLog(g_rocjpeg_logger);
        return ROCJPEG_STATUS_INVALID_PARAMETER;
    }
    auto rocjpeg_stream_handle = static_cast<RocJpegStreamParserHandle*>(jpeg_stream_handle);
    const JpegStreamParameters *jpeg_stream_params = rocjpeg_stream_handle->rocjpeg_stream->GetJpegStreamParameters();

    *num_components = jpeg_stream_params->picture_parameter_buffer.num_components;
    widths[0] = jpeg_stream_params->picture_parameter_buffer.picture_width;
    heights[0] = jpeg_stream_params->picture_parameter_buffer.picture_height;
    widths[3] = 0;
    heights[3] = 0;

    // Subsampled chroma dimensions are rounded up, as ITU-T T.81 (A.1.1) defines them: with an odd width or height,
    // the last chroma column or row covers only the last image column or row.
    switch (jpeg_stream_params->chroma_subsampling) {
        case CSS_444:
            *subsampling = ROCJPEG_CSS_444;
            widths[2] = widths[1] = widths[0];
            heights[2] = heights[1] = heights[0];
            break;
        case CSS_440:
            *subsampling = ROCJPEG_CSS_440;
            widths[2] = widths[1] = widths[0];
            heights[2] = heights[1] = (heights[0] + 1) >> 1;
            break;
        case CSS_422:
            *subsampling = ROCJPEG_CSS_422;
            widths[2] = widths[1] = (widths[0] + 1) >> 1;
            heights[2] = heights[1] = heights[0];
            break;
        case CSS_420:
            *subsampling = ROCJPEG_CSS_420;
            widths[2] = widths[1] = (widths[0] + 1) >> 1;
            heights[2] = heights[1] = (heights[0] + 1) >> 1;
            break;
        case CSS_400:
            *subsampling = ROCJPEG_CSS_400;
            widths[3] = widths[2] = widths[1] = 0;
            heights[3] = heights[2] = heights[1] = 0;
            break;
        case CSS_411:
            *subsampling = ROCJPEG_CSS_411;
            widths[2] = widths[1] = (widths[0] + 3) >> 2;
            heights[2] = heights[1] = heights[0];
            break;
        default:
            *subsampling = ROCJPEG_CSS_UNKNOWN;
            break;
    }

    FunctionExitLog(g_rocjpeg_logger);
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Returns the runtime agent of device_id_, which is looked up when first needed, and again on later calls while
 *        allocating on device_id_ fails. Its handle is 0 if the lookup failed.
 *
 * The agent is the one that the runtime reports as the owner of memory allocated on device_id_, so a byte is allocated
 * to find it, in a decode that launches kernels, as their parameter buffers are. The byte is kept, as those buffers
 * are, until the decoder is destroyed, because hipFree waits for every stream of the device. The caller must have made
 * device_id_ current.
 */
hsa_agent_t RocJpegDecoder::GetHsaAgent() {
    if (hsa_agent_.handle == 0 && hsa_agent_probe_ == nullptr) {
        const hipError_t pending_error = hipPeekAtLastError();
        if (hipMalloc(&hsa_agent_probe_, 1) != hipSuccess) {
            // Try again on the next call. Clear the error, which the application did not cause, unless the application
            // had an error that it has not read yet, which the failed call replaced: then an error stays pending.
            hsa_agent_probe_ = nullptr;
            if (pending_error == hipSuccess) {
                (void)hipGetLastError();
            }
        } else {
            hsa_amd_pointer_info_t info = {};
            info.size = sizeof(info);
            if (hsa_amd_pointer_info(hsa_agent_probe_, &info, nullptr, nullptr, nullptr) == HSA_STATUS_SUCCESS &&
                (info.type == HSA_EXT_POINTER_TYPE_HSA || info.type == HSA_EXT_POINTER_TYPE_HSA_VMEM)) {
                hsa_agent_ = info.agentOwner;
            }
        }
        if (hsa_agent_.handle == 0) {
            WarningLog(g_rocjpeg_logger, "Failed to find the runtime agent of device_id " + ROCJPEG_TOSTR(device_id_) + ", so destinations on other devices are not checked");
        }
    }
    return hsa_agent_;
}

/**
 * @brief Checks that device_id_ can write the destination channels recorded for the current group.
 *
 * A kernel on device_id_ that writes memory of another device that is not mapped for device_id_ faults the GPU, which
 * loses the HIP context, or its writes are lost. Memory allocated with hipMalloc is mapped for device_id_ once peer
 * access to its device is enabled. Memory that the runtime maps with its virtual memory functions, as it does by
 * default for memory pools and always for hipMemMap, is mapped for the devices given access with hipMemPoolSetAccess or
 * hipMemSetAccess, possibly read-only, and enabling peer access maps only such memory that exists by then. When the
 * devices are peers, a copy into the memory, or into other memory in the same allocation block, can map it too. As
 * whether it is mapped depends on this history, the runtime is asked which agents can access each channel in memory of
 * another device and, for memory that it maps with its virtual memory functions, whether device_id_ may write it,
 * instead of rejecting all of them. Only device memory that the runtime allocated is checked, at the start of each
 * channel. Other memory, and all memory if the agent of device_id_ cannot be found, is left to the kernels.
 */
RocJpegStatus RocJpegDecoder::CheckKernelDestinations() {
    // With a single device, no destination can be in memory of another device.
    if (kernel_destinations_.empty() || num_devices_ < 2) {
        return ROCJPEG_STATUS_SUCCESS;
    }
    const hsa_agent_t agent = GetHsaAgent();
    if (agent.handle == 0) {
        return ROCJPEG_STATUS_SUCCESS;
    }
    for (const auto &kernel_destination : kernel_destinations_) {
        const RocJpegImage *destination = kernel_destination.first;
        for (int c = 0; c < ROCJPEG_MAX_COMPONENT; c++) {
            const void *channel = destination->channel[c];
            if (!(kernel_destination.second & (1u << c)) || channel == nullptr) {
                continue;
            }
            // The runtime is asked first: unlike a HIP pointer query, a failed query leaves no error for the
            // application to find.
            hsa_amd_pointer_info_t info = {};
            info.size = sizeof(info);
            if (hsa_amd_pointer_info(channel, &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS ||
                (info.type != HSA_EXT_POINTER_TYPE_HSA && info.type != HSA_EXT_POINTER_TYPE_HSA_VMEM) ||
                info.agentOwner.handle == agent.handle) {
                continue;
            }
            // Only memory that another GPU owns is checked.
            hsa_device_type_t owner_type = HSA_DEVICE_TYPE_CPU;
            if (hsa_agent_get_info(info.agentOwner, HSA_AGENT_INFO_DEVICE, &owner_type) != HSA_STATUS_SUCCESS ||
                owner_type != HSA_DEVICE_TYPE_GPU) {
                continue;
            }
            // Without the list of agents that can access the memory, the channel cannot be checked, and a kernel that
            // writes it could fault the GPU, so the decode fails instead. The query above, without the list, succeeded,
            // so a failure here is most likely the runtime failing to allocate the list.
            uint32_t num_agents = 0;
            hsa_agent_t *agents = nullptr;
            const hsa_status_t list_status = hsa_amd_pointer_info(channel, &info, malloc, &num_agents, &agents);
            if (list_status != HSA_STATUS_SUCCESS) {
                free(agents);
                ErrorLog(g_rocjpeg_logger, "Failed to find which devices can access destination channel " + ROCJPEG_TOSTR(c) +
                                           ", hsa_amd_pointer_info returned " + ROCJPEG_TOSTR(static_cast<int>(list_status)));
                return list_status == HSA_STATUS_ERROR_OUT_OF_RESOURCES ? ROCJPEG_STATUS_OUTOF_MEMORY : ROCJPEG_STATUS_RUNTIME_ERROR;
            }
            // A successful query that lists no agents means that no agent can access the memory.
            bool writable = std::any_of(agents, agents + num_agents, [agent](const hsa_agent_t &accessible_agent) {
                return accessible_agent.handle == agent.handle;
            });
            free(agents);
            // Memory that the runtime maps with its virtual memory functions can be mapped read-only for device_id_.
            hsa_access_permission_t permissions = HSA_ACCESS_PERMISSION_RW;
            if (writable && info.type == HSA_EXT_POINTER_TYPE_HSA_VMEM &&
                hsa_amd_vmem_get_access(const_cast<void *>(channel), &permissions, agent) == HSA_STATUS_SUCCESS &&
                (permissions & HSA_ACCESS_PERMISSION_WO) == 0) {
                writable = false;
            }
            if (writable) {
                continue;
            }
            // Name the device for the log, unless the application has a HIP error that it has not read yet, which a HIP
            // call that fails here would replace. Clear an error that such a call sets, which the application did not
            // cause.
            int owner_device = -1;
            int can_access_peer = 0;
            if (hipPeekAtLastError() == hipSuccess) {
                hipPointerAttribute_t attributes = {};
                bool hip_failed = hipPointerGetAttributes(&attributes, channel) != hipSuccess;
                if (!hip_failed && attributes.type == hipMemoryTypeDevice) {
                    owner_device = attributes.device;
                    hip_failed = hipDeviceCanAccessPeer(&can_access_peer, device_id_, owner_device) != hipSuccess;
                }
                if (hip_failed) {
                    can_access_peer = 0;
                    (void)hipGetLastError();
                }
            }
            const std::string handle_device = "device " + ROCJPEG_TOSTR(device_id_);
            std::string message = "Destination channel " + ROCJPEG_TOSTR(c) + " is in memory of " +
                                  (owner_device >= 0 ? "device " + ROCJPEG_TOSTR(owner_device) : std::string("another device")) +
                                  ", which " + handle_device + " of this decoder cannot write. ";
            if (!can_access_peer) {
                message += "Allocate the destination on " + handle_device;
            } else if (info.type == HSA_EXT_POINTER_TYPE_HSA_VMEM) {
                message += "Give " + handle_device + " read-write access to it with hipMemPoolSetAccess() if it is from a " +
                           "memory pool, or with hipMemSetAccess() if it is mapped with hipMemMap(), or allocate the " +
                           "destination on " + handle_device;
            } else {
                message += "Call hipDeviceEnablePeerAccess(" + ROCJPEG_TOSTR(owner_device) + ", 0) with " + handle_device +
                           " current, or allocate the destination on " + handle_device;
            }
            ErrorLog(g_rocjpeg_logger, message);
            return ROCJPEG_STATUS_INVALID_PARAMETER;
        }
    }
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Copies a channel from the `hip_interop_dev_mem` to the `destination` image.
 *
 * This function copies the channel specified by `channel_index` from the `hip_interop_dev_mem` to the `destination` image.
 * The `channel_height` parameter specifies the height of the channel. A YUY2 crop with an odd left edge cannot be
 * copied as is, so its params are added to a batched repack kernel that LaunchBatchedParams issues.
 *
 * @param hip_interop_dev_mem The `HipInteropDeviceMem` object containing the source channel data.
 * @param channel_width The width of the channel to be copied.
 * @param channel_height The height of the channel to be copied.
 * @param channel_index The index of the channel to be copied.
 * @param destination The `RocJpegImage` object representing the destination image.
 * @return The status of the operation. Returns `ROCJPEG_STATUS_SUCCESS` if the channel was copied successfully.
 */
RocJpegStatus RocJpegDecoder::CopyChannel(HipInteropDeviceMem& hip_interop_dev_mem, uint16_t channel_width, uint16_t channel_height, uint8_t channel_index, RocJpegImage *destination, const RocJpegDecodeParams *decode_params, bool is_roi_valid) {
    if (hip_interop_dev_mem.pitch[channel_index] != 0 && destination->pitch[channel_index] != 0 && destination->channel[channel_index] != nullptr) {
        uint32_t roi_offset = 0;
        if (is_roi_valid) {
            int16_t top = decode_params->crop_rectangle.top;
            int16_t left = decode_params->crop_rectangle.left;
            // adjustments need to be made for these 3 pixel formats
            switch (hip_interop_dev_mem.surface_format) {
                case VA_FOURCC_NV12:
                    if (channel_index == 1) {
                        // Each U,V pair of the interleaved UV plane covers two columns, so start at the pair holding
                        // column `left`: an odd byte offset would start on a V byte and swap U and V.
                        top >>= 1;
                        left &= ~1;
                    }
                    break;
                case VA_FOURCC_422V:
                    top = (channel_index == 1 || channel_index == 2) ? top >> 1 : top;
                    break;
                case VA_FOURCC_YUY2:
                    if (left & 1) {
                        // An odd left edge is the second pixel of a YUYV macropixel. Copying from there would pair
                        // each luma sample with the wrong chroma, so a kernel repacks the macropixels instead.
                        AddKernelDestination(destination, 1u << channel_index);
                        YUYVOddLeftBatchParams bp;
                        bp.dst_width                 = channel_width;
                        bp.dst_height                = channel_height;
                        bp.dst_image                 = destination->channel[channel_index];
                        bp.dst_image_stride_in_bytes = destination->pitch[channel_index];
                        bp.src_image                 = hip_interop_dev_mem.hip_mapped_device_mem + hip_interop_dev_mem.offset[channel_index] +
                                                       top * hip_interop_dev_mem.pitch[channel_index] + (left & ~1) * 2;
                        bp.src_image_stride_in_bytes = hip_interop_dev_mem.pitch[channel_index];
                        b_yuyv_odd_left_.Add(bp, (channel_width + 7) >> 3, channel_height);
                        return ROCJPEG_STATUS_SUCCESS;
                    }
                    left *= 2;
                    break;
            }
            roi_offset = top * hip_interop_dev_mem.pitch[channel_index] + left;
        }

        uint32_t channel_widths[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t roi_width = decode_params->crop_rectangle.right - decode_params->crop_rectangle.left;
        bool is_roi_width_valid = roi_width > 0 && roi_width <= channel_width;
        switch (decode_params->output_format) {
            case ROCJPEG_OUTPUT_NATIVE:
                switch (hip_interop_dev_mem.surface_format) {
                    case VA_FOURCC_444P:
                        channel_widths[2] = channel_widths[1] = channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        break;
                    case VA_FOURCC_422V:
                        channel_widths[2] = channel_widths[1] = channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        break;
                    case VA_FOURCC_YUY2:
                        channel_widths[0] = (is_roi_width_valid ? roi_width : channel_width) * 2;
                        break;
                    case VA_FOURCC_NV12:
                        channel_widths[1] = channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        break;
                    case VA_FOURCC_Y800:
                        channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        break;
                    default:
                        ErrorLog(g_rocjpeg_logger, "Unknown output format!");
                        return ROCJPEG_STATUS_INVALID_PARAMETER;
                    }
                break;
            case ROCJPEG_OUTPUT_YUV_PLANAR:
                switch (hip_interop_dev_mem.surface_format) {
                    case VA_FOURCC_444P:
                        channel_widths[2] = channel_widths[1] = channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        break;
                    case VA_FOURCC_422V:
                        channel_widths[2] = channel_widths[1] = channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        break;
                    case VA_FOURCC_YUY2:
                        channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        channel_widths[2] = channel_widths[1] = channel_widths[0] >> 1;
                        break;
                    case VA_FOURCC_NV12:
                        channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        channel_widths[2] = channel_widths[1] = channel_widths[0] >> 1;
                        break;
                    case VA_FOURCC_Y800:
                        channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                        break;
                    default:
                        ErrorLog(g_rocjpeg_logger, "Unknown output format!");
                        return ROCJPEG_STATUS_INVALID_PARAMETER;
                    }
                break;
            case ROCJPEG_OUTPUT_Y:
                channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                break;
            case ROCJPEG_OUTPUT_RGB:
                channel_widths[0] = (is_roi_width_valid ? roi_width : channel_width) * 3;
                break;
            case ROCJPEG_OUTPUT_RGB_PLANAR:
                channel_widths[2] = channel_widths[1] = channel_widths[0] = is_roi_width_valid ? roi_width : channel_width;
                break;
            default:
                ErrorLog(g_rocjpeg_logger, "Unknown output format!");
                return ROCJPEG_STATUS_INVALID_PARAMETER;
        }

        if (destination->pitch[channel_index] == hip_interop_dev_mem.pitch[channel_index]) {
            // Compute pitch*height in 64-bit; hipMemcpyDtoDAsync takes size_t.
            size_t channel_size = static_cast<size_t>(destination->pitch[channel_index]) * static_cast<size_t>(channel_height);
            CHECK_HIP(hipMemcpyDtoDAsync(destination->channel[channel_index], hip_interop_dev_mem.hip_mapped_device_mem + hip_interop_dev_mem.offset[channel_index] + roi_offset, channel_size, hip_stream_));
        } else {
            CHECK_HIP(hipMemcpy2DAsync(destination->channel[channel_index], destination->pitch[channel_index], hip_interop_dev_mem.hip_mapped_device_mem + hip_interop_dev_mem.offset[channel_index] + roi_offset, hip_interop_dev_mem.pitch[channel_index],
            channel_widths[channel_index], channel_height, hipMemcpyDeviceToDevice, hip_stream_));
        }
    }
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Calculates the chroma height based on the surface format and picture height.
 *
 * This function takes the surface format, picture height, and a reference to the chroma height.
 * It calculates the chroma height based on the surface format and assigns the result to the chroma_height parameter.
 *
 * For the vertically subsampled formats (NV12 and 422V) the height is rounded down, picture_height >> 1, which is the
 * chroma height documented for ROCJPEG_OUTPUT_NATIVE: with an odd height, the last chroma row is left out, so that
 * native chroma buffers sized by that formula are not overrun. The planar YUV output rounds it up instead.
 *
 * @param surface_format The surface format of the image.
 * @param picture_height The height of the picture.
 * @param chroma_height  A reference to the variable where the calculated chroma height will be stored.
 *
 * @return The status of the operation. Returns ROCJPEG_STATUS_SUCCESS if successful, or ROCJPEG_STATUS_JPEG_NOT_SUPPORTED if the surface format is not supported.
 */
RocJpegStatus RocJpegDecoder::GetChromaHeight(uint32_t surface_format, uint16_t picture_height, uint16_t &chroma_height) {
    switch (surface_format) {
        case VA_FOURCC_NV12: /*NV12: two-plane 8-bit YUV 4:2:0*/
            chroma_height = picture_height >> 1;
            break;
        case VA_FOURCC_444P: /*444P: three-plane 8-bit YUV 4:4:4*/
            chroma_height = picture_height;
            break;
        case VA_FOURCC_Y800: /*Y800: one-plane 8-bit greyscale YUV 4:0:0*/
            chroma_height = 0;
            break;
        case VA_FOURCC_YUY2: /*YUYV: one-plane packed 8-bit YUV 4:2:2. Four bytes per pair of pixels: Y, U, Y, V*/
            chroma_height = picture_height;
            break;
        case VA_FOURCC_422V: /*422V: three-plane 8-bit YUV 4:4:0*/
            chroma_height = picture_height >> 1;
            break;
        default:
            return ROCJPEG_STATUS_JPEG_NOT_SUPPORTED;
    }
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Clears every batched-param scratch buffer at the start of a group.
 */
void RocJpegDecoder::ResetBatchedParams() {
    kernel_destinations_.clear();
    b_rgba_rgb_.Reset();
    b_yuyv_yuvp_.Reset();
    b_nv12_uvp_.Reset();
    b_yuyv_y_.Reset();
    b_yuv_rgb_.Reset();
    b_yuv_rgbp_.Reset();
    b_yuyv_yuvp_odd_left_.Reset();
    b_yuyv_odd_left_.Reset();
    b_yuv_rgb_odd_crop_.Reset();
    b_yuv_rgbp_odd_crop_.Reset();
}

/**
 * @brief Uploads and launches one batched kernel per non-empty scratch buffer.
 */
RocJpegStatus RocJpegDecoder::LaunchBatchedParams() {
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_rgba_rgb_,     ColorConvertRGBAToRGBBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_yuyv_yuvp_,    ConvertPackedYUYVToPlanarYUVBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_nv12_uvp_,     ConvertInterleavedUVToPlanarUVBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_yuyv_y_,       ExtractYFromPackedYUYVBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_yuv_rgb_,   ColorConvertYUVToRGBBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_yuv_rgbp_,  ColorConvertYUVToRGBPlanarBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_yuyv_yuvp_odd_left_, ConvertPackedYUYVToPlanarYUVOddLeftBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_yuyv_odd_left_,      CopyYUYVOddLeftBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_yuv_rgb_odd_crop_,   ColorConvertYUVToRGBOddCropBatched));
    CHECK_ROCJPEG(LaunchBatchedBuffer(b_yuv_rgbp_odd_crop_,  ColorConvertYUVToRGBPlanarOddCropBatched));
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Appends this image's packed-RGB conversion params to the appropriate
 *        kernel buffer; the launch happens once per group in LaunchBatchedParams.
 */
RocJpegStatus RocJpegDecoder::AccumulateColorConvertToRGB(HipInteropDeviceMem& mem, uint32_t picture_width, uint32_t picture_height, RocJpegImage *destination, const RocJpegDecodeParams *decode_params, bool is_roi_valid) {
    // roi_offset is the generic ROI byte offset, computed against the luma pitch. It is applied to the
    // Y component of every supported YUV surface format, and also to the U/V planes of the formats whose
    // chroma is neither vertically nor horizontally subsampled (e.g. YUV444 / VA_FOURCC_444P).
    // roi_uv_offset is the chroma-specific ROI byte offset, computed against the chroma pitch with the
    // row index halved. It is applied only to the U/V data of the vertically-subsampled formats:
    // YUV440 (VA_FOURCC_422V surface) and YUV420 (VA_FOURCC_NV12 surface).
    // A crop edge inside a subsampled chroma sample (an odd left edge for NV12 and YUY2, an odd top edge for NV12 and
    // YUV440) sets src_x_phase / src_y_phase. The offsets then address the U,V pair (NV12), macropixel (YUY2) or chroma
    // row holding the first pixel, and the odd-crop kernels take each pixel's chroma from the sample covering it.
    uint32_t roi_offset = 0;
    uint32_t roi_uv_offset = 0;
    uint16_t src_x_phase = 0;
    uint16_t src_y_phase = 0;
    int16_t top = decode_params->crop_rectangle.top;
    int16_t left = decode_params->crop_rectangle.left;
    if (is_roi_valid) {
        if (mem.surface_format == VA_FOURCC_NV12) {
            roi_uv_offset = (top >> 1) * mem.pitch[1] + (left & ~1);
            src_x_phase = left & 1;
            src_y_phase = top & 1;
        } else if (mem.surface_format == VA_FOURCC_422V) {
            roi_uv_offset = (top >> 1) * mem.pitch[1] + left;
            src_y_phase = top & 1;
        } else if (mem.surface_format == VA_FOURCC_YUY2) {
            src_x_phase = left & 1;
            left = (left & ~1) * 2;
        }
        roi_offset = top * mem.pitch[0] + left;
    }
    // Each thread of the unified kernel converts an 8-pixel-wide by 2-row block.
    uint32_t dst_width_in_8px_blocks   = (picture_width  + 7) / 8;
    uint32_t dst_height_in_2row_blocks = (picture_height + 1) / 2;
    // The five YUV surface formats share one unified batched kernel; only the
    // per-image source layout (format tag + which src pointers are set) differs.
    if (mem.surface_format == VA_FOURCC_444P || mem.surface_format == VA_FOURCC_422V ||
        mem.surface_format == VA_FOURCC_YUY2 || mem.surface_format == VA_FOURCC_NV12 ||
        mem.surface_format == VA_FOURCC_Y800) {
        AddKernelDestination(destination, 0x1);
        YUVToRGBBatchParams bp{};
        bp.dst_image                            = destination->channel[0];
        bp.dst_image_stride_in_bytes            = destination->pitch[0];
        bp.dst_image_row_pair_stride_in_bytes   = destination->pitch[0] * 2;
        bp.src_y_image                          = mem.hip_mapped_device_mem + roi_offset;
        bp.src_y_image_stride_in_bytes          = mem.pitch[0];
        bp.src_y_image_row_pair_stride_in_bytes = mem.pitch[0] * 2;
        bp.dst_width_in_8px_blocks              = dst_width_in_8px_blocks;
        bp.dst_height_in_2row_blocks            = dst_height_in_2row_blocks;
        bp.dst_width                            = picture_width;
        bp.dst_height                           = picture_height;
        bp.src_x_phase                          = src_x_phase;
        bp.src_y_phase                          = src_y_phase;
        switch (mem.surface_format) {
            case VA_FOURCC_444P:
                bp.layout      = YUV_LAYOUT_YUV444;
                bp.src_u_image = mem.hip_mapped_device_mem + mem.offset[1] + roi_offset;
                bp.src_v_image = mem.hip_mapped_device_mem + mem.offset[2] + roi_offset;
                break;
            case VA_FOURCC_422V:
                bp.layout      = YUV_LAYOUT_YUV440;
                bp.src_u_image = mem.hip_mapped_device_mem + mem.offset[1] + roi_uv_offset;
                bp.src_v_image = mem.hip_mapped_device_mem + mem.offset[2] + roi_uv_offset;
                break;
            case VA_FOURCC_YUY2:
                bp.layout = YUV_LAYOUT_YUYV;
                break;
            case VA_FOURCC_NV12:
                bp.layout                           = YUV_LAYOUT_NV12;
                bp.src_chroma_image                 = mem.hip_mapped_device_mem + mem.offset[1] + roi_uv_offset;
                bp.src_chroma_image_stride_in_bytes = mem.pitch[1];
                break;
            case VA_FOURCC_Y800:
                bp.layout = YUV_LAYOUT_YUV400;
                break;
        }
        if (src_x_phase || src_y_phase) {
            b_yuv_rgb_odd_crop_.Add(bp, dst_width_in_8px_blocks, dst_height_in_2row_blocks);
        } else {
            b_yuv_rgb_.Add(bp, dst_width_in_8px_blocks, dst_height_in_2row_blocks);
        }
        return ROCJPEG_STATUS_SUCCESS;
    }
    switch (mem.surface_format) {
        case VA_FOURCC_RGBA: {
            AddKernelDestination(destination, 0x1);
            RGBAToRGBBatchParams bp;
            bp.dst_width                 = picture_width;
            bp.dst_height                = picture_height;
            bp.dst_image                 = destination->channel[0];
            bp.dst_image_stride_in_bytes = destination->pitch[0];
            bp.src_image                 = mem.hip_mapped_device_mem + roi_offset;
            bp.src_image_stride_in_bytes = mem.pitch[0];
            b_rgba_rgb_.Add(bp, (picture_width + 7) >> 3, picture_height);
            break;
        }
        default:
            ErrorLog(g_rocjpeg_logger, "Surface format is not supported!");
            return ROCJPEG_STATUS_JPEG_NOT_SUPPORTED;
    }
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Appends this image's planar-RGB conversion params. RGBP (already-planar RGB)
 *        stays a per-image memcpy; all convertible formats accumulate kernel params.
 */
RocJpegStatus RocJpegDecoder::AccumulateColorConvertToRGBPlanar(HipInteropDeviceMem& mem, uint32_t picture_width, uint32_t picture_height, RocJpegImage *destination, const RocJpegDecodeParams *decode_params, bool is_roi_valid) {
    // roi_offset is the generic ROI byte offset, computed against the luma pitch. It is applied to the
    // Y component of every supported YUV surface format, and also to the U/V planes of the formats whose
    // chroma is neither vertically nor horizontally subsampled (e.g. YUV444 / VA_FOURCC_444P).
    // roi_uv_offset is the chroma-specific ROI byte offset, computed against the chroma pitch with the
    // row index halved. It is applied only to the U/V data of the vertically-subsampled formats:
    // YUV440 (VA_FOURCC_422V surface) and YUV420 (VA_FOURCC_NV12 surface).
    // A crop edge inside a subsampled chroma sample (an odd left edge for NV12 and YUY2, an odd top edge for NV12 and
    // YUV440) sets src_x_phase / src_y_phase. The offsets then address the U,V pair (NV12), macropixel (YUY2) or chroma
    // row holding the first pixel, and the odd-crop kernels take each pixel's chroma from the sample covering it.
    uint32_t roi_offset = 0;
    uint32_t roi_uv_offset = 0;
    uint16_t src_x_phase = 0;
    uint16_t src_y_phase = 0;
    int16_t top = decode_params->crop_rectangle.top;
    int16_t left = decode_params->crop_rectangle.left;
    if (is_roi_valid) {
        if (mem.surface_format == VA_FOURCC_NV12) {
            roi_uv_offset = (top >> 1) * mem.pitch[1] + (left & ~1);
            src_x_phase = left & 1;
            src_y_phase = top & 1;
        } else if (mem.surface_format == VA_FOURCC_422V) {
            roi_uv_offset = (top >> 1) * mem.pitch[1] + left;
            src_y_phase = top & 1;
        } else if (mem.surface_format == VA_FOURCC_YUY2) {
            src_x_phase = left & 1;
            left = (left & ~1) * 2;
        }
        roi_offset = top * mem.pitch[0] + left;
    }
    // Each thread of the unified kernel converts an 8-pixel-wide by 2-row block.
    uint32_t dst_width_in_8px_blocks   = (picture_width  + 7) / 8;
    uint32_t dst_height_in_2row_blocks = (picture_height + 1) / 2;
    // Same five YUV formats share one unified batched planar kernel.
    if (mem.surface_format == VA_FOURCC_444P || mem.surface_format == VA_FOURCC_422V ||
        mem.surface_format == VA_FOURCC_YUY2 || mem.surface_format == VA_FOURCC_NV12 ||
        mem.surface_format == VA_FOURCC_Y800) {
        AddKernelDestination(destination, 0x7);
        YUVToRGBPlanarBatchParams bp{};
        bp.dst_image_r                          = destination->channel[0];
        bp.dst_image_g                          = destination->channel[1];
        bp.dst_image_b                          = destination->channel[2];
        bp.dst_image_stride_in_bytes            = destination->pitch[0];
        bp.dst_image_row_pair_stride_in_bytes   = destination->pitch[0] * 2;
        bp.src_y_image                          = mem.hip_mapped_device_mem + roi_offset;
        bp.src_y_image_stride_in_bytes          = mem.pitch[0];
        bp.src_y_image_row_pair_stride_in_bytes = mem.pitch[0] * 2;
        bp.dst_width_in_8px_blocks              = dst_width_in_8px_blocks;
        bp.dst_height_in_2row_blocks            = dst_height_in_2row_blocks;
        bp.dst_width                            = picture_width;
        bp.dst_height                           = picture_height;
        bp.src_x_phase                          = src_x_phase;
        bp.src_y_phase                          = src_y_phase;
        switch (mem.surface_format) {
            case VA_FOURCC_444P:
                bp.layout      = YUV_LAYOUT_YUV444;
                bp.src_u_image = mem.hip_mapped_device_mem + mem.offset[1] + roi_offset;
                bp.src_v_image = mem.hip_mapped_device_mem + mem.offset[2] + roi_offset;
                break;
            case VA_FOURCC_422V:
                bp.layout      = YUV_LAYOUT_YUV440;
                bp.src_u_image = mem.hip_mapped_device_mem + mem.offset[1] + roi_uv_offset;
                bp.src_v_image = mem.hip_mapped_device_mem + mem.offset[2] + roi_uv_offset;
                break;
            case VA_FOURCC_YUY2:
                bp.layout = YUV_LAYOUT_YUYV;
                break;
            case VA_FOURCC_NV12:
                bp.layout                           = YUV_LAYOUT_NV12;
                bp.src_chroma_image                 = mem.hip_mapped_device_mem + mem.offset[1] + roi_uv_offset;
                bp.src_chroma_image_stride_in_bytes = mem.pitch[1];
                break;
            case VA_FOURCC_Y800:
                bp.layout = YUV_LAYOUT_YUV400;
                break;
        }
        if (src_x_phase || src_y_phase) {
            b_yuv_rgbp_odd_crop_.Add(bp, dst_width_in_8px_blocks, dst_height_in_2row_blocks);
        } else {
            b_yuv_rgbp_.Add(bp, dst_width_in_8px_blocks, dst_height_in_2row_blocks);
        }
        return ROCJPEG_STATUS_SUCCESS;
    }
    switch (mem.surface_format) {
        case VA_FOURCC_RGBP:
            // Already-planar RGB: three plane copies, no kernel.
            for (uint8_t channel_index = 0; channel_index < 3; channel_index++) {
                CHECK_ROCJPEG(CopyChannel(mem, picture_width, picture_height, channel_index, destination, decode_params, is_roi_valid));
            }
            break;
        default:
            ErrorLog(g_rocjpeg_logger, "Surface format is not supported!");
            return ROCJPEG_STATUS_JPEG_NOT_SUPPORTED;
    }
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Produces the planar YUV output. The luma/chroma plane copies stay
 *        per-image memcpys; the YUY2→planar and NV12 interleaved-UV conversions
 *        accumulate kernel params.
 */
RocJpegStatus RocJpegDecoder::AccumulatePlanarYUVOutputFormat(HipInteropDeviceMem& mem, uint32_t picture_width, uint32_t picture_height, uint16_t chroma_height, RocJpegImage *destination, const RocJpegDecodeParams *decode_params, bool is_roi_valid) {
    // Only one ROI offset is needed here, and which plane it addresses depends on the surface format:
    // for YUV420 (VA_FOURCC_NV12) it is the chroma offset into the interleaved UV plane (row index halved,
    // chroma pitch) since the luma plane is handled by CopyChannel; for YUY2 it is the offset into the
    // packed plane (each YUYV pixel occupies 2 bytes).
    // Both offsets start at the U,V pair (NV12) or macropixel (YUY2) holding column `left`, so that an odd left edge
    // takes its chroma from the sample covering it. The YUY2 luma must still start at column `left`, so an odd left
    // edge uses the odd-left kernel, which skips the first pixel of the macropixel.
    uint32_t roi_offset = 0;
    bool odd_left = false;
    if (is_roi_valid) {
        int16_t top = decode_params->crop_rectangle.top;
        int16_t left = decode_params->crop_rectangle.left;
        if (mem.surface_format == VA_FOURCC_NV12) {
            roi_offset = (top >> 1) * mem.pitch[1] + (left & ~1);
        } else if (mem.surface_format == VA_FOURCC_YUY2) {
            roi_offset = top * mem.pitch[0] + (left & ~1) * 2;
            odd_left = left & 1;
        }
    }
    // The chroma planes of the horizontally subsampled formats (YUY2 and NV12) are (picture_width + 1) >> 1 wide: with
    // an odd width, the last chroma column is the one only the last picture column uses. That column is written only
    // if both destination chroma pitches have room for it, so that a destination sized with the chroma width rounded
    // down is not overrun.
    uint32_t chroma_width = (picture_width + 1) >> 1;
    if (chroma_width > std::min(destination->pitch[1], destination->pitch[2])) {
        chroma_width = picture_width >> 1;
    }
    if (mem.surface_format == VA_FOURCC_YUY2) {
        AddKernelDestination(destination, 0x7);
        PackedYUYVToPlanarYUVBatchParams bp;
        bp.dst_height                  = picture_height;
        bp.destination_y               = destination->channel[0];
        bp.destination_u               = destination->channel[1];
        bp.destination_v               = destination->channel[2];
        bp.dst_luma_stride_in_bytes    = destination->pitch[0];
        bp.dst_u_stride_in_bytes       = destination->pitch[1];
        bp.dst_v_stride_in_bytes       = destination->pitch[2];
        bp.src_image                   = mem.hip_mapped_device_mem + roi_offset;
        bp.src_image_stride_in_bytes   = mem.pitch[0];
        bp.dst_width_in_8px_blocks     = (picture_width + 7) / 8;
        bp.dst_width                   = picture_width;
        bp.dst_chroma_width            = chroma_width;
        if (odd_left) {
            b_yuyv_yuvp_odd_left_.Add(bp, (picture_width + 7) >> 3, picture_height);
        } else {
            b_yuyv_yuvp_.Add(bp, (picture_width + 7) >> 3, picture_height);
        }
    } else {
        // Copy Luma
        CHECK_ROCJPEG(CopyChannel(mem, picture_width, picture_height, 0, destination, decode_params, is_roi_valid));
        if (mem.surface_format == VA_FOURCC_NV12) {
            AddKernelDestination(destination, 0x6);
            uint32_t uv_width  = chroma_width;
            uint32_t uv_height = chroma_height;
            InterleavedUVToPlanarUVBatchParams bp;
            bp.dst_width                 = uv_width;
            bp.dst_height                = uv_height;
            bp.dst_image1                = destination->channel[1];
            bp.dst_image2                = destination->channel[2];
            bp.dst_image1_stride_in_bytes = destination->pitch[1];
            bp.dst_image2_stride_in_bytes = destination->pitch[2];
            bp.src_image                 = mem.hip_mapped_device_mem + mem.offset[1] + roi_offset;
            bp.src_image_stride_in_bytes = mem.pitch[1];
            b_nv12_uvp_.Add(bp, (uv_width + 7) >> 3, uv_height);
        } else if (mem.surface_format == VA_FOURCC_444P ||
                   mem.surface_format == VA_FOURCC_422V) {
            CHECK_ROCJPEG(CopyChannel(mem, picture_width, chroma_height, 1, destination, decode_params, is_roi_valid));
            CHECK_ROCJPEG(CopyChannel(mem, picture_width, chroma_height, 2, destination, decode_params, is_roi_valid));
        }
    }
    return ROCJPEG_STATUS_SUCCESS;
}

/**
 * @brief Produces the Y-only output. YUY2 accumulates the Y-extract kernel;
 *        other formats copy the luma plane per image.
 */
RocJpegStatus RocJpegDecoder::AccumulateYOutputFormat(HipInteropDeviceMem& mem, uint32_t picture_width, uint32_t picture_height, RocJpegImage *destination, const RocJpegDecodeParams *decode_params, bool is_roi_valid) {
    // Only the Y component is produced here, so a single ROI offset into the source luma data suffices.
    // It is used for YUY2 only (left doubled, because each YUYV pixel occupies 2 bytes); every other
    // format takes the CopyChannel path, which computes its own offset.
    uint32_t roi_offset = 0;
    if (mem.surface_format == VA_FOURCC_YUY2) {
        if (is_roi_valid) {
            int16_t top = decode_params->crop_rectangle.top;
            int16_t left = decode_params->crop_rectangle.left * 2;
            roi_offset = top * mem.pitch[0] + left;
        }
        AddKernelDestination(destination, 0x1);
        YFromPackedYUYVBatchParams bp;
        bp.dst_height                = picture_height;
        bp.destination_y             = destination->channel[0];
        bp.dst_luma_stride_in_bytes  = destination->pitch[0];
        bp.src_image                 = mem.hip_mapped_device_mem + roi_offset;
        bp.src_image_stride_in_bytes = mem.pitch[0];
        bp.dst_width_in_8px_blocks   = (picture_width + 7) / 8;
        bp.dst_width                 = picture_width;
        b_yuyv_y_.Add(bp, (picture_width + 7) >> 3, picture_height);
    } else {
        // Copy Luma
        CHECK_ROCJPEG(CopyChannel(mem, picture_width, picture_height, 0, destination, decode_params, is_roi_valid));
    }
    return ROCJPEG_STATUS_SUCCESS;
}
