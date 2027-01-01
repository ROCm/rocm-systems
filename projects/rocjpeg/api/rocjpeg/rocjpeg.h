/* Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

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

#ifndef ROC_JPEG_H
#define ROC_JPEG_H

#define ROCJPEGAPI

#pragma once
#include "hip/hip_runtime.h"

/**
 * @file rocjpeg.h
 * @brief The AMD rocJPEG Library.
 * @defgroup group_amd_rocjpeg rocJPEG: AMD ROCm JPEG Decode API
 * @brief rocJPEG API is a toolkit to decode JPEG images using a hardware-accelerated JPEG decoder on AMD’s GPUs.
*/

#if defined(__cplusplus)
extern "C" {
#endif // __cplusplus
/**
 * @def
 * @ingroup group_amd_rocjpeg
 * Maximum number of channels rocJPEG supports
*/
#define ROCJPEG_MAX_COMPONENT 4

/**
 * @ingroup group_amd_rocjpeg
 * @brief Enumeration representing the status codes for the rocJPEG library.
 */
typedef enum {
    ROCJPEG_STATUS_SUCCESS = 0, /**< The operation completed successfully. */
    ROCJPEG_STATUS_NOT_INITIALIZED = -1, /**< The rocJPEG library is not initialized. */
    ROCJPEG_STATUS_INVALID_PARAMETER = -2, /**< An invalid parameter was passed to a function. */
    ROCJPEG_STATUS_BAD_JPEG = -3, /**< The input JPEG data is corrupted or invalid. */
    ROCJPEG_STATUS_JPEG_NOT_SUPPORTED = -4, /**< The JPEG format is not supported. */
    ROCJPEG_STATUS_OUTOF_MEMORY = -5, /**< Out of memory error. */
    ROCJPEG_STATUS_EXECUTION_FAILED = -6, /**< The execution of a function failed. */
    ROCJPEG_STATUS_ARCH_MISMATCH = -7, /**< The architecture is not supported. */
    ROCJPEG_STATUS_INTERNAL_ERROR = -8, /**< Internal error occurred. */
    ROCJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED = -9, /**< The requested implementation is not supported. */
    ROCJPEG_STATUS_HW_JPEG_DECODER_NOT_SUPPORTED = -10, /**< Hardware JPEG decoder is not supported. */
    ROCJPEG_STATUS_RUNTIME_ERROR = -11, /**< Runtime error occurred. */
    ROCJPEG_STATUS_NOT_IMPLEMENTED = -12, /**< The requested feature is not implemented. */
    ROCJPEG_STATUS_MAX_VALUE = -13, /**< Maximum status code value. */
} RocJpegStatus;

/**
 * @ingroup group_amd_rocjpeg
 * @brief Enum representing the chroma subsampling options for JPEG encoding/decoding.
 *
 * The `RocJpegChromaSubsampling` enum defines the available chroma subsampling options for JPEG encoding/decoding.
 * Chroma subsampling refers to the reduction of color information in an image to reduce file size.
 *
 * The possible values are:
 * - `ROCJPEG_CSS_444`: Full chroma resolution (4:4:4).
 * - `ROCJPEG_CSS_440`: Chroma resolution reduced by half vertically (4:4:0).
 * - `ROCJPEG_CSS_422`: Chroma resolution reduced by half horizontally (4:2:2).
 * - `ROCJPEG_CSS_420`: Chroma resolution reduced by half both horizontally and vertically (4:2:0).
 * - `ROCJPEG_CSS_411`: Chroma resolution reduced by a quarter horizontally (4:1:1).
 * - `ROCJPEG_CSS_400`: No chroma information (4:0:0).
 * - `ROCJPEG_CSS_UNKNOWN`: Unknown chroma subsampling.
 */
typedef enum {
    ROCJPEG_CSS_444 = 0,
    ROCJPEG_CSS_440 = 1,
    ROCJPEG_CSS_422 = 2,
    ROCJPEG_CSS_420 = 3,
    ROCJPEG_CSS_411 = 4,
    ROCJPEG_CSS_400 = 5,
    ROCJPEG_CSS_UNKNOWN = -1
} RocJpegChromaSubsampling;

/**
 * @struct RocJpegImage
 * @ingroup group_amd_rocjpeg
 * @brief Structure representing a JPEG image.
 *
 * This structure holds the information about a JPEG image, including the pointers to the image channels
 * and the pitch (stride) of each channel.
 */
typedef struct {
    uint8_t* channel[ROCJPEG_MAX_COMPONENT]; /**< Pointers to the image channels. */
    uint32_t pitch[ROCJPEG_MAX_COMPONENT]; /**< Pitch (stride) of each channel. */
} RocJpegImage;

/**
 * @ingroup group_amd_rocjpeg
 * @brief Enum representing the output format options for the RocJpegImage.
 *
 * The `RocJpegOutputFormat` enum specifies the different output formats that can be used when decoding a JPEG image using the VCN JPEG decoder.
 *
 * The available output formats are:
 * - `ROCJPEG_OUTPUT_NATIVE`: Returns the native unchanged decoded YUV image from the VCN JPEG decoder. The channel arrangement depends on the chroma subsampling format.
 * - `ROCJPEG_OUTPUT_YUV_PLANAR`: Extracts the Y, U, and V channels from the decoded YUV image and writes them into separate channels of the RocJpegImage.
 * - `ROCJPEG_OUTPUT_Y`: Returns only the luma component (Y) and writes it to the first channel of the RocJpegImage.
 * - `ROCJPEG_OUTPUT_RGB`: Converts the decoded image to interleaved RGB format using the VCN JPEG decoder or HIP kernels and writes it to the first channel of the RocJpegImage.
 * - `ROCJPEG_OUTPUT_RGB_PLANAR`: Converts the decoded image to RGB PLANAR format using the VCN JPEG decoder or HIP kernels and writes the RGB channels to separate channels of the RocJpegImage.
 * - `ROCJPEG_OUTPUT_FORMAT_MAX`: The number of output formats. It is not an output format itself.
 */
typedef enum {
    /**< return native unchanged decoded YUV image from the VCN JPEG decoder.
         For ROCJPEG_CSS_444 and ROCJPEG_CSS_440 write Y, U, and V to first, second, and third channels of RocJpegImage
         For ROCJPEG_CSS_422 write YUYV (packed) to first channel of RocJpegImage
         For ROCJPEG_CSS_420 write Y to first channel and UV (interleaved) to second channel of RocJpegImage
         For ROCJPEG_CSS_400 write Y to first channel of RocJpegImage */
    ROCJPEG_OUTPUT_NATIVE = 0,
    /**< extract Y, U, and V channels from the decoded YUV image from the VCN JPEG decoder and write into first, second, and third channel of RocJpegImage.
         For ROCJPEG_CSS_400 write Y to first channel of RocJpegImage */
    ROCJPEG_OUTPUT_YUV_PLANAR = 1,
    /**< return luma component (Y) and write to first channel of RocJpegImage */
    ROCJPEG_OUTPUT_Y = 2,
    /**< convert to interleaved RGB using VCN JPEG decoder (on MI300+) or using HIP kernels and write to first channel of RocJpegImage */
    ROCJPEG_OUTPUT_RGB = 3,
    /**< convert to RGB PLANAR using VCN JPEG decoder (on MI300+) or HIP kernels and write to first, second, and third channel of RocJpegImage. */
    ROCJPEG_OUTPUT_RGB_PLANAR = 4,
    ROCJPEG_OUTPUT_FORMAT_MAX = 5 /**< number of output formats; not a valid output format */
} RocJpegOutputFormat;

/**
 * @struct RocJpegDecodeParams
 * @ingroup group_amd_rocjpeg
 * @brief Structure containing parameters for JPEG decoding.
 *
 * This structure defines the parameters for decoding a JPEG image using the rocJpeg library.
 * It specifies the output format, crop rectangle, and target dimensions for the decoded image.
 * Note that if both the crop rectangle and target dimensions are defined, cropping is done first,
 * followed by resizing the resulting ROI to the target dimension.
 */
typedef struct {
    RocJpegOutputFormat output_format; /**< Output data format. See RocJpegOutputFormat for description. It must be
                                            a RocJpegOutputFormat value below ROCJPEG_OUTPUT_FORMAT_MAX; the decode
                                            functions return ROCJPEG_STATUS_INVALID_PARAMETER for any other value. */
    struct {
        int16_t left; /**< Left coordinate of the crop rectangle. */
        int16_t top; /**< Top coordinate of the crop rectangle. */
        int16_t right; /**< Right coordinate of the crop rectangle. */
        int16_t bottom; /**< Bottom coordinate of the crop rectangle. */
    } crop_rectangle; /**< Defines the region of interest (ROI) to be copied into the RocJpegImage output buffers.
                           Set all four coordinates to 0 to decode the full image. Otherwise the rectangle must lie
                           within the image, 0 <= left < right <= width and 0 <= top < bottom <= height, where right
                           and bottom are exclusive; the decode functions return ROCJPEG_STATUS_INVALID_PARAMETER
                           for any other rectangle. For ROCJPEG_OUTPUT_NATIVE and ROCJPEG_OUTPUT_YUV_PLANAR output of
                           an image with subsampled chroma, the chroma of the output starts with the chroma sample
                           that covers the left column and the top row of the rectangle, also when left or top is
                           odd. */
    struct {
        uint32_t width; /**< Target width of the picture to be resized. */
        uint32_t height; /**< Target height of the picture to be resized. */
    } target_dimension; /**< (future use) Defines the target width and height of the picture to be resized. Both should be even.
                            If specified, allocate the RocJpegImage buffers based on these dimensions. */
} RocJpegDecodeParams;

/**
 * @ingroup group_amd_rocjpeg
 * @brief The backend options for the rocJpeg library.
 *
 * This enum defines the available backend options for the rocJpeg library.
 * The backend can be either hardware or hybrid.
 */
typedef enum {
    ROCJPEG_BACKEND_HARDWARE = 0, /**< Hardware backend option. */
    ROCJPEG_BACKEND_HYBRID = 1    /**< Hybrid backend option. */
} RocJpegBackend;

/**
 * @brief A handle representing a RocJpegStream instance.
 *
 * The `RocJpegStreamHandle` is a pointer type used to represent a RocJpegStream instance.
 * It is used as a handle to parse and store various parameters from a JPEG stream.
 */
typedef void* RocJpegStreamHandle;

/**
 * @ingroup group_amd_rocjpeg
 * @brief Creates a RocJpegStreamHandle for JPEG stream processing.
 *
 * This function creates a RocJpegStreamHandle, which is used for processing JPEG streams.
 * The created handle is stored in the `jpeg_stream_handle` parameter.
 *
 * @param jpeg_stream_handle Pointer to a RocJpegStreamHandle variable that will hold the created handle.
 * @return RocJpegStatus Returns the status of the operation. Possible values are:
 *                      - ROCJPEG_STATUS_SUCCESS: The operation was successful.
 *                      - ROCJPEG_STATUS_INVALID_ARGUMENT: The `jpeg_stream_handle` parameter is NULL.
 *                      - ROCJPEG_STATUS_OUT_OF_MEMORY: Failed to allocate memory for the handle.
 *                      - ROCJPEG_STATUS_UNKNOWN_ERROR: An unknown error occurred.
 */
RocJpegStatus ROCJPEGAPI rocJpegStreamCreate(RocJpegStreamHandle *jpeg_stream_handle);

/**
 * @ingroup group_amd_rocjpeg
 * @brief Parses a JPEG stream.
 *
 * This function parses a JPEG stream represented by the `data` parameter of length `length`.
 * The parsed stream is associated with the `jpeg_stream_handle` provided.
 *
 * The stream data is not copied: `jpeg_stream_handle` refers to `data`, so `data` must stay valid and unchanged
 * until every decode call that uses the handle has returned. Do not parse or destroy a stream handle while another
 * call that uses it is running. Different stream handles can be parsed at the same time, including while other
 * stream handles are being decoded.
 *
 * @param data The pointer to the JPEG stream data.
 * @param length The length of the JPEG stream data in bytes, at most UINT32_MAX. A larger length returns
 *               ROCJPEG_STATUS_INVALID_PARAMETER.
 * @param jpeg_stream_handle The handle to the JPEG stream.
 * @return The status of the JPEG stream parsing operation.
 *         - ROCJPEG_STATUS_SUCCESS: The stream was parsed.
 *         - ROCJPEG_STATUS_INVALID_PARAMETER: `data` or `jpeg_stream_handle` is NULL, or `length` is greater than
 *           UINT32_MAX.
 *         - ROCJPEG_STATUS_BAD_JPEG: The JPEG stream is invalid, or it is not supported for a reason other than the
 *           one listed for ROCJPEG_STATUS_JPEG_NOT_SUPPORTED.
 *         - ROCJPEG_STATUS_JPEG_NOT_SUPPORTED: The JPEG stream is a valid baseline JPEG, but its image is coded in
 *           more than one scan, for example one scan per component (non-interleaved), which is not supported.
 *
 * When this function fails for a non-NULL `jpeg_stream_handle`, the stream handle holds no stream: rocJpegGetImageInfo()
 * and the decode functions return the same status for it, without writing any output, until a later call to this
 * function on the handle succeeds.
 */
RocJpegStatus ROCJPEGAPI rocJpegStreamParse(const unsigned char *data, size_t length, RocJpegStreamHandle jpeg_stream_handle);

/**
 * @ingroup group_amd_rocjpeg
 * @brief Destroys a RocJpegStreamHandle object and releases associated resources.
 *
 * This function destroys the RocJpegStreamHandle object specified by `jpeg_stream_handle` and releases any resources
 * associated with it. After calling this function, the `jpeg_stream_handle` becomes invalid and should not be used
 * anymore.
 *
 * @param jpeg_stream_handle The handle to the RocJpegStreamHandle object to be destroyed.
 * @return The status of the operation. Returns ROCJPEG_STATUS_SUCCESS if the operation is successful, or an error code
 *         if an error occurs.
 */
RocJpegStatus ROCJPEGAPI rocJpegStreamDestroy(RocJpegStreamHandle jpeg_stream_handle);

/**
 * @brief A handle representing a RocJpeg instance.
 *
 * The `RocJpegHandle` is a pointer type used to represent a RocJpeg instance.
 * It is used as a handle to perform various operations on the rocJpeg library.
 */
typedef void *RocJpegHandle;

/**
 * @def
 * @ingroup group_amd_rocjpeg
 * Number of RocJpegChromaSubsampling values (ROCJPEG_CSS_444 to ROCJPEG_CSS_400), excluding ROCJPEG_CSS_UNKNOWN.
 */
#define ROCJPEG_NUM_CHROMA_SUBSAMPLINGS 6

/**
 * @ingroup group_amd_rocjpeg
 * @brief Enum representing the layout of the decoded image produced by the VCN JPEG decoder.
 *
 * This is the layout written to the RocJpegImage channels for ROCJPEG_OUTPUT_NATIVE. It is reported per chroma
 * subsampling in RocJpegDecodeCaps::native_surface_format.
 */
typedef enum {
    ROCJPEG_SURFACE_FORMAT_NONE = 0, /**< The chroma subsampling is not supported. */
    ROCJPEG_SURFACE_FORMAT_YUV444P = 1, /**< 3 planes: Y, U, and V at full resolution (4:4:4). */
    ROCJPEG_SURFACE_FORMAT_YUV440P = 2, /**< 3 planes: Y, U, and V, with U and V at half height (4:4:0). */
    ROCJPEG_SURFACE_FORMAT_YUYV = 3, /**< 1 plane: packed YUYV (4:2:2). */
    ROCJPEG_SURFACE_FORMAT_NV12 = 4, /**< 2 planes: Y, and interleaved UV at half width and half height (4:2:0). */
    ROCJPEG_SURFACE_FORMAT_Y8 = 5, /**< 1 plane: Y (4:0:0). */
} RocJpegSurfaceFormat;

/**
 * @ingroup group_amd_rocjpeg
 * @brief Enum representing the JPEG coding processes (ISO/IEC 10918-1).
 *
 * Reported as a bitmask in RocJpegDecodeCaps::coding_process_mask, using bit (1u << RocJpegCodingProcess).
 */
typedef enum {
    ROCJPEG_CODING_PROCESS_BASELINE = 0, /**< Baseline sequential DCT, Huffman coding, 8-bit samples (SOF0). */
    ROCJPEG_CODING_PROCESS_EXTENDED = 1, /**< Extended sequential DCT (SOF1). */
    ROCJPEG_CODING_PROCESS_PROGRESSIVE = 2, /**< Progressive DCT (SOF2). */
    ROCJPEG_CODING_PROCESS_LOSSLESS = 3, /**< Lossless (SOF3). */
} RocJpegCodingProcess;

/**
 * @struct RocJpegDecodeCaps
 * @ingroup group_amd_rocjpeg
 * @brief Structure representing the JPEG decode capabilities of a rocJPEG handle.
 *
 * This structure is filled by rocJpegGetDecoderCaps(). All fields are output fields; the library zeroes the
 * whole structure before filling it. The capabilities describe the decoder bound to the handle by rocJpegCreate()
 * (backend, GPU device, and on partitioned GPUs the compute partition, together with the environment variables
 * read at creation time) and do not change during the lifetime of the handle.
 *
 * Bitmask conventions:
 * - Chroma subsampling masks use bit (1u << RocJpegChromaSubsampling), e.g. (1u << ROCJPEG_CSS_420).
 * - Output format masks use bit (1u << RocJpegOutputFormat), e.g. (1u << ROCJPEG_OUTPUT_RGB).
 *
 * A chroma subsampling is reported as supported only if the VA-API driver supports the surface format that the
 * VCN JPEG decoder writes for it (see native_surface_format).
 *
 * Only JPEG streams with either 1 component (grayscale) or 3 components (YCbCr) are decodable; the supported
 * coding processes are reported in coding_process_mask.
 *
 * The structure size is fixed at 128 bytes. New fields will be carved out of the reserved array, so they read
 * as 0 with library versions that do not report them.
 */
typedef struct {
    uint8_t is_supported; /**< 1 if the handle can decode JPEG streams (at least one chroma subsampling is supported),
                               0 otherwise. */
    uint8_t roi_decode; /**< 1 if the crop_rectangle of RocJpegDecodeParams is supported, 0 otherwise. */
    uint8_t hw_roi_decode; /**< 1 if cropping is performed by the VCN JPEG decoder, 0 if it is performed after decoding.
                                Only meaningful when roi_decode is 1. */
    uint8_t max_components; /**< Maximum number of color components per image. */
    uint32_t num_jpeg_cores; /**< Number of VCN JPEG cores available to the handle (at least 1). On partitioned GPUs
                                  this is the number of cores of the selected compute partition. If the number of cores
                                  cannot be queried from the driver, 1 is reported. The batched decode APIs submit
                                  images to the hardware in groups of this size. */
    uint32_t min_width; /**< Minimum supported image width in pixels. */
    uint32_t min_height; /**< Minimum supported image height in pixels. */
    uint32_t max_width; /**< Maximum supported image width in pixels. */
    uint32_t max_height; /**< Maximum supported image height in pixels. */
    uint32_t subsampling_mask; /**< Supported chroma subsamplings; each bit represents a RocJpegChromaSubsampling enum.
                                    For ROCJPEG_CSS_440, only images whose luma (Y) sampling factors are 1x2 are
                                    supported, not those with 2x2 luma sampling (see rocJpegGetImageInfo()). */
    uint32_t output_format_mask; /**< Output formats supported for every subsampling in subsampling_mask;
                                      each bit represents a RocJpegOutputFormat enum. */
    uint32_t hw_rgb_subsampling_mask; /**< Chroma subsamplings for which the output formats in hw_rgb_output_format_mask
                                           are color converted by the VCN JPEG decoder. A subset of subsampling_mask;
                                           0 if the VCN JPEG decoder color conversion is not used. */
    uint32_t hw_rgb_output_format_mask; /**< Output formats color converted by the VCN JPEG decoder for the chroma
                                             subsamplings in hw_rgb_subsampling_mask; 0 if the VCN JPEG decoder color
                                             conversion is not used. */
    uint32_t native_surface_format[ROCJPEG_NUM_CHROMA_SUBSAMPLINGS]; /**< RocJpegSurfaceFormat produced by the VCN JPEG
                                                                         decoder for each chroma subsampling, indexed by
                                                                         RocJpegChromaSubsampling. This is the layout of
                                                                         ROCJPEG_OUTPUT_NATIVE. ROCJPEG_SURFACE_FORMAT_NONE
                                                                         for subsamplings not in subsampling_mask. */
    uint32_t coding_process_mask; /**< Supported JPEG coding processes; each bit represents a RocJpegCodingProcess enum. */
    uint32_t reserved[15]; /**< Reserved for future use. Set to zero by the library. */
} RocJpegDecodeCaps;

/**
 * @ingroup group_amd_rocjpeg
 * @brief Creates a RocJpegHandle for JPEG decoding.
 *
 * This function creates a RocJpegHandle for JPEG decoding using the specified backend and device ID.
 *
 * The calling thread's current HIP device is not changed, whether the function succeeds or fails. To allocate the
 * output buffers on device_id, make device_id current first, for example with hipSetDevice().
 *
 * @param backend The backend to be used for JPEG decoding.
 * @param device_id The ID of the device to be used for JPEG decoding.
 * @param handle Pointer to a RocJpegHandle variable to store the created handle.
 * @return The status of the operation. Returns ROCJPEG_STATUS_INVALID_PARAMETER if handle is nullptr,
 *         ROCJPEG_STATUS_NOT_INITIALIZED if the rocJPEG handle initialization fails, or the status
 *         returned by the InitializeDecoder function of the rocjpeg_decoder.
 */
RocJpegStatus ROCJPEGAPI rocJpegCreate(RocJpegBackend backend, int device_id, RocJpegHandle *handle);

/**
 * @ingroup group_amd_rocjpeg
 * @brief Destroys a RocJpegHandle object.
 *
 * This function destroys the RocJpegHandle object pointed to by the given handle.
 * It releases any resources associated with the handle and frees the memory.
 *
 * @param handle The handle to the RocJpegHandle object to be destroyed.
 * @return The status of the operation. Returns ROCJPEG_STATUS_SUCCESS if the handle was successfully destroyed,
 *         or ROCJPEG_STATUS_INVALID_PARAMETER if the handle is nullptr.
 */

RocJpegStatus ROCJPEGAPI rocJpegDestroy(RocJpegHandle handle);

/**
 * @ingroup group_amd_rocjpeg
 * @brief Retrieves information about the JPEG image.
 *
 * This function retrieves the number of components, chroma subsampling, and dimensions (width and height) of the JPEG image
 * specified by the `jpeg_stream_handle`. The information is stored in the provided output parameters `num_components`,
 * `subsampling`, `widths`, and `heights`.
 *
 * The width and height of a subsampled chroma component are rounded up, as the JPEG standard (ITU-T T.81) defines
 * them. For example, for ROCJPEG_CSS_420, widths[1] and widths[2] are (widths[0] + 1) / 2, and heights[1] and
 * heights[2] are (heights[0] + 1) / 2: with an odd width or height, the last chroma column or row covers only the
 * last column or row of the image.
 *
 * This function does not wait for decodes running on the same `handle`, so it can be called from another thread
 * while a decode is in progress, for example to prepare the next batch of images.
 *
 * An image whose luma (Y) sampling factors are 2x2 and whose chroma (Cb and Cr) sampling factors are 2x1
 * (horizontal x vertical) is reported as ROCJPEG_CSS_440, with the chroma at full width and half height. This
 * sampling layout is not supported by the decode functions: rocJpegDecode() and rocJpegDecodeAsync() return
 * ROCJPEG_STATUS_JPEG_NOT_SUPPORTED for such an image, and rocJpegDecodeBatched() and rocJpegDecodeBatchedAsync()
 * for a batch that contains one. 4:4:0 images whose luma sampling factors are 1x2 (Cb and Cr 1x1) are supported.
 *
 * @param handle The handle to the RocJpegDecoder instance.
 * @param jpeg_stream_handle The handle to the RocJpegStream instance representing the JPEG image.
 * @param num_components A pointer to an unsigned 8-bit integer that will store the number of components in the JPEG image.
 * @param subsampling A pointer to a RocJpegChromaSubsampling enum that will store the chroma subsampling information.
 * @param widths A pointer to an unsigned 32-bit integer array that will store the width of each component in the JPEG image.
 * @param heights A pointer to an unsigned 32-bit integer array that will store the height of each component in the JPEG image.
 *
 * @return The RocJpegStatus indicating the success or failure of the operation.
 *         - ROCJPEG_STATUS_SUCCESS: The operation was successful.
 *         - ROCJPEG_STATUS_INVALID_PARAMETER: One or more input parameters are invalid, `jpeg_stream_handle` has
 *           not been parsed with rocJpegStreamParse(), or the last rocJpegStreamParse() call on it returned this status.
 *         - ROCJPEG_STATUS_BAD_JPEG or ROCJPEG_STATUS_JPEG_NOT_SUPPORTED: The last rocJpegStreamParse() call on
 *           `jpeg_stream_handle` returned this status.
 *         When the last rocJpegStreamParse() call on `jpeg_stream_handle` failed, the output parameters are not written.
 *         - ROCJPEG_STATUS_RUNTIME_ERROR: An exception occurred during the operation.
 */
RocJpegStatus ROCJPEGAPI rocJpegGetImageInfo(RocJpegHandle handle, RocJpegStreamHandle jpeg_stream_handle, uint8_t *num_components, RocJpegChromaSubsampling *subsampling, uint32_t *widths, uint32_t *heights);

/**
 * @ingroup group_amd_rocjpeg
 * @brief Decodes a JPEG image using the rocJPEG library.
 *
 * This function decodes a JPEG image using the rocJPEG library. It takes a rocJpegHandle, a rocJpegStreamHandle,
 * a pointer to RocJpegDecodeParams, and a pointer to RocJpegImage as input parameters. The function returns a
 * RocJpegStatus indicating the success or failure of the decoding operation.
 *
 * The stream handle and the data it was parsed from are used until this function returns; do not parse,
 * destroy, or modify them before then.
 *
 * The decode submit functions (rocJpegDecode(), rocJpegDecodeBatched(), rocJpegDecodeAsync(), and
 * rocJpegDecodeBatchedAsync()) must not be called from more than one thread at the same time on the same handle.
 * To decode from several threads, create a handle per thread.
 *
 * @param handle The rocJpegHandle representing the rocJPEG decoder instance.
 * @param jpeg_stream_handle The rocJpegStreamHandle representing the input JPEG stream.
 * @param decode_params A pointer to RocJpegDecodeParams containing the decoding parameters.
 * @param destination A pointer to RocJpegImage where the decoded image will be stored.
 * @return A RocJpegStatus indicating the success or failure of the decoding operation. If the last
 *         rocJpegStreamParse() call on `jpeg_stream_handle` failed, this function returns the status that call
 *         returned, and ROCJPEG_STATUS_INVALID_PARAMETER if the handle was never parsed, without writing to
 *         `destination`.
 */

RocJpegStatus ROCJPEGAPI rocJpegDecode(RocJpegHandle handle, RocJpegStreamHandle jpeg_stream_handle, const RocJpegDecodeParams *decode_params, RocJpegImage *destination);

/**
 * @ingroup group_amd_rocjpeg
 * @brief Decodes a batch of JPEG images using the rocJPEG library.
 *
 * This function decodes a batch of JPEG images using the rocJPEG library.
 *
 * The stream handles and the data they were parsed from are used until this function returns; do not parse,
 * destroy, or modify them before then. To parse the next batch while this one is decoding, use a different set
 * of stream handles.
 *
 * The decode submit functions (rocJpegDecode(), rocJpegDecodeBatched(), rocJpegDecodeAsync(), and
 * rocJpegDecodeBatchedAsync()) must not be called from more than one thread at the same time on the same handle.
 * To decode from several threads, create a handle per thread.
 *
 * @param handle The rocJPEG handle.
 * @param jpeg_stream_handles An array of rocJPEG stream handles representing the input JPEG streams.
 * @param batch_size The number of JPEG streams in the batch.
 * @param decode_params An array of RocJpegDecodeParams structs representing the decode parameters for the batch of JPEG images.
 * @param destinations An array of rocJPEG images representing the output decoded images.
 * @return The status of the JPEG decoding operation. If the last rocJpegStreamParse() call on a stream handle in the
 *         batch failed, or a stream handle was never parsed, this function decodes no image in the batch. It returns
 *         the status of that call for the first such stream handle, or ROCJPEG_STATUS_INVALID_PARAMETER if it was
 *         never parsed, unless it finds another invalid parameter first.
 */
RocJpegStatus ROCJPEGAPI rocJpegDecodeBatched(RocJpegHandle handle, RocJpegStreamHandle *jpeg_stream_handles, int batch_size, const RocJpegDecodeParams *decode_params, RocJpegImage *destinations);

/**
 * @ingroup group_amd_rocjpeg
 * @brief Retrieves the name of the error associated with the given RocJpegStatus.
 *
 * This function returns a string representation of the error associated with the given RocJpegStatus.
 *
 * @param rocjpeg_status The RocJpegStatus for which to retrieve the error name.
 * @return A pointer to a constant character string representing the error name.
 */
extern const char* ROCJPEGAPI rocJpegGetErrorName(RocJpegStatus rocjpeg_status);

/**
 * @fn RocJpegStatus ROCJPEGAPI rocJpegDecodeAsync(RocJpegHandle handle, RocJpegStreamHandle jpeg_stream_handle, const RocJpegDecodeParams *decode_params, RocJpegImage *destination);
 * @ingroup group_amd_rocjpeg
 * @brief Submits a JPEG decode operation without waiting for the output.
 *
 * This function is one half of the rocJpegDecodeAsync/rocJpegDecodeSync pair. It submits the
 * decode to hardware and returns immediately. The caller must subsequently call rocJpegDecodeSync()
 * on the same handle to wait for completion and retrieve the decoded output.
 * The intended usage is a producer/consumer model where one thread calls rocJpegDecodeAsync() and a
 * separate thread calls rocJpegDecodeSync(); the two threads can run these calls at the same time on the
 * same handle. The decode submit functions (rocJpegDecode(), rocJpegDecodeBatched(), rocJpegDecodeAsync(),
 * and rocJpegDecodeBatchedAsync()) must not be called from more than one thread at the same time on the
 * same handle.
 *
 * The stream handle, the data it was parsed from, and `decode_params` are no longer used once this function
 * returns, so they can be reused, parsed again, destroyed, or freed before rocJpegDecodeSync() is called.
 * rocJpegDecodeSync() identifies the pending decode by the `destination` pointer and copies the decoded image to it.
 * Pass it the same `destination` pointer, not a pointer to a copy of the RocJpegImage, and keep the RocJpegImage
 * unchanged and its channel buffers allocated until rocJpegDecodeSync() returns.
 *
 * @param handle The rocJPEG handle.
 * @param jpeg_stream_handle The rocJPEG stream handle.
 * @param decode_params The decoding parameters.
 * @param destination The output image.
 * @return A RocJpegStatus indicating the success or failure of the submit operation. If the last
 *         rocJpegStreamParse() call on `jpeg_stream_handle` failed, this function returns the status that call
 *         returned, and ROCJPEG_STATUS_INVALID_PARAMETER if the handle was never parsed, and submits nothing.
 */
RocJpegStatus ROCJPEGAPI rocJpegDecodeAsync(RocJpegHandle handle, RocJpegStreamHandle jpeg_stream_handle, const RocJpegDecodeParams *decode_params, RocJpegImage *destination);

/**
 * @fn RocJpegStatus ROCJPEGAPI rocJpegDecodeSync(RocJpegHandle handle, RocJpegImage *destination);
 * @ingroup group_amd_rocjpeg
 * @brief Synchronizes a pending asynchronous JPEG decode and retrieves the decoded output.
 *
 * This function is one half of the rocJpegDecodeAsync/rocJpegDecodeSync pair. It must be called
 * after rocJpegDecodeAsync() on the same handle to wait for the decode to complete and copy the
 * result to the destination buffer. The intended usage is a producer/consumer model where one thread
 * calls rocJpegDecodeAsync() and a separate thread calls rocJpegDecodeSync(); the two threads can run
 * these calls at the same time on the same handle.
 *
 * @param handle The rocJPEG handle.
 * @param destination The RocJpegImage pointer passed to rocJpegDecodeAsync(), where the decoded image will be stored.
 * @return A RocJpegStatus indicating the success or failure of the sync operation.
 */
RocJpegStatus ROCJPEGAPI rocJpegDecodeSync(RocJpegHandle handle, RocJpegImage *destination);

/**
 * @fn RocJpegStatus ROCJPEGAPI rocJpegDecodeBatchedAsync(RocJpegHandle handle, RocJpegStreamHandle *jpeg_stream_handles, int batch_size, const RocJpegDecodeParams *decode_params, RocJpegImage *destinations);
 * @ingroup group_amd_rocjpeg
 * @brief Submits a batch of JPEG decode operations without waiting for the output.
 *
 * This function is one half of the rocJpegDecodeBatchedAsync/rocJpegDecodeBatchedSync pair. It
 * submits all images in the batch to the hardware decoder and returns immediately without waiting
 * for the decodes to complete or copying the results to the destination buffers. The caller must
 * subsequently call rocJpegDecodeBatchedSync() on the same handle to wait for completion and
 * retrieve the decoded output. The intended usage is a producer/consumer model where one thread calls
 * rocJpegDecodeBatchedAsync() and a separate thread calls rocJpegDecodeBatchedSync(). The two threads can
 * run these calls at the same time on the same handle. The rocJpegDecode(),
 * rocJpegDecodeBatched(), rocJpegDecodeAsync(), and rocJpegDecodeBatchedAsync() must not be called from
 * more than one thread at the same time on the same handle.
 *
 * The stream handles, the data they were parsed from, and the `jpeg_stream_handles` and `decode_params` arrays
 * are no longer used once this function returns, so they can be reused, parsed again, destroyed, or freed before
 * rocJpegDecodeBatchedSync() is called. rocJpegDecodeBatchedSync() identifies the pending decodes by the
 * `destinations` array and copies the decoded images to it. Pass it the same `destinations` array, not a copy,
 * and the same `batch_size`, and keep the RocJpegImage structs unchanged and their channel buffers allocated until
 * rocJpegDecodeBatchedSync() returns.
 *
 * @param handle The rocJPEG handle.
 * @param jpeg_stream_handles An array of rocJPEG stream handles representing the input JPEG streams.
 * @param batch_size The number of JPEG streams in the batch.
 * @param decode_params An array of RocJpegDecodeParams structs representing the decode parameters for each image.
 * @param destinations An array of RocJpegImage structs representing the output decoded images.
 * @return A RocJpegStatus indicating the success or failure of the submit operation. If the last
 *         rocJpegStreamParse() call on a stream handle in the batch failed, or a stream handle was never parsed, this
 *         function submits no image in the batch. It returns the status of that call for the first such stream
 *         handle, or ROCJPEG_STATUS_INVALID_PARAMETER if it was never parsed, unless it finds another invalid
 *         parameter first.
 */
RocJpegStatus ROCJPEGAPI rocJpegDecodeBatchedAsync(RocJpegHandle handle, RocJpegStreamHandle *jpeg_stream_handles, int batch_size, const RocJpegDecodeParams *decode_params, RocJpegImage *destinations);

/**
 * @fn RocJpegStatus ROCJPEGAPI rocJpegDecodeBatchedSync(RocJpegHandle handle, RocJpegImage *destinations, int batch_size);
 * @ingroup group_amd_rocjpeg
 * @brief Synchronizes a pending asynchronous batched JPEG decode and retrieves the decoded output.
 *
 * This function is one half of the rocJpegDecodeBatchedAsync/rocJpegDecodeBatchedSync pair. It
 * must be called after rocJpegDecodeBatchedAsync() on the same handle to wait for all submitted
 * decodes in the batch to complete and copy the results to the destination buffers. The intended
 * usage is a producer/consumer model where one thread calls rocJpegDecodeBatchedAsync() and a separate
 * thread calls rocJpegDecodeBatchedSync(). The two threads can run these calls at the same time on the
 * same handle.
 *
 * @param handle The rocJPEG handle.
 * @param destinations The array of RocJpegImage structs passed to rocJpegDecodeBatchedAsync(), identifying the pending batch.
 * @param batch_size The number of images in the batch, as passed to rocJpegDecodeBatchedAsync().
 * @return A RocJpegStatus indicating the success or failure of the sync operation.
 */
RocJpegStatus ROCJPEGAPI rocJpegDecodeBatchedSync(RocJpegHandle handle, RocJpegImage *destinations, int batch_size);

/**
 * @fn RocJpegStatus ROCJPEGAPI rocJpegGetDecoderCaps(RocJpegHandle handle, RocJpegDecodeCaps *decode_caps);
 * @ingroup group_amd_rocjpeg
 * @brief Queries the JPEG decode capabilities of a rocJPEG handle.
 *
 * This function fills the RocJpegDecodeCaps structure with the decode capabilities of the decoder bound to the
 * handle by rocJpegCreate(). The structure is zeroed before it is filled.
 *
 * @param handle The rocJPEG handle created by rocJpegCreate().
 * @param decode_caps A pointer to a RocJpegDecodeCaps structure that will store the decode capabilities.
 * @return The status of the operation. Possible values are:
 *         - ROCJPEG_STATUS_SUCCESS: decode_caps is filled.
 *         - ROCJPEG_STATUS_INVALID_PARAMETER: handle or decode_caps is nullptr. Nothing is written.
 *         - ROCJPEG_STATUS_NOT_INITIALIZED: rocJpegCreate() did not succeed for this handle. All fields of
 *           decode_caps are 0. The handle must still be released with rocJpegDestroy().
 *         - ROCJPEG_STATUS_RUNTIME_ERROR: An exception occurred during the operation.
 */
RocJpegStatus ROCJPEGAPI rocJpegGetDecoderCaps(RocJpegHandle handle, RocJpegDecodeCaps *decode_caps);

#if defined(__cplusplus)
  }
#endif

#endif // ROC_JPEG_H
