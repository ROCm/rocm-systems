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
#ifndef ROC_JPEG_SAMPLES_COMMON
#define ROC_JPEG_SAMPLES_COMMON
#pragma once

#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <algorithm>
#include <functional>
#include <condition_variable>
#include <queue>
#include <cctype>
#include <set>
#include <sstream>
#if __cplusplus >= 201703L && __has_include(<filesystem>)
    #include <filesystem>
    namespace fs = std::filesystem;
#else
    #include <experimental/filesystem>
    namespace fs = std::experimental::filesystem;
#endif
#include <chrono>
#include "rocjpeg/rocjpeg.h"
// A sample that links FFmpeg's libavutil and finds md5.h builds with ENABLE_MD5=1 to support the -md5 and -md5_check options.
#if defined(ENABLE_MD5) && ENABLE_MD5
    #include "md5.h"
#endif

#define CHECK_ROCJPEG(call) {                                             \
    RocJpegStatus rocjpeg_status = (call);                                \
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {                       \
        std::cerr << #call << " returned " << rocJpegGetErrorName(rocjpeg_status) << " at " <<  __FILE__ << ":" << __LINE__ << std::endl;\
        exit(1);                                                          \
    }                                                                     \
}

#define CHECK_HIP(call) {                                             \
    hipError_t hip_status = (call);                                   \
    if (hip_status != hipSuccess) {                                   \
        std::cout << "HIP failure: 'status: " << hipGetErrorName(hip_status) << "' at " <<  __FILE__ << ":" << __LINE__ << std::endl;\
        exit(1);                                                      \
    }                                                                 \
}

/**
 * @class RocJpegUtils
 * @brief Utility class for rocJPEG samples.
 *
 * This class provides utility functions for rocJPEG samples, such as parsing command line arguments,
 * getting file paths, initializing HIP device, getting chroma subsampling string, getting channel pitch and sizes,
 * getting output file extension, and saving images.
 */
class RocJpegUtils {
public:
    /**
     * @brief Parses the command line arguments.
     *
     * This function parses the command line arguments and sets the corresponding variables.
     *
     * @param input_path The input path.
     * @param output_file_path The output file path.
     * @param save_images Flag indicating whether to save images.
     * @param device_id The device ID.
     * @param rocjpeg_backend The rocJPEG backend.
     * @param decode_params The rocJPEG decode parameters.
     * @param num_threads The number of threads.
     * @param crop The crop rectangle.
     * @param argc The number of command line arguments.
     * @param argv The command line arguments.
     * @param generate_md5 Flag indicating whether to compute the MD5 digest of each decoded image (-md5 or -md5_check),
     *                     or nullptr if the sample does not support the MD5 options.
     * @param md5_check_path The reference MD5 file, or directory of reference MD5 files, to compare the digests to (-md5_check).
     */
    static void ParseCommandLine(std::string &input_path, std::string &output_file_path, bool &save_images, int &device_id,
                                 RocJpegBackend &rocjpeg_backend, RocJpegDecodeParams &decode_params, int *num_threads, int *batch_size, int argc, char *argv[], int *num_iterations = nullptr,
                                 bool *generate_md5 = nullptr, std::string *md5_check_path = nullptr) {
        if(argc <= 1) {
            ShowHelpAndExit("", num_threads != nullptr, batch_size != nullptr, num_iterations != nullptr, generate_md5 != nullptr);
        }
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "-h")) {
                ShowHelpAndExit("", num_threads != nullptr, batch_size != nullptr, num_iterations != nullptr, generate_md5 != nullptr);
            }
            if (!strcmp(argv[i], "-i")) {
                if (++i == argc) {
                    ShowHelpAndExit("-i", num_threads != nullptr, batch_size != nullptr);
                }
                input_path = argv[i];
                continue;
            }
            if (!strcmp(argv[i], "-o")) {
                if (++i == argc) {
                    ShowHelpAndExit("-o", num_threads != nullptr, batch_size != nullptr);
                }
                output_file_path = argv[i];
                save_images = true;
                continue;
            }
            if (!strcmp(argv[i], "-d")) {
                if (++i == argc) {
                    ShowHelpAndExit("-d", num_threads != nullptr, batch_size != nullptr);
                }
                device_id = atoi(argv[i]);
                continue;
            }
            if (!strcmp(argv[i], "-be")) {
                if (++i == argc) {
                    ShowHelpAndExit("-be", num_threads != nullptr, batch_size != nullptr);
                }
                rocjpeg_backend = static_cast<RocJpegBackend>(atoi(argv[i]));
                continue;
            }
            if (!strcmp(argv[i], "-fmt")) {
                if (++i == argc) {
                    ShowHelpAndExit("-fmt", num_threads != nullptr, batch_size != nullptr);
                }
                std::string selected_output_format = argv[i];
                if (selected_output_format == "native") {
                    decode_params.output_format = ROCJPEG_OUTPUT_NATIVE;
                } else if (selected_output_format == "yuv_planar") {
                    decode_params.output_format = ROCJPEG_OUTPUT_YUV_PLANAR;
                } else if (selected_output_format == "y") {
                    decode_params.output_format = ROCJPEG_OUTPUT_Y;
                } else if (selected_output_format == "rgb") {
                    decode_params.output_format = ROCJPEG_OUTPUT_RGB;
                } else if (selected_output_format == "rgb_planar") {
                    decode_params.output_format = ROCJPEG_OUTPUT_RGB_PLANAR;
                } else {
                    ShowHelpAndExit(argv[i], num_threads != nullptr);
                }
                continue;
            }
            if (!strcmp(argv[i], "-t")) {
                if (++i == argc) {
                    ShowHelpAndExit("-t", num_threads != nullptr, batch_size != nullptr);
                }
                if (num_threads != nullptr) {
                    *num_threads = atoi(argv[i]);
                    if (*num_threads <= 0 || *num_threads > 64) {
                        ShowHelpAndExit(argv[i], num_threads != nullptr, batch_size != nullptr);
                    }
                }
                continue;
            }
            if (!strcmp(argv[i], "-b")) {
                if (++i == argc) {
                    ShowHelpAndExit("-b", num_threads != nullptr, batch_size != nullptr);
                }
                if (batch_size != nullptr)
                    *batch_size = atoi(argv[i]);
                continue;
            }
            if (!strcmp(argv[i], "-crop")) {
                if (++i == argc || 4 != sscanf(argv[i], "%hd,%hd,%hd,%hd", &decode_params.crop_rectangle.left, &decode_params.crop_rectangle.top, &decode_params.crop_rectangle.right, &decode_params.crop_rectangle.bottom)) {
                    ShowHelpAndExit("-crop");
                }
                if ((&decode_params.crop_rectangle.right - &decode_params.crop_rectangle.left) % 2 == 1 || (&decode_params.crop_rectangle.bottom - &decode_params.crop_rectangle.top) % 2 == 1) {
                    std::cout << "output crop rectangle must have width and height of even numbers" << std::endl;
                    exit(1);
                }
                continue;
            }
            if (!strcmp(argv[i], "-n")) {
                if (++i == argc) {
                    ShowHelpAndExit("-n", num_threads != nullptr, batch_size != nullptr, num_iterations != nullptr);
                }
                if (num_iterations != nullptr) {
                    *num_iterations = atoi(argv[i]);
                    if (*num_iterations <= 0) {
                        ShowHelpAndExit(argv[i], num_threads != nullptr, batch_size != nullptr, num_iterations != nullptr);
                    }
                }
                continue;
            }
            if (!strcmp(argv[i], "-md5") && generate_md5 != nullptr) {
                *generate_md5 = true;
                continue;
            }
            if (!strcmp(argv[i], "-md5_check") && generate_md5 != nullptr && md5_check_path != nullptr) {
                if (++i == argc || argv[i][0] == '\0' || argv[i][0] == '-') {
                    // The path is missing or an option took its place: exit with an error, not with the help, so that the check cannot pass.
                    std::cerr << "ERROR: -md5_check needs the path of a reference MD5 file or directory" << std::endl;
                    exit(1);
                }
                *generate_md5 = true;
                *md5_check_path = argv[i];
                continue;
            }
            ShowHelpAndExit(argv[i], num_threads != nullptr, batch_size != nullptr, num_iterations != nullptr, generate_md5 != nullptr);
        }
#if !(defined(ENABLE_MD5) && ENABLE_MD5)
        // Fail rather than run without the requested MD5 check.
        if (generate_md5 != nullptr && *generate_md5) {
            std::cerr << "ERROR: this build of the sample does not support -md5 and -md5_check; they need the FFmpeg development libraries "
                         "and share/rocjpeg/test/utils/md5.h when the sample is built" << std::endl;
            exit(1);
        }
#endif
    }

    /**
     * Checks if a file is a JPEG file.
     *
     * @param filePath The path to the file to be checked.
     * @return True if the file is a JPEG file, false otherwise.
     */
    static bool IsJPEG(const std::string& filePath) {
        std::ifstream file(filePath, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filePath << std::endl;
            return false;
        }

        unsigned char buffer[2];
        file.read(reinterpret_cast<char*>(buffer), 2);
        file.close();

        // The first two bytes of every JPEG stream are always 0xFFD8, which represents the Start of Image (SOI) marker.
        return buffer[0] == 0xFF && buffer[1] == 0xD8;
    }

    /**
     * @brief Gets the file paths.
     *
     * This function gets the file paths based on the input path and sets the corresponding variables.
     *
     * @param input_path The input path.
     * @param file_paths The vector to store the file paths.
     * @param is_dir Flag indicating whether the input path is a directory.
     * @param is_file Flag indicating whether the input path is a file.
     * @return True if successful, false otherwise.
     */
    static bool GetFilePaths(std::string &input_path, std::vector<std::string> &file_paths, bool &is_dir, bool &is_file) {
        std::cout << "Reading images from disk, please wait!" << std::endl;
        if (!fs::exists(input_path)) {
            std::cerr << "ERROR: the input path does not exist!" << std::endl;
            return false;
        }
        is_dir = fs::is_directory(input_path);
        is_file = fs::is_regular_file(input_path);
        if (is_dir) {
            for (const auto &entry : fs::recursive_directory_iterator(input_path)) {
                if (fs::is_regular_file(entry) && IsJPEG(entry.path().string())) {
                    file_paths.push_back(entry.path().string());
                }
            }
        } else if (is_file && IsJPEG(input_path)) {
            file_paths.push_back(input_path);
        } else {
            std::cerr << "ERROR: the input path does not contain JPEG files!" << std::endl;
            return false;
        }
        return true;
    }

    /**
     * @brief Initializes the HIP device.
     *
     * This function initializes the HIP device with the specified device ID.
     *
     * @param device_id The device ID.
     * @return True if successful, false otherwise.
     */
    static bool InitHipDevice(int device_id) {
        int num_devices;
        hipDeviceProp_t hip_dev_prop;
        CHECK_HIP(hipGetDeviceCount(&num_devices));
        if (num_devices < 1) {
            std::cerr << "ERROR: didn't find any GPU!" << std::endl;
            return false;
        }
        if (device_id >= num_devices) {
            std::cerr << "ERROR: the requested device_id is not found!" << std::endl;
            return false;
        }
        CHECK_HIP(hipSetDevice(device_id));
        CHECK_HIP(hipGetDeviceProperties(&hip_dev_prop, device_id));

        std::cout << "Using GPU device " << device_id << ": " << hip_dev_prop.name << "[" << hip_dev_prop.gcnArchName << "] on PCI bus " <<
        std::setfill('0') << std::setw(2) << std::right << std::hex << hip_dev_prop.pciBusID << ":" << std::setfill('0') << std::setw(2) <<
        std::right << std::hex << hip_dev_prop.pciDomainID << "." << hip_dev_prop.pciDeviceID << std::dec << std::endl;

        return true;
    }

    /**
     * @brief Gets the chroma subsampling string.
     *
     * This function gets the chroma subsampling string based on the specified subsampling value.
     *
     * @param subsampling The chroma subsampling value.
     * @param chroma_sub_sampling The string to store the chroma subsampling.
     */
    void GetChromaSubsamplingStr(RocJpegChromaSubsampling subsampling, std::string &chroma_sub_sampling) {
        switch (subsampling) {
            case ROCJPEG_CSS_444:
                chroma_sub_sampling = "YUV 4:4:4";
                break;
            case ROCJPEG_CSS_440:
                chroma_sub_sampling = "YUV 4:4:0";
                break;
            case ROCJPEG_CSS_422:
                chroma_sub_sampling = "YUV 4:2:2";
                break;
            case ROCJPEG_CSS_420:
                chroma_sub_sampling = "YUV 4:2:0";
                break;
            case ROCJPEG_CSS_411:
                chroma_sub_sampling = "YUV 4:1:1";
                break;
            case ROCJPEG_CSS_400:
                chroma_sub_sampling = "YUV 4:0:0";
                break;
            case ROCJPEG_CSS_UNKNOWN:
                chroma_sub_sampling = "UNKNOWN";
                break;
            default:
                chroma_sub_sampling = "";
                break;
        }
    }

    /**
     * @brief Returns the decode parameters to use for an image, with the crop rectangle cleared if it does not fit.
     *
     * rocJPEG rejects a crop rectangle that does not lie within the image. The samples apply one -crop option to
     * every image, so for an image the rectangle does not fit, the crop is dropped and the full image is decoded.
     *
     * @param decode_params The decode parameters from the command line.
     * @param width The width of the image.
     * @param height The height of the image.
     * @param print_info Whether to print a message when the crop is dropped.
     * @return The decode parameters for this image.
     */
    static RocJpegDecodeParams FitCropToImage(const RocJpegDecodeParams &decode_params, uint32_t width, uint32_t height, bool print_info = true) {
        RocJpegDecodeParams image_decode_params = decode_params;
        const auto &crop = decode_params.crop_rectangle;
        bool no_crop = crop.left == 0 && crop.top == 0 && crop.right == 0 && crop.bottom == 0;
        bool crop_fits = crop.left >= 0 && crop.top >= 0 && crop.left < crop.right && crop.top < crop.bottom &&
                         static_cast<uint32_t>(crop.right) <= width && static_cast<uint32_t>(crop.bottom) <= height;
        if (!no_crop && !crop_fits) {
            if (print_info)
                std::cout << "The crop rectangle does not lie within the " << width << "x" << height << " image, decoding the full image" << std::endl;
            image_decode_params.crop_rectangle = {};
        }
        return image_decode_params;
    }

    /**
     * @brief Gets the channel pitch and sizes.
     *
     * This function gets the channel pitch and sizes based on the specified output format, chroma subsampling,
     * output image, and channel sizes.
     *
     * @param decode_params The decode parameters that specify the output format and crop rectangle.
     * @param subsampling The chroma subsampling.
     * @param widths The array to store the channel widths.
     * @param heights The array to store the channel heights.
     * @param num_channels The number of channels.
     * @param output_image The output image.
     * @param channel_sizes The array to store the channel sizes.
     * @return The channel pitch.
     */
    int GetChannelPitchAndSizes(RocJpegDecodeParams decode_params, RocJpegChromaSubsampling subsampling, uint32_t *widths, uint32_t *heights,
                                uint32_t &num_channels, RocJpegImage &output_image, uint32_t *channel_sizes) {
        
        bool is_roi_valid = false;
        uint32_t roi_width;
        uint32_t roi_height;
        roi_width = decode_params.crop_rectangle.right - decode_params.crop_rectangle.left;
        roi_height = decode_params.crop_rectangle.bottom - decode_params.crop_rectangle.top;
        if (roi_width > 0 && roi_height > 0 && roi_width <= widths[0] && roi_height <= heights[0]) {
            is_roi_valid = true; 
        }
        switch (decode_params.output_format) {
            case ROCJPEG_OUTPUT_NATIVE:
                switch (subsampling) {
                    case ROCJPEG_CSS_444:
                        num_channels = 3;
                        output_image.pitch[2] = output_image.pitch[1] = output_image.pitch[0] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment);
                        channel_sizes[2] = channel_sizes[1] = channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                        break;
                    case ROCJPEG_CSS_440:
                        num_channels = 3;
                        output_image.pitch[2] = output_image.pitch[1] = output_image.pitch[0] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment);
                        channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                        channel_sizes[2] = channel_sizes[1] = output_image.pitch[0] * (is_roi_valid ? align(roi_height >> 1, mem_alignment) : align(heights[0] >> 1, mem_alignment));
                        break;
                    case ROCJPEG_CSS_422:
                        num_channels = 1;
                        output_image.pitch[0] = (is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment)) * 2;
                        channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                        break;
                    case ROCJPEG_CSS_420:
                        num_channels = 2;
                        output_image.pitch[1] = output_image.pitch[0] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment);
                        channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                        channel_sizes[1] = output_image.pitch[1] * (is_roi_valid ? align(roi_height >> 1, mem_alignment) : align(heights[0] >> 1, mem_alignment));
                        break;
                    case ROCJPEG_CSS_400:
                        num_channels = 1;
                        output_image.pitch[0] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment);
                        channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                        break;
                    default:
                        std::cout << "Unknown chroma subsampling!" << std::endl;
                        return EXIT_FAILURE;
                }
                break;
            case ROCJPEG_OUTPUT_YUV_PLANAR:
                if (subsampling == ROCJPEG_CSS_400) {
                    num_channels = 1;
                    output_image.pitch[0] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment);
                    channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                } else {
                    num_channels = 3;
                    output_image.pitch[0] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment);
                    output_image.pitch[1] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[1], mem_alignment);
                    output_image.pitch[2] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[2], mem_alignment);
                    channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                    channel_sizes[1] = output_image.pitch[1] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[1], mem_alignment));
                    channel_sizes[2] = output_image.pitch[2] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[2], mem_alignment));
                }
                break;
            case ROCJPEG_OUTPUT_Y:
                num_channels = 1;
                output_image.pitch[0] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment);
                channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                break;
            case ROCJPEG_OUTPUT_RGB:
                num_channels = 1;
                output_image.pitch[0] = (is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment)) * 3;
                channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                break;
            case ROCJPEG_OUTPUT_RGB_PLANAR:
                num_channels = 3;
                output_image.pitch[2] = output_image.pitch[1] = output_image.pitch[0] = is_roi_valid ? align(roi_width, mem_alignment) : align(widths[0], mem_alignment);
                channel_sizes[2] = channel_sizes[1] = channel_sizes[0] = output_image.pitch[0] * (is_roi_valid ? align(roi_height, mem_alignment) : align(heights[0], mem_alignment));
                break;
            default:
                std::cout << "Unknown output format!" << std::endl;
                return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

    /**
     * @brief Gets the output file extension.
     *
     * This function gets the output file extension based on the specified output format, base file name,
     * image width, image height, and file name for saving.
     *
     * @param output_format The output format.
     * @param base_file_name The base file name.
     * @param image_width The image width.
     * @param image_height The image height.
     * @param file_name_for_saving The string to store the file name for saving.
     */
    void GetOutputFileExt(RocJpegOutputFormat output_format, std::string &base_file_name, uint32_t image_width, uint32_t image_height, RocJpegChromaSubsampling subsampling, std::string &file_name_for_saving) {
        std::string file_extension;
        std::string::size_type const p(base_file_name.find_last_of('.'));
        std::string file_name_no_ext = base_file_name.substr(0, p);
        std::string format_description = "";
        switch (output_format) {
            case ROCJPEG_OUTPUT_NATIVE:
                file_extension = "yuv";
                switch (subsampling) {
                    case ROCJPEG_CSS_444:
                        format_description = "444";
                        break;
                    case ROCJPEG_CSS_440:
                        format_description = "440";
                        break;
                    case ROCJPEG_CSS_422:
                        format_description = "422_yuyv";
                        break;
                    case ROCJPEG_CSS_420:
                        format_description = "nv12";
                        break;
                    case ROCJPEG_CSS_400:
                        format_description = "400";
                        break;
                    default:
                        std::cout << "Unknown chroma subsampling!" << std::endl;
                        return;
                }
                break;
            case ROCJPEG_OUTPUT_YUV_PLANAR:
                file_extension = "yuv";
                format_description = "planar";
                break;
            case ROCJPEG_OUTPUT_Y:
                file_extension = "yuv";
                format_description = "400";
                break;
            case ROCJPEG_OUTPUT_RGB:
                file_extension = "rgb";
                format_description = "packed";
                break;
            case ROCJPEG_OUTPUT_RGB_PLANAR:
                file_extension = "rgb";
                format_description = "planar";
                break;
            default:
                file_extension = "";
                break;
        }
        file_name_for_saving += "//" + file_name_no_ext + "_" + std::to_string(image_width) + "x"
            + std::to_string(image_height) + "_" + format_description + "." + file_extension;
    }

    /**
     * @brief Gets the dimensions of the channels of a decoded image, without the pitch padding.
     *
     * These are the rows that SaveImage writes to a file and that GetImageMd5 covers, channel after channel.
     *
     * @param output_format The output format.
     * @param subsampling The chroma subsampling.
     * @param img_width The image width.
     * @param img_height The image height.
     * @param widths The array to store the width in bytes of each channel, 0 for an unused channel.
     * @param heights The array to store the height of each channel, 0 for an unused channel.
     * @return True if successful, false for an unknown output format or chroma subsampling.
     */
    static bool GetOutputPlaneDims(RocJpegOutputFormat output_format, RocJpegChromaSubsampling subsampling, uint32_t img_width, uint32_t img_height,
                                   uint32_t *widths, uint32_t *heights) {
        std::fill_n(widths, ROCJPEG_MAX_COMPONENT, 0u);
        std::fill_n(heights, ROCJPEG_MAX_COMPONENT, 0u);
        switch (output_format) {
            case ROCJPEG_OUTPUT_NATIVE:
                switch (subsampling) {
                    case ROCJPEG_CSS_444:
                        widths[2] = widths[1] = widths[0] = img_width;
                        heights[2] = heights[1] = heights[0] = img_height;
                        break;
                    case ROCJPEG_CSS_440:
                        widths[2] = widths[1] = widths[0] = img_width;
                        heights[0] = img_height;
                        heights[2] = heights[1] = img_height >> 1;
                        break;
                    case ROCJPEG_CSS_422:
                        widths[0] = img_width * 2;
                        heights[0] = img_height;
                        break;
                    case ROCJPEG_CSS_420:
                        widths[1] = widths[0] = img_width;
                        heights[0] = img_height;
                        heights[1] = img_height >> 1;
                        break;
                    case ROCJPEG_CSS_400:
                        widths[0] = img_width;
                        heights[0] = img_height;
                        break;
                    default:
                        std::cout << "Unknown chroma subsampling!" << std::endl;
                        return false;
                }
                break;
            case ROCJPEG_OUTPUT_YUV_PLANAR:
                // Unlike the native chroma planes, the planar ones include the last chroma column or row of an odd image
                // width or height, so their subsampled dimensions are rounded up.
                switch (subsampling) {
                    case ROCJPEG_CSS_444:
                        widths[2] = widths[1] = widths[0] = img_width;
                        heights[2] = heights[1] = heights[0] = img_height;
                        break;
                    case ROCJPEG_CSS_440:
                        widths[2] = widths[1] = widths[0] = img_width;
                        heights[0] = img_height;
                        heights[2] = heights[1] = (img_height + 1) >> 1;
                        break;
                    case ROCJPEG_CSS_422:
                        widths[0] = img_width;
                        widths[2] = widths[1] = (widths[0] + 1) >> 1;
                        heights[2] = heights[1] = heights[0] = img_height;
                        break;
                    case ROCJPEG_CSS_420:
                        widths[0] = img_width;
                        widths[2] = widths[1] = (widths[0] + 1) >> 1;
                        heights[0] = img_height;
                        heights[2] = heights[1] = (img_height + 1) >> 1;
                        break;
                    case ROCJPEG_CSS_400:
                        widths[0] = img_width;
                        heights[0] = img_height;
                        break;
                    default:
                        std::cout << "Unknown chroma subsampling!" << std::endl;
                        return false;
                }
                break;
            case ROCJPEG_OUTPUT_Y:
                widths[0] = img_width;
                heights[0] = img_height;
                break;
            case ROCJPEG_OUTPUT_RGB:
                widths[0] = img_width * 3;
                heights[0] = img_height;
                break;
            case ROCJPEG_OUTPUT_RGB_PLANAR:
                widths[2] = widths[1] = widths[0] = img_width;
                heights[2] = heights[1] = heights[0] = img_height;
                break;
            default:
                std::cout << "Unknown output format!" << std::endl;
                return false;
        }
        return true;
    }

    /**
     * @brief Saves the image.
     *
     * This function saves the image to the specified output file name based on the output image, image width,
     * image height, chroma subsampling, and output format.
     *
     * @param output_file_name The output file name.
     * @param output_image The output image.
     * @param img_width The image width.
     * @param img_height The image height.
     * @param subsampling The chroma subsampling.
     * @param output_format The output format.
     */
    void SaveImage(std::string output_file_name, RocJpegImage *output_image, uint32_t img_width, uint32_t img_height,
                   RocJpegChromaSubsampling subsampling, RocJpegOutputFormat output_format) {
        uint8_t *hst_ptr = nullptr;
        FILE *fp;
        hipError_t hip_status = hipSuccess;

        if (output_image == nullptr || output_image->channel[0] == nullptr || output_image->pitch[0] == 0) {
            return;
        }

        uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t aliged_heights[ROCJPEG_MAX_COMPONENT] = {};

        if (!GetOutputPlaneDims(output_format, subsampling, img_width, img_height, widths, heights)) {
            return;
        }

        aliged_heights[0] = align(heights[0], mem_alignment);
        aliged_heights[1] = align(heights[1], mem_alignment);
        aliged_heights[2] = align(heights[2], mem_alignment);
        uint32_t channel0_size = output_image->pitch[0] * aliged_heights[0];
        uint32_t channel1_size = output_image->pitch[1] * aliged_heights[1];
        uint32_t channel2_size = output_image->pitch[2] * aliged_heights[2];

        uint32_t output_image_size = channel0_size + channel1_size + channel2_size;

        if (hst_ptr == nullptr) {
            hst_ptr = new uint8_t [output_image_size];
        }

        CHECK_HIP(hipMemcpyDtoH((void *)hst_ptr, output_image->channel[0], channel0_size));

        uint8_t *tmp_hst_ptr = hst_ptr;
        fp = fopen(output_file_name.c_str(), "wb");
        if (fp) {
            // write channel0
            if (widths[0] == output_image->pitch[0] && heights[0] == aliged_heights[0]) {
                fwrite(hst_ptr, 1, channel0_size, fp);
            } else {
                for (int i = 0; i < heights[0]; i++) {
                    fwrite(tmp_hst_ptr, 1, widths[0], fp);
                    tmp_hst_ptr += output_image->pitch[0];
                }
            }
            // write channel1
            if (channel1_size != 0 && output_image->channel[1] != nullptr) {
                uint8_t *channel1_hst_ptr = hst_ptr + channel0_size;
                CHECK_HIP(hipMemcpyDtoH((void *)channel1_hst_ptr, output_image->channel[1], channel1_size));
                if (widths[1] == output_image->pitch[1] && heights[1] == aliged_heights[1]) {
                    fwrite(channel1_hst_ptr, 1, channel1_size, fp);
                } else {
                    for (int i = 0; i < heights[1]; i++) {
                        fwrite(channel1_hst_ptr, 1, widths[1], fp);
                        channel1_hst_ptr += output_image->pitch[1];
                    }
                }
            }
            // write channel2
            if (channel2_size != 0 && output_image->channel[2] != nullptr) {
                uint8_t *channel2_hst_ptr = hst_ptr + channel0_size + channel1_size;
                CHECK_HIP(hipMemcpyDtoH((void *)channel2_hst_ptr, output_image->channel[2], channel2_size));
                if (widths[2] == output_image->pitch[2] && heights[2] == aliged_heights[2]) {
                    fwrite(channel2_hst_ptr, 1, channel2_size, fp);
                } else {
                    for (int i = 0; i < heights[2]; i++) {
                        fwrite(channel2_hst_ptr, 1, widths[2], fp);
                        channel2_hst_ptr += output_image->pitch[2];
                    }
                }
            }
            fclose(fp);
        }

        if (hst_ptr != nullptr) {
            delete [] hst_ptr;
            hst_ptr = nullptr;
            tmp_hst_ptr = nullptr;
        }
    }

    /**
     * @brief Gets the name of an output format, as the -fmt option takes it.
     *
     * @param output_format The output format.
     * @return The name of the output format.
     */
    static std::string GetOutputFormatName(RocJpegOutputFormat output_format) {
        switch (output_format) {
            case ROCJPEG_OUTPUT_NATIVE:
                return "native";
            case ROCJPEG_OUTPUT_YUV_PLANAR:
                return "yuv_planar";
            case ROCJPEG_OUTPUT_Y:
                return "y";
            case ROCJPEG_OUTPUT_RGB:
                return "rgb";
            case ROCJPEG_OUTPUT_RGB_PLANAR:
                return "rgb_planar";
            default:
                return "unknown";
        }
    }

    /**
     * @brief Computes the MD5 digest of a decoded image.
     *
     * The digest covers the bytes that SaveImage writes for the image: the rows of each channel without the pitch
     * padding, channel after channel. So it equals the MD5 checksum of the file that the -o option writes for the image.
     * The sample must be built with MD5 support (ENABLE_MD5=1); otherwise this function fails.
     *
     * @param output_image The output image.
     * @param img_width The image width.
     * @param img_height The image height.
     * @param subsampling The chroma subsampling.
     * @param output_format The output format.
     * @param md5_digest The string to store the digest in, as 32 lowercase hexadecimal digits.
     * @return True if successful, false otherwise.
     */
    static bool GetImageMd5(const RocJpegImage *output_image, uint32_t img_width, uint32_t img_height, RocJpegChromaSubsampling subsampling,
                            RocJpegOutputFormat output_format, std::string &md5_digest) {
#if defined(ENABLE_MD5) && ENABLE_MD5
        uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};
        if (output_image == nullptr || !GetOutputPlaneDims(output_format, subsampling, img_width, img_height, widths, heights)) {
            return false;
        }
        MD5Generator md5_generator;
        if (!md5_generator.InitMd5()) {
            return false;
        }
        std::vector<uint8_t> hst_buf;
        for (int i = 0; i < ROCJPEG_MAX_COMPONENT; i++) {
            if (widths[i] == 0 || heights[i] == 0) {
                continue;
            }
            if (output_image->channel[i] == nullptr || output_image->pitch[i] < widths[i]) {
                std::cerr << "ERROR: channel " << i << " of the output image is missing or its pitch is less than its width" << std::endl;
                return false;
            }
            hst_buf.resize(static_cast<size_t>(widths[i]) * heights[i]);
            hipError_t hip_status = hipMemcpy2D(hst_buf.data(), widths[i], output_image->channel[i], output_image->pitch[i],
                                                widths[i], heights[i], hipMemcpyDeviceToHost);
            if (hip_status != hipSuccess) {
                std::cerr << "ERROR: hipMemcpy2D failed! (" << hipGetErrorName(hip_status) << ")" << std::endl;
                return false;
            }
            md5_generator.UpdateMd5ForHostBuffer(hst_buf.data(), hst_buf.size());
        }
        uint8_t *digest;
        md5_generator.FinalizeMd5(&digest);
        std::ostringstream digest_str;
        for (int i = 0; i < 16; i++) {
            digest_str << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(digest[i]);
        }
        md5_digest = digest_str.str();
        return true;
#else
        std::cerr << "ERROR: this build of the sample does not support MD5 digests; they need the FFmpeg development libraries "
                     "and share/rocjpeg/test/utils/md5.h when the sample is built" << std::endl;
        return false;
#endif
    }

    /**
     * @brief Clears the channels of an output image.
     *
     * Before an MD5 check, a sample clears its reused output buffers, so that an image whose output is not written
     * cannot match with the data of an image decoded earlier into the same buffers.
     *
     * @param output_image The output image.
     * @param num_channels The number of channels.
     * @param channel_sizes The size in bytes of each channel.
     */
    static void ClearOutputImage(RocJpegImage *output_image, uint32_t num_channels, const uint32_t *channel_sizes) {
        for (uint32_t i = 0; i < num_channels; i++) {
            CHECK_HIP(hipMemset(output_image->channel[i], 0, channel_sizes[i]));
        }
        // Wait for the clears, so that they complete before the decode writes the image, whatever stream it uses.
        CHECK_HIP(hipStreamSynchronize(nullptr));
    }

private:
    static const int mem_alignment = 16;
    /**
     * @brief Shows the help message and exits.
     *
     * This function shows the help message and exits the program.
     *
     * @param option The option to display in the help message (optional).
     * @param show_threads Flag indicating whether to show the number of threads in the help message.
     */
    static void ShowHelpAndExit(const char *option = nullptr, bool show_threads = false, bool show_batch_size = false, bool show_iterations = false, bool show_md5 = false) {
        std::cout  << "Options:\n"
        "-i     [input path] - input path to a single JPEG image or a directory containing JPEG images - [required]\n"
        "-be    [backend] - select rocJPEG backend (0 for hardware-accelerated JPEG decoding using VCN,\n"
        "                                           1 for hybrid JPEG decoding using CPU and GPU HIP kernels (currently not supported)) [optional - default: 0]\n"
        "-fmt   [output format] - select rocJPEG output format for decoding, one of the [native, yuv_planar, y, rgb, rgb_planar] - [optional - default: native]\n"
        "-o     [output path] - path to an output file or a path to an existing directory - write decoded images to a file or an existing directory based on selected output format - [optional]\n"
        "-crop  [crop rectangle] - crop rectangle for output in a comma-separated format: left,top,right,bottom - [optional]\n"
        "-d     [device id] - specify the GPU device id for the desired device (use 0 for the first device, 1 for the second device, and so on) [optional - default: 0]\n";
        if (show_threads) {
            std::cout << "-t     [threads] - number of threads (<= 64) for parallel JPEG decoding - [optional - default: 1]\n";
        }
        if (show_batch_size) {
            std::cout << "-b     [batch_size] - decode images from input by batches of a specified size - [optional - default: 1]\n";
        }
        if (show_iterations) {
            std::cout << "-n     [iterations] - number of decode iterations per image - [optional - default: 1]\n";
        }
        if (show_md5) {
            std::cout << "-md5   - generate the MD5 digest of each decoded image; needs FFmpeg - [optional]\n"
            "-md5_check [MD5 path] - generate the MD5 digest of each decoded image and compare it to the reference digest in an MD5 file; needs FFmpeg.\n"
            "                        [MD5 path] is the MD5 file of a single input image, or a directory with an MD5 file for each image\n"
            "                        named <image name>_<output format>.md5, for example mug_420_native.md5 for mug_420.jpg - [optional]\n";
        }
        exit(0);
    }
    /**
     * @brief Aligns a value to a specified alignment.
     *
     * This function takes a value and aligns it to the specified alignment. It returns the aligned value.
     *
     * @param value The value to be aligned.
     * @param alignment The alignment value.
     * @return The aligned value.
     */
    static inline int align(int value, int alignment) {
        return (value + alignment - 1) & ~(alignment - 1);
    }
};

/**
 * @class RocJpegMd5Checker
 * @brief Generates the MD5 digests of decoded images for the -md5 and -md5_check options and compares them to reference digests.
 *
 * With -md5_check, the reference digest of an image is read from the -md5_check path or, if the path is a directory, from the
 * file in it named <image name>_<output format>.md5, where <image name> is the JPEG file name without its extension, as in
 * the name of the -o output file, and <output format> is the -fmt name of the output format, for example mug_420_native.md5
 * for mug_420.jpg. The file holds the
 * digest as 32 hexadecimal digits at the start of its first line, as md5sum writes it. CheckImage can be called from several
 * threads.
 */
class RocJpegMd5Checker {
public:
    /**
     * @brief Constructs the checker.
     *
     * @param md5_check_path The reference MD5 file or directory of reference MD5 files (-md5_check), or an empty string
     *                       to only print the digests (-md5).
     */
    explicit RocJpegMd5Checker(const std::string &md5_check_path) : md5_check_path_(md5_check_path) {}

    /**
     * @brief Generates and prints the MD5 digest of a decoded image and, with -md5_check, compares it to its reference digest.
     *
     * The image fails the check if its digest cannot be generated or, with -md5_check, if its reference digest cannot be
     * read or differs from its digest. Finish reports the result of the check.
     *
     * @param output_image The output image.
     * @param img_width The image width.
     * @param img_height The image height.
     * @param subsampling The chroma subsampling.
     * @param output_format The output format.
     * @param image_file_path The path of the JPEG file.
     */
    void CheckImage(const RocJpegImage *output_image, uint32_t img_width, uint32_t img_height, RocJpegChromaSubsampling subsampling,
                    RocJpegOutputFormat output_format, const std::string &image_file_path) {
        // Name the image as the samples name its -o output file: its file name is the path after the last '/' or '\',
        // and its name is the file name without its extension.
        const std::string image_file_name = image_file_path.substr(image_file_path.find_last_of("/\\") + 1);
        const std::string image_name = image_file_name.substr(0, image_file_name.find_last_of('.'));
        std::string md5_digest;
        bool passed = RocJpegUtils::GetImageMd5(output_image, img_width, img_height, subsampling, output_format, md5_digest);
        // Print the messages of an image at once, so that the output of other threads cannot split them.
        std::ostringstream messages;
        std::ostringstream errors;
        std::string ref_md5_file_name;
        if (!passed) {
            errors << "ERROR: Failed to generate the MD5 digest of the decoded image: " << image_file_name << std::endl;
        } else {
            messages << "MD5 message digest: " << md5_digest << "  " << image_file_name << std::endl;
            if (!md5_check_path_.empty()) {
                std::string ref_md5_file_path = md5_check_path_;
                if (fs::is_directory(md5_check_path_)) {
                    ref_md5_file_name = image_name + "_" + RocJpegUtils::GetOutputFormatName(output_format) + ".md5";
                    ref_md5_file_path = (fs::path(md5_check_path_) / ref_md5_file_name).string();
                }
                std::string ref_md5_digest;
                if (!ReadReferenceMd5(ref_md5_file_path, ref_md5_digest, errors)) {
                    passed = false;
                } else if (md5_digest == ref_md5_digest) {
                    messages << "MD5 digest matches the reference MD5 digest: " << ref_md5_digest << std::endl;
                } else {
                    messages << "MD5 digest does not match the reference MD5 digest: " << ref_md5_digest << " in " << ref_md5_file_path << std::endl;
                    passed = false;
                }
            }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        std::cout << messages.str() << std::flush;
        std::cerr << errors.str() << std::flush;
        if (passed) {
            num_passed_++;
        } else {
            num_failed_++;
        }
        if (!ref_md5_file_name.empty()) {
            checked_ref_md5_file_names_.insert(ref_md5_file_name);
        }
    }

    /**
     * @brief Prints the result of the MD5 check and returns whether it passed.
     *
     * The check fails if the digest of an image cannot be generated. With -md5_check, it also fails if an image fails its
     * check, if an image was skipped, or if no image was checked, and, for a directory of images and a directory of reference
     * MD5 files, if a reference MD5 file for the output format was not checked, for example because its image is missing.
     *
     * @param num_skipped_images The number of images that were skipped instead of decoded.
     * @param is_dir Whether the input path is a directory of images.
     * @param output_format The output format.
     * @return True if the check passed, false otherwise.
     */
    bool Finish(uint64_t num_skipped_images, bool is_dir, RocJpegOutputFormat output_format) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (md5_check_path_.empty()) {
            if (num_failed_ != 0) {
                std::cerr << "ERROR: The MD5 digests of " << num_failed_ << " decoded images could not be generated" << std::endl;
            }
            return num_failed_ == 0;
        }
        uint64_t num_unchecked_ref_md5_files = 0;
        if (is_dir && fs::is_directory(md5_check_path_)) {
            const std::string suffix = "_" + RocJpegUtils::GetOutputFormatName(output_format) + ".md5";
            for (const auto &entry : fs::directory_iterator(md5_check_path_)) {
                const std::string file_name = entry.path().filename().string();
                if (fs::is_regular_file(entry) && file_name.size() > suffix.size() &&
                    file_name.compare(file_name.size() - suffix.size(), suffix.size(), suffix) == 0 &&
                    checked_ref_md5_file_names_.count(file_name) == 0) {
                    num_unchecked_ref_md5_files++;
                }
            }
        }
        bool passed = num_failed_ == 0 && num_passed_ != 0 && num_skipped_images == 0 && num_unchecked_ref_md5_files == 0;
        std::cout << "MD5 check " << (passed ? "passed" : "failed") << ": " << num_passed_ << " of " << num_passed_ + num_failed_
                  << " decoded images match the reference MD5 digests" << std::endl;
        if (num_skipped_images != 0) {
            std::cout << "MD5 check: " << num_skipped_images << " skipped images were not checked" << std::endl;
        }
        if (num_unchecked_ref_md5_files != 0) {
            std::cout << "MD5 check: " << num_unchecked_ref_md5_files << " reference MD5 files in " << md5_check_path_
                      << " were not checked" << std::endl;
        }
        return passed;
    }

private:
    /**
     * @brief Reads a reference MD5 digest: 32 hexadecimal digits at the start of the first line of a file.
     *
     * @param ref_md5_file_path The reference MD5 file.
     * @param ref_md5_digest The string to store the digest in, in lowercase.
     * @param errors The stream to write an error message to.
     * @return True if successful, false otherwise.
     */
    static bool ReadReferenceMd5(const std::string &ref_md5_file_path, std::string &ref_md5_digest, std::ostream &errors) {
        std::ifstream ref_md5_file(ref_md5_file_path);
        if (!ref_md5_file.is_open() || !std::getline(ref_md5_file, ref_md5_digest)) {
            errors << "ERROR: Cannot read the reference MD5 file: " << ref_md5_file_path << std::endl;
            return false;
        }
        ref_md5_digest = ref_md5_digest.substr(0, 32);
        std::transform(ref_md5_digest.begin(), ref_md5_digest.end(), ref_md5_digest.begin(), [](unsigned char c) { return std::tolower(c); });
        if (ref_md5_digest.size() != 32 || !std::all_of(ref_md5_digest.begin(), ref_md5_digest.end(), [](unsigned char c) { return std::isxdigit(c); })) {
            errors << "ERROR: The reference MD5 file does not start with a 32-digit hexadecimal MD5 digest: " << ref_md5_file_path << std::endl;
            return false;
        }
        return true;
    }

    std::string md5_check_path_;
    std::mutex mutex_;
    uint64_t num_passed_ = 0;
    uint64_t num_failed_ = 0;
    std::set<std::string> checked_ref_md5_file_names_;
};

class ThreadPool {
    public:
        ThreadPool(int nthreads) : shutdown_(false) {
            // Create the specified number of threads
            threads_.reserve(nthreads);
            for (int i = 0; i < nthreads; ++i)
                threads_.emplace_back(std::bind(&ThreadPool::ThreadEntry, this, i));
        }

        ~ThreadPool() {}

        void JoinThreads() {
            {
                // Unblock any threads and tell them to stop
                std::unique_lock<std::mutex> lock(mutex_);
                shutdown_ = true;
                cond_var_.notify_all();
            }

            // Wait for all threads to stop
            for (auto& thread : threads_)
                thread.join();
        }

        void ExecuteJob(std::function<void()> func) {
            // Place a job on the queue and unblock a thread
            std::unique_lock<std::mutex> lock(mutex_);
            decode_jobs_queue_.emplace(std::move(func));
            cond_var_.notify_one();
        }

    protected:
        void ThreadEntry(int i) {
            std::function<void()> execute_decode_job;

            while (true) {
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    cond_var_.wait(lock, [&] {return shutdown_ || !decode_jobs_queue_.empty();});
                    if (decode_jobs_queue_.empty()) {
                        // No jobs to do; shutting down
                        return;
                    }

                    execute_decode_job = std::move(decode_jobs_queue_.front());
                    decode_jobs_queue_.pop();
                }

                // Execute the decode job without holding any locks
                execute_decode_job();
            }
        }

        std::mutex mutex_;
        std::condition_variable cond_var_;
        bool shutdown_;
        std::queue<std::function<void()>> decode_jobs_queue_;
        std::vector<std::thread> threads_;
};
#endif //ROC_JPEG_SAMPLES_COMMON