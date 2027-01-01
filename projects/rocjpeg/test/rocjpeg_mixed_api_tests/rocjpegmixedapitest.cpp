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

/*
 * Decodes the same images on one rocJPEG handle with rocJpegDecode, rocJpegDecodeAsync, rocJpegDecodeBatched, and
 * rocJpegDecodeBatchedAsync, mixed in one sequence: a large batch, then every image alone, then batches that shrink and
 * grow, then single asynchronous decodes that are still pending when a batch is submitted. A handle keeps the GPU
 * memory of earlier decodes for reuse, so each decode in the sequence can run on memory that an earlier, differently
 * sized decode left behind. The outputs alternate between RGB and Y, so that the images of a batch need memory in
 * several formats: one for the RGB outputs, and one for each chroma subsampling of the Y outputs. Every output is
 * compared to a reference decoded with rocJpegDecode on a separate handle.
 */

#include <hip/hip_runtime_api.h>
#include <rocjpeg/rocjpeg.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#define CHECK_HIP(call)                                                                                          \
    do {                                                                                                         \
        hipError_t hip_status = (call);                                                                          \
        if (hip_status != hipSuccess) {                                                                          \
            std::cerr << "HIP failure: " << hipGetErrorString(hip_status) << " at " << __FILE__ << ":" << __LINE__ \
                      << std::endl;                                                                              \
            std::exit(EXIT_FAILURE);                                                                             \
        }                                                                                                        \
    } while (0)

#define CHECK_ROCJPEG(call)                                                                                      \
    do {                                                                                                         \
        RocJpegStatus rocjpeg_status = (call);                                                                   \
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {                                                          \
            std::cerr << #call << " returned " << rocJpegGetErrorName(rocjpeg_status) << " at " << __FILE__ << ":" \
                      << __LINE__ << std::endl;                                                                  \
            std::exit(EXIT_FAILURE);                                                                             \
        }                                                                                                        \
    } while (0)

namespace {

struct Image {
    std::string path;
    std::vector<uint8_t> data;
    RocJpegStreamHandle stream = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t reference_digests[2] = {};  // indexed by output kind
};

// The two output formats the test decodes to, alternating from output to output.
constexpr int kNumOutputKinds = 2;
const RocJpegOutputFormat kOutputFormats[kNumOutputKinds] = {ROCJPEG_OUTPUT_RGB, ROCJPEG_OUTPUT_Y};

// The output of one image of a decode call.
struct Output {
    int kind = 0;
    void *buffer = nullptr;
    size_t size = 0;
    RocJpegImage image = {};
    RocJpegDecodeParams params = {};
};

uint64_t Fnv1a(const std::vector<uint8_t> &bytes) {
    uint64_t hash = 1469598103934665603ull;
    for (uint8_t byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ull;
    }
    return hash;
}

// Allocates the output of an image in the format of the output kind (an index of kOutputFormats, taken modulo
// kNumOutputKinds), filled with a pattern that a decode must overwrite.
void AllocateOutput(const Image &image, size_t kind, Output &output) {
    output.kind = static_cast<int>(kind % kNumOutputKinds);
    const uint32_t bytes_per_pixel = kOutputFormats[output.kind] == ROCJPEG_OUTPUT_RGB ? 3 : 1;
    output.size = static_cast<size_t>(image.width) * bytes_per_pixel * image.height;
    CHECK_HIP(hipMalloc(&output.buffer, output.size));
    CHECK_HIP(hipMemset(output.buffer, 0xA5, output.size));
    output.image = {};
    output.image.channel[0] = static_cast<uint8_t *>(output.buffer);
    output.image.pitch[0] = image.width * bytes_per_pixel;
    output.params = {};
    output.params.output_format = kOutputFormats[output.kind];
}

// Returns the digest of the output and frees it.
uint64_t TakeDigest(Output &output) {
    std::vector<uint8_t> host(output.size);
    CHECK_HIP(hipMemcpy(host.data(), output.buffer, output.size, hipMemcpyDeviceToHost));
    CHECK_HIP(hipFree(output.buffer));
    output.buffer = nullptr;
    return Fnv1a(host);
}

int num_compared = 0;
int num_mismatches = 0;

void Compare(const char *step, const Image &image, Output &output) {
    num_compared++;
    const int kind = output.kind;
    if (TakeDigest(output) != image.reference_digests[kind]) {
        num_mismatches++;
        std::cerr << "Mismatch in " << step << ": " << image.path << ", output format " << kOutputFormats[kind]
                  << std::endl;
    }
}

// A batch of images and their outputs, ready for rocJpegDecodeBatched or rocJpegDecodeBatchedAsync.
struct Batch {
    std::vector<const Image *> images;
    std::vector<RocJpegStreamHandle> streams;
    std::vector<Output> outputs;
    std::vector<RocJpegImage> destinations;
    std::vector<RocJpegDecodeParams> params;

    // Takes count images starting at first, wrapping around the end of the list, so a batch can hold an image twice.
    // The output kinds alternate, starting with first_kind.
    Batch(const std::vector<Image> &all, size_t first, size_t count, size_t first_kind)
        : outputs(count), destinations(count), params(count) {
        for (size_t i = 0; i < count; i++) {
            const Image &image = all[(first + i) % all.size()];
            images.push_back(&image);
            streams.push_back(image.stream);
            AllocateOutput(image, first_kind + i, outputs[i]);
            destinations[i] = outputs[i].image;
            params[i] = outputs[i].params;
        }
    }
    int Size() const { return static_cast<int>(images.size()); }
    void CompareAll(const char *step) {
        for (size_t i = 0; i < images.size(); i++) {
            Compare(step, *images[i], outputs[i]);
        }
    }
};

void DecodeBatched(RocJpegHandle handle, const std::vector<Image> &images, size_t first, size_t count, size_t first_kind,
                   const char *step) {
    Batch batch(images, first, count, first_kind);
    CHECK_ROCJPEG(rocJpegDecodeBatched(handle, batch.streams.data(), batch.Size(), batch.params.data(),
                                       batch.destinations.data()));
    batch.CompareAll(step);
}

void ShowHelp() {
    std::cout << "Usage: rocjpegmixedapitest -i <path to a JPEG file or a folder of JPEG files> [-d <device id>] "
                 "[-r <rounds>]"
              << std::endl
              << "  -i  a JPEG file, or a folder whose .jpg and .jpeg files are decoded" << std::endl
              << "  -d  GPU device ID (default 0)" << std::endl
              << "  -r  number of times to run the decode sequence on the same handle (default 2)" << std::endl;
}

}  // namespace

int main(int argc, char **argv) {
    std::string input_path;
    int device_id = 0;
    int num_rounds = 2;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if ((arg == "-i" || arg == "-d" || arg == "-r") && i + 1 < argc) {
            std::string value = argv[++i];
            if (arg == "-i") {
                input_path = value;
            } else if (arg == "-d") {
                device_id = std::atoi(value.c_str());
            } else {
                num_rounds = std::atoi(value.c_str());
            }
        } else {
            ShowHelp();
            return EXIT_FAILURE;
        }
    }
    if (input_path.empty() || num_rounds < 1) {
        ShowHelp();
        return EXIT_FAILURE;
    }

    std::vector<std::string> paths;
    if (std::filesystem::is_directory(input_path)) {
        for (const auto &entry : std::filesystem::directory_iterator(input_path)) {
            std::string extension = entry.path().extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (entry.is_regular_file() && (extension == ".jpg" || extension == ".jpeg")) {
                paths.push_back(entry.path().string());
            }
        }
        std::sort(paths.begin(), paths.end());
    } else {
        paths.push_back(input_path);
    }

    CHECK_HIP(hipSetDevice(device_id));
    RocJpegHandle reference_handle = nullptr;
    CHECK_ROCJPEG(rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, device_id, &reference_handle));
    std::vector<Image> images;
    images.reserve(paths.size());
    for (const std::string &path : paths) {
        Image image;
        image.path = path;
        std::ifstream file(path, std::ios::binary);
        image.data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        if (image.data.empty()) {
            std::cerr << "Cannot read " << path << std::endl;
            return EXIT_FAILURE;
        }
        CHECK_ROCJPEG(rocJpegStreamCreate(&image.stream));
        // Skip the JPEGs that rocJPEG does not parse, such as progressive and 4:1:1 ones.
        RocJpegStatus parse_status = rocJpegStreamParse(image.data.data(), image.data.size(), image.stream);
        if (parse_status != ROCJPEG_STATUS_SUCCESS) {
            std::cout << "Skipping " << path << ": rocJpegStreamParse returned " << rocJpegGetErrorName(parse_status)
                      << std::endl;
            CHECK_ROCJPEG(rocJpegStreamDestroy(image.stream));
            continue;
        }
        uint8_t num_components;
        RocJpegChromaSubsampling subsampling;
        uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};
        CHECK_ROCJPEG(rocJpegGetImageInfo(reference_handle, image.stream, &num_components, &subsampling, widths, heights));
        image.width = widths[0];
        image.height = heights[0];
        // The references: single decodes on a handle that decodes nothing else.
        bool supported = true;
        for (int kind = 0; kind < kNumOutputKinds && supported; kind++) {
            Output output;
            AllocateOutput(image, kind, output);
            RocJpegStatus status = rocJpegDecode(reference_handle, image.stream, &output.params, &output.image);
            if (status == ROCJPEG_STATUS_JPEG_NOT_SUPPORTED) {
                std::cout << "Skipping " << path << ": not supported on this device" << std::endl;
                CHECK_HIP(hipFree(output.buffer));
                supported = false;
                break;
            }
            CHECK_ROCJPEG(status);
            image.reference_digests[kind] = TakeDigest(output);
        }
        if (!supported) {
            CHECK_ROCJPEG(rocJpegStreamDestroy(image.stream));
            continue;
        }
        images.push_back(std::move(image));
    }
    CHECK_ROCJPEG(rocJpegDestroy(reference_handle));
    if (images.empty()) {
        std::cerr << "No image to decode in " << input_path << std::endl;
        return EXIT_FAILURE;
    }

    const size_t num_images = images.size();
    RocJpegHandle handle = nullptr;
    CHECK_ROCJPEG(rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, device_id, &handle));
    for (int round = 0; round < num_rounds; round++) {
        // 1. All the images in one batch.
        DecodeBatched(handle, images, 0, num_images, round, "large batch");

        // 2. Every image alone.
        for (size_t i = 0; i < num_images; i++) {
            const Image &image = images[i];
            Output output;
            AllocateOutput(image, round + i, output);
            CHECK_ROCJPEG(rocJpegDecode(handle, image.stream, &output.params, &output.image));
            Compare("single decode", image, output);
        }

        // 3. Batches that shrink and grow, over shifting runs of the images. Batches larger than the number of images
        //    repeat images.
        const size_t batch_sizes[] = {1, 2, 3, 5, 8, 13, 21, 40, 41, 64, 80, 7, 1, 33};
        size_t first = 0;
        size_t first_kind = round;
        for (size_t batch_size : batch_sizes) {
            DecodeBatched(handle, images, first, batch_size, first_kind++, "shrinking and growing batches");
            first = (first + 11) % num_images;
        }

        // 4. An asynchronous single decode pending while an asynchronous batch of all the images is submitted, then
        //    both synchronized, in either order.
        for (int order = 0; order < 2; order++) {
            const Image &single = images[(round * 7 + order * 3) % num_images];
            Output output;
            AllocateOutput(single, round + order, output);
            CHECK_ROCJPEG(rocJpegDecodeAsync(handle, single.stream, &output.params, &output.image));
            Batch batch(images, 0, num_images, round + order);
            CHECK_ROCJPEG(rocJpegDecodeBatchedAsync(handle, batch.streams.data(), batch.Size(), batch.params.data(),
                                                    batch.destinations.data()));
            if (order == 0) {
                CHECK_ROCJPEG(rocJpegDecodeSync(handle, &output.image));
            }
            CHECK_ROCJPEG(rocJpegDecodeBatchedSync(handle, batch.destinations.data(), batch.Size()));
            if (order == 1) {
                CHECK_ROCJPEG(rocJpegDecodeSync(handle, &output.image));
            }
            Compare("asynchronous single decode", single, output);
            batch.CompareAll("asynchronous batch");
        }

        // 5. Several asynchronous single decodes pending while a small asynchronous batch is submitted, then the
        //    single decodes synchronized before the batch.
        const size_t num_singles = std::min<size_t>(6, num_images);
        std::vector<Output> outputs(num_singles);
        for (size_t i = 0; i < num_singles; i++) {
            AllocateOutput(images[i], round + i, outputs[i]);
            CHECK_ROCJPEG(rocJpegDecodeAsync(handle, images[i].stream, &outputs[i].params, &outputs[i].image));
        }
        Batch batch(images, num_singles % num_images, std::min<size_t>(5, num_images), round);
        CHECK_ROCJPEG(rocJpegDecodeBatchedAsync(handle, batch.streams.data(), batch.Size(), batch.params.data(),
                                                batch.destinations.data()));
        for (size_t i = 0; i < num_singles; i++) {
            CHECK_ROCJPEG(rocJpegDecodeSync(handle, &outputs[i].image));
            Compare("asynchronous single decodes", images[i], outputs[i]);
        }
        CHECK_ROCJPEG(rocJpegDecodeBatchedSync(handle, batch.destinations.data(), batch.Size()));
        batch.CompareAll("asynchronous batch with single decodes pending");
    }
    CHECK_ROCJPEG(rocJpegDestroy(handle));
    for (Image &image : images) {
        CHECK_ROCJPEG(rocJpegStreamDestroy(image.stream));
    }

    std::cout << num_compared << " outputs of " << num_images << " images compared, " << num_mismatches
              << " mismatches" << std::endl;
    if (num_mismatches > 0) {
        std::cout << "Test Failed!" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "Test Passed!" << std::endl;
    return EXIT_SUCCESS;
}
