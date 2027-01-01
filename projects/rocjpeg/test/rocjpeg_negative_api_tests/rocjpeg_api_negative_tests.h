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
#ifndef ROCJPEG_API_NEGATIVE_TESTS_H
#define ROCJPEG_API_NEGATIVE_TESTS_H

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <rocjpeg/rocjpeg.h>

/**
 * @class RocJpegApiNegativeTests
 * @brief A class to perform negative API tests for the rocJPEG library.
 *
 * This class contains a set of test cases designed to validate the behavior
 * of the rocJPEG library when invalid or unexpected inputs are provided.
 * It ensures the robustness and error handling capabilities of the library.
 *
 * It also checks that the YUV planar output writes each plane with its own
 * pitch (TestPlanarChromaPitches): with U and V pitches that differ, every
 * plane must hold the same rows as with pitches equal to the plane widths, and
 * nothing may be written past a plane.
 *
 * In addition to the hand-written negative scenarios, the class hosts a fuzz
 * target for rocJpegStreamParse (TestStreamParseFuzz). The fuzz target derives
 * malformed streams from embedded valid JPEGs and checks two properties on
 * every one of them: the parser must not read out of bounds (observable under
 * a sanitizer build), and a stream the parser accepts must actually describe a
 * decodable image. The second property is what catches over-acceptance, which
 * a corpus of valid images alone can never detect.
 *
 * The crop regression test (TestCropMatchesFullDecode) decodes 64x64 4:2:0,
 * 4:2:2 and 4:4:0 images in every output format, in full and with crop
 * rectangles whose left or top edge is odd, and checks that each crop matches
 * the same region of the full decode. It is skipped when the decoder crops
 * while decoding (hw_roi_decode in RocJpegDecodeCaps).
 *
 * TestComponentIdentifiers relabels the components of 64x64 4:2:0 and 4:2:2
 * images with identifier sets other than 1, 2, 3, which in JPEG only label
 * the components, and checks that each set decodes to the same YUV planar and
 * RGB pixels as 1, 2, 3.
 *
 * The class also hosts a two-GPU regression test (TestCrossDeviceDecode). It
 * checks that a decode is finished on the handle's device whatever the calling
 * thread's current device is, and that the thread's current device is left
 * unchanged. It is skipped unless at least two GPUs are visible. A handle on
 * the last device is used from threads left on device 0, and a handle on
 * device 0 from threads on the last device. Both directions run because rocJPEG
 * cannot decode on every GPU that HIP lists: with a discrete GPU and an
 * integrated GPU that rocJPEG has no kernels for, only the direction with the
 * handle on the discrete GPU tests anything, and that GPU may be the first or
 * the last device. A direction whose handle device cannot decode is skipped.
 *
 * TestCreateKeepsCurrentDevice, also skipped unless at least two GPUs are
 * visible, checks that rocJpegCreate leaves the calling thread's current
 * device unchanged, whether it succeeds or fails, in both directions and from
 * a new thread that never selected a device.
 *
 * TestInaccessibleDestinationDecode, also skipped unless at least two GPUs are
 * visible, decodes with a handle on one GPU into memory of another GPU without
 * peer access. A decode to an output that rocJPEG writes with a kernel must
 * fail with ROCJPEG_STATUS_INVALID_PARAMETER or succeed with the right output,
 * a decode to an output written with copies only must succeed with it, and
 * the handle must keep working. Where the GPUs are peers, a copy into memory
 * of the other GPU makes that memory accessible to the handle's GPU, so
 * decodes into memory that a copy wrote first, in the same decode, an earlier
 * one or, with at least two JPEG cores, for another image of the same batch,
 * must still succeed with the right output. Once peer access is enabled,
 * every decode must, and a decode into memory from a new memory pool or
 * mapped with hipMemMap must fail with ROCJPEG_STATUS_INVALID_PARAMETER or
 * succeed with the right output until the handle's GPU is given read-write
 * access, even with read-only access, and succeed with it after. A decode into
 * a mapping that no GPU can access yet must fail with
 * ROCJPEG_STATUS_INVALID_PARAMETER. Both directions run, as in
 * TestCrossDeviceDecode.
 * The decodes run in a child process of the test, because a kernel writing
 * memory that its GPU cannot access can fault the GPU, which loses the HIP
 * context of the process, or hang; the test fails if the child fails, is
 * killed by a signal or has not finished within a time limit.
 *
 * It also checks the chroma of images with an odd width or height
 * (TestOddDimensionChroma): rocJpegGetImageInfo must report the chroma sizes
 * rounded up, the YUV planar output must fill planes of those sizes, including
 * the last chroma row or column, which covers only the last image row or
 * column, and no output may write past the sizes the documentation gives.
 *
 * On Linux, TestCreateSkipsUnparsableDriEntries makes /dev/dri list one more
 * entry whose name starts with "renderD" but is not a render node, such as
 * "renderD" or "renderDabc", and checks that rocJpegCreate on device 0 skips it
 * and succeeds.
 */
class RocJpegApiNegativeTests {
    public:
        RocJpegApiNegativeTests();
        ~RocJpegApiNegativeTests();
        int RunTests();

        /**
         * @brief The argument that starts the test executable as the child process of TestInaccessibleDestinationDecode.
         *
         * It is followed by the handle device, the destination device and the process ID of the test, and main()
         * then returns RunInaccessibleDestinationChild(handle device, destination device, process ID) instead of
         * running the tests.
         */
        static constexpr const char *kInaccessibleDestinationChildArg = "--inaccessible-destination-child";

        /** @brief The exit code of a child process of TestInaccessibleDestinationDecode that skipped its direction. */
        static constexpr int kChildSkipped = 77;

        /**
         * @brief Runs the decodes of TestInaccessibleDestinationDecode for one direction, in the child process.
         *
         * Each output is first decoded into memory of handle_device, as the reference. A handle device that cannot
         * create the handle or decode the RGB reference skips the direction, and an output whose reference decode
         * fails is skipped. Every output is then decoded with each decode API into memory of destination_device,
         * with each plane in an allocation of its own that shares no memory block with another, without peer
         * access: a decode to an output that rocJPEG writes with a kernel must fail with
         * ROCJPEG_STATUS_INVALID_PARAMETER or match the reference, and a decode to an output written with copies only
         * must match it. Where HIP cannot copy into memory of destination_device on handle_device, only RGB, which
         * rocJPEG always writes with a kernel, is decoded. A decode into memory of handle_device must then still match
         * the reference. If handle_device can access memory of destination_device at all, decodes into new memory of
         * destination_device that a copy wrote first, in the same decode, an earlier decode or, with at least two JPEG
         * cores, for another image of the same batch, must then match the reference without peer access. Once peer
         * access is enabled, every output must match the reference, and a decode into memory from a new memory pool
         * or mapped with hipMemMap must fail with ROCJPEG_STATUS_INVALID_PARAMETER or match the reference until
         * handle_device is given read-write access, even with read-only access, and match it after. A decode into a
         * mapping that no device can access yet must fail with ROCJPEG_STATUS_INVALID_PARAMETER. No decode after the
         * reference decodes may leave a HIP error pending.
         *
         * @param handle_device The device the decoder handle is created on.
         * @param destination_device The device the output buffers are allocated on.
         * @param parent_pid The process ID of the test that started the child process. The child process fails if
         *        its parent is another process, as when the test was killed before the child process could arrange to
         *        be killed with it.
         * @return EXIT_SUCCESS when every decode behaves as described, kChildSkipped when the direction is skipped,
         *         EXIT_FAILURE otherwise.
         */
        static int RunInaccessibleDestinationChild(int handle_device, int destination_device, long parent_pid);
    private:
        int TestInvalidStreamCreate();
        int TestInvalidStreamParse();
        int TestInvalidStreamDestroy();
        int TestInvalidCreate();
        int TestCreateSkipsUnparsableDriEntries();
        int TestInvalidDestroy();
        int TestInvalidGetImageInfo();
        int TestInvalidDecode();
        int TestInvalidDecodeBatched();
        int TestUnsupportedSamplingDecode();
        int TestComponentIdentifiers();
        int TestInvalidGetErrorName();
        int TestPlanarChromaPitches();
        int TestInvalidGetDecoderCaps();
        int TestStreamParseFuzz();
        int TestCropMatchesFullDecode();
        int TestCreateKeepsCurrentDevice();
        int TestCrossDeviceDecode();
        int TestOddDimensionChroma();
        int TestInaccessibleDestinationDecode();

        /**
         * @brief Parses a stream out of an exactly sized heap allocation.
         *
         * Copying the case into a buffer whose allocation is exactly as large as
         * the stream puts a sanitizer redzone immediately after the final byte,
         * so a one-byte overread is trapped instead of landing in slack space.
         *
         * @param data The bytes to hand to rocJpegStreamParse.
         * @return The status reported by rocJpegStreamParse.
         */
        RocJpegStatus ParseExactBuffer(const std::vector<uint8_t> &data);

        /**
         * @brief Parses a fuzz case and verifies the parser's postconditions.
         *
         * Any status is acceptable as long as it is a documented one. When the
         * stream is accepted, the resulting image description is required to be
         * usable: a supported component count, non-zero dimensions and a known
         * chroma subsampling. The image description is only inspected when
         * check_image_info_ is set, since reading it needs a decoder handle.
         *
         * @param data The bytes to parse.
         * @param case_name A label printed alongside the offending bytes on failure.
         * @return EXIT_SUCCESS when every postcondition holds, EXIT_FAILURE otherwise.
         */
        int CheckParseInvariants(const std::vector<uint8_t> &data, const std::string &case_name);

        /**
         * @brief Decodes with handles on one GPU from threads on another.
         *
         * A 64x64 JPEG is first decoded to RGB with handle_device current, as the
         * reference. It is then decoded with rocJpegDecode and with
         * rocJpegDecodeBatched, each from a new thread whose current device is
         * caller_device, and with rocJpegDecodeAsync and rocJpegDecodeBatchedAsync
         * submitted from this thread and synchronized by rocJpegDecodeSync and
         * rocJpegDecodeBatchedSync on such a thread. Every decode uses a handle of
         * its own, created on handle_device, and every output is compared with the
         * reference. If rocJPEG cannot decode on handle_device at all (creating
         * the handles, allocating the outputs or the reference decode fails, or
         * the reference is blank), the comparisons would test nothing, so this
         * direction is skipped instead.
         *
         * The reference handle is created with handle_device current, and the
         * other handles with caller_device current, so the comparisons also
         * catch a handle that rocJpegCreate set up on caller_device instead of
         * handle_device. Every rocJpegCreate must leave the current device
         * unchanged, even in a direction that is then skipped.
         *
         * @param handle_device The device the decoder handles are created on.
         * @param caller_device The current device of the threads that decode.
         * @return EXIT_SUCCESS when every rocJpegCreate leaves the current device
         *         unchanged and either every decode succeeds, matches the
         *         reference and leaves its thread on caller_device, or the
         *         direction is skipped; EXIT_FAILURE otherwise.
         */
        int CheckCrossDeviceDecode(int handle_device, int caller_device);

        /**
         * @brief Destroys the decoder handle and clears the member.
         *
         * TestInvalidCreate destroys and recreates the handle several times over.
         * Clearing it is what keeps those rounds independent: rocJpegCreate only
         * writes through its out parameter once construction has succeeded, so a
         * failure that returns early - the throw path in rocJpegCreate, for one -
         * leaves whatever was there before, and the destructor would then hand a
         * freed pointer back to rocJpegDestroy. A cleared member turns that into
         * the documented null case instead of a double free.
         *
         * @return EXIT_SUCCESS when the destroy reported success.
         */
        int DestroyHandle();

        RocJpegHandle rocjpeg_handle_ = nullptr;
        RocJpegStreamHandle rocjpeg_stream_handle_ = nullptr;
        /**
         * @brief Whether the fuzz target can inspect parsed image descriptions.
         *
         * Reading them goes through rocJpegGetImageInfo, which needs a working
         * decoder handle. In the normal test flow TestInvalidCreate has already
         * established one; when the fuzz target runs without a usable device it
         * falls back to checking only the reported status.
         */
        bool check_image_info_ = false;
};

#endif // ROCJPEG_API_NEGATIVE_TESTS_H