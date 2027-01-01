# rocJPEG changelog

Documentation for rocJPEG is available at
[https://rocm.docs.amd.com/projects/rocJPEG/en/latest/](https://rocm.docs.amd.com/projects/rocJPEG/en/latest/)

## (unreleased) rocJPEG 1.15.0

### Added

* Added the `sample-vcn-engine-busy.py` script, installed with its README in `share/rocjpeg/test/vcn_engine_busy`. It samples the busy percentage of each VCN and JPEG engine from `amd-smi` while a decode workload runs, and writes the samples to a CSV file with a summary.
* Support for gfx1251
* Added the `-md5` and `-md5_check` options to the `jpegDecode`, `jpegDecodeBatched`, `jpegDecodeAsync`, and `jpegDecodeBatchedAsync` samples to generate the MD5 digest of each decoded image and compare it to a reference digest. The options need the FFmpeg development libraries when the samples are built, and the `md5.h` header that is installed with the rocJPEG tests in `share/rocjpeg/test/utils`.
* Added the `jpeg-decode-md5-fmt-native`, `jpeg-decode-batch-md5-fmt-native`, `jpeg-decode-async-md5-fmt-native`, and `jpeg-decode-batch-async-md5-fmt-native` CTests. They decode the images in `share/rocjpeg/images` to the native output format with `rocJpegDecode`, `rocJpegDecodeBatched`, `rocJpegDecodeAsync`, and `rocJpegDecodeBatchedAsync`, and compare their MD5 digests to the reference digests installed in `share/rocjpeg/md5`. The tests run only when FFmpeg is found.

### Resolved issues

* Fixed the decode functions returning success with wrong pixels for some JPEG images whose component identifiers are not 1, 2, 3, for example the R, G, B labels (82, 71, 66) that some encoders write. Such images now decode to the same pixels as with identifiers 1, 2, 3.
* Fixed `rocJpegDestroy` sometimes crashing on the handle from a `rocJpegCreate` call that failed to initialize the hardware JPEG decoder.
* Fixed `rocJpegStreamParse` returning `ROCJPEG_STATUS_BAD_JPEG`, the status for a corrupt stream, for valid baseline JPEG images coded in more than one scan, for example one scan per component (non-interleaved). It now returns `ROCJPEG_STATUS_JPEG_NOT_SUPPORTED` for them. Decoding such images remains unsupported.
* Fixed the YUV planar output of 4:2:0 and 4:2:2 images writing the V channel with the pitch of the U channel. When the two pitches differed, the V rows were written in the wrong place, and with a V pitch smaller than the U pitch, past the end of the V channel.
* Fixed `rocJpegCreate` aborting the process when `/dev/dri` has an entry whose name starts with `renderD` but is not a render node name, such as `renderD`, `renderDabc`, or `renderD99999999999`. These entries are now skipped. `rocJpegCreate` also no longer lets an exception from initializing the decoder escape; it returns `ROCJPEG_STATUS_NOT_INITIALIZED` instead.
* Fixed a race between `rocJpegDestroy` on the last handle and a concurrent `rocJpegCreate` that could leave the new handle without the runtime-loaded VA library, so its next VA call crashed.
* Fixed the native, YUV planar, and Y outputs failing with `ROCJPEG_STATUS_EXECUTION_FAILED` for some crops that reach the bottom edge of the image when the crop is done after decoding (`hw_roi_decode` is 0 in `RocJpegDecodeCaps`).

### Changed

* As the RGB outputs already did, the native, YUV planar, and Y outputs now require each destination channel to be device memory on the device that the handle was created on, for example allocated with `hipMalloc`. rocJPEG does not check this, and other memory can crash the application.
* `rocJpegCreate` now returns `ROCJPEG_STATUS_EXECUTION_FAILED` on a GPU that rocJPEG was not built for (one missing from `GPU_TARGETS`), because every output format now uses rocJPEG's GPU kernels. Previously the handle was created and the native output was decoded, but the outputs that need a GPU kernel returned success without writing all of the image.

### Optimized

* The native, YUV planar, and Y outputs are now copied to the destination images by a batched HIP kernel, with a few launches for each batch instead of one copy for each plane of each image. This lowers the CPU and GPU cost of these outputs, most for batches of small images.

## rocJPEG 1.14.0 for ROCm 10.3.0

### Added

* Added the `-n` option to the `jpegDecodePerf` sample to decode the input images the given number of times, so that a run lasts long enough to measure. With `-n`, `jpegDecodePerf` can run more threads than there are images.
* Added the `-iter` (`--num_iterations`) option to `rocjpeg_benchmark.py` to decode each image the given number of times, using the `jpegDecodePerf` `-n` option.
* `rocjpeg_benchmark.py` and its README are installed in `share/rocjpeg/test/rocjpeg_benchmark`.

### Resolved issues

* Fixed the RGB, RGB planar, Y, and YUV planar outputs writing past the image when its width is not a multiple of 8 or its height is odd. With output buffers sized exactly to the image, this overwrote memory after the buffer and made the right and bottom edges of the image nondeterministic.
* Fixed `rocjpeg_benchmark.py` results. Wall times of a minute or more were saved in minutes or hours instead of seconds, an option that `jpegDecodePerf` rejected produced a row of zeros instead of an error, and Number of Images counted the `.jpg` files directly in the folder instead of the images `jpegDecodePerf` decoded.
* Fixed `rocjpeg_benchmark.py` benchmarking every image in the folder of a single image given with `-i` and the default `-n 1`, failing on Python 3.6, and saving no images, without an error, when `-o` was not an existing directory.
* Fixed the build using no GPU targets when `AMDGPU_TARGETS` or `GPU_ARCHS` is set in the environment but empty. An empty value is now treated the same as an unset one and the default target list applies.
* Fixed wrong colors in the cropped output of 4:2:0, 4:2:2, and 4:4:0 images when the crop is done after decoding (`hw_roi_decode` is 0 in `RocJpegDecodeCaps`) and the left or top coordinate of the crop rectangle is odd. With an odd left coordinate, U and V were swapped in the native, YUV planar, RGB, and RGB planar outputs of 4:2:0 and 4:2:2 images. With an odd top coordinate, every other row of the RGB and RGB planar outputs of 4:2:0 and 4:4:0 images took its chroma from the neighboring chroma row.
* Fixed `rocJpegDecodeBatched` and `rocJpegDecodeBatchedAsync` crashing when an element of the stream handle array is null. They now return `ROCJPEG_STATUS_INVALID_PARAMETER` without decoding any image in the batch, as `rocJpegDecode` does for a null stream handle.
* Fixed `rocJpegGetImageInfo` reporting 4:4:0 JPEGs whose luma is sampled 2x2 (Cb and Cr 2x1) as `ROCJPEG_CSS_422`, and the decode APIs returning success for them without decoding the image, which left the output blank or holding the pixels of an image decoded earlier on the same handle. These images are now reported as `ROCJPEG_CSS_440`, and the decode APIs (`rocJpegDecode`, `rocJpegDecodeAsync`, `rocJpegDecodeBatched`, and `rocJpegDecodeBatchedAsync`) return `ROCJPEG_STATUS_JPEG_NOT_SUPPORTED` for them.
* Fixed the YUV planar output leaving out the last chroma row or column of 4:2:0, 4:2:2, and 4:4:0 images and crops with an odd height or width. `rocJpegGetImageInfo` now reports chroma widths and heights rounded up, as the JPEG standard defines them. Size the YUV planar chroma planes with these values, or for a crop, with the crop width and height halved and rounded up where the chroma is subsampled. With an odd height, chroma planes sized with the halved height rounded down are now overrun by one row. The native output keeps its documented buffer sizes.
* Fixed `rocJpegCreate` making `device_id` the calling thread's current HIP device, including when it failed. On systems with more than one GPU, this moved the application's later HIP work to that device. Applications that relied on this behavior must make `device_id` current themselves, for example with `hipSetDevice`, before allocating output buffers on it.

### Changed

* The decode APIs (`rocJpegDecode`, `rocJpegDecodeAsync`, `rocJpegDecodeBatched`, and `rocJpegDecodeBatchedAsync`) now return `ROCJPEG_STATUS_INVALID_PARAMETER` when the crop rectangle in `RocJpegDecodeParams` does not lie within the image.
* `rocJpegStreamParse` now returns `ROCJPEG_STATUS_BAD_JPEG` for a JPEG whose scan header selects Huffman table 2 or 3, which baseline JPEG does not allow. Such streams were previously accepted.
* The decode APIs (`rocJpegDecode`, `rocJpegDecodeAsync`, `rocJpegDecodeBatched`, and `rocJpegDecodeBatchedAsync`) now return `ROCJPEG_STATUS_INVALID_PARAMETER` when `output_format` in `RocJpegDecodeParams` is not a `RocJpegOutputFormat` value below `ROCJPEG_OUTPUT_FORMAT_MAX`, instead of returning success without writing the output.
* `rocJpegStreamParse` now returns `ROCJPEG_STATUS_INVALID_PARAMETER` when `length` is greater than `UINT32_MAX`. Previously only the low 32 bits of the length were used, so a valid JPEG could fail with `ROCJPEG_STATUS_BAD_JPEG` or succeed with part of its scan missing.
* The `jpegDecodePerf` sample accepts up to 64 decoding threads (`-t`), up from 32.
* `rocjpeg_benchmark.py` requires the `-i` (`--images_path`) option. Its default image folder did not exist.

## rocJPEG 1.13.0 for ROCm 10.2.0

### Added

* Added the `rocJpegGetDecoderCaps` API and the `RocJpegDecodeCaps` structure to query the decode capabilities of a rocJPEG handle, including the number of JPEG cores, the supported JPEG coding processes, image resolutions, chroma subsamplings, and output formats, the native output surface format of each chroma subsampling as verified with the VA-API driver, and the hardware ROI decode and color conversion support.
* Added the `RocJpegSurfaceFormat` enum to describe the layout of the decoded image produced by the VCN JPEG decoder, and the `RocJpegCodingProcess` enum to report the supported JPEG coding processes.
* Added the `jpegDecodeCaps` sample to demonstrate the `rocJpegGetDecoderCaps` API.
* Added HIP-based color conversion kernels to the batched decode path, improving batched decoding performance.

## rocJPEG 1.10.0 for ROCm 10.1.0

### Added

* Added rocJpegDecodeBatchedAsync and rocJpegDecodeBatchedSync APIs to support asynchronous batched JPEG decoding, and the `jpegDecodeBatchedAsync` sample.
* Added support for explicitly loading librocm_sysdeps_va via dlopen, ensuring complete isolation from the system libva library.
* `BUILD_TESTS` CMake option (default OFF) to build and install the sample and negative API test binaries, including under TheRock.
* CTests for the `jpegDecodeAsync` and `jpegDecodeBatchedAsync` samples.
* `rocjpeg_benchmark.py` script to build `jpegDecodePerf` and run decode benchmarks across image resolutions, batch sizes, and thread counts.

### Changed

* Changed the HIP YUV-to-RGB color conversion kernels from the BT.709 standard to BT.601 for color space conversion.
* The VA-API and DRM CMake find modules now search only the TheRock sysdeps location (`${ROCM_PATH}/lib/rocm_sysdeps`) instead of falling back to system paths.
* The `jpegDecodePerf` sample allocates and frees the output buffers outside the timed decode loop, so multi-threaded runs no longer block on `hipFree`.

### Resolved issues

* Fixed link failures (undefined `pthread_create`) in the `jpegDecodeAsync` and `jpegDecodeBatchedAsync` samples.

## rocJPEG 1.7.0 for ROCm 10.0.0

### Added

* Added rocJpegDecodeAsync and rocJpegDecodeSync APIs to support asynchronous single-image JPEG decoding, allowing decode submission and completion to be separated across threads for improved pipeline throughput, and the `jpegDecodeAsync` sample.

### Changed

* Improved VAAPI batch grouping by using reusable surface bucket dimensions to reduce decode batch fragmentation.
* The `jpegDecodePerf` sample pre-allocates GPU output memory instead of allocating and freeing it for every image.
* Info level logs list each GPU UUID and PCI bus/device/function to render node mapping and the selected render node.

### Resolved issues

* Fixed decoding always running on the first GPU (`renderD128`) on GPUs whose HIP device UUID doesn't match the amdgpu sysfs `unique_id` (for example, MI355X). The decoder now binds to the requested device by PCI bus/device/function.
* Fixed integer overflows in the SOF marker parser and in channel copies for very large image dimensions. Images with a width or height of 0 or greater than 65500 are now rejected.

## rocJPEG 1.6.0 for ROCm 7.14.1

### Added

* Added a logging mechanism for core APIs that can be controlled by setting the `ROCJPEG_LOG_LEVEL` environment variable.
* Debug level logs for each JPEG marker (SOF, DQT, DHT, SOS, EOI) with its stream offset, and clearer error messages for unsupported JPEG streams. Progressive JPEG streams are explicitly rejected.
* Info level logs include the VA-API version and driver, the DRM render node, and the GPU UUID mapping.
* A Python test runner is installed with the rocJPEG tests.
* Support for gfx1250.

### Changed

* Added DRM render node offset handling for MI308 compute partitions.

## rocJPEG 1.5.0 for ROCm 7.13

### Added

* The `jpegDecodePerf` sample reports the total wall time of the decode.
* Support for gfx1150, gfx1152, and gfx1153.

### Changed

* rocJPEG is now delivered as part of [TheRock](https://github.com/ROCm/TheRock). All core dependencies are provided by the TheRock build.
* Removed CPack packaging (DEB/RPM/NSIS/TGZ/ZIP generation and all related CPACK variables).
* Removed `rocJPEG-setup.py` dependency installer script.
* Removed Docker files.
* Removed package install documentation; updated all documentation to reference TheRock for installation.
* Simplified libva version check (single `>= 1.22` requirement).
* Cleaned up CMake error messages.

### Resolved issues

* Fixed the sample CMake files skipping their `Threads_FOUND` checks.

## rocJPEG 1.4.0 for ROCm 7.2.4

### Changed

* Bug fixes and performance improvements
* GitHub repository moved to [https://github.com/ROCm/rocm-systems/tree/develop/projects/rocjpeg](https://github.com/ROCm/rocm-systems/tree/develop/projects/rocjpeg)

## rocJPEG 1.3.0 for ROCm 7.2.0

## Changed
* Updated libdrm path configuration and libva version requirements for ROCm and TheRock platforms
* RHEL now uses `libva-devel` instead of `libva-amdgpu`/`libva-amdgpu-devel`
* Use ROCm clang++ from `${ROCM_PATH}/lib/llvm/bin` location

## rocjpeg 1.2.0 for ROCm 7.1.0

## Changed
* HIP meta package changed - Use hip-dev/devel to bring required hip dev deps

### Resolved issues
* Fixed an issue where extra padding was incorrectly included when saving decoded JPEG images to files.
* Resolved a memory leak in the jpegDecode application.

## rocjpeg 1.1.0 for ROCm 7.0.0

## Added
* cmake config files
* CTEST - New tests were introduced for JPEG batch decoding using various output formats, such as yuv_planar, y, rgb, and rgb_planar, both with and without region-of-interest (ROI).

## Changed
* Readme - cleanup and updates to pre-reqs
* The `decode_params` argument of the `rocJpegDecodeBatched` API is now an array of `RocJpegDecodeParams` structs representing the decode parameters for the batch of JPEG images.
* `libdrm_amdgpu` is now explicitly linked with rocjpeg.

## Removed
* Dev Package - No longer installs pkg-config

### Resolved issues
* Fixed a bug that prevented copying the decoded image into the output buffer when the output buffer is larger than the input image.
* Resolved an issue with resizing the internal memory pool by utilizing the explicit constructor of the vector's type during the resizing process.
* Addressed and resolved CMake configuration warnings.

## rocJPEG 0.8.0 for ROCm 6.4

### Changed

* AMD Clang++ is now the default CXX compiler.
* The jpegDecodeMultiThreads sample has been renamed to jpegDecodePerf, and batch decoding has been added to this sample instead of single image decoding for improved performance.

## rocJPEG 0.6.0 for ROCm 6.3.0

### Changes

* Supported initial enablement of the rocJPEG library
* Supported JPEG chroma subsampling:
  * YUV 4:4:4
  * YUV 4:4:0
  * YUV 4:2:2
  * YUV 4:2:0
  * YUV 4:0:0
* Supported various output image format:
  * Native (i.e., native unchanged output from VCN Hardware, it can be either packed YUV or planar YUV)​
  * YUV planar​
  * Y only​
  * RGB​
  * RGB planar
* Supported single-image and batch-image decoding​
* Supported Different partition modes on MI300 series​
* Supported region-of-interest (ROI) decoding​
* Supported color space conversion from YUV to RGB
