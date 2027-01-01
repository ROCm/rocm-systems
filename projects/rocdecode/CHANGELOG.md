# Changelog for rocDecode

Full documentation for rocDecode is available at [https://rocm.docs.amd.com/projects/rocDecode/en/latest/](https://rocm.docs.amd.com/projects/rocDecode/en/latest/)

## (Unreleased) rocDecode 1.14.0

### Added

* The `videoDecodeAsync` sample, which decodes with separate producer and consumer threads using the rocDecode parser and decoder APIs directly. It compares copying each frame in the display callback with passing the decoded surface pointer to the consumer without a copy. The new `video_decodeAsync-*` CTests show that the no-copy approach is unsafe.
* The `test/tools/streamProbe` tool, which runs only the rocDecode parser over video streams, without decoding or using the GPU, and reports per stream the sequence callbacks and the decoder reconfigures they cause, the pictures decoded and displayed, and (for AV1) pictures decoded into a separate film-grain surface, for example to pick conformance streams for targeted tests.

### Resolved issues

* Fixed `rocDecCreateVideoParser` accepting any `max_num_decode_surfaces` and `max_display_delay` value. The parser allocated its decode buffer pool from these values, so a large one exhausted host memory, and a display delay of `0xFFFFFFFF` made every picture fail to decode. The pool size is reported in the `uint8_t` `RocdecVideoFormat::min_num_decode_surfaces`, so `rocDecCreateVideoParser` now returns `ROCDEC_INVALID_PARAMETER` for more than 255 decode surfaces or a display delay above 235.
* Fixed `RocVideoDecoder` writing past two 16-entry arrays indexed by picture index when the parser's decode buffer pool held more than 16 pictures, for example with a display delay of 32. The out-of-bounds writes corrupted the decoder object, which crashed when destroyed. The arrays now hold 256 entries, covering every picture index.
* Fixed a failed decoder initialization for a GPU on Linux persisting for the rest of the process. Later `rocDecGetDecoderCaps` calls reported the codec as unsupported instead of returning the error, and `rocDecCreateDecoder` kept failing with `ROCDEC_NOT_SUPPORTED`, even after the cause was fixed. Each call now retries the initialization, and a failed attempt no longer leaves the GPU's render node open.
* Fixed the AVC sliding window process evicting the wrong reference frame. A memory management control operation can leave a complementary reference field pair with one field still marked for reference. Such a pair was counted among the reference pictures but could not be chosen for eviction, so the process removed another frame the stream still used. The reference picture counts now follow the markings of the two fields, as the sliding window process defines them. Reference picture lists for frame pictures now skip a pair whose two fields are not marked the same way, as only complete reference frames may be used.
* Fixed a failed `rocDecReconfigureDecoder` leaving the decoder with an invalid VA context and surfaces that later decode calls passed to the VA driver, which could abort the process. The decode, status and frame calls now return `ROCDEC_RUNTIME_ERROR` until a later reconfigure succeeds.
* Fixed `rocDecCreateDecoder` returning `ROCDEC_RUNTIME_ERROR` instead of `ROCDEC_NOT_SUPPORTED` when the coded `width` or `height` is outside the range that `rocDecGetDecoderCaps` reports for the GPU, codec, chroma format and bit depth, such as a 16x16 H.264 stream where the minimum is 64x64.
* Fixed an unpaired H.264 field shifting field pairing for the rest of the stream, merging later fields into unrelated pictures. Whether a field completes a pair is now derived from the buffer holding the previous first field rather than from a count of the fields seen, and a first field that is never completed is released instead of holding its decoded picture buffer slot.
* Fixed `rocDecGetDecoderCaps` not setting `num_decoders`, `output_format_mask`, `max_width`, `max_height`, `min_width` and `min_height` to 0, as documented, for most configurations it reports as unsupported, such as JPEG or HEVC 4:4:4 8-bit. These fields kept what the struct held before the call, for example the caps of a configuration queried earlier with the same struct, or uninitialized memory. They're now 0 whenever it returns `ROCDEC_SUCCESS` with `is_supported` set to 0.
* Fixed `rocDecParseVideoData` ignoring the `ROCDEC_PKT_NOTIFY_EOS` packet flag. With `ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS`, the display callback is now called once more after the last picture, with a NULL `RocdecParserDispInfo` pointer, unless parsing that packet or flushing the remaining pictures fails. The `RocVideoDecoder` utility class, which passes the caller's packet flags to the parser, ignores that call; an app that sets the flag through a `RocVideoDecoder` copy from an earlier release can crash at the end of the stream until it is rebuilt with this release's copy.
* Fixed `rocDecGetErrorName` and `rocDecGetErrorNameHost` returning `UNKNOWN_ERROR` for `ROCDEC_SUCCESS`, which made apps that log the name of every returned status report successful calls as unknown errors. They now return `ROCDEC_SUCCESS`.
* Fixed `rocDecDestroyDecoder` crashing when it ran after rocDecode's internal VA context had been destroyed at process exit, for example from the destructor of a static object holding the decoder. Each decoder now keeps the runtime-loaded VA library alive until it is destroyed.
* Fixed a failed `rocDecCreateDecoder` or `rocDecCreateDecoderHost` call returning a decoder handle along with its error status. An app that treated a failed create as returning no decoder leaked that decoder on every failed call, along with whatever it had allocated before the failure; for `rocDecCreateDecoder`, that can include decode surfaces in GPU memory and, on Linux, a file descriptor. A failed create now frees the partly created decoder and sets `*decoder_handle` to NULL, whatever the variable held before the call. An app that destroyed the handle after a failed create no longer needs to: the destroy call now gets NULL and fails with `ROCDEC_INVALID_PARAMETER` without freeing anything.
* Fixed AV1 streams whose operating points declare a nonzero `operating_point_idc` decoding no frames at all. The parser required an extension header on the sequence header OBU, a conformance requirement that applies to the frame-level OBUs and excludes the sequence header, and the rejected sequence header left every later frame header failing for having no sequence header. The temporal and spatial ids that a frame header uses to select its operating point are now also set for every OBU instead of being left over from the last OBU that carried an extension header.
* Fixed the VP9 and AV1 parsers not calling the sequence callback when only the bit depth or chroma format changed, for example when adaptive streaming switches between 8-bit and 10-bit renditions at a key frame. The pictures in the new format were decoded by a decoder created for the previous format, which could produce wrong output or, on some GPUs, memory faults that corrupted frames decoded by other processes. The parsers now call the sequence callback with the new bit depth and chroma format and `ROCDEC_RECONFIG_NEW_SURFACES` before the first picture in the new format. This also applies to a VP9 intra-only frame that changes both the format and the size. If the sequence callback rejects the new format, or the parser can't report it (as for VP9 4:4:0), `rocDecParseVideoData` returns an error and passes no picture in that format to the decode callback.
* Fixed the `RocVideoDecoder` and `FFMpegVideoDecoder` utility classes accepting an output surface memory type that isn't an `OutputSurfaceMemoryType` value, such as `-m 9` in the samples. The output surface info of the decoded frames then had a size of 0 and, for `RocVideoDecoder`, the `OUT_SURFACE_MEM_NOT_MAPPED` type, so saving the frames or computing their MD5 crashed or wrote an empty file. The constructors now throw a `RocVideoDecodeException` with the `ROCDEC_INVALID_PARAMETER` error code for such a type, and `OutputSurfaceMemoryType` now has a fixed `int` underlying type, so converting any integer to it is well defined. The `videoDecodeBatch` and `videoToSequence` samples reject such a `-m` value at startup, as `videoDecodePerf` already did, and the new `video_decodeRaw-invalid-mem-type` CTest checks that `videoDecodeRaw -m 9` fails with this error.
* Fixed an AV1 tile group wrapping the remaining tile group size past zero when its coded tile size left no room for the tile size field, so the remaining tile sizes and offsets were read from past the end of the OBU and passed to the decoder. The tile size field and the tile data it describes are now both required to fit in the remaining tile group bytes.
* Fixed the AV1 reference slots taking the wrong decoded picture when a stored key frame is displayed with `show_existing_frame`. That frame decodes nothing, so refreshing all eight slots from the current picture left them on the last picture actually decoded: later inter frames predicted from it, and the buffer holding the key frame could be released while it was still referenced. The slots and their reference counts now take the shown key frame's buffer.
* Fixed an AV1 decode surface leaking every time a stored key frame is displayed with `show_existing_frame`, which eventually failed the decode with no free buffer left in the decode buffer pool. Refreshing the reference slots dropped the displaced picture's reference count to zero without releasing its decode surface, and the next decoded picture then overwrote that picture's buffer entry, putting the surface permanently out of reach. Decode surfaces are now reclaimed on this path as they already were after a decoded picture.
* Fixed `rocDecGetVideoFrame`, `rocDecReconfigureDecoder` and `rocDecDestroyDecoder` importing and freeing a frame's HIP memory on the calling thread's current device rather than the decoder's device, which broke apps that use a decoder from another thread or switch between GPUs. A new `rocDecode_Device_Context_Test` CTest checks, on systems with two or more GPUs, that these calls import and free the frames and leave the caller's device current.
* Fixed `rocDecDecodeFrame` replacing the picture indices in the caller's `RocdecPicParams` with internal surface IDs, even when it returned an error. A later call with the same `RocdecPicParams`, such as a retry or a call to a second decoder, decoded with the wrong reference pictures, returned an error or crashed. `rocDecDecodeFrame` now leaves `RocdecPicParams` and the data it points to unchanged.
* Fixed `rocDecCreateDecoder` and `rocDecReconfigureDecoder` accepting an arbitrarily large `num_decode_surfaces` and allocating that many surfaces, so one call with a large count could allocate gigabytes of VRAM, such as 3.2 GiB for 1024 surfaces at 1920x1088, or try to allocate over 100 GiB of host memory for 0x7fffffff. `num_decode_surfaces` must now be at most 255, the largest value the parser can report in `min_num_decode_surfaces`, and both calls return `ROCDEC_INVALID_PARAMETER` for a larger count before creating or releasing any surfaces, so a rejected reconfigure leaves the decoder unchanged.
* Fixed `rocDecCreateDecoder` and `rocDecReconfigureDecoder` accepting a `target_width`/`target_height` that requests scaling and then returning unscaled frames without an error. Scaling isn't implemented, so a target size other than 0, the `display_rect` size or that size rounded up to even now returns `ROCDEC_NOT_SUPPORTED`. An empty `display_rect` stands for the coded size. The header now also states that `rocDecGetVideoFrame` returns the whole decoded surface without cropping to `display_rect`.
* Fixed `rocDecCreateDecoder` returning `ROCDEC_NOT_SUPPORTED` when querying the decode capabilities of the `device_id` failed, for example because the `device_id` doesn't exist or no GPU is visible, which made a setup problem look like an unsupported codec. It now returns the error status that `rocDecGetDecoderCaps` returns in that case, such as `ROCDEC_DEVICE_INVALID` or `ROCDEC_RUNTIME_ERROR`.
* Fixed the AV1 display area extending past the decoded picture when a frame header carried a render size larger than the coded frame size, which the specification permits because the render size is only a display hint. The display area is now limited to the coded size, so the surface dimensions and stride derived from it stay within the decoded picture.
* Fixed AV1, HEVC and VP9 parsers failing to parse any later stream after the sequence callback rejected a sequence, for example for an unsupported size or chroma format. The parsers now recover and parse the next stream in full. The HEVC parser also displays the previous sequence's remaining pictures instead of the rejected sequence's undecoded ones.
* Fixed an AV1 frame OBU being parsed from an undefined byte offset when a frame header was already open, which lost the frame or decoded it with the earlier header. A frame OBU is now rejected when a frame header is open, and a frame whose header or tile group fails to parse is dropped, so the frames after it decode with their own header.
* Fixed `rocDecCreateBitstreamReader` crashing on an AV1 IVF file whose first frame size field was 0x80000000 or larger, or that was shorter than the IVF file and frame headers. The stream type probe read the frame size as a signed value, and the negative size let the AV1 probe walk past the end of its buffer. The probe now treats the frame size as unsigned, limits it to the bytes read, and checks each OBU header and size field against the end of the buffer. The VP9 IVF probe had the same signed frame size and is fixed the same way. When reading an IVF frame, `rocDecGetBitstreamPicData` now returns `ROCDEC_RUNTIME_ERROR` for a frame size too large for its 64 MiB bitstream buffer; before, it allocated memory for that size and then returned no data as if the stream had ended, or relied on the allocation failing. `rocDecode_Negative_API_Tests` now probes crafted malformed IVF files, including these, and checks the detected codec.
* Fixed HEVC streams with a bit depth other than 8 or 10, such as 12-bit, returning success from `rocDecParseVideoData` without calling the sequence callback or outputting any frames. The parser rejected the sequence parameter set itself, so every later picture was skipped. The sequence callback now receives the stream's bit depth, so an app can reject an unsupported stream after checking `rocDecGetDecoderCaps`, as it already can for an unsupported chroma format.
* Fixed `rocdecode.dll` on Windows having no version information, so File Explorer showed an empty file description, file version, product name, product version, copyright, language and original file name in the DLL's properties. The DLL now carries a version resource with the rocDecode version.
* Fixed the tiles parsed for an incomplete AV1 frame being counted towards the frames after it when a temporal delimiter abandoned it, so the tile count never matched the frame's again and no further picture was submitted, while every packet still reported success. A temporal delimiter now drops the frame it abandons together with the tiles parsed for it.
* Fixed `rocDecGetBitstreamPicData` returning a `pts` of 0 for every frame of AV1 and VP9 IVF files. It now returns the presentation time stamp from each IVF frame header. AVC, HEVC and AV1 elementary streams carry no time stamps, so `pts` stays 0 for them, as the header now states. The `rocDecode_Negative_API_Tests` CTest now checks the returned time stamps.
* Fixed the host decoder dropping the frames avcodec still holds for reordering when the caller ends the stream with `ROCDEC_PKT_ENDOFSTREAM` on the last packet of bitstream data rather than with an extra zero-length packet. `ROCDEC_PKT_ENDOFSTREAM` is now recognized whichever other flags it is combined with.
* Fixed all-intra H.264 streams whose sequence parameter set has `max_num_ref_frames` equal to 0, such as those from x264 with a GOP size of 1, decoding only the first picture. `rocDecParseVideoData` returned `ROCDEC_RUNTIME_ERROR` for every packet and the later pictures were dropped. The decoded picture buffer had room for the current picture only, so the IDR picture, which is still a reference picture, could not be removed to make room for the next one. It now also has room for one reference picture when `max_num_ref_frames` is 0, as the reference picture marking process allows.
* Fixed `rocDecDecodeFrameHost` not validating `bitstream_data`. A null pointer with a `bitstream_data_len` greater than 0 reached a `memcpy` and crashed; it now returns `ROCDEC_INVALID_PARAMETER`. A null pointer with a zero length remains valid as the end-of-stream packet.
* Fixed a truncated AV1 frame header or sequence header being read past the end of its buffer and accepted, and a truncated tile group header being read past the end of its buffer before it was rejected. The parser never compared its bit offset against the OBU size while reading these headers. A read that would pass the OBU size is now refused and the header rejected.
* Fixed `rocDecReconfigureDecoderHost` never returning when called with a new size after the host decoder had decoded and displayed frames, for example after a size change signalled by the container rather than from the sequence callback. The call queued a flush packet for a decode thread the host decoder doesn't have and then waited for the frames that thread would have produced. It now drains the frames avcodec still holds, as an end of stream packet does, displays them and returns, and the next `rocDecDecodeFrameHost` call starts a new stream; from the sequence callback it displays the pending frames and returns as before. It also now returns `ROCDEC_INVALID_PARAMETER` for a width or height of 0. The new `rocDecode_Host_Reconfigure_Test` CTest checks these cases for each codec and needs no GPU.
* Fixed the HEVC parser merging the slice segments of several coded pictures into a single picture when a packet carries more than one coded picture, such as a whole elementary stream submitted as one packet. One picture was then decoded for the whole packet, with a slice segment count that could exceed what the VA driver accepts. A new picture now starts at each slice segment with `first_slice_segment_in_pic_flag` equal to 1, as the AVC parser already starts one at each new primary coded picture. All the pictures split out of one packet carry that packet's time stamp, the only one it has.
* Fixed `rocDecDecodeFrame` accepting a picture with no bitstream data or slice parameters: a NULL `bitstream_data`, a `bitstream_data_len` of 0, a `num_slices` of 0 or a NULL `slice_params`. The picture was submitted to the VA driver with no data, or with data read from a NULL pointer, and the call returned `ROCDEC_SUCCESS`, so an app that passed an empty packet got a corrupt frame or a later error far from the cause. These calls now return `ROCDEC_INVALID_PARAMETER` before submitting anything.
* Fixed the `RocVideoDecoder` utility leaving pictures out of the frame count at a decoder reconfigure in the `OUT_SURFACE_MEM_NOT_MAPPED` output mode, so `videoDecode -m 3` and `videoDecodePerf` reported too few frames for streams with resolution changes.
* Fixed the `-f` frame limit of the `videoDecode`, `videoDecodeRaw`, `videoDecodePicFiles` and `videoDecodePerf` samples being exceeded when frames were flushed at a decoder reconfigure or several frames were output by one decode call.
* Fixed HEVC short-term reference picture sets derived by inter-RPS prediction not being range checked. A chain of predicted sets in a crafted sequence parameter set could grow the derived picture counts past the decoded picture buffer limit and write past the end of the reference picture set arrays. The derived counts are now checked against the same limit as the explicitly signalled ones, and a set that exceeds it is rejected as an out-of-range parse.
* Fixed HEVC long-term reference pictures signalled with `delta_poc_msb_present_flag` equal to 1 matching a decoded picture buffer slot that no longer holds a picture, which could pass the decoder a reference frame that is the picture currently being decoded. Both long-term reference picture set derivation branches now require the matching slot to still hold a picture, as the short-term branches already did.
* Fixed HEVC streams marked as interlaced source producing no output at all in zero latency mode.
* Fixed the last HEVC pictures held for reordering being dropped when the end of stream flag is set on a packet that carries data but no slice.
* Fixed HEVC streams that signal hypothetical reference decoder parameters in the video parameter set failing to decode at all. The first set of these parameters carries the common information even though the flag selecting it is not coded, and the parser was reading it as absent, so the rest of the video parameter set was parsed from the wrong bit position and the parameter set was rejected. Streams carrying these parameters only in the sequence parameter set, which is what most encoders emit, were never affected.
* Fixed HEVC picture parameter sets being validated against the most recently parsed sequence parameter set instead of the one they reference. The slice header now derives its coding tree block geometry from the active sequence parameter set.
* Fixed a rejected H.264 sequence parameter set discarding the valid one already stored under the same id, which stopped the stream decoding until a later sequence parameter set arrived.
* Fixed a packet carrying two H.264 coded pictures, such as a complementary field pair, decoding the first picture with the second one's picture and sequence parameter sets, dimensions and decoded picture buffer state when the second picture refers to a picture parameter set with a different id. The parameter sets a slice refers to are now activated only once the picture accumulated before it has been submitted, so a sequence change takes effect on the picture that begins at the boundary rather than one picture early.
* Fixed AVC streams losing every picture after a memory management control operation 5, an end of stream, a sequence re-activation or a decoded picture buffer resize. Emptying the decoded picture buffer left its occupancy count unchanged, so once the count reached the buffer's size no later picture could be bumped out of it.
* Fixed the VP9 loop filter level table being rebuilt based on `loop_filter_delta_update` instead of `loop_filter_delta_enabled`, so a frame that disables the deltas could pass the previous frame's levels to the decoder.

## rocDecode 1.13.0 for ROCm 10.3.0

### Added

* Reference MD5 digests of the planar YUV 4:2:0 decoded output for the AVC, HEVC, AV1 and VP9 test streams, installed to `share/rocdecode/md5`. The `video_decode-AVC`, `video_decode-HEVC`, `video_decode-AV1`, `video_decode-VP9` and `video_decodeMem-HEVC` CTests now pass them to the samples' `-md5_check` option, so a test fails when the decoded output doesn't match its reference.
* A `--mem-type` option for the `perf_regression.py` performance check and the `/perf-check` skill, which measures decode FPS with any output surface memory type and compares the copied and mapped modes against a local per-GPU baseline recorded with the new `--save-baseline` option.
* A `--mem_type` option for the `run_rocDecode_Conformance.py` and `run_rocDecodeSamples.py` test scripts, which passes the output surface memory type to the samples as `-m` so conformance and performance runs can cover the copied modes as well as the default.
* A `--mem-type` option for `validate.sh` and matching `m0`, `m1` and `m2` arguments for the `/validate` skill, which run the conformance phase once per listed output surface memory type, so a copied-mode failure that passes the default run is reported.
* Support for gfx1251

### Resolved issues

* The `videoDecodeRaw` and `videoDecode` samples now exit with code 77 instead of 1 when the GPU doesn't support the stream's codec, and the `video_decodeRaw-*` and `video_decode-*` CTests report it as skipped instead of failed.
* The `videoDecodeBatch` sample now checks the GPU's decode capability for each input file first and decodes only the supported files rather than exiting when a file has an unsupported codec.
* Fixed decoders that one process creates on different compute partitions of the same GPU (DPX, TPX, QPX, or CPX mode) all decoding on the first partition of that GPU that the process used.
* Fixed corrupted output for the last frames decoded before an AV1 frame size change: they were displayed after the decoder reconfigure had replaced the surfaces holding them.
* Fixed AV1 streams using super-resolution running the sequence callback on every frame, as if the frame size had changed.
* Fixed `rocDecGetDecoderCaps` reporting every codec as unsupported when no VA decode profile could be probed. It now returns `ROCDEC_NOT_INITIALIZED` in that case, and the `videoDecodeCaps` sample exits with code 1. `RocVideoDecoder::CodecSupported()` now throws on a failed capability query instead of returning `false`.
* Fixed the samples and the negative API tests building with no GPU targets when `AMDGPU_TARGETS` or `GPU_ARCHS` is set in the environment but empty. An empty value is now treated the same as an unset one and the default target list applies, so the `videoDecodeRGB` sample no longer fails with `hipErrorInvalidImage`.
* Fixed the `RocVideoDecoder` utility returning skipped, repeated or corrupt frames after a decoder reconfigure in the `OUT_SURFACE_MEM_DEV_COPIED` and `OUT_SURFACE_MEM_HOST_COPIED` output modes, which affected HEVC streams with a repeated sequence header and VP9 streams with resolution changes.
* Fixed the `videoDecodeMem` sample hanging at the end of IVF and MKV input with recent FFmpeg versions.

## rocDecode 1.12.0 for ROCm 10.2.0

### Added

* Initial Windows support: hardware-accelerated video decoding on Windows via the vaon12 backend (Mesa's VA-API on D3D12 translation layer). Requires HIP and the vaon12 VA-API driver from TheRock for Windows.
* On Windows, the TheRock VA-API DLLs (`rocm_sysdeps_va_win32.dll`, `rocm_sysdeps_va.dll`) are loaded at run time, matching the Linux dlopen behavior. `%ROCM_PATH%\lib\rocm_sysdeps\bin` no longer needs to be on `PATH`.
* HEVC: generation of unavailable reference pictures for a BLA picture or a CRA picture with NoRaslOutputFlag equal to 1 (H.265 clause 8.3.3).

### Resolved issues

* Fixed a stray RASL picture being output from the first CRA picture after an application signals end of sequence with the `ROCDEC_PKT_ENDOFSTREAM` packet flag. The flag now ends the coded video sequence the same way an in-band EOS NAL unit does, so the next IRAP picture gets `NoRaslOutputFlag` equal to 1.
* Fixed out-of-bounds memory access issues in the HEVC, AVC, AV1, VP9 and base parsers.
* Fixed `rocDecGetDecoderCaps` advertising 16-bit output surface formats for 8-bit content.

## rocDecode 1.10.0 for ROCm 10.1.0

### Added

* Added support for explicitly loading librocm_sysdeps_va via dlopen, ensuring complete isolation from the system libva library.
* `BUILD_TESTS` CMake option (default OFF) to build and install the sample and negative API test binaries, including under TheRock.

### Changed

* The VA-API and DRM CMake find modules now search only the TheRock sysdeps location (`${ROCM_PATH}/lib/rocm_sysdeps`) instead of falling back to system paths.
* Replaced GCC- and POSIX-specific constructs in the parsers and logging code with portable equivalents, in preparation for Windows support.

### Resolved issues

* Resolved vendored libva link issue in samples without extra env vars.
* Fixed the performance test script creating the wrong results directory when `sample_mode` is 1.

## rocDecode 1.9.0 for ROCm 10.0.0

### Added

* Invalid video size handling for AVC/HEVC.

### Resolved issues

* Fixed decode errors of some AVC interlaced container streams by adding support for the picture data packet from the demuxer which contains multiple pictures.
* Corrected fake CTest passes.
* Fixed decoding always running on the first GPU (`renderD128`) on GPUs whose HIP device UUID doesn't match the amdgpu sysfs `unique_id` (for example, MI355X). The decoder now binds to the requested `device_id` by PCI bus/device/function.
* Fixed the `RocVideoDecoder` utility and the `rocdecDecode` sample not setting `device_id` before querying decoder capabilities and creating the decoder.
* Fixed GPU memory leaks in the `videoDecodeRGB` sample.
* Fixed sample and unit test failures in AddressSanitizer (ASAN) builds.

## rocDecode 1.8.0 for ROCm 7.14.1

### Added

* Logging improvement: Added function entry and exit logs (at Info log level).
* Logging improvement: Added duration to function exit logs and optimized log message formatting to reduce runtime overhead.
* Logging improvement: Merged all logger instances into one global instance.
* Logging improvement: Unified logging format in utility classes with core library logging format.
* Logging improvement: Moved debug logging from a compile-time switch to the runtime logger level controlled by ROCDEC_LOG_LEVEL (debug = 4).
* Logging improvement: Log messages show both the kernel thread ID and a hash ID, in the same thread ID format as `AMD_LOG_LEVEL`.
* Logging improvement: Function entry and exit logs include the API argument addresses.
* Logging improvement: Info level logs include the VA-API version and driver, the DRM render node, and the GPU UUID mapping.
* Feature: support for user set output surface format.
* Graceful handling of VUI syntax errors for AVC and HEVC.
* `-f` option in the `videoDecodeRGB` sample to decode a given number of frames.
* `-cs` option in the `videoDecodeRGB` sample to select the color standard used for YUV to RGB conversion.
* `ENABLE_EXTENDED_TESTS` CMake option to enable the FFmpeg-dependent extended CTests.
* A Python test runner is installed with the rocDecode tests.
* Support for gfx1150, gfx1152, gfx1153, and gfx1250.

### Changed

* rocDecode is now delivered as part of [TheRock](https://github.com/ROCm/TheRock). All core dependencies are provided by the TheRock build.
* Removed CPack packaging (DEB/RPM/NSIS/TGZ/ZIP generation and all related CPACK variables).
* Removed `rocDecode-setup.py` dependency installer script.
* Removed Docker files.
* Removed package install documentation; updated all documentation to reference TheRock for installation.
* Simplified libva version check (single `>= 1.22` requirement).
* Cleaned up CMake error messages.
* Removed the unsupported three-plane YUV output path from VA-API/HIP interop.
* Added DRM render node offset handling for MI308 compute partitions.

### Resolved issues

* Fixed chroma scaling and the P016 maximum value in the color space conversion utility.
* Fixed an integer underflow when demuxing an MPEG-4 first frame shorter than 3 bytes.
* Fixed the FFmpeg-based decoder handling SEI messages as AVC/HEVC for every codec.
* Added validation of the number of layers returned by VA-API before it's used.
* Fixed segmentation faults in the `videoDecodeBatch` sample with `mem_type` 2.
* Fixed the `rocdecDecode` sample failing on SLES.
* Fixed the `rocdecDecode` sample parsing a frame number from the directory path or file extension instead of the file name.
* Fixed samples linking against the wrong `rocdecode-host` library.

## rocDecode 1.7.0 for ROCm 7.2.4

### Changed

* The rocDecode GitHub repository has moved to [https://github.com/ROCm/rocm-systems/tree/develop/projects/rocdecode](https://github.com/ROCm/rocm-systems/tree/develop/projects/rocdecode).

## rocDecode 1.5.0 for ROCm 7.2.0

### Changed

* Updated libdrm path configuration and libva version requirements for ROCm and TheRock platforms

### Added

* Logging control. Message output from the core components is now controlled by the logging level threshold, which can be set by an environment variable or other methods.
* rocdecode-host package - rocdecode-host library and samples

### Resolved issues

* Fixed the build error with videodecodepicfiles sample.
* Added error handling of sample app command option combination of memory type OUT_SURFACE_MEM_NOT_MAPPED and MD5 generation.

## rocDecode 1.4.0 for ROCm 7.1.0

### Added
* AV1 12-bit decode support on VA-API version 1.23.0 and later.
* rocdecode-host V1.0.0 library for software decode
* FFmpeg version support for 5.1 and 6.1
* Find package - rocdecode-host

### Resolved issues
* rocdecode-host - failure to build debuginfo packages without FFmpeg resolved.
* Fix a memory leak for rocDecodeNegativeTests

### Changed
* HIP meta package changed - Use hip-dev/devel to bring required hip dev deps
* rocdecode host - linking updates to rocdecode-host library

## rocdecode 1.0.0 for ROCm 7.0.0

### Added

* VP9 IVF container file parsing support in bitstream reader.
* CTest for VP9 decode on bitstream reader.
* HEVC/AVC/AV1/VP9 stream syntax error handling.
* HEVC stream bit depth change handling and DPB buffer size change handling through decoder reconfiguration.
* AVC stream DPB buffer size change handling through decoder reconfiguration.
* rocdecode now uses the Cmake CMAKE_PREFIX_PATH directive.
* rocdecode - A new avcodec-based decoder built as a separate "rocdecode-host" library
* The host backend in the `videoDeode`  sample now uses the rocdecode-host library
* The host backend using rocdecode-host library is added in `videoDecodePerf` sample

### Optimized

* Decode session start latency reduction.
* Bitstream type detection optimization in bitstream reader.

### Resolved issues

* Fixed a bug in picture files sample "videoDecodePicFiles" that can results in incorrect output frame count.
* Fixed a decoded frame output issue in video size change cases.
* Removed incorrect asserts of bitdepth_minus_8 in GetBitDepth() and num_chroma_planes in GetNumChromaPlanes() API calls in RocVideoDecoder utility class.

### Removed

* GetStream() interface call from RocVideoDecoder utility class

### Changed

* Changed asserts in query API calls in RocVideoDecoder utility class to error reports, to avoid hard stop during query in case error occurs and to let the caller decide actions.
* `libdrm_amdgpu` is now explicitly linked with rocdecode.

## rocDecode 0.10.0 for ROCm 6.4

### Added

* The new bitstream reader feature. The bitstream reader contains built-in stream file parsers, including an elementary stream file parser and an IVF container file parser. It can parse AVC/HEVC/AV1 elementary stream files and AV1 IVF container files. Additional format support can be added in the future.
* VP9 decode support.
* More CTests: VP9 test and tests on video decode raw sample.
* Two new samples, videodecoderaw and videodecodepicfiles, have been added. videodecoderaw uses the bitstream reader instead of the FFMPEG demuxer to get picture data, and videodecodepicfiles shows how to decode an elementary video stream stored in multiple files with each file containing bitstream data of a coded picture

### Changed

* AMD Clang++ is now the default CXX compiler.
* Moved MD5 code out of roc video decode utility.

### Removed

* FFMPEG executable requirement for the package

## rocDecode 0.8.0 for ROCm 6.3

### Added

* AV1 decode support

### Changed

* Clang is now the default CXX compiler.
* The new minimum supported version of va-api is 1.16.
* New build and runtime options have been added to the `rocDecode-setup.py` setup script.
* Added FFMpeg based software decoding into utils.
* Modified videodecode sample to allow FFMpeg based decoding

### Removed

* Make tests have been removed. CTEST is now used for both Make tests and package tests.
* `mesa-amdgpu-dri-drivers` has been removed as a dependency on RHEL and SLES.

### Resolved issues

* Fixed a bug in the size of output streams in the `videoDecodeBatch` sample.

## rocDecode 0.7.0

### Added

* Clang - Default CXX compiler
* Parser - Add new API rocDecParserMarkFrameForReuse()

### Optimized

* Setup Script - Build and runtime install options

### Changed

* CTest - Core tests for make test and package test

### Resolved issues

* Sample - Bugfix for videoDecodeBatch

### Tested configurations

* Linux
  * Ubuntu - `20.04` / `22.04`
  * RHEL - `8` / `9`
  * SLES - `15 SP5`
* ROCm:
  * rocm-core - `6.2.0.60200-66`
  * amdgpu-core - `1:6.2.60200-2009582`
* libva-dev - `2.7.0-2` / `2.14.0-1`
* mesa-amdgpu-va-drivers - `1:24.2.0.60200-2009582`
* FFmpeg - `4.2.7` / `4.4.2-0`
* rocDecode Setup Script - `V2.2.0`


## rocDecode 0.6.0

### Additions

* AVC decode support
* FFMPEG V5.X Support
* Mariner - Build Support

### Optimizations

* Setup Script - Error Check install

### Changes

* Dependencies - Updates to core dependencies
* LibVA Headers - Use public headers
* mesa-amdgpu-va-drivers - RPM Package available on RPM from ROCm 6.2

### Fixes

* Package deps
* RHEL/SLES - Additional required packages `mesa-amdgpu-dri-drivers libdrm-amdgpu`

### Tested configurations

* Linux
  * Ubuntu - `20.04` / `22.04`
  * RHEL - `8` / `9`
* ROCm:
  * rocm-core - `6.1.0.60100-64`
  * amdgpu-core - `1:6.1.60100-1741643`
* libva-dev - `2.7.0-2` / `2.14.0-1`
* mesa-amdgpu-va-drivers - `1:24.1.0`
* mesa-amdgpu-dri-drivers - `24.1.0.60200`
* FFmpeg - `4.2.7` / `4.4.2-0`
* rocDecode Setup Script - `V2.1.0`

## rocDecode 0.5.0

### Changes

* Added HEVC decode support
* Changed setup updates
* Added AMDGPU package support
* Optimized package dependencies
* Updated README

### Fixes

* Minor bug fix and updates

### Tested configurations

* Linux distribution
  * Ubuntu - `20.04` / `22.04`
* ROCm:
  * rocm-core - `6.1.0.60100-28`
  * amdgpu-core - `1:6.1.60100-1731559`
* FFMPEG - `4.2.7` / `4.4.2-0`
* rocDecode Setup Script - `V1.4`

## rocDecode 0.4.0

### Changes

* Added CTest - Tests for install verification
* Added Doxygen - Support for API documentation
* Changed setup updates
* Optimized CMakeList Cleanup
* Added README

### Fixes

* Minor bug fix and updates

### Tested configurations

* Linux distribution
  * Ubuntu - `20.04` / `22.04`
* ROCm:
  * rocm-core - `5.6.1.50601-93`
  * amdgpu-core - `1:5.6.50601-1649308`
* FFMPEG - `4.2.7` / `4.4.2-0`
* libva-dev - `2.7.0-2` / `2.14.0-1`
* rocDecode Setup Script - `V1.1`
