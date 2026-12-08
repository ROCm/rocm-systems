# stream_probe

`stream_probe` runs only the rocDecode parser over video streams and prints one line per stream describing what the decoder would be asked to do. Use it to find conformance streams that exercise a particular decoder path, for example to choose streams for a targeted test.

No decoder is created and nothing is decoded, so it does not use the GPU, and a whole conformance set takes seconds.

For each stream it reports:

* `sequences`: sequence callbacks. The parser calls the sequence callback for the first picture and again only when the active sequence changes: for AVC and HEVC when the slices switch to another SPS or the coded size, DPB size or (HEVC) bit depth changes, for VP9 and AV1 when the frame size changes. A re-sent, unchanged sequence header adds none. More than one means the app's sequence callback runs again and may reconfigure the decoder.
* `format_changes`: sequence callbacks after the first that change at least one of the parameters below. `RocVideoDecoder` (used by `videoDecode`) updates its output geometry for each of them. It flushes its pending frames on every sequence callback after the first, including one that changes none of them, such as the second sequence of `SLIST_B_Sony_8.bin`, so select streams that flush by `sequences`, not `format_changes`.
* `decoder_reconfigs`: the format changes for which `RocVideoDecoder` calls `rocDecReconfigureDecoder`, which replaces the decode surfaces: a coded size, bit depth or decode surface change for which the parser asks for new surfaces (`ROCDEC_RECONFIG_NEW_SURFACES`). A display area change alone, a change made with `ROCDEC_RECONFIG_KEEP_SURFACES` (VP9 size changes on non-key frames) and a chroma change don't count.
* `coded_sizes`: distinct coded sizes across those sequences. More than one means a resolution change.
* `size_changes`, `display_changes`, `depth_changes`, `surface_changes`: sequence callbacks whose coded size, display area, bit depth or number of decode surfaces (`min_num_decode_surfaces`) differs from the previous one. These are the four parameters `RocVideoDecoder::ReconfigureDecoder` compares.
* `chroma_changes`: sequence callbacks whose chroma format differs from the previous one. The decoder cannot reconfigure for that, so a non-zero count marks a stream rocDecode can't decode in one session.
* `format`: bit depth and chroma format of the first sequence, for example `10bit/420`.
* `surfaces`: decode surfaces the first sequence asks for, which bounds how many decoded pictures an app can hold at once.
* `pictures`: pictures sent for decoding, as `videoDecode` reports in "Total pictures decoded".
* `displayed`: pictures sent for display, as `videoDecode` reports in "Total frames output/displayed". It is lower than `pictures` when a frame is coded as two field pictures (field-coded AVC counts two `pictures` and one `displayed`) or when pictures are decoded but not shown, such as VP9 hidden frames, and higher when a picture is shown again without a new decode (AV1 `show_existing_frame`).
* `grain`: AV1 pictures with film grain applied.
* `fg_surface`: AV1 pictures decoded into a separate film-grain output surface (`current_display_picture` differs from `curr_pic_idx`), so a decode writes two surfaces.
* `sizes`: the coded size of each sequence, in order (truncated for long streams).

## Prerequisites

* Install [rocDecode](https://rocm.docs.amd.com/projects/rocDecode/en/latest/install/rocDecode-build-and-install.html)
* [FFMPEG](https://ffmpeg.org/about.html), for demuxing

## Build

```shell
cmake -S test/tools/streamProbe -B test/tools/streamProbe/build
cmake --build test/tools/streamProbe/build
```

## Run

```shell
test/tools/streamProbe/build/stream_probe <stream> [<stream> ...]
```

It exits with 1 if any stream could not be opened or parsed or has no picture to decode (the line then ends with `error=...`), with 2 when run without arguments, and 0 otherwise. It takes stream files, not directories: pass a directory's files with a shell glob (`<dir>/*`) or `find`.

Examples, with `ROCDECODE_CONFORMANCE_DIR` pointing at the conformance streams:

```shell
P=test/tools/streamProbe/build/stream_probe
C=$ROCDECODE_CONFORMANCE_DIR

# AV1 streams decoded with a separate film-grain surface
$P $C/Av1Conformance/Streams/* | grep -v ' fg_surface=0 '

# HEVC and VP9 streams that change coded size
$P $C/HevcConformance/Streams/* $C/Vp9Conformance/Streams/* | grep -v ' coded_sizes=1 '

# Streams whose sequence callback runs more than once (another SPS or a format change);
# RocVideoDecoder flushes its pending frames at each
$P $C/HevcConformance/Streams/* | grep -v ' sequences=1 '

# Streams whose format changes mid-stream
$P $C/*/Streams/* | grep -v ' format_changes=0 '

# Streams that make RocVideoDecoder replace the decode surfaces
$P $C/*/Streams/* | grep -v ' decoder_reconfigs=0 '

# Format changes without a resolution change (bit depth, decode surfaces or display area only)
$P $C/*/Streams/* | grep -v ' format_changes=0 ' | grep ' size_changes=0 '
```
