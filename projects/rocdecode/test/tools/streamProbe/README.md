# stream_probe

`stream_probe` runs only the rocDecode parser over video streams and prints one line per stream describing what the decoder would be asked to do. Use it to find conformance streams that exercise a particular decoder path, for example to choose streams for a targeted test.

No decoder is created and nothing is decoded, so it does not use the GPU, and a whole conformance set takes seconds.

For each stream it reports:

* `sequences`: sequence callbacks. More than one means the stream sends further sequence headers; the app's sequence callback runs again and may reconfigure the decoder.
* `coded_sizes`: distinct coded sizes across those sequences. More than one means a resolution change.
* `display_changes`: sequence callbacks whose display area differs from the previous one.
* `pictures`: pictures sent for decoding, as `videoDecode` reports in "Total pictures decoded".
* `displayed`: pictures sent for display, as `videoDecode` reports in "Total frames output/displayed". It is lower than `pictures` when the stream has pictures that are decoded but not shown, such as VP9 hidden frames.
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

It exits with 1 if any stream could not be opened or parsed (the line then ends with `error=...`), and 0 otherwise.

Examples, with `ROCDECODE_CONFORMANCE_DIR` pointing at the conformance streams:

```shell
P=test/tools/streamProbe/build/stream_probe
C=$ROCDECODE_CONFORMANCE_DIR

# AV1 streams decoded with a separate film-grain surface
$P $C/Av1Conformance/Streams/* | grep -v ' fg_surface=0 '

# HEVC and VP9 streams that change coded size
$P $C/HevcConformance/Streams/* $C/Vp9Conformance/Streams/* | grep -v ' coded_sizes=1 '

# Streams with more than one sequence header, with or without a change
$P $C/HevcConformance/Streams/* | grep -v ' sequences=1 '
```
