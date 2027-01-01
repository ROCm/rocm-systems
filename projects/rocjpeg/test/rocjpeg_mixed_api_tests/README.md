# rocJPEG mixed decode API test

This test decodes the same images on one rocJPEG handle with `rocJpegDecode`, `rocJpegDecodeAsync`, `rocJpegDecodeBatched`, and `rocJpegDecodeBatchedAsync`, mixed in one sequence: a large batch, every image alone, batches that shrink and grow, and single asynchronous decodes that are still pending when a batch is submitted. The outputs alternate between `ROCJPEG_OUTPUT_RGB` and `ROCJPEG_OUTPUT_Y`. It compares every decoded image to a reference decoded with `rocJpegDecode` on a separate handle, and fails on any difference.

## Prerequisites:

* Install [rocJPEG](https://rocm.docs.amd.com/projects/rocJPEG/en/latest/install/rocjpeg-build-and-install.html)

## Build

```shell
mkdir build && cd build
cmake ../
make -j
```

## Run

```shell
./rocjpegmixedapitest -i <path to a JPEG file or a folder of JPEG files> [-d <device id>] [-r <rounds>]
```

* `-i`: a JPEG file, or a folder whose `.jpg` and `.jpeg` files are decoded. Images that rocJPEG cannot parse, such as progressive and 4:1:1 JPEGs, and images that the device does not support are skipped.
* `-d`: the GPU device ID. The default is 0.
* `-r`: the number of times to run the decode sequence on the same handle. The default is 2.
