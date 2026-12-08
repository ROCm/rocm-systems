# JPEG decode batched async sample

The jpeg decode batched async sample illustrates asynchronous batch decoding of JPEG images using the rocJPEG library to get the decoded images in one of the supported output formats (i.e., native, yuv, y, rgb, rgb_planar). It uses a threaded pipeline with `rocJpegDecodeBatchedAsync` and `rocJpegDecodeBatchedSync` APIs for improved throughput by overlapping batch submission with result retrieval. This sample can be configured with a device ID, a batch size, and can optionally dump the output to a file.

## Prerequisites:

* Install [rocJPEG](https://rocm.docs.amd.com/projects/rocJPEG/en/latest/install/rocjpeg-build-and-install.html)
* Optional: to build the sample with the `-md5` and `-md5_check` options, install pkg-config and the FFmpeg development libraries. The options also use `share/rocjpeg/test/utils/md5.h`, which is installed with the rocJPEG tests.

  ```shell
  sudo apt install pkg-config libavcodec-dev libavformat-dev libavutil-dev
  ```

## Build

```shell
mkdir jpeg_decode_batched_async_sample && cd jpeg_decode_batched_async_sample
cmake ../
make -j
```

## Run

```shell
./jpegdecodebatchedasync -i        <[input path] - input path to a single JPEG image or a directory containing JPEG images - [required]>
                         -be       <[backend] - select rocJPEG backend (0 for hardware-accelerated JPEG decoding using VCN,
                                                                        1 for hybrid JPEG decoding using CPU and GPU HIP kernels (currently not supported)) [optional - default: 0]>
                         -fmt      <[output format] - select rocJPEG output format for decoding, one of the [native, yuv_planar, y, rgb, rgb_planar] [optional - default: native]>
                         -o        <[output path] - path to an output file or a path to a directory - write decoded images to a file or directory based on selected output format [optional]>
                         -d        <[device id] - specify the GPU device id for the desired device (use 0 for the first device, 1 for the second device, and so on) [optional - default: 0]>
                         -b        <[batch size] - number of images to decode per batch [optional - default: 2]>
                         -crop     <[crop rectangle] - crop rectangle for output in a comma-separated format: left,top,right,bottom - [optional]>
                         -md5      <generate the MD5 digest of each decoded image; needs FFmpeg - [optional]>
                         -md5_check <[MD5 path] - generate the MD5 digest of each decoded image and compare it to the reference digest in an MD5 file; needs FFmpeg.
                                     [MD5 path] is the MD5 file of a single input image, or a directory with an MD5 file for each image
                                     named <image name>_<output format>.md5, for example mug_420_native.md5 for mug_420.jpg - [optional]>
```

The MD5 digest of an image covers the decoded image as `-o` writes it to a file, so it equals the `md5sum` of that file. With `-md5_check`, the sample exits with an error if a digest does not match its reference digest or has no reference file, if an image is skipped or fails to decode, or if no image is checked. With a directory of images and a directory of reference files, it also exits with an error if a reference file for the output format is not checked. The reference digests of the native output of the images in `share/rocjpeg/images` are installed in `share/rocjpeg/md5`:

```shell
./jpegdecodebatchedasync -i /opt/rocm/share/rocjpeg/images/ -b 4 -md5_check /opt/rocm/share/rocjpeg/md5/
```
