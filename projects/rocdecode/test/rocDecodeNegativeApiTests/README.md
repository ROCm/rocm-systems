# RocDecode API Negative tests

This test suite is designed to perform negative testing on all rocDecode APIs. The purpose of these tests is to validate the robustness and error-handling mechanisms of the rocDecode APIs 
by providing invalid inputs, unexpected scenarios, or edge cases to ensure the APIs respond with appropriate error messages or behaviors.

It also writes crafted malformed IVF files to the working directory, such as frame sizes of `0x80000000` and above, files shorter than the IVF headers, and truncated AV1 sequence headers, and checks that `rocDecCreateBitstreamReader` probes each one without crashing and reports the expected codec, or fails with `ROCDEC_NOT_SUPPORTED` when it finds no stream, and that the first `rocDecGetBitstreamPicData` call fails for a frame size too large for the reader. `rocDecCreateBitstreamReader` must also fail with a NULL handle for a missing file, a directory, an empty file and a short non-video file. These cases don't use the GPU.

## Prerequisites:

* Install [rocDecode](https://rocm.docs.amd.com/projects/rocDecode/en/latest/install/rocDecode-build-and-install.html)

## Build

```shell
mkdir build && cd build
cmake ../
make -j
```

## Run

```shell
./rocdecodenegativetest
```