# ##############################################################################
# Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# ##############################################################################
cmake_minimum_required(VERSION 3.10)

if(NOT DEFINED ENHANCED_MESSAGE)
  string(ASCII 27 Esc)
  set(ColourReset "${Esc}[m")
  set(Red         "${Esc}[31m")
  set(Green       "${Esc}[32m")
  set(Yellow      "${Esc}[33m")
  set(White       "${Esc}[37m")
endif()

# ROCM Path
if(DEFINED ENV{ROCM_PATH})
  set(ROCM_PATH $ENV{ROCM_PATH} CACHE PATH "${White}${PROJECT_NAME}: Default ROCm installation path${ColourReset}")
elseif(ROCM_PATH)
  message("-- ${White}${PROJECT_NAME} :ROCM_PATH Set -- ${ROCM_PATH}${ColourReset}")
else()
  set(ROCM_PATH /opt/rocm CACHE PATH "${White}${PROJECT_NAME}: Default ROCm installation path${ColourReset}")
endif()
# Set AMD Clang as default compiler
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED On)
set(CMAKE_CXX_EXTENSIONS ON)
if(NOT DEFINED CMAKE_CXX_COMPILER)
  set(CMAKE_C_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang)
  set(CMAKE_CXX_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang++)
endif()

project(rocjpeg-test)

# make test with CTest
enable_testing()
include(CTest)

# add ROCm find Config location
list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH}/lib/cmake)

# find rocjpeg
if(BUILD_FROM_SOURCE)
  message("-- ${White}${PROJECT_NAME}: CTests requires rocjpeg installed before running CTests")
else()
  find_package(rocjpeg QUIET)

  if(rocjpeg_FOUND)
    message("-- ${White}${PROJECT_NAME}: rocjpeg found with find_package(rocjpeg QUIET)${ColourReset}")
    message("-- \t${White}rocjpeg_INCLUDE_DIR -- ${rocjpeg_INCLUDE_DIR}${ColourReset}")
    message("-- \t${White}rocjpeg_LIB_DIR -- ${rocjpeg_LIB_DIR}${ColourReset}")
    message("-- \t${White}rocjpeg_LIBRARY -- ${rocjpeg_LIBRARY}${ColourReset}")
    message("-- \t${White}rocjpeg_FOUND -- ${rocjpeg_FOUND}${ColourReset}")
    message("-- \t${White}rocjpeg_VERSION -- ${rocjpeg_VERSION}${ColourReset}")
    message("-- \t${White}rocjpeg_VERSION_MAJOR -- ${rocjpeg_VERSION_MAJOR}${ColourReset}")
    message("-- \t${White}rocjpeg_VERSION_MINOR -- ${rocjpeg_VERSION_MINOR}${ColourReset}")
    message("-- \t${White}rocjpeg_VERSION_PATCH -- ${rocjpeg_VERSION_PATCH}${ColourReset}")
  else()
    message("-- ${Yellow}${PROJECT_NAME} requires rocjpeg. Install rocjpeg before running CTests")
  endif(rocjpeg_FOUND)
endif(BUILD_FROM_SOURCE)

# FFmpeg is optional: the MD5 tests need it. FindFFmpeg.cmake is installed in
# share/rocjpeg/cmake, next to this directory (cmake/ in the source tree).
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/../cmake)
find_package(FFmpeg QUIET)

add_test(
  NAME
    jpeg-decode-fmt-native
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/
)

add_test(
  NAME
    jpeg-decode-fmt-yuv-planar
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt yuv_planar
)

add_test(
  NAME
    jpeg-decode-fmt-y
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt y
)

add_test(
  NAME
    jpeg-decode-fmt-rgb
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb
)

add_test(
  NAME
    jpeg-decode-fmt-rgb-planar
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb_planar
)

add_test(
  NAME
    jpeg-decode-crop-fmt-native
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-crop-fmt-yuv-planar
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt yuv_planar -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-crop-fmt-y
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt y -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-crop-fmt-rgb
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-crop-fmt-rgb-planar
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecode"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb_planar -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-batch-fmt-native
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/
)

add_test(
  NAME
    jpeg-decode-batch-fmt-yuv-planar
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt yuv_planar
)

add_test(
  NAME
    jpeg-decode-batch-fmt-y
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt y
)

add_test(
  NAME
    jpeg-decode-batch-fmt-rgb
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb
)

add_test(
  NAME
    jpeg-decode-batch-fmt-rgb-planar
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb_planar
)

add_test(
  NAME
    jpeg-decode-batch-crop-fmt-native
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-batch-crop-fmt-yuv-planar
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt yuv_planar -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-batch-crop-fmt-y
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt y -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-batch-crop-fmt-rgb
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-batch-crop-fmt-rgb-planar
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatched"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb_planar -crop 480,270,1440,810
)

add_test(
  NAME
    jpeg-decode-perf-fmt-native
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodePerf"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodePerf"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodeperf"
            -i ${ROCM_PATH}/share/rocjpeg/images/
)

add_test(
  NAME
    jpeg-decode-async-fmt-native
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeAsync"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeAsync"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodeasync"
            -i ${ROCM_PATH}/share/rocjpeg/images/
)

add_test(
  NAME
    jpeg-decode-async-fmt-rgb
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeAsync"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeAsync"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodeasync"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb
)

add_test(
  NAME
    jpeg-decode-batch-async-fmt-native
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatchedAsync"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatchedAsync"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatchedasync"
            -i ${ROCM_PATH}/share/rocjpeg/images/
)

add_test(
  NAME
    jpeg-decode-batch-async-fmt-rgb
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatchedAsync"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatchedAsync"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodebatchedasync"
            -i ${ROCM_PATH}/share/rocjpeg/images/ -fmt rgb
)

add_test(
  NAME
    jpeg-decode-caps
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeCaps"
                              "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeCaps"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "jpegdecodecaps"
)

add_test(
  NAME
    jpeg-negative-api-tests
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/test/rocjpeg_negative_api_tests"
                              "${CMAKE_CURRENT_BINARY_DIR}/rocjpeg_negative_api_tests"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "rocjpegnegativetest"
)

add_test(
  NAME
    jpeg-decode-mixed-api
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${ROCM_PATH}/share/rocjpeg/test/rocjpeg_mixed_api_tests"
                              "${CMAKE_CURRENT_BINARY_DIR}/rocjpeg_mixed_api_tests"
            --build-generator "${CMAKE_GENERATOR}"
            --test-command "rocjpegmixedapitest"
            -i ${ROCM_PATH}/share/rocjpeg/images/
)

if(FFMPEG_FOUND)
  # The MD5 tests decode the images to the native output format with each decode API and
  # compare the MD5 digest of each decoded image to its reference digest in share/rocjpeg/md5
  # (data/md5 in the source tree). The decode APIs produce the same native output, so the
  # tests share the reference digests. The samples compute the digests with FFmpeg's
  # libavutil. The reference digests come from FFmpeg's hardware-accelerated decode, which
  # outputs the native layout. For an image <name>.jpg with an even width and height, on the
  # render node of an AMD GPU:
  #   ffmpeg -v error -hwaccel vaapi -hwaccel_device /dev/dri/renderD128
  #          -hwaccel_output_format vaapi -i <name>.jpg -vf hwdownload,format=<format>
  #          -f md5 - | sed 's/^MD5=//' > <name>_native.md5
  # where <format> is gray, nv12, yuyv422, yuv440p or yuv444p for 4:0:0, 4:2:0, 4:2:2,
  # 4:4:0 or 4:4:4 chroma subsampling. With hwdownload, the command fails instead of
  # falling back to FFmpeg's software decode, which is not a valid reference: JPEG does
  # not define the inverse DCT exactly, so its output differs by 1 in some samples.
  # The batched tests decode batches of 4 of the 10 images, so each batch mixes chroma
  # subsamplings and the last batch is partial.

  # rocJpegDecode
  add_test(
    NAME
      jpeg-decode-md5-fmt-native
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecode"
                                "${CMAKE_CURRENT_BINARY_DIR}/jpegDecode-md5"
              --build-generator "${CMAKE_GENERATOR}"
              --test-command "jpegdecode"
              -i ${ROCM_PATH}/share/rocjpeg/images/ -md5_check ${ROCM_PATH}/share/rocjpeg/md5/
  )

  # rocJpegDecodeBatched
  add_test(
    NAME
      jpeg-decode-batch-md5-fmt-native
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatched"
                                "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatched-md5"
              --build-generator "${CMAKE_GENERATOR}"
              --test-command "jpegdecodebatched"
              -i ${ROCM_PATH}/share/rocjpeg/images/ -b 4 -md5_check ${ROCM_PATH}/share/rocjpeg/md5/
  )

  # rocJpegDecodeAsync and rocJpegDecodeSync
  add_test(
    NAME
      jpeg-decode-async-md5-fmt-native
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeAsync"
                                "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeAsync-md5"
              --build-generator "${CMAKE_GENERATOR}"
              --test-command "jpegdecodeasync"
              -i ${ROCM_PATH}/share/rocjpeg/images/ -md5_check ${ROCM_PATH}/share/rocjpeg/md5/
  )

  # rocJpegDecodeBatchedAsync and rocJpegDecodeBatchedSync
  add_test(
    NAME
      jpeg-decode-batch-async-md5-fmt-native
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${ROCM_PATH}/share/rocjpeg/samples/jpegDecodeBatchedAsync"
                                "${CMAKE_CURRENT_BINARY_DIR}/jpegDecodeBatchedAsync-md5"
              --build-generator "${CMAKE_GENERATOR}"
              --test-command "jpegdecodebatchedasync"
              -i ${ROCM_PATH}/share/rocjpeg/images/ -b 4 -md5_check ${ROCM_PATH}/share/rocjpeg/md5/
  )
else()
  message("-- ${Yellow}${PROJECT_NAME}: FFmpeg NOT found -- the MD5 tests (jpeg-decode-*md5-fmt-native) are excluded${ColourReset}")
endif(FFMPEG_FOUND)
