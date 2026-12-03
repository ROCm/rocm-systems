.. meta::
  :description: retrieving image information with rocJPEG
  :keywords: rocJPEG, ROCm, API, documentation, image information, jpeg


********************************************************************
Retrieving image information with rocJPEG
********************************************************************

Retrieving image information is done using ``rocJpegGetImageInfo()``. 

.. code:: cpp

    RocJpegStatus rocJpegGetImageInfo(
      RocJpegHandle handle,
      RocJpegStreamHandle jpeg_stream_handle,
      uint8_t *num_components,
      RocJpegChromaSubsampling *subsampling,
      uint32_t *widths,
      uint32_t *heights);

``rocJpegGetImageInfo()`` takes the ``RocJpegHandle`` and a ``RocJpegStreamHandle`` as inputs, and returns the subsampling, number of components, and widths and heights of the components. These are passed to the ``subsampling``, ``num_components``, and ``widths`` and ``heights`` output parameters. The widths and heights of subsampled chroma components are rounded up, as the JPEG standard defines them. For example, for ``ROCJPEG_CSS_420``, ``widths[1]`` is ``(widths[0] + 1) / 2`` and ``heights[1]`` is ``(heights[0] + 1) / 2``.

The ``subsampling`` output parameter is a ``RocJpegChromaSubsampling`` enum. 

.. code:: cpp

    typedef enum {
      ROCJPEG_CSS_444 = 0,
      ROCJPEG_CSS_440 = 1,
      ROCJPEG_CSS_422 = 2,
      ROCJPEG_CSS_420 = 3,
      ROCJPEG_CSS_411 = 4,
      ROCJPEG_CSS_400 = 5,
      ROCJPEG_CSS_UNKNOWN = -1
    } RocJpegChromaSubsampling;

Its value is set to the chroma subsampling retrieved from the image. 

For example:

.. code:: cpp

  // Get the image info
  uint8_t num_components;
  RocJpegChromaSubsampling subsampling;
  uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
  uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};

  status = rocJpegGetImageInfo(handle, rocjpeg_stream_handle, &num_components, &subsampling, widths, heights);
  if (status != ROCJPEG_STATUS_SUCCESS) {
    std::cerr << "Failed to get image info with error code: " << rocJpegGetErrorName(status) << std::endl;
    rocJpegStreamDestroy(rocjpeg_stream_handle);
    rocJpegDestroy(handle);
    return EXIT_FAILURE;
  }


``rocJpegGetImageInfo()`` is thread safe. It doesn't wait for decodes running on the same ``RocJpegHandle``. Because of this it can be called from another thread while a decode is in progress, for example when it's preparing for the next batch of images. It can't be called on a stream handle that is being parsed at the same time.

.. note::

  The VCN hardware-accelerated JPEG decoder in AMD GPUs only supports decoding JPEG images with ``ROCJPEG_CSS_444``, ``ROCJPEG_CSS_440``, ``ROCJPEG_CSS_422``, ``ROCJPEG_CSS_420``, and ``ROCJPEG_CSS_400`` chroma subsampling. ``ROCJPEG_CSS_440`` images can only be decoded if their luma (Y) sampling factors are 1x2 (horizontal x vertical). The decode functions return ``ROCJPEG_STATUS_JPEG_NOT_SUPPORTED`` for ``ROCJPEG_CSS_440`` images whose luma is sampled 2x2 and whose chroma (Cb and Cr) is sampled 2x1.
