.. meta::
   :description: Asynchronous I/O API reference for hipFile, covering stream-based non-blocking reads and writes and stream registration flags.
   :keywords: hipFile, async, asynchronous, I/O, stream, ROCm, GPU, API, reference

*******************************
Asynchronous I/O API reference
*******************************

The hipFile asynchronous API lets you enqueue non-blocking reads and writes on
HIP streams. Stream registration communicates hints about fixed offsets and
alignment to the driver.

For a step-by-step guide to using these functions, see
:doc:`/tutorials/async-multistream-io`.

How asynchronous transfers run
================================

``hipFileReadAsync()`` and ``hipFileWriteAsync()`` queue a transfer on a HIP
stream and return. The transfer runs in stream order: after the work already
queued on the stream, and before any work queued after it.

hipFile does the file I/O on an internal thread pool, not on the stream, and
holds the stream until the file I/O finishes. How it holds the stream depends
on the stream:

- A stream registered with ``hipFileStreamRegister()``, on a device that
  supports stream wait values, is held with a wait value. Transfers on
  different registered streams run at the same time.
- An unregistered stream, or any stream on a device that doesn't support
  stream wait values, is held by a host function that blocks until the file
  I/O finishes. The ROCm runtime runs the host functions of all streams on a
  single thread, so these transfers run one at a time, and a running transfer
  delays host functions queued on other streams.

On the fallback path, the data passes through a host bounce buffer one chunk
at a time. The copies between the bounce buffer and device memory run on the
stream the transfer was queued on. Asynchronous I/O doesn't use any other
stream.

The bounce buffer is pinned host memory, ``HIPFILE_ASYNC_BUFFER_SIZE`` bytes
long: 16 MiB by default (see :doc:`/reference/hipFile-environment-variables`).
A registered stream has one, of that size whatever the size of its transfers,
which every transfer on the stream shares. An application with many registered
streams pins that much host memory for each of them. A transfer on an
unregistered stream allocates one for itself, no larger than the transfer, and
frees it some time after the transfer has finished. Many transfers in flight on
unregistered streams therefore pin up to the sum of their sizes. The buffer is
allocated for any transfer that can use the fallback path, including a fastpath
transfer that turns out not to need it.

If a fastpath transfer fails in a way the fallback path can handle, hipFile
retries it on the fallback path, still in stream order.

Unless the stream was registered with ``HIPFILE_STREAM_FIXED_FILE_SIZE``, the
size is read again when the transfer runs. The size passed when the transfer is
queued is an upper bound: work queued earlier on the stream may lower it before
the transfer runs, but not raise it, even if the buffer has room. A larger size
fails the transfer with ``-hipFileInvalidValue`` in ``bytes_read_p`` or
``bytes_written_p``. This also applies to a fastpath transfer that falls back.

On the default stream (a null stream handle, ``hipStreamPerThread``, or
``hipStreamLegacy``), the call is synchronous instead: it synchronizes the
stream, runs the transfer, and returns only after the transfer has finished,
with the result already written to ``bytes_read_p`` or ``bytes_written_p``.
This matches cuFile's documented behavior for the default stream. Registering
or deregistering the default stream does nothing and returns success.

hipFile allocates a registered stream's pinned bounce buffer and signal memory
the first time the stream is used for asynchronous I/O, and can free them when
the stream is deregistered. Freeing them synchronizes all streams on the device,
so do not deregister a stream that has processed I/O while another stream on the
same device is blocked --- for example, one held with a wait value you have not
yet released --- because the call will hang until that stream unblocks.
Deregistering a stream that never processed asynchronous I/O frees nothing.

Asynchronous I/O accepts only device memory. ``hipFileReadAsync()`` and
``hipFileWriteAsync()`` return ``hipFileAsyncNotSupported`` for a buffer
registered from host memory; use the synchronous ``hipFileRead()`` and
``hipFileWrite()`` for host buffers.

Stream registration flags
===========================

Flags passed to ``hipFileStreamRegister`` to optimize stream processing when
transfer parameters are known at registration time.

.. doxygengroup:: stream_flags
   :content-only:

Asynchronous I/O and stream registration functions
====================================================

Functions to enqueue non-blocking reads and writes on HIP streams and to
register and deregister streams with the hipFile driver.

.. doxygengroup:: async
   :content-only:
