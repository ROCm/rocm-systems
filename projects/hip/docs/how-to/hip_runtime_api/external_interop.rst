.. meta::
   :description: HIP provides an external resource interoperability API that
                 allows efficient data sharing between HIP's computing power and
                 OpenGL's graphics rendering.
   :keywords: AMD, ROCm, HIP, external, interop, interoperability

*******************************************************************************
External resource interoperability
*******************************************************************************

This feature allows HIP to work with resources -- like memory and semaphores --
created by other APIs. This means resources can be used from APIs like CUDA,
OpenCL and Vulkan within HIP, making it easier to integrate HIP into existing
projects.

To use external resources in HIP, you typically follow these steps:

- Import resources from other APIs using HIP provided functions
- Use external resources as if they were created in HIP
- Destroy the HIP resource object to clean up

Semaphore functions
===============================================================================

Semaphore functions are essential for synchronization in parallel computing.
These functions facilitate communication and coordination between different
parts of a program or between different programs. By managing semaphores, tasks
are executed in the correct order, and resources are utilized effectively.
Semaphore functions ensure smooth operation, preventing conflicts and
maintaining the integrity of processes; upholding the integrity and performance
of concurrent processes.

External semaphore functions can be used in HIP as described in :ref:`external_resource_interoperability_reference`.

Memory functions
===============================================================================

HIP external memory functions focus on the efficient sharing and management of
memory resources. These functions enable importing memory created by external
systems, enabling the HIP program to use this memory seamlessly. Memory
functions include mapping memory for effective use and ensuring proper cleanup
to prevent resource leaks. This is critical for performance, particularly in
applications handling large datasets or complex structures such as textures in
graphics. Proper memory management ensures stability and efficient resource
utilization.

Importing a Linux dma-buf from another exporter
-------------------------------------------------------------------------------

With KFD ioctl version 1.12 or later (Linux 6.4, or a matching amdgpu DKMS
driver), :cpp:func:`hipImportExternalMemory` with
``hipExternalMemoryHandleTypeOpaqueFd`` also imports system-memory dma-bufs,
such as a ``udmabuf`` over a ``memfd``. This lets the GPU use host memory that
another process owns, without a copy.

.. code-block:: cpp

   // dmabuf_fd: for example, UDMABUF_CREATE over a memfd sealed with F_SEAL_SHRINK.
   hipExternalMemoryHandleDesc desc = {};
   desc.type = hipExternalMemoryHandleTypeOpaqueFd;
   desc.handle.fd = dmabuf_fd;  // HIP doesn't close it
   desc.size = size;
   hipExternalMemory_t ext_mem;
   hipImportExternalMemory(&ext_mem, &desc);

   hipExternalMemoryBufferDesc buffer_desc = {};
   buffer_desc.size = size;
   void* ptr;
   hipExternalMemoryGetMappedBuffer(&ptr, ext_mem, &buffer_desc);

Imported memory of this kind has the following properties:

- It is coarse-grained host memory. Writes from the CPU and the GPU are
  visible to each other only at synchronization points, such as the end of a
  kernel or a ``hipStreamSynchronize`` call.
- ``ptr`` is a device address. The CPU uses its own mapping of the ``memfd``
  or the dma-buf.
- To use the memory on several devices, import it once on each device.
- With ``udmabuf``, the pages stay in place while the dma-buf exists, because
  ``udmabuf`` holds a reference to them.
- ``udmabuf`` limits the size of one buffer with the ``size_limit_mb`` module
  parameter, in MiB. Before Linux 7.3 the default is 64; to raise it, use for
  example ``modprobe udmabuf size_limit_mb=2047``. Older kernels also cap one
  ``udmabuf`` at 2 GiB; use several buffers for more memory.

Example
===============================================================================

ROCm examples include a
`HIP--Vulkan interoperation example <https://github.com/ROCm/rocm-examples/tree/develop/HIP-Basic/vulkan_interop>`_
demonstrates how to perform interoperation between HIP and Vulkan.

In this example, a simple HIP kernel is used to compute a sine wave, which is
then rendered to a window as a graphical output using Vulkan. The process
requires several initialization steps, such as setting up a HIP context,
creating a Vulkan instance, and configuring the GPU device and queue. After
these initial steps, the kernel executes the sine wave computation, and Vulkan
continuously updates the window framebuffer to display the computed data until
the window is closed.

The following code converts a Vulkan memory handle to its equivalent HIP
handle. The input ``VkDeviceMemory`` and the created HIP memory represents the
same physical area of GPU memory, through the handles of each respective API.
Writing to the buffer in one API will allow us to read the results through the
other. Note that access to the buffer should be synchronized between the APIs,
for example using queue syncs or semaphores.

.. <!-- spellcheck-disable -->

.. literalinclude:: ../../tools/example_codes/external_interop.hip
   :start-after: // [Sphinx vulkan memory to hip start]
   :end-before: // [Sphinx vulkan memory to hip end]
   :language: cpp

.. <!-- spellcheck-enable -->

The Vulkan semaphore is converted to HIP semaphore shown in the following
example. Signaling on the semaphore in one API will allow the other API to wait
on it, which is how we can guarantee synchronized access to resources in a
cross-API manner.

.. <!-- spellcheck-disable -->

.. literalinclude:: ../../tools/example_codes/external_interop.hip
   :start-after: // [Sphinx semaphore import start]
   :end-before: // [Sphinx semaphore import end]
   :language: cpp

.. <!-- spellcheck-enable -->

When the HIP external memory is exported from Vulkan and imported to HIP, it is
not yet ready for use. The Vulkan handle is shared, allowing for memory sharing
rather than copying during the export process. To actually use the memory, we
need to map it to a pointer so that we may pass it to the kernel so that it can
be read from and written to. The external memory map to HIP in the following
example:

.. <!-- spellcheck-disable -->

.. literalinclude:: ../../tools/example_codes/external_interop.hip
   :start-after: // [Sphinx map external memory start]
   :end-before: // [Sphinx map external memory end]
   :language: cpp

.. <!-- spellcheck-enable -->

Wait for buffer is ready and not under modification at Vulkan side:

.. <!-- spellcheck-disable -->

.. literalinclude:: ../../tools/example_codes/external_interop.hip
   :start-after: // [Sphinx wait semaphore start]
   :end-before: // [Sphinx wait semaphore end]
   :language: cpp

.. <!-- spellcheck-enable -->

The sinewave kernel implementation:

.. <!-- spellcheck-disable -->

.. literalinclude:: ../../tools/example_codes/external_interop.hip
   :start-after: [Sphinx sinewave kernel start]
   :end-before: // [Sphinx sinewave kernel end]
   :language: cpp

.. <!-- spellcheck-enable -->

Signal to Vulkan that we are done with the buffer and that it can proceed with
rendering:

.. <!-- spellcheck-disable -->

.. literalinclude:: ../../tools/example_codes/external_interop.hip
   :start-after: // [Sphinx signal semaphore start]
   :end-before: // [Sphinx signal semaphore end]
   :language: cpp

.. <!-- spellcheck-enable -->