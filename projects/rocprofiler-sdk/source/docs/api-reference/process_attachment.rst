.. meta::
  :description: Technical guide for implementing ROCprofiler-SDK process attachment
  :keywords: ROCprofiler-SDK, rocattach, attach, detach, process attachment, ptrace, dynamic profiling, tool development

.. _process_attachment_implementation:

********************************************************************************
Implementing process attachment tools
********************************************************************************

Overview
========

This topic provides the technical details needed to implement a process attachment tool similar to ``rocprofv3 --attach``. Process attachment allows profiling tools to dynamically attach to running GPU applications without requiring application restart. The implementation can use either the provided Python or exported C functions.

Prerequisites
=============

Complete the following steps before attaching to a running process.

.. _process_attachment_enable:

Enable attachment support in the target process
-----------------------------------------------

A process only accepts an attachment if ``rocprofiler-register`` loaded the attachment library when the process started. Otherwise, attachment fails. Enable attachment support in one of these two ways:

- Set ``ROCP_TOOL_ATTACH=1`` in the environment of the target process before it starts. This is the recommended approach. It applies only to processes you launch after setting the variable.

  .. code-block:: shell

     $ export ROCP_TOOL_ATTACH=1
     $ ./myapp &

- Build and install ``rocprofiler-register`` with ``ROCPROFILER_REGISTER_BUILD_DEFAULT_ATTACHMENT=ON``. This makes attachment the default for every process that loads the resulting library, so no environment variable is needed.

  .. code-block:: shell

     $ cmake -B build-rocp-reg /path/to/rocprofiler-register \
           -DROCPROFILER_REGISTER_BUILD_DEFAULT_ATTACHMENT=ON \
           -DCMAKE_INSTALL_PREFIX=/opt/rocm
     $ cmake --build build-rocp-reg --target all --parallel $(nproc)
     $ cmake --build build-rocp-reg --target install

  Because this behavior is compiled into ``librocprofiler-register.so``, the target process must load the rebuilt library for the change to take effect. For the full build and install procedure, see the `rocprofiler-register README <https://github.com/ROCm/rocm-systems/tree/develop/projects/rocprofiler-register#build-and-installation>`_.

Attachment capability and startup profiling can coexist. Enabling attachment
initializes the attachment listener even when the process exposes
``rocprofiler_configure`` or already has an active startup or anytime client.
On the first attachment, each requested tool is registered as an additional
client using anytime initialization. Detach and reattach affect only that
retained attachment-client group.

``ROCPROFILER_REGISTER_FORCE_LOAD`` continues to control startup SDK loading;
it does not enable or disable the attachment listener. The current
implementation reuses the colon-delimited tool list configured by the first
attachment. This is a temporary implementation detail, not a client-lifecycle
guarantee. Attaching a different tool list, changing the enabled service set,
or attaching a tool DSO that is already active as a non-attachment client is
not currently supported. A
request that changes the enabled service set fails the attachment request
without terminating the target process. Environment changes from a failed
attachment request are rolled back so the retained configuration can be used
again.

Repeated attachment is currently supported only for regular dispatch ATT.
Repeated ATT no-intercept, consecutive-kernel, and selected-region sessions are
unsupported because those modes retain or destroy process-lifetime state that
cannot yet be reset at an attachment-session boundary.

Queues created through ``hsa_amd_queue_create`` retain the runtime's descriptor
validation and placement semantics but are not currently intercepted for
attachment. Work submitted only through those queues is therefore not profiled.

Injected environment lifetime
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A successful attachment writes the forwarded ``ROCPROF_*`` and
``ROCPROFILER_*`` variables into the target process environment. The current
implementation does not restore overwritten values on detach, so those values
remain visible to the application and are inherited by processes it
subsequently creates. Failed attachment requests restore the values they
overwrote.

The writes are performed from the attachment background thread. Application
threads reading the process environment concurrently can therefore observe the
transition from the previous values to the injected values. Tools and
applications must not rely on an atomic environment snapshot during attach.

Use ``rocprofiler-register``, ``rocprofiler-sdk``, and
``rocprofiler-sdk-attach`` packages from the same ROCm release. Attachment uses
private cross-library entry points that are versioned together.

.. _process_attachment_permissions:

Obtain permission to trace the target process
---------------------------------------------

Attachment requires permission to trace the target process. Run the attaching tool as the user owning the target process or as root. To confirm you have the required access, check whether you can open the ``/proc/<PID>/mem`` file of the target process.

.. code-block:: shell

   $ PID=12345
   $ { : < /proc/$PID/mem; } 2>/dev/null && echo "ptrace allowed" || echo "ptrace denied"

The kernel guards this file with the same permission check it applies to a ``ptrace`` attach. A successful open confirms user ownership and the correct Yama ptrace scope, but not container restrictions or the other mechanisms described below. If the open is denied, or if attachment fails despite a successful open, review the restrictions that follow.

**Yama ptrace scope**

Some Linux distributions, including recent Ubuntu releases, use the Yama security module to restrict which processes can be traced. Set the scope to ``0`` to permit attachment. The value reverts to the distribution default on reboot. To persist the change, write the setting to a ``.conf`` file under ``/etc/sysctl.d/``.

.. code-block:: shell

   # Check current setting
   $ cat /proc/sys/kernel/yama/ptrace_scope

   # Temporarily allow attachment (requires root)
   $ sudo sysctl kernel.yama.ptrace_scope=0

.. warning::

   ``kernel.yama.ptrace_scope`` is a system-wide security setting. Setting it to ``0`` allows every process on the system to ``ptrace`` any other process running under the same user, not just the attaching tool.

**Docker containers**

To attach to a process running in a Docker container, start the container with the ``SYS_PTRACE`` capability.

.. code-block:: shell

   $ docker run --cap-add SYS_PTRACE ...

**Other security modules**

Linux security modules such as SELinux and AppArmor, container runtimes, and sandboxing policies can each deny ``ptrace``. If attachment still fails, consult the documentation for the security software in use on your system.

Direct Python execution
===================================

The Python file ``rocprof-attach`` can be directly called to attach to a specific Process ID (PID) and use custom tools within the attachment target.

.. code-block:: bash

   $ rocprof-attach -p 12345 -t path/to/your-tool-library.so -d 5000

In the preceding example, the ``rocprof-attach`` will attach to the process with PID 12345 and the library ``path/to/your-tool-library.so`` will be loaded by ROCprofiler-SDK from within that process. ``detach`` will be called after 5000 milliseconds and ``rocprof-attach`` will exit when detachment is complete.

By default, ``rocprof-attach`` attaches to the target process and all of its descendant processes. To attach only to the specified PID, pass ``--attach-children=false``:

.. code-block:: bash

   $ rocprof-attach -p 12345 -t path/to/your-tool-library.so --attach-children=false

More information can be found by invoking ``rocprof-attach -h``

Python functions
===================================

The python file ``rocprof-attach`` defines an attach function that can be used for attachment:

.. code-block:: python

   def attach(
     pid,
     attach_tool_library,
     attach_duration_msec,
     attach_library=ROCPROF_ATTACH_LIBRARY,
     attach_children=True,
   ):

**Function details**

The attach function performs the entire attachment process, including attachment and detachment, and provides the ability to use custom tools via the ``tool_libraries`` parameter. It also has a simple control flow intended for direct calling from Python. For more complex control, it's recommended to use the explicit attach and detach functions provided by the ``librocprofiler-sdk-rocattach.so`` binary instead.

**Parameters**

- **pid**: Required - PID of process to attach to.
- **attach_tool_library**: Colon delimited list of tool libraries to use.
- **attach_duration_msec**: Optional - Profiling duration in milliseconds.
   - If unspecified, attachment runs until Enter is pressed or SIGINT (Ctrl+C) is received.
- **attach_library**: Optional - Tool library to use for attachment and detachment.
   - Default works for nearly all applications.
   - If unspecified, defaults to the absolute path of ``librocprofiler-sdk-rocattach.so``.
- **attach_children**: Optional - Specifies whether to attach to the target process and all of its descendant processes.
   - Defaults to ``True``; pass ``False`` to attach only to the specified PID.

C Functions
===================================

The C library ``librocprofiler-sdk-rocattach.so`` defines attach and detach functions that can be used for attachment:

.. code-block:: cpp

   extern "C" {
       // Attach to a process and all of its descendant processes
       rocattach_status_t rocattach_attach_tree(int pid) ROCATTACH_API;

       // Attach to a single process only
       rocattach_status_t rocattach_attach(int pid) ROCATTACH_API;

       // Detach from a process and all of its descendant processes
       rocattach_status_t rocattach_detach_tree(int pid) ROCATTACH_API;

       // Detach from a single process (or all sessions when pid=0)
       rocattach_status_t rocattach_detach(int pid) ROCATTACH_API;
   }

**Function Details:**

- **rocattach_attach_tree(int pid)**: Attaches to a process and all of its descendants.
   - Enumerates the full process tree rooted at ``pid`` via ``/proc`` before attaching.
   - Attachment proceeds in breadth-first order from the root.
   - If attachment to an individual process fails, the error is logged and attachment continues with the remaining processes.
   - Returns ``ROCATTACH_STATUS_SUCCESS`` if at least one process in the tree attached, even if the root did not. The attached processes are recorded for ``rocattach_detach_tree``.
   - Returns the status of the last failure if no process attached. Nothing is recorded in that case.
   - The process tree is snapshotted at the time of the call; processes spawned after this point are not included.

- **rocattach_attach(int pid)**: Attaches to a single process only.
   - Takes the target process ID as parameter.
   - Doesn't attach to child processes.
   - When profiling applications that spawn child processes, use ``rocattach_attach_tree`` instead.

- **rocattach_detach_tree(int pid)**: Detaches from a process and all of its descendants.
   - Detaches exactly the processes recorded by the ``rocattach_attach_tree`` call for the same ``pid``; ``/proc`` is not re-enumerated.
   - Returns ``ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT`` if no tree attachment is recorded for ``pid``.
   - Symmetric counterpart to ``rocattach_attach_tree``; use these two together.
   - Reentrant: the sessions lock is held only while the recorded list is taken and during each per-process detach, so concurrent calls from multiple threads are safe.

- **rocattach_detach(int pid)**: Detaches from a single process.
   - Takes the target process ID as a parameter.
   - Ends the active attachment session. The retained attachment client and any
     startup or ordinary anytime clients remain initialized.
   - A PID of 0 can be specified to detach from all the current sessions.

Function call sequence
======================

Initial attachment sequence
---------------------------

The initial attachment process roughly follows this sequence:

1. rocattach_attach(pid) ← Your tool calls this
2. ptrace calls rocprofiler_register_attach(env_buffer)
3. tool_library::rocprofiler_configure(...)
4. tool_library::rocprofiler_configure_attach(...) [optional]
5. tool_library::tool_init(...)
6. tool_library::tool_attach(...) [optional]
7. [Profiling and data collection...]
8. rocattach_detach(pid) ← Your tool calls this
9. ptrace calls rocprofiler_register_detach()
10. tool_library::tool_detach(...) [optional]
11. [Program ends]
12. tool_library::tool_fini(...)

When the optional attachment callbacks are absent, rocprofiler-sdk starts the
tool's registered contexts at step 6 and stops them at step 10.

Current retained-client reattachment sequence
----------------------------------------------

The current implementation retains the first attachment client and uses this
sequence when reattaching to a previously attached process:

1. rocattach_attach(pid) ← Your tool calls this again
2. ptrace calls rocprofiler_register_attach(env_buffer)
3. tool_library::tool_attach(...) [optional]
4. [Continued profiling and data collection...]
5. rocattach_detach(pid) ← Your tool calls this
6. ptrace calls rocprofiler_register_detach()
7. tool_library::tool_detach(...) [optional]

Tool library configuration
==========================

The attachment system can use any tool library. ``librocprofiler-sdk-tool.so`` is used when the environment variable is not set.

.. code-block:: cpp

   // Attachment library to use
   setenv("ROCPROF_ATTACH_TOOL_LIBRARY", "example-tool.so", 1);

Using the attachment functions
===============================

This is a simplified example of how to use these functions in your own attachment tool:

Basic attachment implementation
-------------------------------

.. code-block:: cpp

   #include <rocattach.h>

   #include <dlfcn.h>
   #include <iostream>
   #include <thread>
   #include <chrono>

   class ROCprofilerAttachmentTool {
   private:
       void* attach_lib_handle = nullptr;
       rocattach_status_t (*attach_func)(int) = nullptr;
       rocattach_status_t (*detach_func)(int) = nullptr;

   public:
       bool initialize() {
           // Load the rocprofiler-attach library/binary
           attach_lib_handle = dlopen("librocprofiler-sdk-rocattach.so", RTLD_NOW);
           if (!attach_lib_handle) {
               std::cerr << "Failed to load librocprofiler-sdk-rocattach: " << dlerror() << std::endl;
               return false;
           }

           // Get the attachment function pointers.
           // Use rocattach_attach_tree/rocattach_detach_tree to attach to the process and all
           // its descendants, or rocattach_attach/rocattach_detach for a single process only.
           attach_func = (rocattach_status_t(*)(int))dlsym(attach_lib_handle, "rocattach_attach_tree");
           detach_func = (rocattach_status_t(*)(int))dlsym(attach_lib_handle, "rocattach_detach_tree");

           if (!attach_func || !detach_func) {
               std::cerr << "Failed to find attachment functions" << std::endl;
               return false;
           }

           return true;
       }

       bool attach_to_process(pid_t pid, uint32_t duration_ms) {
           // Validate the target process
           if (kill(pid, 0) != 0) {
               std::cerr << "Target process " << pid << " is not accessible" << std::endl;
               return false;
           }

           std::cout << "Attaching to process " << pid << std::endl;

           // Start attachment - this will handle all ptrace operations
           if (!attach_func(pid))
           {
               return false;
           }

           // Profile for specified duration
           std::cout << "Profiling for " << duration_ms << " milliseconds..." << std::endl;
           std::this_thread::sleep_for(std::chrono::milliseconds(duration_ms));

           // Stop profiling
           if (!detach_func(pid))
           {
               return false;
           }

           std::cout << "Profiling completed" << std::endl;
           return true;
       }

       ~ROCprofilerAttachmentTool() {
           if (attach_lib_handle) {
               dlclose(attach_lib_handle);
           }
       }
   };

Main implementation
--------------------

.. code-block:: cpp

   #include <iostream>
   #include <vector>
   #include <string>
   #include <cstdlib>

   int main(int argc, char* argv[]) {
       if (argc < 2) {
           std::cerr << "Usage: " << argv[0] << " <PID> [duration_ms]" << std::endl;
           std::cerr << "  PID: Process ID to attach to" << std::endl;
           std::cerr << "  duration_ms: Optional profiling duration in milliseconds" << std::endl;
           return 1;
       }

       pid_t target_pid = std::stoi(argv[1]);
       uint32_t duration = (argc > 2) ? std::stoi(argv[2]) : 1000;

       // For this example, the tool library "librocprofiler-sdk-tool.so" is used by
       // default because ROCPROF_ATTACH_TOOL_LIBRARY is not set. These environment
       // variables are used to communicate profiling options to rocprofiler-sdk-tool.
       setenv("ROCPROF_HIP_RUNTIME_API_TRACE", "1", 1);
       setenv("ROCPROF_KERNEL_TRACE", "1", 1);
       setenv("ROCPROF_MEMORY_COPY_TRACE", "1", 1);
       setenv("ROCPROF_OUTPUT_PATH", "./attachment-output", 1);
       setenv("ROCPROF_OUTPUT_FILE_NAME", "attached_profile", 1);

       // Initialize and run attachment tool
       ROCprofilerAttachmentTool tool;
       if (!tool.initialize()) {
           std::cerr << "Failed to initialize attachment tool" << std::endl;
           return 1;
       }

       if (!tool.attach_to_process(target_pid, duration)) {
           std::cerr << "Attachment failed" << std::endl;
           return 1;
       }

       std::cout << "Attachment completed successfully" << std::endl;
       return 0;
   }
