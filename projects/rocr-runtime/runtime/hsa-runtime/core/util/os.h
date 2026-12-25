////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2025, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

// Minimal operating system abstraction interfaces.

#ifndef HSA_RUNTIME_CORE_UTIL_OS_H_
#define HSA_RUNTIME_CORE_UTIL_OS_H_

#include <chrono>
#include <string>
#include <vector>
#include "inc/hsa.h"
#include "utils.h"

#ifdef __FreeBSD__
// FreeBSD lacks a few Linux-only mmap(2)/madvise(2)/clock flags that the OS
// abstraction and its callers use unconditionally.  Each has a benign
// equivalent here, so define the Linux spelling rather than guarding every use.
#include <sys/mman.h>
#include <time.h>

// Retired in FreeBSD 11; overcommit is the default, so requesting it is a no-op.
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

// No transparent-hugepage advice exists; 0 is MADV_NORMAL, i.e. "no preference".
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 0
#endif

// No non-NTP-adjusted monotonic clock is exposed; plain CLOCK_MONOTONIC is the
// closest equivalent and is already what FreeBSD's CLOCK_BOOTTIME maps to.
#ifndef CLOCK_MONOTONIC_RAW
#define CLOCK_MONOTONIC_RAW CLOCK_MONOTONIC
#endif
#endif  // __FreeBSD__

namespace rocr {
namespace os {
typedef void* LibHandle;
typedef void* Semaphore;
typedef void* Mutex;
typedef void* Thread;
typedef void* EventHandle;

typedef enum {
  OS_THREAD_PRIORITY_DEFAULT    = -1,
  OS_THREAD_PRIORITY_HIGH       = 254,
  OS_THREAD_PRIORITY_MAX        = 255,
} ThreadPriority;

enum class os_t { OS_WIN = 0, OS_LINUX, COUNT };
static __forceinline std::underlying_type<os_t>::type os_index(os_t val) {
  return std::underlying_type<os_t>::type(val);
}

#ifdef _WIN32
static const os_t current_os = os_t::OS_WIN;
#elif defined(__linux__) || defined(__FreeBSD__)
// OS_LINUX selects the POSIX implementation, which FreeBSD shares.
static const os_t current_os = os_t::OS_LINUX;
#else
static_assert(false, "Operating System not detected!");
#endif

/// @brief: Loads dynamic library based on file name. Return value will be NULL
/// if failed. Uses platform-specific mechanisms to keep the library mapped
/// after close (RTLD_NODELETE on Linux, module pinning on Windows) to prevent
/// crashes when libraries have circular dependencies back to ROCR.
/// @param: filename(Input), file name of the library.
/// @return: LibHandle.
LibHandle LoadLib(std::string filename);

/// @brief: Gets the address of exported symbol. Return NULl if failed.
/// @param: lib(Input), library handle which exporting from.
/// @param: export_name(Input), the name of the exported symbol.
/// @return: void*.
void* GetExportAddress(LibHandle lib, std::string export_name);

/// @brief: Closes the dynamic library handle. Note: With RTLD_NODELETE on Linux
/// or module pinning on Windows, this decrements the reference count but may not
/// actually unmap the library from memory.
/// @param: lib(Input), library handle to close.
bool CloseLib(LibHandle lib);

/// @brief: Lists loaded tool libraries that contain
/// symbol HSA_AMD_TOOL_PRIORITY
/// @return: List of library handles
std::vector<LibHandle> GetLoadedToolsLib();

/// @brief: Returns the library's path name.
/// @param: lib(Input), libray handle
/// @return: Path name of library
std::string GetLibraryName(LibHandle lib);

/// @brief: Returns a path in the directory of the library containing an address.
/// @param: address(Input), address within the library
/// @param: filename(Input), file name to append to the library directory
/// @return: Path name adjacent to the library
std::string GetAdjacentLibraryPath(const void* address, const std::string& filename);

/// @brief: Creates a Semaphore, will return NULL if failed.
/// @param: void.
/// @return: Semaphore.
#undef CreateSemaphore
Semaphore CreateSemaphore();

/// @brief: Waits for the semaphore. This is a blocking wait.
/// If the Semaphore is signalled, this function will return.
/// @param: sem(Input), handle to the semaphore.
/// @return: void.
bool WaitSemaphore(Semaphore sem);

/// @brief: Post/Signal/Wake-up the semaphore
/// @param: sem(Input), handle to the semaphore.
/// @return: void.
void PostSemaphore(Semaphore sem);

/// @brief: Destroys the semaphore.
/// @param: sem(Input), handle to the semaphore.
/// @return: void.
void DestroySemaphore(Semaphore sem);

/// @brief: Creates a mutex, will return NULL if failed.
/// @param: void.
/// @return: Mutex.
#undef CreateMutex
Mutex CreateMutex();

/// @brief: Tries to acquire the mutex once, if successed, return true.
/// @param: lock(Input), handle to the mutex.
/// @return: bool.
bool TryAcquireMutex(Mutex lock);

/// @brief: Aquires the mutex, if the mutex is locked, it will wait until it is
/// released. If the mutex is acquired successfully, it will return true.
/// @param: lock(Input), handle to the mutex.
/// @return: bool.
bool AcquireMutex(Mutex lock);

/// @brief: Releases the mutex.
/// @param: lock(Input), handle to the mutex.
/// @return: void.
void ReleaseMutex(Mutex lock);

/// @brief: Destroys the mutex.
/// @param: lock(Input), handle to the mutex.
/// @return: void.
void DestroyMutex(Mutex lock);

/// @brief: Puts current thread to sleep.
/// @param: delayInMs(Input), time in millisecond for sleeping.
/// @return: void.
void Sleep(int delayInMs);

/// @brief: Puts current thread to sleep.
/// @param: delayInMs(Input), time in millisecond for sleeping.
/// @return: void.
void uSleep(int delayInUs);

/// @brief: Yields current thread.
/// @param: void.
/// @return: void.
void YieldThread();

typedef void (*ThreadEntry)(void*);

/// @brief: Creates a thread will return NULL if failed.
/// @param: entry_function(Input), a pointer to the function which the thread
/// starts from.
/// @param: entry_argument(Input), a pointer to the argument of the thread
/// function.
/// @param: stack_size(Input), size of the thread's stack, 0 by default.
/// @param: priority(Input), thread priority.
/// @return: Thread, a handle to thread created.
Thread CreateThread(ThreadEntry entry_function, void* entry_argument,
                    uint stack_size = 0, int priority = OS_THREAD_PRIORITY_DEFAULT);

/// @brief: Destroys the thread.
/// @param: thread(Input), thread handle to what will be destroyed.
/// @return: void.
void CloseThread(Thread thread);

/// @brief: Waits for specific thread to finish, if successful, return true.
/// @param: thread(Input), handle to waiting thread.
/// @return: bool.
bool WaitForThread(Thread thread);

/// @brief: Waits for multiple threads to finish, if successful, return true.
/// @param; threads(Input), a pointer to a list of thread handle.
/// @param: thread_count(Input), number of threads to be waited on.
/// @return: bool.
bool WaitForAllThreads(Thread* threads, uint thread_count);

/// @brief: Determines if environment key is set.
/// @param: env_var_name(Input), name of the environment value.
/// @return: bool, true for binding any value to environment key,
/// including an empty string. False otherwise
bool IsEnvVarSet(std::string env_var_name);

/// @brief: Sets the environment value.
/// @param: env_var_name(Input), name of the environment value.
/// @param: env_var_value(Input), value of the environment value.s
/// @return: void.
void SetEnvVar(std::string env_var_name, std::string env_var_value);

/// @brief: Gets the value of environment value.
/// @param: env_var_name(Input), name of the environment value.
/// @return: std::string, value of the environment value, returned as string.
std::string GetEnvVar(std::string env_var_name);

/// @brief: Gets the process ID.
/// @param: void
/// @return: int, process ID returned as int.
int GetProcessId();

/// @brief: Gets the max virtual memory size accessible to the application.
/// @param: void.
/// @return: size_t, size of the accessible memory to the application.
size_t GetUserModeVirtualMemorySize();

/// @brief: Gets the max physical host system memory size.
/// @param: void.
/// @return: size_t, size of the physical host system memory.
size_t GetUsablePhysicalHostMemorySize();

/// @brief: Gets the virtual memory base address. It is hardcoded to 0.
/// @param: void.
/// @return: uintptr_t, always 0.
uintptr_t GetUserModeVirtualMemoryBase();

/// @brief os event api, create an event
/// @param: auto_reset whether an event can reset the status automatically
/// @param: init_state initial state of the event
/// @return: event handle
EventHandle CreateOsEvent(bool auto_reset, bool init_state);

/// @brief os event api, destroy an event
/// @param: event handle
/// @return: whether destroy is correct
int DestroyOsEvent(EventHandle event);

/// @brief os event api, wait on event
/// @param: event Event handle
/// @param: milli_seconds wait time
/// @return: Indicate success or timeout
int WaitForOsEvent(EventHandle event, unsigned int milli_seconds);

/// @brief os event api, set event state
/// @param: event Event handle
/// @return: Whether event set is correct
int SetOsEvent(EventHandle event);

/// @brief os event api, reset event state
/// @param: event Event handle
/// @return: Whether event reset is correct
int ResetOsEvent(EventHandle event);

/// @brief reads a clock which is deemed to be accurate for elapsed time
/// measurements, though not necessarilly fast to query
/// @return clock counter value
uint64_t ReadAccurateClock();

/// @brief retrieves the frequency in Hz of the unit used in ReadAccurateClock.
/// It does not necessarilly reflect the resolution of the clock, but is the
/// value needed to convert a difference in the clock's counter value to elapsed
/// seconds.  This frequency does not change at runtime.
/// @return returns the frequency
uint64_t AccurateClockFrequency();

/// @brief read the system clock which serves as the HSA system clock
/// counter in KFD.
uint64_t ReadSystemClock();

/// @brief read the system clock frequency
uint64_t SystemClockFrequency();

struct cpuid_t {
  char ManufacturerID[13];  // 12 char, NULL terminated
  bool mwaitx;
  bool clflushopt;
};

/// @brief parse CPUID
/// @param: cpuinfo struct to be filled
bool ParseCpuID(cpuid_t* cpuinfo);

//! Return the default os page size.
size_t PageSize();

/// @brief CPU time in nanoseconds
/// @param: None
uint64_t TimeNanos();

using address = char*;
enum MemProt { MEM_PROT_NONE = 0, MEM_PROT_READ, MEM_PROT_RW, MEM_PROT_RWX };

/// @brief Reserves a chunk of memory (priv | anon | noreserve)
/// @param:
void* ReserveMemory(void* start, size_t size, size_t alignment = 0,
                    MemProt prot = MEM_PROT_NONE);

/// Release a chunk of memory reserved with reserveMemory.
bool ReleaseMemory(void* addr, size_t size);
/// Commit a chunk of memory previously reserved with reserveMemory.
bool CommitMemory(void* addr, size_t size, MemProt prot = MEM_PROT_NONE);
/// Uncommit a chunk of memory previously committed with commitMemory.
bool UncommitMemory(void* addr, size_t size);
/// Changes the Protection of a region of committed pages in virtual address space
bool UnmapMemory(void* addr, size_t size);
bool MapMemory(void* addr, size_t size, MemProt prot, int fd, uint64_t cpu_addr);

/// Close a dmabuf file descriptor and set *dmabuf to -1.
hsa_status_t DmaBufClose(int* dmabuf);

/// Duplicate a dmabuf file descriptor. Returns the new fd, or -1 on failure.
int DmaBufDup(int dmabuf);

bool ProtectMemory(void* va, size_t size, MemProt perms);

uint64_t HostTotalPhysicalMemory();

/// Find First Set for any OS
int Ffs(int i);

/// Find the count of leading zeros
int Ctz(uint64_t i);

/// Population count (number of set bits)
int Popcount(uint32_t i);

/// Shared library or DLL load error
char* DlError();

// IPC socket abstraction for cross-process handle (FD / HANDLE) passing.
typedef intptr_t IPCSocket;
static const IPCSocket INVALID_SOCKET_VALUE = -1;

/// @brief Create an IPC server socket bound to an abstract name and listening.
/// @param name Abstract socket name (will be prefixed internally on each platform).
/// @param backlog Maximum pending connections.
/// @return IPCSocket handle, or invalid handle (-1) on failure.
IPCSocket CreateIPCServer(const char* name, int backlog);

/// @brief Accept a connection on an IPC server socket (blocking).
/// @param server Server socket returned by CreateIPCServer.
/// @return Connected IPCSocket handle, or invalid handle (-1) on failure.
IPCSocket AcceptIPCConnection(IPCSocket server);

/// @brief Connect to a named IPC server with retry/timeout.
/// @param name Abstract socket name matching the server.
/// @param timeout Total timeout.
/// @param retryInterval Sleep interval between retries.
/// @return Connected IPCSocket handle, or invalid handle (-1) on failure/timeout.
IPCSocket ConnectToIPCServer(const char* name, std::chrono::milliseconds timeout,
                             std::chrono::milliseconds retryInterval);

/// @brief Create an IPC server with an OS-generated, collision-free name.
/// The OS layer chooses the name and returns a 32-bit token that importers
/// pass to ConnectToIPCServerByToken(). Tokens are only meaningful on the
/// same host (and, on Linux, within the same network namespace).
/// Linux:   abstract-socket autobind; the token is the kernel-assigned
///          5-hex-digit name, unique per network namespace, which avoids the
///          cross-container collisions of pid-derived names (identical
///          namespaced pids in a shared network namespace).
/// Windows: named pipe derived from the process id, which is globally unique
///          system-wide (no pid-namespace aliasing).
/// @param token_out Receives the connection token for importers.
/// @param backlog Maximum pending connections.
/// @return IPCSocket handle, or invalid handle (-1) on failure.
IPCSocket CreateIPCServerUnique(uint32_t* token_out, int backlog);

/// @brief Connect to a server created by CreateIPCServerUnique on this host.
/// @param token Token produced by CreateIPCServerUnique.
/// @param timeout Total timeout.
/// @param retryInterval Sleep interval between retries.
/// @return Connected IPCSocket handle, or invalid handle (-1) on failure/timeout.
IPCSocket ConnectToIPCServerByToken(uint32_t token, std::chrono::milliseconds timeout,
                                    std::chrono::milliseconds retryInterval);

/// @brief Set the receive timeout on an IPC socket.
/// @param sock IPCSocket connection handle.
/// @param timeout Receive timeout.
void SetIPCSocketRecvTimeout(IPCSocket sock, std::chrono::seconds timeout);

/// @brief Read data from an IPC socket.
/// @param conn IPCSocket connection handle.
/// @param buf Destination buffer.
/// @param len Number of bytes to read.
/// @return Number of bytes read, or -1 on error.
int IPCSocketRead(IPCSocket conn, void* buf, size_t len);

/// @brief Write data to an IPC socket.
/// @param conn IPCSocket connection handle.
/// @param buf Source buffer.
/// @param len Number of bytes to write.
/// @return Number of bytes written, or -1 on error.
int IPCSocketWrite(IPCSocket conn, const void* buf, size_t len);

/// @brief Send a native handle (FD on Linux, HANDLE on Windows) over an IPC socket.
/// Uses SCM_RIGHTS on Linux; DuplicateHandle on Windows.
/// @param conn IPCSocket connection handle.
/// @param handle The native handle/fd to send (intptr_t to hold pointer-sized HANDLEs on Windows).
/// @return 0 on success, -1 on failure.
int IPCSendHandle(IPCSocket conn, intptr_t handle);

/// @brief Receive a native handle (FD on Linux, HANDLE on Windows) from an IPC socket.
/// @param conn IPCSocket connection handle.
/// @return The received handle/fd as intptr_t, or -1 on failure.
intptr_t IPCRecvHandle(IPCSocket conn);

/// @brief Check whether the peer on an accepted IPC connection belongs to the
/// same OS user as the current process.
///
/// IPC GPU-buffer sharing is only supported between cooperating processes of a
/// single user. The server socket lives in an abstract namespace, which ignores
/// filesystem permissions, so without this check any process in the same network
/// namespace could request an exported dma-buf descriptor. The server uses this
/// to reject connections from other users.
/// @param conn Accepted IPCSocket connection handle.
/// @return true if the peer's effective uid matches this process's effective uid;
///         false otherwise, including when the peer credentials are unavailable.
bool IsIPCSocketPeerSameUser(IPCSocket conn);

/// @brief Close any IPC socket (server or connection).
/// @param sock IPCSocket handle to close.
void CloseIPCSocket(IPCSocket sock);

}   //  namespace os
}   //  namespace rocr

#endif  // HSA_RUNTIME_CORE_UTIL_OS_H_
