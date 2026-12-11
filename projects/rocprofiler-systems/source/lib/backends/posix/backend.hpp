// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <signal.h>
#include <string>
#include <string_view>
#include <sys/poll.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace rocprofsys::backends::posix
{
/// Backend that makes the real system calls and file reads. Every POSIX type, constant
/// and macro its users need stays behind this struct.
struct backend
{
    // Define pid_type as pid_t; "pid_type = pid_t" triggers clang-tidy
    using pid_type = decltype(::fork());

    static int      pipe(int* fds) { return ::pipe(fds); }
    static pid_type fork() { return ::fork(); }
    /// Kernel thread id of the calling thread
    static pid_type current_tid() { return static_cast<pid_type>(::syscall(SYS_gettid)); }
    static int      close(int descriptor) { return ::close(descriptor); }
    /// Make descriptor this process's stdout. Returns <0 on error.
    static int redirect_stdout(int descriptor)
    {
        return ::dup2(descriptor, STDOUT_FILENO);
    }
    static int execve(const char* path, char* const* argv, char* const* envp)
    {
        return ::execve(path, argv, envp);
    }
    // Must stay ::_exit, not std::exit: the forked child must not run the parent's
    // atexit handlers or flush its stdio buffers
    [[noreturn]] static void exit_immediately(int status) { ::_exit(status); }
    /// Wait until descriptor has data or EOF to read.
    /// Returns >0 when readable, 0 on timeout, <0 on error.
    static int wait_readable(int descriptor, std::chrono::milliseconds timeout)
    {
        auto pfd = pollfd{ .fd = descriptor, .events = POLLIN, .revents = 0 };
        return ::poll(&pfd, 1, static_cast<int>(timeout.count()));
    }
    static ssize_t read(int descriptor, void* buf, size_t count)
    {
        return ::read(descriptor, buf, count);
    }
    /// Kill pid with a signal it cannot catch or ignore
    static int force_kill(pid_type pid) { return ::kill(pid, SIGKILL); }
    /// Block until pid ends and store its status. Returns <0 on error.
    static pid_type wait_for_exit(pid_type pid, int* status)
    {
        return ::waitpid(pid, status, 0);
    }
    /// True if a wait_for_exit status reports a normal exit with code 0
    static bool exited_successfully(int status)
    {
        // Included <sys/wait.h> is correct for W* macros, but <stdlib.h> arrives earlier
        // through the standard library headers, so glibc defines the W* macros there,
        // <sys/wait.h> skips them, and clang-tidy reports no direct include.
        // NOLINTNEXTLINE(misc-include-cleaner)
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    /// True if the last failed call was interrupted by a signal and can be retried
    static bool last_call_interrupted() { return errno == EINTR; }
    /// The process environment: NULL-terminated, may itself be NULL
    static char* const* environ() { return ::environ; }
    /// Names of the entries of a directory. std::nullopt when it cannot be opened or
    /// read to the end; a partial listing is never returned.
    static std::optional<std::vector<std::string>> list_directory(std::string_view path)
    {
        std::error_code                     error;
        std::filesystem::directory_iterator entry{ path, error };
        if(error)
        {
            return std::nullopt;
        }

        std::vector<std::string> names;
        for(const std::filesystem::directory_iterator end; entry != end;
            entry.increment(error))
        {
            names.push_back(entry->path().filename().string());
        }
        if(error)
        {
            return std::nullopt;
        }
        return names;
    }
    /// Whole content of a file. std::nullopt when it cannot be opened.
    static std::optional<std::string> read_file(std::string_view path)
    {
        std::ifstream file{ std::string{ path } };
        if(!file)
        {
            return std::nullopt;
        }
        return std::string{ std::istreambuf_iterator<char>{ file },
                            std::istreambuf_iterator<char>{} };
    }
};
}  // namespace rocprofsys::backends::posix
