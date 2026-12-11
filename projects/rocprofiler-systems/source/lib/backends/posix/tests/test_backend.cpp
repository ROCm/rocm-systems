// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/posix/backend.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <signal.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

// Covers the posix backend helpers that are pure functions of their input and the file
// system reads, run against a temporary directory. The system call wrappers are mocked
// in test_dynamic_dependency_listing.cpp.
namespace
{
using ::rocprofsys::backends::posix::backend;

TEST(posix_backend_test, exited_successfully_on_exit_code_zero)
{
    EXPECT_TRUE(backend::exited_successfully(W_EXITCODE(0, 0)));
}

TEST(posix_backend_test, not_exited_successfully_on_nonzero_exit_code)
{
    EXPECT_FALSE(backend::exited_successfully(W_EXITCODE(1, 0)));
}

TEST(posix_backend_test, not_exited_successfully_when_killed_by_signal)
{
    EXPECT_FALSE(backend::exited_successfully(W_EXITCODE(0, SIGKILL)));
}

TEST(posix_backend_test, last_call_interrupted_when_errno_is_eintr)
{
    errno = EINTR;
    EXPECT_TRUE(backend::last_call_interrupted());
}

TEST(posix_backend_test, last_call_not_interrupted_on_other_errors)
{
    errno = EIO;
    EXPECT_FALSE(backend::last_call_interrupted());
}

TEST(posix_backend_test, current_tid_of_main_thread_is_the_process_id)
{
    const auto tid = backend::current_tid();

    EXPECT_EQ(tid, ::getpid());
}

// A temporary directory that exists for the lifetime of the object.
class temp_directory
{
public:
    temp_directory()
    : m_path{ std::filesystem::temp_directory_path() /
              ("posix_backend_test_" + std::to_string(::getpid())) }
    {
        std::filesystem::create_directories(m_path);
    }

    ~temp_directory() { std::filesystem::remove_all(m_path); }

    temp_directory(const temp_directory&)            = delete;
    temp_directory& operator=(const temp_directory&) = delete;
    temp_directory(temp_directory&&)                 = delete;
    temp_directory& operator=(temp_directory&&)      = delete;

    [[nodiscard]] const std::filesystem::path& path() const { return m_path; }

    std::filesystem::path write_file(const std::string& name, const std::string& content)
    {
        const auto file = m_path / name;
        std::ofstream{ file } << content;
        return file;
    }

private:
    std::filesystem::path m_path;
};

TEST(posix_backend_files, read_file_returns_the_whole_content)
{
    temp_directory directory;
    const auto     path = directory.write_file("data", "first\nsecond\n");

    EXPECT_EQ(backend::read_file(path.string()), "first\nsecond\n");
}

TEST(posix_backend_files, read_file_of_an_empty_file_is_an_empty_string)
{
    temp_directory directory;
    const auto     path = directory.write_file("empty", "");

    EXPECT_EQ(backend::read_file(path.string()), "");
}

TEST(posix_backend_files, read_file_of_a_missing_file_is_nullopt)
{
    const temp_directory directory;
    EXPECT_FALSE(backend::read_file((directory.path() / "missing").string()).has_value());
}

TEST(posix_backend_files, list_directory_returns_the_entry_names)
{
    temp_directory directory;
    directory.write_file("b", "");
    directory.write_file("a", "");

    auto names = backend::list_directory(directory.path().string());

    ASSERT_TRUE(names.has_value());
    std::sort(names->begin(), names->end());
    EXPECT_EQ(*names, (std::vector<std::string>{ "a", "b" }));
}

TEST(posix_backend_files, list_directory_of_a_missing_directory_is_nullopt)
{
    const temp_directory directory;
    EXPECT_FALSE(
        backend::list_directory((directory.path() / "missing").string()).has_value());
}
}  // namespace
