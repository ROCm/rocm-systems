// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Shared helpers of the Kineto tests. The first part needs only gtest and is built
// in both build modes. The zlib part exists only when Kineto is on, because the
// unit tests link zlib only then.

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>

#ifndef PROFILER_HUB_ENABLE_PYTORCH_KINETO
#    error                                                                               \
        "PROFILER_HUB_ENABLE_PYTORCH_KINETO must be defined to 0 or 1 by tests/unit/CMakeLists.txt"
#endif

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
#    include <zlib.h>
#endif

#ifdef _WIN32
#    include <process.h>
#    define PH_TEST_GETPID _getpid
#else
#    include <unistd.h>
#    define PH_TEST_GETPID getpid
#endif

namespace profiler_hub::test
{

/** Environment variable that names the directory of the committed traces. */
inline constexpr const char* kineto_data_env = "KINETO_TEST_DATA_DIR";

/** The trace every build mode reads first. */
inline constexpr const char* kineto_guard_file = "g1_linear_relu.json.gz";

/** The directory in the environment, or an empty path when it is not set. */
[[nodiscard]] inline std::filesystem::path
kineto_data_dir()
{
    const char* value = std::getenv(kineto_data_env);
    return (value == nullptr) ? std::filesystem::path{} : std::filesystem::path{ value };
}

/** @p name inside @p base. The join goes through std::filesystem::path. */
[[nodiscard]] inline std::filesystem::path
kineto_data(const std::filesystem::path& base, std::string_view name)
{
    return base / std::filesystem::path{ name };
}

/** A committed trace by its name, found through the environment variable. */
[[nodiscard]] inline std::filesystem::path
data_path(std::string_view name)
{
    return kineto_data(kineto_data_dir(), name);
}

/**
 * Empty when @p dir holds the guard trace. Otherwise the text of the failure, which
 * names the file and the variable, so a missing data directory is never a skip.
 */
[[nodiscard]] inline std::string
kineto_data_guard(const std::filesystem::path& dir)
{
    std::error_code ec;
    if(!dir.empty() &&
       std::filesystem::is_regular_file(kineto_data(dir, kineto_guard_file), ec))
    {
        return {};
    }
    return std::string{ "Kineto test data is missing: '" } + kineto_guard_file +
           "' is not in '" + dir.string() + "'. " + kineto_data_env +
           " must name the directory of the committed traces (tests/data/kineto).";
}

/** Reads a whole file byte for byte. */
[[nodiscard]] inline std::string
read_binary(const std::filesystem::path& path)
{
    std::ifstream input{ path, std::ios::binary };
    return std::string{ std::istreambuf_iterator<char>{ input },
                        std::istreambuf_iterator<char>{} };
}

/** Writes @p text byte for byte, so a CRLF in it is not rewritten. */
inline std::filesystem::path
write_text(const std::filesystem::path& dir, std::string_view name, std::string_view text)
{
    std::filesystem::create_directories(dir);
    const auto    path = dir / std::filesystem::path{ name };
    std::ofstream output{ path, std::ios::binary | std::ios::trunc };
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    output.close();
    EXPECT_TRUE(output.good()) << "could not write " << path;
    return path;
}

/**
 * The directory of the running test: its suite and name under testing::TempDir(),
 * with the process id, so two runs at once never share it. The path is not created.
 */
[[nodiscard]] inline std::filesystem::path
per_test_dir_path()
{
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string leaf = "ph_kineto_" +
                       std::to_string(static_cast<long>(PH_TEST_GETPID())) + "_" +
                       info->test_suite_name() + "_" + info->name();
    for(char& c : leaf)
    {
        if(c == '/' || c == '\\' || c == ':') c = '_';
    }
    return std::filesystem::path{ ::testing::TempDir() } / leaf;
}

/** Removes the per-test directory when it goes out of scope. For tests with no fixture.
 */
class scoped_test_dir
{
public:
    scoped_test_dir()
    : m_path{ per_test_dir_path() }
    {
        std::error_code ec;
        std::filesystem::remove_all(m_path, ec);
        std::filesystem::create_directories(m_path);
    }
    scoped_test_dir(const scoped_test_dir&)            = delete;
    scoped_test_dir& operator=(const scoped_test_dir&) = delete;
    ~scoped_test_dir()
    {
        std::error_code ec;
        std::filesystem::remove_all(m_path, ec);
    }

    [[nodiscard]] const std::filesystem::path& path() const { return m_path; }

private:
    std::filesystem::path m_path;
};

/**
 * Base of every Kineto suite that reads the committed traces. SetUp fails the test
 * when the data is missing; it never skips (DL-020).
 */
class KinetoFixture : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const std::string problem = kineto_data_guard(kineto_data_dir());
        ASSERT_TRUE(problem.empty()) << problem;
        std::error_code ec;
        std::filesystem::remove_all(per_test_dir_path(), ec);
    }

    void TearDown() override
    {
        std::error_code ec;
        std::filesystem::remove_all(per_test_dir_path(), ec);
    }

    /** The directory of this test, created on first use and removed in TearDown. */
    [[nodiscard]] std::filesystem::path per_test_dir() const
    {
        auto dir = per_test_dir_path();
        std::filesystem::create_directories(dir);
        return dir;
    }
};

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

/** Writes @p text as one gzip member. */
inline std::filesystem::path
write_gz(const std::filesystem::path& dir, std::string_view name, std::string_view text)
{
    std::filesystem::create_directories(dir);
    const auto path = dir / std::filesystem::path{ name };
    gzFile     file = gzopen(path.string().c_str(), "wb");
    EXPECT_NE(file, nullptr) << "could not open " << path;
    if(file == nullptr) return path;
    if(!text.empty())
    {
        EXPECT_EQ(gzwrite(file, text.data(), static_cast<unsigned>(text.size())),
                  static_cast<int>(text.size()));
    }
    EXPECT_EQ(gzclose(file), Z_OK);
    return path;
}

/** Writes each of @p members as its own gzip member, one after another. */
inline std::filesystem::path
write_gz_members(const std::filesystem::path&            dir,
                 std::string_view                        name,
                 std::initializer_list<std::string_view> members)
{
    std::filesystem::create_directories(dir);
    const auto  path = dir / std::filesystem::path{ name };
    const char* mode = "wb";
    for(std::string_view member : members)
    {
        gzFile file = gzopen(path.string().c_str(), mode);
        EXPECT_NE(file, nullptr) << "could not open " << path;
        if(file == nullptr) return path;
        if(!member.empty())
        {
            EXPECT_EQ(gzwrite(file, member.data(), static_cast<unsigned>(member.size())),
                      static_cast<int>(member.size()));
        }
        EXPECT_EQ(gzclose(file), Z_OK);
        mode = "ab";
    }
    return path;
}

/** Inflates a gzip file, every member of it, to a string. */
[[nodiscard]] inline std::string
read_gz(const std::filesystem::path& path)
{
    std::string result;
    gzFile      file = gzopen(path.string().c_str(), "rb");
    EXPECT_NE(file, nullptr) << "could not open " << path;
    if(file == nullptr) return result;
    char buffer[4096];
    int  count = 0;
    while((count = gzread(file, buffer, sizeof(buffer))) > 0)
    {
        result.append(buffer, static_cast<size_t>(count));
    }
    EXPECT_GE(count, 0) << "gzread failed on " << path;
    gzclose(file);
    return result;
}

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO

}  // namespace profiler_hub::test
