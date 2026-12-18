// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_fixture.hpp"
#include "trace_fixtures.hpp"

#include "cache_directory.hpp"
#include "profiler-hub/c/profiler_hub.h"
#include "profiler-hub/cpp/reader.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>
#include <string>
#include <vector>

namespace
{

namespace fs = std::filesystem;
using namespace profiler_hub::test;
using profiler_hub::trace_cache_directory;

void
set_env(const char* name, const std::optional<std::string>& value)
{
#ifdef _WIN32
    _putenv_s(name, value.has_value() ? value->c_str() : "");
    _tzset();
#else
    if(value.has_value())
        setenv(name, value->c_str(), 1);
    else
        unsetenv(name);
    tzset();
#endif
}

// A rocpd v3 file written by the library's own writer.
void
make_rocpd_v3(const fs::path& path)
{
    fs::remove(path);
    auto writer = make_trace_writer(path.string());
    register_thread_track(*writer);
    writer->flush_in_memory_data_to_disk();
}

// A file mtime given as UTC wall-clock fields plus milliseconds.
void
set_mtime(const fs::path& path,
          int             year,
          unsigned        month,
          unsigned        day,
          int             hour,
          int             minute,
          int             second,
          int             millis = 0)
{
    namespace chr = std::chrono;
    const chr::sys_days day_point{ chr::year{ year } / chr::month{ month } /
                                   chr::day{ day } };
    const chr::sys_time<chr::milliseconds> when =
        day_point + chr::hours{ hour } + chr::minutes{ minute } + chr::seconds{ second } +
        chr::milliseconds{ millis };
    fs::last_write_time(path,
                        chr::clock_cast<fs::file_time_type::clock>(
                            chr::time_point_cast<fs::file_time_type::duration>(when)));
}

std::string
size_in_kb(uint64_t bytes)
{
    return std::to_string((bytes + 1023) / 1024) + "KB";
}

std::string
leaf_of(const std::string& folder)
{
    return fs::path{ folder }.filename().string();
}

// <stamp>_<label>_v<version>_<stem>_<size>: the stem is everything between the third and
// the last underscore, so a stem that holds underscores stays whole.
std::string
stem_of(const std::string& leaf)
{
    size_t from = 0;
    for(int skipped = 0; skipped < 3; ++skipped)
    {
        from = leaf.find('_', from);
        if(from == std::string::npos) return {};
        ++from;
    }
    const size_t to = leaf.rfind('_');
    return (to == std::string::npos || to < from) ? std::string{}
                                                  : leaf.substr(from, to - from);
}

std::string
size_of(const std::string& leaf)
{
    return leaf.substr(leaf.rfind('_') + 1);
}

// Compares a folder with the expected one except for the 15-character stamp, which only
// has to have the right shape. The stamp is CD-11's to pin: on libstdc++ D-6 makes every
// stamp 21740101-000000, and one cause must not turn four more rows red.
void
expect_folder_except_stamp(const std::string& actual,
                           const fs::path&    root,
                           const std::string& expected_leaf)
{
    const fs::path actual_path{ actual };
    EXPECT_EQ(actual_path.parent_path(), root);
    const std::string leaf = actual_path.filename().string();
    ASSERT_GE(leaf.size(), 16u) << leaf;
    EXPECT_TRUE(std::regex_match(leaf.substr(0, 15), std::regex{ "[0-9]{8}-[0-9]{6}" }))
        << leaf;
    EXPECT_EQ(leaf.substr(15), expected_leaf.substr(15));
}

bool
is_valid_utf8(const std::string& text)
{
    size_t index = 0;
    while(index < text.size())
    {
        const auto lead = static_cast<unsigned char>(text[index]);
        size_t     extra;
        if(lead < 0x80)
            extra = 0;
        else if((lead & 0xE0) == 0xC0 && lead >= 0xC2)
            extra = 1;
        else if((lead & 0xF0) == 0xE0)
            extra = 2;
        else if((lead & 0xF8) == 0xF0 && lead <= 0xF4)
            extra = 3;
        else
            return false;
        if(index + extra >= text.size() + (extra == 0 ? 1 : 0)) return false;
        for(size_t offset = 1; offset <= extra; ++offset)
        {
            if((static_cast<unsigned char>(text[index + offset]) & 0xC0) != 0x80)
                return false;
        }
        index += extra + 1;
    }
    return true;
}

// Sets TZ to UTC so the stamp in a folder name is predictable, and puts it back.
class CacheDirectoryTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const char* previous = std::getenv("TZ");
        m_previous_tz =
            previous == nullptr ? std::nullopt : std::optional<std::string>{ previous };
        set_env("TZ", std::string{ "UTC" });
        std::error_code ec;
        fs::remove_all(per_test_dir_path(), ec);
        fs::create_directories(per_test_dir_path());
    }

    void TearDown() override
    {
        std::error_code ec;
        fs::remove_all(per_test_dir_path(), ec);
        set_env("TZ", m_previous_tz);
    }

    [[nodiscard]] fs::path dir() const { return per_test_dir_path(); }
    [[nodiscard]] fs::path root() const { return per_test_dir_path() / "cache"; }

private:
    std::optional<std::string> m_previous_tz;
};

class CacheDirectory : public CacheDirectoryTest
{};

class CacheDirectoryC : public CacheDirectoryTest
{};

// CD-01
TEST_F(CacheDirectory, EmptyResults)
{
    const fs::path                 file = write_text(dir(), "a.txt", "x");
    const std::vector<std::string> one{ file.string() };

    EXPECT_EQ(trace_cache_directory("", one), "");
    EXPECT_EQ(trace_cache_directory(root().string(), {}), "");
    EXPECT_EQ(trace_cache_directory(root().string(), { (dir() / "missing.db").string() }),
              "");
    EXPECT_EQ(trace_cache_directory(root().string(), { dir().string() }), "");
}

// CD-02
TEST_F(CacheDirectory, RocpdFolder)
{
    const fs::path file = dir() / "t.db";
    make_rocpd_v3(file);
    set_mtime(file, 2024, 3, 5, 4, 5, 6);

    const auto probe = profiler_hub::probe_file(file.string());
    ASSERT_EQ(probe.status, PH_RESULT_SUCCESS) << probe.message;
    ASSERT_EQ(probe.schema_version.major, 3u);

    const std::string version = "v3." + std::to_string(probe.schema_version.minor) + "." +
                                std::to_string(probe.schema_version.patch);
    const std::string leaf =
        "20240305-040506_rocpd_" + version + "_t_" + size_in_kb(fs::file_size(file));
    expect_folder_except_stamp(
        trace_cache_directory(root().string(), { file.string() }), root(), leaf);
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

class KinetoCacheDirectory : public CacheDirectoryTest
{
protected:
    void SetUp() override
    {
        CacheDirectoryTest::SetUp();
        const std::string problem = kineto_data_guard(kineto_data_dir());
        ASSERT_TRUE(problem.empty()) << problem;
    }
};

// CD-03
TEST_F(KinetoCacheDirectory, G1Folder)
{
    const fs::path file = dir() / "g1_linear_relu.json.gz";
    fs::copy_file(data_path(kineto_guard_file), file);
    set_mtime(file, 2024, 3, 5, 4, 5, 6);
    ASSERT_EQ(fs::file_size(file), 40004u);

    expect_folder_except_stamp(trace_cache_directory(root().string(), { file.string() }),
                               root(),
                               "20240305-040506_pytorch_v1.0.0_g1_linear_relu.json_40KB");
}

#endif

// CD-04
TEST_F(CacheDirectory, UnknownFormatLabel)
{
    const fs::path file = write_text(dir(), "note.txt", "x");
    set_mtime(file, 2024, 3, 5, 4, 5, 6);

    expect_folder_except_stamp(trace_cache_directory(root().string(), { file.string() }),
                               root(),
                               "20240305-040506_unknown_v0.0.0_note_1KB");
}

// CD-05
TEST_F(CacheDirectory, TwoSources)
{
    const fs::path first = dir() / "a.db";
    make_rocpd_v3(first);
    set_mtime(first, 2024, 3, 5, 4, 5, 6);
    const fs::path second = write_text(dir(), "b.bin", std::string(3000, 'b'));
    set_mtime(second, 2025, 7, 8, 9, 10, 11);

    const auto probe = profiler_hub::probe_file(first.string());
    ASSERT_EQ(probe.status, PH_RESULT_SUCCESS) << probe.message;
    const std::string version = "v" + std::to_string(probe.schema_version.major) + "." +
                                std::to_string(probe.schema_version.minor) + "." +
                                std::to_string(probe.schema_version.patch);

    const uint64_t    total = fs::file_size(first) + fs::file_size(second);
    const std::string leaf =
        "20250708-091011_rocpd_" + version + "_a+1_" + size_in_kb(total);
    expect_folder_except_stamp(
        trace_cache_directory(root().string(), { first.string(), second.string() }),
        root(),
        leaf);
}

// CD-06
TEST_F(CacheDirectory, HumanSizeBoundaries)
{
    const auto suffix_for = [&](uint64_t bytes) {
        const fs::path  file = dir() / "size.bin";
        std::error_code ec;
        fs::remove(file, ec);
        if(bytes <= 1048577)
        {
            write_text(dir(), "size.bin", std::string(bytes, 'x'));
        }
        else
        {
            {
                std::ofstream create{ file, std::ios::binary };
            }
            fs::resize_file(file, bytes);
        }
        EXPECT_EQ(fs::file_size(file), bytes);
        const std::string result =
            trace_cache_directory(root().string(), { file.string() });
        fs::remove(file, ec);
        return size_of(leaf_of(result));
    };

    EXPECT_EQ(suffix_for(1), "1KB");
    EXPECT_EQ(suffix_for(1023), "1KB");
    EXPECT_EQ(suffix_for(1024), "1KB");
    EXPECT_EQ(suffix_for(1025), "2KB");
    EXPECT_EQ(suffix_for(1048575), "1024KB");
    EXPECT_EQ(suffix_for(1048576), "1MB");
    EXPECT_EQ(suffix_for(1048577), "2MB");
    EXPECT_EQ(suffix_for(1073741823ULL), "1024MB");
    EXPECT_EQ(suffix_for(1073741824ULL), "1.0GB");
    EXPECT_EQ(suffix_for(1610612736ULL), "1.5GB");
}

// CD-07
TEST_F(CacheDirectory, ZeroByteSize)
{
    const fs::path file = write_text(dir(), "empty.bin", "");
    ASSERT_EQ(fs::file_size(file), 0u);

    const std::string folder = trace_cache_directory(root().string(), { file.string() });
    ASSERT_FALSE(folder.empty());
    EXPECT_EQ(size_of(leaf_of(folder)), "0KB");
}

#if !defined(_WIN32)

// CD-08: NTFS refuses these names, so the case is not built there.
TEST_F(CacheDirectory, StemSanitising)
{
    const fs::path odd = write_text(dir(), "plain<>:\"|?*x.bin", "x");
    EXPECT_EQ(stem_of(leaf_of(trace_cache_directory(root().string(), { odd.string() }))),
              "plain_______x");

    const fs::path tab = write_text(dir(), "a\tb.bin", "x");
    EXPECT_EQ(stem_of(leaf_of(trace_cache_directory(root().string(), { tab.string() }))),
              "a_b");
}

#endif

// CD-09. The plan's ".gz" has the stem ".gz" (a leading dot is not an extension), so the
// empty-stem case is "...bin": its stem is "..", and stripping the dots leaves nothing.
TEST_F(CacheDirectory, StemTruncation)
{
    const fs::path long_name = write_text(dir(), std::string(70, 'a') + ".bin", "x");
    EXPECT_EQ(
        stem_of(leaf_of(trace_cache_directory(root().string(), { long_name.string() }))),
        std::string(64, 'a'));

    const fs::path trailing_dot = write_text(dir(), "trace..bin", "x");
    EXPECT_EQ(stem_of(leaf_of(
                  trace_cache_directory(root().string(), { trailing_dot.string() }))),
              "trace");

    const fs::path only_dots = write_text(dir(), "...bin", "x");
    EXPECT_EQ(
        stem_of(leaf_of(trace_cache_directory(root().string(), { only_dots.string() }))),
        "trace");
}

// CD-10. KD-7 (cleanup-todo record D-7, code older than #15670): the stem is cut at 64
// bytes and a lone lead byte is left. Red until the separate project's fix (DL-020).
TEST_F(CacheDirectory, StemUtf8)
{
    const std::u8string name = std::u8string(63, u8'a') + u8"é" + u8".bin";
    const fs::path      file = dir() / fs::path{ name };
    {
        std::ofstream create{ file, std::ios::binary };
        create << "x";
    }
    ASSERT_TRUE(fs::exists(file));

    const std::string folder = trace_cache_directory(root().string(), { file.string() });
    ASSERT_FALSE(folder.empty());
    const std::string stem = stem_of(leaf_of(folder));

    const std::string cut   = std::string(63, 'a');
    const std::string whole = cut + "\xC3\xA9";
    EXPECT_TRUE(is_valid_utf8(stem))
        << "the stem ends in byte 0x" << std::hex
        << static_cast<int>(static_cast<unsigned char>(stem.back()));
    EXPECT_TRUE(stem == cut || stem == whole) << "stem is " << stem.size() << " bytes";
}

// CD-11. KD-6 (cleanup-todo record D-6, code older than #15670): on libstdc++ the
// file clock starts in 2174, so a file older than that never beats the initial value and
// the stamp is 21740101-000000. Red until the separate project's fix (DL-020).
TEST_F(CacheDirectory, StampFollowsNewestMtime)
{
    const fs::path file = write_text(dir(), "t.bin", "x");

    set_mtime(file, 2020, 1, 2, 3, 4, 5, 500);
    const std::string early =
        leaf_of(trace_cache_directory(root().string(), { file.string() }));
    EXPECT_EQ(early.substr(0, 15), "20200102-030405") << early;

    set_mtime(file, 2030, 6, 7, 8, 9, 10, 500);
    const std::string late =
        leaf_of(trace_cache_directory(root().string(), { file.string() }));
    EXPECT_EQ(late.substr(0, 15), "20300607-080910") << late;
}

// CD-12
TEST_F(CacheDirectoryC, NullArgs)
{
    const std::string root_text   = root().string();
    const fs::path    file        = write_text(dir(), "a.txt", "x");
    const std::string file_text   = file.string();
    const char* const paths[]     = { file_text.c_str() };
    const char* const null_path[] = { nullptr };
    char              buffer[512] = {};
    uint32_t          capacity    = sizeof(buffer);

    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), paths, 1, buffer, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), nullptr, 1, buffer, &capacity),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(
        ph_trace_cache_directory(root_text.c_str(), null_path, 1, buffer, &capacity),
        PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(static_cast<int>(PH_RESULT_INVALID_ARGUMENT), 3);
}

// CD-13
TEST_F(CacheDirectoryC, SizeQuery)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string g1        = data_path(kineto_guard_file).string();
    const std::string root_text = root().string();
    const char* const paths[]   = { g1.c_str() };

    const std::string folder = trace_cache_directory(root_text, { g1 });
    ASSERT_FALSE(folder.empty());

    uint32_t capacity = 0;
    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), paths, 1, nullptr, &capacity),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(capacity, folder.size() + 1);
}

// CD-14
TEST_F(CacheDirectoryC, SmallBuffer)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string g1        = data_path(kineto_guard_file).string();
    const std::string root_text = root().string();
    const char* const paths[]   = { g1.c_str() };
    const std::string folder    = trace_cache_directory(root_text, { g1 });
    ASSERT_GT(folder.size() + 1, 5u);

    char buffer[6];
    std::memset(buffer, 'Z', sizeof(buffer));
    uint32_t capacity = 5;
    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), paths, 1, buffer, &capacity),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(capacity, folder.size() + 1);
    for(char byte : buffer)
    {
        EXPECT_EQ(byte, 'Z');
    }
}

// CD-15
TEST_F(CacheDirectoryC, FullBuffer)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string g1        = data_path(kineto_guard_file).string();
    const std::string root_text = root().string();
    const char* const paths[]   = { g1.c_str() };
    const std::string folder    = trace_cache_directory(root_text, { g1 });
    ASSERT_FALSE(folder.empty());

    const auto        required = static_cast<uint32_t>(folder.size() + 1);
    std::vector<char> buffer(required + 1, 'Z');
    uint32_t          capacity = required;
    EXPECT_EQ(
        ph_trace_cache_directory(root_text.c_str(), paths, 1, buffer.data(), &capacity),
        PH_RESULT_SUCCESS);
    EXPECT_EQ(capacity, required);
    EXPECT_STREQ(buffer.data(), folder.c_str());
    EXPECT_EQ(buffer[required - 1], '\0');
    EXPECT_EQ(buffer[required], 'Z');
}

// CD-16
TEST_F(CacheDirectoryC, BadSource)
{
    const std::string root_text = root().string();
    const std::string missing   = (dir() / "missing.db").string();
    const char* const paths[]   = { missing.c_str() };
    char              buffer[512];
    uint32_t          capacity = sizeof(buffer);

    EXPECT_EQ(ph_trace_cache_directory(root_text.c_str(), paths, 1, buffer, &capacity),
              PH_RESULT_INVALID_FILE);
    EXPECT_EQ(static_cast<int>(PH_RESULT_INVALID_FILE), 8);
    EXPECT_EQ(capacity, 0u);
}

// CD-17
TEST_F(CacheDirectoryC, EmptyRootAndNoPaths)
{
    const std::string root_text = root().string();
    const fs::path    file      = write_text(dir(), "a.txt", "x");
    const std::string file_text = file.string();
    const char* const paths[]   = { file_text.c_str() };

    const auto expect_empty = [&](const char* cache_root, uint32_t path_count) {
        char buffer[16];
        std::memset(buffer, 'Z', sizeof(buffer));
        uint32_t capacity = sizeof(buffer);
        EXPECT_EQ(
            ph_trace_cache_directory(cache_root, paths, path_count, buffer, &capacity),
            PH_RESULT_SUCCESS);
        EXPECT_EQ(capacity, 1u);
        EXPECT_STREQ(buffer, "");
    };
    expect_empty(nullptr, 1);
    expect_empty("", 1);
    expect_empty(root_text.c_str(), 0);
}

}  // namespace
