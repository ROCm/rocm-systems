// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_fixture.hpp"

#include "formats/trace_formats.hpp"
#include "profiler-hub/c/profiler_hub.h"
#include "profiler-hub/cpp/reader.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>

namespace
{

namespace fs = std::filesystem;
using namespace profiler_hub::test;

constexpr uintmax_t g1_size = 40004;

[[nodiscard]] std::string
g1_path()
{
    return data_path(kineto_guard_file).string();
}

#if !PROFILER_HUB_ENABLE_PYTORCH_KINETO

// H-01
TEST(BuildModeKinetoOff, G1IsUnsupported)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string path = g1_path();

    ph_file_probe_t   probe{};
    const ph_result_t rc = ph_probe_file(path.c_str(), &probe);
    EXPECT_EQ(rc, PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(static_cast<int>(rc), 7);

    const auto result = profiler_hub::probe_file(path);
    EXPECT_EQ(result.status, PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_NE(result.message.find("trace file is not a supported format"),
              std::string::npos)
        << result.message;
}

// H-02
TEST(BuildModeKinetoOff, ContextCreateIsUnsupported)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string path = g1_path();

    ph_ctx_t          ctx = reinterpret_cast<ph_ctx_t>(static_cast<uintptr_t>(1));
    const ph_result_t rc  = ph_ctx_create(&ctx, path.c_str(), nullptr);
    if(ctx != nullptr && rc == PH_RESULT_SUCCESS) ph_ctx_free(ctx);
    EXPECT_EQ(rc, PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(ctx, nullptr);
}

// H-03
TEST(BuildModeKinetoOff, RegistryHoldsOnlyRocpd)
{
    const auto entries = profiler_hub::format_entries();
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_STREQ(entries[0].name, "rocpd");
}

#else

// H-04
TEST(KinetoBuildModeOn, G1Probes)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string path = g1_path();

    ph_file_probe_t   probe{};
    const ph_result_t rc = ph_probe_file(path.c_str(), &probe);
    EXPECT_EQ(rc, PH_RESULT_SUCCESS);
    EXPECT_EQ(probe.trace_schema, PH_TRACE_SCHEMA_PYTORCH_KINETO);
    EXPECT_EQ(static_cast<int>(probe.trace_schema), 2);
    EXPECT_EQ(probe.schema_version.major, 1U);
}

// H-05
TEST(KinetoBuildModeOn, RegistryOrder)
{
    const auto entries = profiler_hub::format_entries();
    ASSERT_EQ(entries.size(), 2U);
    EXPECT_STREQ(entries[0].name, "rocpd");
    EXPECT_STREQ(entries[1].name, "pytorch");
}

// H-13
TEST(KinetoBuildModeOn, ContextCreateSucceeds)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string path = g1_path();

    ph_ctx_t ctx = nullptr;
    ASSERT_EQ(ph_ctx_create(&ctx, path.c_str(), nullptr), PH_RESULT_SUCCESS);
    ASSERT_NE(ctx, nullptr);

    uint32_t count = 0;
    EXPECT_EQ(ph_get_trace_source_count(ctx, &count), PH_RESULT_SUCCESS);
    EXPECT_EQ(count, 1U);

    // The C API has no schema getter for a context. Source 0 is the one file, so its
    // path probes to the context's schema.
    ph_trace_source_t source{};
    ASSERT_EQ(ph_get_trace_source(ctx, 0, &source), PH_RESULT_SUCCESS);
    ASSERT_NE(source.path, nullptr);
    ph_file_probe_t probe{};
    EXPECT_EQ(ph_probe_file(source.path, &probe), PH_RESULT_SUCCESS);
    EXPECT_EQ(probe.trace_schema, PH_TRACE_SCHEMA_PYTORCH_KINETO);

    ph_schema_version_t version{};
    EXPECT_EQ(ph_get_schema_version(ctx, &version), PH_RESULT_SUCCESS);
    EXPECT_EQ(version.major, 1U);

    EXPECT_EQ(ph_ctx_free(ctx), PH_RESULT_SUCCESS);
}

#endif  // !PROFILER_HUB_ENABLE_PYTORCH_KINETO

// H-14
TEST(TestHarness, TempWritersAreBinary)
{
    const scoped_test_dir dir;
    const std::string     text{ 'a', '\r', '\n', 'b', '\n', 'c' };
    ASSERT_EQ(text.size(), 6U);

    const fs::path plain = write_text(dir.path(), "plain.txt", text);
    EXPECT_EQ(fs::file_size(plain), 6U);
    EXPECT_EQ(read_binary(plain), text);

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
    // The gzip half needs zlib, which the unit tests link only with Kineto on.
    const fs::path gz = write_gz(dir.path(), "binary.gz", text);
    EXPECT_EQ(read_gz(gz), text);
#endif
}

// H-15
TEST(TestHarness, DataDirIsPathJoined)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;

    const std::string name   = kineto_guard_file;
    const fs::path    base   = kineto_data_dir();
    const fs::path    direct = kineto_data(base, name);
    EXPECT_TRUE(fs::is_regular_file(direct)) << direct;
    EXPECT_EQ(fs::file_size(direct), g1_size);

    // A trailing separator must not leave a doubled one in the joined path.
    std::string trimmed = base.string();
    while(trimmed.size() > 1 && (trimmed.back() == '/' || trimmed.back() == '\\'))
    {
        trimmed.pop_back();
    }
    const fs::path joined         = kineto_data(fs::path{ trimmed }, name);
    const fs::path with_separator = kineto_data(
        fs::path{ trimmed + static_cast<char>(fs::path::preferred_separator) }, name);
    EXPECT_TRUE(fs::is_regular_file(with_separator)) << with_separator;
    EXPECT_EQ(fs::file_size(with_separator), g1_size);
    EXPECT_EQ(with_separator.native(), joined.native());

    // A directory name with a space.
    const scoped_test_dir tmp;
    const fs::path        spaced = tmp.path() / "dir with space";
    fs::create_directories(spaced);
    fs::copy_file(direct, kineto_data(spaced, name));
    const fs::path in_space = kineto_data(spaced, name);
    EXPECT_TRUE(fs::is_regular_file(in_space)) << in_space;
    EXPECT_EQ(fs::file_size(in_space), g1_size);
}

}  // namespace
