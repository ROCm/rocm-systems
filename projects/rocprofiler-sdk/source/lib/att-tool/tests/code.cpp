// MIT License
//
// Copyright (c) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/att-tool/code.hpp"
#include "lib/att-tool/util.hpp"
#include "lib/common/filesystem.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <fstream>
#include <memory>
#include <string>

namespace att     = ::rocprofiler::att_wrapper;
namespace fs      = ::rocprofiler::common::filesystem;
using Instruction = att::CodeLine::Instruction;

namespace
{
fs::path
make_temp_dir(const std::string& name)
{
    auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto dir   = fs::temp_directory_path() / (name + "_" + std::to_string(stamp));
    fs::create_directories(dir);
    return dir;
}

void
add_line(att::CodeFile&     file,
         att::pcinfo_t      pc,
         int                line_number,
         const std::string& inst,
         const std::string& comment)
{
    auto code_line                = std::make_unique<att::CodeLine>();
    code_line->line_number        = line_number;
    code_line->code_line          = std::make_shared<Instruction>(std::string{inst}, 4);
    code_line->code_line->comment = comment;
    code_line->hitcount           = 3;
    code_line->latency            = 40;
    code_line->stall              = 10;
    code_line->idle               = 2;
    file.isa_map.emplace(pc, std::move(code_line));
}
}  // namespace

// Regression test: disassembly such as `offset:swizzle(BITMASK_PERM,"1pppp")` contains embedded
// double-quotes, which used to be pasted unescaped into a JSON string and re-parsed, throwing
// nlohmann::json::parse_error and aborting rocprofv3 --att post-processing.
TEST(code, json_escapes_special_characters)
{
    const std::string swizzle_inst =
        R"(ds_swizzle_b32 v1, v2 offset:swizzle(BITMASK_PERM,"1pppp"))";
    const std::string quad_inst  = R"(ds_swizzle_b32 v3, v4 offset:swizzle(QUAD_PERM,0,1,2,3))";
    const std::string comment    = R"(C:\src\"quoted\" dir\kernel.cpp:42)";
    const std::string kname      = R"(_Z11quote_reproPj)";
    const std::string kdemangled = R"(quote_repro<"tag", '\\'>(unsigned int*))";

    auto outdir = make_temp_dir("att_tool_code_test");
    auto dir    = outdir / "ui_output_agent_0_shader_engine_0";
    fs::create_directories(dir);

    auto saved_formats                    = att::GlobalDefs::get().output_formats;
    att::GlobalDefs::get().output_formats = "json";

    const att::pcinfo_t pc0{0x100, 7};
    const att::pcinfo_t pc1{0x104, 7};

    {
        att::CodeFile file(dir, nullptr);
        add_line(file, pc0, 2, swizzle_inst, comment);
        add_line(file, pc1, 3, quad_inst, "");
        file.kernel_names.emplace(pc0, att::KernelName{kname, kdemangled});
        // Destructor writes code.json; it must not throw.
    }

    att::GlobalDefs::get().output_formats = saved_formats;

    std::ifstream ifs(dir / "code.json");
    ASSERT_TRUE(ifs.is_open());

    nlohmann::json json;
    ASSERT_NO_THROW(json = nlohmann::json::parse(ifs));

    const auto& code = json.at("code");
    ASSERT_EQ(code.size(), 3u);

    // Kernel name row, emitted before the first instruction of the kernel
    EXPECT_EQ(code.at(0).at(0).get<std::string>(), "; " + kname);
    EXPECT_EQ(code.at(0).at(2).get<int>(), 1);
    EXPECT_EQ(code.at(0).at(3).get<std::string>(), kdemangled);
    EXPECT_EQ(code.at(0).at(4).get<uint64_t>(), 7u);
    EXPECT_EQ(code.at(0).at(5).get<uint64_t>(), 0x100u);

    // Instruction rows: strings must round-trip exactly
    EXPECT_EQ(code.at(1).at(0).get<std::string>(), swizzle_inst);
    EXPECT_EQ(code.at(1).at(1).get<int>(), 0);
    EXPECT_EQ(code.at(1).at(2).get<int>(), 2);
    EXPECT_EQ(code.at(1).at(3).get<std::string>(), comment);
    EXPECT_EQ(code.at(1).at(4).get<uint64_t>(), 7u);
    EXPECT_EQ(code.at(1).at(5).get<uint64_t>(), 0x100u);
    EXPECT_EQ(code.at(1).at(6).get<size_t>(), 3u);
    EXPECT_EQ(code.at(1).at(7).get<size_t>(), 40u);
    EXPECT_EQ(code.at(1).at(8).get<size_t>(), 10u);
    EXPECT_EQ(code.at(1).at(9).get<size_t>(), 2u);

    EXPECT_EQ(code.at(2).at(0).get<std::string>(), quad_inst);
    EXPECT_EQ(code.at(2).at(2).get<int>(), 3);
    EXPECT_EQ(code.at(2).at(5).get<uint64_t>(), 0x104u);

    fs::remove_all(outdir);
}
