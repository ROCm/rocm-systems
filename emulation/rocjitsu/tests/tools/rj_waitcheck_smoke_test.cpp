// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file rj_waitcheck_smoke_test.cpp
/// @brief End-to-end smoke test for the rj_waitcheck command-line tool.

#include "../scoped_temp.h"
#include "../shell_quote.h"
#include "../test_paths.h"
#include "waitcheck_fixture.h"

#include <gtest/gtest.h>
#include <zlib.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <sys/wait.h>

namespace {

std::filesystem::path g_waitcheck_tool;

using rocjitsu::test::shell_quote;
namespace fixture = rocjitsu::waitcheck_test;

std::string read_text_file(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  EXPECT_TRUE(in.good()) << path;
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

bool contains(std::string_view haystack, std::string_view needle) {
  return haystack.find(needle) != std::string_view::npos;
}

// Debug builds trace fat-binary unpacking. Keep other stderr output (including
// sanitizer reports) visible as a test failure.
bool has_only_debug_logs(std::string_view text) {
  while (!text.empty()) {
    const size_t end = text.find('\n');
    if (!text.substr(0, end).starts_with("[rj debug] ")) {
      return false;
    }
    if (end == std::string_view::npos) {
      break;
    }
    text.remove_prefix(end + 1);
  }
  return true;
}

bool write_binary_file(const std::filesystem::path &path, const std::vector<uint8_t> &contents) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(contents.data()),
            static_cast<std::streamsize>(contents.size()));
  out.close();
  return out.good();
}

std::vector<uint8_t> read_binary_file(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

template <typename T> void append_value(std::vector<uint8_t> &bytes, T value) {
  const auto *raw = reinterpret_cast<const uint8_t *>(&value);
  bytes.insert(bytes.end(), raw, raw + sizeof(value));
}

std::vector<uint8_t>
make_clang_offload_bundle(const std::vector<uint8_t> &code_object, std::string_view spirv_id = {},
                          std::string_view gpu_id = "hipv4-amdgcn-amd-amdhsa--gfx950") {
  constexpr std::string_view magic = "__CLANG_OFFLOAD_BUNDLE__";
  constexpr std::string_view host_id = "host-x86_64-unknown-linux-gnu-";
  const bool include_spirv = !spirv_id.empty();
  constexpr std::array<uint8_t, 20> spirv{0x03, 0x02, 0x23, 0x07, 0x00, 0x06, 0x01,
                                          0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
                                          0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  const uint64_t bundle_count = include_spirv ? 3 : 2;
  const uint64_t header_size = magic.size() + sizeof(bundle_count) +
                               bundle_count * 3 * sizeof(uint64_t) + host_id.size() +
                               gpu_id.size() + (include_spirv ? spirv_id.size() : 0);
  const uint64_t payload_offset = fixture::align_up(header_size, 4096);

  std::vector<uint8_t> bundle;
  bundle.insert(bundle.end(), magic.begin(), magic.end());
  append_value(bundle, bundle_count);
  append_value(bundle, payload_offset);
  append_value(bundle, uint64_t{0});
  append_value(bundle, static_cast<uint64_t>(host_id.size()));
  bundle.insert(bundle.end(), host_id.begin(), host_id.end());
  append_value(bundle, payload_offset);
  append_value(bundle, static_cast<uint64_t>(code_object.size()));
  append_value(bundle, static_cast<uint64_t>(gpu_id.size()));
  bundle.insert(bundle.end(), gpu_id.begin(), gpu_id.end());
  if (include_spirv) {
    append_value(bundle, payload_offset + code_object.size());
    append_value(bundle, static_cast<uint64_t>(spirv.size()));
    append_value(bundle, static_cast<uint64_t>(spirv_id.size()));
    bundle.insert(bundle.end(), spirv_id.begin(), spirv_id.end());
  }
  bundle.resize(static_cast<size_t>(payload_offset), 0);
  bundle.insert(bundle.end(), code_object.begin(), code_object.end());
  if (include_spirv) {
    bundle.insert(bundle.end(), spirv.begin(), spirv.end());
  }
  return bundle;
}

std::vector<uint8_t> make_compressed_offload_bundle(const std::vector<uint8_t> &bundle,
                                                    uint16_t version, bool use_zstd) {
  constexpr std::string_view magic = "CCOB";
  constexpr uint64_t hash = 0;
  const size_t header_size = version == 1 ? 20 : version == 2 ? 24 : 32;
  std::vector<uint8_t> compressed;
  if (use_zstd) {
    compressed.resize(ZSTD_compressBound(bundle.size()));
    const auto size = ZSTD_compress(compressed.data(), compressed.size(), bundle.data(),
                                    bundle.size(), ZSTD_CLEVEL_DEFAULT);
    if (ZSTD_isError(size)) {
      return {};
    }
    compressed.resize(size);
  } else {
    auto size = compressBound(bundle.size());
    compressed.resize(size);
    if (compress2(compressed.data(), &size, bundle.data(), bundle.size(), Z_NO_COMPRESSION) !=
        Z_OK) {
      return {};
    }
    compressed.resize(size);
  }
  std::vector<uint8_t> result(magic.begin(), magic.end());
  append_value(result, version);
  append_value(result, static_cast<uint16_t>(use_zstd));
  if (version == 3) {
    append_value(result, static_cast<uint64_t>(header_size + compressed.size()));
    append_value(result, static_cast<uint64_t>(bundle.size()));
  } else {
    if (version == 2) {
      append_value(result, static_cast<uint32_t>(header_size + compressed.size()));
    }
    append_value(result, static_cast<uint32_t>(bundle.size()));
  }
  append_value(result, hash);
  result.insert(result.end(), compressed.begin(), compressed.end());
  return result;
}

std::vector<uint8_t>
make_gnu_host_fat_binary(const std::vector<std::vector<uint8_t>> &compressed_bundles,
                         uint32_t section_count = 3) {
  std::vector<uint8_t> fatbin;
  for (const auto &bundle : compressed_bundles) {
    fatbin.resize(static_cast<size_t>(fixture::align_up(fatbin.size(), 4096)), 0);
    fatbin.insert(fatbin.end(), bundle.begin(), bundle.end());
  }

  constexpr uint64_t fatbin_offset = 0x100;
  std::vector<uint8_t> shstrtab{'\0'};
  const uint32_t fatbin_name = fixture::add_elf_name(shstrtab, ".hip_fatbin");
  const uint32_t shstrtab_name = fixture::add_elf_name(shstrtab, ".shstrtab");
  const uint64_t shstrtab_offset = fatbin_offset + fatbin.size();
  const uint64_t shoff = fixture::align_up(shstrtab_offset + shstrtab.size(), 8);
  const uint32_t shstrndx = section_count - 1;
  std::vector<uint8_t> image(shoff + section_count * sizeof(rocjitsu::Elf64_Shdr), 0);

  rocjitsu::Elf64_Ehdr ehdr{};
  std::memcpy(ehdr.e_ident, rocjitsu::EI_MAGIC, rocjitsu::EI_MAGIC_SIZE);
  ehdr.e_ident[rocjitsu::EI_CLASS] = rocjitsu::ELFCLASS64;
  ehdr.e_ident[rocjitsu::EI_DATA] = 1;
  ehdr.e_ident[rocjitsu::EI_VERSION] = 1;
  ehdr.e_ident[rocjitsu::EI_OSABI] = rocjitsu::ELFOSABI_GNU;
  ehdr.e_type = rocjitsu::ET_DYN;
  ehdr.e_machine = rocjitsu::EM_X86_64;
  ehdr.e_version = 1;
  ehdr.e_ehsize = sizeof(rocjitsu::Elf64_Ehdr);
  ehdr.e_shoff = shoff;
  ehdr.e_shentsize = sizeof(rocjitsu::Elf64_Shdr);
  ehdr.e_shnum = section_count >= rocjitsu::SHN_LORESERVE ? 0 : section_count;
  ehdr.e_shstrndx = shstrndx >= rocjitsu::SHN_LORESERVE ? rocjitsu::SHN_XINDEX : shstrndx;
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));
  std::memcpy(image.data() + fatbin_offset, fatbin.data(), fatbin.size());
  std::memcpy(image.data() + shstrtab_offset, shstrtab.data(), shstrtab.size());

  std::vector<rocjitsu::Elf64_Shdr> shdrs(section_count);
  shdrs[0].sh_size = ehdr.e_shnum == 0 ? section_count : 0;
  shdrs[0].sh_link = ehdr.e_shstrndx == rocjitsu::SHN_XINDEX ? shstrndx : 0;
  shdrs[1].sh_name = fatbin_name;
  shdrs[1].sh_type = rocjitsu::SHT_PROGBITS;
  shdrs[1].sh_offset = fatbin_offset;
  shdrs[1].sh_size = fatbin.size();
  shdrs[1].sh_addralign = 4096;
  shdrs[shstrndx].sh_name = shstrtab_name;
  shdrs[shstrndx].sh_type = rocjitsu::SHT_STRTAB;
  shdrs[shstrndx].sh_offset = shstrtab_offset;
  shdrs[shstrndx].sh_size = shstrtab.size();
  shdrs[shstrndx].sh_addralign = 1;
  std::memcpy(image.data() + shoff, shdrs.data(), shdrs.size() * sizeof(rocjitsu::Elf64_Shdr));
  return image;
}

struct WaitcheckOutput {
  std::string out;
  std::string err;
};

class RjWaitcheck : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(directory_.initialize("rj_waitcheck_"));
    temp = std::filesystem::absolute(directory_.path());
  }

  WaitcheckOutput run_command(const std::string &command, int expected_status) const {
    const std::string invocation =
        "cd " + shell_quote(temp.string()) + " && (" + command + ") > stdout.txt 2> stderr.txt";
    const int status = std::system(invocation.c_str());
    WaitcheckOutput result{read_text_file(temp / "stdout.txt"),
                           read_text_file(temp / "stderr.txt")};
    const int exit_code = status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    EXPECT_EQ(exit_code, expected_status) << command << "\n" << result.out << result.err;
    return result;
  }

  WaitcheckOutput run_waitcheck(const std::string &flags, int expected_status) const {
    return run_command(shell_quote(g_waitcheck_tool.string()) + " " + flags, expected_status);
  }

  WaitcheckOutput run_waitcheck(const std::filesystem::path &input, const std::string &flags,
                                int expected_status) const {
    return run_waitcheck(shell_quote(input.string()) + " " + flags, expected_status);
  }

  void expect_replay(const std::filesystem::path &report, std::string_view expected) const {
    // Decode JSON escapes and check both replay formats from the original working directory.
    constexpr std::string_view script =
        "import json, subprocess, sys; "
        "row, = map(json.loads, open(sys.argv[1])); "
        "argv = subprocess.check_output(row['repro_argv']); "
        "command = subprocess.check_output(row['repro_command'], shell=True); "
        "assert argv == command; "
        "sys.stdout.buffer.write(argv)";
    const auto replay =
        run_command("python3 -I -c " + shell_quote(script) + " " + shell_quote(report.string()), 0);
    EXPECT_TRUE(contains(replay.out, expected)) << replay.out;
  }

  std::filesystem::path temp;

private:
  rocjitsu::test::ScopedTempDirectory directory_;
};

} // namespace

#ifdef KERNEL_DIR
TEST_F(RjWaitcheck, ChecksHipKernelsWithAndWithoutScalarMemoryWait) {
  for (const std::string target : {"gfx942", "gfx1100"}) {
    SCOPED_TRACE(target);
    const std::string flags = "--target " + target + " --max-diagnostics 4";
    const auto kernel = [&](std::string name) {
      name += "_" + target;
      return std::filesystem::absolute(rocjitsu::test::kernel_path(name.c_str()));
    };
    const auto clean = run_waitcheck(kernel("vector_add"), flags, 0);
    EXPECT_TRUE(contains(clean.out, "diagnostics=0\n")) << clean.out;

    const auto hazard = run_waitcheck(kernel("waitcheck_missing_wait"), flags, 4);
    EXPECT_TRUE(contains(hazard.out, "diagnostics=1\n")) << hazard.out;
    EXPECT_TRUE(contains(hazard.out, "missing s_waitcnt lgkmcnt(0)")) << hazard.out;
  }
}
#endif

TEST_F(RjWaitcheck, ReportsMissingWait) {
  const auto input = temp / "missing_wait_gfx1200.co";

  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx1200_missing_wait_code_object()));

  const auto [stdout_text, stderr_text] = run_waitcheck(input, "--target gfx1200", 4);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  for (std::string_view expected :
       {"rj_waitcheck:", "diagnostics=1", "missing s_wait_loadcnt 0", "consumer .text+"}) {
    EXPECT_TRUE(contains(stdout_text, expected)) << stdout_text;
  }
}

TEST_F(RjWaitcheck, ListsAndScansConcatenatedCompressedGfx950Bundles) {
  const auto input = temp / "pytorch 'gfx950'.so";
  const auto missing = fixture::make_gfx_code_object({0xE0501000u, 0x80000008u, 0x7E020300u},
                                                     rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto correct = fixture::make_gfx_code_object(
      {0xE0501000u, 0x80000008u, 0xBF8C0F70u, 0x7E020300u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto hazard_bundle = make_clang_offload_bundle(missing);
  // With uncompressed zlib blocks these bytes also appear in the compressed payload.
  hazard_bundle.insert(hazard_bundle.end(), {'C', 'C', 'O', 'B'});
  for (uint16_t version : {1, 2, 3}) {
    for (bool use_zstd : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "version=" << version << " zstd=" << use_zstd);
      const auto executable = make_gnu_host_fat_binary(
          {make_compressed_offload_bundle(make_clang_offload_bundle(correct), version, use_zstd),
           make_compressed_offload_bundle(hazard_bundle, version, use_zstd)});
      ASSERT_TRUE(write_binary_file(input, executable));

      // A scan limited to image zero would miss the hazard.
      const auto scan = run_waitcheck(input, "", 4);
      EXPECT_TRUE(has_only_debug_logs(scan.err)) << scan.err;
      EXPECT_TRUE(contains(scan.out, "gfx950[1]:kernel=")) << scan.out;
      EXPECT_TRUE(contains(scan.out, "missing s_waitcnt vmcnt(0)")) << scan.out;
      EXPECT_TRUE(contains(scan.out, "code-objects=2/2 kernels=2/2")) << scan.out;
    }
  }

  const auto list = run_waitcheck(input, "--list-kernels", 0);
  EXPECT_TRUE(contains(list.out, "\"code_object_index\":0")) << list.out;
  EXPECT_TRUE(contains(list.out, "\"code_object_index\":1")) << list.out;
  run_waitcheck(input, "--code-object-index 0", 0);
  run_waitcheck(input, "--target gfx950 --code-object-index 1 --kernel-entry 0", 4);
  run_waitcheck(input, "--code-object-index 2", 2);
  run_waitcheck(input, "--target gfx942 --list-kernels", 2);
  const auto ambiguous = run_waitcheck(input, "--kernel-entry 0 --no-fail", 2);
  EXPECT_TRUE(contains(ambiguous.err, "--code-object-index")) << ambiguous.err;

  const auto diagnostics = temp / "hazards.jsonl";
  run_waitcheck(input,
                "--exhaustive --target gfx950 --summary-only -j 2 --diagnostics-jsonl " +
                    shell_quote(diagnostics.string()),
                4);
  expect_replay(diagnostics, "gfx950[1]:kernel=");
}

TEST_F(RjWaitcheck, ListsCodeObjectsAndKernelsAsJsonl) {
  const auto input = temp / "inventory_gfx950.co";
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"first", {0xBF810000u}}, {"second", {0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const auto [stdout_text, stderr_text] = run_waitcheck(input, "--list-kernels", 0);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  run_command("python3 -I -c 'import json, sys; list(map(json.loads, sys.argv[1].splitlines()))' " +
                  shell_quote(stdout_text),
              0);
  EXPECT_EQ(std::count(stdout_text.begin(), stdout_text.end(), '\n'), 3);
  EXPECT_TRUE(contains(stdout_text, "\"schema\":\"rj-waitcheck-corpus-inventory-v1\""))
      << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kind\":\"code-object\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"target\":\"gfx950\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_count\":2")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_name\":\"first\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_entry_hex\":\"0x0\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_name\":\"second\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_entry_hex\":\"0x4\"")) << stdout_text;
}

TEST_F(RjWaitcheck, KernelEntryChecksOnlySelectedDescriptor) {
  const auto input = temp / "multi_kernel_gfx950.co";
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000u, 0x80000008u, 0x7E020300u}},
       {"clean", {0xE0501000u, 0x80000008u, 0xBF8C0F70u, 0x7E020300u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  // The second descriptor starts after the first kernel's three encoded
  // words. A whole-object check reports the first kernel's hazard; selecting
  // entry 0xc must decode and analyze only the clean second kernel.
  const auto [stdout_text, stderr_text] =
      run_waitcheck(input, "--target gfx950 --kernel-entry 0xc", 0);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "gfx950[0]:kernel=.text+0xc")) << stdout_text;
  const auto selected = run_waitcheck(input, "--kernel-entry 0xc --summary-only", 0);
  EXPECT_TRUE(contains(selected.out, "kernels=1/1")) << selected.out;

  const auto jsonl = temp / "hazards.jsonl";
  run_waitcheck(input, "--kernel-entry 0 --diagnostics-jsonl " + shell_quote(jsonl.string()), 4);
  const auto row = read_text_file(jsonl);
  EXPECT_TRUE(contains(row, "\"kernel_name\":\"hazard\"")) << row;
  EXPECT_TRUE(contains(row, "\"--wave-size\",\"64\"")) << row;
  EXPECT_TRUE(contains(stdout_text, "instructions=3 memory-events=1 diagnostics=0")) << stdout_text;
}

TEST_F(RjWaitcheck, FunctionEntryWaveSizeDoesNotInventRegisterAllocation) {
  const auto input = temp / "function-only-gfx1200.co";
  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx1200_function_only_padded_code_object()));

  const auto result =
      run_waitcheck(input, "--target gfx1200 --kernel-entry 0x10 --wave-size 32", 2);
  EXPECT_TRUE(contains(result.err, "descriptorless code has no VGPR allocation")) << result.err;
}

TEST_F(RjWaitcheck, ExplicitDescriptorlessHazardsAreProvisional) {
  const auto input = temp / "descriptorless.co";
  const auto diagnostics = temp / "hazards.jsonl";
  // s_load_dword s4, s[0:1], 0 / s_mov_b32 s5, s4 / s_endpgm
  std::vector<uint32_t> code{0xC0020100U, 0U, 0xBE850004U, 0xBF810000U};
  constexpr auto target = rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950;
  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx_symbol_less_code_object(code, target)));
  const std::string selection = "--kernel-entry 0 --wave-size 64";
  const auto hazard = run_waitcheck(input, selection, 2);
  EXPECT_TRUE(contains(hazard.out, "provisional: missing s_waitcnt lgkmcnt(0)")) << hazard.out;
  EXPECT_TRUE(contains(hazard.err, "descriptorless code has no VGPR allocation")) << hazard.err;
  const auto counts = run_waitcheck(input, selection + " --max-diagnostics 0 --no-fail", 2);
  EXPECT_TRUE(contains(counts.out, "provisional hazards=1")) << counts.out;
  EXPECT_FALSE(contains(counts.out, "missing s_waitcnt")) << counts.out;

  const auto sweep = run_waitcheck(
      input,
      "--exhaustive --target gfx950 --diagnostics-jsonl " + shell_quote(diagnostics.string()), 2);
  EXPECT_TRUE(contains(sweep.out, "diagnostics=>=0 analysis-errors=1")) << sweep.out;
  EXPECT_TRUE(read_text_file(diagnostics).empty());

  code.insert(code.begin() + 2, 0xBF8CC07FU); // s_waitcnt lgkmcnt(0)
  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx_symbol_less_code_object(code, target)));
  const auto clean = run_waitcheck(input, selection, 2);
  EXPECT_FALSE(contains(clean.out, "provisional")) << clean.out;
  EXPECT_TRUE(contains(clean.err, "descriptorless code has no VGPR allocation")) << clean.err;
}

TEST_F(RjWaitcheck, PrintedDiagnosticIdentifiesHazardousKernel) {
  const auto input = temp / "two-kernels-gfx950.co";
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}}, {"clean", {0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const auto report = run_waitcheck(input, "--no-fail", 0).out;
  EXPECT_TRUE(contains(report, ":kernel=hazard@.text+0x0:.text+")) << report;
  EXPECT_FALSE(contains(report, ":kernel=clean@")) << report;
}

TEST_F(RjWaitcheck, ListingRetainsDescriptorsSharingEntryAndWave) {
  const auto input = temp / "alias-descriptors-gfx1200.co";
  const std::vector<uint32_t> program{0xBFB00000U};
  auto image = fixture::make_gfx_multi_kernel_code_object({{"first", program}, {"alias", program}},
                                                          rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1200);
  const uint64_t second_descriptor = 0x100 + 2 * program.size() * sizeof(uint32_t) + 64;
  const int64_t shared_entry =
      -static_cast<int64_t>(2 * program.size() * sizeof(uint32_t) + 0x1000 + 64);
  std::memcpy(image.data() + second_descriptor + 16, &shared_entry, sizeof(shared_entry));
  ASSERT_TRUE(write_binary_file(input, image));

  const auto jsonl = run_waitcheck(input, "--target gfx1200 --list-kernels", 0).out;
  EXPECT_TRUE(contains(jsonl, "\"kernel_count\":2")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"analysis_group_count\":1")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"kernel_name\":\"first\"")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"kernel_name\":\"alias\"")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"analysis_group_name\":\"first\"")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"analysis_group_descriptor_vaddrs\":[")) << jsonl;

  const auto summary =
      run_waitcheck(input, "--exhaustive --target gfx1200 --summary-only --no-fail", 0);
  EXPECT_TRUE(contains(summary.out, "kernels=1/1")) << summary.out;
}

TEST_F(RjWaitcheck, ExhaustiveWritesLosslessPerKernelDiagnosticJsonl) {
  const auto input = temp / "multi_kernel_gfx950.co";
  const auto diagnostics = temp / "diagnostics.jsonl";
  constexpr uint32_t endpgm = 0xBF810000u;
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"first_hazard", {0xE0501000u, 0x80000008u, 0x7E020300u, endpgm}},
       {"second_hazard", {0xE0501000u, 0x80000008u, 0x7E020300u, endpgm}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const auto [stdout_text, stderr_text] = run_waitcheck(
      input,
      "--exhaustive --target gfx950 --summary-only --no-fail -j 2 --diagnostics-jsonl " +
          shell_quote(diagnostics.string()),
      0);
  const std::string diagnostic_text = read_text_file(diagnostics);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "code-objects=1/1 kernels=2/2")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "diagnostics=2 analysis-errors=0")) << stdout_text;
  EXPECT_EQ(std::count(diagnostic_text.begin(), diagnostic_text.end(), '\n'), 2);
  EXPECT_TRUE(contains(diagnostic_text, "\"schema\":\"rj-waitcheck-diagnostic-v1\""))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"target\":\"gfx950\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"code_object_index\":0")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_name\":\"first_hazard\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_entry_hex\":\"0x0\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_name\":\"second_hazard\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_entry_hex\":\"0x10\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"access\":\"use\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"register\":{\"class\":\"vgpr\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"producer_instruction\":")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"repro_argv\":[")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"repro_command\":")) << diagnostic_text;
  EXPECT_FALSE(contains(diagnostic_text, "--max-cfg-event-mib")) << diagnostic_text;

  const auto visible = run_waitcheck(input,
                                     "--exhaustive --target gfx950 --no-fail --diagnostics-jsonl " +
                                         shell_quote(diagnostics.string()),
                                     0);
  EXPECT_TRUE(contains(visible.out, "diagnostics=2")) << visible.out;
  EXPECT_FALSE(contains(visible.out, "omitted")) << visible.out;
}

TEST_F(RjWaitcheck, CfgEventBudgetAppliesToSweepsAndRecovery) {
  const auto input = temp / "joins.co";
  // Each CFG join retains another possible load until the final wait.
  std::vector<uint32_t> code;
  for (uint32_t i = 0; i < 64; ++i) {
    code.insert(code.end(), {0xbf068004 + 256 * i, 0xbf840002, // skip unless s4 == i
                             0xdc508000 + 4 * i, 0x08000000}); // global_load_dword v8
  }
  code.insert(code.end(), {0xbf8c0f70, 0x7e0e0308, 0xbf810000}); // wait, read v8, end
  ASSERT_TRUE(write_binary_file(
      input, fixture::make_gfx_code_object(code, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX942)));
  const std::string flags = "--exhaustive --target gfx942 --summary-only";
  const auto limited = run_waitcheck(input, flags + " --max-cfg-event-mib 1", 2);
  EXPECT_TRUE(contains(limited.err, "CFG pending-event storage exceeded 1048576 bytes"))
      << limited.err;
  EXPECT_TRUE(contains(limited.out, "kernels=0/1")) << limited.out;
  const auto raised = run_waitcheck(input, flags + " --max-cfg-event-mib 1024", 0);
  EXPECT_TRUE(contains(raised.out, "kernels=1/1")) << raised.out;
  EXPECT_EQ(raised.out, run_waitcheck(input, flags, 0).out);

  for (const std::string value : {"0", "-1", "1.5", "17592186044416"}) {
    // 2^44 MiB overflows even a 64-bit size_t when converted to bytes.
    run_waitcheck(input, "--max-cfg-event-mib=" + value, 1);
  }
}

TEST_F(RjWaitcheck, Rdna1SiblingKeepsItsIdentityAndInvalidationPolicy) {
  const auto input = temp / "invalidate.co";
  const auto diagnostics = temp / "hazards.jsonl";
  // gfx1012 has its own machine ID. Both operations precede a SAVEEXEC.
  // The opt-in policy can release the invalidate, never the older load.
  const auto image = fixture::make_gfx_code_object(
      {0xdc308000u, 0x02180000u, 0xe1c40000u, 0u, 0xbe843c00u, 0xbf810000u},
      /*mach=*/0x35, /*wave32=*/true, /*allocation_alias=*/false);
  ASSERT_TRUE(write_binary_file(input, image));
  const std::string flags =
      "--target gfx1012 --no-fail --diagnostics-jsonl " + shell_quote(diagnostics.string());
  EXPECT_TRUE(contains(run_waitcheck(input, flags, 0).out, "diagnostics=2"));
  const auto scalar = run_waitcheck(input, flags + " --assume-gfx101x-scalar-invalidations", 0);
  EXPECT_TRUE(contains(scalar.out, "diagnostics=1")) << scalar.out;
  EXPECT_TRUE(contains(scalar.out, "gfx101x-invalidations=scalar"));
  const auto json = read_text_file(diagnostics);
  EXPECT_TRUE(contains(json, "\"target\":\"gfx1012\""));
  EXPECT_TRUE(contains(json, "\"--assume-gfx101x-scalar-invalidations\""));
  run_waitcheck(input, "--target gfx1010", 2);
  run_waitcheck(input, "--target gfx1172", 1);
}

TEST_F(RjWaitcheck, TrapAbortOptionPreservesIndependentKernelsAndReproducers) {
  const auto input = temp / "trap.co";
  const auto hazards = temp / "hazards.jsonl";
  const auto parity = temp / "parity.jsonl";
  constexpr uint32_t endpgm = 0xbf810000u;
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"stub", {0xbf920002u}},
       {"hazard", {0xe0501000u, 0x80000008u, 0x7e020300u, endpgm}},
       {"strong_wait",
        {0xe0501000u, 0x80000008u, 0xe05d1000u, 0x80100008u, 0xbf8c0f70u, 0x7e020300u, endpgm}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));
  const std::string flags = "--target gfx950 --no-fail ";
  const auto fallthrough = run_waitcheck(input, flags + "--kernel-entry 0", 0);
  EXPECT_TRUE(contains(fallthrough.out, "diagnostics=1")) << fallthrough.out;
  const auto aborted = run_waitcheck(input, flags + "--kernel-entry 0 --assume-trap-two-aborts", 0);
  EXPECT_TRUE(contains(aborted.out, "instructions=1 memory-events=0 diagnostics=0")) << aborted.out;
  EXPECT_TRUE(contains(aborted.out, "trap-two=abort")) << aborted.out;

  const auto sweep = run_waitcheck(
      input,
      flags +
          "--exhaustive --assume-trap-two-aborts --max-cfg-event-mib 1024 --diagnostics-jsonl " +
          shell_quote(hazards.string()) + " --counter-parity-jsonl " + shell_quote(parity.string()),
      0);
  EXPECT_TRUE(contains(sweep.out, "kernels=3/3")) << sweep.out;
  EXPECT_TRUE(contains(read_text_file(hazards), "\"kernel_name\":\"hazard\""));
  for (const auto &path : {hazards, parity}) {
    const auto text = read_text_file(path);
    EXPECT_EQ(std::ranges::count(text, '\n'), 1);
    EXPECT_TRUE(contains(text, "\"--assume-trap-two-aborts\""));
    EXPECT_TRUE(contains(text, "'--assume-trap-two-aborts'"));
    EXPECT_TRUE(contains(text, "\"--max-cfg-event-mib\",\"1024\"")) << text;
    EXPECT_TRUE(contains(text, "'--max-cfg-event-mib' '1024'")) << text;
  }
}

TEST_F(RjWaitcheck, IncompleteKernelDoesNotEmitDiagnosticJsonl) {
  const auto input = temp / "control_transfer_gfx1201.co";
  const auto diagnostics = temp / "diagnostics.jsonl";
  const auto image = fixture::make_gfx1201_code_object(
      {fixture::v_add_f32_e32_word(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0),
       fixture::s_mov_b32_word(/*sdst=*/2, /*ssrc0=*/128), fixture::s_setpc_b64_word(/*ssrc0=*/8)});
  ASSERT_TRUE(write_binary_file(input, image));

  const auto [stdout_text, stderr_text] =
      run_waitcheck(input,
                    "--exhaustive --target gfx1201 --summary-only --no-fail "
                    "--diagnostics-jsonl " +
                        shell_quote(diagnostics.string()),
                    2);
  const std::string diagnostic_text = read_text_file(diagnostics);
  EXPECT_TRUE(contains(stderr_text, "incomplete control flow")) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "diagnostics=>=0 analysis-errors=1")) << stdout_text;
  EXPECT_TRUE(diagnostic_text.empty()) << diagnostic_text;
}

TEST_F(RjWaitcheck, IncompleteObjectStillReportsCompletedKernelHazards) {
  const auto input = temp / "mixed-gfx1201.co";
  const auto diagnostics = temp / "diagnostics.jsonl";
  const auto parity = temp / "parity.jsonl";
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xEE05007CU, 0x00000000U, 0x00000008U, 0x7E020300U, 0xBFB00000U}},
       {"incomplete",
        {fixture::v_add_f32_e32_word(0, 2, 0), fixture::s_mov_b32_word(2, 128),
         fixture::s_setpc_b64_word(8)}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201);
  ASSERT_TRUE(write_binary_file(input, image));

  const auto scoped = run_waitcheck(input, "--kernel-entry 0 --no-fail", 0);
  constexpr std::string_view work = "instructions=3 memory-events=1 diagnostics=";
  ASSERT_TRUE(contains(scoped.out, work)) << scoped.out;
  const auto scan = run_waitcheck(input, "--no-fail", 2);
  EXPECT_TRUE(contains(scan.out, ":kernel=hazard@")) << scan.out;
  EXPECT_TRUE(contains(scan.out, work)) << scan.out;
  EXPECT_TRUE(contains(scan.out, "diagnostics=>=1 analysis-errors=1")) << scan.out;
  // The failed second entry and an absent wave32 group at the first entry
  // must not recover a hazard from the unselected wave64 group.
  for (const std::string selection : {"--kernel-entry 0x14", "--kernel-entry 0 --wave-size 32"}) {
    const auto selected = run_waitcheck(input, selection, 2);
    EXPECT_FALSE(contains(selected.out, ":kernel=hazard@")) << selected.out;
    EXPECT_TRUE(contains(selected.out, "instructions=0 memory-events=0 diagnostics=>=0"))
        << selected.out;
  }
  for (bool check_parity : {false, true}) {
    const auto result = run_waitcheck(
        input,
        "--exhaustive --target gfx1201 --summary-only --no-fail --diagnostics-jsonl " +
            shell_quote(diagnostics.string()) +
            (check_parity ? " --counter-parity-jsonl " + shell_quote(parity.string()) : ""),
        2);
    EXPECT_TRUE(contains(result.out, "code-objects=0/1 kernels=1/2")) << result.out;
    EXPECT_TRUE(contains(result.out, work)) << result.out;
    const auto rows = read_text_file(diagnostics);
    EXPECT_EQ(std::ranges::count(rows, '\n'), 1) << rows;
    EXPECT_TRUE(contains(rows, "\"kernel_name\":\"hazard\"")) << rows;
    if (check_parity) {
      EXPECT_TRUE(read_text_file(parity).empty());
    }
  }
}

TEST_F(RjWaitcheck, DiagnosticWriterRecoversEntriesWithUncoveredExecutableSections) {
  const auto input = temp / "extra-section.co";
  const auto diagnostics = temp / "hazards.jsonl";
  auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000U, 0x80000008U, 0x7E020300U, 0xBF810000U}}, {"clean", {0xBF810000U}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto *header = reinterpret_cast<const rocjitsu::Elf64_Ehdr *>(image.data());
  auto *sections = reinterpret_cast<rocjitsu::Elf64_Shdr *>(image.data() + header->e_shoff);
  sections[2].sh_flags |= rocjitsu::SHF_EXECINSTR; // .rodata is outside the CFG.
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string writer = " --diagnostics-jsonl " + shell_quote(diagnostics.string());
  const auto text = run_waitcheck(input, "", 2);
  EXPECT_TRUE(contains(text.out, "missing s_waitcnt vmcnt(0)")) << text.out;
  for (const std::string parity : {"", " --check-counter-parity"}) {
    const auto scan = run_waitcheck(input, writer + parity, 2);
    EXPECT_TRUE(contains(scan.out, "diagnostics=>=1")) << scan.out;
    const std::string rows = read_text_file(diagnostics);
    EXPECT_EQ(std::ranges::count(rows, '\n'), 1) << rows;
    EXPECT_TRUE(contains(rows, "\"kernel_name\":\"hazard\"")) << rows;
  }
  const auto strict = run_waitcheck(input, "--exhaustive --target gfx950" + writer, 2);
  EXPECT_TRUE(contains(strict.out, "code-objects=0/1 kernels=2/2")) << strict.out;
  EXPECT_TRUE(contains(strict.out, "diagnostics=>=1 analysis-errors=1")) << strict.out;
}

TEST_F(RjWaitcheck, RecoverySharesDiagnosticBudgetAcrossKernels) {
  const auto input = temp / "mixed-gfx1201.co";
  const std::vector<uint32_t> hazard{0xEE05007CU, 0x00000000U, 0x00000008U, 0x7E020300U,
                                     0xBFB00000U};
  auto unresolved = hazard;
  unresolved.back() = fixture::s_setpc_b64_word(8);
  const auto image =
      fixture::make_gfx_multi_kernel_code_object({{"undecodable", {0x00800000U}},
                                                  {"unresolved", unresolved},
                                                  {"first", hazard},
                                                  {"second", hazard},
                                                  {"third", hazard}},
                                                 rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201);
  ASSERT_TRUE(write_binary_file(input, image));

  const auto scan = run_waitcheck(input, "--max-diagnostics 1", 2);
  EXPECT_FALSE(contains(scan.out, ":kernel=unresolved@")) << scan.out;
  EXPECT_TRUE(contains(scan.out, ":kernel=first@")) << scan.out;
  EXPECT_FALSE(contains(scan.out, ":kernel=second@")) << scan.out;
  EXPECT_FALSE(contains(scan.out, ":kernel=third@")) << scan.out;
  EXPECT_TRUE(contains(scan.out, "diagnostics=>=3")) << scan.out;
  EXPECT_TRUE(contains(scan.out, "omitted 2 diagnostic(s) after limit")) << scan.out;
  const auto counts = run_waitcheck(input, "--summary-only", 2);
  EXPECT_EQ(std::ranges::count(counts.out, '\n'), 1) << counts.out;
  EXPECT_TRUE(contains(counts.out, "instructions=9 memory-events=3 diagnostics=>=3")) << counts.out;
}

TEST_F(RjWaitcheck, UnindexedDescriptorMakesObjectIncompleteButPreservesSibling) {
  const auto input = temp / "unindexed-gfx1201.co";
  const auto diagnostics = temp / "diagnostics.jsonl";
  const auto image = fixture::make_gfx1201_unindexed_kernel_code_object(
      /*hazardous_sibling=*/true);
  ASSERT_TRUE(write_binary_file(input, image));
  const auto [summary, errors] =
      run_waitcheck(input,
                    "--exhaustive --target gfx1201 --no-fail --summary-only --diagnostics-jsonl " +
                        shell_quote(diagnostics.string()),
                    2);
  EXPECT_TRUE(contains(summary, "code-objects=0/1 kernels=1/2")) << summary;
  EXPECT_TRUE(contains(summary, "diagnostics=>=1 analysis-errors=1")) << summary;
  EXPECT_TRUE(contains(errors, "unindexed.kd")) << errors;
  const std::string rows = read_text_file(diagnostics);
  EXPECT_EQ(std::ranges::count(rows, '\n'), 1) << rows;
  EXPECT_TRUE(contains(rows, "\"kernel_name\":\"sibling\"")) << rows;

  const auto listing = run_waitcheck(input, "--list-kernels", 2);
  EXPECT_TRUE(contains(listing.err, "unindexed.kd")) << listing.err;
  EXPECT_TRUE(listing.out.empty()) << listing.out;
}

TEST_F(RjWaitcheck, EntrySelectionRejectsUnindexedAliasesInSelectedWaveModes) {
  const auto input = temp / "alias.co";
  for (bool same_wave : {false, true}) {
    ASSERT_TRUE(
        write_binary_file(input, fixture::make_gfx1201_unindexed_alias_code_object(same_wave)));
    const auto all_waves = run_waitcheck(input, "--kernel-entry 0", 2);
    EXPECT_TRUE(contains(all_waves.err, "alias.kd")) << all_waves.err;
    const auto wave32 = run_waitcheck(input, "--kernel-entry 0 --wave-size 32", same_wave ? 2 : 0);
    if (same_wave) {
      EXPECT_TRUE(contains(wave32.err, "alias.kd")) << wave32.err;
    } else {
      EXPECT_TRUE(contains(wave32.out, "diagnostics=0")) << wave32.out;
    }
  }
}

TEST_F(RjWaitcheck, RecoveryWithholdsHazardForUnindexedAliasInTheSameWave) {
  auto image = fixture::make_gfx1201_unindexed_alias_code_object();
  // Make both descriptors wave64, the mode with a pending write to s3.
  const auto *header = reinterpret_cast<const rocjitsu::Elf64_Ehdr *>(image.data());
  const auto *sections =
      reinterpret_cast<const rocjitsu::Elf64_Shdr *>(image.data() + header->e_shoff);
  const uint16_t properties = 0;
  std::memcpy(image.data() + sections[2].sh_offset + 56, &properties, sizeof(properties));
  const auto input = temp / "alias.co";
  const auto rows = temp / "hazards.jsonl";
  ASSERT_TRUE(write_binary_file(input, image));
  for (const std::string flags :
       {" --exhaustive --target gfx1201", " --kernel-entry 0 --wave-size 64"}) {
    const auto scan = run_waitcheck(
        input, "--summary-only --no-fail --diagnostics-jsonl " + shell_quote(rows.string()) + flags,
        2);
    EXPECT_TRUE(contains(scan.err, "alias.kd")) << scan.err;
    EXPECT_TRUE(contains(scan.out, "kernels=0/2")) << scan.out;
    EXPECT_TRUE(read_text_file(rows).empty());
  }
}

TEST_F(RjWaitcheck, ParityFallbackCountsKernelAfterIncompleteEntry) {
  const auto input = temp / "mixed-gfx1201.co";
  const auto diagnostics = temp / "diagnostics.jsonl";
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"incomplete", {0x00800000U}},
       {"hazard", {0xEE05007CU, 0x00000000U, 0x00000008U, 0x7E020300U, 0xBFB00000U}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201);
  ASSERT_TRUE(write_binary_file(input, image));

  for (bool check_parity : {false, true}) {
    const auto scan = run_waitcheck(
        input,
        "--exhaustive --target gfx1201 --summary-only --no-fail --diagnostics-jsonl " +
            shell_quote(diagnostics.string()) + (check_parity ? " --check-counter-parity" : ""),
        2);
    EXPECT_TRUE(contains(scan.out, "code-objects=0/1 kernels=1/2")) << scan.out;
    const std::string rows = read_text_file(diagnostics);
    EXPECT_EQ(std::count(rows.begin(), rows.end(), '\n'), 1) << rows;
    EXPECT_TRUE(contains(rows, "\"kernel_name\":\"hazard\"")) << rows;
  }
}

TEST_F(RjWaitcheck, ExhaustiveWritesLosslessGfx950CounterParityJsonl) {
  const auto input = temp / "counter_parity_gfx950.co";
  const auto diagnostics = temp / "counter-parity.jsonl";
  const std::vector<uint32_t> strong_wait{
      0xE0501000u, 0x80000008u, // buffer_load_dword v0, v8, s[0:3] offen
      0xE05D1000u, 0x80100008u, // buffer_load_dwordx4 ... lds
      0xBF8C0F70u,              // s_waitcnt vmcnt(0), though vmcnt(1) suffices
      0x7E020300u,              // v_mov_b32 v1, v0
      0xBF810000u};             // s_endpgm
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"strong_wait", strong_wait}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string common = "--exhaustive --target gfx950 --no-fail --counter-parity-jsonl " +
                             shell_quote(diagnostics.string());
  const auto [stdout_text, stderr_text] = run_waitcheck(input, common + " --summary-only -j 2", 0);
  const std::string diagnostic_text = read_text_file(diagnostics);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "parity-fields=1 parity-exact=0")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "counter-underaccounting=1 unmodeled-waits=0")) << stdout_text;
  EXPECT_EQ(std::count(diagnostic_text.begin(), diagnostic_text.end(), '\n'), 1);
  EXPECT_TRUE(contains(diagnostic_text, "\"schema\":\"rj-waitcheck-counter-parity-v1\""))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kind\":\"modeled-counter-underaccounting\""))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_name\":\"strong_wait\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"counter\":\"loadcnt\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"emitted_count\":0,\"required_count\":1"))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"has_required_dependency\":true")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"repro_argv\":[")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "--check-counter-parity")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "--kernel-entry")) << diagnostic_text;

  const auto visible = run_waitcheck(input, common + " --check-counter-parity", 0);
  EXPECT_FALSE(contains(visible.out, "omitted")) << visible.out;

  const auto descriptorless = temp / "counter_parity_without_descriptor_gfx950.co";
  ASSERT_TRUE(
      write_binary_file(descriptorless, fixture::make_gfx_symbol_less_code_object(
                                            strong_wait, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950)));
  const auto fallback = run_waitcheck(descriptorless, common, 2);
  EXPECT_TRUE(contains(fallback.err, "descriptorless code needs an explicit entry offset"))
      << fallback.err;

  const auto multi_input = temp / "counter_parity_multi_gfx950.co";
  const auto multi_image = fixture::make_gfx_multi_kernel_code_object(
      {{"strong_wait", strong_wait}, {"clean", {0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(multi_input, multi_image));
  run_waitcheck(multi_input, common + " --summary-only", 0);
  const std::string multi_jsonl = read_text_file(diagnostics);
  EXPECT_EQ(std::count(multi_jsonl.begin(), multi_jsonl.end(), '\n'), 1) << multi_jsonl;
  EXPECT_FALSE(contains(multi_jsonl, "--wave-size")) << multi_jsonl;
  expect_replay(diagnostics, "counter-underaccounting=1");
}

TEST_F(RjWaitcheck, ParitySummariesReportIndeterminateGroupsWithoutCheckedFields) {
  const auto input = temp / "vskip.co";
  // An unknown VSKIP makes the move conditional.
  const auto image = fixture::make_gfx_code_object(
      {0xBF108002U, 0xBF8C0F70U, 0x7E040300U, 0xBF108080U, 0xBF810000U},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));
  const auto ordinary = run_waitcheck(input, "", 0);
  EXPECT_FALSE(contains(ordinary.out, "parity-indeterminate")) << ordinary.out;
  const auto selected = run_waitcheck(input, "--check-counter-parity", 0);
  EXPECT_TRUE(contains(selected.out, "parity-fields=0")) << selected.out;
  EXPECT_TRUE(contains(selected.out, "parity-indeterminate=1")) << selected.out;
  const auto batch = run_waitcheck(input, "--check-counter-parity --summary-only", 0);
  EXPECT_TRUE(contains(batch.out, "diagnostics=0")) << batch.out;
  EXPECT_TRUE(contains(batch.out, "parity-indeterminate=1")) << batch.out;
}

TEST_F(RjWaitcheck, CounterParityJsonlPreservesSharedWaitAcrossEntries) {
  const auto input = temp / "shared_wait_gfx950.co";
  const auto parity_jsonl = temp / "parity.jsonl";
  const auto diagnostic_jsonl = temp / "diagnostics.jsonl";
  const auto image = fixture::make_gfx950_shared_wait_code_object();
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string common = "--exhaustive --target gfx950 --summary-only --no-fail ";
  const auto expected = run_waitcheck(input, common + "--check-counter-parity", 0).out;
  EXPECT_TRUE(contains(expected, "parity-fields=1 parity-exact=1 counter-underaccounting=0"))
      << expected;

  const std::string parity_flags =
      common + "--counter-parity-jsonl " + shell_quote(parity_jsonl.string());
  for (bool include_diagnostics : {false, true}) {
    const std::string flags =
        parity_flags + (include_diagnostics
                            ? " --diagnostics-jsonl " + shell_quote(diagnostic_jsonl.string())
                            : "");
    EXPECT_EQ(run_waitcheck(input, flags, 0).out, expected);
    EXPECT_TRUE(read_text_file(parity_jsonl).empty());
    if (include_diagnostics) {
      EXPECT_TRUE(read_text_file(diagnostic_jsonl).empty());
    }
  }

  const auto mixed_input = temp / "mixed-objects-gfx950";
  const auto clean = fixture::make_gfx_multi_kernel_code_object(
      {{"clean", {0xBF810000u}}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto mixed = make_gnu_host_fat_binary(
      {make_compressed_offload_bundle(make_clang_offload_bundle(image), 1, true),
       make_compressed_offload_bundle(make_clang_offload_bundle(clean), 1, true)});
  ASSERT_TRUE(write_binary_file(mixed_input, mixed));
  const auto mixed_summary = run_waitcheck(mixed_input, parity_flags, 0).out;
  EXPECT_TRUE(contains(mixed_summary, "code-objects=2/2 kernels=3/3")) << mixed_summary;
  EXPECT_TRUE(contains(mixed_summary, "parity-fields=1 parity-exact=1")) << mixed_summary;
  EXPECT_TRUE(read_text_file(parity_jsonl).empty());
}

TEST_F(RjWaitcheck, AnalyzesGfx942CodeObject) {
  const auto input = temp / "missing_wait_gfx942.co";

  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx942_missing_wait_code_object()));

  const auto [stdout_text, stderr_text] = run_waitcheck(input, "--target gfx942", 4);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  EXPECT_TRUE(
      contains(stdout_text,
               "missing_wait_gfx942.co:gfx942[0]: instructions=2 memory-events=1 diagnostics=1"))
      << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "missing s_waitcnt vmcnt(0)")) << stdout_text;
}

TEST_F(RjWaitcheck, AnalyzesGfx1100CodeObject) {
  const auto input = temp / "missing_wait_gfx1100.co";

  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx1100_missing_wait_code_object()));

  const auto [stdout_text, stderr_text] = run_waitcheck(input, "--target gfx1100", 4);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  EXPECT_TRUE(
      contains(stdout_text,
               "missing_wait_gfx1100.co:gfx1100[0]: instructions=2 memory-events=1 diagnostics=1"))
      << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "missing s_waitcnt vmcnt(0)")) << stdout_text;
}

TEST_F(RjWaitcheck, AnalyzesGfx1250CodeObject) {
  const auto input = temp / "vmax_u64_gfx1250.co";

  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx1250_vmax_u64_code_object()));

  const auto [stdout_text, stderr_text] = run_waitcheck(input, "--target gfx1250", 0);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  EXPECT_TRUE(contains(
      stdout_text, "vmax_u64_gfx1250.co:gfx1250[0]: instructions=1 memory-events=0 diagnostics=0"))
      << stdout_text;
}

TEST_F(RjWaitcheck, MaxDiagnosticsZeroKeepsHazardStatusWithoutDetails) {
  const auto input = temp / "missing_wait_gfx1200.co";

  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx1200_missing_wait_code_object()));

  const auto [stdout_text, stderr_text] =
      run_waitcheck(input, "--target gfx1200 --max-diagnostics 0 --no-fail", 0);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "diagnostics=1")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "omitted 1 diagnostic(s) after limit")) << stdout_text;
  EXPECT_FALSE(contains(stdout_text, "missing s_wait_loadcnt")) << stdout_text;
}

TEST_F(RjWaitcheck, StorageCapReportsExactTotalAndOmittedCount) {
  const auto input = temp / "counts.co";
  for (bool clean : {false, true}) {
    ASSERT_TRUE(write_binary_file(input, fixture::make_diagnostic_count_code_object(80, clean)));
    for (const std::string cap : {"", " --max-diagnostics 100", " --max-diagnostics 80"}) {
      SCOPED_TRACE(cap);
      const auto text = run_waitcheck(input, "--target gfx1201 --no-fail" + cap, 0).out;
      EXPECT_TRUE(contains(text, clean ? "diagnostics=0" : "diagnostics=80")) << text;
      EXPECT_FALSE(contains(text, "diagnostics=>=")) << text;
      if (!clean && cap.empty()) {
        EXPECT_TRUE(contains(text, "omitted 48 diagnostic(s) after limit")) << text;
      } else {
        EXPECT_FALSE(contains(text, "omitted")) << text;
      }
    }
  }
}

TEST_F(RjWaitcheck, LosslessWritersKeepIndependentDiagnosticLimits) {
  const auto input = temp / "counts.co";
  const auto report = temp / "report.jsonl";
  constexpr auto target = rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950;
  std::vector<std::pair<std::string, std::vector<uint32_t>>> kernels;
  for (int i = 0; i < 33; ++i) {
    kernels.push_back(
        {"hazard" + std::to_string(i), {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}});
    // The second load targets LDS. Only the first load must finish before the move.
    kernels.push_back({"strong_wait" + std::to_string(i),
                       {0xE0501000u, 0x80000008u, 0xE05D1000u, 0x80100008u, 0xBF8C0F70u,
                        0x7E020300u, 0xBF810000u}});
  }
  const auto run = [&](const std::string &flags, int status = 4) {
    return run_waitcheck(input, flags + " " + shell_quote(report.string()), status).out;
  };

  ASSERT_TRUE(
      write_binary_file(input, fixture::make_gfx_multi_kernel_code_object(kernels, target)));
  const std::string parity = run("--counter-parity-jsonl");
  EXPECT_TRUE(contains(parity, "omitted 1 diagnostic(s) after limit")) << parity;
  EXPECT_EQ(std::ranges::count(read_text_file(report), '\n'), 33);
  const std::string hazards = run("--check-counter-parity --diagnostics-jsonl");
  EXPECT_TRUE(contains(hazards, "omitted additional counter-underaccounting diagnostic(s)"))
      << hazards;
  EXPECT_EQ(std::ranges::count(read_text_file(report), '\n'), 33);
  const std::string summary = run("--summary-only --check-counter-parity --diagnostics-jsonl");
  EXPECT_TRUE(contains(summary, "diagnostics=33")) << summary;
  EXPECT_TRUE(contains(summary, "counter-underaccounting=33")) << summary;
  EXPECT_EQ(std::ranges::count(summary, '\n'), 1);
  EXPECT_EQ(std::ranges::count(read_text_file(report), '\n'), 33);

  // A truncated load forces recovery. Only completed entries' hazards survive.
  kernels.push_back({"truncated", {0xE0501000u}});
  ASSERT_TRUE(
      write_binary_file(input, fixture::make_gfx_multi_kernel_code_object(kernels, target)));
  const std::string recovered = run("--counter-parity-jsonl", 2);
  EXPECT_TRUE(contains(recovered, "diagnostics=>=33")) << recovered;
  EXPECT_TRUE(contains(recovered, "omitted 1 diagnostic(s) after limit")) << recovered;
  EXPECT_TRUE(read_text_file(report).empty());
  const std::string recovered_summary =
      run("--summary-only --check-counter-parity --diagnostics-jsonl", 2);
  EXPECT_TRUE(contains(recovered_summary, "diagnostics=>=33")) << recovered_summary;
  EXPECT_EQ(std::ranges::count(read_text_file(report), '\n'), 33);
}

TEST_F(RjWaitcheck, ListingModeDoesNotTruncateAnalysisReports) {
  const auto input = temp / "clean.co";
  const auto report = temp / "report.jsonl";
  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx1200_correct_wait_code_object()));
  for (const std::string flag : {"--diagnostics-jsonl", "--counter-parity-jsonl"}) {
    std::ofstream(report) << "preserve this report\n";
    run_waitcheck(input, "--list-kernels " + flag + " " + shell_quote(report.string()), 1);
    EXPECT_EQ(read_text_file(report), "preserve this report\n");
  }
}

TEST_F(RjWaitcheck, FailedInputDoesNotHideAHazardInTheNextInput) {
  const auto bad = temp / "intermediate.o";
  const auto good = temp / "final.co";
  const auto image = fixture::make_gfx1200_missing_wait_code_object();
  ASSERT_TRUE(write_binary_file(bad, fixture::make_relocatable_code_object(image)));
  ASSERT_TRUE(write_binary_file(good, image));
  const auto inventory = run_waitcheck(bad, "--list-kernels", 2);
  EXPECT_TRUE(inventory.out.empty()) << inventory.out;
  EXPECT_TRUE(contains(inventory.err, "relocatable AMDGPU objects")) << inventory.err;
  const auto scan = run_waitcheck(bad, "--no-fail " + shell_quote(good.string()), 2);
  EXPECT_TRUE(contains(scan.err, "relocatable AMDGPU objects")) << scan.err;
  EXPECT_TRUE(contains(scan.out, "final.co:gfx1200[0]")) << scan.out;
  EXPECT_TRUE(contains(scan.out, "diagnostics=>=1 analysis-errors=1")) << scan.out;
}

TEST_F(RjWaitcheck, DiagnosticJsonlReplayHandlesDashPrefixedInput) {
  const auto input = temp / "-kernel.o";
  const auto diagnostics = temp / "diagnostics.jsonl";
  const auto image = fixture::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));
  run_waitcheck("--exhaustive --target gfx950 --no-fail --diagnostics-jsonl " +
                    shell_quote(diagnostics.string()) + " -- -kernel.o",
                0);
  const std::string rows = read_text_file(diagnostics);
  EXPECT_TRUE(contains(rows, "\"--\",\"-kernel.o\"")) << rows;
  expect_replay(diagnostics, "diagnostics=1");
}

TEST_F(RjWaitcheck, ExhaustiveChecksStandaloneHipBundles) {
  const auto corpus = temp / "corpus";
  std::filesystem::create_directory(corpus);
  const auto input = corpus / "hazard.fatbin";
  const auto clean =
      fixture::make_gfx_code_object({0xBF810000u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto missing = fixture::make_gfx_code_object(
      {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(corpus / "clean.co", clean));
  const auto raw = make_clang_offload_bundle(missing);
  const std::string flags = "--exhaustive --target gfx950";
  for (bool compressed : {false, true}) {
    SCOPED_TRACE(compressed);
    auto bundle = compressed ? make_compressed_offload_bundle(raw, 3, true) : raw;
    ASSERT_FALSE(bundle.empty());
    ASSERT_TRUE(write_binary_file(input, bundle));
    const auto text = run_waitcheck(corpus, flags, 4).out;
    EXPECT_TRUE(contains(text, "ignored=0 code-objects=2/2 kernels=2/2")) << text;
    EXPECT_TRUE(contains(text, "diagnostics=1 analysis-errors=0")) << text;
    EXPECT_TRUE(contains(text, "missing s_waitcnt vmcnt(0)")) << text;

    // Even a truncated header with only the bundle magic identifies GPU input.
    bundle.resize(compressed ? 4 : 24);
    ASSERT_TRUE(write_binary_file(input, bundle));
    const auto invalid = run_waitcheck(corpus, flags, 2);
    EXPECT_TRUE(contains(invalid.out, "ignored=0 code-objects=1/1 kernels=1/1")) << invalid.out;
    EXPECT_TRUE(contains(invalid.out, "analysis-errors=1")) << invalid.out;
    EXPECT_TRUE(contains(invalid.err, "recognized GPU input failed to parse")) << invalid.err;
  }
}

TEST_F(RjWaitcheck, ExhaustiveFindsHipBundlesWithExtendedHostSectionNumbers) {
  const auto clean =
      fixture::make_gfx_code_object({0xBF810000u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto missing = fixture::make_gfx_code_object(
      {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(temp / "clean.co", clean));
  const auto bundle = make_clang_offload_bundle(missing);
  // Extend the count alone, then put .shstrtab beyond the 16-bit index range.
  for (uint32_t count : {0xff00u, 0x10001u}) {
    SCOPED_TRACE(count);
    ASSERT_TRUE(write_binary_file(temp / "hazard.o", make_gnu_host_fat_binary({bundle}, count)));
    const auto result = run_waitcheck("--exhaustive --target gfx950 clean.co hazard.o", 4);
    EXPECT_TRUE(contains(result.out, "ignored=0 code-objects=2/2 kernels=2/2")) << result.out;
    EXPECT_TRUE(contains(result.out, "missing s_waitcnt vmcnt(0)")) << result.out;
  }
}

TEST_F(RjWaitcheck, ExhaustiveRecognizesTruncatedAmdgpuElfHeaders) {
  const auto corpus = temp / "corpus";
  std::filesystem::create_directory(corpus);
  const auto input = corpus / "truncated";
  auto image = fixture::make_gfx_code_object({0xBF810000U}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(corpus / "clean.co", image));
  const std::string flags = "--exhaustive --target gfx950 --summary-only";
  // The AMDGPU machine field ends at byte 20 and the target flags at 52.
  for (size_t size : {52u, 20u}) {
    image.resize(size);
    ASSERT_TRUE(write_binary_file(input, image));
    const auto result = run_waitcheck(corpus, flags, 2);
    EXPECT_TRUE(contains(result.out, "ignored=0 code-objects=1/1")) << result.out;
    EXPECT_TRUE(contains(result.out, "analysis-errors=1")) << result.out;
    EXPECT_TRUE(contains(result.err, "recognized GPU input failed to parse")) << result.err;
  }
  const uint16_t host = rocjitsu::EM_X86_64;
  std::memcpy(image.data() + 18, &host, sizeof(host));
  ASSERT_TRUE(write_binary_file(input, image));
  const auto result = run_waitcheck(corpus, flags, 0);
  EXPECT_TRUE(contains(result.out, "ignored=1 code-objects=1/1")) << result.out;
}

TEST_F(RjWaitcheck, ExhaustiveCountsMalformedHipInputAsAnalysisError) {
  const auto input = temp / "damaged.so";
  const auto clean = temp / "clean.co";
  const auto code_object = fixture::make_gfx_code_object(
      {0xE0501000u, 0x80000008u, 0xBF8C0F70u, 0x7E020300u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto image = make_gnu_host_fat_binary(
      {make_compressed_offload_bundle(make_clang_offload_bundle(code_object), 1, true)});
  rocjitsu::Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, image.data(), sizeof(ehdr));
  rocjitsu::Elf64_Shdr section{};
  std::memcpy(&section, image.data() + ehdr.e_shoff + sizeof(section), sizeof(section));
  ASSERT_TRUE(write_binary_file(clean, code_object));
  const auto flags = shell_quote(clean.string()) + " --exhaustive --target gfx950 --summary-only";
  for (const unsigned size : {0u, 1u}) {
    SCOPED_TRACE(size);
    section.sh_size = size;
    std::memcpy(image.data() + ehdr.e_shoff + sizeof(section), &section, sizeof(section));
    ASSERT_TRUE(write_binary_file(input, image));
    const auto result = run_waitcheck(input, flags, 2).out;
    EXPECT_TRUE(contains(result, "analysis-errors=1")) << result;
    EXPECT_TRUE(contains(result, "ignored=0")) << result;
    EXPECT_TRUE(contains(result, "code-objects=1/1 kernels=1/1")) << result;
  }

  constexpr std::string_view magic = "__CLANG_OFFLOAD_BUNDLE__";
  std::vector<uint8_t> empty_bundle(magic.begin(), magic.end());
  append_value(empty_bundle, uint64_t{0});
  ASSERT_TRUE(write_binary_file(input, make_gnu_host_fat_binary({empty_bundle})));
  const auto result = run_waitcheck(input, flags, 0).out;
  EXPECT_TRUE(contains(result, "ignored=1 code-objects=1/1")) << result;
}

TEST_F(RjWaitcheck, RecursiveSweepReusesItsReportWithoutReplacingCodeObject) {
  const auto corpus = temp / "corpus";
  const auto input = corpus / "missing_wait_gfx942.co";
  const auto report = corpus / "hazards.jsonl";
  std::filesystem::create_directories(corpus);
  const auto image = fixture::make_gfx942_missing_wait_code_object();
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string flags =
      "--exhaustive --target gfx942 --summary-only --no-fail --diagnostics-jsonl ";
  for (int run = 0; run < 2; ++run) {
    const auto scan = run_waitcheck(corpus, flags + shell_quote(report.string()), 0);
    EXPECT_TRUE(contains(scan.out, "files=1 ignored=0 code-objects=1/1 kernels=1/1")) << scan.out;
    const std::string rows = read_text_file(report);
    EXPECT_EQ(std::count(rows.begin(), rows.end(), '\n'), 1) << rows;
  }

  const auto alias = run_waitcheck(corpus, flags + shell_quote(input.string()), 2);
  EXPECT_TRUE(contains(alias.err, "aliases an input")) << alias.err;
  EXPECT_EQ(read_binary_file(input), image);

  std::filesystem::remove(report);
  const auto bundle = corpus / "standalone.hip_fatbin";
  const auto bundle_bytes = make_clang_offload_bundle(image);
  ASSERT_TRUE(write_binary_file(bundle, bundle_bytes));
  std::filesystem::create_hard_link(bundle, report);
  const auto linked = run_waitcheck(corpus, flags + shell_quote(report.string()), 2);
  EXPECT_TRUE(contains(linked.err, "aliases an input")) << linked.err;
  EXPECT_EQ(read_binary_file(bundle), bundle_bytes);
}

TEST_F(RjWaitcheck, DanglingReportSymlinkCannotAliasSecondWriter) {
  const auto input = temp / "missing_wait_gfx950.co";
  const auto diagnostics = temp / "hazards.jsonl";
  const auto parity = temp / "parity.jsonl";
  ASSERT_TRUE(write_binary_file(
      input, fixture::make_gfx_code_object({0xE0501000u, 0x80000008u, 0x7E020300u},
                                           rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950)));
  std::filesystem::create_symlink(parity, diagnostics);
  const auto result = run_waitcheck(
      input,
      "--exhaustive --target gfx950 --no-fail --check-counter-parity --diagnostics-jsonl " +
          shell_quote(diagnostics.string()) + " --counter-parity-jsonl " +
          shell_quote(parity.string()),
      2);
  EXPECT_TRUE(contains(result.err, "aliases an input or another report")) << result.err;
}

TEST_F(RjWaitcheck, ExhaustiveSweepReportsCompletedKernelTotals) {
  const auto corpus = temp / "corpus";
  const auto missing = corpus / "nested" / "missing_wait_gfx1200.co";
  const auto correct = corpus / "correct_wait_gfx1200.co";
  const auto unrelated = corpus / "unrelated.txt";
  std::filesystem::create_directories(missing.parent_path());

  ASSERT_TRUE(write_binary_file(missing, fixture::make_gfx1200_missing_wait_code_object()));
  ASSERT_TRUE(write_binary_file(correct, fixture::make_gfx1200_correct_wait_code_object()));
  {
    std::ofstream out(unrelated);
    out << "not an ELF";
  }

  const auto [stdout_text, stderr_text] =
      run_waitcheck(corpus, "--exhaustive --target gfx1200 --summary-only", 4);
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text,
                       "rj_waitcheck: exhaustive files=3 ignored=1 code-objects=2/2 kernels=2/2 "
                       "instructions=5 memory-events=2 diagnostics=1 analysis-errors=0"))
      << stdout_text;
}

TEST_F(RjWaitcheck, ExhaustiveSweepFailsWhenSelectedObjectCannotBeAnalyzed) {
  const auto corpus = temp / "corpus";
  const auto invalid = corpus / "invalid_inst_gfx1200.co";
  const auto correct = corpus / "correct_wait_gfx1200.co";
  const auto unrelated = corpus / "unrelated.txt";
  std::filesystem::create_directories(corpus);

  ASSERT_TRUE(write_binary_file(invalid, fixture::make_gfx1200_invalid_instruction_code_object()));
  ASSERT_TRUE(write_binary_file(correct, fixture::make_gfx1200_correct_wait_code_object()));
  {
    std::ofstream out(unrelated);
    out << "not an ELF";
  }

  const auto [stdout_text, stderr_text] =
      run_waitcheck(corpus, "--exhaustive --target gfx1200 --summary-only", 2);
  EXPECT_TRUE(contains(stderr_text,
                       "invalid_inst_gfx1200.co: analysis error: waitcheck analysis failed for "
                       "gfx1200[0]: decode failed while building CFG"))
      << stderr_text;
  EXPECT_TRUE(contains(stdout_text,
                       "rj_waitcheck: exhaustive files=3 ignored=1 code-objects=1/2 kernels=1/2 "
                       "instructions=3 memory-events=1 diagnostics=>=0 analysis-errors=1"))
      << stdout_text;
}

TEST_F(RjWaitcheck, RejectsPartialExhaustiveScans) {
  for (const std::string flags : {"--exhaustive", "--exhaustive --target gfx1200 --kernel-entry 0",
                                  "--exhaustive --target gfx1200 --code-object-index 0",
                                  "--exhaustive --target gfx1200 --list-kernels", "-j 17"}) {
    run_waitcheck(temp / "unused.o", flags, 1);
  }
}

TEST_F(RjWaitcheck, SharedParserHandlesHelpJobsAndLiteralPaths) {
  ASSERT_TRUE(
      write_binary_file(temp / "-kernel.hsaco", fixture::make_gfx1200_correct_wait_code_object()));
  const auto help = run_waitcheck("-h", 0).out;
  EXPECT_TRUE(contains(help, "--jobs")) << help;
  EXPECT_TRUE(contains(help, "--wave-size")) << help;
  run_waitcheck("--target=gfx1200 --kernel-entry=0x0 -j=2 -- -kernel.hsaco", 0);
  run_waitcheck("--jobs=17 -- -kernel.hsaco", 1);
}

TEST_F(RjWaitcheck, ExhaustiveScanWithoutMatchingImagesIsIncomplete) {
  const auto input = temp / "other.co";
  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx1200_correct_wait_code_object()));
  const auto result = run_waitcheck(input, "--exhaustive --target gfx950 --no-fail", 2);
  EXPECT_TRUE(contains(result.err, "no matching code objects")) << result.err;
  EXPECT_TRUE(contains(result.out, "analysis-errors=1")) << result.out;
}

TEST_F(RjWaitcheck, EmptyInputDoesNotTruncateReport) {
  const auto report = temp / "hazards.jsonl";
  std::ofstream(report) << "previous report";
  run_waitcheck("--diagnostics-jsonl " + shell_quote(report.string()) + " ''", 1);
  EXPECT_EQ(read_text_file(report), "previous report");
}

#if defined(__linux__)
TEST_F(RjWaitcheck, JsonRejectsPathsAndNamesThatCannotRoundTripAsUtf8) {
  const auto rows = temp / "hazards.jsonl";
  const auto bytes = fixture::make_gfx942_missing_wait_code_object();
  const auto bad_path = temp / "kernel-\xff.co";
  const auto bad_name = temp / "kernel.co";
  ASSERT_TRUE(write_binary_file(bad_path, bytes));
  ASSERT_TRUE(write_binary_file(
      bad_name, fixture::make_gfx_multi_kernel_code_object(
                    {{"\xff", {0xBF810000u}}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX942)));
  for (const auto &input : {bad_path, bad_name}) {
    const auto listing = run_waitcheck(input, "--list-kernels", 2);
    EXPECT_TRUE(listing.out.empty()) << listing.out;
    EXPECT_TRUE(contains(listing.err, "UTF-8")) << listing.err;
    for (const std::string flag : {"--diagnostics-jsonl", "--counter-parity-jsonl"}) {
      const auto scan =
          run_waitcheck(input, "--no-fail " + flag + " " + shell_quote(rows.string()), 2);
      EXPECT_TRUE(contains(scan.err, "UTF-8")) << scan.err;
      EXPECT_TRUE(read_text_file(rows).empty());
    }
  }
  const auto valid = temp / "kernel-\xce\xbc.co";
  ASSERT_TRUE(write_binary_file(valid, bytes));
  run_waitcheck(valid, "--diagnostics-jsonl " + shell_quote(rows.string()), 4);
  const auto prior = read_text_file(rows);
  EXPECT_TRUE(contains(prior, valid.filename().string()));

  const auto alias = temp / "check-\xff";
  std::error_code error;
  std::filesystem::create_symlink(g_waitcheck_tool, alias, error);
  ASSERT_FALSE(error) << error.message();
  const auto result =
      run_command(shell_quote(alias.string()) + " --no-fail --diagnostics-jsonl " +
                      shell_quote(rows.string()) + " " + shell_quote(valid.string()),
                  2);
  EXPECT_TRUE(contains(result.err, "UTF-8")) << result.err;
  EXPECT_EQ(read_text_file(rows), prior);
}

TEST_F(RjWaitcheck, ReportsStandardOutputWriteFailures) {
  const auto input = temp / "clean.co";
  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx1200_correct_wait_code_object()));
  for (const std::string flag : {"--list-kernels", "--summary-only"}) {
    run_waitcheck(input, flag + " > /dev/full", 2);
  }
}
#endif

TEST_F(RjWaitcheck, MixedNativeAndSpirvBundleRetainsNativeKernel) {
  const auto input = temp / "mixed.so";
  const auto code_object = fixture::make_gfx_multi_kernel_code_object(
      {{"native", {0xBF810000u}}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto container = make_gnu_host_fat_binary({make_compressed_offload_bundle(
      make_clang_offload_bundle(code_object, "hip-spirv64-amd-amdhsa--amdgcnspirv"), 1, true)});
  ASSERT_TRUE(write_binary_file(input, container));

  const auto rows = run_waitcheck(input, "--target gfx950 --list-kernels", 0).out;
  EXPECT_TRUE(contains(rows, "\"kernel_name\":\"native\"")) << rows;
  EXPECT_TRUE(contains(rows, "\"target\":\"gfx950\"")) << rows;
}

TEST_F(RjWaitcheck, MixedOpenmpBundleChecksNativeKernelAndValidatesEveryPayload) {
  const auto input = temp / "mixed.bundle";
  const auto native = fixture::make_gfx_multi_kernel_code_object(
      {{"native", {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto bundle = make_clang_offload_bundle(native, "openmp-spirv64-unknown-unknown",
                                          "hipv4-amdgcn-amd-amdhsa--");
  ASSERT_TRUE(write_binary_file(input, bundle));
  const auto scan = run_waitcheck(input, "--target gfx950", 4);
  EXPECT_TRUE(contains(scan.out, "diagnostics=1")) << scan.out;

  bundle.pop_back();
  ASSERT_TRUE(write_binary_file(input, bundle));
  run_waitcheck(input, "--exhaustive --target gfx950 --no-fail", 2);
  ASSERT_TRUE(write_binary_file(
      input, make_clang_offload_bundle(native, "hipv4-amdgcn-amd-amdhsa--gfx950")));
  run_waitcheck(input, "--exhaustive --target gfx950 --no-fail", 2);
}

TEST_F(RjWaitcheck, SymbolLessCodeObjectsRemainUnsupported) {
  const auto input = temp / "symbol-less-gfx1201.hsaco";
  auto load = std::bit_cast<rocjitsu::rdna4::SmemMachineInst>(
      std::array<uint32_t, 2>{0xF4000000u, 0xF8000000u});
  load.sdata = 3;
  load.sbase = 16;
  std::vector<uint32_t> program;
  fixture::append_inst(program, load);
  program.insert(program.end(), {0xD6FC0205u, 0x00201208u, 0xBFB00000u});
  ASSERT_TRUE(write_binary_file(input, fixture::make_gfx_symbol_less_code_object(
                                           program, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201)));

  const auto result = run_waitcheck(input, "--target gfx1201", 2);
  EXPECT_TRUE(contains(result.err, "descriptorless code needs an explicit entry offset"))
      << result.err;
  for (const std::string size : {"32", "64"}) {
    const auto invalid = run_waitcheck(input, "--target gfx1201 --wave-size " + size, 1);
    EXPECT_TRUE(contains(invalid.err, "--wave-size requires --kernel-entry")) << invalid.err;
  }
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: rj_waitcheck_smoke_test <rj_waitcheck>\n";
    return 2;
  }

  g_waitcheck_tool = std::filesystem::absolute(argv[1]);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
