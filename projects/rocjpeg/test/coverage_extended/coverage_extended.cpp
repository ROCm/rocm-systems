// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// coverage_extended: targeted tests for librocjpeg code that ctest and the
// Jenkins jpeg_samples runs do not reach. Usage: rocjpeg_coverage_extended
// --images DIR [--images DIR ...] [section ...]     (no section = all)
#include "coverage_extended.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <va/va.h>

int g_checks = 0, g_fail = 0;
static std::vector<Bytes> g_images;
const std::vector<Bytes> &Images() { return g_images; }

// The HIP profile runtime inside the instrumented library reads device counters
// at exit and can abort there. Device counters are not part of host coverage;
// this definition takes precedence over the library's.
extern "C" int __llvm_profile_hip_collect_device_data(void) { return 0; }

// CHECK_VAAPI (rocjpeg_commons.h) names vaErrorStr directly. The library
// resolves it through its loader, so the test supplies a stand-in instead of
// linking libva.
extern "C" const char *vaErrorStr(VAStatus) { return "coverage_extended stub"; }

static void LoadImages(const std::string &dir) {
  std::vector<std::string> paths;
  for (auto &e : std::filesystem::recursive_directory_iterator(dir)) {
    std::string ext = e.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (e.is_regular_file() && (ext == ".jpg" || ext == ".jpeg"))
      paths.push_back(e.path().string());
  }
  std::sort(paths.begin(), paths.end());
  for (auto &p : paths) {
    std::ifstream f(p, std::ios::binary);
    g_images.emplace_back(std::istreambuf_iterator<char>(f),
                          std::istreambuf_iterator<char>());
  }
}

struct Section {
  const char *name;
  void (*run)();
};
void Section_commons();
void Section_kernel_wrappers();
void Section_memory_pool();
void Section_vaapi_decoder();
void Section_loader();
void Section_parser();
void Section_decoder();
void Section_batch_groups();
static const Section kSections[] = {
    {"commons", Section_commons},
    {"kernel_wrappers", Section_kernel_wrappers},
    {"memory_pool", Section_memory_pool},
    {"vaapi_decoder", Section_vaapi_decoder},
    {"loader", Section_loader},
    {"parser", Section_parser},
    {"decoder", Section_decoder},
    {"batch_groups", Section_batch_groups},
};

static int RunSection(const Section &s) {
  alarm(900); // a hung section is killed and reported as failed
  s.run();
  std::printf("  %s: %d checks, %d failed\n", s.name, g_checks, g_fail);
  return g_fail ? 1 : 0;
}

int main(int argc, char **argv) {
  std::vector<std::string> image_dirs;
  std::vector<std::string> names;
  std::string only;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    bool has_value = i + 1 < argc;
    if (a == "--run-section" && has_value)
      only = argv[++i];
    else if (a == "--images" && has_value)
      image_dirs.push_back(argv[++i]);
    else if (a == "--list") {
      for (auto &s : kSections)
        std::puts(s.name);
      return 0;
    } else if (a[0] == '-') {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    } else
      names.push_back(a);
  }
  for (auto &n : names) {
    bool known = false;
    for (auto &s : kSections)
      known |= n == s.name;
    if (!known) {
      std::fprintf(stderr, "unknown section %s (see --list)\n", n.c_str());
      return 2;
    }
  }
  for (auto &dir : image_dirs)
    if (!std::filesystem::is_directory(dir)) {
      std::fprintf(stderr, "no image directory %s\n", dir.c_str());
      return 2;
    }
  if (!only.empty())
    for (auto &dir : image_dirs)
      LoadImages(dir);
  if (!only.empty()) {
    for (auto &s : kSections)
      if (only == s.name)
        return RunSection(s);
    return 2;
  }

  int bad = 0, ran = 0;
  for (auto &s : kSections) {
    bool want = names.empty();
    for (auto &n : names)
      want |= n == s.name;
    if (!want)
      continue;
    ran++;
    std::fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) { // exec, not just fork: HIP and the profile runtime need a
                    // fresh process
      std::vector<char *> args(argv, argv + 1);
      for (int i = 1; i < argc; i++)
        if (argv[i][0] == '-') {
          args.push_back(argv[i]);
          if (i + 1 < argc)
            args.push_back(argv[++i]);
        }
      args.push_back(const_cast<char *>("--run-section"));
      args.push_back(const_cast<char *>(s.name));
      args.push_back(nullptr);
      execv("/proc/self/exe", args.data());
      _exit(127);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    bool ok = pid > 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0;
    std::string why = ok ? ""
                      : WIFSIGNALED(st)
                          ? " (signal " + std::to_string(WTERMSIG(st)) + ")"
                          : " (exit " + std::to_string(WEXITSTATUS(st)) + ")";
    std::printf("%s section %s%s\n", ok ? "PASS" : "FAIL", s.name, why.c_str());
    bad += !ok;
  }
  std::printf("%s: %d sections run, %d failed\n", bad ? "FAILED" : "PASSED",
              ran, bad);
  return bad ? 1 : 0;
}
