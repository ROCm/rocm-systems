// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/consan/analysis/analyze.h"
#include "rocjitsu/code/consan/analysis/execution_trace.h"
#include "util/diagnostic.h"

#include <charconv>
#include <fstream>
#include <iostream>

namespace {

constexpr int kExitSuccess = 0;
constexpr int kExitPolicyFailure = 1;
constexpr int kExitInputError = 2;
constexpr int kExitOutputFailure = 3;

} // namespace

int main(int argc, char **argv) {
  using namespace rocjitsu::consan;
  AnalysisOptions options;
  bool fail_on_findings = false;
  bool require_complete = false;
  if (argc < 2) {
    std::cerr
        << "Usage: rj_consan_analyze CAPTURE [--examples 0.." << kMaxFindingExamples
        << "] [--suppress-uniform-store-collisions] [--fail-on-findings] [--require-complete]\n"
        << "  --examples LIMIT: retain at most LIMIT finding examples per check per execution\n"
        << "  (default " << options.examples << ", maximum " << kMaxFindingExamples
        << "; 0 hides finding examples).\n"
        << "  Counts, coverage and integrity diagnostics are unchanged by this limit.\n"
        << "  --suppress-uniform-store-collisions: suppress proved uniform store "
           "self-collisions.\n"
        << "  Successful report output exits 0 by default, including findings or coverage gaps.\n"
        << "  --fail-on-findings: exit 1 for observed LDS race/collision findings.\n"
        << "  --require-complete: exit 1 for incomplete provided-entry LDS coverage or trace "
           "transport.\n"
        << "  These policies preserve the JSON report and combine with logical OR.\n";
    return kExitInputError;
  }
  for (int index = 2; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--examples" && index + 1 < argc) {
      const std::string_view number(argv[++index]);
      const std::from_chars_result parsed =
          std::from_chars(number.data(), number.data() + number.size(), options.examples);
      if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() ||
          options.examples > kMaxFindingExamples) {
        return kExitInputError;
      }
    } else if (option == "--suppress-uniform-store-collisions") {
      options.suppress_uniform_store_collisions = true;
    } else if (option == "--fail-on-findings") {
      fail_on_findings = true;
    } else if (option == "--require-complete") {
      require_complete = true;
    } else {
      return kExitInputError;
    }
  }
  std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
  if (!file || file.tellg() < 0 ||
      static_cast<uint64_t>(file.tellg()) > CaptureLimits{}.file_bytes) {
    std::cerr << "capture input error: missing, unseekable or oversized input\n";
    return kExitInputError;
  }
  std::vector<uint8_t> bytes(static_cast<size_t>(file.tellg()));
  file.seekg(0);
  file.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
  if (!file || file.peek() != std::char_traits<char>::eof()) {
    std::cerr << "capture input error: incomplete or changing input\n";
    return kExitInputError;
  }
  util::StringDiagnostic diagnostic;
  rocjitsu::FailureOr<Capture> capture = decode_capture(bytes, diagnostic.emitter());
  if (capture.failed()) {
    std::cerr << "capture input error: " << diagnostic.message() << '\n';
    return kExitInputError;
  }
  if (selected_scope(capture.value().header.image) == ScopeKind::ExecutionTrace) {
    const rocjitsu::FailureOr<ExecutionTraceResult> trace =
        analyze_execution_trace_capture(capture.value(), diagnostic.emitter());
    if (trace.failed()) {
      std::cerr << "analysis input error: " << diagnostic.message() << '\n';
      return kExitInputError;
    }
    std::cout << render_execution_trace(trace.value());
    std::cout.flush();
    if (!std::cout) {
      return kExitOutputFailure;
    }
    return require_complete && !trace.value().transport_complete ? kExitPolicyFailure
                                                                 : kExitSuccess;
  }
  const rocjitsu::FailureOr<LdsRaceResult> result =
      analyze_capture(capture.value(), options, diagnostic.emitter());
  if (result.failed()) {
    std::cerr << "analysis input error: " << diagnostic.message() << '\n';
    return kExitInputError;
  }
  std::cout << render_analysis(result.value());
  std::cout.flush();
  if (!std::cout) {
    return kExitOutputFailure;
  }
  const bool policy_failed = (fail_on_findings && has_findings(result.value())) ||
                             (require_complete && !result.value().provided_entry_coverage_complete);
  return policy_failed ? kExitPolicyFailure : kExitSuccess;
}
