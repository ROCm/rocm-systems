#include <hip_test_common.hh>
#include <hip_test_process.hh>

#include <cstdlib>
#include <string>

static void checkPhaseMode(const char* hints, const char* directDispatch, const char* expected) {
  const char* configured = std::getenv("HIP_TEST_PAL_LLM_PHASE");
  const std::string gate = configured ? configured : "";
  if (!gate.empty() && gate != "required") {
    FAIL("Invalid HIP_TEST_PAL_LLM_PHASE: " << gate);
  }
  hip::SpawnProc child("hipExtLlmSetPhase_Exe", true, true);
  child.setEnv("AMD_DIRECT_DISPATCH", directDispatch);
  if (hints) {
    child.setEnv("HIP_LLM_PHASE_ENABLE", hints);
  } else {
    child.clearEnv("HIP_LLM_PHASE_ENABLE");
  }
  const int status = child.run(expected);
  const auto output = child.getOutput();
  INFO(output);
  if (gate.empty() && status == 77 && output.find("hipExtLlmSetPhase not exported") != std::string::npos) {
    HIP_SKIP_TEST("The loaded HIP runtime does not export the Windows PAL phase extension.");
  }
  REQUIRE(status == 0);
}

HIP_TEST_CASE(Unit_hipExtLlmSetPhase_Windows) {
  SECTION("Disabled by default") { checkPhaseMode(nullptr, "0", "unsupported"); }
  SECTION("Disabled explicitly") { checkPhaseMode("0", "0", "unsupported"); }
  SECTION("Enabled on worker queues") { checkPhaseMode("1", "0", "supported"); }
  SECTION("Direct dispatch") { checkPhaseMode("1", "1", "unsupported"); }
}
