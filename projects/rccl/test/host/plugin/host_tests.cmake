# ---------------------------------------------------------------------------
# src/plugin/: one binary per test file, each linking only the fakes its unit needs.
# ---------------------------------------------------------------------------
# Real sibling units a test file reaches.
set(_MICRO_PLUGIN_PROFILER_ADAPTERS
  ${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v1.cc
  ${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v2.cc
  ${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v3.cc
  ${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v4.cc
  ${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v5.cc
  ${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v6.cc
  ${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v7.cc
  ${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v8.cc)
set_source_files_properties(${_MICRO_PLUGIN_PROFILER_ADAPTERS} PROPERTIES GENERATED TRUE)
set(_MICRO_PLUGIN_DEFS
  CSV_TUNER_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/tuner/csv_tuner.cc"
  ENV_V1_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/env/env_v1.cc"
  ENV_V2_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/env/env_v2.cc"
  # plugin/gin.cc is the first gin.cc in SRC_FILES, so hipify keeps the name.
  GIN_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/gin.cc"
  GIN_V13_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/gin/gin_v13.cc"
  GIN_V14_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/gin/gin_v14.cc"
  GIN_V15_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/gin/gin_v15.cc"
  NET_V6_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/net/net_v6.cc"
  NET_V7_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/net/net_v7.cc"
  NET_V8_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/net/net_v8.cc"
  NET_V9_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/net/net_v9.cc"
  NET_V10_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/net/net_v10.cc"
  NET_V11_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/net/net_v11.cc"
  NET_V12_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/net/net_v12.cc"
  PLUGIN_NET_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/net.cc"
  PLUGIN_OPEN_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/plugin_open.cc"
  PROFILER_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler.cc"
  PROFILER_V1_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v1.cc"
  PROFILER_V2_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v2.cc"
  PROFILER_V3_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v3.cc"
  PROFILER_V4_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v4.cc"
  PROFILER_V5_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v5.cc"
  PROFILER_V6_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v6.cc"
  PROFILER_V7_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v7.cc"
  PROFILER_V8_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/profiler/profiler_v8.cc"
  TUNER_V5_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/tuner/tuner_v5.cc"
  TUNER_V6_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/tuner/tuner_v6.cc"
  TUNER_V7_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/tuner/tuner_v7.cc"
  # src/CMakeLists.txt lists plugin/rma.cc before rma/rma.cc, so it keeps its own name.
  RMA_PLUGIN_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/rma.cc"
  RMA_V13_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/rma/rma_v13.cc"
  RMA_V14_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/rma/rma_v14.cc"
  RMA_V15_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/rma/rma_v15.cc"
  RMA_V16_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/rma/rma_v16.cc"
  RMA_V17_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/plugin/rma/rma_v17.cc")

# One src/plugin/ test file per binary; see rccl_add_unit_micro_binary().
macro(rccl_add_plugin_micro_binary _name _test)
  rccl_add_unit_micro_binary(${_name} plugin/${_test} ${ARGN}
    OBJECT_PREFIX rccl-plugin-obj
    COMMON_DEFS ${_MICRO_PLUGIN_DEFS})
endmacro()

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginGinPluginInit gin-plugin-init-test.cc
  SOURCES
    fakes/bootstrap_stubs.cc            # bootstrapAllGather, for the Anvil SDMA pod vote
    fakes/env_fakes.cc
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginGinV13 gin/gin-v13-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

# Also covers gin_v15.cc, the loader v14 was bumped from.
rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginGinV14 gin/gin-v14-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginNet plugin-net-test.cc
  PROCESS_ISOLATED
  SOURCES
    fakes/env_fakes.cc
    fakes/hip_fakes.cc                   # hipGetDeviceCount, for the runner's GPU-pool probe
    fakes/nccl_fakes.cc
    fakes/plugin_stubs.cc
    fakes/transport_stubs.cc
  EXTRA_DEFS
    RCCL_TRANSPORT_STUBS_OMIT_ncclGpuGdrSupport)  # net.cc defines it

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginOpen plugin-open-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

# The test file defines the logging, env, plugin-open and dlsym seams itself.
rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfiler profiler-test.cc
  SOURCES
    fakes/utils_fakes.cc
    ${_MICRO_PLUGIN_PROFILER_ADAPTERS})

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginRmaPluginInit rma-plugin-init-test.cc
  SOURCES
    fakes/env_fakes.cc
    fakes/nccl_fakes.cc
    fakes/transport_stubs.cc)            # rcclUseAinic, for the internal backend choice

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginEnvV1 env/env-v1-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginEnvV2 env/env-v2-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginNetV6 net/net-v6-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginNetV7 net/net-v7-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginNetV8 net/net-v8-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginNetV9 net/net-v9-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginNetV10 net/net-v10-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginNetV11 net/net-v11-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginNetV12 net/net-v12-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfilerV1 profiler/profiler-v1-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    plugin/profiler/fake_lib_dlsym.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfilerV2 profiler/profiler-v2-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    plugin/profiler/fake_lib_dlsym.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfilerV3 profiler/profiler-v3-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    plugin/profiler/fake_lib_dlsym.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfilerV4 profiler/profiler-v4-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    plugin/profiler/fake_lib_dlsym.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfilerV5 profiler/profiler-v5-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    plugin/profiler/fake_lib_dlsym.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfilerV6 profiler/profiler-v6-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    plugin/profiler/fake_lib_dlsym.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfilerV7 profiler/profiler-v7-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    plugin/profiler/fake_lib_dlsym.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginProfilerV8 profiler/profiler-v8-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    plugin/profiler/fake_lib_dlsym.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginRmaV13 rma/rma-v13-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginRmaV14 rma/rma-v14-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginRmaV15 rma/rma-v15-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

# Also covers rma_v17.cc, the loader v16 was bumped from.
rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginRmaV16 rma/rma-v16-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

# The CSV tuner test checks the embedded configs against the tuner/ CSVs. It
# gets its reference copy compiled in, captured at configure time, so it does
# not read tuner/ at run time: coco deletes the source tree before tests run.
set(_TUNER_CSV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../tuner")
set(_TUNER_CSV_REFERENCE "${CMAKE_CURRENT_BINARY_DIR}/plugin/tuner_csv_reference.cc")
file(GLOB _tuner_csv_files CONFIGURE_DEPENDS "${_TUNER_CSV_DIR}/rccl_tuner*.csv")
list(SORT _tuner_csv_files)
set(_tuner_csv_body "")
set(_tuner_csv_map "")
set(_tuner_csv_index 0)
foreach(_csv IN LISTS _tuner_csv_files)
  get_filename_component(_csv_name "${_csv}" NAME)
  file(READ "${_csv}" _csv_hex HEX)
  string(LENGTH "${_csv_hex}" _csv_hexlen)
  math(EXPR _csv_size "${_csv_hexlen} / 2")
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _csv_bytes "${_csv_hex}")
  string(APPEND _tuner_csv_body
    "static const unsigned char kTunerCsv${_tuner_csv_index}[] = {${_csv_bytes}0x00};\n")
  string(APPEND _tuner_csv_map
    "  m.emplace(\"${_csv_name}\", std::string(reinterpret_cast<const char*>(kTunerCsv${_tuner_csv_index}), ${_csv_size}));\n")
  math(EXPR _tuner_csv_index "${_tuner_csv_index} + 1")
endforeach()
# Re-run configure when a CSV's contents change, not only when files are added.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_tuner_csv_files})
set(_tuner_csv_src
"// Generated by test/host/plugin/host_tests.cmake from tuner/rccl_tuner*.csv.
// Do not edit: the byte arrays are rebuilt whenever a CSV changes.
#include <map>
#include <string>

${_tuner_csv_body}
std::map<std::string, std::string> tunerCsvReferenceFiles() {
  std::map<std::string, std::string> m;
${_tuner_csv_map}  return m;
}
")
set(_tuner_csv_old "")
if(EXISTS "${_TUNER_CSV_REFERENCE}")
  file(READ "${_TUNER_CSV_REFERENCE}" _tuner_csv_old)
endif()
if(NOT _tuner_csv_old STREQUAL _tuner_csv_src)
  file(WRITE "${_TUNER_CSV_REFERENCE}" "${_tuner_csv_src}")
endif()

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginTunerCsvTuner tuner/csv-tuner-test.cc
  SOURCES
    fakes/env_fakes.cc
    fakes/nccl_fakes.cc
    ${_TUNER_CSV_REFERENCE})

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginTunerV5 tuner/tuner-v5-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginTunerV6 tuner/tuner-v6-test.cc
  SOURCES
    fakes/nccl_fakes.cc)

rccl_add_plugin_micro_binary(rccl-UnitTestsMicroPluginTunerV7 tuner/tuner-v7-test.cc
  SOURCES
    fakes/nccl_fakes.cc)
