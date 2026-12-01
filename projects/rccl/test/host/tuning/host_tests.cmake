# ---------------------------------------------------------------------------
# src/tuning/: one binary per test file, each linking only the fakes its unit needs.
# ---------------------------------------------------------------------------
set(_MICRO_TUNING_DEFS
  # graph/tuning.cc keeps the basename, so add_file_unique() renames this one.
  TUNING_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/tuning_tmp.cc"
  TUNING_GENERAL_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/tuning_general.cc"
  # ring_tmp.cc and tree_tmp.cc, not ring.cc and tree.cc: tuning/pipeline_model/ keeps those basenames, so
  # add_file_unique() renames these.
  RING_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/ring_tmp.cc"
  TREE_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/tree_tmp.cc"
  PAT_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/pat.cc"
  COLLNET_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/collnet.cc"
  CE_MODEL_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/ce_model.cc"
  COST_MODEL_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/cost_model.cc"
  PIPELINE_MODEL_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/pipeline_model/pipeline_model.cc"
  PIPELINE_RING_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/pipeline_model/ring.cc"
  PIPELINE_TREE_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/pipeline_model/tree.cc"
  GENK_MODEL_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/genk_model.cc"
  RUBIN_H_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/platforms/rubin.h"
  ALGORITHM_REGISTRY_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/config/algorithm_registry.cc"
  WRAP_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/rccl_wrap.cc"
  SYM_MODEL_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/sym_model.cc"
  # gin_tmp.cc, not gin.cc: src/CMakeLists.txt lists plugin/gin.cc first, so hipify renames this one.
  SYM_MODEL_GIN_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/sym_model/gin_tmp.cc"
  SYM_MODEL_LSA_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/sym_model/lsa.cc"
  SYM_MODEL_LSA_BASE_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/sym_model/lsa_base.cc"
  SYM_MODEL_LSA_A2A_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/tuning/sym_model/lsa_a2a.cc")

# cost-model, tree, pat and collnet tests link the real tuning_general.cc for ncclTuningExpandId et al.
set_source_files_properties(${RCCL_HOST_HIPIFY_DIR}/src/tuning/tuning_general.cc PROPERTIES
  GENERATED TRUE
  COMPILE_OPTIONS "-include;fakes/nccl_fakes.h;-include;fakes/param_redirect.h")

# One src/tuning/ test file per binary; see rccl_add_unit_micro_binary().
macro(rccl_add_tuning_micro_binary _name _test)
  rccl_add_unit_micro_binary(${_name} tuning/${_test} ${ARGN}
    OBJECT_PREFIX rccl-tuning-obj
    COMMON_INCLUDES
      ${RCCL_HOST_HIPIFY_DIR}/src/device  # sym_kernels.cc includes "tdm/tdmCopy.h" (SymModel)
    COMMON_DEFS ${_MICRO_TUNING_DEFS}
    CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/../test_categories_micro_tuning.yaml")
endmacro()

rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuning tuning-test.cc
  SOURCES
    fakes/collectives_fakes.cc
    fakes/env_fakes.cc
    fakes/group_fakes.cc
    fakes/nccl_fakes.cc
    fakes/profiler_fakes.cc
    fakes/sym_kernels_fakes.cc)  # ncclSymkMask, ncclSymkAlltoAllLLForced

rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningCostModel cost-model-test.cc
  SOURCES
    fakes/collectives_fakes.cc  # ncclAlgoStr, ncclProtoStr
    fakes/env_fakes.cc
    fakes/nccl_fakes.cc
    ${RCCL_HOST_HIPIFY_DIR}/src/tuning/tuning_general.cc)

# tuning_general.cc sizes blocks through the real rcclOptThreadBlockSize, so this binary links rccl_wrap.cc through
# tuning/rccl_wrap_wrapper.cc with the fakes wrap-test.cc links it against. Production always builds the LL128 arm.
set_source_files_properties(tuning/rccl_wrap_wrapper.cc PROPERTIES COMPILE_DEFINITIONS ENABLE_LL128)
rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningGeneral tuning-general-test.cc
  SOURCES
    tuning/rccl_wrap_wrapper.cc
    fakes/ce_fakes.cc
    fakes/collectives_fakes.cc
    fakes/comm_fakes.cc
    fakes/dda_fakes.cc
    fakes/dev_runtime_micro_fakes.cc
    fakes/env_fakes.cc
    fakes/hip_fakes.cc
    fakes/nccl_fakes.cc
    fakes/rccl_arch_thresholds_fakes.cc
    fakes/strongstream_stubs.cc
    fakes/sym_kernels_fakes.cc
    fakes/transport_stubs.cc
    fakes/tuning_fakes.cc
    fakes/wrap_fakes.cc
    ${RCCL_HOST_HIPIFY_DIR}/src/dev_runtime.cc
    ${RCCL_HOST_HIPIFY_DIR}/src/misc/archinfo.cc)

rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningTree tree-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    fakes/rccl_wrap_fakes.cc  # rcclDdaLL128Threshold, linked by ncclTuningGetTime
    ${RCCL_HOST_HIPIFY_DIR}/src/misc/archinfo.cc
    ${RCCL_HOST_HIPIFY_DIR}/src/tuning/tuning_general.cc)

rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningPat pat-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    fakes/rccl_wrap_fakes.cc  # rcclDdaLL128Threshold, linked by ncclTuningGetTime
    ${RCCL_HOST_HIPIFY_DIR}/src/misc/archinfo.cc
    ${RCCL_HOST_HIPIFY_DIR}/src/tuning/tuning_general.cc)

rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningCollnet collnet-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    fakes/rccl_wrap_fakes.cc  # rcclDdaLL128Threshold, linked by ncclTuningGetTime
    fakes/topo_stubs.cc
    ${RCCL_HOST_HIPIFY_DIR}/src/misc/archinfo.cc
    ${RCCL_HOST_HIPIFY_DIR}/src/tuning/tuning_general.cc)

rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningCeModel ce-model-test.cc
  SOURCES
    fakes/hip_fakes.cc
    fakes/nccl_fakes.cc
    fakes/nccl_stubs.cc)  # ncclCudaDriverVersionCache

foreach(_unit IN ITEMS Model Ring Tree)
  string(TOLOWER "${_unit}" _stem)
  rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningPipeline${_unit} pipeline-${_stem}-test.cc
    SOURCES
      fakes/nccl_fakes.cc
      ${RCCL_HOST_HIPIFY_DIR}/src/tuning/tuning_general.cc)
endforeach()

rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningGenkModel genk-model-test.cc
  SOURCES
    fakes/nccl_fakes.cc
    fakes/sym_kernels_index_fakes.cc)

rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningRubin rubin-test.cc
  SOURCES fakes/nccl_fakes.cc)

# sym_kernels_host.cc only exists when sym kernels are generated.
if(_MICRO_BUILD_SYM_KERNELS)
  rccl_add_tuning_micro_binary(rccl-UnitTestsMicroTuningSymModel sym-model-test.cc
    SOURCES
      tuning/sym_kernels_wrapper.cc
      fakes/nccl_fakes.cc
      fakes/env_fakes.cc
      fakes/devcomm_fakes.cc
      fakes/gin_fakes.cc                   # ncclGetRailedGinType, read by sym_kernels.cc
      fakes/nccl_device_core_fakes.cc      # ncclTeamRail, read by the GIN cost model
      ${RCCL_HOST_HIPIFY_DIR}/src/misc/archinfo.cc
    EXTRA_DEFS
      ${_MICRO_AMDSMI_DEF}
      GENERATE_SYM_KERNELS
      SYM_KERNELS_HOST_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/gensrc/symmetric/sym_kernels_host.cc"
      SYM_KERNELS_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/sym_kernels.cc")
endif()
