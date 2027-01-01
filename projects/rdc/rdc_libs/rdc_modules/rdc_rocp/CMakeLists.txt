message("&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&")
message("                       Cmake RDC Lib-ROCP                          ")
message("&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&")

set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(INC_DIR "${PROJECT_SOURCE_DIR}/include/rdc_modules/rdc_rocp")

set(RDC_ROCP_LIB_COMPONENT "lib${RDC_ROCP_LIB}")
# The module, which librdc loads into rdcd or into a process that embeds RDC. It does not touch
# the GPUs' compute driver: its helper program (below) runs the profiler.
set(RDC_ROCP_LIB_SRC_LIST
    "${BOOTSTRAP_LIB_SRC_DIR}/RdcLogger.cc"
    "${BOOTSTRAP_LIB_SRC_DIR}/RdcEntityCodec.cc"
    "${SRC_DIR}/RdcTelemetryLib.cc"
    "${SRC_DIR}/RdcRocpHelperClient.cc"
    "${SRC_DIR}/RdcRocpHelperPath.cc"
    "${SRC_DIR}/RdcRocpProtocol.cc"
    "${SRC_DIR}/RdcRocpFields.cc"
)
set(RDC_ROCP_LIB_INC_LIST
    "${PROJECT_SOURCE_DIR}/include/rdc/rdc.h"
    "${RDC_LIB_INC_DIR}/RdcDiagnosticLibInterface.h"
    "${RDC_LIB_INC_DIR}/rdc_common.h"
    "${RDC_LIB_INC_DIR}/RdcLogger.h"
    "${RDC_LIB_INC_DIR}/RdcEntityCodec.h"
    "${SRC_DIR}/../../rdc/src/SmiUtils.cc"
    "${INC_DIR}/RdcRocpFields.h"
    "${INC_DIR}/RdcRocpHelperClient.h"
    "${INC_DIR}/RdcRocpProtocol.h"
)
# The helper, rdc_rocp_helper: the profiler, run by the module while profiling fields are watched.
set(RDC_ROCP_HELPER_SRC_LIST
    "${BOOTSTRAP_LIB_SRC_DIR}/RdcLogger.cc"
    "${SRC_DIR}/rdc_rocp_helper.cc"
    "${SRC_DIR}/RdcRocpBase.cc"
    "${SRC_DIR}/RdcRocpCounterSampler.cc"
    "${SRC_DIR}/RdcRocpProtocol.cc"
    "${SRC_DIR}/RdcRocpFields.cc"
)
set(RDC_ROCP_HELPER "rdc_rocp_helper")

if(BUILD_PROFILER)
    message("Build librdc_rocp.so is enabled, make sure ROCmTools is installed.")

    message("RDC_ROCP_LIB_INC_LIST=${RDC_ROCP_LIB_INC_LIST}")

    find_package(rocprofiler-sdk 1.1.0 HINTS ${ROCM_DIR}/lib/cmake CONFIG REQUIRED)
    find_package(hsa-runtime64 NAMES hsa-runtime64 HINTS ${ROCM_DIR}/lib/cmake CONFIG REQUIRED)
    set(RDC_LIB_MODULES ${RDC_LIB_MODULES} ${RDC_ROCP_LIB} PARENT_SCOPE)
    add_library(${RDC_ROCP_LIB} SHARED ${RDC_ROCP_LIB_SRC_LIST} ${RDC_ROCP_LIB_INC_LIST})
    # librdc_bootstrap, for strncpy_with_null and rdc_status_string: RdcRocpLib binds the module's
    # symbols when it loads it (RTLD_NOW), and a process can hold librdc_bootstrap outside the
    # global scope (the Python binding loads it with ctypes' RTLD_LOCAL).
    target_link_libraries(${RDC_ROCP_LIB} PRIVATE ${BOOTSTRAP_LIB} pthread dl amd_smi)
    # The module exports its API only (rdc_rocp.map): its own copies of SmiUtils, the logger and
    # the entity codec would otherwise come before librdc's in later symbol lookups.
    target_link_options(${RDC_ROCP_LIB} PRIVATE "LINKER:--version-script=${SRC_DIR}/rdc_rocp.map")
    set_property(TARGET ${RDC_ROCP_LIB} APPEND PROPERTY LINK_DEPENDS ${SRC_DIR}/rdc_rocp.map)
    # Where the module finds the helper once installed, from its own directory.
    file(
        RELATIVE_PATH
        RDC_ROCP_HELPER_RELATIVE_PATH
        "${CMAKE_INSTALL_FULL_LIBDIR}/${RDC}"
        "${CMAKE_INSTALL_FULL_LIBEXECDIR}/${RDC}/${RDC_ROCP_HELPER}"
    )
    target_compile_definitions(
        ${RDC_ROCP_LIB}
        PRIVATE RDC_ROCP_HELPER_RELATIVE_PATH="${RDC_ROCP_HELPER_RELATIVE_PATH}"
    )
    target_include_directories(
        ${RDC_ROCP_LIB}
        PRIVATE
            "${PROJECT_SOURCE_DIR}"
            "${PROJECT_SOURCE_DIR}/include"
            "${COMMON_DIR}"
            "${AMD_SMI_INCLUDE_DIR}"
    )

    # let bootstrap find this module at build time
    # at install-time the directory structure is a lot simpler
    set_property(
        TARGET ${BOOTSTRAP_LIB}
        APPEND
        PROPERTY BUILD_RPATH "\$ORIGIN/../rdc_modules/${RDC_ROCP_LIB}"
    )

    # Set the VERSION and SOVERSION values
    set_property(TARGET ${RDC_ROCP_LIB} PROPERTY SOVERSION "${VERSION_MAJOR}")
    set_property(TARGET ${RDC_ROCP_LIB} PROPERTY VERSION "${SO_VERSION_STRING}")

    add_executable(${RDC_ROCP_HELPER} ${RDC_ROCP_HELPER_SRC_LIST})
    target_link_libraries(
        ${RDC_ROCP_HELPER}
        PRIVATE hsa-runtime64::hsa-runtime64 rocprofiler-sdk::rocprofiler-sdk pthread dl
    )
    target_include_directories(
        ${RDC_ROCP_HELPER}
        PRIVATE
            "${PROJECT_SOURCE_DIR}"
            "${PROJECT_SOURCE_DIR}/include"
            "${COMMON_DIR}"
            "${ROCM_DIR}/include"
            "${ROCM_DIR}/include/hsa"
    )
    # Built next to the module, where a module in the build tree looks for it; installed in
    # libexec/rdc, and runs with the libraries in the library directory of the prefix.
    file(
        RELATIVE_PATH
        RDC_ROCP_HELPER_LIBDIR
        "${CMAKE_INSTALL_FULL_LIBEXECDIR}/${RDC}"
        "${CMAKE_INSTALL_FULL_LIBDIR}"
    )
    set_target_properties(
        ${RDC_ROCP_HELPER}
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
            INSTALL_RPATH "\$ORIGIN/${RDC_ROCP_HELPER_LIBDIR}"
            THEROCK_INSTALL_RPATH_ORIGIN "${CMAKE_INSTALL_LIBEXECDIR}/${RDC}"
    )
    install(
        TARGETS ${RDC_ROCP_HELPER}
        RUNTIME DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/${RDC} COMPONENT ${CLIENT_COMPONENT}
    )
endif()
