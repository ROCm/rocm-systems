# SPDX-License-Identifier: MIT
# Each capture test owns one output directory in the test build tree.
file(REMOVE_RECURSE "${OUT}")
get_filename_component(sdk_dir "${PRELOAD}" DIRECTORY)
set(env "ROCP_TOOL_LIBRARIES=${TOOL}" "MARKER_TRACE_OUTPUT=${OUT}"
        "LD_PRELOAD=$ENV{LD_PRELOAD}:${PRELOAD}" "LD_LIBRARY_PATH=${sdk_dir}:$ENV{LD_LIBRARY_PATH}")
set(config "{}")
set(args)
set(exports --csv "${OUT}/markers.csv" --perfetto "${OUT}/trace.pftrace")
if(MODE STREQUAL "capture")
    set(args 4 512 8)
elseif(MODE STREQUAL "multibuffer")
    # Exercise real swaps on every enabled SE without the cost of writing millions of CSV rows.
    set(config "{\"buffer_mb\": 1}")
    list(APPEND env "MARKER_TRACE_NUM_BUFFERS=32")
    # Leave time between dispatches for the SDK poller to service the small buffers.
    set(args 64 512 8 2000)
    set(exports)
elseif(MODE STREQUAL "demo")
    set(config "{\"shader_engine_mask\": 1}")
    list(APPEND exports --tracks both --resolution-ns 1000)
elseif(MODE STREQUAL "spm")
    set(config "{\"shader_engine_mask\": 1, \"spm\": {\"counters\": [\"SQ_WAVES\", \"SQ_BUSY_CYCLES\"]}}")
endif()
file(WRITE "${OUT}.json" "${config}\n")
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env --unset=MARKER_TRACE_SE_MASK --unset=MARKER_TRACE_BUFFER_MB
        --unset=MARKER_TRACE_NUM_BUFFERS --unset=MARKER_TRACE_DEBUG
        ${env} "MARKER_TRACE_CONFIG=${OUT}.json" "${APP}" ${args}
    RESULT_VARIABLE status OUTPUT_VARIABLE workload ERROR_VARIABLE diagnostics)
if(NOT status STREQUAL "0" OR diagnostics MATCHES "marker-trace:")
    message(FATAL_ERROR "Capture failed (${status})\n${workload}${diagnostics}")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${DECODER_DIR}:$ENV{LD_LIBRARY_PATH}"
        "${DECODE}" "${OUT}" ${exports}
    RESULT_VARIABLE status OUTPUT_VARIABLE report ERROR_VARIABLE diagnostics)
message("${report}${diagnostics}")
if(NOT status STREQUAL "0" OR diagnostics MATCHES "lost trace data" OR
   NOT report MATCHES "timing: 0 markers without clock data")
    message(FATAL_ERROR "Incomplete decode (${status})")
endif()
# The multibuffer workload deliberately idles the GPU between dispatches. Its sampled
# clock conversion can put boundary markers just outside the 1 us diagnostic tolerance.
# Check dispatch alignment with the unpaced workloads and exact counts across swaps below.
if(NOT MODE STREQUAL "multibuffer" AND NOT report MATCHES ", 0 outside every kernel dispatch")
    message(FATAL_ERROR "Markers outside kernel dispatches")
endif()
if(MODE STREQUAL "capture" OR MODE STREQUAL "multibuffer")
    if(NOT workload MATCHES "expected_waves=([1-9][0-9]*) expected_markers=([1-9][0-9]*) expected_data=([1-9][0-9]*)")
        message(FATAL_ERROR "Missing expected counts in ${workload}")
    endif()
    set(expected "total: ${CMAKE_MATCH_2} markers, ${CMAKE_MATCH_1} waves, ${CMAKE_MATCH_3} payload words, 0 incomplete, 0 unknown, 0 invalid")
    if(NOT report MATCHES "${expected}")
        message(FATAL_ERROR "Expected ${expected}")
    endif()
    if(MODE STREQUAL "multibuffer")
        file(READ "${OUT}/manifest.json" manifest)
        string(JSON streams LENGTH "${manifest}" streams)
        math(EXPR last "${streams} - 1")
        set(swapped FALSE)
        foreach(i RANGE 0 ${last})
            string(JSON chunks GET "${manifest}" streams ${i} chunks)
            string(JSON bytes GET "${manifest}" streams ${i} bytes)
            # More than one 1 MiB GPU buffer, allowing for the small leading gfx9 header.
            if(chunks GREATER 1 AND bytes GREATER 1048640)
                set(swapped TRUE)
            endif()
        endforeach()
        if(NOT swapped)
            message(FATAL_ERROR "The workload did not exercise buffer swaps")
        endif()
    else()
        file(STRINGS "${OUT}/markers.csv" sample REGEX ",value,0000000[1-7]$" LIMIT_COUNT 1)
        if(NOT sample)
            message(FATAL_ERROR "Missing named marker payload in CSV")
        endif()
    endif()
elseif(NOT workload MATCHES "PASSED:" OR NOT report MATCHES "total: [1-9][0-9]* markers")
    message(FATAL_ERROR "The demo did not produce its verified kernel results and markers")
endif()
if(MODE STREQUAL "spm" AND NOT report MATCHES "agent [0-9]+: [1-9][0-9]* SPM samples, 2 counters")
    message(FATAL_ERROR "Missing SPM counters")
endif()
