#
# Experimental components of the ROCProfiler SDK API.
#

set(ROCPROFILER_EXPERIMENTAL_HEADER_FILES counters.h kernel_replay.h registration.h
                                          synchronize_contexts.h thread_trace.h spm.h
                                          code_object_notify.h)

install(
    FILES ${ROCPROFILER_EXPERIMENTAL_HEADER_FILES}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rocprofiler-sdk/experimental
    COMPONENT development)

add_subdirectory(thread-trace)
