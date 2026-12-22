#
set(ROCPROFILER_LIB_HSA_SOURCES
    abi.cpp
    agent_cache.cpp
    aql_packet.cpp
    async_copy.cpp
    device_signal_pool.cpp
    hsa_barrier.cpp
    hsa.cpp
    memory_allocation.cpp
    pc_sampling.hpp
    profile_serializer.cpp
    queue_controller.cpp
    queue_interposition.cpp
    queue.cpp
    replay_window.cpp
    scratch_memory.cpp
    signal_pool.cpp)

set(ROCPROFILER_LIB_HSA_HEADERS
    agent_cache.hpp
    aql_packet.hpp
    async_copy.hpp
    device_signal_pool.hpp
    memory_allocation.hpp
    defines.hpp
    hsa_barrier.hpp
    hsa.hpp
    pc_sampling.cpp
    profile_serializer.hpp
    queue_controller.hpp
    queue_interposition.hpp
    queue.hpp
    queue_info_session.hpp
    replay_window.hpp
    rocprofiler_packet.hpp
    scratch_memory.hpp
    signal.hpp
    signal_pool.hpp
    utils.hpp)

target_sources(rocprofiler-sdk-object-library PRIVATE ${ROCPROFILER_LIB_HSA_SOURCES}
                                                      ${ROCPROFILER_LIB_HSA_HEADERS})

add_subdirectory(details)
add_subdirectory(queue_hooks)
