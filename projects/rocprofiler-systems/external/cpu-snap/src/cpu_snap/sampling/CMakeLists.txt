# Headers only: the sources have moved to source/lib/services/callstack.
add_library(sampling INTERFACE)
add_library(cpu_snap::sampling ALIAS sampling)
target_link_libraries(sampling INTERFACE cpu_snap::core)
