* With `ENABLE_ROCSHMEM_GIN=ON`, the `llvm_ir` and `ltoir` targets now wait for the copied rocSHMEM GDA headers. Building either target alone no longer fails on `gda/queue_pair_provider.hpp`.
