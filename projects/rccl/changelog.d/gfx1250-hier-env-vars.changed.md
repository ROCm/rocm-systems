* `NCCL_SYM_HIER_CTAS` and `NCCL_SYM_HIER_CHUNK_BYTES` replace `NCCL_SYM_AG_HIER_CTAS` and `NCCL_SYM_AG_HIER_CHUNK_BYTES`.
* The renamed variables apply to every hierarchical LSA kernel: `AllGather_HierLsaST`, `AllGather_HierLsaTmaST`, `ReduceScatter_HierLsaLDST`, `AllReduce_Hier2LsaLDST` and `AllReduce_Hier3LsaLDST`.
* `NCCL_SYM_HIER_CTAS` (default `0`, each kernel's size schedule) sets the block count for every size, clamped to `MAXCHANNELS`. The TDM AllGather never exceeds 48. The communicator sizes the kernels' flags and slots for it when it is created.
* `NCCL_SYM_HIER_CHUNK_BYTES` (default `0`, each kernel's default) caps the AllGather's pushed chunk, clamped to 1 GiB. For a ReduceScatter or AllReduce block it sets the bytes sent to each other package per round, capped at what the slots hold.
* All ranks must set the same values. On a partitioned communicator, initialization fails with `ncclInvalidUsage` when they do not.
