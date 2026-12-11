* `NCCL_P2P_MAX_PEERS` below the communicator size now also keeps the per-peer channel count as the minimum channel count of each send/recv, instead of splitting that minimum across all ranks.
