* The single-node DDA IPC tier (8 ranks, one process per GPU) now runs on gfx1200 and gfx1201 with a gfx120x
  threshold table tuned on 8x gfx1201 over PCIe: `ncclAllReduce` to 16 MiB, `ncclAlltoAll` to 32 MiB,
  `ncclAllGather` and `ncclReduceScatter` to 1 MiB, and `ncclBroadcast` to 8 KiB. On 8x gfx1201 it is 1.1x to 6x faster
  than with `RCCL_DDA_ENABLE=0` up to those caps.
* From 32 KiB, gfx120x `ncclAllReduce` runs a two-shot kernel that only stores to peers, through a 32 MiB fine-grained
  buffer per rank, because concurrent peer loads over PCIe are several times slower than peer stores below a few MiB.
  `RCCL_DDA_AR_IPC_PUSH_MIN_BYTES` (0 turns it off and skips the buffer), `RCCL_DDA_AR_IPC_PUSH_BLOCK_BYTES` and
  `RCCL_DDA_AR_IPC_PUSH_MAX_BLOCKS` override the table.
