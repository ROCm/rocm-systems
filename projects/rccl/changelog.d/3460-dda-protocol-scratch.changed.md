* The gfx1250 DDA fabric scratch is one allocation split into separate Simple, LL and LL128 regions, sized by the
  `RCCL_DDA_FABRIC_*_BUFFER_SIZE` variables instead of from the tuning thresholds and rank count. With the defaults
  each fabric communicator allocates 1920 MiB of scratch per GPU; lowering the variables reduces it, and the tiers that
  no longer fit fall back.
* With `NCCL_CTA_POLICY=2` (`NCCL_CTA_POLICY_ZERO`) on gfx1250 fabric communicators, unregistered `ncclAllGather`
  and `ncclAlltoAll` stay on CE-scratch only while the whole received message fits
  `RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE` (512 MiB by default). The scratch used to be the larger of about 546 MiB and
  `nRanks x 64 MiB`, so the larger messages up to that size, which stayed on the Copy Engine, now run a kernel.
  Register the buffers (the registered-window CE path does not use the scratch) or raise
  `RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE` to keep them on the Copy Engine.
* gfx1250 CE-scratch `ncclAllGather`, `ncclAlltoAll`, `ncclGather` and `ncclScatter` sync all ranks once more after
  copying the result out of the DDA scratch, so the scratch is free when the call returns.
* gfx1250 DDA fabric LL `ncclReduceScatter` sizes its per-rank slot from the LL region, as the other LL tiers do,
  instead of a fixed 1 MiB slot. The fixed per-call caps of the ReduceScatter LL (1 MiB per rank) and AlltoAll LL
  (32 MiB) tiers are removed, so the arch-table thresholds and the region alone bound them.
* On gfx1250 (SPX and DPX), DDA fabric LL128 `ncclAllReduce` runs to 128 MiB instead of 256 MiB, and Ring takes
  larger messages. The old shared scratch only fit 256 MiB on 32 or more ranks, so smaller communicators already
  switched to Ring at 256 MiB; with the fixed LL128 region the 256 MiB cap would apply at every rank count. From 32
  DPX ranks and 64 SPX ranks, messages from 128 MiB to 256 MiB now run Ring instead of DDA LL128.
