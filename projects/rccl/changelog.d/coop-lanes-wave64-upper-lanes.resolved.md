* Fixed `ncclCoopLanes::thread_rank()` and `ncclCoopBcast` with an `ncclCoopLanes` group giving wrong results for
  lanes 32 to 63 on GPUs with 64-lane wavefronts, such as gfx942 and gfx950.
