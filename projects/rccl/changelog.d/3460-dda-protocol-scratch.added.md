* `RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE` (default 512 MiB), `RCCL_DDA_FABRIC_LL_BUFFER_SIZE` (default 256 MiB) and
  `RCCL_DDA_FABRIC_LL128_BUFFER_SIZE` (default 1152 MiB): fixed sizes of the per-protocol regions of the gfx1250 DDA
  fabric scratch. CE-scratch shares the Simple region. The defaults cover every DDA tier limit in the gfx1250 arch
  tables: the LL region up to 32 ranks, the Simple and LL128 regions at any rank count. `0` disables a region and every
  DDA tier that stages through it. A message that does not fit its region falls back to the next tier. The sizes must
  match on every rank; when they differ, every rank skips the fabric DDA path.
