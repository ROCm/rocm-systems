* `RCCL_DDA_FABRIC_BUFFER_SIZE`: the fabric DDA scratch is sized per region, so the variable is no longer read. To
  turn the gfx1250 fabric DDA path off, set `RCCL_DDA_ENABLE=0`, or set all three `RCCL_DDA_FABRIC_*_BUFFER_SIZE`
  variables to `0`.
