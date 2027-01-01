* On gfx1250, the DDA AllGather switches from LL to LL128 at 512 KiB at most, whatever the rank count. `RCCL_DDA_LL_THRESHOLD` still overrides it.
