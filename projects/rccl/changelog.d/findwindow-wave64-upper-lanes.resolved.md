* Fixed a memory access fault in `ncclFindWindow` on GPUs with 64-lane wavefronts, such as gfx942 and gfx950, when
  it is called from an `ncclCoopTile` narrower than a wavefront in lanes 32 to 63.
