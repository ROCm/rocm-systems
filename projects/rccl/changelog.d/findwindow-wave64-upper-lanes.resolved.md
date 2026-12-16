* Fixed a memory access fault in `ncclFindWindow` on GPUs with 64-lane wavefronts, such as gfx942 and gfx950, when
  it is called from a cooperative group narrower than a wavefront that uses any of lanes 32 to 63.
