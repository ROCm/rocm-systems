* Fixed a memory access fault in `ncclFindWindow` on GPUs with 64-lane wavefronts, such as gfx942 and gfx950, when
  the calling cooperative group uses only lanes 32 to 63.
