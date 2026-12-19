* The last `hipFileDriverClose()` now cleans up the driver's state without
  blocking other hipFile calls. Previously, every other call, including I/O,
  waited while it canceled batch operations, released registered files and
  buffers, and destroyed the fallback path's streams. Files and buffers
  registered, and batches set up, while the cleanup runs are kept.
