* Fixed a segmentation fault when a communicator with `NCCL_GRAPH_STREAM_ORDERING=0` captured a collective
  into a graph that already held other work. That path made the graph origin wait on the serial event with a
  capture-time `hipStreamWaitEvent(hipEventWaitExternal)`, which ROCm mishandles once the stream's capture
  frontier is not empty: the process crashed, the capture ended with "unjoined work", or a later wait failed
  as out of memory. The wait is now built as a graph node, like the event record beside it.
