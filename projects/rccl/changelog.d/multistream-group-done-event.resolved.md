* Fixed missing ordering between a collective and a following group that uses several other streams on the same
  communicator.
* Fixed collectives failing with a stream-capture isolation error when a collective on another stream of the same
  communicator came first and that stream was being captured into a graph.
