* Fixed a hang in the RMA proxy after 2^32 non-persistent operations on one of its per-peer queues. The pending queue was treated as empty when its 32-bit producer index wrapped.
