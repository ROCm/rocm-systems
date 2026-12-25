# Changelog for ROCr Runtime

## Unreleased

### Changed

- System memory requests of up to 2 MB are no longer sub-allocated from shared
  fragment blocks by default. Each gets an allocation of its own, as with
  `HSA_DISABLE_FRAGMENT_ALLOCATOR=1`. Set `HSA_ENABLE_SYSTEM_FRAGMENT_ALLOCATOR=1`
  to sub-allocate them. Device memory is still sub-allocated.
- Documented how `ROCR_VISIBLE_DEVICES` now selects and orders GPUs: supported
  index (decimal, hexadecimal, and octal) and UUID token formats, where parsing
  stops on an invalid token, and that an empty value exposes no GPUs (CPU
  agents are still reported).
