# Changelog for ROCr Runtime

## Unreleased

### Changed

- Added `HSA_ENABLE_SYSTEM_FRAGMENT_ALLOCATOR` (default `1`) to control
  sub-allocation of system memory requests of up to 2 MB from shared fragment
  blocks independently of device memory. Set
  `HSA_ENABLE_SYSTEM_FRAGMENT_ALLOCATOR=0` to give every system memory
  request an allocation of its own while keeping device memory sub-allocated.
- Documented how `ROCR_VISIBLE_DEVICES` now selects and orders GPUs: supported
  index (decimal, hexadecimal, and octal) and UUID token formats, where parsing
  stops on an invalid token, and that an empty value exposes no GPUs (CPU
  agents are still reported).
