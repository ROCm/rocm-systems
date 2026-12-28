# Changelog for ROCr Runtime

## Unreleased

### Changed

- Documented how `ROCR_VISIBLE_DEVICES` now selects and orders GPUs: supported
  index (decimal, hexadecimal, and octal) and UUID token formats, where parsing
  stops on an invalid token, and that an empty value exposes no GPUs (CPU
  agents are still reported).
