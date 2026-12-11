# HIP Device Builtins

Rules for guarding AMDGCN built-in functions in HIP device code.

## `__has_builtin` vs `__builtin_amdgcn_is_invocable`

These two predicates answer different questions and are not interchangeable.

| Predicate | Evaluated | Question it answers |
|---|---|---|
| `__has_builtin(X)` | Preprocessor (compile time) | Is builtin X present in clang for the current LLVM target? |
| `__builtin_amdgcn_is_invocable(X)` | Compile time for concrete gfx targets, JIT time for SPIR-V | Can builtin X execute on the actual hardware? |

### Why both exist

For a concrete target like `gfx950`, both predicates agree: a feature-gated
builtin is present if and only if the hardware supports it. The distinction
matters for SPIR-V (`amdgcnspirv`), where the LLVM target is
hardware-independent. On `amdgcnspirv`, `__has_builtin` returns true for
**every** AMDGCN builtin because the concrete GPU is unknown at compile time.
Code guarded only by `__has_builtin` compiles in, and clang rejects the calls.

`__builtin_amdgcn_is_invocable` was introduced to defer the decision: the
compiler emits both paths and the correct one is selected when the target GPU
is known. See [llvm/llvm-project#134016](https://github.com/llvm/llvm-project/pull/134016)
for the design discussion.

### When to use each

- **`__has_builtin`** is correct inside an architecture-specific preprocessor
  guard (`#if defined(__gfx1250__)`). The guard already excludes SPIR-V, so the
  compile-time check is sufficient.

  ```cpp
  #if defined(__gfx1250__)
      // __gfx1250__ is never defined on amdgcnspirv, so __has_builtin is fine.
      if (__has_builtin(__builtin_amdgcn_ds_atomic_async_barrier_arrive_b64)) {
          __builtin_amdgcn_ds_atomic_async_barrier_arrive_b64(ptr);
      }
  #endif
  ```

- **`__builtin_amdgcn_is_invocable`** is required when the code must compile
  for `amdgcnspirv` and the builtin is feature-gated (MFMA, SMFMAC, WMMA,
  async LDS, global atomic fadd, etc.).

  ```cpp
  // Correct: works on concrete targets and on amdgcnspirv.
  if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_mfma_f32_16x16x16f16)) {
      result = __builtin_amdgcn_mfma_f32_16x16x16f16(a, a, result, 0, 0, 0);
  }
  ```

- **Do not** replace `__has_builtin` with `__builtin_amdgcn_is_invocable`
  blindly. Only convert guards that are reachable from an `amdgcnspirv` build
  and that protect feature-gated builtins.

### Single-expression limitation

`__builtin_amdgcn_is_invocable` accepts exactly one builtin per call. Logical
operators inside the call are silently ignored.

```cpp
// Valid: separate calls combined with &&.
if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_global_load_async_to_lds_b128)
    && __builtin_amdgcn_is_invocable(__builtin_amdgcn_global_store_async_from_lds_b128))

// INVALID: silently ignored — the check does nothing.
if (__builtin_amdgcn_is_invocable(
        __builtin_amdgcn_global_load_async_to_lds_b128
        && __builtin_amdgcn_global_store_async_from_lds_b128))
```

## Checklist

- [ ] Feature-gated builtins reachable from `amdgcnspirv` use `__builtin_amdgcn_is_invocable`, not `__has_builtin`
- [ ] `__has_builtin` inside `#if defined(__gfxNNNN__)` is left as-is
- [ ] Each `__builtin_amdgcn_is_invocable` call wraps exactly one builtin
- [ ] A fallback path exists when the builtin is not invocable
