# Test fixtures

- `sample.hip`: kernels covering what resource_call_tree.py reports: a
  non-inlined heavy helper, recursion, an indirect call, a dynamic alloca,
  MFMA (AGPRs on gfx908), an internal-linkage kernel and template
  instantiations.
- `calls.hip`: the calls LLVM leaves out of the per-function resource
  symbols: direct calls next to an indirect call (only `private_seg_size`
  names them; the register counts take the module maximum), mutual
  recursion (the call that closes the cycle is dropped and the callee's
  register counts are folded in as a number), and calls to functions
  defined in another translation unit (indirect calls to LLVM), one of them
  declared `leaf`, which clang turns into `nocallback`.
- `sample-<arch>.s`, `calls-gfx950.s`: those sources compiled with ROCm
  clang (AMD clang 24.0.0git, ROCm 10.3), cut down to the lines
  resource_call_tree.py reads (which gives the same `tree`/`json` output as
  the full assembly):

  ```bash
  clang++ -x hip --offload-device-only --offload-arch=gfx950 -O3 -S sample.hip -o full.s
  grep -E '^\s*(\.amdgcn_target|\.set |\.amdhsa_kernel |\.end_amdhsa_kernel|\.amdhsa_(next_free_vgpr|accum_offset|uses_dynamic_stack) )' \
    full.s >sample-gfx950.s
  ```

- `calls-gfx950.ll`: the IR of the same module as `calls-gfx950.s` (the
  input of its code generation), cut down to the lines IRModel reads:

  ```bash
  clang++ -x hip --offload-device-only --offload-arch=gfx950 -O3 -S -emit-llvm calls.hip -o full.ll
  grep -E '^(define |declare |attributes #|\}$)|\b(call|invoke|callbr)\b' full.ll >calls-gfx950.ll
  ```

  The tests assert numbers from these files; regenerating them with another
  compiler can change those numbers.
- `structs.hip`: calls that return a named LLVM type (`%struct.S`): mutual
  recursion through two functions that return a struct, a call to a
  declared function that returns one, an indirect call that does, and an
  internal function with inline asm whose callers are not `norecurse`. It
  is compiled with `-fgpu-rdc`, which keeps the functions external and with
  that their `%struct.S` return type (without it, LLVM internalizes them and
  they return a literal `{ float, float, float }`), and without the HIP
  headers, whose functions `-fgpu-rdc` would keep in the module too.
  `structs-gfx950.ll` is its IR and `structs-gfx950.s` the assembly of
  exactly that IR (code generation only), both cut down like the files
  above (the same `grep`s, with the same compiler):

  ```bash
  clang++ -x hip -nogpuinc -nogpulib -fgpu-rdc --offload-device-only --offload-arch=gfx950 \
    -O3 -S -emit-llvm structs.hip -o full.ll
  clang -x ir --target=amdgcn-amd-amdhsa -mcpu=gfx950 -O3 -Xclang -disable-llvm-optzns \
    -S full.ll -o full.s
  ```

- `norecurse.ll`: hand-written IR, one function per reason LLVM can fail to
  infer `norecurse`. Only the lines IRModel reads matter; it need not
  assemble.
- `decl-norecurse.ll`: hand-written IR (HIP cannot put `norecurse` on a
  declaration): a kernel calling a `norecurse` declaration. It is also the
  IR `--ir` reads: -O3 leaves the attributes as they are.
  `decl-norecurse-gfx950.s` is its assembly, cut down like the files above:

  ```bash
  clang -x ir --target=amdgcn-amd-amdhsa -mcpu=gfx950 -O3 -S decl-norecurse.ll -o full.s
  ```

- `quoted.ll`: hand-written IR whose function names the assembler quotes
  (`h-1`, `a b,c`, `q"x\y`, whose `"` and `\` it escapes, and `café`):
  resource symbols such as `".Lh-1.num_vgpr"`, and a kernel descriptor
  written in terms of them (`k-2` calls a declaration). It is also the IR
  `--ir` reads: -O3 keeps its calls. The IR spells `q"x\y` and `café` with
  escapes, as `llvm-dis` prints them (`q\22x\\y`, `caf\C3\A9`), which
  `--ir` decodes to the assembly's names. `quoted-gfx950.s` is its
  assembly, cut down like the files above:

  ```bash
  clang -x ir --target=amdgcn-amd-amdhsa -mcpu=gfx950 -O3 -S quoted.ll -o full.s
  ```

- `linkage.ll`: hand-written IR that assembles: one function per linkage,
  before LLVM's norecurse inference. A test runs
  `opt -passes='cgscc(function-attrs),rpo-function-attrs'` on it and checks
  IRModel's reasons against what LLVM inferred.
