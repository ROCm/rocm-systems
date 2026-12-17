#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
# Modification Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
import platform
import sys
import shutil

################################################################################
# The first command line argument is the path to the directory to generate and
# populate.

gensrc = sys.argv[1]

# The second argument, when present, is CMake's GPU_TARGETS list. It selects the
# arch-specific algos below; absent (e.g. a bare run of this script) nothing
# arch-specific is emitted.
gpu_targets = sys.argv[2] if len(sys.argv) > 2 else ""

if os.path.exists(gensrc):
  for name in os.listdir(gensrc):
    path = os.path.join(gensrc, name)
    if os.path.isfile(path):
      os.remove(path)
    elif os.path.isdir(path):
      shutil.rmtree(path)
else:
  os.mkdir(gensrc)

# On Windows, GIN device code is excluded; do not generate or build any GIN kernels.
exclude_gin = platform.system() == "Windows"

def paste(sep, *args):
  return sep.join(args)

indents = 0
def emitln(f, lines):
  global indents
  for ln in ((lines,) if isinstance(lines, str) else lines):
    f.write('  '*indents + ln + '\n')

def indent(s):
  endl = '\n' if s.endswith('\n') else ''
  return '\n'.join('  '+l for l in s.splitlines()) + endl

class Rec(object):
  def __init__(me, **kw):
    me.__dict__.update(kw)
  def __eq__(x, y):
    return x.__dict__ == y.__dict__
  def __hash__(me):
    h = 0
    for k in me.__dict__:
      h += hash((k, me.__dict__[k]))
    return h

################################################################################
# Edit this region for introducing new algos etc

reductions = ["AllReduce","ReduceScatter"]
all_reds = ["sum", "avg"]
all_tys = ["f32","f16","bf16","f8e4m3","f8e5m2"]
gin_algos = ["RailA2A_LsaLD", "RailA2A_LsaLDMC", "RailRing_LsaST", "RailRing_LsaSTMC"]
alltoall_gin_algos = ["LL"]

def is_gin_kernel(k):
  return k.algo in gin_algos or (k.coll == "AlltoAll" and k.algo in alltoall_gin_algos)

nvls_algos_by_coll = {
  "AllReduce": ["AGxLLMC_R","RSxLDMC_AGxSTMC"],
  "ReduceScatter": ["LDMC","RailA2A_LsaLDMC"]
}
ldmc_algos = ["RSxLDMC_AGxSTMC", "LDMC", "RailA2A_LsaLDMC"]

coll_to_lower = {
  "AllGather": "all_gather",
  "AllReduce": "all_reduce",
  "AlltoAll": "alltoall",
  "ReduceScatter": "reduce_scatter"
}

red_to_ncclDevRedOp = {
  "sum": "ncclDevSum",
  "avg": "ncclDevSumPostDiv"
}
red_to_Func = {
  "sum": "FuncSum",
  "avg": "FuncSumPostDiv"
}

ty_to_ncclDataType = {
  "f32": "ncclFloat32",
  "f16": "ncclFloat16",
  "bf16": "ncclBfloat16",
  "f8e4m3": "ncclFloat8e4m3",
  "f8e5m2": "ncclFloat8e5m2"
}
ty_to_cxxtype = {
  "f32": "float",
  "f16": "half",
  "bf16": "hip_bfloat16",
  "f8e4m3": "rccl_float8",
  "f8e5m2": "rccl_bfloat8"
}

# The Tma* algos stage their tiles through a DMA engine rather than per-lane vector
# loads (see NCCL_SYMK_ASYNC_TILE in src/device/symmetric/symk.cuh). On ROCm
# that engine is the gfx1250 Tensor Data Mover, so on any other target these kernels
# would compile down to a duplicate of their vector counterpart -- emit them only
# when a capable arch is in GPU_TARGETS.
have_tdm = "gfx1250" in gpu_targets

def enumerate_kernels():
  ag_algos = ["LL","ST","RailRing_LsaST","HierLsaST"] + \
             (["TmaST", "HierLsaTmaST"] if have_tdm else [])
  # AllGather_TmaSTMC and the other *MC algos need multimem, which ROCm has no
  # equivalent for, so they stay out regardless of the target.
  ar_algos = ["AGxLL_R","RSxLD_AGxST","HierLsaLDST"] + (["RSxTmaLD_AGxTmaST"] if have_tdm else [])
  rs_algos = ["LL","LD","RailA2A_LsaLD","HierLsaLDST"] + (["TmaLD"] if have_tdm else [])
  for algo in ag_algos:
    yield Rec(coll="AllGather", algo=algo)
  for algo in ["LL"]:
    yield Rec(coll="AlltoAll", algo=algo)
  for red in all_reds:
    for ty in all_tys:
      for algo in ar_algos:
        # AllReduce implements sum only; skip avg (matches upstream).
        if red == "avg":
          continue
        if algo == "HierLsaLDST" and ty not in ("f32", "bf16"):
          continue
        yield Rec(coll="AllReduce", algo=algo, red=red, ty=ty)
      for algo in rs_algos:
        # HierLsaLDST stores its cross-package partials as T, so sum only, for the types with fp32's range.
        if algo == "HierLsaLDST" and (red == "avg" or ty not in ("f32", "bf16")):
          continue
        yield Rec(coll="ReduceScatter", algo=algo, red=red, ty=ty)

def required_cuda(k):
  cudart, arch, specific_sms  = 0, 600, None
  is_nvls = k.algo in nvls_algos_by_coll.get(k.coll, [])
  if is_nvls:
    cudart = max(cudart, 12010)
    arch = 900
  if k.coll in reductions:
    if k.ty == "bf16":
      cudart = max(cudart, 11000)
    if k.ty.startswith("f8"):
      cudart = max(cudart, 11080)
      arch = 900
      if k.algo in ldmc_algos:
        cudart = 12070
        arch = None
        specific_sms = ["100a", "101a", "107", "100f", "101f", "120a", "121a"]
  return (cudart, arch, specific_sms)

################################################################################

def alltoall_gin_fbase(k):
  if k.coll == "AlltoAll" and k.algo == "LL": return "alltoall_LL"
  return None

def kernel_fbase(k):
  fbase = alltoall_gin_fbase(k)
  if fbase is not None: return fbase
  return coll_to_lower[k.coll] + ("_gin" if is_gin_kernel(k) else "")

def kernel_fname(k):
  fbase = alltoall_gin_fbase(k)
  if fbase is not None: return fbase + '.cu'
  parts = [coll_to_lower[k.coll]]
  if is_gin_kernel(k): parts += ['gin']
  if k.coll in reductions:
    if k.algo in ldmc_algos and k.ty.startswith('f8'):
      parts += [k.red, k.ty, k.algo]
    else:
      parts += [k.red, k.ty]
  return paste('_', *parts) + '.cpp'

# Sibling .cpp holding the instrumented (_profile) instantiations, kept separate so
# the build compiles the default and profile variants concurrently. RCCL emits
# .cpp (hipified) where upstream emits .cu.
def profile_fname(fname):
  assert fname.endswith('.cpp')
  return fname[:-len('.cpp')] + '_profile.cpp'

def kernel_gencode(k):
  if k.coll in reductions and k.algo in ldmc_algos and k.ty.startswith('f8'):
    return "$(NVCC_GENCODE_LDMC_FP8)"
  else:
    return "$(NVCC_GENCODE)"

def kernel_cname(k):
  if k.coll in reductions:
    return paste("_", "ncclSymkDevKernel", k.coll, k.algo, k.red, k.ty)
  else:
    return paste("_", "ncclSymkDevKernel", k.coll, k.algo)

def kernel_conds(k):
  cudart, arch, specific_sms = required_cuda(k)
  if cudart == 0 and arch == 0: return (None, None)

  cudart_cond = "CUDART_VERSION >= %d"%cudart
  if not specific_sms:
    arch_cond = "__CUDA_ARCH__ >= %d"%arch
  else:
    arch_cond = " || ".join(["0"] + ["NCCL_CUDA_ARCH_%sSPECIFIC==%d"%("FAMILY_" if sm[-1] == "f" else "", 10*int(sm.replace('a', '').replace('f', ''))) for sm in specific_sms])
  return cudart_cond, arch_cond

# Each kernel has two __global__ entrypoints: {cname} -> ncclSymkRun_{id}<false,...>
# (no profiler code) and {cname}_profile -> Start + ncclSymkRun_{id}<true,...> + Stop.
# The host selects the _profile variant only when profiling is active.
def kernel_cname_profile(k):
  return kernel_cname(k) + "_profile"

def instantiate(k, profile):
  form_red_ty = (
    "__global__ {bounds}void {cname}(ncclSymkDevWorkArgs4K NCCL_GRID_CONSTANT const args4K) {{\n"
    "{start}"
    "  ncclSymkRun_{id}<{prof}, {red}, {ty}>(&args4K.args);\n"
    "{stop}"
    "}}"
  )
  form = (
    "__global__ {bounds}void {cname}(ncclSymkDevWorkArgs4K NCCL_GRID_CONSTANT const args4K) {{\n"
    "{start}"
    "  ncclSymkRun_{id}<{prof}>(&args4K.args);\n"
    "{stop}"
    "}}"
  )

  id = k.coll+'_'+k.algo
  cname = kernel_cname_profile(k) if profile else kernel_cname(k)
  prof = 'true' if profile else 'false'
  start = '  ncclSymkProfilerStart(&args4K.args);\n' if profile else ''
  stop  = '  ncclSymkProfilerStop(&args4K.args);\n' if profile else ''
  bounds = ''
  if k.algo == "HierLsaLDST":
    bounds = '__launch_bounds__(ncclSymkHierArMaxThreads) ' if k.coll == "AllReduce" else \
             '__launch_bounds__(ncclSymkMaxThreads) '
  if k.coll in reductions:
    inst = form_red_ty.format(cname=cname, id=id, prof=prof, red=red_to_Func[k.red], ty=ty_to_cxxtype[k.ty],
                              start=start, stop=stop, bounds=bounds)
  else:
    inst = form.format(cname=cname, id=id, prof=prof, start=start, stop=stop, bounds=bounds)
  return inst

def prototype(k):
  form = "__global__ void {cname}(ncclSymkDevWorkArgs4K const);"
  return "\n".join(form.format(cname=cname) for cname in (kernel_cname(k), kernel_cname_profile(k)))

# [RCCL] AllGather_TmaST's small-shard instance (one TDM wait per tile, no tier rounding) and its _profile sibling.
# It stays out of ncclSymkKernelList: the scheduler swaps it in for the default kernel on small shards, so kernel ids,
# masks and the tuning tables are unchanged.
def is_ag_tma(k):
  return k.coll == "AllGather" and k.algo == "TmaST"

def ag_tma_small_shard_cname(k, profile):
  return kernel_cname(k) + "_OneWait_TierFloor" + ("_profile" if profile else "")

def instantiate_ag_tma_small_shard(k, profile):
  form = (
    "__global__ void {cname}(ncclSymkDevWorkArgs4K NCCL_GRID_CONSTANT const args4K) {{\n"
    "{start}"
    "  ncclSymkRun_AllGather_TmaST<{prof}, true>(&args4K.args);\n"
    "{stop}"
    "}}"
  )
  start = '  ncclSymkProfilerStart(&args4K.args);\n' if profile else ''
  stop  = '  ncclSymkProfilerStop(&args4K.args);\n' if profile else ''
  return form.format(cname=ag_tma_small_shard_cname(k, profile), prof='true' if profile else 'false',
                     start=start, stop=stop)

################################################################################

def partition(vals, keyfn):
  ans = {}
  for x in vals:
    k = keyfn(x)
    if k not in ans:
      ans[k] = []
    ans[k].append(x)
  return ans

# When exclude_gin (Windows), do not generate or reference any GIN kernels.
# The opt-in AlltoAll_LL kernel (symmetric/alltoall_LL.cuh) is written in inline PTX with
# no ROCm port yet, so it is not built; ncclSymkGetKernelIndex() returns -1 for it.
kernels_to_build = [k for k in enumerate_kernels() if not (exclude_gin and is_gin_kernel(k)) and k.coll != "AlltoAll"]
kernels_by_file = partition(kernels_to_build, lambda k: (kernel_fname(k), kernel_fbase(k)))

# Add dependency only files (e.g. allreduce.cpp)
for coll in set(k.coll for k in kernels_to_build):
  fbase = coll_to_lower[coll]
  fname = fbase + '.cpp'
  if (fname, fbase) not in kernels_by_file:
    kernels_by_file[fname, fbase] = []

files_to_print = ""
# Generate each kernel instantiation file, plus a sibling _profile.cpp with the
# instrumented variants so both compile concurrently.
for (fname, fbase), ks in kernels_by_file.items():
  files_to_print += fname + ";"
  # kernel_fbase() already carries the _gin suffix, so GIN instantiation TUs pick up
  # the *_gin.h header holding the RailA2A/RailRing defs.
  coll_include = '#include "symmetric/{fbase}.h"'.format(fbase=fbase)
  with open(os.path.join(gensrc, fname), "w") as f:
    print("-- Generating %s" % os.path.join(gensrc, fname))
    emitln(f, '#include "sym_kernels.h"')
    emitln(f, '#include "symmetric/kernel.h"')
    emitln(f, coll_include)
    for k in ks:
      emitln(f, instantiate(k, profile=False))
      if is_ag_tma(k):
        emitln(f, instantiate_ag_tma_small_shard(k, profile=False))
  if ks:
    pfname = profile_fname(fname)
    files_to_print += pfname + ";"
    with open(os.path.join(gensrc, pfname), "w") as f:
      print("-- Generating %s" % os.path.join(gensrc, pfname))
      emitln(f, '#include "sym_kernels.h"')
      emitln(f, '#include "symmetric/kernel.h"')
      emitln(f, coll_include)
      for k in ks:
        emitln(f, instantiate(k, profile=True))
        if is_ag_tma(k):
          emitln(f, instantiate_ag_tma_small_shard(k, profile=True))

# Generate <gensrc>/sym_kernels_host.cc
with open(os.path.join(gensrc, "sym_kernels_host.cc"), "w") as f:
  print("-- Generating %s" % os.path.join(gensrc, "symmetric_kernels.cc"))
  emitln(f, '#include "sym_kernels.h"')
  emitln(f, '#include "device.h"')
  emitln(f, '')

  kernel_list = kernels_to_build
  for k in kernel_list:
    emitln(f, prototype(k))
  emitln(f, '')

  emitln(f, 'extern int const ncclSymkKernelCount = %d;' % len(kernel_list))
  emitln(f, 'void* ncclSymkKernelList[] = {')
  for k in kernel_list:
    emitln(f, '(void*){cname},'.format(cname=kernel_cname(k)))
  emitln(f, 'nullptr};')
  emitln(f, '')

  # Parallel list of instrumented variants, indexed identically to
  # ncclSymkKernelList (ncclSymkGetKernelIndex / requirements / smem are shared).
  emitln(f, 'void* ncclSymkKernelListProfile[] = {')
  for k in kernel_list:
    emitln(f, '(void*){cname},'.format(cname=kernel_cname_profile(k)))
  emitln(f, 'nullptr};')
  emitln(f, '')

  # [RCCL] AllGather_TmaST's small-shard instance; nullptr when gfx1250 is not a target.
  ag_tma = [k for k in kernel_list if is_ag_tma(k)]
  for profile, name in ((False, "ncclSymkAgTmaSmallShardKernel"), (True, "ncclSymkAgTmaSmallShardKernelProfile")):
    if ag_tma:
      cname = ag_tma_small_shard_cname(ag_tma[0], profile)
      emitln(f, "__global__ void %s(ncclSymkDevWorkArgs4K const);" % cname)
      emitln(f, "void* %s = (void*)%s;" % (name, cname))
    else:
      emitln(f, "void* %s = nullptr;" % name)
  emitln(f, '')

  emitln(f, 'int ncclSymkKernelRequirements[] = {')
  for index,k in enumerate(kernel_list):
    cudart, _, _ = required_cuda(k)
    sym = kernel_cname(k)
    emitln(f, '  %7d, /*%4d %s*/' % (cudart or 0, index, sym));
  emitln(f, '};')
  emitln(f, '')

  emitln(f, 'int ncclSymkKernelMaxDynamicSmem[%d];' % len(kernel_list))
  emitln(f, 'int ncclSymkKernelMaxThreads[%d];' % len(kernel_list))
  emitln(f, '')

  emitln(f, 'int ncclSymkGetKernelIndex(ncclSymkKernelId id, int red, ncclDataType_t ty) {')
  indents += 1
  emitln(f, 'switch (id) {')
  emitln(f, 'default: return -1;')
  for (coll, algo), coll_algo_ks in partition(kernel_list, lambda k: (k.coll, k.algo)).items():
    emitln(f, 'case ncclSymkKernelId_'+coll+'_'+algo+':')
    indents += 1
    if len(coll_algo_ks) == 1:
      emitln(f, 'return %d;' % kernel_list.index(coll_algo_ks[0]))
    else:
      emitln(f, 'switch ((ncclDevRedOp_t)red) {')
      emitln(f, 'default: return -1;')
      for red, coll_algo_red_ks in partition(coll_algo_ks, lambda k: k.red).items():
        emitln(f, 'case '+red_to_ncclDevRedOp[red]+':')
        indents += 1
        emitln(f, 'switch (ty) {')
        emitln(f, 'default: return -1;')
        for k in coll_algo_red_ks:
          emitln(f, 'case %s: return %d;' % (ty_to_ncclDataType[k.ty], kernel_list.index(k)))
        emitln(f, '}')
        indents -= 1
      emitln(f, '}')
    indents -= 1
  emitln(f, '}')
  indents -= 1
  emitln(f, '}')
