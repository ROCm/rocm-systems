---
name: rocshmem-format
description: Format or check rocSHMEM C/C++/HIP code with clang-format (project .clang-format, clang-format >= 22).
disable-model-invocation: true
---

# rocSHMEM formatting

Run from the project root (`projects/rocshmem`). Style is `.clang-format` (Google base, 100 columns); files in `.clang-format-ignore` (dlmalloc, vendor NIC headers, SDMA opcode/packet tables, build output) are never touched. Needs clang-format >= 22; a different major version can format differently.

## Getting clang-format 22

Check with `clang-format-22 --version || clang-format --version`. It is not installed by default, ROCm does not ship it, and distro packages are usually older (Ubuntu 24.04 ships 18). If it is missing or older than 22, do not install anything yourself; tell the user and suggest one of:

```bash
pip install --user 'clang-format==22.*'      # no root; provides clang-format and git-clang-format
# Debian/Ubuntu, from apt.llvm.org (provides clang-format-22 and git-clang-format-22):
wget https://apt.llvm.org/llvm.sh && sudo bash llvm.sh 22 && sudo apt install clang-format-22
```

CI pins the version in `.pre-commit-config.yaml` (`mirrors-clang-format`); install the same major version.

## Default: format only what you changed

Whole-tree formatting of an unformatted branch creates huge diffs and conflicts with `develop`. Prefer line-scoped formatting:

```bash
git clang-format --style file -f --diff   # preview, unstaged changes (-f includes unstaged files)
git clang-format --style file -f          # apply to unstaged changes
git clang-format --style file             # apply to staged changes only
```

`git clang-format` formats only changed lines. Use `--binary clang-format-22` if the default `clang-format` is older than 22.

## Specific files or directories

`scripts/run-clang-format.sh` (default paths: `examples include src tests`; extensions `.cc .cpp .hpp .h .hip`):

```bash
scripts/run-clang-format.sh --list [path ...]   # list files that would change, change nothing
scripts/run-clang-format.sh --diff [path ...]   # show the diff, change nothing
scripts/run-clang-format.sh [path ...]          # format in place
```

Always run `--list` or `--diff` first. Never run the in-place form with no path unless the user asks for a whole-tree format; on an unformatted tree it rewrites most files.

## Notes

- Hand-aligned blocks (inline asm operand lists, register tables): wrap in `// clang-format off` / `// clang-format on` instead of reformatting them.
- `SortIncludes: Never`: include order is significant in HIP code and is left alone.
- Generated headers `include/rocshmem/rocshmem_{RMA,AMO,SIG_OP,COLL,P2P_SYNC,RMA_X}.hpp` come from `utils/header_files_gen/`; format the generator output rather than hand-editing, or the formatting is lost on regeneration.
- After formatting, review `git diff --stat` and make sure only intended files changed. Do not mix mechanical formatting with functional changes in one commit.
