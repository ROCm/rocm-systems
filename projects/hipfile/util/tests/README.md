# util script tests

Unit tests for the changelog scripts in `util`: `assemble-changelog.py`,
which folds the fragments in `changelog.d` into `CHANGELOG.md`, and
`hipfile-release.py`, which takes hipFile from one release to the next. They
are hermetic: each test builds the files it needs in a temporary directory,
and the tests that read history make their own git repository there, so they
need only `git` and pytest, not ROCm, a GPU, or a clone of rocm-systems with
full history.

## Running

From the repository root:

```
pip install pytest
cd projects/hipfile/util/tests
python3 -m pytest
```

## Layout

| File | Covers |
|------|--------|
| `conftest.py` | Loads the two scripts, whose names have hyphens, as the `assemble` and `release` fixtures. |
| `test_assemble_changelog.py` | `assemble-changelog.py`: fragment names and contents, merging into the newest release, merge order from git history, the header version check, `--check`, `--check-entries`, and `--verify`. |
| `test_hipfile_release.py` | `hipfile-release.py`: the `ready` and `start` steps, including sorting the release by what the release branch has, the version checks, and the pull request description. |
