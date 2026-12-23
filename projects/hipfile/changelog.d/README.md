# Changelog fragments

Each file in this directory is a changelog fragment: an entry waiting to be
folded into [`../CHANGELOG.md`](../CHANGELOG.md). Pull requests add fragments
rather than editing `CHANGELOG.md`, because many pull requests editing the
same file conflict with each other.

Most people only need one of the next two sections: the first if you're
adding an entry, and the second if you merge the changelog's pull requests or
make releases. The rest of this file has the details.

## For developers

If your pull request needs a changelog entry
([AGENTS.md](../AGENTS.md#changelog) says which do):

1. Add a file to this directory named `<name>.<section>.md`, such as
   `12345-op-error-string.fixed.md`. `<name>` can be anything unique, such as
   the PR number or JIRA ID and a few words. `<section>` is `added`,
   `changed`, `fixed`, `removed`, or `known` (for Known issues).
2. In it, write the entry as it should appear in `CHANGELOG.md`: a bullet
   that starts with `* `, written for users:

   ```markdown
   * `hipFileGetOpErrorString()` no longer has undefined behavior when given a
     status that isn't one of the `hipFileOpError_t` values. It returns
     "Unknown hipFile error" for any such status.
   ```

3. Don't add the entry to `CHANGELOG.md`. A bot moves it there after your
   pull request merges.
4. Check your fragments, from `projects/hipfile`:

   ```bash
   python3 util/assemble-changelog.py --check
   python3 util/assemble-changelog.py --check-entries "$(git merge-base HEAD develop)"
   ```

To fix an entry that's already in `CHANGELOG.md`, edit it there. Changes to
the Python bindings still go in
[`../python/CHANGELOG.md`](../python/CHANGELOG.md).
[Adding an entry](#adding-an-entry) has the full rules.

## For maintainers

- **Merge the fold pull request promptly.** A bot folds the fragments into
  `CHANGELOG.md` on one rolling pull request. After a push to `develop` that
  changes a fragment or `CHANGELOG.md`, wait for the bot to update it before
  you merge it ([Folding the fragments](#folding-the-fragments)).
- **About a week before the snap,** run `hipFile release: mark ready` with
  the ROCm version, and merge its pull request right away. Keep merging the
  fold pull request until the snap, since the release branch gets
  `CHANGELOG.md` exactly as `develop` has it then.
- **Soon after the snap,** run `hipFile release: start the next version`
  with the release branch and the next version. Its pull request sets the
  new version everywhere and moves the entries merged after the snap to it.
  Its description also lists entries to check by hand: move any of them that
  landed after the snap, then merge it. If the release wasn't marked ready
  before the snap, give this workflow the ROCm version too.
- **While a release pull request is open,** the fold doesn't run. If
  `develop`'s changelog or fragments change before you merge it, run its
  workflow again to update it.
- **Never change a release branch.** Nothing is cherry-picked onto it, so
  its changelog is complete only if `develop`'s was complete at the snap.

[Releases](#releases) has the details, and
[Running a release workflow](#running-a-release-workflow) says how to start
one.

## Adding an entry

### File name

Name the file `<name>.<section>.md`, for example
`11919-stats-bandwidth.fixed.md`. The `<name>` part must be unique; the PR
number or JIRA ID followed by a few words works well. It doesn't set the
order of the entries.

`<section>` is one of:

| Suffix | Section in `CHANGELOG.md` |
|---|---|
| `added` | Added |
| `changed` | Changed |
| `fixed` | Fixed |
| `removed` | Removed |
| `known` | Known issues |

Use only these suffixes, in lowercase, and put the file directly in this
directory. A pull request with entries in more than one section adds one file
for each section.

### Content

Write the entry as it should appear in `CHANGELOG.md`: a bullet that starts
with `* `, written for users, like the entries already there. A bullet can
span more than one line, and a file can hold more than one bullet. A fragment
can't change the structure of `CHANGELOG.md`, though, so it can't contain a
heading, and a code block in it has to be closed and indented under the
bullet, every line of it.

### Checking

The `hipFile changelog fragments check` workflow runs on pull requests that
change a fragment, `CHANGELOG.md`, or `include/hipfile.h`. To run the same
checks yourself, run these from `projects/hipfile`, with your changes in the
working tree:

```bash
python3 util/assemble-changelog.py --check
python3 util/assemble-changelog.py --check-entries "$(git merge-base HEAD develop)"
```

`--check` fails if a fragment's name or content breaks the rules above, or if
the fragments can't be folded into `CHANGELOG.md`.

`--check-entries` fails if your changes add entries to the newest release in
`CHANGELOG.md` directly. It compares how many entries that release has before
and after your changes, not which ones, so a change that removes one entry and
adds another passes; that's left to review. The workflow runs it only on pull
requests into `develop`, other than the ones that the fold and release
workflows open.

Give `--check-entries` the commit your branch started from, as above, not
`develop` itself. If `develop` has started the next version since your branch
started, it has moved entries out of the release that's newest on your
branch, so compared with `develop`, your branch seems to add them. The
workflow compares with the pull request's base, so it isn't affected.

### Editing `CHANGELOG.md` directly

Editing `CHANGELOG.md` is still fine for anything but adding entries to its
newest release: fixing or rewording an entry that's already there, moving one
to another section, removing one, or adding one to a release that has
shipped. The release workflows make the release changes (see
[Releases](#releases)).

## Folding the fragments

Whenever a push to `develop` changes a fragment or `CHANGELOG.md`, and each
night, the `hipFile changelog fragments` workflow runs
[`util/assemble-changelog.py`](../util/assemble-changelog.py) on `develop`.
The script appends each fragment to its section of the newest release in
`CHANGELOG.md`, in the order the fragments were merged, and deletes the
fragment files. The workflow puts the result on one pull request, from the
`bot/hipfile-changelog-fragments` branch, and updates that pull request on
every run until it's merged. Until then, the fragments stay in this
directory.

A fold pull request that's behind `develop` can merge without a conflict and
still be wrong: it can add the entry of a fragment that `develop` has since
deleted, such as by a revert, or put entries in a release after `develop` has
started the next version. So after a push to `develop` that changes a
fragment or `CHANGELOG.md`, wait for the workflow to update the pull request
before you merge it.

When the pull request is merged, the workflow checks that every entry the
merge added came from a fragment that was still on `develop`. If one didn't,
it fails and names the entries; remove them from `CHANGELOG.md` by hand. The
check runs on the push to `develop` that the merge makes, so its failure
shows up on that workflow run, not on the pull request, and GitHub notifies
only the person who merged it.

To fold by hand, or to run
[`util/hipfile-release.py`](../util/hipfile-release.py), use a clone with full
history, since the scripts read the order the fragments were merged in from
it.

## Releases

ROCm makes its release branches at a snap, whose date can move by about a
week. A release branch gets whatever is on `develop` at the snap, so the
release's changelog has to be finished before then, and the next version can
only start after it. Two workflows, run by hand, take hipFile from one
release to the next with
[`util/hipfile-release.py`](../util/hipfile-release.py).
[Running a release workflow](#running-a-release-workflow) says how to start
them.

### Before the snap: mark the release ready

About a week before the announced snap, run `hipFile release: mark ready`
with the ROCm version, such as `10.4.0`. Its pull request renames the newest
release from `## (Unreleased) hipFile 0.8.0` to
`## hipFile 0.8.0 for ROCm 10.4.0` and folds the fragments into it. Merge it
right away.

Until the next version starts, the fold workflow keeps folding new fragments
into the ready release, so keep merging its pull request promptly. The
release branch gets `CHANGELOG.md` as it is at the snap, and a fragment that
isn't folded by then reaches the branch only as a file in `changelog.d`.

To change the ROCm version, run the workflow again before the next version
starts. If the snap comes before you mark the release ready, skip this step
and give the next workflow the ROCm version.

### After the snap: start the next version

Soon after the snap, run `hipFile release: start the next version` with the
release branch, such as `release/therock-10.4`, and the next version, such as
`0.9.0`. If the release wasn't marked ready before the snap, give it the ROCm
version too, and it marks the release ready as well. If the mark-ready pull
request is still open, merge or close it first; this workflow fails until you
do.

The next version has to have the same major version, since the major version
is the shared library's `SOVERSION`. To start a new major version, which
breaks the ABI, check `allow-major`.

The workflow's pull request:

- Adds `## (Unreleased) hipFile 0.9.0` to `CHANGELOG.md`.
- Sets the version in `include/hipfile.h`, `python/CHANGELOG.md`, and
  `python/pyproject.toml`. The Python bindings' version is `0.9.0.dev0`
  unless you give one, which has to be in PEP 440's normalized form and start
  with `0.9.0`, such as `0.9.0.dev1`.
- Sorts the ready release on `develop` by what the release branch has, so
  that `develop`'s changelog is complete. Entries merged after the snap move
  to `0.9.0`, and fragments that are still unfolded on the release branch are
  folded into the release. An entry added to one of those fragments after the
  snap moves to `0.9.0` like any other.

Two kinds of entries that the release branch doesn't have stay in the
release instead, for you to check:

- An entry that's like one in the same section on the release branch, but
  not the same. It's probably that entry, reworded after the snap.
- An entry in a section other than the five standard ones, which the
  workflow can't move.

The pull request's description lists the moved, folded, and to-check
entries. Move any of the to-check entries that were really merged after the
snap to `0.9.0` by hand, then merge the pull request.

### While a release pull request is open

Each release workflow's pull request is a snapshot of `develop`. While one is
open, the fold workflow doesn't run, and the release workflow closes the fold
pull request, so that no fold merges under it; merging the release pull
request starts a new fold. If `develop`'s `CHANGELOG.md` or fragments change
before a release pull request merges, run its workflow again to update the
pull request. If a mark-ready run changes nothing, because `develop` already
has what the pull request would add, it closes the pull request instead.

Each release workflow fails while the other's pull request is open, since
merging both can put entries in the wrong release.

### The version in `CHANGELOG.md`

The newest release in `CHANGELOG.md` must name the version that the
`HIPFILE_VERSION_*` macros in `include/hipfile.h` set, so that the changelog
and the code agree. It's marked `(Unreleased)` while it's in development, and
names the ROCm release once it's ready. The check fails any pull request that
breaks the rule, even one without fragments, and the fold fails too, once
there are fragments to fold, until it's fixed. The start workflow changes the
version in both files at once.

### Running a release workflow

The release workflows run only when someone starts them, and only in
ROCm/rocm-systems. Starting one takes write access to the repository. On
GitHub:

1. Open the repository's **Actions** tab, and pick the workflow, such as
   `hipFile release: mark ready`, from the list on the left.
2. Click **Run workflow**, leave **Use workflow from** set to `develop`, fill
   in the inputs, and click the **Run workflow** button under them.
3. When the run finishes, find its pull request, from
   `bot/hipfile-release-ready` or `bot/hipfile-release-start`, among the
   repository's pull requests.

Or with the GitHub CLI, from any directory:

```bash
gh workflow run hipfile-release-ready.yml --repo ROCm/rocm-systems \
  --ref develop -f rocm-version=10.4.0
gh workflow run hipfile-release-start.yml --repo ROCm/rocm-systems \
  --ref develop -f release-branch=release/therock-10.4 -f next-version=0.9.0
```

The start workflow also takes the optional inputs `python-version`,
`allow-major` (as `-f allow-major=true`), and `rocm-version`.

**Use workflow from**, or `--ref`, only selects the copy of the workflow that
runs. Whichever you pick, the workflow works on `develop` and opens its pull
request against it.

### Release branches

Nothing changes a release branch after the snap. The fold and release
workflows change only `develop`, and nothing is cherry-picked onto a release
branch, so a release's `CHANGELOG.md` is the one `develop` had at the snap,
and any fragments that weren't folded by then are on the branch as files. To
make a release's changelog complete, keep `develop`'s complete: merge the
fold pull request promptly, above all in the weeks before a snap.

### BKC branches

ROCm also makes BKC branches, such as `release/bkc/therock-10.4-20261215`,
from `develop` every few weeks. They aren't releases, and nothing marks a
release ready for them, so each one carries `CHANGELOG.md` as it was on
`develop` that day: usually with the `(Unreleased)` heading, and with any
fragments that weren't folded yet as files in `changelog.d`.
