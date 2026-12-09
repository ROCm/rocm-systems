# Changelog fragments

Add a file here for each pull request that needs a changelog entry, rather
than adding the entry to [`../CHANGELOG.md`](../CHANGELOG.md). Many pull
requests edit that file, and their edits conflict.
[AGENTS.md](../AGENTS.md#changelog) says which changes need an entry. Changes
to the Python bindings still go in
[`../python/CHANGELOG.md`](../python/CHANGELOG.md).

## In short

- **Every pull request** that needs an entry adds a fragment here, and
  leaves `CHANGELOG.md` alone ([Adding an entry](#adding-an-entry)).
- **A bot folds the fragments** into `CHANGELOG.md` on one rolling pull
  request. Merge it promptly, but after a push to `develop` that changes a
  fragment or `CHANGELOG.md`, wait for the bot to update it first
  ([Folding the fragments](#folding-the-fragments)).
- **About a week before the snap,** run `hipFile release: mark ready` with
  the ROCm version, and merge its pull request right away. Keep merging the
  fold pull request until the snap: the release branch gets `CHANGELOG.md`
  exactly as `develop` has it then.
- **Soon after the snap,** run `hipFile release: start the next version`
  with the release branch and the next version. Its pull request sets the
  new version everywhere and moves entries merged after the snap to it.
  Check the entries it lists to check by hand, move any that landed after
  the snap, and merge it. If the snap came before the release was marked
  ready, give this workflow the ROCm version too.
- **While a release pull request is open,** the fold doesn't run. If
  `develop`'s changelog or fragments change before you merge it, run its
  workflow again.
- **Never change a release branch.** Nothing is cherry-picked onto it, so
  its changelog is complete only if `develop`'s was complete at the snap.

[Releases](#releases) has the details, and
[Running a release workflow](#running-a-release-workflow) says how to start
one.

## Adding an entry

### File name

`<name>.<section>.md`, for example `11919-stats-bandwidth.fixed.md`. The
`<name>` part must be unique; the PR number or JIRA ID followed by a few words
works well. It doesn't set the order of the entries.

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
span more than one line, and a file can hold more than one bullet, but it
can't contain a heading, and a code block in it has to be indented under the
bullet, every line of it, and closed. Otherwise, the fragment would change
the structure of `CHANGELOG.md`.

For example, `12345-op-error-string.fixed.md`:

```markdown
* `hipFileGetOpErrorString()` no longer has undefined behavior when given a
  status that isn't one of the `hipFileOpError_t` values. It returns
  "Unknown hipFile error" for any such status.
```

### Checking

The `hipFile changelog fragments check` workflow runs on pull requests that
change a fragment, `CHANGELOG.md`, or `include/hipfile.h`. To run the same
checks yourself, from `projects/hipfile`, with your changes in the working
tree:

```bash
python3 util/assemble-changelog.py --check
python3 util/assemble-changelog.py --check-entries "$(git merge-base HEAD develop)"
```

Give `--check-entries` the commit your branch started from, as above, not
`develop` itself. If `develop` has started the next version since then, it
has moved entries out of the release your branch has as the newest, so
compared with `develop`, your branch seems to add them. The workflow compares
with the pull request's base, so it isn't affected.

`--check` fails if a fragment's name or content breaks the rules above, or if
the fragments can't be folded into `CHANGELOG.md`. `--check-entries` fails if
your changes add entries to the newest release in `CHANGELOG.md` directly. It
compares how many entries that release has before and after your changes, not
which ones, so a change that removes one entry and adds another passes; that's
left to review. The workflow runs it only on pull requests into `develop`,
other than the ones that the fold and release workflows open.

### Editing `CHANGELOG.md` directly

Editing `CHANGELOG.md` is still fine for anything but new entries in its
newest release: fixing or rewording an entry that's already there, moving one
to another section, removing one, and adding one to a release that has
shipped. Release changes are made by the release workflows (see
[Releases](#releases)).

## Folding the fragments

Whenever a push to `develop` changes a fragment or `CHANGELOG.md`, and each
night, the `hipFile changelog fragments` workflow runs
[`util/assemble-changelog.py`](../util/assemble-changelog.py) on `develop`.
The script appends each fragment to its section of the newest release in
`CHANGELOG.md`, in the order the fragments were merged, and deletes the
fragment files. The workflow puts the result on one pull request from the
`bot/hipfile-changelog-fragments` branch, and updates that pull request on
every run until it's merged. Until then, the fragments stay in this
directory.

To fold by hand, or to run
[`util/hipfile-release.py`](../util/hipfile-release.py), use a clone with full
history, since the scripts read the order the fragments were merged in from
it.

A pull request that's behind `develop` can merge without a conflict and still
be wrong: it can add the entry of a fragment that `develop` has since deleted,
such as by a revert, or put entries in a release after `develop` has started
the next version. So after a push to `develop` that changes a fragment or
`CHANGELOG.md`, wait for the workflow to update the pull request before you
merge it.

When the pull request is merged, the workflow checks that every entry the
merge added came from a fragment that was still on `develop`, and fails,
naming the entries, if one didn't. Remove those entries from `CHANGELOG.md` by
hand. The check runs on the push to `develop` that the merge makes, so its
failure is on that workflow run, not on the pull request, and GitHub notifies
only the person who merged it.

## Releases

ROCm makes its release branches at a snap, whose date can move by about a
week. A release branch gets whatever is on `develop` at the snap, so the
release's changelog has to be finished before then, and the next version can
only start after it. Two workflows, run by hand
([Running a release workflow](#running-a-release-workflow) says how), take
hipFile from one release to the next, with
[`util/hipfile-release.py`](../util/hipfile-release.py):

1. **About a week before the announced snap,** run `hipFile release: mark
   ready` with the ROCm version, such as `10.3.0`. Its pull request renames
   the newest release from `## (Unreleased) hipFile 0.7.0` to
   `## hipFile 0.7.0 for ROCm 10.3.0` and folds the fragments into it. Merge
   it right away. Until the next version starts, the fold workflow keeps
   folding new fragments into the ready release, so merge its pull request
   promptly too: the release branch gets `CHANGELOG.md` as it is at the
   snap, and a fragment that isn't folded by then is on the branch only as a
   file in `changelog.d`. To change the ROCm version, run the workflow again
   before the next version starts. If the snap comes first, skip this step
   and give the next one the ROCm version.
2. **Soon after the snap,** run `hipFile release: start the next version` with
   the release branch, such as `release/therock-10.3`, and the next version,
   such as `0.8.0`. The next version has to have the same major version,
   since the major version is the shared library's `SOVERSION`; check
   `allow-major` to start a new major version that breaks the ABI. Its pull
   request adds `## (Unreleased) hipFile 0.8.0`, and sets the version in
   `include/hipfile.h`, `python/pyproject.toml` (as `0.8.0.dev0`, unless you
   give the Python bindings' version, which has to be in PEP 440's
   normalized form and start with `0.8.0`, such as `0.8.0.dev1`), and
   `python/CHANGELOG.md`. It also sorts the ready release on `develop` by
   what the release branch has: entries merged after the snap move to
   `0.8.0`, and fragments that the branch has unfolded are folded into the
   release, so that `develop`'s changelog is complete. An entry added to one
   of those fragments after the snap moves to `0.8.0` like any other. Two
   kinds of entries that the branch doesn't have stay in the release
   instead, for you to check: an entry that's like one in the same section
   on the release branch, but not the same, which is probably that entry
   reworded after the snap, and an entry in a section other than the five
   standard ones, which the workflow can't move. Its description lists the
   moved, folded, and to-check entries; move any of the to-check entries
   that were really merged after the snap to `0.8.0` by hand. If the release
   wasn't marked ready before the snap, give this workflow the ROCm version
   too, and it marks the release ready as well. If the first workflow's pull
   request is still open, merge or close it first; this workflow fails until
   you do.

Each workflow's pull request is a snapshot of `develop`. While one is open,
the fold workflow doesn't run, and the release workflow closes the fold pull
request, so that no fold merges under it; the merge of the release pull
request starts a new fold. If `develop`'s `CHANGELOG.md` or fragments change
before a release pull request merges, run its workflow again, which updates
the pull request. If a mark-ready run changes nothing, because `develop`
already has what the pull request would add, it closes the pull request
instead. Each workflow fails while the other's pull request is open, since
merging both can put entries in the wrong release.

The newest release in `CHANGELOG.md` must name the version that the
`HIPFILE_VERSION_*` macros in `include/hipfile.h` set, so that the changelog
and the code agree. It's marked `(Unreleased)` while it's in development, and
names the ROCm release once it's ready. The check fails a pull request that
breaks the rule, even one without fragments. The fold fails too, once there
are fragments to fold, until it's fixed. The second workflow changes the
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
  --ref develop -f rocm-version=10.3.0
gh workflow run hipfile-release-start.yml --repo ROCm/rocm-systems \
  --ref develop -f release-branch=release/therock-10.3 -f next-version=0.8.0
```

The start workflow also takes `python-version`, `allow-major` (as
`-f allow-major=true`), and `rocm-version`, which are optional.
**Use workflow from**, or `--ref`, only selects the copy of the workflow that
runs. Whichever you pick, the workflow works on `develop` and opens its pull
request against it.

### Release branches

Nothing changes a release branch after the snap. The fold and release
workflows change only `develop`, and nothing is cherry-picked onto a release
branch, so a release's `CHANGELOG.md` is the one `develop` had at the snap,
and any fragments that weren't folded by then are on the branch as files. To
have a release's changelog complete, keep `develop`'s complete: merge the
fold pull request promptly, above all in the weeks before a snap.

### BKC branches

ROCm also makes BKC branches, such as `release/bkc/therock-10.3-20261117`,
from `develop` every few weeks. They aren't releases, and nothing marks a
release ready for them, so each one carries `CHANGELOG.md` as it was on
`develop` that day: usually with the `(Unreleased)` heading, and with any
fragments that weren't folded yet as files in `changelog.d`.
