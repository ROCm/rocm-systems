# AI Agent Guidelines: rocprofiler-compute

## README

**[`README.md`](README.md)** is the project's user-facing overview.

## Contributing

**[`CONTRIBUTING.md`](CONTRIBUTING.md)** is the project's contributor guide.

## Python Code Style

Read and follow **[`.ai/rules/python-style.md`](.ai/rules/python-style.md)** before
generating or modifying any Python code. These rules cover function design, naming,
nesting, code organization, and testing conventions.

## C++ Code Style

Read and follow **[`cpp-coding-style.md`](development_docs/development_guidelines/cpp-coding-style.md)**
before generating or modifying any C++ or CMake code. It indexes one file per
topic under `development_docs/development_guidelines/cpp/`, covering the
language version, performance, testability, callback boundaries, naming,
comments, STL usage, and CMake.

## Writing Style

Read and follow **[`.ai/rules/writing-style.md`](.ai/rules/writing-style.md)** before
writing documentation, code comments, docstrings, commit messages, pull request
descriptions, or design documents. These rules cover sentence structure and word choice.

## Ruff

All code in `src/` must pass Ruff checks. Read **[`.ai/rules/ruff.md`](.ai/rules/ruff.md)**
for enforced rules including type annotations, f-strings, and `pathlib` usage.

## CLI Options

Read **[Adding or Changing Command-Line Options](CONTRIBUTING.md#adding-or-changing-command-line-options)**
in `CONTRIBUTING.md` before working on any command-line option, whether adding
one, changing one, reviewing one, or answering questions about one.

## Tooling

`src/` is production code. `tools/` holds developer tools only, and code that only a
tool uses lives there, never in `src/`. **[`tools/README.md`](tools/README.md)** lists
the tools and the pre-commit hooks that run them.

Scripts under `tools/` generate committed artifacts that must never be
hand-edited. **[`CONTRIBUTING.md`](CONTRIBUTING.md)** says which change
requires which script.

Put tests for `tools/` scripts in `tools/test_*.py`. Register each module in
`CMakeLists.txt` with its own `add_test` inside `if(NOT TEST_FROM_INSTALL)`,
because the install tree has no `tools/`. Add its test name to each category
in `tests/test_categories.yaml` and to every `*_exclude` list there, so CI skips
it.

## Git Workflows

Prefer the **`gh` CLI** for all GitHub interactions (pull requests, issues,
reviews, and authenticated git operations) over any MCP server or tool that
relies on classic PATs (`ghp_*`), tokens in remote URLs, or pasted credentials.
If `gh` is not authenticated, ask the user to run `gh auth login` rather than
supplying a token yourself.

When asked to commit changes, follow **[`.ai/rules/commit-workflow.md`](.ai/rules/commit-workflow.md)**
for staging, commit message conventions, pre-commit hook handling, and branch safety.

When asked to create a pull request, follow **[`.ai/rules/pr-workflow.md`](.ai/rules/pr-workflow.md)**
for PR template inference, JIRA handling, formatting, and repo identification.

## Contributor Skills

Reusable agent workflows live under **[`.ai/skills/`](.ai/skills/)** with
tool-specific shims in `.claude/commands/`, `.github/prompts/`, and
`.cursor/commands/`.

## User-Facing Skills

Agent Skills that drive `rocprof-compute` for end users live under
**[`skills/`](skills/)**. Read **[`skills/README.md`](skills/README.md)** for
the layout and how to run their evaluations.

CI checks only the structure and links of these skills. Keeping their content
correct is up to each change.

When a change alters CLI options, output layout, supported architectures, or
whether a feature is experimental, update the matching skill in the same pull
request, as you update docs and tests.

Skills must also serve users on the two previous ROCm releases. When a change
alters how a feature behaves, keep a short note in the skill saying how it
worked before and in which release.
