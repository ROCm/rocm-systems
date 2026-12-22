# AMDSMI CI matrix and labels

`ci_matrix.json` lists the gfx targets AMDSMI CI can run on, the runner label each one uses
(`lstt-<gfx>`) and the distros it runs. The Plan job of `amdsmi-build.yml` reads it with
`.github/scripts/amdsmi_ci_plan.py` and turns it, the trigger and the pull request's labels into
the jobs to run, the way TheRock's multi-arch CI does.

| Trigger | Runs |
|---|---|
| Pull request, push to develop | each target with `presubmit_distros`, on those distros |
| Pull request with `ci:amdsmi-<gfx>` | also that target, on its `label_distros` |
| Pull request with `ci:amdsmi-full-matrix` | every distro on every target |
| Pull request with `ci:amdsmi-exactly` | only the targets named by `ci:amdsmi-<gfx>` labels |
| Pull request with `ci:skip` | nothing |
| Manual run | the `gfx_targets` input (empty = the pull request set), and `shape` = `full` for every distro |

Changing a `ci:` label plans the pull request again. A change to any other label plans nothing and
cancels nothing.

Create the labels once with `.github/scripts/configure_amdsmi_ci_labels.py --repo OWNER/REPO
--create` (needs triage access; `--dry-run` shows what it would do).

To add a gfx target, add it to `ci_matrix.json`, give it a `FILTER` entry in
`projects/amdsmi/tests/amd_smi_test/amdsmitst.exclude` (it may exclude nothing), and list it in
`CI_TARGETS` of `.github/scripts/tests/amdsmi_detect_asic_filter_test.py`. That test fails until
all three agree.
