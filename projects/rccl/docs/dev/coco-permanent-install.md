# The permanent coco install

A pull request coco run can use a coco install that stays on the cluster.
It skips the checkout of the coco harness and the install of coco in each
job. The install exists on Ruby and OCI only. Only pull request runs use it.
Nightly, weekly and monthly runs, and TheRock runs, install coco in every job
as before.

## Layout on a cluster

```
<root>/current -> releases/<sha>
<root>/releases/<sha>/COMMIT      the 40-hex commit of the install
<root>/releases/<sha>/venv        the virtual environment
<root>/releases/<sha>/tRCCL       the checkout the venv is installed from
<root>/releases/<sha>/tRCCL/.env  a link to <root>/env, the cluster .env
```

The root is `/apps/rccl-ci/coco` on Ruby and `/shared_inference/rccl-ci/coco`
on OCI. The table is in `.github/scripts/rccl_coco_permanent.py`.

## When a run uses it

The job step "Find the permanent coco install" decides.

1. The install must be usable. `COMMIT` holds a sha. `venv/bin/coco --help` exits 0.
   `tRCCL/.env` is a readable file. The HEAD of `tRCCL` is `COMMIT`, and
   `git status --porcelain` there is empty.
2. If the job knows its coco commit, the install must have the same commit.
3. If the job has no GitHub App id (a fork run), it uses the install.
4. If the install is not usable, a job with an App id installs coco as
   before. A job with no App id fails with one message.

The job never changes the install. A job writes no bytecode into it
(`PYTHONDONTWRITEBYTECODE=1`) and runs coco from its scratch directory.

To switch a cluster off, remove `<root>/current` on its host.

A `web_store` leg that installs coco itself links `tRCCL/.env` to `<root>/env`
after a token check. To stop that, empty the lists in `rccl_coco_matrix.py`;
removing `<root>/current` does not stop it.

## Risk

A PR run that uses the install runs as the runner user that owns the
install. Code under test, a fork's code after approval, can write to the
install. A later run that uses the install has the database URL and the
Hugging Face token in its environment. The git checks catch accidents and
naive tampering. They do not stop a determined attacker who runs as the same
user. A separate runner user for fork runs is the structural fix. It is not
part of this change.
