# Docker images

This folder holds the Docker images for developing, testing, and profiling ROCm Compute Profiler.

## Files

| Files | Purpose |
|---|---|
| `Dockerfile.therock.tarball`, `docker-compose.therock.tarball.yml` | Development image: Ubuntu 24.04 with ROCm from a TheRock nightly tarball. |
| `Dockerfile.therock.wheel`, `docker-compose.therock.wheel.yml` | Development image: Ubuntu 24.04 with ROCm from TheRock nightly Python wheels. |
| `Dockerfile.therock.wheel.mlapi`, `docker-compose.therock.wheel.mlapi.yml` | Development image: the TheRock wheel image, plus PyTorch and JAX for ML API tracing. |
| `Dockerfile.vllm.nightly`, `docker-compose.vllm.nightly.yml` | vLLM image: vLLM and ROCm from nightly Python wheels. |
| `Dockerfile.vllm.release`, `docker-compose.vllm.release.yml` | vLLM image: AMD's `rocm/vllm` image. |
| `Dockerfile.sglang.nightly`, `docker-compose.sglang.nightly.yml` | SGLang image: ROCm from nightly Python wheels, with SGLang and AITER built from source. |
| `Dockerfile.sglang.release`, `docker-compose.sglang.release.yml` | SGLang image: AMD's `rocm/sgl-dev` image. |
| `Dockerfile.doctest`, `docker-compose.doctest.yml` | Documentation image: installs the Sphinx requirements when the container starts. |
| `Dockerfile.ubuntu`, `Dockerfile.rhel`, `Dockerfile.opensuse`, `build-docker.sh` | Release base images with ROCm from the AMD package repositories. `build-docker.sh` builds them. |
| `Dockerfile.ubuntu.ci`, `Dockerfile.rhel.ci`, `Dockerfile.opensuse.ci`, `containers-ci.yml`, `build-docker-ci.sh` | CI base images. The `rocprofiler-compute-ghcr.yml` workflow builds one image for each distro and version in `containers-ci.yml`, and CI jobs run in them. `build-docker-ci.sh` builds them locally. |

The development, vLLM, and SGLang images install the ROCm Compute Profiler requirements. Their compose files mount the repository at `/app`, and the shell starts in `/app/projects/rocprofiler-compute`.

## Start a container

1. Replace `<username>` in the compose file with your user name. This keeps your image and container apart from those of other users on the same machine.
2. Fill in the placeholders of the Dockerfile. [Placeholders](#placeholders) lists them for each image. Do not commit the filled-in values.
3. Build the image and start the container:

   ```shell
   cd docker
   docker compose -f <compose file> build
   docker compose -f <compose file> up --force-recreate -d
   ```

4. Open a shell in the container. `docker ps` shows the container name.

   ```shell
   docker exec -it <container name> bash
   ```

5. When you are done, stop the container:

   ```shell
   docker container kill <container name>
   ```

## Placeholders

### TheRock tarball

- `<tarball_name>`: a tarball from https://nightly.repo.amd.com/rocm/core/tarball/. Its name follows `therock-dist-linux-gfx<arch>-<dgpu|dcgpu|all>-<rocm-version>.tar.gz`.

### TheRock wheel, and TheRock wheel with ML APIs

- `<rocm_version>`: a dated nightly ROCm version from the index in the Dockerfile comment.
- `<gfx_arch>`: the GPU to install device kernels for, for example `gfx942`, or `all`.

### vLLM nightly

- `<vllm_version>`: the version of a dated vLLM wheel from https://rocm.frameworks-nightlies.amd.com/whl-multi-arch-staging/vllm/vllm/, for example `0.35.1.dev0+g4cc0dd4cb.d20261221.rocm104`.
- `<rocm_version>`: the ROCm build that this vLLM wheel pins. A wheel version that ends in `d<date>.rocm<major><minor>` pins ROCm `<major>.<minor>.0a<date>`, for example `10.4.0a20261221`.

### vLLM release

- `<tag>`: a tag from https://hub.docker.com/r/rocm/vllm/tags, for example `rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`. The image supports only the GPUs and the ROCm version inside it.

### SGLang nightly

- `<rocm_version>`: a dated nightly ROCm version from https://nightly.repo.amd.com/rocm/whl-next/rocm/, for example `10.4.0a20261221`.
- `<gfx_arch>`: the GPU to build for, for example `gfx942` or `gfx950`.
- `<sglang_git_ref>`: an SGLang commit or branch from https://github.com/sgl-project/sglang, for example `main`.
- `<aiter_commit>`: the AITER commit for your GPU. Take `AITER_COMMIT_DEFAULT` for your GPU from `docker/rocm.Dockerfile` in SGLang, at the SGLang commit you chose.

### SGLang release

- `<tag>`: a tag from https://hub.docker.com/r/rocm/sgl-dev/tags, for example `v1.0.1-rocm10-mi35x-20261221`.
  - Each tag is a daily build for one GPU family: `mi30x` for gfx942 and `mi35x` for gfx950.
  - The ROCm in the image is a stable release, not a nightly. `rocm10` in the tag means ROCm 10.0.0.

## Release and CI base images

These images take no placeholders. Run `build-docker.sh --help` or `build-docker-ci.sh --help` for the options of each script.
