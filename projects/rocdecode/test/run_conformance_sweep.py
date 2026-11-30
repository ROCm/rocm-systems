#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run the rocDecode conformance sweep against an installed ROCm payload.

Invoked by run_rocdecode.py after the CTest suite, and runnable on its own for
local debugging. It locates the stream corpus, builds the videoDecode sample,
runs testScripts/run_rocDecode_Conformance.py once per codec, and turns the
per-codec exit codes into a single verdict.

Without a corpus the sweep skips and exits 0, unless
ROCDECODE_CONFORMANCE_REQUIRED is set, in which case it fails. CI sets it for
everything except pull requests from forks, which are issued no credentials.

Environment variables:
  ROCM_PATH                        ROCm install prefix override.
  ROCDECODE_CONFORMANCE_DIR        Corpus location.
  ROCDECODE_CONFORMANCE_REQUIRED   Fail instead of skipping when there is no
                                   corpus. Any value but "", "0" or "false".
"""

import argparse
import logging
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
except ImportError:  # reported by fetch_feasibility, which decides what it means
    boto3 = None
    ClientError = NoCredentialsError = ()

logging.basicConfig(level=logging.INFO, format="%(message)s")

PROJECT_NAME = "rocdecode"

DEFAULT_BUCKET = "knagesh-media-test"
# The corpus is published as a single object. rocDecodeConformance.zip is a
# container: it holds one zip per codec rather than the stream folders
# themselves. HEVC used to ship beside it as its own object and is now folded in
# with the rest, so there is nothing to fetch separately.
DEFAULT_KEYS = ["rocDecodeConformance.zip"]
DEFAULT_REGION = "us-east-1"

# Codec -> the literal prefix of the folder it ships under. Matched as a prefix
# rather than in full because the AV1 set carries a version suffix in its folder
# name -- Av1Conformance_v1.0 at the time of writing -- and pinning the exact
# spelling is what breaks the next time that version moves.
CODEC_DIR_PREFIXES = {
    "AVC": "AvcConformance",
    "AV1": "Av1Conformance",
    "HEVC": "HevcConformance",
    "VP9": "Vp9Conformance",
}

SKIP_BANNER = "SKIPPING rocDecode conformance"


class CorpusUnavailable(Exception):
    """The corpus cannot be reached for a reason that should skip, not fail.

    Raised only where the failure says nothing about the build under test:
    no usable credentials. Everything else propagates and fails the sweep.
    """


# S3 error codes that mean "these credentials cannot read this", as opposed to
# "something is wrong". A fork PR is issued no OIDC token, but a container or
# pod runner may still present an ambient identity -- an IMDS instance profile,
# IRSA environment variables, a baked-in ~/.aws -- so the credential chain
# resolves and the request is made and refused. That is the same skip case as
# having no credentials at all, and it arrives as a 403 rather than as None.
AUTH_ERROR_CODES = frozenset(
    {
        "AccessDenied",
        "AccountProblem",
        "AllAccessDisabled",
        "AuthorizationHeaderMalformed",
        "ExpiredToken",
        "ExpiredTokenException",
        "InvalidAccessKeyId",
        "InvalidToken",
        "SignatureDoesNotMatch",
        "UnrecognizedClientException",
    }
)


def auth_failure(exc) -> bool:
    """Whether this ClientError is a credentials problem rather than a fault."""
    metadata = exc.response.get("ResponseMetadata", {})
    if metadata.get("HTTPStatusCode") in (401, 403):
        return True
    return exc.response.get("Error", {}).get("Code") in AUTH_ERROR_CODES


class Verdict(str, Enum):
    """Per-codec outcome. FAILED and MISSING fail the sweep; the others do not."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    # This GPU cannot decode the codec at all, so nothing was compared.
    SKIPPED = "SKIPPED"
    # The codec was requested but its streams were not in the corpus.
    MISSING = "MISSING"

    def __str__(self) -> str:
        return self.value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the rocDecode conformance sweep.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--conformance-dir",
        type=Path,
        default=None,
        help="Use the corpus already at this path instead of fetching one.",
    )
    parser.add_argument(
        "--codecs",
        default=",".join(CODEC_DIR_PREFIXES),
        help="Comma-separated codecs to run (default: %(default)s).",
    )
    parser.add_argument(
        "--gpu-device-id",
        type=int,
        default=0,
        help="GPU device index to decode on (default: %(default)s).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Where to write per-codec logs (default: ./conformance-results).",
    )
    parser.add_argument(
        "--videodecode-exe",
        type=Path,
        default=None,
        help="Use this videodecode binary instead of building the sample.",
    )
    parser.add_argument(
        "--bucket",
        default=os.getenv("ROCDECODE_CONFORMANCE_BUCKET", DEFAULT_BUCKET),
        help=argparse.SUPPRESS,
    )
    # Comma-separated archive names making up the corpus.
    parser.add_argument(
        "--keys",
        default=os.getenv("ROCDECODE_CONFORMANCE_KEYS", ",".join(DEFAULT_KEYS)),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--region",
        default=os.getenv("AWS_DEFAULT_REGION", DEFAULT_REGION),
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


# --------------------------------------------------------------------------
# ROCm layout
# --------------------------------------------------------------------------


def derive_rocm_path(script_dir: Path) -> Path:
    """Recover the ROCm prefix from the installed test layout.

    Mirrors run_rocdecode.py: these scripts install to
    <prefix>/share/<project>/test, so the prefix is three levels up.
    """
    if script_dir.name == "test" and script_dir.parent.name == PROJECT_NAME:
        if script_dir.parent.parent.name == "share":
            return script_dir.parent.parent.parent
    raise RuntimeError(
        "Could not derive ROCM_PATH from an installed rocdecode test layout. "
        "Set ROCM_PATH explicitly."
    )


def get_rocm_lib_dir(rocm_path: Path) -> Path:
    for name in ("lib", "lib64"):
        candidate = rocm_path / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Could not find ROCm library directory under {rocm_path}")


def setup_env(env: Dict[str, str], rocm_path: Path) -> None:
    env["ROCM_PATH"] = str(rocm_path)
    logging.info(f"++ rocdecode setting ROCM_PATH={rocm_path}")
    lib_dir = get_rocm_lib_dir(rocm_path)
    logging.info(f"++ rocdecode setting LD_LIBRARY_PATH={lib_dir}")
    if "LD_LIBRARY_PATH" in env:
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env['LD_LIBRARY_PATH']}"
    else:
        env["LD_LIBRARY_PATH"] = str(lib_dir)


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------


def default_corpus_dir() -> Path:
    configured = os.getenv("ROCDECODE_CONFORMANCE_DIR")
    if configured:
        return Path(configured)
    return Path.home() / "rocDecodeConformance"


def codec_of(dir_name: str) -> Optional[str]:
    """Return the codec whose folder this directory name is, or None."""
    for codec, prefix in CODEC_DIR_PREFIXES.items():
        if dir_name.startswith(prefix):
            return codec
    return None


def scan_codec_dirs(root: Path) -> Dict[str, Path]:
    """Return {codec: folder} for root's immediate children that are corpora.

    A folder counts only if it holds both Streams/ and MD5/. Requiring both is
    what distinguishes the real thing from a stray directory carrying the name.
    """
    found: Dict[str, Path] = {}
    if not root.is_dir():
        return found
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        codec = codec_of(child.name)
        if codec is None or codec in found:
            continue
        if (child / "Streams").is_dir() and (child / "MD5").is_dir():
            found[codec] = child
    return found


def find_codec_dirs(root: Path) -> Dict[str, Path]:
    """Return {codec: folder}, looking in root and one level below it.

    Both levels are searched, and merged, because the codecs do not all arrive
    the same way: the zips may or may not carry their own wrapper directory, and
    HEVC comes from a separate archive from the rest, so it can land at a
    different depth than the codecs it sits beside.
    """
    found = scan_codec_dirs(root)
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir():
                for codec, path in scan_codec_dirs(child).items():
                    found.setdefault(codec, path)
    return found


def corpus_required() -> bool:
    """Whether a missing corpus should fail the sweep instead of skipping it."""
    return os.getenv("ROCDECODE_CONFORMANCE_REQUIRED", "").lower() not in (
        "",
        "0",
        "false",
    )


def fetch_feasibility() -> Optional[str]:
    """Return what stops the corpus being fetched, or None if nothing does.

    Checked up front so an environment that cannot reach it reports why, rather
    than failing part-way through on an opaque error.
    """
    if boto3 is None:
        return (
            "boto3 is not installed, so the conformance corpus cannot be fetched.\n"
            "Install it (pip install boto3) to run the conformance sweep."
        )
    if boto3.Session().get_credentials() is None:
        return "no credentials for the conformance corpus."
    return None


def make_client(region: str, bucket: str):
    """Build an S3 client, retrying once against the actual region.

    A client pointed at the wrong region fails every call, and the region is not
    something a caller should have to know. S3 reports the right one in the
    x-amz-bucket-region response header, so read it back and rebuild.
    """
    client = boto3.client("s3", region_name=region)
    try:
        client.head_bucket(Bucket=bucket)
        return client
    except ClientError as exc:
        headers = exc.response.get("ResponseMetadata", {}).get("HTTPHeaders", {})
        actual = headers.get("x-amz-bucket-region")
        if actual and actual != region:
            logging.info(f"++ corpus is in {actual}, not {region}; reconnecting")
            return boto3.client("s3", region_name=actual)
        # head_bucket also fails when the caller may read the object but not the
        # itself, which is a legitimate least-privilege policy. Carry on and
        # let the fetch report any real problem.
        code = exc.response.get("Error", {}).get("Code")
        logging.info(f"++ head_bucket failed ({code}); continuing")
        return client


def safe_members(archive: zipfile.ZipFile, dest: Path) -> List[zipfile.ZipInfo]:
    """Reject archive entries that would write outside dest."""
    members = []
    dest_resolved = dest.resolve()
    for member in archive.infolist():
        target = (dest_resolved / member.filename).resolve()
        if target != dest_resolved and dest_resolved not in target.parents:
            raise ValueError(
                f"Refusing to extract {member.filename!r}: it resolves outside {dest}"
            )
        members.append(member)
    return members


def extract_zip(archive_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(dest, members=safe_members(archive, dest))


def extract_nested_zips(root: Path) -> None:
    """Unpack the per-codec zips shipped inside the corpus archive.

    rocDecodeConformance.zip does not contain the stream folders directly, it
    contains one zip per codec. Each is extracted where it sits and then removed,
    so what remains is the folder layout the sweep expects and the corpus is not
    left holding a second, compressed copy of itself.

    Looping rather than making a single pass costs four lines and means a future
    archive that nests one level deeper does not quietly yield an empty corpus.
    """
    for _ in range(8):
        archives = sorted(root.rglob("*.zip"))
        if not archives:
            return
        for archive_path in archives:
            logging.info(f"++ Extracting {archive_path.name}")
            extract_zip(archive_path, archive_path.parent)
            archive_path.unlink()
    raise RuntimeError(
        f"Still finding nested zips under {root} after 8 extraction passes; "
        "the archive layout is not what this script expects."
    )


def fetch_archives(client, bucket: str, keys: List[str], dest: Path) -> None:
    """Fetch and unpack the corpus archives into dest, which must be empty.

    Staged beside dest so an interrupted transfer leaves nothing behind.
    """
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise RuntimeError(
            f"{dest} is not empty but holds no recognisable corpus, so it will "
            "not be written to. Pass --conformance-dir to use it as it is, or "
            "point ROCDECODE_CONFORMANCE_DIR elsewhere."
        )

    with tempfile.TemporaryDirectory(
        prefix=".rocdecode-conformance-", dir=dest.parent
    ) as scratch:
        staging = Path(scratch) / "extracted"
        staging.mkdir()
        for key in keys:
            archive_path = Path(scratch) / Path(key).name
            logging.info(f"++ Fetching {Path(key).name}")
            with archive_path.open("wb") as handle:
                client.download_fileobj(bucket, key, handle)
            logging.info(f"++ Extracting {archive_path.name}")
            extract_zip(archive_path, staging)
            archive_path.unlink()

        extract_nested_zips(staging)

        logging.info(f"++ Installing corpus into {dest}")
        for extracted in sorted(staging.iterdir()):
            shutil.move(str(extracted), str(dest / extracted.name))


def fetch_corpus(
    bucket: str, keys: List[str], dest: Path, region: str
) -> Dict[str, Path]:
    """Fetch the corpus into dest and return its per-codec folders.

    Raises CorpusUnavailable when the credentials in play cannot read it; see
    auth_failure for which errors count as that.
    """
    client = make_client(region, bucket)
    try:
        fetch_archives(client, bucket, keys, dest)
    except NoCredentialsError:
        raise CorpusUnavailable("no credentials for the conformance corpus.")
    except ClientError as exc:
        if not auth_failure(exc):
            raise
        code = exc.response.get("Error", {}).get("Code")
        raise CorpusUnavailable(f"cannot read the conformance corpus ({code}).")

    found = find_codec_dirs(dest)
    if not found:
        expected = ", ".join(sorted(CODEC_DIR_PREFIXES.values()))
        raise RuntimeError(
            f"Unpacked {len(keys)} archive(s) into {dest} but found no folder "
            f"named for [{expected}] containing Streams/ and MD5/."
        )
    logging.info(
        f"++ Corpus ready at {dest}: "
        + ", ".join(f"{c}={p.name}" for c, p in found.items())
    )
    return found


def resolve_corpus(args: argparse.Namespace) -> Optional[Dict[str, Path]]:
    """Locate the per-codec folders, fetching them if they are not on disk.

    Returns None to mean "skip the sweep", which is distinct from an empty
    mapping. Raises instead when corpus_required().
    """
    if args.conformance_dir is not None:
        corpus = args.conformance_dir.resolve()
        found = find_codec_dirs(corpus)
        if not found:
            raise FileNotFoundError(
                f"No conformance corpus at {corpus}: expected per-codec folders "
                "each containing Streams/ and MD5/."
            )
        return found

    corpus = default_corpus_dir()
    found = find_codec_dirs(corpus)
    if found:
        logging.info(f"++ Using the corpus at {corpus}")
        return found

    blocker = fetch_feasibility()
    if blocker is None:
        keys = [k.strip() for k in args.keys.split(",") if k.strip()]
        if not keys:
            raise ValueError("--keys selected nothing to fetch.")
        try:
            return fetch_corpus(args.bucket, keys, corpus, args.region)
        except CorpusUnavailable as exc:
            blocker = str(exc)

    if corpus_required():
        raise RuntimeError(
            f"The conformance corpus is required but unavailable: {blocker}"
        )
    announce_skip(blocker)
    return None


def announce_skip(blocker: str) -> None:
    """Report that the sweep is being skipped, and why.

    Also emitted as a workflow annotation, since a skip otherwise leaves a green
    job whose only trace is one line of build log.
    """
    logging.warning("")
    logging.warning("=" * 72)
    for line in f"{SKIP_BANNER}: {blocker}".splitlines():
        logging.warning(line)
    logging.warning("=" * 72)
    logging.warning("")
    if os.getenv("GITHUB_ACTIONS") == "true":
        summary = blocker.splitlines()[0] if blocker else "no reason given"
        print(f"::warning title={SKIP_BANNER}::{summary}", flush=True)


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------


def build_videodecode(env: Dict[str, str], rocm_path: Path, build_dir: Path) -> Path:
    """Build the videoDecode sample and return the resulting binary.

    The sample has no stable installed location: the CTest suite builds it per
    test via `ctest --build-and-test` into a throwaway directory. The sweep needs
    one binary it can point every codec at, so build it once here and pass the
    path explicitly. run_rocDecode_Conformance.py's default lookup
    (<rocDecode_directory>/samples/videoDecode/build/videodecode) matches nothing
    in an installed layout.
    """
    source_dir = rocm_path / "share" / PROJECT_NAME / "samples" / "videoDecode"
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"videoDecode sample sources not found at {source_dir}. "
            "Fetch the rocdecode test artifact (--rocdecode --tests)."
        )

    build_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["cmake"]
    if shutil.which("ninja"):
        cmd += ["-GNinja"]
    cmd += ["-S", str(source_dir), "-B", str(build_dir)]
    logging.info(f"++ Exec $ {shlex.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)

    cmd = ["cmake", "--build", str(build_dir)]
    logging.info(f"++ Exec $ {shlex.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)

    exe = build_dir / "videodecode"
    if not exe.is_file():
        raise FileNotFoundError(
            f"Built the videoDecode sample but found no binary at {exe}."
        )
    return exe


# run_rocDecode_Conformance.py ends by printing one of three verdicts: PASSED,
# FAILED or SKIPPED. Only two of those reach the exit status -- a sweep whose
# streams the GPU cannot decode has nothing to report as failed, so it exits 0
# exactly like a pass. The verdict line is therefore the only place the skip is
# visible, which is why this is matched rather than read off the exit code.
#
# The codec is named in that line, because this sweep runs several in turn and a
# bare "Conformance test FAILED" does not say which one. That name is passed to
# the child, so the string to match for is built the same way here.
def child_skip_verdict(codec: str) -> str:
    return f"Conformance test for {codec} SKIPPED"


def run_codec(
    env: Dict[str, str],
    conformance_script: Path,
    codec: str,
    codec_dir: Path,
    videodecode_exe: Path,
    results_dir: Path,
    gpu_device_id: int,
) -> str:
    """Run one codec's sweep and return its Verdict.

    Each codec gets its own results directory. Without that they share one
    rocDecode_output.log, which run_rocDecode_Conformance.py appends to.

    The child's output is echoed line by line as it arrives rather than collected
    and printed at the end. The sweep runs for minutes per codec, and buffering it
    means a hung decode or a step timeout kills the job with nothing in the log to
    say which stream was in flight.
    """
    cmd = [
        sys.executable,
        str(conformance_script),
        "--files_directory",
        str(codec_dir),
        "--videodecode_exe",
        str(videodecode_exe),
        "--results_directory",
        str(results_dir),
        "--gpu_device_id",
        str(gpu_device_id),
        "--codec_name",
        codec,
    ]
    logging.info(f"++ Exec $ {shlex.join(cmd)}")
    # stderr is folded into stdout so a traceback from the child is printed rather
    # than swallowed, and so the whole transcript is echoed in order.
    saw_skip = False
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1,
    )
    skip_verdict = child_skip_verdict(codec)
    with process.stdout:
        for line in process.stdout:
            print(line, end="", flush=True)
            if skip_verdict in line:
                saw_skip = True
    returncode = process.wait()

    if returncode != 0:
        return Verdict.FAILED
    return Verdict.SKIPPED if saw_skip else Verdict.PASSED


def report(results: Dict[str, Verdict]) -> None:
    width = max((len(name) for name in results), default=0)
    rule = "=" * max(width + 14, len("rocDecode conformance"))
    logging.info("")
    logging.info(rule)
    logging.info("rocDecode conformance")
    logging.info(rule)
    for name, status in results.items():
        logging.info(f"  {name.ljust(width)}   {status}")
    logging.info(rule)


def main() -> int:
    args = parse_args()

    if platform.system() != "Linux":
        logging.info("++ rocdecode conformance is only supported on Linux")
        return 0

    script_dir = Path(__file__).resolve().parent
    rocm_path_env = os.getenv("ROCM_PATH")
    rocm_path = (
        Path(rocm_path_env).resolve() if rocm_path_env else derive_rocm_path(script_dir)
    )

    conformance_script = (
        rocm_path
        / "share"
        / PROJECT_NAME
        / "test"
        / "testScripts"
        / "run_rocDecode_Conformance.py"
    )
    if not conformance_script.is_file():
        raise FileNotFoundError(
            f"Conformance script not found at {conformance_script}. "
            "Fetch the rocdecode test artifact (--rocdecode --tests)."
        )

    requested = [c.strip().upper() for c in args.codecs.split(",") if c.strip()]
    unknown = [c for c in requested if c not in CODEC_DIR_PREFIXES]
    if unknown:
        raise ValueError(
            f"Unknown codec(s): {', '.join(unknown)}. "
            f"Choose from {', '.join(CODEC_DIR_PREFIXES)}."
        )
    # Otherwise the sweep runs nothing and the all-PASSED check below is vacuously
    # true, which would report a clean pass for having done no work.
    if not requested:
        raise ValueError(
            f"--codecs selected no codecs. Choose from {', '.join(CODEC_DIR_PREFIXES)}."
        )

    available = resolve_corpus(args)
    if available is None:
        return 0

    env = os.environ.copy()
    setup_env(env, rocm_path)

    results_dir = (args.results_dir or Path.cwd() / "conformance-results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.videodecode_exe is not None:
        videodecode_exe = args.videodecode_exe.resolve()
        if not videodecode_exe.is_file():
            raise FileNotFoundError(f"No videodecode binary at {videodecode_exe}")
    else:
        videodecode_exe = build_videodecode(
            env, rocm_path, results_dir / "videoDecode-build"
        )
    logging.info(f"++ Using videodecode binary {videodecode_exe}")

    results: Dict[str, str] = {}
    for codec in requested:
        codec_dir = available.get(codec)
        if codec_dir is None:
            # A requested codec with no corpus is a failure, not a skip. Silently
            # passing over it is how a partial run ends up reporting green
            # having covered a quarter of the streams. Run a deliberate subset
            # with --codecs instead.
            logging.error(
                f"++ {codec}: no {CODEC_DIR_PREFIXES[codec]}* folder containing "
                "Streams/ and MD5/ was found in the corpus"
            )
            results[codec] = Verdict.MISSING
            continue
        logging.info("")
        logging.info(f"=== Running conformance: {codec} ({codec_dir.name}) ===")
        results[codec] = run_codec(
            env,
            conformance_script,
            codec,
            codec_dir,
            videodecode_exe,
            results_dir / codec,
            args.gpu_device_id,
        )

    report(results)

    # SKIPPED is a GPU that cannot handle the codec, which is not this build's
    # fault. MISSING is a corpus that should have been there and was not.
    return (
        1
        if any(s in (Verdict.FAILED, Verdict.MISSING) for s in results.values())
        else 0
    )


if __name__ == "__main__":
    sys.exit(main())
