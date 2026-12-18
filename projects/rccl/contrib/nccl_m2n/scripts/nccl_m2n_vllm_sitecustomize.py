"""Process start-up for the nccl_m2n vLLM check, before anything imports torch.

1. Initialise amdsmi once. With TheRock ROCm 10.1, an amdsmi whose first ``amdsmi_init()``
   comes after torch has initialised HIP finds no GPU (``AMDSMI_STATUS_NOT_INIT``); vLLM imports
   torch before it probes amdsmi for the ROCm platform, so it would not detect ROCm.
2. Run the file ``NCCL_M2N_SITECUSTOMIZE`` names: bindings/nccl_m2n/rocm/sitecustomize.py, which
   keeps one librccl in the process.
"""

import os

try:
    import amdsmi  # type: ignore[import-not-found]
except ImportError:
    pass
else:
    try:
        amdsmi.amdsmi_init()
        amdsmi.amdsmi_shut_down()
    except Exception:  # pylint: disable=broad-except
        pass

_next = os.environ.get("NCCL_M2N_SITECUSTOMIZE")
if _next is not None and _next != "":
    # runpy, not exec(compile(...)): exec would run the chained file with THIS file's
    # __file__ and __name__, so a guard of its that keyed on either would quietly not
    # apply -- and that guard is what keeps one librccl in the process, which is the
    # premise of the whole check. The file it chains today reads neither name, so this
    # is defensive rather than a live fix. It executes for its side effects (a CDLL load
    # and a rocm_sdk preload-cache entry), both process-global, so a fresh namespace
    # costs nothing.
    import runpy

    runpy.run_path(_next)
