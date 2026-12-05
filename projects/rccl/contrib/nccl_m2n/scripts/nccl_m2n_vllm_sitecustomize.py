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
    with open(_next, encoding="utf-8") as _file:
        exec(compile(_file.read(), _next, "exec"))  # pylint: disable=exec-used
