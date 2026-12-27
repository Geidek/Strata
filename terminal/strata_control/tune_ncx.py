"""NemoChonk scheduling trials. Placement, drafting and Vision stay as configured."""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import sys

WAIT = "NCX_CPU_ATOMIC_WAIT"
OVERLAP = "NCX_PEER_OVERLAP"


def has_switches(exe, *names: str) -> bool:
    """Portable bundles can select an older engine. Check that build before timing it."""
    try:
        with Path(exe).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
            return all(image.find(name.encode("ascii") + b"\0") >= 0 for name in names)
    except (OSError, ValueError, TypeError):
        return False


def supported(exe) -> bool:
    return sys.platform == "win32" and has_switches(exe, WAIT, OVERLAP)


def scheduler_only(settings: dict) -> bool:
    """Never replay Flash-Next flags or per-request changes on NCX."""
    env = settings.get("env") or {}
    return (not settings.get("args") and not settings.get("per_request")
            and isinstance(env, dict)
            and all(k in (WAIT, OVERLAP, "NCX_PP_X16") and v in ("0", "1") for k, v in env.items()))


def arms(ctx, mode):
    from strata_control.tune_knobs import Arm
    if (ctx.family != "nemochonk" or ctx.backend != "cuda" or sys.platform != "win32"
            or ctx.goal != "speed" or ctx.work_profile or "ncx" not in ctx.capabilities):
        return []
    fixed = {**os.environ, **{name.upper(): value for name, value in ctx.fixed_env.items()}}
    # Preview is conditional. The actual run must prove that CPU experts and
    # host staging are in use before trying work that depends on them.
    if ctx.facts and not ctx.facts.get("ncx_cpu"):
        return []
    wait = WAIT not in fixed
    overlap = (ctx.gpu_count == 2 and OVERLAP not in fixed
               and str(fixed.get("NCX_POOL_OVERLAP", "1")) != "0"
               and (not ctx.facts or ctx.facts.get("ncx_staged_pool")))
    candidates = []

    def add(key, label, env):
        candidates.append(Arm("ncx_" + key, label, "exact", env=env, families=("nemochonk",),
                              backends=("cuda",), classes=("A", "B", "C")))

    if wait and overlap:
        add("wait_overlap", "Wake CPU workers on completion and overlap both GPUs", {WAIT: "1", OVERLAP: "1"})
    if wait:
        add("wait", "Wake CPU workers on completion", {WAIT: "1"})
    if overlap and (mode == "thorough" or not wait):
        add("overlap", "Overlap staged transfers with CPU experts", {OVERLAP: "1"})
    # Compare Pascal's X8 trunk prefill (upstream 0.2.44) with this build's
    # X16 default. Never change the expert quantization or the user's override.
    if mode == "thorough" and ctx.facts.get("ncx_pascal") and "NCX_PP_X16" not in fixed:
        # Measure the complete policy. A prompt-only win should never displace
        # faster decode by comparing two different metrics.
        switches = {**(candidates[0].env if candidates else {}), "NCX_PP_X16": "0"}
        add("trunk_x8", "Try eight-row Pascal prefill with CPU scheduling", switches)
    return candidates
