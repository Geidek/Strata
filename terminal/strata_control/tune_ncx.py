"""NemoChonk scheduling trials. Placement, drafting and Vision stay as configured."""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import sys

WAIT = "NCX_CPU_ATOMIC_WAIT"
OVERLAP = "NCX_PEER_OVERLAP"
CPU_FIRST = "NCX_PEER_CPU_FIRST"
ROUTER = "NCX_PEER_ROUTER"
RAM_KEEP = "NCX_RAM_KEEP_GIB"
# Setting the worker count explicitly changes NCX's automatic miss policy. Keep
# both caps and admission at the measured six-thread values for this comparison.
WORKERS = "NCX_CPU_EXPERTS"
WORKER_ENV = {WORKERS: "8", "NCX_CPU_MAX_PINNED": "12", "NCX_CPU_MAX_PAGEABLE": "12", "NCX_CPU_ADMIT": "2"}

RAM_OVERRIDES = (RAM_KEEP, "NCX_PAGEABLE_RAM_GIB", "NCX_RAM_TOTAL_GIB", "STRATA_RAM_KEEP_GIB")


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
    if not isinstance(env, dict):
        return False
    for option in (CPU_FIRST, ROUTER):
        if option in env:
            if (env[option] != "1" or env.get(WAIT) != "1" or env.get(OVERLAP) != "1"
                    or set(env) - {WAIT, OVERLAP, option, RAM_KEEP}):
                return False
            env = {k: v for k, v in env.items() if k != option}
    if WORKERS in env:
        if env.get(WAIT) != "1" or env.get(OVERLAP) != "1" or any(env.get(k) != v for k, v in WORKER_ENV.items()):
            return False
        env = {k: v for k, v in env.items() if k not in WORKER_ENV}
    return (not settings.get("args") and not settings.get("per_request")
            and (RAM_KEEP not in env or (env[RAM_KEEP] in ("7", "8") and (WAIT in env or OVERLAP in env)))
            and all(k in (WAIT, OVERLAP, "NCX_PP_X16") and v in ("0", "1")
                    for k, v in env.items() if k != RAM_KEEP))


def worker_policy_matches(facts, threads: int) -> bool:
    """Match the actual NCX startup policy, even when an engine ignores a switch."""
    return (facts.get("ncx_cpu_threads") == threads and facts.get("ncx_cpu_admit") == 2
            and facts.get("ncx_cpu_caps") == [12, 12]
            and all(facts.get(k) for k in ("ncx_async_promo", "ncx_staged_pool", "ncx_pascal")))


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

    # Give the scheduled runs a safety margin when CPU Vision and a pageable
    # peer pool left less than 1 GiB above the measured free-RAM floor. NCX
    # subtracts this reserve from current availability each time it starts.
    spare = ctx.facts.get("ncx_free_margin_mib")
    keep = None
    if (ctx.gpu_count == 2 and "ncx_ram_keep" in ctx.capabilities and spare is not None and spare < 1024
            and all(ctx.facts.get(k) for k in ("ncx_pascal", "ncx_staged_pool", "ncx_pageable_vision"))
            and not any(k in fixed for k in RAM_OVERRIDES)
            and not any(a.partition("=")[0] == "--ram-gib" for a in ctx.base_args)):
        keep = "7" if spare >= 0 else "8"

    def add(key, label, env):
        if keep and (WAIT in env or OVERLAP in env):
            env = {**env, RAM_KEEP: keep}
            label += f" (reserve {keep} GiB before loading pageable experts)"
        candidates.append(Arm("ncx_" + key, label, "exact", env=env, families=("nemochonk",),
                              backends=("cuda",), classes=("A", "B", "C")))

    if wait and overlap:
        add("wait_overlap", "Wake CPU workers on completion and overlap both GPUs", {WAIT: "1", OVERLAP: "1"})
        if ctx.facts.get("ncx_pascal"):
            if "ncx_router" in ctx.capabilities and ROUTER not in fixed and fixed.get(CPU_FIRST) != "1":
                add("router", "Queue the mixer and shared expert before waiting for router IDs",
                    {WAIT: "1", OVERLAP: "1", ROUTER: "1"})
            if "ncx_cpu_first" in ctx.capabilities and CPU_FIRST not in fixed and fixed.get(ROUTER) != "1":
                add("cpu_first", "Start CPU misses before uploading the resident expert list",
                    {WAIT: "1", OVERLAP: "1", CPU_FIRST: "1"})
        if (mode == "thorough" and "ncx_workers" in ctx.capabilities
                and ctx.logical_threads == 12 and not ctx.hybrid_cpu
                and worker_policy_matches(ctx.facts, 6)
                and not any(k in fixed for k in WORKER_ENV)
                and not any(a.partition("=")[0] == "--cpu-experts" for a in ctx.base_args)):
            add("workers8", "Use eight CPU threads with the same expert placement",
                {WAIT: "1", OVERLAP: "1", **WORKER_ENV})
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
