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


PIN = "NCX_PIN_LIMIT_GIB"
ITEMS = "NCX_CPU_ITEMS"
READERS = "NCX_PP_READERS"
TMAX = "NCX_TMAX"
WORKSPACE = "NCX_PEER_WORKSPACE"
PREFILL_BATCHES = ("1536", "2048", "4096")
CAP = "NCX_CPU_MAX_PAGEABLE"
PROMO = "NCX_PROMO_BUDGET"
PACKET = "NCX_PEER_PACKET"
EARLY = "NCX_PEER_EARLY"
HISTORY = "NCX_PEER_HISTORY"
PEER_TRIALS = (PACKET, EARLY, HISTORY)
# Only these single-setting trials can extend the complete router schedule.
STAGED = ({WORKSPACE: "4096"}, *({TMAX: size} for size in PREFILL_BATCHES), {ITEMS: "2"}, {READERS: "6"}, *({k: "1"} for k in PEER_TRIALS),
          {PIN: "4"}, {PIN: "2"}, {PIN: "1"}, {CAP: "2"}, {PROMO: "1"})


def _recorded_routes(fixed):
    # This is only a cheap preflight. The engine validates the model key,
    # complete per-layer counts and pack profile before announcing use.
    root = fixed.get("NCX_RAM_HISTORY_DIR", os.environ.get("LOCALAPPDATA"))
    if not root or not Path(root).is_absolute():
        return False
    try:
        folder = Path(root) / "Strata" / "expert-history"
        return any(f.stat().st_size == 28 * 512 * 2 for f in folder.glob("routes-v1-*.bin"))
    except OSError:
        return False


def _staged_trials(ctx, mode, fixed, router, add):
    # Compare one change at a time against the same staged schedule.
    # Only propose experiments with a known Windows CPU miss policy.
    if ("ncx_staging" in ctx.capabilities and worker_policy_matches(ctx.facts, 6)
            and ctx.logical_threads == 12 and not ctx.hybrid_cpu
            and ctx.facts.get("ncx_promo_budget") == 3
            and not any(k in fixed for k in (*WORKER_ENV, PROMO, "NCX_ASYNC_PROMO"))
            and not any(a.partition("=")[0] == "--cpu-experts" for a in ctx.base_args)):
        # Peer-pool prefill uses the per-device workspace (Tmax).
        # A larger workspace displaces experts on both cards. Compare complete
        # policies under the selected tuning priority.
        if (mode == "thorough" and "ncx_batch" in ctx.capabilities and ctx.allow_placement
                and ctx.context_tokens >= 8192 and ctx.facts.get("ncx_tmax") == 1024
                and TMAX not in fixed and WORKSPACE not in fixed
                and not any(a.partition("=")[0] == "--tmax" for a in ctx.base_args)):
            if ("ncx_workspace" in ctx.capabilities and
                    not any(k in fixed for k in ("NCX_PP_CHUNK", "NCX_PP_STAGE", "NCX_PP_FRAC", "NCX_GROUPED_DP4A"))):
                add("workspace", "Borrow expert slots for 4096-token prompts and restore them for output",
                    {**router, WORKSPACE: "4096"}, "placement")
            for size in PREFILL_BATCHES:
                add("batch" + size, f"Read prompts in blocks of {size} tokens",
                    {**router, TMAX: size}, "placement")
        if ITEMS not in fixed:
            add("rows", "Use larger CPU row blocks for expert misses", {**router, ITEMS: "2"})
        if mode == "thorough":
            if "ncx_peer_trials" in ctx.capabilities and not any(k in fixed for k in (*PEER_TRIALS, CPU_FIRST)):
                add("packet", "Transfer the latent vector and router IDs together", {**router, PACKET: "1"})
                add("early", "Submit CPU misses before the shared expert", {**router, EARLY: "1"})
                if ctx.allow_placement and _recorded_routes(fixed):
                    add("history", "Place experts using recorded routing frequencies", {**router, HISTORY: "1"}, "placement")
            if READERS not in fixed and "NCX_PP_READAHEAD" not in fixed:
                add("readers", "Preload experts with six readers", {**router, READERS: "6"})
            if (ctx.facts.get("ncx_pageable_vision") and PIN not in fixed
                    and not any(k in fixed for k in RAM_OVERRIDES)
                    and not any(a.partition("=")[0] == "--ram-gib" for a in ctx.base_args)):
                for cap in ("4", "2", "1"):
                    if ctx.facts.get("ncx_pageable_gib", 0) > int(cap):
                        add("pin" + cap, f"Lock up to {cap} GiB of expert copies",
                            {**router, PIN: cap}, "placement")
            if ctx.facts.get("ncx_pageable_gib", 0) > 0:
                add("promo1", "Promote at most one CPU expert per layer",
                    {**router, PROMO: "1"}, "placement")
                add("spill2", "Send misses beyond two pageable CPU experts to the GPU",
                    {**router, CAP: "2"}, "placement")


def staged_trial(env):
    return ROUTER in env and any(k in env for k in (WORKSPACE, TMAX, ITEMS, READERS, PIN, CAP, PROMO, *PEER_TRIALS))


def staged_policy_matches(facts, env):
    """A failed lock or an ignored setting must never win under the requested name."""
    if not any(k in env for k in (WORKSPACE, TMAX, ITEMS, READERS, PIN, CAP, PROMO, *PEER_TRIALS)):
        return True
    if not all(facts.get(k) for k in ("ncx_pascal", "ncx_staged_pool", "ncx_cpu", "ncx_async_promo")):
        return False
    if WORKSPACE in env and (env[WORKSPACE] != "4096" or TMAX in env
                             or facts.get("ncx_tmax") != 1024 or not facts.get("ncx_workspace")):
        return False
    if TMAX in env and (env[TMAX] not in PREFILL_BATCHES or facts.get("ncx_tmax") != int(env[TMAX])):
        return False
    if PIN in env and (abs(facts.get("ncx_pin_gib", -1) - int(env[PIN])) > 0.01
                       or facts.get("ncx_pageable_gib", 0) <= 0):
        return False
    if ITEMS in env and facts.get("ncx_cpu_items") != int(env[ITEMS]):
        return False
    if CAP in env and facts.get("ncx_cpu_caps") != [12, int(env[CAP])]:
        return False
    return PROMO not in env or facts.get("ncx_promo_budget") == int(env[PROMO])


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
    if ROUTER in env:
        extra = {k: v for k, v in env.items() if k not in (WAIT, OVERLAP, ROUTER, RAM_KEEP)}
        if extra and extra not in STAGED:
            return False
        env = {k: v for k, v in env.items() if k not in extra}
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

    def add(key, label, env, answer="exact"):
        if keep and (WAIT in env or OVERLAP in env):
            env = {**env, RAM_KEEP: keep}
            label += f" (reserve {keep} GiB before loading pageable experts)"
        candidates.append(Arm("ncx_" + key, label, answer, env=env, families=("nemochonk",),
                              backends=("cuda",), classes=("A", "B", "C")))

    if wait and overlap:
        add("wait_overlap", "Wake CPU workers on completion and overlap both GPUs", {WAIT: "1", OVERLAP: "1"})
        if ctx.facts.get("ncx_pascal"):
            if "ncx_router" in ctx.capabilities and ROUTER not in fixed and fixed.get(CPU_FIRST) != "1":
                router = {WAIT: "1", OVERLAP: "1", ROUTER: "1"}
                add("router", "Queue the mixer and shared expert before waiting for router IDs", router)
                _staged_trials(ctx, mode, fixed, router, add)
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
