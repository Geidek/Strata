"""Decode trials for the Windows Qwen4 CUDA layer split."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from strata_control.tune_knobs import Arm, Context


SPLIT_COMMIT_ASYNC = "STRATA_SPLIT_COMMIT_ASYNC"
SLOT_LIMIT = "STRATA_SPLIT_SLOT_LIMIT"


def slot_trials(ctx: Context) -> bool:
    from strata_control.qwen4_family import build_of_model_name
    from strata_control.tune_knobs import _current

    return ("split_slots" in ctx.capabilities and ctx.allow_placement and sys.platform == "win32"
            and ctx.backend == "cuda" and ctx.family == "flash-next" and ctx.gpu_count == 2
            and build_of_model_name(ctx.model_name) == "UD-Q4_K_XL" and not ctx.work_profile
            and SLOT_LIMIT not in os.environ and SLOT_LIMIT not in {k.upper() for k in ctx.fixed_env}
            and "--expert-profile" in ctx.base_args and _current(ctx.base_args, "--expert-cache") == "auto"
            and not any(a.partition("=")[0] in ("--expert-cache-per-layer", "--batch", "--parallel",
                                                 "--slots", "--split-device") for a in ctx.base_args))


def slots_match(facts, env):
    limit = env.get(SLOT_LIMIT)
    return not limit or facts.get("qwen_slot_limit") == facts.get("qwen_slots") == limit


def qwen_split_arms(ctx: Context, mode: str) -> list[Arm]:
    """Measure layer placement separately from asynchronous commits."""
    from strata_control.qwen4_family import build_of_model_name, is_qwen4_model_path
    from strata_control.tune_knobs import Arm, _current

    facts = ctx.facts
    if (sys.platform != "win32" or ctx.backend != "cuda" or ctx.family != "flash-next" or ctx.gpu_count != 2
            or not facts.get("split_lend") or facts.get("batch_slots", 0) > 0):
        return []
    if not any(is_qwen4_model_path(_current(ctx.base_args, flag)) for flag in ("--ple-gguf", "--native", "--model")):
        return []
    if any(arg.partition("=")[0] in ("--batch", "--slots", "--parallel", "--split-device") for arg in ctx.base_args):
        return []
    arms = []
    fixed = {name.upper() for name in ctx.fixed_env} | set(os.environ)
    # The automatic planner may fill every expert of the first few layers on
    # CUDA0, leaving the other card with most of the cache misses. Compare
    # a cost-based boundary rounded to four layers, plus an intermediate
    # boundary when there is room. A smaller move may keep prompt throughput
    # while still allowing both GPUs to cache frequently used experts.
    kernel_args = {}
    costs = facts.get("qwen_ms_per_layer")
    if (costs and SLOT_LIMIT not in fixed and ctx.goal == "speed" and not ctx.work_profile and facts.get("resident_ram")
            and "--expert-profile" in ctx.base_args
            and not any(a.partition("=")[0] in ("--layer-split", "--split-skip-if-fits") for a in ctx.base_args)):
        live = facts["qwen_cut"]
        ideal = 40 * costs[1] / sum(costs)
        target = 4 * round(ideal / 4)
        distance = abs(target - live)
        if 12 <= target <= 24 and 4 <= distance <= 8:
            cuts = [target]
            if ctx.allow_placement:
                kernel_args = {"--layer-split": target}
            # A four-layer grid can miss the cost estimate by two full
            # layers. Only spend the extra trial on an eligible XL split.
            refine = (ctx.allow_placement and ctx.use in ("chat", "input", "balanced") and ctx.context_tokens >= 65536
                      and 0 < ctx.vram_mib < 24000 and build_of_model_name(ctx.model_name) == "UD-Q4_K_XL")
            if refine:
                nearby = 2 * round(ideal / 2)
                if 12 <= nearby <= 24 and nearby not in (live, target):
                    cuts.append(nearby)
            if distance >= 6:
                between = target + (4 if live > target else -4)
                if 12 <= between <= 24:
                    cuts.append(between)
            if refine and mode == "thorough":
                for neighbor in (target - 2, target + 2):
                    if 12 <= neighbor <= 24 and neighbor != live and neighbor not in cuts:
                        cuts.append(neighbor)
            for cut in cuts:
                arms.append(Arm(f"qwen_split_at_{cut}", f"Run {cut} layers on the first GPU and {40 - cut} on the second",
                                "placement", {"--layer-split": cut}, classes=("A", "B", "C"), backends=("cuda",)))

            # The generated --spec 2 is replaced by the MTP sidecar at
            # startup. Compare only against a verified three-token window.
            if (refine and mode == "thorough" and facts.get("qwen_spec") == 3 and not ctx.fixed_spec
                    and not any(a.partition("=")[0] in ("--mtp-max-t", "--spec-long-ctx") for a in ctx.base_args)):
                arms.append(Arm(f"qwen_split_at_{target}_spec4", f"Run {target} layers on the first GPU and verify four tokens",
                                "placement", {"--layer-split": target, "--spec": 4}, classes=("A", "B", "C"), backends=("cuda",)))

            # Measure the upload path at the same estimated cut as the
            # plain placement trial. A manual copy policy takes precedence.
            if (refine and mode == "thorough" and "split_bounce" in ctx.capabilities and facts.get("qwen_pageable")
                    and not {"STRATA_SPLIT_BOUNCE", "STRATA_ADAPT_ASYNC", "STRATA_EXCHANGE_ROTATE"} & fixed
                    and not any(a.partition("=")[0] in ("--adapt-async", "--pipeline-windows") for a in ctx.base_args)):
                arms.append(Arm(f"qwen_split_at_{target}_bounce", f"Run {target} layers on the first GPU and stage expert uploads",
                                "placement", {"--layer-split": target}, env={"STRATA_SPLIT_BOUNCE": "1"},
                                classes=("A", "B", "C"), backends=("cuda",)))

    # Pair the kernel with the same candidate cut as the ordinary XL split.
    # A fixed split, or disabling placement trials, leaves the current cut alone.
    if ("pascal_gu128" in ctx.capabilities and facts.get("qwen_pascal") and ctx.goal == "speed"
            and build_of_model_name(ctx.model_name) == "UD-Q4_K_XL"
            and not {"STRATA_GU_NT512", "STRATA_PASCAL_GU128", "STRATA_EXP_MODE"} & fixed):
        arms.append(Arm("qwen_pascal_gu128", "Use 128 threads for Pascal DP4A gate and up projections",
                        "placement" if kernel_args else "exact", kernel_args, env={"STRATA_PASCAL_GU128": "1"},
                        classes=("A", "B", "C"), backends=("cuda",)))

        # Compare with GU128 at the same cut. A short-window trial requires
        # active speculation and cannot displace an explicit dispatch choice.
        if mode == "thorough" and "pascal_verify" in ctx.capabilities:
            def trial(key, label, switch):
                arms.append(Arm("qwen_pascal_" + key, label, "placement" if kernel_args else "exact",
                                kernel_args, env={"STRATA_PASCAL_GU128": "1", switch: "1"},
                                classes=("A", "B", "C"), backends=("cuda",)))

            if "STRATA_PASCAL_DOWN512" not in fixed:
                trial("down512", "Specialize Q5_K and Q6_K down projections for 512 values", "STRATA_PASCAL_DOWN512")
            if (facts.get("qwen_spec") in (1, 2, 3) and not
                    {"STRATA_PASCAL_VERIFY", "STRATA_FUSE_WAIT", "STRATA_FUSE_HITS", "STRATA_ZERO_COPY_COMBINE"} & fixed):
                trial("verify", "Fuse the CPU row wait and GPU hit addition in short verify windows", "STRATA_PASCAL_VERIFY")

    # The engine checks for presence of STRATA_COMMIT_SYNC, including an explicit "0".
    if facts.get("split_commit_supported") and not {SPLIT_COMMIT_ASYNC, "STRATA_COMMIT_SYNC"} & fixed:
        arms.append(Arm("qwen_split_commit_async", "Overlap decode commits across both GPUs", "exact",
                        env={SPLIT_COMMIT_ASYNC: "1"}, classes=("A", "B", "C"), backends=("cuda",)))
    return arms
