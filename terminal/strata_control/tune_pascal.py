"""Decode trials for the Windows Qwen4 CUDA layer split."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from strata_control.tune_knobs import Arm, Context


SPLIT_COMMIT_ASYNC = "STRATA_SPLIT_COMMIT_ASYNC"


def qwen_split_arms(ctx: Context, mode: str) -> list[Arm]:
    """Offer the same commit work without serial host waits between physical stages."""
    from strata_control.qwen4_family import is_qwen4_model_path
    from strata_control.tune_knobs import Arm, _current

    facts = ctx.facts
    if (sys.platform != "win32" or ctx.backend != "cuda" or ctx.family != "flash-next" or ctx.gpu_count != 2
            or not facts.get("split_commit_supported") or not facts.get("split_lend") or facts.get("batch_slots", 0) > 0):
        return []
    if not any(is_qwen4_model_path(_current(ctx.base_args, flag)) for flag in ("--ple-gguf", "--native", "--model")):
        return []
    if any(arg.partition("=")[0] in ("--batch", "--slots", "--parallel", "--split-device") for arg in ctx.base_args):
        return []
    fixed = {name.upper() for name in ctx.fixed_env} | set(os.environ)
    # The engine checks for presence of STRATA_COMMIT_SYNC, including an explicit "0".
    if {SPLIT_COMMIT_ASYNC, "STRATA_COMMIT_SYNC"} & fixed:
        return []

    return [Arm("qwen_split_commit_async", "Overlap decode commits across both GPUs", "exact",
                env={SPLIT_COMMIT_ASYNC: "1"}, classes=("A", "B", "C"), backends=("cuda",))]
