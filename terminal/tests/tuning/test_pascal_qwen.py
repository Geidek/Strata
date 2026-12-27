import unittest
from dataclasses import replace
from unittest import mock

from strata_control import tune_knobs, tune_pascal


@mock.patch.object(tune_pascal.sys, "platform", "win32")
@mock.patch.dict(tune_pascal.os.environ, {}, clear=True)
class QwenSplitCommitTest(unittest.TestCase):
    def setUp(self):
        self.ctx = tune_knobs.Context(
            gpu_count=2, base_args=["--native", "trunk40.gguf", "--ple-gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"],
            facts={"split_commit_supported": True, "split_lend": True},
            fixed_env={tune_knobs.HEADROOM: "4", tune_knobs.PIN: "0", tune_knobs.LEND: "80"},
        )

    def test_trial_changes_only_commit_scheduling(self):
        for mode in ("quick", "thorough"):
            arm, = tune_pascal.qwen_split_arms(self.ctx, mode)
            self.assertEqual(arm.answer, "exact")
            self.assertEqual(arm.env, {tune_pascal.SPLIT_COMMIT_ASYNC: "1"})
            self.assertEqual(arm.set_args, {})

    def test_needs_supported_solo_qwen_cuda_split(self):
        ineligible = (
            replace(self.ctx, gpu_count=1),
            replace(self.ctx, backend="hip"),
            replace(self.ctx, base_args=["--native", "another-model.gguf"]),
            replace(self.ctx, facts={"split_commit_supported": True}),
            replace(self.ctx, facts={"split_lend": True}),
            replace(self.ctx, facts={**self.ctx.facts, "batch_slots": 2}),
        )
        for ctx in ineligible:
            with self.subTest(ctx=ctx):
                self.assertEqual(tune_pascal.qwen_split_arms(ctx, "quick"), [])
        for args in (["--batch", "2"], ["--slots=2"], ["--parallel", "2"], ["--split-device", "0"]):
            with self.subTest(args=args):
                ctx = replace(self.ctx, base_args=[*self.ctx.base_args, *args])
                self.assertEqual(tune_pascal.qwen_split_arms(ctx, "quick"), [])
        with mock.patch.object(tune_pascal.sys, "platform", "linux"):
            self.assertEqual(tune_pascal.qwen_split_arms(self.ctx, "quick"), [])

    def test_does_not_override_explicit_async_or_sync(self):
        for name in (tune_pascal.SPLIT_COMMIT_ASYNC, "STRATA_COMMIT_SYNC"):
            with self.subTest(name=name):
                ctx = replace(self.ctx, fixed_env={**self.ctx.fixed_env, name.lower(): "0"})
                self.assertEqual(tune_pascal.qwen_split_arms(ctx, "quick"), [])
                with mock.patch.dict(tune_pascal.os.environ, {name: "0"}):
                    self.assertEqual(tune_pascal.qwen_split_arms(self.ctx, "quick"), [])
