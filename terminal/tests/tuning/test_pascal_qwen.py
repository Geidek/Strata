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

    def _auto_ctx(self):
        from strata_control.tune_session import parse_facts
        log = """strata generate: layer split across 2 GPUs: CUDA0, then CUDA1 (split auto)
strata generate: layer split auto: CUDA0 20 SMs at 1.82 GHz -> 1.99 ms per layer, 3.26 GiB free before its session carve
strata generate: layer split auto: CUDA1 28 SMs at 1.65 GHz -> 1.57 ms per layer, 7.79 GiB free before its session carve
strata generate: GPU 0: NVIDIA GeForce GTX 1080, compute capability 6.1
strata generate: resident RAM mode: 13.64 GiB of experts in RAM
strata serve: layer split: layers 0-9 (CUDA0), 10-39 (CUDA1), one hand-off per window
strata serve: lend sizing: the prompt path borrows 1636 slots (ring 96 slots at chunk 4096), 1636 of them keep their experts in RAM too"""
        return replace(self.ctx, facts=parse_facts(log), allow_placement=True, engine_flags=["--layer-split"],
                       base_args=[*self.ctx.base_args, "--expert-profile", "rank.bin", "--vision", "--max-context", "262144"])

    def test_propose_cost_based_splits_only_with_permission_and_live_auto(self):
        ctx = self._auto_ctx()
        self.assertIn("--layer-split", tune_knobs.arm_flags())
        planned, _ = tune_knobs.plan_arms(ctx)
        self.assertEqual([p.args for p in planned], [{"--layer-split": 16}, {"--layer-split": 12}])
        self.assertEqual(tune_knobs.answer_class(planned[0].args), ("placement", ["--layer-split"]))
        # Reversed timing should move the trial towards the first card.
        other = replace(ctx, facts={**ctx.facts, "qwen_ms_per_layer": [1.57, 1.99], "qwen_cut": 18})
        self.assertEqual([p.args["--layer-split"] for p in tune_knobs.plan_arms(other)[0]], [24, 20])
        for live, expected in ((10, [16, 12]), (11, [16]), (12, [16]), (16, []), (22, [16, 20]), (25, [])):
            with self.subTest(live=live):
                current = replace(ctx, facts={**ctx.facts, "qwen_cut": live})
                self.assertEqual([p.args["--layer-split"] for p in tune_knobs.plan_arms(current)[0]], expected)
        remaining, _ = tune_knobs.plan_arms(ctx, history_bad={"qwen_split_at_16"})
        self.assertEqual([p.args for p in remaining], [{"--layer-split": 12}])
        for cfg in (replace(ctx, allow_placement=False), replace(ctx, engine_flags=[]), replace(ctx, work_profile=True),
                    replace(ctx, gpu_count=1), replace(ctx, backend="hip"),
                    replace(ctx, facts={**ctx.facts, "qwen_cut": 16}),
                    replace(ctx, facts={**ctx.facts, "qwen_ms_per_layer": None}),
                    replace(ctx, base_args=[*ctx.base_args, "--layer-split", "14"]),
                    replace(ctx, base_args=[*ctx.base_args, "--layer-split=14"])):
            with self.subTest(cfg=cfg):
                self.assertFalse(any("--layer-split" in p.args for p in tune_knobs.plan_arms(cfg)[0]))

    def test_tuner_requires_observed_cut_and_measured_gain(self):
        from contextlib import contextmanager
        from strata_control import autotune
        from tests.tuning.stub_session import FakeClock, StubSession, flag

        for actual, speed, prompt, expected in ((10, 70, 1000, False), (16, 55, 1000, False),
                                                (16, 70, 920, False), (16, 70, 1000, True)):
            with self.subTest(actual=actual, speed=speed, prompt=prompt):
                ctx = self._auto_ctx()
                clock = FakeClock()

                class SplitSession(StubSession):
                    @contextmanager
                    def engine(self, args, env, pre_start=None):
                        with super().engine(args, env, pre_start) as eng:
                            if flag(args, "--layer-split"):
                                eng.facts["qwen_cut"] = actual
                            yield eng

                session = SplitSession(model=lambda args, env, tune: speed if flag(args, "--layer-split") else 60,
                                       pp=lambda args, env: prompt if flag(args, "--layer-split") else 1000,
                                       facts=ctx.facts, clock=clock, noise=0)
                opts = autotune.Options(allow_placement=True, per_request=False)
                result = autotune.Tuner(session, ctx.base_args, {}, ctx, opts, clock=clock, sleep=clock.sleep,
                                        system=session.system, total_ram_mib=32000, total_vram_mib=19000, quiet=lambda: None).run()
                self.assertEqual(result.settings["args"], {"--layer-split": 16} if expected else {})
                if expected:
                    self.assertEqual(result.answers["class"], "placement")
                    self.assertEqual(result.faster_pairs, 2)
                    self.assertNotIn("--layer-split", ctx.base_args)
                if prompt == 920:
                    from strata_cli.launch.runner import tune_words
                    word, detail = tune_words(vars(result))
                    self.assertEqual(word, "kept current split")
                    self.assertIn("8.0% slower", detail)
                if actual != 16:
                    self.assertTrue(any(t["status"] == "UNSUPPORTED" for t in result.trials))

    def test_select_intermediate_cut_when_larger_move_slows_prompt_reading(self):
        from contextlib import contextmanager
        from strata_control import autotune
        from tests.tuning.stub_session import FakeClock, StubSession, flag

        class SplitSession(StubSession):
            @contextmanager
            def engine(self, args, env, pre_start=None):
                with super().engine(args, env, pre_start) as eng:
                    eng.facts["qwen_cut"] = int(flag(args, "--layer-split") or 10)
                    yield eng

        ctx = self._auto_ctx()
        clock = FakeClock()
        session = SplitSession(model=lambda args, env, tune: {"16": 66, "12": 63}.get(flag(args, "--layer-split"), 59),
                               pp=lambda args, env: 630 if flag(args, "--layer-split") == "16" else 660,
                               facts=ctx.facts, clock=clock, noise=0)
        opts = autotune.Options(allow_placement=True, per_request=False)
        result = autotune.Tuner(session, ctx.base_args, {}, ctx, opts, clock=clock, sleep=clock.sleep,
                                system=session.system, total_ram_mib=32000, total_vram_mib=19000, quiet=lambda: None).run()
        self.assertEqual(result.settings, {"args": {"--layer-split": 12}, "env": {}, "per_request": {}})
        self.assertEqual(result.faster_pairs, 2)
        self.assertEqual(result.answers["class"], "placement")
        self.assertEqual(result.runs, 7)
