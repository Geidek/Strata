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

    def _run_xl_tradeoff(self, *, mode="quick", model_name="qwen4-35b-a3b-ud-q4_k_xl", decode=1.10,
                         pp4k=0.95, pp16k=1.0, missing=None, allow_placement=True):
        from contextlib import contextmanager
        from strata_control import autotune
        from tests.tuning.stub_session import FakeClock, StubSession, flag

        ctx = replace(self._auto_ctx(), model_name=model_name, context_tokens=262144,
                      allow_placement=allow_placement)
        clock = FakeClock()

        class SplitSession(StubSession):
            @contextmanager
            def engine(self, args, env, pre_start=None):
                with super().engine(args, env, pre_start) as eng:
                    cut = flag(args, "--layer-split")
                    eng.facts["qwen_cut"] = int(cut) if cut else 10
                    measure = eng.measure

                    def measured(spec):
                        result = measure(spec)
                        if cut == "16":
                            result.pp_tok_s = 1000 * pp4k
                            if missing == "candidate_4k":
                                result.pp_tok_s = None
                        elif not cut and missing == "base_4k":
                            result.pp_tok_s = None
                        if spec.long_tokens:
                            result.pp_long_tok_s = 1000 * (pp16k if cut == "16" else 1.0)
                            if cut == "16" and missing == "candidate_16k":
                                result.pp_long_tok_s = None
                            elif not cut and missing == "base_16k":
                                result.pp_long_tok_s = None
                        return result

                    eng.measure = measured
                    yield eng

        session = SplitSession(
            model=lambda args, env, tune: 60 * (decode if flag(args, "--layer-split") == "16" else 1.0),
            pp=lambda args, env: 1000 * (pp4k if flag(args, "--layer-split") == "16" else 1.0),
            facts=ctx.facts, clock=clock, noise=0,
        )
        opts = autotune.Options(mode=mode, allow_placement=allow_placement, per_request=False)
        return autotune.Tuner(session, ctx.base_args, {}, ctx, opts, clock=clock, sleep=clock.sleep,
                              system=session.system, total_ram_mib=32000, total_vram_mib=19000,
                              quiet=lambda: None).run()

    def test_quick_xl_split_allows_exact_five_percent_4k_tradeoff(self):
        result = self._run_xl_tradeoff()

        self.assertEqual(result.settings["args"], {"--layer-split": 16})
        self.assertEqual(result.answers["class"], "placement")
        self.assertEqual(result.chosen["long_tokens"], 16384)
        self.assertEqual(result.chosen["pp_tok_s"], 950.0)
        self.assertEqual(result.chosen["pp_long_tok_s"], 1000.0)

    def test_xl_split_tradeoff_exception_requires_its_exact_metrics_and_scope(self):
        rejected = (
            {"decode": 1.099},                 # paired decode median must reach 1.10
            {"pp16k": 0.999},                  # 16K throughput may not fall
            {"pp4k": 0.949},                   # 4K loss may not exceed 5%
            {"missing": "candidate_4k"},
            {"missing": "base_4k"},
            {"missing": "candidate_16k"},
            {"missing": "base_16k"},
            {"model_name": "qwen4-35b-a3b-ud-iq4_xs"},  # other quants keep the 2% gate
            {"mode": "thorough"},              # 32K/96K prompts do not satisfy the 16K condition
            {"allow_placement": False},
        )
        for kwargs in rejected:
            with self.subTest(kwargs=kwargs):
                result = self._run_xl_tradeoff(**kwargs)
                self.assertEqual(result.settings["args"], {})

    def _xl_split_ctx(self):
        return replace(
            self._auto_ctx(),
            model_name="qwen4-35b-a3b-ud-q4_k_xl",
            context_tokens=65536,
            vram_mib=8192,
            allow_placement=True,
        )

    def test_limit_needs_final_split_counts_and_engine_acknowledgement(self):
        from strata_control.tune_session import parse_facts
        log = """strata generate: split slot limits 16:2447:2591
strata generate: expert cache 2447 slots, ready
strata generate: layer split: CUDA1 runs layers 16-39, expert cache 2591 slots
strata serve: layer split: layers 0-15 (CUDA0), 16-39 (CUDA1), one hand-off per window"""
        env = {tune_pascal.SLOT_LIMIT: "16:2447:2591"}
        self.assertTrue(tune_pascal.slots_match(parse_facts(log), env))
        for changed in (log.replace("limits", "ignored"), log.replace("2447 slots", "2010 slots"),
                        log.replace("16-39, expert", "17-39, expert"), log.replace("2591 slots", "9999 slots")):
            self.assertFalse(tune_pascal.slots_match(parse_facts(changed), env))

    def test_limit_is_learned_per_split_and_only_saved_after_confirmed_replay(self):
        from contextlib import contextmanager
        from strata_control import autotune
        from tests.tuning.stub_session import FakeClock, StubSession, flag

        key = tune_pascal.SLOT_LIMIT
        base = self._xl_split_ctx()
        ctx = replace(base, capabilities=frozenset({"split_slots"}), base_args=base.base_args + ["--expert-cache", "auto"])
        self.assertTrue(tune_pascal.slot_trials(ctx))
        for other in (base, replace(ctx, allow_placement=False), replace(ctx, fixed_env={key: "10:1:2"}),
                      replace(ctx, base_args=ctx.base_args[:-1] + ["2200"]), replace(ctx, capabilities=frozenset())):
            self.assertFalse(tune_pascal.slot_trials(other))

        for mode in ("ok", "missing", "smaller", "low"):
            clock = FakeClock()
            seen = []
            pairs = {10: "10:1800:2690", 12: "12:2000:2600", 16: "16:2447:2591", 18: "18:2450:2400"}

            class SplitSession(StubSession):
                @contextmanager
                def engine(self, args, env, pre_start=None):
                    with super().engine(args, env, pre_start) as eng:
                        cut = int(flag(args, "--layer-split") or 10)
                        limit = env.get(key)
                        seen.append((cut, limit))
                        eng.facts.update(qwen_cut=cut, qwen_slots=pairs[cut])
                        measure = eng.measure

                        def with_long_prompt(spec):
                            run = measure(spec)
                            run.pp_long_tok_s = 950
                            return run

                        eng.measure = with_long_prompt
                        if limit:
                            if cut != 16 or mode != "missing":
                                eng.facts["qwen_slot_limit"] = limit
                            if cut == 16 and mode == "smaller":
                                eng.facts["qwen_slots"] = "16:2446:2591"
                        yield eng

            session = SplitSession(model=lambda args, env, tune: 70 if str(flag(args, "--layer-split")) == "16" else 60,
                                   facts=ctx.facts, clock=clock, noise=0)
            if mode == "low":
                session.rss = lambda args, env: session.avail - 3408 if key in env and flag(args, "--layer-split") else 5000
            opts = autotune.Options(allow_placement=True, per_request=False, min_free_ram_mib=3584)
            r = autotune.Tuner(session, ctx.base_args, {}, ctx, opts, clock=clock, sleep=clock.sleep,
                               system=session.system, total_ram_mib=32000, total_vram_mib=19000, quiet=lambda: None).run()
            self.assertIn((16, None), seen)
            self.assertIn((16, pairs[16]), seen)
            self.assertTrue(all(limit is None or limit == pairs[cut] for cut, limit in seen))
            self.assertEqual(r.settings["env"].get(key), pairs[16] if mode == "ok" else None, mode)
            self.assertEqual(r.settings["args"], {"--layer-split": 16} if mode == "ok" else {}, mode)

    def _planned_split_cuts(self, ctx, mode="quick"):
        planned, _ = tune_knobs.plan_arms(ctx, mode=mode)
        return [p.args["--layer-split"] for p in planned
                if "--layer-split" in p.args and "--spec" not in p.args]

    def test_xl_joint_window_needs_live_support_and_no_user_override(self):
        from strata_control import autotune, presets

        base = self._xl_split_ctx()
        ctx = replace(base, engine_flags=["--layer-split", "--spec"],
                      facts={**base.facts, "qwen_spec": 3}, base_args=[*base.base_args, "--spec", "2"])

        def joint(c, mode="thorough"):
            return [p.args for p in tune_knobs.plan_arms(c, mode=mode)[0]
                    if "--layer-split" in p.args and "--spec" in p.args]

        self.assertEqual(joint(ctx), [{"--layer-split": 16, "--spec": 4}])
        self.assertEqual(joint(ctx, "quick"), [])
        for other in (base, replace(ctx, fixed_spec=True), replace(ctx, engine_flags=["--layer-split"]),
                      replace(ctx, facts={**ctx.facts, "qwen_spec": 4}),
                      replace(ctx, base_args=[*ctx.base_args, "--mtp-max-t", "3"])):
            self.assertEqual(joint(other), [])
        generated = {"args": ctx.base_args, "args_written": ctx.base_args}
        for manual in (dict(generated, args=[*ctx.base_args[:-1], "3"]),
                       {"args": ctx.base_args, "user_args": ["--spec=3"]}):
            self.assertNotEqual(presets.memory_policy(generated), presets.memory_policy(manual))
            self.assertTrue(autotune.context_from_config(
                manual, engine_backend="cuda", opts=autotune.Options(), system={"gpus": []}).fixed_spec)

    def test_joint_window_must_be_live_and_only_winning_flags_are_reported(self):
        from contextlib import contextmanager
        from strata_control import autotune
        from tests.tuning.stub_session import FakeClock, StubSession, flag

        base = self._xl_split_ctx()
        for live, speed, chosen in ((3, 80, False), (4, 68, False), (4, 80, True)):
            with self.subTest(live=live, speed=speed):
                ctx = replace(base, engine_flags=["--layer-split", "--spec"],
                              facts={**base.facts, "qwen_spec": 3}, base_args=[*base.base_args, "--spec", "2"])
                clock = FakeClock()

                class SplitSession(StubSession):
                    @contextmanager
                    def engine(self, args, env, pre_start=None):
                        with super().engine(args, env, pre_start) as eng:
                            eng.facts["qwen_cut"] = int(flag(args, "--layer-split") or 10)
                            if flag(args, "--spec") == "4":
                                eng.facts["qwen_spec"] = live
                            measure = eng.measure

                            def measured(spec):
                                return replace(measure(spec), pp_long_tok_s=1000)

                            eng.measure = measured
                            yield eng

                def rate(args, env, tune):
                    if flag(args, "--spec") == "4":
                        return speed
                    return 70 if flag(args, "--layer-split") == "16" else 60

                session = SplitSession(model=rate, facts=ctx.facts, clock=clock, noise=0)
                opts = autotune.Options(mode="thorough", allow_placement=True, per_request=False)
                result = autotune.Tuner(session, ctx.base_args, {}, ctx, opts, clock=clock, sleep=clock.sleep,
                                        system=session.system, quiet=lambda: None).run()
                expected = {"--layer-split": 16, "--spec": 4} if chosen else {"--layer-split": 16}
                self.assertEqual(result.settings["args"], expected)
                self.assertEqual(result.answers["fields"], sorted(expected))

    def test_pascal_dp4a_keeps_manual_splits_and_respects_kernel_overrides(self):
        ctx = replace(self._xl_split_ctx(), capabilities=frozenset({"pascal_gu128"}))

        def kernels(c, mode="quick"):
            return [p for p in tune_knobs.plan_arms(c, mode=mode)[0] if "STRATA_PASCAL_GU128" in p.env]

        for mode in ("quick", "thorough"):
            trial, = kernels(ctx, mode)
            self.assertEqual(trial.args, {"--layer-split": 16})
            self.assertEqual(trial.arm.answer, "placement")
            self.assertEqual(trial.env, {"STRATA_PASCAL_GU128": "1"})
        for fixed in (replace(ctx, allow_placement=False),
                      replace(ctx, base_args=[*ctx.base_args, "--layer-split", "18"])):
            trial, = kernels(fixed)
            self.assertEqual(trial.args, {})
            self.assertEqual(trial.arm.answer, "exact")
        for key in ("STRATA_PASCAL_GU128", "STRATA_GU_NT512", "STRATA_EXP_MODE"):
            self.assertFalse(kernels(replace(ctx, fixed_env={key: "0"})))
            with mock.patch.dict(tune_pascal.os.environ, {key: "1"}):
                self.assertFalse(kernels(ctx))
        for excluded in (replace(ctx, capabilities=frozenset()), replace(ctx, model_name="qwen4-35b-a3b-iq4_xs"),
                         replace(ctx, facts={**ctx.facts, "qwen_pascal": False}), replace(ctx, gpu_count=1),
                         replace(ctx, backend="hip"), replace(ctx, goal="room")):
            self.assertFalse(kernels(excluded))

    def test_pascal_short_window_and_fixed_width_trials(self):
        from strata_control import autotune, presets

        base = self._xl_split_ctx()
        ctx = replace(base, capabilities=frozenset({"pascal_gu128", "pascal_verify"}),
                      facts={**base.facts, "qwen_spec": 3})

        def trials(c, mode="thorough"):
            return {p.arm.id: p for p in tune_knobs.plan_arms(c, mode=mode)[0]
                    if p.arm.id in ("qwen_pascal_down512", "qwen_pascal_verify")}

        self.assertFalse(trials(ctx, "quick"))
        self.assertFalse(trials(replace(ctx, capabilities=frozenset({"pascal_gu128"}))))
        self.assertFalse(trials(replace(ctx, fixed_env={"STRATA_GU_NT512": "0"})))
        for key in ("STRATA_PASCAL_DOWN512", "STRATA_PASCAL_VERIFY"):
            trial = trials(ctx)["qwen_" + key[7:].lower()]
            self.assertEqual(trial.env, {"STRATA_PASCAL_GU128": "1", key: "1"})
            self.assertEqual(trial.args, {"--layer-split": 16})
            self.assertEqual(trial.arm.answer, "placement")
            self.assertIn(key, autotune._FIRST_USE_MARKERS)
            self.assertNotEqual(presets.memory_policy({}), presets.memory_policy({"env": {key: "0"}}))
            self.assertFalse(any(key in t.env for t in trials(replace(ctx, fixed_env={key: "0"})).values()))
        for key in ("STRATA_FUSE_WAIT", "STRATA_FUSE_HITS", "STRATA_ZERO_COPY_COMBINE"):
            with mock.patch.dict(tune_pascal.os.environ, {key: "0"}):
                self.assertEqual(set(trials(ctx)), {"qwen_pascal_down512"})
        for spec in (0, 4, None):
            self.assertNotIn("qwen_pascal_verify", trials(replace(ctx, facts={**ctx.facts, "qwen_spec": spec})))
        for trial in trials(replace(ctx, allow_placement=False)).values():
            self.assertEqual(trial.args, {})
            self.assertEqual(trial.arm.answer, "exact")

    def test_pascal_dp4a_preset_respects_a_later_manual_kernel_choice(self):
        from strata_control import autotune, presets

        self.assertIn("STRATA_PASCAL_GU128", autotune._FIRST_USE_MARKERS)
        for key in ("STRATA_PASCAL_GU128", "STRATA_GU_NT512", "STRATA_EXP_MODE"):
            self.assertNotEqual(presets.memory_policy({}), presets.memory_policy({"env": {key: "0"}}))

    def test_pageable_split_uploads_require_a_supported_thorough_run(self):
        from strata_control.tune_session import parse_facts

        base = self._xl_split_ctx()
        facts = parse_facts("FileExpertSource: pageable resident cache complement ready: resident 13.31 GiB")
        ctx = replace(base, facts={**base.facts, "qwen_pageable": facts["qwen_pageable"]},
                      capabilities=frozenset({"split_bounce"}))

        def uploads(c, mode="thorough"):
            return [p.args for p in tune_knobs.plan_arms(c, mode=mode)[0] if "STRATA_SPLIT_BOUNCE" in p.env]

        self.assertEqual(uploads(ctx), [{"--layer-split": 16}])
        self.assertFalse(uploads(ctx, "quick"))
        for excluded in (replace(ctx, capabilities=frozenset()), replace(ctx, facts=base.facts),
                         replace(ctx, fixed_env={"STRATA_SPLIT_BOUNCE": "0"}), replace(ctx, allow_placement=False),
                         replace(ctx, base_args=[*ctx.base_args, "--adapt-async", "1"])):
            self.assertFalse(uploads(excluded))

    def test_xl_split_refinement_uses_two_layer_rounding(self):
        ctx = self._xl_split_ctx()

        # 8 GiB Pascal cards clear the normal floor for the 18-layer candidate.
        self.assertEqual(self._planned_split_cuts(ctx), [16, 18, 12])
        self.assertEqual(self._planned_split_cuts(ctx, mode="thorough"), [16, 18, 12, 14])

    def test_xl_split_refinement_keeps_the_live_cut_out(self):
        # A four-layer gap leaves no room for an intermediate four-layer step.
        base = self._xl_split_ctx()
        ctx = replace(base, facts={**base.facts, "qwen_cut": 20})
        self.assertEqual(self._planned_split_cuts(ctx), [16, 18])

    def test_xl_refinement_guards_keep_non_xl_and_short_context_plans(self):
        base = self._xl_split_ctx()
        for ctx in (
            replace(base, model_name="qwen4-35b-a3b-ud-iq4_xs"),
            replace(base, context_tokens=65535),
        ):
            with self.subTest(model=ctx.model_name, context=ctx.context_tokens):
                # The existing four-layer planner still applies; only the XL
                # two-layer refinement is gated by model and context.
                self.assertEqual(self._planned_split_cuts(ctx), [16, 12])

    def test_xl_split_candidates_need_placement_permission_and_live_auto(self):
        ctx = self._xl_split_ctx()
        self.assertEqual(self._planned_split_cuts(replace(ctx, allow_placement=False)), [])

        for explicit in (("--layer-split", "14"), ("--layer-split=14",)):
            with self.subTest(explicit=explicit):
                current = replace(ctx, base_args=[*ctx.base_args, *explicit])
                self.assertEqual(self._planned_split_cuts(current), [])
