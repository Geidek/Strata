"""Verify the settings the two Windows CUDA engines actually measure."""
import os
import tempfile
from unittest import TestCase, mock

from strata_control import autotune, presets, tune_knobs, tune_ncx
from strata_control.tune_session import parse_facts


LOG = """[ncx] ARCH GTX 1080 Ti: sm_61 -> class Pascal, table: GTX
[ncx] CPU experts: 6 threads (avx2), misses of decode steps are computed in place from RAM; promotion after 2 misses
[ncx] split miss policy: cpu_max_pinned=12 cpu_max_pageable=12 async_promo=on promo_budget=3 admit_margin=1.00
[ncx] experts: PEER-POOL (host-staged), GPU1 6.12 GiB + GPU0 POOL 3.86 GiB"""


@mock.patch.object(tune_ncx.sys, "platform", "win32")
class NanoTuning(TestCase):
    def setUp(self):
        self.cfg = {"family": "nemochonk", "gpu": [0, 1], "gpu_roles": {"0": "helper", "1": "main"},
                    "args": ["--model", "Compact.strata", "--vision", "Vision.strata",
                             "--vision-mode", "cpu", "--ctx", "262144"]}
        self.ctx = autotune.context_from_config(self.cfg, engine_backend="cuda", opts=autotune.Options(),
                                                system={"gpus": []})
        self.ctx.facts = parse_facts(LOG)
        self.ctx.capabilities = frozenset({"ncx"})

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_cpu_first_is_a_complete_opt_in_staged_pascal_trial(self):
        def trials(mode="thorough"):
            return [p.env for p in tune_knobs.plan_arms(self.ctx, mode=mode)[0] if tune_ncx.CPU_FIRST in p.env]

        self.assertFalse(trials())
        self.ctx.capabilities |= {"ncx_cpu_first"}
        env, = trials()
        self.assertEqual(trials("quick"), [env])
        self.assertEqual(env, {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", tune_ncx.CPU_FIRST: "1"})
        self.assertTrue(tune_ncx.scheduler_only({"env": env}))
        for invalid in ({tune_ncx.CPU_FIRST: "1"}, {**env, tune_ncx.WAIT: "0"}, {**env, **tune_ncx.WORKER_ENV}):
            self.assertFalse(tune_ncx.scheduler_only({"env": invalid}))
        self.ctx.fixed_env = {tune_ncx.CPU_FIRST: "0"}
        self.assertFalse(trials())
        self.ctx.fixed_env = {}
        self.ctx.facts["ncx_staged_pool"] = False
        self.assertFalse(trials())

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_router_wait_requires_staged_pascal_and_a_matching_engine(self):
        def trials(mode="quick"):
            return [arm.env for arm in tune_knobs.plan_arms(self.ctx, mode=mode)[0] if tune_ncx.ROUTER in arm.env]

        self.assertFalse(trials())
        self.ctx.capabilities |= {"ncx_router", "ncx_cpu_first"}
        env, = trials()
        self.assertEqual(trials("thorough"), [env])
        self.assertEqual(env, {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", tune_ncx.ROUTER: "1"})
        self.assertIn(tune_ncx.ROUTER, autotune._FIRST_USE_MARKERS)
        self.assertTrue(tune_ncx.scheduler_only({"env": env}))
        for invalid in ({tune_ncx.ROUTER: "1"}, {**env, tune_ncx.OVERLAP: "0"},
                        {**env, tune_ncx.CPU_FIRST: "1"}, {**env, **tune_ncx.WORKER_ENV}):
            self.assertFalse(tune_ncx.scheduler_only({"env": invalid}))
        for fixed in ({tune_ncx.ROUTER: "0"}, {tune_ncx.CPU_FIRST: "1"}, {tune_ncx.OVERLAP: "0"}):
            self.ctx.fixed_env = fixed
            self.assertFalse(trials())
        self.ctx.fixed_env = {}
        for fact in ("ncx_pascal", "ncx_staged_pool", "ncx_cpu"):
            with mock.patch.dict(self.ctx.facts, {fact: False}):
                self.assertFalse(trials())

    def test_only_score_paths_seen_during_measurement(self):
        from contextlib import contextmanager
        from tests.tuning.stub_session import FakeClock, StubSession

        class UploadSession(StubSession):
            @contextmanager
            def engine(self, args, env, pre_start=None):
                with super().engine(args, env, pre_start) as eng:
                    eng.log_text = lambda: self.log
                    yield eng

        for key, marker in autotune._FIRST_USE_MARKERS.items():
            for present in (False, True):
                clock = FakeClock()
                session = UploadSession(model=lambda *args: 20, clock=clock, noise=0, facts=parse_facts(LOG))
                session.log = marker if present else "ready"
                tuner = autotune.Tuner(session, self.ctx.base_args, {}, self.ctx, autotune.Options(),
                                       clock=clock, sleep=clock.sleep, system=session.system, quiet=lambda: None)
                run = tuner._run(self.ctx.base_args, {key: "1"}, tuner._spec(), "uploads")
                self.assertEqual(run.status, "PASS" if present else "UNSUPPORTED", (key, run.reason))

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_staged_trials_require_active_policy_and_placement_consent(self):
        ctx = self._worker_ctx()
        ctx.capabilities |= {"ncx_router", "ncx_staging"}
        ctx.facts = parse_facts(LOG + " + pinned RAM 0.00 GiB + pageable RAM 10.77 GiB\n[ncx] vision encoder on CPU: on")
        def plan(mode="thorough"):
            return {p.arm.id: p for p in tune_knobs.plan_arms(ctx, mode=mode)[0]}
        exact = plan()
        self.assertIn("ncx_rows", plan("quick"))
        self.assertNotIn("ncx_readers", plan("quick"))
        self.assertIn("ncx_readers", exact)
        ctx.allow_placement = True
        trials = plan()
        self.assertEqual(set(trials) - set(exact),
                         {"ncx_pin1", "ncx_pin2", "ncx_pin4", "ncx_spill2", "ncx_promo1"})
        for trial in trials.values():
            self.assertTrue(tune_ncx.scheduler_only({"env": trial.env}), trial)
        for key in ("ncx_pin4", "ncx_spill2", "ncx_promo1", "ncx_rows"):
            self.assertFalse(tune_ncx.staged_policy_matches(ctx.facts, trials[key].env))
        pinned = trials["ncx_pin4"].env
        for gib, ok in ((3.0, False), (4.0, True)):
            self.assertEqual(tune_ncx.staged_policy_matches({**ctx.facts, "ncx_pin_gib": gib}, pinned), ok)
        for bad in ({**pinned, tune_ncx.ITEMS: "2"}, {**pinned, tune_ncx.PIN: "8"},
                    {**pinned, tune_ncx.ROUTER: "0"}, {tune_ncx.PIN: "4"}):
            self.assertFalse(tune_ncx.scheduler_only({"env": bad}))
        ctx.fixed_env = {tune_ncx.ITEMS: "4", "NCX_PP_READAHEAD": "0"}
        ctx.base_args.append("--ram-gib=5")
        self.assertFalse(any({tune_ncx.ITEMS, tune_ncx.READERS, tune_ncx.PIN} & p.env.keys() for p in plan().values()))
        ctx.fixed_env = {}
        ctx.facts["ncx_cpu_caps"] = [12, 4]
        self.assertNotIn("ncx_spill2", plan())
        self.assertNotIn("ncx_rows", plan())

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_packet_early_and_history_require_real_staged_dispatch(self):
        from pathlib import Path
        ctx = self._worker_ctx()
        ctx.capabilities |= {"ncx_router", "ncx_staging", "ncx_peer_trials"}

        def trials(mode="thorough"):
            return {p.arm.id: p for p in tune_knobs.plan_arms(ctx, mode=mode)[0]
                    if set(p.env).intersection(tune_ncx.PEER_TRIALS)}

        self.assertFalse(trials("quick"))
        with tempfile.TemporaryDirectory() as root:
            ctx.fixed_env = {"NCX_RAM_HISTORY_DIR": root}
            f = Path(root) / "Strata" / "expert-history" / "routes-v1-123-0.bin"
            f.parent.mkdir(parents=True)
            f.write_bytes(bytes(28 * 512 * 2))
            self.assertEqual(set(trials()), {"ncx_packet", "ncx_early"})
            ctx.allow_placement = True
            candidates = trials()
            self.assertEqual(candidates["ncx_history"].arm.answer, "placement")
            f.write_bytes(b"short")
            self.assertNotIn("ncx_history", trials())
        for trial in candidates.values():
            env = trial.env
            self.assertTrue(tune_ncx.scheduler_only({"env": env}))
            self.assertTrue(tune_ncx.staged_trial(env))
            key, = set(env).intersection(tune_ncx.PEER_TRIALS)
            eng = mock.Mock()
            eng.log_text.return_value = autotune._FIRST_USE_MARKERS[tune_ncx.ROUTER]
            with self.assertRaises(autotune.StartFailed):
                autotune.verify_dispatch(eng, env)
            eng.log_text.return_value = autotune._FIRST_USE_MARKERS[key]
            if key != tune_ncx.EARLY:
                eng.log_text.return_value += autotune._FIRST_USE_MARKERS[tune_ncx.ROUTER]
            autotune.verify_dispatch(eng, env)
            ctx.fixed_env = {key: "0"}
            self.assertFalse(trials())
        ctx.fixed_env = {}
        ctx.facts["ncx_staged_pool"] = False
        self.assertFalse(trials())

    def test_recheck_rejects_failed_pin_and_missing_reader_path(self):
        from tests.tuning.stub_session import StubSession
        for extra in ({tune_ncx.PIN: "4"}, {tune_ncx.READERS: "6"}):
            env = {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", tune_ncx.ROUTER: "1", **extra}
            facts = parse_facts(LOG + " + pinned RAM 0.00 GiB + pageable RAM 10.77 GiB")
            session = StubSession(model=lambda *args: 21, facts=facts, noise=0)
            with mock.patch("tests.tuning.stub_session.StubEngine.log_text", create=True,
                            return_value=autotune._FIRST_USE_MARKERS[tune_ncx.ROUTER]):
                out = autotune.recheck(session, self.ctx.base_args, {"settings": {"env": env}}, ctx=self.ctx)
            self.assertEqual(out["verdict"], "retune")
            self.assertIn("UNSUPPORTED", out["reason"])

    def test_rows_and_promotion_log(self):
        facts = parse_facts(LOG.replace("promo_budget=3", "promo_budget=1") +
                            "\n[ncx] CPU row target: 2 items per thread")
        self.assertTrue(tune_ncx.staged_policy_matches(facts, {tune_ncx.ITEMS: "2"}))
        self.assertTrue(tune_ncx.staged_policy_matches(facts, {tune_ncx.PROMO: "1"}))
        self.assertFalse(tune_ncx.staged_policy_matches(facts, {tune_ncx.ITEMS: "4"}))

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_prefill_blocks_need_consent_default_workspace_and_real_dispatch(self):
        ctx = self._worker_ctx()
        ctx.capabilities |= {"ncx_router", "ncx_staging", "ncx_batch"}
        ctx.facts = parse_facts(LOG.replace("table: GTX", "table: GTX, tmax 1024, experts int8"))

        def sizes(mode="thorough"):
            return {p.env[tune_ncx.TMAX]: p for p in tune_knobs.plan_arms(ctx, mode=mode)[0]
                    if tune_ncx.TMAX in p.env}

        self.assertFalse(sizes())
        ctx.allow_placement = True
        self.assertFalse(sizes("quick"))
        trials = sizes()
        self.assertEqual(set(trials), {"1536", "2048", "4096"})
        for size, trial in trials.items():
            self.assertEqual((trial.arm.answer, trial.arm.metric), ("placement", "decode"))
            self.assertEqual(trial.env[tune_ncx.ROUTER], "1")
            self.assertTrue(tune_ncx.scheduler_only({"env": trial.env}))
            self.assertFalse(tune_ncx.scheduler_only({"env": {**trial.env, tune_ncx.TMAX: "8192"}}))
            self.assertTrue(tune_ncx.staged_trial(trial.env))
            self.assertFalse(tune_ncx.staged_policy_matches(ctx.facts, trial.env))
            log = LOG.replace("table: GTX", f"table: GTX, tmax {size}, experts int8")
            self.assertTrue(tune_ncx.staged_policy_matches(parse_facts(log), trial.env))
            for warning in ("clamping prefill chunk Tmax 2048 -> 512", "auto-selected Q8_0 KV cache"):
                self.assertFalse(tune_ncx.staged_policy_matches(parse_facts(log + "\n[ncx] " + warning), trial.env))

        with mock.patch.dict(os.environ, {tune_ncx.TMAX: "512"}):
            self.assertFalse(sizes())
        ctx.base_args.append("--tmax=1536")
        self.assertFalse(sizes())
        ctx.base_args.pop()
        ctx.facts["ncx_tmax"] = 512
        self.assertFalse(sizes())

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_priority_ranks_both_rates_against_the_same_baseline(self):
        from contextlib import contextmanager
        from tests.tuning.stub_session import FakeClock, StubSession
        key = tune_ncx.TMAX

        class Nano(StubSession):
            @contextmanager
            def engine(self, args, env, pre_start=None):
                with super().engine(args, env, pre_start) as eng:
                    eng.facts["ncx_tmax"] = int(env.get(key, 1024))
                    eng.log_text = lambda: "[ncx] staged router wait after mixer and shared expert"
                    measure = eng.measure

                    def prompts(spec):
                        run = measure(spec)
                        run.pp_long_tok_s = {"2048": 200, "4096": 215}.get(env.get(key), 128)
                        return run

                    eng.measure = prompts
                    yield eng

        for use, expected in (("chat", None), ("input", "4096"), ("balanced", "2048")):
            ctx = self._worker_ctx()
            ctx.capabilities = frozenset({"ncx", "ncx_router", "ncx_staging", "ncx_batch"})
            ctx.allow_placement = True
            ctx.use = use
            ctx.facts["ncx_tmax"] = 1024
            clock = FakeClock()

            def speed(args, env, tune):
                if key in env:
                    return 23 if env[key] == "2048" else 19
                return 24 if tune_ncx.ROUTER in env else 20

            session = Nano(model=speed, facts=ctx.facts, clock=clock, noise=0, run_s=10)
            options = autotune.Options(mode="thorough", use=use, allow_placement=True, per_request=False)
            tuner = autotune.Tuner(session, ctx.base_args, {}, ctx, options, clock=clock, sleep=clock.sleep,
                                   system=session.system, total_ram_mib=32000, total_vram_mib=19000, quiet=lambda: None)
            self.assertEqual(tuner._spec().long_tokens, 4096)
            result = tuner.run()
            self.assertEqual(result.outcome, "improved")
            self.assertEqual(result.settings["env"].get(key), expected, use)
            self.assertEqual(result.settings["env"][tune_ncx.ROUTER], "1")
            if expected:
                self.assertEqual(result.gain_pp_pct, 56.2 if use == "balanced" else 68.0)
                self.assertEqual(result.answers["class"], "placement")

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_workspace_requires_live_borrow_and_restore_on_staged_pascal(self):
        from strata_control.tune_session import StartFailed

        key = tune_ncx.WORKSPACE
        ctx = self._worker_ctx()
        ctx.capabilities |= {"ncx_router", "ncx_staging", "ncx_batch"}
        ctx.allow_placement = True
        log = LOG.replace("table: GTX", "table: GTX, tmax 1024, experts int8")
        ctx.facts = parse_facts(log)

        def trials(mode="thorough"):
            return [p for p in tune_knobs.plan_arms(ctx, mode=mode)[0] if key in p.env]

        self.assertFalse(trials())
        ctx.capabilities |= {"ncx_workspace"}
        trial, = trials()
        self.assertEqual(trial.env[key], "4096")
        self.assertEqual(trial.arm.answer, "placement")
        self.assertTrue(tune_ncx.scheduler_only({"env": trial.env}))
        self.assertFalse(tune_ncx.scheduler_only({"env": {**trial.env, tune_ncx.TMAX: "4096"}}))
        self.assertFalse(tune_ncx.staged_policy_matches(ctx.facts, trial.env))
        startup = log + "\n[ncx] staged peer workspace: transport 4096, tile 1024, borrow 4096"
        self.assertTrue(tune_ncx.staged_policy_matches(parse_facts(startup), trial.env))
        eng = mock.Mock()
        begin = "\n[pp-pool] prefill chunk 3916 (super 3916, S=1, decode 1024)"
        end = "\n[pp-pool] restored 755 experts"
        for partial in ("", begin, end, begin.replace("3916", "1024") + end, begin + end.replace("755", "0")):
            eng.log_text.return_value = startup + partial
            with self.assertRaises(StartFailed):
                autotune.verify_dispatch(eng, {key: "4096"})
        eng.log_text.return_value = startup + begin + end
        autotune.verify_dispatch(eng, {key: "4096"})
        self.assertFalse(trials("quick"))
        for override in (key, tune_ncx.TMAX, "NCX_PP_CHUNK", "NCX_PP_STAGE", "NCX_PP_FRAC", "NCX_GROUPED_DP4A"):
            with mock.patch.dict(os.environ, {override: "0"}):
                self.assertFalse(trials())
        ctx.allow_placement = False
        self.assertFalse(trials())

    def _worker_ctx(self):
        ctx = autotune.context_from_config(self.cfg, engine_backend="cuda", opts=autotune.Options(),
                                           system={"gpus": []})
        ctx.facts = parse_facts(LOG)
        ctx.capabilities = frozenset({"ncx", "ncx_workers"})
        ctx.logical_threads = 12
        return ctx

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_schedule_only_and_preserve_explicit_switches(self):
        arms, _ = tune_knobs.plan_arms(self.ctx)
        self.assertEqual(self.ctx.context_tokens, 262144)
        self.assertEqual([a.env for a in arms], [{tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1"}, {tune_ncx.WAIT: "1"}])
        self.assertTrue(all(not a.args for a in arms))
        self.assertEqual(self.cfg["args"], self.ctx.base_args)
        self.ctx.fixed_env = {tune_ncx.OVERLAP: "0", "NCX_PP_X16": "1"}
        self.assertEqual([a.env for a in tune_ncx.arms(self.ctx, "thorough")], [{tune_ncx.WAIT: "1"}])
        self.ctx.fixed_env[tune_ncx.WAIT] = "0"
        self.assertEqual(tune_knobs.plan_arms(self.ctx)[0], [])

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_live_evidence_and_engine_required(self):
        self.ctx.facts = parse_facts(LOG.replace("host-staged", "P2P direct"))
        self.assertEqual([a.env for a in tune_ncx.arms(self.ctx, "quick")], [{tune_ncx.WAIT: "1"}])
        self.ctx.facts = parse_facts(LOG.replace("6 threads", "disabled"))
        self.assertEqual(tune_knobs.plan_arms(self.ctx)[0], [])
        self.ctx.facts = parse_facts(LOG)
        self.ctx.capabilities = frozenset()
        self.assertEqual(tune_knobs.plan_arms(self.ctx)[0], [])

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_worker_trial_is_thorough_only_and_keeps_quick_wait_overlap_first(self):
        ctx = self._worker_ctx()
        self.assertEqual(ctx.facts["ncx_cpu_threads"], 6)
        self.assertEqual(ctx.facts["ncx_cpu_admit"], 2)
        self.assertEqual(ctx.facts["ncx_cpu_caps"], [12, 12])
        self.assertTrue(ctx.facts["ncx_async_promo"])

        quick = tune_ncx.arms(ctx, "quick")
        self.assertEqual(quick[0].id, "ncx_wait_overlap")
        self.assertEqual(quick[0].env, {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1"})
        self.assertFalse(any(arm.id == "ncx_workers8" for arm in quick))

        thorough = tune_ncx.arms(ctx, "thorough")
        self.assertEqual(thorough[0].id, "ncx_wait_overlap")
        worker = next(arm for arm in thorough if arm.id == "ncx_workers8")
        self.assertEqual(worker.env, {
            tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1",
            "NCX_CPU_EXPERTS": "8", "NCX_CPU_MAX_PINNED": "12",
            "NCX_CPU_MAX_PAGEABLE": "12", "NCX_CPU_ADMIT": "2",
        })

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_worker_trial_requires_live_policy_and_no_explicit_worker_override(self):
        def has_worker(ctx):
            return any(arm.id == "ncx_workers8" for arm in tune_ncx.arms(ctx, "thorough"))

        ctx = self._worker_ctx()
        self.assertTrue(has_worker(ctx))

        no_capability = self._worker_ctx()
        no_capability.capabilities = frozenset({"ncx"})
        self.assertFalse(has_worker(no_capability))

        explicit_arg = self._worker_ctx()
        explicit_arg.base_args += ["--cpu-experts", "6"]
        self.assertFalse(has_worker(explicit_arg))

        for key, value in tune_ncx.WORKER_ENV.items():
            with self.subTest(explicit_env=key), mock.patch.dict(os.environ, {key: value}, clear=True):
                self.assertFalse(has_worker(self._worker_ctx()))

        non_staged = self._worker_ctx()
        non_staged.facts = parse_facts(LOG.replace("host-staged", "P2P direct"))
        self.assertFalse(has_worker(non_staged))

        changed_cap = self._worker_ctx()
        changed_cap.facts = parse_facts(LOG.replace("cpu_max_pageable=12", "cpu_max_pageable=11"))
        self.assertFalse(has_worker(changed_cap))

    def test_identity_tracks_model_layout_and_vision(self):
        choices = presets.choices_from_config(self.cfg)
        self.assertEqual((choices["family"], choices["context"], choices["vision"]), ("nemochonk", 262144, True))
        self.assertNotEqual(presets.memory_policy(self.cfg),
                            presets.memory_policy({**self.cfg, "gpu_roles": {"0": "main", "1": "helper"}}))

    def test_qwen_uses_effective_mtp_flags_not_generated_plain_depth(self):
        log = ("[strata] engine started: strata.exe --serve --ple-gguf x --mtp dir --spec 3 --spec-min-p 0.5\n"
               "strata mtp: draft layer loaded (native)")
        facts = parse_facts(log)
        self.assertEqual((facts["qwen_spec"], facts["qwen_min_p"]), (3, 0.5))
        self.assertNotIn("qwen_spec", parse_facts(log + "\nengine started: strata.exe --serve --spec 2"))

    def _run_ncx_tune(self, *, base_decode=(15.9, 12.7, 14.3, 12.7),
                      base_pp=(104.7, 99.7, 105.8, 108.3), overlap_decode=(18.5, 18.9),
                      wait_decode=(16.1, 16.4), overlap_pp=(112.9, 104.5), wait_pp=(108.4, 109.8), fixed_env=None):
        from tests.tuning.stub_session import FakeClock, StubSession

        ctx = autotune.context_from_config(self.cfg, engine_backend="cuda", opts=autotune.Options(), system={"gpus": []})
        ctx.facts = parse_facts(LOG)
        ctx.capabilities = frozenset({"ncx"})
        ctx.fixed_env.update(fixed_env or {})
        clock = FakeClock()
        samples = {
            "base": (list(base_decode), list(base_pp)),
            "overlap": (list(overlap_decode), list(overlap_pp)),
            "wait": (list(wait_decode), list(wait_pp)),
        }

        class Measurements(StubSession):
            @staticmethod
            def group(env):
                if env.get(tune_ncx.OVERLAP) == "1":
                    return "overlap"
                if env.get(tune_ncx.WAIT) == "1":
                    return "wait"
                return "base"

            def __init__(self):
                super().__init__(model=self.decode_rate, pp=self.prompt_rate, facts=ctx.facts,
                                 noise=0, clock=clock, run_s=10.0)

            def sample(self, env, column):
                group = self.group(env)
                index = sum(1 for _args, prior_env in self.runs if self.group(prior_env) == group) - 1
                values = samples[group][column]
                return values[min(index, len(values) - 1)]

            def decode_rate(self, _args, env, _tune=None):
                return self.sample(env, 0)

            def prompt_rate(self, _args, env):
                return self.sample(env, 1)

        session = Measurements()
        opts = autotune.Options(mode="quick", budget_s=1200, per_request=False, check_busy=False)
        tuner = autotune.Tuner(session, ctx.base_args, {}, ctx, opts, clock=clock, sleep=clock.sleep,
                               system=session.system, total_ram_mib=64000, total_vram_mib=19000, quiet=lambda: None)
        return session, tuner.run()

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_overlapping_wait_wins_against_all_noisy_baselines(self):
        session, result = self._run_ncx_tune()
        self.assertEqual(result.outcome, "improved", result.notes)
        self.assertEqual(result.settings["env"], {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1"})
        self.assertEqual(result.noise["base_runs"], [15.9, 12.7, 14.3])
        self.assertEqual(result.noise["ncx_clear_lead"]["min_gain_pct"], 16.4)
        arms = {arm["id"]: arm for arm in result.arms}
        self.assertTrue(arms["ncx_wait_overlap"]["won"])
        self.assertFalse(arms["ncx_wait"]["won"])
        self.assertFalse(any(trial["label"] == "noise retry baseline" for trial in result.trials))
        self.assertEqual(len([run for run in session.runs if run[1].get(tune_ncx.OVERLAP) == "1"]), 2)

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_wait_alone_and_unclear_overlap_evidence_are_not_approved(self):
        cases = (
            ("wait alone", {tune_ncx.OVERLAP: "0"}, (18.5, 18.9), (112.9, 104.5)),
            ("overlapping rates", {tune_ncx.WAIT: "0"}, (15.8, 16.0), (112.9, 104.5)),
            ("small lead", {tune_ncx.WAIT: "0"}, (16.5, 16.6), (112.9, 104.5)),
            ("inconsistent trials", {tune_ncx.WAIT: "0"}, (17.4, 18.8), (112.9, 104.5)),
            ("prompt regression", {tune_ncx.WAIT: "0"}, (18.5, 18.9), (100.0, 95.0)),
        )
        for label, fixed_env, decode, pp in cases:
            with self.subTest(case=label):
                _session, result = self._run_ncx_tune(fixed_env=fixed_env, overlap_decode=decode, overlap_pp=pp)
                self.assertEqual(result.settings, {"args": {}, "env": {}, "per_request": {}})
                self.assertFalse(any(arm["won"] for arm in result.arms))

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_clear_paired_lead_is_not_rejected_by_a_slow_unpaired_final_base(self):
        _session, result = self._run_ncx_tune(base_decode=(16.0, 16.1, 12.7), overlap_decode=(18.7, 19.3))
        self.assertEqual(result.outcome, "improved", result.notes)
        self.assertEqual(result.settings["env"], {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1"})
        self.assertEqual(result.noise["base_runs"], [16.0, 16.1, 12.7])

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_final_reference_drift_and_unstable_pairs_remain_inconclusive(self):
        for label, bases in (("high final", (13.0, 13.1, 16.0)),
                             ("unstable pairs", (16.0, 14.0, 12.7))):
            with self.subTest(case=label):
                _session, result = self._run_ncx_tune(base_decode=bases, overlap_decode=(18.7, 19.3))
                self.assertEqual(result.outcome, "inconclusive", result.notes)
                self.assertEqual(result.reason_code, "drift")
                self.assertEqual(result.settings, {"args": {}, "env": {}, "per_request": {}})

    def _pageable_vision_ctx(self, free_margin_mib=417):
        ctx = autotune.context_from_config(self.cfg, engine_backend="cuda", opts=autotune.Options(), system={"gpus": []})
        pool = "GPU1 6.12 GiB + GPU0 POOL 3.86 GiB + pinned RAM 0.00 GiB + pageable RAM 13.09 GiB"
        log = LOG.replace("GPU1 6.12 GiB + GPU0 POOL 3.86 GiB", pool)
        log += "\n[ncx] vision encoder on CPU: VRAM 0.00 GiB, RAM 1.75 GiB"
        ctx.facts = parse_facts(log)
        ctx.facts["ncx_free_margin_mib"] = free_margin_mib
        ctx.capabilities = frozenset({"ncx", "ncx_ram_keep"})
        return ctx

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_pageable_vision_adds_ram_keep_only_when_headroom_is_short(self):
        keep = "NCX_RAM_KEEP_GIB"
        ctx = self._pageable_vision_ctx()
        self.assertTrue(ctx.facts["ncx_pageable_vision"])
        self.assertEqual([a.env for a in tune_ncx.arms(ctx, "quick")], [
            {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", keep: "7"},
            {tune_ncx.WAIT: "1", keep: "7"},
        ])

        spare = self._pageable_vision_ctx(1024)
        self.assertNotIn(keep, {k for a in tune_ncx.arms(spare, "quick") for k in a.env})
        short = self._pageable_vision_ctx(-270)
        self.assertEqual([a.env.get(keep) for a in tune_ncx.arms(short, "quick")], ["8", "8"])

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_ram_keep_arm_requires_unclaimed_evidence_and_valid_saved_values(self):
        keep = "NCX_RAM_KEEP_GIB"

        def has_keep(ctx):
            return any(keep in arm.env for arm in tune_ncx.arms(ctx, "quick"))

        for key in ("STRATA_RAM_KEEP_GIB", "NCX_PAGEABLE_RAM_GIB", keep, "NCX_RAM_TOTAL_GIB"):
            with self.subTest(explicit=key), mock.patch.dict(os.environ, {key: "8"}, clear=True):
                self.assertFalse(has_keep(self._pageable_vision_ctx()))

        explicit_ram = self._pageable_vision_ctx()
        explicit_ram.base_args += ["--ram-gib", "12"]
        self.assertFalse(has_keep(explicit_ram))
        no_capability = self._pageable_vision_ctx()
        no_capability.capabilities = frozenset({"ncx"})
        self.assertFalse(has_keep(no_capability))
        incomplete = self._pageable_vision_ctx()
        incomplete.facts.pop("ncx_pageable_vision", None)
        self.assertFalse(has_keep(incomplete))
        incomplete_margin = self._pageable_vision_ctx()
        incomplete_margin.facts.pop("ncx_free_margin_mib", None)
        self.assertFalse(has_keep(incomplete_margin))

        scheduled = {"env": {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", keep: "7"}}
        self.assertTrue(tune_ncx.scheduler_only(scheduled))
        self.assertTrue(tune_ncx.scheduler_only({"env": {tune_ncx.WAIT: "1", keep: "8"}}))
        self.assertFalse(tune_ncx.scheduler_only({"env": {keep: "7"}}))
        workers = {"env": {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", keep: "7",
                           **tune_ncx.WORKER_ENV}}
        self.assertTrue(tune_ncx.scheduler_only(workers))
        for missing in tune_ncx.WORKER_ENV:
            incomplete = {"env": {**workers["env"]}}
            incomplete["env"].pop(missing)
            with self.subTest(incomplete_worker_env=missing):
                self.assertFalse(tune_ncx.scheduler_only(incomplete))
        for bad in (
                {**workers["env"], tune_ncx.OVERLAP: "0"},
                {**workers["env"], "NCX_CPU_MAX_PAGEABLE": "11"},
                {**workers["env"], "NCX_CPU_ADMIT": "3"},
        ):
            with self.subTest(invalid_worker_env=bad):
                self.assertFalse(tune_ncx.scheduler_only({"env": bad}))
        for value in ("6", "9", "07", "7.0"):
            with self.subTest(reserve=value):
                self.assertFalse(tune_ncx.scheduler_only({"env": {tune_ncx.WAIT: "1", keep: value}}))


class NanoServe(TestCase):
    def setUp(self):
        from serve import server
        from strata_control import nemochonk_family
        self.server = server
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = mock.patch.dict(os.environ, STRATA_PRESET_DIR=directory.name, STRATA_NO_PRESET="")
        env.start()
        self.addCleanup(env.stop)
        self.cfg = {"family": "nemochonk", "exe": "component:strata-nemochonk",
                    "gpu": [0, 1], "gpu_roles": {"0": "helper", "1": "main"},
                    "args": ["--model", nemochonk_family.build_file("Compact"), "--ctx", "262144",
                             "--vision", "Vision.strata", "--vision-mode", "cpu"]}
        self.identity = {"memory_policy": presets.memory_policy(self.cfg), "model": {"sha256_shard1": "abc"}}
        for patch in (mock.patch.object(presets, "current_identity", return_value=self.identity),
                      mock.patch("strata_control.engine_component.expand", return_value="selected.exe"),
                      mock.patch.object(tune_ncx, "supported", return_value=True)):
            patch.start()
            self.addCleanup(patch.stop)

    def save(self, **settings):
        presets.create({"outcome": "improved", "settings": settings},
                       choices=presets.choices_from_config(self.cfg), identity=self.identity)

    def test_server_passes_winner_to_child_only(self):
        winner = {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", "NCX_PP_X16": "0"}
        self.save(env=winner)
        run = self.server._startup_tuning(self.cfg)
        child = self.server.child_env(run)
        self.assertEqual({k: child.get(k) for k in winner}, winner)
        self.assertEqual(run, {**self.cfg, "env": winner})
        self.assertNotIn("env", self.cfg)
        with mock.patch.dict(os.environ, STRATA_NO_PRESET="1"):
            self.assertIs(self.server._startup_tuning(self.cfg), self.cfg)
        with mock.patch.object(tune_ncx, "supported", return_value=False):
            self.assertIs(self.server._startup_tuning(self.cfg), self.cfg)
        with mock.patch.object(self.server, "apply_saved_tuning") as apply:
            for cfg in ({**self.cfg, "backend": "hip"}, {**self.cfg, "args": ["--model", "custom.gguf"]}):
                self.assertIs(self.server._startup_tuning(cfg), cfg)
            apply.assert_not_called()

    def test_router_winner_respects_reserve_and_later_overrides(self):
        winner = {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", tune_ncx.ROUTER: "1", tune_ncx.RAM_KEEP: "8"}
        self.save(env=winner)
        run = self.server._startup_tuning(self.cfg)
        self.assertEqual(run, {**self.cfg, "env": winner})
        changed = {**self.cfg, "env": {tune_ncx.ROUTER: "0"}}
        now = {**self.identity, "memory_policy": presets.memory_policy(changed)}
        self.assertFalse(presets.overlay(changed, now=now)[1]["applied"])

    def test_measured_vision_headroom_respects_later_ram_overrides(self):
        env = {tune_ncx.WAIT: "1", tune_ncx.OVERLAP: "1", tune_ncx.RAM_KEEP: "8"}
        self.save(env=env)
        self.assertEqual(self.server._startup_tuning(self.cfg)["env"], env)
        for key in tune_ncx.RAM_OVERRIDES:
            changed = {**self.cfg, "env": {key: "10"}}
            now = {**self.identity, "memory_policy": presets.memory_policy(changed)}
            with self.subTest(key=key), mock.patch.object(presets, "current_identity", return_value=now):
                self.assertIs(self.server._startup_tuning(changed), changed)

    def test_reject_foreign_settings_and_changed_placement(self):
        for settings in ({"args": {"--spec": 3}}, {"env": {"OTHER": "1"}},
                         {"per_request": {"spec": 3}}, {"env": {tune_ncx.WAIT: "invalid"}}):
            with self.subTest(settings=settings):
                self.save(**settings)
                self.assertIs(self.server._startup_tuning(self.cfg), self.cfg)
        self.save(env={tune_ncx.WAIT: "1"})
        moved = {**self.cfg, "gpu_roles": {"0": "main", "1": "helper"}}
        with mock.patch.object(presets, "current_identity", return_value={
                **self.identity, "memory_policy": presets.memory_policy(moved)}):
            self.assertIs(self.server._startup_tuning(moved), moved)
