"""Verify the settings the two Windows CUDA engines actually measure."""
import os
import tempfile
from unittest import TestCase, mock

from strata_control import autotune, presets, tune_knobs, tune_ncx
from strata_control.tune_session import parse_facts


LOG = """[ncx] ARCH GTX 1080 Ti: sm_61 -> class Pascal, table: GTX
[ncx] CPU experts: 6 threads (avx2)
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
