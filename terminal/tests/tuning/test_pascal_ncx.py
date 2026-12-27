"""Verify the settings the two Windows CUDA engines actually measure."""
import os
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
