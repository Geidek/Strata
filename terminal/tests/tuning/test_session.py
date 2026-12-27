"""The real session's request side, against a tiny HTTP server that answers like the worker does (a `timings` block on the
engine's own clock)."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from strata_control import tune_session
from strata_control.tune_session import RequestSet, WorkerEngine, WorkerSession, parse_facts, failure_kind, make_prompt


class Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def log_message(self, *a):  # noqa: ANN002
        pass

    def do_GET(self):  # noqa: N802
        body = json.dumps({"data": [{"id": "stub-model"}]}).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Handler.seen.append({"auth": self.headers.get("authorization"), **req})
        n = req["max_tokens"]
        prompt_tokens = len(req["messages"][0]["content"]) // 4
        tune = req.get("strata_tune") or {}
        rate = 80.0 * (1.1 if tune.get("spec_min_p") == 0.7 else 1.0)
        body = json.dumps({"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n},
                           "timings": {"cache_n": 0, "prompt_n": prompt_tokens, "prompt_ms": prompt_tokens / 2.0,
                                       "prompt_per_second": 2000.0, "predicted_n": n, "predicted_ms": n / rate * 1000,
                                       "predicted_per_second": rate}}).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class FakeProc:
    pid = 0

    def poll(self):
        return None


class SessionTest(unittest.TestCase):
    def setUp(self):
        Handler.seen = []
        self.srv = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.shutdown)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        s = WorkerSession(base_config={"args": []}, serve_dir=".", workdir=self.tmp.name)
        log = Path(self.tmp.name) / "e.log"
        log.write_text("strata generate: expert cache 3160 slots, 4.26 GiB of VRAM\nstrata generate: 5 pool workers on logical processors 2,4\n")
        self.eng = WorkerEngine(s, FakeProc(), self.srv.server_address[1], "k", [log], 12.0, None, lambda x: None)

    def test_measure_reads_the_engines_own_clock(self):
        r = self.eng.measure(RequestSet(warmups=1, decodes=3, decode_tokens=200, pp_tokens=4096))
        self.assertEqual(r.status, "PASS")
        self.assertAlmostEqual(r.decode_tok_s, 80.0, places=1)
        self.assertEqual(r.pp_tok_s, 2000.0)
        self.assertEqual(r.facts["slots"], 3160)
        self.assertEqual(r.facts["workers"], 5)
        self.assertTrue(all(h["auth"] == "Bearer k" for h in Handler.seen))
        self.assertTrue(all(h["model"] == "stub-model" for h in Handler.seen))

    def test_prompts_are_unique_and_unchecked_by_cache(self):
        self.eng.prompt_once(4096)
        self.eng.prompt_once(4096)
        a, b = [h["messages"][0]["content"] for h in Handler.seen[-2:]]
        self.assertNotEqual(a[:40], b[:40])
        self.assertTrue(all(h.get("strata_checkpoint") is False for h in Handler.seen))

    def test_per_request_settings_are_sent_and_change_the_rate(self):
        base = self.eng.decode_once(None, 200)
        fast = self.eng.decode_once({"spec_min_p": 0.7}, 200)
        self.assertAlmostEqual(fast / base, 1.1, places=3)
        self.assertEqual(Handler.seen[-1]["strata_tune"], {"spec_min_p": 0.7})

    def test_prompt_length_calibrates_once(self):
        s = self.eng.s
        before = s.chars_per_token
        self.eng.prompt_once(4096)
        self.assertTrue(s.calibrated)
        self.assertNotEqual(s.chars_per_token, 0)
        text = make_prompt(1000, "abc", s.chars_per_token)
        self.assertIn("Reference abc.", text)


class WorkerMemoryTest(unittest.TestCase):
    def test_memory_refresh_keeps_the_lowest_availability_and_highest_rss(self):
        spec = RequestSet(warmups=0, decodes=1, pp_tokens=0)
        availability = [{"available_mib": mib} for mib in (8000, 8000, 3200, 8100, 8100)]
        response = b'{"timings":{"predicted_n":200,"predicted_per_second":80}}'
        session = WorkerSession(base_config={"args": []}, serve_dir=".", workdir=".")
        with mock.patch.object(tune_session.loopback, "urlopen", side_effect=lambda *a, **k: io.BytesIO(response)), \
                mock.patch.object(tune_session.tune_machine, "memory", side_effect=availability), \
                mock.patch.object(tune_session, "tune_engine_peak", side_effect=[12000, 17000, None]), \
                mock.patch.object(tune_session.tune_machine, "gpu_used_mib", return_value=None):
            worker = WorkerEngine(session, FakeProc(), 1, "k", [], 0.0, None, lambda x: None)
            res = worker.measure(spec)
            self.assertEqual((res.min_avail_mib, res.rss_peak_mib), (8000, 12000))
            worker.decode_once({"spec_min_p": 0.7})
            worker.refresh_memory(res)
            worker.refresh_memory(res)
        self.assertEqual((res.min_avail_mib, res.rss_peak_mib), (3200, 17000))


class ParsingTest(unittest.TestCase):
    def test_failure_kinds(self):
        self.assertEqual(failure_kind("error: unknown argument: --adapt-min-gain\nusage...", 2)[0], "UNSUPPORTED")
        self.assertEqual(failure_kind("native dense upload ... out of memory", 1)[0], "OOM")
        self.assertEqual(failure_kind("", -9)[0], "OOM")
        self.assertEqual(failure_kind("something else broke", 1)[0], "FAIL_BOOT")

    def test_cuda_init_failure_with_the_memory_guard_line_is_not_oom(self):
        # #3502: the informational memory guard line was present in every failed run
        text = ("ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected\n"
                "strata generate: memory guard: limit 63.8 GiB (source: meminfo), current 12.6 GiB, reclaimable cache "
                "credited 0.0 GiB; available 51.2 GiB (MemAvailable 51.2 GiB), floor 2560 MiB\n"
                "strata generate: expert arena: cudaHostRegister of the whole arena FAILED (out of memory)\n")
        status, why = failure_kind(text, 1)
        self.assertEqual(status, "FAIL_BOOT")
        self.assertIn("Unload the model", why)
        self.assertNotIn("memory guard", why)
        info = "strata generate: memory guard: limit 63.8 GiB, available 51.2 GiB\nsomething else broke"
        self.assertEqual(failure_kind(info, 1)[0], "FAIL_BOOT")

    def test_gpu_cache_wording_is_not_the_low_ram_mode(self):
        self.assertFalse(parse_facts("R4 hit path ON - resident experts are computed on the GPU")["resident_ram"])
        self.assertTrue(parse_facts("WARNING: the whole resident RAM mode does not fit (FileExpertSource: resident complement 34.47 GiB")["resident_ram"])

    def test_facts(self):
        f = parse_facts("strata generate: 6 CPU threads\nhybrid experts: 37% on the GPU\n")
        self.assertEqual(f["workers"], 6)
        self.assertTrue(f["hybrid_experts"])
        self.assertTrue(parse_facts("resident RAM mode on")["resident_ram"])

    def test_cuda_wddm_and_prompt_lend_facts(self):
        facts = parse_facts(
            "FileExpertSource: WDDM shared segment: 13.50 GiB left on the tightest GPU\n"
            "FileExpertSource: the complement is limited by the WDDM shared segment: 13.50 -> 11.16 GiB\n"
            "strata serve: lend sizing: the prompt path borrows 1627 slots (ring 96 slots at chunk 4096), "
            "1627 of them keep their experts in RAM too\n"
            "FileExpertSource: the split stages lend 1627 slots to the prompt path: "
            "1627 keep their experts in RAM too (3.04 GiB)\n"
        )
        self.assertTrue(facts["wddm_limited"])
        self.assertTrue(facts["split_lend"])
        self.assertEqual(facts["lend_slots"], 1627)
        self.assertEqual(facts["lend_backed"], 1627)
        self.assertFalse(facts["expert_spill"])

    def test_unbacked_stage_lends_and_file_tier_report_mark_expert_spill(self):
        stage_facts = parse_facts(
            "FileExpertSource: WDDM shared segment: 13.50 GiB left on the tightest GPU\n"
            "FileExpertSource: the split stages lend 1627 slots to the prompt path: "
            "1599 keep their experts in RAM too (3.04 GiB)\n"
        )
        self.assertFalse(stage_facts["wddm_limited"])
        self.assertEqual(stage_facts["lend_slots"], 1627)
        self.assertEqual(stage_facts["lend_backed"], 1599)
        self.assertTrue(stage_facts["expert_spill"])

        budget_facts = parse_facts(
            "FileExpertSource: RAM budget 8.54 GiB: 2753 of the 10.58 GiB of experts the GPU cache does not hold, "
            "by profile rank; the rest are read from the files\n"
        )
        self.assertTrue(budget_facts["expert_spill"])
        full = parse_facts("the rest are read from the files\n"
                           "strata serve: expert tiers: GPU 900 hits; since the start RAM 800 blobs, files 0 blobs")
        self.assertFalse(full["expert_spill"])


if __name__ == "__main__":
    unittest.main()
