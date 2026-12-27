"""ncx (nc-cuda's runtime for our .strata packs: engine/src/nemochonk/ncx/ncx_serve.inc) speaks serve's line protocol with an INFO line that has no `tier=` / `kv=` / expert tier counts and a DONE line of 11 fields
(`DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>`).  serve's reader and NemoChonk's stats view take both as they are."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import nemochonk_kind
from serve import server

NCX_INFO = ("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=262144 chunk=512 vram_experts=9120/14336 expert_slots=9120 experts=14336 "
            "expert_cache_mib=26000 mtp=0 images=0 prefix_cache=1")
NCX_DONE = "DONE 37 812 143.50 512.25 stop 0 0 700 8123 9456"


class Done(unittest.TestCase):
    def test_eleven_field_done(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, NCX_DONE)
        self.assertEqual((eng.last["generated"], eng.last["prompt_tokens"], eng.last["finish"]), (37, 812, "stop"))
        self.assertEqual((eng.last["drafts_accepted"], eng.last["drafts_offered"], eng.last["reused"]), (0, 0, 700))
        self.assertEqual((eng.last["hits"], eng.last["lookups"]), (8123, 9456))

    def test_eight_field_done_of_the_pr_engine_still_parses(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, "DONE 5 100 12.0 40.0 stopped 0 0 64")
        self.assertEqual((eng.last["finish"], eng.last["reused"]), ("cancel", 64))
        self.assertNotIn("hits", eng.last)

    def test_stopped_and_length(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, "DONE 0 12 3.00 0.00 length 0 0 0 0 0")
        self.assertEqual(eng.last["finish"], "length")


class Info(unittest.TestCase):
    def info(self, line):
        return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)

    def test_the_stats_view_takes_ncx_info_with_no_tier_keys(self):
        info = self.info(NCX_INFO)
        self.assertNotIn("tier", info)
        last = {"hits": 8123, "lookups": 9456, "generated": 37}
        view = nemochonk_kind.stats_view(info, last, None)
        self.assertEqual((view["experts"]["vram"], view["experts"]["total"]), (9120, 14336))
        self.assertEqual(view["images"], False)                                    # images=0: the pack's picture reader is not loaded
        self.assertFalse(view["drafting"]["on"])
        self.assertEqual(view["last_request"]["expert_hit_rate"], round(8123 / 9456, 3))

    def test_images_one_is_read_as_pictures_on(self):
        self.assertTrue(nemochonk_kind.stats_view(self.info(NCX_INFO.replace("images=0", "images=1")), None, None)["images"])

    def test_empty_info_never_raises(self):
        view = nemochonk_kind.stats_view({}, {}, {})
        self.assertIsNone(view["images"])


@unittest.skipUnless(os.getenv("STRATA_TEST_NCX_PEER_EXE") and os.getenv("STRATA_TEST_NCX_PACK_DIR"),
                     "requires two free CUDA devices and the Compact and Vision packs")
class StagedPeerDecode(unittest.TestCase):
    def test_overlap_preserves_greedy_tokens_with_cpu_experts_and_vision(self):
        root = Path(os.environ["STRATA_TEST_NCX_PACK_DIR"])
        pack = root / "NemoChonk-Nano-95B-A7B-Compact.strata"
        vision = root / "NemoChonk-Nano-95B-A7B-Vision.strata"
        cmd = [os.environ["STRATA_TEST_NCX_PEER_EXE"], "--serve", "--model", str(pack), "--vision", str(vision),
               "--vision-mode", "cpu", "--ctx", "262144", "--peer-device", "1", "--peer-staged", "--peer-pool",
               "--cpu-experts", "6", "--spec", "0"]
        # Native tokenizer, reasoning off. Ask for a long explanation of a rainbow.
        prompt = "1,3,212988,9529,1834,9529,4087,1263,192933,17996,1413,11564,1327,22296,4335,1320,1769,5706,1046,28830,1722,9909,1032,6645,12003,1046,4"
        reference = None
        for enabled in ("0", "1"):
            env = dict(os.environ, NCX_PEER_STRICT="1", NCX_PEER_OVERLAP=enabled, NCX_HT="1",
                       NCX_PEER_TIME="1", NCX_NO_GRAPH="1")
            # EOF drains the queued generation. Sending QUIT here would cancel it.
            proc = subprocess.run(cmd, input=f"GEN 64 temperature=0 {prompt}\n", capture_output=True,
                                  text=True, errors="replace", timeout=300, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])
            self.assertIn("images=1", proc.stdout)
            self.assertIn("PEER-POOL (host-staged)", proc.stderr)
            self.assertIn("main stream waiting for peer", proc.stderr)
            self.assertRegex(proc.stderr, rf"overlap={enabled} layers=\d+ cpu_joins=[1-9]\d*\b")
            tokens = [int(x) for x in re.findall(r"^T (\d+)$", proc.stdout, re.MULTILINE)]
            self.assertEqual(len(tokens), 64, proc.stdout[-300:])
            self.assertRegex(proc.stdout, r"(?m)^DONE 64 27 [\d.]+ [\d.]+ length ")
            if reference is None:
                reference = tokens
            else:
                self.assertEqual(tokens, reference)


class ContextMemoryError(unittest.TestCase):
    """P08: ERR context_memory returns a clear ValueError without marking the engine dead."""

    def test_context_memory_err_message_and_engine_stays_alive(self):
        msg = server.StrataEngine._err_message("context_memory")
        self.assertIn("context cache", msg)
        self.assertIn("--ctx", msg)
        self.assertIn("extra", server.StrataEngine._err_message("context_memory extra"))
        self.assertEqual(server.StrataEngine._err_message("prompt too long"), "prompt too long")
        # _raise_if_fatal_gpu must NOT mark ended on ERR context_memory
        eng = object.__new__(server.StrataEngine)
        eng.ended = False
        eng.last_err = None
        server.StrataEngine._raise_if_fatal_gpu(eng, "ERR context_memory")
        self.assertFalse(eng.ended)
        self.assertIsNone(eng.last_err)


if __name__ == "__main__":
    unittest.main()
