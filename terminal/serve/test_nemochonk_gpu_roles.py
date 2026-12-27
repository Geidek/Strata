"""NemoChonk's CUDA primary follows explicit Main roles (CUDA logical GPU 0)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import nemochonk_kind as K  # noqa: E402
from serve.server import child_env  # noqa: E402
from strata_control import nemochonk_fit as N  # noqa: E402


class NemoChonkGpuRoles(unittest.TestCase):
    def test_explicit_main_is_first_and_off_cards_are_left_out(self):
        roles = {"0": "helper", "1": "main", "2": "off"}
        cfg = {"arch": "nemochonk", "backend": "cuda", "gpu": [0, 1], "gpu_order": "as_given", "gpu_roles": roles, "args": []}

        self.assertEqual(N.main_first_gpu_order([0, 1, 2], roles), [1, 0])
        self.assertEqual(K._gpu_indices(cfg), [1, 0])
        self.assertEqual(child_env(cfg)["CUDA_VISIBLE_DEVICES"], "1,0")

        role_only = {"arch": "nemochonk", "backend": "cuda", "gpu_roles": roles, "args": []}
        self.assertEqual(K._gpu_indices(role_only), [1, 0])
        self.assertEqual(child_env(role_only)["CUDA_VISIBLE_DEVICES"], "1,0")

    def test_memory_caps_use_the_same_primary_card_as_cuda_visibility(self):
        cfg = {
            "arch": "nemochonk",
            "backend": "cuda",
            "gpu": [0, 1],
            "gpu_order": "as_given",
            "gpu_roles": {"0": "helper", "1": "main"},
            "nemochonk_tier": "vram",  # keep this focused on Main's memory index, not automatic peer-pool selection
            "vram_reserve_mib": 1024,
        }
        args = ["--model", "C:/m/NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "32768"]

        def card_gib(index, amd=False, *, hip_names=None):
            return {0: 8.0, 1: 24.0}[index]

        with mock.patch.object(K, "_card_gib", side_effect=card_gib), mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)):
            planned = K.memory_args(args, cfg, [])

        self.assertEqual(K._gpu_indices(cfg), [1, 0])
        self.assertEqual(float(planned[planned.index("--vram-gib") + 1]), 23.0)
        self.assertEqual(float(planned[planned.index("--vram-gib1") + 1]), 7.0)

    def test_setup_ordered_pair_uses_logical_gpu_one_as_the_peer(self):
        roles = {0: "helper", 1: "main"}
        cards = [
            {"index": 0, "name": "Helper", "compute_cap": "8.6", "vram_gb": 24.0},
            {"index": 1, "name": "Main", "compute_cap": "8.6", "vram_gb": 24.0},
        ]
        ordered_ids = N.main_first_gpu_order([c["index"] for c in cards], roles)
        by_index = {c["index"]: c for c in cards}
        planned = N.launch_plan("Compact", [by_index[i] for i in ordered_ids], 64.0, vision=False, peer_pool=True)

        self.assertEqual(ordered_ids, [1, 0])
        self.assertEqual(planned["args"][planned["args"].index("--peer-device") + 1], "1")

    def test_no_role_order_and_user_environment_overrides_are_preserved(self):
        cfg = {"arch": "nemochonk", "backend": "cuda", "gpu": [0, 1], "gpu_order": "as_given", "args": []}
        self.assertEqual(child_env(cfg)["CUDA_VISIBLE_DEVICES"], "0,1")

        role_cfg = {**cfg, "gpu_roles": {"0": "helper", "1": "main"}}
        overridden = {**role_cfg, "env": {"CUDA_VISIBLE_DEVICES": ""}}
        self.assertEqual(child_env(overridden)["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(K._gpu_indices(overridden), [])

        with mock.patch.dict("os.environ", {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"}):
            self.assertEqual(child_env(role_cfg)["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(K._gpu_indices(role_cfg), [0])

    def test_explicit_cuda_visibility_controls_automatic_vram_caps(self):
        args = ["--model", "C:/m/NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "32768"]
        cfg = {
            "arch": "nemochonk", "backend": "cuda", "gpu": [0, 1],
            "gpu_roles": {"0": "helper", "1": "main"}, "vram_reserve_mib": 1024,
        }
        cases = [
            ("1,0", "PCI_BUS_ID", ["--vram-gib", "10", "--vram-gib1", "7"]),
            ("1", "PCI_BUS_ID", ["--vram-gib", "10"]),
            ("1,0", "FASTEST_FIRST", []),
            ("GPU-abc", "PCI_BUS_ID", []),
            ("", "PCI_BUS_ID", []),
        ]
        with mock.patch.object(K, "_card_gib", side_effect=lambda i, *a, **k: {0: 8.0, 1: 11.0}[i]), \
                mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)):
            for visible, order, caps in cases:
                with self.subTest(visible=visible, order=order):
                    overridden = {**cfg, "env": {"CUDA_VISIBLE_DEVICES": visible, "CUDA_DEVICE_ORDER": order}}
                    self.assertEqual(child_env(overridden)["CUDA_VISIBLE_DEVICES"], visible)
                    self.assertEqual(K.memory_args(args, overridden, []), [*args, *caps])

    def test_explicit_single_device_drops_setup_peer_even_for_resident_pair(self):
        args = ["--model", "C:/m/NemoChonk-Nano-95B-A7B-Compact.strata", "--peer-device", "1"]
        cfg = {
            "arch": "nemochonk", "backend": "cuda", "gpu": [0, 1], "gpu_roles": {"0": "helper", "1": "main"},
            "args_written": args, "env": {"CUDA_VISIBLE_DEVICES": "1"},
        }
        with mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)):
            self.assertEqual(K.memory_args(args, cfg, []), args[:2])
            self.assertEqual(K.memory_args(args, cfg, ["--peer-device", "1"]), args)

    def test_launch_refreshes_setup_pool_with_multiple_helpers(self):
        args = [
            "--model", "C:/m/NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "32768",
            "--peer-device", "1", "--peer-pool",
        ]
        cfg = {
            "arch": "nemochonk", "backend": "cuda", "gpu": [2, 0, 1], "gpu_order": "as_given",
            "gpu_roles": {"0": "helper", "1": "main", "2": "helper"}, "args_written": args, "args": args,
            "vram_reserve_mib": 1024,
        }
        with mock.patch.object(K, "_card_gib", side_effect=lambda i, *a, **k: {0: 16.0, 1: 11.0, 2: 8.0}[i]), \
                mock.patch.object(K, "_lead_card", return_value=None), \
                mock.patch.object(K, "_ram_now", return_value=(64.0, 40.0)):
            planned = K.engine_args(cfg, announce=False)
        self.assertEqual(child_env(cfg)["CUDA_VISIBLE_DEVICES"], "1,2,0")
        self.assertEqual(planned[planned.index("--peer-device") + 1], "1")
        self.assertEqual(planned.count("--peer-pool"), 1)
        self.assertEqual(planned[planned.index("--vram-gib1") + 1], "7")

    def test_explicit_off_and_invalid_roles_keep_safe_selection(self):
        off = {
            "arch": "nemochonk",
            "backend": "cuda",
            "gpu": [2, 1],
            "gpu_order": "as_given",
            "gpu_roles": {"0": "off", "1": "main", "2": "helper"},
            "args": [],
        }
        self.assertEqual(child_env(off)["CUDA_VISIBLE_DEVICES"], "1,2")

        invalid = {"arch": "nemochonk", "backend": "cuda", "gpu": [0, 1], "gpu_order": "as_given", "gpu_roles": {"0": "main", "1": "main"}, "args": []}
        self.assertEqual(child_env(invalid)["CUDA_VISIBLE_DEVICES"], "0,1")


if __name__ == "__main__":
    unittest.main()
