"""End-to-end tests for the memory-tier placement planner (`place`).

The fixture is the same shape as `tests/test_auto.py`: a tiny Llama checkpoint
with expert-aligned hidden blocks, converted with `--router-mode none, k=E`, two
layers, `.npy` for one layer's hidden states and `.npz` for the other.

Every expert has identical geometry here, so the byte counts are simple:
at 4 bits one expert is 1,152 B (768 B of codes + 384 B of scale/zero), at
2 bits 768 B.  Capacities are therefore written as multiples of 1,152.

Run:  python -m unittest discover -s tools/dense2moe/tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

os.environ.setdefault("DENSE2MOE_QUIET", "1")

from dense2moe import auto, oracle, place, quant, surgery, st_io  # noqa: E402
from dense2moe.__main__ import main as cli_main  # noqa: E402

H, I, C, E, V = 32, 64, 16, 4, 32
BLK = H // E
PROBS = (0.55, 0.25, 0.15, 0.05)
N_LAYERS = 2
EXPERT_4BIT = 1152                    # 768 code bytes + 3*16 groups * 8 B
EXPERT_2BIT = 768
SSD_ROOM = 10 ** 6


def build_structured(dst, n_layers=N_LAYERS, seed=7):
    """Tiny multi-layer Llama checkpoint with expert-aligned blocks."""
    rng = np.random.default_rng(seed)
    t = {}

    def add(name, shape, scale):
        t[name] = rng.normal(0.0, scale, size=shape).astype(np.float32)

    add("model.embed_tokens.weight", (V, H), 1 / np.sqrt(H))
    for layer in range(n_layers):
        p = f"model.layers.{layer}"
        add(f"{p}.self_attn.q_proj.weight", (H, H), 1 / np.sqrt(H))
        add(f"{p}.self_attn.k_proj.weight", (H, H), 1 / np.sqrt(H))
        add(f"{p}.self_attn.v_proj.weight", (H, H), 1 / np.sqrt(H))
        add(f"{p}.self_attn.o_proj.weight", (H, H), 1 / np.sqrt(H))
        t[f"{p}.input_layernorm.weight"] = np.ones(H, np.float32)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, np.float32)

        g = np.zeros((I, H), np.float32)
        u = np.zeros((I, H), np.float32)
        d = np.zeros((H, I), np.float32)
        for e in range(E):
            rows = slice(e * C, (e + 1) * C)
            cols = slice(e * BLK, (e + 1) * BLK)
            g[rows, cols] = 0.6 + 0.1 * rng.normal(size=(C, BLK))
            u[rows, cols] = rng.normal(0.0, 1 / np.sqrt(BLK), size=(C, BLK))
            d[cols, rows] = rng.normal(0.0, 1 / np.sqrt(C), size=(BLK, C))
        t[f"{p}.mlp.gate_proj.weight"] = g
        t[f"{p}.mlp.up_proj.weight"] = u
        t[f"{p}.mlp.down_proj.weight"] = d
    t["model.norm.weight"] = np.ones(H, np.float32)
    add("model.lm_head.weight", (V, H), 1 / np.sqrt(H))

    os.makedirs(dst, exist_ok=True)
    st_io.write_file(os.path.join(dst, "model.safetensors"), t, metadata={"format": "pt"})
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": H, "intermediate_size": I, "num_hidden_layers": n_layers,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "vocab_size": V, "tie_word_embeddings": False, "hidden_act": "silu",
    }
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def structured_tokens(n=120, seed=3):
    """Skewed block activations: expert e owns hidden block e."""
    rng = np.random.default_rng(seed)
    s = rng.choice(E, size=n, p=PROBS)
    h = 0.15 * rng.normal(size=(n, H))
    for i, e in enumerate(s):
        h[i, e * BLK:(e + 1) * BLK] += 1.0
    return h


class PlaceBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="fmoe_place_")
        cls.src = os.path.join(cls.tmp, "src")
        cls.moe = os.path.join(cls.tmp, "moe")
        build_structured(cls.src)
        surgery.convert(cls.src, cls.moe, experts=E, top_k=E, router_mode="none")
        cls.h = structured_tokens()

        cls.hidden = os.path.join(cls.tmp, "hidden")
        os.makedirs(cls.hidden, exist_ok=True)
        np.save(os.path.join(cls.hidden, "layer0.npy"), cls.h)
        np.savez(os.path.join(cls.hidden, "layer1.npz"), h=cls.h)
        cls.empty = os.path.join(cls.tmp, "empty")
        os.makedirs(cls.empty, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def p(self, *parts):
        return os.path.join(self.tmp, *parts)

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli_main(argv)
        return rc, out.getvalue(), err.getvalue()

    def run_place(self, **kw):
        kw.setdefault("hidden_dir", self.hidden)
        kw.setdefault("top_k", 2)
        kw.setdefault("vram", 3 * EXPERT_4BIT)
        kw.setdefault("ram", 3 * EXPERT_4BIT)
        kw.setdefault("ssd", SSD_ROOM)
        return place.place_plan(self.moe, log=lambda *a: None,
                                warn=lambda m: None, **kw)

    def rows(self, res):
        return [(lr["layer"], r) for lr in res["layers"] for r in lr["experts"]]


class TestBytesAndParsing(unittest.TestCase):
    def test_capacity_strings(self):
        self.assertEqual(auto.parse_bytes("8GB"), 8 * 10 ** 9)
        self.assertEqual(auto.parse_bytes("64GB"), 64 * 10 ** 9)
        self.assertEqual(auto.parse_bytes("1.2TB"), int(1.2 * 10 ** 12))
        self.assertEqual(auto.parse_bytes("1.2TiB"), int(1.2 * 2 ** 40))

    def test_bandwidth_strings(self):
        self.assertEqual(place.parse_bandwidth("600GB/s"), 600e9)
        self.assertEqual(place.parse_bandwidth("50 GBps"), 50e9)
        self.assertEqual(place.parse_bandwidth("25G/s"), 25e9)
        self.assertEqual(place.parse_bandwidth("1.2TB/s"), 1.2e12)
        self.assertEqual(place.parse_bandwidth(500e9), 500e9)
        self.assertEqual(place.parse_bandwidth("5e8"), 5e8)
        with self.assertRaises(ValueError):
            place.parse_bandwidth("")

    def test_tensor_bytes_matches_packer(self):
        """The analytic byte count must equal what `quant` really produces."""
        tmp = tempfile.mkdtemp(prefix="fmoe_place_bytes_")
        try:
            src = os.path.join(tmp, "src")
            moe = os.path.join(tmp, "moe")
            build_structured(src, n_layers=1)
            surgery.convert(src, moe, experts=E, top_k=E, router_mode="none")
            b = oracle.load_layer(moe, 0)
            # this fixture has no MLP biases, so weight bytes are the whole expert
            ts = [{"numel": int(np.asarray(a).size),
                   "param": n.rsplit(".", 1)[-1]}
                  for n, a in b.experts[0].items()]
            for bits in (2, 3, 4, 6, 8):
                qmap = quant.quantize_expert(b.experts[0], bits, "group", 32)
                self.assertEqual(quant.expert_nbytes(qmap),
                                 place.expert_bytes(ts, bits, "group", 32))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestTierMath(unittest.TestCase):
    def test_hottest_first_coldest_last(self):
        freqs = [0.55, 0.25, 0.15, 0.05]
        sizes = [100, 100, 100, 100]
        caps = {"vram": 200, "ram": 100, "ssd": 1000}
        bws = {"vram": 500e9, "ram": 25e9, "ssd": 3.5e9}
        tiers, used = place.assign_tiers(freqs, sizes, caps, bws)
        self.assertEqual(tiers, ["vram", "vram", "ram", "ssd"])
        self.assertLessEqual(used["vram"], caps["vram"])
        self.assertLessEqual(used["ram"], caps["ram"])

    def test_ssd_overflow_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            place.assign_tiers([1.0, 1.0], [100, 100],
                               {"vram": 0, "ram": 0, "ssd": 150},
                               {"vram": 1e9, "ram": 1e9, "ssd": 1e9})
        self.assertIn("SSD", str(cm.exception))


class TestPlacement(PlaceBase):
    def test_capacities_never_exceeded(self):
        for vram, ram in [(0, 0), (EXPERT_4BIT, 0), (2 * EXPERT_4BIT + 100,
                                                    2 * EXPERT_4BIT)]:
            res = self.run_place(vram=vram, ram=ram)
            used = res["totals"]["used"]
            self.assertLessEqual(used["vram"], vram)
            self.assertLessEqual(used["ram"], ram)
            self.assertLessEqual(used["ssd"], SSD_ROOM)
            self.assertEqual(used["vram"] + used["ram"] + used["ssd"],
                             res["totals"]["file_bytes"])
            # one row per expert, every expert assigned exactly once
            self.assertEqual(len(self.rows(res)), N_LAYERS * E)
            self.assertEqual(sum(res["totals"]["tiers"][t]["experts"]
                                 for t in place.TIERS), N_LAYERS * E)

    def test_hottest_expert_in_vram_coldest_in_ssd(self):
        res = self.run_place()
        rows = sorted((r["freq"], r["tier"]) for _l, r in self.rows(res))
        self.assertEqual(rows[-1][1], "vram")
        self.assertEqual(rows[0][1], "ssd")
        self.assertEqual(res["totals"]["tiers"]["vram"]["experts"], 3)

    def test_more_vram_never_slower(self):
        prev = None
        for slots in (1, 2, 3, 4):
            res = self.run_place(vram=slots * EXPERT_4BIT)
            ms = res["totals"]["ms_per_token_khot"]
            if prev is not None:
                self.assertLessEqual(ms, prev + 1e-12)
            prev = ms

    def test_khot_strictly_below_all_experts(self):
        res = self.run_place()
        tot = res["totals"]
        self.assertAlmostEqual(tot["k_total"], N_LAYERS * 2, places=6)
        self.assertLess(tot["ms_per_token_khot"],
                        tot["ms_per_token_all_experts"])

    def test_tier_shares_sum_to_one(self):
        res = self.run_place()
        share = sum(res["totals"]["tiers"][t]["share_of_decode_work"]
                    for t in place.TIERS)
        self.assertAlmostEqual(share, 1.0, places=9)
        self.assertAlmostEqual(
            sum(res["totals"]["tiers"][t]["ms_per_token"] for t in place.TIERS),
            res["totals"]["ms_per_token_khot"], places=9)

    def test_capacity_error_is_clear(self):
        with self.assertRaises(ValueError) as cm:
            self.run_place(vram=0, ram=0, ssd=100)
        self.assertIn("SSD", str(cm.exception))

    def test_reserve_vram_is_subtracted(self):
        res = self.run_place(vram=4 * EXPERT_4BIT, reserve_vram=EXPERT_4BIT)
        self.assertEqual(res["hardware"]["vram_bytes"], 3 * EXPERT_4BIT)
        self.assertLessEqual(res["totals"]["used"]["vram"], 3 * EXPERT_4BIT)
        with self.assertRaises(ValueError):
            self.run_place(vram=EXPERT_4BIT, reserve_vram=2 * EXPERT_4BIT)


class TestPlanIn(PlaceBase):
    def write_plan(self, bits_per_expert):
        path = self.p("plan_in.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"layers": [
                {"layer": l, "rows": [{"expert": e, "bits": b}
                                      for e, b in enumerate(bits_per_expert)]}
                for l in range(N_LAYERS)]}, f)
        return path

    def test_plan_widths_respected_in_json_bytes(self):
        plan = self.write_plan([8, 4, 3, 2])
        res = self.run_place(plan_in=plan, bits=4)
        row = {(l, r["expert"]): r for l, r in self.rows(res)}
        self.assertEqual([row[(0, e)]["bits"] for e in range(E)], [8, 4, 3, 2])
        # byte counts are the packed formula, not the f32 size and not --bits
        self.assertEqual(row[(0, 0)]["bytes"],
                         place.expert_bytes(
                             place.discover_expert_tensors(self.moe)[0][0],
                             8, "group", 32))
        self.assertEqual(row[(0, 3)]["bytes"],
                         place.expert_bytes(
                             place.discover_expert_tensors(self.moe)[0][3],
                             2, "group", 32))
        self.assertLess(row[(0, 3)]["bytes"], row[(0, 1)]["bytes"])

        # the emitted per-tensor entries agree with `quant` itself
        b = oracle.load_layer(self.moe, 0)
        for e, bits in ((0, 8), (1, 4), (2, 3), (3, 2)):
            qmap = quant.quantize_expert(b.experts[e], bits, "group", 32)
            lr = next(x for x in res["layers"] if x["layer"] == 0)
            weights = [t for t in lr["tensors"]
                       if t["expert"] == e and t["quantized"]]
            self.assertEqual(sum(t["bytes"] for t in weights),
                             quant.expert_nbytes(qmap))
            self.assertTrue(all(t["bits"] == bits for t in weights))
        self.assertEqual(len([t for t in res["layers"][0]["tensors"]
                              if t["expert"] == 0]), 3)

    def test_missing_plan_entries_fall_back_to_bits(self):
        path = self.p("partial_plan.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"layers": [{"layer": 0,
                                   "rows": [{"expert": 0, "bits": 8}]}]}, f)
        warnings = []
        res = place.place_plan(self.moe, hidden_dir=self.hidden, top_k=2,
                               plan_in=path, bits=4,
                               vram=10 ** 6, ram=0, ssd=10 ** 7,
                               log=lambda *a: None, warn=warnings.append)
        row = {(l, r["expert"]): r for l, r in self.rows(res)}
        self.assertEqual(row[(0, 0)]["bits"], 8)
        self.assertTrue(all(row[k]["bits"] == 4 for k in row if k != (0, 0)))
        self.assertTrue(any("missing from --plan-in" in w for w in warnings))

    def test_plan_metadata_sets_group_size(self):
        path = self.p("plan_meta.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"group_size": 64, "mode": "group",
                       "layers": [{"layer": 0,
                                   "rows": [{"expert": 0, "bits": 4}]}]}, f)
        res = self.run_place(plan_in=path)
        self.assertEqual(res["group_size"], 64)
        row = {(l, r["expert"]): r for l, r in self.rows(res)}
        self.assertEqual(
            row[(0, 0)]["bytes"],
            place.expert_bytes(place.discover_expert_tensors(self.moe)[0][0],
                               4, "group", 64))


class TestJoint(PlaceBase):
    def test_cap_respected_and_deterministic(self):
        a = self.run_place(joint=True)
        b = self.run_place(joint=True)
        self.assertLessEqual(a["weighted_distortion"],
                             a["distortion_cap"] + 1e-12)
        self.assertEqual(
            [(l, r["expert"], r["bits"], r["tier"]) for l, r in self.rows(a)],
            [(l, r["expert"], r["bits"], r["tier"]) for l, r in self.rows(b)])
        self.assertIsNotNone(a["frontier"])
        self.assertGreaterEqual(len(a["frontier"]), 2)
        # the frontier is monotone: more distortion, less time
        for lo, hi in zip(a["frontier"], a["frontier"][1:]):
            self.assertGreaterEqual(hi["distortion"], lo["distortion"] - 1e-15)
            self.assertLessEqual(hi["ms_per_token_khot"],
                                 lo["ms_per_token_khot"] + 1e-12)

    def test_tight_cap_keeps_more_bits(self):
        loose = self.run_place(joint=True, max_distortion=1.0)
        # best achievable (all 8-bit) is ~2.4e-2 here; 5e-2 is tight but feasible
        tight = self.run_place(joint=True, max_distortion=5e-2)
        bits_loose = sum(r["bits"] for _l, r in self.rows(loose))
        bits_tight = sum(r["bits"] for _l, r in self.rows(tight))
        self.assertGreater(bits_tight, bits_loose)
        self.assertLessEqual(tight["weighted_distortion"], 5e-2 + 1e-12)
        self.assertGreaterEqual(loose["weighted_distortion"],
                                tight["weighted_distortion"])

    def test_infeasible_cap_errors_clearly(self):
        with self.assertRaises(ValueError) as cm:
            self.run_place(joint=True, max_distortion=0.0)
        msg = str(cm.exception)
        self.assertIn("distortion cap", msg)
        self.assertIn("best achievable", msg)

        rc, _out, err = self.run_cli([
            "place", "--dir", self.moe, "--hidden-dir", self.hidden,
            "--top-k", "2", "--joint", "--max-distortion", "0",
            "--out", self.p("never.json")])
        self.assertEqual(rc, 2)
        self.assertIn("distortion cap", err)
        self.assertFalse(os.path.isfile(self.p("never.json")))

    def test_negative_cap_errors(self):
        with self.assertRaises(ValueError) as cm:
            self.run_place(joint=True, max_distortion=-1.0)
        self.assertIn(">= 0", str(cm.exception))


class TestHardware(unittest.TestCase):
    def test_auto_fallback_to_defaults(self):
        det = place.detect_hardware(ram_reader=lambda: None,
                                    vram_reader=lambda: None)
        self.assertEqual(det["ram_bytes"], place.DEFAULT_RAM_BYTES)
        self.assertEqual(det["vram_bytes"], place.DEFAULT_VRAM_BYTES)
        self.assertEqual(det["detected"], {"ram": False, "vram": False})
        self.assertTrue(any("default" in n for n in det["notes"]))

    def test_auto_uses_detected_values(self):
        det = place.detect_hardware(ram_reader=lambda: 32 * 10 ** 9,
                                    vram_reader=lambda: 6 * 10 ** 9)
        self.assertEqual(det["ram_bytes"], 32 * 10 ** 9)
        self.assertEqual(det["vram_bytes"], 6 * 10 ** 9)
        self.assertEqual(det["detected"], {"ram": True, "vram": True})

    def test_reader_exception_falls_back(self):
        def boom():
            raise RuntimeError("no ram")

        det = place.detect_hardware(ram_reader=boom,
                                    vram_reader=lambda: None)
        self.assertEqual(det["ram_bytes"], place.DEFAULT_RAM_BYTES)
        self.assertTrue(any("default" in n for n in det["notes"]))

    def test_nvidia_smi_parsing(self):
        class Out:
            returncode = 0
            stdout = "8192\n"

        self.assertEqual(place._nvidia_vram_bytes(runner=lambda cmd: Out()),
                         8192 * 1024 * 1024)
        self.assertIsNone(place._nvidia_vram_bytes(runner=lambda cmd: None))
        self.assertIsNone(place._nvidia_vram_bytes(
            runner=lambda cmd: (_ for _ in ()).throw(OSError("no smi"))))


class TestHardwareAutoPipeline(PlaceBase):
    def test_place_with_hardware_auto_fallback(self):
        fake = {
            "ram_bytes": place.DEFAULT_RAM_BYTES,
            "vram_bytes": place.DEFAULT_VRAM_BYTES,
            "detected": {"ram": False, "vram": False},
            "ram_detected": False, "vram_detected": False,
            "notes": ["nvidia-smi/VRAM probe failed; using the documented "
                      "default 8.00 GB"],
        }
        orig = place.detect_hardware
        place.detect_hardware = lambda: fake
        try:
            res = place.place_plan(self.moe, hidden_dir=self.hidden, top_k=2,
                                   hardware="auto", ssd=SSD_ROOM,
                                   log=lambda *a: None, warn=lambda m: None)
        finally:
            place.detect_hardware = orig
        self.assertEqual(res["hardware"]["hardware_mode"], "auto")
        self.assertEqual(res["hardware"]["vram_total_bytes"],
                         place.DEFAULT_VRAM_BYTES)
        self.assertEqual(res["hardware"]["ram_bytes"], place.DEFAULT_RAM_BYTES)
        self.assertEqual(res["hardware"]["detected"], fake["detected"])
        self.assertTrue(any("default" in n for n in res["hardware"]["notes"]))
        self.assertFalse(res["hardware"]["assumed"])


class TestCli(PlaceBase):
    def test_place_cli_writes_plan(self):
        out_path = self.p("place.json")
        rc, out, err = self.run_cli([
            "place", "--dir", self.moe, "--hidden-dir", self.hidden,
            "--top-k", "2", "--vram", str(3 * EXPERT_4BIT),
            "--ram", str(3 * EXPERT_4BIT), "--ssd", str(SSD_ROOM),
            "--out", out_path])
        self.assertEqual(rc, 0, err)
        self.assertIn("Placement plan", out)
        self.assertIn("tier summary", out)
        self.assertIn("all-experts-hit", out)
        self.assertIn("NOT measured tok/s", out)
        self.assertIn("not an exact optimum", out)
        self.assertTrue(os.path.isfile(out_path))
        with open(out_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(doc["format"], "fmoe-place-v1")
        self.assertEqual(doc["caveat"], place.CAVEAT)
        self.assertEqual(doc["totals"]["n_experts"], N_LAYERS * E)
        # every expert row carries a tier and every tensor name is emitted
        names = {t["name"] for lr in doc["layers"] for t in lr["tensors"]}
        self.assertEqual(len(names), N_LAYERS * E * 3)
        self.assertEqual({t["tier"] for lr in doc["layers"]
                          for t in lr["tensors"]}, set(place.TIERS))
        self.assertIn("vram_bw_bytes_per_s", doc["hardware"])

    def test_place_cli_json_and_show_layers(self):
        rc, out, err = self.run_cli([
            "place", "--dir", self.moe, "--hidden-dir", self.hidden,
            "--top-k", "2", "--vram", "3000", "--ram", "3000",
            "--ssd", str(SSD_ROOM), "--show-layers", "0",
            "--out", self.p("p2.json"), "--json"])
        self.assertEqual(rc, 0, err)
        self.assertIn("table filtered to layers [0]", out)
        self.assertNotIn("layer 1  E=", out.split("place: plan ->")[0])
        self.assertIn('"format": "fmoe-place-v1"', out)

    def test_missing_hidden_errors_unless_synthetic(self):
        rc, _out, err = self.run_cli([
            "place", "--dir", self.moe, "--hidden-dir", self.empty,
            "--top-k", "2", "--out", self.p("never2.json")])
        self.assertEqual(rc, 2)
        self.assertIn("no cached hidden states", err)
        self.assertFalse(os.path.isfile(self.p("never2.json")))

        rc, out, err = self.run_cli([
            "place", "--dir", self.moe, "--hidden-dir", self.empty,
            "--allow-synthetic", "--top-k", "1", "--out", self.p("synth.json")])
        self.assertEqual(rc, 0)
        self.assertIn("synthetic", err)
        self.assertIn("[synthetic]", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
