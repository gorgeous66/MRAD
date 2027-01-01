import json
from pathlib import Path
import unittest

import torch

from correction_memory import (CorrectionConfig, CorrectionMemory, _local_cosine,
                               _neighbors)
from online_ablation import variants
from online_memory import OnlineMemory


def inputs(value=.1, src=.1, changed=False, position=12):
    x = torch.zeros(1, 25, 4)
    x[..., 0] = 1.
    if changed:
        x[0, position, :2] = torch.tensor([0., 1.])
    score = torch.full((1, 25), .1)
    source = score.clone()
    score[0, position], source[0, position] = value, src
    return x, torch.stack([1 - score, score], -1), source


def feed(memory, uid, **kwargs):
    decision = memory.query(*inputs(**kwargs), str(uid))
    memory.commit(decision)
    return decision


class TestCorrection(unittest.TestCase):
    def test_config_and_invariants(self):
        data = json.loads((Path(__file__).parents[1] / "configs/online_v2.json").read_text())
        self.assertEqual(data.pop("mode"), "correction")
        self.assertEqual(CorrectionConfig(**data), CorrectionConfig())
        for bad in ({"radius": -1}, {"max_drop": 1.1}, {"window": 3}, {"scale_floor": 0},
                    {"conflict": "false"}, {"half_support": float("inf")}):
            with self.assertRaises(ValueError):
                CorrectionConfig(**bad)

    def test_exact_local_retrieval_and_border(self):
        torch.manual_seed(7)
        q, h = torch.randn(25, 4), [torch.randn(25, 4) for _ in range(3)]
        for r in range(3):
            idx, valid = _neighbors(5, r, q.device)
            self.assertEqual(int(valid[0].sum()), (r + 1)**2)
            actual = _local_cosine(q, h, idx)
            expected = (q[:, None, None] * torch.stack(h, 1)[idx]).sum(-1)
            torch.testing.assert_close(actual[valid], expected[valid])

    def test_warmup_and_causal_writes(self):
        m = CorrectionMemory()
        for i in range(5):
            d = feed(m, i)
            self.assertTrue(torch.equal(d.probabilities, inputs()[1]))
        a = m.query(*inputs(.8), "a")
        b = m.query(*inputs(.8), "b")
        self.assertEqual(len(m.history), 5)
        self.assertTrue(a.ordinary[12])
        self.assertLess(a.probabilities[0, 12, 1], .8)
        self.assertGreaterEqual(a.probabilities[0, 12, 1], .7 - 1e-6)
        self.assertFalse(a.frame.low[12])
        m.commit(a)
        with self.assertRaises(ValueError):
            m.commit(b)
        self.assertTrue(feed(m, "a").duplicate)
        self.assertEqual(len(m.history), 6)
        m.reset()
        self.assertFalse(feed(m, "a", value=.8).weight.any())

    def test_veto_novelty_and_spatial_shift(self):
        for radius in (0, 1, 2):
            m = CorrectionMemory(CorrectionConfig(radius=radius))
            for i in range(9):
                feed(m, i, changed=True, position=13)
            shifted = m.query(*inputs(.8, changed=True), "shifted")
            self.assertEqual(bool(shifted.ordinary[12]), radius > 0)
            self.assertEqual(bool(shifted.blocked[12]), radius == 0)
            alarm = m.query(*inputs(.99, .99), "veto")
            self.assertTrue(alarm.blocked[12])
            self.assertEqual(alarm.probabilities[0, 12, 1], inputs(.99)[1][0, 12, 1])

    def test_repeated_conflict_needs_two_halves_and_normal_calibration(self):
        for enabled in (True, False):
            m = CorrectionMemory(CorrectionConfig(conflict=enabled))
            decisions = [feed(m, i, value=.85, src=.85) for i in range(13)]
            self.assertFalse(decisions[-2].recurring.any())
            self.assertEqual(bool(decisions[-1].recurring[12]), enabled)
            self.assertEqual(bool(decisions[-1].probabilities[0, 12, 1] < .85), enabled)
            self.assertFalse(decisions[-1].frame.low[12])
        m = CorrectionMemory()
        x, base, src = inputs()
        base[..., 1], base[..., 0], src[:] = .8, .2, .8
        for i in range(16):
            d = m.query(x, base, src, str(i))
            m.commit(d)
            self.assertTrue(torch.equal(d.probabilities, base))

    def test_never_raises_and_bounded_history(self):
        m = CorrectionMemory(CorrectionConfig(window=12))
        for i in range(26):
            value = (i % 10) * .1
            d = feed(m, i, value=value)
            base = inputs(value)[1]
            self.assertTrue((d.probabilities[..., 1] <= base[..., 1]).all())
            torch.testing.assert_close(d.probabilities.sum(-1), torch.ones(1, 25))
            self.assertLessEqual(len(m.history), 12)

    def test_ablation_directions(self):
        v1, v2 = OnlineMemory(), CorrectionMemory()
        for i in range(8):
            feed(v1, i)
            feed(v2, i)
        args = inputs(.2, changed=True)
        old = v1.query(*args, "x")
        new = v2.query(*args, "x")
        data = variants(args[1], old, new)
        self.assertTrue((data["F1_up"][..., 1] >= args[1][..., 1]).all())
        self.assertTrue((data["F2_down"][..., 1] <= args[1][..., 1]).all())
        self.assertGreater(data["F3_legacy"][0, 12, 1], .2)
        self.assertEqual(data["F4_no_blocked_up"][0, 12, 1], args[1][0, 12, 1])
        torch.testing.assert_close(data["F1_up"] + data["F2_down"], args[1] + old.probabilities)

    def test_paired_evaluation_metrics_and_reset(self):
        import csv
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import Mock
        from online_ablation import PairedEvaluation

        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(save_path=folder, image_size=20, sigma=1, k=.7,
                                   compute_pixel_aupro=True, metrics="image-pixel-level")
            runner = PairedEvaluation(args, Mock())
            new = CorrectionMemory()
            for category in ("a", "b"):
                new.reset()
                runner.start(category)
                self.assertFalse(runner.legacy.history)
                for i in range(2):
                    x, base, src = inputs(value=.1 + .7 * i)
                    mask = torch.zeros(1, 1, 20, 20)
                    mask[:, :, 8:12, 8:12] = i
                    decision = new.query(x, base, src, str(i))
                    heat = mask[0] * .8 + torch.linspace(0, .1, 400).view(1, 20, 20)
                    maps = runner.predict(x, base, src, str(i), decision, torch.tensor([float(i)]),
                                          heat, torch.tensor([float(i)]))
                    new.commit(decision)
                    runner.collect(i, maps, decision, base, torch.tensor([i]), mask)
            runner.finish()
            with runner.metrics.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3 * 7)
            self.assertTrue(all(float(r["image_auroc"]) == 100 for r in rows))
            self.assertTrue(all(0 <= float(r["pixel_aupro"]) <= 100.01 for r in rows))
            with self.assertRaises(FileExistsError):
                PairedEvaluation(args, Mock())
