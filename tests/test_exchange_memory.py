"""Counterexamples for V3. No dataset, weights, or GPU required."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
import torch.nn.functional as F

from exchange_evaluation import ExchangeEvaluation, _heat_score
from exchange_memory import (ExchangeConfig, ExchangeMemory, _aggregate, _surround,
                             corrected)


def scene(sign=1, prompt=1, risk=.4, raw_sign=None, side=5):
    def features(value):
        x = torch.zeros(1, side**2, 4)
        x[..., 0] = 1.
        x[:, side**2 // 2, 1] = .3 * value
        return F.normalize(x, dim=-1)
    raw = features(sign if raw_sign is None else raw_sign)
    pooled = features(sign)
    text = torch.tensor([[[0., 0., 1., 0.], [0., .2 * prompt, 1., 0.]]])
    text = F.normalize(text, dim=-1)
    base = ((pooled @ text.transpose(1, 2)) / .07).softmax(-1)
    return raw, pooled, text, base, torch.full_like(base[..., 1], .3), torch.tensor([risk])


def feed(bank, uid, **kwargs):
    decision = bank.query(*scene(**kwargs), str(uid), ablate=True)
    bank.commit(decision)
    return decision


class ExchangeTest(unittest.TestCase):
    def setUp(self):
        self.bank = ExchangeMemory(ExchangeConfig(window=12, warmup=8, radius=0))

    def prepare(self, **kwargs):
        for i in range(8):
            d = feed(self.bank, i, **kwargs)
            self.assertTrue(torch.equal(d.probabilities, scene(**kwargs)[3]))

    def test_defaults_and_validation(self):
        cfg = json.loads((Path(__file__).parents[1] / "configs/online_v3.json").read_text())
        self.assertEqual(cfg.pop("mode"), "exchange")
        self.assertEqual(ExchangeConfig(**cfg), ExchangeConfig())
        for kw in ({"warmup": 4}, {"window": 10}, {"radius": -1}, {"image_mode": "bad"},
                   {"strength": float("nan")}):
            with self.assertRaises(ValueError):
                ExchangeConfig(**kw)
        with self.assertRaises(ValueError):
            self.bank.query(*scene(sign=float("inf")), "bad")

    def test_one_sided_logit_shift(self):
        p = torch.linspace(.001, .999, 30)
        base = torch.stack([1-p, p], -1)[None]
        self.assertTrue(torch.equal(corrected(base, 0*p), base))
        y = corrected(base, torch.full_like(p, .4))
        torch.testing.assert_close(y[0, :, 1], (torch.logit(p)-.4).sigmoid())
        self.assertTrue(((base-y)[0, :, 1] <= .1).all())
        torch.testing.assert_close(y.sum(-1), torch.ones(1, 30))

    def test_repeated_bias_and_new_structure(self):
        self.prepare()
        d = self.bank.query(*scene(), "new", ablate=True)
        self.assertGreater(float(d.shifts["V3"][12]), 0)
        self.assertTrue((d.probabilities[..., 1] <= scene()[3][..., 1]).all())
        changed = self.bank.query(*scene(raw_sign=-1), "changed", ablate=True)
        self.assertEqual(float(changed.shifts["V3"][12]), 0)
        self.assertGreater(float(changed.shifts["no_structure"][12]), 0)
        unseen = self.bank.query(*scene(sign=-1), "absent", ablate=True)
        self.assertEqual(float(unseen.shifts["V3"][12]), 0)

    def test_cross_exchange_rejects_diagonal_only_evidence(self):
        # Both original prompt-image pairs signal an alarm. Cross scores flip.
        self.prepare(sign=-1, prompt=-1, raw_sign=1)
        d = self.bank.query(*scene(), "new", ablate=True)
        self.assertEqual(float(d.shifts["V3"][12]), 0)
        self.assertGreater(float(d.shifts["no_cross"][12]), 0)

    def test_two_blocks_not_one_cluster(self):
        v = torch.tensor([[1., 1., 1., 1., 0., 0.]])
        hits = v > 0
        self.assertEqual(_aggregate(v, hits, True).item(), 0.)
        self.assertEqual(_aggregate(v, hits, False).item(), 1.)

    def test_causal_rank_reset_eviction_and_duplicates(self):
        self.prepare()
        low = self.bank.query(*scene(risk=.1), "l")
        high = self.bank.query(*scene(risk=.9), "h")
        self.assertEqual((low.gate, high.gate), (1., 0.))
        self.assertEqual(len(self.bank.history), 8)
        self.bank.commit(low)
        with self.assertRaises(ValueError):
            self.bank.commit(high)
        self.assertTrue(feed(self.bank, "l").duplicate)
        self.assertEqual(len(self.bank.history), 9)
        for i in range(10, 23):
            feed(self.bank, i)
        self.assertEqual(len(self.bank.history), 12)
        self.bank.reset()
        self.assertFalse(feed(self.bank, "l").duplicate)

    def test_constant_field_and_high_alarm(self):
        for side in (4, 5, 9):
            self.assertTrue(torch.equal(_surround(torch.ones(side**2, 3)),
                                        torch.ones(side**2, 3)))
        self.prepare()
        x = list(scene())
        x[3][0, 12] = torch.tensor([.01, .99])
        x[4][0, 12] = .95
        d = self.bank.query(*x, "alarm")
        self.assertEqual(d.shifts["V3"][12].item(), 0.)

    def test_paired_evaluation_two_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(save_path=folder, image_size=20, sigma=1, k=.7,
                                   compute_pixel_aupro=False, metrics="image-pixel-level",
                                   online_trace=True, online_ablation=True)
            runner = ExchangeEvaluation(args, Mock(), self.bank.cfg)
            for group in range(2):
                runner.start(str(group))
                self.bank.reset()
                for i in range(15):
                    raw, pooled, txt, b, s, cache = scene(risk=(15-i)/16)
                    d = self.bank.query(raw, pooled, txt, b, s, cache, str(i), ablate=True)
                    heat, sc = _heat_score(d.probabilities, cache, args)
                    pred = runner.predict(pooled, b, s, str(i), d, cache, heat, torch.tensor(sc))
                    self.bank.commit(d)
                    mask = torch.zeros(1, 1, 20, 20)
                    mask[:, :, 8:12, 8:12] = i % 2
                    runner.collect(group * 15 + i, pred, d, b, torch.tensor(i%2), mask)
            runner.finish()
            with runner.metrics.open() as f:
                metrics = list(csv.DictReader(f))
            self.assertEqual(len(metrics), 24)
            with runner.scores.open() as f:
                data = list(csv.DictReader(f))
            self.assertTrue(all(r["F0_base"] == r["frozen_image"] for r in data))
            self.assertTrue(all(float(r["V3"]) <= float(r["F0_base"]) for r in data))
            self.assertEqual(data[15]["prior"], "0")
            with np.load(Path(folder)/"trace"/"000029.npz") as z:
                self.assertTrue((z["history_index"] >= 15).all())
                self.assertTrue((z["history_index"] < 29).all())

    def test_zero_strength_preserves_base(self):
        m = ExchangeMemory(ExchangeConfig(strength=0., warmup=8, radius=1))
        for i in range(10):
            d = feed(m, i)
            self.assertTrue(torch.equal(d.probabilities, scene()[3]))

    def test_runner_uses_paired_seed_deltas(self):
        from run_v3 import summarize
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder)/"a.csv", Path(folder)/"b.csv"]
            for file, a, b in zip(paths, [81., 78.], [82., 77.]):
                file.write_text(f"category,variant,image_auroc\nmean,F0_base,{a}\nmean,V3,{b}\n")
            out = Path(folder)/"summary.csv"
            summarize(paths, out)
            with out.open() as f:
                rows = list(csv.DictReader(f))
            v3 = next(r for r in rows if r["variant"] == "V3")
            self.assertEqual(float(v3["delta_vs_F0"]), 0.)
            self.assertAlmostEqual(float(v3["delta_sd"]), 2**.5)
