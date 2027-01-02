"""V4 invariants and paired evaluation, using synthetic images only."""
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
from sklearn.metrics import roc_auc_score, auc
from skimage import measure

from recurrence_memory import RecurrenceConfig, RecurrenceMemory, _specificity, _agreement
from recurrence_evaluation import RecurrenceEvaluation, pixel_metrics
from exchange_evaluation import _heat_score
from utils.metrics import cal_pro_score


def inputs(sign=1, risk=.25, visual=1):
    def tokens(direction):
        x = torch.zeros(1, 49, 4)
        x[..., 0] = 1.
        x[0, 24, 1] = direction * .4
        return F.normalize(x, dim=-1)
    raw, pooled = tokens(visual), tokens(sign)
    text = F.normalize(torch.tensor([[[0., 0., 1., 0.], [0., .25, 1., 0.]]]), dim=-1)
    base = ((pooled @ text.transpose(1, 2)) / .07).softmax(-1)
    return raw, pooled, text, base, torch.full_like(base[..., 1], .3), torch.tensor([risk])


def feed(bank, key, **kw):
    d = bank.query(*inputs(**kw), str(key), True)
    bank.commit(d)
    return d


class RecurrenceTest(unittest.TestCase):
    def setUp(self):
        self.bank = RecurrenceMemory(RecurrenceConfig(radius=0))
        for i in range(8):
            self.assertTrue(torch.equal(feed(self.bank, i).probabilities, inputs()[3]))

    def test_config(self):
        obj = json.loads((Path(__file__).parents[1]/"configs/online_v4.json").read_text())
        self.assertEqual(obj.pop("mode"), "recurrence")
        self.assertEqual(RecurrenceConfig(**obj), RecurrenceConfig())
        for kw in (dict(warmup=7), dict(radius=2), dict(capacity=7), dict(strength=-1)):
            with self.assertRaises(ValueError):
                RecurrenceConfig(**kw)

    def test_duplicate_reset_and_version(self):
        repeat = feed(self.bank, 1)
        self.assertTrue(repeat.duplicate)
        self.assertTrue(torch.equal(repeat.probabilities, inputs()[3]))
        self.assertEqual(len(self.bank.bank), 8)
        d = self.bank.query(*inputs(), "new")
        self.assertNotIn("new", self.bank.bank)
        self.bank.reset()
        with self.assertRaises(ValueError):
            self.bank.commit(d)
        self.assertEqual(feed(self.bank, 1).history, 0)

    def test_controls_and_amplitude(self):
        self.assertTrue(torch.equal(_specificity(torch.ones(49)), torch.zeros(49)))
        x = torch.tensor([[0., 1.]])
        y = torch.tensor([[[0., 1.], [0., -1.], [0., .25]]])
        v = _agreement(x, y)
        self.assertEqual(v[0, 0], 1)
        self.assertEqual(v[0, 1], 0)
        self.assertTrue(0 < v[0, 2] < 1)

    def test_shared_vs_new_center(self):
        d = self.bank.query(*inputs(), "new", True)
        self.assertGreater(d.shifts["V4"][24], 0)
        self.assertLessEqual(d.shifts["V4"].max(), .4)
        self.assertTrue((d.probabilities[..., 1] <= inputs()[3][..., 1]).all())
        self.assertTrue(torch.allclose(d.probabilities.sum(-1), torch.ones(1, 49)))
        u = self.bank.query(*inputs(visual=-1), "new", True)
        self.assertEqual(u.shifts["V4"][24], 0)
        self.assertGreater(u.shifts["no_residual"][24], 0)

    def test_risk_specific_artifact(self):
        b = RecurrenceMemory(RecurrenceConfig(radius=0))
        for j in range(8):
            feed(b, j, sign=1 if j >= 3 else 0, risk=j/10.)
        d = feed(b, 10)
        self.assertEqual(d.shifts["V4"][24], 0)
        self.assertGreater(d.shifts["no_strata"][24], 0)

    def test_veto_and_no_feedback(self):
        raw, pool, t, base, src, risk = inputs()
        base[0, 24] = torch.tensor([.02, .98])
        src[0, 24] = .91
        d = self.bank.query(raw, pool, t, base, src, risk, "new", True)
        self.assertEqual(d.shifts["V4"][24], 0)
        self.assertGreater(d.shifts["no_veto"][24], 0)
        self.bank.commit(d)
        self.assertEqual(self.bank.bank["new"].peak[24], self.bank.bank["0"].peak[24])

    def test_same_seen_set_same_decision_and_nested_banks(self):
        a = RecurrenceMemory()
        b = RecurrenceMemory(RecurrenceConfig(capacity=8))
        c = RecurrenceMemory()
        for i in range(36):
            for bank, j in ((a, i), (b, i), (c, 35-i)):
                feed(bank, f"{j:02d}", risk=j/40., sign=int(j % 4 != 0))
        self.assertEqual(len(a.bank), 32)
        d = a.query(*inputs(), "unseen", True)
        f = c.query(*inputs(), "unseen")
        self.assertEqual(d.references, f.references)
        self.assertTrue(torch.equal(d.probabilities, f.probabilities))
        self.assertTrue(torch.equal(d.shifts["bank_8"], b.query(*inputs(), "unseen").shifts["V4"]))

    def test_invalid_input(self):
        x = inputs()
        x[0][0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.bank.query(*x, "bad")
        self.assertEqual(len(self.bank.bank), 8)

    def test_exact_area_and_legacy_metrics(self):
        rng = np.random.default_rng(5)
        mask = rng.random((3, 12, 12)) > .67
        pred = rng.integers(0, 24, mask.shape).astype(np.float32)/23.
        z = pixel_metrics(mask, pred)
        self.assertAlmostEqual(z["pixel_auroc"], 100*roc_auc_score(mask.ravel(), pred.ravel()))
        self.assertAlmostEqual(z["pixel_aupro"], 100*cal_pro_score(mask.astype(np.float32), pred))
        xx, yy = [], []
        for th in np.unique(pred)[::-1]:
            xx.append((pred[~mask] > th).mean())
            yy.append(np.mean([(im[r.slice][r.image] > th).mean()
                               for im, m in zip(pred, mask) for r in measure.regionprops(measure.label(m))]))
        xx.append(1.); yy.append(1.)
        k = np.searchsorted(xx, .3, "right")
        ref = auc(xx[:k]+[.3], yy[:k]+[np.interp(.3, xx, yy)])/.3
        self.assertAlmostEqual(z["pixel_aupro_fixed30"], 100*ref)
        flat = pixel_metrics(mask, np.ones_like(pred))
        self.assertAlmostEqual(flat["pixel_aupro_fixed30"], 15.)
        self.assertTrue(np.isnan(flat["pixel_aupro"]))

    def test_image_score_is_frozen(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(save_path=folder, online_ablation=True, online_trace=True,
                                   image_size=28, sigma=1, k=.7, metrics="image-level",
                                   compute_pixel_aupro=False)
            e = RecurrenceEvaluation(args, Mock(), self.bank.cfg)
            e.start("s")
            for i in range(2):
                raw, pool, t, p, src, g = inputs(risk=.2+i*.5)
                uid = str(i+9)
                d = self.bank.query(raw, pool, t, p, src, g, uid, True)
                heat, coupled = _heat_score(d.probabilities, g, args)
                pred = e.predict(pool, p, src, uid, d, g, heat, torch.tensor([coupled]), raw=raw, text=t)
                self.assertEqual(pred["V4"][1], pred["F0_base"][1])
                self.assertLess(pred["coupled_image"][1], pred["V4"][1])
                self.bank.commit(d)
                e.collect(i, pred, d, p, torch.tensor([i]), torch.zeros(1, 1, 28, 28))
            e.finish()
            with e.metrics.open() as h:
                self.assertIn("V4", {r["variant"] for r in csv.DictReader(h)})

    def test_identical_suffix_queries(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(save_path=folder, online_ablation=True, online_trace=False,
                                   image_size=28, sigma=1, k=.7, metrics="pixel-level",
                                   compute_pixel_aupro=True)
            bank = RecurrenceMemory(RecurrenceConfig(capacity=10))
            e = RecurrenceEvaluation(args, Mock(), bank.cfg)
            for category in ("a", "b"):
                bank.reset()
                e.start(category)
                for i in range(13):
                    raw, pool, t, p, src, g = inputs()
                    uid = str(i)
                    d = bank.query(raw, pool, t, p, src, g, uid, True)
                    heat, score = _heat_score(d.probabilities, g, args)
                    maps = e.predict(pool, p, src, uid, d, g, heat, torch.tensor([score]),
                                     raw=raw, text=t)
                    bank.commit(d)
                    mask = torch.zeros(1, 1, 28, 28)
                    mask[..., 12:16, 12:16] = 1
                    e.collect(i, maps, d, p, torch.tensor([1]), mask)
            e.finish()
            with e.growth.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertEqual({r["capacity"] for r in rows}, {"0", "8", "10"})
            self.assertEqual({r["queries"] for r in rows}, {"3"})
            self.assertFalse(e.heat_files)
