"""Label-isolated paired diagnostics for V4, with bounded CPU memory."""
import json
import tempfile
from dataclasses import asdict
from math import isqrt
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import auc
from skimage import measure

from exchange_evaluation import _heat_score, _blend
from exchange_memory import ExchangeMemory, corrected
from online_ablation import PairedEvaluation, _append
from utils.metrics import image_level_metrics


def pixel_metrics(masks, heat, pro=True):
    """Exact tie-aware AUROC, legacy sampled AUPRO, common-axis AUPRO."""
    masks = np.asarray(masks, dtype=bool).reshape(heat.shape)
    if not np.isfinite(heat).all():
        raise ValueError("Non-finite V4 map")
    neg = np.sort(heat[~masks])
    pos = np.sort(heat[masks])
    if not len(pos) or not len(neg):
        raise ValueError("Pixel metrics require both positive and negative pixels")
    left = neg.searchsorted(pos, "left").sum()
    right = neg.searchsorted(pos, "right").sum()
    result = {"pixel_auroc": 50. * (left + right) / (len(pos) * len(neg))}
    if not pro:
        return result
    del pos
    lo, hi = heat.min(), heat.max()
    # Same float32 denominator and score grid as utils.metrics.cal_pro_score.
    thresholds = (np.arange(lo, hi, (hi - lo) / 200).astype(heat.dtype)
                  if hi > lo else np.array([lo]))
    fpr = (len(neg) - neg.searchsorted(thresholds, "right")) / (~masks).astype(np.float32).sum()
    use = fpr < .30
    f = fpr[use]
    curve = np.zeros(len(f))
    area = 0.
    regions = 0
    for mask, values in zip(masks, heat):
        for r in measure.regionprops(measure.label(mask)):
            scores = np.sort(values[r.slice][r.image])
            curve += (len(scores) - scores.searchsorted(thresholds[use], "right")) / len(scores)
            # A pixel enters the region recall at its background FPR. For
            # ties, integrate the linear transition over [a,b], clipped at .30.
            a = (len(neg) - neg.searchsorted(scores, "right")) / len(neg)
            b = (len(neg) - neg.searchsorted(scores, "left")) / len(neg)
            v = np.maximum(0, .30 - (a + b) / 2)
            cross = (a < .30) & (b > .30)
            v[cross] = .5 * (.30 - a[cross]) ** 2 / (b[cross] - a[cross])
            area += v.mean() / .30
            regions += 1
    result["pixel_aupro"] = (100 * auc((f - f.min()) / np.ptp(f), curve / regions)
                             if len(f) > 1 and np.ptp(f) > 0 else float("nan"))
    result["pixel_aupro_fixed30"] = 100 * area / regions
    return result


class RecurrenceEvaluation(PairedEvaluation):
    def __init__(self, args, logger, config):
        super().__init__(args, logger)
        self.folder = Path(args.save_path)
        self.v3 = ExchangeMemory() if args.online_ablation else None
        self.trace = args.online_trace
        self.heat_files = {}
        self.capacity = config.capacity
        self.full_start = None
        self.growth = self.folder / "growth_metrics.csv"
        if self.growth.exists():
            raise FileExistsError("Use a fresh --save_path for the growth diagnostic")
        if self.trace:
            (self.folder / "trace").mkdir(exist_ok=False)
        with (self.folder / "v4_run.json").open("x") as f:
            json.dump(dict(v4=asdict(config), args=vars(args),
                           v3=asdict(self.v3.cfg) if self.v3 else None), f, indent=2, default=str)

    def start(self, name):
        if self.category is not None:
            self._evaluate()
        self.category = name
        self.full_start = None
        if self.v3:
            self.v3.reset()

    @torch.no_grad()
    def predict(self, pooled, base, source, uid, decision, cache, heat, coupled, *, raw, text):
        original_map, frozen = _heat_score(base, cache, self.args)
        maps = {"F0_base": (original_map, frozen), "V4": (heat, frozen)}
        if self.v3:
            # Only the explicit coupled control feeds V4 maps into classification.
            maps["coupled_image"] = (heat, coupled.item())
            for name, shift in decision.shifts.items():
                if name != "V4":
                    alt, _ = _heat_score(corrected(base, shift), cache, self.args)
                    maps[name] = (alt, frozen)
            prev = self.v3.query(raw, pooled, text, base, source, cache, uid, True)
            for name in ("V3", "no_cross"):
                alt, score = _heat_score(corrected(base, prev.shifts[name]), cache, self.args)
                maps[name] = (alt, _blend(frozen, score, prev.gate))
            self.v3.commit(prev)
        return maps

    def collect(self, index, predictions, decision, base, label, mask):
        if self.full_start is None and decision.history == self.capacity:
            self.full_start = len(self.labels)
        self.labels.append(int(label.item()))
        pixels = self.args.metrics != "image-level"
        if pixels:
            self.masks.append(mask.cpu().numpy().astype(bool).reshape(mask.shape[-2:]))
        for name, (heat, score) in predictions.items():
            self.records.setdefault(name, []).append(score)
            if pixels and name != "coupled_image":
                # Streaming per-class storage, including for large BTAD classes.
                if name not in self.heat_files:
                    self.heat_files[name] = tempfile.TemporaryFile(dir=self.folder)
                heat.detach().cpu().numpy().astype(np.float32, copy=False).tofile(self.heat_files[name])
        drop = (base - decision.probabilities)[0, :, 1].cpu()
        side = isqrt(drop.numel())
        gt = torch.nn.functional.adaptive_max_pool2d(mask.float(), side).flatten().bool().cpu()
        row = dict(category=self.category, index=index, label=self.labels[-1],
                   prior=decision.history, duplicate=int(decision.duplicate),
                   cache_risk=decision.frame.risk, protected=int(decision.protected.sum()),
                   corrected=int((drop > 0).sum()), gt_patches=int(gt.sum()),
                   defect_drop=float(drop[gt].sum()), bg_drop=float(drop[~gt].sum()),
                   empty_positive=int(self.labels[-1] and not gt.any()))
        row.update({key: score for key, (_, score) in predictions.items()})
        _append(self.scores, [row])
        if self.trace:
            np.savez_compressed(self.folder / "trace" / f"{index:06d}.npz",
                                references=decision.references, matched=decision.matched.cpu().numpy(),
                                veto=decision.protected.cpu().numpy(), drop=drop.numpy(), gt=gt.numpy(),
                                **{k: v.cpu().numpy() for k, v in decision.shifts.items()})

    def _evaluate(self):
        rows = []
        masks = np.stack(self.masks) if self.masks else None
        stats = {}
        growth = []
        start = self.full_start
        # No sample selection by label. Only a class with both pixel labels
        # can have a defined suffix AUROC.
        eligible = (self.v3 is not None and masks is not None and start is not None
                    and masks[start:].any() and not masks[start:].all())
        try:
            for name, scores in self.records.items():
                row = dict(category=self.category, variant=name)
                if masks is not None:
                    if name == "coupled_image":
                        row.update(stats["V4"])
                    else:
                        f = self.heat_files[name]
                        f.flush()
                        heat = np.memmap(f, mode="r", shape=masks.shape, dtype=np.float32)
                        stats[name] = pixel_metrics(masks, heat, self.args.compute_pixel_aupro)
                        if eligible and (name in ("F0_base", "V4") or name.startswith("bank_")):
                            size = (self.capacity if name == "V4" else
                                    0 if name == "F0_base" else int(name.split("_")[1]))
                            tail = pixel_metrics(masks[start:], heat[start:], self.args.compute_pixel_aupro)
                            growth.append(dict(category=self.category, variant=name,
                                               capacity=size, queries=len(masks)-start, **tail))
                        del heat
                        row.update(stats[name])
                if self.args.metrics != "pixel-level":
                    data = {self.category: dict(gt_sp=self.labels, pr_sp=scores)}
                    for metric in ("image-auroc", "image-ap"):
                        row[metric.replace("-", "_")] = 100 * image_level_metrics(
                            data, self.category, metric)
                rows.append(row)
            if growth:
                _append(self.growth, growth)
            elif self.v3 is not None and masks is not None:
                self.logger.info("No evaluable full-bank suffix for %s", self.category)
            self.summary.extend(rows)
            self._report(rows)
        finally:
            for f in self.heat_files.values():
                f.close()
            self.heat_files.clear()
            self.records.clear()
            self.masks.clear()
            self.labels.clear()
