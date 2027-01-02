"""Paired, one-forward diagnostics for the legacy memory and the V2 correction."""
import csv
from math import isqrt
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from tabulate import tabulate

from AnomalyCLIP_lib import get_similarity_map
from online_memory import OnlineMemory
from utils.metrics import image_level_metrics, pixel_level_metrics


def variants(base, legacy, correction):
    """Split the actual legacy change before spatial operations and pooling."""
    old = legacy.probabilities
    new = correction.probabilities
    increase = old[..., 1:] > base[..., 1:]
    return {
        "F0_base": base,
        "F1_up": torch.where(increase, old, base),
        "F2_down": torch.where(increase, base, old),
        "F3_legacy": old,
        "F4_no_blocked_up": torch.where(increase & legacy.blocked[:, None], base, old),
        "V2_normal": torch.where(correction.recurring[:, None], base, new),
        "V2": new,
    }


def _append(path, rows):
    first = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if first:
            writer.writeheader()
        writer.writerows(rows)


class PairedEvaluation:
    """Retain only one class of maps. Labels are collected after both commits."""

    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.legacy = OnlineMemory()
        self.scores = Path(args.save_path) / "paired_scores.csv"
        self.metrics = Path(args.save_path) / "paired_metrics.csv"
        if self.scores.exists() or self.metrics.exists():
            raise FileExistsError("Use a fresh --save_path for paired evaluation")
        self.summary = []
        self.records = {}
        self.category = None
        self.labels = []
        self.masks = []

    def start(self, name):
        if self.category is not None:
            self._evaluate()
        self.category = name
        self.legacy.reset()

    @torch.no_grad()
    def predict(self, raw, base, source, uid, correction, image_cache, v2_map, v2_score):
        legacy = self.legacy.query(raw, base, source, uid)
        maps = {}
        for name, prob in variants(base, legacy, correction).items():
            if name == "V2":
                maps[name] = (v2_map, v2_score.item())
                continue
            sm = get_similarity_map(prob, self.args.image_size)
            sm = (sm[..., 1] + 1 - sm[..., 0]) / 2.0
            heat = torch.from_numpy(gaussian_filter(sm.cpu(), sigma=self.args.sigma))
            peak = heat.flatten().topk(int(heat.numel() * .01)).values.mean()
            score = (1 - self.args.k) * peak + self.args.k * image_cache
            maps[name] = (heat, score.item())
        self.legacy.commit(legacy)
        return maps, legacy

    def collect(self, index, predictions, decision, base, label, mask):
        maps, legacy = predictions
        self.labels.append(int(label.item()))
        if self.args.metrics != "image-level":
            self.masks.append(mask)
        for name, (heat, score) in maps.items():
            data = self.records.setdefault(name, {"pr_sp": [], "anomaly_maps": []})
            data["pr_sp"].append(score)
            if self.args.metrics != "image-level":
                data["anomaly_maps"].append(heat.numpy())
        side = isqrt(base.shape[1])
        gt = torch.nn.functional.adaptive_max_pool2d(mask.float(), side).flatten().bool()
        delta = (decision.probabilities - base)[0, :, 1].cpu()
        v1 = (legacy.probabilities - base)[0, :, 1].cpu()
        row = dict(category=self.category, index=index, label=self.labels[-1],
                   prior=decision.history, duplicate=int(decision.duplicate),
                   v1_blocked_up=int((legacy.blocked.cpu() & (v1 > 0)).sum()),
                   v2_recurring=int(decision.recurring.sum()), v2_blocked=int(decision.blocked.sum()))
        for region, where in (("bg", ~gt), ("defect", gt)):
            row[region + "_count"] = int(where.sum())
            row[region + "_v1_up_sum"] = float(v1[where].clamp_min(0).sum())
            row[region + "_v1_down_sum"] = float((-v1[where]).clamp_min(0).sum())
            row[region + "_v2_drop_sum"] = float(-delta[where].sum())
            row[region + "_v2_corrected"] = int((delta[where] < 0).sum())
            row[region + "_v2_candidates"] = int((decision.frame.low.cpu() & where).sum())
        row.update({name: score for name, (_, score) in maps.items()})
        _append(self.scores, [row])

    def _evaluate(self):
        obj = self.category
        masks = torch.cat(self.masks) if self.masks else None
        rows = []
        pixels = {}
        for name, data in self.records.items():
            data["gt_sp"] = self.labels
            result = {obj: data}
            row = dict(category=obj, variant=name)
            alias = getattr(self, "pixel_aliases", {}).get(name)
            if masks is not None and alias is not None:
                row.update(pixels[alias])
            elif masks is not None:
                data["imgs_masks"] = masks
                data["anomaly_maps"] = np.concatenate(data["anomaly_maps"])
                row["pixel_auroc"] = 100 * pixel_level_metrics(result, obj, "pixel-auroc")
                if self.args.compute_pixel_aupro:
                    row["pixel_aupro"] = 100 * pixel_level_metrics(result, obj, "pixel-aupro")
                data["anomaly_maps"] = None
                pixels[name] = {k: v for k, v in row.items() if k.startswith("pixel_")}
            if self.args.metrics != "pixel-level":
                row["image_auroc"] = 100 * image_level_metrics(result, obj, "image-auroc")
                row["image_ap"] = 100 * image_level_metrics(result, obj, "image-ap")
            rows.append(row)
        self.summary.extend(rows)
        self._report(rows)
        self.records.clear()
        self.masks.clear()
        self.labels.clear()

    def _report(self, rows):
        _append(self.metrics, rows)
        self.logger.info("\n%s", tabulate(rows, headers="keys", tablefmt="pipe", floatfmt=".4f"))

    def finish(self):
        self._evaluate()
        averages = []
        for name in dict.fromkeys(row["variant"] for row in self.summary):
            subset = [row for row in self.summary if row["variant"] == name]
            row = dict(category="mean", variant=name)
            for key in subset[0]:
                if key not in row:
                    row[key] = np.mean([s[key] for s in subset])
            averages.append(row)
        self._report(averages)
