"""Evaluation only. No label, path or mask is passed to either predictor."""
import json
from dataclasses import asdict
from math import isqrt
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from AnomalyCLIP_lib import get_similarity_map
from correction_memory import CorrectionMemory
from exchange_memory import corrected
from online_ablation import PairedEvaluation, _append


def _heat_score(prob, cache, args):
    sm = get_similarity_map(prob, args.image_size)
    sm = (sm[..., 1] + 1 - sm[..., 0]) / 2.
    heat = torch.from_numpy(gaussian_filter(sm.cpu(), sigma=args.sigma))
    peak = heat.flatten().topk(int(heat.numel() * .01)).values.mean()
    return heat, ((1 - args.k) * peak + args.k * cache).item()


def _blend(original, revised, gate):
    return original + gate * (revised - original)


def _peaks(heat):
    return heat.flatten().topk(int(heat.numel() * .01)).indices


class ExchangeEvaluation(PairedEvaluation):
    # Reuse class-wise metrics, keeping the classification controls on exactly
    # the same V3 heatmap without computing AUPRO three times.
    pixel_aliases = {"frozen_image": "V3", "coupled_image": "V3"}

    def __init__(self, args, logger, config):
        super().__init__(args, logger)
        self.legacy = CorrectionMemory() if args.online_ablation else None
        self.trace = getattr(args, "online_trace", False)
        self.window = config.window
        self.audit = {}
        self.folder = Path(args.save_path)
        if self.trace:
            (self.folder / "trace").mkdir(exist_ok=False)
        with (self.folder / "v3_run.json").open("x") as f:
            json.dump({"v3": asdict(config), "args": vars(args)}, f, indent=2, default=str)

    def start(self, name):
        if self.category is not None:
            self._evaluate()
        self.category = name
        if self.legacy is not None:
            self.legacy.reset()
        self.audit.clear()

    @torch.no_grad()
    def predict(self, pooled, base, source, uid, decision, cache, heat, coupled):
        original_map, original = _heat_score(base, cache, self.args)
        revised = coupled.item()
        score = _blend(original, revised, decision.gate)
        maps = {"F0_base": (original_map, original)}
        if self.legacy is not None:
            v2 = self.legacy.query(pooled, base, source, uid)
            maps["V2"] = _heat_score(v2.probabilities, cache, self.args)
            self.legacy.commit(v2)
            for name, shift in decision.shifts.items():
                if name == "V3":
                    continue
                alt_map, alt = _heat_score(corrected(base, shift), cache, self.args)
                maps[name] = (alt_map, _blend(original, alt, decision.gate))
        maps["V3"] = (heat, score)
        if self.legacy is not None:
            maps.update(frozen_image=(heat, original), coupled_image=(heat, revised))
        return maps

    def collect(self, index, predictions, decision, base, label, mask):
        self.labels.append(int(label.item()))
        if self.args.metrics != "image-level":
            self.masks.append(mask)
        for name, (heat, score) in predictions.items():
            data = self.records.setdefault(name, {"pr_sp": [], "anomaly_maps": []})
            data["pr_sp"].append(score)
            if self.args.metrics != "image-level" and name not in self.pixel_aliases:
                data["anomaly_maps"].append(heat.numpy())
        side = isqrt(base.shape[1])
        gt = torch.nn.functional.adaptive_max_pool2d(mask.float(), side).flatten().bool()
        drop = (base - decision.probabilities)[0, :, 1].cpu()
        old = _peaks(predictions["F0_base"][0])
        new = _peaks(predictions["V3"][0])
        row = dict(category=self.category, index=index, label=self.labels[-1],
                   prior=decision.history, duplicate=int(decision.duplicate),
                   image_gate=decision.gate, cache_risk=decision.frame.risk,
                   top_overlap=float(torch.isin(old, new).float().mean()),
                   top_gt_before=float(mask.flatten()[old].float().mean()),
                   top_gt_after=float(mask.flatten()[new].float().mean()))
        for region, where in (("bg", ~gt), ("defect", gt)):
            row[region + "_count"] = int(where.sum())
            row[region + "_v3_drop_sum"] = float(drop[where].sum())
            row[region + "_v3_corrected"] = int((drop[where] > 0).sum())
        # Join historical references with labels only in this separate audit,
        # after commit. These are all positive votes at modified positions.
        refs = [self.audit[key] for key in decision.references]
        matches = decision.matches.cpu()
        used = decision.votes.cpu() & (drop[:, None] > 0)
        row["positive_votes"] = int(used.sum())
        row["votes_on_defect"] = sum(int((used[:, k] & prior[matches[:, k]]).sum())
                                     for k, (_, prior) in enumerate(refs))
        if not decision.duplicate:
            self.audit[decision.frame.uid] = (index, gt)
            if len(self.audit) > self.window:
                del self.audit[next(iter(self.audit))]
        row.update({name: score for name, (_, score) in predictions.items()})
        _append(self.scores, [row])
        if self.trace:
            np.savez_compressed(
                self.folder / "trace" / f"{index:06d}.npz",
                history_index=np.array([r[0] for r in refs], dtype=np.int64),
                patch_index=matches.numpy(), votes=decision.votes.cpu().numpy(),
                top_before=old.numpy(), top_after=new.numpy(), gt=gt.numpy(),
                drop=drop.numpy(), p=base[0, :, 1].cpu().numpy(),
                **{k: v.cpu().numpy() for k, v in decision.shifts.items()})
