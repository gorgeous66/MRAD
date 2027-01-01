"""Causal correction of MRAD-CLIP false positives with frozen features."""
from collections import deque
from dataclasses import dataclass
from math import isqrt, isfinite

import torch
import torch.nn.functional as F

from online_memory import ring_context


@dataclass(frozen=True)
class CorrectionConfig:
    window: int = 32
    radius: int = 1
    context_cos: float = .85
    normal_cut: float = .5
    min_support: int = 4
    min_agreement: float = .6
    half_support: float = 6.
    scale_floor: float = .01
    distance_cap: float = .15
    max_weight: float = .35
    max_drop: float = .10
    conflict: bool = True
    conflict_support: int = 12
    conflict_agreement: float = .85
    alarm_veto: float = .90

    def __post_init__(self):
        for key in ("window", "radius", "min_support", "conflict_support"):
            if type(getattr(self, key)) is not int:
                raise ValueError(key)
        if not (0 <= self.radius <= 2 and 2 <= self.min_support <= self.window
                and self.min_support <= self.conflict_support <= self.window):
            raise ValueError("Invalid spatial radius or support/window sizes")
        if type(self.conflict) is not bool:
            raise ValueError("conflict must be boolean")
        if not (0 < self.context_cos <= 1 and 0 < self.normal_cut < self.alarm_veto <= 1
                and 0 < self.min_agreement <= self.conflict_agreement <= 1
                and 0 < self.scale_floor <= self.distance_cap <= 1
                and 0 <= self.max_weight <= 1 and 0 <= self.max_drop <= 1
                and 0 < self.half_support and isfinite(self.half_support)):
            raise ValueError("Invalid correction threshold or weight")


@dataclass
class _Frame:
    uid: str
    center: torch.Tensor
    context: torch.Tensor
    score: torch.Tensor
    low: torch.Tensor
    # Per-position normal-to-normal distance measured BEFORE insertion.
    calibration: torch.Tensor


@dataclass
class Correction:
    probabilities: torch.Tensor
    weight: torch.Tensor
    support: torch.Tensor
    ordinary: torch.Tensor
    recurring: torch.Tensor
    blocked: torch.Tensor
    frame: _Frame
    version: int
    history: int
    duplicate: bool


def _neighbors(side, radius, device):
    axis = torch.arange(-radius, radius + 1, device=device)
    dy, dx = torch.meshgrid(axis, axis, indexing="ij")
    pos = torch.arange(side * side, device=device)[:, None]
    y = pos // side + dy.flatten()
    x = pos % side + dx.flatten()
    valid = (y >= 0) & (y < side) & (x >= 0) & (x < side)
    return (y * side + x).masked_fill(~valid, 0), valid


def _local_cosine(query, history, index):
    """Return [query position, offset, frame] without a [N,K,H,D] tensor."""
    # At historical position j, compute similarity to queries around j.
    scores = torch.bmm(query[index], torch.stack(history, 1).transpose(1, 2))
    # A query at i sees history at i+offset via the opposite offset at j.
    reverse = torch.arange(index.size(1) - 1, -1, -1, device=index.device)
    return scores[index, reverse]


def _retrieve(frame, history, cfg):
    n = len(frame.score)
    idx, valid = _neighbors(isqrt(n), cfg.radius, frame.score.device)
    ctx = _local_cosine(frame.context, [f.context for f in history], idx)
    sim = _local_cosine(frame.center, [f.center for f in history], idx)
    eligible = valid[..., None] & (ctx >= cfg.context_cos)
    # Each image can cast at most one vote. Break exact ties toward the center.
    quality = sim + .25 * ctx
    quality[:, quality.size(1) // 2] += 1e-6
    best = quality.masked_fill(~eligible, -torch.inf).argmax(1)
    j = idx.gather(1, best)
    k = torch.arange(len(history), device=j.device)
    distance = (1 - sim.gather(1, best[:, None, :]).squeeze(1)).clamp_min(0)
    low = torch.stack([f.low for f in history], 1)[j, k]
    scores = torch.stack([f.score for f in history], 1)[j, k]
    return eligible.any(1), distance, low, scores


def _median(values, valid):
    return values.masked_fill(~valid, torch.nan).nanmedian(dim=1).values


def _calibrate(history, cfg):
    # Use previous samples only. Sparse positions borrow the class history.
    values = torch.stack([f.calibration for f in history], 1)
    local = values.isfinite().sum(1) >= cfg.min_support
    fallback = values.nanmedian()
    mu = torch.where(local, values.nanmedian(1).values, fallback)
    dev = (values - mu[:, None]).abs()
    mad = torch.where(local, dev.nanmedian(1).values,
                      (values - fallback).abs().nanmedian())
    scale = (1.4826 * mad).clamp_min(cfg.scale_floor)
    ready = values.isfinite().any(0).sum() >= cfg.min_support
    return mu, scale, ready


class CorrectionMemory:
    def __init__(self, config=None):
        self.cfg = config or CorrectionConfig()
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.cfg.window)
        self.version = getattr(self, "version", 0) + 1

    @torch.no_grad()
    def query(self, features, base, source, uid):
        """Same pooled patch features as the text branch. No labels or masks."""
        if (features.ndim != 3 or features.shape[0] != 1 or
                source.shape != features.shape[:2] or base.shape != (*source.shape, 2)):
            raise ValueError("Expected [1,N,D], [1,N,2] and [1,N]")
        if not all(t.isfinite().all() for t in (features, base, source)):
            raise ValueError("Non-finite input")
        c = self.cfg
        center = F.normalize(features[0].float(), dim=-1)
        score = base[0, :, 1].float()
        low = torch.maximum(score, source[0]) < c.normal_cut
        frame = _Frame(uid, center, ring_context(center), score.clone(), low,
                       torch.full_like(score, torch.nan))
        dup = any(f.uid == uid for f in self.history)
        empty = torch.zeros_like(low)
        result = Correction(base, torch.zeros_like(score), torch.zeros_like(score, dtype=torch.long),
                            empty, empty, empty, frame, self.version, len(self.history), dup)
        if dup or not self.history:
            return result

        aligned, dist, prior_low, prior_score = _retrieve(frame, self.history, c)
        refs = aligned & prior_low
        # One robust calibration observation per frame and location. Never use
        # a fused score to select pseudo normals or to update the calibration.
        frame.calibration = _median(dist, refs & low[:, None])
        if len(self.history) <= c.min_support:
            return result
        mu, scale, ready = _calibrate(self.history, c)
        z = (dist - mu[:, None]) / scale[:, None]
        match = aligned & (dist <= c.distance_cap) & (z <= 2)
        normal = match & prior_low
        count = normal.sum(1)
        ref_count = refs.sum(1)
        agreement = count / ref_count.clamp_min(1)
        veto = (score >= c.alarm_veto) & (source[0] >= c.alarm_veto)
        ordinary = ready & (count >= c.min_support) & (agreement >= c.min_agreement) & ~veto

        # Separate, weaker evidence for a frequently recurring source alarm.
        # An established normal reference that disagrees vetoes this path.
        half = len(self.history) // 2
        votes = match.sum(1)
        ratio = votes / aligned.sum(1).clamp_min(1)
        recurring = (ready & ~low & ~ordinary & ~veto & c.conflict
                     & (ref_count < c.min_support) & (votes >= c.conflict_support)
                     & (ratio >= c.conflict_agreement)
                     & (match[:, :half].sum(1) >= c.min_support)
                     & (match[:, half:].sum(1) >= c.min_support))
        result.blocked = veto | ((ref_count >= c.min_support) & (agreement < c.min_agreement))
        result.ordinary, result.recurring = ordinary, recurring
        used = torch.where(recurring[:, None], match, normal)
        support = used.sum(1)
        result.support = support
        # Distances control confidence, never the absolute anomaly score.
        proximity = (1 - .5 * _median(z, used).clamp(0, 2)).nan_to_num(0.)
        weight = (c.max_weight * support / (support + c.half_support)
                  * torch.where(recurring, .5 * ratio, agreement) * proximity)
        # Ignore variation inside the historical score band. Near-zero
        # CLIP scores get little correction even for a nearly perfect match.
        location = _median(prior_score, normal)
        spread = _median((prior_score - location[:, None]).abs(), normal)
        upper = (location + 1.4826 * spread).clamp_max(c.normal_cut)
        target = upper.nan_to_num(c.normal_cut)
        alarm_strength = (score / c.normal_cut).clamp(0, 1)
        result.weight = weight * alarm_strength * (ordinary | recurring)
        target = torch.where(recurring, torch.full_like(score, c.normal_cut), target)
        drop = (result.weight * (score - target).clamp_min(0)).clamp_max(c.max_drop)
        result.probabilities = (base + torch.stack((drop, -drop), -1)[None].to(base)).clamp(0, 1)
        return result

    def commit(self, result):
        if result.version != self.version:
            raise ValueError("Stale query")
        self.version += 1
        if not result.duplicate:
            self.history.append(result.frame)
