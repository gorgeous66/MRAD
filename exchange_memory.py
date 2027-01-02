"""V3: causal prompt exchange on matched local contrasts, without pseudo-labels."""
from collections import deque
from dataclasses import dataclass
from math import isqrt

import torch
import torch.nn.functional as F

from correction_memory import _neighbors, _local_cosine

# Same temperature as AnomalyCLIP_lib.model_load.compute_similarity
TEMPERATURE = .07


@dataclass(frozen=True)
class ExchangeConfig:
    window: int = 32
    warmup: int = 12
    radius: int = 1
    context_floor: float = .80
    strength: float = .5
    logit_cap: float = .4
    alarm_veto: float = .9
    image_mode: str = "rank"

    def __post_init__(self):
        if any(type(v) is not int for v in (self.window, self.warmup, self.radius)):
            raise ValueError("window, warmup and radius must be integers")
        if not (8 <= self.warmup <= self.window and 0 <= self.radius <= 2):
            raise ValueError("Require 8 <= warmup <= window, radius in {0,1,2}")
        if not (0 < self.context_floor <= 1 and 0 <= self.strength <= 1
                and 0 <= self.logit_cap <= 2 and 0 < self.alarm_veto <= 1):
            raise ValueError("Invalid exchange limits")
        if self.image_mode not in ("rank", "frozen", "coupled"):
            raise ValueError("Unknown image mode")


@dataclass
class _Observation:
    uid: str
    context: torch.Tensor
    residual: torch.Tensor
    contrast: torch.Tensor
    direction: torch.Tensor
    risk: float


@dataclass
class ExchangeDecision:
    frame: _Observation
    version: int
    history: int
    duplicate: bool
    probabilities: torch.Tensor
    gate: float
    shifts: dict
    matches: torch.Tensor
    references: list
    votes: torch.Tensor


def _surround(x):
    """Mean on a 5x5 ring minus 3x3. Do not count padding as observations."""
    n, d = x.shape
    side = isqrt(n)
    if side * side != n or side < 4:
        raise ValueError("Expected square patch grid without CLS")
    grid = x.T.reshape(1, d, side, side)
    grid = torch.cat([grid, torch.ones_like(grid[:, :1])], 1)
    outer = F.avg_pool2d(grid, 5, 1, 2, divisor_override=1)
    inner = F.avg_pool2d(grid, 3, 1, 1, divisor_override=1)
    ring = (outer - inner).flatten(2)[0].T
    return ring[:, :-1] / ring[:, -1:]


def _select(history):
    # Two disjoint temporal blocks. Lower half of frozen image-cache risks
    # within each block; retain complete frames, including strong local alerts.
    half = len(history) // 2
    blocks = (history[:half], history[half:])
    k = half // 2
    return [f for b in blocks for f in sorted(b, key=lambda x: x.risk)[:k]]


def _align(frame, refs, radius):
    idx, valid = _neighbors(isqrt(len(frame.context)), radius, frame.context.device)
    sim = _local_cosine(frame.context, [r.context for r in refs], idx)
    sim.masked_fill_(~valid[..., None], -torch.inf)
    # Only the surrounding context chooses the index. Prefer zero displacement
    # for ties, then inspect the raw center exactly once.
    sim[:, sim.size(1) // 2] += 1e-6
    ctx, offset = sim.max(1)
    return idx.gather(1, offset), ctx


def _structure(x, y):
    """Per-reference robust cutoff for relative residual mismatch [N,H]."""
    energy = x.square().sum(-1, keepdim=True) + y.square().sum(-1)
    dist = (x[:, None] - y).square().sum(-1) / energy.clamp_min(1e-8)
    med = dist.median(0).values
    mad = (dist - med).abs().median(0).values
    return dist <= (med + 3 * mad).clamp(.1, .85)


def _evidence(frame, refs, j):
    # Rows = visual contrasts, columns = frozen dynamic text directions.
    # All four scores use the same units and include the ring subtraction.
    k = torch.arange(len(refs), device=j.device)
    visual = torch.stack([r.contrast for r in refs], 1)[j, k]
    directions = torch.stack([r.direction for r in refs])
    tt = (frame.contrast @ frame.direction)[:, None]
    th = frame.contrast @ directions.T
    ht = (visual * frame.direction).sum(-1)
    hh = (visual * directions).sum(-1)
    own = torch.minimum(tt, hh).clamp_min(0)
    cross = torch.minimum(own, torch.minimum(th, ht)).clamp_min(0)
    return own, cross


def _aggregate(evidence, valid, split=True):
    # Failed matches count as zeros, so a tiny set of lucky neighbours
    # cannot establish a common response. Lower median requires a majority.
    x = evidence.masked_fill(~valid, 0)
    if not split:
        return x.median(1).values
    a, b = x.chunk(2, dim=1)
    return torch.minimum(a.median(1).values, b.median(1).values)


def corrected(base, shift):
    """Subtract a log-odds offset. The numerical form preserves zero changes."""
    p = base[0, :, 1].float()
    factor = torch.exp(-shift)
    updated = p * factor / (1 - p + p * factor)
    drop = torch.where(shift > 0, (p - updated).clamp_min(0), 0.).to(base.dtype)
    return (base + torch.stack((drop, -drop), -1)[None]).clamp(0, 1)


class ExchangeMemory:
    def __init__(self, config=None):
        self.cfg = config or ExchangeConfig()
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.cfg.window)
        self.version = getattr(self, "version", 0) + 1

    @torch.no_grad()
    def query(self, raw, pooled, text, base, source, image_cache, uid, ablate=False):
        c = self.cfg
        if (raw.ndim != 3 or raw.size(0) != 1 or raw.shape != pooled.shape
                or text.shape != (1, 2, raw.size(2)) or source.shape != raw.shape[:2]
                or base.shape != (*source.shape, 2) or image_cache.numel() != 1):
            raise ValueError("Expected one image, two text directions and aligned patches")
        if not all(t.isfinite().all() for t in (raw, pooled, text, base, source, image_cache)):
            raise ValueError("Non-finite exchange input")
        raw = F.normalize(raw[0].float(), dim=-1)
        pooled = pooled[0].float()
        context = _surround(raw)
        direction = (text[0, 1].float() - text[0, 0].float()) / TEMPERATURE
        frame = _Observation(uid, F.normalize(context, dim=-1), raw - context,
                             pooled - _surround(pooled), direction, image_cache.item())
        history = list(self.history)
        n = len(history)
        dup = any(x.uid == uid for x in history)
        zeros = torch.zeros_like(base[0, :, 1], dtype=torch.float32)
        names = ["V3", "no_cross", "no_structure", "one_block"] if ablate else ["V3"]
        result = ExchangeDecision(frame, self.version, n, dup, base, 0.,
                                  dict.fromkeys(names, zeros), zeros.long()[:, None][:, :0],
                                  [], zeros.bool()[:, None][:, :0])
        if n < c.warmup or dup:
            return result
        refs = _select(history)
        j, ctx = _align(frame, refs, c.radius)
        k = torch.arange(len(refs), device=j.device)
        residual = torch.stack([r.residual for r in refs], 1)[j, k]
        structural = _structure(frame.residual, residual)
        own, cross = _evidence(frame, refs, j)
        veto = (base[0, :, 1] >= c.alarm_veto) & (source[0] >= c.alarm_veto)
        aligned = (ctx >= c.context_floor) & ~veto[:, None]
        valid = aligned & structural
        result.matches = j
        result.references = [r.uid for r in refs]
        result.votes = valid & (cross > 0)
        for name in names:
            common = _aggregate(own if name == "no_cross" else cross,
                                aligned if name == "no_structure" else valid,
                                split=name != "one_block")
            result.shifts[name] = (c.strength * common).clamp_max(c.logit_cap)
        result.probabilities = corrected(base, result.shifts["V3"])
        # Only propagate a reduction to image classification for relatively
        # low independent cache risk. Ties receive the empirical midrank.
        rank = sum((h.risk < frame.risk) + .5 * (h.risk == frame.risk) for h in history) / n
        result.gate = {"frozen": 0., "coupled": 1., "rank": max(0., 1 - 2*rank)}[c.image_mode]
        return result

    def commit(self, decision):
        if decision.version != self.version:
            raise ValueError("Stale query")
        self.version += 1
        if not decision.duplicate:
            self.history.append(decision.frame)
