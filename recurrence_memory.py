"""V4: local contrast calibration by recurrence across frozen risk strata."""
from dataclasses import dataclass
from math import isqrt

import torch
import torch.nn.functional as F

from exchange_memory import TEMPERATURE, _align, _surround, corrected


@dataclass(frozen=True)
class RecurrenceConfig:
    capacity: int = 32
    warmup: int = 8
    radius: int = 1
    context_floor: float = .8
    strength: float = .5
    logit_cap: float = .4
    alarm_veto: float = .9

    def __post_init__(self):
        if any(type(v) is not int for v in (self.capacity, self.warmup, self.radius)):
            raise ValueError("capacity, warmup and radius must be integers")
        if not (8 <= self.warmup <= self.capacity and self.radius in (0, 1)):
            raise ValueError("Expected 8 <= warmup <= capacity and radius 0 or 1")
        if not (0 < self.context_floor <= 1 and 0 <= self.strength <= 1
                and 0 < self.logit_cap <= 2 and 0 < self.alarm_veto <= 1):
            raise ValueError("Invalid V4 limits")


@dataclass
class Frame:
    uid: str
    risk: float
    context: torch.Tensor
    residual: torch.Tensor
    peak: torch.Tensor
    excess: torch.Tensor


@dataclass
class RecurrenceDecision:
    frame: Frame
    version: int
    history: int
    duplicate: bool
    probabilities: torch.Tensor
    shifts: dict
    matched: torch.Tensor
    protected: torch.Tensor
    references: list


def _specificity(contrast):
    # The historical control consists of the 5x5 perimeter. Never pad
    # an edge with zero evidence. Count only real spatial observations.
    n = contrast.numel()
    side = isqrt(n)
    grid = contrast.reshape(1, 1, side, side)
    ring = torch.ones(5, 5, dtype=torch.bool, device=grid.device)
    ring[1:4, 1:4] = False
    tiles = F.unfold(F.pad(grid, (2, 2, 2, 2), value=float("nan")), 5)
    controls = tiles[0, ring.flatten()].nanmedian(0).values
    return (contrast - controls).clamp_min(0)


def _strata(evidence, refs):
    # Columns are in content-priority order. Resolve risk ties by content.
    order = sorted(range(len(refs)), key=lambda j: (refs[j].risk, refs[j].uid))
    split = len(order) // 2
    low = evidence[:, order[:split]].median(1).values
    high = evidence[:, order[split:]].median(1).values
    return torch.minimum(low, high)


def _agreement(x, y):
    # One for an identical nonzero center residual, zero for opposite or
    # unsupported structure. Both direction and amplitude matter.
    energy = x.square().sum(-1, keepdim=True) + y.square().sum(-1)
    dot = (x[:, None] * y).sum(-1)
    return (2 * dot / energy.clamp_min(1e-8)).clamp(0, 1).square()


class RecurrenceMemory:
    def __init__(self, config=None):
        self.cfg = config or RecurrenceConfig()
        self.reset()

    def reset(self):
        self.bank = {}
        self.version = getattr(self, "version", 0) + 1

    @torch.no_grad()
    def query(self, raw, pooled, text, base, source, image_cache, uid, ablate=False):
        c = self.cfg
        if (raw.ndim != 3 or raw.size(0) != 1 or raw.shape != pooled.shape
                or text.shape != (1, 2, raw.size(-1)) or base.shape != (*raw.shape[:2], 2)
                or source.shape != raw.shape[:2] or image_cache.numel() != 1):
            raise ValueError("Expected a single aligned image with two text embeddings")
        if not all(t.isfinite().all() for t in (raw, pooled, text, base, source, image_cache)):
            raise ValueError("Non-finite V4 input")
        x = F.normalize(raw[0].float(), dim=-1)
        ring = _surround(x)
        theta = (text[0, 1].float() - text[0, 0].float()) / TEMPERATURE
        logits = pooled[0].float() @ theta
        peak = (logits - _surround(logits[:, None]).flatten()).clamp_min(0)
        frame = Frame(uid, image_cache.item(), F.normalize(ring, dim=-1),
                      x - ring, peak, _specificity(peak))

        # test.py passes the SHA-256 of the image tensor, never a filename.
        refs = [self.bank[key] for key in sorted(self.bank)]
        n = len(refs)
        dup = uid in self.bank
        zero = torch.zeros_like(peak)
        veto = (base[0, :, 1] >= c.alarm_veto) & (source[0] >= c.alarm_veto)
        sizes = [k for k in (8, 16) if c.warmup <= k < c.capacity]
        names = ["V4"]
        if ablate:
            names += ["no_control", "no_strata", "no_residual", "no_ramp", "no_veto"]
            names += [f"bank_{k}" for k in sizes]
        result = RecurrenceDecision(frame, self.version, n, dup, base,
                                    dict.fromkeys(names, zero), zero.long(), veto, [])
        if n < c.warmup or dup:
            return result

        j, similarity = _align(frame, refs, c.radius)
        valid = similarity >= c.context_floor
        result.matched = valid.sum(1)
        result.references = [r.uid for r in refs]
        col = torch.arange(n, device=x.device)
        historical = torch.stack([r.residual for r in refs], 1)[j, col]
        consistency = _agreement(frame.residual, historical)
        del historical

        def evidence(field, use_residual=True):
            values = torch.stack([getattr(r, field) for r in refs], 1)[j, col]
            # Unsupported matches must count as zero, not as missing votes.
            return values.masked_fill(~valid, 0) * (consistency if use_residual else 1.)

        def shift(common, size=n, ramp=True, protect=True):
            reliability = size / (size + c.warmup) if ramp else 1.
            amount = (c.strength * reliability * torch.minimum(frame.peak, common))
            amount = amount.clamp(0, c.logit_cap)
            return amount.masked_fill(veto, 0) if protect else amount

        scores = evidence("excess")
        common = _strata(scores, refs)
        result.shifts["V4"] = shift(common)
        result.probabilities = corrected(base, result.shifts["V4"])
        if ablate:
            result.shifts.update(
                no_control=shift(_strata(evidence("peak"), refs)),
                no_strata=shift(scores.median(1).values),
                no_residual=shift(_strata(evidence("excess", False), refs)),
                no_ramp=shift(common, ramp=False),
                no_veto=shift(common, protect=False))
            for k in sizes:
                m = min(k, n)
                result.shifts[f"bank_{k}"] = shift(_strata(scores[:, :m], refs[:m]), m)
        return result

    def commit(self, decision):
        if decision.version != self.version:
            raise ValueError("Stale V4 decision")
        self.version += 1
        if not decision.duplicate:
            self.bank[decision.frame.uid] = decision.frame
            if len(self.bank) > self.cfg.capacity:
                del self.bank[max(self.bank)]
