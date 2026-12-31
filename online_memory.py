"""Causal target-domain patch memory for MRAD. No optimizer or labels."""
from collections import deque
from dataclasses import dataclass
from math import isqrt

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class MemoryConfig:
    window: int = 64
    period: int = 8
    min_votes: int = 3
    conflict_votes: int = 8
    normal_ratio: float = 0.70
    conflict_ratio: float = 0.80
    context_cos: float = 0.85
    center_cos: float = 0.90
    source_threshold: float = 0.50
    max_weight: float = 0.75
    conflict_cap: float = 0.50
    half_support: float = 8.0
    neighbors: int = 5
    mode: str = "conflict"

    def __post_init__(self):
        for key in ("window", "period", "min_votes", "conflict_votes", "neighbors"):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        if not (2 <= self.min_votes <= self.conflict_votes <= self.window):
            raise ValueError("Require 2 <= min_votes <= conflict_votes <= window")
        if not (3 <= self.period <= self.window // 2 and self.neighbors > 0):
            raise ValueError("Require period >= 3, window >= 2 * period and neighbors > 0")
        if not self.half_support > 0 or not 0 < self.center_cos < 1:
            raise ValueError("Invalid half_support or center_cos")
        for key in ("normal_ratio", "conflict_ratio", "context_cos",
                    "source_threshold", "max_weight", "conflict_cap"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        if self.mode not in ("conflict", "normal_only", "count"):
            raise ValueError("Unknown online mode")


@dataclass
class _Frame:
    uid: str
    step: int
    center: torch.Tensor
    context: torch.Tensor
    low: torch.Tensor
    trusted: torch.Tensor


@dataclass
class Decision:
    probabilities: torch.Tensor
    weight: torch.Tensor
    target: torch.Tensor
    frame: _Frame
    eligible: torch.Tensor
    promote: torch.Tensor
    blocked: torch.Tensor
    duplicate: bool
    version: int
    history: int


def ring_context(center):
    """5x5 minus 3x3, excluding the center and immediate neighbors."""
    side = isqrt(len(center))
    if side * side != len(center) or side < 4:
        raise ValueError("Expected a square patch grid of side >= 4 without CLS")
    x = center.T.reshape(1, -1, side, side)
    outer = F.avg_pool2d(x, 5, 1, 2, divisor_override=1)
    inner = F.avg_pool2d(x, 3, 1, 1, divisor_override=1)
    return F.normalize((outer - inner).flatten(2)[0].T, dim=-1)


def _median_distance(sim, valid, k):
    """Median of up to k closest valid references per location."""
    distances = (1 - sim).masked_fill(~valid, torch.inf)
    nearest = distances.topk(min(k, len(sim)), dim=0, largest=False).values
    count = valid.sum(0).clamp(min=1, max=k)
    return nearest.gather(0, ((count - 1) // 2)[None])[0].clamp_min(0)


class OnlineMemory:
    """One aligned product stream. Call query, publish the score, then commit."""

    def __init__(self, config=MemoryConfig()):
        self.cfg = config
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.cfg.window)
        self.step = 0
        self.version = getattr(self, "version", 0) + 1
        self.quarantine = None
        self.anchor = None

    @torch.no_grad()
    def query(self, features, base, source, uid):
        """features [1,N,D], base [1,N,2], source [1,N]. Read only."""
        if (features.ndim != 3 or features.size(0) != 1 or
                source.shape != features.shape[:2] or base.shape != (*source.shape, 2)):
            raise ValueError("Expected one image, aligned [1,N,D], [1,N,2], [1,N]")
        c = self.cfg
        center = F.normalize(features[0].float(), dim=-1)
        context = ring_context(center)
        if not (torch.isfinite(center).all() & torch.isfinite(base).all()
                & torch.isfinite(source).all()):
            raise ValueError("Non-finite features or scores")
        score = base[0, :, 1].float()
        low = torch.maximum(source[0].float(), score) < c.source_threshold
        frame = _Frame(uid, self.step, center, context, low, torch.zeros_like(low))
        duplicate = any(f.uid == uid for f in self.history)
        if not self.history or duplicate:
            # A repeat must not vote, consume capacity or retrieve itself.
            return Decision(base, torch.zeros_like(score), score, frame,
                            low.new_empty((0, len(low))), frame.trusted, frame.trusted,
                            duplicate, self.version, len(self.history))

        # One aligned patch per distinct image. Match surroundings independently
        # of the center, so a missing component can still find its references.
        ctx = torch.stack([(f.context * context).sum(-1) for f in self.history])
        sim = torch.stack([(f.center * center).sum(-1) for f in self.history])
        aligned = ctx >= c.context_cos
        matches = aligned & (sim >= c.center_cos)
        trusted = torch.stack([f.trusted for f in self.history]) & aligned
        previous_low = torch.stack([f.low for f in self.history])
        votes = matches.sum(0)
        coverage = aligned.float().mean(0)
        agreement = votes / aligned.sum(0).clamp_min(1)

        # Strong conflicts need support in two separate time periods.
        periods = torch.tensor([f.step // c.period for f in self.history],
                               device=center.device)
        groups = periods[:, None] == torch.unique_consecutive(periods)[None, :]
        periods_supported = (groups.T.float() @ matches.float() >= 3).sum(0)
        stable = ((votes >= c.conflict_votes) & (agreement >= c.conflict_ratio)
                  & (periods_supported >= 2))
        ordinary = (low & ((matches & previous_low).sum(0) >= c.min_votes)
                    & (agreement >= c.normal_ratio))
        if c.mode == "normal_only":
            stable = torch.zeros_like(stable)

        distance = _median_distance(sim, trusted, c.neighbors)
        # The match boundary maps to 0.5. Tune only on held-out source classes.
        target = (distance / (2 * (1 - c.center_cos))).clamp(0, 1)
        has_ref = trusted.sum(0) >= c.min_votes
        changed = has_ref & (distance > 1 - c.center_cos)
        # Veto replacement of an established part by a new, persistent defect.
        recovered = (self.anchor * center).sum(-1) >= c.center_cos
        blocked = changed | (self.quarantine & ~recovered)
        promote = (ordinary | stable) & ~blocked

        support = (ctx.clamp(0, 1) * trusted).sum(0)
        if c.mode == "count":
            support = torch.full_like(score, len(self.history))
            coverage = torch.ones_like(score)
        weight = c.max_weight * coverage * support / (support + c.half_support)
        weight = weight * has_ref
        reducing = target < score
        # Never suppress a novel center. Upward correction needs only a
        # supported context, not a prior observation of the defect itself.
        allow_down = (ordinary | stable) & ~blocked
        weight = weight.masked_fill(reducing & ~allow_down, 0)
        weight = torch.where(reducing & ~low, weight.clamp_max(c.conflict_cap), weight)
        delta = (weight * (target - score)).to(base.dtype)
        fused = base + torch.stack((-delta, delta), dim=-1)[None]
        eligible = matches & (previous_low | stable)
        return Decision(fused.clamp(0, 1), weight, target, frame, eligible,
                        promote, blocked, False, self.version, len(self.history))

    @torch.no_grad()
    def commit(self, decision):
        """Only now may the query and its votes affect future predictions."""
        if decision.version != self.version:
            raise ValueError("Stale decision: predict and commit one image at a time")
        self.version += 1
        if decision.duplicate:
            return
        for prior, match in zip(self.history, decision.eligible):
            prior.trusted |= match & decision.promote
        frame = decision.frame
        frame.trusted = decision.promote.clone()
        if self.anchor is None:
            self.anchor = torch.zeros_like(frame.center)
        self.anchor = torch.where(decision.promote[:, None], frame.center, self.anchor)
        self.history.append(frame)
        self.quarantine = decision.blocked.clone()
        self.step += 1
