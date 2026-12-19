"""Toy simulation of Avoiding Repeated Optimization in Conformal
Inventory Planning (arXiv:2612.25839).

Mechanism under test: a finite calibration pool maps many nominal
tail allocations s (upper-tail share of miscoverage alpha) to the
same residual ranks, the same interval (endpoint) path, and hence
the same deterministic inventory-controller inputs.  Naive evaluates
every grid label with a fresh rollout; Endpoint groups labels by
complete controller input after constructing interval paths;
Rank-first groups complete residual-rank paths before constructing
representative endpoints.  Labels are retained throughout because
the generalized interval score (GIS) weights depend on s, so
collapsing labels can change the minimum, the minimizer set and the
tie-breaking winner.  Certified GIS scoring excludes a label only
when a lower bound proves it strictly worse than an incumbent, and
reuses a score only under an exact-equality certificate.

Everything is exact where the paper is exact: s and alpha are
Fractions, ranks use the paper's ceil((n+1)(1-alpha_j)) rule, and
the controller is the deterministic minimax order-up-to rule
q* = (b*U + h*L)/(b+h) rolled over reviews (Proposition 3 setup).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from fractions import Fraction


# ------------------------------------------------------------------
# Contexts: one forecast context = (series, review).  Each carries a
# forecast, a scale, sorted directional residual pools of size n and
# the realized demand used by the rollout / GIS evaluation.
# ------------------------------------------------------------------

@dataclass
class Context:
    series: int
    review: int
    forecast: float
    scale: float
    pool_l: list  # sorted scaled lower residuals e_L
    pool_u: list  # sorted scaled upper residuals e_U
    demand: float

    @property
    def n(self) -> int:
        return len(self.pool_l)


def make_contexts(n_series=3, reviews=14, n_pool=99, seed=0,
                  base=40.0, tie_round=None, small_forecast=False,
                  demand_inside=False, demand_shift=0.0,
                  demand_noise=0.16):
    """Synthetic forecast contexts with known residual pools.

    tie_round: round residuals to this grid (creates residual ties).
    small_forecast: forecasts near zero so the L >= 0 bound merges
    endpoint paths.  demand_inside: realized demand equals the
    forecast, so every interval covers it (zero GIS penalty).
    """
    rng = random.Random(seed)
    ctxs = []
    for si in range(n_series):
        level = base * (0.7 + 0.6 * rng.random())
        for t in range(reviews):
            fc = level * (0.85 + 0.3 * rng.random())
            if small_forecast:
                fc = 2.0 + 3.0 * rng.random()
            scale = max(level, 1.0)
            pool_l, pool_u = [], []
            for _ in range(n_pool):
                # directional residuals: half the mass at exactly 0
                el = 0.0 if rng.random() < 0.5 else rng.expovariate(1 / 0.18)
                eu = 0.0 if rng.random() < 0.5 else rng.expovariate(1 / 0.22)
                if tie_round:
                    el = round(el / tie_round) * tie_round
                    eu = round(eu / tie_round) * tie_round
                pool_l.append(el)
                pool_u.append(eu)
            pool_l.sort()
            pool_u.sort()
            if demand_inside:
                demand = fc
            else:
                demand = max(0.0, fc + scale * (demand_shift
                                                + rng.gauss(0.0, demand_noise)))
            ctxs.append(Context(si, t, fc, scale, pool_l, pool_u, demand))
    return ctxs


# ------------------------------------------------------------------
# Candidates, ranks, endpoints (paper Eq. 1 and Eq. 7)
# ------------------------------------------------------------------

@dataclass(frozen=True)
class Label:
    idx: int          # identity
    s: Fraction      # nominal upper-tail share
    priority: int     # tie-breaking order (smaller wins)


def grid_labels(m, offset=Fraction(0), duplicates=()):
    """m labels with s = (i+offset)/m for i=1..m-1 style interior
    grid plus optional duplicate labels (same s, later priority)."""
    labels = []
    prio = 0
    for i in range(1, m):
        s = (Fraction(i) + offset) / m
        if 0 < s < 1:
            labels.append(Label(len(labels), s, prio))
            prio += 1
    for s in duplicates:
        labels.append(Label(len(labels), Fraction(s), prio))
        prio += 1
    return labels


def ranks(s: Fraction, alpha: Fraction, n: int):
    """Requested residual ranks (k_L, k_U), paper Eq. (1)."""
    a_u = alpha * s
    a_l = alpha * (1 - s)
    k_u = math.ceil((n + 1) * (1 - a_u))
    k_l = math.ceil((n + 1) * (1 - a_l))
    return k_l, k_u


def supported(s: Fraction, alpha: Fraction, n: int) -> bool:
    k_l, k_u = ranks(s, alpha, n)
    return k_l <= n and k_u <= n


def support_interval(alpha: Fraction, n: int):
    """Eq. (7): both ranks exist iff s in [1/(alpha(n+1)),
    1 - 1/(alpha(n+1))], provided alpha(n+1) >= 2."""
    edge = Fraction(1, 1) / (alpha * (n + 1))
    return edge, 1 - edge


def attainable_upper_ranks(alpha: Fraction, n: int) -> int:
    """Paper Sec. 4.1: under rank clipping, s in (0,1) attains
    max{1, ceil(alpha(n+1)) - 1} distinct upper ranks."""
    return max(1, math.ceil(alpha * (n + 1)) - 1)


def rank_path(label: Label, alpha: Fraction, ctxs):
    return tuple(ranks(label.s, alpha, c.n) for c in ctxs)


def endpoint_path(label: Label, alpha: Fraction, ctxs, rp=None):
    if rp is None:
        rp = rank_path(label, alpha, ctxs)
    path = []
    for c, (k_l, k_u) in zip(ctxs, rp):
        q_l = c.pool_l[min(k_l, c.n) - 1]
        q_u = c.pool_u[min(k_u, c.n) - 1]
        lo = max(0.0, c.forecast - c.scale * q_l)
        hi = c.forecast + c.scale * q_u
        path.append((lo, hi))
    return tuple(path)


def eligible_labels(labels, alpha, ctxs):
    """Rank-only eligibility: supported in every context."""
    ns = {c.n for c in ctxs}
    return [lb for lb in labels
            if all(supported(lb.s, alpha, n) for n in ns)]


# ------------------------------------------------------------------
# Deterministic controller rollout (minimax order-up-to, Eq. 6)
# ------------------------------------------------------------------

def rollout(ep, ctxs, x0=0.0, h=1.0, b=9.0, capacity=None,
            rng=None, noise=0.0):
    """Roll the deterministic controller over reviews per series.

    Returns (total_cost, action_path).  With capacity set, series
    share a per-review order capacity allocated proportionally to
    requested orders (the paper's shared-capacity limit).  With rng
    and noise > 0 the controller is stochastic: identical inputs no
    longer imply identical costs.
    """
    series_ids = sorted({c.series for c in ctxs})
    by_series = {si: [(c, e) for c, e in zip(ctxs, ep) if c.series == si]
                 for si in series_ids}
    reviews = max(c.review for c in ctxs) + 1
    x = {si: x0 for si in series_ids}
    total = 0.0
    actions = []
    for t in range(reviews):
        want = {}
        for si in series_ids:
            c, (lo, hi) = by_series[si][t]
            target = (b * hi + h * lo) / (b + h)
            want[si] = max(0.0, target - x[si])
        if capacity is not None:
            tot = sum(want.values())
            if tot > capacity and tot > 0:
                want = {si: w * capacity / tot for si, w in want.items()}
        for si in series_ids:
            c, (lo, hi) = by_series[si][t]
            order = want[si]
            if rng is not None and noise > 0:
                order = max(0.0, order * (1.0 + rng.gauss(0.0, noise)))
            actions.append(order)
            x[si] += order - c.demand
            total += h * max(x[si], 0.0) + b * max(-x[si], 0.0)
    return total, tuple(actions)


# ------------------------------------------------------------------
# Selection by rollout cost: Naive vs Endpoint vs Rank-first
# ------------------------------------------------------------------

@dataclass
class Selection:
    costs: dict = field(default_factory=dict)      # label idx -> cost
    controller_calls: int = 0
    endpoint_constructions: int = 0
    rank_groups: int = 0
    endpoint_groups: int = 0
    action_groups: int = 0

    def winner(self, labels):
        best = min(self.costs.values())
        minimizers = [lb for lb in labels if self.costs[lb.idx] == best]
        return best, minimizers, min(minimizers, key=lambda lb: lb.priority)


def select_naive(labels, alpha, ctxs, **roll_kw):
    sel = Selection()
    seen_actions = set()
    for lb in labels:
        ep = endpoint_path(lb, alpha, ctxs)
        sel.endpoint_constructions += 1
        cost, act = rollout(ep, ctxs, **roll_kw)
        sel.controller_calls += 1
        sel.costs[lb.idx] = cost
        seen_actions.add(act)
    sel.action_groups = len(seen_actions)
    return sel


def select_endpoint(labels, alpha, ctxs, **roll_kw):
    sel = Selection()
    groups = {}
    for lb in labels:
        ep = endpoint_path(lb, alpha, ctxs)
        sel.endpoint_constructions += 1
        groups.setdefault(ep, []).append(lb)
    sel.endpoint_groups = len(groups)
    seen_actions = set()
    for ep, members in groups.items():
        cost, act = rollout(ep, ctxs, **roll_kw)
        sel.controller_calls += 1
        seen_actions.add(act)
        for lb in members:
            sel.costs[lb.idx] = cost
    sel.action_groups = len(seen_actions)
    return sel


def select_rank_first(labels, alpha, ctxs, **roll_kw):
    sel = Selection()
    rank_groups = {}
    for lb in labels:
        rank_groups.setdefault(rank_path(lb, alpha, ctxs), []).append(lb)
    sel.rank_groups = len(rank_groups)
    ep_groups = {}
    for rp, members in rank_groups.items():
        ep = endpoint_path(members[0], alpha, ctxs, rp=rp)
        sel.endpoint_constructions += 1
        ep_groups.setdefault(ep, []).extend(members)
    sel.endpoint_groups = len(ep_groups)
    seen_actions = set()
    for ep, members in ep_groups.items():
        cost, act = rollout(ep, ctxs, **roll_kw)
        sel.controller_calls += 1
        seen_actions.add(act)
        for lb in members:
            sel.costs[lb.idx] = cost
    sel.action_groups = len(seen_actions)
    return sel


# ------------------------------------------------------------------
# GIS scoring (Eq. 5) and certified scoring
# ------------------------------------------------------------------

def gis(label: Label, alpha: Fraction, ep, ctxs) -> float:
    s = float(label.s)
    a = float(alpha)
    w_l = 1.0 / (a * (1.0 - s))
    w_u = 1.0 / (a * s)
    total = 0.0
    for c, (lo, hi) in zip(ctxs, ep):
        total += (hi - lo) + w_l * max(lo - c.demand, 0.0) \
            + w_u * max(c.demand - hi, 0.0)
    return total


def gis_width(ep) -> float:
    return sum(hi - lo for lo, hi in ep)


def gis_zero_penalty(ep, ctxs) -> bool:
    return all(lo <= c.demand <= hi for c, (lo, hi) in zip(ctxs, ep))


@dataclass
class GisSelection:
    scores: dict = field(default_factory=dict)  # evaluated labels only
    full_evals: int = 0
    excluded: int = 0
    equality_reuses: int = 0

    def winner(self, labels):
        best = min(self.scores.values())
        minimizers = [lb for lb in labels
                      if self.scores.get(lb.idx) == best]
        return best, minimizers, min(minimizers, key=lambda lb: lb.priority)


def gis_naive(labels, alpha, ctxs):
    out = GisSelection()
    for lb in labels:
        ep = endpoint_path(lb, alpha, ctxs)
        out.scores[lb.idx] = gis(lb, alpha, ep, ctxs)
        out.full_evals += 1
    return out


def gis_certified(labels, alpha, ctxs, strict=True):
    """Certified GIS selection.

    Lower bound per label: total width (penalties are nonnegative).
    Labels are processed in ascending lower bound so a strong
    incumbent is found early; a label is excluded only when its
    bound proves it strictly worse than the incumbent (strict=True;
    strict=False uses >= and can silently drop tied minimizers).
    Score reuse requires an exact-equality certificate: same
    endpoint path and (same s, or zero penalty on both sides so the
    score equals the width regardless of s).
    """
    out = GisSelection()
    prepared = []
    for lb in labels:
        ep = endpoint_path(lb, alpha, ctxs)
        prepared.append((gis_width(ep), lb, ep))
    prepared.sort(key=lambda t: (t[0], t[1].priority))
    best = math.inf
    cache = {}  # (ep, s) -> score ; (ep, None) -> width if zero-penalty
    for lb_width, lb, ep in prepared:
        key = (ep, lb.s)
        if key in cache:
            out.scores[lb.idx] = cache[key]
            out.equality_reuses += 1
            best = min(best, cache[key])
            continue
        if (ep, None) in cache:
            out.scores[lb.idx] = cache[(ep, None)]
            out.equality_reuses += 1
            best = min(best, cache[(ep, None)])
            continue
        worse = lb_width > best if strict else lb_width >= best
        if worse:
            out.excluded += 1
            continue
        score = gis(lb, alpha, ep, ctxs)
        out.full_evals += 1
        out.scores[lb.idx] = score
        cache[key] = score
        if gis_zero_penalty(ep, ctxs):
            cache[(ep, None)] = score  # score == width, s-independent
        best = min(best, score)
    return out


def gis_collapsed(labels, alpha, ctxs):
    """Unsafe baseline: collapse labels by endpoint path, keep the
    first label of each group, score only representatives.  This is
    what the paper warns against: GIS weights are label-specific."""
    seen = {}
    for lb in labels:
        ep = endpoint_path(lb, alpha, ctxs)
        seen.setdefault(ep, lb)
    out = GisSelection()
    for ep, lb in seen.items():
        out.scores[lb.idx] = gis(lb, alpha, ep, ctxs)
        out.full_evals += 1
    return out


# ------------------------------------------------------------------
# Unsafe reuse variants (counterexample generators)
# ------------------------------------------------------------------

def select_first_action_grouping(labels, alpha, ctxs, **roll_kw):
    """Unsafe: share a rollout when only the first implemented order
    agrees.  Equal first orders do not imply equal later states."""
    sel = Selection()
    groups = {}
    for lb in labels:
        ep = endpoint_path(lb, alpha, ctxs)
        sel.endpoint_constructions += 1
        # first order per series at review 0
        first = []
        for c, (lo, hi) in zip(ctxs, ep):
            if c.review == 0:
                target = (9.0 * hi + 1.0 * lo) / 10.0
                first.append(max(0.0, target - roll_kw.get("x0", 0.0)))
        groups.setdefault(tuple(first), []).append((lb, ep))
    for members in groups.values():
        cost, _ = rollout(members[0][1], ctxs, **roll_kw)
        sel.controller_calls += 1
        for lb, _ep in members:
            sel.costs[lb.idx] = cost
    return sel


def coverage(label, alpha, ctxs):
    ep = endpoint_path(label, alpha, ctxs)
    hit = sum(1 for c, (lo, hi) in zip(ctxs, ep)
              if lo <= c.demand <= hi)
    return hit / len(ctxs)
