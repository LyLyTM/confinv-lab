"""Benchmark tables for confinv-lab (arXiv:2612.25839 toy)."""

import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from confinv_lab.core import (  # noqa: E402
    attainable_upper_ranks, coverage, eligible_labels, endpoint_path,
    gis, gis_certified, gis_collapsed, gis_naive, grid_labels,
    make_contexts, rank_path, ranks, rollout, select_endpoint,
    select_first_action_grouping, select_naive, select_rank_first,
    support_interval,
)

A = Fraction(1, 10)


def hdr(t):
    print(f"\n== {t} ==")


def main():
    t0 = time.time()
    ctxs = make_contexts(seed=1)

    hdr("1. Grid fineness: naive calls grow, endpoint calls saturate")
    print("m labels eligible naive endpoint rankfirst ep_groups winner_s same")
    for m in (10, 20, 50, 100, 200, 400, 1000):
        labels = eligible_labels(grid_labels(m), A, ctxs)
        sn = select_naive(labels, A, ctxs)
        se = select_endpoint(labels, A, ctxs)
        sr = select_rank_first(labels, A, ctxs)
        same = sn.costs == se.costs == sr.costs
        print(m, m - 1, len(labels), sn.controller_calls,
              se.controller_calls, sr.controller_calls,
              se.endpoint_groups, float(sn.winner(labels)[2].s), same)

    hdr("2. Pool size n: support widens, distinct paths grow ~alpha*n")
    print("n support_lo support_hi eligible(m=400) ep_groups naive_calls")
    for n in (19, 49, 99, 199, 499, 999):
        c = make_contexts(n_pool=n, seed=2)
        labels = eligible_labels(grid_labels(400), A, c)
        se = select_endpoint(labels, A, c)
        lo, hi = support_interval(A, n)
        print(n, round(float(lo), 3), round(float(hi), 3), len(labels),
              se.endpoint_groups, len(labels))

    hdr("3. Alpha sweep: attainable upper ranks (paper formula vs seen)")
    print("alpha n formula seen_upper eligible(m=400) ep_groups")
    for alpha in (Fraction(1, 100), Fraction(1, 20), Fraction(1, 10),
                  Fraction(1, 5), Fraction(3, 10)):
        for n in (56, 99):
            seen = {ranks(Fraction(i, 400), alpha, n)[1]
                    for i in range(1, 400)
                    if ranks(Fraction(i, 400), alpha, n)[1] <= n}
            c = make_contexts(n_pool=n, seed=3)
            labels = eligible_labels(grid_labels(400), alpha, c)
            se = select_endpoint(labels, alpha, c)
            print(float(alpha), n, attainable_upper_ranks(alpha, n),
                  len(seen), len(labels), se.endpoint_groups)

    hdr("4. Residual ties merge rank paths into fewer endpoint paths")
    print("tie_round rank_groups endpoint_groups labels")
    for tr in (None, 0.05, 0.1, 0.2, 0.5):
        c = make_contexts(seed=4, tie_round=tr)
        labels = eligible_labels(grid_labels(400), A, c)
        sr = select_rank_first(labels, A, c)
        print(tr, sr.rank_groups, sr.endpoint_groups, len(labels))

    hdr("5. Zero lower bound merges endpoints (small forecasts)")
    for small in (False, True):
        c = make_contexts(seed=5, small_forecast=small)
        labels = eligible_labels(grid_labels(400), A, c)
        sr = select_rank_first(labels, A, c)
        print("small_forecast", small, "rank_groups", sr.rank_groups,
              "endpoint_groups", sr.endpoint_groups)

    hdr("6. Action absorption: high x0 merges actions, not endpoints")
    print("x0 endpoint_groups action_groups calls_endpoint")
    labels = eligible_labels(grid_labels(400), A, ctxs)
    for x0 in (0.0, 30.0, 60.0, 90.0, 150.0, 400.0, 1000.0):
        se = select_endpoint(labels, A, ctxs, x0=x0)
        print(x0, se.endpoint_groups, se.action_groups,
              se.controller_calls)

    hdr("7. Unsafe: group by first order only")
    for x0 in (0.0, 60.0, 90.0):
        sn = select_naive(labels, A, ctxs, x0=x0)
        sf = select_first_action_grouping(labels, A, ctxs, x0=x0)
        wrong = sum(1 for k in sn.costs if abs(sn.costs[k] - sf.costs[k]) > 1e-9)
        maxerr = max(abs(sn.costs[k] - sf.costs[k]) for k in sn.costs)
        print("x0", x0, "calls", sf.controller_calls, "vs naive",
              sn.controller_calls, "wrong_labels", wrong,
              "max_err", round(maxerr, 2),
              "winner_same", sn.winner(labels)[2].idx == sf.winner(labels)[2].idx)

    hdr("8. Certified GIS vs naive GIS across grid sizes")
    print("m labels naive_evals cert_evals excluded reuse winner_same minimizers_same")
    for m in (20, 50, 100, 200, 400, 1000):
        labels = eligible_labels(grid_labels(m), A, ctxs)
        g0 = gis_naive(labels, A, ctxs)
        g1 = gis_certified(labels, A, ctxs)
        w0, w1 = g0.winner(labels), g1.winner(labels)
        print(m, len(labels), g0.full_evals, g1.full_evals, g1.excluded,
              g1.equality_reuses, w0[2].idx == w1[2].idx,
              [lb.idx for lb in w0[1]] == [lb.idx for lb in w1[1]])

    hdr("9. Collapsing GIS labels by endpoint (unsafe) over seeds")
    for shift in (0.0, 0.2, 0.35, 0.5):
        diff_winner = 0
        trials = 40
        for seed in range(trials):
            c = make_contexts(seed=100 + seed, demand_shift=shift)
            labels = eligible_labels(grid_labels(200), A, c)
            g0 = gis_naive(labels, A, c)
            g2 = gis_collapsed(labels, A, c)
            if g0.winner(labels)[2].idx != g2.winner(labels)[2].idx:
                diff_winner += 1
        print(f"demand_shift={shift} seeds={trials} "
              f"winner_changed={diff_winner}")

    hdr("10. Certified GIS degrades as penalties dominate width")
    for shift in (0.0, 0.1, 0.2, 0.35, 0.5):
        c = make_contexts(seed=6, demand_shift=shift)
        labels = eligible_labels(grid_labels(400, offset=Fraction(1, 2)),
                                 A, c)
        g1 = gis_certified(labels, A, c)
        print("demand_shift", shift, "labels", len(labels),
              "full_evals", g1.full_evals, "excluded", g1.excluded,
              "equality_reuses", g1.equality_reuses)
    c = make_contexts(seed=6, demand_inside=True)
    labels = eligible_labels(grid_labels(400, offset=Fraction(1, 2)), A, c)
    g1 = gis_certified(labels, A, c)
    print("demand_inside labels", len(labels), "full_evals",
          g1.full_evals, "excluded", g1.excluded,
          "equality_reuses", g1.equality_reuses)

    hdr("11. Exclusion bound >= instead of > drops tied minimizers")
    from confinv_lab.core import Context, Label
    # one context; two labels, distinct intervals, equal width 20,
    # demand inside both -> GIS tied at 20, no equality certificate
    pool_l = [0.0] * 90 + [5.0] * 8 + [10.0]
    pool_u = [0.0] * 90 + [10.0] * 4 + [15.0] * 5
    c = [Context(0, 0, 100.0, 1.0, pool_l, pool_u, 100.0)]
    labels = [Label(0, Fraction(1, 2), 0), Label(1, Fraction(9, 10), 1)]
    for lb in labels:
        print("label s", float(lb.s), "interval",
              endpoint_path(lb, A, c)[0], "gis",
              gis(lb, A, endpoint_path(lb, A, c), c))
    for strict in (True, False):
        g = gis_certified(labels, A, c, strict=strict)
        print("strict", strict, "minimizers_found",
              len(g.winner(labels)[1]), "excluded", g.excluded)

    hdr("12. Duplicate labels: same s, priority decides the winner")
    base = grid_labels(50)
    win_s = gis_naive(eligible_labels(base, A, ctxs), A, ctxs) \
        .winner(eligible_labels(base, A, ctxs))[2].s
    labels = eligible_labels(grid_labels(50, duplicates=[win_s, win_s]),
                             A, ctxs)
    g0 = gis_naive(labels, A, ctxs)
    g1 = gis_certified(labels, A, ctxs)
    print("winner_s", float(win_s), "naive_minimizers",
          len(g0.winner(labels)[1]), "cert_minimizers",
          len(g1.winner(labels)[1]), "cert_reuses", g1.equality_reuses,
          "winner_idx", g0.winner(labels)[2].idx)

    hdr("13. Shared capacity: per-series reuse breaks (paper limit)")
    c = make_contexts(n_series=4, seed=7)
    labels = eligible_labels(grid_labels(200), A, c)
    for cap in (None, 400.0, 200.0, 120.0, 80.0):
        sn = select_naive(labels, A, c, capacity=cap)
        # unsafe: reuse the uncapped cost for the same endpoint path
        su = select_naive(labels, A, c, capacity=None)
        wrong = sum(1 for k in sn.costs
                    if abs(sn.costs[k] - su.costs[k]) > 1e-9)
        print("capacity", cap, "winner_s", float(sn.winner(labels)[2].s),
              "labels_where_uncapped_reuse_wrong", wrong, "/", len(labels))

    hdr("14. Stochastic controller: same input, different cost")
    labels = eligible_labels(grid_labels(200), A, ctxs)
    ep = endpoint_path(labels[len(labels) // 2], A, ctxs)
    costs = [rollout(ep, ctxs, rng=random.Random(s), noise=0.05)[0]
             for s in range(8)]
    det = rollout(ep, ctxs)[0]
    print("deterministic", round(det, 2), "stochastic_min",
          round(min(costs), 2), "max", round(max(costs), 2),
          "spread_pct", round(100 * (max(costs) - min(costs)) / det, 2))

    hdr("15. Op-count crossover: Endpoint vs Rank-first")
    print("construct_weight endpoint_ops rankfirst_ops winner")
    labels = eligible_labels(grid_labels(400), A, ctxs)
    se = select_endpoint(labels, A, ctxs)
    sr = select_rank_first(labels, A, ctxs)
    n_ctx = len(ctxs)
    # per context: endpoint construction weight w (float ops), rank
    # computation weight 1 (exact Fraction ceil), hashing a path
    # element 0.2.  Endpoint constructs+hashes every label's path;
    # Rank-first computes+hashes every label's rank path, then
    # constructs only representative endpoint paths.
    for w in (0.05, 0.2, 0.5, 1.0, 2.0, 5.0):
        e_ops = len(labels) * n_ctx * (w + 0.2)
        r_ops = len(labels) * n_ctx * (1.0 + 0.2) \
            + sr.endpoint_constructions * n_ctx * w
        print(w, round(e_ops), round(r_ops),
              "endpoint" if e_ops <= r_ops else "rank-first")

    hdr("16. Selection objective: cost vs GIS vs coverage")
    print("seed cost_winner_s gis_winner_s cov_at_cost cov_at_gis nominal")
    for seed in range(6):
        c = make_contexts(seed=200 + seed, demand_noise=0.35)
        labels = eligible_labels(grid_labels(200), A, c)
        wc = select_naive(labels, A, c).winner(labels)[2]
        wg = gis_naive(labels, A, c).winner(labels)[2]
        print(seed, float(wc.s), float(wg.s),
              round(coverage(wc, A, c), 3), round(coverage(wg, A, c), 3),
              1 - float(A))

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
