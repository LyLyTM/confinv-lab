import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from confinv_lab.core import (  # noqa: E402
    Context, Label, attainable_upper_ranks, eligible_labels,
    endpoint_path, gis, gis_certified, gis_collapsed, gis_naive,
    grid_labels, make_contexts, rank_path, ranks, rollout,
    select_endpoint, select_first_action_grouping, select_naive,
    select_rank_first, support_interval, supported,
)

A = Fraction(1, 10)


class TestRanks(unittest.TestCase):
    def test_support_interval_matches_supported(self):
        for alpha, n in [(A, 99), (Fraction(1, 20), 56),
                         (Fraction(1, 5), 49), (A, 19)]:
            lo, hi = support_interval(alpha, n)
            for i in range(1, 400):
                s = Fraction(i, 400)
                self.assertEqual(supported(s, alpha, n), lo <= s <= hi)

    def test_s090_needs_n99(self):
        # paper: s=.90 at alpha=.10 requires n>=99
        self.assertTrue(supported(Fraction(9, 10), A, 99))
        self.assertFalse(supported(Fraction(9, 10), A, 98))

    def test_attainable_upper_ranks_formula(self):
        for alpha, n, want in [(A, 56, 5), (Fraction(1, 20), 56, 2),
                               (Fraction(1, 100), 56, 1), (A, 99, 9)]:
            self.assertEqual(attainable_upper_ranks(alpha, n), want)
            # formula counts ranks attainable under rank clipping
            seen = {min(ranks(Fraction(i, 2000), alpha, n)[1], n)
                    for i in range(1, 2000)}
            self.assertEqual(len(seen), want)

    def test_rank_pair_cells(self):
        # interior rank cells span delta s = 1/(alpha*(n+1)) = 0.1
        ctxs = make_contexts(seed=1)
        labels = eligible_labels(grid_labels(400), A, ctxs)
        sizes = {}
        for lb in labels:
            sizes.setdefault(rank_path(lb, A, ctxs), []).append(lb)
        self.assertEqual(len(sizes), 17)
        self.assertIn(39, [len(v) for v in sizes.values()])


class TestReuseEquivalence(unittest.TestCase):
    def setUp(self):
        self.ctxs = make_contexts(seed=1)
        self.labels = eligible_labels(grid_labels(400), A, self.ctxs)

    def test_endpoint_and_rank_first_match_naive(self):
        sn = select_naive(self.labels, A, self.ctxs)
        se = select_endpoint(self.labels, A, self.ctxs)
        sr = select_rank_first(self.labels, A, self.ctxs)
        self.assertEqual(sn.costs, se.costs)
        self.assertEqual(sn.costs, sr.costs)
        self.assertEqual(sn.winner(self.labels), se.winner(self.labels))
        self.assertEqual(sn.winner(self.labels), sr.winner(self.labels))

    def test_calls_saturate_with_grid_fineness(self):
        calls = []
        for m in (50, 100, 400, 1000):
            labels = eligible_labels(grid_labels(m), A, self.ctxs)
            calls.append(select_endpoint(labels, A, self.ctxs)
                         .controller_calls)
        self.assertEqual(calls, [17, 17, 17, 17])

    def test_rank_first_constructs_fewer_endpoints(self):
        se = select_endpoint(self.labels, A, self.ctxs)
        sr = select_rank_first(self.labels, A, self.ctxs)
        self.assertEqual(se.endpoint_constructions, len(self.labels))
        self.assertEqual(sr.endpoint_constructions, sr.rank_groups)
        self.assertLess(sr.endpoint_constructions,
                        se.endpoint_constructions)

    def test_ties_and_zero_bound_merge_endpoints(self):
        c = make_contexts(seed=4, tie_round=0.5)
        labels = eligible_labels(grid_labels(400), A, c)
        sr = select_rank_first(labels, A, c)
        self.assertLess(sr.endpoint_groups, sr.rank_groups)
        c = make_contexts(seed=5, small_forecast=True)
        labels = eligible_labels(grid_labels(400), A, c)
        sr = select_rank_first(labels, A, c)
        self.assertLess(sr.endpoint_groups, sr.rank_groups)

    def test_action_absorption_needs_huge_x0(self):
        se = select_endpoint(self.labels, A, self.ctxs, x0=400.0)
        self.assertEqual(se.action_groups, se.endpoint_groups)
        se = select_endpoint(self.labels, A, self.ctxs, x0=1000.0)
        self.assertEqual(se.action_groups, 1)

    def test_first_action_grouping_is_unsafe(self):
        sn = select_naive(self.labels, A, self.ctxs, x0=90.0)
        sf = select_first_action_grouping(self.labels, A, self.ctxs,
                                          x0=90.0)
        wrong = sum(1 for k in sn.costs
                    if abs(sn.costs[k] - sf.costs[k]) > 1e-9)
        self.assertGreater(wrong, 0)
        self.assertNotEqual(sn.winner(self.labels)[2].idx,
                            sf.winner(self.labels)[2].idx)

    def test_shared_capacity_changes_costs(self):
        c = make_contexts(n_series=4, seed=7)
        labels = eligible_labels(grid_labels(200), A, c)
        capped = select_naive(labels, A, c, capacity=120.0)
        uncapped = select_naive(labels, A, c, capacity=None)
        self.assertNotEqual(capped.costs, uncapped.costs)
        self.assertNotEqual(capped.winner(labels)[2].s,
                            uncapped.winner(labels)[2].s)

    def test_stochastic_controller_breaks_reuse(self):
        ep = endpoint_path(self.labels[80], A, self.ctxs)
        costs = {rollout(ep, self.ctxs, rng=random.Random(s),
                         noise=0.05)[0] for s in range(8)}
        self.assertGreater(len(costs), 1)


class TestGis(unittest.TestCase):
    def setUp(self):
        self.ctxs = make_contexts(seed=1)
        self.labels = eligible_labels(grid_labels(400), A, self.ctxs)

    def test_certified_matches_naive_winner_and_minimizers(self):
        for shift in (0.0, 0.2, 0.5):
            c = make_contexts(seed=6, demand_shift=shift)
            labels = eligible_labels(
                grid_labels(400, offset=Fraction(1, 2)), A, c)
            g0 = gis_naive(labels, A, c)
            g1 = gis_certified(labels, A, c)
            self.assertEqual(g0.winner(labels), g1.winner(labels))

    def test_certified_evals_degrade_with_penalty_share(self):
        evals = []
        for shift in (0.0, 0.2, 0.5):
            c = make_contexts(seed=6, demand_shift=shift)
            labels = eligible_labels(
                grid_labels(400, offset=Fraction(1, 2)), A, c)
            evals.append(gis_certified(labels, A, c).full_evals)
        self.assertLess(evals[0], evals[1])
        self.assertLess(evals[1], evals[2])
        self.assertEqual(evals[2], 320)  # bound useless, all evaluated

    def test_zero_penalty_equality_reuse(self):
        c = make_contexts(seed=6, demand_inside=True)
        labels = eligible_labels(
            grid_labels(400, offset=Fraction(1, 2)), A, c)
        g = gis_certified(labels, A, c)
        self.assertEqual(g.full_evals, 1)
        self.assertEqual(g.equality_reuses, 39)

    def test_strict_exclusion_keeps_tied_minimizers(self):
        pool_l = [0.0] * 90 + [5.0] * 8 + [10.0]
        pool_u = [0.0] * 90 + [10.0] * 4 + [15.0] * 5
        c = [Context(0, 0, 100.0, 1.0, pool_l, pool_u, 100.0)]
        labels = [Label(0, Fraction(1, 2), 0),
                  Label(1, Fraction(9, 10), 1)]
        for lb in labels:
            self.assertEqual(gis(lb, A, endpoint_path(lb, A, c), c), 20.0)
        g = gis_certified(labels, A, c, strict=True)
        self.assertEqual(len(g.winner(labels)[1]), 2)
        g = gis_certified(labels, A, c, strict=False)
        self.assertEqual(len(g.winner(labels)[1]), 1)

    def test_collapsing_labels_changes_winner_under_shift(self):
        changed = 0
        for seed in range(40):
            c = make_contexts(seed=100 + seed, demand_shift=0.5)
            labels = eligible_labels(grid_labels(200), A, c)
            if gis_naive(labels, A, c).winner(labels)[2].idx != \
                    gis_collapsed(labels, A, c).winner(labels)[2].idx:
                changed += 1
        self.assertGreater(changed, 20)

    def test_duplicate_labels_priority_and_reuse(self):
        base = eligible_labels(grid_labels(50), A, self.ctxs)
        win_s = gis_naive(base, A, self.ctxs).winner(base)[2].s
        labels = eligible_labels(
            grid_labels(50, duplicates=[win_s, win_s]), A, self.ctxs)
        g0 = gis_naive(labels, A, self.ctxs)
        g1 = gis_certified(labels, A, self.ctxs)
        self.assertEqual(len(g0.winner(labels)[1]), 3)
        self.assertEqual(g0.winner(labels), g1.winner(labels))
        self.assertEqual(g1.equality_reuses, 2)


if __name__ == "__main__":
    unittest.main()
