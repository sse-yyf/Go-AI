"""Synthetic-only tests for scripts.ratings.mj_strength."""
import json
import unittest

import numpy as np

from scripts.ratings.mj_strength import (
    StrengthPeriod, _SEATS, _fit, _midranks, _simulate, fit_strength,
)


def _schedule(n=14, m=400, seed=103):
    rng = np.random.default_rng(seed)
    p = rng.random((m, n)).argsort(axis=1)[:, :4]
    r = rng.random((m, 4)).argsort(axis=1) + 1
    d = np.datetime64("2018-12-01") + np.arange(m) % 95
    return p, r, d, [str(i) for i in range(n)], np.arange(n) % 3 != 1


def _reference(p, r, n):
    # Literally enumerate all six pairs in fixed player-ID order.
    i, j = np.triu_indices(4, 1)
    sign = np.where(p[:, i] < p[:, j], 1, -1)
    x = np.eye(n)[p[:, i]] - np.eye(n)[p[:, j]]
    s = np.eye(4)[i] - np.eye(4)[j]
    design = np.concatenate((x, np.broadcast_to(s, (*x.shape[:2], 4))), axis=2)
    design = (sign[:, :, None] * design).reshape(-1, n + 4)
    y = (sign * 0.5 * np.sign(r[:, j].astype(float) - r[:, i])).ravel()
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    return coef[:n], np.mean(np.abs(design @ coef) > 0.5 + 1e-10)


class StrengthTests(unittest.TestCase):
    def test_production_split_counts(self):
        model = StrengthPeriod(*_schedule(n=10, m=120), period="smoke")
        for kind in ("split", "pl"):
            rows = model.batch(kind, 0, 500, inner_splits=10)
            self.assertEqual(len(rows), 500)
            self.assertTrue(all(r["ok"] and r["n_splits"] == 1 for r in rows))
            self.assertEqual(rows[-1], model.batch(kind, 499, 500)[0])

    def test_sparse_and_dense_equal_all_pairs(self):
        for n in (10, 100):
            p, r, d, names, e = _schedule(n, 400)
            r[0] = [1, 2, 2, 4]
            r[1] = [3, 3, 1, 2]
            expected, outside = _reference(p, r, n)
            np.testing.assert_allclose(fit_strength(p, r, n), expected, atol=1e-8)
            diag = StrengthPeriod(p, r, d, names, e).diagnostics(include_pl=False)
            self.assertAlmostEqual(diag["out_of_bounds"], outside)
            self.assertAlmostEqual(diag["ls_v"], np.var(expected[e], ddof=1))
            self.assertEqual(diag["n_tied_games"], 2)

    def test_whole_table_validation(self):
        p, r, d, names, e = _schedule()
        r[0] = [1, 1, 3, 4]
        period = StrengthPeriod(p, r, d, names, e)
        diag = period.diagnostics()
        self.assertTrue(diag["pl_ok"])
        self.assertEqual(diag["pl_games"], len(p) - 1)
        self.assertGreater(diag["pl_spearman"], 0.5)
        row = period.batch("pl", 0, 1)[0]
        self.assertTrue(row["ok"])
        self.assertEqual(row["games_a"] + row["games_b"], len(p) - 1)
        self.assertIsNone(row["out_of_bounds"])

    def test_covariance_and_opponents_on_eligible_players(self):
        p, r, d, names, e = _schedule(m=110)
        model = StrengthPeriod(p, r, d, names, e)
        rng = np.random.default_rng(77)
        a, b = model._halves(rng, np.ones(len(d)))
        x, y = (_reference(p[ix], r[ix], len(names))[0][e] for ix in (a, b))
        expected = np.sum((x - x.mean()) * (y - y.mean())) / (len(x) - 1)
        row = model._one(r, np.ones(len(d)), np.random.default_rng(77), False, None)
        self.assertAlmostEqual(row["v"], expected)
        self.assertEqual(row["n_common"], int(e.sum()))
        overlap = []
        for player in np.flatnonzero(e):
            games = np.any(p == player, axis=1)
            left, right = (set(p[games & ix].ravel()) - {player} for ix in (a, b))
            overlap.append(len(left & right) / len(left | right))
        self.assertAlmostEqual(row["opponent_jaccard"], np.mean(overlap))
        self.assertTrue(any(row["v"] < 0 for row in model.batch("split", 0, 20)))

    def test_components_and_seat_aliasing(self):
        p, r, d, names, e = _schedule()
        q = np.tile([14, 15, 16, 17], (500, 1))
        got = fit_strength(np.vstack((p, q)), np.vstack((r, np.tile([2, 3, 4, 1], (500, 1)))), 19)
        self.assertTrue(np.isnan(got[14:]).all())
        np.testing.assert_allclose(got[:14], fit_strength(p, r, 14))
        p = np.tile([0, 1, 2, 3], (len(d), 1))
        row = StrengthPeriod(p, r, d, names, e).batch("split", 0, 1)[0]
        self.assertFalse(row["ok"])
        self.assertEqual(row["failure"], "seat_rank")
        self.assertIsNone(row["v"])
        json.dumps(row, allow_nan=False)

    def test_bootstrap_weight_equals_literal_duplicates(self):
        p, r, d, names, e = _schedule()
        model = StrengthPeriod(p, r, d, names, e)
        draw = np.arange(model.n_weeks) % 4
        w = draw[model.week]
        a, b = model._halves(np.random.default_rng(42), w)
        self.assertFalse((a & b).any())
        np.testing.assert_array_equal(a | b, w > 0)
        for month in model.months:
            self.assertLessEqual(abs(int(a[month].sum() - b[month].sum())), 1)
        for mask in (a, b):
            fit = _fit(p[mask], _midranks(r[mask])[0], len(names), w[mask])
            ref = fit_strength(np.repeat(p[mask], w[mask], axis=0),
                               np.repeat(r[mask], w[mask], axis=0), len(names))
            np.testing.assert_allclose(fit.skill, ref, atol=1e-10)
        day = np.array(["2024-12-29", "2024-12-30", "2025-01-05", "2025-01-06"],
                       dtype="datetime64[D]")
        short = StrengthPeriod(p[:4], r[:4], day, names, e)
        np.testing.assert_array_equal(short.week, [0, 1, 1, 2])

    def test_resume_and_simulation_targets(self):
        data = _schedule()
        a = StrengthPeriod(*data, period="2019")
        b = StrengthPeriod(*data, period="2019")
        for kind in ("split", "pl", "bootstrap", "fixed_player", "fixed_distribution", "narrowing"):
            full = a.batch(kind, 2, 5, inner_splits=2)
            joined = b.batch(kind, 2, 3, inner_splits=2) + b.batch(kind, 3, 5, inner_splits=2)
            self.assertEqual(full, joined)
            json.dumps(full, allow_nan=False)
            for row in full:
                self.assertEqual(row["n_success"], 1 if kind in ("split", "pl") else 2)
                self.assertGreaterEqual(row["opponent_jaccard"], 0)
                self.assertLessEqual(row["opponent_jaccard"], 1)
                if kind in ("fixed_distribution", "narrowing"):
                    sd = 0.05 * (0.8 if kind == "narrowing" else 1)
                    self.assertAlmostEqual(row["true_v"], sd**2)
                    self.assertAlmostEqual(row["target_v"], sd**2)
        p, r, d, names, e = data
        other = StrengthPeriod(len(names) - 1 - p, r, d, names[::-1], e[::-1], period="2020")
        np.testing.assert_array_equal(a._skill("fixed_player", 5, 1),
                                      other._skill("fixed_player", 5, 1)[::-1])
        self.assertEqual(a.batch("fixed_distribution", 0, 1)[0]["v"],
                         a.batch("narrowing", 0, 1, narrowing=1.0)[0]["v"])

    def test_simulation_pair_probabilities(self):
        p = np.tile(np.arange(4), (120000, 1))
        skill = np.array([0.03, -0.02, 0.08, -0.07])
        r = _simulate(p, skill, np.random.default_rng(3))
        self.assertTrue((np.sort(r, axis=1) == np.arange(1, 5)).all())
        i, j = np.triu_indices(4, 1)
        u = skill + _SEATS
        np.testing.assert_allclose((r[:, i] < r[:, j]).mean(axis=0),
                                   0.5 + u[i] - u[j], atol=0.005)

    def test_insufficient_common_and_invalid_input(self):
        p, r, d, names, e = _schedule()
        rare = StrengthPeriod(p, r, d, names, np.arange(len(names)) == 1)
        row = rare.batch("split", 0, 1)[0]
        self.assertFalse(row["ok"])
        self.assertEqual(row["failure"], "insufficient_common")
        self.assertIsNone(row["v"])
        p[0, 0] = p[0, 1]
        with self.assertRaises(ValueError):
            fit_strength(p, r, len(names))


if __name__ == "__main__":
    unittest.main()
