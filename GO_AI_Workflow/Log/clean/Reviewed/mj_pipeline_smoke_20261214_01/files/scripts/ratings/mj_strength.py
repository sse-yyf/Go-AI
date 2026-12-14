"""Split-sample dispersion of seat-adjusted four-player results.

The period caller assigns player indices and supplies games in initial seat
order. Repeat indices are absolute. No random state is stored in checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.stats import rankdata


_CG_TOL = {"rtol" if "rtol" in inspect.signature(cg).parameters else "tol": 1e-9}
_KINDS = ("split", "pl", "bootstrap", "fixed_player", "fixed_distribution", "narrowing")
_SD = 0.05
_SEATS = np.array([0.015, 0.005, -0.005, -0.015])


def _validate(players, ranks, n):
    p = np.asarray(players)
    r = np.asarray(ranks, dtype=float)
    if p.ndim != 2 or p.shape[1] != 4 or p.shape != r.shape or p.dtype.kind not in "iu":
        raise ValueError("Expected integer player IDs and ranks with matching shape (games, 4)")
    if np.any((p < 0) | (p >= n)) or np.any(np.diff(np.sort(p, axis=1), axis=1) == 0):
        raise ValueError("Each game needs four distinct, valid player IDs")
    if not np.all(np.isfinite(r) & (r >= 1) & (r <= 4)):
        raise ValueError("Invalid rank")
    return p.astype(np.int64, copy=False), r


def _midranks(r):
    # Equal ranks receive half a win against each tied opponent.
    ordered = np.sort(r, axis=1)
    tied = (np.diff(ordered, axis=1) == 0).any(axis=1)
    if (ordered[~tied] != np.arange(1, 5)).any():
        raise ValueError("Untied ranks must be a permutation of 1, 2, 3, 4")
    if tied.any():
        r = r.copy()
        r[tied] = rankdata(r[tied], axis=1)
    return r, tied


def _variance(x):
    return float(np.var(x, ddof=1)) if len(x) > 1 else None


def _spearman(x, y):
    if len(x) < 2 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def _least_squares(p, r, w, graph, counts):
    """Solve the six equally weighted comparisons per table by elimination.

    The within-table normal matrix is 4I - 11' and the score is 2.5 - rank.
    Eliminate the players first, test the remaining three seat contrasts for
    identification, then back-substitute. The fourth seat is the reference.
    """
    n = len(counts)
    seat_counts = np.column_stack([np.bincount(col, w, n) for col in p.T])
    cross = 4 * seat_counts[:, :3] - counts[:, None]
    score = w[:, None] * (2.5 - r)
    b = np.column_stack((np.bincount(p.ravel(), score.ravel(), n), cross))
    # Jacobi scaling keeps low-volume players in the model. The singular
    # direction of the connected Laplacian is orthogonal to each RHS.
    inv = 1 / np.sqrt(3 * counts)
    lap = -graph
    lap.setdiag(3 * counts)
    lap.data *= inv[lap.indices] * np.repeat(inv, np.diff(lap.indptr))
    if n <= 80:
        null = 1 / inv
        mat = lap.toarray() + np.outer(null, null) / (null @ null)
        solved = np.linalg.solve(mat, inv[:, None] * b)
    else:
        solved = np.empty_like(b)
        for i, rhs in enumerate(b.T):
            solved[:, i], info = cg(lap, rhs * inv, maxiter=500, atol=1e-12, **_CG_TOL)
            if info != 0:
                raise ArithmeticError("player_solver")
    solved *= inv[:, None]
    schur = w.sum() * (4 * np.eye(3) - 1) - cross.T @ solved[:, 1:]
    if np.linalg.eigvalsh(schur)[0] < w.sum() * 1e-8:
        raise ArithmeticError("seat_rank")
    gamma = np.linalg.solve(schur, score.sum(axis=0)[:3] - cross.T @ solved[:, 0])
    skill = solved[:, 0] - solved[:, 1:] @ gamma
    return skill - skill.mean(), np.r_[gamma, 0.0]


def _pl(p, r, w, counts, skill, seat):
    """Fit whole-table Plackett-Luce with a weak N(0, 4²) logit penalty.

    Scaling the coefficients by 1/4 uses the slope at even odds. This gives
    a local comparison to the probability units in the linear model.
    """
    n = len(counts)
    order = np.argsort(r, axis=1)
    ids = np.take_along_axis(p, order, axis=1)
    scale = np.sqrt(np.r_[counts, np.full(4, w.sum())])

    def objective(x):
        coef = x / scale
        u = coef[ids] + coef[n:][order]
        u -= u.max(axis=1, keepdims=True)
        exp = np.exp(np.maximum(u, -700))
        denom = exp[:, ::-1].cumsum(axis=1)[:, ::-1]
        loss = np.sum(w[:, None] * (np.log(denom[:, :3]) - u[:, :3]))
        grad = w[:, None] * (exp * (1 / denom).cumsum(axis=1) - 1)
        total = np.r_[np.bincount(ids.ravel(), grad.ravel(), n),
                      np.bincount(order.ravel(), grad.ravel(), 4)]
        return loss + np.sum(coef**2) / 32, (total + coef / 16) / scale

    initial = 4 * scale * np.r_[skill, seat - seat.mean()]
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-6, "ftol": 1e-12, "maxiter": 300})
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError("pl_solver")
    fit = result.x / scale / 4
    return fit[:n] - fit[:n].mean(), fit[n:]


@dataclass
class _Fit:
    skill: np.ndarray
    games: int = 0
    players: int = 0
    outside: int = 0
    opponents: object = None
    failure: str | None = None


def _fit(p, r, n, w=None, *, pl=False, neighbors=False):
    ans = _Fit(np.full(n, np.nan))
    if not len(p):
        ans.failure = "empty"
        return ans
    if w is None:
        w = np.ones(len(p))
    # Use a sparse game-by-player incidence matrix. Off-diagonals of its
    # Gram matrix count meetings and the diagonal counts games.
    incidence = sparse.csr_matrix(
        (np.ones(p.size), p.ravel(), np.arange(0, p.size + 1, 4)), shape=(len(p), n)
    )
    graph = (incidence.T @ incidence.multiply(w[:, None])).tocsr()
    _, labels = connected_components(graph, directed=False)
    main = labels == np.bincount(labels).argmax()
    keep = main[p[:, 0]]
    if not keep.all():
        p, r, w = p[keep], r[keep], w[keep]
    ans.games = int(w.sum())
    ans.players = int(main.sum())
    if neighbors:
        # A player in this component can only have faced other members.
        ans.opponents = graph
    if not main.all():
        graph = graph[main][:, main].tocsr()
        p = (np.cumsum(main) - 1)[p]
    counts = graph.diagonal()
    try:
        skill, seat = _least_squares(p, r, w, graph, counts)
        if pl:
            skill, seat = _pl(p, r, w, counts, skill, seat)
        else:
            u = skill[p] + seat
            for i in range(3):
                bad = np.abs(u[:, i, None] - u[:, i + 1:]) > 0.5 + 1e-10
                ans.outside += int((w * bad.sum(axis=1)).sum())
        if not np.isfinite(skill).all():
            raise ArithmeticError("nonfinite")
        ans.skill[main] = skill
    except (ArithmeticError, np.linalg.LinAlgError) as error:
        ans.failure = str(error)
    return ans


def fit_strength(players, ranks, n_players):
    """Return centered full-sample LS strengths, with NaN outside the main component."""
    p, r = _validate(players, ranks, n_players)
    fit = _fit(p, _midranks(r)[0], n_players)
    if fit.failure and len(p):
        raise ValueError(f"Unidentified grouping model ({fit.failure})")
    return fit.skill


def _overlap(a, b, common):
    # Mean individual Jaccard index over all identifiable opponents. Each
    # graph contains its diagonal, so subtract one for the focal player.
    x, y = a.opponents[common], b.opponents[common]
    both = x.multiply(y).getnnz(axis=1) - 1
    union = x.getnnz(axis=1) + y.getnnz(axis=1) - 2 - both
    return float(np.mean(both / union))


def _hash(value):
    return int.from_bytes(hashlib.blake2b(str(value).encode(), digest_size=8).digest(), "little")


def _simulate(p, skill, rng):
    # A common threshold puts one group ahead of the other. Uniform random
    # orders within groups give exactly P(i beats j) = 0.5 + u_i - u_j.
    u = skill[p] + _SEATS
    if np.any(np.abs(u) > 0.25):
        raise ValueError("Simulation utility outside the linear probability range")
    high = u > rng.uniform(-0.25, 0.25, (len(p), 1))
    priority = high.astype(float) + rng.random(p.shape)
    return (4 - priority.argsort(axis=1).argsort(axis=1)).astype(float)


class StrengthPeriod:
    """One roster and schedule, shared across deterministic batches."""

    def __init__(self, players, ranks, days, names, eligible, *, seed=20261214, period=""):
        self.n = len(names)
        self.p, r = _validate(players, ranks, self.n)
        self.r, self.tied = _midranks(r)
        self.eligible = np.asarray(eligible, dtype=bool)
        d = np.asarray(days, dtype="datetime64[D]")
        if d.shape != (len(self.p),) or np.any(np.isnat(d)):
            raise ValueError("One valid calendar day required per game")
        if self.eligible.shape != (self.n,) or len(set(names)) != self.n:
            raise ValueError("Provide unique names and one eligibility flag per player")
        self.seed = int(seed)
        self.period = _hash(period)
        self.names = list(names)
        months = d.astype("datetime64[M]")
        self.months = [np.flatnonzero(months == m) for m in np.unique(months)]
        monday = (d - np.datetime64("1970-01-05")).astype(int) // 7
        weeks, inv = np.unique(monday, return_inverse=True)
        self.week = inv
        self.n_weeks = len(weeks)

    def diagnostics(self, include_pl=True):
        """Report full-sample fits. Dispersion here includes outcome noise."""
        ls = _fit(self.p, self.r, self.n)
        target = self.eligible & np.isfinite(ls.skill)
        row = dict(n_games=len(self.p), n_players=self.n, n_eligible=int(self.eligible.sum()),
                   n_tied_games=int(self.tied.sum()), n_weeks=self.n_weeks,
                   ls_games=ls.games, ls_players=ls.players, ls_eligible=int(target.sum()),
                   ls_ok=ls.failure is None, ls_failure=ls.failure, ls_v=_variance(ls.skill[target]),
                   out_of_bounds=ls.outside / (6 * ls.games) if not ls.failure else None)
        if include_pl:
            pl = _fit(self.p[~self.tied], self.r[~self.tied], self.n, pl=True)
            target_pl = self.eligible & np.isfinite(pl.skill)
            common = target & target_pl
            row.update(pl_games=pl.games, pl_players=pl.players, pl_eligible=int(target_pl.sum()),
                       pl_v=_variance(pl.skill[target_pl]), pl_ok=pl.failure is None,
                       pl_failure=pl.failure, pl_spearman=_spearman(ls.skill[common], pl.skill[common]))
        return row

    def _skill(self, kind, rep, narrowing):
        # The hash contains no period or local index. Incumbents keep the
        # same ability from one schedule to the next in fixed_player.
        prefix = f"{self.seed}/{rep}/"
        z = np.array([_hash(prefix + str(name)) / 2**64 for name in self.names])
        skill = (z - 0.5) * np.sqrt(12) * _SD
        if kind != "fixed_player":
            # Hold the eligible distribution fixed up to the roster size.
            m = int(self.eligible.sum())
            if m > 1:
                q = np.arange(m, dtype=float) - (m - 1) / 2
                order = np.argsort(z[self.eligible]).argsort()
                skill[self.eligible] = q[order] * (_SD / q.std(ddof=1))
            if kind == "narrowing":
                skill *= narrowing
        return skill

    def _halves(self, rng, w):
        # Assign an original table once. Its bootstrap copies always retain
        # that assignment. Balance the number of unique tables in each month.
        a = np.zeros(len(w), dtype=bool)
        active = w > 0
        for month in self.months:
            ix = rng.permutation(month[active[month]])
            a[ix[int(rng.integers(2))::2]] = True
        return a, active & ~a

    def _one(self, r, w, rng, pl, skill):
        fits = [_fit(self.p[ix], r[ix], self.n, w[ix], pl=pl, neighbors=True)
                for ix in self._halves(rng, w)]
        a, b = fits
        common = self.eligible & np.isfinite(a.skill) & np.isfinite(b.skill)
        n = int(common.sum())
        ans = dict(games_a=a.games, games_b=b.games, players_a=a.players, players_b=b.players,
                   n_common=n, failure=a.failure or b.failure, v=None, true_v=None,
                   spearman=None, opponent_jaccard=None, out_of_bounds=None)
        if n < 2:
            ans["failure"] = ans["failure"] or "insufficient_common"
            return ans
        x, y = a.skill[common], b.skill[common]
        ans.update(v=float(np.cov(x, y, ddof=1)[0, 1]), spearman=_spearman(x, y),
                   opponent_jaccard=_overlap(a, b, common),
                   true_v=None if skill is None else _variance(skill[common]))
        if not pl:
            ans["out_of_bounds"] = (a.outside + b.outside) / (6 * (a.games + b.games))
        return ans

    def batch(self, kind, start, stop, *, inner_splits=1, narrowing=0.8):
        """Return JSON-safe rows for absolute zero-based indices [start, stop).

        For a bootstrap or simulation replicate, average inner splits of the
        same resampled schedule or outcome draw. Observed LS and PL always
        use one split per replication, with paired split seeds.
        Use common uniforms and splits across the three simulation scenarios.
        """
        if kind not in _KINDS or start < 0 or stop < start or inner_splits < 1:
            raise ValueError("Invalid batch")
        if not 0 <= narrowing <= 1:
            raise ValueError("narrowing is an SD multiplier between 0 and 1")
        if kind in ("split", "pl"):
            inner_splits = 1
        simulation = kind in _KINDS[3:]
        stream = 2 if simulation else int(kind == "bootstrap")
        rows = []
        for rep in range(start, stop):
            key = [self.seed, self.period, stream, rep]
            rng = np.random.default_rng(key + [0])
            w = np.ones(len(self.p))
            r, skill, target = self.r, None, None
            if kind == "pl":
                w[self.tied] = 0
            elif kind == "bootstrap" and self.n_weeks:
                draw = rng.integers(self.n_weeks, size=self.n_weeks)
                w = np.bincount(draw, minlength=self.n_weeks)[self.week].astype(float)
            elif simulation:
                skill = self._skill(kind, rep, narrowing)
                target = _variance(skill[self.eligible])
                r = _simulate(self.p, skill, rng)
            splits = [self._one(r, w, np.random.default_rng(key + [1, b]), kind == "pl", skill)
                      for b in range(inner_splits)]
            good = [s for s in splits if s["failure"] is None]
            row = dict(kind=kind, rep=rep, ok=bool(good), n_eligible=int(self.eligible.sum()),
                       n_success=len(good), n_splits=inner_splits, target_v=target,
                       failure=next((s["failure"] for s in splits if s["failure"]), None))
            for col in splits[0]:
                if col == "failure":
                    continue
                values = [s[col] for s in good or splits if s[col] is not None]
                row[col] = (float(np.mean(values)) if len(values) > 1
                            else values[0] if values else None)
            rows.append(row)
        return rows
