"""Quarterly PAGE loss and participation regressions for the fixed 2013 cohort.

The observational unit is an equally weighted player-quarter. Game-level means
are averaged equally. Empty performance cells remain missing. Only appearance
uses a complete player-by-quarter grid. Contrast tables use linear combinations
of the 31 estimated interactions, never pooled calendar indicators.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f, t

QUARTERS = [str(x) for x in pd.period_range("2014Q1", "2021Q4", freq="Q")]
REF = QUARTERS.index("2015Q4")
OTHER = np.arange(len(QUARTERS)) != REF
DUMMIES = np.eye(len(QUARTERS))[:, OTHER]
K = DUMMIES.shape[1]
STAGES = ("full", "opening", "middle", "endgame_151", "endgame_181", "endgame_201")
KEY = ["page_player", "quarter"]
SEED = 20261214
DRAWS = 999


def _cohort(elo, year=2013, annual=5, total=20):
    past = elo.loc[elo.year.isin([year - 1, year])]
    counts = past.groupby(["page_player", "year"]).size().unstack(fill_value=0)
    end = (past.loc[past.year.eq(year)].sort_values(["date", "gameid"])
           .drop_duplicates("page_player", keep="last").set_index("page_player"))
    players = end.loc[counts.min(axis=1).reindex(end.index).ge(annual)
                      & end.games_through_day.ge(total), ["elo_day_end"]].copy()
    players["group"] = pd.qcut(players.elo_day_end, 4, labels=False) + 1
    return players.sort_index()


def _demean(values, mask):
    n = mask.sum(axis=1, keepdims=True)
    means = (values * mask).sum(axis=1, keepdims=True) / n
    return (values - means) * mask


def _bands(xtx, xty, strata, beta, se):
    """Resample entire histories within group, using the original CR1 scale.

    The 95th percentile of max_q |beta*_q - beta_q| / se_q gives a
    simultaneous band within this outcome, not across different outcomes.
    """
    if np.any(se <= 0):
        raise ValueError("Degenerate scale in the simultaneous band")
    rng = np.random.default_rng(SEED)
    counts = np.zeros((DRAWS, len(strata)))
    for group in np.unique(strata):
        take = strata == group
        n = take.sum()
        counts[:, take] = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    maxima = []
    for start in range(0, DRAWS, 50):
        w = counts[start:start + 50]
        lhs = (w @ xtx.reshape(len(strata), -1)).reshape(-1, *xtx.shape[1:])
        rhs = w @ xty
        estimates = np.linalg.solve(lhs, rhs[..., None])[:, K:2*K, 0]
        if not np.isfinite(estimates).all():
            raise ValueError("Bootstrap draw is not estimable")
        maxima.extend(np.max(np.abs(estimates - beta) / se, axis=1))
    return np.quantile(maxima, 0.95, method="higher")


def _extra_variances(games, y, residual, weights, influence):
    """Split scores back across games, preserving each player-quarter's weight.

    Report CR0 by either participant and by player plus tournament. A negative
    multiway variance is retained for auditing and has no real standard error.
    """
    g = games.loc[games.page_player.isin(y.index) & games.value.notna()].copy()
    i = y.index.get_indexer(g.page_player)
    q = y.columns.get_indexer(g.quarter)
    per_game = g.groupby(KEY).gameid.transform("size").to_numpy()
    errors = g.value.to_numpy() - y.to_numpy()[i, q] + residual[i, q]
    scores = weights[i, q] * (errors / per_game)[:, None]

    def by(keys, rows=scores):
        codes, labels = pd.factorize(keys)
        if np.any(codes < 0):
            raise ValueError("Missing clustering label")
        return np.stack([np.bincount(codes, v, minlength=len(labels)) for v in rows.T], axis=1)

    def meat(rows):
        return rows.T @ rows

    player = by(g.page_player)
    np.testing.assert_allclose(meat(player), meat(influence), atol=1e-10)
    event = (meat(player) + meat(by(g.event))
             - meat(by(pd.MultiIndex.from_frame(g[["page_player", "event"]]))))
    both = by(pd.concat([g.page_player, g.opponent]), np.vstack([scores, scores]))
    pairs = pd.MultiIndex.from_arrays(np.sort(g[["page_player", "opponent"]].to_numpy(), axis=1).T)
    return {"dyad": meat(both) - meat(by(pairs)), "player_event": event}


def _fit(y, players, spec, outcome, unit, bootstrap=False, games=None):
    """Absorb player effects and estimate every nonreference interaction."""
    y = y.dropna(how="all")
    p = players.loc[y.index]
    mask = y.notna().to_numpy()
    n, groups = int(mask.sum()), len(y)
    low = p.group.eq(1).to_numpy(dtype=float)
    scale = 1.0
    if spec == "gradient":
        ranks = players.elo_day_end.rank().reindex(p.index).to_numpy()
        low = 1 - (ranks - 1) / (len(players) - 1)
        scale = 0.8
    cols = [np.ones(groups), low]
    if spec == "age_by_quarter":
        cols.extend(pd.get_dummies(p.age_band, drop_first=True, dtype=float).values.T)
    design = np.concatenate([v[:, None, None] * DUMMIES for v in cols], axis=2)
    x = _demean(design, mask[:, :, None])
    within = _demean(y.fillna(0).to_numpy(), mask)
    xt = x.transpose(0, 2, 1)
    xtx, xty = xt @ x, (xt @ within[..., None])[:, :, 0]
    normal = xtx.sum(axis=0)
    if np.linalg.matrix_rank(normal) != normal.shape[0]:
        raise ValueError(f"Unidentified model for {spec} {outcome}")
    inv = np.linalg.inv(normal)
    coeff = inv @ xty.sum(axis=0)
    residual = within - (x @ coeff)
    beta = coeff[K:2*K] * scale
    weights = x @ (inv[:, K:2*K] * scale)
    influence = (weights.transpose(0, 2, 1) @ residual[..., None])[:, :, 0]
    df = n - groups - len(coeff)
    cov = (influence.T @ influence) * groups / (groups - 1) * (n - 1) / df
    se = np.sqrt(np.diag(cov))
    crit = t.ppf(.975, groups - 1)
    band = _bands(xtx, xty, p.group.values, beta, se) if bootstrap else np.nan
    pre = beta[:REF]
    stat = pre @ np.linalg.solve(cov[:REF, :REF], pre) / REF
    extra = _extra_variances(games, y, residual, weights, influence) if games is not None else {}
    label = dict(spec=spec, outcome=outcome, unit=unit)
    rows = pd.DataFrame(dict(**label, quarter=QUARTERS, reference=~OTHER,
                             n_observed=mask.sum(axis=0), effect=np.insert(beta, REF, 0.),
                             se=np.insert(se, REF, np.nan)))
    for name, mult in (("ci", crit), ("band", band)):
        rows[name + "_low"] = rows.effect - mult * rows.se
        rows[name + "_high"] = rows.effect + mult * rows.se
    for name, v in extra.items():
        rows["var_" + name + "_cr0"] = np.insert(np.diag(v), REF, np.nan)
        rows["se_" + name + "_cr0"] = np.sqrt(np.insert(
            np.where(np.diag(v) > 0, np.diag(v), np.nan), REF, np.nan))
    tests = dict(**label, players=groups, observations=n, residual_df=df, pre_f=stat,
                 pre_df1=REF, pre_df2=groups-1, pre_p=f.sf(stat, REF, groups-1),
                 draws=DRAWS if bootstrap else 0, critical_95=band)
    contrasts = []
    for name, a, b in [("late_minus_pre", slice(0, 8), slice(20, 32)),
                       ("placebo_2015_minus_2014", slice(0, 4), slice(4, 8))]:
        c = DUMMIES[b].mean(axis=0) - DUMMIES[a].mean(axis=0)
        effect, err = c @ beta, np.sqrt(c @ cov @ c)
        row = dict(**label, contrast=name, effect=effect, se=err,
                   ci_low=effect-crit*err, ci_high=effect+crit*err)
        for key, v in extra.items():
            row["var_" + key + "_cr0"] = c @ v @ c
            row["se_" + key + "_cr0"] = np.sqrt(c @ v @ c) if c @ v @ c > 0 else np.nan
        contrasts.append(row)
    return rows, tests, contrasts


def _selection(y, p, outcome):
    """Same-player changes and descriptive adjustment to fixed group means."""
    rows = []
    for group in [1, 4]:
        players = p.loc[p.group.eq(group)]
        v = y.loc[players.index]
        controls = players[["age", "elo_day_end", "frequency"]]
        z = (controls - controls.mean()) / controls.std()
        valid = v.notna()
        for quarter in QUARTERS:
            common = valid[quarter] & valid.iloc[:, REF]
            change = v.loc[common, quarter] - v.loc[common].iloc[:, REF]
            obs = valid[quarter]
            # Regression standardization is descriptive and may extrapolate.
            x = np.column_stack([np.ones(obs.sum()), z[obs].values])
            beta, _, rank, _ = np.linalg.lstsq(x, v.loc[obs, quarter], rcond=None)
            rows.append(dict(outcome=outcome, quarter=quarter, group=group,
                             n_common=len(change), change=change.mean(), var=change.var()/len(change),
                             n_observed=obs.sum(), rank=rank,
                             standardized=beta[0] if rank == x.shape[1] else np.nan))
    groups = pd.DataFrame(rows)
    low, high = [groups.loc[groups.group.eq(j)].set_index("quarter") for j in [1, 4]]
    gap = low.standardized - high.standardized
    var = low["var"] + high["var"]
    df = var**2 / (low["var"]**2/(low.n_common-1) + high["var"]**2/(high.n_common-1))
    half = t.ppf(.975, df) * np.sqrt(var)
    diff = low.change - high.change
    return pd.DataFrame(dict(outcome=outcome, common_low=low.n_common, common_high=high.n_common,
                             paired_change=diff, paired_low=diff-half, paired_high=diff+half,
                             standardized_low=low.standardized, standardized_high=high.standardized,
                             standardized_change=gap-gap.iloc[REF])).reset_index()


def _outcomes(g):
    for stage in STAGES:
        yield stage, "points_per_move", g[stage + "_mean_loss"]
    for column, unit in [("mean_loss", "points_per_move"), ("mean_wr_loss", "pp_per_move"),
                         ("blunder5_rate", "pp")]:
        factor = 100 if column == "blunder5_rate" else 1
        a, b = g["opening_" + column] * factor, g["middle_" + column] * factor
        valid = a.notna() & b.notna()
        for reach in (False, True):
            keep = valid & g.reached_120.eq(1) if reach else valid
            prefix = ("reach120_" if reach else "matched_") + column
            for suffix, data in [("opening", a), ("middle", b), ("difference", b - a)]:
                yield prefix + "_" + suffix, unit, data.where(keep)


def _pivot(grouped, p):
    return grouped.unstack().reindex(index=p.index, columns=QUARTERS)


def run(master: pd.DataFrame, cohort: pd.DataFrame, elo: pd.DataFrame,
        decisions: pd.DataFrame, out: Path) -> None:
    base = _cohort(elo)
    frozen = cohort.set_index("page_player", verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(base.index, frozen.index)
    np.testing.assert_array_equal(base.group, frozen.elo_quartile_2013)
    np.testing.assert_allclose(base.elo_day_end, frozen.elo_end_2013, atol=1e-6, rtol=0)
    base["frequency"] = frozen.games_2012 + frozen.games_2013
    anchor = master.loc[master.year.eq(2013)]
    base["age"] = pd.concat([anchor.set_index(side + "_player")[side + "_age"]
                             for side in ("black", "white")]).groupby(level=0).median()
    base["age_band"] = pd.cut(base.age, [-np.inf, 20, 30, 40, np.inf])
    tails = base.loc[base.group.isin([1, 4])]
    if len(tails) != 125 or tails.age.isna().any():
        raise ValueError("Check baseline fixed cohort or missing age")
    data = decisions.loc[decisions.quarter.isin(QUARTERS)]
    games = data.loc[data.page_player.isin(base.index)].copy()
    total = _pivot(games.groupby(KEY).size(), base).fillna(0).astype(int)
    if total.loc[tails.index].gt(0).to_numpy().sum() != 3102:
        raise ValueError("2013 cohort appearance grid differs from the frozen design")
    results, tests, contrasts, levels, selection = [], [], [], [], []

    def estimate(*args, **kwargs):
        rows, diagnostic, changes = _fit(*args, **kwargs)
        results.append(rows)
        tests.append(diagnostic)
        contrasts.extend(changes)

    estimate(100 * total.loc[tails.index].gt(0), tails, "main", "active", "pp", bootstrap=True)
    for outcome, unit, values in _outcomes(games):
        g = games[KEY + ["opponent", "event", "gameid"]].assign(value=values)
        stats = g.groupby(KEY).value.agg(["mean", "count"])
        avg = _pivot(stats["mean"], base)
        valid = _pivot(stats["count"], base).fillna(0).astype(int)
        for group, part in base.groupby("group"):
            ids = part.index
            levels.append(pd.DataFrame(dict(
                outcome=outcome, unit=unit, group=group, quarter=QUARTERS, size=len(ids),
                active=total.loc[ids].gt(0).sum(axis=0), player_games=total.loc[ids].sum(axis=0),
                observed=avg.loc[ids].count(), eligible_player_games=valid.loc[ids].sum(axis=0),
                mean=avg.loc[ids].mean())))
        core = outcome in STAGES
        y = avg.loc[tails.index]
        estimate(y, tails, "main", outcome, unit,
                 bootstrap=core or outcome == "matched_mean_loss_difference",
                 games=g if core else None)
        if core:
            estimate(avg, base, "gradient", outcome, unit)
            estimate(y, tails, "age_by_quarter", outcome, unit)
            selection.append(_selection(y, tails, outcome))
        print("Fitted", outcome, "player-quarters", int(y.count().sum()), flush=True)

    for name, alt in [("annual3", _cohort(elo, annual=3)), ("annual10", _cohort(elo, annual=10)),
                      ("total50", _cohort(elo, total=50)), ("base2012", _cohort(elo, year=2012))]:
        print(name, "cohort", len(alt), "groups", alt.group.value_counts().sort_index().tolist())
        part = alt.loc[alt.group.isin([1, 4])]
        restricted = data.loc[data.page_player.isin(part.index)]
        for stage in STAGES:
            y = _pivot(restricted.groupby(KEY)[stage + "_mean_loss"].mean(), part)
            estimate(y, part, name, stage, "points_per_move")
    frames = {"catchup": pd.concat(results), "catchup_tests": pd.DataFrame(tests),
              "catchup_contrasts": pd.DataFrame(contrasts), "levels": pd.concat(levels),
              "selection": pd.concat(selection)}
    for name, frame in frames.items():
        frame.to_csv(out / f"page_phase3_{name}.csv", index=False, float_format="%.12g")
    print(frames["catchup_tests"].query("spec == 'main' and draws > 0").to_string(index=False))
    print(frames["catchup_contrasts"].query(
        "spec == 'main' and contrast == 'late_minus_pre'").head(7).to_string(index=False))
