"""Observed winner agreement on repeat games in section four of the PAGE design."""

from itertools import combinations
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


PERIODS = ("2010-2012", "2013-2015", "2016-2018", "2019-2021")
PAIR = ["first", "second"]
CONDITIONS = ["black_player", "komi", "rule"]
CELL = PAIR + CONDITIONS
BT = {"bt3": "in_bt_3", "bt5": "in_bt_main_5", "bt10": "in_bt_10"}
Z95 = NormalDist().inv_cdf(0.975)


def _game_pairs(master: pd.DataFrame) -> pd.DataFrame:
    """Keep every qualifying combination, including games used in several combinations."""
    fields = [
        "gameid", "date", "year", "white_player", "black_won", "event",
        "event_category", "league", "national", "round", "flag_same_day_rematch",
        *CONDITIONS, *BT.values(),
    ]
    g = master[fields].copy()
    if g.drop(columns="round").isna().any().any() or not g.gameid.is_unique:
        raise ValueError("Incomplete PAGE game key, schedule or outcome")
    if g.black_player.eq(g.white_player).any() or not g.black_won.isin([0, 1]).all():
        raise ValueError("Invalid players or winner")
    g["date"] = pd.to_datetime(g.date)
    if not g.date.dt.year.eq(g.year).all() or not g.year.between(2010, 2021).all():
        raise ValueError("Dates outside PAGE study periods")
    g["period"] = np.take(PERIODS, (g.year - 2010) // 3)
    g["winner"] = np.where(g.black_won.eq(1), g.black_player, g.white_player)
    g[PAIR] = [sorted(pair) for pair in zip(g.black_player, g.white_player)]
    # Numbered league rounds proxy regular play. PAGE does not establish when
    # the players were assigned to the board or whether pairings were fixed.
    rounds = g["round"].astype("string").str.strip().str.lower()
    g["regular"] = g.league.eq(1) & rounds.str.fullmatch(r"round \d+", na=False)
    # A sensitivity check discards missing labels and explicit series markers.
    # Even a complete round label cannot rule out qualification on prior wins.
    g["round_screen"] = rounds.notna() & ~rounds.str.contains(
        r"title match|\bgame\s*\d|#\s*\d|\bfinal\s*\d|play-off|postseason", na=False
    )
    g["continuous"] = g.groupby("event_category").year.transform("nunique").eq(12)
    g.drop(columns=["year", "white_player", "black_won", "league"], inplace=True)
    x = g.merge(g, on=["period", *PAIR], suffixes=("_g", "_h"))
    x["gap_days"] = (x.date_h - x.date_g).dt.days
    x = x.loc[x.gap_days.between(1, 365)].copy()
    x["repeat"] = x.winner_g.eq(x.winner_h).astype(int)
    x["fixed"] = True
    for field in CONDITIONS:
        x["fixed"] &= x[field + "_g"].eq(x[field + "_h"])
        x.rename(columns={field + "_g": field}, inplace=True)
    x["main"] = x.fixed & x.event_g.ne(x.event_h)
    return x.sort_values(["period", *PAIR, "date_g", "date_h", "gameid_g", "gameid_h"])


def _specs(x: pd.DataFrame) -> dict[str, pd.Series]:
    def both(field: str, value: int = 1) -> pd.Series:
        return x[field + "_g"].eq(value) & x[field + "_h"].eq(value)

    return {
        "main": x.main,
        "days180": x.main & x.gap_days.le(180),
        "days181_365": x.main & x.gap_days.gt(180),
        "same_conditions": x.fixed,
        "pair_only": x.gap_days.le(365),
        "different_series": x.main & x.event_category_g.ne(x.event_category_h),
        "round_screen": x.main & both("round_screen"),
        "league": x.main & both("regular"),
        "national": x.main & both("national"),
        "continuous_series": x.main & both("continuous"),
        "no_same_day_flags": x.main & both("flag_same_day_rematch", 0),
        **{spec: x.main & both(field) for spec, field in BT.items()},
        "balanced": x.main,
    }


def _estimate(cells: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """WLS with two observations per cell reduces to equally weighted pair changes."""
    pairs = cells.groupby(PAIR)[["rate_a", "rate_b"]].mean().reset_index()
    n = len(pairs)
    changes = 100 * (pairs.rate_b - pairs.rate_a)
    delta = changes.mean()
    # Every pair residual enters both endpoint sums. Subtract its own square
    # once so each covariance between dyads sharing a player is counted once
    # per ordering and disjoint dyads contribute zero.
    scores = changes - delta
    ends = pd.concat([pd.DataFrame({"omitted": pairs[p], "score": scores}) for p in PAIR])
    by_player = ends.groupby("omitted").score.agg(n_removed="size", total="sum")
    variance = ((by_player.total ** 2).sum() - (scores ** 2).sum()) / n**2 if n > 1 else np.nan
    se = np.sqrt(variance) if variance > 0 else np.nan
    status = ("no_support" if n == 0 else "one_pair" if n == 1 else
              "nonpositive_variance" if variance <= 0 else
              "two_pairs_descriptive_only" if n == 2 else "ok")
    loo = by_player.reset_index()
    loo["n_pairs"] = n - loo.n_removed
    loo["delta_pp"] = delta - loo.total / loo.n_pairs.where(loo.n_pairs.gt(0))
    summary = dict(
        n_cells=len(cells), n_pairs=n, n_players=len(loo),
        n_matches_a=cells.n_matches_a.sum(), n_matches_b=cells.n_matches_b.sum(),
        rate_a=pairs.rate_a.mean(), rate_b=pairs.rate_b.mean(), delta_pp=delta,
        var_pp2=variance, se_pp=se, lo_pp=delta - Z95 * se, hi_pp=delta + Z95 * se,
        inference=status, loo_min_pp=loo.delta_pp.min(), loo_max_pp=loo.delta_pp.max(),
    )
    return summary, loo.drop(columns="total")


def run(master: pd.DataFrame, out: Path) -> None:
    """Compute pairwise common support, plus the same cells throughout all four periods."""
    x = _game_pairs(master)
    matches = x.loc[x.main, [
        "period", *CELL, "gameid_g", "gameid_h", "date_g", "date_h", "gap_days",
        "event_g", "event_h", "event_category_g", "event_category_h", "round_g",
        "round_h", "regular_g", "regular_h", "round_screen_g", "round_screen_h",
        "winner_g", "winner_h", "repeat",
    ]]
    if matches.duplicated(["gameid_g", "gameid_h"]).any():
        raise ValueError("Duplicate combinations of games")
    summaries, common, exclusions = [], [], []
    for spec, keep in _specs(x).items():
        keys = PAIR if spec == "pair_only" else CELL
        rates = x.loc[keep].groupby(["period", *keys]).repeat.agg(
            n_matches="size", n_repeat="sum", rate="mean"
        ).reset_index()
        if spec == "balanced":
            rates = rates.loc[rates.groupby(keys).period.transform("size").eq(len(PERIODS))]
        periods = {p: rates.loc[rates.period.eq(p)].drop(columns="period") for p in PERIODS}
        for a, b in combinations(PERIODS, 2):
            tag = dict(spec=spec, period_a=a, period_b=b)
            cells = periods[a].merge(periods[b], on=keys, suffixes=("_a", "_b"),
                                     validate="one_to_one")
            result, loo = _estimate(cells)
            summaries.append(dict(
                **tag, eligible_cells_a=len(periods[a]), eligible_cells_b=len(periods[b]), **result
            ))
            cells["m_ij"] = cells.groupby(PAIR).rate_a.transform("size")
            cells["cell_weight"] = 1 / cells.m_ij
            cells["pair_weight"] = 1 / result["n_pairs"] if len(cells) else np.nan
            cells["weight"] = cells.cell_weight * cells.pair_weight
            cells["delta_pp"] = 100 * (cells.rate_b - cells.rate_a)
            if len(cells) and (
                not np.isclose(cells.weight.sum(), 1)
                or not np.isclose(cells.weight @ cells.delta_pp, result["delta_pp"])
            ):
                raise ValueError(f"Unbalanced pair weights for {tag}")
            common.append(cells.assign(**tag))
            exclusions.append(loo.assign(**tag))

    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "page_phase3_repeat.csv", index=False)
    matches.to_csv(out / "page_phase3_repeat_matches.csv", index=False)
    for suffix, frames in [("cells", common), ("loo", exclusions)]:
        data = pd.concat(frames, ignore_index=True)
        first = ["spec", "period_a", "period_b"]
        data[first + list(data.columns.drop(first))].to_csv(
            out / f"page_phase3_repeat_{suffix}.csv", index=False
        )
    print("PAGE winner agreement", len(summary), "comparisons,", len(matches), "game pairs")
    print(summary.loc[summary.spec.eq("main")].to_string(index=False))
