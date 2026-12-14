"""Quarterly wins by the bottom 2013 Elo quartile against the top quartile."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


QUARTERS = [str(q) for q in pd.period_range("2014Q1", "2021Q4", freq="Q")]
REFERENCE = "2015Q4"
SPECS = {"series_round": ["event_category", "round"], "pair_fe": ["pair"]}


def _matchups(master: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    quartile = cohort.set_index("page_player", verify_integrity=True).elo_quartile_2013
    if quartile.index.hasnans or not quartile.isin([1, 2, 3, 4]).all():
        raise ValueError("Invalid cohort keys or quartiles")
    b = master.black_player.map(quartile)
    w = master.white_player.map(quartile)
    cross = ((b == 1) & (w == 4)) | ((b == 4) & (w == 1))
    data = master.loc[cross & master.quarter.isin(QUARTERS)].copy()
    if data.gameid.isna().any() or data.gameid.duplicated().any():
        raise ValueError("Expected one row for each gameid")
    if not data.black_won.isin([0, 1]).all() or not data.clean_game.eq(1).all():
        raise ValueError("Check ambiguous outcomes or flagged games before estimation")
    if data[["event_category", "rule"]].isna().any().any() or not np.isfinite(data.komi).all():
        raise ValueError("Missing game controls")
    low_black = data.black_player.map(quartile).eq(1)
    data["low"] = data.black_player.where(low_black, data.white_player)
    data["high"] = data.white_player.where(low_black, data.black_player)
    data["pair"] = data.groupby(["low", "high"]).ngroup()
    data["low_black"] = low_black.astype(int)
    data["low_win"] = (data.low_black == data.black_won).astype(int)
    data["round"] = data["round"].fillna("(missing)")
    return data.reset_index(drop=True)


def _prune(data: pd.DataFrame, effects: list[str]) -> pd.DataFrame:
    """A fixed effect unique to one game fits it exactly. Repeat until stable."""
    while len(data):
        singleton = np.logical_or.reduce([~data[key].duplicated(False) for key in effects])
        if not singleton.any():
            break
        data = data.loc[~singleton]
    return data.reset_index(drop=True)


def _variance(scores: np.ndarray, clusters: pd.Series, df: int) -> np.ndarray:
    """Diagonal of one CR1 component, using full model residual degrees of freedom."""
    grouped = pd.DataFrame(scores).groupby(clusters.to_numpy()).sum().to_numpy()
    g = len(grouped)
    if g < 2 or df <= 0:
        return np.full(scores.shape[1], np.nan)
    return (grouped**2).sum(axis=0) * (g / (g - 1)) * ((len(scores) - 1) / df)


def _period_contrast(rows: pd.DataFrame, data: pd.DataFrame, scores: np.ndarray,
                     df: int, critical: float) -> dict:
    """Compare equally weighted quarters, retaining all cross-quarter covariance."""
    pre = rows.index <= "2015Q4"
    late = rows.index >= "2019Q1"
    contrast = late / late.sum() - pre / pre.sum()
    identified = rows.loc[pre | late, "identifiable"].all()
    effect = contrast @ rows.effect_pp.fillna(0).to_numpy() if identified else np.nan
    # Project each score before grouping. This computes c' V c for the full
    # two-way clustered covariance V, including the zero reference coefficient.
    projected = scores @ contrast[:, None]
    var = (_variance(projected, data.low, df) + _variance(projected, data.high, df)
           - _variance(projected, data.pair, df))[0]
    se = 100 * np.sqrt(var) if identified and var > 0 and np.isfinite(var) else np.nan
    result = {"spec": rows.spec.iloc[0], "identifiable": identified, "effect_pp": effect,
              "se_pp": se, "ci_low_pp": effect - critical * se, "ci_high_pp": effect + critical * se}
    for label, period in (("pre", pre), ("late", late)):
        sample = rows.loc[period]
        result[f"{label}_quarters"] = len(sample)
        result[f"{label}_games"] = sample.games.sum()
        result[f"{label}_low_wins"] = sample.low_wins.sum()
        result[f"{label}_low_losses"] = sample.games.sum() - sample.low_wins.sum()
    return result


def _fit(games: pd.DataFrame, spec: str) -> tuple[pd.DataFrame, dict, dict]:
    effects = SPECS[spec]
    primary = effects[0]
    data = _prune(games, effects)
    rows = pd.DataFrame(index=pd.Index(QUARTERS, name="quarter"))
    rows["spec"] = spec
    rows["games"] = games.quarter.value_counts().reindex(QUARTERS, fill_value=0)
    rows["low_wins"] = games.groupby("quarter").low_win.sum().reindex(QUARTERS, fill_value=0)
    rows["raw_rate"] = rows.low_wins / rows.games.replace(0, np.nan)
    rows["effective_games"] = data.quarter.value_counts().reindex(QUARTERS, fill_value=0)
    across = data.groupby(primary).quarter.transform("nunique").gt(1)
    rows["cross_quarter_games"] = data.loc[across].quarter.value_counts().reindex(QUARTERS, fill_value=0)
    for key in ("low", "high", "pair"):
        rows[f"effective_{key}_clusters"] = data.groupby("quarter")[key].nunique().reindex(
            QUARTERS, fill_value=0
        )

    # Keep every quarter indicator. Check each difference against the reference
    # for estimability even when the design has additional exact dependencies.
    q = pd.get_dummies(data.quarter, dtype=float).reindex(columns=QUARTERS, fill_value=0.0)
    x = pd.DataFrame({"black": data.low_black, "komi": data.komi - 6.5})
    x["interaction"] = x.black * x.komi
    dummies = [pd.get_dummies(data[k], prefix=k, dtype=float, drop_first=True)
               for k in [*effects[1:], "rule"]]
    design = pd.concat([q, x, *dummies, data.low_win], axis=1)
    # Absorb series or pair effects. The weights on demeaned outcomes sum
    # to zero within primary groups, so they also apply to raw game outcomes.
    within = (design - design.groupby(data[primary]).transform("mean")).to_numpy()
    X, y = within[:, :-1], within[:, -1]
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    rank = int(np.sum(s > np.finfo(float).eps * max(X.shape) * s.max(initial=0)))
    model_rank = data[primary].nunique() + rank
    df = len(data) - model_rank
    contrasts = np.eye(len(q.columns), X.shape[1])
    contrasts[:, QUARTERS.index(REFERENCE)] -= 1
    basis = vt[:rank]
    coordinates = contrasts @ basis.T
    error = np.linalg.norm(contrasts - coordinates @ basis, axis=1)
    weights = (coordinates / s[:rank]) @ u[:, :rank].T
    residuals = y - u[:, :rank] @ (u[:, :rank].T @ y)
    scores = weights.T * residuals[:, None]
    variance = (_variance(scores, data.low, df) + _variance(scores, data.high, df)
                - _variance(scores, data.pair, df))
    clusters = min(data.low.nunique(), data.high.nunique())
    critical = t.ppf(0.975, clusters - 1) if clusters > 1 else np.nan

    reference = rows.index == REFERENCE
    supported = rows.effective_games.gt(0) & (rows.at[REFERENCE, "effective_games"] > 0)
    estimable = supported & (error < 1e-8)
    valid_se = np.isfinite(variance) & (variance > 0)
    rows["identifiable"] = estimable
    rows["status"] = np.select(
        [rows.games.eq(0), ~supported, ~estimable, reference, ~valid_se],
        ["no_games", "no_support", "not_identified", "reference", "invalid_variance"],
        default="estimated",
    )
    rows["effect_pp"] = np.where(estimable, 100 * (weights @ y), np.nan)
    rows["se_pp"] = 100 * np.sqrt(np.where(estimable & valid_se, variance, np.nan))
    rows["ci_low_pp"] = rows.effect_pp - critical * rows.se_pp
    rows["ci_high_pp"] = rows.effect_pp + critical * rows.se_pp
    support = {
        "spec": spec, "reference": REFERENCE, "games": len(games),
        "low_wins": int(games.low_win.sum()), "low_players": games.low.nunique(),
        "high_players": games.high.nunique(), "pairs": games.pair.nunique(),
        "series": games.event_category.nunique(), "round_levels": games["round"].nunique(),
        "missing_round_games": int(games["round"].eq("(missing)").sum()),
        "effective_games": len(data), "singleton_games_removed": len(games) - len(data),
        "low_clusters": data.low.nunique(), "high_clusters": data.high.nunique(),
        "pair_clusters": data.pair.nunique(), "model_rank": model_rank, "residual_df": df,
        "ci_df": max(0, clusters - 1), "identifiable_contrasts": int((estimable & ~reference).sum()),
        "valid_intervals": int(rows.status.eq("estimated").sum()),
    }
    return rows.reset_index(), support, _period_contrast(rows, data, scores, df, critical)


def run(master: pd.DataFrame, cohort: pd.DataFrame, out: Path) -> None:
    """Write all 32 quarters per specification, with raw rates in proportions."""
    games = _matchups(master, cohort)
    rows, support, contrasts = zip(*[_fit(games, spec) for spec in SPECS])
    results = pd.concat(rows, ignore_index=True)
    diagnostics = pd.DataFrame(support)
    results.to_csv(out / "page_phase3_headtohead.csv", index=False, float_format="%.12g")
    diagnostics.to_csv(out / "page_phase3_headtohead_support.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "page_phase3_headtohead_contrasts.csv", index=False,
                                   float_format="%.12g")
    print(diagnostics.to_string(index=False))
