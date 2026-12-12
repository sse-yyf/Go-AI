"""Aggregate PAGE's mover-relative score changes to active player-quarters."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/go_pro/PAGE"
PANEL = ROOT / "data/processed/go_pro"
TABLE = ROOT / "tables/page_quarterly_move_loss_distribution_2010_2021.csv"
KEYS = ["gameid", "stage", "color"]


def game_means(games):
    partial = []
    with pd.HDFStore(RAW / "ingame_statistics.h5", mode="r") as store:
        for chunk in store.select("data", columns=["gameid", "move", "lostscore"], chunksize=500_000):
            use = chunk.gameid.isin(games.index) & chunk.move.between(1, 120)
            moves = chunk.loc[use].copy()
            if moves.empty:
                continue
            assert np.isfinite(moves.lostscore).all()
            moves["stage"] = np.where(moves.move <= 60, "opening", "middle")
            moves["color"] = np.where(moves.move % 2 == 1, "black", "white")
            moves["loss"] = -moves.lostscore
            partial.append(moves.groupby(KEYS).loss.agg(["sum", "count"]))
    result = pd.concat(partial).groupby(level=KEYS).sum().reset_index()
    result["mean_loss"] = result["sum"] / result["count"]
    # Check both color counts for every game, including incomplete phases.
    counts = result.pivot(index="gameid", columns=["stage", "color"], values="count").fillna(0)
    assert counts.index.equals(games.sort_index().index)
    for stage, start in [("opening", 0), ("middle", 60)]:
        available = (games.length.reindex(counts.index) - start).clip(0, 60)
        assert counts[stage, "black"].eq((available + 1) // 2).all()
        assert counts[stage, "white"].eq(available // 2).all()
    return result


def main():
    cols = ["gameid", "year", "month", "length", "black_player", "white_player"]
    games = pd.read_csv(RAW / "metadata.csv", usecols=cols).query("2010 <= year <= 2021").set_index("gameid")
    games["quarter"] = pd.to_datetime(games[["year", "month"]].assign(day=1)).dt.to_period("Q").astype(str)
    seats = games.reset_index().melt(id_vars=["gameid", "quarter"], value_vars=["black_player", "white_player"],
                                     var_name="color", value_name="page_player")
    seats["color"] = seats.color.str.replace("_player", "", regex=False)
    means = game_means(games).merge(seats, on=["gameid", "color"], validate="many_to_one")
    active = pd.read_csv(PANEL / "page_quarterly_activity_2010_2021.csv").query("active")
    keys = ["quarter", "page_player"]
    selected = means.merge(active[keys], on=keys, validate="many_to_one")
    observed = selected.groupby(keys + ["stage"]).agg(
        valid_games=("gameid", "size"), valid_moves=("count", "sum"),
        mean_loss_per_move=("mean_loss", "mean"),
    ).reset_index()
    roster = active[keys + ["games_this_quarter"]].merge(
        pd.DataFrame({"stage": ["opening", "middle"]}), how="cross")
    players = roster.merge(observed, on=keys + ["stage"], how="left", validate="one_to_one")
    for field in ("valid_games", "valid_moves"):
        players[field] = players[field].fillna(0).astype(int)
    opening = players.loc[players.stage == "opening"]
    assert opening.valid_games.eq(opening.games_this_quarter).all()
    assert players.valid_games.le(players.games_this_quarter).all()
    assert players.valid_games.eq(0).equals(players.mean_loss_per_move.isna())
    groups = players.groupby(["quarter", "stage"])
    distribution = groups.mean_loss_per_move.quantile([.1, .5, .9]).unstack()
    distribution.columns = ["p10", "p50", "p90"]
    distribution["gap_p90_p10"] = distribution.p90 - distribution.p10
    coverage = groups.agg(active_players=("page_player", "size"), valid_players=("mean_loss_per_move", "count"),
                          player_games=("valid_games", "sum"), player_moves=("valid_moves", "sum"))
    coverage.join(distribution).to_csv(TABLE, encoding="utf-8-sig", float_format="%.8f")
    players.to_csv(PANEL / "page_player_quarter_move_loss_2010_2021.csv", index=False,
                   encoding="utf-8-sig", float_format="%.8f")


if __name__ == "__main__":
    main()
