"""Quarterly endgame score loss among active PAGE players, under three move cutoffs."""

import numpy as np
import pandas as pd

from plot_page_quarterly_move_loss import OUT, ROOT, SOURCE, frame, line, plt, style_axis


STARTS = (151, 181, 201)
RAW = ROOT / "data/raw/go_pro/PAGE"
PANEL = ROOT / "data/processed/go_pro"


def main():
    meta = pd.read_csv(RAW / "metadata.csv", usecols=["gameid", "year", "length"]).set_index("gameid")
    games = meta.query("2010 <= year <= 2021").sort_index()
    seats = pd.read_csv(PANEL / "page_elo_player_game_2010_2021.csv",
                        usecols=["date", "page_player", "color", "gameid"])
    seats["quarter"] = pd.PeriodIndex(seats.date, freq="Q").astype(str)
    active = pd.read_csv(PANEL / "page_quarterly_activity_2010_2021.csv").query("active")
    keys = ["quarter", "page_player"]
    seats = seats.merge(active[keys], on=keys, validate="many_to_one")
    assert not seats.duplicated(["gameid", "color"]).any()
    assert seats.groupby(keys).size().sort_index().equals(active.set_index(keys).games_this_quarter.sort_index())
    # Each game has at most two player observations. Accumulate signed loss sums by color.
    totals = {s: np.zeros((int(games.index.max()) + 1, 2)) for s in STARTS}
    counts = {s: np.zeros_like(totals[s], dtype=int) for s in STARTS}
    with pd.HDFStore(RAW / "ingame_statistics.h5", mode="r") as store:
        for chunk in store.select("data", columns=["gameid", "move", "lostscore"], chunksize=500_000):
            late = chunk.loc[chunk.gameid.isin(games.index) & (chunk.move >= min(STARTS))]
            ids, move, loss = late.gameid.to_numpy(), late.move.to_numpy(), -late.lostscore.to_numpy()
            color = (move + 1) % 2  # Black is column 0.
            assert np.isfinite(loss).all()
            for start in STARTS:
                use = move >= start
                indices = (ids[use], color[use])
                np.add.at(totals[start], indices, loss[use])
                np.add.at(counts[start], indices, 1)

    results = []
    seat_cols = seats.color.map({"black": 0, "white": 1}).to_numpy()
    for start in STARTS:
        available = (games.length - start + 1).clip(lower=0).to_numpy()
        actual = counts[start][games.index]
        assert np.array_equal(actual[:, 0], (available + 1) // 2)
        assert np.array_equal(actual[:, 1], available // 2)
        moves = counts[start][seats.gameid, seat_cols]
        loss_sum = totals[start][seats.gameid, seat_cols]
        means = np.divide(loss_sum, moves, out=np.full(len(seats), np.nan), where=moves > 0)
        scored = seats.assign(mean_loss=means, valid_moves=moves)
        players = scored.groupby(keys).agg(mean_loss=("mean_loss", "mean"),
                                           valid_moves=("valid_moves", "sum")).reset_index()
        by_q = players.groupby("quarter")
        pct = by_q.mean_loss.quantile([.1, .5, .9]).unstack()
        pct.columns = ["p10", "p50", "p90"]
        pct["gap_p90_p10"] = pct.p90 - pct.p10
        pct["active_players"] = by_q.size()
        pct["valid_players"] = by_q.mean_loss.count()
        pct["valid_moves"] = by_q.valid_moves.sum()
        # Game coverage counts games once, including games with just one active player.
        eligible_games = seats[["quarter", "gameid"]].drop_duplicates()
        reaches = eligible_games.gameid.map(games.length) >= start
        pct["eligible_games"] = eligible_games.groupby("quarter").size()
        pct["games_reaching_start"] = eligible_games.loc[reaches].groupby("quarter").size()
        results.append(pct.assign(first_move=start))
    result = pd.concat(results).reset_index().sort_values(["quarter", "first_move"])
    result.to_csv(ROOT / "tables/page_quarterly_endgame_loss.csv", index=False,
                  encoding="utf-8-sig", float_format="%.8f")

    quarters = pd.period_range("2010Q1", "2021Q4", freq="Q")
    dates = quarters.to_timestamp(how="end").normalize()
    main_series = result.loc[result.first_move.eq(181)].set_index("quarter")
    middle = pd.read_csv(SOURCE).query("stage == 'middle'").set_index("quarter")
    assert main_series.index.tolist() == middle.index.tolist() == quarters.astype(str).tolist()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(11.4, 5.85))
    fig.subplots_adjust(left=.085, right=.865, top=.79, bottom=.26)
    frame(fig, "官子阶段每手目损的季度差距",
          "每条线为 P90 减 P10。官子以第 181 手至终局近似，中盘沿用第 61 至 120 手，各阶段按有效棋手计算。")
    line(ax, dates, main_series.gap_p90_p10, "官子", "#21637f")
    line(ax, dates, middle.gap_p90_p10, "中盘", "#ac5628")
    style_axis(ax, dates, True)
    ax.set_ylim(bottom=0)
    fig.savefig(OUT / "page_quarterly_endgame_loss_gap.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
