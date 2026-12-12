"""Compare within-metric percentiles and move loss at two contemporaneous Elo ranks."""

import pandas as pd

from plot_page_quarterly_move_loss import OUT, ROOT, frame, plt, style_axis


def main():
    data = ROOT / "data/processed/go_pro"
    active = pd.read_csv(data / "page_quarterly_activity_2010_2021.csv").query("active").copy()
    loss = pd.read_csv(data / "page_player_quarter_move_loss_2010_2021.csv")
    keys = ["quarter", "page_player"]
    assert not active.duplicated(keys).any() and not loss.duplicated(keys + ["stage"]).any()
    # Average ranks handle ties. Scale the lowest and highest untied ranks to 0 and 1.
    by_quarter = active.groupby("quarter").elo_end_quarter
    active["rank_fraction"] = (by_quarter.rank() - 1) / (by_quarter.transform("size") - 1)
    sample = loss.merge(active[keys + ["elo_end_quarter", "rank_fraction"]], on=keys,
                        validate="many_to_one")
    assert len(sample) == len(active) * 2 == len(loss)
    output = []
    for (quarter, stage), players in sample.groupby(["quarter", "stage"]):
        elo50, elo90 = players.elo_end_quarter.quantile([.50, .90])
        loss10, loss50, loss90 = players.mean_loss_per_move.quantile([.10, .50, .90])
        row = dict(quarter=quarter, stage=stage, active_players=len(players),
                   elo_p50=elo50, elo_p90=elo90, elo_gap=elo90-elo50,
                   loss_p10=loss10, loss_p50=loss50, loss_p90=loss90,
                   loss_gap=loss90-loss50, valid_players=int(players.mean_loss_per_move.count()))
        for label, lo, hi in [("p50", .45, .55), ("p90", .85, .95)]:
            band = players.loc[players.rank_fraction.between(lo, hi), "mean_loss_per_move"]
            row[f"elo_{label}_band_n"] = band.count()
            row[f"elo_{label}_band_mean_loss"] = band.mean()
        row["elo_p90_band_loss_advantage"] = row["elo_p50_band_mean_loss"] - row["elo_p90_band_mean_loss"]
        output.append(row)
    table = pd.DataFrame(output).set_index(["stage", "quarter"]).sort_index()
    table.reorder_levels(["quarter", "stage"]).sort_index().to_csv(
        ROOT / "tables/page_quarterly_p90_p50_gaps.csv", encoding="utf-8-sig", float_format="%.8f")
    quarters = pd.period_range("2010Q1", "2021Q4", freq="Q")
    dates = quarters.to_timestamp(how="end").normalize()
    for stage in ["opening", "middle"]:
        assert table.loc[stage].index.tolist() == quarters.astype(str).tolist()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.1), sharex=True)
    fig.subplots_adjust(left=.085, right=.965, top=.82, bottom=.205, hspace=.51)
    frame(fig, "活跃棋手的 P90 与 P50 差距",
          "布局为第 1 至 60 手，中盘为第 61 至 120 手。下图按当季 Elo 取 P45 至 P55 为中位组，P85 至 P95 为高分组。")
    for i, (ax, title, field) in enumerate(zip(axes, [
        "Elo 分布  ·  P90 减 P50", "目损分布  ·  P90 减 P50",
        "按 Elo 排名比较  ·  中位组每手目损减去高分组每手目损",
    ], ["elo_gap", "loss_gap", "elo_p90_band_loss_advantage"])):
        style_axis(ax, dates, number_events=(i == 0))
        ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=6)
        if i == 0:
            ax.set_ylabel("Elo 分")
            ax.plot(dates, table.loc["opening", field], color="#614965", lw=1.8, marker="o", ms=2.7)
        else:
            for stage, label, color in [("opening", "布局", "#ac5628"), ("middle", "中盘", "#21637f")]:
                values = table.xs(stage)[field]
                ax.plot(dates, values.to_numpy(), color=color, label=label, lw=1.8, marker="o", ms=2.7)
            ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1, 1.28), frameon=False, fontsize=9)
        if i == 2:
            ax.axhline(0, color="#808080", lw=.9, zorder=0)
    fig.savefig(OUT / "page_quarterly_p90_p50_gaps.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
