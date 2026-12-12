"""Plot within-quarter player percentiles and their spreads for two phases of play."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from plot_page_quarterly_elo import EVENTS, OUT, ROOT


SOURCE = ROOT / "tables/page_quarterly_move_loss_distribution_2010_2021.csv"
COLORS = {"p10": "#ac5628", "p50": "#785278", "p90": "#21637f"}
LABELS = {"p10": "P10", "p50": "中位数", "p90": "P90"}


def style_axis(ax, dates, number_events):
    for i, (day, _) in enumerate(EVENTS, 1):
        x = pd.Timestamp(day)
        ax.axvline(x, color="#998779", lw=.85, ls=(0, (3, 3)), zorder=1)
        if number_events:
            ax.annotate(str(i), (x, 1), xycoords=("data", "axes fraction"),
                        xytext=(0, 12 if i == 3 else 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color="#624d3a")
    ax.set_xlim(pd.Timestamp("2010-01-01"), dates[-1] + pd.Timedelta(days=15))
    ax.set_xticks(pd.date_range("2010-01-01", "2021-01-01", freq="YS"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("目 / 手", fontsize=10)
    ax.grid(axis="y", color="#dce4e9", lw=.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bac8d0")
    ax.tick_params(length=0, pad=5, labelsize=9)


def line(ax, dates, values, label, color):
    ax.plot(dates, values, color=color, lw=1.8, marker="o", ms=2.8, zorder=3)
    ax.annotate(f"{label}  {values.iloc[-1]:.3f}", (dates[-1], values.iloc[-1]),
                xytext=(7, 0), textcoords="offset points", va="center",
                color=color, fontsize=9, weight="bold", annotation_clip=False)


def frame(fig, title, subtitle):
    fig.text(.055, .943, title, fontsize=18, weight="bold", color="#182e40")
    fig.text(.055, .89, subtitle, fontsize=10, color="#465b6b")
    for i, (date, label) in enumerate(EVENTS):
        fig.text(.055 + (i % 3) * .32, .147 - (i // 3) * .044,
                 f"{i+1}   {date.replace('-', '.')}   {label}", fontsize=9, color="#594a3b")
    fig.text(.055, .043, "样本为 PAGE 当季有对局且最近四个季度合计至少五局的棋手。每个点为一个季度，棋手等权。",
             fontsize=9, color="#526571")


def main():
    df = pd.read_csv(SOURCE).set_index(["stage", "quarter"]).sort_index()
    quarters = pd.period_range("2010Q1", "2021Q4", freq="Q")
    dates = quarters.to_timestamp(how="end").normalize()
    for stage in ("opening", "middle"):
        assert df.loc[stage].index.tolist() == quarters.astype(str).tolist()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11.4, 7.6), sharex=True)
    fig.subplots_adjust(left=.085, right=.865, top=.80, bottom=.225, hspace=.36)
    frame(fig, "活跃棋手的每手平均目损", "数值越低，行棋后的局面损失越小。两个面板使用各自的纵轴刻度。")
    for i, (ax, stage, title) in enumerate(zip(axes, ["opening", "middle"],
                                               ["布局  ·  第 1 至 60 手", "中盘  ·  第 61 至 120 手"])):
        series = df.loc[stage]
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=6)
        for key in ("p90", "p50", "p10"):
            line(ax, dates, series[key], LABELS[key], COLORS[key])
        style_axis(ax, dates, i == 0)
        ax.margins(y=.10)
    fig.savefig(OUT / "page_quarterly_move_loss_percentiles.png", dpi=165, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11.4, 5.85))
    fig.subplots_adjust(left=.085, right=.865, top=.79, bottom=.26)
    frame(fig, "每手平均目损的季度差距", "两条线均为 P90 减 P10。数值越大，活跃棋手之间的目损差距越大。")
    for stage, label, color in [("middle", "中盘", "#21637f"), ("opening", "布局", "#ac5628")]:
        line(ax, dates, df.loc[stage].gap_p90_p10, label, color)
    style_axis(ax, dates, True)
    ax.set_ylim(bottom=0)
    fig.savefig(OUT / "page_quarterly_move_loss_gap.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
