"""Diagnostic plots from the saved PAGE phase three tables."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

INK, BLUE, RUST, MUTED = "#182d43", "#006e80", "#b94c2e", "#536578"
PAPER, GRID = "#ffffff", "#dce3e8"
FONT = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
             if name in {f.name for f in font_manager.fontManager.ttflist}), None)


def _header(fig, title, caption):
    fig.text(.07, .95, title, fontsize=18, weight="bold", color=INK)
    fig.text(.07, .90, caption, fontsize=11, color=MUTED)


def _quarter(ax, zero=True):
    ax.set_xticks(np.arange(0, 32, 4), range(2014, 2022))
    ax.set_xlim(-.6, 31.6)
    ax.axvspan(7.5, 19.5, color="#faf2e1", zorder=-3)
    for x in (8, 11.5, 12, 13, 17):
        ax.axvline(x, color="#c5a268", lw=.85, ls=":", zorder=-2)
    if zero:
        ax.axhline(0, color=INK, lw=.95)
    ax.grid(axis="y", color=GRID, lw=.65, zorder=-1)
    ax.tick_params(length=0, pad=5, labelsize=9)
    ax.spines[:].set_visible(False)


def _interval(ax, data, color, suffix="", shift=0.):
    x = np.arange(len(data)) + shift
    y, lo, hi = [data[key + suffix].to_numpy() for key in ["effect", "ci_low", "ci_high"]]
    ax.vlines(x, lo, hi, color=color, alpha=.7, lw=1.15)
    ax.plot(x, y, "o", ms=4, color=color)
    ax.scatter([7 + shift], [0], marker="D", s=34, color=INK, zorder=5)


def _footer(fig, note):
    fig.text(.07, .067, note, color=INK, fontsize=10)
    fig.text(.07, .028, "底色为 2016 至 2018 年。虚线依次标记李世石之战、Master 公开对局、"
             "Leela 升级、AlphaGo 自战棋谱发布、ELF OpenGo 发布。", color=MUTED, fontsize=9)


def _catchup(tables, figs):
    data = pd.read_csv(tables / "page_phase3_catchup.csv").query("spec == 'main'")
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8))
    fig.subplots_adjust(left=.077, right=.97, top=.8, bottom=.16, hspace=.49, wspace=.23)
    _header(fig, "原低分组的每手目损是否比原高分组下降得更多？",
            "2013 年末固定分组，最低组 63 人，最高组 62 人。每点为相对 2015Q4 的组间差距变化，菱形为参照季。")
    for ax, outcome, title in zip(axes.flat, ["full", "opening", "middle", "active"],
                                  ["全局", "布局（第 1 至 60 手）", "中盘（第 61 至 120 手）", "当季出赛率"]):
        d = data.loc[data.outcome.eq(outcome)].sort_values("quarter")
        color = RUST if outcome == "active" else BLUE
        _quarter(ax)
        x = np.arange(len(d))
        ax.vlines(x, d.band_low, d.band_high, color=color, alpha=.16, lw=5)
        _interval(ax, d, color)
        ax.set_title(title, loc="left", pad=11, weight="bold")
        ax.set_ylabel("百分点" if outcome == "active" else "目 / 手", fontsize=10)
    _footer(fig, "细线为逐季 95% 区间，浅色粗线为各面板的 95% 同时置信带。目损的负值表示相对追赶，出赛率的负值表示原低分组相对少出赛。")
    fig.savefig(figs / "page_phase3_catchup.png", dpi=165)
    plt.close(fig)


def _direct(tables, figs):
    d = pd.read_csv(tables / "page_phase3_headtohead.csv")
    fig, axes = plt.subplots(3, 1, figsize=(13.6, 9.5), gridspec_kw={"height_ratios": [2, 2, 1]})
    fig.subplots_adjust(left=.083, right=.96, top=.826, bottom=.14, hspace=.52)
    _header(fig, "原低分组与原高分组直接交手时，胜率有没有提高？",
            "每个点为相对 2015Q4 的调整后胜率变化。两种模型均控制执色、贴目、二者交互项和规则。")
    for ax, spec, title, color in zip(axes, ["series_round", "pair_fe"],
                                    ["按赛事系列和轮次调整", "按同一对棋手的交手记录调整"], [BLUE, RUST]):
        rows = d.loc[d.spec.eq(spec)].sort_values("quarter")
        _quarter(ax)
        _interval(ax, rows, color, "_pp")
        ax.set_title(title, loc="left", pad=9, weight="bold")
        ax.set_ylabel("百分点")
    lim = np.nanmax(np.abs(d[["ci_low_pp", "ci_high_pp"]].to_numpy())) * 1.08
    for ax in axes[:2]:
        ax.set_ylim(-lim, lim)
    ax = axes[-1]
    _quarter(ax, False)
    ax.set_title("当季直接交手局数", loc="left", pad=9, weight="bold")
    ax.bar(np.arange(32), rows.games, color=MUTED, width=.65)
    ax.set_ylabel("局")
    _footer(fig, "竖线为按双方棋手双向聚类的逐点 95% 区间，菱形为参照季。下图列出筛除单例前的交手局数。")
    fig.savefig(figs / "page_phase3_headtohead.png", dpi=165)
    plt.close(fig)


def _repeat(tables, figs):
    d = pd.read_csv(tables / "page_phase3_repeat.csv")
    specs = {"main": "主规格", "days180": "间隔至多 180 天", "days181_365": "间隔 181 至 365 天",
             "different_series": "不同赛事系列", "round_screen": "排除疑似番棋等轮次",
             "bt5": "双方当年均至少 5 局", "balanced": "四期均有重复交手",
             "same_conditions": "允许赛事名称相同", "pair_only": "仅固定棋手对"}
    d = d.loc[d.period_a.eq("2013-2015") & d.period_b.eq("2019-2021")].set_index("spec").loc[list(specs)]
    fig, ax = plt.subplots(figsize=(12.8, 6.7))
    fig.subplots_adjust(left=.33, right=.737, top=.77, bottom=.21)
    _header(fig, "相同对手再次交手，同一人赢下两局的概率变了吗？",
            "比较 2019 至 2021 年与 2013 至 2015 年。每对棋手等权，负值表示后期两局由同一人获胜的比例更低。")
    y = np.arange(len(d))[::-1]
    ax.set_ylim(-.6, len(d)-.4)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.axvline(0, lw=1.05, color=INK)
    ax.grid(axis="x", lw=.6, color=GRID)
    ax.set_xlabel("胜者一致率变化（百分点）", labelpad=8)
    for x, label in [(-.64, "筛选条件"), (-.17, "棋手对数"), (1.04, "变化及 95% 区间")]:
        ax.text(x, len(d), label, transform=ax.get_yaxis_transform(), color=MUTED, fontsize=10)
    for (spec, row), pos in zip(d.iterrows(), y):
        c = RUST if spec == "main" else BLUE
        ax.hlines(pos, row.lo_pp, row.hi_pp, color=c, lw=2)
        ax.scatter(row.delta_pp, pos, color=c, s=48, zorder=4)
        for x, label in [(-.64, specs[spec]), (-.124, str(int(row.n_pairs))),
                         (1.04, f"{row.delta_pp:+.2f}   [{row.lo_pp:+.2f},  {row.hi_pp:+.2f}]")]:
            ax.text(x, pos, label, va="center", transform=ax.get_yaxis_transform(),
                    color=RUST if spec == "main" else INK, fontsize=10.6)
    fig.text(.07, .049, "主规格固定双方、执色、贴目和规则。每期两局日期与赛事名称均不同，最多相隔 365 天。区间允许共用棋手的配对相关。",
             fontsize=10, color=MUTED)
    fig.savefig(figs / "page_phase3_repeat.png", dpi=165)
    plt.close(fig)


def run(tables: Path, figs: Path) -> None:
    if FONT is None:
        raise RuntimeError("Install a Simplified Chinese font for diagnostic plots")
    with plt.rc_context({"font.family": FONT, "axes.unicode_minus": False,
                         "figure.facecolor": PAPER, "axes.labelcolor": MUTED, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK}):
        _repeat(tables, figs)
        _catchup(tables, figs)
        _direct(tables, figs)
