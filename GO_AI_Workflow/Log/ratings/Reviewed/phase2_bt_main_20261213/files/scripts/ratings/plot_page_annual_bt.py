"""Generate diagnostic 3-panel figure for PAGE annual hierarchical BT results (Phase 2A)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

SPEC_LABELS = [
    ("main_k5", "d", "Main (k>=5)"),
    ("main_k5", "d_common_pre_post", "Main: common pre/post"),
    ("main_k5", "d_cohort2013", "Main: 2013 cohort"),
    ("main_k5", "d_std_age_exp", "Main: 2015 age/exp std"),
    ("thresh_k3", "d", "Threshold k>=3"),
    ("thresh_k10", "d", "Threshold k>=10"),
    ("prior_sigma_05", "d", "Prior HalfNormal(0.5)"),
    ("prior_sigma_15", "d", "Prior HalfNormal(1.5)"),
    ("student_t_df5", "d", "Student-t (df=5)"),
    ("no_intl_events", "d", "No international events"),
    ("nation_cn", "d", "Within China"),
    ("nation_kr", "d", "Within Korea"),
    ("nation_jp", "d", "Within Japan"),
    ("continuous_series", "d", "Continuous event series"),
    ("league_only", "d", "League games only"),
]


def _plot_annual_dt(ax: plt.Axes, est: pd.DataFrame) -> None:
    """Plot Panel A: annual D_t trajectory for main_k5 and key sensitivity specifications."""
    m5 = est.loc[est["spec"] == "main_k5"].sort_values("year")
    no_intl = est.loc[est["spec"] == "no_intl_events"].sort_values("year")
    league = est.loc[est["spec"] == "league_only"].sort_values("year")

    ax.plot(m5["year"], m5["d_med"], marker="o", linewidth=2.2, color="#1b4965", label="Main (k>=5, 95% CrI)")
    ax.fill_between(m5["year"], m5["d_lo95"], m5["d_hi95"], color="#1b4965", alpha=0.16)
    ax.plot(
        m5["year"],
        m5["d_cohort2013_med"],
        marker="s",
        markersize=4.5,
        linewidth=1.6,
        linestyle="--",
        color="#bc4749",
        label="2013 Fixed Cohort",
    )
    ax.plot(
        no_intl["year"],
        no_intl["d_med"],
        marker="^",
        markersize=4.5,
        linewidth=1.5,
        linestyle="-.",
        color="#2a9d8f",
        label="No International Events",
    )
    ax.plot(
        league["year"],
        league["d_med"],
        marker="d",
        markersize=4.5,
        linewidth=1.5,
        linestyle=":",
        color="#e76f51",
        label="League Games Only",
    )

    ax.axvline(2016.0, color="#555555", linestyle=":", linewidth=1.2)
    ax.axvline(2018.0, color="#222222", linestyle="--", linewidth=1.2)
    ymax = max(float(m5["d_hi95"].max()) + 1.8, 26.8)
    ax.text(2016.08, ymax - 0.5, "2016 AlphaGo", fontsize=8.5, color="#444444", va="top")
    ax.text(2018.08, ymax - 0.5, "2018 Open-Source AI", fontsize=8.5, color="#222222", va="top")

    ax.set_xticks(sorted(m5["year"].unique()))
    ax.set_ylim(10.0, ymax)
    ax.set_ylabel("D_t (standardized win-rate RMS, pp)", fontsize=9.5)
    ax.set_title("A. Annual Hierarchical BT Skill Dispersion D_t (2010 to 2021)", loc="left", fontsize=11, weight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=8.5)


def _plot_contrasts_forest(ax: plt.Axes, con: pd.DataFrame) -> None:
    """Plot Panel B: Delta_D (2019-2021 minus 2010-2015) forest plot across all 15 specs."""
    rows = []
    for spec, metric, label in SPEC_LABELS:
        hit = con.loc[(con["spec"] == spec) & (con["metric"] == metric)]
        if len(hit) != 1:
            raise ValueError(f"Expected 1 row for ({spec}, {metric}), found {len(hit)}")
        r = hit.iloc[0]
        rows.append(
            {
                "label": label,
                "med": float(r["delta_post_minus_pre_med"]),
                "lo": float(r["delta_lo95"]),
                "hi": float(r["delta_hi95"]),
                "is_main": spec == "main_k5" and metric == "d",
            }
        )

    y_pos = list(range(len(rows)))[::-1]
    for y, item in zip(y_pos, rows):
        color = "#bc4749" if item["is_main"] else "#1b4965"
        ax.errorbar(
            item["med"],
            y,
            xerr=[[item["med"] - item["lo"]], [item["hi"] - item["med"]]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.6,
            capsize=3,
            markersize=5.5 if item["is_main"] else 4.5,
        )

    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([item["label"] for item in rows], fontsize=8.3)
    ax.set_xlabel("Delta_D: Post (2019-2021) minus Pre (2010-2015), pp", fontsize=9)
    ax.set_title("B. Post vs. Pre Contrast Across 15 Specs", loc="left", fontsize=10.5, weight="bold")
    ax.grid(axis="x", alpha=0.25)


def _plot_holdout(ax: plt.Axes, ho: pd.DataFrame) -> None:
    """Plot Panel C: 80/20 holdout calibration slope and Brier score diagnostics."""
    d = ho.sort_values("year")
    years = d["year"]

    l1 = ax.plot(years, d["calib_slope"], marker="o", linewidth=2.0, color="#1b4965", label="Calibration slope (left)")
    h_ref = ax.axhline(1.0, color="#1b4965", linestyle=":", linewidth=1.1, alpha=0.7, label="Ideal slope = 1.0")
    ax.set_ylabel("Logistic calibration slope", color="#1b4965", fontsize=9)
    ax.tick_params(axis="y", labelcolor="#1b4965")
    ax.set_ylim(0.40, 1.55)
    ax.set_xticks(years)
    ax.tick_params(axis="x", rotation=45, labelsize=8.5)
    ax.axvline(2016.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.grid(axis="y", alpha=0.22)

    ax2 = ax.twinx()
    l2 = ax2.plot(years, d["brier_bt"], marker="s", markersize=4.5, linewidth=1.7, color="#bc4749", label="Brier: BT (right)")
    l3 = ax2.plot(
        years,
        d["brier_baseline"],
        marker="^",
        markersize=4.0,
        linewidth=1.3,
        linestyle="--",
        color="#6c757d",
        label="Brier: baseline (right)",
    )
    ax2.set_ylabel("Holdout Brier score", color="#bc4749", fontsize=9)
    ax2.tick_params(axis="y", labelcolor="#bc4749")
    ax2.set_ylim(0.220, 0.262)

    lines = l1 + [h_ref] + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, frameon=False, fontsize=7.8, loc="upper right")
    ax.set_title("C. 80/20 Chronological Holdout Diagnostics", loc="left", fontsize=10.5, weight="bold")


def build_figure(
    est_path: Path,
    ho_path: Path,
    con_path: Path,
    out_path: Path,
) -> None:
    """Build and save the 3-panel Phase 2A diagnostic figure."""
    est = pd.read_csv(est_path)
    ho = pd.read_csv(ho_path)
    con = pd.read_csv(con_path)

    fig = plt.figure(figsize=(12.2, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.20], hspace=0.34, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    _plot_annual_dt(ax_a, est)
    _plot_contrasts_forest(ax_b, con)
    _plot_holdout(ax_c, ho)

    fig.subplots_adjust(left=0.17, right=0.93, top=0.94, bottom=0.09)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimates", type=Path, default=ROOT / "tables/page_annual_bt_estimates.csv")
    parser.add_argument("--holdout", type=Path, default=ROOT / "tables/page_annual_bt_holdout.csv")
    parser.add_argument("--contrasts", type=Path, default=ROOT / "tables/page_annual_bt_contrasts.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "Figures/checks/page_annual_bt_main.png")
    args = parser.parse_args()
    build_figure(args.estimates, args.holdout, args.contrasts, args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
