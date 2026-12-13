"""Phase 2B: Annual whole-game split-sample covariance (V_t) and block-split checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
YEARS = list(range(2010, 2022))
ALL_STAGES = ("full", "opening", "middle", "endgame_151", "endgame_181", "endgame_201")
CORE_STAGES = ("full", "opening", "middle", "endgame_181")


def exact_split_stats(player_vals: list[np.ndarray]) -> dict:
    """Compute raw variance, exact split-covariance V_t, mean, and P90-P10 across players with >=2 games."""
    n = len(player_vals)
    if n < 3:
        return {"n_players": n, "mean": np.nan, "raw_var": np.nan, "v_t_exact": np.nan, "p90_p10": np.nan}
    means = np.array([v.mean() for v in player_vals], dtype=np.float64)
    noise_terms = np.array([v.var(ddof=1) / len(v) for v in player_vals], dtype=np.float64)
    raw_var = float(np.var(means, ddof=1))
    v_exact = float(raw_var - np.mean(noise_terms))
    q10, q90 = np.quantile(means, [0.10, 0.90])
    return {
        "n_players": n,
        "mean": float(np.mean(means)),
        "raw_var": raw_var,
        "v_t_exact": v_exact,
        "p90_p10": float(q90 - q10),
    }


def mc_game_split_covariance(
    player_vals: list[np.ndarray], n_splits: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Estimate split-sample covariance by vectorized Monte Carlo balanced whole-game splits."""
    n = len(player_vals)
    if n < 3:
        return np.nan, np.nan
    a_mat = np.empty((n_splits, n), dtype=np.float64)
    b_mat = np.empty((n_splits, n), dtype=np.float64)
    for i, vals in enumerate(player_vals):
        m = len(vals)
        half = m // 2
        order = np.argsort(rng.random((n_splits, m)), axis=1)
        shuffled = vals[order]
        a_mat[:, i] = shuffled[:, :half].mean(axis=1)
        b_mat[:, i] = shuffled[:, half:].mean(axis=1)
    a_c = a_mat - a_mat.mean(axis=1, keepdims=True)
    b_c = b_mat - b_mat.mean(axis=1, keepdims=True)
    covs = np.sum(a_c * b_c, axis=1) / (n - 1)
    return float(np.mean(covs)), float(np.std(covs, ddof=1))


def event_block_split_covariance(
    df_sub: pd.DataFrame, val_col: str, n_splits: int, rng: np.random.Generator
) -> dict:
    """Split each player's distinct events into two non-empty groups and compute Cov(L^A, L^B)."""
    ev_agg = df_sub.groupby(["page_player", "event"], sort=False)[val_col].agg(["sum", "count"]).reset_index()
    ev_counts = ev_agg.groupby("page_player")["event"].size()
    keep = set(ev_counts[ev_counts >= 2].index)
    ev_agg = ev_agg.loc[ev_agg["page_player"].isin(keep)]
    if len(keep) < 3:
        return {"n_players": len(keep), "mean": np.nan, "raw_var": np.nan, "v_t": np.nan, "split_sd": np.nan, "p90_p10": np.nan}

    players = sorted(keep)
    p_means = []
    p_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    for p, grp in ev_agg.groupby("page_player", sort=True):
        sums = grp["sum"].to_numpy(dtype=np.float64)
        cnts = grp["count"].to_numpy(dtype=np.float64)
        p_means.append(sums.sum() / cnts.sum())
        p_blocks.append((sums, cnts))

    means_arr = np.array(p_means, dtype=np.float64)
    raw_var = float(np.var(means_arr, ddof=1))
    q10, q90 = np.quantile(means_arr, [0.10, 0.90])

    n = len(players)
    a_mat = np.empty((n_splits, n), dtype=np.float64)
    b_mat = np.empty((n_splits, n), dtype=np.float64)
    for i, (sums, cnts) in enumerate(p_blocks):
        k = len(sums)
        half = k // 2
        order = np.argsort(rng.random((n_splits, k)), axis=1)
        s_shuf = sums[order]
        c_shuf = cnts[order]
        a_mat[:, i] = s_shuf[:, :half].sum(axis=1) / c_shuf[:, :half].sum(axis=1)
        b_mat[:, i] = s_shuf[:, half:].sum(axis=1) / c_shuf[:, half:].sum(axis=1)
    a_c = a_mat - a_mat.mean(axis=1, keepdims=True)
    b_c = b_mat - b_mat.mean(axis=1, keepdims=True)
    covs = np.sum(a_c * b_c, axis=1) / (n - 1)
    return {
        "n_players": n,
        "mean": float(np.mean(means_arr)),
        "raw_var": raw_var,
        "v_t": float(np.mean(covs)),
        "split_sd": float(np.std(covs, ddof=1)),
        "p90_p10": float(q90 - q10),
    }


def half_year_split_covariance(df_sub: pd.DataFrame, val_col: str) -> dict:
    """Compute Cov(L^H1, L^H2) among players with valid games in both halves of the year."""
    half = np.where(df_sub["month"] <= 6, "H1", "H2")
    piv = df_sub.assign(half=half).groupby(["page_player", "half"])[val_col].mean().unstack()
    both = piv.dropna(subset=["H1", "H2"])
    n = len(both)
    if n < 3:
        return {"n_players": n, "mean": np.nan, "raw_var": np.nan, "v_t": np.nan, "split_sd": 0.0, "p90_p10": np.nan}
    overall = df_sub.loc[df_sub["page_player"].isin(both.index)].groupby("page_player")[val_col].mean()
    cov = float(np.cov(both["H1"].to_numpy(), both["H2"].to_numpy(), ddof=1)[0, 1])
    q10, q90 = np.quantile(overall.to_numpy(), [0.10, 0.90])
    return {
        "n_players": n,
        "mean": float(overall.mean()),
        "raw_var": float(np.var(overall.to_numpy(), ddof=1)),
        "v_t": cov,
        "split_sd": 0.0,
        "p90_p10": float(q90 - q10),
    }


def prepare_event_tensors(df_year: pd.DataFrame, val_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate (event, player) sufficient statistics (count, sum, sum_sq) for vectorized bootstrap."""
    players = sorted(df_year["page_player"].unique())
    events = sorted(df_year["event"].unique())
    p_map = {p: i for i, p in enumerate(players)}
    e_map = {e: i for i, e in enumerate(events)}

    e_idx = df_year["event"].map(e_map).to_numpy()
    p_idx = df_year["page_player"].map(p_map).to_numpy()
    vals = df_year[val_col].to_numpy(dtype=np.float64)

    n_e, n_p = len(events), len(players)
    cnt = np.zeros((n_e, n_p), dtype=np.float64)
    s1 = np.zeros((n_e, n_p), dtype=np.float64)
    s2 = np.zeros((n_e, n_p), dtype=np.float64)
    np.add.at(cnt, (e_idx, p_idx), 1.0)
    np.add.at(s1, (e_idx, p_idx), vals)
    np.add.at(s2, (e_idx, p_idx), vals * vals)
    return cnt, s1, s2


def bootstrap_event_cluster_years(
    yearly_dfs: dict[int, pd.DataFrame],
    val_col: str,
    n_boot: int,
    seed: int,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Run vectorized event-cluster bootstrap across all 12 years (keeping both players per game)."""
    rng = np.random.default_rng(seed)
    boot_by_year: dict[int, dict[str, np.ndarray]] = {}
    for y in YEARS:
        df_y = yearly_dfs[y]
        if df_y.empty:
            nan_arr = np.full(n_boot, np.nan)
            boot_by_year[y] = {"v_t": nan_arr, "mean": nan_arr, "raw_var": nan_arr}
            continue
        cnt, s1, s2 = prepare_event_tensors(df_y, val_col)
        n_e = cnt.shape[0]
        c0 = cnt.sum(axis=0)
        s10 = s1.sum(axis=0)
        s20 = s2.sum(axis=0)
        m0 = s10 / c0
        s2_orig = np.maximum(0.0, (s20 - c0 * m0 * m0) / (c0 - 1.0))

        # Draw multinomial event counts: shape (n_boot, n_e)
        draws = rng.integers(0, n_e, size=(n_boot, n_e))
        mult = np.zeros((n_boot, n_e), dtype=np.float64)
        row_idx = np.repeat(np.arange(n_boot), n_e)
        np.add.at(mult, (row_idx, draws.ravel()), 1.0)

        tot_c = mult @ cnt
        tot_s1 = mult @ s1
        mult_sq_c = (mult ** 2) @ cnt

        v_arr = np.empty(n_boot, dtype=np.float64)
        m_arr = np.empty(n_boot, dtype=np.float64)
        rv_arr = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            valid = tot_c[b] >= 2.0
            if np.sum(valid) < 3:
                v_arr[b] = m_arr[b] = rv_arr[b] = np.nan
                continue
            cb = tot_c[b, valid]
            s1b = tot_s1[b, valid]
            means = s1b / cb
            noise_b = s2_orig[valid] * (mult_sq_c[b, valid] / (cb * cb))
            rv = float(np.var(means, ddof=1))
            rv_arr[b] = rv
            v_arr[b] = float(rv - np.mean(noise_b))
            m_arr[b] = float(np.mean(means))
        boot_by_year[y] = {"v_t": v_arr, "mean": m_arr, "raw_var": rv_arr}
    return boot_by_year, {}


def bootstrap_player_cluster_years(
    yearly_player_vals: dict[int, list[np.ndarray]],
    n_boot: int,
    seed: int,
) -> dict[int, dict[str, np.ndarray]]:
    """Run player-cluster bootstrap across all 12 years as an inference comparison."""
    rng = np.random.default_rng(seed)
    boot_by_year: dict[int, dict[str, np.ndarray]] = {}
    for y in YEARS:
        vals_list = yearly_player_vals[y]
        n_p = len(vals_list)
        if n_p < 3:
            nan_arr = np.full(n_boot, np.nan)
            boot_by_year[y] = {"v_t": nan_arr, "mean": nan_arr}
            continue
        means = np.array([v.mean() for v in vals_list], dtype=np.float64)
        noise = np.array([v.var(ddof=1) / len(v) for v in vals_list], dtype=np.float64)
        v_arr = np.empty(n_boot, dtype=np.float64)
        m_arr = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, n_p, size=n_p)
            mb = means[idx]
            nb = noise[idx]
            m_arr[b] = float(np.mean(mb))
            v_arr[b] = float(np.var(mb, ddof=1) - np.mean(nb))
        boot_by_year[y] = {"v_t": v_arr, "mean": m_arr}
    return boot_by_year


def compute_period_contrasts_row(
    spec: str,
    stage: str,
    metric: str,
    split_mode: str,
    target_var: str,
    point_by_year: dict[int, float],
    boot_by_year: dict[int, dict[str, np.ndarray]] | None,
) -> dict:
    """Compute period means, Delta, 2019-only, trend extrapolation deviation, and placebo."""
    pre_y = list(range(2010, 2016))
    diff_y = [2016, 2017, 2018]
    post_y = [2019, 2020, 2021]

    t_pre = np.array(pre_y, dtype=np.float64)
    t_c = t_pre - t_pre.mean()
    extrap_w = 1.0 / len(pre_y) + 7.5 * t_c / np.sum(t_c**2)

    pre_pt = float(np.mean([point_by_year[y] for y in pre_y]))
    diff_pt = float(np.mean([point_by_year[y] for y in diff_y]))
    post_pt = float(np.mean([point_by_year[y] for y in post_y]))
    delta_pt = post_pt - pre_pt
    delta_2019_pt = float(point_by_year[2019] - pre_pt)
    extrap_pt = float(sum(w * point_by_year[y] for w, y in zip(extrap_w, pre_y)))
    trend_dev_pt = post_pt - extrap_pt
    placebo_pt = float(np.mean([point_by_year[y] for y in (2013, 2014, 2015)]) - np.mean([point_by_year[y] for y in (2010, 2011, 2012)]))

    row = {
        "spec": spec,
        "stage": stage,
        "metric": metric,
        "split_mode": split_mode,
        "target_var": target_var,
        "pre_2010_2015": pre_pt,
        "diff_2016_2018": diff_pt,
        "post_2019_2021": post_pt,
        "delta_post_minus_pre": delta_pt,
        "delta_lo95": np.nan,
        "delta_hi95": np.nan,
        "delta_2019_only": delta_2019_pt,
        "delta_2019_lo95": np.nan,
        "delta_2019_hi95": np.nan,
        "trend_extrap_dev": trend_dev_pt,
        "trend_extrap_dev_lo95": np.nan,
        "trend_extrap_dev_hi95": np.nan,
        "placebo_2013_2015_vs_2010_2012": placebo_pt,
        "placebo_lo95": np.nan,
        "placebo_hi95": np.nan,
    }
    if boot_by_year is not None:
        key = "v_t" if target_var == "v_t" else "mean"
        pre_b = np.mean([boot_by_year[y][key] for y in pre_y], axis=0)
        post_b = np.mean([boot_by_year[y][key] for y in post_y], axis=0)
        delta_b = post_b - pre_b
        d2019_b = boot_by_year[2019][key] - pre_b
        extrap_b = sum(w * boot_by_year[y][key] for w, y in zip(extrap_w, pre_y))
        tdev_b = post_b - extrap_b
        plac_b = np.mean([boot_by_year[y][key] for y in (2013, 2014, 2015)], axis=0) - np.mean(
            [boot_by_year[y][key] for y in (2010, 2011, 2012)], axis=0
        )
        row.update(
            {
                "delta_lo95": float(np.nanquantile(delta_b, 0.025)),
                "delta_hi95": float(np.nanquantile(delta_b, 0.975)),
                "delta_2019_lo95": float(np.nanquantile(d2019_b, 0.025)),
                "delta_2019_hi95": float(np.nanquantile(d2019_b, 0.975)),
                "trend_extrap_dev_lo95": float(np.nanquantile(tdev_b, 0.025)),
                "trend_extrap_dev_hi95": float(np.nanquantile(tdev_b, 0.975)),
                "placebo_lo95": float(np.nanquantile(plac_b, 0.025)),
                "placebo_hi95": float(np.nanquantile(plac_b, 0.975)),
            }
        )
    return row


def select_spec_player_games(
    pg: pd.DataFrame,
    master: pd.DataFrame,
    cohort_players: set[str],
    spec: str,
) -> dict[int, pd.DataFrame]:
    """Filter player-game decision rows per year according to specification eligibility."""
    clean = pg.loc[pg["clean_game"] == 1].copy()
    if spec == "reached_120_only":
        clean = clean.loc[clean["reached_120"] == 1]
    elif spec == "domestic_only":
        clean = clean.loc[clean["international"] == 0]
    elif spec == "continuous_series":
        pre_s = set(clean.loc[clean["year"].between(2010, 2015), "event_category"].unique())
        post_s = set(clean.loc[clean["year"].between(2019, 2021), "event_category"].unique())
        yr_cnt = clean.groupby("event_category")["year"].nunique()
        keep_series = (pre_s & post_s) & set(yr_cnt[yr_cnt >= 8].index)
        clean = clean.loc[clean["event_category"].isin(keep_series)]

    min_games = 5
    if spec == "thresh_k3":
        min_games = 3
    elif spec == "thresh_k10":
        min_games = 10

    yearly: dict[int, pd.DataFrame] = {}
    for y in YEARS:
        sub_y = clean.loc[clean["year"] == y]
        if spec == "bt_lcc_matched":
            bt_g = master.loc[(master["year"] == y) & (master["in_bt_main_5"] == 1)]
            keep_p = set(bt_g["black_player"]).union(bt_g["white_player"])
        elif spec == "common_cohort2013":
            keep_p = cohort_players
        else:
            p_cnt = sub_y.groupby("page_player").size()
            keep_p = set(p_cnt[p_cnt >= min_games].index)
        yearly[y] = sub_y.loc[sub_y["page_player"].isin(keep_p)].copy()
    return yearly


def make_diagnostic_figure(est_df: pd.DataFrame, out_path: Path) -> None:
    """Plot annual player mean loss and split-sample covariance V_t with 95% event-bootstrap CIs."""
    sub = est_df.loc[
        (est_df["spec"] == "main_k5")
        & (est_df["metric"] == "mean_loss")
        & (est_df["split_mode"] == "game_random_200")
        & (est_df["stage"].isin(CORE_STAGES))
    ].copy()

    colors = {"full": "#1b4965", "opening": "#5fa8d3", "middle": "#bc4749", "endgame_181": "#6a994e"}
    labels = {
        "full": "Full game (moves 1+)",
        "opening": "Opening (moves 1-60)",
        "middle": "Middle (moves 61-120)",
        "endgame_181": "Endgame (moves 181+)",
    }

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10.5, 7.8), sharex=True)
    for st in CORE_STAGES:
        d = sub.loc[sub["stage"] == st].sort_values("year")
        ax_top.plot(d["year"], d["mean"], marker="o", linewidth=2, color=colors[st], label=labels[st])
        ax_top.fill_between(d["year"], d["mean_ci_lo95"], d["mean_ci_hi95"], color=colors[st], alpha=0.14)

        if st != "endgame_181":
            ax_bot.plot(d["year"], d["v_t"], marker="o", linewidth=2, color=colors[st], label=f"{labels[st]} (V_t)")
            ax_bot.fill_between(d["year"], d["v_t_ci_lo95"], d["v_t_ci_hi95"], color=colors[st], alpha=0.14)
        if st in ("full", "middle"):
            ax_bot.plot(d["year"], d["raw_var"], linestyle="--", linewidth=1.2, color=colors[st], alpha=0.75, label=f"{labels[st]} (raw var)")

    for ax in (ax_top, ax_bot):
        ax.axvline(2016.0, color="#666666", linestyle=":", linewidth=1.1)
        ax.axvline(2017.13, color="#333333", linestyle="--", linewidth=1.1)
        ax.grid(axis="y", alpha=0.25)

    ax_top.set_title("Annual Player-Equal-Weighted Mean Score Loss per Move (95% Event-Bootstrap CI)", loc="left", fontsize=11, weight="bold")
    ax_top.set_ylabel("Points lost per move")
    ax_top.legend(frameon=False, ncol=2, fontsize=9)

    ax_bot.set_title("Between-Player Stable Variance V_t vs. Raw Variance (Full, Opening, Middle)", loc="left", fontsize=11, weight="bold")
    ax_bot.set_ylabel("Variance (points^2)")
    ax_bot.set_xticks(YEARS)
    ax_bot.legend(frameon=False, ncol=2, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, default=ROOT / "data/processed/go_pro/page_player_game_decisions_2010_2021.csv")
    parser.add_argument("--master", type=Path, default=ROOT / "data/processed/go_pro/page_game_master_2010_2021.csv")
    parser.add_argument("--cohort", type=Path, default=ROOT / "data/interim/go_pro/page_active_cohort_2013.csv")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "tables")
    parser.add_argument("--fig-path", type=Path, default=ROOT / "Figures/checks/page_annual_vt_main.png")
    parser.add_argument("--n-splits", type=int, default=200)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()

    pg = pd.read_csv(args.decisions, low_memory=False)
    master = pd.read_csv(args.master, usecols=["gameid", "year", "in_bt_main_5", "black_player", "white_player"], low_memory=False)
    cohort_players = set(pd.read_csv(args.cohort)["page_player"].tolist())

    rng = np.random.default_rng(args.seed)
    est_rows: list[dict] = []
    contrast_rows: list[dict] = []

    def run_random_split_spec(
        spec: str,
        stages: tuple[str, ...],
        metric: str,
        run_player_boot: bool = False,
        equal_k: int | None = None,
    ) -> None:
        yearly_base = select_spec_player_games(pg, master, cohort_players, spec)
        for st in stages:
            val_col = f"{st}_{metric}"
            mv_col = f"{st}_moves"
            yearly_valid: dict[int, pd.DataFrame] = {}
            yearly_pvals: dict[int, list[np.ndarray]] = {}
            point_vt: dict[int, float] = {}
            point_mean: dict[int, float] = {}
            spec_rows: list[dict] = []

            for y in YEARS:
                sub = yearly_base[y]
                valid_sub = sub.loc[sub[mv_col] > 0]
                p_cnt = valid_sub.groupby("page_player").size()
                min_req = equal_k if equal_k is not None else 2
                keep = set(p_cnt[p_cnt >= min_req].index)
                df_y = valid_sub.loc[valid_sub["page_player"].isin(keep)].copy()
                yearly_valid[y] = df_y

                pvals = [grp[val_col].to_numpy(dtype=np.float64) for _, grp in df_y.groupby("page_player", sort=True)]
                yearly_pvals[y] = pvals

                if equal_k is not None:
                    n_sub = 50
                    vt_list, raw_list, mean_list, p90_list = [], [], [], []
                    for _ in range(n_sub):
                        sub_pvals = [v[rng.choice(len(v), size=equal_k, replace=False)] for v in pvals]
                        st_res = exact_split_stats(sub_pvals)
                        vt_list.append(st_res["v_t_exact"])
                        raw_list.append(st_res["raw_var"])
                        mean_list.append(st_res["mean"])
                        p90_list.append(st_res["p90_p10"])
                    stats = {
                        "n_players": len(pvals),
                        "mean": float(np.mean(mean_list)),
                        "raw_var": float(np.mean(raw_list)),
                        "v_t_exact": float(np.mean(vt_list)),
                        "p90_p10": float(np.mean(p90_list)),
                    }
                    v_mc = stats["v_t_exact"]
                    v_sd = float(np.std(vt_list, ddof=1))
                else:
                    stats = exact_split_stats(pvals)
                    v_mc, v_sd = mc_game_split_covariance(pvals, args.n_splits, rng)
                    diff_se = v_sd / np.sqrt(args.n_splits) if np.isfinite(v_sd) and v_sd > 0 else 0.0
                    if np.isfinite(v_mc) and diff_se > 0:
                        assert abs(v_mc - stats["v_t_exact"]) <= max(6.0 * diff_se, 1e-4), (
                            f"MC vs exact mismatch in {spec}/{st}/{y}: mc={v_mc}, exact={stats['v_t_exact']}, se={diff_se}"
                        )

                point_vt[y] = stats["v_t_exact"]
                point_mean[y] = stats["mean"]
                spec_rows.append(
                    {
                        "spec": spec,
                        "stage": st,
                        "metric": metric,
                        "split_mode": f"equal_{equal_k}_games" if equal_k is not None else "game_random_200",
                        "year": y,
                        "n_players": stats["n_players"],
                        "n_player_games": int(len(df_y)),
                        "mean": stats["mean"],
                        "mean_ci_lo95": np.nan,
                        "mean_ci_hi95": np.nan,
                        "raw_var": stats["raw_var"],
                        "v_t": stats["v_t_exact"],
                        "v_t_mc": v_mc,
                        "v_t_split_sd": v_sd,
                        "v_t_ci_lo95": np.nan,
                        "v_t_ci_hi95": np.nan,
                        "p90_p10": stats["p90_p10"],
                        "ci_method": "player_bootstrap_500" if equal_k is not None else "event_bootstrap_500",
                    }
                )

            if equal_k is not None:
                # For equal_k subsampling, use player-cluster bootstrap on full player histories
                boot_res = bootstrap_player_cluster_years(yearly_pvals, args.n_boot, args.seed + 777)
            else:
                boot_res, _ = bootstrap_event_cluster_years(yearly_valid, val_col, args.n_boot, args.seed + 101)

            for r in spec_rows:
                y = r["year"]
                r["mean_ci_lo95"] = float(np.nanquantile(boot_res[y]["mean"], 0.025))
                r["mean_ci_hi95"] = float(np.nanquantile(boot_res[y]["mean"], 0.975))
                r["v_t_ci_lo95"] = float(np.nanquantile(boot_res[y]["v_t"], 0.025))
                r["v_t_ci_hi95"] = float(np.nanquantile(boot_res[y]["v_t"], 0.975))
            est_rows.extend(spec_rows)

            split_lbl = f"equal_{equal_k}_games" if equal_k is not None else "game_random_200"
            contrast_rows.append(compute_period_contrasts_row(spec, st, metric, split_lbl, "v_t", point_vt, boot_res))
            contrast_rows.append(compute_period_contrasts_row(spec, st, metric, split_lbl, "mean", point_mean, boot_res))

            if run_player_boot and st in ("full", "middle"):
                pboot = bootstrap_player_cluster_years(yearly_pvals, args.n_boot, args.seed + 303)
                contrast_rows.append(
                    compute_period_contrasts_row(spec, st, metric, "player_bootstrap_500", "v_t", point_vt, pboot)
                )
        print(f"Done {spec}/{metric} ({len(stages)} stages)", flush=True)

    # 1. Primary 6 stages + secondary metrics
    run_random_split_spec("main_k5", ALL_STAGES, "mean_loss", run_player_boot=True)
    run_random_split_spec("main_k5", CORE_STAGES, "mean_wr_loss")
    run_random_split_spec("main_k5", CORE_STAGES, "blunder5_rate")

    # 2. Block-split error-correlation checks on main_k5
    yearly_main = select_spec_player_games(pg, master, cohort_players, "main_k5")
    for split_mode in ("event_block_split", "half_year_split"):
        for st in CORE_STAGES:
            val_col = f"{st}_mean_loss"
            mv_col = f"{st}_moves"
            point_vt: dict[int, float] = {}
            point_mean: dict[int, float] = {}
            yearly_valid: dict[int, pd.DataFrame] = {}
            spec_rows: list[dict] = []

            for y in YEARS:
                df_y = yearly_main[y].loc[yearly_main[y][mv_col] > 0].copy()
                yearly_valid[y] = df_y
                if split_mode == "event_block_split":
                    res = event_block_split_covariance(df_y, val_col, 100, rng)
                else:
                    res = half_year_split_covariance(df_y, val_col)
                point_vt[y] = res["v_t"]
                point_mean[y] = res["mean"]
                spec_rows.append(
                    {
                        "spec": "main_k5",
                        "stage": st,
                        "metric": "mean_loss",
                        "split_mode": split_mode,
                        "year": y,
                        "n_players": res["n_players"],
                        "n_player_games": int(len(df_y)),
                        "mean": res["mean"],
                        "mean_ci_lo95": np.nan,
                        "mean_ci_hi95": np.nan,
                        "raw_var": res["raw_var"],
                        "v_t": res["v_t"],
                        "v_t_mc": res["v_t"],
                        "v_t_split_sd": res["split_sd"],
                        "v_t_ci_lo95": np.nan,
                        "v_t_ci_hi95": np.nan,
                        "p90_p10": res["p90_p10"],
                        "ci_method": "point_only",
                    }
                )
            est_rows.extend(spec_rows)
            contrast_rows.append(
                compute_period_contrasts_row("main_k5", st, "mean_loss", split_mode, "v_t", point_vt, None)
            )

    # 3. Sample-alignment & robustness cuts
    for spec in (
        "bt_lcc_matched",
        "reached_120_only",
        "common_cohort2013",
        "continuous_series",
        "domestic_only",
        "thresh_k3",
        "thresh_k10",
    ):
        stages_use = ("opening", "middle") if spec == "reached_120_only" else CORE_STAGES
        run_random_split_spec(spec, stages_use, "mean_loss")

    run_random_split_spec("main_k5", CORE_STAGES, "mean_loss", equal_k=5)

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    est_df = pd.DataFrame(est_rows)
    con_df = pd.DataFrame(contrast_rows)
    est_df.to_csv(args.tables_dir / "page_annual_vt_estimates.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    con_df.to_csv(args.tables_dir / "page_annual_vt_contrasts.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    make_diagnostic_figure(est_df, args.fig_path)

    print(f"PASS Phase 2B complete: estimates={len(est_df)} rows, contrasts={len(con_df)} rows")
    main_con = con_df.loc[(con_df["spec"] == "main_k5") & (con_df["metric"] == "mean_loss")]
    print(
        main_con[
            ["stage", "split_mode", "target_var", "pre_2010_2015", "post_2019_2021", "delta_post_minus_pre", "delta_lo95", "delta_hi95"]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
