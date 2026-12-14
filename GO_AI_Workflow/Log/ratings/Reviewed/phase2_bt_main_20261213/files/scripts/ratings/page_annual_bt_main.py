"""Phase 2A: Annual Bayesian Hierarchical Bradley-Terry main and robustness estimates.

Runs each (spec, year) and 80/20 holdout year inside an isolated JAX/NumPyro
worker subprocess to prevent XLA/LLVM compilation memory accumulation, with
persistent Drive checkpointing and draw-level period contrasts.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
YEARS = list(range(2010, 2022))
CANONICAL_C_STAR = "rule0_komi6.5"
ALL_SPECS = [
    "main_k5",
    "thresh_k3",
    "thresh_k10",
    "prior_sigma_05",
    "prior_sigma_15",
    "student_t_df5",
    "no_intl_events",
    "nation_cn",
    "nation_kr",
    "nation_jp",
    "continuous_series",
    "league_only",
]


def largest_connected_component(players: set[str], edges: list[tuple[str, str]]) -> set[str]:
    """Return the vertex set of the largest connected component on an undirected graph."""
    if not players:
        return set()
    adj: dict[str, set[str]] = {p: set() for p in players}
    for a, b in edges:
        if a in adj and b in adj and a != b:
            adj[a].add(b)
            adj[b].add(a)
    visited: set[str] = set()
    best: set[str] = set()
    for start in adj:
        if start in visited:
            continue
        comp: set[str] = set()
        stack = [start]
        visited.add(start)
        while stack:
            node = stack.pop()
            comp.add(node)
            for nb in adj[node]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(comp) > len(best):
            best = comp
    return best


def filter_lcc_games(df: pd.DataFrame, min_games: int) -> pd.DataFrame:
    """Filter clean games to active players (>= min_games) in the largest connected component."""
    counts = pd.concat([df["black_player"], df["white_player"]]).value_counts()
    active = set(counts[counts >= min_games].index)
    both = df.loc[df["black_player"].isin(active) & df["white_player"].isin(active)]
    lcc = largest_connected_component(active, list(zip(both["black_player"], both["white_player"])))
    return both.loc[both["black_player"].isin(lcc) & both["white_player"].isin(lcc)].copy()


def select_spec_games(master: pd.DataFrame, spec: str) -> pd.DataFrame:
    """Select annual LCC games for a given specification across 2010-2021."""
    clean = master.loc[master["clean_game"] == 1]
    if spec in ("main_k5", "prior_sigma_05", "prior_sigma_15", "student_t_df5"):
        return clean.loc[clean["in_bt_main_5"] == 1].copy()
    if spec == "thresh_k3":
        return clean.loc[clean["in_bt_3"] == 1].copy()
    if spec == "thresh_k10":
        return clean.loc[clean["in_bt_10"] == 1].copy()

    if spec == "no_intl_events":
        pool = clean.loc[clean["international"] == 0]
        min_g = 5
    elif spec in ("nation_cn", "nation_kr", "nation_jp"):
        nat = spec.split("_", 1)[1]
        pool = clean.loc[(clean["black_nation"] == nat) & (clean["white_nation"] == nat)]
        min_g = 5
    elif spec == "continuous_series":
        pre_s = set(clean.loc[clean["year"].between(2010, 2015), "event_category"].unique())
        post_s = set(clean.loc[clean["year"].between(2019, 2021), "event_category"].unique())
        yr_cnt = clean.groupby("event_category")["year"].nunique()
        keep_series = (pre_s & post_s) & set(yr_cnt[yr_cnt >= 8].index)
        pool = clean.loc[clean["event_category"].isin(keep_series)]
        min_g = 5
    elif spec == "league_only":
        pool = clean.loc[clean["league"] == 1]
        min_g = 5
    else:
        raise ValueError(f"Unknown spec: {spec}")

    parts = []
    for y in YEARS:
        sub_y = pool.loc[pool["year"] == y]
        lcc_y = filter_lcc_games(sub_y, min_g)
        if spec == "league_only":
            n_p = len(set(lcc_y["black_player"]).union(lcc_y["white_player"]))
            if n_p < 30:
                lcc_y = filter_lcc_games(sub_y, 3)
        parts.append(lcc_y)
    return pd.concat(parts, ignore_index=True)


def spec_model_params(spec: str) -> tuple[float, str]:
    """Return (sigma_prior_scale, skill_dist) for a specification."""
    if spec == "prior_sigma_05":
        return 0.5, "normal"
    if spec == "prior_sigma_15":
        return 1.5, "normal"
    if spec == "student_t_df5":
        return 1.0, "student_t"
    return 1.0, "normal"


def compute_main_k5_auxiliaries(
    spec_games: pd.DataFrame,
    roster_path: Path,
    cohort_path: Path,
) -> dict:
    """Precompute common_pre_post set, cohort2013 set, and 2015 age/exp target strata weights."""
    pre_players = set(
        pd.concat(
            [
                spec_games.loc[spec_games["year"].between(2010, 2015), "black_player"],
                spec_games.loc[spec_games["year"].between(2010, 2015), "white_player"],
            ]
        ).unique()
    )
    post_players = set(
        pd.concat(
            [
                spec_games.loc[spec_games["year"].between(2019, 2021), "black_player"],
                spec_games.loc[spec_games["year"].between(2019, 2021), "white_player"],
            ]
        ).unique()
    )
    common_pre_post = pre_players & post_players
    cohort_df = pd.read_csv(cohort_path)
    cohort_2013 = set(cohort_df["page_player"].tolist())
    roster = pd.read_csv(roster_path).set_index("page_player")

    def player_strata_for_year(y: int) -> pd.Series:
        sub = spec_games.loc[spec_games["year"] == y]
        sides = pd.concat(
            [
                sub[["black_player", "black_age"]].rename(columns={"black_player": "page_player", "black_age": "age"}),
                sub[["white_player", "white_age"]].rename(columns={"white_player": "page_player", "white_age": "age"}),
            ],
            ignore_index=True,
        )
        p_age = sides.groupby("page_player")["age"].mean()
        first_yr = roster["first_page_year"].reindex(p_age.index)
        age_bin = np.where(p_age.isna(), "age_miss", np.where(p_age < 25.0, "age_lt25", "age_ge25"))
        exp_bin = np.where(first_yr <= (y - 2), "est", "rec")
        return pd.Series([f"{a}_{e}" for a, e in zip(age_bin, exp_bin)], index=p_age.index)

    strata_2015 = player_strata_for_year(2015)
    target_shares = strata_2015.value_counts(normalize=True).to_dict()
    return {
        "common_pre_post": common_pre_post,
        "cohort_2013": cohort_2013,
        "target_shares_2015": target_shares,
        "player_strata_fn": player_strata_for_year,
    }


def build_year_arrays(df_year: pd.DataFrame, preferred_c_star: str) -> dict:
    """Encode players and rule-komi cells for one year."""
    players = sorted(set(df_year["black_player"]).union(df_year["white_player"]))
    p_to_idx = {p: i for i, p in enumerate(players)}
    cell_counts = df_year["rule_komi"].value_counts()
    cells = sorted(cell_counts.index.tolist())
    c_to_idx = {c: i for i, c in enumerate(cells)}
    c_star_label = preferred_c_star if preferred_c_star in c_to_idx else str(cell_counts.index[0])
    c_star_idx = c_to_idx[c_star_label]
    c_star_share = float(cell_counts[c_star_label] / len(df_year))

    return {
        "players": players,
        "p_to_idx": p_to_idx,
        "n_players": len(players),
        "cells": cells,
        "c_to_idx": c_to_idx,
        "n_cells": len(cells),
        "c_star_label": c_star_label,
        "c_star_idx": c_star_idx,
        "c_star_share": c_star_share,
        "black_idx": df_year["black_player"].map(p_to_idx).to_numpy(dtype=np.int32),
        "white_idx": df_year["white_player"].map(p_to_idx).to_numpy(dtype=np.int32),
        "cell_idx": df_year["rule_komi"].map(c_to_idx).to_numpy(dtype=np.int32),
        "y_obs": df_year["black_won"].to_numpy(dtype=np.int32),
        "n_games": len(df_year),
    }


def _import_mcmc_stack():
    """Lazy-import JAX and NumPyro inside worker subprocesses only."""
    try:
        import jax
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist
        from numpyro.diagnostics import summary as np_summary
        from numpyro.infer import MCMC, NUTS
    except ImportError as exc:
        raise ImportError(
            "Phase 2A requires jax and numpyro. Install in Colab via: pip install -q numpyro"
        ) from exc
    return jax, jnp, numpyro, dist, np_summary, MCMC, NUTS


def fit_bt_posterior(
    arr: dict,
    sigma_prior_scale: float,
    skill_dist: str,
    chains: int,
    warmup: int,
    samples: int,
    rng_seed: int,
) -> dict:
    """Fit hierarchical BT model in NumPyro and return flat posterior draws and diagnostics."""
    jax, jnp, numpyro, dist, np_summary, MCMC, NUTS = _import_mcmc_stack()

    def model(black_idx, white_idx, cell_idx, n_players, n_cells, y):
        if skill_dist == "student_t":
            z = numpyro.sample("z", dist.StudentT(5.0, 0.0, 1.0).expand([n_players]))
        else:
            z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([n_players]))
        sigma = numpyro.sample("sigma", dist.HalfNormal(sigma_prior_scale))
        theta_raw = sigma * z
        theta = numpyro.deterministic("theta", theta_raw - jnp.mean(theta_raw))
        b = numpyro.sample("b", dist.Normal(0.0, 0.5).expand([n_cells]))
        logits = theta[black_idx] - theta[white_idx] + b[cell_idx]
        numpyro.sample("y", dist.Bernoulli(logits=logits), obs=y)

    kernel = NUTS(model, target_accept_prob=0.85)
    mcmc = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    mcmc.run(
        jax.random.PRNGKey(rng_seed),
        black_idx=jnp.asarray(arr["black_idx"]),
        white_idx=jnp.asarray(arr["white_idx"]),
        cell_idx=jnp.asarray(arr["cell_idx"]),
        n_players=arr["n_players"],
        n_cells=arr["n_cells"],
        y=jnp.asarray(arr["y_obs"]),
    )

    by_chain = mcmc.get_samples(group_by_chain=True)
    diag = np_summary({k: by_chain[k] for k in ("sigma", "b", "theta")}, group_by_chain=True)
    max_rhat = max(float(np.nanmax(diag[k]["r_hat"])) for k in ("sigma", "b", "theta"))
    min_ess = min(float(np.nanmin(diag[k]["n_eff"])) for k in ("sigma", "b", "theta"))
    extra = mcmc.get_extra_fields(group_by_chain=False)
    divergences = int(np.sum(extra["diverging"])) if "diverging" in extra else 0

    flat = mcmc.get_samples(group_by_chain=False)
    return {
        "theta_draws": flat["theta"],
        "b_draws": flat["b"],
        "sigma_draws": np.asarray(flat["sigma"]),
        "max_rhat": max_rhat,
        "min_ess": min_ess,
        "divergences": divergences,
    }


def run_spec_year_worker(args: argparse.Namespace) -> int:
    """Fit one (spec, year) inside an isolated process and persist summary + draws."""
    jax, jnp, _, _, _, _, _ = _import_mcmc_stack()
    spec = args.spec
    y = args.year
    t0 = time.time()

    master = pd.read_csv(args.master, low_memory=False)
    spec_games = select_spec_games(master, spec)
    preferred_c_star = (
        CANONICAL_C_STAR
        if (spec_games["rule_komi"] == CANONICAL_C_STAR).any()
        else str(spec_games["rule_komi"].value_counts().index[0])
    )
    df_y = spec_games.loc[spec_games["year"] == y].copy()
    arr = build_year_arrays(df_y, preferred_c_star)

    sigma_scale, skill_dist = spec_model_params(spec)
    rng_seed = args.seed + ALL_SPECS.index(spec) * 100 + (y - 2010)
    post = fit_bt_posterior(arr, sigma_scale, skill_dist, args.chains, args.warmup, args.samples, rng_seed)

    @jax.jit
    def summarize_subset(theta_sub: jnp.ndarray, b_cstar: jnp.ndarray, weights: jnp.ndarray):
        n_sub = theta_sub.shape[1]
        tri_i, tri_j = jnp.triu_indices(n_sub, k=1)
        pair_w = weights[tri_i] * weights[tri_j]
        pair_w = pair_w / jnp.sum(pair_w)

        def one_draw(carry, inp):
            th, bc = inp
            diff = th[tri_i] - th[tri_j]
            p_avg = 0.5 * (jax.nn.sigmoid(diff + bc) + jax.nn.sigmoid(diff - bc))
            d_w = 100.0 * jnp.sqrt(jnp.sum(pair_w * (p_avg - 0.5) ** 2))
            d_nb = 100.0 * jnp.sqrt(jnp.mean((jax.nn.sigmoid(diff) - 0.5) ** 2))
            qs = jnp.quantile(th, jnp.array([0.1, 0.5, 0.9]))
            return carry, (d_w, d_nb, qs[2] - qs[1], qs[1] - qs[0])

        _, out = jax.lax.scan(one_draw, None, (theta_sub, b_cstar))
        return out

    theta_draws = post["theta_draws"]
    b_cstar_draws = post["b_draws"][:, arr["c_star_idx"]]
    uniform_w = jnp.ones(arr["n_players"], dtype=jnp.float32) / arr["n_players"]
    d_draws, d_nb_draws, u_draws, l_draws = summarize_subset(theta_draws, b_cstar_draws, uniform_w)

    d_np = np.asarray(d_draws)
    d_nb_np = np.asarray(d_nb_draws)
    u_np = np.asarray(u_draws)
    l_np = np.asarray(l_draws)
    sigma_np = post["sigma_draws"]
    b_cstar_np = np.asarray(b_cstar_draws)

    row = {
        "spec": spec,
        "year": y,
        "n_players": arr["n_players"],
        "n_games": arr["n_games"],
        "c_star_label": arr["c_star_label"],
        "c_star_share": arr["c_star_share"],
        "d_med": float(np.median(d_np)),
        "d_lo95": float(np.quantile(d_np, 0.025)),
        "d_hi95": float(np.quantile(d_np, 0.975)),
        "d_nobias_med": float(np.median(d_nb_np)),
        "d_nobias_lo95": float(np.quantile(d_nb_np, 0.025)),
        "d_nobias_hi95": float(np.quantile(d_nb_np, 0.975)),
        "sigma_med": float(np.median(sigma_np)),
        "sigma_lo95": float(np.quantile(sigma_np, 0.025)),
        "sigma_hi95": float(np.quantile(sigma_np, 0.975)),
        "b_cstar_med": float(np.median(b_cstar_np)),
        "b_cstar_lo95": float(np.quantile(b_cstar_np, 0.025)),
        "b_cstar_hi95": float(np.quantile(b_cstar_np, 0.975)),
        "p90_p50_med": float(np.median(u_np)),
        "p50_p10_med": float(np.median(l_np)),
        "max_rhat": post["max_rhat"],
        "min_ess": post["min_ess"],
        "divergences": post["divergences"],
        "n_common_pre_post": np.nan,
        "d_common_pre_post_med": np.nan,
        "d_common_pre_post_lo95": np.nan,
        "d_common_pre_post_hi95": np.nan,
        "n_cohort2013": np.nan,
        "d_cohort2013_med": np.nan,
        "d_cohort2013_lo95": np.nan,
        "d_cohort2013_hi95": np.nan,
        "d_std_age_exp_med": np.nan,
        "d_std_age_exp_lo95": np.nan,
        "d_std_age_exp_hi95": np.nan,
    }

    npz_payload = {
        "d": d_np,
        "d_nobias": d_nb_np,
        "sigma": sigma_np,
        "p90_p50": u_np,
        "p50_p10": l_np,
    }

    if spec == "main_k5":
        aux = compute_main_k5_auxiliaries(spec_games, args.roster, args.cohort)
        p_idx = arr["p_to_idx"]

        common_idx = sorted(p_idx[p] for p in arr["players"] if p in aux["common_pre_post"])
        w_comm = jnp.ones(len(common_idx), dtype=jnp.float32) / len(common_idx)
        d_comm, _, _, _ = summarize_subset(theta_draws[:, jnp.asarray(common_idx)], b_cstar_draws, w_comm)
        d_comm_np = np.asarray(d_comm)

        cohort_idx = sorted(p_idx[p] for p in arr["players"] if p in aux["cohort_2013"])
        w_coh = jnp.ones(len(cohort_idx), dtype=jnp.float32) / len(cohort_idx)
        d_coh, _, _, _ = summarize_subset(theta_draws[:, jnp.asarray(cohort_idx)], b_cstar_draws, w_coh)
        d_coh_np = np.asarray(d_coh)

        strata_y = aux["player_strata_fn"](y)
        counts_y = strata_y.value_counts().to_dict()
        target_2015 = aux["target_shares_2015"]
        n_tot = len(strata_y)
        raw_w = np.array(
            [
                (target_2015.get(strata_y[p], 0.0) / (counts_y[strata_y[p]] / n_tot))
                for p in arr["players"]
            ],
            dtype=np.float32,
        )
        if np.sum(raw_w) <= 0:
            raw_w = np.ones(arr["n_players"], dtype=np.float32)
        raw_w = raw_w / np.sum(raw_w)
        d_std, _, _, _ = summarize_subset(theta_draws, b_cstar_draws, jnp.asarray(raw_w))
        d_std_np = np.asarray(d_std)

        row.update(
            {
                "n_common_pre_post": int(len(common_idx)),
                "d_common_pre_post_med": float(np.median(d_comm_np)),
                "d_common_pre_post_lo95": float(np.quantile(d_comm_np, 0.025)),
                "d_common_pre_post_hi95": float(np.quantile(d_comm_np, 0.975)),
                "n_cohort2013": int(len(cohort_idx)),
                "d_cohort2013_med": float(np.median(d_coh_np)),
                "d_cohort2013_lo95": float(np.quantile(d_coh_np, 0.025)),
                "d_cohort2013_hi95": float(np.quantile(d_coh_np, 0.975)),
                "d_std_age_exp_med": float(np.median(d_std_np)),
                "d_std_age_exp_lo95": float(np.quantile(d_std_np, 0.025)),
                "d_std_age_exp_hi95": float(np.quantile(d_std_np, 0.975)),
            }
        )
        npz_payload["d_common_pre_post"] = d_comm_np
        npz_payload["d_cohort2013"] = d_coh_np
        npz_payload["d_std_age_exp"] = d_std_np

    args.draws_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.draws_dir / f"{spec}_{y}.npz", **npz_payload)
    pd.DataFrame([row]).to_csv(
        args.tables_dir / f".tmp_est_{spec}_{y}.csv", index=False, encoding="utf-8-sig", float_format="%.6f"
    )
    print(
        f"  [{spec} y={y}] N={arr['n_players']} G={arr['n_games']} "
        f"D={row['d_med']:.2f} [{row['d_lo95']:.2f}, {row['d_hi95']:.2f}] "
        f"rhat={row['max_rhat']:.3f} ess={row['min_ess']:.0f} div={row['divergences']} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    jax.clear_caches()
    gc.collect()
    return 0


def run_holdout_worker(args: argparse.Namespace) -> int:
    """Run 80/20 chronological holdout calibration on main_k5 for one year."""
    from scipy.optimize import minimize

    jax, _, _, _, _, _, _ = _import_mcmc_stack()
    y = args.year
    t0 = time.time()

    master = pd.read_csv(args.master, low_memory=False)
    df_y = (
        master.loc[(master["year"] == y) & (master["clean_game"] == 1) & (master["in_bt_main_5"] == 1)]
        .sort_values(["date", "gameid"])
        .reset_index(drop=True)
    )
    split_idx = int(0.80 * len(df_y))
    train_raw = df_y.iloc[:split_idx].copy()
    test_raw = df_y.iloc[split_idx:].copy()

    train_lcc = filter_lcc_games(train_raw, min_games=1)
    arr = build_year_arrays(train_lcc, CANONICAL_C_STAR)
    post = fit_bt_posterior(
        arr, 1.0, "normal", args.chains, args.warmup, args.samples, args.seed + 5000 + (y - 2010)
    )

    p_set = set(arr["players"])
    c_set = set(arr["cells"])
    test_eval = test_raw.loc[
        test_raw["black_player"].isin(p_set)
        & test_raw["white_player"].isin(p_set)
        & test_raw["rule_komi"].isin(c_set)
    ].copy()

    b_idx = test_eval["black_player"].map(arr["p_to_idx"]).to_numpy(dtype=np.int32)
    w_idx = test_eval["white_player"].map(arr["p_to_idx"]).to_numpy(dtype=np.int32)
    c_idx = test_eval["rule_komi"].map(arr["c_to_idx"]).to_numpy(dtype=np.int32)
    y_test = test_eval["black_won"].to_numpy(dtype=np.float64)

    theta_np = np.asarray(post["theta_draws"], dtype=np.float64)
    b_np = np.asarray(post["b_draws"], dtype=np.float64)
    logits = theta_np[:, b_idx] - theta_np[:, w_idx] + b_np[:, c_idx]
    p_pred = np.mean(1.0 / (1.0 + np.exp(-logits)), axis=0)
    p_clip = np.clip(p_pred, 1e-6, 1.0 - 1e-6)
    p_base = float(np.mean(arr["y_obs"]))

    brier_bt = float(np.mean((y_test - p_clip) ** 2))
    brier_base = float(np.mean((y_test - p_base) ** 2))
    logloss_bt = float(-np.mean(y_test * np.log(p_clip) + (1.0 - y_test) * np.log(1.0 - p_clip)))
    logloss_base = float(-np.mean(y_test * np.log(p_base) + (1.0 - y_test) * np.log(1.0 - p_base)))
    acc_bt = float(np.mean((p_clip >= 0.5) == (y_test == 1)))

    # Logistic recalibration: logit(P(y=1)) = alpha + beta * logit(p_pred)
    lp = np.log(p_clip / (1.0 - p_clip))

    def neg_ll(params):
        a, slope = params
        z = a + slope * lp
        return float(np.sum(np.logaddexp(0.0, z) - y_test * z))

    res = minimize(neg_ll, x0=np.array([0.0, 1.0]), method="BFGS")
    calib_int, calib_slope = float(res.x[0]), float(res.x[1])

    row = {
        "year": y,
        "train_games": int(len(train_lcc)),
        "holdout_games": int(len(test_eval)),
        "obs_black_winrate": float(np.mean(y_test)),
        "pred_black_winrate": float(np.mean(p_pred)),
        "brier_bt": brier_bt,
        "brier_baseline": brier_base,
        "logloss_bt": logloss_bt,
        "logloss_baseline": logloss_base,
        "accuracy_bt": acc_bt,
        "calib_intercept": calib_int,
        "calib_slope": calib_slope,
        "max_rhat": post["max_rhat"],
        "divergences": post["divergences"],
    }
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        args.tables_dir / f".tmp_holdout_{y}.csv", index=False, encoding="utf-8-sig", float_format="%.6f"
    )
    print(
        f"  [holdout y={y}] train={len(train_lcc)} test={len(test_eval)} "
        f"brier={brier_bt:.4f} (base {brier_base:.4f}) acc={acc_bt:.3f} slope={calib_slope:.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    jax.clear_caches()
    gc.collect()
    return 0


def build_contrasts_table(specs: list[str], draws_dir: Path, tables_dir: Path) -> pd.DataFrame:
    """Compute period means, Delta_D, 2019-only, trend extrapolation deviation, and placebo from .npz draws."""
    pre_years = list(range(2010, 2016))
    diff_years = [2016, 2017, 2018]
    post_years = [2019, 2020, 2021]

    # Extrapolation weights for OLS on t=2010..2015 evaluated at t=2019..2021 (mean t_post - t_pre_bar = 7.5)
    t_pre = np.array(pre_years, dtype=np.float64)
    t_c = t_pre - t_pre.mean()
    extrap_w = 1.0 / len(pre_years) + 7.5 * t_c / np.sum(t_c**2)

    rows = []
    for spec in specs:
        loaded = {y: np.load(draws_dir / f"{spec}_{y}.npz") for y in YEARS}
        metrics = list(loaded[2010].files)
        for metric in metrics:
            mat = {y: loaded[y][metric].astype(np.float64) for y in YEARS}
            pre_mean = np.mean([mat[y] for y in pre_years], axis=0)
            diff_mean = np.mean([mat[y] for y in diff_years], axis=0)
            post_mean = np.mean([mat[y] for y in post_years], axis=0)

            delta = post_mean - pre_mean
            delta_2019 = mat[2019] - pre_mean
            extrap_pred = sum(w * mat[y] for w, y in zip(extrap_w, pre_years))
            trend_dev = post_mean - extrap_pred
            placebo = np.mean([mat[y] for y in (2013, 2014, 2015)], axis=0) - np.mean(
                [mat[y] for y in (2010, 2011, 2012)], axis=0
            )

            rows.append(
                {
                    "spec": spec,
                    "metric": metric,
                    "pre_2010_2015_med": float(np.median(pre_mean)),
                    "diff_2016_2018_med": float(np.median(diff_mean)),
                    "post_2019_2021_med": float(np.median(post_mean)),
                    "delta_post_minus_pre_med": float(np.median(delta)),
                    "delta_lo95": float(np.quantile(delta, 0.025)),
                    "delta_hi95": float(np.quantile(delta, 0.975)),
                    "prob_delta_lt_0": float(np.mean(delta < 0)),
                    "delta_2019_only_med": float(np.median(delta_2019)),
                    "delta_2019_lo95": float(np.quantile(delta_2019, 0.025)),
                    "delta_2019_hi95": float(np.quantile(delta_2019, 0.975)),
                    "trend_extrap_dev_med": float(np.median(trend_dev)),
                    "trend_extrap_dev_lo95": float(np.quantile(trend_dev, 0.025)),
                    "trend_extrap_dev_hi95": float(np.quantile(trend_dev, 0.975)),
                    "placebo_2013_2015_vs_2010_2012_med": float(np.median(placebo)),
                    "placebo_lo95": float(np.quantile(placebo, 0.025)),
                    "placebo_hi95": float(np.quantile(placebo, 0.975)),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(tables_dir / "page_annual_bt_contrasts.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    return df


def atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    tmp = target.with_name(target.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig", float_format="%.6f")
    tmp.replace(target)


def sync_checkpoint(tables_dir: Path, draws_dir: Path, ckpt_dir: Path | None, spec_year_npz: Path | None = None) -> None:
    if ckpt_dir is None:
        return
    t_dst = ckpt_dir / "tables"
    d_dst = ckpt_dir / "draws"
    t_dst.mkdir(parents=True, exist_ok=True)
    d_dst.mkdir(parents=True, exist_ok=True)
    for name in ("page_annual_bt_estimates.csv", "page_annual_bt_holdout.csv", "page_annual_bt_contrasts.csv"):
        src = tables_dir / name
        if src.exists():
            shutil.copy2(src, t_dst / name)
    if spec_year_npz is not None and spec_year_npz.exists():
        shutil.copy2(spec_year_npz, d_dst / spec_year_npz.name)


def run_coordinator(args: argparse.Namespace) -> int:
    """Dispatch each (spec, year) and holdout year in isolated worker processes with Drive checkpointing."""
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.draws_dir.mkdir(parents=True, exist_ok=True)
    est_path = args.tables_dir / "page_annual_bt_estimates.csv"
    hold_path = args.tables_dir / "page_annual_bt_holdout.csv"

    if args.checkpoint_dir is not None and args.checkpoint_dir.exists():
        for name in ("page_annual_bt_estimates.csv", "page_annual_bt_holdout.csv"):
            src = args.checkpoint_dir / "tables" / name
            dst = args.tables_dir / name
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
                print(f"Restored checkpoint: {src}", flush=True)
        d_src = args.checkpoint_dir / "draws"
        if d_src.exists():
            for npz in d_src.glob("*.npz"):
                dst_npz = args.draws_dir / npz.name
                if not dst_npz.exists():
                    shutil.copy2(npz, dst_npz)

    est_df = pd.read_csv(est_path) if est_path.exists() else pd.DataFrame()
    hold_df = pd.read_csv(hold_path) if hold_path.exists() else pd.DataFrame()
    specs = args.specs if args.specs else ALL_SPECS

    t0 = time.time()
    for spec in specs:
        for y in YEARS:
            npz_path = args.draws_dir / f"{spec}_{y}.npz"
            already_est = (
                not est_df.empty
                and len(est_df.loc[(est_df["spec"] == spec) & (est_df["year"] == y)]) == 1
                and npz_path.exists()
            )
            if already_est:
                print(f"[SKIP {spec} y={y}] checkpoint complete", flush=True)
                continue

            cmd = [
                sys.executable, "-u", "-B", str(Path(__file__).resolve()),
                "--worker", "--spec", spec, "--year", str(y),
                "--master", str(args.master), "--roster", str(args.roster), "--cohort", str(args.cohort),
                "--tables-dir", str(args.tables_dir), "--draws-dir", str(args.draws_dir),
                "--chains", str(args.chains), "--warmup", str(args.warmup), "--samples", str(args.samples),
                "--seed", str(args.seed),
            ]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Worker failed for {spec} y={y} (exit_code={proc.returncode})")

            tmp_est = args.tables_dir / f".tmp_est_{spec}_{y}.csv"
            new_row = pd.read_csv(tmp_est)
            if not est_df.empty:
                est_df = est_df.loc[~((est_df["spec"] == spec) & (est_df["year"] == y))]
            est_df = pd.concat([est_df, new_row], ignore_index=True)
            atomic_write_csv(est_df, est_path)
            tmp_est.unlink(missing_ok=True)
            sync_checkpoint(args.tables_dir, args.draws_dir, args.checkpoint_dir, npz_path)

    if not args.skip_holdout:
        for y in YEARS:
            already_hold = not hold_df.empty and len(hold_df.loc[hold_df["year"] == y]) == 1
            if already_hold:
                print(f"[SKIP holdout y={y}] checkpoint complete", flush=True)
                continue
            cmd = [
                sys.executable, "-u", "-B", str(Path(__file__).resolve()),
                "--holdout-worker", "--year", str(y),
                "--master", str(args.master), "--tables-dir", str(args.tables_dir),
                "--chains", str(args.chains), "--warmup", str(args.warmup), "--samples", str(args.samples),
                "--seed", str(args.seed),
            ]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Holdout worker failed for y={y} (exit_code={proc.returncode})")

            tmp_h = args.tables_dir / f".tmp_holdout_{y}.csv"
            new_h = pd.read_csv(tmp_h)
            if not hold_df.empty:
                hold_df = hold_df.loc[hold_df["year"] != y]
            hold_df = pd.concat([hold_df, new_h], ignore_index=True)
            atomic_write_csv(hold_df, hold_path)
            tmp_h.unlink(missing_ok=True)
            sync_checkpoint(args.tables_dir, args.draws_dir, args.checkpoint_dir)

    contrasts = build_contrasts_table(specs, args.draws_dir, args.tables_dir)
    sync_checkpoint(args.tables_dir, args.draws_dir, args.checkpoint_dir)
    print(f"\nPASS Phase 2A complete in {time.time() - t0:.1f}s. Contrasts summary (metric == 'd'):")
    print(
        contrasts.loc[contrasts["metric"].isin(["d", "d_common_pre_post", "d_cohort2013", "d_std_age_exp"])][
            ["spec", "metric", "pre_2010_2015_med", "post_2019_2021_med", "delta_post_minus_pre_med", "delta_lo95", "delta_hi95", "prob_delta_lt_0"]
        ].to_string(index=False),
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=ROOT / "data/processed/go_pro/page_game_master_2010_2021.csv")
    parser.add_argument("--roster", type=Path, default=ROOT / "data/interim/go_pro/page_player_roster_2010_2021.csv")
    parser.add_argument("--cohort", type=Path, default=ROOT / "data/interim/go_pro/page_active_cohort_2013.csv")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "tables")
    parser.add_argument("--draws-dir", type=Path, default=ROOT / "temp/phase2_bt_draws")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--specs", nargs="*", choices=ALL_SPECS, default=None)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--skip-holdout", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--holdout-worker", action="store_true")
    parser.add_argument("--spec", type=str, choices=ALL_SPECS, default="main_k5")
    parser.add_argument("--year", type=int, default=2010)
    args = parser.parse_args()

    if args.worker:
        return run_spec_year_worker(args)
    if args.holdout_worker:
        return run_holdout_worker(args)
    return run_coordinator(args)


if __name__ == "__main__":
    raise SystemExit(main())
