"""Phase 1B: Prior predictive check and real-schedule Hierarchical Bradley-Terry simulations.

Uses subprocess-per-replication isolation so JAX/LLVM compilation memory is fully
reclaimed by the OS after each replication, with automatic checkpoint/resume.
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
C_STAR_LABEL = "rule0_komi6.5"
TRUE_B_MAP = {
    "rule0_komi6.5": 0.14,
    "rule1_komi7.5": 0.10,
    "rule1_komi8.0": 0.04,
}
DEFAULT_TRUE_B = 0.10
ALL_SCENARIOS = [
    "fixed_individual_skill",
    "constant_gap_18",
    "narrowing_3pp",
    "widening_3pp",
    "misspec_skewed",
    "misspec_form_and_noise",
    "league_only_fixed_skill",
]
SCENARIO_INDEX = {name: idx for idx, name in enumerate(ALL_SCENARIOS)}


def largest_connected_component(players: set[str], edges: list[tuple[str, str]]) -> set[str]:
    """Return vertex set of the largest connected component."""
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


def prepare_year_schedule(df_year: pd.DataFrame) -> dict:
    """Index players and rule-komi cells for a single year's LCC schedule."""
    players = sorted(set(df_year["black_player"]).union(df_year["white_player"]))
    p_to_idx = {p: i for i, p in enumerate(players)}
    cells = sorted(df_year["rule_komi"].unique())
    c_to_idx = {c: i for i, c in enumerate(cells)}
    c_star_idx = c_to_idx.get(C_STAR_LABEL, 0)

    black_idx = df_year["black_player"].map(p_to_idx).to_numpy(dtype=np.int32)
    white_idx = df_year["white_player"].map(p_to_idx).to_numpy(dtype=np.int32)
    cell_idx = df_year["rule_komi"].map(c_to_idx).to_numpy(dtype=np.int32)
    true_b = np.array([TRUE_B_MAP.get(c, DEFAULT_TRUE_B) for c in cells], dtype=np.float64)

    return {
        "players": players,
        "p_to_idx": p_to_idx,
        "n_players": len(players),
        "cells": cells,
        "n_cells": len(cells),
        "c_star_idx": c_star_idx,
        "black_idx": black_idx,
        "white_idx": white_idx,
        "cell_idx": cell_idx,
        "true_b": true_b,
        "n_games": len(df_year),
        "quarters": df_year["quarter"].to_numpy(),
        "world_or_champ": ((df_year["world_toptier"] == 1) | (df_year["championship"] == 1)).to_numpy(),
        "friendly": (df_year["friendly"] == 1).to_numpy(),
    }


def compute_exact_dt(theta: np.ndarray, b_cstar: float) -> float:
    """Compute exact pairwise win-rate RMS distance D_t (0..50 pp) in NumPy."""
    n = len(theta)
    i_idx, j_idx = np.triu_indices(n, k=1)
    diff = theta[i_idx] - theta[j_idx]
    p_avg = 0.5 * (
        1.0 / (1.0 + np.exp(-(diff + b_cstar)))
        + 1.0 / (1.0 + np.exp(-(diff - b_cstar)))
    )
    return float(100.0 * np.sqrt(np.mean((p_avg - 0.5) ** 2)))


def scale_theta_to_target_dt(theta_raw: np.ndarray, b_cstar: float, target_dt: float) -> np.ndarray:
    """Rescale zero-mean skill vector so exact D_t equals target_dt."""
    centered = theta_raw - np.mean(theta_raw)
    lo, hi = 0.0, 5.0
    while compute_exact_dt(hi * centered, b_cstar) < target_dt:
        hi *= 2.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if compute_exact_dt(mid * centered, b_cstar) < target_dt:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * centered


def build_league_schedules(master: pd.DataFrame) -> dict[int, dict]:
    """Construct league-only LCC schedules (min_games=5 if >=30 LCC players else 3)."""
    league_scheds: dict[int, dict] = {}
    for y in YEARS:
        sub = master.loc[(master["year"] == y) & (master["clean_game"] == 1) & (master["league"] == 1)]
        counts = pd.concat([sub["black_player"], sub["white_player"]]).value_counts()
        min_g = 5
        active = set(counts[counts >= min_g].index)
        both = sub.loc[sub["black_player"].isin(active) & sub["white_player"].isin(active)]
        lcc = largest_connected_component(active, list(zip(both["black_player"], both["white_player"])))
        if len(lcc) < 30:
            min_g = 3
            active = set(counts[counts >= min_g].index)
            both = sub.loc[sub["black_player"].isin(active) & sub["white_player"].isin(active)]
            lcc = largest_connected_component(active, list(zip(both["black_player"], both["white_player"])))
        lcc_games = both.loc[both["black_player"].isin(lcc) & both["white_player"].isin(lcc)]
        s = prepare_year_schedule(lcc_games)
        s["min_games_used"] = min_g
        league_scheds[y] = s
    return league_scheds


def target_dt_for_scenario(scenario: str, year: int) -> float | None:
    """Return exact target D_t for controlled-gap scenarios."""
    if scenario == "constant_gap_18":
        return 18.0
    if scenario == "narrowing_3pp":
        if year <= 2015:
            return 18.0
        if year >= 2019:
            return 15.0
        return 18.0 - 0.75 * (year - 2015)
    if scenario == "widening_3pp":
        if year <= 2015:
            return 18.0
        if year >= 2019:
            return 21.0
        return 18.0 + 0.75 * (year - 2015)
    return None


def run_prior_predictive(sched_2015: dict, tables_dir: Path, seed: int) -> pd.DataFrame:
    """Run prior predictive checks on the 2015 LCC schedule across sigma prior scales."""
    rng = np.random.default_rng(seed)
    n_draws = 500
    n_players = sched_2015["n_players"]
    b_idx = sched_2015["black_idx"]
    w_idx = sched_2015["white_idx"]
    c_idx = sched_2015["cell_idx"]
    c_star = sched_2015["c_star_idx"]
    tri_i, tri_j = np.triu_indices(n_players, k=1)

    rows = []
    for scale in (0.5, 1.0, 1.5):
        d_vals = np.empty(n_draws)
        ext_shares = np.empty(n_draws)
        med_spreads = np.empty(n_draws)
        for s in range(n_draws):
            sigma = abs(rng.normal(0.0, scale))
            theta = sigma * rng.normal(0.0, 1.0, size=n_players)
            theta -= theta.mean()
            b = rng.normal(0.0, 0.5, size=sched_2015["n_cells"])
            logits = theta[b_idx] - theta[w_idx] + b[c_idx]
            p_g = 1.0 / (1.0 + np.exp(-logits))
            ext_shares[s] = np.mean((p_g < 0.05) | (p_g > 0.95))
            med_spreads[s] = np.median(np.abs(p_g - 0.5)) * 100.0
            diff = theta[tri_i] - theta[tri_j]
            p_avg = 0.5 * (
                1.0 / (1.0 + np.exp(-(diff + b[c_star])))
                + 1.0 / (1.0 + np.exp(-(diff - b[c_star])))
            )
            d_vals[s] = 100.0 * np.sqrt(np.mean((p_avg - 0.5) ** 2))
        rows.append(
            {
                "sigma_prior_scale": scale,
                "n_draws": n_draws,
                "dt_p10": float(np.quantile(d_vals, 0.10)),
                "dt_p50": float(np.quantile(d_vals, 0.50)),
                "dt_p90": float(np.quantile(d_vals, 0.90)),
                "median_abs_p_minus_50_pp": float(np.median(med_spreads)),
                "mean_extreme_prob_share": float(np.mean(ext_shares)),
                "p90_extreme_prob_share": float(np.quantile(ext_shares, 0.90)),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(tables_dir / "page_bt_prior_predictive.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    print("PASS prior predictive checks saved to page_bt_prior_predictive.csv", flush=True)
    return df


def run_worker(args: argparse.Namespace) -> int:
    """Execute one (scenario, rep) across its years inside an isolated JAX/NumPyro process."""
    try:
        import jax
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist
        from numpyro.diagnostics import summary as np_summary
        from numpyro.infer import MCMC, NUTS
    except ImportError as exc:
        raise ImportError(
            "Batch 1B requires jax and numpyro. Install in Colab via: pip install -q numpyro"
        ) from exc

    def bt_model(
        black_idx: jnp.ndarray,
        white_idx: jnp.ndarray,
        cell_idx: jnp.ndarray,
        n_players: int,
        n_cells: int,
        sigma_prior_scale: float,
        y: jnp.ndarray | None = None,
    ) -> None:
        z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([n_players]))
        sigma = numpyro.sample("sigma", dist.HalfNormal(sigma_prior_scale))
        theta_raw = sigma * z
        theta = numpyro.deterministic("theta", theta_raw - jnp.mean(theta_raw))
        b = numpyro.sample("b", dist.Normal(0.0, 0.5).expand([n_cells]))
        logits = theta[black_idx] - theta[white_idx] + b[cell_idx]
        numpyro.sample("y", dist.Bernoulli(logits=logits), obs=y)

    @jax.jit
    def postprocess_draws(
        theta_draws: jnp.ndarray,
        b_cstar_draws: jnp.ndarray,
        tri_i: jnp.ndarray,
        tri_j: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        def single_draw(carry: None, inputs: tuple[jnp.ndarray, jnp.ndarray]):
            theta, b_c = inputs
            diff = theta[tri_i] - theta[tri_j]
            p_avg = 0.5 * (jax.nn.sigmoid(diff + b_c) + jax.nn.sigmoid(diff - b_c))
            d_val = 100.0 * jnp.sqrt(jnp.mean((p_avg - 0.5) ** 2))
            p_nobias = jax.nn.sigmoid(diff)
            d_nobias = 100.0 * jnp.sqrt(jnp.mean((p_nobias - 0.5) ** 2))
            qs = jnp.quantile(theta, jnp.array([0.1, 0.5, 0.9]))
            return carry, (d_val, d_nobias, qs[2] - qs[1], qs[1] - qs[0])

        _, outputs = jax.lax.scan(single_draw, None, (theta_draws, b_cstar_draws))
        return outputs

    def fit_year_bt(sched: dict, y_obs: np.ndarray, rng_key: jax.Array) -> dict:
        kernel = NUTS(bt_model, target_accept_prob=0.85)
        mcmc = MCMC(
            kernel,
            num_warmup=args.warmup,
            num_samples=args.samples,
            num_chains=args.chains,
            chain_method="vectorized",
            progress_bar=False,
        )
        mcmc.run(
            rng_key,
            black_idx=jnp.asarray(sched["black_idx"]),
            white_idx=jnp.asarray(sched["white_idx"]),
            cell_idx=jnp.asarray(sched["cell_idx"]),
            n_players=sched["n_players"],
            n_cells=sched["n_cells"],
            sigma_prior_scale=1.0,
            y=jnp.asarray(y_obs),
        )

        by_chain = mcmc.get_samples(group_by_chain=True)
        diag = np_summary({k: by_chain[k] for k in ("sigma", "b", "theta")}, group_by_chain=True)
        max_rhat = max(float(np.nanmax(diag[k]["r_hat"])) for k in ("sigma", "b", "theta"))
        min_ess = min(float(np.nanmin(diag[k]["n_eff"])) for k in ("sigma", "b", "theta"))
        extra = mcmc.get_extra_fields(group_by_chain=False)
        divergences = int(np.sum(extra["diverging"])) if "diverging" in extra else 0

        flat = mcmc.get_samples(group_by_chain=False)
        tri_i, tri_j = jnp.triu_indices(sched["n_players"], k=1)
        d_draws, d_nb_draws, _, _ = postprocess_draws(
            flat["theta"], flat["b"][:, sched["c_star_idx"]], tri_i, tri_j
        )
        d_np = np.asarray(d_draws)
        d_nb_np = np.asarray(d_nb_draws)
        sigma_np = np.asarray(flat["sigma"])
        return {
            "d_draws": d_np,
            "d_med": float(np.median(d_np)),
            "d_lo": float(np.quantile(d_np, 0.025)),
            "d_hi": float(np.quantile(d_np, 0.975)),
            "d_nobias_med": float(np.median(d_nb_np)),
            "sigma_med": float(np.median(sigma_np)),
            "max_rhat": max_rhat,
            "min_ess": min_ess,
            "divergences": divergences,
        }

    scen = args.scenario
    rep = args.rep
    master = pd.read_csv(args.master)
    main_scheds = {
        y: prepare_year_schedule(master.loc[(master["year"] == y) & (master["in_bt_main_5"] == 1)])
        for y in YEARS
    }
    sched_map = build_league_schedules(master) if scen == "league_only_fixed_skill" else main_scheds

    all_players = sorted({p for y in YEARS for p in main_scheds[y]["players"]})
    p_global = {p: i for i, p in enumerate(all_players)}
    n_global = len(all_players)

    all_quarters = sorted(master["quarter"].unique())
    q_to_idx = {q: i for i, q in enumerate(all_quarters)}
    n_quarters = len(all_quarters)

    years_to_run = [2014, 2020] if args.smoke_test else YEARS
    rep_seed = args.seed + SCENARIO_INDEX[scen] * 1000 + rep
    rng = np.random.default_rng(rep_seed)
    jax_key = jax.random.PRNGKey(rep_seed)

    print(f"Worker start [{scen} rep {rep}/{args.reps}] devices={jax.devices()}", flush=True)

    if scen == "misspec_skewed":
        raw_ln = np.exp(rng.normal(0.0, 0.55, size=n_global))
        theta_global = 0.70 * (raw_ln - raw_ln.mean()) / raw_ln.std()
    else:
        theta_global = rng.normal(0.0, 0.70, size=n_global)

    form_grid = np.zeros((n_global, n_quarters))
    if scen == "misspec_form_and_noise":
        phi, stat_sd = 0.60, 0.25
        innov_sd = stat_sd * np.sqrt(1.0 - phi**2)
        form_grid[:, 0] = rng.normal(0.0, stat_sd, size=n_global)
        for q_i in range(1, n_quarters):
            form_grid[:, q_i] = phi * form_grid[:, q_i - 1] + rng.normal(0.0, innov_sd, size=n_global)

    detail_rows: list[dict] = []
    rep_years: dict[int, dict] = {}
    for y in years_to_run:
        t_year = time.time()
        sched = sched_map[y]
        g_idx = np.array([p_global[p] for p in sched["players"]], dtype=np.int32)
        theta_y = theta_global[g_idx].copy()
        theta_y -= theta_y.mean()

        b_cstar_true = float(sched["true_b"][sched["c_star_idx"]])
        t_dt = target_dt_for_scenario(scen, y)
        if t_dt is not None:
            theta_y = scale_theta_to_target_dt(theta_y, b_cstar_true, t_dt)
        true_dt = compute_exact_dt(theta_y, b_cstar_true)

        b_idx = sched["black_idx"]
        w_idx = sched["white_idx"]
        c_idx = sched["cell_idx"]
        if scen == "misspec_form_and_noise":
            q_arr = np.array([q_to_idx[q] for q in sched["quarters"]], dtype=np.int32)
            b_skill = theta_y[b_idx] + form_grid[g_idx[b_idx], q_arr]
            w_skill = theta_y[w_idx] + form_grid[g_idx[w_idx], q_arr]
            scale_g = np.where(sched["world_or_champ"], 1.0, np.where(sched["friendly"], 0.75, 0.90))
            logits = scale_g * (b_skill - w_skill + sched["true_b"][c_idx])
        else:
            logits = theta_y[b_idx] - theta_y[w_idx] + sched["true_b"][c_idx]

        y_sim = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(np.int32)
        jax_key, subkey = jax.random.split(jax_key)
        fit = fit_year_bt(sched=sched, y_obs=y_sim, rng_key=subkey)

        covered = int(fit["d_lo"] <= true_dt <= fit["d_hi"])
        bias = fit["d_med"] - true_dt
        detail_rows.append(
            {
                "scenario": scen,
                "rep": rep,
                "year": y,
                "n_players": sched["n_players"],
                "n_games": sched["n_games"],
                "true_dt": true_dt,
                "est_dt_med": fit["d_med"],
                "est_dt_lo95": fit["d_lo"],
                "est_dt_hi95": fit["d_hi"],
                "bias": bias,
                "sq_error": bias**2,
                "covered_95": covered,
                "est_dt_nobias_med": fit["d_nobias_med"],
                "est_sigma_med": fit["sigma_med"],
                "max_rhat": fit["max_rhat"],
                "min_ess": fit["min_ess"],
                "divergences": fit["divergences"],
            }
        )
        rep_years[y] = {"true_dt": true_dt, **fit}
        print(
            f"  [{scen} rep {rep}/{args.reps} y={y}] true={true_dt:.2f} "
            f"est={fit['d_med']:.2f} rhat={fit['max_rhat']:.3f} "
            f"div={fit['divergences']} ({time.time() - t_year:.1f}s)",
            flush=True,
        )
        jax.clear_caches()
        gc.collect()

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    tmp_detail = args.tables_dir / f".tmp_{scen}_rep{rep}_detail.csv"
    pd.DataFrame(detail_rows).to_csv(tmp_detail, index=False, encoding="utf-8-sig", float_format="%.6f")

    if not args.smoke_test:
        true_delta = float(
            np.mean([rep_years[y]["true_dt"] for y in (2019, 2020, 2021)])
            - np.mean([rep_years[y]["true_dt"] for y in range(2010, 2016)])
        )
        delta_draws = (
            np.mean([rep_years[y]["d_draws"] for y in (2019, 2020, 2021)], axis=0)
            - np.mean([rep_years[y]["d_draws"] for y in range(2010, 2016)], axis=0)
        )
        est_delta = float(np.median(delta_draws))
        delta_lo = float(np.quantile(delta_draws, 0.025))
        delta_hi = float(np.quantile(delta_draws, 0.975))
        summary_row = {
            "scenario": scen,
            "rep": rep,
            "true_delta_d": true_delta,
            "est_delta_d_med": est_delta,
            "est_delta_d_lo95": delta_lo,
            "est_delta_d_hi95": delta_hi,
            "delta_error": est_delta - true_delta,
            "delta_covered_95": int(delta_lo <= true_delta <= delta_hi),
            "mean_annual_bias": float(np.mean([rep_years[y]["d_med"] - rep_years[y]["true_dt"] for y in YEARS])),
            "annual_rmse": float(np.sqrt(np.mean([(rep_years[y]["d_med"] - rep_years[y]["true_dt"]) ** 2 for y in YEARS]))),
            "annual_coverage_95": float(np.mean([int(rep_years[y]["d_lo"] <= rep_years[y]["true_dt"] <= rep_years[y]["d_hi"]) for y in YEARS])),
            "max_rhat_across_years": float(max(rep_years[y]["max_rhat"] for y in YEARS)),
            "total_divergences": int(sum(rep_years[y]["divergences"] for y in YEARS)),
        }
        tmp_summary = args.tables_dir / f".tmp_{scen}_rep{rep}_summary.csv"
        pd.DataFrame([summary_row]).to_csv(tmp_summary, index=False, encoding="utf-8-sig", float_format="%.6f")
    return 0


def sync_to_checkpoint(tables_dir: Path, checkpoint_dir: Path | None, filenames: list[str]) -> None:
    """Copy completed CSV outputs to checkpoint_dir when configured."""
    if checkpoint_dir is None:
        return
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        src = tables_dir / name
        if src.exists():
            shutil.copy2(src, checkpoint_dir / name)


def atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    """Write DataFrame cleanly via temporary file replace."""
    tmp = target.with_name(target.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig", float_format="%.6f")
    tmp.replace(target)


def run_coordinator(args: argparse.Namespace) -> int:
    """Coordinate replications in isolated child processes with resume and Drive checkpointing."""
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.tables_dir / "page_bt_sim_annual_detail.csv"
    summary_path = args.tables_dir / "page_bt_sim_summary.csv"
    prior_path = args.tables_dir / "page_bt_prior_predictive.csv"
    sync_files = [
        "page_bt_prior_predictive.csv",
        "page_bt_sim_annual_detail.csv",
        "page_bt_sim_summary.csv",
    ]

    # Restore existing checkpoint files if present
    if args.checkpoint_dir is not None and args.checkpoint_dir.exists():
        for name in sync_files:
            ckpt = args.checkpoint_dir / name
            dst = args.tables_dir / name
            if ckpt.exists() and not dst.exists():
                shutil.copy2(ckpt, dst)
                print(f"Restored checkpoint: {ckpt} -> {dst}", flush=True)

    master = pd.read_csv(args.master)
    if not prior_path.exists():
        sched_2015 = prepare_year_schedule(master.loc[(master["year"] == 2015) & (master["in_bt_main_5"] == 1)])
        run_prior_predictive(sched_2015, args.tables_dir, args.seed)
        sync_to_checkpoint(args.tables_dir, args.checkpoint_dir, ["page_bt_prior_predictive.csv"])
    else:
        print("Reusing existing page_bt_prior_predictive.csv", flush=True)

    detail_df = pd.read_csv(detail_path) if detail_path.exists() else pd.DataFrame()
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    if args.smoke_test:
        years_to_run = [2014, 2020]
        scenarios = ["fixed_individual_skill", "narrowing_3pp"]
        reps = 1
        warmup, samples = 100, 100
    else:
        years_to_run = YEARS
        scenarios = ALL_SCENARIOS
        reps = args.reps
        warmup, samples = args.warmup, args.samples

    t_start = time.time()
    for scen in scenarios:
        for rep in range(1, reps + 1):
            done_detail = (
                not detail_df.empty
                and len(detail_df.loc[(detail_df["scenario"] == scen) & (detail_df["rep"] == rep)]) == len(years_to_run)
            )
            done_summary = args.smoke_test or (
                not summary_df.empty
                and len(summary_df.loc[(summary_df["scenario"] == scen) & (summary_df["rep"] == rep)]) == 1
            )
            if done_detail and done_summary:
                print(f"[SKIP {scen} rep {rep}/{reps}] already completed in checkpoint", flush=True)
                continue

            cmd = [
                sys.executable, "-u", "-B", str(Path(__file__).resolve()),
                "--worker",
                "--scenario", scen,
                "--rep", str(rep),
                "--reps", str(reps),
                "--master", str(args.master),
                "--tables-dir", str(args.tables_dir),
                "--chains", str(args.chains),
                "--warmup", str(warmup),
                "--samples", str(samples),
                "--seed", str(args.seed),
            ]
            if args.smoke_test:
                cmd.append("--smoke-test")
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Worker failed for {scen} rep {rep} with exit_code={proc.returncode}")

            tmp_detail = args.tables_dir / f".tmp_{scen}_rep{rep}_detail.csv"
            new_detail = pd.read_csv(tmp_detail)
            if not detail_df.empty:
                detail_df = detail_df.loc[~((detail_df["scenario"] == scen) & (detail_df["rep"] == rep))]
            detail_df = pd.concat([detail_df, new_detail], ignore_index=True)
            atomic_write_csv(detail_df, detail_path)
            tmp_detail.unlink(missing_ok=True)

            if not args.smoke_test:
                tmp_summary = args.tables_dir / f".tmp_{scen}_rep{rep}_summary.csv"
                new_summary = pd.read_csv(tmp_summary)
                if not summary_df.empty:
                    summary_df = summary_df.loc[~((summary_df["scenario"] == scen) & (summary_df["rep"] == rep))]
                summary_df = pd.concat([summary_df, new_summary], ignore_index=True)
                atomic_write_csv(summary_df, summary_path)
                tmp_summary.unlink(missing_ok=True)

            sync_to_checkpoint(args.tables_dir, args.checkpoint_dir, sync_files)
            print(f"[{scen} rep {rep}/{reps}] saved & checkpointed (elapsed={time.time() - t_start:.1f}s)", flush=True)

    if not summary_df.empty:
        agg = summary_df.groupby("scenario", sort=False).agg(
            mean_true_delta=("true_delta_d", "mean"),
            mean_est_delta=("est_delta_d_med", "mean"),
            mean_delta_error=("delta_error", "mean"),
            delta_cov95=("delta_covered_95", "mean"),
            annual_rmse=("annual_rmse", "mean"),
            annual_cov95=("annual_coverage_95", "mean"),
            worst_rhat=("max_rhat_across_years", "max"),
            divergences=("total_divergences", "sum"),
        )
        print("\nScenario summary:\n", agg.to_string(), flush=True)

    print("PASS Phase 1B simulation complete", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=ROOT / "data/processed/go_pro/page_game_master_2010_2021.csv")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "tables")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional persistent Drive directory for resume")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--smoke-test", action="store_true", help="Run minimal fast check across 2 years")
    parser.add_argument("--worker", action="store_true", help="Internal flag: run single (scenario, rep) worker")
    parser.add_argument("--scenario", type=str, choices=ALL_SCENARIOS, default=None)
    parser.add_argument("--rep", type=int, default=1)
    args = parser.parse_args()

    if args.worker:
        if args.scenario is None:
            parser.error("--worker requires --scenario")
        return run_worker(args)
    return run_coordinator(args)


if __name__ == "__main__":
    raise SystemExit(main())
