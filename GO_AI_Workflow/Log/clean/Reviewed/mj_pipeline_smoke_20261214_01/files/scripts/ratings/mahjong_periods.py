"""Stage 2A. Annual/quarterly split estimates, rank-model checks, simulations and week bootstrap."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
import numpy as np
from scripts.ratings import mj_strength as ms
from scripts.workflow import mj_runtime as rt

SIM = ("fixed_player", "fixed_distribution", "narrowing")
KINDS = ("split", "pl", *SIM, "bootstrap")


def encode(ids):
    names, codes = np.unique(ids.ravel(), return_inverse=True)
    return codes.reshape(-1, 4), names.tolist()


def calendar(data):
    # Both platforms emit ISO local calendar strings. League years use season start.
    days = np.asarray([str(s)[:10] for s in data["start_time"][:, 0]], dtype="datetime64[D]")
    if np.isnat(days).any():
        raise ValueError("Invalid date")
    q = days.astype("datetime64[M]").astype(int) % 12 // 3 + 1
    return days, q


def journal(path, signature):
    if not path.exists():
        return []
    value = json.loads(path.read_text(encoding="utf-8"))
    checksum = value.pop("sha256")
    if rt.digest(value) != checksum or value["signature"] != signature:
        raise ValueError(f"Stale or corrupt checkpoint: {path}")
    return value["rows"]


def run_reps(model, kind, n, factor, folder, inputs, args):
    path = folder/f"{kind}.json"
    key = rt.digest([inputs, kind, n])
    rows = journal(path, key)
    if len(rows) > n or any(r["rep"] != i or r["kind"] != kind for i, r in enumerate(rows)):
        raise ValueError(f"Invalid replication sequence: {path}")
    while len(rows) < n:
        stop = min(n, len(rows) + args.batch)
        new = model.batch(kind, len(rows), stop, inner_splits=args.inner_splits, narrowing=factor)
        if len(new) != stop-len(rows):
            raise RuntimeError(f"Bad replication count in {kind}")
        rows.extend(new)
        data = {"signature": key, "rows": rows}
        rt.write_json(path, dict(**data, sha256=rt.digest(data)))
        print(folder.name, kind, stop, "/", n, "ok", sum(bool(x["ok"]) for x in rows))
    return rows


def stats(rows):
    kind = rows[0]["kind"]
    good = [r for r in rows if r["ok"] and r["v"] is not None and np.isfinite(r["v"])]
    result = dict(kind=kind, reps=len(rows), successes=len(good), failure_share=1-len(good)/len(rows))
    if not good:
        return result
    for col in ["v", "n_common", "games_a", "games_b", "opponent_jaccard", "out_of_bounds",
                "spearman", "true_v", "target_v", "n_success"]:
        vals = [r[col] for r in good if r.get(col) is not None and np.isfinite(r[col])]
        if vals:
            result["mean_"+col] = float(np.mean(vals))
    v = np.array([r["v"] for r in good])
    if len(v) > 1:
        result["replicate_sd"] = float(v.std(ddof=1))
        if kind == "bootstrap":
            result["week_p025"], result["week_p975"] = map(float, np.quantile(v, [.025, .975]))
    if kind in SIM:
        errors = [r["v"]-r["true_v"] for r in good if r.get("true_v") is not None]
        if errors:
            result.update(bias=float(np.mean(errors)), rmse=float(np.sqrt(np.mean(np.square(errors)))))
    return result


def estimate(args, name, year, quarter, data, days, mask, code, upstream):
    label = str(year)+(f"Q{quarter}" if quarter else "")
    floor = (args.quarter_min if quarter else args.annual_min) if name=="tenhou" else 1
    lo, hi = rt.WINDOWS[name]
    progress = ((year-lo)*4+quarter-1)/((hi-lo+1)*4-1) if quarter else (year-lo)/(hi-lo)
    factor = 1-args.reduction*progress
    folder = args.run_dir/"data/interim"/rt.SAMPLES[name]/"strength"/f"min_{floor}"/label
    inputs = dict(period=label, platform=name, upstream=rt.digest(upstream), build=code,
                  threshold=floor, factor=factor)
    print("Period", name, label, "threshold", floor)
    done = rt.check(folder, inputs)
    if done:
        return done["stats"]["results"]
    if args.collect_only:
        raise ValueError(f"No completed checkpoint for {folder}")
    players, names = encode(data["player_id"][mask])
    eligible = np.bincount(players.ravel(), minlength=len(names)) >= floor
    if eligible.sum() < 2:
        print("Insufficient active players", label)
        return [dict(platform=name, period=label, threshold=floor, kind="insufficient",
                     n_eligible=int(eligible.sum()), n_games=len(players), successes=0)]
    model = ms.StrengthPeriod(players, data["rank"][mask], days[mask], names, eligible,
                              seed=args.seed, period=name+label)
    plan = {"split": args.splits, "pl": args.pl_splits, **dict.fromkeys(SIM, args.simulations),
            "bootstrap": args.bootstrap}
    results = []
    diagnostics = model.diagnostics(include_pl=args.pl_splits > 0)
    files = []
    for kind, n in plan.items():
        if n:
            info = stats(run_reps(model, kind, n, factor, folder, inputs, args))
            files.append(kind+".json")
            results.append(dict(platform=name, period=label, threshold=floor, narrowing_factor=factor,
                                **diagnostics, **info))
    rt.complete(folder, inputs, files, results=results)
    return results


def main(args):
    opts = dict(splits=args.splits, pl=args.pl_splits, simulations=args.simulations, bootstrap=args.bootstrap,
                inner=args.inner_splits, seed=args.seed, reduction=args.reduction)
    if min(args.pl_splits, args.simulations, args.bootstrap)<0 or not 0 <= args.reduction < 1:
        raise ValueError("Bad simulation/replication settings")
    code = rt.stamp([__file__, ms.__file__], ["numpy", "scipy"], **opts)
    tables = args.run_dir/"tables"
    for name, years in rt.windows(args):
        results, panels = [], []
        for year in years:
            path, upstream = rt.panel(args.run_dir, name, year)
            panels.append(upstream)
            rt.consistent(panels)
            data = rt.read_games(path)
            days, qs = calendar(data)
            periods = [0] if name == "mleague" or args.frequency == "year" else (
                [1,2,3,4] if args.frequency == "quarter" else [0,1,2,3,4])
            for q in periods:
                mask = qs == q if q else np.ones(len(days), bool)
                results += estimate(args, name, year, q, data, days, mask, code, upstream)
            del data
        suffix = f"{name}_{rt.selection(args)}_{args.frequency}_{args.annual_min}_{args.quarter_min}"
        rt.csv_table(tables/f"strength_{suffix}.csv", results)
        if any(not r.get("successes") for r in results):
            print("WARNING: unsupported periods or methods, see successes and failure_share")


if __name__ == "__main__":
    p = rt.parser(__doc__)
    p.add_argument("--frequency", choices=["year","quarter","both"], default="both",
                   help="Tenhou frequency. League always uses seasons.")
    p.add_argument("--annual-min", type=rt.pos, default=100)
    p.add_argument("--quarter-min", type=rt.pos, default=25)
    p.add_argument("--splits", type=rt.pos, default=500)
    p.add_argument("--pl-splits", type=int, default=500)
    p.add_argument("--simulations", type=int, default=100, help="Draws per scenario")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--inner-splits", type=rt.pos, default=10, help="Per simulation or week bootstrap")
    p.add_argument("--reduction", type=float, default=.20, help="Final proportional SD reduction")
    p.add_argument("--batch", type=rt.pos, default=10)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--collect-only", action="store_true")
    rt.launch(main, p.parse_args())
