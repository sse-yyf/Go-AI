"""Stage 2B. Fixed pre-event cohorts, seat-adjusted Logits, retention and week bootstrap."""
from __future__ import annotations

import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr, chi2

from scripts.workflow import mj_runtime as rt
from scripts.ratings import mj_strength as ms
from scripts.ratings import mahjong_periods as per


def periods(name, years):
    if name == "mleague":
        return ["2020"] + [str(y) for y in years if y > 2020], "2020"
    return [f"{y}Q{q}" for y in years for q in range(1,5) if (y, q) >= (2019, 3)], "2021Q2"


def grouping(paths, name, minimum, seed):
    pre, rank = [], []
    for year in [2018, 2019]:
        a = rt.read_games(paths[year])
        _, q = per.calendar(a)
        sel = (q >= 3 if year == 2018 else q <= 2) if name=="tenhou" else np.ones(len(q), bool)
        pre.append(a["player_id"][sel])
        rank.append(a["rank"][sel])
    players, names = per.encode(np.concatenate(pre))
    ranks = np.concatenate(rank)
    n = len(names)
    skill = ms.fit_strength(players, ranks, n)
    counts = np.bincount(players.ravel(), minlength=n)
    ok = np.isfinite(skill) & (counts >= minimum)
    ids = np.flatnonzero(ok)
    if len(ids)<3:
        raise ValueError("Too few identified initial players")
    # Freeze terciles using pre-event games only. Stable order breaks exact ties.
    ids = ids[np.argsort(skill[ids], kind="stable")]
    groups = np.arange(len(ids))*3//len(ids)
    split = np.random.default_rng(seed).permutation(len(players))
    scores = [ms.fit_strength(players[j], ranks[j], n)[ids] for j in np.array_split(split, 2)]
    both = np.isfinite(scores).all(axis=0)
    rho = None
    if sum(both) > 2 and all(np.ptp(s[both]) > 0 for s in scores):
        rho = float(spearmanr(*(s[both] for s in scores)).statistic)
    records = [dict(player_id=names[i], baseline_games=int(counts[i]),
                    baseline_skill=float(skill[i]), group=["weak","middle","strong"][groups[j]],
                    percentile=(j+.5)/len(ids)) for j,i in enumerate(ids)]
    return {names[i]: j for j,i in enumerate(ids)}, groups, records, rho


def comparisons(paths, name, cohort, groups, labels):
    # Form only the pairs with two known baseline players, one calendar year at a time.
    rows, retention = [], []
    for year, path in paths.items():
        if year < (2019 if name == "tenhou" else 2020):
            continue
        data = rt.read_games(path)
        days, q = per.calendar(data)
        players = np.fromiter((cohort.get(x, -1) for x in data["player_id"].ravel()), dtype=np.int32)
        players = players.reshape(-1,4)
        week = (days.astype(np.int64)+3)//7
        for season in ([1,2,3,4] if name == "tenhou" else [0]):
            label = str(year)+(f"Q{season}" if season else "")
            if label not in labels:
                continue
            t = labels.index(label)
            mask = q==season if season else np.ones(len(q), bool)
            p, r = players[mask], data["rank"][mask]
            counts = np.bincount(p[p>=0], minlength=len(groups))
            for g in range(3):
                c = counts[groups == g]
                retention.append(dict(period=label, group=["weak","middle","strong"][g],
                                      cohort=len(c), active=int((c>0).sum()),
                                      share_active=float(np.mean(c>0)), seats=int(c.sum())))
            for a,b in zip(*np.triu_indices(4,1)):
                keep = (p[:,a]>=0) & (p[:,b]>=0) & (r[:,a]!=r[:,b])
                if keep.any():
                    # Orient from the initially weaker player to the stronger.
                    flip = p[keep,a] > p[keep,b]
                    left, right = np.where(flip,b,a), np.where(flip,a,b)
                    k = np.flatnonzero(keep)
                    rows.append(np.column_stack([p[k,left], p[k,right], left, right,
                                                 r[k,left]<r[k,right], np.full(len(k), t),
                                                 week[mask][keep]]).astype(np.int32))
    if not rows:
        raise ValueError("No baseline pairs observed in the follow-up")
    return np.concatenate(rows), retention


def design(data, groups, ref, nt, pair):
    i,j,a,b,y,t,w = data.T
    n = len(groups)
    gi, gj = groups[i], groups[j]
    if pair:
        # Non-switching pairs do not identify a conditional time contrast.
        sel = (gi==0) & (gj==2)
        _, code = np.unique(i.astype(np.int64)*n+j, return_inverse=True)
        wins = np.bincount(code, y)
        switch = (wins>0) & (wins<np.bincount(code))
        data = data[sel & switch[code]]
        if not len(data):
            return None
        i,j,a,b,y,t,w = data.T
        gi, gj = groups[i], groups[j]
        _, key = np.unique(i.astype(np.int64)*n+j, return_inverse=True)
        fe = sparse.csr_matrix((np.ones(len(i)), (np.arange(len(i)), key)))
    else:
        def incidence(x, dim):
            return sparse.csr_matrix((np.ones(len(i)), (np.arange(len(i)), x)), shape=(len(i),dim))
        fe = incidence(i,n)-incidence(j,n)
    # Fourth initial seat and the reference quarter are omitted.
    seat = np.eye(4)[a,:3]-np.eye(4)[b,:3]
    periods_no_ref = np.arange(nt)-(np.arange(nt)>ref)
    blocks = []
    for g in range(1 if pair else 2):
        sign = (gi==g).astype(float)-(gj==g)
        k = np.flatnonzero((t!=ref)&(sign!=0))
        blocks.append(sparse.csr_matrix((sign[k], (k,periods_no_ref[t[k]])), shape=(len(i),nt-1)))
    x = sparse.hstack([fe, sparse.csr_matrix(seat), *blocks],format="csr")
    return x, data, fe.shape[1]


def fit(x, y, weights, ridge):
    # Diagonal preconditioning is important for rare players and repeated pairs.
    scale = np.sqrt(np.maximum(1., x.power(2).T@weights))
    def fun(z):
        beta = z/scale
        v = x@beta
        loss = weights @ np.logaddexp(0., (1.-2*y)*v)+.5*ridge*(beta@beta)
        grad = x.T@(weights*(expit(v)-y))+ridge*beta
        return float(loss), grad/scale
    opt = minimize(fun, np.zeros(len(scale)), jac=True, method="L-BFGS-B",
                   options={"ftol":1e-12, "maxiter":400, "gtol":1e-6, "maxls":60})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ArithmeticError(str(opt.message))
    return opt.x/scale


def week_weights(data, rng):
    # Keep every game and every pair in the same Monday to Sunday block together.
    _, codes = np.unique(data[:,6], return_inverse=True)
    n = int(codes.max()+1)
    return np.bincount(rng.integers(n,size=n), minlength=n)[codes].astype(float)


def estimates(x, data, nf, labels, ref, groups, pair, ridge, weights):
    y = data[:,4].astype(float)
    size = len(labels)
    linked = np.ones(size, dtype=bool)
    if pair:
        # A pair that never switches in a resample supplies no within-pair evidence.
        pair_id = x[:, :nf].indices
        wins = np.bincount(pair_id, y*weights, minlength=nf)
        total = np.bincount(pair_id, weights, minlength=nf)
        weights = weights * ((wins>0) & (wins<total))[pair_id]
        presence = sparse.csr_matrix((weights,(pair_id,data[:,5])),shape=(nf,size))
        graph = presence.T@presence
        graph.eliminate_zeros()
        _, cc = sparse.csgraph.connected_components(graph,directed=False)
        linked = cc==cc[ref]
    beta = fit(x,y,weights,ridge)
    seat = np.r_[beta[nf:nf+3],0.]
    effects = np.zeros((3,size))
    effects[:1 if pair else 2, np.arange(size)!=ref] = beta[nf+3:].reshape(-1,size-1)
    left,right,_,_,_,t,_ = data.T
    gi,gj = groups[left],groups[right]
    lines = []
    for a,b in ([(0,2)] if pair else [(0,2),(1,2),(0,1)]):
        match = (gi==a)&(gj==b)
        base = np.flatnonzero(match & (t==ref))
        # Freeze the reference matches and rotate all twelve ordered seat assignments.
        delta = np.empty(0)
        if len(base):
            delta = np.asarray(x[base,:nf]@beta[:nf])
            delta = (delta[:,None]+(seat[:,None]-seat)[~np.eye(4,dtype=bool)]).ravel()
        num = np.bincount(t[match],weights[match],minlength=size)
        wins = np.bincount(t[match],(weights*y)[match],minlength=size)
        for k, label in enumerate(labels):
            value = float(effects[a,k]-effects[b,k])
            available = bool(num[k] and num[ref] and linked[k])
            lines.append(dict(period=label, contrast={(0,2):"weak_strong",(1,2):"middle_strong",
                              (0,1):"weak_middle"}[a,b], n_direct=int(num[k]),
                              n_reference=int(num[ref]), raw_win=float(wins[k]/num[k]) if num[k] else None,
                              log_odds_change=value if available else None,
                              standardized_win=float(expit(delta+value).mean()) if available else None,
                              change_pp=float(100*(expit(delta+value)-expit(delta)).mean()) if available else None,
                              max_abs_fe=float(np.abs(beta[:nf]).max())))
    return lines

def inference(lines, reps, labels, ref):
    for j,row in enumerate(lines):
        for field in ("log_odds_change","change_pp"):
            values = [rep[j][field] for rep in reps if rep and rep[j][field] is not None]
            row["boot_valid"] = len(values)
            if len(values)>=2 and row[field] is not None:
                row[field+"_se"] = float(np.std(values, ddof=1))
                row[field+"_lo"], row[field+"_hi"] = map(float,np.percentile(values,[2.5,97.5]))
        pre = [k for k,r in enumerate(lines) if r["contrast"]==row["contrast"]
               and labels.index(r["period"]) < ref and r["log_odds_change"] is not None]
        if pre and row["period"] == labels[ref]:
            b = np.array([lines[k]["log_odds_change"] for k in pre])
            bs = np.array([[rep[k]["log_odds_change"] for k in pre] for rep in reps
                           if rep and all(rep[k]["log_odds_change"] is not None for k in pre)])
            if len(bs) > len(pre)+1:
                cov = np.atleast_2d(np.cov(bs.T))
                if np.linalg.matrix_rank(cov)==len(pre):
                    row["pretrend_wald_p"] = float(chi2.sf(b@np.linalg.solve(cov,b),len(pre)))


def logit(args, raw, groups, labels, ref, pair, folder, inputs):
    setup = design(raw, groups, ref, len(labels), pair)
    if setup is None:
        return [dict(model="pair",period=label,contrast="weak_strong",n_direct=0,
                     status="no_switching_pairs") for label in labels]
    x, data, nf = setup
    method = "pair" if pair else "player"
    def calculate(weights):
        return estimates(x, data, nf, labels, ref, groups, pair, args.ridge, weights)
    lines = calculate(np.ones(len(data)))
    path = folder/f"weeks_{method}.json"
    key = rt.digest(inputs)
    reps = per.journal(path,key)
    for k in range(len(reps),args.bootstrap):
        try:
            rng = np.random.default_rng(rt.seed_for(args.seed, "event", k))
            reps.append(calculate(week_weights(data,rng)))
        except ArithmeticError:
            reps.append(None)
        if (k+1)%5==0 or k+1==args.bootstrap:
            payload = dict(signature=key,rows=reps)
            rt.write_json(path,dict(**payload,sha256=rt.digest(payload)))
            print(method, "bootstrap", k+1, "/", args.bootstrap)
    inference(lines, reps, labels, ref)
    for row in lines:
        row.update(model=method, reference=labels[ref], status="ok" if
                   row["log_odds_change"] is not None else "insufficient_support")
    return lines


def platform(args, name, years):
    if years != list(range(2018,max(years)+1)) or max(years)<(2021 if name=="tenhou" else 2020):
        raise ValueError("Provide consecutive panels from 2018 through the reference and follow-up")
    labels, ref = periods(name, years)
    ref = labels.index(ref)
    minimum = args.baseline_min if name=="tenhou" else 1
    paths, upstream, panels = {}, {}, []
    for year in years:
        paths[year], info = rt.panel(args.run_dir,name,year)
        panels.append(info)
        upstream[str(year)] = rt.digest(info)
    rt.consistent(panels)
    folder = args.run_dir/"data/interim"/rt.SAMPLES[name]/"incumbents"/f"to_{years[-1]}_min_{minimum}"
    inputs = rt.stamp([__file__, ms.__file__, per.__file__], ["numpy","scipy"], upstream=upstream,
                      bootstrap=args.bootstrap, seed=args.seed, minimum=minimum, ridge=args.ridge)
    done = rt.check(folder, inputs)
    if done:
        return done["stats"]
    cohort, groups, records, rho = grouping(paths, name, minimum, args.seed)
    print(name, "baseline players", len(cohort), "split Spearman", rho)
    raw, retention = comparisons(paths, name, cohort, groups, labels)
    print(name, "follow-up pairs", len(raw))
    result = []
    for pair in (False,True):
        result.extend(logit(args, raw, groups, labels, ref, pair, folder, inputs))
    rt.csv_table(folder/"cohort.csv",records)
    files = ["cohort.csv"]
    for typ, rows in [("logits", result), ("retention", retention)]:
        rt.csv_table(folder/f"{typ}.csv",rows)
        files.append(f"{typ}.csv")
    files.extend(f.name for f in folder.glob("weeks_*.json"))
    for row in result:
        row.update(platform=name, baseline_players=len(records), baseline_split_spearman=rho)
    return rt.complete(folder,inputs,files,logits=result,retention=retention)["stats"]


def main(args):
    if args.bootstrap<0 or args.ridge<=0:
        raise ValueError("Set nonnegative bootstrap draws and positive ridge")
    for name, years in rt.windows(args):
        years = [y for y in years if y>=2018]
        if not years:
            raise ValueError("Need baseline and follow-up years")
        rows = platform(args,name,years)
        for k in ("logits","retention"):
            rt.csv_table(args.run_dir/"tables"/f"{k}_{name}_to_{years[-1]}_min_{args.baseline_min}.csv",rows[k])


if __name__=="__main__":
    p = rt.parser(__doc__)
    p.add_argument("--baseline-min", type=rt.pos, default=100)
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--ridge", type=float, default=1e-5, help="Weak L2 stabilization of all logit coefficients")
    p.add_argument("--seed", type=int, default=20261214)
    rt.launch(main, p.parse_args())
