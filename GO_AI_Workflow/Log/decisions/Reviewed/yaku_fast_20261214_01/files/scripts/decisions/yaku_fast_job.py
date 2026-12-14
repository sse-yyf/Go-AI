"""Audit the V2.2 predictor and run annual Tenhou shards with the same engine."""
import argparse
from contextlib import closing
import csv
import gc
import gzip
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
import uuid
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
if "YAKU_BUNDLE" in os.environ:
    sys.path.insert(0, str(Path(os.environ["YAKU_BUNDLE"]).resolve() / "colab"))

from yaku_fast_engine import Engine
import yaku_fast_run as pipeline
from yaku_fast_run import api, digest, encoder, np, original, pa, pq, torch, PROBS

PILOT = original.HERE / "inputs/pilot.db"
PILOT_SHA = "de5a9ab787e82d21059de3b170d8164289d1e57e7108c377f1dc0932d3119f90"
with (original.HERE / "annual_coverage.csv").open(encoding="utf-8-sig") as file:
    COVERAGE = list(csv.DictReader(file))
GAMES = sum(int(r["games"]) for r in COVERAGE)
ROUNDS = sum(int(float(r["rounds"])) for r in COVERAGE)
if (GAMES, ROUNDS) != (2465346, 26326450):
    raise ValueError("Unexpected coverage table")


def rates(rows, games, rounds, seconds):
    hours = ROUNDS * seconds / rounds / 3600
    return dict(seconds=seconds, games=games, rows=rows, rounds=rounds,
                rows_per_second=rows / seconds, games_per_second=games / seconds,
                rounds_per_second=rounds / seconds, required_rounds_per_second=ROUNDS / 86400,
                projected_hours_by_round=hours, projected_hours_by_game=GAMES * seconds / games / 3600,
                ideal_parallel_workers_24h=math.ceil(hours / 24))


def audit_visibility(game):
    """Truncate the first round at each XML event and permute concealed opponent hands."""
    key, blob = game
    tree = ET.fromstring(gzip.decompress(blob))
    start, stop = [i for i, node in enumerate(tree) if node.tag == "INIT"][:2]
    del tree[stop:]

    def replay():
        return encoder.encode([(key, gzip.compress(ET.tostring(tree, encoding="utf-8")))])

    full = replay()

    def compare_seat(prefix, seat):
        a = np.flatnonzero(np.asarray(full["fields"][3]) == seat)
        b = np.flatnonzero(np.asarray(prefix["fields"][3]) == seat)
        if not len(b) or len(b) > len(a):
            raise ValueError("Invalid snapshot count after truncation")
        for field in ("snap_round", "snap_seats_cat", "snap_scores", "snap_tiles", "lengths"):
            np.testing.assert_array_equal(full[field][a[:len(b)]], prefix[field][b])
        i, j = full["offsets"][a[0]], prefix["offsets"][b[0]]
        length = prefix["lengths"][b[-1]]
        np.testing.assert_array_equal(full["events"][i:i+length], prefix["events"][j:j+length])
        for left, right in zip(full["fields"], prefix["fields"]):
            if any(left[m] != right[n] for m, n in zip(a, b)):
                raise ValueError("Future event changed earlier metadata")

    for end in range(stop, start, -1):
        del tree[end:]
        prefix = replay()
        for seat in range(4):
            compare_seat(prefix, seat)
    init = tree[start].attrib
    for seat in range(4):
        a, b = [f"hai{(seat+j) % 4}" for j in (1, 2)]
        init[a], init[b] = init[b], init[a]
        compare_seat(replay(), seat)
        init[a], init[b] = init[b], init[a]
    return dict(truncation_checks=4*(stop-start), hidden_hand_swaps=4)


def audit_encoder(games):
    """Compare every compact field and event offset, including each seat's last prefix."""
    t = perf_counter()
    packed = encoder.encode(games)
    seconds = perf_counter() - t
    row = offset = 0
    for (_, blob), expected in zip(games, packed["nrounds"]):
        rounds = list(original.rounds(blob))
        if len(rounds) != expected:
            raise ValueError("Unexpected number of rounds")
        for _, events in rounds:
            for seat in range(4):
                ref = api.encode_kyoku_viewpoint(events, seat, np.zeros(44, dtype=np.uint8))
                sl = slice(row, row + ref.num_snapshots)
                for key in ("snap_round", "snap_seats_cat", "snap_scores", "snap_tiles"):
                    np.testing.assert_array_equal(packed[key][sl], getattr(ref, key), err_msg=key)
                np.testing.assert_array_equal(packed["lengths"][sl], ref.snap_event_len)
                np.testing.assert_array_equal(packed["offsets"][sl], offset)
                np.testing.assert_array_equal(packed["events"][offset:offset+len(ref.events)], ref.events)
                row += ref.num_snapshots
                offset += len(ref.events)
    if row != len(packed["lengths"]) or offset != len(packed["events"]):
        raise ValueError("Unexpected trailing events")
    return dict(rows=row, events=offset, exact=True, single_process_seconds=seconds,
                **audit_visibility(games[0]))


def compare(reference, candidate, precision):
    if not reference.schema.equals(candidate.schema) or len(candidate) != 37400:
        raise ValueError("Pilot schema or row count changed")
    for key in reference.column_names[:-44]:
        if not reference[key].equals(candidate[key]):
            raise ValueError(f"Different pilot metadata or order in {key}")
    errors = np.column_stack([np.abs(reference[c].to_numpy() - candidate[c].to_numpy()) for c in PROBS])
    limit = pipeline.TOLERANCE[precision]
    mean_limit = 0.00002 if precision == "fp16" else 0.000001
    result = dict(probabilities=int(errors.size), metadata_columns_equal=11,
                  max_abs=float(errors.max()), mean_abs=float(errors.mean(dtype=np.float64)),
                  p999_abs=float(np.quantile(errors, 0.999)), above_1e_4=int((errors >= 1e-4).sum()),
                  max_limit=limit, mean_limit=mean_limit)
    if not (result["max_abs"] < limit and result["mean_abs"] < mean_limit):
        raise ValueError(f"Pilot error exceeds the {precision} checks {result}")
    print("All pilot probability differences", result, flush=True)
    return result


def repeat_pilot(engine, db, records, root, args, pool):
    """Time the real pipeline on repeated pilot inputs. Discard these local test parts."""
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        plans = []
        for j in range(args.stress_parts):
            items = [records[(j*original.BLOCK+i) % len(records)] for i in range(original.BLOCK)]
            plans.append((Path(tmp) / f"repeat_{j}.parquet", items, dict(repeated_pilot=True)))
        start = perf_counter()
        done = pipeline._compute(engine, db, plans, True, args.workers, args.chunk_games, pool)
        elapsed = perf_counter() - start
        sums = {k: sum(r[k] for r in done) for k in pipeline.COUNTS}
        result = rates(sums["rows"], sums["games"], sums["rounds"], elapsed)
        result.update(unique_games=68, repeated_inputs=True, local_storage=True, bytes=sums["bytes"])
        print("Stress test on repeated pilot games only, local SSD", result, flush=True)
        return result


def audit(engine, args, pool, reference, work, trial):
    precision = engine.precision
    print(f"Auditing {precision}, 68 pilot games. Fused RMSNorm = {engine.model.norm.fused}", flush=True)
    with closing(sqlite3.connect(PILOT.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        records = original.inventory(db, True)
        if reference is None:
            print("Running the unmodified V2.2 predictor for all pilot rows", flush=True)
            start = perf_counter()
            base = original.run_part(db, records, engine.reference, work / "reference.parquet", True)
            elapsed = perf_counter() - start
            reference = pq.read_table(work / "reference.parquet")
            baseline = rates(base["rows"], base["games"], base["rounds"], elapsed)
            print("Original pilot, local SSD", baseline, flush=True)
            games = db.execute("SELECT id,log FROM logs ORDER BY id").fetchall()
            controls = audit_encoder(games)
            print("Exact encoder checks", controls, flush=True)
        else:
            baseline = controls = None
        fast = pipeline.run(engine, PILOT, trial, workers=args.workers, chunk_games=args.chunk_games, pool=pool)
        folder = Path(fast["output_dir"])
        result = compare(reference, pq.read_table(folder / "part_0000000.parquet"), precision)
        check = pipeline.run(engine, PILOT, trial, workers=args.workers, chunk_games=args.chunk_games,
                             verify_only=True)
        if not check["complete"] or check["new_parts"] or check["previous_parts"] != 1:
            raise ValueError("Pilot restart check failed")
        metrics = dict(precision=precision, fused_rmsnorm=engine.model.norm.fused,
                       errors=result, verified_restart=True, cold_pilot_seconds=fast["new_seconds"],
                       pilot_sha256=digest(folder / "part_0000000.parquet"))
        if args.stress_parts:
            metrics["warm_repeated_pilot"] = repeat_pilot(engine, db, records, work, args, pool)
        return metrics, reference, baseline, controls


def cache_year(year, raw, cache):
    from verify_raw_manifest import file_sha256
    if sys.version_info < (3, 11):
        file_sha256 = digest
    expected = json.loads((HERE / "tenhou_sha256.json").read_text(encoding="utf-8"))[str(year)]
    name = f"{year}.db"
    source, target = raw / name, cache / name
    size = expected["size_bytes"]
    if target.exists() and target.stat().st_size == size and file_sha256(target) == expected["sha256"]:
        return target
    if source.stat().st_size != size or shutil.disk_usage(cache).free < size + 2_000_000_000:
        raise ValueError(f"Check source file or local disk space for {name}")
    print("Caching and checking SHA-256", name, flush=True)
    partial = target.with_suffix(".db.partial")
    shutil.copyfile(source, partial)
    if file_sha256(partial) != expected["sha256"]:
        raise ValueError(f"Source SHA-256 mismatch for {year}")
    partial.replace(target)
    return target


def annual(engine, args, pool, work):
    reports = []
    for year in args.years:
        t = perf_counter()
        source = cache_year(year, args.raw, work)
        copy_seconds = perf_counter() - t
        verify = args.mode == "verify"
        result = pipeline.run(engine, source, args.out, limit_blocks=args.blocks, workers=args.workers,
                              chunk_games=args.chunk_games, shards=args.shards, shard=args.shard,
                              verify_only=verify, pool=pool)
        result.update(year=year, source_cache_seconds=copy_seconds)
        if result["new_rounds"]:
            speed = rates(result["new_rows"], result["new_games"], result["new_rounds"], result["new_seconds"])
            result["rate"] = speed
            print("New parts including verified Drive writes", speed, flush=True)
        reports.append(result)
        if verify and not result["complete"]:
            raise ValueError(f"Incomplete verification for {year}")
        # Keep the one-year copy only within this job's private temporary directory.
        source.unlink()
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mode", choices=["pilot", "annual", "verify"], default="pilot")
    parser.add_argument("--precision", choices=["fp16", "fp32", "both"], default="fp16")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunk-games", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stress-parts", type=int, default=1)
    parser.add_argument("--blocks", type=int, default=3, help="New blocks per year, 0 for all")
    parser.add_argument("--years", type=int, nargs="+", default=[2025])
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--no-graphs", action="store_true")
    args = parser.parse_args()
    if args.mode != "pilot" and (args.raw is None or args.precision == "both"):
        parser.error("Choose one precision and a raw directory for annual data")
    if args.mode == "verify" and (args.shards != 1 or args.shard != 0):
        parser.error("Use a single verifier after all shards finish")
    if (args.stress_parts < 0 or args.workers < 0 or not 1 <= args.chunk_games <= 64
            or not 0 <= args.shard < args.shards or args.blocks < 0
            or any(y not in range(2009, 2026) for y in args.years)):
        parser.error("Check stress parts, workers and chunk size")
    if digest(PILOT) != PILOT_SHA:
        raise ValueError("Wrong pilot checksum")
    torch.set_num_threads(1)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    info = dict(platform=platform.platform(), python=sys.version.split()[0], torch=str(torch.__version__),
                out_root=str(args.out), release_coverage_sha256=digest(original.HERE / "annual_coverage.csv"),
                pyarrow=pa.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                mode=args.mode, batch_size=args.batch_size, chunk_games=args.chunk_games,
                workers=args.workers, graphs=not args.no_graphs, target_rounds=ROUNDS, target_games=GAMES,
                pilot_sha256=PILOT_SHA, weights_sha256=digest(api.DEFAULT_WEIGHTS), tests={})
    print(info, flush=True)
    reference = None
    trial = args.out / "trials" / uuid.uuid4().hex
    start = perf_counter()
    with tempfile.TemporaryDirectory() as tmp, pipeline.encoder_pool(args.workers) as pool:
        work = Path(tmp)
        for precision in (["fp16", "fp32"] if args.precision == "both" else [args.precision]):
            factory = SimpleNamespace if args.mode == "verify" else Engine
            engine = factory(precision=precision, batch_size=args.batch_size, graphs=not args.no_graphs)
            if args.mode != "verify":
                result, reference, base, controls = audit(engine, args, pool, reference, work, trial)
                info["tests"][precision] = result
                if base is not None:
                    info.update(original_pilot=base, encoder=controls)
            if args.mode != "pilot":
                info["annual"] = annual(engine, args, pool, work)
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    info["job_wall_seconds"] = perf_counter() - start
    staging = args.report.with_suffix(".json.tmp")
    staging.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(args.report)
    print("Verified report", args.report, flush=True)


if __name__ == "__main__":
    main()
