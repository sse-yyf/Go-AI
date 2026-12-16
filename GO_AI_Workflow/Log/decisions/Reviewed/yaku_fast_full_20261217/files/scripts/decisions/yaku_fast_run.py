"""Stream V2.2 predictions to verified 500-game parts beside the original Colab runner.

Use the same shard count and a distinct zero-based shard number on each machine.
After parallel runs, verify the entire year with one shard and --verify-only.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing, nullcontext
import csv
import gzip
import hashlib
from itertools import groupby
import json
import multiprocessing
from pathlib import Path
import shutil
import sqlite3
import tempfile
from time import perf_counter
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import run_predictions as original
from run_predictions import BLOCK, PROBS, SCHEMA, WEIGHT_SHA, api, digest, np, pa, pq, torch
import yaku_fast_encoder as encoder

TOLERANCE = {"fp32": 1e-4, "fp16": 0.003}
COUNTS = ("games", "rounds", "rows", "bytes")


def encoder_pool(workers):
    """Optionally reuse this context across years. CUDA stays in the parent."""
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    if workers == 0:
        return nullcontext(None)
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def _original_rejects(blob):
    """Verify whether the unmodified V2.2 encoder also rejects this game."""
    tree = ET.fromstring(gzip.decompress(blob))
    n_rounds = sum(1 for node in tree if node.tag == "INIT")
    dummy = np.zeros(44, dtype=np.uint8)
    try:
        replay = list(original.rounds(blob))
        if not replay:
            return True, n_rounds, "ValueError: No rounds"
        for _, events in replay:
            for seat in range(4):
                api.encode_kyoku_viewpoint(events, seat, dummy)
    except Exception as err:
        return True, n_rounds, f"{type(err).__name__}: {err}"
    return False, n_rounds, ""


def _encode(games, pilot):
    try:
        return encoder.encode(games), [], []
    except (ET.ParseError, ValueError):
        if pilot:
            raise
        # Match the release's exception policy and verify any corrupt replay with the original encoder.
        good, xml_bad, replay_bad = [], [], []
        for log_id, blob in games:
            try:
                ET.fromstring(gzip.decompress(blob))
            except ET.ParseError:
                xml_bad.append(log_id)
                continue
            try:
                encoder.encode([(log_id, blob)])
            except ValueError as fast_err:
                orig_failed, n_rounds, orig_err = _original_rejects(blob)
                if not orig_failed:
                    raise fast_err
                replay_bad.append(dict(log_id=log_id, rounds=n_rounds, error=str(fast_err),
                                       original_error=orig_err))
            else:
                good.append((log_id, blob))
        if not xml_bad and not replay_bad:
            raise
        return encoder.encode(good) if good else None, xml_bad, replay_bad


def _chunks(db, plans, chunk_games, pilot, workers, pool):
    """Queue across part boundaries, bound memory and consume in database order."""
    waiting = deque()
    for _, items, _ in plans:
        for start in range(0, len(items), chunk_games):
            batch = items[start:start + chunk_games]
            games = [(key, db.execute("SELECT log FROM logs WHERE id=?", (key,)).fetchone()[0])
                     for key, _, _ in batch]
            if pool is None:
                yield batch, games, _encode(games, pilot)
                continue
            waiting.append((batch, games, pool.submit(_encode, games, pilot)))
            if len(waiting) >= workers + 2:
                group, blobs, future = waiting.popleft()
                yield group, blobs, future.result()
    while waiting:
        group, blobs, future = waiting.popleft()
        yield group, blobs, future.result()


def _native_error(engine, blob, probabilities):
    _, events = next(original.rounds(blob))
    native = engine.reference.predict_kyoku_seat(events, seat=0, include_dora=True, top_k=0)
    ref = np.asarray([[t["yaku"][k]["prob"] for k in api.LABELS] for t in native["turns"]])
    error = float(np.max(np.abs(probabilities[:len(ref)] - ref)))
    if not np.isfinite(error) or error >= TOLERANCE[engine.precision]:
        raise ValueError(f"{engine.precision} native predictor mismatch {error}")
    return error


def _write_chunk(writer, fields, probabilities):
    if (probabilities.dtype != np.float32 or probabilities.shape != (len(fields[0]), 44)
            or not np.isfinite(probabilities).all()
            or probabilities.min() < 0 or probabilities.max() > 1):
        raise ValueError("Invalid prediction array")
    columns = [pa.array(values, type=field.type) for values, field in zip(fields, SCHEMA)]
    columns.extend(pa.array(values) for values in probabilities.T)
    table = pa.Table.from_arrays(columns, schema=SCHEMA)
    if any(column.null_count for column in table.columns):
        raise ValueError("Null field in output")
    writer.write_table(table)


def _check_file(path, rows):
    with pq.ParquetFile(path) as stored:
        if stored.metadata.num_rows != rows or not stored.schema_arrow.equals(SCHEMA):
            raise ValueError(f"Parquet validation failed for {path}")


def _write_part(engine, local, items, chunks, chunk_games, pilot):
    rows = hands = 0
    skipped, replay_skipped = [], []
    native_error = pending = None
    progress = perf_counter()
    with pq.ParquetWriter(local, SCHEMA, compression="zstd", use_byte_stream_split=PROBS,
                          use_dictionary=["log_id", "player_name", "meld_tiles"]) as writer, \
            ThreadPoolExecutor(max_workers=1) as output:
        for start in range(0, len(items), chunk_games):
            group, games, (encoded, bad_xml, bad_replay) = next(chunks)
            if group != items[start:start + chunk_games]:
                raise ValueError("Input order changed")
            skipped.extend(bad_xml)
            replay_skipped.extend(bad_replay)
            for bad_item in bad_replay:
                print("Skipped corrupt replay", bad_item["log_id"], f"({bad_item['rounds']} rounds):",
                      bad_item["original_error"], flush=True)
            if encoded is None:
                continue
            bad_ids = set(bad_xml) | {item["log_id"] for item in bad_replay}
            expected = [item for item in group if item[0] not in bad_ids]
            fields = encoded["fields"]
            nrounds = [int(n) for n in encoded["nrounds"]]
            counts = [(key, sum(1 for _ in values)) for key, values in groupby(fields[0])]
            if (len(fields) != 11 or len(nrounds) != len(expected) or min(nrounds) < 1
                    or [key for key, _ in counts] != [item[0] for item in expected]):
                raise ValueError(f"Game order or round count mismatch at {group[0][0]}")
            if pilot and [(k, n, r) for (k, r), n in zip(counts, nrounds)] != expected:
                raise ValueError(f"Pilot count mismatch at {group[0][0]}")
            probabilities = engine.predict(encoded)
            if native_error is None:
                first_blob = next(blob for key, blob in games if key == expected[0][0])
                native_error = _native_error(engine, first_blob, probabilities)
            if pending is not None:
                pending.result()
            pending = output.submit(_write_chunk, writer, fields, probabilities)
            rows += len(fields[0])
            hands += sum(nrounds)
            if perf_counter() - progress >= 10:
                print(local.name, f"{start + len(group)}/{len(items)} input games", rows, "rows", flush=True)
                progress = perf_counter()
        if pending is not None:
            pending.result()
    _check_file(local, rows)
    return dict(games=len(items) - len(skipped) - len(replay_skipped), rounds=hands, rows=rows,
                xml_errors=skipped, replay_errors=replay_skipped,
                native_max_abs_error=native_error, bytes=local.stat().st_size)


def _publish(local, part, done, begin):
    """Commit a receipt only after the staged copy passes SHA-256 verification."""
    done["sha256"] = digest(local)
    staging = part.with_suffix(".partial")
    shutil.copyfile(local, staging)
    if digest(staging) != done["sha256"]:
        raise IOError(f"Copy mismatch for {part}")
    staging.replace(part)
    done["seconds"] = perf_counter() - begin
    marker = part.with_suffix(".json")
    temp = marker.with_suffix(".json.tmp")
    temp.write_text(json.dumps(done, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(marker)
    if json.loads(marker.read_text(encoding="utf-8")) != done:
        raise IOError(f"Receipt readback failed for {marker}")
    local.unlink()
    print(part.name, done["games"], "games", done["rows"], "rows",
          "native max error", done["native_max_abs_error"], "SHA-256 verified", flush=True)
    return done


def _compute(engine, db, plans, pilot, workers, chunk_games, pool):
    device = engine.reference.device
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    receipts, pending = [], deque()
    context = encoder_pool(workers) if pool is None else nullcontext(pool)
    with tempfile.TemporaryDirectory() as work, context as active, ThreadPoolExecutor(max_workers=1) as uploads:
        chunks = _chunks(db, plans, chunk_games, pilot, workers, active)
        for part, items, identity in plans:
            if len(pending) >= 2:
                receipts.append(pending.popleft().result())
            begin = perf_counter()
            local = Path(work) / part.name
            done = _write_part(engine, local, items, chunks, chunk_games, pilot)
            norm = getattr(getattr(engine, "model", None), "norm", None)
            done.update(identity=identity, torch_version=str(torch.__version__), device=name,
                        fused_rmsnorm=getattr(norm, "fused", False))
            pending.append(uploads.submit(_publish, local, part, done, begin))
        receipts.extend(job.result() for job in pending)
    return receipts


def _identity(engine, source, chunk_games):
    root = original.ROOT
    scripts = Path(__file__).resolve().parent
    paths = [Path(__file__), Path(encoder.__file__), scripts / "yaku_fast_engine.py",
             scripts / "yaku_fast_model.py", scripts / "yaku_fast_norm.py", scripts / "yaku_fast_job.py",
             Path(original.__file__), root / "code/yaku_turn_pilot.py",
             root / "code/akochan/extract_states.py", Path(api.__file__), api.DEFAULT_LABEL_CONFIG,
             original.HERE / "annual_coverage.csv", *sorted((root / "yaku_predictor/src").glob("*.py"))]
    code = hashlib.sha256("".join(digest(path) for path in paths).encode()).hexdigest()
    return dict(input_sha256=digest(source), weights=WEIGHT_SHA, block_size=BLOCK, format_version=2,
                precision=engine.precision, code_sha256=code, chunk_games=chunk_games,
                batch_size=int(engine.batch_size), graphs=bool(engine.graphs))


def _resume(part, identity, items):
    marker = part.with_suffix(".json")
    if not marker.exists():
        return None
    done = json.loads(marker.read_text(encoding="utf-8"))
    if done["identity"] != identity:
        raise ValueError(f"Different source, model, code or inference settings for {marker}")
    bad = done["xml_errors"]
    replay_bad = done.get("replay_errors", [])
    if not isinstance(replay_bad, list) or any(
            not isinstance(item, dict) or not isinstance(item.get("log_id"), str)
            or not isinstance(item.get("rounds"), int) or isinstance(item.get("rounds"), bool)
            or item["rounds"] < 0 for item in replay_bad):
        raise ValueError(f"Invalid replay_errors format in {marker}")
    replay_ids = [item["log_id"] for item in replay_bad]
    keys = {item[0] for item in items}
    error = done["native_max_abs_error"]
    if (len(set(bad)) != len(bad) or len(set(replay_ids)) != len(replay_ids)
            or set(bad) & set(replay_ids) or not (set(bad) | set(replay_ids)) <= keys
            or done["games"] + len(bad) + len(replay_bad) != len(items)
            or done["rounds"] < done["games"] or done["rows"] < 4 * done["rounds"]
            or (done["games"] and not (error is not None and 0 <= error < TOLERANCE[identity["precision"]]))):
        raise ValueError(f"Invalid counts or native check in {marker}")
    if not part.exists() or part.stat().st_size != done["bytes"] or digest(part) != done["sha256"]:
        print("Missing or corrupt part", part, flush=True)
        return None
    _check_file(part, done["rows"])
    return done


def _coverage(source, pilot, totals, replay_error_games=0, replay_error_rounds=0):
    if pilot:
        if replay_error_games or replay_error_rounds:
            raise ValueError("Unexpected replay error in pilot")
        expected = (68, 721, 37400)
    else:
        with (original.HERE / "annual_coverage.csv").open(encoding="utf-8-sig") as file:
            record = next(r for r in csv.DictReader(file) if r["year"] == source.stem)
        expected = (int(record["games"]), int(float(record["rounds"])))
    actual = (totals["games"] + replay_error_games, totals["rounds"] + replay_error_rounds, totals["rows"])
    if actual[:len(expected)] != expected:
        raise ValueError(f"Coverage mismatch {actual} vs {expected}")


def run(engine, source: Path, out: Path, limit_blocks=1, workers=2, chunk_games=32,
        shards=1, shard=0, verify_only=False, pool=None):
    """Resume a pilot or year. A zero limit processes all outstanding assigned parts."""
    started = perf_counter()
    source = Path(source).resolve()
    pilot = source.name == "pilot.db"
    if not pilot and source.name not in {f"{y}.db" for y in range(2009, 2026)}:
        raise ValueError("Use pilot.db or YYYY.db")
    if limit_blocks < 0 or workers < 0 or chunk_games < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid block limit, workers, chunk size or shard")
    if engine.precision not in TOLERANCE or digest(api.DEFAULT_WEIGHTS) != WEIGHT_SHA or len(set(PROBS)) != 44:
        raise ValueError("Unexpected precision, V2.2 weights or columns")
    target = Path(out) / engine.precision / source.stem
    if not verify_only:
        target.mkdir(exist_ok=True, parents=True)
    print(source.name, engine.precision, f"shard {shard}/{shards}", "checking input SHA-256", flush=True)
    common = _identity(engine, source, chunk_games)
    verified, plans = [], []
    assigned = 0
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
        records = original.inventory(db, pilot)
        if not records or (pilot and len(records) != 68) or len({r[0] for r in records}) != len(records):
            raise ValueError("Unexpected or duplicate inventory")
        print(f"{len(records):,} input matches", flush=True)
        for start in range(shard * BLOCK, len(records), shards * BLOCK):
            items = records[start:start + BLOCK]
            assigned += len(items)
            part = target / f"part_{start:07d}.parquet"
            identity = dict(common, first=items[0][0], last=items[-1][0], input_count=len(items))
            done = _resume(part, identity, items)
            if done is not None:
                verified.append(done)
                if len(verified) % 10 == 0:
                    print(len(verified), "previous parts verified", flush=True)
            elif verify_only:
                raise ValueError(f"Missing verified part {part}")
            elif not limit_blocks or len(plans) < limit_blocks:
                plans.append((part, items, identity))
        print(len(verified), "verified,", len(plans), "to compute", flush=True)
        begin = perf_counter()
        new = _compute(engine, db, plans, pilot, workers, chunk_games, pool) if plans else []
        elapsed = perf_counter() - begin if new else 0.0
    all_done = verified + new
    covered = sum(r["identity"]["input_count"] for r in all_done)
    totals = {k: sum(r[k] for r in all_done) for k in COUNTS}
    added = {"new_" + k: sum(r[k] for r in new) for k in COUNTS}
    xml_error_games = sum(len(r["xml_errors"]) for r in all_done)
    replay_error_entries = [item for r in all_done for item in r.get("replay_errors", [])]
    replay_error_games = len(replay_error_entries)
    replay_error_rounds = sum(item["rounds"] for item in replay_error_entries)
    complete = covered == len(records)
    if complete:
        _coverage(source, pilot, totals, replay_error_games, replay_error_rounds)
    errors = [r["native_max_abs_error"] for r in all_done if r["native_max_abs_error"] is not None]
    report = dict(**totals, **added, complete=complete, shard_complete=covered == assigned,
                  shard=shard, shards=shards, precision=engine.precision, output_dir=str(target),
                  previous_parts=len(verified), new_parts=len(new), input_games=len(records),
                  xml_errors=xml_error_games, replay_errors=replay_error_games,
                  replay_error_rounds=replay_error_rounds,
                  replay_error_ids=[item["log_id"] for item in replay_error_entries],
                  native_max_abs_error=max(errors, default=None),
                  native_tolerance=TOLERANCE[engine.precision], seconds=perf_counter() - started,
                  new_seconds=elapsed, games_per_second=added["new_games"] / elapsed if elapsed else None,
                  rows_per_second=added["new_rows"] / elapsed if elapsed else None)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=original.HERE / "inputs/pilot.db")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-blocks", type=int, default=1, help="New parts per run, 0 for all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--chunk-games", type=int, default=32)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--precision", choices=TOLERANCE, default="fp32")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        # A final audit needs only the recorded configuration and files, even on a CPU runtime.
        factory = SimpleNamespace
    else:
        from yaku_fast_engine import Engine
        factory = Engine
    engine = factory(precision=args.precision, batch_size=args.batch_size, graphs=not args.no_graphs)
    run(engine, args.db, args.out, args.limit_blocks, args.workers, args.chunk_games,
        args.shards, args.shard, args.verify_only)


if __name__ == "__main__":
    main()
