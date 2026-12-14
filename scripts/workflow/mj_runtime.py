"""Shared IO for the three Mahjong stages. Run from the repository root with python -m."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import traceback
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.workflow.verify_raw_manifest import file_sha256

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = {"tenhou": (2010, 2024), "mleague": (2018, 2025)}
SAMPLES = {"tenhou": "mahjong_amateur", "mleague": "mahjong_pro"}
CLOUD = Path("/content/drive/MyDrive/Projects/GO_AI")


def pos(value):
    v = int(value)
    if v < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return v


def parser(description, raw=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--run-dir", type=Path, required=True, help="Persistent Drive batch directory")
    p.add_argument("--platform", choices=["both", *WINDOWS], default="both")
    p.add_argument("--years", type=int, nargs="+", help="Explicit years for one platform")
    if raw:
        p.add_argument("--raw-dir", type=Path, default=CLOUD/"data/raw" if CLOUD.is_dir() else ROOT/"data/raw")
        p.add_argument("--manifest", type=Path, default=ROOT/"data/metadata/raw_data_manifest.json")
        p.add_argument("--scratch", type=Path, help="Local SSD directory for a verified annual database")
    return p


def windows(args):
    if args.platform == "both" and args.years:
        raise ValueError("--years requires a single --platform")
    for name, (lo, hi) in WINDOWS.items():
        if args.platform in ("both", name):
            years = sorted(set(args.years or range(lo, hi + 1)))
            if min(years) < lo or max(years) > hi:
                raise ValueError(f"{name} full periods are {lo} through {hi}")
            yield name, years


def selection(args):
    return args.platform + ("_" + "_".join(map(str, sorted(set(args.years)))) if args.years else "")


def seed_for(seed, *parts):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, *parts]).encode()).digest()[:4], "little")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def stamp(modules, packages, **options):
    paths = [Path(__file__), ROOT/"scripts/workflow/verify_raw_manifest.py",
             ROOT/"quality_reports/plans/mahjong_ai_shock_design.md", *map(Path, modules)]
    return dict(python=platform.python_version(),
                versions={p: importlib.metadata.version(p) for p in set(packages) | {"pyarrow"}},
                source={p.resolve().relative_to(ROOT).as_posix(): file_sha256(p) for p in paths},
                options=options)


def entry(args, name, year):
    rel = ("mahjong_pro/mleague/database.duckdb" if name == "mleague" else
           f"mahjong_amateur/tenhou/source_databases/tenhou-original-xml/{year}.db")
    meta = json.loads(args.manifest.read_text(encoding="utf-8"))["files"]["data/raw/"+rel]
    return args.raw_dir / rel, {k: meta[k] for k in ("sha256", "size_bytes")}


@contextlib.contextmanager
def database(args, source, meta):
    if args.scratch:
        args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="mj-") as work:
        local = Path(work).resolve()/source.name
        if source.stat().st_size != meta["size_bytes"]:
            raise ValueError(f"Raw file size mismatch: {source}")
        if shutil.disk_usage(work).free < meta["size_bytes"] + 64_000_000:
            raise OSError("Insufficient SSD space for annual copy")
        print(f"Copy and verify {source}", flush=True)
        shutil.copyfile(source, local)
        if file_sha256(local) != meta["sha256"]:
            raise ValueError(f"Raw SHA-256 mismatch: {source}")
        yield local


@contextlib.contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("."+path.name+"."+uuid.uuid4().hex+".partial")
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(value, ensure_ascii=False, default=str, allow_nan=False,
                                  sort_keys=True, indent=2)+"\n", encoding="utf-8")


def csv_table(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No data for {path}")
    with atomic(path) as tmp, tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    if path.parent.name == "tables":
        write_json(path.with_suffix(".sha256.json"), {"file": path.name, "sha256": file_sha256(path),
                                                    "rows": len(rows)})


def check(folder, expected=None):
    """Only trust completed units. Reject stale or changed files instead of appending."""
    marker = folder/"complete.json"
    if not marker.exists():
        return None
    data = json.loads(marker.read_text(encoding="utf-8"))
    if expected is not None and digest(data["inputs"]) != digest(expected):
        raise ValueError(f"Changed inputs, code, environment or options. Use a new run directory: {folder}")
    for file, sha in data["outputs"].items():
        if Path(file).name != file or file_sha256(folder/file) != sha:
            raise ValueError(f"Checkpoint integrity failure: {folder/file}")
    return data


def complete(folder, inputs, files, **stats):
    if (folder/"complete.json").exists():
        raise FileExistsError(folder)
    obj = {"inputs": inputs, "outputs": {f: file_sha256(folder/f) for f in files}, "stats": stats}
    write_json(folder/"complete.json", obj)
    return obj


def panel_dir(run, name, year):
    return run/"data/processed"/SAMPLES[name]/"hanchan"/str(year)


def panel(run, name, year):
    folder = panel_dir(run, name, year)
    data = check(folder)
    if not data or data["stats"]["kept"] <= 0 or "panel.parquet" not in data["outputs"]:
        raise ValueError(f"Missing or empty verified stage 1: {folder}")
    if data["inputs"]["platform"] != name or data["inputs"]["year"] != year:
        raise ValueError(f"Wrong panel in {folder}")
    return folder/"panel.parquet", data


def consistent(panels):
    """Prevent users joining annual pilots to production or mixing parser revisions."""
    versions = {digest((x["inputs"]["build"], x["inputs"]["limit"])) for x in panels}
    if len(versions) != 1:
        raise ValueError("Mixed panel versions or pilot limits in the same selection")


def read_games(path, extra=()):
    import numpy as np
    # Stage 1 writes each table in initial East, South, West, North order.
    tab = pq.ParquetFile(path).read(columns=["game_id", "player_id", "seat", "start_time", "rank", *extra])
    def four(k):
        return tab[k].to_numpy(zero_copy_only=False).reshape(-1, 4)
    if not np.all(four("seat") == np.arange(4)):
        raise ValueError(f"Invalid panel seats: {path}")
    games = four("game_id")
    if not np.all(games == games[:, :1]) or len(set(games[:, 0])) != len(games):
        raise ValueError(f"Duplicate or mixed game: {path}")
    return {k: four(k) for k in tab.column_names}


class Sink:
    def __init__(self, path, schema, batch=8192):
        self.path, self.schema, self.batch = path, schema, batch
        self.rows, self.count = [], 0

    def __enter__(self):
        self.ctx = atomic(self.path)
        self.tmp = self.ctx.__enter__()
        self.writer = pq.ParquetWriter(self.tmp, self.schema, compression="zstd")
        return self

    def extend(self, rows):
        self.rows.extend(rows)
        if len(self.rows) >= self.batch:
            self.flush()

    def flush(self):
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.count += len(self.rows)
            self.rows.clear()

    def __exit__(self, typ, val, tb):
        try:
            if typ is None:
                self.flush()
            self.writer.close()
            if typ is None and pq.ParquetFile(self.tmp).metadata.num_rows != self.count:
                raise ValueError("Parquet row count mismatch")
        except BaseException:
            self.ctx.__exit__(*sys.exc_info())
            raise
        self.ctx.__exit__(typ, val, tb)


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        if "\n" in s:
            self.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def launch(main, args):
    run = args.run_dir.resolve()
    if str(run).startswith("/content/drive/") and not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Mount Google Drive before starting")
    run.mkdir(parents=True, exist_ok=True)
    with (run/"run.log").open("a", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), main.__module__,
                  sys.argv, "CPUs", os.cpu_count(), "free_bytes", shutil.disk_usage(run).free)
            try:
                main(args)
            except BaseException:
                traceback.print_exc()
                print("exit_code=1")
                raise
            print("exit_code=0")
