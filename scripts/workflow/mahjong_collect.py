"""Copy only verified aggregate CSVs from a mounted Drive batch into a new local staging directory."""
import argparse
import csv
import json
from pathlib import Path
import shutil

from scripts.workflow import mj_runtime as rt


def collect(run, dest):
    src = run / "tables"
    files = sorted(p for p in src.glob("*.csv") if p.name.startswith(
        ("strength_", "logits_", "retention_", "sample_flow_", "replay_")))
    if not files:
        raise ValueError(f"No aggregate tables found at {src}")
    manifest = {}
    for path in files:
        meta = json.loads(path.with_suffix(".sha256.json").read_text(encoding="utf-8"))
        if path.name != meta["file"] or rt.file_sha256(path) != meta["sha256"]:
            raise ValueError(f"Unverified aggregate {path}")
        with path.open(encoding="utf-8",newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or set(reader.fieldnames) & {"player_id","player_name","game_id"}:
                raise ValueError(f"Unexpected columns in {path}")
            if sum(1 for _ in reader)!=meta["rows"]:
                raise ValueError(f"Incorrect row count {path}")
        target = dest/path.name
        if target.exists() and rt.file_sha256(target)!=meta["sha256"]:
            raise FileExistsError(target)
        if not target.exists():
            with rt.atomic(target) as tmp:
                shutil.copyfile(path,tmp)
                if rt.file_sha256(tmp)!=meta["sha256"]:
                    raise ValueError(f"Transfer mismatch {target}")
        manifest[path.name] = meta
        print("Verified",path.name,meta["rows"])
    rt.write_json(dest/"tables.json",manifest)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir",type=Path,required=True)
    cli.add_argument("--dest",type=Path,required=True,help="New local review folder")
    args = cli.parse_args()
    collect(args.run_dir,args.dest)
