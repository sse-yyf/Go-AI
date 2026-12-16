"""Audit and summarize the complete 17-year Tenhou Yaku V2.2 FP16 Colab run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DRIVE_ROOT = Path(r"G:\My Drive\Projects\GO_AI")
MODEL_ZIP_REL = Path("models/mahjong_yaku_v22/yaku_colab.zip")
FP16_REL = Path("runs/mahjong_yaku_v22_fast/fp16")
SOURCE_RUN_DIRS = [
    "yaku_fast_annual_b463eb40e483",
    "yaku_fast_annual_493315789bdd",
    "yaku_fast_annual_ccf7617664df",
    "yaku_fast_annual_f7120fbd90a6",
]
ACCELERATOR_SHA256 = "8bc30dc35d25c1ce1de3e4b500b737ad09d59fa299a91c6b8ab7345dedbdf868"
MODEL_ZIP_SHA256 = "f19dca6ee09c765099fc1c3146c362ec82e01f6d56bb2a00fcf363ce09a3fc2e"
REPORT_RE = re.compile(r'\{\r?\n\s+"games":.*?\r?\n\}', re.S)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using streaming reads."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_expected_coverage(zip_path: Path) -> dict[int, tuple[int, int]]:
    """Read expected games and rounds by year from annual_coverage.csv inside yaku_colab.zip."""
    actual_sha = sha256_file(zip_path)
    if actual_sha != MODEL_ZIP_SHA256:
        raise ValueError(f"Model zip SHA-256 mismatch: {actual_sha}")
    with zipfile.ZipFile(zip_path) as zf:
        lines = zf.read("colab/annual_coverage.csv").decode("utf-8-sig").splitlines()
    return {
        int(row["year"]): (int(row["games"]), int(float(row["rounds"])))
        for row in csv.DictReader(lines)
    }


def parse_complete_reports(drive_root: Path) -> dict[int, tuple[dict, str]]:
    """Extract per-year complete=True JSON summaries across the ordered Colab run logs."""
    by_year: dict[int, tuple[dict, str]] = {}
    for run_name in SOURCE_RUN_DIRS:
        log_path = drive_root / "runs" / run_name / "run.log"
        if not log_path.is_file():
            raise FileNotFoundError(f"Missing Colab run.log: {log_path}")
        text = log_path.read_text(encoding="utf-8", errors="replace")
        for match in REPORT_RE.finditer(text):
            obj = json.loads(match.group(0))
            year_str = str(obj.get("output_dir", "")).rstrip("/").split("/")[-1]
            if year_str.isdigit() and obj.get("complete") is True:
                by_year[int(year_str)] = (obj, run_name)

    bench_path = drive_root / "runs" / SOURCE_RUN_DIRS[-1] / "benchmark.json"
    if not bench_path.is_file():
        raise FileNotFoundError(f"Missing final benchmark.json: {bench_path}")
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    for row in bench.get("annual", []):
        year = int(row["year"])
        if year not in by_year or row.get("complete") is not True:
            raise ValueError(f"Final benchmark.json mismatch for {year}")
        rep, _ = by_year[year]
        for key in ("games", "rounds", "rows", "bytes", "xml_errors", "replay_errors", "replay_error_rounds"):
            if rep[key] != row[key]:
                raise ValueError(f"Mismatch between run.log and benchmark.json for {year} {key}")
    return by_year


def verify_on_disk_pairs(fp16_dir: Path, year: int, expected_parts: int) -> None:
    """Confirm every shard .parquet and .json pair exists on Drive with matching stems."""
    yd = fp16_dir / str(year)
    if not yd.is_dir():
        raise FileNotFoundError(f"Missing fp16 year directory: {yd}")
    pq_stems = sorted(p.stem for p in yd.glob("part_*.parquet"))
    js_stems = sorted(p.stem for p in yd.glob("part_*.json"))
    if pq_stems != js_stems:
        raise ValueError(f"Parquet vs JSON stem mismatch in {yd}")
    if len(pq_stems) != expected_parts:
        raise ValueError(f"Expected {expected_parts} shards in {yd}, found {len(pq_stems)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=DEFAULT_DRIVE_ROOT)
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=ROOT / "tables/tenhou_yaku_v22_fp16_summary_2009_2025.csv",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=ROOT / "data/metadata/tenhou_yaku_v22_fp16_manifest.json",
    )
    args = parser.parse_args()

    expected = load_expected_coverage(args.drive_root / MODEL_ZIP_REL)
    by_year = parse_complete_reports(args.drive_root)
    fp16_dir = args.drive_root / FP16_REL

    summary_rows = []
    manifest_years = {}
    all_replay_ids = []

    for year in range(2009, 2026):
        if year not in by_year:
            raise ValueError(f"Missing complete=True report for year {year}")
        rep, source_run = by_year[year]
        exp_games, exp_rounds = expected[year]
        parts = int(rep["previous_parts"]) + int(rep["new_parts"])
        verify_on_disk_pairs(fp16_dir, year, parts)

        rep_err_g = int(rep.get("replay_errors", 0))
        rep_err_r = int(rep.get("replay_error_rounds", 0))
        rep_err_ids = list(rep.get("replay_error_ids", []))
        if int(rep["games"]) + rep_err_g != exp_games:
            raise ValueError(f"Year {year} game coverage mismatch")
        if int(rep["rounds"]) + rep_err_r != exp_rounds:
            raise ValueError(f"Year {year} round coverage mismatch")

        all_replay_ids.extend(rep_err_ids)
        row = {
            "year": year,
            "parts": parts,
            "valid_games": int(rep["games"]),
            "expected_games": exp_games,
            "valid_rounds": int(rep["rounds"]),
            "expected_rounds": exp_rounds,
            "rows": int(rep["rows"]),
            "bytes": int(rep["bytes"]),
            "gb": round(int(rep["bytes"]) / 1e9, 4),
            "xml_errors": int(rep["xml_errors"]),
            "replay_errors": rep_err_g,
            "replay_error_rounds": rep_err_r,
            "replay_error_ids": "|".join(rep_err_ids),
            "native_max_abs_error": float(rep["native_max_abs_error"]),
            "complete": True,
            "source_run_dir": source_run,
        }
        summary_rows.append(row)
        manifest_years[str(year)] = {
            **{k: row[k] for k in ("parts", "valid_games", "expected_games", "valid_rounds", "expected_rounds",
                                    "rows", "bytes", "xml_errors", "replay_errors", "replay_error_rounds",
                                    "native_max_abs_error", "complete", "source_run_dir")},
            "replay_error_ids": rep_err_ids,
        }
        print(
            f"PASS {year}: parts={parts:3d} games={row['valid_games']:,}/{exp_games:,} "
            f"rows={row['rows']:,} gb={row['gb']:.2f} xml_err={row['xml_errors']} "
            f"rep_err={rep_err_g} max_err={row['native_max_abs_error']:.6f}"
        )

    totals = {
        "years_complete": len(summary_rows),
        "parts": sum(r["parts"] for r in summary_rows),
        "valid_games": sum(r["valid_games"] for r in summary_rows),
        "expected_games": sum(r["expected_games"] for r in summary_rows),
        "valid_rounds": sum(r["valid_rounds"] for r in summary_rows),
        "expected_rounds": sum(r["expected_rounds"] for r in summary_rows),
        "rows": sum(r["rows"] for r in summary_rows),
        "bytes": sum(r["bytes"] for r in summary_rows),
        "gb": round(sum(r["bytes"] for r in summary_rows) / 1e9, 3),
        "xml_errors": sum(r["xml_errors"] for r in summary_rows),
        "replay_errors": sum(r["replay_errors"] for r in summary_rows),
        "replay_error_rounds": sum(r["replay_error_rounds"] for r in summary_rows),
        "replay_error_ids": all_replay_ids,
        "max_native_abs_error": max(r["native_max_abs_error"] for r in summary_rows),
    }
    assert totals["valid_games"] + totals["replay_errors"] == totals["expected_games"]
    assert totals["valid_rounds"] + totals["replay_error_rounds"] == totals["expected_rounds"]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    manifest = {
        "schema_version": 1,
        "drive_path": "My Drive/Projects/GO_AI/runs/mahjong_yaku_v22_fast/fp16",
        "precision": "fp16",
        "model_zip_sha256": MODEL_ZIP_SHA256,
        "accelerator_sha256": ACCELERATOR_SHA256,
        "source_run_dirs": SOURCE_RUN_DIRS,
        "totals": totals,
        "years": manifest_years,
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"PASS 17/17 years audited: parts={totals['parts']:,}, valid_games={totals['valid_games']:,}/{totals['expected_games']:,}, "
        f"rows={totals['rows']:,}, size={totals['gb']:.2f} GB, max_err={totals['max_native_abs_error']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
