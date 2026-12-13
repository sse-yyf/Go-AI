"""File a reviewed local run or verify the archived evidence against its receipt."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / "GO_AI_Workflow"
MARKER = "<!-- latest-review -->"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def local(base, name):
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()) or path.relative_to(base.resolve()).as_posix() != name:
        raise ValueError(f"Expected a relative path under {base}: {name}")
    return path


def capture(folder):
    """Freeze new path lists, retaining hashes captured before execution."""
    spec = folder / "review.json"
    review = json.loads(spec.read_text(encoding="utf-8-sig"))
    for group in ("inputs", "sources", "outputs", "logs"):
        paths = review.get(group)
        if isinstance(paths, list):
            base = folder if group == "logs" else ROOT
            review[group] = {name: sha256(local(base, name)) for name in paths}
    with NamedTemporaryFile("w", dir=folder, encoding="utf-8", delete=False) as tmp:
        json.dump(review, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(spec)


def read_review(folder):
    review = json.loads((folder / "review.json").read_text(encoding="utf-8-sig"))
    if review["decision"] not in {"ACCEPTED", "PARTIAL", "FAILED", "SNAPSHOT"}:
        raise ValueError("Unknown decision")
    for key in ("scope", "command", "checks", "summary", "reviewed_on", "logs", "limits"):
        if not review[key]:
            raise ValueError(f"Missing {key}")
    for group in ("inputs", "sources", "outputs", "logs"):
        if not isinstance(review[group], dict):
            raise ValueError(f"Run capture for {group} before filing")
    if len(review["summary"].splitlines()) != 1 or len(review["summary"]) > 160:
        raise ValueError("Use a single short status line")
    if review["decision"] == "ACCEPTED" and (
        review["exit_code"] != 0 or not review["outputs"] or not review["sources"]
    ):
        raise ValueError("Acceptance requires a successful exit, sources and outputs")
    for name in review["logs"]:
        if Path(name).name != name or name.lower() in {"review.json", "files"}:
            raise ValueError(f"Invalid log name: {name}")
    return review


def verify(folder, review, live=False):
    for name, digest in review["logs"].items():
        check(local(folder, name), digest)
    for group in ("sources", "outputs"):
        for name, digest in review[group].items():
            check(local(folder / "files", name), digest)
    if live:
        for group in ("inputs", "sources", "outputs"):
            for name, digest in review[group].items():
                check(local(ROOT, name), digest)


def prepare(folder, review):
    allowed = {"review.json", *review["logs"]}
    for group in ("sources", "outputs"):
        for name, digest in review[group].items():
            source = local(ROOT, name)
            check(source, digest)
            target = local(folder / "files", name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with source.open("rb") as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            allowed.add("files/" + name)
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if actual != allowed:
        raise ValueError(f"Unexpected or missing evidence: {actual ^ allowed}")
    verify(folder, review, live=True)


def update_status(receipt, review):
    status = WORKFLOW / "CURRENT_STATUS.md"
    lines = status.read_text(encoding="utf-8").splitlines()
    index, = [i for i, line in enumerate(lines) if line.startswith(MARKER)]
    link = "../" + receipt.relative_to(ROOT).as_posix()
    lines[index] = (f"{MARKER} {review['reviewed_on']} · {review['decision']} · "
                    f"{review['summary']} [验收凭据]({link})")
    with NamedTemporaryFile("w", dir=WORKFLOW, encoding="utf-8", delete=False) as tmp:
        tmp.write("\n".join(lines) + "\n")
    Path(tmp.name).replace(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "file", "verify"])
    parser.add_argument("stage", choices=["ingest", "clean", "ratings", "decisions", "analysis"])
    parser.add_argument("run")
    parser.add_argument("--live", action="store_true", help="Also compare current project files")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", args.run):
        parser.error("Use a lowercase run ID with digits, underscores or hyphens")
    pending = local(ROOT, f"GO_AI_Workflow/Log/Incoming/{args.run}")
    archived = local(ROOT, f"GO_AI_Workflow/Log/{args.stage}/Reviewed/{args.run}")
    receipt = local(ROOT, f"quality_reports/checks/{args.run}.json")
    if args.action == "capture":
        if archived.exists() or receipt.exists():
            raise FileExistsError("Use a new run ID")
        capture(pending)
        return
    if args.action == "file" and pending.exists():
        if archived.exists() or receipt.exists():
            raise FileExistsError("Run ID already filed. Keep the existing archive.")
        review = read_review(pending)
        prepare(pending, review)
        archived.parent.mkdir(parents=True, exist_ok=True)
        pending.rename(archived)

    # A retry after the move resumes here without repeating the research run.
    review = read_review(archived)
    verify(archived, review, live=args.live or args.action == "file")
    record = dict(review, run_id=args.run, stage=args.stage, archive=archived.relative_to(ROOT).as_posix(),
                  review_sha256=sha256(archived / "review.json"), archive_verified=True)
    already_filed = receipt.exists()
    if already_filed:
        if json.loads(receipt.read_text(encoding="utf-8")) != record:
            raise ValueError("Archived review differs from the filed receipt")
    elif args.action == "file":
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=receipt.parent, encoding="utf-8", delete=False) as tmp:
            json.dump(record, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
        Path(tmp.name).rename(receipt)
    else:
        raise FileNotFoundError(receipt)
    if args.action == "file" and not already_filed:
        update_status(receipt, review)
    print(f"Verified {args.run} ({review['decision']})")


if __name__ == "__main__":
    main()
