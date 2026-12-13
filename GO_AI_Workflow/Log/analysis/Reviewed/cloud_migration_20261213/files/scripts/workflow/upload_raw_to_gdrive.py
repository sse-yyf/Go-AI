"""Upload all raw datasets and colab_runner.ipynb to Google Drive via gdrive CLI."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_FILE = ROOT / "data" / "metadata" / "raw_data_manifest.json"
NOTEBOOK_FILE = ROOT / "notebooks" / "colab_runner.ipynb"
PROJECTS_FOLDER_ID = "1M59VNwd8zE7Jzw1u2LFSceBNXGuHMuFn"
FOLDER_MIME = "application/vnd.google-apps.folder"
COLAB_MIME = "application/vnd.google.colaboratory"


def run_gdrive_raw(args: list[str]) -> str:
    """Run bare gdrive CLI command and return stdout."""
    cmd = ["gdrive", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    return proc.stdout.strip()


def run_gdrive(args: list[str]) -> object:
    """Run bare gdrive CLI command with --json and parse JSON output."""
    text = run_gdrive_raw([*args, "--json"])
    if not text:
        return {}
    return json.loads(text)


def extract_id(output: str) -> str | None:
    """Extract Drive file/folder ID from JSON or '(ID: ...)' text output."""
    if output.startswith("{"):
        data = json.loads(output)
        if isinstance(data, dict) and "id" in data:
            return data["id"]
    match = re.search(r"\(ID:\s*([A-Za-z0-9_-]+)\)", output)
    return match.group(1) if match else None


def list_folder(parent_id: str) -> list[dict]:
    """List all items in a Drive folder."""
    result = run_gdrive(["readonly", "ls", parent_id])
    if isinstance(result, list):
        return result
    if isinstance(result, dict) and "files" in result:
        return result["files"]
    raise ValueError(f"Unexpected ls JSON output: {result!r}")


def ensure_folder(name: str, parent_id: str) -> str:
    """Return existing Drive folder ID or create it under parent_id."""
    for item in list_folder(parent_id):
        if item.get("name") == name and item.get("mimeType") == FOLDER_MIME:
            return item["id"]
    out = run_gdrive_raw(["mutate", "mkdir", name, "--parent", parent_id])
    folder_id = extract_id(out)
    if folder_id:
        return folder_id
    for item in list_folder(parent_id):
        if item.get("name") == name and item.get("mimeType") == FOLDER_MIME:
            return item["id"]
    raise ValueError(f"Failed to resolve created folder ID for {name}: {out!r}")


def ensure_folder_path(parts: tuple[str, ...], root_id: str, cache: dict[tuple[str, ...], str]) -> str:
    """Recursively ensure a nested folder path exists on Drive."""
    if parts in cache:
        return cache[parts]
    parent_id = root_id
    prefix: tuple[str, ...] = ()
    for part in parts:
        prefix = (*prefix, part)
        if prefix not in cache:
            cache[prefix] = ensure_folder(part, parent_id)
        parent_id = cache[prefix]
    return parent_id


def write_manifest(manifest: dict) -> None:
    """Atomically persist manifest JSON."""
    with NamedTemporaryFile("w", dir=MANIFEST_FILE.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(manifest, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(MANIFEST_FILE)


def upload_notebook(go_ai_folder_id: str, manifest: dict, update_existing: bool = False) -> None:
    """Upload or reuse notebooks/colab_runner.ipynb in My Drive/Projects/GO_AI."""
    if not NOTEBOOK_FILE.exists():
        raise FileNotFoundError(f"Notebook missing: {NOTEBOOK_FILE}")
    existing = [
        item for item in list_folder(go_ai_folder_id)
        if item.get("name") == NOTEBOOK_FILE.name and item.get("mimeType") != FOLDER_MIME
    ]
    if existing:
        file_id = existing[0]["id"]
        if update_existing:
            run_gdrive_raw([
                "mutate", "update", file_id, str(NOTEBOOK_FILE),
                "--mime-type", COLAB_MIME,
            ])
    else:
        out = run_gdrive_raw([
            "mutate", "upload", str(NOTEBOOK_FILE),
            "--parent", go_ai_folder_id,
            "--mime-type", COLAB_MIME,
        ])
        file_id = extract_id(out)
        if not file_id:
            raise ValueError(f"Unexpected upload output for notebook: {out!r}")

    info = run_gdrive(["readonly", "info", file_id])
    manifest["colab_notebook_file_id"] = file_id
    manifest["colab_notebook_url"] = info.get(
        "webViewLink", f"https://colab.research.google.com/drive/{file_id}"
    )
    write_manifest(manifest)
    print(f"OK notebook -> {file_id} ({manifest['colab_notebook_url']})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-size-mb", type=float, default=None, help="Skip files larger than this MB limit")
    parser.add_argument("--only", nargs="*", default=None, help="Optional relative paths or basenames to upload")
    parser.add_argument("--update-notebook", action="store_true", help="Update existing notebook in Drive")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    entries: dict[str, dict] = manifest["files"]

    folder_cache: dict[tuple[str, ...], str] = {}
    go_ai_id = ensure_folder("GO_AI", PROJECTS_FOLDER_ID)
    manifest["drive_project_folder_id"] = go_ai_id
    write_manifest(manifest)

    ensure_folder_path(("runs",), go_ai_id, folder_cache)
    upload_notebook(go_ai_id, manifest, update_existing=args.update_notebook)

    required_dirs = {
        Path(rel).parent.parts
        for rel in entries
    }
    for parts in sorted(required_dirs):
        ensure_folder_path(parts, go_ai_id, folder_cache)

    only_set = {item.strip().replace("\\", "/") for item in args.only} if args.only else None
    ordered = sorted(entries.items(), key=lambda kv: kv[1]["size_bytes"])
    total = len(ordered)

    folder_listing_cache: dict[str, list[dict]] = {}

    for idx, (rel_from_root, meta) in enumerate(ordered, start=1):
        local_path = ROOT / rel_from_root
        size_bytes = meta["size_bytes"]
        size_mb = size_bytes / (1024 * 1024)

        if only_set is not None and rel_from_root not in only_set and local_path.name not in only_set:
            continue
        if args.max_size_mb is not None and size_mb > args.max_size_mb:
            print(f"[{idx}/{total}] SKIP {rel_from_root} ({size_mb:.1f} MB > {args.max_size_mb} MB)", flush=True)
            continue

        parent_parts = Path(rel_from_root).parent.parts
        parent_id = ensure_folder_path(parent_parts, go_ai_id, folder_cache)
        if parent_id not in folder_listing_cache:
            folder_listing_cache[parent_id] = list_folder(parent_id)

        matched = [
            item for item in folder_listing_cache[parent_id]
            if item.get("name") == local_path.name and item.get("mimeType") != FOLDER_MIME
        ]

        reused_id = None
        for item in matched:
            remote_size = item.get("size")
            if remote_size is not None and int(remote_size) == size_bytes:
                reused_id = item["id"]
                break

        if reused_id:
            file_id = reused_id
            action = "REUSED"
        else:
            print(f"[{idx}/{total}] UPLOADING {rel_from_root} ({size_mb:.2f} MB)...", flush=True)
            out = run_gdrive_raw(["mutate", "upload", str(local_path), "--parent", parent_id])
            file_id = extract_id(out)
            if not file_id:
                raise ValueError(f"Unexpected upload output for {rel_from_root}: {out!r}")
            action = "UPLOADED"

        info = run_gdrive(["readonly", "info", file_id])
        remote_size = int(info["size"])
        if remote_size != size_bytes:
            raise ValueError(
                f"Remote size mismatch for {rel_from_root}: Drive has {remote_size}, expected {size_bytes}"
            )

        meta["drive_file_id"] = file_id
        meta["drive_parent_id"] = parent_id
        if action == "UPLOADED" or not meta.get("uploaded_at"):
            meta["uploaded_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_manifest(manifest)
        print(f"[{idx}/{total}] {action} {rel_from_root} ({size_mb:.2f} MB) -> {file_id}", flush=True)

    print("DONE: upload run complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
