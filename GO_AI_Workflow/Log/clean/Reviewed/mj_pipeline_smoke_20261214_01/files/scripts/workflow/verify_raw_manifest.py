"""Build and verify the raw-data SHA-256 manifest for Route 2 cloud migration."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PAGE_SHA_FILE = ROOT / "data" / "metadata" / "page_sha256.txt"
MANIFEST_FILE = ROOT / "data" / "metadata" / "raw_data_manifest.json"
DEFAULT_DRIVE_PROJECT_PATH = "My Drive/Projects/GO_AI"


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_page_hashes() -> dict[str, str]:
    """Load expected SHA-256 digests from data/metadata/page_sha256.txt."""
    hashes: dict[str, str] = {}
    for line in PAGE_SHA_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(maxsplit=1)
        hashes[rel.strip()] = digest.strip()
    return hashes


def load_existing_manifest() -> dict:
    """Load existing raw_data_manifest.json if present."""
    if MANIFEST_FILE.exists():
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    return {}


def write_manifest(payload: dict) -> None:
    """Atomically write raw_data_manifest.json with stable formatting."""
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=MANIFEST_FILE.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(MANIFEST_FILE)


def build_manifest() -> int:
    """Scan data/raw, verify PAGE SHA-256 entries, and write raw_data_manifest.json."""
    existing = load_existing_manifest()
    existing_files = existing.get("files", {}) if isinstance(existing, dict) else {}
    page_hashes = load_page_hashes()

    discovered = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.name != ".gitkeep"
    )
    if len(discovered) != 26:
        raise RuntimeError(f"Expected 26 raw files under {RAW_DIR}, found {len(discovered)}")

    files_out: dict[str, dict] = {}
    verified_page = 0

    for path in discovered:
        rel_from_root = path.relative_to(ROOT).as_posix()
        rel_from_raw = path.relative_to(RAW_DIR).as_posix()
        size_bytes = path.stat().st_size
        digest = file_sha256(path)

        if rel_from_raw.startswith("go_pro/PAGE/"):
            page_rel = rel_from_raw[len("go_pro/PAGE/"):]
            if page_rel not in page_hashes:
                raise RuntimeError(f"Unexpected PAGE file missing from page_sha256.txt: {page_rel}")
            if digest != page_hashes[page_rel]:
                raise ValueError(
                    f"SHA-256 mismatch for {rel_from_root}: got {digest}, expected {page_hashes[page_rel]}"
                )
            verified_page += 1

        prev = existing_files.get(rel_from_root, {})
        # Preserve Drive metadata only when the local digest still matches.
        same_digest = prev.get("sha256") == digest and prev.get("size_bytes") == size_bytes
        files_out[rel_from_root] = {
            "size_bytes": size_bytes,
            "sha256": digest,
            "drive_file_id": prev.get("drive_file_id") if same_digest else None,
            "drive_parent_id": prev.get("drive_parent_id") if same_digest else None,
            "uploaded_at": prev.get("uploaded_at") if same_digest else None,
        }
        print(f"HASHED {rel_from_root} ({size_bytes} bytes)")

    if verified_page != len(page_hashes):
        raise RuntimeError(
            f"Verified {verified_page} PAGE files, expected {len(page_hashes)}"
        )

    payload = {
        "schema_version": 1,
        "drive_project_path": existing.get("drive_project_path", DEFAULT_DRIVE_PROJECT_PATH),
        "drive_project_folder_id": existing.get("drive_project_folder_id"),
        "colab_notebook_file_id": existing.get("colab_notebook_file_id"),
        "colab_notebook_url": existing.get("colab_notebook_url"),
        "files": files_out,
    }
    write_manifest(payload)
    print(f"PASS: Built manifest with {len(files_out)}/26 files ({verified_page}/{len(page_hashes)} PAGE hashes verified).")
    return 0


def verify_manifest(raw_dir: Path) -> int:
    """Verify files in raw_dir against raw_data_manifest.json."""
    if not MANIFEST_FILE.exists():
        print(f"FAIL: Manifest not found at {MANIFEST_FILE}")
        return 1
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    entries = manifest.get("files", {})
    if not entries:
        print("FAIL: Manifest contains no file entries")
        return 1

    failures = 0
    total = len(entries)
    for rel_from_root, meta in entries.items():
        prefix = "data/raw/"
        if not rel_from_root.startswith(prefix):
            print(f"FAIL {rel_from_root}: invalid key prefix")
            failures += 1
            continue
        target = raw_dir / rel_from_root[len(prefix):]
        if not target.exists():
            print(f"FAIL {rel_from_root}: missing at {target}")
            failures += 1
            continue
        actual_size = target.stat().st_size
        if actual_size != meta["size_bytes"]:
            print(f"FAIL {rel_from_root}: size {actual_size} != {meta['size_bytes']}")
            failures += 1
            continue
        actual_hash = file_sha256(target)
        if actual_hash != meta["sha256"]:
            print(f"FAIL {rel_from_root}: sha256 {actual_hash} != {meta['sha256']}")
            failures += 1
            continue
        print(f"PASS {rel_from_root} ({actual_size} bytes)")

    passed = total - failures
    if failures:
        print(f"FAIL: {passed}/{total} files verified, {failures} failed")
        return 1
    print(f"PASS: {passed}/{total} files verified")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true", help="Scan data/raw and build manifest")
    group.add_argument("--verify", action="store_true", help="Verify raw files against manifest")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR,
        help="Raw data root directory to verify (default: data/raw)",
    )
    args = parser.parse_args()
    if args.build:
        return build_manifest()
    return verify_manifest(args.raw_dir)


if __name__ == "__main__":
    raise SystemExit(main())
