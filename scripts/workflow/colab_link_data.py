"""Link Google Drive raw data into data/raw/ and cache heavy HDF5 files on Colab SSD."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LOCAL_RAW = ROOT / "data" / "raw"
DEFAULT_DRIVE_RAW = Path("/content/drive/MyDrive/Projects/GO_AI/data/raw")
DEFAULT_CACHE_DIR = Path("/content/local_cache")


def should_cache(rel_posix: str, filename: str, cache_targets: set[str]) -> bool:
    """Return True if a raw file matches --cache-files by relative path or basename."""
    return rel_posix in cache_targets or filename in cache_targets


def ensure_cached(src: Path, dst: Path) -> bool:
    """Copy src to dst on local SSD unless dst already has the same byte size."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_size = src.stat().st_size
    if dst.exists() and dst.stat().st_size == src_size:
        return False
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return True


def link_file(target: Path, source: Path) -> None:
    """Create or update a symlink at target pointing to source without touching real files."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() == source.resolve():
            return
        target.unlink()
    elif target.exists():
        raise FileExistsError(
            f"Refusing to overwrite regular local file {target}. "
            "Remove or back up local data/raw files before symlinking."
        )
    os.symlink(source, target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-raw",
        type=Path,
        default=DEFAULT_DRIVE_RAW,
        help=f"Mounted Drive raw data root (default: {DEFAULT_DRIVE_RAW})",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Local SSD cache directory (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--cache-files",
        nargs="*",
        default=["ingame_statistics.h5"],
        help="Filenames or relative paths under data/raw to copy to local SSD",
    )
    args = parser.parse_args()

    drive_raw: Path = args.drive_raw
    if not drive_raw.exists() or not drive_raw.is_dir():
        raise FileNotFoundError(f"Drive raw directory not found: {drive_raw}")

    cache_targets = {item.strip().replace("\\", "/") for item in args.cache_files if item.strip()}
    files = sorted(p for p in drive_raw.rglob("*") if p.is_file() and p.name != ".gitkeep")
    if not files:
        raise RuntimeError(f"No files found under {drive_raw}")

    linked_count = 0
    cached_files: list[tuple[str, int, bool]] = []

    for src in files:
        rel = src.relative_to(drive_raw)
        rel_posix = rel.as_posix()
        target = LOCAL_RAW / rel
        if should_cache(rel_posix, src.name, cache_targets):
            cached_path = args.cache_dir / rel
            copied = ensure_cached(src, cached_path)
            link_file(target, cached_path)
            cached_files.append((rel_posix, src.stat().st_size, copied))
        else:
            link_file(target, src)
        linked_count += 1

    print(f"Linked {linked_count} files from {drive_raw} into {LOCAL_RAW}")
    if cached_files:
        print("Local SSD cached files:")
        for rel_posix, size_bytes, copied in cached_files:
            status = "copied" if copied else "reused"
            size_mb = size_bytes / (1024 * 1024)
            print(f"  - {rel_posix} ({size_mb:.1f} MB, {status})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
