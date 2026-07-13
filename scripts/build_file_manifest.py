#!/usr/bin/env python3
"""Create a reproducible file manifest for local/HPC sync checks."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fnmatch
import hashlib
import os
import socket
from pathlib import Path


BASE_EXCLUDES = [
    ".git/**",
    ".agents/**",
    ".codex/**",
    "%SystemDrive%/**",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/.DS_Store",
]

RUNTIME_EXCLUDES = [
    "cross/**",
    "mirror/**",
    "temp/**",
    "transfer_manifests/*.csv",
    "**/datasets/**",
    "**/results/**",
    "**/vis_results/**",
    "**/runs/**",
    "**/check_points/**",
    "**/checkpoint/**",
    "**/checkpoints/**",
    "**/formal_occlusion_runs/**",
    "**/validation_profile_runs/**",
    "**/step_profile_runs/**",
    "**/occlusion_smoke_runs/**",
    "**/platform_probe_runs/**",
    "**/events.out.tfevents.*",
    "**/*.pth",
]

PROFILES = {
    "source": {
        "includes": [
            "**/*.py",
            "**/*.sh",
            "**/*.ps1",
            "**/*.md",
            "**/*.csv",
            "**/*.json",
            "**/*.yaml",
            "**/*.yml",
            "**/*.txt",
            ".gitattributes",
            ".gitignore",
        ],
        "excludes": BASE_EXCLUDES + RUNTIME_EXCLUDES,
    },
    "results": {
        "includes": [
            "**/*.csv",
            "**/*.xlsx",
            "**/*.md",
            "**/*.txt",
            "**/*.log",
            "**/*.out",
            "**/*.err",
            "**/*.png",
        ],
        "excludes": BASE_EXCLUDES,
    },
    "all": {
        "includes": ["**/*"],
        "excludes": BASE_EXCLUDES,
    },
}


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def safe_host() -> str:
    raw = socket.gethostname() or "host"
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)


def norm_rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def matches_any(rel_path: str, patterns: list[str]) -> bool:
    name = rel_path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(rel_path, pattern) or fnmatch.fnmatch(name, pattern) for pattern in patterns)


def sha256_file(path: Path, max_size_bytes: int) -> tuple[str, str]:
    size = path.stat().st_size
    if size > max_size_bytes:
        return "", "skipped_large"

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest(), "ok"


def iter_files(root: Path, includes: list[str], excludes: list[str]) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = norm_rel(path, root)
        if matches_any(rel, excludes):
            continue
        if not matches_any(rel, includes):
            continue
        files.append(path)
    return sorted(files, key=lambda p: norm_rel(p, root).lower())


def default_output(root: Path, profile: str, generated_at: dt.datetime) -> Path:
    stamp = generated_at.strftime("%Y%m%d_%H%M%S")
    return root / "transfer_manifests" / f"manifest_{profile}_{safe_host()}_{stamp}.csv"


def build_manifest(args: argparse.Namespace) -> Path:
    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root does not exist: {root}")

    profile = PROFILES[args.profile]
    includes = list(profile["includes"])
    excludes = list(profile["excludes"])
    includes.extend(args.include or [])
    excludes.extend(args.exclude or [])

    generated_at = utc_now()
    output = Path(args.output).expanduser() if args.output else default_output(root, args.profile, generated_at)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)

    max_size_bytes = int(args.max_size_mb * 1024 * 1024)
    manifest_id = output.stem
    rows = []
    for path in iter_files(root, includes, excludes):
        stat = path.stat()
        sha256, hash_status = sha256_file(path, max_size_bytes)
        rows.append(
            {
                "manifest_id": manifest_id,
                "generated_at_utc": generated_at.isoformat(timespec="seconds"),
                "host": safe_host(),
                "profile": args.profile,
                "root": str(root),
                "path": norm_rel(path, root),
                "size_bytes": str(stat.st_size),
                "mtime_utc": dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc).isoformat(timespec="seconds"),
                "sha256": sha256,
                "hash_status": hash_status,
            }
        )

    fieldnames = [
        "manifest_id",
        "generated_at_utc",
        "host",
        "profile",
        "root",
        "path",
        "size_bytes",
        "mtime_utc",
        "sha256",
        "hash_status",
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ok_hashes = sum(1 for row in rows if row["hash_status"] == "ok")
    skipped = sum(1 for row in rows if row["hash_status"] != "ok")
    print(f"Wrote manifest: {output}")
    print(f"Files: {len(rows)}; hashed: {ok_hashes}; skipped_large: {skipped}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a MY-AMHGCN file manifest.")
    parser.add_argument("--root", default=".", help="Project root to scan.")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="source")
    parser.add_argument("--output", default="", help="Output CSV path. Defaults to transfer_manifests/.")
    parser.add_argument("--max-size-mb", type=float, default=200.0, help="Do not hash files larger than this.")
    parser.add_argument("--include", action="append", default=[], help="Extra glob include pattern.")
    parser.add_argument("--exclude", action="append", default=[], help="Extra glob exclude pattern.")
    return parser.parse_args()


def main() -> int:
    build_manifest(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
