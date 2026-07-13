#!/usr/bin/env python3
"""Compare two file manifests created by build_file_manifest.py."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "path" not in (reader.fieldnames or []):
            raise ValueError(f"Manifest has no path column: {path}")
        return {row["path"]: row for row in reader}


def classify(old: dict[str, str], new: dict[str, str]) -> str:
    old_hash = old.get("sha256", "")
    new_hash = new.get("sha256", "")
    if old_hash and new_hash:
        return "unchanged" if old_hash == new_hash else "modified"
    if old.get("size_bytes") != new.get("size_bytes"):
        return "modified"
    if old.get("mtime_utc") != new.get("mtime_utc"):
        return "maybe_modified"
    return "unchanged"


def compare(old_path: Path, new_path: Path) -> list[dict[str, str]]:
    old_rows = load_manifest(old_path)
    new_rows = load_manifest(new_path)
    rows: list[dict[str, str]] = []

    for path in sorted(set(old_rows) | set(new_rows)):
        old = old_rows.get(path)
        new = new_rows.get(path)
        if old is None:
            status = "added"
        elif new is None:
            status = "removed"
        else:
            status = classify(old, new)
        if status == "unchanged":
            continue
        rows.append(
            {
                "status": status,
                "path": path,
                "old_size_bytes": old.get("size_bytes", "") if old else "",
                "new_size_bytes": new.get("size_bytes", "") if new else "",
                "old_mtime_utc": old.get("mtime_utc", "") if old else "",
                "new_mtime_utc": new.get("mtime_utc", "") if new else "",
                "old_sha256": old.get("sha256", "") if old else "",
                "new_sha256": new.get("sha256", "") if new else "",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "status",
        "path",
        "old_size_bytes",
        "new_size_bytes",
        "old_mtime_utc",
        "new_mtime_utc",
        "old_sha256",
        "new_sha256",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, str]], limit: int) -> None:
    counts = {"added": 0, "removed": 0, "modified": 0, "maybe_modified": 0}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(
        "Summary: "
        + ", ".join(f"{key}={value}" for key, value in counts.items())
        + f", total_differences={len(rows)}"
    )
    for row in rows[:limit]:
        print(f"{row['status']:14} {row['path']}")
    if len(rows) > limit:
        print(f"... {len(rows) - limit} more differences not shown")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two MY-AMHGCN manifests.")
    parser.add_argument("old_manifest", help="Earlier/local manifest CSV.")
    parser.add_argument("new_manifest", help="Later/remote manifest CSV.")
    parser.add_argument("--output", default="", help="Optional difference CSV path.")
    parser.add_argument("--limit", type=int, default=80, help="Max differences to print.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = compare(Path(args.old_manifest), Path(args.new_manifest))
    print_summary(rows, args.limit)
    if args.output:
        output = Path(args.output)
        write_csv(output, rows)
        print(f"Wrote diff CSV: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
