#!/usr/bin/env python3
"""List formal H36M run IDs and their recoverable artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path


def read_text(path: Path, default: str) -> str:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return default
    return value or default


def format_time(timestamp: float) -> str:
    return dt.datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")


def main() -> int:
    parser = argparse.ArgumentParser(description="Recover H36M formal-run identifiers.")
    parser.add_argument("--project", default="H36M_MCC_Baseline", help="H36M project directory")
    parser.add_argument("--limit", type=int, default=20, help="Maximum runs to display")
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    runs_root = project / "formal_occlusion_runs"
    checkpoint_root = project / "checkpoint"
    if not runs_root.is_dir():
        raise SystemExit(f"Formal run directory not found: {runs_root}")

    run_dirs = sorted(
        (path for path in runs_root.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    print("run_id\tstatus\tmodified\ttrain_logs\tsummary\tcheckpoints")
    for run_dir in run_dirs[: args.limit]:
        run_id = read_text(run_dir / "RUN_ID.txt", run_dir.name)
        status = read_text(run_dir / "status.txt", "legacy_or_unknown")
        train_logs = len(list(run_dir.glob("*.train.log")))
        summary = "yes" if list(run_dir.glob("formal_occlusion_summary_*.csv")) else "no"
        checkpoints = len(list(checkpoint_root.glob(f"*run{run_id}_*"))) if checkpoint_root.is_dir() else 0
        print(
            f"{run_id}\t{status}\t{format_time(run_dir.stat().st_mtime)}\t"
            f"{train_logs}\t{summary}\t{checkpoints}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
