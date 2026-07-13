#!/usr/bin/env python3
"""
Semi-automatic experiment registry updater for MY-AMHGCN.

This script is intentionally standard-library only so it can run on the
offline HPC login node or inside a job environment.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import os
import re
import shlex
from pathlib import Path


HEADERS = [
    "experiment_id", "date", "dataset", "stage", "status", "purpose",
    "ablation_mode", "num_layers", "reverse_weight", "iter_total",
    "batch_size", "extra_args", "train_command",
    "job_id", "queue", "gpu_type", "start_time", "end_time", "runtime",
    "out_log", "err_log",
    "best_iter", "avg_80ms", "avg_160ms", "avg_320ms", "avg_400ms",
    "avg_560ms", "avg_720ms", "avg_880ms", "avg_1000ms", "avg_mean",
    "checkpoint_path", "test_csv_path", "tensorboard_path",
    "code_change_summary", "assumptions", "exception_notes",
    "valid_for_comparison", "paper_candidate", "conclusion", "next_action",
]

MANUAL_FIELDS = {
    "purpose", "code_change_summary", "assumptions", "exception_notes",
    "valid_for_comparison", "paper_candidate", "conclusion", "next_action",
}

TIME_KEYS = [
    "avg_80ms", "avg_160ms", "avg_320ms", "avg_400ms",
    "avg_560ms", "avg_720ms", "avg_880ms", "avg_1000ms",
]

GPU_BY_QUEUE = {"gpu1": "A40", "gpu2": "A30", "gpu3": "A100", "gpu4": "A100"}

CRITICAL_ERR_RE = re.compile(
    r"Traceback|ModuleNotFoundError|FileNotFoundError|IndentationError|"
    r"RuntimeError|CUDA error|No such file or directory|Killed|"
    r"Conda[A-Za-z]*Error|Exited with exit code\s+[1-9]\d*",
    re.IGNORECASE,
)


def read_text(path: str) -> str:
    if not path:
        return ""
    p = Path(path).expanduser()
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8", errors="replace")


def parse_time(value: str) -> dt.datetime | None:
    value = value.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%b %d %H:%M", "%Y/%m/%d %H:%M:%S"):
        try:
            parsed = dt.datetime.strptime(value, fmt)
            if parsed.year == 1900:
                parsed = parsed.replace(year=dt.date.today().year)
            return parsed
        except ValueError:
            continue
    return None


def runtime(start: str, end: str) -> str:
    start_dt = parse_time(start)
    end_dt = parse_time(end)
    if not start_dt or not end_dt:
        return ""
    seconds = int((end_dt - start_dt).total_seconds())
    if seconds < 0:
        return ""
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def parse_train_command(command: str) -> dict[str, str]:
    result = {
        "train_command": command,
        "ablation_mode": "",
        "num_layers": "",
        "reverse_weight": "",
        "iter_total": "",
        "batch_size": "",
        "extra_args": "",
    }
    if not command:
        return result
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()

    mapping = {
        "--ablation-mode": "ablation_mode",
        "--num": "num_layers",
        "--reverse_weight": "reverse_weight",
        "--iter": "iter_total",
        "--batch-size": "batch_size",
        "--batch_size": "batch_size",
    }
    consumed: set[int] = set()
    for i, token in enumerate(tokens):
        if token in mapping and i + 1 < len(tokens):
            result[mapping[token]] = tokens[i + 1]
            consumed.update({i, i + 1})
        elif token.startswith("--") and "=" in token:
            key, value = token.split("=", 1)
            if key in mapping:
                result[mapping[key]] = value
                consumed.add(i)

    extras = []
    for i, token in enumerate(tokens):
        if i in consumed:
            continue
        if token in {"python", "python3", "train_H36M.py"}:
            continue
        if token.endswith("/train_H36M.py") or token.endswith("\\train_H36M.py"):
            continue
        if token in mapping:
            continue
        extras.append(token)
    result["extra_args"] = " ".join(extras)
    return result


def parse_log(out_text: str, err_text: str, fallback_job_id: str) -> dict[str, str]:
    text = out_text + "\n" + err_text
    result = {
        "job_id": fallback_job_id,
        "queue": "",
        "gpu_type": "",
        "start_time": "",
        "end_time": "",
        "runtime": "",
        "status": "",
    }
    match = re.search(r"Subject:\s+Job\s+(\d+):", text)
    if match:
        result["job_id"] = match.group(1)
    match = re.search(r"in queue <([^>]+)>", text)
    if match:
        result["queue"] = match.group(1)
        result["gpu_type"] = GPU_BY_QUEUE.get(result["queue"], "")
    match = re.search(r"Started at\s+([0-9-]+\s+[0-9:]+)", text)
    if match:
        result["start_time"] = match.group(1)
    match = re.search(r"Results reported at\s+([0-9-]+\s+[0-9:]+)", text)
    if match:
        result["end_time"] = match.group(1)
    result["runtime"] = runtime(result["start_time"], result["end_time"])

    if CRITICAL_ERR_RE.search(err_text) or re.search(r"Exited with exit code\s+[1-9]\d*", text):
        result["status"] = "failed"
    elif err_text.strip():
        result["status"] = "warning"
    elif "Successfully completed" in text or "Subject:" in text and "Done" in text:
        result["status"] = "success"
    elif fallback_job_id:
        result["status"] = "submitted"
    else:
        result["status"] = "planned"
    return result


def parse_config_from_log(out_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    patterns = {
        "batch_size": r"batch_size\s*:\s*([0-9]+)",
        "ablation_mode": r"ablation_mode\s*:\s*([A-Za-z0-9_-]+)",
        "reverse_weight": r"reverse_weight\s*:\s*([0-9.eE+-]+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, out_text)
        if match:
            result[key] = match.group(1)
    match = re.search(r"motion_mlp\s*:\s*\{[^}]*'num_layers':\s*([0-9]+)", out_text)
    if match:
        result["num_layers"] = match.group(1)
    return result


def checkpoint_summary(path_text: str) -> dict[str, str]:
    if not path_text:
        return {}
    root = Path(path_text).expanduser()
    if not root.exists():
        return {}
    files = [root] if root.is_file() else [Path(p) for p in glob.glob(str(root / "**" / "*.pth"), recursive=True)]
    candidates = []
    for path in files:
        match = re.search(r"iter[-_](\d+).*?AverageEror[:_]?([0-9][0-9._\-\s]+)\.pth$", path.name)
        if not match:
            continue
        values = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", match.group(2))][:8]
        if len(values) != 8:
            continue
        candidates.append((sum(values) / 8.0, -int(match.group(1)), path, match.group(1), values))
    if not candidates:
        return {}
    mean_value, _neg_iter, path, best_iter, values = sorted(candidates)[0]
    result = {"best_iter": best_iter, "checkpoint_path": str(path), "avg_mean": f"{mean_value:.3f}"}
    for key, value in zip(TIME_KEYS, values):
        result[key] = f"{value:.3f}"
    return result


def maybe_find_test_csv(test_csv: str, ablation_mode: str) -> str:
    if test_csv:
        return test_csv
    if not ablation_mode:
        return ""
    matches = glob.glob(f"**/test_results_detailed_{ablation_mode}.csv", recursive=True)
    return matches[0] if matches else ""


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [{header: row.get(header, "") for header in HEADERS} for row in csv.DictReader(handle)]


def save_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS)
        writer.writeheader()
        for row in rows:
            writer.writerow({header: row.get(header, "") for header in HEADERS})


def write_note(path: Path, row: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    path.write_text(
        f"""# {row['experiment_id']}

## Purpose
{row.get('purpose') or 'TODO'}

## Setup
- Dataset: {row.get('dataset', '')}
- Stage: {row.get('stage', '')}
- Command: `{row.get('train_command', '')}`
- Job ID: {row.get('job_id', '')}
- Logs: `{row.get('out_log', '')}`, `{row.get('err_log', '')}`

## Result
- Status: {row.get('status', '')}
- Best checkpoint: `{row.get('checkpoint_path', '')}`
- Average errors: {', '.join(row.get(key, '') for key in TIME_KEYS)}

## Review
- Code change summary:
- Unexpected issues:
- Comparison with previous experiment:
- Conclusion:
- Next action:
""",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Update MY-AMHGCN experiment registry.")
    parser.add_argument("--registry", default="experiments/experiment_registry.csv")
    parser.add_argument("--notes-dir", default="")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--dataset", default="H36M")
    parser.add_argument("--stage", default="train")
    parser.add_argument("--status", default="")
    parser.add_argument("--purpose", default="")
    parser.add_argument("--train-cmd", "--train-command", dest="train_cmd", default="")
    parser.add_argument("--job-id", default="")
    parser.add_argument("--queue", default="")
    parser.add_argument("--gpu-type", default="")
    parser.add_argument("--out-log", default="")
    parser.add_argument("--err-log", default="")
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--test-csv", default="")
    parser.add_argument("--tensorboard-path", default="")
    parser.add_argument("--code-change-summary", default="")
    parser.add_argument("--assumptions", default="")
    parser.add_argument("--exception-notes", default="")
    parser.add_argument("--valid-for-comparison", default="")
    parser.add_argument("--paper-candidate", default="")
    parser.add_argument("--conclusion", default="")
    parser.add_argument("--next-action", default="")
    args = parser.parse_args()

    out_text = read_text(args.out_log)
    err_text = read_text(args.err_log)
    row = {header: "" for header in HEADERS}
    row.update({
        "experiment_id": args.experiment_id,
        "date": dt.date.today().isoformat(),
        "dataset": args.dataset,
        "stage": args.stage,
        "status": args.status,
        "purpose": args.purpose,
        "queue": args.queue,
        "gpu_type": args.gpu_type,
        "out_log": args.out_log,
        "err_log": args.err_log,
        "tensorboard_path": args.tensorboard_path,
        "code_change_summary": args.code_change_summary,
        "assumptions": args.assumptions,
        "exception_notes": args.exception_notes,
        "valid_for_comparison": args.valid_for_comparison,
        "paper_candidate": args.paper_candidate,
        "conclusion": args.conclusion,
        "next_action": args.next_action,
    })
    for source in (
        parse_train_command(args.train_cmd),
        parse_config_from_log(out_text),
        parse_log(out_text, err_text, args.job_id),
        checkpoint_summary(args.checkpoint_dir),
    ):
        for key, value in source.items():
            if value:
                row[key] = value
    if args.status:
        row["status"] = args.status
    if args.queue:
        row["queue"] = args.queue
        row["gpu_type"] = args.gpu_type or GPU_BY_QUEUE.get(args.queue, row.get("gpu_type", ""))
    elif args.gpu_type:
        row["gpu_type"] = args.gpu_type
    row["test_csv_path"] = maybe_find_test_csv(args.test_csv, row.get("ablation_mode", ""))
    if row["checkpoint_path"] and row["status"] in {"", "planned", "submitted"}:
        row["status"] = "success"

    registry = Path(args.registry)
    rows = load_rows(registry)
    for idx, existing in enumerate(rows):
        if existing.get("experiment_id") == args.experiment_id:
            merged = dict(existing)
            for key, value in row.items():
                if not value:
                    continue
                if key in MANUAL_FIELDS and existing.get(key) and not getattr(args, key, ""):
                    continue
                merged[key] = value
            rows[idx] = merged
            row = merged
            break
    else:
        rows.append(row)

    save_rows(registry, rows)
    notes_dir = Path(args.notes_dir) if args.notes_dir else registry.parent / "notes"
    write_note(notes_dir / f"{args.experiment_id}.md", row)
    print(f"Updated: {registry}")
    print(f"Experiment: {row['experiment_id']}")
    print(f"Status: {row['status']}")
    if row["checkpoint_path"]:
        print(f"Best checkpoint: {row['checkpoint_path']}")
        print("Average errors:", " ".join(row.get(key, "") for key in TIME_KEYS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
