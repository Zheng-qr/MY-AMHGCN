#!/bin/bash
#JSUB -q gpu3
#JSUB -gpgpu 1
#JSUB -n 4
#JSUB -J amhgcn_first_round
#JSUB -o first_round.%J.out
#JSUB -e first_round.%J.err

set -uo pipefail

# Runs the four previously used H36M ablation controls in one scheduler job.
# Expected remote layout:
#   ~/env_amhgcn.sh
#   ~/MY-AMHGCN/H36M_MCC_Baseline
#   ~/MY-AMHGCN/experiments/update_experiment_registry.py

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
MODES="${MODES:-baseline mirror cross centric}"
NUM_LAYERS="${NUM_LAYERS:-64}"
REVERSE_WEIGHT="${REVERSE_WEIGHT:-0}"
ITER_TOTAL="${ITER_TOTAL:-40000}"
QUEUE_NAME="${QUEUE_NAME:-gpu3}"

if [ -n "${AMHGCN_PROJECT:-}" ]; then
  PROJECT_DIR="${AMHGCN_PROJECT}"
else
  PROJECT_DIR="${HOME}/MY-AMHGCN/H36M_MCC_Baseline"
fi

REPO_ROOT="$(cd "${PROJECT_DIR}/.." && pwd)"
REGISTRY_SCRIPT="${REPO_ROOT}/experiments/update_experiment_registry.py"
REGISTRY_CSV="${REPO_ROOT}/experiments/experiment_registry.csv"
RUN_DIR="${PROJECT_DIR}/first_round_runs/${RUN_ID}"
SUMMARY_CSV="${RUN_DIR}/first_round_summary_${RUN_ID}.csv"

mkdir -p "${RUN_DIR}"

export PYTHONUNBUFFERED=1
export MPLBACKEND="${MPLBACKEND:-Agg}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

echo "=================================================="
echo "MY-AMHGCN first-round ablation rerun"
echo "Run ID: ${RUN_ID}"
echo "Modes: ${MODES}"
echo "Project: ${PROJECT_DIR}"
echo "Run dir: ${RUN_DIR}"
echo "=================================================="

if [ -f "${HOME}/env_amhgcn.sh" ]; then
  # shellcheck source=/dev/null
  source "${HOME}/env_amhgcn.sh"
else
  echo "[WARN] ${HOME}/env_amhgcn.sh not found; using current Python environment."
fi

cd "${PROJECT_DIR}" || exit 2

missing_modules=""
for module in torch numpy h5py scipy einops easydict pandas six; do
  if ! python -c "import ${module}" >/dev/null 2>&1; then
    missing_modules="${missing_modules} ${module}"
  fi
done

if [ -n "${missing_modules}" ]; then
  echo "[ENV] Missing modules:${missing_modules}"
  echo "[FATAL] Python environment check failed."
  exit 2
fi

python -c "import torch; print('[ENV] torch:', torch.__version__, 'cuda:', torch.version.cuda, 'available:', torch.cuda.is_available()); print('[ENV] gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
fi

if [ ! -f "${REGISTRY_SCRIPT}" ]; then
  echo "[WARN] Registry updater not found: ${REGISTRY_SCRIPT}"
fi

find_best_checkpoint() {
  local mode="$1"
  python - "$mode" <<'PY'
from pathlib import Path
import re
import sys

mode = sys.argv[1]
root = Path("checkpoint")
dirs = sorted(
    [p for p in root.glob(f"train_H36M_{mode}_bs256_num64_reverseweight0.0_*") if p.is_dir()],
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if not dirs:
    raise SystemExit(f"No checkpoint directory found for mode={mode}")
latest = dirs[0]
candidates = []
for path in latest.glob("*.pth"):
    match = re.search(r"iter[-_](\d+).*?AverageEror[:_]?([0-9][0-9._\-\s]+)\.pth$", path.name)
    if not match:
        continue
    values = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", match.group(2))][:8]
    if len(values) == 8:
        candidates.append((sum(values) / 8.0, -int(match.group(1)), path))
if not candidates:
    raise SystemExit(f"No parseable checkpoint found in {latest}")
print(sorted(candidates)[0][2])
PY
}

append_summary() {
  local mode="$1"
  local status="$2"
  local best_ckpt="$3"
  local test_csv="$4"
  python - "${SUMMARY_CSV}" "${mode}" "${status}" "${best_ckpt}" "${test_csv}" <<'PY'
from pathlib import Path
import csv
import sys

summary, mode, status, best_ckpt, test_csv = sys.argv[1:6]
summary_path = Path(summary)
headers = ["run_id", "mode", "status", "best_checkpoint", "avg_80ms", "avg_160ms", "avg_320ms", "avg_400ms", "avg_560ms", "avg_720ms", "avg_880ms", "avg_1000ms", "avg_mean", "test_csv"]
row = {h: "" for h in headers}
row.update({"run_id": summary_path.stem.replace("first_round_summary_", ""), "mode": mode, "status": status, "best_checkpoint": best_ckpt, "test_csv": test_csv})
csv_path = Path(test_csv)
if csv_path.exists():
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for item in reader:
            action = (item.get("") or item.get("Action") or item.get(reader.fieldnames[0]) or "").strip()
            if action == "Average":
                vals = [item.get(k, "") for k in ["80ms", "160ms", "320ms", "400ms", "560ms", "720ms", "880ms", "1000ms"]]
                for key, val in zip(headers[4:12], vals):
                    row[key] = val
                nums = [float(v) for v in vals if v]
                if nums:
                    row["avg_mean"] = f"{sum(nums) / len(nums):.3f}"
                break
write_header = not summary_path.exists()
summary_path.parent.mkdir(parents=True, exist_ok=True)
with summary_path.open("a", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=headers)
    if write_header:
        writer.writeheader()
    writer.writerow(row)
PY
}

update_registry() {
  local experiment_id="$1"
  local mode="$2"
  local status="$3"
  local train_cmd="$4"
  local mode_log="$5"
  local best_ckpt="$6"
  local test_csv="$7"
  local checkpoint_dir=""

  if [ ! -f "${REGISTRY_SCRIPT}" ]; then
    return 0
  fi

  if [ -n "${best_ckpt}" ]; then
    checkpoint_dir="$(dirname "${best_ckpt}")"
  fi

  python "${REGISTRY_SCRIPT}" \
    --registry "${REGISTRY_CSV}" \
    --experiment-id "${experiment_id}" \
    --dataset H36M \
    --stage train \
    --status "${status}" \
    --purpose "First-round rerun of ${mode} H36M ablation control." \
    --train-command "${train_cmd}" \
    --queue "${QUEUE_NAME}" \
    --out-log "${mode_log}" \
    --err-log "" \
    --checkpoint-dir "${checkpoint_dir}" \
    --test-csv "${test_csv}" \
    --tensorboard-path "runs" \
    --code-change-summary "No training/model code changes; automated rerun wrapper only." \
    --assumptions "Single GPU JSUB job; env loaded from ~/env_amhgcn.sh; sequential four-mode rerun." \
    --valid-for-comparison tbd \
    --paper-candidate tbd \
    --next-action "Review logs and summary CSV after job completion." || true
}

run_mode() {
  local mode="$1"
  local experiment_id="h36m_${mode}_num${NUM_LAYERS}_rw${REVERSE_WEIGHT}_iter${ITER_TOTAL}_rerun_${RUN_ID}"
  local train_cmd="python -u train_H36M.py --ablation-mode ${mode} --num ${NUM_LAYERS} --reverse_weight ${REVERSE_WEIGHT} --iter ${ITER_TOTAL}"
  local mode_log="${RUN_DIR}/${mode}.train.log"
  local eval_log="${RUN_DIR}/${mode}.eval.log"
  local best_ckpt=""
  local test_csv="${PROJECT_DIR}/test_results_detailed_${mode}.csv"

  echo
  echo "=================================================="
  echo "[START] mode=${mode}"
  echo "[CMD] ${train_cmd}"
  echo "=================================================="

  if [ -f "${REGISTRY_SCRIPT}" ]; then
    python "${REGISTRY_SCRIPT}" \
      --registry "${REGISTRY_CSV}" \
      --experiment-id "${experiment_id}" \
      --dataset H36M \
      --stage train \
      --status running \
      --purpose "First-round rerun of ${mode} H36M ablation control." \
      --train-command "${train_cmd}" \
      --queue "${QUEUE_NAME}" \
      --code-change-summary "No training/model code changes; automated rerun wrapper only." \
      --assumptions "Single GPU JSUB job; env loaded from ~/env_amhgcn.sh; sequential four-mode rerun." \
      --valid-for-comparison tbd \
      --paper-candidate tbd || true
  fi

  if ! python -u train_H36M.py --ablation-mode "${mode}" --num "${NUM_LAYERS}" --reverse_weight "${REVERSE_WEIGHT}" --iter "${ITER_TOTAL}" 2>&1 | tee "${mode_log}"; then
    echo "[FAIL] Training failed for mode=${mode}. See ${mode_log}"
    append_summary "${mode}" "failed_train" "" ""
    update_registry "${experiment_id}" "${mode}" "failed" "${train_cmd}" "${mode_log}" "" ""
    return 1
  fi

  best_ckpt="$(find_best_checkpoint "${mode}")"
  if [ -z "${best_ckpt}" ] || [ ! -f "${best_ckpt}" ]; then
    echo "[FAIL] Could not find best checkpoint for mode=${mode}."
    append_summary "${mode}" "failed_no_checkpoint" "" ""
    update_registry "${experiment_id}" "${mode}" "failed" "${train_cmd}" "${mode_log}" "" ""
    return 1
  fi

  echo "[BEST] ${best_ckpt}"
  echo "[EVAL] python -u test_H36M.py --ablation-mode ${mode} --model-pth ${best_ckpt}"
  if ! python -u test_H36M.py --ablation-mode "${mode}" --model-pth "${best_ckpt}" 2>&1 | tee "${eval_log}"; then
    echo "[FAIL] Evaluation failed for mode=${mode}. See ${eval_log}"
    append_summary "${mode}" "failed_eval" "${best_ckpt}" ""
    update_registry "${experiment_id}" "${mode}" "failed" "${train_cmd}" "${mode_log}" "${best_ckpt}" ""
    return 1
  fi

  append_summary "${mode}" "success" "${best_ckpt}" "${test_csv}"
  update_registry "${experiment_id}" "${mode}" "success" "${train_cmd}" "${mode_log}" "${best_ckpt}" "${test_csv}"
  echo "[DONE] mode=${mode}"
  return 0
}

FAILED=0
for mode in ${MODES}; do
  if ! run_mode "${mode}"; then
    FAILED=1
  fi
done

echo
echo "=================================================="
echo "First-round run complete"
echo "Summary: ${SUMMARY_CSV}"
if [ -f "${SUMMARY_CSV}" ]; then
  cat "${SUMMARY_CSV}"
fi
echo "=================================================="

exit "${FAILED}"
