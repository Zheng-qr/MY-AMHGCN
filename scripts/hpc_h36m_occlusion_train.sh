#!/usr/bin/env bash

# Full H36M 22-joint limb-occlusion experiment.
# Runs baseline/original x left_hand/right_hand/left_leg/right_leg sequentially.

set -uo pipefail

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
MODES="${MODES:-baseline original}"
PARTS="${PARTS:-left_hand right_hand left_leg right_leg}"
NUM_LAYERS="${NUM_LAYERS:-64}"
REVERSE_WEIGHT="${REVERSE_WEIGHT:-0}"
ITER_TOTAL="${ITER_TOTAL:-40000}"
BATCH_SIZE="${BATCH_SIZE:-256}"
QUEUE_NAME="${QUEUE_NAME:-direct_server}"
STOP_ON_FAILURE="${STOP_ON_FAILURE:-1}"

if [[ ! "${RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "[FATAL] Invalid RUN_ID: ${RUN_ID}"
  exit 2
fi

if [ -n "${AMHGCN_PROJECT:-}" ]; then
  PROJECT_DIR="${AMHGCN_PROJECT}"
elif [ -f "${PWD}/train_H36M.py" ]; then
  # Direct shell runs normally start in the project directory. Prefer that
  # checkout over an older path embedded in a shared environment helper.
  PROJECT_DIR="${PWD}"
else
  PROJECT_DIR="${HOME}/MY-AMHGCN/H36M_MCC_Baseline"
fi

REPO_ROOT="$(cd "${PROJECT_DIR}/.." && pwd)"
REGISTRY_SCRIPT="${REPO_ROOT}/experiments/update_experiment_registry.py"
REGISTRY_CSV="${REPO_ROOT}/experiments/experiment_registry.csv"
RUN_DIR="${PROJECT_DIR}/formal_occlusion_runs/${RUN_ID}"
SUMMARY_CSV="${RUN_DIR}/formal_occlusion_summary_${RUN_ID}.csv"

mkdir -p "${RUN_DIR}"
printf '%s\n' "${RUN_ID}" > "${RUN_DIR}/RUN_ID.txt"
printf '%s\n' "${RUN_ID}" > "${PROJECT_DIR}/formal_occlusion_runs/latest_run_id.txt"
printf '%s\n' "running" > "${RUN_DIR}/status.txt"

export PYTHONUNBUFFERED=1
export MPLBACKEND="${MPLBACKEND:-Agg}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

echo "=================================================="
echo "MY-AMHGCN full H36M 22-joint limb-occlusion training"
echo "Run ID: ${RUN_ID}"
echo "Modes: ${MODES}"
echo "Parts: ${PARTS}"
echo "Iterations per run: ${ITER_TOTAL}"
echo "Batch size: ${BATCH_SIZE}"
echo "Project: ${PROJECT_DIR}"
echo "Run directory: ${RUN_DIR}"
echo "=================================================="

if [ -f "${HOME}/env_amhgcn.sh" ]; then
  # shellcheck source=/dev/null
  source "${HOME}/env_amhgcn.sh"
else
  echo "[WARN] ${HOME}/env_amhgcn.sh not found; using the current Python environment."
fi

cd "${PROJECT_DIR}" || exit 2
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

missing_modules=""
for module in torch numpy h5py scipy einops easydict pandas six; do
  if ! python -c "import ${module}" >/dev/null 2>&1; then
    missing_modules="${missing_modules} ${module}"
  fi
done
if [ -n "${missing_modules}" ]; then
  echo "[FATAL] Missing Python modules:${missing_modules}"
  exit 2
fi

python -c "import torch; print('[ENV] torch:', torch.__version__, 'cuda:', torch.version.cuda, 'available:', torch.cuda.is_available()); print('[ENV] gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
fi

find_best_checkpoint() {
  local mode="$1"
  local part="$2"
  python - "${mode}" "${part}" "${BATCH_SIZE}" "${NUM_LAYERS}" "${RUN_ID}" <<'PY'
from pathlib import Path
import re
import sys

mode, part, batch_size, num_layers, run_id = sys.argv[1:]
root = Path("checkpoint")
pattern = f"train_H36M_{mode}_occ_{part}_bs{batch_size}_num{num_layers}_reverseweight*_run{run_id}_*"
dirs = sorted(
    [path for path in root.glob(pattern) if path.is_dir()],
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)
if not dirs:
    raise SystemExit(f"No checkpoint directory found for mode={mode}, part={part}")

latest = dirs[0]
candidates = []
for path in latest.glob("*.pth"):
    match = re.search(r"iter[-_](\d+).*?AverageEror[:_]?([0-9][0-9._\-\s]+)\.pth$", path.name)
    if not match:
        continue
    values = [float(value) for value in re.findall(r"\d+(?:\.\d+)?", match.group(2))][:8]
    if len(values) == 8:
        candidates.append((sum(values) / 8.0, -int(match.group(1)), path))
if not candidates:
    raise SystemExit(f"No parseable checkpoint found in {latest}")
print(sorted(candidates)[0][2])
PY
}

append_summary() {
  local mode="$1"
  local part="$2"
  local evaluation="$3"
  local status="$4"
  local best_ckpt="$5"
  local test_csv="$6"
  python - "${SUMMARY_CSV}" "${mode}" "${part}" "${evaluation}" "${status}" "${best_ckpt}" "${test_csv}" <<'PY'
from pathlib import Path
import csv
import sys

summary, mode, part, evaluation, status, best_ckpt, test_csv = sys.argv[1:8]
headers = [
    "run_id", "ablation_mode", "occlusion_part", "evaluation", "status", "best_checkpoint",
    "avg_80ms", "avg_160ms", "avg_320ms", "avg_400ms", "avg_560ms",
    "avg_720ms", "avg_880ms", "avg_1000ms", "avg_mean", "test_csv",
]
row = {header: "" for header in headers}
row.update({
    "run_id": Path(summary).stem.replace("formal_occlusion_summary_", ""),
    "ablation_mode": mode,
    "occlusion_part": part,
    "evaluation": evaluation,
    "status": status,
    "best_checkpoint": best_ckpt,
    "test_csv": test_csv,
})
csv_path = Path(test_csv)
if csv_path.exists():
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for item in reader:
            label = (item.get("") or item.get("Action") or item.get(reader.fieldnames[0]) or "").strip()
            if label == "Average":
                values = [item.get(key, "") for key in ["80ms", "160ms", "320ms", "400ms", "560ms", "720ms", "880ms", "1000ms"]]
                for key, value in zip(headers[6:14], values):
                    row[key] = value
                numeric_values = [float(value) for value in values if value]
                if numeric_values:
                    row["avg_mean"] = f"{sum(numeric_values) / len(numeric_values):.3f}"
                break
write_header = not Path(summary).exists()
Path(summary).parent.mkdir(parents=True, exist_ok=True)
with Path(summary).open("a", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=headers)
    if write_header:
        writer.writeheader()
    writer.writerow(row)
PY
}

EVAL_RESULT_CSV=""

run_evaluation() {
  local mode="$1"
  local train_part="$2"
  local evaluation="$3"
  local eval_part="$4"
  local best_ckpt="$5"
  local key="${mode}_occ_${train_part}_${evaluation}"
  local eval_log="${RUN_DIR}/${key}.eval.log"
  local project_csv="${PROJECT_DIR}/test_results_detailed_${mode}_occ_${eval_part}.csv"
  local result_csv="${RUN_DIR}/${key}.test_results.csv"

  EVAL_RESULT_CSV=""
  echo "[EVAL] ${evaluation}: python -u test_H36M.py --ablation-mode ${mode} --occlusion-part ${eval_part} --model-pth ${best_ckpt}"
  if ! python -u test_H36M.py \
    --ablation-mode "${mode}" \
    --occlusion-part "${eval_part}" \
    --model-pth "${best_ckpt}" 2>&1 | tee "${eval_log}"; then
    echo "[FAIL] ${evaluation} evaluation failed for ${mode}_occ_${train_part}."
    return 1
  fi

  if [ ! -f "${project_csv}" ]; then
    echo "[FAIL] Expected ${evaluation} evaluation CSV was not created: ${project_csv}"
    return 1
  fi
  mv -f "${project_csv}" "${result_csv}"
  EVAL_RESULT_CSV="${result_csv}"
  return 0
}

update_registry() {
  local experiment_id="$1"
  local mode="$2"
  local part="$3"
  local status="$4"
  local train_cmd="$5"
  local train_log="$6"
  local best_ckpt="$7"
  local test_csv="$8"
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
    --purpose "Full H36M 22-joint ${part} occlusion training for ${mode}." \
    --train-command "${train_cmd}" \
    --queue "${QUEUE_NAME}" \
    --out-log "${train_log}" \
    --err-log "" \
    --checkpoint-dir "${checkpoint_dir}" \
    --test-csv "${test_csv}" \
    --tensorboard-path "${PROJECT_DIR}/runs" \
    --code-change-summary "H36M 22-joint input occlusion; train each mode and limb independently." \
    --assumptions "One A100 job runs baseline/original x four limb occlusions sequentially; full ${ITER_TOTAL}-iteration training and full evaluation." \
    --valid-for-comparison tbd \
    --paper-candidate tbd \
    --next-action "Review the per-run log, best checkpoint, detailed CSV, and summary CSV." || true
}

run_experiment() {
  local mode="$1"
  local part="$2"
  local key="${mode}_occ_${part}"
  local experiment_id="h36m_${key}_num${NUM_LAYERS}_rw${REVERSE_WEIGHT}_iter${ITER_TOTAL}_${RUN_ID}"
  local train_cmd="python -u train_H36M.py --run-id ${RUN_ID} --ablation-mode ${mode} --num ${NUM_LAYERS} --reverse_weight ${REVERSE_WEIGHT} --iter ${ITER_TOTAL} --batch-size ${BATCH_SIZE} --occlusion-part ${part}"
  local train_log="${RUN_DIR}/${key}.train.log"
  local best_ckpt=""
  local clean_csv=""
  local occluded_csv=""

  echo
  echo "=================================================="
  echo "[START] ${key}"
  echo "[TRAIN] ${train_cmd}"
  echo "=================================================="

  update_registry "${experiment_id}" "${mode}" "${part}" running "${train_cmd}" "${train_log}" "" ""

  if ! python -u train_H36M.py \
    --run-id "${RUN_ID}" \
    --ablation-mode "${mode}" \
    --num "${NUM_LAYERS}" \
    --reverse_weight "${REVERSE_WEIGHT}" \
    --iter "${ITER_TOTAL}" \
    --batch-size "${BATCH_SIZE}" \
    --occlusion-part "${part}" 2>&1 | tee "${train_log}"; then
    echo "[FAIL] Training failed for ${key}."
    append_summary "${mode}" "${part}" not_run failed_train "" ""
    update_registry "${experiment_id}" "${mode}" "${part}" failed "${train_cmd}" "${train_log}" "" ""
    return 1
  fi

  if ! best_ckpt="$(find_best_checkpoint "${mode}" "${part}")"; then
    echo "[FAIL] No checkpoint found for ${key}."
    append_summary "${mode}" "${part}" not_run failed_no_checkpoint "" ""
    update_registry "${experiment_id}" "${mode}" "${part}" failed "${train_cmd}" "${train_log}" "" ""
    return 1
  fi
  echo "[BEST] ${best_ckpt}"

  if ! run_evaluation "${mode}" "${part}" clean none "${best_ckpt}"; then
    append_summary "${mode}" "${part}" clean failed_eval "${best_ckpt}" ""
    update_registry "${experiment_id}" "${mode}" "${part}" failed "${train_cmd}" "${train_log}" "${best_ckpt}" ""
    return 1
  fi
  clean_csv="${EVAL_RESULT_CSV}"

  if ! run_evaluation "${mode}" "${part}" occluded "${part}" "${best_ckpt}"; then
    append_summary "${mode}" "${part}" clean success "${best_ckpt}" "${clean_csv}"
    append_summary "${mode}" "${part}" occluded failed_eval "${best_ckpt}" ""
    update_registry "${experiment_id}" "${mode}" "${part}" failed "${train_cmd}" "${train_log}" "${best_ckpt}" "${clean_csv}"
    return 1
  fi
  occluded_csv="${EVAL_RESULT_CSV}"

  append_summary "${mode}" "${part}" clean success "${best_ckpt}" "${clean_csv}"
  append_summary "${mode}" "${part}" occluded success "${best_ckpt}" "${occluded_csv}"
  update_registry "${experiment_id}" "${mode}" "${part}" success "${train_cmd}" "${train_log}" "${best_ckpt}" "${clean_csv};${occluded_csv}"
  echo "[DONE] ${key}"
}

FAILED=0
for mode in ${MODES}; do
  for part in ${PARTS}; do
    if ! run_experiment "${mode}" "${part}"; then
      FAILED=1
      if [ "${STOP_ON_FAILURE}" = "1" ]; then
        echo "[FATAL] Stopping after failed run: ${mode}_occ_${part}"
        printf '%s\n' "failed:${mode}_occ_${part}" > "${RUN_DIR}/status.txt"
        exit 1
      fi
    fi
  done
done

echo
echo "=================================================="
echo "Full occlusion training complete"
echo "Summary: ${SUMMARY_CSV}"
if [ -f "${SUMMARY_CSV}" ]; then
  cat "${SUMMARY_CSV}"
fi
echo "=================================================="

if [ "${FAILED}" -eq 0 ]; then
  printf '%s\n' "success" > "${RUN_DIR}/status.txt"
else
  printf '%s\n' "completed_with_failures" > "${RUN_DIR}/status.txt"
fi

exit "${FAILED}"
