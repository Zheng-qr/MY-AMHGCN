#!/bin/bash
#JSUB -q gpu3
#JSUB -gpgpu 1
#JSUB -n 8
#JSUB -J amhgcn_probe
#JSUB -o probe.%J.out
#JSUB -e probe.%J.err

set -uo pipefail

# Short platform probe for A100 utilization. This is not a paper experiment.
# It runs short baseline jobs with different batch sizes and records nvidia-smi
# from inside the scheduled GPU job, where compute-node SSH is not required.

RUN_ID="${RUN_ID:-probe_$(date +%Y%m%d_%H%M%S)}"
BATCHES="${BATCHES:-256 512 1024}"
ITER_TOTAL="${ITER_TOTAL:-600}"
NUM_LAYERS="${NUM_LAYERS:-64}"
REVERSE_WEIGHT="${REVERSE_WEIGHT:-0}"
SAMPLE_SECONDS="${SAMPLE_SECONDS:-10}"

if [ -n "${AMHGCN_PROJECT:-}" ]; then
  PROJECT_DIR="${AMHGCN_PROJECT}"
else
  PROJECT_DIR="${HOME}/MY-AMHGCN/H36M_MCC_Baseline"
fi

RUN_DIR="${PROJECT_DIR}/platform_probe_runs/${RUN_ID}"
mkdir -p "${RUN_DIR}"

export PYTHONUNBUFFERED=1
export MPLBACKEND="${MPLBACKEND:-Agg}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

echo "=================================================="
echo "MY-AMHGCN platform probe"
echo "Run ID: ${RUN_ID}"
echo "Project: ${PROJECT_DIR}"
echo "Batches: ${BATCHES}"
echo "Iter total per batch: ${ITER_TOTAL}"
echo "Run dir: ${RUN_DIR}"
echo "=================================================="

if [ -f "${HOME}/env_amhgcn.sh" ]; then
  # shellcheck source=/dev/null
  source "${HOME}/env_amhgcn.sh"
else
  echo "[WARN] ${HOME}/env_amhgcn.sh not found; using current Python environment."
fi

cd "${PROJECT_DIR}" || exit 2

python -c "import torch; print('[ENV] torch:', torch.__version__, 'cuda:', torch.version.cuda, 'available:', torch.cuda.is_available()); print('[ENV] gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA'); print('[ENV] capability:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'NO CUDA'); print('[ENV] cudnn:', torch.backends.cudnn.version())"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "[WARN] nvidia-smi not found."
fi

run_one_batch() {
  local batch="$1"
  local tag="batch${batch}"
  local log_file="${RUN_DIR}/${tag}.train.log"
  local smi_file="${RUN_DIR}/${tag}.nvidia_smi.csv"
  local time_file="${RUN_DIR}/${tag}.time.txt"
  local monitor_pid=""

  echo
  echo "=================================================="
  echo "[PROBE START] batch=${batch}"
  echo "[PROBE CMD] python -u train_H36M.py --ablation-mode baseline --num ${NUM_LAYERS} --reverse_weight ${REVERSE_WEIGHT} --iter ${ITER_TOTAL} --batch-size ${batch}"
  echo "=================================================="

  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv -l "${SAMPLE_SECONDS}" > "${smi_file}" 2>&1 &
    monitor_pid="$!"
  fi

  /usr/bin/time -p -o "${time_file}" \
    python -u train_H36M.py \
      --ablation-mode baseline \
      --num "${NUM_LAYERS}" \
      --reverse_weight "${REVERSE_WEIGHT}" \
      --iter "${ITER_TOTAL}" \
      --batch-size "${batch}" \
      > "${log_file}" 2>&1
  local status="$?"

  if [ -n "${monitor_pid}" ]; then
    kill "${monitor_pid}" >/dev/null 2>&1 || true
    wait "${monitor_pid}" >/dev/null 2>&1 || true
  fi

  echo "[PROBE STATUS] batch=${batch} status=${status}"
  echo "[PROBE TIME]"
  cat "${time_file}" || true
  echo "[PROBE LOG TAIL]"
  tail -n 30 "${log_file}" || true

  return "${status}"
}

FAILED=0
for batch in ${BATCHES}; do
  if ! run_one_batch "${batch}"; then
    FAILED=1
  fi
done

echo
echo "=================================================="
echo "Probe complete. Logs:"
echo "${RUN_DIR}"
echo "Inspect GPU utilization CSV files:"
echo "  ${RUN_DIR}/batch*.nvidia_smi.csv"
echo "=================================================="

exit "${FAILED}"