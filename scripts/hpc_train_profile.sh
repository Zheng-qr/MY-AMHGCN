#!/bin/bash
#JSUB -q gpu3
#JSUB -gpgpu 1
#JSUB -n 8
#JSUB -J amhgcn_step_profile
#JSUB -o step_profile.%J.out
#JSUB -e step_profile.%J.err

set -uo pipefail

RUN_ID="${RUN_ID:-step_profile_$(date +%Y%m%d_%H%M%S)}"
BATCH_SIZE="${BATCH_SIZE:-256}"
REVERSE_WEIGHT="${REVERSE_WEIGHT:-0}"
PROFILE_STEPS="${PROFILE_STEPS:-200}"
PROFILE_WARMUP="${PROFILE_WARMUP:-20}"
NUM_WORKERS="${NUM_WORKERS:-0}"
WRITER_MODE="${WRITER_MODE:-project}"
SAMPLE_SECONDS="${SAMPLE_SECONDS:-5}"

if [ -n "${AMHGCN_PROJECT:-}" ]; then
  PROJECT_DIR="${AMHGCN_PROJECT}"
else
  PROJECT_DIR="${HOME}/MY-AMHGCN/H36M_MCC_Baseline"
fi

RUN_DIR="${PROJECT_DIR}/step_profile_runs/${RUN_ID}"
mkdir -p "${RUN_DIR}"

export PYTHONUNBUFFERED=1
export MPLBACKEND="${MPLBACKEND:-Agg}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

echo "=================================================="
echo "MY-AMHGCN step-level profile"
echo "Run ID: ${RUN_ID}"
echo "Project: ${PROJECT_DIR}"
echo "Batch size: ${BATCH_SIZE}"
echo "Reverse weight: ${REVERSE_WEIGHT}"
echo "Steps: ${PROFILE_STEPS}, warmup: ${PROFILE_WARMUP}"
echo "Num workers: ${NUM_WORKERS}"
echo "Writer mode: ${WRITER_MODE}"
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

SMI_FILE="${RUN_DIR}/nvidia_smi.csv"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
  nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv -l "${SAMPLE_SECONDS}" > "${SMI_FILE}" 2>&1 &
  MONITOR_PID="$!"
else
  MONITOR_PID=""
fi

python -u profile_train_step.py \
  --ablation-mode baseline \
  --batch-size "${BATCH_SIZE}" \
  --num 64 \
  --reverse-weight "${REVERSE_WEIGHT}" \
  --steps "${PROFILE_STEPS}" \
  --warmup "${PROFILE_WARMUP}" \
  --num-workers "${NUM_WORKERS}" \
  --writer-mode "${WRITER_MODE}" \
  --output-csv "${RUN_DIR}/profile_step_timing.csv" \
  2>&1 | tee "${RUN_DIR}/profile_train_step.log"
STATUS="${PIPESTATUS[0]}"

if [ -n "${MONITOR_PID}" ]; then
  kill "${MONITOR_PID}" >/dev/null 2>&1 || true
  wait "${MONITOR_PID}" >/dev/null 2>&1 || true
fi

echo "=================================================="
echo "Profile status: ${STATUS}"
echo "Run dir: ${RUN_DIR}"
echo "Key files:"
echo "  ${RUN_DIR}/profile_train_step.log"
echo "  ${RUN_DIR}/profile_step_timing.csv"
echo "  ${RUN_DIR}/nvidia_smi.csv"
echo "=================================================="

exit "${STATUS}"
