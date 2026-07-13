#!/bin/bash
#JSUB -q gpu3
#JSUB -gpgpu 1
#JSUB -n 8
#JSUB -J amhgcn_val_profile_v2
#JSUB -o validation_profile_v2.%J.out
#JSUB -e validation_profile_v2.%J.err

set -uo pipefail

RUN_ID="${RUN_ID:-validation_profile_v2_$(date +%Y%m%d_%H%M%S)}"
BATCH_SIZE="${BATCH_SIZE:-128}"
VIS_MODE="${VIS_MODE:-actual}"
SAMPLE_SECONDS="${SAMPLE_SECONDS:-5}"

if [ -n "${AMHGCN_PROJECT:-}" ]; then
  PROJECT_DIR="${AMHGCN_PROJECT}"
else
  PROJECT_DIR="${HOME}/MY-AMHGCN/H36M_MCC_Baseline"
fi

RUN_DIR="${PROJECT_DIR}/validation_profile_runs/${RUN_ID}"
mkdir -p "${RUN_DIR}"

export PYTHONUNBUFFERED=1
export MPLBACKEND="${MPLBACKEND:-Agg}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

echo "=================================================="
echo "MY-AMHGCN validation-cycle profile v2"
echo "Run ID: ${RUN_ID}"
echo "Project: ${PROJECT_DIR}"
echo "Batch size: ${BATCH_SIZE}"
echo "Visualization mode: ${VIS_MODE}"
echo "Run dir: ${RUN_DIR}"
echo "=================================================="

if [ -f "${HOME}/env_amhgcn.sh" ]; then
  # shellcheck source=/dev/null
  source "${HOME}/env_amhgcn.sh"
else
  echo "[WARN] ${HOME}/env_amhgcn.sh not found; using current Python environment."
fi

cd "${PROJECT_DIR}" || exit 2

python -c "import torch; print('[ENV] torch:', torch.__version__, 'cuda:', torch.version.cuda, 'available:', torch.cuda.is_available()); print('[ENV] gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA'); print('[ENV] cudnn:', torch.backends.cudnn.version())"

SMI_FILE="${RUN_DIR}/nvidia_smi.csv"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
  nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv -l "${SAMPLE_SECONDS}" > "${SMI_FILE}" 2>&1 &
  MONITOR_PID="$!"
else
  MONITOR_PID=""
fi

if [ "${VIS_MODE}" = "none" ]; then
  python -u profile_validation_cycle.py \
    --ablation-mode baseline \
    --num 64 \
    --batch-size "${BATCH_SIZE}" \
    --output-dir "${RUN_DIR}" \
    --disable-visualization \
    2>&1 | tee "${RUN_DIR}/profile_validation_cycle.log"
else
  python -u profile_validation_cycle.py \
    --ablation-mode baseline \
    --num 64 \
    --batch-size "${BATCH_SIZE}" \
    --output-dir "${RUN_DIR}" \
    2>&1 | tee "${RUN_DIR}/profile_validation_cycle.log"
fi
STATUS="${PIPESTATUS[0]}"

if [ -n "${MONITOR_PID}" ]; then
  kill "${MONITOR_PID}" >/dev/null 2>&1 || true
  wait "${MONITOR_PID}" >/dev/null 2>&1 || true
fi

echo "=================================================="
echo "Profile status: ${STATUS}"
echo "Run dir: ${RUN_DIR}"
echo "Key files:"
echo "  ${RUN_DIR}/profile_validation_cycle.log"
echo "  ${RUN_DIR}/validation_profile_summary.csv"
echo "  ${RUN_DIR}/validation_action_timing.csv"
echo "  ${RUN_DIR}/validation_dataset_timing.csv"
echo "  ${RUN_DIR}/nvidia_smi.csv"
echo "=================================================="

exit "${STATUS}"
