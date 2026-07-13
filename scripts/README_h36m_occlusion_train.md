# Full H36M Limb-Occlusion Training

`hpc_h36m_occlusion_train.sh` runs the full H36M 22-joint limb-occlusion
matrix sequentially on the server:

```text
baseline/original x left_hand/right_hand/left_leg/right_leg
```

Each of the eight combinations trains for 40000 iterations by default, then
evaluates its selected checkpoint twice: once with clean input and once with
the matching occlusion condition. This is the formal experiment runner; it
does not call any smoke-test script.

## Required release contents

Upload a new release root with this structure. Do not copy old checkpoints,
old result folders, or the H36M dataset into the release.

```text
release_root/
|-- H36M_MCC_Baseline/
|   |-- train_H36M.py
|   |-- test_H36M.py
|   |-- models/
|   |-- datasets_setting/
|   |-- utils/
|   `-- datasets -> <existing server datasets directory>
|-- scripts/
|   `-- hpc_h36m_occlusion_train.sh
`-- experiments/
    |-- update_experiment_registry.py
    `-- experiment_registry.csv
```

The `datasets` entry must be a symbolic link to the existing server-side
`datasets` directory because the H36M loader reads `./datasets/h36m/`.

## Direct Server Run

Run it from a long-lived terminal session such as `tmux` so the training keeps
running if the SSH client disconnects:

```bash
cd ~/MY-AMHGCN/H36M_MCC_Baseline
tmux new -s h36m_occ

RUN_ID=clean_$(date +%Y%m%d_%H%M%S)
mkdir -p "formal_occlusion_runs/${RUN_ID}"
cd scripts
RUN_ID="${RUN_ID}" bash hpc_h36m_occlusion_train.sh 2>&1 | tee "../formal_occlusion_runs/${RUN_ID}/terminal.log"
```

Detach from `tmux` with `Ctrl+b`, then `d`. Reattach later with:

```bash
tmux attach -t h36m_occ
```

The script accepts `AMHGCN_PROJECT` as an explicit override and does not let
`~/env_amhgcn.sh` redirect it to an older checkout.

## Optional overrides

Use these only when intentionally changing the formal plan:

```bash
RUN_ID=occ_full_v1 \
BATCH_SIZE=256 \
ITER_TOTAL=40000 \
AMHGCN_PROJECT="$PWD" \
bash scripts/hpc_h36m_occlusion_train.sh
```

## Outputs

All formal-run logs and result CSVs are saved under:

```text
H36M_MCC_Baseline/formal_occlusion_runs/<RUN_ID>/
```

Each combination produces two rows in `formal_occlusion_summary_<RUN_ID>.csv`:
one `clean` evaluation and one `occluded` evaluation. Each row records the
mode, trained limb, best checkpoint, full-test metrics, and result CSV path.
The script also updates `experiments/experiment_registry.csv` for each
combination.

## Recover a run ID

The runner writes the identifier to both `RUN_ID.txt` inside the run directory
and `formal_occlusion_runs/latest_run_id.txt`. To list recent runs and their
status, logs, summaries, and matching checkpoint counts, run from the repository
root:

```bash
python scripts/list_h36m_formal_runs.py --project H36M_MCC_Baseline
```

The default behavior stops the eight-run matrix after the first failed group.
Set `STOP_ON_FAILURE=0` only when intentionally collecting independent failure
information from all remaining groups.
