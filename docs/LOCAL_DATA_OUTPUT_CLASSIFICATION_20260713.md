# MY-AMHGCN preserved data and output classification - 2026-07-13

This file records the data/output cleanup boundary after the first approved
local cleanup pass. The cleanup kept experiment outputs and related data, and
removed only caches, empty logs, old loose code copies, and superseded
intermediate manifest files.

## Cleanup already applied

Deleted:

- All `__pycache__/` directories and `.pyc` / `.pyo` files.
- `temp/old files/`
  - old loose copies of `train_H36M.py`, `test_H36M.py`, and visualization
    scripts.
- `temp/test_H36M.py`
  - old loose copy outside the intended source tree.
- `H36M_MCC_Baseline/checkpoint/test1/新建 文本文档.txt`
  - stray one-line command note inside a checkpoint folder.
- `H36M_MCC_Baseline/baseline_tree_depth2_20260712_130207.txt`
  - generated tree snapshot superseded by architecture/docs.
- 0-byte `train_H36M_*.txt` logs in `cross/` and `mirror/`.
- Empty directories left after deleting those 0-byte logs.
- Earlier intermediate `transfer_manifests` files from the incorrect
  subdirectory-root comparison.
- `experiments/experiment_registry.xlsx.inspect.ndjson`
  - inspection-only QA artifact for the Excel registry preview.

Kept:

- datasets
- checkpoints and non-empty training outputs
- result CSVs and figures
- profiling outputs
- current local/server root manifests and root comparison reports

Post-cleanup source manifest:

- `transfer_manifests/manifest_source_DESKTOP-KSPAV2L_20260713_114524.csv`
- Scope: 62 source/documentation files, with datasets and historical outputs
  excluded by the updated manifest rules.

## Uploaded small result evidence

These experiment-result artifacts are now suitable for GitHub because they are
small, interpretable without the raw dataset, and tied to experiment names by
`experiments/EXPERIMENT_RESULTS_AND_DATA.md` plus
`experiments/result_data_manifest.csv`.

| Category | Path | Why upload |
| --- | --- | --- |
| Result tables/figures | `H36M_MCC_Baseline/results/` | Historical H36M baseline/centric/cross/mirror result CSVs and comparison figures. |
| Generated skeleton views | `H36M_MCC_Baseline/vis_results/` | Small baseline/original visual evidence. |
| Step profiling | `H36M_MCC_Baseline/step_profile_runs/` | Small training-step profiling evidence. |
| Validation profiling | `H36M_MCC_Baseline/validation_profile_runs/` | Small validation-cycle profiling evidence. |
| Module probe outputs | `H36M_MCC_Baseline/platform_probe_runs/` | Small hardware/batch-size probe archive. |

## Keep locally, do not commit to Git

These are required data or experiment evidence. They should stay out of Git.

| Category | Path | Current size / count | Why keep |
| --- | --- | --- | --- |
| Datasets | `H36M_MCC_Baseline/datasets/` | 382 files, about 1302.73 MB | Required for local training/evaluation and dataset inspection. |
| Checkpoints | `H36M_MCC_Baseline/checkpoint/` | 57 files, about 442.96 MB | Historical local model weights/logs; keep unless pruning is approved later. |
| TensorBoard runs | `H36M_MCC_Baseline/runs/` | 2 files, very small | Local event output, optional but preserved. |
| Historical cross output | `local_archive/historical_outputs/cross/` | 23 files, about 194.39 MB | Historical cross-ablation output; preserved as data. |
| Historical mirror output | `local_archive/historical_outputs/mirror/` | 18 files, about 144.33 MB | Historical mirror-ablation output; preserved as data. |
| Old temporary checkpoints | `local_archive/historical_outputs/temp/check_points/` | 56 files, about 444.52 MB | Old checkpoints; preserved because they are output/data, not loose code. |
| Old TensorBoard events | `local_archive/historical_outputs/temp/runs/` | 6 files, about 0.76 MB | Old temporary TensorBoard output; preserved for now. |

## Checkpoint/output subcategories

### `H36M_MCC_Baseline/checkpoint/`

| Path | Files | Size | Classification |
| --- | ---: | ---: | --- |
| `H36M_MCC_Baseline/checkpoint/pretrain/` | 1 | about 6.61 MB | Small pretrained/legacy weight; keep. |
| `H36M_MCC_Baseline/checkpoint/test1/` | 12 | about 42.04 MB | May 7 historical baseline/cross/mirror/centric checkpoint set; keep unless paper evidence is no longer needed. |
| `H36M_MCC_Baseline/checkpoint/train_H36M_baseline_bs256_num64_reverseweight0.0_2026_06_30_09H_16M_31S/` | 38 | about 364.73 MB | Large batch-size/profiling run with many intermediate checkpoints; keep for now, candidate for later pruning. |
| `H36M_MCC_Baseline/checkpoint/train_H36M_baseline_bs1024_num64_reverseweight0.0_2026_06_30_14H_27M_33S/` | 2 | about 9.86 MB | Batch-size probe checkpoint/log; keep for now. |
| `H36M_MCC_Baseline/checkpoint/train_H36M_baseline_bs256_num64_reverseweight0.0_2026_06_30_14H_13M_14S/` | 2 | about 9.86 MB | Batch-size probe checkpoint/log; keep for now. |
| `H36M_MCC_Baseline/checkpoint/train_H36M_baseline_bs512_num64_reverseweight0.0_2026_06_30_14H_20M_03S/` | 2 | about 9.86 MB | Batch-size probe checkpoint/log; keep for now. |

### `H36M_MCC_Baseline/results/`

| Path | Files | Size | Classification |
| --- | ---: | ---: | --- |
| `H36M_MCC_Baseline/results/data_results/` | 4 | tiny | Historical detailed result CSVs; keep. |
| `H36M_MCC_Baseline/results/vis_results/` | 8 | about 7.56 MB | Historical visual figures; keep. |
| `H36M_MCC_Baseline/results/comparison_with_raw_data/` | 32 | about 11.77 MB | Comparison figures; keep. |

### Local archive historical outputs

| Path | Files | Size | Classification |
| --- | ---: | ---: | --- |
| `local_archive/historical_outputs/cross/` | 23 | about 194.39 MB | Historical output; preserved. |
| `local_archive/historical_outputs/mirror/` | 18 | about 144.33 MB | Historical output; preserved. |
| `local_archive/historical_outputs/temp/check_points/` | 56 | about 444.52 MB | Old checkpoint output; preserved for now. |
| `local_archive/historical_outputs/temp/runs/` | 6 | about 0.76 MB | Old TensorBoard output; preserved for now. |
| `platform_probe_runs/` | 9 | about 0.06 MB | Root-level legacy probe output; duplicate-ish location, but preserved for now. |

## Current source/baseline boundary

Keep and include in the first Git baseline:

- `.gitignore`
- `.gitattributes`
- `H36M_MCC_Baseline/*.py`
- `H36M_MCC_Baseline/models/`
- `H36M_MCC_Baseline/datasets_setting/`
- `H36M_MCC_Baseline/utils/`
- `scripts/`
- `experiments/`
- project documentation and cleanup/sync reports

Do not include in Git:

- `H36M_MCC_Baseline/datasets/`
- `H36M_MCC_Baseline/checkpoint/`
- `H36M_MCC_Baseline/runs/`
- `local_archive/`
- `platform_probe_runs/`

## Still needs user decision

These were intentionally not deleted:

1. `local_archive/historical_outputs/temp/check_points/`
   - Large, old checkpoint output. Delete later only if you confirm the old
     models are not needed.
2. `local_archive/historical_outputs/cross/` and `local_archive/historical_outputs/mirror/`
   - Historical ablation outputs. Keep if any paper/audit table depends on
     them.
3. `H36M_MCC_Baseline/checkpoint/train_H36M_baseline_bs256_num64_reverseweight0.0_2026_06_30_09H_16M_31S/`
   - Large set of intermediate checkpoints. A later pruning pass could keep
     only the best/final checkpoint and log.
4. `platform_probe_runs/`
   - Root-level duplicate-ish probe location. It is tiny, so there is no
     urgency.
5. `unnamed.jpg`
   - Old terminal screenshot. Not source data; kept locally but excluded from
     the Git baseline via `.gitignore`.
