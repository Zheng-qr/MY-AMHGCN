# MY-AMHGCN Project Architecture

This document describes the current local workspace and the intended location
for new work. It is a navigation guide, not a request to reorganize historical
experiments.

## Root Layout

```text
MY-AMHGCN/
|-- H36M_MCC_Baseline/       Main H36M training module
|-- scripts/                 Reusable local and HPC helper scripts
|-- experiments/             Experiment registry, notes, and updater
|-- transfer_manifests/      Local/server file-inventory CSVs
|-- cross/                   Historical cross-ablation outputs
|-- mirror/                  Historical mirror-ablation outputs
|-- temp/                    Historical temporary checkpoints and artifacts
|-- platform_probe_runs/     Legacy root-level platform-probe outputs; do not add new runs here
|-- PROJECT_SYNC_GUIDE.md    Local/server synchronization workflow
|-- HPC_JOB_SCRIPT_AND_LOG_GUIDE.md
|-- AMHGCN_KNOWN_ISSUES_AND_SOLUTIONS.md
`-- PROJECT_ARCHITECTURE.md  This document
```

The `cross/`, `mirror/`, and `temp/` folders contain historical material and
are intentionally left in place. Their full checkpoint trees are local-only.
New H36M work should use the directories inside `H36M_MCC_Baseline/` instead.

## Main Training Module

```text
H36M_MCC_Baseline/
|-- train_H36M.py            H36M training entry point
|-- test_H36M.py             H36M full-evaluation entry point
|-- models/                  Model definition and shared configuration
|-- datasets_setting/        Dataset loaders and occlusion definitions
|-- utils/                   Data conversion and common helpers
|-- datasets/                Local H36M and other datasets; do not upload repeatedly
|-- checkpoint/              Training checkpoints and per-run training logs
|-- results/                 Historical result tables
|   `-- data_results/        Detailed H36M result CSVs
|-- runs/                    TensorBoard event output
|-- formal_occlusion_runs/   Created by formal limb-occlusion jobs
|-- platform_probe_runs/     Hardware/batch-size probe output
|-- step_profile_runs/       Per-step performance profiling output
|-- validation_profile_runs/ Validation-cycle profiling output
|-- vis_results/             Generated visualizations
`-- *.py / *.png / *.csv     Legacy analysis and visualization helpers
```

The root-level analysis scripts and figures inside this module are retained as
historical research material. New reusable scripts belong in `scripts/`; new
training and evaluation results belong in the output folders listed above.

## Current Formal Occlusion Experiment

The current formal experiment is:

```text
baseline + original x left_hand/right_hand/left_leg/right_leg
```

The source changes are in:

```text
H36M_MCC_Baseline/train_H36M.py
H36M_MCC_Baseline/test_H36M.py
H36M_MCC_Baseline/datasets_setting/h36m.py
H36M_MCC_Baseline/datasets_setting/occlusion.py
```

The server entry point is:

```text
scripts/hpc_h36m_occlusion_train.sh
```

It runs eight full training jobs sequentially. For each trained model it saves
both a clean evaluation and the matching occluded evaluation under:

```text
H36M_MCC_Baseline/formal_occlusion_runs/<RUN_ID>/
```

## Upload Boundaries

For a new server release, upload the source tree required by the experiment:

```text
H36M_MCC_Baseline/*.py
H36M_MCC_Baseline/models/
H36M_MCC_Baseline/datasets_setting/
H36M_MCC_Baseline/utils/
scripts/hpc_h36m_occlusion_train.sh
scripts/README_h36m_occlusion_train.md
experiments/
```

Do not copy `datasets/`, `checkpoint/`, `runs/`, or full historical output
trees into each new server release. The new release should link to the existing
server dataset and produce its own fresh outputs.

The GitHub repository does include a curated small result archive for the
historical experiments:

```text
H36M_MCC_Baseline/results/
H36M_MCC_Baseline/vis_results/
H36M_MCC_Baseline/platform_probe_runs/
H36M_MCC_Baseline/step_profile_runs/
H36M_MCC_Baseline/validation_profile_runs/
experiments/EXPERIMENT_RESULTS_AND_DATA.md
experiments/result_data_manifest.csv
```

These files are the uploaded result evidence and experiment-name-linked data
descriptions. Raw datasets and model checkpoints remain outside Git.

Use `transfer_manifests/` to compare the local source release with the server
copy before submitting a job.

## Notes

- The first GitHub baseline exists on `main` as
  `baseline: initialize MY-AMHGCN source`.
- Scheduler completion alone is not an experiment result. Check the job's
  `.out` and `.err`, generated checkpoint, evaluation CSVs, and registry row.
- Keep historical folders in place unless a future archival pass is explicitly
  planned. This document is intended to make the existing layout usable now.
