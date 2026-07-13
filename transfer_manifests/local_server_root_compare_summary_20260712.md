# Local/server root compare summary - 2026-07-12

## Inputs

- Local manifest: `manifest_source_DESKTOP-KSPAV2L_20260712_095207.csv`
- Server manifest: `manifest_source_myserver_20260712_095013.csv`
- Local root: `C:\Users\dell\Desktop\论文相关\MY-AMHGCN`
- Server root: `/home/zhengqirong/MY-AMHGCN`

This server manifest was generated from the correct project root, so it is a
better comparison basis than the earlier `H36M_MCC_Baseline`-root manifest.

## Generated comparison files

- Full root compare:
  `local_vs_server_root_20260712_095207_095013.diff.csv`
- Code-focused compare after filtering datasets/results/checkpoints/runs:
  `local_vs_server_root_code_focus_20260712_095207_095013.diff.csv`

## Full root result

- `added`: 404 paths exist only in the server manifest.
- `removed`: 49 paths exist only in the local manifest.
- `modified`: 1 same-path file differs.
- `maybe_modified`: 0 paths.

Most of the apparent server-only paths are not source-code conflicts. They are
from:

- `2023-NN-AMHGCN/`: older or parallel source tree plus datasets.
- `Exp_Cross/` and `Exp_Mirror/`: historical experiment output folders.
- server-side output folders such as checkpoint/formal run/quarantine content.

## Core H36M status

These current H36M files are present on both sides and have identical SHA256
hashes:

- `H36M_MCC_Baseline/train_H36M.py`
- `H36M_MCC_Baseline/test_H36M.py`
- `H36M_MCC_Baseline/datasets_setting/h36m.py`
- `H36M_MCC_Baseline/datasets_setting/occlusion.py`
- `H36M_MCC_Baseline/models/HypergraphModel.py`
- `H36M_MCC_Baseline/models/config.py`
- `H36M_MCC_Baseline/utils/data_utils.py`

That means the current formal H36M training/evaluation code is aligned between
local and server.

## Only same-path source conflict

- `H36M_MCC_Baseline/vis_utils.py`
  - local size: 6017 bytes
  - server size: 1224 bytes
  - local mtime: `2026-05-07T13:06:47+00:00`
  - server mtime: `2026-05-07T02:41:35+00:00`

Recommendation: keep the local version for the first Git baseline unless you
specifically know the smaller server version is required. If this file matters
for a paper figure or visualization workflow, download the server copy and do a
content diff before deciding.

## Script directory mismatch

The server has scripts under:

```text
H36M_MCC_Baseline/scripts/
```

The local project keeps the same scripts under:

```text
scripts/
```

The nested server scripts match the local root-level scripts exactly except
for `build_file_manifest.py`, where the local copy is newer because it now
includes `.gitignore` and `.gitattributes` in source manifests.

Recommendation: keep the local root-level `scripts/` layout for Git. Treat
`H36M_MCC_Baseline/scripts/` on the server as a duplicate placement, not as a
new source of truth.

## Server-only older source tree

The server has a `2023-NN-AMHGCN/` tree containing 21 non-dataset source/doc
files plus many dataset text files. The timestamps are mostly from
`2026-04-22`.

Recommendation: do not merge this into the main Git baseline unless you want
to preserve it as an archive folder. It appears to be an older or parallel
baseline, not the current working H36M module.

## Local-only items worth keeping

These local-only categories should be part of the first Git baseline:

- `.gitignore` and `.gitattributes`
- root-level `scripts/`
- `experiments/experiment_registry.csv`
- `experiments/update_experiment_registry.py`
- `experiments/notes/`
- local helper/profiling/plot scripts under `H36M_MCC_Baseline/`
- transfer-manifest README/report files for sync bookkeeping

## Baseline recommendation

Use the local workspace as the first Git baseline, with the local
`H36M_MCC_Baseline/vis_utils.py`, because the current H36M training/evaluation
source matches the server and the remaining differences are layout, historical
output, or an older server-side tree.

Do not commit:

- datasets
- checkpoints
- TensorBoard runs
- result folders
- formal occlusion run outputs
- quarantine folders
- `Exp_Cross/` and `Exp_Mirror/` outputs
- the old `2023-NN-AMHGCN/` tree unless you explicitly choose to archive it in
  Git
