# Local Archive Index

This document records local-only historical output that was moved out of the
repository root. The files are preserved on disk but ignored by Git.

## Archive Root

```text
local_archive/historical_outputs/
```

## Current Contents

| Path | Files | Approx size | Category |
| --- | ---: | ---: | --- |
| `local_archive/historical_outputs/cross/` | 23 | 194.39 MB | Historical cross-ablation checkpoints, logs, and TensorBoard output. |
| `local_archive/historical_outputs/mirror/` | 18 | 144.33 MB | Historical mirror-ablation checkpoints, logs, and TensorBoard output. |
| `local_archive/historical_outputs/temp/` | 62 | 445.27 MB | Old temporary checkpoints and TensorBoard output. |

## Rules

- Keep this archive local-only unless a specific artifact is selected for a
  Git LFS or GitHub Release workflow.
- Do not add new top-level `cross/`, `mirror/`, or `temp/` directories.
- Put future historical heavy output under
  `local_archive/historical_outputs/<category>/`.
- Put current formal occlusion outputs under
  `H36M_MCC_Baseline/formal_occlusion_runs/<RUN_ID>/`.
