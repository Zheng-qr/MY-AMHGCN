# Experiment Results And Data Map

This document maps uploaded result artifacts to experiment names. It is meant
to make the GitHub archive understandable without uploading the raw training
datasets or every model checkpoint.

## Uploaded Result Scope

The GitHub archive now includes the small, paper-facing result evidence:

- `H36M_MCC_Baseline/results/data_results/*.csv`
  - per-action H36M metrics for the historical ablation experiments.
- `H36M_MCC_Baseline/results/vis_results/*.png`
  - all-action plots and skeleton views for the same ablation experiments.
- `H36M_MCC_Baseline/results/comparison_with_raw_data/*.png`
  - action-level absolute and percent comparison plots across the ablations.
- `H36M_MCC_Baseline/vis_results/*.png`
  - generated skeleton views for baseline/original visual checks.
- `H36M_MCC_Baseline/step_profile_runs/`
  - training-step profiling CSVs, logs, and GPU samples.
- `H36M_MCC_Baseline/validation_profile_runs/`
  - validation-cycle profiling evidence.
- `H36M_MCC_Baseline/platform_probe_runs/`
  - batch-size/platform probe evidence.

Raw H36M data, checkpoints, TensorBoard event files, and old cross/mirror
checkpoint trees remain local-only unless a separate release plan is chosen.

## H36M Ablation Result Experiments

The main uploaded historical result set is the four-way H36M ablation
comparison. Each CSV stores rows for actions plus `Average`, columns for
prediction horizons, and numeric MPJPE-style errors where lower is better.

| Experiment name | Ablation mode | Result CSV | Average 80ms | Average 1000ms |
| --- | --- | --- | ---: | ---: |
| `h36m_ablation_baseline` | `baseline` | `H36M_MCC_Baseline/results/data_results/test_results_detailed_baseline.csv` | 9.695 | 110.449 |
| `h36m_ablation_centric` | `centric` | `H36M_MCC_Baseline/results/data_results/test_results_detailed_centric.csv` | 9.623 | 109.995 |
| `h36m_ablation_cross` | `cross` | `H36M_MCC_Baseline/results/data_results/test_results_detailed_cross.csv` | 9.739 | 109.872 |
| `h36m_ablation_mirror` | `mirror` | `H36M_MCC_Baseline/results/data_results/test_results_detailed_mirror.csv` | 9.717 | 110.556 |

Related visual artifacts:

- `H36M_MCC_Baseline/results/vis_results/<mode>_all_actions_distinct.png`
- `H36M_MCC_Baseline/results/vis_results/skeleton_three_views_<mode>.png`
- `H36M_MCC_Baseline/results/comparison_with_raw_data/<action>_abs.png`
- `H36M_MCC_Baseline/results/comparison_with_raw_data/<action>_pct.png`

For the comparison figures, the experiment names shown in the files are
`Baseline`, `Centric`, `Mirror`, and `Cross`, matching the CSV suffixes.

## Experiment-Name Linked Data Descriptions

| Experiment name | Dataset / input description | Uploaded data artifact | Local-only data |
| --- | --- | --- | --- |
| `h36m_ablation_baseline` | H36M evaluation set with the baseline adjacency setting. | Result CSV and baseline visual figures. | Raw H36M dataset and checkpoints. |
| `h36m_ablation_centric` | H36M evaluation set with the centric ablation setting. | Result CSV and centric visual figures. | Raw H36M dataset and checkpoints. |
| `h36m_ablation_cross` | H36M evaluation set with the cross-limb ablation setting. | Result CSV and cross visual figures. | Raw H36M dataset and historical cross checkpoints. |
| `h36m_ablation_mirror` | H36M evaluation set with the mirror-symmetry ablation setting. | Result CSV and mirror visual figures. | Raw H36M dataset and historical mirror checkpoints. |
| `h36m_visual_check_baseline` | H36M skeleton visualization generated from evaluation output. | `H36M_MCC_Baseline/vis_results/skeleton_three_views_baseline.png` | Source dataset frames. |
| `h36m_visual_check_original` | H36M skeleton visualization generated from original-mode output. | `H36M_MCC_Baseline/vis_results/skeleton_three_views_original.png` | Source dataset frames. |

## Profiling And Probe Artifacts

| Experiment name | Artifact path | Description |
| --- | --- | --- |
| `h36m_step_profile_local_3060_writer_off_v1` | `H36M_MCC_Baseline/step_profile_runs/local_3060_writer_off_v1/` | Local RTX 3060 Laptop training-step profile with writer disabled. |
| `h36m_step_profile_writer_off_v2` | `H36M_MCC_Baseline/step_profile_runs/step_profile_writer_off_v2/` | Server-side or migrated writer-off step profile. |
| `h36m_step_profile_writer_on_v2` | `H36M_MCC_Baseline/step_profile_runs/step_profile_writer_on_v2/` | Matching writer-on step profile for comparison. |
| `h36m_validation_profile_actual_v1` | `H36M_MCC_Baseline/validation_profile_runs/validation_profile_actual_v1/` | Validation-cycle profile output and job logs. |
| `h36m_platform_probe_20260630_141219` | `H36M_MCC_Baseline/platform_probe_runs/probe_20260630_141219/` | Batch-size platform probe for 256, 512, and 1024. |

## Not Uploaded In This Result Commit

- `H36M_MCC_Baseline/datasets/`
  - raw dataset tree, about 1.3 GB locally.
- `H36M_MCC_Baseline/checkpoint/`
  - model checkpoints and training logs.
- `cross/`, `mirror/`, and `temp/check_points/`
  - historical checkpoints and TensorBoard event output.
- `H36M_MCC_Baseline/runs/`
  - TensorBoard event files.
- `H36M_MCC_Baseline/formal_occlusion_runs/`
  - no local formal-occlusion result directory was present at this upload.

If checkpoint artifacts need to be published later, use a separate Git LFS or
GitHub Release workflow so the source repository history stays usable.
