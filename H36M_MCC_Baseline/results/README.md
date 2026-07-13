# H36M Result Artifacts

This directory contains the small uploaded result artifacts for the historical
H36M ablation experiments. It does not contain raw H36M data or model
checkpoints.

## Data Tables

`data_results/` contains one CSV per ablation mode:

- `test_results_detailed_baseline.csv`
- `test_results_detailed_centric.csv`
- `test_results_detailed_cross.csv`
- `test_results_detailed_mirror.csv`

Rows are H36M action names plus `Average`. Columns are prediction horizons from
80ms to 1000ms. Values are error metrics where lower is better.

## Figures

`vis_results/` contains per-experiment summary figures and skeleton views.
`comparison_with_raw_data/` contains action-level comparison plots across the
four experiment names used in the result CSVs:

- `Baseline`
- `Centric`
- `Cross`
- `Mirror`

For the cross-experiment plots, `_abs.png` files show absolute differences and
`_pct.png` files show percent-style comparisons.

## Linked Experiment Names

See `../../experiments/EXPERIMENT_RESULTS_AND_DATA.md` and
`../../experiments/result_data_manifest.csv` for the experiment-name-to-file
mapping used by this GitHub upload.
