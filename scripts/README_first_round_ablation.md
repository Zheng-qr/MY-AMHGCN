# First-round H36M ablation rerun

This folder contains the automation wrapper for rerunning the four previous
H36M ablation controls without changing training/model code.

## What runs

The JSUB job runs these modes sequentially:

- `baseline`
- `mirror`
- `cross`
- `centric`

Each mode uses:

```bash
python -u train_H36M.py --ablation-mode MODE --num 64 --reverse_weight 0 --iter 40000
```

After each training run, the script selects the best checkpoint from the newest
matching checkpoint directory, runs `test_H36M.py`, writes
`test_results_detailed_MODE.csv`, and appends one row to a run summary CSV.

## Upload and submit from Windows

Run this from the repository root after replacing `user@host`:

```powershell
.\scripts\deploy_first_round_ablation.ps1 -Remote user@host -Submit
```

If your SSH needs options, pass them as repeated PowerShell array values:

```powershell
.\scripts\deploy_first_round_ablation.ps1 `
  -Remote user@host `
  -SshOption @("Port=22", "IdentityFile=C:\Users\dell\.ssh\id_rsa") `
  -Submit
```

The script uploads only:

- `scripts/hpc_first_round_ablation.sh`
- `experiments/update_experiment_registry.py`
- `experiments/experiment_registry.csv`

It assumes the full project and environment already exist on the HPC side:

```text
~/env_amhgcn.sh
~/MY-AMHGCN/H36M_MCC_Baseline
```

## Manual submit on the HPC login node

```bash
cd ~/MY-AMHGCN/H36M_MCC_Baseline
jsub < ../scripts/hpc_first_round_ablation.sh
```

## Outputs

The job creates:

```text
~/MY-AMHGCN/H36M_MCC_Baseline/first_round_runs/RUN_ID/
```

Important files:

- `baseline.train.log`, `mirror.train.log`, `cross.train.log`, `centric.train.log`
- `baseline.eval.log`, `mirror.eval.log`, `cross.eval.log`, `centric.eval.log`
- `first_round_summary_RUN_ID.csv`
- scheduler logs: `first_round.JOBID.out` and `first_round.JOBID.err`

The registry is also updated at:

```text
~/MY-AMHGCN/experiments/experiment_registry.csv
```
