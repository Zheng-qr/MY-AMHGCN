# MY-AMHGCN Offline Environment Only

This folder prepares only the conda environment for the already-uploaded
`MY-AMHGCN/H36M_MCC_Baseline` project.

## Windows Download Step

Open Windows PowerShell:

```powershell
cd C:\Users\dell\Documents\Codex\2026-06-29\x\outputs
.\download_linux64_env_pkgs.ps1
```

This creates:

```text
amhgcn38-linux64-offline-pkgs.tar.gz
```

Because the HPC has no internet, upload that archive to your HPC home
directory. If the server does not already have conda, also upload:

```text
Miniconda3-py39_4.12.0-Linux-x86_64.sh
```

## Server Offline Setup

Upload these files:

```text
amhgcn38-linux64-offline-pkgs.tar.gz
server_create_env_offline.sh
env_amhgcn.sh
submit_h36m_smoke.sh
submit_h36m_train.sh
```

Then run on the server:

```bash
bash ~/server_create_env_offline.sh
```

If your project is already at `~/AMHGCN/H36M_MCC_Baseline`, copy the job helpers:

```bash
cp ~/env_amhgcn.sh ~/AMHGCN/H36M_MCC_Baseline/
cp ~/submit_h36m_smoke.sh ~/AMHGCN/H36M_MCC_Baseline/
cp ~/submit_h36m_train.sh ~/AMHGCN/H36M_MCC_Baseline/
cd ~/AMHGCN/H36M_MCC_Baseline
jsub < submit_h36m_smoke.sh
```

Check jobs with:

```bash
jjobs
jctrl peek JOB_ID
```

If smoke passes:

```bash
jsub < submit_h36m_train.sh
```

If you cannot use `gpu3`, check available queues:

```bash
jqueues -u $USER
```

Then edit `#JSUB -q gpu3` in both submit scripts.
