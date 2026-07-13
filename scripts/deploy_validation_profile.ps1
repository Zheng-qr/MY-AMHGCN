param(
    [string]$Remote = "202403080130@172.19.248.151",
    [int]$Port = 22,
    [switch]$SubmitActual,
    [switch]$SubmitNoVis
)

$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $PSScriptRoot
$profilePy = Join-Path $repo "H36M_MCC_Baseline\profile_validation_cycle.py"
$jobScript = Join-Path $repo "scripts\hpc_validation_profile_v2.sh"

if (!(Test-Path $profilePy)) { throw "Missing $profilePy" }
if (!(Test-Path $jobScript)) { throw "Missing $jobScript" }

Write-Host "[UPLOAD] profile_validation_cycle.py"
scp -P $Port $profilePy "${Remote}:~/MY-AMHGCN/H36M_MCC_Baseline/profile_validation_cycle.py"

Write-Host "[UPLOAD] hpc_validation_profile_v2.sh"
scp -P $Port $jobScript "${Remote}:~/MY-AMHGCN/scripts/hpc_validation_profile_v2.sh"

Write-Host "[VERIFY] remote script markers"
ssh -p $Port $Remote 'grep -n "validation-cycle profile v2\|VIS_MODE\|disable-visualization\|EXTRA_ARGS" ~/MY-AMHGCN/scripts/hpc_validation_profile_v2.sh'

if ($SubmitActual) {
    Write-Host "[SUBMIT] VIS_MODE=actual"
    ssh -p $Port $Remote 'cd ~/MY-AMHGCN/H36M_MCC_Baseline && export RUN_ID=validation_profile_actual_v3 && export VIS_MODE=actual && jsub < ../scripts/hpc_validation_profile_v2.sh'
}

if ($SubmitNoVis) {
    Write-Host "[SUBMIT] VIS_MODE=none"
    ssh -p $Port $Remote 'cd ~/MY-AMHGCN/H36M_MCC_Baseline && export RUN_ID=validation_profile_novis_v3 && export VIS_MODE=none && jsub < ../scripts/hpc_validation_profile_v2.sh'
}

Write-Host "[DONE]"
