param(
    [Parameter(Mandatory = $true)]
    [string]$Remote,

    [string]$RemoteRepo = "~/MY-AMHGCN",

    [switch]$Submit,

    [string[]]$SshOption = @()
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
$HpcScript = Join-Path $RepoRoot "scripts\hpc_first_round_ablation.sh"
$RegistryScript = Join-Path $RepoRoot "experiments\update_experiment_registry.py"
$RegistryCsv = Join-Path $RepoRoot "experiments\experiment_registry.csv"

foreach ($path in @($HpcScript, $RegistryScript, $RegistryCsv)) {
    if (-not (Test-Path $path)) {
        throw "Missing required file: $path"
    }
}

function Invoke-Checked {
    param([string]$Exe, [string[]]$Args)
    Write-Host ">>> $Exe $($Args -join ' ')"
    & $Exe @Args
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe failed with exit code $LASTEXITCODE"
    }
}

$sshBaseArgs = @()
if ($SshOption.Count -gt 0) {
    foreach ($opt in $SshOption) {
        $sshBaseArgs += "-o"
        $sshBaseArgs += $opt
    }
}

$remotePrep = "mkdir -p $RemoteRepo/scripts $RemoteRepo/experiments && chmod 700 $RemoteRepo/scripts"
Invoke-Checked ssh ($sshBaseArgs + @($Remote, $remotePrep))

Invoke-Checked scp ($sshBaseArgs + @($HpcScript, "$Remote`:$RemoteRepo/scripts/hpc_first_round_ablation.sh"))
Invoke-Checked scp ($sshBaseArgs + @($RegistryScript, "$Remote`:$RemoteRepo/experiments/update_experiment_registry.py"))
Invoke-Checked scp ($sshBaseArgs + @($RegistryCsv, "$Remote`:$RemoteRepo/experiments/experiment_registry.csv"))

Invoke-Checked ssh ($sshBaseArgs + @($Remote, "chmod +x $RemoteRepo/scripts/hpc_first_round_ablation.sh"))

Write-Host ""
Write-Host "Uploaded first-round scripts to $Remote`:$RemoteRepo"
Write-Host "Remote submit command:"
Write-Host "  cd $RemoteRepo/H36M_MCC_Baseline && jsub < ../scripts/hpc_first_round_ablation.sh"

if ($Submit) {
    Write-Host ""
    Invoke-Checked ssh ($sshBaseArgs + @($Remote, "cd $RemoteRepo/H36M_MCC_Baseline && jsub < ../scripts/hpc_first_round_ablation.sh"))
}
