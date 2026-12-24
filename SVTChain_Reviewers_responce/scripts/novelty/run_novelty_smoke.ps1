[CmdletBinding()]
param(
    [string]$RepositoryRoot = "",
    [string]$ResultsRoot = "results_novelty_smoke"
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RepositoryRoot)) {
    $ScriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
    $RepositoryRoot = (
        Resolve-Path (
            Join-Path $ScriptDirectory "..\.."
        )
    ).Path
}
else {
    $RepositoryRoot = (Resolve-Path $RepositoryRoot).Path
}
Set-Location $RepositoryRoot
$Python = Join-Path $RepositoryRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    python -m venv .venv
}
& $Python -m pip install --upgrade pip setuptools wheel
& $Python -m pip install -e ".[iot,blockchain,test]"

& $Python scripts\novelty\00_preflight_novelty.py
if ($LASTEXITCODE -ne 0) { throw "Novelty preflight failed" }

$ConfigRoot = Join-Path $RepositoryRoot "configs\profiles\novelty_smoke"
$ResultPath = if ([IO.Path]::IsPathRooted($ResultsRoot)) {
    $ResultsRoot
} else {
    Join-Path $RepositoryRoot $ResultsRoot
}

Write-Host "=== Fast DC-JPF-RMPC smoke profile ==="
Write-Host "Config profile: $ConfigRoot"
Write-Host "Results: $ResultPath"
Write-Warning "Smoke-profile metrics are code-path validation only and must not be used in a manuscript."

& $Python -m pytest -q `
    tests\test_novelty_probabilistic.py `
    tests\test_novelty_risk_optimizer.py `
    tests\test_novelty_market.py `
    tests\test_novelty_case_integration.py `
    tests\test_novelty_gateway_commitment.py `
    tests\test_novelty_structured_ev_demand.py `
    tests\test_novelty_config_profile.py
if ($LASTEXITCODE -ne 0) { throw "Novelty unit tests failed" }

& $Python scripts\novelty\run_novelty.py `
    --results-root $ResultPath `
    --config-root $ConfigRoot `
    --clean-output `
    --force `
    --skip-stress `
    --skip-tests
if ($LASTEXITCODE -ne 0) { throw "Novelty smoke pipeline failed" }

$statusPath = Join-Path $ResultPath "final\novelty_pipeline_status.json"
$status = Get-Content $statusPath -Raw | ConvertFrom-Json
$status | Format-List
if ($status.profile_classification -ne "SMOKE_NOT_RESEARCH_EVIDENCE") {
    throw "Smoke output was not correctly classified"
}
Write-Host "Smoke validation completed. Do not cite smoke-profile metrics."
