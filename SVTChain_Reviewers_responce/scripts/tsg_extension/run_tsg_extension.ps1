[CmdletBinding()]
param(
    [string]$RepositoryRoot = "",
    [switch]$Smoke,
    [switch]$Force
)
$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($RepositoryRoot)) {
    $ScriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
    $RepositoryRoot = (Resolve-Path (Join-Path $ScriptDirectory "..\..")).Path
} else { $RepositoryRoot = (Resolve-Path $RepositoryRoot).Path }
Set-Location $RepositoryRoot
$Python = Join-Path $RepositoryRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Virtual environment Python missing: $Python" }
$env:OBJECTIVE3_AUTHORITATIVE_ROOT = (Resolve-Path ".\results_transaction_authoritative").Path
$env:OBJECTIVE3_TSG_RESULTS_ROOT = (Resolve-Path ".\results_tsg_extension").Path
$Args = @("scripts\tsg_extension\run_tsg_extension.py")
if ($Smoke) { $Args += "--smoke" }
if ($Force) { $Args += "--force" }
& $Python @Args
if ($LASTEXITCODE -ne 0) { throw "TSG extension pipeline failed" }
