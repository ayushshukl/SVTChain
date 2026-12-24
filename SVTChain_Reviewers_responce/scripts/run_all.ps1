<#
.SYNOPSIS
Runs the Objective 3 Python pipeline with guarded output cleanup.
#>
[CmdletBinding()]
param(
    [string]$Python = "python",
    [switch]$CleanOutput,
    [switch]$Force,
    [switch]$SkipExternal,
    [string]$MqttHost = "127.0.0.1",
    [int]$MqttPort = 1883,
    [string]$IpfsUrl = "http://127.0.0.1:5001",
    [string]$BesuRpc = "http://127.0.0.1:8545",
    [int]$StressDays = 2,
    [string]$StressSeeds = "",
    [Nullable[int]]$StressMaxScenarios
)

$ErrorActionPreference = "Stop"
$arguments = @(
    (Join-Path $PSScriptRoot "run_all.py"),
    "--mqtt-host", $MqttHost,
    "--mqtt-port", [string]$MqttPort,
    "--ipfs-url", $IpfsUrl,
    "--besu-rpc", $BesuRpc,
    "--stress-days", [string]$StressDays
)
if ($CleanOutput) { $arguments += "--clean-output" }
if ($Force) { $arguments += "--force" }
if ($SkipExternal) { $arguments += "--skip-external" }
if (-not [string]::IsNullOrWhiteSpace($StressSeeds)) {
    $arguments += @("--stress-seeds", $StressSeeds)
}
if ($null -ne $StressMaxScenarios) {
    $arguments += @("--stress-max-scenarios", [string]$StressMaxScenarios)
}

& $Python @arguments
exit $LASTEXITCODE
