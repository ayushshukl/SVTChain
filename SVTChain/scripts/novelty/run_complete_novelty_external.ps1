[CmdletBinding()]
param(
    [string]$RepositoryRoot = "",
    [string]$ResultsRoot = "results_novelty",
    [int]$StressDays = 2,
    [string]$StressSeeds = "20260812,20260813,20260814,20260815,20260816",
    [switch]$ResetDigitalTestbed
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

Write-Host "=== Verify current package and Solidity ==="
& $Python -c "from pathlib import Path; import objective3; p=Path(objective3.__file__).resolve(); print(p); assert p.parent==Path('src/objective3').resolve()"
& $Python -c "import solcx; assert any(str(v)=='0.8.24' for v in solcx.get_installed_solc_versions()), 'solc 0.8.24 is not installed'; solcx.set_solc_version('0.8.24'); print(solcx.get_solc_version(True))"
& $Python -c "from objective3.blockchain.besu import compile_solidity_contract; r=compile_solidity_contract('contracts/ForecastTradeAudit.sol',solc_version='0.8.24'); print(r); raise SystemExit(0 if r.successful else 1)"

Write-Host "=== Verify Docker ==="
docker info | Out-Null
$Compose = @("compose", "-f", (Join-Path $RepositoryRoot "docker\docker-compose.yml"))
if ($ResetDigitalTestbed) {
    & docker @Compose down --volumes --remove-orphans
}
& docker @Compose up -d
& (Join-Path $RepositoryRoot "docker\health.ps1") -TimeoutSeconds 180

Write-Host "`n=== Wait for Besu QBFT transaction readiness ==="

& powershell `
    -NoProfile `
    -ExecutionPolicy Bypass `
    -File (Join-Path $RepositoryRoot "docker\wait_besu_ready.ps1") `
    -TimeoutSeconds 300 `
    -BlockObservationSeconds 6

if ($LASTEXITCODE -ne 0) {
    throw "Besu QBFT did not become transaction-ready"
}

Write-Host "=== Run live service integration tests ==="
$env:OBJECTIVE3_TEST_MQTT = "1"
$env:OBJECTIVE3_TEST_IPFS = "1"
$env:OBJECTIVE3_TEST_BESU = "1"
$env:OBJECTIVE3_BESU_RPC = "http://127.0.0.1:8545"
& $Python -m pytest -q tests\test_mqtt_replay.py tests\test_ipfs_client.py tests\test_besu_contract.py
if ($LASTEXITCODE -ne 0) { throw "Live service integration tests failed" }

Write-Host "=== Run complete C8-C12 novelty experiment ==="
$ResultPath = if ([IO.Path]::IsPathRooted($ResultsRoot)) { $ResultsRoot } else { Join-Path $RepositoryRoot $ResultsRoot }
& $Python scripts\novelty\run_novelty.py `
    --results-root $ResultPath `
    --clean-output `
    --force `
    --external `
    --mqtt-host 127.0.0.1 `
    --mqtt-port 1883 `
    --ipfs-url http://127.0.0.1:5001 `
    --besu-rpc http://127.0.0.1:8545 `
    --besu-private-key-file docker\besu\keys\transaction.key `
    --stress-days $StressDays `
    --stress-seeds $StressSeeds
if ($LASTEXITCODE -ne 0) { throw "Novelty pipeline failed" }

$statusPath = Join-Path $ResultPath "final\novelty_pipeline_status.json"
$status = Get-Content $statusPath -Raw | ConvertFrom-Json
$status | Format-List
if ($status.status -ne "SUCCESS") { throw "Novelty status is not SUCCESS" }
if (-not $status.mqtt_evidence_present -or -not $status.blockchain_evidence_present) {
    throw "C12 MQTT/IPFS/Besu evidence is incomplete"
}
Write-Host "Novelty pipeline completed: $ResultPath"
