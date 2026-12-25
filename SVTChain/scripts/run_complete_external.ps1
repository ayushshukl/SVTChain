[CmdletBinding()]
param(
    [switch]$SkipDependencyInstall,
    [switch]$SkipUnitTests,
    [switch]$PreserveDockerVolumes,
    [switch]$SkipResultsBackup,
    [switch]$StopServicesAfterRun,
    [ValidateRange(30, 600)]
    [int]$HealthTimeoutSeconds = 240
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Invoke-NativeChecked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $false)]
        [string[]]$Arguments = @(),
        [Parameter(Mandatory = $true)]
        [string]$Label
    )

    Write-Host ""
    Write-Host "=== $Label ===" -ForegroundColor Cyan
    Write-Host ("{0} {1}" -f $FilePath, ($Arguments -join " "))
    & $FilePath @Arguments
    $ExitCode = $LASTEXITCODE
    if ($ExitCode -ne 0) {
        throw "$Label failed with exit code $ExitCode"
    }
}

$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepositoryRoot

$LogDirectory = Join-Path $RepositoryRoot "run_logs"
New-Item -ItemType Directory -Force -Path $LogDirectory | Out-Null
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$TranscriptPath = Join-Path $LogDirectory ("complete_external_run_" + $RunStamp + ".log")
$TranscriptStarted = $false

try {
    Start-Transcript -Path $TranscriptPath -Force | Out-Null
    $TranscriptStarted = $true

    Write-Host "Repository: $RepositoryRoot" -ForegroundColor Green
    Write-Host "Transcript: $TranscriptPath" -ForegroundColor Green

    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue

    $VenvPython = Join-Path $RepositoryRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $VenvPython)) {
        $BootstrapPython = (Get-Command python -ErrorAction Stop).Source
        Invoke-NativeChecked -FilePath $BootstrapPython -Arguments @("-m", "venv", ".venv") -Label "Create isolated Python environment"
    }

    $VenvScripts = Join-Path $RepositoryRoot ".venv\Scripts"
    $env:VIRTUAL_ENV = Join-Path $RepositoryRoot ".venv"
    $env:Path = "$VenvScripts;$env:Path"

    if (-not $SkipDependencyInstall) {
        Invoke-NativeChecked -FilePath $VenvPython -Arguments @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel") -Label "Upgrade Python packaging tools"
        Invoke-NativeChecked -FilePath $VenvPython -Arguments @("-m", "pip", "install", "-e", ".[iot,blockchain,test]") -Label "Install Objective 3 dependencies"
    }

    Invoke-NativeChecked -FilePath $VenvPython -Arguments @("-c", "import sys; print(sys.executable); assert (3,12) <= sys.version_info[:2] < (3,15)") -Label "Verify Python interpreter"
    Invoke-NativeChecked -FilePath $VenvPython -Arguments @("-c", "from pathlib import Path; import objective3; expected=Path('src/objective3').resolve(); loaded=Path(objective3.__file__).resolve(); print('Expected:', expected); print('Loaded:', loaded); assert loaded.parent == expected") -Label "Verify current Objective 3 package import"

    $SolcVersion = "0.8.24"
    $SolcFileName = "solc-windows-amd64-v0.8.24+commit.e11b9ed9.exe"
    $SolcUrl = "https://binaries.soliditylang.org/windows-amd64/$SolcFileName"
    $SolcExpectedSha256 = "580EE56B61BBCAAD953117E1E4A0874D90E6AF5CB4CE4359571D7DA25F6620E9"
    $SolcxRoot = (& $VenvPython -c "import solcx; print(solcx.get_solcx_install_folder())").Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($SolcxRoot)) {
        throw "Could not determine the py-solc-x compiler directory"
    }
    $SolcDirectory = Join-Path $SolcxRoot "solc-v$SolcVersion"
    $SolcExecutable = Join-Path $SolcDirectory "solc.exe"
    New-Item -ItemType Directory -Force -Path $SolcDirectory | Out-Null

    if (-not (Test-Path $SolcExecutable)) {
        Write-Host "Downloading pinned Solidity compiler $SolcVersion from the official binary repository..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri $SolcUrl -OutFile $SolcExecutable
    }

    $SolcActualSha256 = (Get-FileHash $SolcExecutable -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($SolcActualSha256 -ne $SolcExpectedSha256) {
        throw "Solidity compiler checksum mismatch. Expected $SolcExpectedSha256 but found $SolcActualSha256"
    }
    $env:Path = "$SolcDirectory;$env:Path"
    Invoke-NativeChecked -FilePath $SolcExecutable -Arguments @("--version") -Label "Verify Solidity compiler"

    $CompileCode = @'
from objective3.blockchain.besu import compile_solidity_contract
result = compile_solidity_contract(
    "contracts/ForecastTradeAudit.sol",
    solc_version="0.8.24",
)
print({
    "status": result.status,
    "version": result.compiler_version,
    "successful": result.successful,
    "error": result.error,
})
raise SystemExit(0 if result.successful else 1)
'@
    $CompileCode | & $VenvPython -
    if ($LASTEXITCODE -ne 0) {
        throw "ForecastTradeAudit.sol compilation failed"
    }

    $SeedValidationCode = @'
import json
from pathlib import Path
expected = [20260812, 20260813, 20260814, 20260815, 20260816]
config = json.loads(Path("configs/base.yaml").read_text(encoding="utf-8"))
actual = config.get("scenario_seeds")
print("Configured scenario seeds:", actual)
if actual != expected:
    raise SystemExit(f"configs/base.yaml must contain exactly {expected}; found {actual}")
if config.get("slot_minutes") != 15:
    raise SystemExit("This final runner is validated for the current 15-minute evidence profile")
'@
    $SeedValidationCode | & $VenvPython -
    if ($LASTEXITCODE -ne 0) {
        throw "Final experiment configuration validation failed"
    }

    if (-not $SkipUnitTests) {
        Invoke-NativeChecked -FilePath $VenvPython -Arguments @("-m", "pytest", "-q") -Label "Run complete internal test suite"
    }

    $DockerCommand = Get-Command docker -ErrorAction SilentlyContinue
    if ($null -eq $DockerCommand) {
        throw "Docker is not installed or is not in PATH. Install/start Docker Desktop, reopen PowerShell, and rerun this script."
    }
    Invoke-NativeChecked -FilePath $DockerCommand.Source -Arguments @("info") -Label "Verify Docker Desktop daemon"

    $ComposeFile = Join-Path $RepositoryRoot "docker\docker-compose.yml"
    if (-not (Test-Path $ComposeFile)) {
        throw "Docker Compose file is missing: $ComposeFile"
    }

    if ($PreserveDockerVolumes) {
        Invoke-NativeChecked -FilePath $DockerCommand.Source -Arguments @("compose", "-f", $ComposeFile, "down", "--remove-orphans") -Label "Stop prior digital-testbed containers"
    }
    else {
        Invoke-NativeChecked -FilePath $DockerCommand.Source -Arguments @("compose", "-f", $ComposeFile, "down", "--volumes", "--remove-orphans") -Label "Reset prior digital-testbed containers and volumes"
    }

    Invoke-NativeChecked -FilePath $DockerCommand.Source -Arguments @("compose", "-f", $ComposeFile, "pull") -Label "Pull pinned Mosquitto, Kubo, and Besu images"
    Invoke-NativeChecked -FilePath $DockerCommand.Source -Arguments @("compose", "-f", $ComposeFile, "up", "-d") -Label "Start MQTT, IPFS, and four-node Besu QBFT stack"

    $HealthScript = Join-Path $RepositoryRoot "docker\health.ps1"
    Write-Host ""
    Write-Host "=== Verify digital-testbed services ===" -ForegroundColor Cyan
    & $HealthScript -TimeoutSeconds $HealthTimeoutSeconds

    $env:OBJECTIVE3_TEST_MQTT = "1"
    $env:OBJECTIVE3_TEST_IPFS = "1"
    $env:OBJECTIVE3_TEST_BESU = "1"
    $env:OBJECTIVE3_BESU_RPC = "http://127.0.0.1:8545"
    $env:OBJECTIVE3_IPFS_URL = "http://127.0.0.1:5001"
    try {
        Invoke-NativeChecked -FilePath $VenvPython -Arguments @(
            "-m", "pytest", "-q",
            "tests\test_mqtt_replay.py",
            "tests\test_ipfs_client.py",
            "tests\test_besu_contract.py"
        ) -Label "Run real MQTT, IPFS, and Besu integration tests"
    }
    finally {
        Remove-Item Env:OBJECTIVE3_TEST_MQTT -ErrorAction SilentlyContinue
        Remove-Item Env:OBJECTIVE3_TEST_IPFS -ErrorAction SilentlyContinue
        Remove-Item Env:OBJECTIVE3_TEST_BESU -ErrorAction SilentlyContinue
        Remove-Item Env:OBJECTIVE3_BESU_RPC -ErrorAction SilentlyContinue
        Remove-Item Env:OBJECTIVE3_IPFS_URL -ErrorAction SilentlyContinue
    }

    if (-not $SkipResultsBackup -and (Test-Path (Join-Path $RepositoryRoot "results"))) {
        $ExistingResults = Get-ChildItem (Join-Path $RepositoryRoot "results") -Force -ErrorAction SilentlyContinue
        if ($null -ne $ExistingResults) {
            $BackupPath = Join-Path (Split-Path -Parent $RepositoryRoot) ("Objective3_PreExternal_Results_" + $RunStamp)
            Move-Item (Join-Path $RepositoryRoot "results") $BackupPath
            Write-Host "Existing results preserved at: $BackupPath" -ForegroundColor Green
        }
    }

    $PrivateKeyFile = Join-Path $RepositoryRoot "docker\besu\keys\transaction.key"
    if (-not (Test-Path $PrivateKeyFile)) {
        throw "Development test-network transaction key is missing: $PrivateKeyFile"
    }

    $PipelineArguments = @(
        "scripts\run_all.py",
        "--clean-output",
        "--force",
        "--mqtt-host", "127.0.0.1",
        "--mqtt-port", "1883",
        "--ipfs-url", "http://127.0.0.1:5001",
        "--besu-rpc", "http://127.0.0.1:8545",
        "--besu-private-key-file", $PrivateKeyFile,
        "--stress-days", "2",
        "--stress-seeds", "20260812,20260813,20260814,20260815,20260816"
    )
    Invoke-NativeChecked -FilePath $VenvPython -Arguments $PipelineArguments -Label "Run complete Objective 3 experiment with MQTT, IPFS, and Besu"

    $PipelineStatusPath = Join-Path $RepositoryRoot "results\final\pipeline_status.json"
    $AcceptancePath = Join-Path $RepositoryRoot "results\final\ACCEPTANCE_GATES.csv"
    if (-not (Test-Path $PipelineStatusPath)) {
        throw "Pipeline did not produce $PipelineStatusPath"
    }
    if (-not (Test-Path $AcceptancePath)) {
        throw "Pipeline did not produce $AcceptancePath"
    }

    $PipelineStatus = Get-Content $PipelineStatusPath -Raw | ConvertFrom-Json
    Write-Host ""
    Write-Host "=== Final pipeline status ===" -ForegroundColor Cyan
    $PipelineStatus | Select-Object pipeline_status, research_project_status, hard_failures, pending_external, passing_mandatory_gate_count | Format-List

    $NonPassing = Import-Csv $AcceptancePath | Where-Object { $_.status -ne "PASS" }
    Write-Host ""
    Write-Host "=== Non-passing acceptance gates ===" -ForegroundColor Cyan
    if ($NonPassing) {
        $NonPassing | Select-Object gate_id, gate, status, evidence | Format-Table -Wrap -AutoSize
    }
    else {
        Write-Host "All acceptance gates passed." -ForegroundColor Green
    }

    $HardFailures = @($PipelineStatus.hard_failures)
    $PendingExternal = @($PipelineStatus.pending_external)
    if ($HardFailures.Count -gt 0) {
        throw "The pipeline ended with hard failures: $($HardFailures -join ', ')"
    }
    if ($PendingExternal.Count -gt 0) {
        throw "External evidence is still pending: $($PendingExternal -join ', ')"
    }

    $TechnicalNonPassing = @(
        $NonPassing | Where-Object {
            [int]$_.gate_id -ne 26 -and $_.status -ne "PASS"
        }
    )
    if ($TechnicalNonPassing.Count -gt 0) {
        throw "One or more technical acceptance gates remain non-passing. See $AcceptancePath"
    }

    Write-Host ""
    Write-Host "Complete technical execution succeeded." -ForegroundColor Green
    Write-Host "Gate 26 may remain MANUAL_REVIEW until an independent integrity audit is supplied." -ForegroundColor Yellow
    Write-Host "Final report: $(Join-Path $RepositoryRoot 'results\final\FINAL_RESEARCH_REPORT.md')" -ForegroundColor Green
    Write-Host "Acceptance gates: $AcceptancePath" -ForegroundColor Green
    Write-Host "Pipeline status: $PipelineStatusPath" -ForegroundColor Green
}
finally {
    if ($StopServicesAfterRun) {
        try {
            $DockerCommand = Get-Command docker -ErrorAction SilentlyContinue
            if ($null -ne $DockerCommand) {
                $ComposeFile = Join-Path $RepositoryRoot "docker\docker-compose.yml"
                & $DockerCommand.Source compose -f $ComposeFile down --remove-orphans
            }
        }
        catch {
            Write-Warning "Could not stop Docker services cleanly: $($_.Exception.Message)"
        }
    }
    if ($TranscriptStarted) {
        Stop-Transcript | Out-Null
    }
}
