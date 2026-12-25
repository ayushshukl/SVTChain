[CmdletBinding()]
param(
    [ValidateRange(1, 300)]
    [int]$TimeoutSeconds = 90
)

$ErrorActionPreference = "Stop"
$composeFile = Join-Path $PSScriptRoot "docker-compose.yml"
$deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
$rpcBody = '{"jsonrpc":"2.0","method":"eth_chainId","params":[],"id":1}'
$mqtt = $false
$ipfs = $null
$besu = $null
$lastError = $null

docker compose --file $composeFile ps
if ($LASTEXITCODE -ne 0) {
    throw "Docker Compose status failed with exit code $LASTEXITCODE"
}

do {
    try {
        $tcp = [System.Net.Sockets.TcpClient]::new()
        try {
            $tcp.Connect("127.0.0.1", 1883)
            $mqtt = $tcp.Connected
        }
        finally {
            $tcp.Dispose()
        }
        $ipfs = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5001/api/v0/version" `
            -Headers @{ Origin = "http://127.0.0.1:5001" } -TimeoutSec 5
        $besu = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8545" `
            -ContentType "application/json" -Body $rpcBody -TimeoutSec 5
        if ($mqtt -and $ipfs.Version -and $besu.result) {
            break
        }
    }
    catch {
        $lastError = $_.Exception.Message
    }
    Start-Sleep -Seconds 2
} while ([DateTime]::UtcNow -lt $deadline)

if (-not ($mqtt -and $ipfs.Version -and $besu.result)) {
    throw "Digital-testbed health check timed out after $TimeoutSeconds seconds. Last error: $lastError"
}

[ordered]@{
    mqtt_tcp_reachable = $mqtt
    ipfs_version = $ipfs.Version
    besu_chain_id = $besu.result
} | ConvertTo-Json
