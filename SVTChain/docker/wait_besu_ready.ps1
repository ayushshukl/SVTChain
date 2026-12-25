[CmdletBinding()]
param(
    [string]$RpcUrl = "http://127.0.0.1:8545",

    [ValidateRange(10, 900)]
    [int]$TimeoutSeconds = 300,

    [ValidateRange(0, 100)]
    [int]$MinimumPeers = 3,

    [ValidateRange(1, 100)]
    [int]$ExpectedValidators = 4,

    [ValidateRange(1, 30)]
    [int]$BlockObservationSeconds = 4
)

$ErrorActionPreference = "Stop"

function Invoke-BesuRpc {
    param(
        [Parameter(Mandatory)]
        [string]$Method,

        [object[]]$Params = @()
    )

    $Payload = [ordered]@{
        jsonrpc = "2.0"
        id      = 1
        method  = $Method
        params  = $Params
    } |
    ConvertTo-Json -Depth 10 -Compress

    $Response = Invoke-RestMethod `
        -Uri $RpcUrl `
        -Method Post `
        -ContentType "application/json" `
        -Body $Payload `
        -TimeoutSec 10

    if ($null -ne $Response.error) {
        $ErrorText = $Response.error |
            ConvertTo-Json -Depth 10 -Compress

        throw "Besu RPC $Method returned an error: $ErrorText"
    }

    return $Response.result
}

function Convert-HexToInt64 {
    param(
        [Parameter(Mandatory)]
        [string]$Value
    )

    if ([string]::IsNullOrWhiteSpace($Value)) {
        return -1
    }

    if ($Value.StartsWith("0x")) {
        if ($Value.Length -eq 2) {
            return 0
        }

        return [Convert]::ToInt64(
            $Value.Substring(2),
            16
        )
    }

    return [Convert]::ToInt64($Value)
}

$Deadline = [DateTime]::UtcNow.AddSeconds(
    $TimeoutSeconds
)

$LastStatus = "No successful RPC result yet."

while ([DateTime]::UtcNow -lt $Deadline) {
    try {
        $Syncing = Invoke-BesuRpc `
            -Method "eth_syncing"

        $PeerHex = [string](
            Invoke-BesuRpc `
                -Method "net_peerCount"
        )

        $PeerCount = Convert-HexToInt64 `
            -Value $PeerHex

        $Validators = @(
            Invoke-BesuRpc `
                -Method "qbft_getValidatorsByBlockNumber" `
                -Params @("latest")
        )

        $BlockOneHex = [string](
            Invoke-BesuRpc `
                -Method "eth_blockNumber"
        )

        $BlockOne = Convert-HexToInt64 `
            -Value $BlockOneHex

        Start-Sleep `
            -Seconds $BlockObservationSeconds

        $BlockTwoHex = [string](
            Invoke-BesuRpc `
                -Method "eth_blockNumber"
        )

        $BlockTwo = Convert-HexToInt64 `
            -Value $BlockTwoHex

        $SyncReady = (
            $Syncing -is [bool] -and
            $Syncing -eq $false
        )

        $PeerReady = (
            $PeerCount -ge $MinimumPeers
        )

        $ValidatorReady = (
            $Validators.Count -eq $ExpectedValidators
        )

        $BlocksAdvancing = (
            $BlockTwo -gt $BlockOne
        )

        $LastStatus = (
            "syncing={0}; peers={1}; validators={2}; " +
            "block_before={3}; block_after={4}; advancing={5}"
        ) -f `
            $Syncing,
            $PeerCount,
            $Validators.Count,
            $BlockOne,
            $BlockTwo,
            $BlocksAdvancing

        Write-Host $LastStatus

        if (
            $SyncReady -and
            $PeerReady -and
            $ValidatorReady -and
            $BlocksAdvancing
        ) {
            Write-Host ""
            Write-Host `
                "Besu QBFT transaction readiness: PASS" `
                -ForegroundColor Green

            exit 0
        }
    }
    catch {
        $LastStatus = $_.Exception.Message

        Write-Host (
            "Besu is not ready: {0}" `
            -f $LastStatus
        )
    }

    Start-Sleep -Seconds 2
}

throw (
    "Besu did not become transaction-ready within " +
    "$TimeoutSeconds seconds. Last status: $LastStatus"
)
