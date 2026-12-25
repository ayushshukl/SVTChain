param(
    [switch]$RemoveVolumes
)

$composeFile = Join-Path $PSScriptRoot "docker-compose.yml"
if (-not (Test-Path -LiteralPath $composeFile)) {
    throw "Compose file not found: $composeFile"
}

if ($RemoveVolumes) {
    docker compose --file $composeFile down --volumes --remove-orphans
} else {
    docker compose --file $composeFile down --remove-orphans
}

if ($LASTEXITCODE -ne 0) {
    throw "Docker Compose reset failed with exit code $LASTEXITCODE"
}
