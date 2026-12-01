# Start a local Pokémon Showdown server for training/evaluation.
# --no-security disables login/rate limits, which local bot-vs-bot play needs.
# Watch battles at http://localhost:<port> (open the battle from the user list or a replay link).
param(
    [string]$ShowdownDir = $(if ($env:SHOWDOWN_DIR) { $env:SHOWDOWN_DIR } else { Join-Path $HOME "dev\pokemon-showdown" }),
    [int]$Port = $(if ($env:SHOWDOWN_PORT) { [int]$env:SHOWDOWN_PORT } else { 8000 })
)
$ErrorActionPreference = "Stop"
Push-Location $ShowdownDir
try {
    node pokemon-showdown start --no-security $Port
} finally {
    Pop-Location
}
