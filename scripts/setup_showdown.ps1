# Clone (or update) and build Pokémon Showdown, then export the Champions dex.
# Showdown lives outside the project (default ~/dev/pokemon-showdown) so OneDrive doesn't sync node_modules.
# Run from PowerShell, not Git Bash: npm install scripts fail under Git Bash on this machine.
param(
    [string]$ShowdownDir = $(if ($env:SHOWDOWN_DIR) { $env:SHOWDOWN_DIR } else { Join-Path $HOME "dev\pokemon-showdown" }),
    [string]$Format = $(if ($env:CHAMPIONS_FORMAT) { $env:CHAMPIONS_FORMAT } else { "gen9championsvgc2026regmd" })
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

if (Test-Path (Join-Path $ShowdownDir ".git")) {
    Write-Host "Updating $ShowdownDir"
    git -C $ShowdownDir pull --ff-only
} else {
    Write-Host "Cloning Pokemon Showdown into $ShowdownDir"
    New-Item -ItemType Directory -Force (Split-Path -Parent $ShowdownDir) | Out-Null
    git clone --depth 1 https://github.com/smogon/pokemon-showdown.git $ShowdownDir
}

Push-Location $ShowdownDir
try {
    npm install --no-audit --no-fund
    node build
} finally {
    Pop-Location
}
Write-Host "Showdown at commit: $(git -C $ShowdownDir log -1 --format='%h %ad %s' --date=short)"

$env:SHOWDOWN_DIR = $ShowdownDir
node (Join-Path $ProjectRoot "showdown_tools\export_dex.js") --format $Format
