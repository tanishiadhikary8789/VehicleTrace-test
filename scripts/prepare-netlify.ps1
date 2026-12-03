$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$publishDir = Join-Path $repoRoot 'netlify-site'
if (Test-Path -LiteralPath $publishDir) { Remove-Item -LiteralPath $publishDir -Recurse -Force }
Copy-Item -LiteralPath (Join-Path $repoRoot 'site') -Destination $publishDir -Recurse -Force
Write-Output "Static merged site prepared at $publishDir"
