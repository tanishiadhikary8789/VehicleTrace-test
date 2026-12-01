$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
$python311 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'
if (-not (Test-Path $venvPython)) {
    if (-not (Test-Path $python311)) {
        throw 'Install Python 3.11, then run this script again.'
    }
    & $python311 -m venv (Join-Path $projectRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project virtual environment.' }
}

& $venvPython -c "import fastapi, cv2, ultralytics, uvicorn" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $venvPython -m pip install -r (Join-Path $projectRoot 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the inference packages.' }
}

Write-Host 'VehicleTrace API will run at http://127.0.0.1:8010. Keep this window open.'
& $venvPython -m uvicorn api.main:app --host 127.0.0.1 --port 8010
