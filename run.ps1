$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "Run .\setup.ps1 first." }
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$server = Start-Process -FilePath $python -ArgumentList @("-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8765") -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot "data") | Out-Null
Set-Content -LiteralPath (Join-Path $PSScriptRoot "data\server.pid") -Value $server.Id
$ready = $false
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    Start-Sleep -Milliseconds 700
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:8765/api/health" -TimeoutSec 2
        if ($health.status -eq "ready") { $ready = $true; break }
    } catch { }
}
if (-not $ready) {
    Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    throw "The local service did not become ready. Run the server manually to review its startup message."
}
Start-Process "http://127.0.0.1:8765"
Write-Host "Pavement Intelligence Studio is running at http://127.0.0.1:8765"
Write-Host "When finished, run .\stop.ps1 to close the local service."
