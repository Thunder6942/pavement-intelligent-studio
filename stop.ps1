$ErrorActionPreference = "Stop"
$pidFile = Join-Path $PSScriptRoot "data\server.pid"
if (Test-Path -LiteralPath $pidFile) {
    $serverProcessId = [int](Get-Content -LiteralPath $pidFile -Raw)
    Stop-Process -Id $serverProcessId -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $pidFile -ErrorAction SilentlyContinue
    Write-Host "Pavement Intelligence Studio has been stopped."
} else {
    Write-Host "No running project server was recorded."
}
