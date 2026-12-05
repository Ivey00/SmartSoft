param(
    [switch]$Build,
    [ValidateRange(1024, 65535)][int]$Port = 8765
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$frontendPath = Join-Path $projectRoot 'smart-soft-saas-frontend'
$backendPath = Join-Path $projectRoot 'smart-soft-saas-backend\web_api.py'

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'SmartSoft .venv is missing. Restore the project Python environment first.'
}

$connection = New-Object System.Net.Sockets.TcpClient
try {
    $attempt = $connection.ConnectAsync('127.0.0.1', $Port)
    $alreadyRunning = $attempt.Wait(500) -and $connection.Connected
} catch {
    $alreadyRunning = $false
} finally {
    $connection.Dispose()
}
if ($alreadyRunning) {
    Write-Host "Port $Port is already in use. To reload updated SmartSoft code, run:"
    Write-Host ".\Stop-SmartSoft.ps1 -Port $Port"
    Write-Host ".\Start-SmartSoft.ps1 -Port $Port"
    return
}

Push-Location $projectRoot
try {
    $indexPath = Join-Path $frontendPath 'dist\index.html'
    if ($Build -or -not (Test-Path -LiteralPath $indexPath)) {
        if (-not (Test-Path -LiteralPath (Join-Path $frontendPath 'node_modules'))) {
            throw 'Frontend dependencies are missing. Run: npm.cmd --prefix smart-soft-saas-frontend ci'
        }
        & npm.cmd --prefix $frontendPath run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed; the server was not started.' }
    }
    Write-Host "Open http://127.0.0.1:$Port"
    Write-Host 'Keep this window open. Press Ctrl+C here to stop SmartSoft.'
    Write-Host 'After a code update, restart this server and hard-refresh the browser (Ctrl+F5).'
    & $pythonPath -u $backendPath --port $Port
} finally {
    Pop-Location
}
