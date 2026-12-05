param([ValidateRange(1024, 65535)][int]$Port = 8765)

$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($listeners.Count -eq 0) {
    Write-Host "No server is listening on port $Port."
    return
}

foreach ($serverProcessId in ($listeners.OwningProcess | Sort-Object -Unique)) {
    $serverProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $serverProcessId"
    $commandLine = [string]$serverProcess.CommandLine
    $isProject = $commandLine.IndexOf($projectRoot, [StringComparison]::OrdinalIgnoreCase) -ge 0
    $isBackend = $commandLine -match '(?i)(?:[\\/])web_api\.py(?:["\s]|$)'
    if (-not $isProject -or -not $isBackend) {
        throw "Port $Port belongs to process $serverProcessId, which is not a verified SmartSoft backend. It was not stopped."
    }
    Stop-Process -Id $serverProcessId -ErrorAction Stop
    Write-Host "Stopped SmartSoft backend on port $Port (process $serverProcessId)."
}
