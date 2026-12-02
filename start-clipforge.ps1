# Starts the ClipForge web app on the port in .env (default 8100). Fails if the port is taken.
# Same steps as start.bat: the first run sets up .venv and installs requirements.
# Set CLIPFORGE_NO_BROWSER=1 to skip opening the browser.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
try { $Host.UI.RawUI.WindowTitle = 'ClipForge' } catch {}

function Read-DotEnv([string]$Key, [string]$Default) {
    $fromEnv = [Environment]::GetEnvironmentVariable($Key)
    if ($fromEnv -and $fromEnv.Trim()) { return $fromEnv.Trim() }
    $file = Join-Path $PSScriptRoot '.env'
    if (Test-Path -LiteralPath $file) {
        $found = $null
        foreach ($line in Get-Content -LiteralPath $file -Encoding UTF8) {
            if ($line -match ('^\s*' + [regex]::Escape($Key) + '\s*=\s*(.*)$')) {
                $v = (($Matches[1] -split '\s+#')[0]).Trim().Trim('"').Trim("'")
                if ($v -ne '') { $found = $v }
            }
        }
        if ($null -ne $found) { return $found }
    }
    return $Default
}

function Get-PortOwner([int]$Port) {
    $c = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $c) { return $null }
    $p = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
    $name = 'unknown program'
    if ($null -ne $p) { $name = $p.ProcessName }
    return [pscustomobject]@{ Pid = $c.OwningProcess; Name = $name; Address = $c.LocalAddress }
}

$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host 'First run: setting up ClipForge. This takes a few minutes.'
    $ErrorActionPreference = 'Continue'
    try { & py -3 -m venv .venv } catch {}
    if (-not (Test-Path -LiteralPath $py)) { try { & python -m venv .venv } catch {} }
    if (-not (Test-Path -LiteralPath $py)) {
        Write-Host 'Could not create .venv. Install Python 3.11 or newer from python.org, then run this again.' -ForegroundColor Red
        exit 1
    }
    & $py -m pip install --upgrade pip
    & $py -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Write-Host 'Installing requirements failed. See the messages above.' -ForegroundColor Red; exit 1 }
    $ErrorActionPreference = 'Stop'
}

# Best highlight model unless .env or the environment already set one (same rule as start.bat).
if (-not $env:CLIPFORGE_HL) {
    $envFile = Join-Path $PSScriptRoot '.env'
    $hasHl = $false
    if (Test-Path -LiteralPath $envFile) { $hasHl = Select-String -LiteralPath $envFile -Pattern '^CLIPFORGE_HL=' -Quiet }
    if (-not $hasHl) { $env:CLIPFORGE_HL = 'anthropic:claude-sonnet-5-5' }
}

$portText = Read-DotEnv 'CLIPFORGE_PORT' '8100'
$port = 0
if (-not [int]::TryParse($portText, [ref]$port) -or $port -lt 1 -or $port -gt 65535) {
    Write-Host "Invalid CLIPFORGE_PORT '$portText' (use a port number from 1 to 65535)." -ForegroundColor Red
    exit 1
}
$owner = Get-PortOwner $port
if ($null -ne $owner) {
    Write-Host ''
    Write-Host "ERROR: port $port is already in use by $($owner.Name) (PID $($owner.Pid), $($owner.Address))." -ForegroundColor Red
    Write-Host 'ClipForge will NOT start on a different port. Close that program or change CLIPFORGE_PORT in .env.' -ForegroundColor Red
    exit 1
}

$ws = Join-Path $env:USERPROFILE 'clipforge-workspace'
New-Item -ItemType Directory -Force -Path $ws | Out-Null

if ($env:CLIPFORGE_NO_BROWSER -ne '1') {
    # Open the browser once the server answers (up to 60 s), in the background.
    $opener = "for(`$i=0;`$i -lt 120;`$i++){try{`$c=New-Object Net.Sockets.TcpClient('127.0.0.1',$port);`$c.Close();Start-Process 'http://localhost:$port';break}catch{Start-Sleep -Milliseconds 500}}"
    Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden -ArgumentList @('-NoProfile', '-Command', $opener)
}

Write-Host "Starting ClipForge on http://localhost:$port  (workspace: $ws; Ctrl+C to stop)"
# uvicorn logs to stderr; with 'Stop' Windows PowerShell 5.1 could treat that as an error.
$ErrorActionPreference = 'Continue'
& $py -m clipforge.cli serve --port $port --workspace $ws
$code = $LASTEXITCODE
Write-Host ''
Write-Host "ClipForge stopped (exit code $code)."
exit $code
