# Sordino uninstaller for Windows.
#
#   irm https://raw.githubusercontent.com/Cosmos-0118/Sordino/main/uninstall.ps1 | iex
#
# Removes the app, its settings, the Start Menu shortcut and the start-at-login entry, and
# puts your real microphone back as the Windows default. An older install under the pre-rename
# name (ClearVox) is removed the same way. VB-CABLE is kept because other apps may use it;
# remove it under Settings > Apps > "VB-Audio Virtual Cable".

$ErrorActionPreference = 'Continue'
$InstallDir = Join-Path $env:LOCALAPPDATA 'Sordino'
$LegacyInstallDir = Join-Path $env:LOCALAPPDATA 'ClearVox'
$StartMenuDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
$RunKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
$AppNames = @('sordino', 'clearvox')
$failed = $false

function Get-AppProcesses { @(Get-Process -Name $AppNames -ErrorAction SilentlyContinue) }

# Deletes a path, retrying while a dying process or antivirus still holds it. Returns $true when it is gone.
function Remove-Retry($path) {
    for ($i = 0; $i -lt 15; $i++) {
        if (-not (Test-Path $path)) { return $true }
        Remove-Item $path -Recurse -Force -ErrorAction SilentlyContinue
        if (-not (Test-Path $path)) { return $true }
        Start-Sleep -Milliseconds 400
    }
    return -not (Test-Path $path)
}

# End every running Sordino or ClearVox (the tray app has no window to close) and wait until it is really gone.
for ($i = 0; $i -lt 3 -and (Get-AppProcesses).Count -gt 0; $i++) {
    Write-Host 'Closing the running Sordino ...'
    Get-AppProcesses | Stop-Process -Force -ErrorAction SilentlyContinue
    for ($j = 0; $j -lt 25 -and (Get-AppProcesses).Count -gt 0; $j++) { Start-Sleep -Milliseconds 200 }
    if ((Get-AppProcesses).Count -gt 0) {
        # Stop-Process can miss a process or its helpers; taskkill /T takes the whole tree.
        foreach ($n in $AppNames) { try { & taskkill.exe /F /T /IM "$n.exe" 2>&1 | Out-Null } catch { } }
        Start-Sleep -Milliseconds 500
    }
}
if ((Get-AppProcesses).Count -gt 0) {
    Write-Host 'Sordino would not close. Quit it from the tray icon (right-click > Quit) and run this again.' -ForegroundColor Red
    return
}

# Hand the default microphone back before the exe is deleted. Each install restores from its own settings.
foreach ($exe in @((Join-Path $InstallDir 'sordino.exe'), (Join-Path $LegacyInstallDir 'clearvox.exe'))) {
    if (Test-Path $exe) { try { & $exe --restore-default 2>&1 | Out-Host } catch { } }
}

foreach ($name in 'Sordino', 'ClearVox') {
    Remove-Item (Join-Path $StartMenuDir "$name.lnk") -Force -ErrorAction SilentlyContinue
    Remove-ItemProperty -Path $RunKey -Name $name -ErrorAction SilentlyContinue
}
foreach ($d in @($InstallDir, (Join-Path $env:APPDATA 'Sordino'), $LegacyInstallDir, (Join-Path $env:APPDATA 'ClearVox'))) {
    if (-not (Remove-Retry $d)) { $failed = $true; Write-Host "Couldn't remove $d (a file is locked). Close any program using it, or restart Windows, and run this again." -ForegroundColor Yellow }
}
if ($failed) { exit 1 }
Write-Host 'Sordino removed.' -ForegroundColor Green
