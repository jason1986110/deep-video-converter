$ErrorActionPreference = "Stop"
$ToolRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Launcher = Join-Path $ToolRoot "open_windows.ps1"
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutName = (-join @(
    [char]0x6DF1,
    [char]0x5EA6,
    [char]0x89C6,
    [char]0x9891,
    [char]0x8F6C,
    [char]0x6362,
    [char]0x5668
)) + ".lnk"
$ShortcutPath = Join-Path $Desktop $ShortcutName
$PowerShellExe = Join-Path $PSHOME "powershell.exe"

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($ShortcutPath)
$shortcut.TargetPath = $PowerShellExe
$shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Launcher`""
$shortcut.WorkingDirectory = $ToolRoot
$shortcut.IconLocation = (Join-Path $env:SystemRoot "System32\imageres.dll") + ",15"
$shortcut.Description = "Depth Video Converter"
$shortcut.Save()

Write-Output $ShortcutPath
