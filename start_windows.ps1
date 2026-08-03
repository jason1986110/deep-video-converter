$ErrorActionPreference = "Stop"
$ToolRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $ToolRoot "open_windows.ps1")
