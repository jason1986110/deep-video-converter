param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$ToolRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ToolRoot "runtime\venvs\core\Scripts\pythonw.exe"
$CorePython = Join-Path $ToolRoot "runtime\venvs\core\Scripts\python.exe"
$Runner = Join-Path $ToolRoot "run_server_windows.pyw"
$DataDir = Join-Path $ToolRoot "data"
$LauncherLog = Join-Path $DataDir "launcher.log"
$AppSignature = "depth-video-converter"
$MutexName = "Local\DepthVideoConverterLauncher"
New-Item -ItemType Directory -Path $DataDir -Force | Out-Null

function Write-LauncherLog {
    param([string]$Message)
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -LiteralPath $LauncherLog -Value "[$timestamp] $Message" -Encoding UTF8
}

function Test-AppHealth {
    param([int]$Port)
    try {
        $response = Invoke-RestMethod `
            -Uri "http://127.0.0.1:$Port/api/health" `
            -TimeoutSec 2
        return ($response.ok -eq $true -and $response.app -eq $AppSignature)
    } catch {
        return $false
    }
}

function Show-LaunchFailure {
    param([string]$Message)
    Write-LauncherLog "ERROR: $Message"
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [System.Windows.Forms.MessageBox]::Show(
            $Message,
            "Depth Video Converter",
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Error
        ) | Out-Null
    } catch {
    }
}

if (-not (Test-Path -LiteralPath $Python)) {
    Show-LaunchFailure "The local Python runtime is missing. Run setup_windows.ps1 once."
    exit 1
}
if (-not (Test-Path -LiteralPath $Runner)) {
    Show-LaunchFailure "run_server.py is missing from the application folder."
    exit 1
}
$env:UV_CACHE_DIR = Join-Path $ToolRoot "runtime\uv-cache"
$env:HF_HOME = Join-Path $ToolRoot "models\.cache\huggingface"
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:TORCH_HOME = Join-Path $ToolRoot "models\torch"
$ReidModel = Join-Path $ToolRoot "models\reid\osnet_x0_25_msmt17.pth"
if (-not (Test-Path -LiteralPath $ReidModel)) {
    Write-LauncherLog "OSNet model is missing; starting one-time repair."
    $repair = Start-Process `
        -FilePath $CorePython `
        -ArgumentList "`"$(Join-Path $ToolRoot 'app\download_models.py')`"" `
        -WorkingDirectory $ToolRoot `
        -WindowStyle Hidden `
        -Wait `
        -PassThru
    if ($repair.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $ReidModel)) {
        Show-LaunchFailure "The person re-identification model is missing and automatic repair failed. Connect to the internet and launch again."
        exit 1
    }
    Write-LauncherLog "OSNet model repair completed."
}
$mutex = New-Object System.Threading.Mutex($false, $MutexName)
$hasMutex = $false
try {
    $hasMutex = $mutex.WaitOne(30000)
    if (-not $hasMutex) {
        throw "Another launcher is still starting the application. Please try again."
    }

    $port = $null
    foreach ($candidate in 8765..8789) {
        $existingListener = Get-NetTCPConnection `
            -LocalPort $candidate `
            -State Listen `
            -ErrorAction SilentlyContinue
        if ($existingListener -and (Test-AppHealth -Port $candidate)) {
            $port = $candidate
            Write-LauncherLog "Reusing healthy service on port $port."
            break
        }
    }

    if ($null -eq $port) {
        foreach ($candidate in 8765..8789) {
            $listener = Get-NetTCPConnection `
                -LocalPort $candidate `
                -State Listen `
                -ErrorAction SilentlyContinue
            if (-not $listener) {
                $port = $candidate
                break
            }
        }
        if ($null -eq $port) {
            throw "Ports 8765 through 8789 are all in use."
        }

        $serverLog = Join-Path $DataDir "server-$port.log"
        $env:DVC_HOST = "127.0.0.1"
        $env:DVC_PORT = [string]$port
        $env:PYTHONUTF8 = "1"
        $env:PYTORCH_ENABLE_MPS_FALLBACK = "1"

        Write-LauncherLog "Starting service on port $port."
        Start-Process `
            -FilePath $Python `
            -ArgumentList "`"$Runner`"" `
            -WorkingDirectory $ToolRoot `
            -WindowStyle Hidden | Out-Null

        $deadline = (Get-Date).AddSeconds(45)
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Milliseconds 500
            if (Test-AppHealth -Port $port) {
                break
            }
        }
        if (-not (Test-AppHealth -Port $port)) {
            $tail = ""
            if (Test-Path -LiteralPath $serverLog) {
                $tail = (Get-Content -LiteralPath $serverLog -Tail 12 -ErrorAction SilentlyContinue) -join "`n"
            }
            throw "The local service did not start.`n`n$tail"
        }
        Write-LauncherLog "Service is healthy on port $port."
    }

    $url = "http://127.0.0.1:$port/"
    if (-not $NoBrowser) {
        Start-Process $url
        Write-LauncherLog "Opened $url"
    } else {
        Write-Output $url
    }
} catch {
    Show-LaunchFailure $_.Exception.Message
    exit 1
} finally {
    if ($hasMutex) {
        $mutex.ReleaseMutex()
    }
    $mutex.Dispose()
}
