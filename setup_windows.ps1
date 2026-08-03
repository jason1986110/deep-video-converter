$ErrorActionPreference = "Stop"
$ToolRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runtime = Join-Path $ToolRoot "runtime"
$UvDir = Join-Path $Runtime "uv"
$UvExe = Join-Path $UvDir "uv.exe"
$PythonDir = Join-Path $Runtime "python"
$UvCache = Join-Path $Runtime "uv-cache"
$CoreVenv = Join-Path $Runtime "venvs\core"
$FaceVenv = Join-Path $Runtime "venvs\face"
$FfmpegBin = Join-Path $Runtime "ffmpeg\bin"

New-Item -ItemType Directory -Force -Path $UvDir, $PythonDir, $UvCache, $FfmpegBin | Out-Null

if (-not (Test-Path -LiteralPath $UvExe)) {
    Write-Host "[1/6] Downloading portable uv..."
    $UvZip = Join-Path $Runtime "uv-download.zip"
    $UvExtract = Join-Path $Runtime "uv-extract"
    Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/download/0.11.32/uv-x86_64-pc-windows-msvc.zip" -OutFile $UvZip
    if (Test-Path -LiteralPath $UvExtract) {
        Remove-Item -LiteralPath $UvExtract -Recurse -Force
    }
    Expand-Archive -LiteralPath $UvZip -DestinationPath $UvExtract -Force
    $DownloadedUv = Get-ChildItem -LiteralPath $UvExtract -Recurse -Filter "uv.exe" | Select-Object -First 1
    if (-not $DownloadedUv) { throw "uv.exe was not found in the archive" }
    Copy-Item -LiteralPath $DownloadedUv.FullName -Destination $UvExe -Force
    Remove-Item -LiteralPath $UvZip -Force
    Remove-Item -LiteralPath $UvExtract -Recurse -Force
} else {
    Write-Host "[1/6] uv is ready."
}

$env:UV_PYTHON_INSTALL_DIR = $PythonDir
$env:UV_CACHE_DIR = $UvCache
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_NO_PROGRESS = "0"

Write-Host "[2/6] Installing local Python 3.11..."
& $UvExe python install 3.11 --install-dir $PythonDir
if ($LASTEXITCODE -ne 0) { throw "Python 3.11 installation failed" }

Write-Host "[3/6] Creating two isolated Python environments..."
& $UvExe venv $CoreVenv --python 3.11 --clear
if ($LASTEXITCODE -ne 0) { throw "core venv creation failed" }
& $UvExe venv $FaceVenv --python 3.11 --clear
if ($LASTEXITCODE -ne 0) { throw "face venv creation failed" }
$CorePython = Join-Path $CoreVenv "Scripts\python.exe"
$FacePython = Join-Path $FaceVenv "Scripts\python.exe"

Write-Host "[4/6] Installing CUDA/PyTorch and application dependencies..."
& $UvExe pip install --python $CorePython "torch==2.12.1" "torchvision==0.27.1" --index-url "https://download.pytorch.org/whl/cu126"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "CUDA build failed. Falling back to the CPU build."
    & $UvExe pip install --python $CorePython "torch==2.12.1" "torchvision==0.27.1" --index-url "https://download.pytorch.org/whl/cpu"
}
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
& $UvExe pip install --python $CorePython -r (Join-Path $ToolRoot "requirements-core.txt")
if ($LASTEXITCODE -ne 0) { throw "Core dependency installation failed" }
& $UvExe pip install --python $FacePython -r (Join-Path $ToolRoot "requirements-face.txt")
if ($LASTEXITCODE -ne 0) { throw "MediaPipe environment installation failed" }

Write-Host "[5/6] Downloading local ffmpeg..."
$FfmpegExe = Join-Path $FfmpegBin "ffmpeg.exe"
$FfprobeExe = Join-Path $FfmpegBin "ffprobe.exe"
if (-not ((Test-Path -LiteralPath $FfmpegExe) -and (Test-Path -LiteralPath $FfprobeExe))) {
    $FfmpegZip = Join-Path $Runtime "ffmpeg-download.zip"
    $FfmpegExtract = Join-Path $Runtime "ffmpeg-extract"
    Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $FfmpegZip
    if (Test-Path -LiteralPath $FfmpegExtract) {
        Remove-Item -LiteralPath $FfmpegExtract -Recurse -Force
    }
    Expand-Archive -LiteralPath $FfmpegZip -DestinationPath $FfmpegExtract -Force
    $DownloadedFfmpeg = Get-ChildItem -LiteralPath $FfmpegExtract -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
    $DownloadedFfprobe = Get-ChildItem -LiteralPath $FfmpegExtract -Recurse -Filter "ffprobe.exe" | Select-Object -First 1
    if (-not ($DownloadedFfmpeg -and $DownloadedFfprobe)) { throw "ffmpeg archive is incomplete" }
    Copy-Item -LiteralPath $DownloadedFfmpeg.FullName -Destination $FfmpegExe -Force
    Copy-Item -LiteralPath $DownloadedFfprobe.FullName -Destination $FfprobeExe -Force
    Remove-Item -LiteralPath $FfmpegZip -Force
    Remove-Item -LiteralPath $FfmpegExtract -Recurse -Force
}

Write-Host "[6/6] Downloading model weights and writing checksums..."
& $CorePython (Join-Path $ToolRoot "app\download_models.py")
if ($LASTEXITCODE -ne 0) { throw "Model download failed" }

Write-Host "Creating the desktop shortcut..."
& (Join-Path $ToolRoot "create_desktop_shortcut.ps1")
if ($LASTEXITCODE -ne 0) { throw "Desktop shortcut creation failed" }

Write-Host ""
Write-Host "Setup complete. Double-click the desktop shortcut to launch the web tool." -ForegroundColor Green
