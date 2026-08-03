#!/bin/zsh
set -euo pipefail

TOOL_ROOT="$(cd "$(dirname "$0")" && pwd)"
RUNTIME="$TOOL_ROOT/runtime"
UV_DIR="$RUNTIME/uv"
UV_BIN="$UV_DIR/uv"
PYTHON_DIR="$RUNTIME/python"
UV_CACHE="$RUNTIME/uv-cache"
CORE_VENV="$RUNTIME/venvs/core"
FACE_VENV="$RUNTIME/venvs/face"
FFMPEG_BIN="$RUNTIME/ffmpeg/bin"

mkdir -p "$UV_DIR" "$PYTHON_DIR" "$UV_CACHE" "$FFMPEG_BIN"

if [[ ! -x "$UV_BIN" ]]; then
  echo "[1/6] 下载便携式 uv..."
  TMP_DIR="$(mktemp -d)"
  curl -L "https://github.com/astral-sh/uv/releases/download/0.11.32/uv-aarch64-apple-darwin.tar.gz" -o "$TMP_DIR/uv.tar.gz"
  tar -xzf "$TMP_DIR/uv.tar.gz" -C "$TMP_DIR"
  cp "$(find "$TMP_DIR" -type f -name uv | head -n 1)" "$UV_BIN"
  chmod +x "$UV_BIN"
  rm -rf "$TMP_DIR"
fi

export UV_PYTHON_INSTALL_DIR="$PYTHON_DIR"
export UV_CACHE_DIR="$UV_CACHE"
export UV_PYTHON_PREFERENCE="only-managed"
export HF_HOME="$TOOL_ROOT/models/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$TOOL_ROOT/models/torch"

echo "[2/6] 安装工具目录内的 Python 3.11..."
"$UV_BIN" python install 3.11 --install-dir "$PYTHON_DIR"

echo "[3/6] 创建两个独立 Python 环境..."
"$UV_BIN" venv "$CORE_VENV" --python 3.11 --clear
"$UV_BIN" venv "$FACE_VENV" --python 3.11 --clear
CORE_PYTHON="$CORE_VENV/bin/python"
FACE_PYTHON="$FACE_VENV/bin/python"

echo "[4/6] 安装 PyTorch/MPS 与 MediaPipe 独立环境..."
"$UV_BIN" pip install --python "$CORE_PYTHON" "torch==2.12.1" "torchvision==0.27.1"
"$UV_BIN" pip install --python "$CORE_PYTHON" -r "$TOOL_ROOT/requirements-core.txt"
"$UV_BIN" pip install --python "$FACE_PYTHON" -r "$TOOL_ROOT/requirements-face.txt"

echo "[5/6] 准备 ffmpeg..."
if ! command -v brew >/dev/null 2>&1; then
  echo "需要 Homebrew 安装 ffmpeg：https://brew.sh/"
  exit 1
fi
if ! brew list ffmpeg >/dev/null 2>&1; then
  brew install ffmpeg
fi
cp "$(command -v ffmpeg)" "$FFMPEG_BIN/ffmpeg"
cp "$(command -v ffprobe)" "$FFMPEG_BIN/ffprobe"
chmod +x "$FFMPEG_BIN/ffmpeg" "$FFMPEG_BIN/ffprobe"

echo "[6/6] 下载模型权重并生成校验清单..."
"$CORE_PYTHON" "$TOOL_ROOT/app/download_models.py"
chmod +x "$TOOL_ROOT/start_macos.command"

echo "安装完成。双击 start_macos.command 即可打开网页版工具。"
