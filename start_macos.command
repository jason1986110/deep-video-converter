#!/bin/zsh
set -euo pipefail

TOOL_ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$TOOL_ROOT/runtime/venvs/core/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "尚未安装运行环境，请先运行 setup_macos.command"
  read -k 1
  exit 1
fi

PORT=8765
while lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; do
  PORT=$((PORT + 1))
  if [[ "$PORT" -ge 8790 ]]; then
    echo "8765-8789 端口均被占用"
    exit 1
  fi
done

export DVC_HOST="127.0.0.1"
export DVC_PORT="$PORT"
export PYTHONUTF8="1"
export PYTORCH_ENABLE_MPS_FALLBACK="1"
export HF_HOME="$TOOL_ROOT/models/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$TOOL_ROOT/models/torch"
REID_MODEL="$TOOL_ROOT/models/reid/osnet_x0_25_msmt17.pth"
if [[ ! -f "$REID_MODEL" ]]; then
  echo "首次启动：正在补全人物重识别模型..."
  "$PYTHON" "$TOOL_ROOT/app/download_models.py"
fi
URL="http://127.0.0.1:$PORT"
echo "深度视频转换器正在启动：$URL"
echo "按 Control+C 可停止服务。"
(sleep 1.5 && open "$URL") &
cd "$TOOL_ROOT"
exec "$PYTHON" "$TOOL_ROOT/run_server.py"
