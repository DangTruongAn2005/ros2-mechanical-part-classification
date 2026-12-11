#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 -m venv --without-pip --system-site-packages "$workspace/.venv-ai"
python="$workspace/.venv-ai/bin/python"
if ! "$python" -m pip --version >/dev/null 2>&1; then
    echo 'Cần cài python3-pip trước: sudo apt install python3-pip' >&2
    exit 1
fi
"$python" -m pip install 'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu' --index-url https://download.pytorch.org/whl/cpu
"$python" -m pip install -r "$workspace/requirements-ai.txt"
echo 'Đã chuẩn bị Python AI riêng; không cần activate trước khi ros2 launch.'
