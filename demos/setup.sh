#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# generative_ai/demos：所有 demo 共用的環境（示範機：Apple silicon 的 macOS；Linux 也能建）。
#
#   ./setup.sh               建（或更新）共用的 .venv，裝釘住的版本
#
# 版本政策：只有在示範機上跑過的版本才寫死。
#   - torch 2.16.0、numpy 2.5.5：示範機上 prep/.venv 跑各週試算用的版本（prep/runs/m5max-*/ 的 env 欄）。
#   - matplotlib 3.10.9：投影片產圖用的版本（根 CLAUDE.md〈環境限制〉）；W1 Demo 1 的視窗與存下的圖也用它。
#   - mujoco 4.2.0：示範機上 prep/.venv 跑主線任務試跑用的版本（prep/runs/m5max-2026-12-26/preflight.json 的 env 欄）；
#     W1 Demo 3 起要用（2027-01-02 加）。只用核心介面，不裝 lerobot。
#   之後的 demo 要別的套件時，在這裡加一行，並在示範機上跑過再寫死。
# macOS 內建的是 bash 3.2：$變數 後面不要緊接中文或全形標點，一律 ${var}。
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_VERSION="3.12"
TORCH_VERSION="2.16.0"
NUMPY_VERSION="2.5.5"
MATPLOTLIB_VERSION="3.10.9"
MUJOCO_VERSION="4.2.0"

command -v uv >/dev/null || { echo "需要 uv：brew install uv" >&2; exit 1; }

[[ -x .venv/bin/python ]] || uv venv --python "${PYTHON_VERSION}" .venv
uv pip install --python .venv/bin/python \
  "torch==${TORCH_VERSION}" \
  "numpy==${NUMPY_VERSION}" \
  "matplotlib==${MATPLOTLIB_VERSION}" \
  "mujoco==${MUJOCO_VERSION}"

uv pip freeze --python .venv/bin/python > requirements.lock.txt
{
  echo "# 由 demos/setup.sh 產生。要換版本就改 setup.sh 開頭的數字再重跑。"
  echo "PYTHON=$(.venv/bin/python -c 'import sys; print(sys.version.split()[0])')"
  echo "TORCH=$(.venv/bin/python -c 'import torch; print(torch.__version__)')"
  echo "NUMPY=$(.venv/bin/python -c 'import numpy; print(numpy.__version__)')"
  echo "MATPLOTLIB=$(.venv/bin/python -c 'import matplotlib; print(matplotlib.__version__)')"
  echo "MUJOCO=$(.venv/bin/python -c 'import mujoco; print(mujoco.__version__)')"
} > versions.lock.tmp
if [[ -f versions.lock ]] && cmp -s versions.lock versions.lock.tmp; then
  rm versions.lock.tmp                       # 內容沒變就不動檔案
else
  mv versions.lock.tmp versions.lock
fi

echo
cat versions.lock
echo "好了。接著：cd w01_d3_fifty_draws && ./present.sh inspect（或 w01_d1_forked_road）"
