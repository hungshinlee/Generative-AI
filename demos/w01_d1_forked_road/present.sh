#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W1 Demo 1 (slides p12-p15, and p22): three models on a forked road. Synthetic data in two dimensions.
# PyTorch on the laptop CPU; no network, no GPU, nothing to download.
#
#   ./present.sh inspect        before class: versions, is there a window, is there a rehearsal
#   ./present.sh test           twelve checks that need no screen (a few seconds)
#   ./present.sh rehearse       train every model once -> runs/rehearsal/ (numbers and five pictures; under a minute)
#   ./present.sh check          the rehearsal against the numbers the slides were drawn from
#   ./present.sh show           in class: the window; type the keys IN THE WINDOW
#   ./present.sh terminal       in class, if the window fails: the same training, terminal only (Enter, Enter)
#   ./present.sh replay         if everything fails: step through the rehearsal with Enter
#   ./present.sh pictures       open the five stored pictures (macOS)
#
# Keys in `show`: 1 train the small network · 2 train one ten times larger · r start again · q quit
#
# macOS ships bash 3.2: always write ${var} before non-ASCII text.
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"
[[ -x "${PY}" ]] || { echo "No shared environment yet: run ../setup.sh first." >&2; exit 1; }

cmd="${1:-show}"; shift || true
case "${cmd}" in
  inspect|test|rehearse|check|show|replay)
    exec "${PY}" demo.py "${cmd}" "$@" ;;
  terminal)
    exec "${PY}" demo.py show --no-window "$@" ;;
  pictures)
    ls runs/rehearsal/*.png >/dev/null 2>&1 || { echo "No pictures yet: ./present.sh rehearse" >&2; exit 1; }
    if [[ "$(uname -s)" == "Darwin" ]]; then open runs/rehearsal/*.png; else ls runs/rehearsal/*.png; fi ;;
  *) echo "unknown command: ${cmd}" >&2; sed -n '2,15p' "$0" >&2; exit 2 ;;
esac
