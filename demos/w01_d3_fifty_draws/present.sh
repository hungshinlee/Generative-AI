#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W1 Demo 3 (slides p33-p37, and p40): one fork, fifty draws, one stopwatch. A simulated SO-101 arm.
# MuJoCo and PyTorch on the laptop CPU; no GPU. The robot model is fetched once (`fetch`); after that, no network.
#
#   ./present.sh fetch          once: get the robot model (mujoco_menagerie, folder robotstudio_so101)
#   ./present.sh inspect        before class: versions, the robot model, a window, a trained policy, a rehearsal
#   ./present.sh test           checks that need no screen (under a minute)
#   ./present.sh prepare        record the demonstrations and train the two policies -> runs/policy/ (a minute or two)
#   ./present.sh rehearse       prepare, then measure everything once -> runs/rehearsal/ (numbers and four pictures)
#   ./present.sh check          the rehearsal against the numbers the slides were drawn from
#   ./present.sh show           in class: the window; type the keys IN THE WINDOW
#   ./present.sh terminal       in class, if the window fails: the same calls, terminal only (Enter, Enter)
#   ./present.sh replay         if everything fails: step through the rehearsal with Enter
#   ./present.sh pictures       open the four stored pictures (macOS)
#
# Keys in `show`: 1 fifty draws · 2 the stopwatch · n fifty more (new noise) · r start again · q quit
#
# macOS ships bash 3.2: always write ${var} before non-ASCII text.
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"
MENAGERIE_COMMIT="0b8773ab17a2"

cmd="${1:-show}"; shift || true
if [[ "${cmd}" == "fetch" ]]; then
  dest="../mujoco_menagerie"
  if [[ -f "${dest}/robotstudio_so101/scene.xml" ]]; then echo "Already here: ${dest}"; exit 0; fi
  git clone -q --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie "${dest}"
  ( cd "${dest}" && git sparse-checkout set robotstudio_so101 && git checkout -q "${MENAGERIE_COMMIT}" )
  echo "Fetched ${dest} at ${MENAGERIE_COMMIT}"
  exit 0
fi
[[ -x "${PY}" ]] || { echo "No shared environment yet: run ../setup.sh first." >&2; exit 1; }
case "${cmd}" in
  inspect|test|prepare|rehearse|check|show|replay)
    exec "${PY}" demo.py "${cmd}" "$@" ;;
  terminal)
    exec "${PY}" demo.py show --no-window "$@" ;;
  pictures)
    ls runs/rehearsal/*.png >/dev/null 2>&1 || { echo "No pictures yet: ./present.sh rehearse" >&2; exit 1; }
    if [[ "$(uname -s)" == "Darwin" ]]; then open runs/rehearsal/*.png; else ls runs/rehearsal/*.png; fi ;;
  *) echo "unknown command: ${cmd}" >&2; sed -n '2,17p' "$0" >&2; exit 2 ;;
esac
